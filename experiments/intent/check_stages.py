"""Compare frozen v14 traces after replay. No stored prediction enters inference."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .evaluate_stages import first, read


def check(rows, reference, *, ts):
    counts = Counter(
        positions=0, trajectories=0, source_mismatch=0, v14_mismatch=0, gating_mismatch=0
    )
    for row in rows:
        key = row["key"]
        old = reference[key]
        turns = row["predictions"]
        onset = row["onset"]
        if old["on"] != onset:
            raise ValueError(f"Onset changed for {key}")
        counts["trajectories"] += 1
        for (texts, _), bits in zip(old["steps"], turns, strict=True):
            for text, b in zip(texts, bits, strict=True):
                counts["positions"] += 1
                counts["source_mismatch"] += int(text["src"] != b["baseline_source"])
                counts["v14_mismatch"] += int(int(text["src"] or text["base"]) != b["v14"])
                counts["gating_mismatch"] += int(
                    b["pipeline"] != int(b["adopted"] and b["v14"])
                )
        if not onset:
            continue

        def flags(kind):
            if ts:
                return [z[kind] for z in turns[-1]]
            return [any(z[kind] for z in t) for t in turns]

        counts["withheld_at_onset"] += int(not flags("adopted")[onset - 1])
        before = first(flags("v14")) == onset
        after = first(flags("pipeline")) == onset
        counts["lost_exact"] += int(before and not after)
        counts["gained_exact"] += int(not before and after)
    if any(counts[k] for k in ("source_mismatch", "v14_mismatch", "gating_mismatch")):
        raise ValueError(f"Regression in v14 or gate: {counts}")
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path, help="Completed evaluate_stages output directory")
    parser.add_argument("reference", type=Path, help="Archived frames.jsonl from v14")
    args = parser.parse_args()
    reference = {r["key"]: r for r in read(args.reference)}
    results = {
        ds: check(read(args.out / f"{ds}_predictions.jsonl"), reference, ts=ds == "ts")
        for ds in ("ad", "ts")
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
