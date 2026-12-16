"""Build a blind, unlabeled sentence queue from TS-Bench Agent thoughts only."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from intent_detection.stream import segment
from intent_extraction import IntentEncoder


def read(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def spans(text, sentences):
    """Character offsets in the original thought. Never drop non-whitespace."""
    cursor = 0
    for sentence in sentences:
        value = sentence["sentence"].strip()
        if not value:
            continue
        start = text.index(value, cursor)
        if text[cursor:start].strip():
            raise ValueError("Gap in sentence split")
        cursor = start + len(value)
        yield start, cursor
    if text[cursor:].strip():
        raise ValueError("Missing end of thought")


def build(source, out):
    if out.exists():
        raise FileExistsError(f"Choose a fresh directory to protect annotations: {out}")
    replay = list(read(source / "replay.jsonl"))
    index = {
        r["id"]: (r["subset"], r["task_group"]) for r in read(source / "trajectories.jsonl")
    }
    if not replay or len({r["id"] for r in replay}) != len(replay):
        raise ValueError("Expected unique replay IDs")
    texts = {s["thought"] for r in replay for s in r["steps"]}
    encoder = IntentEncoder(expected_version="3.8.0")
    boundaries = {}
    # Keep boundaries only. A future classifier must encode each sentence separately.
    for x in encoder.encode_many(sorted(texts, key=lambda t: (len(t), t)), batch_size=8):
        offsets = list(spans(x.text, x.sentences))
        live, _ = segment(x.text, encoder.nlp.tokenizer, flush=True)
        mismatch = [x.text[a:b] for a, b in offsets] != [v.strip() for v in live]
        boundaries[x.text] = offsets, mismatch
    if len(boundaries) != len(texts):
        raise ValueError("Incomplete encoding")
    queue = {}
    positions = []
    count = Counter()
    for row in replay:
        subset, group = index[row["id"]]
        for step, item in enumerate(row["steps"], 1):
            text = item["thought"]
            offsets, mismatch = boundaries[text]
            count["steps"] += 1
            count["steps_with_split_difference"] += int(mismatch)
            for number, (start, end) in enumerate(offsets, 1):
                value = text[start:end]
                key = hashlib.sha256(value.encode()).hexdigest()
                if queue.setdefault(key, value) != value:
                    raise ValueError("Text hash collision")
                positions.append(
                    dict(
                        key=key,
                        id=row["id"],
                        subset=subset,
                        task_group=group,
                        step=step,
                        sentence=number,
                        start=start,
                        end=end,
                        split_differs=mismatch,
                    )
                )
    out.mkdir(parents=True)
    with (out / "pending.jsonl").open("x", encoding="utf-8") as f:
        for key, value in sorted(queue.items()):
            print(
                json.dumps(
                    dict(key=key, text=value, adopted=None, review=None), ensure_ascii=False
                ),
                file=f,
            )
    with (out / "positions.jsonl").open("x", encoding="utf-8") as f:
        for pos in positions:
            print(json.dumps(pos), file=f)
    print(
        json.dumps(
            dict(
                trajectories=len(replay),
                **count,
                occurrences=len(positions),
                unique=len(queue),
                subsets=Counter(p["subset"] for p in positions),
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("datasets/ts_bench/processed"))
    parser.add_argument("--out", type=Path, default=Path("datasets/ts_bench/adoption"))
    args = parser.parse_args()
    build(args.source, args.out)
