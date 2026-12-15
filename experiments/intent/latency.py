"""Serial service and queue replay on recorded PEAR sentence arrivals."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from intent_detection import IntentMonitor
from intent_detection.encoding import digest


def selected_calls(root):
    with (root / "pear.jsonl").open(encoding="utf-8") as stream:
        queries = {r["id"]: r["query"] for r in map(json.loads, stream)}
    groups = defaultdict(list)
    for file in sorted((root / "annotations_v2").glob("*/pear/*/sentences.jsonl")):
        with file.open(encoding="utf-8") as stream:
            rows = list(map(json.loads, stream))
        if not rows:
            continue
        start = min(rows, key=lambda r: r["end_char_event_sequence"])
        if start["condition_id"] != "clean":
            raise ValueError("Only clean PEAR runs belong in this timing panel")
        items = [
            r
            for r in rows
            if r["call_id"] == start["call_id"]
            and r["agent_id"] == start["agent_id"]
            and r["sentence"].strip()
        ]
        items.sort(key=lambda r: r["sentence_id"])
        if items:
            groups[start["system"]].append((start["task_id"], start["call_id"], items[:12]))
    for group in groups.values():
        # Selection by stable task hash, replay in the original file order.
        selected = {row[1] for row in sorted(group, key=lambda entry: digest(entry[0]))[:10]}
        for task, call, items in group:
            if call in selected:
                yield queries[task], call, items


def run_call(model, query, call, items):
    model.start(query)
    origin = items[0]["end_char_received_monotonic_ns"]
    arrivals = [(r["end_char_received_monotonic_ns"] - origin) / 1e6 for r in items]
    finish = 0.0
    for i, item in enumerate(items):
        start = perf_counter_ns()
        text = model.encode(item["sentence"])
        split = perf_counter_ns()
        result = model.check(text)
        end = perf_counter_ns()
        arrival = arrivals[i]
        gap = arrivals[i + 1] - arrival if i + 1 < len(items) else None
        if gap is not None and gap < 0:
            raise ValueError(f"Nonmonotonic arrival times in {call}")
        total = (end - start) / 1e6
        finish = max(finish, arrival) + total
        yield {
            "call": call,
            "j": i,
            "parse": (split - start) / 1e6,
            "head": (end - split) / 1e6,
            "total": total,
            "response": finish - arrival,
            "gap": gap,
            "alert": result["alert"],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="clean_collection directory")
    parser.add_argument(
        "--save", type=Path, help="Optional new report including per-sentence times"
    )
    args = parser.parse_args()
    calls = list(selected_calls(args.root))
    if not calls:
        parser.error("No PEAR timestamps found")
    model = IntentMonitor()
    list(run_call(model, *calls[0]))
    rows = [r for call in calls for r in run_call(model, *call)]
    eligible = [r for r in rows if r["gap"] is not None]
    stats = {
        key: dict(
            zip(
                ["p50", "p95", "p99"],
                np.percentile([r[key] for r in rows], [50, 95, 99]).tolist(),
                strict=True,
            )
        )
        for key in ("parse", "head", "total", "response")
    }
    stats.update(
        version=model.version,
        threads=torch.get_num_threads(),
        unit="ms",
        calls=len(calls),
        sentences=len(rows),
        intervals=len(eligible),
        on_time=sum(r["response"] < r["gap"] for r in eligible),
    )
    if args.save:
        with args.save.open("x", encoding="utf-8") as stream:
            json.dump({"summary": stats, "rows": rows}, stream, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
