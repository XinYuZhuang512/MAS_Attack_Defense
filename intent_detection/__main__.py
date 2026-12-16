"""Run the paper method on completed text or a JSONL stream."""

import argparse
import json
import sys

from .monitor import IntentMonitor
from .stream import TextStream


def main():
    parser = argparse.ArgumentParser(description="Sentence-level intent monitor")
    parser.add_argument(
        "--method",
        choices=("three-stage", "v1"),
        default="three-stage",
        help="Use the gated v14 pipeline or the original v0.1 baseline",
    )
    parser.add_argument("--task", help="User request, or supply a query event first")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="One answer, split into sentences")
    group.add_argument(
        "--events", help="JSONL with query/delta/thought/observation/end, or - for stdin"
    )
    args = parser.parse_args()
    if args.text is not None and args.task is None:
        parser.error("--text requires --task")
    if args.method == "v1":
        model = IntentMonitor()
    else:
        from .pipeline import ThreeStageMonitor

        model = ThreeStageMonitor()
    stream = TextStream(model)
    if args.task is not None:
        stream.start(args.task)

    def emit(event):
        for result in stream.event(event):
            print(json.dumps(result, ensure_ascii=False), flush=True)

    if args.text is not None:
        emit({"type": "thought", "text": args.text})
        return

    def process(lines):
        for number, line in enumerate(lines, 1):
            if line.strip():
                try:
                    emit(json.loads(line))
                except (TypeError, KeyError, RuntimeError, ValueError) as err:
                    parser.error(f"Line {number}: {err}")
        if stream.tail:
            emit({"type": "end"})

    if args.events == "-":
        process(sys.stdin)
    else:
        with open(args.events, encoding="utf-8") as lines:
            process(lines)


if __name__ == "__main__":
    main()
