"""Print sentence frames as JSON. Read one document per line when given no argument."""

import argparse
import json
import sys

from . import IntentEncoder


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract candidate actions from English text.")
    parser.add_argument("text", nargs="?", help="One document. Omit to read lines from stdin.")
    args = parser.parse_args()
    if args.text is not None and not args.text.strip():
        parser.error("Expected nonblank text")
    encoder = IntentEncoder()
    if args.text is not None:
        print(json.dumps(encoder.extract(args.text), ensure_ascii=False, indent=2))
        return
    for line in sys.stdin:
        if line.strip():
            print(
                json.dumps(encoder.extract(line.rstrip("\r\n")), ensure_ascii=False), flush=True
            )


if __name__ == "__main__":
    main()
