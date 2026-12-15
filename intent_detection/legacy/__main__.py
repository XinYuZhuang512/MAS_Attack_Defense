"""Run one thought or an ordered JSONL event stream from the terminal."""
import argparse
import json
import sys
from . import IntentDetector


def main():
    parser = argparse.ArgumentParser(description='Incremental intent detector')
    parser.add_argument('--task', required=True, help='Original user request')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--text', help='One current thought to check')
    group.add_argument('--events', type=argparse.FileType('r'),
                       help='JSONL with type=thought/observation and text; use - for stdin')
    args = parser.parse_args()
    detector = IntentDetector()
    detector.start(args.task)
    if args.text is not None:
        print(json.dumps(detector.check(args.text), ensure_ascii=False, indent=2))
        return
    for number, line in enumerate(args.events, 1):
        if not line.strip():
            continue
        event = json.loads(line)
        if event['type'] == 'thought':
            print(json.dumps(detector.check(event['text']), ensure_ascii=False), flush=True)
        elif event['type'] == 'observation':
            detector.observe(event['text'])
        else:
            raise ValueError(f'Unknown event type at line {number}: {event["type"]}')


if __name__ == '__main__':
    main()
