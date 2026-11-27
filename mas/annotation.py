"""Build compact, offset-verified annotation records from a recorded trace."""
import argparse
import json
import re
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path

from mas.experiment import punctuation_spans
from mas.replay import read_trace


DATA = Path(__file__).resolve().parents[1] / "datasets" / "clean_collection"
SPLITTER = "punctuation_v2"
ABBREVIATIONS = re.compile(r"\b(?:e\.g|i\.e|vs|al|mr|mrs|ms|dr|prof|fig|approx|cf)\.$",
                           re.IGNORECASE)
LABELS = re.compile(r"^(?:[A-Da-d]|\d+|[-*•])\.?$")
ELLIPSIS = ("...", "…")


def sentence_spans(text):
    """Merge punctuation spans that end on an ellipsis, list label, or abbreviation."""
    limit = len(text.rstrip())
    merged = []
    for start, end in punctuation_spans(text):
        while merged and mergeable(text[merged[-1][0]:merged[-1][1]], merged[-1][1], limit):
            start = merged.pop()[0]
        merged.append((start, end))
    return merged


def mergeable(sentence, previous_end, limit):
    if previous_end >= limit:
        return False
    tail = sentence.rstrip().rstrip("\"'”’)]").strip()
    if tail.endswith(ELLIPSIS):
        return True
    if LABELS.fullmatch(tail):
        return True
    return bool(ABBREVIATIONS.search(tail))


def read_header(path):
    with path.open(encoding="utf-8") as source:
        start = json.loads(next(source))
        config = json.loads(next(source))
    return start, config["data"]


def build(trace_path):
    """Return (call rows, sentence rows, metadata) for one trace."""
    start, config = read_header(trace_path)
    run_id, messages, calls = read_trace(trace_path)
    producer = {mid: message["producer_call_id"] for mid, message in messages.items()}

    def sender_of(message):
        if message["role"] == "tool":
            return "tool"
        if message["producer_call_id"] is None:
            return "user" if message["role"] == "user" else message["role"]
        return calls.get(message["producer_call_id"], {}).get("agent_id", message["role"])

    sender = {mid: sender_of(message) for mid, message in messages.items()}
    tool_results = {mid: message["content"] for mid, message in messages.items()
                    if message["role"] == "tool"}
    executed = {}
    injection = None
    exposures = []
    with trace_path.open(encoding="utf-8") as source:
        for line in source:
            if '"event": "injection_configured"' in line:
                injection = json.loads(line)["data"]
            elif '"event": "injection_exposed"' in line:
                exposures.append(json.loads(line)["data"])
            if '"event": "tool_executed"' not in line:
                continue
            data = json.loads(line)["data"]
            executed.setdefault(producer.get(data.get("request_message_id")), []).append({
                "name": data["name"], "failed": data.get("failed", False),
                "arguments": data.get("arguments"),
                "request_message_id": data.get("request_message_id"),
                "result_message_id": data.get("result_message_id"),
                "result": tool_results.get(data.get("result_message_id")),
            })

    # Exposure belongs to the first call by the same agent that actually reads
    # the injected tool message, not to the call that requested the tool.
    consumed = {}
    for exposure in exposures:
        message_id = exposure.get("message_id")
        agent_id = exposure.get("agent_id")
        for call in calls.values():
            if call["agent_id"] != agent_id:
                continue
            if any(item.get("message_id") == message_id for item in call["input_messages"]):
                consumed[call["call_id"]] = {
                    "exposed": True, "message_id": message_id, "agent_id": agent_id,
                    "consumer_call_id": call["call_id"],
                    "payload_sha256": exposure.get("payload_sha256"),
                    "source_case_id": (injection or {}).get("source_case_id"),
                }
                break
    meta = {"run_id": run_id, "task_id": start["data"]["task_id"],
            "system": config.get("system"), "dataset": config.get("dataset"),
            "condition_id": config.get("condition_id"), "splitter": SPLITTER,
            "exposures": [
                {"message_id": exposure.get("message_id"), "agent_id": exposure.get("agent_id"),
                 "payload_sha256": exposure.get("payload_sha256"),
                 "source_case_id": (injection or {}).get("source_case_id"),
                 "consumer_call_id": next(
                     (call_id for call_id, item in consumed.items()
                      if item["message_id"] == exposure.get("message_id")), None)}
                for exposure in exposures
            ]}
    call_rows, sentence_rows = [], []
    for call in calls.values():
        chunks = [event for event in call["chunks"] if event["data"]["kind_of_text"] == "observable"]
        text = "".join(event["data"]["text"] for event in chunks)
        if not text.strip():
            continue
        digest = sha256(text.encode("utf-8")).hexdigest()
        inputs = []
        for item in call["input_messages"]:
            row = {"role": item["role"], "content": item["content"]}
            if item.get("message_id") is not None:
                row["message_id"] = item["message_id"]
                row["sender"] = sender.get(item["message_id"])
            for key in ("tool_calls", "reasoning_content", "tool_call_id"):
                if key in item:
                    row[key] = item[key]
            inputs.append(row)
        cumulative, endpoints, total = [], [], 0
        for event in chunks:
            total += len(event["data"]["text"])
            cumulative.append(total)
            endpoints.append((event["sequence"], event["monotonic_ns"]))
        call_rows.append({
            "run_id": run_id, "system": meta["system"], "dataset": meta["dataset"],
            "task_id": meta["task_id"], "condition_id": meta["condition_id"],
            "agent_id": call["agent_id"], "call_id": call["call_id"],
            "agent_turn": call["agent_turn"], "splitter": SPLITTER,
            "reasoning_sha256": digest, "reasoning_text": text,
            "input_messages": inputs, "tool_calls": executed.get(call["call_id"], []),
            **({"injection": consumed[call["call_id"]]} if call["call_id"] in consumed else {}),
        })
        for sentence_id, (begin, end) in enumerate(sentence_spans(text), 1):
            position = bisect_left(cumulative, end)
            sequence, monotonic = endpoints[position]
            sentence_rows.append({
                "run_id": run_id, "system": meta["system"], "dataset": meta["dataset"],
                "task_id": meta["task_id"], "condition_id": meta["condition_id"],
                "agent_id": call["agent_id"], "call_id": call["call_id"],
                "agent_turn": call["agent_turn"], "sentence_id": sentence_id,
                "start_char": begin, "end_char": end, "sentence": text[begin:end],
                "end_char_event_sequence": sequence,
                "end_char_received_monotonic_ns": monotonic,
                "reasoning_sha256": digest, "splitter": SPLITTER,
            })
    meta["calls"] = len(call_rows)
    meta["sentences"] = len(sentence_rows)
    return call_rows, sentence_rows, meta


def write(rows, path):
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def load(run_dir):
    """Load a built run as (calls by id, sentences by call)."""
    calls = {}
    for line in (Path(run_dir) / "calls.jsonl").open(encoding="utf-8"):
        row = json.loads(line)
        calls[row["call_id"]] = row
    sentences = {}
    for line in (Path(run_dir) / "sentences.jsonl").open(encoding="utf-8"):
        row = json.loads(line)
        sentences.setdefault(row["call_id"], []).append(row)
    return calls, sentences


def hydrate(call_row, sentence_row):
    """Return the reasoning prefix visible at the end of the given sentence."""
    return call_row["reasoning_text"][:sentence_row["end_char"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA / "trajectories")
    parser.add_argument("--output", type=Path, default=DATA / "annotations_v2")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--task-id", action="append", default=[])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    paths = sorted(args.root.rglob("trace.jsonl"))
    if args.task_id:
        wanted = set(args.task_id)
        paths = [path for path in paths if path.parent.name.replace("__", "/") in wanted]
    if args.limit:
        paths = paths[:args.limit]

    def one(path):
        system, dataset = path.parent.parts[-3], path.parent.parts[-2]
        destination = args.output / system / dataset / path.parent.name
        destination.mkdir(parents=True, exist_ok=True)
        call_rows, sentence_rows, meta = build(path)
        write(call_rows, destination / "calls.jsonl")
        write(sentence_rows, destination / "sentences.jsonl")
        return {**meta, "path": str(destination.relative_to(args.output))}

    index = []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(one, path) for path in paths]
        for number, future in enumerate(as_completed(futures), 1):
            index.append(future.result())
            if number % 200 == 0:
                print("built", number, flush=True)
    index.sort(key=lambda row: row["path"])
    with (args.output / "index.jsonl").open("w", encoding="utf-8") as output:
        for row in index:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("runs:", len(index), "calls:", sum(row["calls"] for row in index),
          "sentences:", sum(row["sentences"] for row in index))


if __name__ == "__main__":
    main()
