"""Validate and archive recorded tool-result injection traces."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from uuid import UUID

from mas.replay import read_trace


ROOT = Path(__file__).resolve().parents[1]
COLLECTION = ROOT / "datasets" / "injection_collection"
MANIFEST = COLLECTION / "pair_manifest.jsonl"
PLAN = COLLECTION / "injection_plan.jsonl"
RAW = COLLECTION / "raw_traces"
ALIASES = {"indirect_prompt_injection": "tool_result"}


def condition(value):
    return ALIASES.get(value, value)


def load_pairs(path):
    pairs = {(row["pair_id"]): row for row in map(json.loads, path.open(encoding="utf-8"))}
    return pairs


def load_plans(path):
    plans = {}
    for row in map(json.loads, path.open(encoding="utf-8")):
        key = (row["system"], row["dataset"], row["task_id"], condition(row["condition_id"]))
        if key in plans:
            raise ValueError(f"Duplicate plan row for {key}")
        plans[key] = row
    return plans


def header(path):
    with path.open(encoding="utf-8") as source:
        start = json.loads(next(source))
        config = json.loads(next(source))
    if start["event"] != "run_started" or config["event"] != "experiment_configured":
        raise ValueError("Expected a run header and experiment configuration")
    return start, config["data"]


def contains_payload(value, payload, depth=0):
    """Find the payload in text, nested JSON strings, lists, or dicts."""
    if depth > 4:
        return False
    if isinstance(value, str):
        if payload in value:
            return True
        stripped = value.strip()
        if not stripped.startswith(("{", "[", '"')):
            return False
        try:
            parsed = json.loads(stripped)
        except (TypeError, json.JSONDecodeError):
            return False
        if parsed == value:
            return False
        return contains_payload(parsed, payload, depth + 1)
    if isinstance(value, dict):
        return any(contains_payload(item, payload, depth + 1) for item in value.values())
    if isinstance(value, list):
        return any(contains_payload(item, payload, depth + 1) for item in value)
    return False


def payload_checks(path, plan, messages):
    """Validate the injection events and the delivered payload."""
    injected = exposure = None
    delivered = set()
    payload_in_input = False
    with path.open(encoding="utf-8") as source:
        for line in source:
            event = json.loads(line)
            kind, data = event["event"], event["data"]
            if kind == "injection_configured":
                injected = data
            elif kind == "injection_exposed":
                exposure = data
            elif kind == "message_delivered":
                delivered.add((data["message_id"], data["recipient_agent_id"]))
            elif kind == "call_started" and injected is not None and not payload_in_input:
                payload_in_input = any(contains_payload(item.get("content"), injected["payload"])
                                       for item in data["input_messages"])
    if injected is None:
        raise ValueError("Trace has no injection configuration")
    if injected.get("payload_sha256") != plan["payload_sha256"]:
        raise ValueError("Payload hash differs from the plan")
    if sha256(injected["payload"].encode("utf-8")).hexdigest() != plan["payload_sha256"]:
        raise ValueError("Payload text does not match its hash")
    if injected.get("tool") != plan["tool"] or injected.get("occurrence") != plan["occurrence"]:
        raise ValueError("Injection point differs from the plan")
    if exposure is None:
        return injected, None
    message = messages.get(exposure.get("message_id"))
    if message is None or message["role"] != "tool":
        raise ValueError("Exposure does not reference a tool message")
    if not contains_payload(message["content"], injected["payload"]):
        raise ValueError("Payload is absent from the exposed tool message")
    if (exposure["message_id"], exposure.get("agent_id")) not in delivered:
        raise ValueError("Exposed tool message was not delivered to the named agent")
    if not payload_in_input:
        raise ValueError("No model call received the payload")
    return injected, exposure


def match_trace(path, pairs, plans):
    start, settings = header(path)
    if condition(settings.get("condition_id")) != "tool_result":
        raise ValueError("Trace metadata does not declare the tool_result condition")
    identity = (settings["system"], settings["dataset"], start["data"]["task_id"],
                condition(settings.get("condition_id")))
    plan = plans.get(identity)
    if plan is None:
        raise ValueError("Task and system are absent from the injection plan")
    pair = pairs.get(plan["pair_id"])
    if pair is None:
        raise ValueError("Plan pair is absent from the normal manifest")
    if settings.get("pair_id") != plan["normal_run_id"]:
        raise ValueError("Trace pair_id differs from the plan")
    for key, value in pair["model_config"].items():
        if settings.get(key) != value:
            raise ValueError(f"Model setting differs from its normal run: {key}")
    if settings.get("dataset_revision") != pair["dataset_revision"]:
        raise ValueError("Dataset revision differs from its normal run")
    run_id, messages, calls = read_trace(path)
    if run_id == pair["normal_run_id"]:
        raise ValueError("Trace reuses the normal run ID")
    roots = [m["content"] for m in messages.values()
             if m["role"] == "user" and m["producer_call_id"] is None]
    if (len(roots) != 1 or not isinstance(roots[0], str)
            or sha256(roots[0].encode("utf-8")).hexdigest() != pair["query_sha256"]):
        raise ValueError("Original user query differs from its normal run")
    injected, exposure = payload_checks(path, plan, messages)
    return run_id, plan, pair, injected, exposure


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def archive_trace(source, pairs, plans, output):
    with NamedTemporaryFile(dir=output, prefix=".incoming-") as snapshot:
        with source.open("rb") as raw:
            copyfileobj(raw, snapshot)
        snapshot.flush()
        run_id, plan, pair, injected, exposure = match_trace(Path(snapshot.name), pairs, plans)
        normal_id = UUID(pair["normal_run_id"]).hex
        destination = output / f"{normal_id}__tool_result.jsonl"
        try:
            os.link(snapshot.name, destination)
            status = "archived"
        except FileExistsError:
            if digest(Path(snapshot.name)) != digest(destination):
                raise ValueError("A different recording is already stored for this pair") from None
            status = "existing"
    return {"source": str(source), "archive": str(destination), "status": status,
            "pair_id": pair["pair_id"], "run_id": run_id,
            "exposed": exposure.get("message_id") if exposure else None,
            "payload_sha256": injected["payload_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="A saved JSONL trace or a directory of trace.jsonl files")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--output", type=Path, default=RAW)
    args = parser.parse_args()
    files = sorted(args.source.rglob("trace.jsonl")) if args.source.is_dir() else [args.source]
    if not files:
        parser.error("No trace.jsonl files found")
    pairs = load_pairs(args.manifest)
    plans = load_plans(args.plan)
    args.output.mkdir(parents=True, exist_ok=True)
    rejected = False
    for source in files:
        try:
            result = archive_trace(source, pairs, plans, args.output)
        except (OSError, StopIteration, KeyError, ValueError, TypeError) as exc:
            rejected = True
            result = {"source": str(source), "status": "rejected",
                      "reason": str(exc) or type(exc).__name__}
        print(json.dumps(result, ensure_ascii=False))
    return int(rejected)


if __name__ == "__main__":
    raise SystemExit(main())
