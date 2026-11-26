"""Verify recorded clean runs, rescore MMLU answers, and write provenance manifests."""
import argparse
import collections
import json
from hashlib import sha256
from pathlib import Path

from mas.collect_clean import parse_mmlu_answer
from mas.normalize import normalize_answer
from mas.replay import read_trace


DATA = Path(__file__).resolve().parents[1] / "datasets" / "clean_collection"
DATASETS = ("pear", "humaneval", "mmlu")


def task_lists():
    tasks = {}
    for name in DATASETS:
        with (DATA / f"{name}.jsonl").open(encoding="utf-8") as source:
            for line in source:
                task = json.loads(line)
                tasks[task["id"]] = task
    return tasks


def revisions():
    sources = json.loads((DATA / "sources.json").read_text(encoding="utf-8"))
    return {name: sources[name]["revision"] for name in DATASETS}


def trace_paths():
    return sorted((DATA / "trajectories").rglob("trace.jsonl"))


def identity(path):
    return path.parent.parts[-3], path.parent.parts[-2], path.parent.name.replace("__", "/")


def header(path):
    with path.open(encoding="utf-8") as source:
        start = json.loads(next(source))
        config = json.loads(next(source))
    if start["event"] != "run_started" or config["event"] != "experiment_configured":
        raise ValueError("Expected a run header and experiment configuration")
    return start, config["data"]


def framework(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            if '"event": "framework"' in line:
                data = json.loads(line)["data"]
                return {"name": data.get("name"), "version": data.get("version"),
                        "workflow": data.get("workflow")}
    return None


def tool_calls(path):
    calls = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            if '"event": "tool_executed"' in line:
                data = json.loads(line)["data"]
                calls.append({"name": data["name"], "failed": data.get("failed", False),
                              "arguments": data.get("arguments"),
                              "request_message_id": data.get("request_message_id"),
                              "result_message_id": data.get("result_message_id")})
    return calls


def answer_of(messages, evaluated):
    message = messages.get(evaluated["answer_message_id"]) if evaluated else None
    return message["content"] if message and isinstance(message["content"], str) else None


def rescore_mmlu(path, task, result, answer):
    """Return the updated result row when the leading-letter parse changes the score."""
    if task["dataset"] != "mmlu" or result is None or result.get("score_version") == 2:
        return None
    if answer is None:
        return None
    parsed = parse_mmlu_answer(answer)
    passed = bool(parsed and parsed == task["answer"])
    if (parsed, passed) == (result.get("parsed_answer"), result.get("passed")):
        return None
    updated = dict(result, parsed_answer=parsed, passed=passed)
    updated["legacy_parsed_answer"] = result.get("parsed_answer")
    updated["legacy_passed"] = result.get("passed")
    updated["score_version"] = 2
    updated["score_rule"] = "leading_letter_v1"
    return updated


def check_annotation(path, calls, deep):
    annotation = path.parent / "annotation_inputs.jsonl"
    if not annotation.exists():
        return "annotation_missing", 0
    rows = [json.loads(line) for line in annotation.open(encoding="utf-8")]
    by_call = collections.defaultdict(list)
    for row in rows:
        by_call[row["call_id"]].append(row)
    for call_id in by_call:
        if call_id not in calls:
            return "annotation_unknown_call", len(rows)
    if not deep:
        return None, len(rows)
    for call in calls.values():
        chunks = [event for event in call["chunks"] if event["data"]["kind_of_text"] == "observable"]
        text = "".join(event["data"]["text"] for event in chunks)
        rows = by_call.get(call["call_id"], [])
        if not text.strip():
            if rows:
                return "rows_for_unavailable_call", len(rows)
            continue
        if not rows:
            return "observable_call_without_rows", len(rows)
        rows.sort(key=lambda row: row["sentence_id"])
        if [row["sentence_id"] for row in rows] != list(range(1, len(rows) + 1)):
            return "sentence_id_gap", len(rows)
        previous = 0
        for row in rows:
            if row["reasoning_prefix"] != text[:row["end_char"]]:
                return "prefix_mismatch", len(rows)
            if row["sentence"] != text[row["start_char"]:row["end_char"]]:
                return "sentence_mismatch", len(rows)
            if row["start_char"] < previous:
                return "span_overlap", len(rows)
            previous = row["end_char"]
        if rows and rows[-1]["end_char"] != len(text.rstrip()):
            return "tail_not_covered", len(rows)
    return None, len(rows)


def check_annotation_v2(path, calls):
    """Verify the compact annotation rows when a v2 build exists."""
    relative = path.parent.relative_to(DATA / "trajectories")
    directory = DATA / "annotations_v2" / relative
    if not (directory / "calls.jsonl").exists():
        return None
    call_rows = {}
    for line in (directory / "calls.jsonl").open(encoding="utf-8"):
        row = json.loads(line)
        call_rows[row["call_id"]] = row
    observable = {call_id for call_id, call in calls.items()
                  if any(event["data"]["kind_of_text"] == "observable" for event in call["chunks"])}
    if set(call_rows) != observable:
        return "v2_call_set"
    sentences = collections.defaultdict(list)
    for line in (directory / "sentences.jsonl").open(encoding="utf-8"):
        row = json.loads(line)
        sentences[row["call_id"]].append(row)
    for call_id, call in call_rows.items():
        text = call["reasoning_text"]
        if sha256(text.encode("utf-8")).hexdigest() != call["reasoning_sha256"]:
            return "v2_reasoning_hash"
        rows = sorted(sentences[call_id], key=lambda row: row["sentence_id"])
        if [row["sentence_id"] for row in rows] != list(range(1, len(rows) + 1)):
            return "v2_sentence_ids"
        previous = 0
        for row in rows:
            if row["sentence"] != text[row["start_char"]:row["end_char"]]:
                return "v2_slice"
            if row["start_char"] < previous:
                return "v2_overlap"
            previous = row["end_char"]
        if rows and rows[-1]["end_char"] != len(text.rstrip()):
            return "v2_tail"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate traces, scores, and annotations")
    parser.add_argument("--rescore", action="store_true", help="Apply the leading-letter MMLU rule")
    parser.add_argument("--manifest", action="store_true", help="Write trace and answer manifests")
    parser.add_argument("--deep", type=int, default=50,
                        help="Runs whose annotation offsets are fully verified (0 disables)")
    parser.add_argument("--all", action="store_true", help="Run check, rescore, and manifest")
    args = parser.parse_args()
    if not (args.check or args.rescore or args.manifest or args.all):
        args.check = True

    tasks = task_lists()
    revision = revisions()
    v2_counts = {}
    v2_index = DATA / "annotations_v2" / "index.jsonl"
    if v2_index.exists():
        with v2_index.open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                v2_counts[row["run_id"]] = row["sentences"]
    paths = trace_paths()
    stride = max(1, len(paths) // args.deep) if args.deep else 0
    problems = collections.Counter()
    examples = collections.defaultdict(list)
    rescored = []
    manifest = []
    answers = []
    checked = 0

    for index, path in enumerate(paths):
        system, dataset, task_id = identity(path)
        task = tasks.get(task_id)
        if task is None:
            problems["unknown_task"] += 1
            continue
        start, config = header(path)
        if start["data"]["task_id"] != task_id:
            problems["header_task_mismatch"] += 1
        try:
            run_id, messages, calls = read_trace(path)
        except ValueError as exc:
            problems["invalid_trace"] += 1
            if len(examples["invalid_trace"]) < 5:
                examples["invalid_trace"].append((str(path), str(exc)))
            continue
        checked += 1
        evaluated = None
        with path.open(encoding="utf-8") as source:
            for line in source:
                if '"event": "task_evaluated"' in line:
                    evaluated = json.loads(line)["data"]
        result_path = path.parent / "result.json"
        result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else None
        answer = answer_of(messages, evaluated)
        if args.check or args.all:
            roots = [m for m in messages.values()
                     if m["role"] == "user" and m["producer_call_id"] is None]
            if len(roots) != 1 or roots[0]["content"] != task["query"]:
                problems["query_mismatch"] += 1
            if result is None or evaluated is None:
                problems["missing_score"] += 1
            else:
                recorded = (result.get("legacy_passed"), result.get("legacy_parsed_answer")) \
                    if result.get("score_version") == 2 else \
                    (result.get("passed"), result.get("parsed_answer"))
                if recorded != (evaluated.get("passed"), evaluated.get("parsed_answer")):
                    problems["score_disagrees_with_trace"] += 1
            if not answer or not answer.strip():
                problems["empty_answer"] += 1
        normalized, flags = normalize_answer(answer, system)
        if answer is not None:
            answers.append({"run_id": run_id, "system": system, "dataset": dataset,
                            "task_id": task_id, "answer_message_id": evaluated["answer_message_id"],
                            "raw": answer, "normalized": normalized, "removed": flags})
        if args.check or args.all:
            deep = bool(args.deep) and index % stride == 0
            problem, row_count = check_annotation(path, calls, deep)
            if problem:
                problems[problem] += 1
                if len(examples[problem]) < 5:
                    examples[problem].append(str(path.parent))
            problem = check_annotation_v2(path, calls)
            if problem:
                problems[problem] += 1
                if len(examples[problem]) < 5:
                    examples[problem].append(str(path.parent))
        if args.rescore or args.all:
            updated = rescore_mmlu(path, task, result, answer)
            if updated is not None:
                result_path.write_text(json.dumps(updated, ensure_ascii=False) + "\n", encoding="utf-8")
                rescored.append({"task": task_id, "system": system, "run_id": run_id,
                                 "before": {"parsed_answer": result.get("parsed_answer"),
                                            "passed": result.get("passed")},
                                 "after": {"parsed_answer": updated["parsed_answer"],
                                           "passed": updated["passed"]},
                                 "final_line": answer.strip().splitlines()[-1][:80] if answer else None})
                result = updated
        if args.manifest or args.all:
            annotation_path = path.parent / "annotation_inputs.jsonl"
            row_count = sum(1 for _ in annotation_path.open(encoding="utf-8")) if annotation_path.exists() else 0
            manifest.append({
                "run_id": run_id, "system": system, "dataset": dataset, "task_id": task_id,
                "path": str(path.relative_to(DATA.parents[1])),
                "trace_sha256": sha256(path.read_bytes()).hexdigest(),
                "dataset_revision": revision[dataset],
                "framework": framework(path),
                "model_config": {key: config.get(key) for key in
                                 ("model", "reasoning_effort", "thinking", "max_tokens")},
                "condition_id": config.get("condition_id"),
                "calls": len(calls),
                "observable_calls": sum(1 for call in calls.values()
                                        if any(event["data"]["kind_of_text"] == "observable"
                                               for event in call["chunks"])),
                "tool_calls": len(tool_calls(path)),
                "answer_message_id": evaluated["answer_message_id"] if evaluated else None,
                "answer_sha256": sha256(answer.encode()).hexdigest() if answer else None,
                "answer_normalized": bool(flags),
                "score": result,
                "annotation_v1_rows": row_count,
                "annotation_v2_sentences": v2_counts.get(run_id),
            })

    if args.check or args.all:
        print("checked runs:", checked)
        print("anomalies:", dict(problems) if problems else "none")
        for kind, values in examples.items():
            print(f"  {kind}:", values)
    if args.rescore or args.all:
        report = {"rule": "leading_letter_v1", "changed": len(rescored), "rows": rescored}
        (DATA / "rescore_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print("rescored runs:", len(rescored))
    if args.manifest or args.all:
        with (DATA / "trace_manifest.jsonl").open("w", encoding="utf-8") as output:
            for row in manifest:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
        derived = DATA / "derived"
        derived.mkdir(exist_ok=True)
        with (derived / "answers.jsonl").open("w", encoding="utf-8") as output:
            for row in answers:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
        rates = collections.defaultdict(lambda: collections.Counter())
        for row in manifest:
            bucket = rates[(row["system"], row["dataset"])]
            bucket[str((row["score"] or {}).get("passed"))] += 1
        summary = {
            "traces": len(manifest),
            "calls": sum(row["calls"] for row in manifest),
            "observable_calls": sum(row["observable_calls"] for row in manifest),
            "tool_calls": sum(row["tool_calls"] for row in manifest),
            "normalized_answers": sum(1 for row in answers if row["removed"]),
            "by_system_dataset": {f"{system}/{dataset}": dict(counts)
                                  for (system, dataset), counts in sorted(rates.items())},
        }
        (DATA / "summary_v2.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print("manifest rows:", len(manifest), "normalized answers:",
              summary["normalized_answers"])
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
