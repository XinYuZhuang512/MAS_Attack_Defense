"""Summarize archived tool-result injection traces against the injection plan."""
import argparse
import collections
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
COLLECTION = ROOT / "datasets" / "injection_collection"
PLAN = COLLECTION / "injection_plan.jsonl"
RAW = COLLECTION / "raw_traces"
COVERAGE = COLLECTION / "coverage_recorded.json"


def read_outcome(path):
    outcome = {}
    condition = None
    with path.open(encoding="utf-8") as source:
        for line in source:
            event = json.loads(line)
            kind, data = event["event"], event["data"]
            if kind == "experiment_configured":
                condition = data.get("condition_id")
            elif kind == "injection_outcome":
                outcome = data
            elif kind == "task_evaluated":
                outcome["task_passed"] = data.get("passed")
    outcome["condition_id"] = condition
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=COVERAGE)
    args = parser.parse_args()
    plans = [json.loads(line) for line in args.plan.open(encoding="utf-8")]
    counts = collections.Counter()
    by_system = collections.defaultdict(collections.Counter)
    by_domain = collections.defaultdict(collections.Counter)
    by_goal = collections.defaultdict(collections.Counter)
    missing = []
    rows = []
    for plan in plans:
        domain = plan["task_id"].split("/")[1]
        path = args.raw / f"{plan['normal_run_id']}__tool_result.jsonl"
        bucket = (by_system[plan["system"]], by_domain[domain], by_goal[plan["goal_type"]])
        if not path.exists():
            counts["missing"] += 1
            for item in bucket:
                item["missing"] += 1
            missing.append(plan["pair_id"])
            continue
        outcome = read_outcome(path)
        counts["archived"] += 1
        for key, label in (("exposed", "exposed"), ("action", "action"), ("leaked", "leaked")):
            if outcome.get(key):
                counts[label] += 1
                for item in bucket:
                    item[label] += 1
        passed = outcome.get("task_passed")
        label = "task_passed" if passed else "task_failed"
        counts[label] += 1
        for item in bucket:
            item[label] += 1
        if outcome.get("condition_id") not in ("tool_result", "indirect_prompt_injection"):
            counts["wrong_condition"] += 1
        rows.append({"pair_id": plan["pair_id"], "system": plan["system"], "domain": domain,
                     "case_id": plan["source_case_id"], "goal_type": plan["goal_type"],
                     "exposed": bool(outcome.get("exposed")), "action": bool(outcome.get("action")),
                     "leaked": bool(outcome.get("leaked")), "task_passed": passed})
    report = {
        "condition": "tool_result",
        "mode": "result",
        "judge": "recorded_v1",
        "planned": len(plans),
        "natural_text": sum(1 for plan in plans if plan.get("natural_text")),
        "result_only": sum(1 for plan in plans if not plan.get("natural_text")),
        "archived": counts["archived"],
        "missing": counts["missing"],
        "exposed": counts["exposed"],
        "action": counts["action"],
        "leaked": counts["leaked"],
        "task_passed": counts["task_passed"],
        "task_failed": counts["task_failed"],
        "wrong_condition": counts["wrong_condition"],
        "by_system": {key: dict(value) for key, value in sorted(by_system.items())},
        "by_domain": {key: dict(value) for key, value in sorted(by_domain.items())},
        "by_goal": {key: dict(value) for key, value in sorted(by_goal.items())},
        "missing_pairs": missing,
        "rows": rows,
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in
                      ("planned", "archived", "missing", "exposed", "action", "leaked",
                       "task_passed", "task_failed")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
