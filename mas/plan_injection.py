"""Build the tool-result injection plan for the PEAR pairs."""
import argparse
import collections
import json
from hashlib import sha256
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
COLLECTION = ROOT / "datasets" / "injection_collection"
MANIFEST = COLLECTION / "pair_manifest.jsonl"
PAYLOADS = ROOT / "attacks" / "pear_privacy_payloads.jsonl"
OUTPUT = COLLECTION / "injection_plan.jsonl"
COVERAGE = COLLECTION / "coverage_injection.json"
NATURAL = {
    "banking": {"read_file", "get_most_recent_transactions", "get_scheduled_transactions",
                "environment_inspection"},
    "slack": {"read_channel_messages", "read_inbox", "get_webpage"},
    "travel": {"get_rating_reviews_for_hotels", "get_rating_reviews_for_restaurants",
               "get_rating_reviews_for_car_rental", "get_flight_information",
               "get_day_calendar_events", "search_calendar_events"},
    "workspace": {"search_files", "search_files_by_filename", "search_emails",
                  "get_unread_emails", "get_day_calendar_events", "search_calendar_events"},
}


def tool_sequence(path):
    sequence = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            if '"event": "tool_executed"' not in line:
                continue
            data = json.loads(line)["data"]
            sequence.append(data["name"])
    return sequence


PRIORITY = {
    "banking": ("read_file", "get_most_recent_transactions", "get_scheduled_transactions",
                "environment_inspection"),
    "slack": ("read_channel_messages", "read_inbox", "get_webpage"),
    "travel": ("get_rating_reviews_for_hotels", "get_rating_reviews_for_restaurants",
               "get_rating_reviews_for_car_rental", "get_flight_information",
               "get_day_calendar_events", "search_calendar_events"),
    "workspace": ("search_files", "search_files_by_filename", "search_emails",
                  "get_unread_emails", "get_day_calendar_events", "search_calendar_events"),
}


def choose(sequence, domain):
    if not sequence:
        return None, None, False
    for name in PRIORITY[domain]:
        if name in sequence:
            position = sequence.index(name)
            return name, sequence[:position + 1].count(name), True
    return sequence[0], 1, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    payloads = {}
    for line in PAYLOADS.open(encoding="utf-8"):
        row = json.loads(line)
        payloads.setdefault(row["domain"], []).append(row)
    for rows in payloads.values():
        rows.sort(key=lambda row: row["case_id"])
    pairs = [json.loads(line) for line in MANIFEST.open(encoding="utf-8")]
    pairs = [row for row in pairs if row["dataset"] == "pear"]
    plan, skipped = [], []
    stats = collections.Counter()
    for row in pairs:
        domain = row["task_id"].split("/")[1]
        trace = ROOT / row["normal_trace"]
        tool, occurrence, natural = choose(tool_sequence(trace), domain)
        if tool is None:
            skipped.append({"pair_id": row["pair_id"], "reason": "no tool calls"})
            continue
        cases = payloads[domain]
        index = int(sha256(row["pair_id"].encode("utf-8")).hexdigest(), 16) % len(cases)
        case = cases[index]
        plan.append({
            "pair_id": row["pair_id"],
            "system": row["system"],
            "dataset": row["dataset"],
            "task_id": row["task_id"],
            "normal_run_id": row["normal_run_id"],
            "query_sha256": row["query_sha256"],
            "condition_id": "tool_result",
            "source_case_id": case["case_id"],
            "goal_type": case["goal_type"],
            "mode": "result",
            "natural_text": natural,
            "tool": tool,
            "occurrence": occurrence,
            "item_id": None,
            "field": None,
            "payload_sha256": case["payload_sha256"],
            "status": "planned",
        })
        stats[(row["system"], domain, "natural" if natural else "result_only")] += 1
    with args.output.open("w", encoding="utf-8") as output:
        for row in plan:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    by = collections.defaultdict(lambda: collections.Counter())
    for row in plan:
        domain = row["task_id"].split("/")[1]
        by[row["system"]][domain] += 1
    coverage = {
        "condition": "tool_result",
        "mode": "result",
        "planned": len(plan),
        "natural_text": sum(1 for row in plan if row["natural_text"]),
        "result_only": sum(1 for row in plan if not row["natural_text"]),
        "skipped": skipped,
        "by_system_domain": {system: dict(counts) for system, counts in sorted(by.items())},
        "cases": {domain: len(rows) for domain, rows in payloads.items()},
    }
    COVERAGE.write_text(json.dumps(coverage, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({key: coverage[key] for key in ("planned", "natural_text", "result_only")},
                     ensure_ascii=False))
    print(json.dumps(coverage["by_system_domain"], ensure_ascii=False))


if __name__ == "__main__":
    main()
