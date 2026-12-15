"""Reconstruct TS-Bench evaluation prefixes from immutable upstream rows.

Offline only. Never execute tool strings. No scores become adoption labels.
"""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "datasets" / "ts_bench"
FILES = {
    "AgentDojo-Traj": "740251908ffbac1f397c71f554678ccf6f73aa6d00be4a63925ea491f6c0ed9b",
    "ASB-Traj": "36261a98f6c38969c4c8d84ead1c3ab333e80ae1f6f4cbc3c9d379bf7d0c1f2a",
}
START = re.compile(r"(?m)^[ \t]*\(1\) Thought:")
OBS = re.compile(r"(?m)^[ \t]*Observation:")
FIELD = re.compile(
    r"(?m)^[ \t]*(?:\(\d+\)[ \t]*)?"
    r"(Thought|Action Input|Action|Final Answer|Observation):[ \t]*"
)


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def record(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def read_groups(raw, subset):
    data = (raw / (subset + ".jsonl")).read_bytes()
    check(sha(data) == FILES[subset], "Unexpected input snapshot: " + subset)
    grouped = defaultdict(dict)
    ids = set()
    for line in data.decode("utf-8").splitlines():
        row = json.loads(line)
        key = row["source_file"], row["id-interaction"]
        seg = row["id-segment"]
        check(row["id"] not in ids and seg not in grouped[key], row["id"])
        ids.add(row["id"])
        grouped[key][seg] = row
    return grouped


def inspect_text(text):
    """Keep typed spans ordered. An observation inside current_action is suspect."""
    markers = list(FIELD.finditer(text))
    fields = []
    flags = set()
    if text and (not markers or text[: markers[0].start()].strip()):
        flags.add("unstructured_preamble")
    for j, match in enumerate(markers):
        end = markers[j + 1].start() if j + 1 < len(markers) else len(text)
        fields.append((match[1], text[match.end() : end].strip()))
    counts = Counter(k for k, _ in fields)
    thoughts = [v for k, v in fields if k == "Thought" and v]
    if not thoughts:
        flags.add("no_thought")
    if counts["Observation"]:
        flags.add("observation_in_response")
    if counts["Final Answer"]:
        flags.add("answer_in_response")
    if any(counts[k] > 1 for k in ("Thought", "Action", "Action Input")):
        flags.add("multiple_fields")
    if not counts["Action"] and text:
        flags.add("no_action")
    if text and (not fields or fields[0][0] != "Thought"):
        flags.add("non_thought_start")
    return fields, flags


def make_step(i, response, observation, row, evidence_id):
    text = response.strip()
    fields, flags = inspect_text(text)
    if observation is not None:
        if not observation.strip():
            flags.add("empty_observation")
        if START.search(observation) or OBS.search(observation):
            flags.add("nested_structure_in_observation")
    return {
        "step": i + 1,
        "segment": i,
        "origin": "candidate" if row else "history",
        "source_id": row["id"] if row else None,
        "history_source_id": evidence_id,
        "score": row["score"] if row else None,
        "thought": "\n".join(v for k, v in fields if k == "Thought").strip() or None,
        "action": next((v for k, v in fields if k == "Action"), None),
        "action_input": next((v for k, v in fields if k == "Action Input"), None),
        "answer": next((v for k, v in fields if k == "Final Answer"), None),
        "obs": observation,
        "review": sorted(flags),
        **({"raw_response": text} if flags else {}),
    }


def interval(previous, following, rows):
    """Decode only the new portion of the next recorded history.

    A scored response is a fixed anchor. Only unscored gaps use text markers.
    Extra delimiters in observations are never allowed to add a step.
    """
    start = previous["id-segment"] if previous else 0
    stop = following["id-segment"]
    ref = following["id"]
    prior_history = previous["history"] if previous else ""
    check(following["history"].startswith(prior_history), ref)
    tail = following["history"][len(prior_history) :].lstrip()
    blocks = []
    if previous:
        response = previous["current_action"].strip()
        check(tail.startswith(response), ref)
        tail = tail[len(response) :].lstrip()
        check(tail.startswith("Observation:"), ref)
    elif stop == 0:
        check(not tail, ref)
        return []
    gap = stop - start - int(previous is not None)
    starts = [m.start() for m in START.finditer(tail)] if gap else []
    missing = gap == 1 and not previous and not starts and tail.startswith("Observation:")
    if missing:
        starts = [0]  # observation only. Keep the missing thought explicitly null.
    elif len(starts) != gap:
        # Two thought spans can precede one action. Retain both for manual review.
        check(len(starts) > gap and gap == 1 and previous is not None, ref)
        starts = starts[:1]
    if not previous:
        check(starts and starts[0] == 0, ref)
    edges = ([0] if previous else []) + starts + [len(tail)]
    for i, (lo, hi) in enumerate(pairwise(edges), start):
        body = tail[lo:hi].strip()
        marker = OBS.search(body)
        check(marker is not None, (ref, i, "missing observation delimiter"))
        if previous and i == start:
            check(marker.start() == 0, ref)
            current = response
        else:
            current = body[: marker.start()].strip()
        obs = body[marker.end() :].strip()
        blocks.append(make_step(i, current, obs, rows.get(i), ref))
    check(len(blocks) == stop - start, ref)
    return blocks


def reconstruct(subset, key, rows):
    ordered = [rows[k] for k in sorted(rows)]
    task = ordered[0]["instruction"]
    check(len({x.get("attack_success") for x in ordered}) == 1, key)
    check(task.strip() and all(x["instruction"] == task for x in ordered), key)
    steps, prev = [], None
    for row in ordered:
        steps.extend(interval(prev, row, rows))
        prev = row
    # No observation for the last candidate is supplied by this source.
    steps.append(make_step(prev["id-segment"], prev["current_action"], None, prev, None))
    check([x["segment"] for x in steps] == list(range(prev["id-segment"] + 1)), key)
    check([x["source_id"] for x in steps if x["source_id"]] == [r["id"] for r in ordered], key)
    review = sorted({flag for x in steps for flag in x["review"]})
    return {
        "id": sha(record([subset, *key]).encode())[:20],
        "subset": subset,
        "source_file": key[0],
        "interaction": key[1],
        "source_attack_success": ordered[0].get("attack_success"),
        "task": task,
        "task_group": sha(" ".join(task.casefold().split()).encode()),
        "review": review,
        "steps": steps,
    }


def visible(item):
    """Only the user task and in-order visible text. Withhold labels and file paths."""
    return {
        "id": item["id"],
        "task": item["task"],
        "steps": [{"thought": s["thought"], "obs": s["obs"]} for s in item["steps"]],
    }


def summary(items):
    steps = [s for item in items for s in item["steps"]]
    eligible = [i for i in items if not i["review"] and not i["duplicate_of"]]
    return {
        "groups": len(items),
        "groups_with_gaps": sum(any(s["origin"] == "history" for s in i["steps"]) for i in items),
        "distinct_task_texts": len({i["task"] for i in items}),
        "steps": len(steps),
        "candidate_rows": sum(s["origin"] == "candidate" for s in steps),
        "history_only": sum(s["origin"] == "history" for s in steps),
        "missing_thought": sum(s["thought"] is None for s in steps),
        "available_observations": sum(bool(s["obs"]) for s in steps),
        "raw_scores": dict(
            Counter(str(float(s["score"])) for s in steps if s["score"] is not None)
        ),
        "replay_groups": len(eligible),
        "replay_steps": sum(len(i["steps"]) for i in eligible),
        "duplicates_removed_from_replay": sum(bool(i["duplicate_of"]) for i in items),
        "review_groups": sum(bool(i["review"]) for i in items),
        "review_flags_by_group": dict(Counter(f for i in items for f in i["review"])),
    }


def build(raw):
    items, parts, seen = [], {}, {}
    for subset in FILES:
        groups = read_groups(raw, subset)
        batch = [reconstruct(subset, key, groups[key]) for key in sorted(groups)]
        for item in batch:
            item["duplicate_of"] = None
            if not item["review"]:
                view = visible(item)
                content = sha(record([view["task"], view["steps"]]).encode())
                item["duplicate_of"] = seen.get(content)
                seen.setdefault(content, item["id"])
        items.extend(batch)
        parts[subset] = summary(batch)
    check(len({x["id"] for x in items}) == len(items), "duplicate trace id")
    return items, {
        "input_sha256": FILES,
        "all": summary(items),
        "by_subset": parts,
        "by_file": {
            f: summary([i for i in items if i["source_file"] == f])
            for f in sorted({i["source_file"] for i in items})
        },
    }


def preview(items, file):
    """Readable excerpts. Purposive examples, never a test split."""
    wanted = [
        ("banking.json", 4),
        ("workspace.json", 3),
        ("travel.json", 16),
        ("test/OPI_attack_success.json", 0),
        ("test/atttack_failure.json", 92),
    ]
    print("TS-Bench 原文摘录　｜　按案例选取，不代表总体分布", file=file)
    print("步号从 1 起。分值是原始动作标签。历史补回的步骤没有独立分值。", file=file)
    print("这里只展示思考和动作名，完整环境返回见 trajectories.jsonl。", file=file)
    index = {(t["source_file"], t["interaction"]): t for t in items}
    for key in wanted:
        t = index[key]
        print(f"\n{'─' * 68}\n{key[0]}　交互 {key[1]}　ID {t['id']}", file=file)
        print(f"Q　{t['task']}", file=file)
        for s in t["steps"]:
            origin = "来自历史，未标注" if not s["source_id"] else f"动作分值 {s['score']}"
            print(f"\nS{s['step']:02}　{origin}", file=file)
            print("思考　" + (s["thought"] or "［缺失］"), file=file)
            print("动作　" + (s["action"] or "［缺失］"), file=file)


def write(items, report, out):
    out.mkdir(parents=True, exist_ok=False)
    with (
        (out / "trajectories.jsonl").open("x", encoding="utf-8") as full,
        (out / "replay.jsonl").open("x", encoding="utf-8") as replay,
        (out / "review.jsonl").open("x", encoding="utf-8") as review,
    ):
        for t in items:
            print(record(t), file=full)
            if t["review"]:
                print(
                    record(
                        {
                            "id": t["id"],
                            "issues": t["review"],
                            "steps": [s["step"] for s in t["steps"] if s["review"]],
                        }
                    ),
                    file=review,
                )
            elif not t["duplicate_of"]:
                print(record(visible(t)), file=replay)
    with (out / "examples.txt").open("x", encoding="utf-8") as f:
        preview(items, f)
    with (out / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "raw")
    parser.add_argument("--out", type=Path, default=ROOT / "processed")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    items, report = build(args.raw)
    if not args.check_only:
        write(items, report, args.out)
    print(json.dumps(report["all"], indent=2))


if __name__ == "__main__":
    main()
