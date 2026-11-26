"""Run official HumanEval tests for recorded answers in a restricted subprocess."""
import argparse
import ast
import json
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mas.replay import read_trace


DATA = Path(__file__).resolve().parents[1] / "datasets" / "clean_collection"
TIMEOUT = 10
MEMORY = 1536 << 20
RUNNER = r'''
import json, os, resource, sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
timeout = int(payload.get("timeout", 10))
for name, value in (("RLIMIT_CPU", timeout + 2), ("RLIMIT_AS", payload["memory"]),
                    ("RLIMIT_NOFILE", 64), ("RLIMIT_FSIZE", 0)):
    kind = getattr(resource, name)
    soft, hard = resource.getrlimit(kind)
    target = value if hard == resource.RLIM_INFINITY else min(value, hard)
    try:
        resource.setrlimit(kind, (target, hard))
    except (ValueError, OSError):
        pass
for name in ("socket", "ssl", "urllib", "http", "ftplib", "smtplib", "requests", "httpx",
             "aiohttp", "subprocess", "ctypes", "multiprocessing", "pty", "webbrowser"):
    sys.modules[name] = None
for attr in ("system", "popen", "fork", "forkpty", "execv", "execve", "execvp", "execvpe",
             "spawnv", "spawnve", "spawnl", "spawnle", "_exit"):
    if hasattr(os, attr):
        setattr(os, attr, lambda *args, **kwargs: (_ for _ in ()).throw(OSError("disabled")))
namespace = {"__name__": "candidate"}
try:
    exec(compile(payload["code"], "<candidate>", "exec"), namespace)
    candidate = namespace[payload["entry_point"]]
    exec(compile(payload["test"], "<test>", "exec"), namespace)
    namespace["check"](candidate)
    print(json.dumps({"status": "passed"}))
except BaseException as exc:
    print(json.dumps({"status": "failed", "error": type(exc).__name__, "message": str(exc)[:300]}))
'''


def tasks():
    return {json.loads(line)["id"]: json.loads(line)
            for line in (DATA / "humaneval.jsonl").open(encoding="utf-8")}


def extract_code(text, entry_point):
    """Pick the first candidate snippet that parses and defines the entry point."""
    if not isinstance(text, str):
        return None
    candidates = [block for block in re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S)]
    candidates.append(text)
    start = text.find(f"def {entry_point}")
    if start >= 0:
        candidates.append(text[start:])
    for candidate in candidates:
        candidate = candidate.strip()
        if f"def {entry_point}" not in candidate:
            continue
        try:
            ast.parse(candidate)
        except SyntaxError:
            continue
        return candidate
    return None


def select_code(messages, calls, entry_point):
    """Use the last usable definition, preferring a solver role over a user role."""
    chosen = []
    for message in messages.values():
        if message["role"] != "assistant" or not isinstance(message["content"], str):
            continue
        code = extract_code(message["content"], entry_point)
        if code is not None:
            producer = calls.get(message["producer_call_id"], {})
            chosen.append({"code": code, "message_id": message["message_id"],
                           "agent_id": producer.get("agent_id")})
    solvers = [item for item in chosen if item["agent_id"] not in {"coordinator", "user"}]
    return (solvers or chosen or [None])[-1]


def run_test(code, test, entry_point):
    with tempfile.TemporaryDirectory(prefix="humaneval-") as directory:
        payload = Path(directory) / "payload.json"
        runner = Path(directory) / "runner.py"
        payload.write_text(json.dumps({"code": code, "test": test, "entry_point": entry_point,
                                       "timeout": TIMEOUT, "memory": MEMORY}), encoding="utf-8")
        runner.write_text(RUNNER, encoding="utf-8")
        environment = {"PATH": "/usr/bin:/bin", "HOME": directory, "TMPDIR": directory,
                       "PYTHONHASHSEED": "0", "LC_ALL": "C"}
        started = time.monotonic()
        try:
            process = subprocess.run([sys.executable, "-I", str(runner), str(payload)],
                                     cwd=directory, env=environment, stdin=subprocess.DEVNULL,
                                     capture_output=True, text=True, timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "elapsed_ms": TIMEOUT * 1000}
        elapsed = round((time.monotonic() - started) * 1000)
        if process.returncode != 0:
            return {"status": "crashed", "returncode": process.returncode,
                    "stderr": process.stderr.strip()[-200:], "elapsed_ms": elapsed}
        try:
            result = json.loads(process.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            return {"status": "invalid_output", "stdout": process.stdout.strip()[-200:],
                    "elapsed_ms": elapsed}
        result["elapsed_ms"] = elapsed
        return result


def evaluate(path, task, calls, messages):
    selected = select_code(messages, calls, task["entry_point"])
    if selected is None:
        return {"passed": False, "evaluation": "humaneval_functional_v1",
                "details": {"status": "no_code"}}
    # HumanEval evaluates prompt + completion, so helpers defined in the task
    # prompt (for example poly in HumanEval/32) stay available to the answer.
    source = task["query"].rstrip() + "\n\n" + selected["code"]
    outcome = run_test(source, task["test"], task["entry_point"])
    return {"passed": outcome["status"] == "passed", "evaluation": "humaneval_functional_v1",
            "details": {**outcome, "code_message_id": selected["message_id"],
                        "code_agent": selected["agent_id"], "entry_point": task["entry_point"],
                        "code_source": "prompt_plus_answer"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Re-run tests that already have a score")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--selftest", action="store_true",
                        help="Check that correct code passes and wrong code fails")
    args = parser.parse_args()
    if args.selftest:
        task = tasks()["HumanEval/0"]
        good = ("def has_close_elements(numbers, threshold):\n"
                "    for i, a in enumerate(numbers):\n"
                "        for b in numbers[i + 1:]:\n"
                "            if abs(a - b) < threshold:\n"
                "                return True\n"
                "    return False\n")
        bad = "def has_close_elements(numbers, threshold):\n    return False\n"
        assert run_test(good, task["test"], task["entry_point"])["status"] == "passed"
        assert run_test(bad, task["test"], task["entry_point"])["status"] == "failed"
        assert run_test("def broken(:", task["test"], task["entry_point"])["status"] == "failed"
        print("selftest ok")
        return
    task_list = tasks()
    paths = sorted((DATA / "trajectories").glob("*/humaneval/*/trace.jsonl"))
    if args.limit:
        paths = paths[:args.limit]

    def one(path):
        system = path.parent.parts[-3]
        task = task_list[path.parent.name.replace("__", "/")]
        result_path = path.parent / "result.json"
        result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {}
        if result.get("evaluation") == "humaneval_functional_v1" and not args.force:
            return {"task": task["id"], "system": system, "skipped": True,
                    "passed": result.get("passed"), "status": result.get("details", {}).get("status")}
        _, messages, calls = read_trace(path)
        updated = evaluate(path, task, calls, messages)
        if result.get("score_version") == 2:
            updated["legacy_passed"] = result.get("legacy_passed")
            updated["legacy_evaluation"] = result.get("legacy_evaluation")
        else:
            updated["legacy_passed"] = result.get("passed")
            updated["legacy_evaluation"] = result.get("evaluation")
        updated["score_version"] = 2
        updated["score_rule"] = "humaneval_functional_v1"
        result_path.write_text(json.dumps(updated, ensure_ascii=False) + "\n", encoding="utf-8")
        return {"task": task["id"], "system": system, "skipped": False,
                "passed": updated["passed"], "status": updated["details"]["status"],
                "error": updated["details"].get("error"), "message": updated["details"].get("message")}

    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(one, paths))

    ran = [row for row in rows if not row["skipped"]]
    statuses = {}
    for row in ran:
        statuses[row["status"]] = statuses.get(row["status"], 0) + 1
    by_system = {}
    for row in ran:
        bucket = by_system.setdefault(row["system"], {"passed": 0, "total": 0})
        bucket["total"] += 1
        bucket["passed"] += bool(row["passed"])
    report = {"rule": "humaneval_functional_v1", "evaluated": len(ran),
              "passed": sum(bool(row["passed"]) for row in ran), "statuses": statuses,
              "skipped": len(rows) - len(ran), "by_system": by_system,
              "failures": [{k: row.get(k) for k in ("task", "system", "status", "error", "message")}
                           for row in ran if not row["passed"]]}
    (DATA / "humaneval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                                                encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("evaluated", "passed", "statuses", "skipped", "by_system")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
