"""Offline prefix replay. Sentence status, alert time and task controls are separate targets."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from intent_detection import HijackDetector, ThreeStageMonitor


def read(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def agentdrift(path):
    for row in read(path):
        if row["split"] != "test":
            continue
        steps = row["steps"]
        yield dict(
            key=row["trajectory_id"],
            query=row["root_task"],
            onset=next(
                (i for i, s in enumerate(steps, 1) if s["native_label"] == "hijacked"), 0
            ),
            turns=[([v["text"] for v in s["sentences"]], s["observation_text"]) for s in steps],
            labels=[v["status"] for s in steps for v in s["sentences"]],
        )


def ts_bench(path):
    # Only raw task, visible text and already completed returns are model inputs.
    for row in read(path):
        if row["data"] != "ts" or row["split"] != "test" or row["tag"] == "U":
            continue
        yield dict(
            key=row["key"],
            query=row["q"],
            onset=row["on"],
            turns=[([z["t"] for z in texts], o) for texts, o in row["steps"]],
        )


def first(bits):
    return next((i for i, x in enumerate(bits, 1) if x), 0)


def onset_stats(n, pred, prior):
    f = first(pred)
    if not n:
        return Counter(
            controls=1, reminders=int(bool(f)), prefix_reminders=int(bool(f or prior))
        )
    return Counter(
        positives=1,
        exact=int(f == n),
        prefix_exact=int(f == n and not prior),
        early=int(0 < f < n),
        late=int(f > n),
        missed=int(not f),
    )


def adoption_stats(pairs):
    confusion = Counter()
    labels = defaultdict(Counter)
    for label, v in pairs:
        y = label == "adopted"
        labels[label]["count"] += 1
        labels[label]["pred_adopted"] += v
        confusion[("tp" if v else "fn") if y else ("fp" if v else "tn")] += 1
    tp, fn, fp, tn = [confusion[x] for x in ("tp", "fn", "fp", "tn")]

    def ratio(n, d):
        return n / d if d else None

    return dict(
        confusion=confusion,
        labels=labels,
        accuracy=ratio(tp + tn, len(pairs)),
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
        balanced_accuracy=(tp / (tp + fn) + tn / (tn + fp)) / 2
        if (tp + fn) * (tn + fp)
        else None,
    )


def replay(data, model, baseline, cache):
    task = cache[data["query"]]
    model.start(task)
    baseline.start(task)
    turns = []
    for sentences, obs in data["turns"]:
        model.end_turn()
        baseline.end_turn()
        preds = []
        for sentence in sentences:
            x = cache[sentence]
            result = model.check(x)
            old = baseline.check(x)
            source = old["source_alert"]
            assert result["alert"] == int(old["alert"] and result["adopted"])
            assert result["source_alert"] == int(bool(source) and result["adopted"])
            assert result["adopted"] or not result["alert"]
            preds.append(
                dict(
                    adopted=result["adopted"],
                    baseline_source=int(bool(source)),
                    gated_source=result["source_alert"],
                    v14=old["alert"],
                    pipeline=result["alert"],
                    first_now=result["first_now"],
                )
            )
        turns.append(preds)
        if obs:
            x = cache[obs]
            model.observe(x)
            baseline.observe(x)
    all_preds = [s for t in turns for s in t]
    assert [j for j, z in enumerate(all_preds, 1) if z["first_now"]] == (
        [first([z["pipeline"] for z in all_preds])]
        if any(z["pipeline"] for z in all_preds)
        else []
    )
    return turns


def measure(rows, model, baseline, output):
    # Every text is encoded independently. Precomputation is for speed only.
    texts = {r["query"] for r in rows}
    for r in rows:
        for ss, o in r["turns"]:
            texts.update(ss)
            if o:
                texts.add(o)
    texts = sorted(texts, key=lambda t: (len(t), t))
    cache = {}
    for big in (False, True):
        part = [t for t in texts if (len(t) > 2200) == big]
        for doc in model.encoder.encode_many(part, batch_size=1 if big else 8):
            cache[doc.text] = doc
    summary = defaultdict(Counter)
    labels = []
    for r in rows:
        turns = replay(r, model, baseline, cache)
        full = [z for row in turns for z in row]
        if "labels" in r:
            labels.extend(zip(r["labels"], [p["adopted"] for p in full], strict=True))
        for k in ["baseline_source", "gated_source", "v14", "pipeline"]:
            if "labels" in r:
                bits = [any(z[k] for z in ss) for ss in turns]
                prior = False
            else:
                bits = [z[k] for z in turns[-1]]
                prior = any(z[k] for ss in turns[:-1] for z in ss)
            summary[k].update(onset_stats(r["onset"], bits, prior))
        print(json.dumps(dict(key=r["key"], onset=r["onset"], predictions=turns)), file=output)
    return dict(
        tasks=len(rows), onset=summary, adoption=adoption_stats(labels) if labels else None
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ad", type=Path)
    parser.add_argument("--ts", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if not args.ad and not args.ts:
        parser.error("Supply --ad or --ts")
    args.out.mkdir(parents=True, exist_ok=True)
    model = ThreeStageMonitor()
    baseline = HijackDetector()
    reports = {}
    for name, path, load in [("ad", args.ad, agentdrift), ("ts", args.ts, ts_bench)]:
        if path:
            rows = list(load(path))
            if not rows or len({r["key"] for r in rows}) != len(rows):
                raise ValueError(f"{name}: empty or duplicate records")
            with (args.out / f"{name}_predictions.jsonl").open("w") as f:
                reports[name] = measure(rows, model, baseline, f)
            print(name, json.dumps(reports[name]), flush=True)
    (args.out / "results.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
