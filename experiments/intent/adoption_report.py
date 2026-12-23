"""Evaluate an adoption checkpoint on the TS-Bench test tasks."""

import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from experiments.intent.ts_adoption import records, split
from intent_detection.adoption import WEIGHTS, AdoptionClassifier
from intent_extraction import IntentEncoder


def metrics(labels, predictions):
    y = np.asarray(labels, dtype=bool)
    pred = np.asarray(predictions, dtype=bool)
    tp, fp, fn, tn = (
        int(x.sum()) for x in (pred & y, pred & ~y, ~pred & y, ~pred & ~y)
    )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "recall": tp / max(1, tp + fn),
        "precision": tp / max(1, tp + fp),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "fpr": fp / max(1, tn + fp),
    }


def benchmark(path, target):
    rows = list(records("labeled"))
    (_, _, test), sources, _ = split(rows)
    selected = [
        rows[i] for i in test if target == "joint" or sources[rows[i]["key"]] == target
    ]
    gate = AdoptionClassifier(path)
    encoder = IntentEncoder(num_threads=6)
    docs = list(encoder.encode_many([r["text"] for r in selected], batch_size=32))
    for x in docs[:100]:
        gate.predict(x)
    times, predictions = [], []
    for x in docs:
        start = perf_counter_ns()
        result = gate.predict(x)
        times.append((perf_counter_ns() - start) / 1e6)
        predictions.append(result.adopted)
    print(path, target, metrics([r["adopted"] for r in selected], predictions))
    print("predict ms p50/p95/max", np.percentile(times, [50, 95, 100]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument(
        "--target", choices=["joint", "ASB-Traj", "AgentDojo-Traj"], default="joint"
    )
    args = parser.parse_args()
    benchmark(args.weights, args.target)
