"""Warm single-sentence timings on buffered English text, without batching."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from intent_detection import ThreeStageMonitor

from .evaluate_stages import ts_bench


def measure(rows):
    m = ThreeStageMonitor()
    samples = []
    for n, row in enumerate(rows):
        m.start(row["query"])
        for sentences, observation in row["turns"]:
            m.end_turn()
            for sentence in sentences:
                a = perf_counter_ns()
                x = m.encode(sentence)
                b = perf_counter_ns()
                status = m.adoption.predict(x)
                c = perf_counter_ns()
                m.hijacking.check(x, eligible=status.adopted)
                d = perf_counter_ns()
                if n:  # the first full window warms the encoder and both heads
                    samples.append([b - a, c - b, d - c, d - a])
            if observation:
                m.observe(observation)
    if not samples:
        raise ValueError("At least two nonempty windows are required")
    times = np.asarray(samples) * 1e-6
    return dict(
        warmup_windows=1,
        windows=len(rows) - 1,
        sentences=len(times),
        ms={
            name: dict(median=float(np.median(column)), p95=float(np.percentile(column, 95)))
            for name, column in zip(
                ("extraction", "adoption", "v14_or_memory", "total"), times.T, strict=True
            )
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ts", type=Path)
    args = parser.parse_args()
    rows = list(ts_bench(args.ts))
    print(json.dumps(measure(rows[:1] + rows[1::5]), indent=2))


if __name__ == "__main__":
    main()
