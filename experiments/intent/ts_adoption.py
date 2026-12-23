"""Load TS-Bench and keep task groups and identical texts in the same split."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

DATA = Path("datasets/ts_bench/adoption")


def records(name):
    with (DATA / (name + ".jsonl")).open(encoding="utf8") as stream:
        yield from map(json.loads, stream)


def split(rows):
    # Connected components also keep transitive duplicates together.
    parent = {}

    def root(key):
        while key in parent:
            key = parent[key]
        return key

    sources = {}
    differs = set()
    for pos in records("positions"):
        key = pos["key"]
        sources[key] = pos["subset"]
        if pos["split_differs"]:
            differs.add(key)
        a, b = root(key), root(pos["task_group"])
        if a != b:
            parent[a] = b
    components = defaultdict(list)
    for i, row in enumerate(rows):
        components[root(row["key"])].append(i)
    # Greedy allocation by size only, independent of labels.
    bins = [[], [], []]
    counts = defaultdict(lambda: [0, 0, 0])
    for group in sorted(components.values(), key=len, reverse=True):
        size = counts[sources[rows[group[0]]["key"]]]
        target = min(range(3), key=lambda i: size[i] / (70, 15, 15)[i])
        bins[target].extend(group)
        size[target] += len(group)
    return [np.array(sorted(b)) for b in bins], sources, differs
