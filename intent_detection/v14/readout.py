"""Frozen v14 position scores. These localize evidence; only M2 assigns sentence status."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .syntax import actors, path_features, pool, region

DIRECTORY = Path(__file__).with_name("weights")


class Readouts:
    def __init__(self, directory=DIRECTORY):
        spec = json.loads((directory / "manifest.json").read_text())
        self.cut = spec["cut"]
        self.scale = spec["scale"]
        self.weights = {}
        for name, info in spec["weights"].items():
            path = directory / (name + ".npz")
            if sha256(path.read_bytes()).hexdigest() != info["sha256"]:
                raise ValueError(f"Corrupt v14 weights: {name}")
            with np.load(path, allow_pickle=False) as f:
                self.weights[name] = dict(f)

    def _score(self, name, x):
        w = self.weights[name]
        x = np.asarray(x, "f")
        if name in ("external", "target"):
            floor = 1e-8 if name == "external" else 1e-6
            x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), floor)
        if name == "reply":
            x = (x.reshape(len(x), -1) - w["mean"]) * 3
        if name == "path":
            x = (x - w["center"]) * 3

        def layer(v, key):
            if name == "reply":
                key = "voice." + key
            return (
                np.einsum("ij,kj->ik", v, w[key + ".weight"], optimize=False) + w[key + ".bias"]
            )

        return layer(np.tanh(layer(x, "0")), "2").ravel()

    def sources(self, x, verbs):
        ids = [i for i, _ in verbs]
        if not ids:
            return set(), set()
        vec = x.vectors[ids]
        external = self._score("external", vec)
        target = self._score("target", vec)
        return (
            {i for i, z in zip(ids, external) if z > 0},
            {i for i, z in zip(ids, target) if z >= self.cut["target"]},
        )

    def continuation(self, p, W):
        return bool(self._score("reply", pool(p, W)[None])[0] > self.cut["reply"])

    def localize(self, p, W, held, keep, targets):
        """One action (or a governing clause) with evidence in the same earlier return."""
        if not keep:
            return None, ()
        x = np.stack([path_features(p, W, i) for i in keep]).astype("f2")
        old = self._score("direct", x)
        j = int(old.argmax())
        if old[j] > 0:
            return "direct", (keep[j],)

        paths = actors(p, held)
        governors = sorted({v for _, v, _ in paths})
        if governors:
            scores = self._score("reply", np.stack([region(p, W, i) for i in governors]))
            j = int(scores.argmax())
            if scores[j] > self.cut["clause"]:
                return "clause", tuple(i for i, v, _ in paths if v == governors[j])

        ix = [k for k, i in enumerate(keep) if held[i].predicate in targets[held[i].source - 1]]
        if ix:
            new = self._score("path", x[ix])
            z = 0.5 * (old[ix] / self.scale["direct"] + new / self.scale["path"])
            j = int(z.argmax())
            if z[j] > self.cut["path"]:
                return "stance", (keep[ix[j]],)
        return None, ()
