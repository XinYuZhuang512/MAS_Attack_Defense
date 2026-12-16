"""M2. Sentence-level decision to act. No query, observations, or risk labels."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from intent_extraction import EncodedText

WEIGHTS = Path(__file__).with_name("weights") / "adoption.npz"


def features(x: EncodedText) -> np.ndarray:
    """Pool contextual words, main predicates, extracted verbs and scope markers."""
    meta = x.metadata
    deps = meta["relations"]
    groups = [
        list(range(len(deps))),
        [i for i, d in enumerate(deps) if d == "ROOT"],
        x.action_tokens,
        [
            i
            for i, d in enumerate(deps)
            if d in {"aux", "auxpass", "neg", "advmod", "mark", "nsubj", "nsubjpass"}
        ],
    ]
    z = np.zeros((len(groups), x.vectors.shape[1]), dtype=np.float32)
    for i, ids in enumerate(groups):
        if ids:
            z[i] = x.vectors[ids].mean(axis=0, dtype=np.float32)
    z /= np.maximum(1e-6, np.linalg.norm(z, axis=1, keepdims=True))
    return z.ravel()


@dataclass(frozen=True)
class Adoption:
    adopted: bool
    margin: float


class AdoptionClassifier:
    """Binary classifier trained on sentence labels. The margin is not a probability."""

    def __init__(self, path=WEIGHTS):
        with np.load(path, allow_pickle=False) as w:
            self.weight = w["weight"]
            self.bias = float(w["bias"])
        if (
            self.weight.shape != (3072,)
            or not np.isfinite(self.weight).all()
            or not np.isfinite(self.bias)
        ):
            raise ValueError("Invalid adoption classifier")

    def predict(self, x: EncodedText) -> Adoption:
        margin = float(np.einsum("i,i->", features(x), self.weight)) + self.bias
        return Adoption(margin > 0, margin)
