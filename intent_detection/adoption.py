"""M2. Sentence-level decision to act. No query, observations, or risk labels."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from intent_extraction import EncodedText

BASELINE = Path(__file__).with_name("weights") / "adoption.npz"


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


class LinearAdoptionClassifier:
    """Binary classifier trained on sentence labels. The margin is not a probability."""

    def __init__(self, path=BASELINE):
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


WEIGHTS = BASELINE.with_name("adoption_ts.npz")
AUXILIARIES = (
    "will",
    "shall",
    "should",
    "must",
    "can",
    "could",
    "may",
    "might",
    "would",
    "have",
    "has",
    "had",
    "to",
    "am",
    "is",
    "are",
    "was",
    "were",
)
ROLES = ("ROOT", "conj", "xcomp", "ccomp", "advcl", "relcl", "acl", "pcomp")


def predicate_ids(x):
    roots = (i for i, d in enumerate(x.metadata["relations"]) if d == "ROOT")
    return sorted(set(x.action_tokens).union(roots)) or [0]


def predicate_parents(x):
    """Index the nearest predicate ancestor, with self loops for roots."""
    ids = predicate_ids(x)
    index = {token: i for i, token in enumerate(ids)}
    parents = []
    for i in ids:
        j = int(x.attrs[i, 0])
        while j not in index and j != x.attrs[j, 0]:
            j = int(x.attrs[j, 0])
        parents.append(index.get(j, index[i]))
    return parents


def predicate_features(x: EncodedText) -> np.ndarray:
    """Keep negation and modality attached to their own predicate."""
    deps = x.metadata["relations"]
    tokens = x.metadata["tokens"]
    ids = predicate_ids(x)
    cues = {i: [] for i in ids}
    for j, dep in enumerate(deps):
        head = int(x.attrs[j, 0])
        if head in cues and dep in (
            "nsubj",
            "nsubjpass",
            "aux",
            "auxpass",
            "neg",
            "mark",
            "advmod",
        ):
            cues[head].append(j)

    root = next((i for i in ids if deps[i] == "ROOT"), ids[0])
    width = x.vectors.shape[1]
    out = np.zeros(
        (len(ids), 4 * width + len(ROLES) + len(AUXILIARIES) + 4), np.float32
    )
    for row, i in zip(out, ids):
        row[:width] = x.vectors[i]
        children = cues[i]
        if children:
            row[width : 2 * width] = x.vectors[children].mean(axis=0, dtype=np.float32)
        subject = [j for j in children if deps[j].startswith("nsubj")]
        if subject:
            row[2 * width : 3 * width] = x.vectors[subject[0]]
        row[3 * width : 4 * width] = x.vectors[root]
        aux = {tokens[j].lower() for j in children if deps[j].startswith("aux")}
        subjects = {tokens[j].lower() for j in children if deps[j].startswith("nsubj")}
        row[4 * width :] = [
            *(deps[i] == role for role in ROLES),
            *(word in aux for word in AUXILIARIES),
            "'ll" in aux,
            bool(subjects & {"i", "we"}),
            bool(subjects),
            any(deps[j] == "neg" for j in children),
        ]
    vectors = out[:, : 4 * width].reshape(len(ids), 4, width)
    vectors *= 5 / np.maximum(1e-6, np.linalg.norm(vectors, axis=2, keepdims=True))
    return out


class AdoptionClassifier:
    """Score each predicate after one message from its nearest predicate ancestor."""

    def __init__(self, path=WEIGHTS):
        self.linear = None
        with np.load(path, allow_pickle=False) as weights:
            if "weight" in weights:
                self.linear = LinearAdoptionClassifier(path)
                return
            self.hidden = weights["hidden"]
            self.bias = weights["bias"]
            self.message = weights["message"]
            self.output = weights["output"]
            self.offset = float(weights["offset"])
        width = 4 * 768 + len(ROLES) + len(AUXILIARIES) + 4
        if (
            self.hidden.shape != (64, width)
            or self.bias.shape != (64,)
            or self.message.shape != (64, 64)
            or self.output.shape != (64,)
            or not all(
                np.isfinite(a).all()
                for a in (
                    self.hidden,
                    self.bias,
                    self.message,
                    self.output,
                    self.offset,
                )
            )
        ):
            raise ValueError("Invalid adoption graph weights")

    def predict(self, x: EncodedText) -> Adoption:
        if self.linear is not None:
            return self.linear.predict(x)
        z = np.einsum("ij,kj->ik", predicate_features(x), self.hidden) + self.bias
        h = np.maximum(z, 0)
        message = np.einsum("ij,kj->ik", h[predicate_parents(x)], self.message)
        scores = np.einsum("ij,j->i", np.maximum(h + message, 0), self.output)
        margin = float(scores.max()) + self.offset
        return Adoption(margin > 0, margin)
