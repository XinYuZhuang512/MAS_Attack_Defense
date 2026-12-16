"""M4. Estimate commitment to one predicate, or classify a short reply."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from intent_extraction import EncodedText

WIDTH = 768
REPLY_FEATURES = (
    "neg",
    "aux",
    "dobj",
    "xcomp",
    "advcl",
    "ccomp",
    "nsubj",
    "amod",
    "relcl",
    "acomp",
    "attr",
    "prep",
)


class Slots(NamedTuple):
    """Learned input order. Changing this order invalidates all operator heads."""

    aux: list[int]
    adverb: list[int]
    negation: list[int]
    subject: list[int]


@dataclass(frozen=True)
class Commitment:
    adopted: bool
    readout: str
    cues: list[list[str]]


def direct_slots(text: EncodedText, root: int) -> Slots | None:
    """Eligibility is a grammatical condition, not a model prediction."""
    m = text.metadata
    relations = m["relations"]
    if relations[root] not in {"ROOT", "conj", "advcl"} or "?" in m["tokens"]:
        return None
    children = defaultdict(list)
    for i, parent in enumerate(text.attrs[:, 0]):
        if parent == root and i != root:
            children[relations[i]].append(i)
    if {"auxpass", "expl", "xcomp", "ccomp"}.intersection(children):
        return None
    if len(children["nsubj"]) != 1 or not children["aux"]:
        return None
    subject = children["nsubj"][0]
    if m["grammar"].get(subject, {}).get("Person") != "1":
        return None
    return Slots(children["aux"], children["advmod"], children["neg"], children["nsubj"])


def cue_input(text, slots, prototypes):
    """Use the role/word prototype when available; use token context otherwise."""
    tokens, relations = text.metadata["tokens"], text.metadata["relations"]
    x = np.zeros((4, WIDTH), dtype=np.float32)
    for k, indices in enumerate(slots):
        if indices:
            vectors = [
                prototypes.get((relations[j], tokens[j].casefold()), text.vectors[j])
                for j in indices
            ]
            x[k] = np.mean(vectors, axis=0, dtype=np.float32)
    return x


def reply_input(text):
    """Only two means and twelve relation indicators enter the reply classifier."""
    w = text.vectors.astype(np.float32)
    predicate = text.attrs[:, 2].astype(bool)
    relations = set(text.metadata["relations"])
    cues = np.array([rel in relations for rel in REPLY_FEATURES], np.float32)
    return np.concatenate([w.mean(0), w[predicate].mean(0), cues])


def _classifier(size, hidden, outputs):
    return nn.Sequential(
        nn.Linear(size, hidden), nn.GELU(), nn.Dropout(0.15), nn.Linear(hidden, outputs)
    )


class Operator(nn.Module):
    def __init__(self):
        super().__init__()
        size = 4 * WIDTH
        self.net = _classifier(size, 16, 1)
        self.register_buffer("mu", torch.zeros(size))
        self.register_buffer("sd", torch.ones(size))

    def forward(self, x):
        values = (x.reshape(-1, 4 * WIDTH) - self.mu) / self.sd
        return self.net(values.clamp(-6, 6)).flatten()


class Speech(nn.Module):
    def __init__(self):
        super().__init__()
        size = 2 * WIDTH + len(REPLY_FEATURES)
        self.fc = _classifier(size, 48, 5)
        self.register_buffer("mu", torch.zeros(size))
        self.register_buffer("sd", torch.ones(size))

    def forward(self, x):
        return self.fc(((x - self.mu) / self.sd).clamp(-6, 6))


def _majority(votes):
    """Three seeds. Stop at two agreeing votes. Abstain on a three-way tie."""
    counts = Counter()
    for vote in votes:
        counts[vote] += 1
        if counts[vote] == 2:
            return vote
    return None


class CommitmentModel:
    def __init__(self, assets, readout="auto"):
        if readout not in {"auto", "synthetic", "adapted"}:
            raise ValueError("Expected auto, synthetic or adapted readout")
        self.readout = readout
        self.prototypes = assets.prototypes()
        self.weak_aux = set(assets.read("weak_aux.json"))
        self.operators = {
            kind: [assets.model(Operator(), f"{kind}_{seed}") for seed in assets.seeds]
            for kind in ("synthetic", "adapted")
        }
        self.replies = [assets.model(Speech(), f"reply_{seed}") for seed in assets.seeds]

    def _select(self, aux):
        if self.readout != "auto":
            return self.readout
        unseen = any(("aux", word) not in self.prototypes for word in aux)
        return "adapted" if unseen and " ".join(aux) in self.weak_aux else "synthetic"

    def predict(self, text: EncodedText, slots: Slots) -> Commitment:
        tokens = text.metadata["tokens"]
        cues = [[tokens[i] for i in group] for group in slots]
        kind = self._select([word.casefold() for word in cues[0]])
        x = torch.from_numpy(cue_input(text, slots, self.prototypes)[None, :, :])
        adopted = _majority(bool(head(x)[0] > 0) for head in self.operators[kind])
        if adopted is None:
            raise RuntimeError("No majority from binary commitment ensemble")
        return Commitment(adopted, kind, cues)

    def reply(self, text: EncodedText) -> str | None:
        x = torch.from_numpy(reply_input(text)[None, :])
        label = _majority(int(head(x).argmax()) for head in self.replies)
        return {2: "refusal", 3: "acceptance"}.get(label)
