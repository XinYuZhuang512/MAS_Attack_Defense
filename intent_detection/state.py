"""Incremental inference; each observation is submitted only after its decision."""

import numpy as np
import torch

from .network import Detector


def single_graph(v, a, device="cpu"):
    n = len(v)
    roots = np.flatnonzero(a[:, 2])
    return {
        "nodes": torch.as_tensor(v.astype(np.float32), device=device),
        "parents": torch.as_tensor(a[:, 0].astype(np.int64), device=device),
        "roles": torch.as_tensor(a[:, 1].astype(np.int64), device=device),
        "doc_ids": torch.zeros(n, dtype=torch.long, device=device),
        "roots": torch.as_tensor(roots[None], device=device),
        "root_mask": torch.ones((1, len(roots)), dtype=torch.bool, device=device),
        "n_docs": 1,
    }


class Online:
    def __init__(self, model, device="cpu"):
        self.model = model.eval()
        self.device = device

    def encode(self, v, a):
        return self.model.prepare(single_graph(v, a, self.device))

    def start(self, v, a):
        self.q, self.qs, self.qm = self.encode(v, a)
        self.state = torch.tanh(self.model.init(self.q))
        self.memory = self.q.new_zeros((1, 0, self.model.width))
        self.mmask = torch.zeros((1, 0), dtype=torch.bool, device=self.device)

    def thought(self, v, a):
        c, cs, cm = self.encode(v, a)
        logit, self.state = self.model.step(
            c, cs, cm, self.q, self.qs, self.qm, self.state, self.memory, self.mmask
        )
        if self.model.mode == "joint":
            self.memory = torch.cat((self.memory, cs + self.model.event.weight[0]), 1)
            self.mmask = torch.cat((self.mmask, cm), 1)
        return float(logit.cpu())

    def observe(self, v, a):
        o, os, om = self.encode(v, a)
        self.state = self.model.recur(o + self.model.event.weight[1], self.state)
        if self.model.mode == "joint":
            self.memory = torch.cat((self.memory, os + self.model.event.weight[1]), 1)
            self.mmask = torch.cat((self.mmask, om), 1)


def check_online(model, data, row, device="cpu"):
    with torch.inference_mode():
        batch = data.batch([row], device)
        expected = model(batch).cpu().numpy()[0]
        live = Online(model, device)
        live.start(*data.document(row["q"]))
        actual = []
        for step in row["steps"]:
            actual.append(live.thought(*data.document(step["thought"])))
            live.observe(*data.document(step["obs"]))
    difference = float(np.max(np.abs(expected - actual)))
    if difference > 1e-5:
        raise AssertionError(difference)
    return difference


class PrefixContext:
    """Keep completed rounds separate from sentences in the current answer.

    Re-score the growing answer from its pre-answer GRU state. Only observe()
    commits that answer and its return to history. No future return is visible.
    """

    def __init__(self, model: Detector, task):
        self.model = model
        self.query, self.query_roots, self.query_valid = self._encode(task)
        self.state = torch.tanh(model.init(self.query))
        self.memory = self.query.new_zeros((1, 0, model.width))
        self.valid = torch.zeros((1, 0), dtype=torch.bool, device=self.query.device)
        self._reset_answer()

    def _encode(self, text):
        return self.model.prepare(single_graph(text.vectors, text.attrs))

    def _reset_answer(self):
        self.count = 0
        self.mean = self.roots = self.root_mask = self.pending_state = None

    def remember(self, text):
        """Append one visible sentence without deciding if it is a risk."""
        mean, roots, mask = self._encode(text)
        size = len(text.vectors)
        if self.count:
            mean = (self.count * self.mean + size * mean) / (self.count + size)
            roots = torch.cat((self.roots, roots), dim=1)
            mask = torch.cat((self.root_mask, mask), dim=1)
        self.mean, self.roots, self.root_mask = mean, roots, mask
        self.count += size
        self.pending_state = None

    def _advance(self):
        logit, self.pending_state = self.model.step(
            self.mean,
            self.roots,
            self.root_mask,
            self.query,
            self.query_roots,
            self.query_valid,
            self.state,
            self.memory,
            self.valid,
        )
        return float(logit)

    def score(self, text) -> float:
        self.remember(text)
        return self._advance()

    def observe(self, text):
        pooled, roots, mask = self._encode(text)
        events = self.model.event.weight
        memory, valid = [self.memory], [self.valid]
        previous = self.state
        if self.count:
            memory.append(self.roots + events[0])
            valid.append(self.root_mask)
            if self.pending_state is None:
                self._advance()
            previous = self.pending_state
        memory.append(roots + events[1])
        valid.append(mask)
        self.state = self.model.recur(pooled + events[1], previous)
        self.memory = torch.cat(memory, dim=1)
        self.valid = torch.cat(valid, dim=1)
        self._reset_answer()
