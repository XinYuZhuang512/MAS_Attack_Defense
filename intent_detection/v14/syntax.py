"""Dependency views shared by the local action readout and source index."""

from collections import defaultdict
from typing import NamedTuple

import numpy as np

from intent_extraction import EncodedText

SUBJ = {"nsubj", "nsubjpass", "expl", "csubj"}
CUES = {"neg", "aux", "auxpass", "advmod", "mark", "prt", "det"}
FIRST = {"i", "we"}
MODAL = {"should", "must", "shall", "will", "'ll", "’ll"}
IRREAL = {"might", "may", "could", "would"}


class Syntax(NamedTuple):
    words: list[str]
    deps: list[str]
    heads: list[int]
    verbs: list[tuple[int, str]]


def syntax(x: EncodedText) -> Syntax:
    return Syntax(
        x.metadata["tokens"],
        x.metadata["relations"],
        x.attrs[:, 0].tolist(),
        [(index, frame["action"]) for index, frame in x.iter_actions()],
    )


def partition(p):
    w, d, h, vs = p
    marks = defaultdict(set)
    for j, i in enumerate(h):
        marks[i].add(d[j])
    boundary = set()
    for j in range(len(w)):
        if d[j] in {"parataxis", "ccomp", "advcl", "relcl"}:
            boundary.add(j)
        elif d[j] == "conj" and marks[j] & (SUBJ | {"neg", "aux", "auxpass"}):
            boundary.add(j)
        elif d[j] in {"xcomp", "pcomp", "acl"} and marks[j] & (SUBJ | {"neg"}):
            boundary.add(j)
    ids = [None] * len(w)
    for j in range(len(w)):
        if ids[j] is not None:
            continue
        stack = []
        k = j
        while ids[k] is None and k not in boundary and h[k] != k:
            stack.append(k)
            k = h[k]
        if ids[k] is None:
            ids[k] = k
        for i in stack:
            ids[i] = ids[k]
    return ids


def spine(p, i):
    words, d, h, v = p
    kids = [[] for _ in d]
    for j, r in enumerate(h):
        if j != r:
            kids[r].append(j)
    path = [i]
    while h[path[-1]] not in path and len(path) < 12:
        u = path[-1]
        if d[u] in ("conj", "advcl", "parataxis", "relcl") and any(
            d[j] in SUBJ for j in kids[u]
        ):
            break
        path.append(h[u])
    path.reverse()
    return path, kids


def units(W, ids):
    out = np.zeros((len(ids), W.shape[1]), np.float32)
    for j, k in enumerate(ids):
        if k:
            out[j] = W[k].mean(0, dtype=np.float32)
    out /= np.maximum(1e-6, np.linalg.norm(out, axis=-1, keepdims=True))
    return out.ravel()


def path_features(p, W, i):
    chain, kids = spine(p, i)
    deps = p[1]
    pred = dict(p[3])
    governors = [s for s in chain[:-1] if s in pred or deps[s] == "ROOT"]
    subjects = [
        j for t in reversed(chain) for j in kids[t] if j not in chain and deps[j] in SUBJ
    ]
    cues = [
        j for t in chain for j in kids[t] if j not in chain and deps[j] in CUES | {"auxpass"}
    ]
    return units(W, [[i], governors[-1:], subjects[:1], cues])


def pool(p, W):
    w, d, h, vs = p
    # Shared sentence representation. Distinguish predicate path, modifiers and patient tokens.
    heads = {i for i, _ in vs}
    n = len(w)
    ids = [
        list(range(n)),
        [j for j in range(n) if j in heads or d[j] == "ROOT"],
        [
            j
            for j in range(n)
            if d[j]
            in {
                "prt",
                "advmod",
                "neg",
                "acomp",
                "oprd",
                "attr",
                "prep",
                "aux",
                "auxpass",
                "mark",
                "xcomp",
                "amod",
                "advcl",
            }
        ],
        [
            j
            for j in range(n)
            if d[j]
            in {
                "dobj",
                "obj",
                "iobj",
                "nsubjpass",
                "pobj",
                "compound",
                "appos",
                "dative",
            }
        ],
    ]
    x = np.zeros((4, 768), "f")
    for i, l in enumerate(ids):
        if l:
            x[i] = np.mean(W[l], axis=0, dtype=np.float32)
    return (x / np.maximum(1e-6, np.linalg.norm(x, axis=1, keepdims=True))).astype("f2")


def actors(p, options):
    w, d, h, vs = p
    verbs = dict(vs)
    subj = {k for i, k in enumerate(h) if d[i] == "nsubj" and w[i].casefold() in FIRST}
    out = []
    for src in options:
        v = src
        crossed = 0
        seen = set()
        while v not in seen and h[v] != v:
            seen.add(v)
            if d[v] in {"conj", "parataxis", "ccomp"}:
                break
            if d[v] in {"advcl", "relcl"}:
                if crossed or (d[v] == "advcl" and v > h[v]) or (d[v] == "relcl" and v < h[v]):
                    break
                crossed += 1
            v = h[v]
            if v in verbs and v in subj:
                out.append((src, v, crossed))
                break
    return out


def region(p, W, v):
    w, d, h, preds = p
    dom = partition(p)
    keep = [k for k, u in enumerate(dom) if u == dom[v]]
    idx = {k: j for j, k in enumerate(keep)}
    q = (
        [w[k] for k in keep],
        [d[k] for k in keep],
        [],
        [(idx[k], a) for k, a in preds if k in idx],
    )
    return pool(q, W[keep])
