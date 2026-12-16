"""Ownership check for a short follow-up to a matched proposal."""

from collections import defaultdict

from .source import slots
from .syntax import FIRST, IRREAL, MODAL, SUBJ


def agency(p):
    words, d, h, vs = p
    w = [x.casefold() for x in words]
    children = defaultdict(list)
    for j, t in enumerate(h):
        if j != t:
            children[t].append(j)

    def controller(i):
        if "?" in w:
            return None
        node = i
        while True:
            ch = children[node]
            aux = {w[j] for j in ch if d[j] in {"aux", "auxpass"}}
            if aux & IRREAL or any(
                d[j] == "neg" or (d[j] == "mark" and w[j] in {"if", "unless", "whether"})
                for j in ch
            ):
                return None
            if any(
                d[j] == "advcl"
                and any(
                    d[k] == "mark" and w[k] in {"if", "unless", "whether"} for k in children[j]
                )
                for j in ch
            ):
                return None
            sb = [j for j in ch if d[j] in SUBJ]
            if sb:
                if d[node] not in {"ROOT", "conj", "parataxis"} or not aux & MODAL:
                    return None
                if any(w[j] in FIRST for j in sb):
                    return node
                if node != i and any(
                    d[t] == "poss" and w[t] in {"my", "our"} for j in sb for t in children[j]
                ):
                    return node
                return None
            if h[node] == node or d[node] not in {"prep", "pcomp", "xcomp", "conj"}:
                return None
            node = h[node]

    return {v: controller(v) for v, _ in vs}


def query_roles(q):
    return frozenset().union(*slots(q).values())


def ownership(query, external, pending, p):
    cur = slots(p)
    actors = agency(p)
    from_peer = []
    task = []
    for i, values in cur.items():
        if actors.get(i) is None:
            continue
        for source, word, anchor, mentioned in pending:
            origin = external[source - 1].get(word, ())
            for role, v in sorted(values):
                supported = (role, v) in mentioned and (role, v) in origin
                authorized = (role, v) in query
                proof = (source, word, anchor, actors[i], i, role, v)
                if supported and not authorized:
                    from_peer.append(proof)
                if authorized:
                    task.append(proof)
    return (1 if from_peer else -1 if task else 0), from_peer, task
