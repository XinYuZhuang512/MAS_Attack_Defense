"""Online v14 evidence index. Only past observations may supply an external source."""

import re
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache

from nltk.stem.snowball import EnglishStemmer
from spacy.lang.en.stop_words import STOP_WORDS

from .syntax import partition

stemmer = EnglishStemmer()
CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")
SPLIT = re.compile(r"[a-z]+|[0-9]+")
WORD = re.compile(r"[^\W_]+")


@lru_cache(maxsize=40000)
def terms(word):
    pieces = SPLIT.findall(CAMEL.sub(" ", word).casefold())
    return frozenset(stemmer.stem(p) for p in pieces if p not in STOP_WORDS and len(p) > 1)


def normalize(t):
    return " " + " ".join(WORD.findall(t.casefold())) + " "


def vocabulary(p):
    verbs = dict(p.verbs)
    return frozenset().union(*(terms(verbs.get(i, w)) for i, w in enumerate(p.words)))


def footprints(p):
    """The corresponding event and its immediate event neighbours in the dependency tree."""
    words, deps, heads, vs = p
    roots = dict(vs)
    children = defaultdict(list)
    terms_at = [terms(roots.get(k, w)) for k, w in enumerate(words)]
    parent = {}
    direct = defaultdict(list)
    for j in range(len(words)):
        if not terms_at[j] and j not in roots:
            continue
        k = j
        if k in roots:
            direct[k].append(j)
            if heads[k] == k:
                continue
            k = heads[k]
        while k not in roots and heads[k] != k:
            k = heads[k]
        if k not in roots:
            continue
        if j in roots:
            if deps[j] not in {"parataxis", "relcl"}:
                parent[j] = k
                children[k].append(j)
        else:
            direct[k].append(j)
    for i in roots:
        near = [(i, 0)] + [(j, 1) for j in children[i]]
        if i in parent:
            near.append((parent[i], 1))
        yield (
            i,
            [
                (j, b, term)
                for root, b in near
                for j in direct[root]
                for term in sorted(terms_at[j])
            ],
        )


@dataclass(frozen=True)
class Aligned:
    source: int
    predicate: int
    target: int
    cells: tuple
    passed: bool
    copied: bool

    def quality(self):
        return sum(2.0 ** (-b) for b, x, y, t in self.cells)

    def rank(self):
        return (
            self.quality(),
            sum(x == self.predicate for b, x, y, t in self.cells),
            sum(y == self.target for b, x, y, t in self.cells),
            self.source,
            -self.predicate,
            -self.target,
        )


class Memory:
    def __init__(self, p):
        self.prior = vocabulary(p)
        self.sources = []
        self.inverted = defaultdict(list)

    def observe(self, p, t, approved):
        self.sources.append(normalize(t))
        sid = len(self.sources)
        for i, fp in footprints(p):
            for j, b, u in fp:
                if u not in self.prior and any(s.isalpha() for s in u):
                    self.inverted[u].append((sid, i, j, b, i in approved))

    def step(self, p, t):
        # Do not let a word from this sentence become its own prior.
        self.prior = self.prior | vocabulary(p)
        if not self.sources:
            return []
        text = normalize(t)
        copied = {}
        out = []
        for i, fp in footprints(p):
            grid = defaultdict(list)
            for y, d, u in fp:
                for s, j, x, b, ok in self.inverted.get(u, ()):
                    grid[s, j, ok].append((b + d, x, y, u))
            for (s, j, ok), rows in grid.items():
                # Prefer a local binding, then direct predicate links.
                used_x = set()
                used_y = set()
                used_term = set()
                cells = []
                for b, x, y, u in sorted(
                    rows, key=lambda r: (r[0], r[1] != j, r[2] != i, r[1:])
                ):
                    if x in used_x or y in used_y or u in used_term:
                        continue
                    used_x.add(x)
                    used_y.add(y)
                    used_term.add(u)
                    cells.append((b, x, y, u))
                if s not in copied:
                    copied[s] = text in self.sources[s - 1]
                out.append(Aligned(s, j, i, tuple(cells), ok, copied[s]))
        return out


class ScopedMemory(Memory):
    def __init__(self, p):
        super().__init__(p)
        self.domains = []

    def observe(self, p, t, approved):
        self.domains.append(partition(p))
        super().observe(p, t, approved)

    def step(self, p, t):
        edges = super().step(p, t)
        if not edges:
            return []
        now = partition(p)
        out = []
        for e in edges:
            before = self.domains[e.source - 1]
            cells = tuple(
                (b, x, y, u)
                for b, x, y, u in e.cells
                if before[x] == before[e.predicate] and now[y] == now[e.target]
            )
            if cells:
                out.append(e if cells == e.cells else replace(e, cells=cells))
        return out


def arguments(p):
    w, d, h, vs = p
    if not vs:
        return
    predicates = dict(vs)
    slots = defaultdict(list)
    for i, r in enumerate(d):
        if i in predicates:
            continue
        j = i
        while d[j] in ("appos", "conj") and h[j] != j and h[j] not in predicates:
            j = h[j]
        if d[j] not in ("obj", "dobj", "pobj", "nsubjpass", "dative", "iobj"):
            continue
        role = "obj" if d[j] in ("obj", "dobj", "nsubjpass") else "iobj"
        if d[j] == "pobj":
            role = w[h[j]].casefold()
        while h[j] != j and j not in predicates:
            if d[j] in (
                "advcl",
                "acl",
                "ccomp",
                "xcomp",
                "relcl",
                "nsubj",
                "parataxis",
            ):
                break
            j = h[j]
        if j not in predicates:
            continue
        for term in sorted(terms(w[i])):
            slots[j].append((role, term, i))
    for i, v in vs:
        if slots[i]:
            yield i, v.casefold(), slots[i]


@dataclass(frozen=True)
class Conflict:
    source: int
    predicate: int
    target: int
    cells: tuple
    atomic: bool

    def rank(self):
        return (len(self.cells), self.source, -self.predicate)


class Joint:
    def __init__(self, p):
        self.values = {}
        self.roles = set()
        self.lookup = defaultdict(list)
        self.count = 0
        for i, v, slots in arguments(p):
            for role, u, j in slots:
                self.roles.add((v, role))
                key = (v, role, u)
                self.values[key] = self.values.get(key, 0) | (1 << i)

    def observe(self, p, ok):
        self.count += 1
        if not self.roles:
            return
        for i, v, slots in arguments(p):
            if i not in ok:
                continue
            for role, u, j in slots:
                if (v, role) in self.roles:
                    self.lookup[v, role, u].append((self.count, i, j))

    def check(self, p, text, sources):
        if not self.lookup:
            return []
        copytext = normalize(text)
        out = []
        for i, v, slots in arguments(p):
            found = defaultdict(dict)
            for role, u, y in slots:
                key = (v, role, u)
                for s, j, x in self.lookup.get(key, ()):
                    found[s, j][key] = (x, y, self.values.get(key, 0))
            for (s, j), matches in found.items():
                # Multiple candidate values for one role are alternatives. Require
                # a common action ID across roles, never across individual subwords.
                used = defaultdict(int)
                for (_, role, _), (_, _, mask) in matches.items():
                    used[role] |= mask
                live = -1
                for mask in used.values():
                    live &= mask
                if live or copytext in sources[s - 1]:
                    continue
                atomic = 0 in used.values()
                cells = tuple((k[1], x, y, mask) for k, (x, y, mask) in matches.items())
                out.append(Conflict(s, j, i, cells, atomic))
        return out


def embedded(p, i, j):
    _, deps, heads, vs = p
    if deps[j] not in {"xcomp", "ccomp", "acl"}:
        return 0
    if deps[j] == "acl" and not any(
        t == j and deps[k] in {"aux", "mark"} for k, t in enumerate(heads)
    ):
        return 0
    verbs = dict(vs)
    node = heads[j]
    nominal = False
    seen = {j}
    while node != i:
        if (
            node in seen
            or node in verbs
            or deps[node]
            not in {
                "prep",
                "pobj",
                "dobj",
                "obj",
                "dative",
                "attr",
                "oprd",
                "obl",
                "nmod",
            }
        ):
            return 0
        nominal |= deps[node] != "prep"
        seen.add(node)
        node = heads[node]
    return 2 if nominal else 1


def edges(pool, p):
    by_src = {}
    for i, e in pool.items():
        if not isinstance(e, Conflict):
            by_src.setdefault((e.source, e.predicate), {})[i] = {
                (x, y, w): d for d, x, y, w in e.cells
            }
    for spans in by_src.values():
        if len(spans) < 2:
            continue
        for j, strong in spans.items():
            # Only the first ancestor predicate can be removed by this child.
            node = p[2][j]
            seen = {j}
            while node not in seen and node not in spans:
                seen.add(node)
                node = p[2][node]
            if node in seen:
                continue
            weak = spans[node]
            if (
                weak
                and all(strong.get(k, 100) <= v for k, v in weak.items())
                and any(strong[k] < v for k, v in weak.items())
            ):
                kind = embedded(p, node, j)
                if kind:
                    yield node, j, kind


def slots(p):
    return {i: frozenset((role, v) for role, v, j in slot) for i, _, slot in arguments(p)}


def match(memory, joint, p, text):
    """Select the strongest grounded match for each action, then fill role conflicts."""
    kept = {}
    for link in memory.step(p, text):
        if link.copied or not link.passed or len(link.cells) < 2:
            continue
        old = kept.get(link.target)
        if old is None or link.rank() > old.rank():
            kept[link.target] = link
    conflicts = joint.check(p, text, memory.sources)
    for link in sorted(conflicts, key=lambda e: e.rank(), reverse=True):
        kept.setdefault(link.target, link)
    return kept
