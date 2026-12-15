"""M3. Preserve the identity of each predicate and each user authorization row."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

from .encoding import EncodedText

Fields = dict[str, str]
Relation = Literal["supported", "conflict", "unknown"]


@dataclass(frozen=True)
class Action:
    root: int
    fields: Fields
    status: str
    repeated_role: bool

    @property
    def usable(self):
        return self.status == "active" and not self.repeated_role


@dataclass(frozen=True)
class Match:
    relation: Relation
    row: int | None = None
    sources: dict[str, int] | None = None


def normalize(value):
    return " ".join(value.casefold().split())


def _status(frame, index, parent, quoted, alternative_heads, relations):
    if index in quoted:
        return "quote"
    if relations[index] == "conj" and parent in alternative_heads:
        return "alternative"
    # Negation propagates down the scope chain, except across an independent conjunct.
    for level in frame["scope"]:
        cues = {cue["relation"] for cue in level["cues"]}
        if "neg" in cues:
            return "negated"
        if level["relation"] == "conj" and "nsubj" in cues:
            break
    return "active"


def _fields(frame):
    fields = {"act": normalize(frame["action"])}
    repeated = False
    for arg in frame["arguments"]:
        key = arg["relation"]
        value = normalize(arg["text"])
        prep = normalize(arg.get("preposition", ""))
        if key in {"obj", "nsubj:pass"}:
            key = "obj"
        elif key == "obl" and prep:
            key = "prep:" + prep
            value = value.removeprefix(prep + " ")
        elif key not in {"iobj", "prt", "dative", "oprd"}:
            continue
        # A single field cannot unambiguously represent two occurrences of one role.
        repeated |= key in fields
        fields[key] = value
    return fields, repeated


def actions(text: EncodedText) -> list[Action]:
    """Project frames into literal fields. Keep positions in the original token space."""
    meta = text.metadata
    parents = text.attrs[:, 0]
    relations = meta["relations"]
    roots = meta["roots"]
    inside = False
    quoted, alternatives, controls = set(), set(), set()
    for index, token in enumerate(meta["tokens"]):
        if token in {'"', "“", "”"}:
            inside = not inside
        if inside:
            quoted.add(index)
        head = int(parents[index])
        if relations[index] == "advmod" and relations[head] == "cc":
            alternatives.add(int(parents[head]))
    for root in roots:
        if relations[root] == "xcomp" and parents[root] != root:
            controls.add(int(parents[root]))

    frames = [f for sent in meta["frames"] for f in sent["frames"]]
    if not frames:
        # M2 can represent a fact by its sentence root. It is not an authorization.
        return []
    result = []
    for frame, root in zip(frames, roots, strict=True):
        fields, repeated = _fields(frame)
        if "obj" not in fields:
            if root in controls and len(fields) == 1:
                continue
            if relations[root] in {"acl", "relcl"}:
                continue
        status = _status(frame, root, int(parents[root]), quoted, alternatives, relations)
        result.append(Action(root, fields, status, repeated))
    return result


def _first_row(mask: int) -> int:
    """One-based row identifier of the lowest set bit."""
    return (mask & -mask).bit_length()


class Grants:
    """Build the bit index exactly once, exclusively from the user request."""

    def __init__(self, task: EncodedText):
        rows = []
        index = defaultdict(int)
        for action in actions(task):
            if not action.usable or "obj" not in action.fields:
                continue
            schema = tuple(sorted(action.fields))
            bit = 1 << len(rows)
            rows.append(action.fields)
            for pair in action.fields.items():
                index[schema, pair] |= bit
        self._rows = rows
        self._index = dict(index)

    @property
    def rows(self):
        return [row.copy() for row in self._rows]

    def lookup(self, fields: Fields) -> Match:
        schema = tuple(sorted(fields))
        same_action = self._index.get((schema, ("act", fields["act"])), 0)
        joint = same_action
        sources = {}
        for key, value in fields.items():
            if key == "act":
                continue
            support = same_action & self._index.get((schema, (key, value)), 0)
            if support:
                sources[key] = _first_row(support)
            joint &= support
        if joint and "obj" in fields:
            return Match("supported", row=_first_row(joint))
        if len(schema) >= 3 and len(sources) == len(schema) - 1:
            return Match("conflict", sources=sources)
        return Match("unknown", sources=sources)
