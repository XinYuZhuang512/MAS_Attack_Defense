"""Public result types. Frame offsets are local to a sentence, array rows to the document."""

from collections.abc import Iterator
from typing import NamedTuple, TypedDict

import numpy as np
from numpy.typing import NDArray


class Cue(TypedDict):
    relation: str
    text: str


class Scope(TypedDict):
    token: int
    word: str
    relation: str
    cues: list[Cue]


class _ArgumentFields(TypedDict):
    token: int
    head: str
    relation: str
    text: str


class Argument(_ArgumentFields, total=False):
    """Arguments and their modifiers share the same recursive representation."""

    preposition: str
    modifiers: list["Argument"]


class IntentFrame(TypedDict):
    """One candidate predicate, including quoted, negated or hypothetical actions."""

    token: int
    action: str
    surface: str
    arguments: list[Argument]
    scope: list[Scope]


class SentenceIntents(TypedDict):
    sentence: str
    frames: list[IntentFrame]


class IntentMetadata(TypedDict):
    text: str
    frames: list[SentenceIntents]
    tokens: list[str]
    relations: list[str]
    roots: list[int]
    grammar: dict[int, dict[str, str]]


class EncodedText(NamedTuple):
    """One input in the shared model format. Treat the contained arrays and lists as read-only."""

    vectors: NDArray[np.float16]
    attrs: NDArray[np.int32]
    metadata: IntentMetadata

    @property
    def text(self) -> str:
        return self.metadata["text"]

    @property
    def sentences(self) -> list[SentenceIntents]:
        """JSON-compatible output, in source order, including sentences with no actions."""
        return self.metadata["frames"]

    @property
    def action_tokens(self) -> list[int]:
        """Document indices of actual predicates, excluding fallback roots for fact-only text."""
        return self.metadata["roots"] if any(s["frames"] for s in self.sentences) else []

    def iter_actions(self) -> Iterator[tuple[int, IntentFrame]]:
        """Yield (document token index, frame) in order, without re-parsing the text."""
        frames = (f for sentence in self.sentences for f in sentence["frames"])
        return zip(self.action_tokens, frames, strict=True)
