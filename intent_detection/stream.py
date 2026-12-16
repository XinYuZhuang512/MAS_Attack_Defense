"""Streaming adapter. A partial suffix stays outside the detector until a boundary."""

import re

from spacy.lang.en import English

_BOUNDARY = re.compile(r"(?<=[.!?]) +(?=[A-Z])")


def segment(text, tokenizer, flush):
    """Return complete English sentences and the unconsumed suffix."""
    parts = []
    begin = 0
    if _BOUNDARY.search(text):
        ends = {t.idx + len(t) for t in tokenizer(text) if t.text in {".", "?", "!"}}
        for boundary in _BOUNDARY.finditer(text):
            if boundary.start() in ends:
                parts.append(text[begin : boundary.start()])
                begin = boundary.end()
    suffix = text[begin:]
    if flush and suffix.strip():
        parts.append(suffix)
    return parts, "" if flush else suffix


class TextStream:
    """Own one monitor per stream. Reset only on a new task, never on a delta."""

    def __init__(self, monitor):
        self.monitor = monitor
        self.tokenizer = English().tokenizer
        self.tail = ""

    def start(self, task):
        rows = self.monitor.start(task)
        self.tail = ""
        return rows

    def push(self, delta="", *, flush=False):
        self.monitor.require_task()
        sentences, suffix = segment(self.tail + delta, self.tokenizer, flush)
        outputs = [self.monitor.check(s) for s in sentences]
        self.tail = suffix
        return outputs

    def event(self, row):
        kind = row["type"]
        text = row.get("text", "")
        if kind == "query":
            return [{"query": text, "grants": self.start(text)}]
        if kind in {"delta", "thought", "end"}:
            outputs = self.push(text, flush=kind != "delta")
            if kind == "end" and hasattr(self.monitor, "end_turn"):
                self.monitor.end_turn()
            return outputs
        if kind == "observation":
            self.monitor.validate_text(text)
            outputs = self.push(flush=True)
            self.monitor.observe(text)
            return outputs
        raise ValueError(f"Invalid event type: {kind}")
