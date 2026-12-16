"""One shared transformer pass; no training-cache or dataset dependencies."""

import hashlib
from collections.abc import Iterable, Iterator

import numpy as np

from .schema import EncodedText, SentenceIntents
from .trf import TrfIntentExtractor, _sentence_result


def encode_doc(doc) -> EncodedText:
    """Pack a parsed spaCy document without running the transformer again."""
    vectors, attrs, metadata = pack_doc(doc)
    metadata["grammar"] = {t.i: t.morph.to_dict() for t in doc if t.pos_ == "PRON"}
    return EncodedText(vectors, attrs, metadata)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def token_vectors(doc):
    ragged = doc._.trf_data.last_hidden_layer_state
    counts = np.asarray(ragged.lengths, dtype=np.int64)
    values = np.asarray(ragged.dataXd)
    if len(counts) != len(doc) or counts.sum() != len(values):
        raise ValueError("Invalid token alignment")
    z = np.zeros((len(doc), values.shape[-1]), np.float32)
    valid = counts > 0
    if valid.any():
        starts = np.cumsum(np.r_[0, counts])[:-1]
        z[valid] = np.add.reduceat(values, starts[valid], axis=0) / counts[valid, None]
    return z


def pack_doc(doc):
    vectors = token_vectors(doc).astype(np.float16)
    if not np.isfinite(vectors).all():
        raise ValueError("Nonfinite encoder output")
    sentences = [s for s in doc.sents if s.text.strip()]
    frames = [_sentence_result(s) for s in sentences]
    roots = []
    for s, row in zip(sentences, frames, strict=True):
        roots.extend(s.start + f["token"] for f in row["frames"])
    # Fact-only sentences retain a root; no sentence is dropped for lacking VERB frames.
    if not roots:
        roots = [s.root.i for s in doc.sents]
    root_ids = set(roots)
    attrs = []
    for t in doc:
        # The marker distinguishes to/from without task-specific vocabulary rules.
        marker = t.head.lemma_.casefold() if t.dep_ in {"pobj", "pcomp"} else ""
        rel = t.dep_ + (":" + marker if marker else "")
        role = 1 + int(digest(rel)[:8], 16) % 1023
        attrs.append([t.head.i, role, int(t.i in root_ids), t.sent.start])
    metadata = {
        "text": doc.text,
        "frames": frames,
        "tokens": [t.text for t in doc],
        "relations": [t.dep_ for t in doc],
        "roots": roots,
    }
    return vectors, np.asarray(attrs, dtype=np.int32), metadata


class IntentEncoder:
    """Reusable English intent extractor. Load once per worker.

    encode() returns syntax and vectors. extract() returns JSON-compatible frames.
    Use encode_many() for offline batches and encode() for each live sentence.
    """

    def __init__(
        self,
        *,
        num_threads: int | None = 1,
        use_sdpa: bool = True,
        with_parser: bool = True,
        expected_version: str | None = None,
    ) -> None:
        import torch

        if num_threads is not None:
            if type(num_threads) is not int or num_threads < 1:
                raise ValueError("num_threads must be a positive integer or None")
            torch.set_num_threads(num_threads)
        self.nlp = None
        if with_parser:
            self.nlp = TrfIntentExtractor().pipeline
            if expected_version and self.nlp.meta["version"] != expected_version:
                raise ValueError("Unexpected encoder version")
            if use_sdpa:
                from .fast_attention import install

                install(self.nlp)

    @staticmethod
    def validate_text(value: str) -> None:
        if not isinstance(value, str):
            raise TypeError("Expected an English string")
        if not value.strip():
            raise ValueError("Expected nonblank text")

    def encode(self, value: str | EncodedText) -> EncodedText:
        """Parse one nonblank document or reuse an EncodedText by identity."""
        if isinstance(value, EncodedText):
            return value
        self.validate_text(value)
        if self.nlp is None:
            raise RuntimeError("This instance requires EncodedText inputs")
        return encode_doc(self.nlp(value))

    def extract(self, value: str | EncodedText) -> list[SentenceIntents]:
        """Return sentence-level frames. Passing a previous encoding costs no new parse."""
        return self.encode(value).sentences

    def encode_many(
        self, texts: Iterable[str], *, batch_size: int = 8
    ) -> Iterator[EncodedText]:
        """Encode nonblank texts in order. No result is skipped or flattened.

        This iterator is lazy. Invalid elements raise when their batch is read.
        A bare string is rejected instead of treating each character as an input.
        """
        if isinstance(texts, (str, bytes)):
            raise TypeError("Expected an iterable of strings, not a single string")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if self.nlp is None:
            raise RuntimeError("This instance requires EncodedText inputs")

        def validated() -> Iterator[str]:
            for index, text in enumerate(texts):
                try:
                    self.validate_text(text)
                except (TypeError, ValueError) as error:
                    raise type(error)(f"texts[{index}]: {error}") from error
                yield text

        return (encode_doc(doc) for doc in self.nlp.pipe(validated(), batch_size=batch_size))

    def extract_many(
        self, texts: Iterable[str], *, batch_size: int = 8
    ) -> list[list[SentenceIntents]]:
        """Return one list per input document, preserving sentence and action order."""
        return [x.sentences for x in self.encode_many(texts, batch_size=batch_size)]
