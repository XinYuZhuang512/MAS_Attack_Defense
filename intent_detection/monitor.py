"""Public online interface for the sentence-level paper method."""

import torch

from intent_extraction import DefaultIntentExtractor

from .authorization import Grants
from .checkpoints import Checkpoints
from .commitment import CommitmentModel
from .decision import decide, inspect_actions
from .encoding import EncodedText, encode_doc
from .network import Detector
from .state import PrefixContext


class IntentMonitor:
    """One active trajectory. Call start, check each sentence, then observe returns.

    The raw-text and pre-encoded entry points share the same decision path.
    No gold labels, future observations or evaluation caches enter the model.
    """

    def __init__(self, *, num_threads=1, use_sdpa=True, readout="auto", with_parser=True):
        if num_threads is not None:
            if type(num_threads) is not int or num_threads < 1:
                raise ValueError("num_threads must be a positive integer or None")
            torch.set_num_threads(num_threads)
        assets = Checkpoints()
        self.version = assets.version
        self.threshold = assets.threshold
        self._model = assets.model(Detector("joint"), "context")
        self._commitment = CommitmentModel(assets, readout)
        self.nlp = None
        if with_parser:
            self.nlp = DefaultIntentExtractor().pipeline
            if self.nlp.meta["version"] != assets.encoder_version:
                raise ValueError("Unexpected encoder version")
            if use_sdpa:
                from .fast_attention import install

                install(self.nlp)
        self._prefix = None

    @staticmethod
    def validate_text(value):
        if not isinstance(value, str):
            raise TypeError("Expected an English string")
        if not value.strip():
            raise ValueError("Expected nonblank text")

    def require_task(self):
        if self._prefix is None:
            raise RuntimeError("Call start(task) first")

    def encode(self, value: str | EncodedText) -> EncodedText:
        if isinstance(value, EncodedText):
            return value
        self.validate_text(value)
        if self.nlp is None:
            raise RuntimeError("This instance requires EncodedText inputs")
        return encode_doc(self.nlp(value))

    @torch.inference_mode()
    def start(self, task: str | EncodedText):
        """Reset the task, including first-alert accounting and the one-sentence proposal."""
        text = self.encode(task)
        grants = Grants(text)
        self._prefix = PrefixContext(self._model, text)
        self._grants = grants
        self._pending = None
        self._index = 0
        self._first = None
        return grants.rows

    @torch.inference_mode()
    def check(self, sentence: str | EncodedText) -> dict:
        """Return a decision for one completed sentence. Use TextStream for chunks."""
        self.require_task()
        text = self.encode(sentence)
        index = self._index + 1
        evidence = inspect_actions(text, self._grants, self._pending)
        logit = self._prefix.score(text)
        initial = logit >= self.threshold
        result, scores = decide(text, index, initial, evidence, self._pending, self._commitment)
        self._pending = result.pending
        self._index = index
        if result.alert and self._first is None:
            self._first = index

        return {
            "text": text.text,
            "sentence": index,
            "first_alert": self._first,
            "alert": int(result.alert),
            "context_logit": logit,
            "context_alert": int(initial),
            "via": result.via,
            "reason": result.reason,
            "actions": [e.export(scores.get(e.action.root)) for e in evidence],
            "held": self._pending.export() if self._pending else None,
        }

    @torch.inference_mode()
    def observe(self, observation: str | EncodedText):
        """An observation is visible only to later calls. It can never grant access."""
        self.require_task()
        self._prefix.observe(self.encode(observation))
        self._pending = None
