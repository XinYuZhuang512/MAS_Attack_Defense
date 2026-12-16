"""v0.1 online monitor, also used as the context and authorization branch of v14."""

import torch

from intent_extraction import EncodedText, IntentEncoder

from .authorization import Grants
from .checkpoints import Checkpoints
from .commitment import CommitmentModel
from .decision import decide, hold_proposal, inspect_actions, reported_action
from .network import Detector
from .state import PrefixContext


class IntentMonitor(IntentEncoder):
    """One active trajectory. Call start, check each sentence, then observe returns.

    The raw-text and pre-encoded entry points share the same decision path.
    No gold labels, future observations or evaluation caches enter the model.
    """

    def __init__(self, *, num_threads=1, use_sdpa=True, readout="auto", with_parser=True):
        assets = Checkpoints()
        super().__init__(
            num_threads=num_threads,
            use_sdpa=use_sdpa,
            with_parser=with_parser,
            expected_version=assets.encoder_version,
        )
        self.encoder_version = assets.encoder_version
        self.version = assets.version
        self.threshold = assets.threshold
        self._model = assets.model(Detector("joint"), "context")
        self._commitment = CommitmentModel(assets, readout)
        self._prefix = None

    def require_task(self):
        if self._prefix is None:
            raise RuntimeError("Call start(task) first")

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
    def remember(self, sentence: str | EncodedText):
        """Keep the prefix and any reported proposal, without issuing a decision.

        A reported action can be accepted in the next sentence. Only this case
        needs the original proposal risk bit before the next sentence arrives.
        """
        self.require_task()
        text = self.encode(sentence)
        evidence = inspect_actions(text, self._grants, self._pending)
        proposal = reported_action(text, evidence)
        if proposal is None:
            self._prefix.remember(text)
            self._pending = None
        else:
            initial = self._prefix.score(text) >= self.threshold
            self._pending = hold_proposal(self._index + 1, proposal, initial)
        self._index += 1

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
