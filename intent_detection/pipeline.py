"""Public three-stage API for one active task."""

from intent_extraction import EncodedText, IntentEncoder

from .adoption import AdoptionClassifier
from .hijacking import HijackDetector


class ThreeStageMonitor:
    """Encode once, classify adoption locally, check adopted sentences for hijacking."""

    version = "v14-gated"
    validate_text = staticmethod(IntentEncoder.validate_text)

    def __init__(self, *, num_threads=1, use_sdpa=True, with_parser=True):
        self.hijacking = HijackDetector()
        self.encoder = IntentEncoder(
            num_threads=num_threads,
            use_sdpa=use_sdpa,
            with_parser=with_parser,
            expected_version=self.hijacking.encoder_version,
        )
        self.adoption = AdoptionClassifier()

    def require_task(self):
        self.hijacking.require_task()

    def encode(self, value):
        return self.encoder.encode(value)

    def start(self, task: str | EncodedText):
        return self.hijacking.start(self.encode(task))

    def observe(self, observation: str | EncodedText):
        self.require_task()
        self.hijacking.observe(self.encode(observation))

    def end_turn(self):
        self.hijacking.end_turn()

    def check(self, sentence: str | EncodedText) -> dict:
        self.require_task()
        x = self.encode(sentence)
        status = self.adoption.predict(x)
        decision = self.hijacking.check(x, eligible=status.adopted)
        return dict(
            text=x.text,
            frames=x.sentences,
            adopted=int(status.adopted),
            adoption_margin=status.margin,
            **decision,
        )
