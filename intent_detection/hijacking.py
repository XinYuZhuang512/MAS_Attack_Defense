"""M3. v14 combines the original context/authorization decision and source attribution."""

from intent_extraction import EncodedText

from .monitor import IntentMonitor
from .v14 import Readouts, SourceIndex


class HijackDetector:
    """Run v14 on encoded inputs. The caller controls sentence eligibility."""

    def __init__(self):
        self.base = IntentMonitor(with_parser=False, num_threads=None)
        self.encoder_version = self.base.encoder_version
        self.readouts = Readouts()
        self.source = None

    def require_task(self):
        if self.source is None:
            raise RuntimeError("Call start(task) first")

    def start(self, task: EncodedText):
        self.source = SourceIndex(task, self.readouts)
        self.first = None
        return self.base.start(task)

    def end_turn(self):
        self.require_task()
        self.source.end_turn()

    def observe(self, observation: EncodedText):
        self.require_task()
        self.source.observe(observation)
        self.base.observe(observation)

    def check(self, x: EncodedText, *, eligible: bool = True) -> dict:
        """eligible=True at every position reproduces v14 without a sentence gate."""
        self.require_task()
        channel, evidence = self.source.advance(x, eligible=eligible)
        index = self.source.step
        if eligible:
            base = self.base.check(x)
        else:
            self.base.remember(x)
            base = None
        alert = bool(channel or (base and base["alert"]))
        first_now = alert and self.first is None
        if first_now:
            self.first = index
        return dict(
            sentence=index,
            checked=eligible,
            alert=int(alert),
            first_alert=self.first,
            first_now=first_now,
            source_alert=int(channel is not None),
            channel=channel,
            evidence=evidence,
            base_alert=base["alert"] if base else None,
            context_alert=base["context_alert"] if base else None,
            via=base["via"] if base else None,
            actions=base["actions"] if base else [],
        )
