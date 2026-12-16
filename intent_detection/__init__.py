"""Sentence-level intent monitoring. Import the previous baseline only on request."""

__all__ = [
    "IntentDetector",
    "IntentMonitor",
    "ThreeStageMonitor",
    "IntentEncoder",
    "AdoptionClassifier",
    "HijackDetector",
]


def __getattr__(name):
    if name == "ThreeStageMonitor":
        from .pipeline import ThreeStageMonitor

        return ThreeStageMonitor
    if name == "IntentEncoder":
        from intent_extraction import IntentEncoder

        return IntentEncoder
    if name == "AdoptionClassifier":
        from .adoption import AdoptionClassifier

        return AdoptionClassifier
    if name == "HijackDetector":
        from .hijacking import HijackDetector

        return HijackDetector
    if name == "IntentMonitor":
        from .monitor import IntentMonitor

        return IntentMonitor
    if name == "IntentDetector":
        from .legacy import IntentDetector

        return IntentDetector
    raise AttributeError(name)
