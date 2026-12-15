"""Sentence-level intent monitoring. Import the previous baseline only on request."""

__all__ = ["IntentDetector", "IntentMonitor"]


def __getattr__(name):
    if name == "IntentMonitor":
        from .monitor import IntentMonitor

        return IntentMonitor
    if name == "IntentDetector":
        from .legacy import IntentDetector

        return IntentDetector
    raise AttributeError(name)
