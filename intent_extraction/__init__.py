"""English intent extraction. Older research backends load only on explicit use."""

from importlib import import_module

from .encoding import IntentEncoder
from .schema import (
    Argument,
    Cue,
    EncodedText,
    IntentFrame,
    IntentMetadata,
    Scope,
    SentenceIntents,
)
from .trf import TrfIntentExtractor

DefaultIntentExtractor = TrfIntentExtractor

_LEGACY = {
    "StringStepScreen": "string_screen",
    "SingleTreeIntentExtractor": "single_tree",
    "PCFGIntentExtractor": "probabilistic",
    "StanzaBeamExtractor": "stanza_beam",
    "IntentExtractor": "extractor",
    "chain_frames": "extractor",
    "project_frames": "extractor",
}
__all__ = [
    "IntentEncoder",
    "EncodedText",
    "SentenceIntents",
    "IntentFrame",
    "Argument",
    "Scope",
    "Cue",
    "IntentMetadata",
    "DefaultIntentExtractor",
    "TrfIntentExtractor",
] + list(_LEGACY)


def __getattr__(name):
    if name not in _LEGACY:
        raise AttributeError(name)
    return getattr(import_module("." + _LEGACY[name], __name__), name)
