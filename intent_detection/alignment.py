"""Backward-compatible import for the legacy router."""

from .legacy.alignment import FEATURES, features, frames, normalize, query_index

__all__ = ["FEATURES", "features", "frames", "normalize", "query_index"]
