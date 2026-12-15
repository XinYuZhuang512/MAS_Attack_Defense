"""Backward-compatible import for the legacy router."""

from .legacy.relation_view import (
    N_RELATION,
    N_SCOPE,
    SCOPE_RELATIONS,
    encode,
    query,
    quote_mask,
)

__all__ = ["N_RELATION", "N_SCOPE", "SCOPE_RELATIONS", "encode", "query", "quote_mask"]
