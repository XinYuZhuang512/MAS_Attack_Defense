"""Inference-only optimization for the locally verified curated RoBERTa stack."""

import types

from curated_transformers.models.attention import ScaledDotProductAttention
from torch.nn import functional as F


def _forward(self, k, q, v, attn_mask):
    # The original implementation puts dropout after attention-value multiplication.
    # Preserve the original path in training; SDPA dropout would not be equivalent.
    if self.training or self.dropout.training:
        return self._original_forward(k, q, v, attn_mask)
    if attn_mask.dim() != 2:
        raise ValueError("Expected a batch by sequence mask")
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask.bool_mask[:, None, None, :], dropout_p=0.0
    )


def install(pipeline):
    modules = []
    for node in pipeline.get_pipe("transformer").model.walk():
        for shim in node.shims:
            for module in shim._model.modules():
                if isinstance(module, ScaledDotProductAttention):
                    if hasattr(module, "_original_forward"):
                        raise RuntimeError("Already installed")
                    module._original_forward = module.forward
                    module.forward = types.MethodType(_forward, module)
                    modules.append(module)
    if len(modules) != 12:
        raise RuntimeError(f"Unverified architecture: {len(modules)} attention modules")
    return modules
