"""flashinfer.ffa — MagiAttention Flex-Flash-Attention integration for FlashInfer."""

from ._core import (
    FFAMaskType,
    causal_prefill,
    causal_ranges,
    flex_prefill,
    full_ranges,
    varlen_causal_prefill,
    varlen_causal_ranges,
)

from . import dist as dist

__all__ = [
    "FFAMaskType",
    "flex_prefill",
    "causal_prefill",
    "varlen_causal_prefill",
    "causal_ranges",
    "full_ranges",
    "varlen_causal_ranges",
    "dist",
]
