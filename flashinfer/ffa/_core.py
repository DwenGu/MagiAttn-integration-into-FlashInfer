"""
flashinfer.ffa._core — Single-GPU prefill via MagiAttention Flex-Flash-Attention.

Provides slice-based flexible masking for prefill / long-context forward-only attention.
Requires: pip install magi_attention
"""

from __future__ import annotations

import math
from typing import Optional, Tuple, Union

import torch

from ._check import _check_magi


def _get_ffa_func():
    from magi_attention.functional.flex_flash_attn import flex_flash_attn_func

    return flex_flash_attn_func


# ---------------------------------------------------------------------------
# Mask type constants (mirrors Magi AttnMaskType int encoding)
# ---------------------------------------------------------------------------


class FFAMaskType:
    """Integer constants for the ``attn_type_map`` tensor.

    - 0 = FULL
    - 1 = CAUSAL  (bottom-right aligned)
    - 2 = INVERSE_CAUSAL (top-left aligned)
    - 3 = BIDIRECTIONAL_CAUSAL (diagonal)
    """

    FULL: int = 0
    CAUSAL: int = 1
    INVERSE_CAUSAL: int = 2
    BIDIRECTIONAL_CAUSAL: int = 3


# ---------------------------------------------------------------------------
# Range generators
# ---------------------------------------------------------------------------


def causal_ranges(
    qo_len: int,
    kv_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate ``(q_ranges, k_ranges, attn_type_map)`` for a single causal segment."""
    q_ranges = torch.tensor([[0, qo_len]], dtype=torch.int32, device=device)
    k_ranges = torch.tensor([[0, kv_len]], dtype=torch.int32, device=device)
    attn_type_map = torch.tensor(
        [FFAMaskType.CAUSAL], dtype=torch.int32, device=device
    )
    return q_ranges, k_ranges, attn_type_map


def full_ranges(
    qo_len: int,
    kv_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate ``(q_ranges, k_ranges, attn_type_map)`` for a single full-attention segment."""
    q_ranges = torch.tensor([[0, qo_len]], dtype=torch.int32, device=device)
    k_ranges = torch.tensor([[0, kv_len]], dtype=torch.int32, device=device)
    attn_type_map = torch.tensor(
        [FFAMaskType.FULL], dtype=torch.int32, device=device
    )
    return q_ranges, k_ranges, attn_type_map


def varlen_causal_ranges(
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate ``(q_ranges, k_ranges, attn_type_map)`` for multi-document varlen causal.

    Parameters
    ----------
    cu_seqlens_q : torch.Tensor
        Cumulative sequence lengths for Q, shape ``(batch_size + 1,)``.
    cu_seqlens_k : torch.Tensor
        Cumulative sequence lengths for K, shape ``(batch_size + 1,)``.

    Each document ``i`` maps to one causal slice:
        q_range = [cu_seqlens_q[i], cu_seqlens_q[i+1])
        k_range = [cu_seqlens_k[i], cu_seqlens_k[i+1])
    """
    cu_q = cu_seqlens_q.to("cpu", dtype=torch.int32)
    cu_k = cu_seqlens_k.to("cpu", dtype=torch.int32)
    batch_size = len(cu_q) - 1
    assert len(cu_k) - 1 == batch_size, (
        "cu_seqlens_q and cu_seqlens_k must have same batch_size"
    )

    q_ranges_list = []
    k_ranges_list = []
    for i in range(batch_size):
        q_ranges_list.append([int(cu_q[i]), int(cu_q[i + 1])])
        k_ranges_list.append([int(cu_k[i]), int(cu_k[i + 1])])

    q_ranges = torch.tensor(q_ranges_list, dtype=torch.int32, device=device)
    k_ranges = torch.tensor(k_ranges_list, dtype=torch.int32, device=device)
    attn_type_map = torch.full(
        (batch_size,), FFAMaskType.CAUSAL, dtype=torch.int32, device=device
    )
    return q_ranges, k_ranges, attn_type_map


# ---------------------------------------------------------------------------
# Core API
# ---------------------------------------------------------------------------


def flex_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_ranges: torch.Tensor,
    k_ranges: torch.Tensor,
    attn_type_map: Optional[torch.Tensor] = None,
    *,
    kv_layout: str = "NHD",
    sm_scale: Optional[float] = None,
    logits_soft_cap: float = 0.0,
    deterministic: bool = False,
    pack_gqa: bool = False,
    return_lse: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Prefill attention using MagiAttention Flex-Flash-Attention kernels.

    Parameters
    ----------
    q : torch.Tensor
        Query tensor, shape ``(num_tokens_q, num_qo_heads, head_dim)``.
    k, v : torch.Tensor
        Key/value tensors.
        NHD layout: ``(num_tokens_kv, num_kv_heads, head_dim)``
        HND layout: ``(num_kv_heads, num_tokens_kv, head_dim)``
    q_ranges : torch.Tensor
        Shape ``(num_ranges, 2)`` int32, each row ``[start, end)``.
    k_ranges : torch.Tensor
        Shape ``(num_ranges, 2)`` int32, each row ``[start, end)``.
    attn_type_map : Optional[torch.Tensor]
        Shape ``(num_ranges,)`` int32. Per-slice mask type (see ``FFAMaskType``).
        None means FULL for all slices.
    kv_layout : str
        ``"NHD"`` (default) or ``"HND"``. HND is transposed internally.
    sm_scale : Optional[float]
        Softmax scale. Default ``1/sqrt(head_dim)``.
    logits_soft_cap : float
        Logits soft capping value. Default ``0.0`` (disabled).
    deterministic : bool
        Enable deterministic mode.
    pack_gqa : bool
        Pack GQA heads for small seqlen_q optimization.
    return_lse : bool
        Whether to return log-sum-exp.

    Returns
    -------
    If return_lse=False: ``out (num_tokens_q, num_qo_heads, head_dim)``
    If return_lse=True:  ``(out, lse)`` where lse shape ``(num_tokens_q, num_qo_heads)``
    """
    _check_magi()
    ffa_func = _get_ffa_func()

    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("q, k, v must be 3-D tensors (tokens, heads, head_dim)")
    if q_ranges.ndim != 2 or q_ranges.shape[1] != 2:
        raise ValueError("q_ranges must have shape (num_ranges, 2)")
    if k_ranges.ndim != 2 or k_ranges.shape[1] != 2:
        raise ValueError("k_ranges must have shape (num_ranges, 2)")
    if q_ranges.shape[0] != k_ranges.shape[0]:
        raise ValueError("q_ranges and k_ranges must have same num_ranges")
    if attn_type_map is not None and attn_type_map.shape[0] != q_ranges.shape[0]:
        raise ValueError("attn_type_map length must equal num_ranges")

    kv_layout = kv_layout.upper()
    if kv_layout == "HND":
        k = k.transpose(0, 1).contiguous()
        v = v.transpose(0, 1).contiguous()
    elif kv_layout != "NHD":
        raise ValueError(f"kv_layout must be 'NHD' or 'HND', got '{kv_layout}'")

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.shape[-1])

    device = q.device
    q_ranges = q_ranges.to(device=device, dtype=torch.int32)
    k_ranges = k_ranges.to(device=device, dtype=torch.int32)
    if attn_type_map is not None:
        attn_type_map = attn_type_map.to(device=device, dtype=torch.int32)

    out, meta = ffa_func(
        q,
        k,
        v,
        q_ranges=q_ranges,
        k_ranges=k_ranges,
        attn_type_map=attn_type_map,
        softmax_scale=sm_scale,
        softcap=logits_soft_cap,
        deterministic=deterministic,
        pack_gqa=pack_gqa,
        disable_fwd_atomic_reduction=False,
    )

    if return_lse:
        return out, meta.lse
    return out


# ---------------------------------------------------------------------------
# Convenience wrappers
# ---------------------------------------------------------------------------


def causal_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    kv_layout: str = "NHD",
    sm_scale: Optional[float] = None,
    logits_soft_cap: float = 0.0,
    return_lse: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Single-segment causal prefill via FFA.

    Equivalent to ``flashinfer.single_prefill_with_kv_cache(q, k, v, causal=True)``
    but routed through the MagiAttention FFA kernel.
    """
    qo_len = q.shape[0]
    kv_len = k.shape[1] if kv_layout.upper() == "HND" else k.shape[0]
    qr, kr, atm = causal_ranges(qo_len, kv_len, q.device)
    return flex_prefill(
        q,
        k,
        v,
        qr,
        kr,
        atm,
        kv_layout=kv_layout,
        sm_scale=sm_scale,
        logits_soft_cap=logits_soft_cap,
        return_lse=return_lse,
    )


def varlen_causal_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    kv_layout: str = "NHD",
    sm_scale: Optional[float] = None,
    logits_soft_cap: float = 0.0,
    return_lse: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Multi-document varlen causal prefill via FFA.

    Each document is a separate causal slice.
    """
    qr, kr, atm = varlen_causal_ranges(cu_seqlens_q, cu_seqlens_k, q.device)
    return flex_prefill(
        q,
        k,
        v,
        qr,
        kr,
        atm,
        kv_layout=kv_layout,
        sm_scale=sm_scale,
        logits_soft_cap=logits_soft_cap,
        return_lse=return_lse,
    )
