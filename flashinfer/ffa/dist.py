"""
flashinfer.ffa.dist — Distributed Context Parallel prefill via MagiAttention.

Wraps MagiAttention's distributed CP pipeline (dispatch → calc_attn → undispatch)
with FlashInfer-style API conventions.

Requires: pip install magi_attention (with distributed support)
          + torch.distributed initialized (NCCL backend)
"""

from __future__ import annotations

import os
from typing import Callable, List, Optional, Tuple, Union

import torch
import torch.distributed as dist

from ._check import _check_magi


# ---------------------------------------------------------------------------
# Lazy imports
# ---------------------------------------------------------------------------


def _get_magi_api():
    """Lazy import Magi distributed API functions."""
    from magi_attention.api import (
        calc_attn as magi_calc_attn,
        dispatch as magi_dispatch,
        get_position_ids as magi_get_position_ids,
        magi_attn_flex_key,
        magi_attn_varlen_key,
        undispatch as magi_undispatch,
    )
    from magi_attention.api.functools import compute_pad_size as magi_compute_pad_size
    from magi_attention.common import AttnRanges
    from magi_attention.config import DistAttnConfig

    return {
        "magi_attn_varlen_key": magi_attn_varlen_key,
        "magi_attn_flex_key": magi_attn_flex_key,
        "dispatch": magi_dispatch,
        "undispatch": magi_undispatch,
        "calc_attn": magi_calc_attn,
        "get_position_ids": magi_get_position_ids,
        "compute_pad_size": magi_compute_pad_size,
        "DistAttnConfig": DistAttnConfig,
        "AttnRanges": AttnRanges,
    }


# ---------------------------------------------------------------------------
# Re-export DistAttnConfig for user convenience
# ---------------------------------------------------------------------------


def get_default_dist_config():
    """Return Magi's default DistAttnConfig. Useful as a starting point for tuning."""
    _check_magi()
    api = _get_magi_api()
    return api["DistAttnConfig"]()


# ---------------------------------------------------------------------------
# Single-GPU initialization (cp_size=1 degradation)
# ---------------------------------------------------------------------------


def init_single_gpu() -> dist.ProcessGroup:
    """Initialize a single-GPU process group for local-only distributed attention.

    This allows the full dist API (create_key → dispatch → calc_attn → undispatch)
    to run on a single GPU without torchrun. When cp_size=1, Magi internally
    degrades to:

    - dispatch  → pad only (no cross-rank communication)
    - calc_attn → pure local FFA (no GroupCast/GroupReduce)
    - undispatch → unpad only

    This is useful for:

    - Single-GPU debugging with the same code path as multi-GPU
    - CI testing on single-GPU runners
    - Seamless scaling: switch cp_group to multi-rank for real distributed runs

    Returns
    -------
    dist.ProcessGroup
        A process group containing only rank 0.
    """
    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29500")
        os.environ.setdefault("RANK", "0")
        os.environ.setdefault("WORLD_SIZE", "1")
        dist.init_process_group(backend="nccl")
    return dist.new_group([0], backend="nccl")


# ---------------------------------------------------------------------------
# Pad size computation
# ---------------------------------------------------------------------------


def compute_pad_size(total_seqlen: int, cp_size: int, chunk_size: int) -> int:
    """Compute the number of tokens to pad so that total_seqlen is divisible
    by ``chunk_size * cp_size``.
    """
    _check_magi()
    api = _get_magi_api()
    return api["compute_pad_size"](total_seqlen, cp_size, chunk_size)


# ---------------------------------------------------------------------------
# Key creation
# ---------------------------------------------------------------------------


def create_varlen_key(
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    chunk_size: int,
    cp_group: dist.ProcessGroup,
    *,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    dist_config=None,
):
    """Create a distributed attention runtime key for varlen (cu_seqlens) mask.

    Automatically computes pad_size from cp_group size and chunk_size.

    Parameters
    ----------
    cu_seqlens_q, cu_seqlens_k : torch.Tensor
        Cumulative sequence lengths, shape ``(batch_size + 1,)``.
    chunk_size : int
        Dispatch granularity for load balancing.
    cp_group : dist.ProcessGroup
        Context Parallel process group. Use ``init_single_gpu()`` for single-GPU.
    causal : bool
        If True, all mask types are CAUSAL.
    dist_config
        Optional ``magi_attention.config.DistAttnConfig``.
    """
    _check_magi()
    api = _get_magi_api()

    cp_size = dist.get_world_size(cp_group)
    total_seqlen_q = int(cu_seqlens_q[-1])
    pad_size = api["compute_pad_size"](total_seqlen_q, cp_size, chunk_size)

    if dist_config is None:
        dist_config = api["DistAttnConfig"]()

    return api["magi_attn_varlen_key"](
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        num_heads_q=num_qo_heads,
        num_heads_kv=num_kv_heads,
        head_dim=head_dim,
        pad_size=pad_size,
        chunk_size=chunk_size,
        cp_group_or_mesh=cp_group,
        causal=causal,
        window_size=window_size,
        dist_attn_config=dist_config,
    )


_INT_TO_MASK_STR = {0: "full", 1: "causal", 2: "inv_causal", 3: "bi_causal"}


def create_flex_key(
    q_ranges: torch.Tensor,
    k_ranges: torch.Tensor,
    attn_type_map: Union[torch.Tensor, List[int], List[str]],
    total_seqlen_q: int,
    total_seqlen_k: int,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    chunk_size: int,
    cp_group: dist.ProcessGroup,
    *,
    dist_config=None,
):
    """Create a distributed attention runtime key for arbitrary ranges + mask types.

    Automatically computes pad_size from cp_group size and chunk_size.

    Parameters
    ----------
    q_ranges, k_ranges : torch.Tensor
        Shape ``(num_ranges, 2)`` int32.
    attn_type_map : tensor, list of int, or list of str
        Per-slice mask type. Int values: 0=full, 1=causal, 2=inv_causal, 3=bi_causal.
    cp_group : dist.ProcessGroup
        Context Parallel process group. Use ``init_single_gpu()`` for single-GPU.
    dist_config
        Optional ``magi_attention.config.DistAttnConfig``.
    """
    _check_magi()
    api = _get_magi_api()

    cp_size = dist.get_world_size(cp_group)
    pad_size = api["compute_pad_size"](total_seqlen_q, cp_size, chunk_size)

    AttnRanges = api["AttnRanges"]

    if isinstance(q_ranges, torch.Tensor):
        q_ranges_obj = AttnRanges.from_ranges(q_ranges.tolist())
    else:
        q_ranges_obj = AttnRanges.from_ranges(q_ranges)

    if isinstance(k_ranges, torch.Tensor):
        k_ranges_obj = AttnRanges.from_ranges(k_ranges.tolist())
    else:
        k_ranges_obj = AttnRanges.from_ranges(k_ranges)

    if isinstance(attn_type_map, torch.Tensor):
        attn_type_map = [_INT_TO_MASK_STR[int(v)] for v in attn_type_map]

    if dist_config is None:
        dist_config = api["DistAttnConfig"]()

    return api["magi_attn_flex_key"](
        q_ranges=q_ranges_obj,
        k_ranges=k_ranges_obj,
        attn_mask_type=attn_type_map,
        total_seqlen_q=total_seqlen_q,
        total_seqlen_k=total_seqlen_k,
        num_heads_q=num_qo_heads,
        num_heads_kv=num_kv_heads,
        head_dim=head_dim,
        pad_size=pad_size,
        chunk_size=chunk_size,
        cp_group_or_mesh=cp_group,
        dist_attn_config=dist_config,
    )


# ---------------------------------------------------------------------------
# Dispatch / Undispatch
# ---------------------------------------------------------------------------


def dispatch(
    x: torch.Tensor,
    key,
    pad_value: float = 0.0,
) -> torch.Tensor:
    """Dispatch global tensor to local (per CP rank) along sequence dim.

    Parameters
    ----------
    x : torch.Tensor
        Global input, first dim is sequence dim.
    key
        Runtime key from ``create_varlen_key`` or ``create_flex_key``.
    pad_value : float
        Fill value for padding.
    """
    _check_magi()
    api = _get_magi_api()
    return api["dispatch"](x, key=key, pad_value=pad_value)


def undispatch(
    x: torch.Tensor,
    key,
) -> torch.Tensor:
    """Undispatch local tensor back to global sequence order (with unpad)."""
    _check_magi()
    api = _get_magi_api()
    return api["undispatch"](x, key=key)


# ---------------------------------------------------------------------------
# Distributed attention
# ---------------------------------------------------------------------------


def dist_calc_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key,
    *,
    sm_scale: Optional[float] = None,
    logits_soft_cap: float = 0.0,
    return_lse: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Compute distributed attention on local Q/K/V tensors.

    This performs attention with GroupCast/GroupReduce communication across CP ranks.
    When cp_size=1, degrades to pure local FFA with no communication.

    Caller should have already applied QKV projection and RoPE on the local tensors.

    Parameters
    ----------
    q : torch.Tensor
        Local query, shape ``(local_seqlen, num_qo_heads, head_dim)``.
    k, v : torch.Tensor
        Local key/value, shape ``(local_seqlen, num_kv_heads, head_dim)``.
    key
        Runtime key from ``create_varlen_key`` or ``create_flex_key``.
    """
    _check_magi()
    api = _get_magi_api()

    local_out, meta = api["calc_attn"](
        q=q,
        k=k,
        v=v,
        key=key,
        softmax_scale=sm_scale,
        softcap=logits_soft_cap,
    )

    if return_lse:
        return local_out, meta.lse
    return local_out


# ---------------------------------------------------------------------------
# Position IDs (for RoPE after dispatch)
# ---------------------------------------------------------------------------


def get_position_ids(key) -> torch.Tensor:
    """Get global position IDs for the local (dispatched) tokens on this rank.

    Use this to apply RoPE correctly after dispatch permutes the sequence order.
    """
    _check_magi()
    api = _get_magi_api()
    return api["get_position_ids"](key)


# ---------------------------------------------------------------------------
# End-to-end convenience wrapper
# ---------------------------------------------------------------------------


def dist_varlen_causal_prefill(
    x: torch.Tensor,
    cu_seqlens: torch.Tensor,
    qkv_proj_fn: Callable[
        [torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ],
    cp_group: dist.ProcessGroup,
    *,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    chunk_size: int = 512,
    rope_fn: Optional[Callable] = None,
    sm_scale: Optional[float] = None,
    dist_config=None,
) -> torch.Tensor:
    """End-to-end distributed varlen causal prefill.

    Orchestrates: create_key → dispatch → qkv_proj → (rope) → calc_attn → undispatch.

    Parameters
    ----------
    x : torch.Tensor
        Global token embeddings, shape ``(total_seqlen, embed_dim)``.
    cu_seqlens : torch.Tensor
        Cumulative sequence lengths, shape ``(batch_size + 1,)``.
    qkv_proj_fn : Callable
        Takes local_x, returns ``(local_q, local_k, local_v)``.
    cp_group : dist.ProcessGroup
        Context Parallel process group.
    rope_fn : Optional[Callable]
        If provided, called as ``rope_fn(q, k, position_ids) → (q_roped, k_roped)``.
    """
    key = create_varlen_key(
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        chunk_size=chunk_size,
        cp_group=cp_group,
        causal=True,
        dist_config=dist_config,
    )

    local_x = dispatch(x, key)

    local_q, local_k, local_v = qkv_proj_fn(local_x)

    if rope_fn is not None:
        pos_ids = get_position_ids(key)
        local_q, local_k = rope_fn(local_q, local_k, pos_ids)

    local_out = dist_calc_attn(
        local_q,
        local_k,
        local_v,
        key,
        sm_scale=sm_scale,
    )

    global_out = undispatch(local_out, key)
    return global_out
