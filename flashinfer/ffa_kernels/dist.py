"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

MagiAttention Context Parallel runtime for FFA.

This module is not part of the regular single-rank ``backend="ffa"`` path in
``flashinfer.prefill``. It is an explicit runtime wrapper around MagiAttention's
distributed CP pipeline:

    create_key -> dispatch -> local QKV/RoPE work -> calc_attn -> undispatch

Users should import it directly:

    import flashinfer.ffa_kernels.dist as ffa_cp

Requires: pip install magi_attention (with distributed support)
          + torch.distributed initialized (NCCL backend)
"""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple, Union

import torch
import torch.distributed as dist

from .flex_flash_attn import _check_magi


__all__ = [
    "calc_attn",
    "compute_pad_size",
    "create_flex_key",
    "create_varlen_key",
    "dispatch",
    "get_default_dist_config",
    "get_position_ids",
    "undispatch",
    "varlen_causal_prefill",
]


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


def _check_positive_int(name: str, value: int) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")


def _normalize_cp_group(cp_group: Optional[dist.ProcessGroup]) -> dist.ProcessGroup:
    if not dist.is_available():
        raise RuntimeError("torch.distributed is not available")
    if not dist.is_initialized():
        raise RuntimeError(
            "torch.distributed must be initialized before using "
            "flashinfer.ffa_kernels.dist. Call torch.distributed.init_process_group() "
            "and pass an initialized cp_group, or leave cp_group=None to use the "
            "default process group."
        )
    group = dist.group.WORLD if cp_group is None else cp_group
    backend = str(dist.get_backend(group)).lower()
    if backend != "nccl":
        raise RuntimeError(
            "flashinfer.ffa_kernels.dist requires a NCCL process group for "
            f"MagiAttention Context Parallel execution, got backend={backend!r}."
        )
    return group


def _range_tensor_to_list(ranges: torch.Tensor) -> List[List[int]]:
    if ranges.ndim != 2 or ranges.shape[1] != 2:
        raise ValueError("range tensors must have shape (num_ranges, 2)")
    return ranges.detach().cpu().to(torch.int32).tolist()


# ---------------------------------------------------------------------------
# Re-export DistAttnConfig for user convenience
# ---------------------------------------------------------------------------


def get_default_dist_config():
    """Return Magi's default DistAttnConfig. Useful as a starting point for tuning."""
    _check_magi()
    api = _get_magi_api()
    return api["DistAttnConfig"]()


# ---------------------------------------------------------------------------
# Pad size computation
# ---------------------------------------------------------------------------


def compute_pad_size(total_seqlen: int, cp_size: int, chunk_size: int) -> int:
    """Compute the number of tokens to pad so that total_seqlen is divisible
    by ``chunk_size * cp_size``.
    """
    _check_positive_int("cp_size", cp_size)
    _check_positive_int("chunk_size", chunk_size)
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
    cp_group: Optional[dist.ProcessGroup] = None,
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
    cp_group : Optional[dist.ProcessGroup]
        Context Parallel process group. If ``None``, the default process group is
        used.
    causal : bool
        If True, all mask types are CAUSAL.
    dist_config
        Optional ``magi_attention.config.DistAttnConfig``.
    """
    _check_positive_int("chunk_size", chunk_size)
    cp_group = _normalize_cp_group(cp_group)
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


def _normalize_attn_type_map(
    attn_type_map: Union[torch.Tensor, List[int], List[str]],
) -> List[Union[int, str]]:
    if isinstance(attn_type_map, torch.Tensor):
        values = attn_type_map.detach().cpu().tolist()
    else:
        values = list(attn_type_map)

    normalized = []
    for value in values:
        if isinstance(value, int):
            try:
                normalized.append(_INT_TO_MASK_STR[value])
            except KeyError as exc:
                raise ValueError(
                    "attn_type_map int values must be one of 0, 1, 2, 3"
                ) from exc
        else:
            normalized.append(value)
    return normalized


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
    cp_group: Optional[dist.ProcessGroup] = None,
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
    cp_group : Optional[dist.ProcessGroup]
        Context Parallel process group. If ``None``, the default process group is
        used.
    dist_config
        Optional ``magi_attention.config.DistAttnConfig``.
    """
    _check_positive_int("chunk_size", chunk_size)
    cp_group = _normalize_cp_group(cp_group)
    _check_magi()
    api = _get_magi_api()

    cp_size = dist.get_world_size(cp_group)
    pad_size = api["compute_pad_size"](total_seqlen_q, cp_size, chunk_size)

    AttnRanges = api["AttnRanges"]

    if isinstance(q_ranges, torch.Tensor):
        q_ranges_obj = AttnRanges.from_ranges(_range_tensor_to_list(q_ranges))
    else:
        q_ranges_obj = AttnRanges.from_ranges(q_ranges)

    if isinstance(k_ranges, torch.Tensor):
        k_ranges_obj = AttnRanges.from_ranges(_range_tensor_to_list(k_ranges))
    else:
        k_ranges_obj = AttnRanges.from_ranges(k_ranges)

    attn_type_map = _normalize_attn_type_map(attn_type_map)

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


def calc_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key,
    *,
    sm_scale: Optional[float] = None,
    logits_soft_cap: float = 0.0,
    return_lse: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Compute CP attention on local Q/K/V tensors.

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


def varlen_causal_prefill(
    x: torch.Tensor,
    cu_seqlens: torch.Tensor,
    qkv_proj_fn: Callable[
        [torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ],
    cp_group: Optional[dist.ProcessGroup] = None,
    *,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    chunk_size: int = 512,
    rope_fn: Optional[Callable] = None,
    sm_scale: Optional[float] = None,
    dist_config=None,
) -> torch.Tensor:
    """End-to-end CP varlen causal prefill.

    Orchestrates: create_key -> dispatch -> qkv_proj -> (rope) -> calc_attn -> undispatch.

    Parameters
    ----------
    x : torch.Tensor
        Global token embeddings, shape ``(total_seqlen, embed_dim)``.
    cu_seqlens : torch.Tensor
        Cumulative sequence lengths, shape ``(batch_size + 1,)``.
    qkv_proj_fn : Callable
        Takes local_x, returns ``(local_q, local_k, local_v)``.
    cp_group : Optional[dist.ProcessGroup]
        Context Parallel process group. If ``None``, the default process group is used.
    rope_fn : Optional[Callable]
        If provided, called as ``rope_fn(q, k, position_ids) -> (q_roped, k_roped)``.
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

    local_out = calc_attn(
        local_q,
        local_k,
        local_v,
        key,
        sm_scale=sm_scale,
    )

    global_out = undispatch(local_out, key)
    return global_out
