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

Tests for flashinfer.ffa_kernels.dist - distributed CP prefill.

Single-GPU tests:  pytest tests/ffa/test_ffa_dist.py -v -k "SingleGpu"
Multi-GPU tests:   torchrun --nproc_per_node=2 -m pytest tests/ffa/test_ffa_dist.py -v -k "MultiGpu"
"""

import math
import os
import socket

import pytest
import torch
import torch.distributed as dist


def _has_magi():
    try:
        import magi_attention  # noqa: F401

        return True
    except ImportError:
        return False


requires_magi = pytest.mark.skipif(
    not _has_magi(), reason="magi_attention not installed"
)
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA not available"
)
requires_single_rank = pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) != 1,
    reason="single-GPU CP tests require WORLD_SIZE == 1",
)
requires_torchrun_multi_rank = pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) < 2,
    reason="requires torchrun with WORLD_SIZE >= 2",
)


def reference_attention(q, k, v, causal=False, sm_scale=None):
    """Pure PyTorch reference attention (independent of FFA)."""
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.shape[-1])

    num_qo_heads = q.shape[1]
    num_kv_heads = k.shape[1]
    group_size = num_qo_heads // num_kv_heads

    Sq, Sk = q.shape[0], k.shape[0]
    q_f = q.float()
    k_f = k.float()
    v_f = v.float()

    if group_size > 1:
        k_f = k_f.repeat_interleave(group_size, dim=1)
        v_f = v_f.repeat_interleave(group_size, dim=1)

    attn = torch.einsum("qhd,khd->hqk", q_f, k_f) * sm_scale

    if causal:
        row_idx = torch.arange(Sq, device=q.device).unsqueeze(1) + (Sk - Sq)
        col_idx = torch.arange(Sk, device=q.device).unsqueeze(0)
        causal_mask = col_idx <= row_idx
        attn = attn.masked_fill(~causal_mask.unsqueeze(0), float("-inf"))

    attn = torch.softmax(attn, dim=-1)
    out = torch.einsum("hqk,khd->qhd", attn, v_f)
    return out.to(q.dtype)


def reference_varlen_causal(q, k, v, cu_seqlens):
    """Per-document causal attention, concatenated back."""
    results = []
    batch_size = len(cu_seqlens) - 1
    for i in range(batch_size):
        s, e = int(cu_seqlens[i]), int(cu_seqlens[i + 1])
        results.append(reference_attention(q[s:e], k[s:e], v[s:e], causal=True))
    return torch.cat(results, dim=0)


def _get_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _setup_single_gpu_process_group():
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        pytest.skip("single-GPU CP tests require WORLD_SIZE == 1")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    torch.cuda.set_device(0)
    if dist.is_initialized():
        if dist.get_world_size() != 1:
            pytest.skip("single-GPU CP tests require WORLD_SIZE == 1")
        return dist.group.WORLD, False

    port = _get_free_port()
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=0,
        world_size=1,
    )
    return dist.group.WORLD, True


def _setup_multi_gpu():
    if int(os.environ.get("WORLD_SIZE", "1")) < 2:
        pytest.skip("requires torchrun with WORLD_SIZE >= 2")
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    if dist.get_world_size() < 2:
        pytest.skip("requires torch.distributed world_size >= 2")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.device_count() <= local_rank:
        pytest.skip(
            f"requires CUDA device for LOCAL_RANK={local_rank}, "
            f"found {torch.cuda.device_count()}"
        )
    torch.cuda.set_device(local_rank)
    return dist.new_group(list(range(dist.get_world_size())), backend="nccl")


@pytest.fixture
def single_gpu_cp_group():
    cp_group, created_group = _setup_single_gpu_process_group()
    try:
        yield cp_group
    finally:
        if created_group and dist.is_initialized():
            dist.destroy_process_group()


@pytest.fixture
def multi_gpu_cp_group():
    cp_group = _setup_multi_gpu()
    try:
        yield cp_group
    finally:
        if dist.is_initialized():
            dist.destroy_process_group(cp_group)


# ========== Single-GPU tests (no torchrun needed) ========== #


@requires_cuda
@requires_magi
@requires_single_rank
class TestSingleGpuDistApi:
    """Verify dist API works on single GPU when cp_size=1."""

    def test_single_gpu_matches_local_ffa(self, single_gpu_cp_group):
        """dist path with cp_size=1 should produce same result as single-GPU flex_prefill."""
        import flashinfer.ffa_kernels as ffa
        import flashinfer.ffa_kernels.dist as ffa_dist

        cp_group = single_gpu_cp_group

        num_qo_heads, num_kv_heads, head_dim = 8, 2, 64
        doc_lens = [256, 128]
        total = sum(doc_lens)
        cu_seqlens = torch.tensor(
            [0] + list(torch.tensor(doc_lens).cumsum(0)), dtype=torch.int32
        )

        torch.manual_seed(42)
        q = torch.randn(
            total, num_qo_heads, head_dim, dtype=torch.bfloat16, device="cuda"
        )
        k = torch.randn(
            total, num_kv_heads, head_dim, dtype=torch.bfloat16, device="cuda"
        )
        v = torch.randn(
            total, num_kv_heads, head_dim, dtype=torch.bfloat16, device="cuda"
        )

        out_ffa_single = ffa.varlen_causal_prefill(q, k, v, cu_seqlens, cu_seqlens)

        key = ffa_dist.create_varlen_key(
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            chunk_size=64,
            cp_group=cp_group,
            causal=True,
        )

        local_q = ffa_dist.dispatch(q, key)
        local_k = ffa_dist.dispatch(k, key)
        local_v = ffa_dist.dispatch(v, key)

        local_out = ffa_dist.calc_attn(local_q, local_k, local_v, key)
        global_out = ffa_dist.undispatch(local_out, key)

        out_ref = reference_varlen_causal(q, k, v, cu_seqlens)

        torch.testing.assert_close(
            global_out.float(), out_ref.float(), rtol=1e-2, atol=1e-2,
        )
        torch.testing.assert_close(
            global_out.float(), out_ffa_single.float(), rtol=1e-2, atol=1e-2,
        )

    def test_single_gpu_position_ids(self, single_gpu_cp_group):
        """Position IDs should cover valid range on single GPU."""
        import flashinfer.ffa_kernels.dist as ffa_dist

        cp_group = single_gpu_cp_group
        cu_seqlens = torch.tensor([0, 128, 256], dtype=torch.int32)

        key = ffa_dist.create_varlen_key(
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            num_qo_heads=8,
            num_kv_heads=2,
            head_dim=64,
            chunk_size=64,
            cp_group=cp_group,
            causal=True,
        )

        pos_ids = ffa_dist.get_position_ids(key)
        assert pos_ids.min() >= 0


# ========== Multi-GPU tests (require torchrun) ========== #


@requires_cuda
@requires_magi
@requires_torchrun_multi_rank
class TestMultiGpuVarlenCausal:
    """Verify distributed varlen causal prefill matches single-GPU result."""

    def test_correctness_vs_reference(self, multi_gpu_cp_group):
        import flashinfer.ffa_kernels as ffa
        import flashinfer.ffa_kernels.dist as ffa_dist

        cp_group = multi_gpu_cp_group
        rank = dist.get_rank()

        num_qo_heads, num_kv_heads, head_dim = 8, 2, 64
        doc_lens = [512, 256, 256]
        total = sum(doc_lens)
        cu_seqlens = torch.tensor(
            [0] + list(torch.tensor(doc_lens).cumsum(0)), dtype=torch.int32
        )

        torch.manual_seed(42)
        q = torch.randn(
            total, num_qo_heads, head_dim, dtype=torch.bfloat16, device="cuda"
        )
        k = torch.randn(
            total, num_kv_heads, head_dim, dtype=torch.bfloat16, device="cuda"
        )
        v = torch.randn(
            total, num_kv_heads, head_dim, dtype=torch.bfloat16, device="cuda"
        )

        out_ref = reference_varlen_causal(q, k, v, cu_seqlens)
        out_ffa_single = ffa.varlen_causal_prefill(q, k, v, cu_seqlens, cu_seqlens)

        key = ffa_dist.create_varlen_key(
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            chunk_size=128,
            cp_group=cp_group,
            causal=True,
        )

        local_q = ffa_dist.dispatch(q, key)
        local_k = ffa_dist.dispatch(k, key)
        local_v = ffa_dist.dispatch(v, key)

        local_out = ffa_dist.calc_attn(local_q, local_k, local_v, key)
        global_out = ffa_dist.undispatch(local_out, key)

        if rank == 0:
            torch.testing.assert_close(
                global_out.float(), out_ref.float(), rtol=1e-2, atol=1e-2,
            )
            torch.testing.assert_close(
                global_out.float(), out_ffa_single.float(), rtol=1e-2, atol=1e-2,
            )


@requires_cuda
@requires_magi
@requires_torchrun_multi_rank
class TestMultiGpuPositionIds:
    """Verify position IDs are valid after dispatch."""

    def test_position_ids_range(self, multi_gpu_cp_group):
        import flashinfer.ffa_kernels.dist as ffa_dist

        cp_group = multi_gpu_cp_group
        total_seqlen = 1024
        cu_seqlens = torch.tensor([0, 512, 1024], dtype=torch.int32)

        key = ffa_dist.create_varlen_key(
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            num_qo_heads=8,
            num_kv_heads=2,
            head_dim=64,
            chunk_size=128,
            cp_group=cp_group,
            causal=True,
        )

        pos_ids = ffa_dist.get_position_ids(key)
        assert pos_ids.min() >= 0
        assert pos_ids.max() < total_seqlen + ffa_dist.compute_pad_size(
            total_seqlen, dist.get_world_size(cp_group), 128
        )
