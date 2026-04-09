"""
Tests for flashinfer.ffa — MagiAttention FFA single-GPU integration.

Run: pytest tests/ffa/test_ffa_prefill.py -v
Requires: magi_attention installed + CUDA GPU
"""

import math

import pytest
import torch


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


def reference_attention(q, k, v, causal=False, sm_scale=None):
    """Naive PyTorch reference for correctness checking."""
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


@requires_cuda
@requires_magi
class TestFFACausalPrefill:
    """Test causal_prefill against naive reference."""

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("qo_len,kv_len", [(128, 128), (64, 256), (512, 512)])
    @pytest.mark.parametrize("num_qo_heads,num_kv_heads", [(32, 32), (32, 8)])
    def test_causal_single(self, dtype, qo_len, kv_len, num_qo_heads, num_kv_heads):
        import flashinfer.ffa as ffa

        head_dim = 128
        torch.manual_seed(42)
        q = torch.randn(qo_len, num_qo_heads, head_dim, dtype=dtype, device="cuda")
        k = torch.randn(kv_len, num_kv_heads, head_dim, dtype=dtype, device="cuda")
        v = torch.randn(kv_len, num_kv_heads, head_dim, dtype=dtype, device="cuda")

        out_ffa = ffa.causal_prefill(q, k, v)
        out_ref = reference_attention(q, k, v, causal=True)

        torch.testing.assert_close(
            out_ffa.float(), out_ref.float(), rtol=1e-2, atol=1e-2
        )


@requires_cuda
@requires_magi
class TestFFAFlexPrefill:
    """Test flex_prefill with explicit ranges."""

    def test_full_attention(self):
        import flashinfer.ffa as ffa

        dtype = torch.float16
        qo_len, kv_len = 128, 128
        num_heads, head_dim = 8, 64
        torch.manual_seed(0)
        q = torch.randn(qo_len, num_heads, head_dim, dtype=dtype, device="cuda")
        k = torch.randn(kv_len, num_heads, head_dim, dtype=dtype, device="cuda")
        v = torch.randn(kv_len, num_heads, head_dim, dtype=dtype, device="cuda")

        qr, kr, atm = ffa.full_ranges(qo_len, kv_len, q.device)
        out = ffa.flex_prefill(q, k, v, qr, kr, atm)
        out_ref = reference_attention(q, k, v, causal=False)

        torch.testing.assert_close(
            out.float(), out_ref.float(), rtol=1e-2, atol=1e-2
        )

    def test_varlen_causal(self):
        import flashinfer.ffa as ffa

        dtype = torch.bfloat16
        num_heads, head_dim = 16, 128

        doc_lens = [64, 128, 32]
        total = sum(doc_lens)
        cu_seqlens = torch.tensor(
            [0] + list(torch.tensor(doc_lens).cumsum(0)), dtype=torch.int32
        )

        torch.manual_seed(7)
        q = torch.randn(total, num_heads, head_dim, dtype=dtype, device="cuda")
        k = torch.randn(total, num_heads, head_dim, dtype=dtype, device="cuda")
        v = torch.randn(total, num_heads, head_dim, dtype=dtype, device="cuda")

        out_ffa = ffa.varlen_causal_prefill(q, k, v, cu_seqlens, cu_seqlens)

        refs = []
        for i in range(len(doc_lens)):
            s = int(cu_seqlens[i])
            e = int(cu_seqlens[i + 1])
            ref_i = reference_attention(q[s:e], k[s:e], v[s:e], causal=True)
            refs.append(ref_i)
        out_ref = torch.cat(refs, dim=0)

        torch.testing.assert_close(
            out_ffa.float(), out_ref.float(), rtol=1e-2, atol=1e-2
        )

    def test_return_lse_shape(self):
        import flashinfer.ffa as ffa

        dtype = torch.float16
        qo_len, kv_len = 64, 64
        num_heads, head_dim = 8, 64
        q = torch.randn(qo_len, num_heads, head_dim, dtype=dtype, device="cuda")
        k = torch.randn(kv_len, num_heads, head_dim, dtype=dtype, device="cuda")
        v = torch.randn(kv_len, num_heads, head_dim, dtype=dtype, device="cuda")

        out, lse = ffa.causal_prefill(q, k, v, return_lse=True)
        assert out.shape == (qo_len, num_heads, head_dim)
        assert lse.shape == (qo_len, num_heads)
        assert lse.dtype == torch.float32

    def test_mixed_mask_types(self):
        """Two slices: first is causal, second is full."""
        import flashinfer.ffa as ffa

        dtype = torch.float16
        num_heads, head_dim = 8, 64
        torch.manual_seed(99)

        q = torch.randn(256, num_heads, head_dim, dtype=dtype, device="cuda")
        k = torch.randn(256, num_heads, head_dim, dtype=dtype, device="cuda")
        v = torch.randn(256, num_heads, head_dim, dtype=dtype, device="cuda")

        q_ranges = torch.tensor(
            [[0, 128], [128, 256]], dtype=torch.int32, device="cuda"
        )
        k_ranges = torch.tensor(
            [[0, 128], [128, 256]], dtype=torch.int32, device="cuda"
        )
        attn_type_map = torch.tensor(
            [ffa.FFAMaskType.CAUSAL, ffa.FFAMaskType.FULL],
            dtype=torch.int32,
            device="cuda",
        )

        out = ffa.flex_prefill(q, k, v, q_ranges, k_ranges, attn_type_map)
        assert out.shape == (256, num_heads, head_dim)


@requires_cuda
@requires_magi
class TestFFAErrorHandling:
    """Test that bad inputs raise clear errors."""

    def test_missing_magi(self, monkeypatch):
        from flashinfer.ffa import _check as check_mod

        monkeypatch.setattr(check_mod, "_magi_available", False)
        with pytest.raises(ImportError, match="magi_attention"):
            from flashinfer.ffa._core import flex_prefill

            flex_prefill(
                torch.zeros(1, 1, 1),
                torch.zeros(1, 1, 1),
                torch.zeros(1, 1, 1),
                torch.zeros(1, 2, dtype=torch.int32),
                torch.zeros(1, 2, dtype=torch.int32),
            )

    def test_shape_mismatch(self):
        import flashinfer.ffa as ffa

        q = torch.randn(8, 4, 64, device="cuda")
        k = torch.randn(8, 4, 64, device="cuda")
        v = torch.randn(8, 4, 64, device="cuda")
        qr = torch.tensor([[0, 8]], dtype=torch.int32, device="cuda")
        kr_bad = torch.tensor([[0, 8], [0, 4]], dtype=torch.int32, device="cuda")
        with pytest.raises(ValueError, match="same num_ranges"):
            ffa.flex_prefill(q, k, v, qr, kr_bad)
