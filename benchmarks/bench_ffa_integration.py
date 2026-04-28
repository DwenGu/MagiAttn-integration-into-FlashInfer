#!/usr/bin/env python3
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

Accuracy and performance checks for the MagiAttention FFA integration.

This script is intentionally independent from pytest so it can be used directly
after integrating MagiAttention into FlashInfer:

    python benchmarks/bench_ffa_integration.py --mode accuracy --profile quick
    python benchmarks/bench_ffa_integration.py --mode perf --profile quick
    python benchmarks/bench_ffa_integration.py --mode all --output-json ffa.json

It compares:

* MagiAttention's native ``flex_flash_attn_func``
* ``flashinfer.ffa_kernels`` direct wrappers
* ``flashinfer.single_prefill_with_kv_cache(..., backend="ffa")``
* ``flashinfer.BatchPrefillWithRaggedKVCacheWrapper(..., backend="ffa")``
* FlashInfer ``auto`` backend for comparable dense/ragged cases
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclass(frozen=True)
class FFAIntegrationCase:
    name: str
    kind: str
    dtype_name: str
    q_len: int
    k_len: int
    num_qo_heads: int
    num_kv_heads: int
    head_dim: int
    causal: bool = True
    doc_lens: tuple[int, ...] = ()


@dataclass
class CaseData:
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    q_ranges: torch.Tensor
    k_ranges: torch.Tensor
    attn_type_map: torch.Tensor
    qo_indptr: torch.Tensor | None = None
    kv_indptr: torch.Tensor | None = None


@dataclass
class AccuracyResult:
    case: str
    impl: str
    status: str
    max_abs: float | None = None
    max_rel: float | None = None
    message: str = ""


@dataclass
class PerfResult:
    case: str
    impl: str
    status: str
    ms: float | None = None
    tflops: float | None = None
    speedup_vs_auto: float | None = None
    message: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run FlashInfer FFA integration accuracy/performance checks."
    )
    parser.add_argument(
        "--mode",
        choices=("accuracy", "perf", "all"),
        default="all",
        help="Which checks to run.",
    )
    parser.add_argument(
        "--profile",
        choices=("quick", "full"),
        default="quick",
        help="Case set size. full adds larger perf cases and more accuracy cases.",
    )
    parser.add_argument(
        "--dtype",
        choices=("float16", "bfloat16"),
        default="bfloat16",
        help="Input dtype for generated Q/K/V tensors.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="CUDA device, for example cuda or cuda:0.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=20,
        help="Warmup iterations for performance mode.",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=100,
        help="Measured iterations for performance mode.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Number of timing repeats; median is reported.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Random seed for reproducible generated inputs.",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=1e-2,
        help="Relative tolerance for accuracy checks.",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-2,
        help="Absolute tolerance for accuracy checks.",
    )
    parser.add_argument(
        "--include-auto",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include FlashInfer auto backend when a comparable API exists.",
    )
    parser.add_argument(
        "--fail-on-perf-regression",
        action="store_true",
        help="Exit non-zero if backend=ffa is slower than auto by more than max-regression.",
    )
    parser.add_argument(
        "--max-regression",
        type=float,
        default=0.05,
        help="Allowed relative slowdown when --fail-on-perf-regression is set.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write machine-readable results.",
    )
    return parser.parse_args()


def dtype_from_name(name: str) -> torch.dtype:
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"Unsupported dtype: {name}")


def require_runtime(device: torch.device):
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SystemExit("CUDA is required for FFA integration checks.")

    try:
        import flashinfer
        import flashinfer.ffa_kernels as ffa
    except ImportError as exc:
        raise SystemExit(f"Failed to import FlashInfer FFA integration: {exc}") from exc

    try:
        from magi_attention.functional.flex_flash_attn import flex_flash_attn_func
    except ImportError as exc:
        raise SystemExit(
            "magi_attention is required. Install it before running this script."
        ) from exc

    return flashinfer, ffa, flex_flash_attn_func


def build_accuracy_cases(dtype_name: str, profile: str) -> list[FFAIntegrationCase]:
    cases = [
        FFAIntegrationCase(
            "single_causal_mha_s128",
            "single",
            dtype_name,
            q_len=128,
            k_len=128,
            num_qo_heads=8,
            num_kv_heads=8,
            head_dim=64,
            causal=True,
        ),
        FFAIntegrationCase(
            "single_full_gqa_s192",
            "single",
            dtype_name,
            q_len=192,
            k_len=192,
            num_qo_heads=32,
            num_kv_heads=8,
            head_dim=128,
            causal=False,
        ),
        FFAIntegrationCase(
            "single_causal_gqa_q64_k256",
            "single",
            dtype_name,
            q_len=64,
            k_len=256,
            num_qo_heads=32,
            num_kv_heads=8,
            head_dim=128,
            causal=True,
        ),
        FFAIntegrationCase(
            "varlen_causal_gqa_3docs",
            "varlen",
            dtype_name,
            q_len=0,
            k_len=0,
            num_qo_heads=32,
            num_kv_heads=8,
            head_dim=128,
            causal=True,
            doc_lens=(64, 128, 32),
        ),
        FFAIntegrationCase(
            "mixed_native_ranges",
            "mixed",
            dtype_name,
            q_len=256,
            k_len=256,
            num_qo_heads=8,
            num_kv_heads=8,
            head_dim=64,
            causal=True,
            doc_lens=(128, 128),
        ),
    ]
    if profile == "full":
        cases.extend(
            [
                FFAIntegrationCase(
                    "single_causal_gqa_s512",
                    "single",
                    dtype_name,
                    q_len=512,
                    k_len=512,
                    num_qo_heads=32,
                    num_kv_heads=8,
                    head_dim=128,
                    causal=True,
                ),
                FFAIntegrationCase(
                    "varlen_causal_mha_4docs",
                    "varlen",
                    dtype_name,
                    q_len=0,
                    k_len=0,
                    num_qo_heads=16,
                    num_kv_heads=16,
                    head_dim=128,
                    causal=True,
                    doc_lens=(128, 64, 256, 32),
                ),
            ]
        )
    return cases


def build_perf_cases(dtype_name: str, profile: str) -> list[FFAIntegrationCase]:
    cases = [
        FFAIntegrationCase(
            "single_causal_gqa_s512",
            "single",
            dtype_name,
            q_len=512,
            k_len=512,
            num_qo_heads=32,
            num_kv_heads=8,
            head_dim=128,
            causal=True,
        ),
        FFAIntegrationCase(
            "single_full_gqa_s512",
            "single",
            dtype_name,
            q_len=512,
            k_len=512,
            num_qo_heads=32,
            num_kv_heads=8,
            head_dim=128,
            causal=False,
        ),
        FFAIntegrationCase(
            "single_causal_gqa_q512_k2048",
            "single",
            dtype_name,
            q_len=512,
            k_len=2048,
            num_qo_heads=32,
            num_kv_heads=8,
            head_dim=128,
            causal=True,
        ),
        FFAIntegrationCase(
            "varlen_causal_gqa_4docs",
            "varlen",
            dtype_name,
            q_len=0,
            k_len=0,
            num_qo_heads=32,
            num_kv_heads=8,
            head_dim=128,
            causal=True,
            doc_lens=(256, 512, 128, 768),
        ),
        FFAIntegrationCase(
            "mixed_native_ranges_4docs",
            "mixed",
            dtype_name,
            q_len=1280,
            k_len=1280,
            num_qo_heads=16,
            num_kv_heads=16,
            head_dim=128,
            causal=True,
            doc_lens=(256, 256, 384, 384),
        ),
    ]
    if profile == "full":
        cases.extend(
            [
                FFAIntegrationCase(
                    "single_causal_gqa_s2048",
                    "single",
                    dtype_name,
                    q_len=2048,
                    k_len=2048,
                    num_qo_heads=32,
                    num_kv_heads=8,
                    head_dim=128,
                    causal=True,
                ),
                FFAIntegrationCase(
                    "single_full_gqa_s2048",
                    "single",
                    dtype_name,
                    q_len=2048,
                    k_len=2048,
                    num_qo_heads=32,
                    num_kv_heads=8,
                    head_dim=128,
                    causal=False,
                ),
                FFAIntegrationCase(
                    "single_causal_gqa_q2048_k4096",
                    "single",
                    dtype_name,
                    q_len=2048,
                    k_len=4096,
                    num_qo_heads=32,
                    num_kv_heads=8,
                    head_dim=128,
                    causal=True,
                ),
                FFAIntegrationCase(
                    "varlen_causal_gqa_6docs",
                    "varlen",
                    dtype_name,
                    q_len=0,
                    k_len=0,
                    num_qo_heads=32,
                    num_kv_heads=8,
                    head_dim=128,
                    causal=True,
                    doc_lens=(512, 1024, 256, 768, 384, 1536),
                ),
            ]
        )
    return cases


def make_case_data(case: FFAIntegrationCase, device: torch.device, seed: int) -> CaseData:
    dtype = dtype_from_name(case.dtype_name)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    if case.kind == "varlen":
        total = sum(case.doc_lens)
        q_len = total
        k_len = total
    else:
        q_len = case.q_len
        k_len = case.k_len

    q = torch.randn(
        q_len,
        case.num_qo_heads,
        case.head_dim,
        dtype=dtype,
        device=device,
    )
    k = torch.randn(
        k_len,
        case.num_kv_heads,
        case.head_dim,
        dtype=dtype,
        device=device,
    )
    v = torch.randn(
        k_len,
        case.num_kv_heads,
        case.head_dim,
        dtype=dtype,
        device=device,
    )

    if case.kind == "single":
        mask = 1 if case.causal else 0
        q_ranges = torch.tensor([[0, q_len]], dtype=torch.int32, device=device)
        k_ranges = torch.tensor([[0, k_len]], dtype=torch.int32, device=device)
        attn_type_map = torch.tensor([mask], dtype=torch.int32, device=device)
        return CaseData(q, k, v, q_ranges, k_ranges, attn_type_map)

    if case.kind == "varlen":
        cu = torch.tensor(
            [0] + torch.tensor(case.doc_lens).cumsum(0).tolist(),
            dtype=torch.int32,
            device=device,
        )
        ranges = [
            [int(cu[i].item()), int(cu[i + 1].item())]
            for i in range(len(case.doc_lens))
        ]
        q_ranges = torch.tensor(ranges, dtype=torch.int32, device=device)
        k_ranges = torch.tensor(ranges, dtype=torch.int32, device=device)
        attn_type_map = torch.full(
            (len(case.doc_lens),), 1, dtype=torch.int32, device=device
        )
        return CaseData(q, k, v, q_ranges, k_ranges, attn_type_map, cu, cu)

    if case.kind == "mixed":
        if sum(case.doc_lens) != q_len or q_len != k_len:
            raise ValueError("mixed cases expect doc_lens to sum to q_len == k_len")
        starts = [0] + list(torch.tensor(case.doc_lens).cumsum(0).tolist())
        ranges = [[starts[i], starts[i + 1]] for i in range(len(case.doc_lens))]
        q_ranges = torch.tensor(ranges, dtype=torch.int32, device=device)
        k_ranges = torch.tensor(ranges, dtype=torch.int32, device=device)
        mask_values = [1 if i % 2 == 0 else 0 for i in range(len(ranges))]
        attn_type_map = torch.tensor(mask_values, dtype=torch.int32, device=device)
        return CaseData(q, k, v, q_ranges, k_ranges, attn_type_map)

    raise ValueError(f"Unknown case kind: {case.kind}")


def reference_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool,
    sm_scale: float,
) -> torch.Tensor:
    num_qo_heads = q.shape[1]
    num_kv_heads = k.shape[1]
    if num_qo_heads % num_kv_heads != 0:
        raise ValueError("num_qo_heads must be divisible by num_kv_heads")

    group_size = num_qo_heads // num_kv_heads
    q_f = q.float()
    k_f = k.float()
    v_f = v.float()
    if group_size > 1:
        k_f = k_f.repeat_interleave(group_size, dim=1)
        v_f = v_f.repeat_interleave(group_size, dim=1)

    q_len = q.shape[0]
    k_len = k.shape[0]
    attn = torch.einsum("qhd,khd->hqk", q_f, k_f) * sm_scale
    if causal:
        row_idx = torch.arange(q_len, device=q.device).unsqueeze(1) + (k_len - q_len)
        col_idx = torch.arange(k_len, device=q.device).unsqueeze(0)
        causal_mask = col_idx <= row_idx
        attn = attn.masked_fill(~causal_mask.unsqueeze(0), float("-inf"))

    prob = torch.softmax(attn, dim=-1)
    prob = torch.where(torch.isfinite(prob), prob, torch.zeros_like(prob))
    out = torch.einsum("hqk,khd->qhd", prob, v_f)
    return out.to(q.dtype)


def reference_case(
    case: FFAIntegrationCase,
    data: CaseData,
    *,
    sm_scale: float,
) -> torch.Tensor:
    if case.kind == "single":
        return reference_attention(
            data.q,
            data.k,
            data.v,
            causal=case.causal,
            sm_scale=sm_scale,
        )

    if case.kind == "varlen":
        refs = []
        assert data.qo_indptr is not None and data.kv_indptr is not None
        for i in range(len(case.doc_lens)):
            qs = int(data.qo_indptr[i].item())
            qe = int(data.qo_indptr[i + 1].item())
            ks = int(data.kv_indptr[i].item())
            ke = int(data.kv_indptr[i + 1].item())
            refs.append(
                reference_attention(
                    data.q[qs:qe],
                    data.k[ks:ke],
                    data.v[ks:ke],
                    causal=True,
                    sm_scale=sm_scale,
                )
            )
        return torch.cat(refs, dim=0)

    if case.kind == "mixed":
        out = torch.empty_like(data.q)
        q_ranges_cpu = data.q_ranges.cpu()
        k_ranges_cpu = data.k_ranges.cpu()
        attn_type_cpu = data.attn_type_map.cpu()
        for i in range(data.q_ranges.shape[0]):
            qs, qe = [int(x) for x in q_ranges_cpu[i]]
            ks, ke = [int(x) for x in k_ranges_cpu[i]]
            mask_type = int(attn_type_cpu[i].item())
            out[qs:qe] = reference_attention(
                data.q[qs:qe],
                data.k[ks:ke],
                data.v[ks:ke],
                causal=mask_type == 1,
                sm_scale=sm_scale,
            )
        return out

    raise ValueError(f"Unknown case kind: {case.kind}")


def magi_flex_call(
    flex_flash_attn_func: Callable[..., tuple[torch.Tensor, Any]],
    data: CaseData,
    *,
    sm_scale: float,
) -> torch.Tensor:
    out, _ = flex_flash_attn_func(
        data.q,
        data.k,
        data.v,
        q_ranges=data.q_ranges,
        k_ranges=data.k_ranges,
        attn_type_map=data.attn_type_map,
        softmax_scale=sm_scale,
        softcap=0.0,
        deterministic=False,
        pack_gqa=False,
        disable_fwd_atomic_reduction=False,
    )
    return out


def compare_tensors(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    rtol: float,
    atol: float,
) -> tuple[bool, float, float, str]:
    actual_f = actual.float()
    expected_f = expected.float()
    diff = (actual_f - expected_f).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    denom = expected_f.abs().clamp_min(1e-6)
    max_rel = float((diff / denom).max().item()) if diff.numel() else 0.0
    try:
        torch.testing.assert_close(actual_f, expected_f, rtol=rtol, atol=atol)
        return True, max_abs, max_rel, ""
    except AssertionError as exc:
        return False, max_abs, max_rel, str(exc).splitlines()[0]


def build_accuracy_impls(
    case: FFAIntegrationCase,
    data: CaseData,
    flashinfer: Any,
    ffa: Any,
    flex_flash_attn_func: Callable[..., tuple[torch.Tensor, Any]],
    workspace: torch.Tensor,
    *,
    include_auto: bool,
    sm_scale: float,
) -> list[tuple[str, Callable[[], torch.Tensor]]]:
    impls: list[tuple[str, Callable[[], torch.Tensor]]] = [
        (
            "magi.flex_flash_attn_func",
            lambda: magi_flex_call(
                flex_flash_attn_func,
                data,
                sm_scale=sm_scale,
            ),
        ),
        (
            "flashinfer.ffa_kernels.flex_prefill",
            lambda: ffa.flex_prefill(
                data.q,
                data.k,
                data.v,
                data.q_ranges,
                data.k_ranges,
                data.attn_type_map,
                sm_scale=sm_scale,
            ),
        ),
    ]

    if case.kind == "single":
        if case.causal:
            impls.append(
                (
                    "flashinfer.ffa_kernels.causal_prefill",
                    lambda: ffa.causal_prefill(
                        data.q,
                        data.k,
                        data.v,
                        sm_scale=sm_scale,
                    ),
                )
            )
        impls.append(
            (
                "flashinfer.single_prefill/backend=ffa",
                lambda: flashinfer.single_prefill_with_kv_cache(
                    data.q,
                    data.k,
                    data.v,
                    causal=case.causal,
                    sm_scale=sm_scale,
                    backend="ffa",
                ),
            )
        )
        if include_auto:
            impls.append(
                (
                    "flashinfer.single_prefill/auto",
                    lambda: flashinfer.single_prefill_with_kv_cache(
                        data.q,
                        data.k,
                        data.v,
                        causal=case.causal,
                        sm_scale=sm_scale,
                        backend="auto",
                    ),
                )
            )

    if case.kind == "varlen":
        assert data.qo_indptr is not None and data.kv_indptr is not None
        impls.append(
            (
                "flashinfer.ffa_kernels.varlen_causal_prefill",
                lambda: ffa.varlen_causal_prefill(
                    data.q,
                    data.k,
                    data.v,
                    data.qo_indptr,
                    data.kv_indptr,
                    sm_scale=sm_scale,
                ),
            )
        )

        impls.append(
            (
                "flashinfer.BatchPrefillRagged/backend=ffa",
                make_ragged_wrapper_runner(
                    flashinfer,
                    workspace,
                    backend="ffa",
                    case=case,
                    data=data,
                    sm_scale=sm_scale,
                ),
            )
        )

        if include_auto:
            impls.append(
                (
                    "flashinfer.BatchPrefillRagged/auto",
                    make_ragged_wrapper_runner(
                        flashinfer,
                        workspace,
                        backend="auto",
                        case=case,
                        data=data,
                        sm_scale=sm_scale,
                    ),
                )
            )

    if case.kind == "mixed":
        impls.append(
            (
                "flashinfer.ffa_kernels.BatchPrefillFFAWrapper/native-ranges",
                make_native_ffa_wrapper_runner(
                    ffa,
                    workspace,
                    case=case,
                    data=data,
                    sm_scale=sm_scale,
                ),
            )
        )

    return impls


def make_ragged_wrapper_runner(
    flashinfer: Any,
    workspace: torch.Tensor,
    *,
    backend: str,
    case: FFAIntegrationCase,
    data: CaseData,
    sm_scale: float,
) -> Callable[[], torch.Tensor]:
    cache: dict[str, Any] = {}

    def run() -> torch.Tensor:
        wrapper = cache.get("wrapper")
        if wrapper is None:
            assert data.qo_indptr is not None and data.kv_indptr is not None
            wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
                workspace,
                kv_layout="NHD",
                backend=backend,
            )
            wrapper.plan(
                data.qo_indptr,
                data.kv_indptr,
                case.num_qo_heads,
                case.num_kv_heads,
                case.head_dim,
                causal=True,
                sm_scale=sm_scale,
                q_data_type=dtype_from_name(case.dtype_name),
                kv_data_type=dtype_from_name(case.dtype_name),
            )
            cache["wrapper"] = wrapper
        return wrapper.run(data.q, data.k, data.v)

    return run


def make_native_ffa_wrapper_runner(
    ffa: Any,
    workspace: torch.Tensor,
    *,
    case: FFAIntegrationCase,
    data: CaseData,
    sm_scale: float,
) -> Callable[[], torch.Tensor]:
    cache: dict[str, Any] = {}

    def run() -> torch.Tensor:
        wrapper = cache.get("wrapper")
        if wrapper is None:
            wrapper = ffa.BatchPrefillFFAWrapper(workspace, kv_layout="NHD")
            wrapper.plan(
                q_ranges=data.q_ranges,
                k_ranges=data.k_ranges,
                attn_type_map=data.attn_type_map,
                num_qo_heads=case.num_qo_heads,
                num_kv_heads=case.num_kv_heads,
                head_dim=case.head_dim,
                sm_scale=sm_scale,
            )
            cache["wrapper"] = wrapper
        return wrapper.run(data.q, data.k, data.v)

    return run


def run_accuracy(
    cases: list[FFAIntegrationCase],
    flashinfer: Any,
    ffa: Any,
    flex_flash_attn_func: Callable[..., tuple[torch.Tensor, Any]],
    args: argparse.Namespace,
) -> list[AccuracyResult]:
    device = torch.device(args.device)
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    results: list[AccuracyResult] = []

    for index, case in enumerate(cases):
        data = make_case_data(case, device, seed=args.seed + index)
        sm_scale = 1.0 / math.sqrt(case.head_dim)
        expected = reference_case(case, data, sm_scale=sm_scale)
        impls = build_accuracy_impls(
            case,
            data,
            flashinfer,
            ffa,
            flex_flash_attn_func,
            workspace,
            include_auto=args.include_auto,
            sm_scale=sm_scale,
        )

        for impl_name, fn in impls:
            try:
                actual = fn()
                torch.cuda.synchronize(device)
                ok, max_abs, max_rel, message = compare_tensors(
                    actual,
                    expected,
                    rtol=args.rtol,
                    atol=args.atol,
                )
                results.append(
                    AccuracyResult(
                        case=case.name,
                        impl=impl_name,
                        status="PASS" if ok else "FAIL",
                        max_abs=max_abs,
                        max_rel=max_rel,
                        message=message,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - keep script diagnostic.
                results.append(
                    AccuracyResult(
                        case=case.name,
                        impl=impl_name,
                        status="ERROR",
                        message=f"{type(exc).__name__}: {exc}",
                    )
                )

    return results


def attention_flops(case: FFAIntegrationCase) -> float:
    if case.kind == "single":
        if case.causal:
            q_len = case.q_len
            k_len = case.k_len
            base = (2 * k_len - q_len) * q_len
        else:
            base = 2 * case.q_len * case.k_len
        return float(base * case.num_qo_heads * case.head_dim * 2)

    if case.kind == "varlen":
        total = 0.0
        for length in case.doc_lens:
            base = (2 * length - length) * length
            total += base * case.num_qo_heads * case.head_dim * 2
        return total

    if case.kind == "mixed":
        total = 0.0
        for i, length in enumerate(case.doc_lens):
            if i % 2 == 0:
                base = length * length
            else:
                base = 2 * length * length
            total += base * case.num_qo_heads * case.head_dim * 2
        return total

    raise ValueError(f"Unknown case kind: {case.kind}")


def bench_cuda_ms(
    fn: Callable[[], torch.Tensor],
    *,
    device: torch.device,
    warmup: int,
    iters: int,
    repeats: int,
) -> float:
    for _ in range(max(1, warmup)):
        fn()
    torch.cuda.synchronize(device)

    measurements = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize(device)
        measurements.append(start.elapsed_time(end) / iters)
    return float(statistics.median(measurements))


def build_perf_impls(
    case: FFAIntegrationCase,
    data: CaseData,
    flashinfer: Any,
    ffa: Any,
    flex_flash_attn_func: Callable[..., tuple[torch.Tensor, Any]],
    workspace: torch.Tensor,
    *,
    include_auto: bool,
    sm_scale: float,
) -> list[tuple[str, Callable[[], torch.Tensor]]]:
    impls = build_accuracy_impls(
        case,
        data,
        flashinfer,
        ffa,
        flex_flash_attn_func,
        workspace,
        include_auto=False,
        sm_scale=sm_scale,
    )
    impls = [
        (name, fn)
        for name, fn in impls
        if name != "flashinfer.ffa_kernels.flex_prefill"
    ]
    if include_auto and case.kind == "single":
        impls.insert(
            0,
            (
                "flashinfer.single_prefill/auto",
                lambda: flashinfer.single_prefill_with_kv_cache(
                    data.q,
                    data.k,
                    data.v,
                    causal=case.causal,
                    sm_scale=sm_scale,
                    backend="auto",
                ),
            ),
        )
    if include_auto and case.kind == "varlen":
        assert data.qo_indptr is not None and data.kv_indptr is not None
        impls.insert(
            0,
            (
                "flashinfer.BatchPrefillRagged/auto",
                make_ragged_wrapper_runner(
                    flashinfer,
                    workspace,
                    backend="auto",
                    case=case,
                    data=data,
                    sm_scale=sm_scale,
                ),
            ),
        )
    return impls


def run_perf(
    cases: list[FFAIntegrationCase],
    flashinfer: Any,
    ffa: Any,
    flex_flash_attn_func: Callable[..., tuple[torch.Tensor, Any]],
    args: argparse.Namespace,
) -> list[PerfResult]:
    device = torch.device(args.device)
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    results: list[PerfResult] = []

    for index, case in enumerate(cases):
        data = make_case_data(case, device, seed=args.seed + 1000 + index)
        sm_scale = 1.0 / math.sqrt(case.head_dim)
        impls = build_perf_impls(
            case,
            data,
            flashinfer,
            ffa,
            flex_flash_attn_func,
            workspace,
            include_auto=args.include_auto,
            sm_scale=sm_scale,
        )
        flops = attention_flops(case)
        case_results: list[PerfResult] = []

        for impl_name, fn in impls:
            try:
                ms = bench_cuda_ms(
                    fn,
                    device=device,
                    warmup=args.warmup,
                    iters=args.iters,
                    repeats=args.repeats,
                )
                tflops = flops / (ms * 1e-3) / 1e12
                case_results.append(
                    PerfResult(
                        case=case.name,
                        impl=impl_name,
                        status="PASS",
                        ms=ms,
                        tflops=tflops,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - keep script diagnostic.
                case_results.append(
                    PerfResult(
                        case=case.name,
                        impl=impl_name,
                        status="ERROR",
                        message=f"{type(exc).__name__}: {exc}",
                    )
                )

        auto_ms = next(
            (
                result.ms
                for result in case_results
                if result.status == "PASS" and result.impl.endswith("/auto")
            ),
            None,
        )
        if auto_ms is not None:
            for result in case_results:
                if result.status == "PASS" and result.ms is not None:
                    result.speedup_vs_auto = auto_ms / result.ms
        results.extend(case_results)

    return results


def print_accuracy(results: list[AccuracyResult]) -> None:
    print("\nAccuracy")
    rows = [
        [
            result.status,
            result.case,
            result.impl,
            format_float(result.max_abs),
            format_float(result.max_rel),
            result.message,
        ]
        for result in results
    ]
    print_table(["status", "case", "impl", "max_abs", "max_rel", "message"], rows)


def print_perf(results: list[PerfResult]) -> None:
    print("\nPerformance")
    rows = [
        [
            result.status,
            result.case,
            result.impl,
            format_float(result.ms),
            format_float(result.tflops),
            format_float(result.speedup_vs_auto),
            result.message,
        ]
        for result in results
    ]
    print_table(
        ["status", "case", "impl", "ms", "tflops", "speedup_vs_auto", "message"],
        rows,
    )


def format_float(value: float | None) -> str:
    if value is None:
        return ""
    if value == 0:
        return "0"
    if abs(value) < 1e-3 or abs(value) >= 1e4:
        return f"{value:.3e}"
    return f"{value:.4f}"


def print_table(headers: list[str], rows: list[list[str]]) -> None:
    widths = [len(header) for header in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))

    header_line = "  ".join(header.ljust(widths[i]) for i, header in enumerate(headers))
    sep_line = "  ".join("-" * width for width in widths)
    print(header_line)
    print(sep_line)
    for row in rows:
        print("  ".join(str(cell).ljust(widths[i]) for i, cell in enumerate(row)))


def write_json(
    path: Path,
    args: argparse.Namespace,
    accuracy: list[AccuracyResult],
    perf: list[PerfResult],
) -> None:
    payload = {
        "args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "accuracy": [asdict(result) for result in accuracy],
        "performance": [asdict(result) for result in perf],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def check_perf_regression(
    perf: list[PerfResult],
    *,
    max_regression: float,
) -> list[str]:
    failures = []
    by_case: dict[str, list[PerfResult]] = {}
    for result in perf:
        by_case.setdefault(result.case, []).append(result)

    for case_name, case_results in by_case.items():
        auto_ms = next(
            (
                result.ms
                for result in case_results
                if result.status == "PASS" and result.impl.endswith("/auto")
            ),
            None,
        )
        if auto_ms is None:
            continue
        ffa_ms = next(
            (
                result.ms
                for result in case_results
                if result.status == "PASS"
                and result.impl.endswith("single_prefill/backend=ffa")
            ),
            None,
        )
        if ffa_ms is None:
            ffa_ms = next(
                (
                    result.ms
                    for result in case_results
                    if result.status == "PASS"
                    and result.impl.endswith("BatchPrefillRagged/backend=ffa")
                ),
                None,
            )
        if ffa_ms is None:
            continue
        slowdown = ffa_ms / auto_ms - 1.0
        if slowdown > max_regression:
            failures.append(
                f"{case_name}: backend=ffa is {slowdown:.2%} slower than auto"
            )
    return failures


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    flashinfer, ffa, flex_flash_attn_func = require_runtime(device)

    torch.cuda.set_device(device.index or 0)
    torch.set_grad_enabled(False)

    accuracy_results: list[AccuracyResult] = []
    perf_results: list[PerfResult] = []

    if args.mode in ("accuracy", "all"):
        accuracy_cases = build_accuracy_cases(args.dtype, args.profile)
        accuracy_results = run_accuracy(
            accuracy_cases,
            flashinfer,
            ffa,
            flex_flash_attn_func,
            args,
        )
        print_accuracy(accuracy_results)

    if args.mode in ("perf", "all"):
        perf_cases = build_perf_cases(args.dtype, args.profile)
        perf_results = run_perf(
            perf_cases,
            flashinfer,
            ffa,
            flex_flash_attn_func,
            args,
        )
        print_perf(perf_results)

    if args.output_json is not None:
        write_json(args.output_json, args, accuracy_results, perf_results)
        print(f"\nWrote JSON results to {args.output_json}")

    failed_accuracy = [
        result
        for result in accuracy_results
        if result.status in ("FAIL", "ERROR")
        and not (
            result.impl.endswith("/auto")
            and result.status == "ERROR"
            and args.include_auto
        )
    ]
    if failed_accuracy:
        print("\nAccuracy failures detected.")
        return 1

    perf_errors = [
        result
        for result in perf_results
        if result.status == "ERROR"
        and not (
            result.impl.endswith("/auto")
            and result.status == "ERROR"
            and args.include_auto
        )
    ]
    if perf_errors:
        print("\nPerformance implementation errors detected.")
        return 1

    if args.fail_on_perf_regression:
        regressions = check_perf_regression(
            perf_results,
            max_regression=args.max_regression,
        )
        if regressions:
            print("\nPerformance regressions detected:")
            for regression in regressions:
                print(f"  {regression}")
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
