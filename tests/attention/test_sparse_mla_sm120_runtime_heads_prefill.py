# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""SM120 GPU tests for FP8 sparse-MLA prefill with runtime 1 <= H <= 128."""

from __future__ import annotations

import math

import pytest
import torch

from flashinfer.mla import SparseMLASm120Wrapper
from flashinfer.mla._sparse_mla_sm120._execution import get_sparse_mla_sm120_module
from flashinfer.utils import is_sm12x_supported
from tests.attention.sparse_mla_test_utils import (
    _ref_sparse_attn,
    dequantize_kv_dots3_swa,
    dequantize_kv_dsv3_2,
    dequantize_kv_dsv4,
    dequantize_kv_dsv4_1,
    dequantize_kv_dsv4_1_fp4,
    quantize_kv_dots3_swa,
    quantize_kv_dsv3_2,
    quantize_kv_dsv4,
    quantize_kv_dsv4_1,
    quantize_kv_dsv4_1_fp4,
    quantize_kv_glm53_nope,
    quantize_kv_glm_nsa,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm12x_supported(torch.device("cuda")),
    reason="Sparse-MLA SM120 requires an SM12x GPU.",
)


def _footer_to_inline(footer: torch.Tensor, data: int, scales: int) -> torch.Tensor:
    nb, bs, _, bpt = footer.shape
    flat = footer.reshape(nb, bs * bpt)
    rows = torch.cat(
        [
            flat[:, : bs * data].reshape(nb, bs, data),
            flat[:, bs * data :].reshape(nb, bs, scales),
        ],
        dim=-1,
    )
    return rows.reshape(nb, bs, 1, bpt)


@pytest.mark.parametrize(
    "family,heads,num_tokens,topk",
    [
        # DSV3_2: SG (<=16) and MG (>16), including TP32..TP1 of 96-head models.
        ("dsv3_2", 1, 65, 128),
        ("dsv3_2", 3, 256, 256),
        ("dsv3_2", 6, 65, 128),
        ("dsv3_2", 12, 65, 128),
        ("dsv3_2", 17, 65, 128),
        ("dsv3_2", 24, 256, 256),
        ("dsv3_2", 33, 65, 128),
        ("dsv3_2", 48, 256, 256),
        ("dsv3_2", 96, 256, 512),
        ("dsv3_2", 127, 65, 128),
        # GLM_NSA (ARBITRARY_FP32 inline scale): SG and MG runtime-H.
        ("glm_nsa", 3, 65, 128),
        ("glm_nsa", 24, 65, 128),
        ("glm_nsa", 48, 65, 128),
        ("glm_nsa", 96, 65, 256),
        # GLM53_NOPE (CuTe FP8 prefill, ArbitraryFp32G128): partial & full 32-head tiles.
        ("glm53_nope", 1, 65, 128),
        ("glm53_nope", 3, 256, 256),
        ("glm53_nope", 12, 65, 128),
        ("glm53_nope", 13, 65, 128),
        ("glm53_nope", 24, 65, 128),
        ("glm53_nope", 48, 65, 128),
        ("glm53_nope", 96, 256, 256),
        ("glm53_nope", 127, 65, 128),
        # DSV4 single-cache (MG_N_HG=1 for <=16, MG_N_HG=2 for >16, BF16 & FP8 QK).
        ("dsv4", 1, 65, 128),
        ("dsv4", 3, 256, 512),
        ("dsv4", 12, 65, 256),
        ("dsv4", 17, 65, 512),
        ("dsv4", 24, 65, 512),
        ("dsv4", 48, 65, 128),
        ("dsv4", 96, 256, 512),
        ("dsv4", 127, 65, 512),
        # DOTS3_SWA (SG-only, D_QK=1088, D_V=1024, topk >= 513).
        ("dots3_swa", 3, 65, 576),
        ("dots3_swa", 24, 65, 576),
        ("dots3_swa", 96, 65, 576),
        ("dots3_swa", 128, 65, 576),
        # DSV4_1 & DSV4_1_INLINE (SG runtime-H for H%32!=0, CuTe for H%32==0).
        ("dsv4_1", 3, 65, 128),
        ("dsv4_1", 13, 65, 128),
        ("dsv4_1", 24, 65, 128),
        ("dsv4_1", 48, 65, 128),
        ("dsv4_1", 96, 129, 256),
        ("dsv4_1", 128, 65, 128),
        ("dsv4_1_inline", 3, 65, 128),
        ("dsv4_1_inline", 24, 65, 128),
        ("dsv4_1_inline", 96, 65, 128),
    ],
)
@pytest.mark.parametrize("use_sink", [False, True])
def test_sm120_fp8_prefill_runtime_heads_single_cache(
    family: str, heads: int, num_tokens: int, topk: int, use_sink: bool
) -> None:
    torch.manual_seed(300 + heads + num_tokens + topk)
    device = torch.device("cuda")
    page_size = 64
    num_blocks = max(8, (topk * 2 + page_size - 1) // page_size)
    s_kv = num_blocks * page_size

    if family == "dsv3_2":
        d_qk, d_v = 576, 512
        kv_bf16 = (
            torch.randn(
                num_blocks, page_size, 1, d_qk, device=device, dtype=torch.bfloat16
            )
            / 10.0
        ).clamp(-1, 1)
        kv_cache = quantize_kv_dsv3_2(kv_bf16)
        kv_dequant = dequantize_kv_dsv3_2(kv_cache)
        wrapper = SparseMLASm120Wrapper(d_v=d_v)
    elif family == "glm_nsa":
        d_qk, d_v = 576, 512
        kv_bf16 = (
            torch.randn(
                num_blocks, page_size, 1, d_qk, device=device, dtype=torch.bfloat16
            )
            / 10.0
        ).clamp(-1, 1)
        kv_cache = quantize_kv_glm_nsa(kv_bf16)
        kv_dequant = dequantize_kv_dsv3_2(kv_cache)
        wrapper = SparseMLASm120Wrapper(d_v=d_v, kv_scale_format="arbitrary_fp32")
    elif family == "glm53_nope":
        d_qk, d_v = 512, 512
        kv_bf16 = (
            torch.randn(
                num_blocks, page_size, 1, d_qk, device=device, dtype=torch.bfloat16
            )
            / 10.0
        ).clamp(-1, 1)
        packed = quantize_kv_glm53_nope(kv_bf16)
        kv_cache = packed[..., :528].contiguous()
        kv_dequant = dequantize_kv_dsv3_2(packed)[..., :512]
        wrapper = SparseMLASm120Wrapper(d_v=d_v, kv_scale_format="arbitrary_fp32")
    elif family == "dsv4":
        d_qk, d_v = 512, 512
        kv_bf16 = (
            torch.randn(
                num_blocks, page_size, 1, d_qk, device=device, dtype=torch.bfloat16
            )
            / 10.0
        ).clamp(-1, 1)
        kv_cache = quantize_kv_dsv4(kv_bf16)
        kv_dequant = dequantize_kv_dsv4(kv_cache)
        wrapper = SparseMLASm120Wrapper(d_v=d_v)
    elif family == "dots3_swa":
        d_qk, d_v = 1088, 1024
        kv_bf16 = (
            torch.randn(
                num_blocks, page_size, 1, d_qk, device=device, dtype=torch.bfloat16
            )
            / 10.0
        ).clamp(-1, 1)
        kv_cache = quantize_kv_dots3_swa(kv_bf16)
        kv_dequant = dequantize_kv_dots3_swa(kv_cache)
        wrapper = SparseMLASm120Wrapper(d_v=d_v)
    elif family in ("dsv4_1", "dsv4_1_inline"):
        d_qk, d_v = 512, 512
        kv_bf16 = (
            torch.randn(
                num_blocks, page_size, 1, d_qk, device=device, dtype=torch.bfloat16
            )
            / 10.0
        ).clamp(-1, 1)
        footer = quantize_kv_dsv4_1(kv_bf16)
        kv_dequant = dequantize_kv_dsv4_1(footer)
        if family == "dsv4_1_inline":
            kv_cache = _footer_to_inline(footer, 512, 16)
            wrapper = SparseMLASm120Wrapper(
                d_v=d_v, kv_scale_format="ue8m0_g32_inline", compute_precision="fp8"
            )
        else:
            kv_cache = footer
            wrapper = SparseMLASm120Wrapper(
                d_v=d_v, kv_scale_format="ue8m0_g32", compute_precision="fp8"
            )
    else:
        raise AssertionError(f"unexpected family {family}")

    q = (
        torch.randn(num_tokens, heads, d_qk, device=device, dtype=torch.bfloat16) / 10.0
    ).clamp(-1, 1)
    indices = torch.randint(
        0, s_kv, (num_tokens, topk), device=device, dtype=torch.int32
    )
    indices[:, ::19] = -1
    lengths = torch.randint(
        0, topk + 1, (num_tokens,), device=device, dtype=torch.int32
    )
    lengths[0] = 0
    lengths[-1] = topk
    sink = (
        torch.randn(heads, device=device, dtype=torch.float32) * 0.5
        if use_sink
        else None
    )
    sm_scale = d_qk**-0.5

    eff_lengths = lengths.clamp(max=513) if family == "dots3_swa" else lengths
    ref_idx = indices.masked_fill(
        torch.arange(topk, device=device)[None, :] >= eff_lengths[:, None], -1
    )
    ref_out, ref_lse = _ref_sparse_attn(
        q, kv_dequant, ref_idx, sm_scale, d_v, attn_sink=sink
    )

    out = torch.empty((num_tokens, heads, d_v), device=device, dtype=torch.bfloat16)
    lse = wrapper.run(
        q,
        kv_cache,
        indices,
        out,
        sm_scale,
        topk_length=lengths,
        attn_sink=sink,
        return_lse=True,
    )
    torch.testing.assert_close(out, ref_out, atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(lse, ref_lse, atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize("heads", [3, 12, 24, 48, 96, 127])
@pytest.mark.parametrize("full_tile", [False, True])
def test_sm120_fp8_prefill_runtime_heads_dsv4_dual(heads: int, full_tile: bool) -> None:
    torch.manual_seed(700 + heads + int(full_tile))
    device = torch.device("cuda")
    num_tokens, topk, extra_topk = 65, 128, 128
    d_qk, d_v = 512, 512
    main_pbs, extra_pbs = 64, 64
    num_blocks = 8
    s_kv = num_blocks * main_pbs

    main_bf16 = (
        torch.randn(num_blocks, main_pbs, 1, d_qk, device=device, dtype=torch.bfloat16)
        / 10.0
    ).clamp(-1, 1)
    extra_bf16 = (
        torch.randn(num_blocks, extra_pbs, 1, d_qk, device=device, dtype=torch.bfloat16)
        / 10.0
    ).clamp(-1, 1)
    main_cache = quantize_kv_dsv4(main_bf16)
    extra_cache = quantize_kv_dsv4(extra_bf16)
    main_deq = dequantize_kv_dsv4(main_cache)
    extra_deq = dequantize_kv_dsv4(extra_cache)

    q = (
        torch.randn(num_tokens, heads, d_qk, device=device, dtype=torch.bfloat16) / 10.0
    ).clamp(-1, 1)
    indices = torch.randint(
        0, s_kv, (num_tokens, topk), device=device, dtype=torch.int32
    )
    extra_indices = torch.randint(
        0, s_kv, (num_tokens, extra_topk), device=device, dtype=torch.int32
    )
    lengths = (
        None
        if full_tile
        else torch.randint(1, topk + 1, (num_tokens,), device=device, dtype=torch.int32)
    )
    extra_lengths = (
        None
        if full_tile
        else torch.randint(
            1, extra_topk + 1, (num_tokens,), device=device, dtype=torch.int32
        )
    )
    sink = torch.randn(heads, device=device, dtype=torch.float32) * 0.5
    sm_scale = d_qk**-0.5

    ref_main_idx = (
        indices
        if lengths is None
        else indices.masked_fill(
            torch.arange(topk, device=device)[None, :] >= lengths[:, None], -1
        )
    )
    ref_extra_idx = (
        extra_indices
        if extra_lengths is None
        else extra_indices.masked_fill(
            torch.arange(extra_topk, device=device)[None, :] >= extra_lengths[:, None],
            -1,
        )
    )
    combined_kv = torch.cat(
        [main_deq.reshape(-1, d_qk), extra_deq.reshape(-1, d_qk)], dim=0
    ).reshape(-1, 1, 1, d_qk)
    combined_idx = torch.cat(
        [
            ref_main_idx,
            torch.where(ref_extra_idx >= 0, ref_extra_idx + s_kv, -1),
        ],
        dim=-1,
    )
    ref_out, ref_lse = _ref_sparse_attn(
        q, combined_kv, combined_idx, sm_scale, d_v, attn_sink=sink
    )

    wrapper = SparseMLASm120Wrapper(d_v=d_v)
    out = torch.empty((num_tokens, heads, d_v), device=device, dtype=torch.bfloat16)
    lse = wrapper.run(
        q,
        main_cache,
        indices,
        out,
        sm_scale,
        topk_length=lengths,
        attn_sink=sink,
        extra_kv_cache=extra_cache,
        extra_indices=extra_indices,
        extra_topk_length=extra_lengths,
        return_lse=True,
    )
    torch.testing.assert_close(out, ref_out, atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(lse, ref_lse, atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize("heads", [3, 13, 24, 48, 96])
def test_sm120_fp8_prefill_runtime_heads_dsv41_mixed_fp4(heads: int) -> None:
    torch.manual_seed(900 + heads)
    device = torch.device("cuda")
    num_tokens, topk, extra_topk = 65, 128, 77
    d_qk, d_v = 512, 512
    main_bf16 = (
        torch.randn(6, 61, 1, d_qk, device=device, dtype=torch.bfloat16) / 10.0
    ).clamp(-1, 1)
    extra_bf16 = (
        torch.randn(6, 53, 1, d_qk, device=device, dtype=torch.bfloat16) / 10.0
    ).clamp(-1, 1)
    main_cache = quantize_kv_dsv4_1(main_bf16)
    extra_cache = quantize_kv_dsv4_1_fp4(extra_bf16)
    main_deq = dequantize_kv_dsv4_1(main_cache)
    extra_deq = dequantize_kv_dsv4_1_fp4(extra_cache)
    s_main, s_extra = 6 * 61, 6 * 53

    q = (
        torch.randn(num_tokens, heads, d_qk, device=device, dtype=torch.bfloat16) / 10.0
    ).clamp(-1, 1)
    indices = torch.randint(
        0, s_main, (num_tokens, topk), device=device, dtype=torch.int32
    )
    extra_indices = torch.randint(
        0, s_extra, (num_tokens, extra_topk), device=device, dtype=torch.int32
    )
    lengths = torch.randint(
        1, topk + 1, (num_tokens,), device=device, dtype=torch.int32
    )
    extra_lengths = torch.randint(
        1, extra_topk + 1, (num_tokens,), device=device, dtype=torch.int32
    )
    sink = torch.randn(heads, device=device, dtype=torch.float32) * 0.5
    sm_scale = d_qk**-0.5

    ref_main_idx = indices.masked_fill(
        torch.arange(topk, device=device)[None, :] >= lengths[:, None], -1
    )
    ref_extra_idx = extra_indices.masked_fill(
        torch.arange(extra_topk, device=device)[None, :] >= extra_lengths[:, None], -1
    )
    combined_kv = torch.cat(
        [main_deq.reshape(-1, d_qk), extra_deq.reshape(-1, d_qk)], dim=0
    ).reshape(-1, 1, 1, d_qk)
    combined_idx = torch.cat(
        [
            ref_main_idx,
            torch.where(ref_extra_idx >= 0, ref_extra_idx + s_main, -1),
        ],
        dim=-1,
    )
    ref_out, ref_lse = _ref_sparse_attn(
        q, combined_kv, combined_idx, sm_scale, d_v, attn_sink=sink
    )

    wrapper = SparseMLASm120Wrapper(
        kv_scale_format="ue8m0_g32", extra_kv_fp4=True, compute_precision="fp8"
    )
    out = torch.empty((num_tokens, heads, d_v), device=device, dtype=torch.bfloat16)
    lse = wrapper.run(
        q,
        main_cache,
        indices,
        out,
        sm_scale,
        topk_length=lengths,
        attn_sink=sink,
        extra_kv_cache=extra_cache,
        extra_indices=extra_indices,
        extra_topk_length=extra_lengths,
        return_lse=True,
    )
    torch.testing.assert_close(out, ref_out, atol=8e-2, rtol=8e-2)
    torch.testing.assert_close(lse, ref_lse, atol=6e-2, rtol=6e-2)


@pytest.mark.parametrize("heads", [3, 24, 96])
def test_sm120_fp8_prefill_runtime_heads_cuda_graph_replay(heads: int) -> None:
    torch.manual_seed(1100 + heads)
    device = torch.device("cuda")
    num_tokens, topk, page_size, num_blocks = 129, 256, 64, 10
    d_qk, d_v = 576, 512
    s_kv = num_blocks * page_size

    # Use high-contrast KV rows and sinks near log(topk) so input mutations
    # shift outputs and LSE well beyond FP8 tolerances.
    kv_bf16 = (
        torch.randn(num_blocks, page_size, 1, d_qk, device=device, dtype=torch.bfloat16)
        * 0.8
    ).clamp(-2, 2)
    kv_cache = quantize_kv_dsv3_2(kv_bf16)
    kv_dequant = dequantize_kv_dsv3_2(kv_cache)

    q = (
        torch.randn(num_tokens, heads, d_qk, device=device, dtype=torch.bfloat16) * 0.8
    ).clamp(-2, 2)
    indices = torch.randint(
        0, s_kv, (num_tokens, topk), device=device, dtype=torch.int32
    )
    sink = torch.full(
        (heads,), math.log(topk), device=device, dtype=torch.float32
    ) + torch.linspace(-0.5, 0.5, heads, device=device, dtype=torch.float32)
    sm_scale = d_qk**-0.5

    wrapper = SparseMLASm120Wrapper(d_v=d_v)
    out = torch.empty((num_tokens, heads, d_v), device=device, dtype=torch.bfloat16)
    lse = torch.empty((num_tokens, heads), device=device, dtype=torch.float32)

    # Warmup before capture (required by Wrapper contract).
    wrapper.run(q, kv_cache, indices, out, sm_scale, attn_sink=sink, out_lse=lse)
    eager_out, eager_lse = out.clone(), lse.clone()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.run(q, kv_cache, indices, out, sm_scale, attn_sink=sink, out_lse=lse)

    out.fill_(float("nan"))
    lse.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager_out)
    assert torch.equal(lse, eager_lse)

    # Mutate Q, indices, and sink in place; verify fresh eager differs
    # substantially from the pre-mutation outputs, replay matches fresh eager
    # bit-for-bit, and fresh eager matches the FP32 numerical reference.
    q.copy_(
        (
            torch.randn(num_tokens, heads, d_qk, device=device, dtype=torch.bfloat16)
            * 0.8
        ).clamp(-2, 2)
    )
    indices.copy_(
        torch.randint(0, s_kv, (num_tokens, topk), device=device, dtype=torch.int32)
    )
    sink.add_(1.5)

    fresh_out = torch.empty_like(out)
    fresh_lse = torch.empty_like(lse)
    wrapper.run(
        q, kv_cache, indices, fresh_out, sm_scale, attn_sink=sink, out_lse=fresh_lse
    )
    torch.cuda.synchronize()
    assert (fresh_out.float() - eager_out.float()).abs().max().item() > 0.15
    assert (fresh_lse - eager_lse).abs().max().item() > 0.5

    out.fill_(float("nan"))
    lse.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, fresh_out)
    assert torch.equal(lse, fresh_lse)

    ref_out, ref_lse = _ref_sparse_attn(
        q, kv_dequant, indices, sm_scale, d_v, attn_sink=sink
    )
    torch.testing.assert_close(fresh_out, ref_out, atol=8e-2, rtol=8e-2)
    torch.testing.assert_close(fresh_lse, ref_lse, atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize(
    "family,heads",
    [
        ("dsv3_2", 3),
        ("dsv3_2", 24),
        ("dsv3_2", 96),
        ("dsv4", 24),
        ("dsv4", 96),
        ("glm53_nope", 13),
        ("glm53_nope", 96),
        ("dsv4_1", 13),
        ("dsv4_1", 96),
    ],
)
def test_sm120_fp8_prefill_runtime_heads_structured_sink_sensitivity(
    family: str, heads: int
) -> None:
    """Zero Q + constant V + structured sinks near log(K) make sink omission fail loudly."""
    device = torch.device("cuda")
    num_tokens, topk, page_size, num_blocks = 65, 128, 64, 4
    s_kv = num_blocks * page_size
    d_qk, d_v = (576, 512) if family == "dsv3_2" else (512, 512)
    kv_bf16 = torch.full(
        (num_blocks, page_size, 1, d_qk), 0.5, device=device, dtype=torch.bfloat16
    )
    if family == "dsv3_2":
        kv_cache = quantize_kv_dsv3_2(kv_bf16)
        kv_dequant = dequantize_kv_dsv3_2(kv_cache)
        wrapper = SparseMLASm120Wrapper(d_v=d_v)
    elif family == "dsv4":
        kv_cache = quantize_kv_dsv4(kv_bf16)
        kv_dequant = dequantize_kv_dsv4(kv_cache)
        wrapper = SparseMLASm120Wrapper(d_v=d_v)
    elif family == "glm53_nope":
        packed = quantize_kv_glm53_nope(kv_bf16)
        kv_cache = packed[..., :528].contiguous()
        kv_dequant = dequantize_kv_dsv3_2(packed)[..., :512]
        wrapper = SparseMLASm120Wrapper(d_v=d_v, kv_scale_format="arbitrary_fp32")
    else:  # dsv4_1
        kv_cache = quantize_kv_dsv4_1(kv_bf16)
        kv_dequant = dequantize_kv_dsv4_1(kv_cache)
        wrapper = SparseMLASm120Wrapper(
            d_v=d_v, kv_scale_format="ue8m0_g32", compute_precision="fp8"
        )

    q = torch.zeros((num_tokens, heads, d_qk), device=device, dtype=torch.bfloat16)
    indices = (
        torch.arange(topk, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(num_tokens, topk)
        .contiguous()
    )
    assert s_kv >= topk
    # Pattern spans 50/50 split (log(K)), strong finite sink (100.0), negligible
    # sink (-100.0), and both infinities.
    pattern = [math.log(topk), 100.0, -100.0, float("-inf"), float("inf")]
    sink = torch.tensor(
        [pattern[h % len(pattern)] for h in range(heads)],
        device=device,
        dtype=torch.float32,
    )
    sm_scale = d_qk**-0.5

    out = torch.full(
        (num_tokens, heads, d_v), float("nan"), device=device, dtype=torch.bfloat16
    )
    lse = wrapper.run(
        q, kv_cache, indices, out, sm_scale, attn_sink=sink, return_lse=True
    )
    assert not torch.isnan(out).any()
    assert not torch.isnan(lse).any()

    ref_no_sink_out, ref_no_sink_lse = _ref_sparse_attn(
        q, kv_dequant, indices, sm_scale, d_v, attn_sink=None
    )
    # Head 0 has sink = log(K): exact 50/50 split -> out ≈ 0.25, lse ≈ log2(2*K).
    # Omitting the sink would give out = 0.5 and lse = log2(K) (errors 0.25 and 1.0).
    expected_out_h0 = 0.5 * topk / (topk + math.exp(math.log(topk)))
    expected_lse_h0 = math.log2(2 * topk)
    assert abs(expected_out_h0 - float(ref_no_sink_out[0, 0, 0])) > 0.2
    assert abs(expected_lse_h0 - float(ref_no_sink_lse[0, 0])) > 0.9
    torch.testing.assert_close(
        out[:, 0, :].float(),
        torch.full((num_tokens, d_v), expected_out_h0, device=device),
        atol=3e-2,
        rtol=3e-2,
    )
    torch.testing.assert_close(
        lse[:, 0],
        torch.full((num_tokens,), expected_lse_h0, device=device),
        atol=2e-2,
        rtol=2e-2,
    )
    # Head 1 has finite sink = 100.0: zero output and finite base-2 LSE ≈ 100 * log2(e).
    torch.testing.assert_close(
        out[:, 1, :].float(),
        torch.zeros((num_tokens, d_v), device=device),
        atol=1e-3,
        rtol=0.0,
    )
    assert torch.isfinite(lse[:, 1]).all()
    torch.testing.assert_close(
        lse[:, 1],
        torch.full((num_tokens,), 100.0 / math.log(2.0), device=device),
        atol=5e-2,
        rtol=1e-3,
    )
    # Head 2 has sink = -100.0 (negligible): matches no-sink output and LSE.
    torch.testing.assert_close(
        out[:, 2, :], ref_no_sink_out[:, 2, :], atol=3e-2, rtol=3e-2
    )
    torch.testing.assert_close(lse[:, 2], ref_no_sink_lse[:, 2], atol=2e-2, rtol=2e-2)
    if heads >= 4:
        # Head 3 has sink = -inf: matches no-sink output and LSE.
        torch.testing.assert_close(
            out[:, 3, :], ref_no_sink_out[:, 3, :], atol=3e-2, rtol=3e-2
        )
        torch.testing.assert_close(
            lse[:, 3], ref_no_sink_lse[:, 3], atol=2e-2, rtol=2e-2
        )
    if heads >= 5:
        # Head 4 has sink = +inf: zero output and +inf LSE.
        assert torch.count_nonzero(out[:, 4, :]).item() == 0
        assert torch.isposinf(lse[:, 4]).all()


def test_sm120_compiled_candidates_report_runtime_heads_prefill() -> None:
    module = get_sparse_mla_sm120_module()
    for heads in (1, 3, 6, 12):
        assert 1 in set(module.candidates(0, heads, 2048, 64, False, 64, "default"))
        assert 2 not in set(module.candidates(0, heads, 2048, 64, False, 64, "default"))
    for heads in (17, 24, 48, 96, 127):
        assert 2 in set(module.candidates(0, heads, 2048, 64, False, 64, "default"))
        assert 1 not in set(module.candidates(0, heads, 2048, 64, False, 64, "default"))
        assert 4 not in set(module.candidates(0, heads, 2048, 64, False, 64, "default"))
    for heads in (1, 3, 12, 24, 48, 96, 127):
        assert 2 in set(module.candidates(1, heads, 256, 64, False, 64, "default"))
        assert 3 in set(module.candidates(1, heads, 256, 64, True, 64, "default"))
        assert 1 in set(module.candidates(4, heads, 576, 64, False, 64, "default"))
        assert 1 in set(module.candidates(5, heads, 128, 64, False, 64, "fp8"))
        assert 1 in set(module.candidates(6, heads, 128, 64, False, 64, "fp8"))
    # SwapAB stays restricted to {64, 128}.
    assert 4 in set(module.candidates(0, 64, 2048, 64, False, 64, "default"))
    assert 4 in set(module.candidates(0, 128, 2048, 64, False, 64, "default"))
    assert 4 not in set(module.candidates(0, 96, 2048, 64, False, 64, "default"))


@pytest.mark.parametrize("heads", [13, 24, 48, 96])
@pytest.mark.parametrize("full_tile", [False, True])
def test_sm120_fp8_prefill_runtime_heads_dsv4_dual_extra_page2(
    heads: int, full_tile: bool
) -> None:
    """Exercises DSV4 dual MG with extra_page_block_size=2 (USE_WFP8_ROW_XOR=true)."""
    torch.manual_seed(1300 + heads + int(full_tile))
    device = torch.device("cuda")
    num_tokens, topk, extra_topk = 65, 128, 128
    d_qk, d_v = 512, 512
    main_pbs, extra_pbs = 64, 2
    num_main_blocks, num_extra_blocks = 8, 256
    s_main = num_main_blocks * main_pbs
    s_extra = num_extra_blocks * extra_pbs

    main_bf16 = (
        torch.randn(
            num_main_blocks, main_pbs, 1, d_qk, device=device, dtype=torch.bfloat16
        )
        / 10.0
    ).clamp(-1, 1)
    extra_bf16 = (
        torch.randn(
            num_extra_blocks, extra_pbs, 1, d_qk, device=device, dtype=torch.bfloat16
        )
        / 10.0
    ).clamp(-1, 1)
    main_cache = quantize_kv_dsv4(main_bf16)
    extra_cache = quantize_kv_dsv4(extra_bf16)
    main_deq = dequantize_kv_dsv4(main_cache)
    extra_deq = dequantize_kv_dsv4(extra_cache)

    q = (
        torch.randn(num_tokens, heads, d_qk, device=device, dtype=torch.bfloat16) / 10.0
    ).clamp(-1, 1)
    indices = torch.randint(
        0, s_main, (num_tokens, topk), device=device, dtype=torch.int32
    )
    extra_indices = torch.randint(
        0, s_extra, (num_tokens, extra_topk), device=device, dtype=torch.int32
    )
    lengths = (
        None
        if full_tile
        else torch.randint(0, topk + 1, (num_tokens,), device=device, dtype=torch.int32)
    )
    extra_lengths = (
        None
        if full_tile
        else torch.randint(
            0, extra_topk + 1, (num_tokens,), device=device, dtype=torch.int32
        )
    )
    if lengths is not None and extra_lengths is not None:
        lengths[0] = 0
        extra_lengths[0] = 0
    sink = torch.randn(heads, device=device, dtype=torch.float32) * 0.5
    sm_scale = d_qk**-0.5

    ref_main_idx = (
        indices
        if lengths is None
        else indices.masked_fill(
            torch.arange(topk, device=device)[None, :] >= lengths[:, None], -1
        )
    )
    ref_extra_idx = (
        extra_indices
        if extra_lengths is None
        else extra_indices.masked_fill(
            torch.arange(extra_topk, device=device)[None, :] >= extra_lengths[:, None],
            -1,
        )
    )
    combined_kv = torch.cat(
        [main_deq.reshape(-1, d_qk), extra_deq.reshape(-1, d_qk)], dim=0
    ).reshape(-1, 1, 1, d_qk)
    combined_idx = torch.cat(
        [
            ref_main_idx,
            torch.where(ref_extra_idx >= 0, ref_extra_idx + s_main, -1),
        ],
        dim=-1,
    )
    ref_out, ref_lse = _ref_sparse_attn(
        q, combined_kv, combined_idx, sm_scale, d_v, attn_sink=sink
    )

    wrapper = SparseMLASm120Wrapper(d_v=d_v)
    out = torch.empty((num_tokens, heads, d_v), device=device, dtype=torch.bfloat16)
    lse = wrapper.run(
        q,
        main_cache,
        indices,
        out,
        sm_scale,
        topk_length=lengths,
        attn_sink=sink,
        extra_kv_cache=extra_cache,
        extra_indices=extra_indices,
        extra_topk_length=extra_lengths,
        return_lse=True,
    )
    torch.testing.assert_close(out, ref_out, atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(lse, ref_lse, atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize(
    "family,heads,topk",
    [
        # SG runtime-H (validates prefill_sink_inv_denom +inf/-inf fix in prefill_sg.cuh)
        ("dsv3_2", 3, 128),
        ("dsv4_1", 13, 128),
        ("dots3_swa", 3, 576),
        # MG runtime-H
        ("dsv4", 24, 128),
        # CuTe FP8 prefill (partial & full 32-head tiles)
        ("glm53_nope", 13, 128),
        ("dsv4_1", 96, 128),
    ],
)
def test_sm120_fp8_prefill_runtime_heads_extreme_sinks_and_empty_rows(
    family: str, heads: int, topk: int
) -> None:
    """Verify +inf/-inf/finite sinks on both active and empty rows produce no NaN."""
    torch.manual_seed(1500 + heads + topk)
    device = torch.device("cuda")
    num_tokens, page_size = 65, 64
    num_blocks = max(6, (topk * 2 + page_size - 1) // page_size)
    s_kv = num_blocks * page_size

    if family == "dsv3_2":
        d_qk, d_v = 576, 512
        kv_cache = quantize_kv_dsv3_2(
            (
                torch.randn(
                    num_blocks, page_size, 1, d_qk, device=device, dtype=torch.bfloat16
                )
                / 10.0
            ).clamp(-1, 1)
        )
        kv_dequant = dequantize_kv_dsv3_2(kv_cache)
        wrapper = SparseMLASm120Wrapper(d_v=d_v)
    elif family == "dsv4":
        d_qk, d_v = 512, 512
        kv_cache = quantize_kv_dsv4(
            (
                torch.randn(
                    num_blocks, page_size, 1, d_qk, device=device, dtype=torch.bfloat16
                )
                / 10.0
            ).clamp(-1, 1)
        )
        kv_dequant = dequantize_kv_dsv4(kv_cache)
        wrapper = SparseMLASm120Wrapper(d_v=d_v)
    elif family == "dots3_swa":
        d_qk, d_v = 1088, 1024
        kv_cache = quantize_kv_dots3_swa(
            (
                torch.randn(
                    num_blocks, page_size, 1, d_qk, device=device, dtype=torch.bfloat16
                )
                / 10.0
            ).clamp(-1, 1)
        )
        kv_dequant = dequantize_kv_dots3_swa(kv_cache)
        wrapper = SparseMLASm120Wrapper(d_v=d_v)
    elif family == "glm53_nope":
        d_qk, d_v = 512, 512
        packed = quantize_kv_glm53_nope(
            (
                torch.randn(
                    num_blocks, page_size, 1, d_qk, device=device, dtype=torch.bfloat16
                )
                / 10.0
            ).clamp(-1, 1)
        )
        kv_cache = packed[..., :528].contiguous()
        kv_dequant = dequantize_kv_dsv3_2(packed)[..., :512]
        wrapper = SparseMLASm120Wrapper(d_v=d_v, kv_scale_format="arbitrary_fp32")
    else:  # dsv4_1
        d_qk, d_v = 512, 512
        kv_cache = quantize_kv_dsv4_1(
            (
                torch.randn(
                    num_blocks, page_size, 1, d_qk, device=device, dtype=torch.bfloat16
                )
                / 10.0
            ).clamp(-1, 1)
        )
        kv_dequant = dequantize_kv_dsv4_1(kv_cache)
        wrapper = SparseMLASm120Wrapper(
            d_v=d_v, kv_scale_format="ue8m0_g32", compute_precision="fp8"
        )

    q = (
        torch.randn(num_tokens, heads, d_qk, device=device, dtype=torch.bfloat16) / 10.0
    ).clamp(-1, 1)
    indices = torch.randint(
        0, s_kv, (num_tokens, topk), device=device, dtype=torch.int32
    )
    lengths = torch.full((num_tokens,), topk, device=device, dtype=torch.int32)
    lengths[0] = 0
    lengths[1] = 0
    sink = torch.zeros(heads, device=device, dtype=torch.float32)
    sink[0] = float("inf")
    sink[1] = float("-inf")
    if heads > 2:
        sink[2:] = 0.75
    sm_scale = d_qk**-0.5

    out = torch.empty((num_tokens, heads, d_v), device=device, dtype=torch.bfloat16)
    lse = wrapper.run(
        q,
        kv_cache,
        indices,
        out,
        sm_scale,
        topk_length=lengths,
        attn_sink=sink,
        return_lse=True,
    )
    assert not torch.isnan(out).any()
    assert not torch.isnan(lse).any()
    # Head 0 has +inf sink -> zero output and +inf LSE on both empty and active rows.
    assert torch.count_nonzero(out[:, 0, :]).item() == 0
    assert torch.isposinf(lse[:, 0]).all()
    # Empty rows (0, 1): zero output across all heads; head 1 (-inf sink) gets -inf LSE.
    assert torch.count_nonzero(out[:2]).item() == 0
    assert torch.isneginf(lse[:2, 1]).all()
    # Active rows on finite/negative-inf heads match reference.
    eff_lengths = lengths.clamp(max=513) if family == "dots3_swa" else lengths
    ref_idx = indices.masked_fill(
        torch.arange(topk, device=device)[None, :] >= eff_lengths[:, None], -1
    )
    ref_out, ref_lse = _ref_sparse_attn(
        q[2:], kv_dequant, ref_idx[2:], sm_scale, d_v, attn_sink=sink
    )
    torch.testing.assert_close(out[2:, 1:], ref_out[:, 1:], atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(lse[2:, 1:], ref_lse[:, 1:], atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize(
    "cache_format,heads",
    [
        ("fp8", 13),
        ("fp8", 24),
        ("fp8", 96),
        ("v41_fp8", 13),
        ("v41_fp8", 96),
        ("v41_mixed", 13),
        ("v41_mixed", 96),
    ],
)
def test_sm120_fp8_prefill_runtime_heads_mega(cache_format: str, heads: int) -> None:
    """Exercise fused Mega RoPE+FP8 epilogue on runtime-H SG, MG, and CuTe paths."""
    from tests.attention.sparse_mla_prefill_utils import (
        assert_mega_outputs,
        epilogue,
        fixture,
        poison_mega_destinations,
    )

    f = fixture(65, heads, cache_format)
    f["indices"][0][:, ::5] = -1
    f["prologue"]()
    opts = dict(
        topk_length=f["lengths"][0],
        attn_sink=f["sink"],
        extra_kv_cache=f["caches"][1],
        extra_indices=f["indices"][1],
        extra_topk_length=f["lengths"][1],
        return_lse=True,
    )
    lse = (
        f["wrapper"]
        .run(
            f["rotated"],
            f["caches"][0],
            f["indices"][0],
            f["context"],
            512**-0.5,
            **opts,
        )
        .clone()
    )
    epilogue(f["context"], f["positions"], f["cs"], f["out"], f["scales"])
    expected, scales = f["out"].float().clone(), f["scales"].clone()
    actual_out = torch.empty_like(f["out"])
    actual_scales = torch.empty_like(scales)
    actual_lse = torch.empty_like(lse)
    poison_mega_destinations(actual_out, actual_scales, actual_lse, scales)
    f["wrapper"].run_mega(
        f["q"],
        f["caches"][0],
        f["indices"][0],
        actual_out,
        512**-0.5,
        positions=f["positions"],
        cos_sin=f["cs"],
        output_scales=actual_scales,
        out_lse=actual_lse,
        **opts,
    )
    assert_mega_outputs(
        (actual_out, actual_scales, actual_lse), (expected, scales, lse)
    )


@pytest.mark.parametrize("model", [5, 6])
@pytest.mark.parametrize("heads", [32, 64, 96, 128])
def test_sm120_dsv41_cute_prefill_resolver_reports_cute_resources(
    model: int, heads: int
) -> None:
    """Resolver must report CuTe's 94336B shared memory and 384 threads for H%32==0."""
    from flashinfer.mla._sparse_mla_sm120._execution import resolve_attention

    kwargs = dict(
        model=model,
        tokens=65,
        heads=heads,
        topk=128,
        extra_topk=0,
        page_size=64,
        extra_page_size=0,
        page_stride_bytes=64 * 528,
        extra_page_stride_bytes=0,
        row_stride_bytes=528,
        indices_stride=128,
        extra_indices_stride=0,
        lse_stride=heads,
        has_lengths=False,
        has_extra_lengths=False,
        has_sink=False,
        extra_fp4=False,
        variant=1,
        precision="fp8",
        cpb=1,
        sm_count=148,
        max_shared_bytes=101376,
    )
    info = resolve_attention(**kwargs).inspect()
    assert info["block_threads"] == 384
    assert info["shared_bytes"] == 94336
    # A device whose opt-in shared memory fits SG (71696 B) but not CuTe (94336 B)
    # must fail at resolution time instead of crashing at launch.
    with pytest.raises(RuntimeError, match="shared memory exceeds device capacity"):
        resolve_attention(**dict(kwargs, max_shared_bytes=80000))


@pytest.mark.parametrize("kv_cache_format", ["fp8", "fp8_dsv41", "fp8_dsv41_inline"])
def test_sm120_trtllm_batch_decode_sparse_mla_dsv4_accepts_96_heads(
    kv_cache_format: str,
) -> None:
    """Public DSv4 functional API supports runtime-H prefill (e.g. 96 heads, T=65)."""
    from flashinfer.mla import trtllm_batch_decode_sparse_mla_dsv4

    torch.manual_seed(1700)
    device = torch.device("cuda")
    num_tokens, heads, topk, page_size, num_blocks = 65, 96, 128, 64, 8
    d_qk, d_v = 512, 512
    s_kv = num_blocks * page_size
    kv_bf16 = (
        torch.randn(num_blocks, page_size, 1, d_qk, device=device, dtype=torch.bfloat16)
        / 10.0
    ).clamp(-1, 1)
    if kv_cache_format == "fp8":
        kv_cache = quantize_kv_dsv4(kv_bf16)
        kv_dequant = dequantize_kv_dsv4(kv_cache)
    elif kv_cache_format == "fp8_dsv41":
        kv_cache = quantize_kv_dsv4_1(kv_bf16)
        kv_dequant = dequantize_kv_dsv4_1(kv_cache)
    else:
        footer = quantize_kv_dsv4_1(kv_bf16)
        kv_cache = _footer_to_inline(footer, 512, 16)
        kv_dequant = dequantize_kv_dsv4_1(footer)

    q = (
        torch.randn(num_tokens, heads, d_qk, device=device, dtype=torch.bfloat16) / 10.0
    ).clamp(-1, 1)
    indices = torch.randint(
        0, s_kv, (num_tokens, topk), device=device, dtype=torch.int32
    )
    lengths = torch.randint(
        1, topk + 1, (num_tokens,), device=device, dtype=torch.int32
    )
    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    sm_scale = d_qk**-0.5

    ref_idx = indices.masked_fill(
        torch.arange(topk, device=device)[None, :] >= lengths[:, None], -1
    )
    ref_out, _ = _ref_sparse_attn(q, kv_dequant, ref_idx, sm_scale, d_v)

    out = trtllm_batch_decode_sparse_mla_dsv4(
        query=q,
        swa_kv_cache=kv_cache,
        workspace_buffer=ws,
        sparse_indices=indices,
        swa_topk_lens=lengths,
        bmm1_scale=sm_scale,
        kv_layout="NHD",
        kv_cache_format=kv_cache_format,
        backend="sparse",
    )
    torch.testing.assert_close(out, ref_out, atol=6e-2, rtol=6e-2)
