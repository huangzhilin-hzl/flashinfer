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

"""CPU-only unit tests for non-power-of-two Sparse MLA head support (SM100/103 & SM120)."""

from __future__ import annotations

import pytest
import torch

from flashinfer.mla._batch_mla._backends.trtllm_gen_backend import (
    _BatchMLAPagedAttentionTrtllmGenBackend,
    _trtllm_gen_mla_incompatibility_reason,
    _trtllm_gen_sparse_mla_padded_heads,
)
from flashinfer.mla._sparse_mla_sm120 import _policy as sm120_policy
from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes

pytestmark = pytest.mark.cpu_only


# ── Track A: SM100 / SM103 / SM107 TRTLLM-GEN Sparse MLA ────────────────────


@pytest.mark.parametrize(
    "num_heads", [65, 70, 72, 80, 88, 95, 96, 97, 104, 112, 120, 127]
)
def test_trtllm_gen_incompatibility_reason_lifts_head_gap_only_for_sparse(
    num_heads: int,
) -> None:
    dense_reason = _trtllm_gen_mla_incompatibility_reason(
        num_heads_q=num_heads, block_size=64, sparse_mla_top_k=0
    )
    assert dense_reason == (
        "trtllm-gen MLA decode does not support 64 < num_heads_q < 128; "
        f"got num_heads_q={num_heads}."
    )

    assert (
        _trtllm_gen_mla_incompatibility_reason(
            num_heads_q=num_heads, block_size=32, sparse_mla_top_k=128
        )
        is None
    )
    assert (
        _trtllm_gen_mla_incompatibility_reason(
            num_heads_q=num_heads,
            block_size=64,
            has_var_q=True,
            lse_requested=False,
            sparse_mla_top_k=2048,
        )
        is None
    )
    # Other native constraints still apply when sparse_mla_top_k > 0.
    assert (
        _trtllm_gen_mla_incompatibility_reason(
            num_heads_q=num_heads, block_size=16, sparse_mla_top_k=128
        )
        is not None
    )
    assert (
        _trtllm_gen_mla_incompatibility_reason(
            num_heads_q=num_heads,
            block_size=64,
            has_var_q=True,
            lse_requested=True,
            sparse_mla_top_k=128,
        )
        is not None
    )
    assert (
        _trtllm_gen_mla_incompatibility_reason(
            num_heads_q=num_heads,
            block_size=64,
            causal=False,
            max_q_len=2,
            sparse_mla_top_k=128,
        )
        is not None
    )


@pytest.mark.parametrize(
    "num_heads,sparse_mla_top_k,expected",
    [
        # Dense MLA never pads internally.
        (96, 0, 96),
        (70, 0, 70),
        # Sparse <= 64 and 128 stay native.
        (1, 128, 1),
        (24, 128, 24),
        (48, 128, 48),
        (64, 128, 64),
        (128, 128, 128),
        # Sparse multiples of 8 in (64, 128) run native multi-tile SwapsMmaAb (zero pad).
        (72, 128, 72),
        (80, 128, 80),
        (88, 128, 88),
        (96, 2048, 96),
        (104, 128, 104),
        (112, 128, 112),
        (120, 128, 120),
        # Sparse non-multiples of 8 in (64, 128) pad to next multiple of 32.
        (65, 128, 96),
        (70, 128, 96),
        (95, 128, 96),
        (97, 128, 128),
        (100, 2048, 128),
        (127, 128, 128),
    ],
)
def test_trtllm_gen_sparse_mla_padded_heads(
    num_heads: int, sparse_mla_top_k: int, expected: int
) -> None:
    assert _trtllm_gen_sparse_mla_padded_heads(num_heads, sparse_mla_top_k) == expected


def _make_mock_trtllm_runner(
    *,
    native_run,
    kv_cache: torch.Tensor,
    sparse_mla_top_k: int = 128,
    sm_count: int = 148,
    sinks=None,
    return_lse: bool = False,
    lse=None,
) -> _BatchMLAPagedAttentionTrtllmGenBackend:
    workspace = torch.zeros(1024, dtype=torch.uint8)
    backend = _BatchMLAPagedAttentionTrtllmGenBackend(workspace)
    backend._is_planned = False
    backend._initialize_execution(
        native_run=native_run,
        sm_count=sm_count,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        page_size=kv_cache.shape[-2],
        max_seq_len=128,
        bmm1_scale=1.0,
        bmm2_scale=1.0,
        enable_pdl=False,
        sparse_mla_top_k=sparse_mla_top_k,
        uses_shared_paged_kv_idx=True,
        use_fp16_softmax=None,
    )
    backend.kv_cache = kv_cache
    backend._qk_nope_head_dim = 128
    backend.sinks = sinks
    backend.skip_softmax_threshold_scale_factor = None
    backend._is_var_seq = False
    backend.return_lse = return_lse
    backend.lse = lse
    backend.return_lse_base = "base2"
    return backend


@pytest.mark.parametrize("num_heads", [72, 80, 96, 112, 120])
def test_trtllm_gen_runner_zero_copy_native_for_multiples_of_8(num_heads: int) -> None:
    captured = {}

    def fake_native_run(*args):
        captured["out"] = args[0]
        captured["query"] = args[2]
        captured["counter"] = args[6]
        captured["sinks"] = args[22]
        captured["lse"] = args[28]

    kv_cache = torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16)
    sinks = torch.randn(num_heads, dtype=torch.float32)
    lse = torch.empty((2, num_heads), dtype=torch.float32)
    runner = _make_mock_trtllm_runner(
        native_run=fake_native_run,
        kv_cache=kv_cache,
        sinks=sinks,
        return_lse=True,
        lse=lse,
    )
    query = torch.randn((2, 1, num_heads, 576), dtype=torch.bfloat16)
    block_tables = torch.zeros((2, 1, 128), dtype=torch.int32)
    seq_lens = torch.full((2,), 128, dtype=torch.int32)
    out = torch.empty((2, 1, num_heads, 512), dtype=torch.bfloat16)
    counter = torch.zeros(
        get_trtllm_gen_multi_ctas_kv_counter_bytes(2, num_heads, 148) // 4,
        dtype=torch.int32,
    )

    ret = runner.forward(
        [query, block_tables, seq_lens, out],
        multi_ctas_kv_counter_buffer=counter,
    )
    assert ret is out
    assert captured["out"] is out
    assert captured["query"].data_ptr() == query.data_ptr()
    assert tuple(captured["query"].shape) == (2, num_heads, 576)
    assert captured["lse"] is lse
    assert captured["sinks"] is sinks
    assert captured["counter"] is counter


@pytest.mark.parametrize(
    "num_heads,expected_padded,dtype",
    [
        (65, 96, torch.bfloat16),
        (70, 96, torch.float8_e4m3fn),
        (95, 96, torch.bfloat16),
        (97, 128, torch.bfloat16),
        (127, 128, torch.float8_e4m3fn),
    ],
)
def test_trtllm_gen_runner_internal_head_padding_uniform(
    num_heads: int, expected_padded: int, dtype: torch.dtype
) -> None:
    captured = {}

    def fake_native_run(*args):
        out_exec = args[0]
        q_exec = args[2]
        counter = args[6]
        sinks_exec = args[22]
        lse_exec = args[28]
        lse_stride0 = args[30]
        lse_stride1 = args[31]
        captured["q_exec"] = q_exec.clone()
        captured["out_shape"] = tuple(out_exec.shape)
        captured["counter_bytes"] = counter.numel() * counter.element_size()
        captured["sinks_exec"] = sinks_exec.clone()
        captured["lse_strides"] = (lse_stride0, lse_stride1)
        # Fill deterministic per-head values including distinct tail sentinel.
        head_vals = torch.arange(expected_padded, dtype=torch.bfloat16).view(
            1, 1, expected_padded, 1
        )
        out_exec.copy_(head_vals.expand_as(out_exec))
        lse_exec.copy_(
            torch.arange(expected_padded, dtype=torch.float32)
            .view(1, expected_padded)
            .expand_as(lse_exec)
        )

    batch_size, q_len = 4, 2
    kv_cache = torch.zeros((4, 1, 32, 576), dtype=dtype)
    sinks = torch.arange(num_heads, dtype=torch.float32) + 0.5
    lse = torch.empty((batch_size * q_len, num_heads), dtype=torch.float32)
    runner = _make_mock_trtllm_runner(
        native_run=fake_native_run,
        kv_cache=kv_cache,
        sm_count=148,
        sinks=sinks,
        return_lse=True,
        lse=lse,
    )
    query = (torch.randn((batch_size, q_len, num_heads, 576)) * 0.25).to(dtype)
    block_tables = torch.zeros((batch_size, q_len, 128), dtype=torch.int32)
    seq_lens = torch.full((batch_size,), 128, dtype=torch.int32)
    out = torch.empty((batch_size, q_len, num_heads, 512), dtype=torch.bfloat16)

    # Supply a caller counter buffer sized only for unpadded num_heads; when
    # batch_size * expected_padded > sm_count, runner must upgrade counter size.
    small_counter_bytes = get_trtllm_gen_multi_ctas_kv_counter_bytes(
        batch_size, num_heads, 148
    )
    caller_counter = torch.zeros(small_counter_bytes // 4, dtype=torch.int32)

    ret = runner.forward(
        [query, block_tables, seq_lens, out],
        multi_ctas_kv_counter_buffer=caller_counter,
    )
    assert ret is out
    assert tuple(captured["q_exec"].shape) == (batch_size * q_len, expected_padded, 576)
    assert torch.equal(
        captured["q_exec"][:, :num_heads, :].to(torch.float32),
        query.flatten(0, 1).to(torch.float32),
    )
    assert torch.equal(
        captured["q_exec"][:, num_heads:, :].to(torch.float32),
        torch.zeros((batch_size * q_len, expected_padded - num_heads, 576)),
    )
    assert captured["out_shape"] == (batch_size, q_len, expected_padded, 512)
    assert captured["lse_strides"] == (expected_padded, 1)
    assert torch.equal(captured["sinks_exec"][:num_heads], sinks)
    assert torch.equal(
        captured["sinks_exec"][num_heads:],
        torch.zeros(expected_padded - num_heads, dtype=torch.float32),
    )
    required_padded_bytes = get_trtllm_gen_multi_ctas_kv_counter_bytes(
        batch_size, expected_padded, 148
    )
    assert captured["counter_bytes"] >= required_padded_bytes

    expected_out = (
        torch.arange(num_heads, dtype=torch.bfloat16)
        .view(1, 1, num_heads, 1)
        .expand_as(out)
    )
    expected_lse = (
        torch.arange(num_heads, dtype=torch.float32).view(1, num_heads).expand_as(lse)
    )
    assert torch.equal(out, expected_out)
    assert torch.equal(lse, expected_lse)


def test_trtllm_gen_runner_internal_head_padding_ragged_and_top_k_lens() -> None:
    captured = {}

    def fake_native_run(*args):
        out_exec = args[0]
        q_exec = args[2]
        captured["q_shape"] = tuple(q_exec.shape)
        captured["out_shape"] = tuple(out_exec.shape)
        captured["cum_seq_lens_q"] = args[23]
        captured["top_k_lens"] = args[33]
        out_exec.copy_(
            torch.arange(out_exec.shape[-2], dtype=torch.bfloat16)
            .view(1, out_exec.shape[-2], 1)
            .expand_as(out_exec)
        )

    num_heads, total_q = 70, 5
    kv_cache = torch.zeros((4, 1, 32, 512), dtype=torch.bfloat16)
    runner = _make_mock_trtllm_runner(
        native_run=fake_native_run,
        kv_cache=kv_cache,
        sparse_mla_top_k=128,
        return_lse=False,
    )
    query = torch.randn((total_q, num_heads, 512), dtype=torch.bfloat16)
    block_tables = torch.zeros((total_q, 128), dtype=torch.int32)
    seq_lens = torch.tensor([128, 128], dtype=torch.int32)
    out = torch.empty((total_q, num_heads, 512), dtype=torch.bfloat16)
    top_k_lens = torch.tensor([64, 96, 128, 32, 128], dtype=torch.int32)
    cum_seq_lens_q = torch.tensor([0, 2, 5], dtype=torch.int32)

    ret = runner.forward(
        [query, block_tables, seq_lens, out, top_k_lens],
        cum_seq_lens_q=cum_seq_lens_q,
        max_q_len=3,
    )
    assert ret is out
    assert captured["q_shape"] == (total_q, 96, 512)
    assert captured["out_shape"] == (total_q, 96, 512)
    assert captured["cum_seq_lens_q"] is cum_seq_lens_q
    assert captured["top_k_lens"] is top_k_lens
    expected_out = (
        torch.arange(num_heads, dtype=torch.bfloat16)
        .view(1, num_heads, 1)
        .expand_as(out)
    )
    assert torch.equal(out, expected_out)


# ── Track B: SM120 Sparse MLA FP8 Prefill Runtime-H Policy ──────────────────


def _mock_sm120_candidates(
    model: int,
    heads: int,
    topk: int,
    page: int,
    dual: bool,
    extra_page: int = 64,
    precision: str = "default",
) -> frozenset[int]:
    """Mirror C++ attention_resolve.cu::candidates() with runtime-H prefill."""
    if not (1 <= heads <= 128) or topk < 1 or page < 1:
        return frozenset()
    if model == 4 and topk < 513:
        return frozenset()
    variants = {0}
    whole_tile = topk % 64 == 0
    if precision == "bf16" and model in (5, 6):
        variants.add(1)
        return frozenset(variants)
    if not whole_tile:
        return frozenset(variants)
    if model in (0, 2, 3):  # DSV3_2, GLM_NSA, GLM53_NOPE
        if not dual:
            if heads <= 16:
                variants.add(1)
            else:
                variants.add(2)
            if heads in (64, 128):
                variants.add(4)
    elif model == 1:  # DSV4
        variants.add(3 if dual else 2)
    elif model in (4, 5, 6):  # DOTS3_SWA, DSV4_1, DSV4_1_INLINE
        if not dual or model in (5, 6):
            variants.add(1)
    return frozenset(variants)


@pytest.mark.parametrize(
    "model,heads,topk,dual,expected_variant",
    [
        # V32 / GLM_NSA / GLM53_NOPE: <= 16 -> SG, > 16 -> MG (SwapAB only for 64/128)
        (0, 3, 2048, False, sm120_policy.KernelVariant.PREFILL_SG),
        (0, 6, 2048, False, sm120_policy.KernelVariant.PREFILL_SG),
        (0, 12, 2048, False, sm120_policy.KernelVariant.PREFILL_SG),
        (0, 24, 2048, False, sm120_policy.KernelVariant.PREFILL_MG),
        (0, 48, 2048, False, sm120_policy.KernelVariant.PREFILL_MG),
        (0, 96, 2048, False, sm120_policy.KernelVariant.PREFILL_MG),
        (2, 96, 2048, False, sm120_policy.KernelVariant.PREFILL_MG),
        (3, 3, 2176, False, sm120_policy.KernelVariant.PREFILL_SG),
        (3, 24, 2176, False, sm120_policy.KernelVariant.PREFILL_MG),
        (3, 96, 2176, False, sm120_policy.KernelVariant.PREFILL_MG),
        # DSV4 single & dual: 1..128 -> MG / MG_DUAL
        (1, 3, 512, False, sm120_policy.KernelVariant.PREFILL_MG),
        (1, 12, 512, False, sm120_policy.KernelVariant.PREFILL_MG),
        (1, 24, 512, False, sm120_policy.KernelVariant.PREFILL_MG),
        (1, 48, 512, False, sm120_policy.KernelVariant.PREFILL_MG),
        (1, 96, 512, False, sm120_policy.KernelVariant.PREFILL_MG),
        (1, 96, 512, True, sm120_policy.KernelVariant.PREFILL_MG_DUAL),
        # DOTS3_SWA: 1..128 -> SG
        (4, 3, 576, False, sm120_policy.KernelVariant.PREFILL_SG),
        (4, 24, 576, False, sm120_policy.KernelVariant.PREFILL_SG),
        (4, 96, 576, False, sm120_policy.KernelVariant.PREFILL_SG),
        (4, 128, 576, False, sm120_policy.KernelVariant.PREFILL_SG),
        # DSV4_1 & DSV4_1_INLINE: 1..128 -> SG
        (5, 3, 512, False, sm120_policy.KernelVariant.PREFILL_SG),
        (5, 13, 128, True, sm120_policy.KernelVariant.PREFILL_SG),
        (5, 96, 512, False, sm120_policy.KernelVariant.PREFILL_SG),
        (6, 96, 512, False, sm120_policy.KernelVariant.PREFILL_SG),
    ],
)
@pytest.mark.parametrize("num_tokens", [65, 8192])
def test_sm120_policy_routes_runtime_heads_prefill_above_decode_cutoff(
    monkeypatch,
    model: int,
    heads: int,
    topk: int,
    dual: bool,
    expected_variant,
    num_tokens: int,
) -> None:
    monkeypatch.setattr(sm120_policy, "_candidates", _mock_sm120_candidates)
    planned = sm120_policy.plan(
        num_tokens,
        heads,
        topk,
        model,
        64,
        dual,
        sm120_policy._PREFILL_IMPL_AUTO,
        torch.device("cpu"),
    )
    assert planned is not None
    assert planned.variant is expected_variant
    assert planned.cpb == -1


def test_sm120_policy_dsv41_explicit_fp8_accepts_runtime_heads_and_rejects_ragged_topk(
    monkeypatch,
) -> None:
    monkeypatch.setattr(sm120_policy, "_candidates", _mock_sm120_candidates)
    sm120_policy._precision_plan_memo.clear()
    for heads in (1, 3, 13, 24, 48, 96, 127, 128):
        planned = sm120_policy.plan(
            65,
            heads,
            128,
            sm120_policy._MODEL_TYPE_DSV4_1,
            61,
            True,
            sm120_policy._PREFILL_IMPL_AUTO,
            torch.device("cpu"),
            extra_topk=77,
            extra_fp4=True,
            compute_precision="fp8",
        )
        assert planned is not None
        assert planned.variant is sm120_policy.KernelVariant.PREFILL_SG
    with pytest.raises(ValueError, match=r"1 <= heads <= 128"):
        sm120_policy.plan(
            65,
            13,
            100,
            sm120_policy._MODEL_TYPE_DSV4_1,
            61,
            False,
            sm120_policy._PREFILL_IMPL_AUTO,
            torch.device("cpu"),
            compute_precision="fp8",
        )
