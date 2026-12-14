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
    use_fp16_softmax=None,
    workspace_size: int = 1024,
) -> _BatchMLAPagedAttentionTrtllmGenBackend:
    workspace = torch.zeros(workspace_size, dtype=torch.uint8)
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
        use_fp16_softmax=use_fp16_softmax,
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


def test_trtllm_gen_runner_cache_key_extras_handles_1d_tensor_and_list_sinks() -> None:
    kv_cache = torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16)
    query = torch.randn((2, 1, 96, 576), dtype=torch.bfloat16)
    block_tables = torch.zeros((2, 1, 128), dtype=torch.int32)
    seq_lens = torch.full((2,), 128, dtype=torch.int32)
    out = torch.empty((2, 1, 96, 512), dtype=torch.bfloat16)
    inputs = [query, block_tables, seq_lens, out]

    runner_none = _make_mock_trtllm_runner(
        native_run=lambda *a: None, kv_cache=kv_cache, sinks=None
    )
    runner_tensor = _make_mock_trtllm_runner(
        native_run=lambda *a: None,
        kv_cache=kv_cache,
        sinks=torch.randn(96, dtype=torch.float32),
    )
    runner_list = _make_mock_trtllm_runner(
        native_run=lambda *a: None,
        kv_cache=kv_cache,
        sinks=[torch.randn(96, dtype=torch.float32)],
    )
    runner_fp16_softmax = _make_mock_trtllm_runner(
        native_run=lambda *a: None,
        kv_cache=kv_cache,
        sinks=None,
        use_fp16_softmax=True,
    )
    runner_supplied_lse = _make_mock_trtllm_runner(
        native_run=lambda *a: None,
        kv_cache=kv_cache,
        return_lse=False,
        lse=torch.empty((2, 96), dtype=torch.float32),
    )
    runner_return_lse = _make_mock_trtllm_runner(
        native_run=lambda *a: None,
        kv_cache=kv_cache,
        return_lse=True,
        lse=None,
    )

    key_none = runner_none.get_cache_key_extras(inputs)
    key_tensor = runner_tensor.get_cache_key_extras(inputs)
    key_list = runner_list.get_cache_key_extras(inputs)
    key_fp16 = runner_fp16_softmax.get_cache_key_extras(inputs)

    # sinks_key is at index 14; 1D tensor and singleton list unify to ((96,), float32).
    assert key_none[14] is None
    assert key_tensor[14] == ((96,), torch.float32)
    assert key_list == key_tensor
    assert key_none != key_tensor
    # use_fp16_softmax must distinguish tuning keys.
    assert key_fp16 != key_none
    assert key_fp16[-1] is True
    assert key_none[-1] is False
    # Supplied lse with return_lse=False must hash identically to return_lse=True.
    assert runner_supplied_lse.get_cache_key_extras(
        inputs
    ) == runner_return_lse.get_cache_key_extras(inputs)


def test_trtllm_gen_runner_reuses_workspace_counter_buffer_on_cuda(monkeypatch) -> None:
    import flashinfer.mla._batch_mla._backends.trtllm_gen_backend as trtllm_mod

    ws_calls = []
    shared_counter = torch.zeros(
        get_trtllm_gen_multi_ctas_kv_counter_bytes(4, 96, 148), dtype=torch.uint8
    )

    def fake_ws_counter(workspace, batch_size, num_qo_heads, sm_count, device):
        ws_calls.append((id(workspace), batch_size, num_qo_heads, sm_count))
        return shared_counter

    monkeypatch.setattr(
        trtllm_mod, "_get_trtllm_gen_workspace_counter_buffer", fake_ws_counter
    )

    class _FakeCudaDevice:
        type = "cuda"

        def __eq__(self, other):
            return other == torch.device("cpu") or isinstance(other, _FakeCudaDevice)

    class _FakeQueryProxy:
        """Minimal query wrapper reporting device.type == 'cuda' on CPU hosts."""

        def __init__(self, tensor: torch.Tensor):
            self._t = tensor
            self.device = _FakeCudaDevice()

        def __getattr__(self, name):
            return getattr(self._t, name)

        def flatten(self, start_dim=0, end_dim=-1):
            return self._t.flatten(start_dim, end_dim)

    workspace = torch.zeros(1024, dtype=torch.uint8)
    kv_cache = torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16)
    seen_counters = []

    def make_runner():
        r = _make_mock_trtllm_runner(
            native_run=lambda *args: seen_counters.append(args[6]),
            kv_cache=kv_cache,
            sm_count=148,
        )
        r._workspace_buffer = workspace
        return r

    q_real = torch.randn((4, 1, 70, 576), dtype=torch.bfloat16)
    block_tables = torch.zeros((4, 1, 128), dtype=torch.int32)
    seq_lens = torch.full((4,), 128, dtype=torch.int32)
    out = torch.empty((4, 1, 70, 512), dtype=torch.bfloat16)
    undersized_caller = torch.zeros(
        get_trtllm_gen_multi_ctas_kv_counter_bytes(4, 70, 148), dtype=torch.uint8
    )

    # Two distinct functional runner instances sharing one workspace (as in
    # trtllm_batch_decode_with_kv_cache_mla) must both reuse the workspace counter.
    make_runner().forward([_FakeQueryProxy(q_real), block_tables, seq_lens, out])
    make_runner().forward(
        [_FakeQueryProxy(q_real), block_tables, seq_lens, out],
        multi_ctas_kv_counter_buffer=undersized_caller,
    )
    assert len(ws_calls) == 2
    assert ws_calls == [(id(workspace), 4, 96, 148), (id(workspace), 4, 96, 148)]
    assert seen_counters[0] is shared_counter
    assert seen_counters[1] is shared_counter


@pytest.mark.parametrize("num_heads", [70, 96, 97, 128])
@pytest.mark.parametrize("ragged", [False, True])
def test_trtllm_gen_runner_noncontiguous_out_preserves_sentinels(
    num_heads: int, ragged: bool
) -> None:
    """F1: Both native and head-padded paths stage non-contiguous outputs safely."""

    def fake_native_packed_store(*args):
        out_exec = args[0]
        # Native TMA/reduction requires packed contiguous, 16-byte-aligned output.
        assert out_exec.is_contiguous()
        assert out_exec.data_ptr() % 16 == 0
        exec_heads = out_exec.shape[-2]
        view_shape = (1, exec_heads, 1) if ragged else (1, 1, exec_heads, 1)
        out_exec.copy_(
            torch.arange(exec_heads, dtype=torch.bfloat16)
            .view(*view_shape)
            .expand_as(out_exec)
        )

    kv_cache = torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16)
    sentinel = -99.0
    if ragged:
        total_q = 4
        out_backing = torch.full(
            (total_q, num_heads + 4, 512), sentinel, dtype=torch.bfloat16
        )
        out = out_backing[:, :num_heads, :]
        query = torch.randn((total_q, num_heads, 576), dtype=torch.bfloat16)
        block_tables = torch.zeros((total_q, 128), dtype=torch.int32)
        seq_lens = torch.full((2,), 128, dtype=torch.int32)
        cum_q = torch.tensor([0, 2, 4], dtype=torch.int32)
        runner = _make_mock_trtllm_runner(
            native_run=fake_native_packed_store, kv_cache=kv_cache, return_lse=False
        )
        ret = runner.forward(
            [query, block_tables, seq_lens, out], cum_seq_lens_q=cum_q, max_q_len=2
        )
        expected_out = (
            torch.arange(num_heads, dtype=torch.bfloat16)
            .view(1, num_heads, 1)
            .expand_as(out)
        )
        sentinel_slice = out_backing[:, num_heads:, :]
    else:
        out_backing = torch.full(
            (2, 2, num_heads + 4, 512), sentinel, dtype=torch.bfloat16
        )
        out = out_backing[:, :, :num_heads, :]
        query = torch.randn((2, 2, num_heads, 576), dtype=torch.bfloat16)
        block_tables = torch.zeros((2, 2, 128), dtype=torch.int32)
        seq_lens = torch.full((2,), 128, dtype=torch.int32)
        runner = _make_mock_trtllm_runner(
            native_run=fake_native_packed_store, kv_cache=kv_cache, return_lse=False
        )
        ret = runner.forward([query, block_tables, seq_lens, out])
        expected_out = (
            torch.arange(num_heads, dtype=torch.bfloat16)
            .view(1, 1, num_heads, 1)
            .expand_as(out)
        )
        sentinel_slice = out_backing[:, :, num_heads:, :]

    assert not out.is_contiguous()
    assert ret is out
    assert torch.equal(out, expected_out)
    assert torch.equal(sentinel_slice, torch.full_like(sentinel_slice, sentinel))


def test_trtllm_gen_runner_misaligned_contiguous_out_is_staged() -> None:
    """F1: Contiguous but non-16B-aligned output views are staged into aligned storage."""
    num_heads = 96
    seen_aligned = []

    def fake_native_run(*args):
        out_exec = args[0]
        seen_aligned.append(out_exec.data_ptr() % 16 == 0 and out_exec.is_contiguous())
        out_exec.fill_(3.0)

    flat_backing = torch.full(
        (1 * 1 * num_heads * 512 + 8,), -7.0, dtype=torch.bfloat16
    )
    # Offset by 1 BF16 element (2 bytes) -> contiguous but not 16B-aligned.
    out = flat_backing[1 : 1 + num_heads * 512].view(1, 1, num_heads, 512)
    assert out.is_contiguous()
    assert out.data_ptr() % 16 != 0
    kv_cache = torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16)
    runner = _make_mock_trtllm_runner(native_run=fake_native_run, kv_cache=kv_cache)
    ret = runner.forward(
        [
            torch.randn((1, 1, num_heads, 576), dtype=torch.bfloat16),
            torch.zeros((1, 1, 128), dtype=torch.int32),
            torch.full((1,), 128, dtype=torch.int32),
            out,
        ]
    )
    assert ret is out
    assert seen_aligned == [True]
    assert torch.equal(out, torch.full_like(out, 3.0))
    assert flat_backing[0].item() == -7.0
    assert torch.equal(
        flat_backing[1 + num_heads * 512 :],
        torch.full((7,), -7.0, dtype=torch.bfloat16),
    )


def test_trtllm_gen_empty_batch_skips_native_and_autotuner(monkeypatch) -> None:
    """F2: Empty B=0, Q=0, and ragged total_q=0 exit before autotuner and native launch."""
    import flashinfer.mla._core as mla_core

    native_calls = 0

    def forbid_native(*args):
        nonlocal native_calls
        native_calls += 1
        raise AssertionError("native launcher must not be called for empty requests")

    kv_cache = torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16)
    runner = _make_mock_trtllm_runner(native_run=forbid_native, kv_cache=kv_cache)

    # Runner direct: B == 0, uniform Q == 0, and ragged total_q == 0.
    for shape_q, shape_bt, shape_sl, shape_out, extra_kwargs in (
        ((0, 1, 70, 576), (0, 1, 128), (0,), (0, 1, 70, 512), {}),
        ((2, 0, 96, 576), (2, 0, 128), (2,), (2, 0, 96, 512), {}),
        (
            (0, 96, 576),
            (0, 128),
            (2,),
            (0, 96, 512),
            {
                "cum_seq_lens_q": torch.tensor([0, 0, 0], dtype=torch.int32),
                "max_q_len": 1,
            },
        ),
    ):
        out = torch.empty(shape_out, dtype=torch.bfloat16)
        ret = runner.forward(
            [
                torch.empty(shape_q, dtype=torch.bfloat16),
                torch.empty(shape_bt, dtype=torch.int32),
                torch.zeros(shape_sl, dtype=torch.int32),
                out,
            ],
            **extra_kwargs,
        )
        assert ret is out
    # Non-empty ragged query with max_q_len <= 0 must raise rather than silently skip.
    for bad_max_q_len in (0, -1):
        with pytest.raises(ValueError, match="max_q_len must be positive"):
            runner.forward(
                [
                    torch.randn((2, 96, 576), dtype=torch.bfloat16),
                    torch.zeros((2, 128), dtype=torch.int32),
                    torch.full((1,), 128, dtype=torch.int32),
                    torch.empty((2, 96, 512), dtype=torch.bfloat16),
                ],
                cum_seq_lens_q=torch.tensor([0, 2], dtype=torch.int32),
                max_q_len=bad_max_q_len,
            )
    assert native_calls == 0

    # End-to-end _mla_with_kv_cache_impl: neither AutoTuner nor JIT module is invoked.
    monkeypatch.setattr(mla_core, "device_support_pdl", lambda device: False)
    monkeypatch.setattr(mla_core, "get_device_sm_count", lambda device: 148)
    monkeypatch.setattr(
        mla_core,
        "get_trtllm_gen_fmha_module",
        lambda: (_ for _ in ()).throw(
            AssertionError("native module must not load on empty batch")
        ),
    )
    monkeypatch.setattr(
        mla_core.AutoTuner,
        "choose_one",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("autotuner must not run on empty batch")
        ),
    )

    ws = torch.zeros(1024, dtype=torch.uint8)
    for b, q_len, heads in ((0, 1, 70), (2, 0, 96)):
        user_out = torch.empty((b, q_len, heads, 512), dtype=torch.bfloat16)
        user_lse = torch.empty((b * q_len, heads), dtype=torch.float32)
        out_ret, lse_ret = mla_core._mla_with_kv_cache_impl(
            query=torch.empty((b, q_len, heads, 576), dtype=torch.bfloat16),
            kv_cache=kv_cache,
            workspace_buffer=ws,
            qk_nope_head_dim=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            block_tables=torch.empty((b, q_len, 128), dtype=torch.int32),
            seq_lens=torch.zeros((b,), dtype=torch.int32),
            max_seq_len=128,
            sparse_mla_top_k=128,
            out=user_out,
            lse=user_lse,
            return_lse=True,
            backend="trtllm-gen",
        )
        assert out_ret is user_out
        assert lse_ret is user_lse

    # Malformed sinks on an empty batch must still be rejected.
    with pytest.raises(ValueError, match="sinks"):
        mla_core._mla_with_kv_cache_impl(
            query=torch.empty((0, 1, 70, 576), dtype=torch.bfloat16),
            kv_cache=kv_cache,
            workspace_buffer=ws,
            qk_nope_head_dim=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            block_tables=torch.empty((0, 1, 128), dtype=torch.int32),
            seq_lens=torch.empty((0,), dtype=torch.int32),
            max_seq_len=128,
            sparse_mla_top_k=128,
            sinks=torch.zeros((69,), dtype=torch.float32),
            backend="trtllm-gen",
        )


@pytest.mark.parametrize("num_heads,expected_padded", [(70, 96), (96, 96), (97, 128)])
@pytest.mark.parametrize("ragged", [False, True])
def test_trtllm_gen_sink_normalization_and_validation(
    num_heads: int, expected_padded: int, ragged: bool
) -> None:
    """F3: List, tuple, strided, and malformed sinks are normalized/validated uniformly."""
    kv_cache = torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16)
    base_sink = torch.arange(num_heads, dtype=torch.float32) + 0.25
    strided_backing = torch.full((num_heads * 2,), -5.0, dtype=torch.float32)
    strided_backing[::2] = base_sink
    strided_sink = strided_backing[::2]
    assert not strided_sink.is_contiguous()

    def make_inputs():
        if ragged:
            return (
                [
                    torch.randn((3, num_heads, 576), dtype=torch.bfloat16),
                    torch.zeros((3, 128), dtype=torch.int32),
                    torch.full((2,), 128, dtype=torch.int32),
                    torch.empty((3, num_heads, 512), dtype=torch.bfloat16),
                ],
                {
                    "cum_seq_lens_q": torch.tensor([0, 1, 3], dtype=torch.int32),
                    "max_q_len": 2,
                },
            )
        return (
            [
                torch.randn((2, 1, num_heads, 576), dtype=torch.bfloat16),
                torch.zeros((2, 1, 128), dtype=torch.int32),
                torch.full((2,), 128, dtype=torch.int32),
                torch.empty((2, 1, num_heads, 512), dtype=torch.bfloat16),
            ],
            {},
        )

    for sink_arg in (
        base_sink,
        [base_sink],
        (base_sink,),
        strided_sink,
        [strided_sink],
    ):
        captured = {}

        def fake_native_run(*args):
            captured["sinks"] = args[22]

        runner = _make_mock_trtllm_runner(
            native_run=fake_native_run, kv_cache=kv_cache, sinks=sink_arg
        )
        inputs, extra = make_inputs()
        runner.forward(inputs, **extra)
        s = captured["sinks"]
        assert isinstance(s, torch.Tensor)
        assert s.is_contiguous()
        assert s.dtype == torch.float32
        assert tuple(s.shape) == (expected_padded,)
        assert torch.equal(s[:num_heads], base_sink)
        if expected_padded > num_heads:
            assert torch.equal(
                s[num_heads:],
                torch.zeros(expected_padded - num_heads, dtype=torch.float32),
            )

    # Malformed sink representations must raise before native launch.
    for bad_sink, exc_type in (
        ([], ValueError),
        ([base_sink, base_sink], ValueError),
        (base_sink.unsqueeze(0), ValueError),
        (base_sink[:-1], ValueError),
        (base_sink.to(torch.bfloat16), ValueError),
        (torch.empty((num_heads,), dtype=torch.float32, device="meta"), ValueError),
        ("not-a-tensor", TypeError),
    ):
        runner = _make_mock_trtllm_runner(
            native_run=lambda *a: (_ for _ in ()).throw(
                AssertionError("should reject")
            ),
            kv_cache=kv_cache,
            sinks=bad_sink,
        )
        inputs, extra = make_inputs()
        with pytest.raises(exc_type):
            runner.forward(inputs, **extra)


def test_trtllm_gen_metadata_compaction_and_stride_validation() -> None:
    """F4: Strided metadata are compacted; invalid innermost strides/devices/dtypes raise."""
    kv_cache = torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16)
    captured = {}

    def fake_native_run(*args):
        captured["query"] = args[2]
        captured["block_tables"] = args[7]
        captured["seq_lens"] = args[8]
        captured["cum_seq_lens_q"] = args[23]

    # Strided sparse indices (stride 132 vs logical 128) and strided seq_lens.
    idx_storage = torch.full((2, 2, 132), 777, dtype=torch.int32)
    idx_expected = torch.arange(2 * 2 * 128, dtype=torch.int32).reshape(2, 2, 128)
    idx_storage[..., :128] = idx_expected
    idx_strided = idx_storage[..., :128]
    assert not idx_strided.is_contiguous()

    sl_storage = torch.tensor([128, -1, 96, -1], dtype=torch.int32)
    sl_strided = sl_storage[::2]
    assert not sl_strided.is_contiguous()

    # Broadcast query (stride 0 on batch dim) must be compacted for TMA.
    q_single = torch.randn((1, 2, 96, 576), dtype=torch.bfloat16)
    q_broadcast = q_single.expand(2, 2, 96, 576)
    out = torch.empty((2, 2, 96, 512), dtype=torch.bfloat16)

    runner = _make_mock_trtllm_runner(native_run=fake_native_run, kv_cache=kv_cache)
    runner.forward([q_broadcast, idx_strided, sl_strided, out])
    assert captured["block_tables"].is_contiguous()
    assert torch.equal(captured["block_tables"], idx_expected)
    assert captured["seq_lens"].is_contiguous()
    assert torch.equal(captured["seq_lens"], torch.tensor([128, 96], dtype=torch.int32))
    assert captured["query"].is_contiguous()
    assert captured["query"].data_ptr() % 16 == 0

    # Strided cum_seq_lens_q is compacted on ragged path.
    cum_storage = torch.tensor([0, -1, 2, -1, 4], dtype=torch.int32)
    cum_strided = cum_storage[::2]
    assert not cum_strided.is_contiguous()
    runner.forward(
        [
            torch.randn((4, 96, 576), dtype=torch.bfloat16),
            idx_storage.reshape(4, 132)[:, :128],
            sl_strided,
            torch.empty((4, 96, 512), dtype=torch.bfloat16),
        ],
        cum_seq_lens_q=cum_strided,
        max_q_len=2,
    )
    assert captured["cum_seq_lens_q"].is_contiguous()
    assert torch.equal(
        captured["cum_seq_lens_q"], torch.tensor([0, 2, 4], dtype=torch.int32)
    )

    # Unsupported innermost Q stride (stride(-1) != 1) must be rejected —
    # including batch-pitched 4D views and empty 4D views where .flatten(0, 1)
    # would otherwise silently allocate/reset contiguous strides.
    for q_bad_inner, shape_bt, shape_sl, shape_out in (
        (
            torch.randn((1, 1, 96, 576 * 2), dtype=torch.bfloat16)[..., ::2],
            (1, 1, 128),
            (1,),
            (1, 1, 96, 512),
        ),
        (
            torch.randn((2, 3, 96, 576 * 2), dtype=torch.bfloat16)[:, :2, :, ::2],
            (2, 2, 128),
            (2,),
            (2, 2, 96, 512),
        ),
        (
            torch.empty((0, 2, 96, 576 * 2), dtype=torch.bfloat16)[..., ::2],
            (0, 2, 128),
            (0,),
            (0, 2, 96, 512),
        ),
    ):
        assert q_bad_inner.stride(-1) == 2
        with pytest.raises(ValueError, match="unit innermost stride"):
            runner.forward(
                [
                    q_bad_inner,
                    torch.zeros(shape_bt, dtype=torch.int32),
                    torch.full(shape_sl, 128, dtype=torch.int32),
                    torch.empty(shape_out, dtype=torch.bfloat16),
                ]
            )

    # Non-float32 tensor bmm1_scale must be rejected in from_functional BEFORE
    # _lower_bmm1_scale could silently promote int32 -> float32.
    import flashinfer.mla._batch_mla._backends.trtllm_gen_backend as trtllm_mod

    with pytest.raises(ValueError, match="bmm1_scale"):
        trtllm_mod._BatchMLAPagedAttentionTrtllmGenBackend.from_functional(
            kv_cache=kv_cache,
            workspace_buffer=torch.zeros(1024, dtype=torch.uint8),
            sm_count=148,
            qk_nope_head_dim=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            max_seq_len=128,
            sparse_mla_top_k=128,
            bmm1_scale=torch.tensor(1, dtype=torch.int32),
            bmm2_scale=1.0,
            sinks=None,
            skip_softmax_threshold_scale_factor=None,
            enable_pdl=False,
            is_var_seq=False,
            uses_shared_paged_kv_idx=True,
            return_lse=False,
            lse=None,
        )

    # Broadcast 2D lse must be rejected to prevent concurrent write races.
    broadcast_lse = torch.empty((1, 96), dtype=torch.float32).expand(4, 96)
    lse_runner = _make_mock_trtllm_runner(
        native_run=fake_native_run,
        kv_cache=kv_cache,
        return_lse=True,
        lse=broadcast_lse,
    )
    with pytest.raises(ValueError, match="negative or broadcast strides"):
        lse_runner.forward(
            [
                torch.randn((2, 2, 96, 576), dtype=torch.bfloat16),
                torch.zeros((2, 2, 128), dtype=torch.int32),
                torch.full((2,), 128, dtype=torch.int32),
                torch.empty((2, 2, 96, 512), dtype=torch.bfloat16),
            ]
        )

    # Unsupported innermost KV stride (stride(-1) != 1) must be rejected.
    kv_bad_inner = torch.zeros((4, 1, 32, 576 * 2), dtype=torch.bfloat16)[..., ::2]
    assert kv_bad_inner.stride(-1) == 2
    bad_kv_runner = _make_mock_trtllm_runner(
        native_run=fake_native_run, kv_cache=kv_bad_inner
    )
    with pytest.raises(ValueError, match="unit innermost stride"):
        bad_kv_runner.forward(
            [
                torch.randn((1, 1, 96, 576), dtype=torch.bfloat16),
                torch.zeros((1, 1, 128), dtype=torch.int32),
                torch.full((1,), 128, dtype=torch.int32),
                torch.empty((1, 1, 96, 512), dtype=torch.bfloat16),
            ]
        )

    # Non-contiguous workspace_buffer and wrong-dtype/device metadata must be rejected.
    bad_ws_runner = _make_mock_trtllm_runner(
        native_run=fake_native_run, kv_cache=kv_cache
    )
    bad_ws_runner._workspace_buffer = torch.zeros(2048, dtype=torch.uint8)[::2]
    with pytest.raises(ValueError, match="workspace_buffer must be contiguous"):
        bad_ws_runner.forward(
            [
                torch.randn((1, 1, 96, 576), dtype=torch.bfloat16),
                torch.zeros((1, 1, 128), dtype=torch.int32),
                torch.full((1,), 128, dtype=torch.int32),
                torch.empty((1, 1, 96, 512), dtype=torch.bfloat16),
            ]
        )
    with pytest.raises(ValueError, match="block_tables"):
        runner.forward(
            [
                torch.randn((1, 1, 96, 576), dtype=torch.bfloat16),
                torch.zeros((1, 1, 128), dtype=torch.int64),
                torch.full((1,), 128, dtype=torch.int32),
                torch.empty((1, 1, 96, 512), dtype=torch.bfloat16),
            ]
        )
    with pytest.raises(ValueError, match="seq_lens"):
        runner.forward(
            [
                torch.randn((1, 1, 96, 576), dtype=torch.bfloat16),
                torch.zeros((1, 1, 128), dtype=torch.int32),
                torch.empty((1,), dtype=torch.int32, device="meta"),
                torch.empty((1, 1, 96, 512), dtype=torch.bfloat16),
            ]
        )


def test_mla_dynamic_sparse_multitoken_autotune_profiles_and_lse_cap() -> None:
    """F6: Multi-token dynamic sparse tuning builds [B*Q] lengths and respects LSE workspace cap."""
    import flashinfer.mla._core as mla_core
    from flashinfer.autotuner import AutoTuner

    batch_size, q_len, num_heads, topk = 2, 4, 96, 128
    kv_cache = torch.zeros((4, 1, 32, 512), dtype=torch.bfloat16)
    query = torch.randn((batch_size, q_len, num_heads, 512), dtype=torch.bfloat16)
    block_tables = torch.zeros((batch_size, q_len, topk), dtype=torch.int32)
    seq_lens = torch.full((batch_size,), 128, dtype=torch.int32)
    out = torch.empty((batch_size, q_len, num_heads, 512), dtype=torch.bfloat16)
    top_k_lens = torch.full((batch_size * q_len,), topk, dtype=torch.int32)
    workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8)

    config = mla_core._build_mla_decode_tuning_config(
        kv_cache=kv_cache,
        block_tables=block_tables,
        workspace_buffer=workspace,
        runner_names=("trtllm-gen",),
        q_len=q_len,
        num_heads=num_heads,
        kv_lora_rank=512,
        max_seq_len=128,
        device=torch.device("cpu"),
        has_sparse_mla_top_k_lens=True,
        sparse_mla_top_k=topk,
    )
    inputs = [query, block_tables, seq_lens, out, top_k_lens.view(batch_size, q_len)]
    profiles = AutoTuner.get()._generate_optimization_profiles(config, inputs)
    assert len(profiles) > 0
    saw_b8 = False
    for profile in profiles:
        opt_shapes = profile.get_opt_shapes()
        b_opt = opt_shapes[0][0]
        assert opt_shapes[0] == (b_opt, q_len, num_heads, 512)
        assert opt_shapes[1] == (b_opt, q_len, topk)
        assert opt_shapes[2] == (b_opt,)
        assert opt_shapes[3] == (b_opt, q_len, num_heads, 512)
        assert opt_shapes[4] == (b_opt, q_len)
        if b_opt == 8:
            saw_b8 = True
            synth_lens = profile.tensor_initializers[4](
                opt_shapes[4], torch.int32, torch.device("cpu")
            )
            assert tuple(synth_lens.shape) == (8, 4)
            assert torch.equal(synth_lens, torch.full((8, 4), topk, dtype=torch.int32))
            # Runner must flatten [B, Q] back to contiguous 1D [B * Q] before native dispatch.
            seen_top_k_lens = []
            runner = _make_mock_trtllm_runner(
                native_run=lambda *args: seen_top_k_lens.append(args[33]),
                kv_cache=kv_cache,
                sparse_mla_top_k=topk,
            )
            runner.forward(
                [
                    torch.randn((8, 4, num_heads, 512), dtype=torch.bfloat16),
                    torch.zeros((8, 4, topk), dtype=torch.int32),
                    torch.full((8,), 128, dtype=torch.int32),
                    torch.empty((8, 4, num_heads, 512), dtype=torch.bfloat16),
                    synth_lens,
                ]
            )
            assert len(seen_top_k_lens) == 1
            assert tuple(seen_top_k_lens[0].shape) == (32,)
            assert seen_top_k_lens[0].is_contiguous()
            assert seen_top_k_lens[0].data_ptr() == synth_lens.data_ptr()
    assert saw_b8

    nearest = AutoTuner._find_nearest_profile(
        tuple(tuple(t.shape) for t in inputs), config
    )
    assert nearest[4][1] == q_len

    # ConstraintSpec callback must be identity-stable across repeated calls.
    config2 = mla_core._build_mla_decode_tuning_config(
        kv_cache=kv_cache,
        block_tables=block_tables,
        workspace_buffer=workspace,
        runner_names=("trtllm-gen",),
        q_len=q_len,
        num_heads=num_heads,
        kv_lora_rank=512,
        max_seq_len=128,
        device=torch.device("cpu"),
        has_sparse_mla_top_k_lens=True,
        sparse_mla_top_k=topk,
    )
    assert config2 is config

    # LSE profiling cap: 128 MiB workspace with H=97 (padded to 128), Q=1 fits <= 508 batches.
    lse_buckets = mla_core._compute_mla_decode_buckets(
        workspace,
        ("trtllm-gen",),
        q_len=1,
        num_heads=97,
        kv_lora_rank=512,
        max_seq_len=128,
        device=torch.device("cpu"),
        cute_dsl_impl="auto",
        sinks=None,
        lse_requested=True,
        sparse_mla_top_k=128,
    )
    assert max(lse_buckets) <= 508

    # Runner get_valid_tactics must also reject synthetic buckets exceeding LSE workspace,
    # including when workspace_buffer has a non-16B-aligned base pointer.
    small_ws_runner = _make_mock_trtllm_runner(
        native_run=lambda *a: None,
        kv_cache=torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16),
        return_lse=True,
        workspace_size=4 * 1024 * 1024,  # 4 MiB -> fits <= 12 batches at padded H=128
    )
    q_small = torch.empty((8, 1, 97, 576), dtype=torch.bfloat16)
    q_exact = torch.empty((12, 1, 97, 576), dtype=torch.bfloat16)
    q_large = torch.empty((32, 1, 97, 576), dtype=torch.bfloat16)
    assert small_ws_runner.get_valid_tactics([q_small], None) == [-1]
    assert small_ws_runner.get_valid_tactics([q_exact], None) == [-1]
    assert small_ws_runner.get_valid_tactics([q_large], None) == []
    # Shifting an exact-fit 4 MiB workspace by +1 byte costs 15B alignment pad -> B=12 no longer fits.
    misaligned_4m = torch.zeros(4 * 1024 * 1024 + 16, dtype=torch.uint8)[
        1 : 1 + 4 * 1024 * 1024
    ]
    assert misaligned_4m.data_ptr() % 16 != 0
    small_ws_runner._workspace_buffer = misaligned_4m
    assert small_ws_runner.get_valid_tactics([q_exact], None) == []
    assert small_ws_runner.get_valid_tactics([q_small], None) == [-1]


def test_trtllm_gen_sparse_rejects_d320_and_mixed_dtypes_preserves_dense_d320() -> None:
    """F8: Sparse D320/256 and mixed sparse dtypes are rejected early; dense D320 stays valid."""
    for num_heads in (32, 64, 96, 128):
        reason = _trtllm_gen_mla_incompatibility_reason(
            num_heads_q=num_heads,
            block_size=32,
            sparse_mla_top_k=128,
            kv_lora_rank=256,
            qk_rope_head_dim=64,
            q_dtype=torch.bfloat16,
            kv_dtype=torch.bfloat16,
        )
        assert reason is not None and "(256, 64)" in reason

    # Dense D320/256 remains supported for valid dense head counts.
    for num_heads in (32, 64):
        assert (
            _trtllm_gen_mla_incompatibility_reason(
                num_heads_q=num_heads,
                block_size=32,
                sparse_mla_top_k=0,
                kv_lora_rank=256,
                qk_rope_head_dim=64,
                q_dtype=torch.bfloat16,
                kv_dtype=torch.bfloat16,
            )
            is None
        )

    # Sparse D576/512 and D512/512 with matching BF16/FP8 remain supported.
    for dims in ((512, 64), (512, 0)):
        for dtype in (torch.bfloat16, torch.float8_e4m3fn):
            assert (
                _trtllm_gen_mla_incompatibility_reason(
                    num_heads_q=96,
                    block_size=64,
                    sparse_mla_top_k=128,
                    kv_lora_rank=dims[0],
                    qk_rope_head_dim=dims[1],
                    q_dtype=dtype,
                    kv_dtype=dtype,
                )
                is None
            )

    # Mixed BF16 Q / FP8 KV sparse has no shipped cubins and is rejected early.
    mixed_reason = _trtllm_gen_mla_incompatibility_reason(
        num_heads_q=96,
        block_size=64,
        sparse_mla_top_k=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        q_dtype=torch.bfloat16,
        kv_dtype=torch.float8_e4m3fn,
    )
    assert mixed_reason is not None and "matching" in mixed_reason


@pytest.mark.parametrize("num_heads", [70, 96])
def test_mla_uniform_lse_nonflattenable_3d_and_supplied_lse_without_return_lse(
    monkeypatch, num_heads: int
) -> None:
    """F9: Non-flattenable 3D LSE views stage safely; supplied LSE is written when return_lse=False."""
    import flashinfer.mla._core as mla_core
    import flashinfer.mla._batch_mla._backends.trtllm_gen_backend as trtllm_mod

    def fake_native_run(*args):
        out_exec = args[0]
        lse_exec = args[28]
        out_exec.fill_(1.5)
        assert lse_exec is not None
        vals = (
            torch.arange(lse_exec.numel(), dtype=torch.float32).reshape_as(lse_exec)
            + 1.0
        )
        lse_exec.copy_(vals)

    class _FakeMod:
        trtllm_paged_attention_decode = staticmethod(fake_native_run)

    monkeypatch.setattr(mla_core, "device_support_pdl", lambda device: False)
    monkeypatch.setattr(mla_core, "get_device_sm_count", lambda device: 148)
    monkeypatch.setattr(trtllm_mod, "get_trtllm_gen_fmha_module", lambda: _FakeMod)

    batch_size, q_len = 2, 4
    kv_cache = torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16)
    query = torch.randn((batch_size, q_len, num_heads, 576), dtype=torch.bfloat16)
    block_tables = torch.zeros((batch_size, q_len, 128), dtype=torch.int32)
    seq_lens = torch.full((batch_size,), 128, dtype=torch.int32)
    ws = torch.zeros(1024, dtype=torch.uint8)

    # Batch-pitched 3D LSE view (2, 5, H)[:, :4, :] cannot collapse via .view().
    sentinel = -55.0
    lse_backing = torch.full(
        (batch_size, q_len + 1, num_heads), sentinel, dtype=torch.float32
    )
    lse_view = lse_backing[:, :q_len, :]
    with pytest.raises(RuntimeError):
        lse_view.view(batch_size * q_len, num_heads)

    # Case 1: return_lse=False with supplied 3D non-flattenable LSE must still write lse_view.
    out_only = mla_core._mla_with_kv_cache_impl(
        query=query,
        kv_cache=kv_cache,
        workspace_buffer=ws,
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_tables=block_tables,
        seq_lens=seq_lens,
        max_seq_len=128,
        sparse_mla_top_k=128,
        lse=lse_view,
        return_lse=False,
        backend="trtllm-gen",
    )
    assert isinstance(out_only, torch.Tensor)
    exec_heads = _trtllm_gen_sparse_mla_padded_heads(num_heads, 128)
    expected_lse = (
        torch.arange(batch_size * q_len * exec_heads, dtype=torch.float32).reshape(
            batch_size * q_len, exec_heads
        )[:, :num_heads]
        + 1.0
    ).reshape(batch_size, q_len, num_heads)
    assert torch.equal(lse_view, expected_lse)
    assert torch.equal(
        lse_backing[:, q_len:, :],
        torch.full((batch_size, 1, num_heads), sentinel, dtype=torch.float32),
    )

    # Case 2: return_lse=True preserves caller 3D LSE object identity.
    lse_backing.fill_(sentinel)
    out2, lse2 = mla_core._mla_with_kv_cache_impl(
        query=query,
        kv_cache=kv_cache,
        workspace_buffer=ws,
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_tables=block_tables,
        seq_lens=seq_lens,
        max_seq_len=128,
        sparse_mla_top_k=128,
        lse=lse_view,
        return_lse=True,
        backend="trtllm-gen",
    )
    assert lse2 is lse_view
    assert torch.equal(lse_view, expected_lse)
    assert torch.equal(
        lse_backing[:, q_len:, :],
        torch.full((batch_size, 1, num_heads), sentinel, dtype=torch.float32),
    )


def test_cute_dsl_monolithic_profile_swaps_lse_when_return_lse_false() -> None:
    """F9 regression: CuTe monolithic profiling swaps caller LSE even when return_lse=False."""
    from flashinfer.mla._batch_mla._backends.cute_dsl_monolithic_backend import (
        _BatchMLAPagedAttentionCuteDslMonolithicBackend,
    )

    ws = torch.zeros(1024, dtype=torch.uint8)
    backend = _BatchMLAPagedAttentionCuteDslMonolithicBackend(ws)
    backend._is_planned = False
    backend.kv_cache = torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16)
    backend.kv_lora_rank = 512
    backend.qk_rope_head_dim = 64
    backend.max_seq_len = 128
    backend.softmax_scale = 1.0
    backend.output_scale = 1.0
    backend.out_dtype = torch.bfloat16
    backend.is_var_seq = False
    backend.enable_pdl = False
    backend.lse = torch.empty((8, 128), dtype=torch.float32)  # caller B=2, Q=4
    backend.return_lse = False
    backend.return_lse_base = "basee"
    backend.enable_dcp = False
    backend.cp_world = 1
    backend.cp_rank = 0
    backend._profile_lse = None

    seen_lse_shapes = []
    backend._functional_run = lambda **kw: seen_lse_shapes.append(
        (tuple(kw["query"].shape), tuple(kw["lse"].shape), kw["lse"] is backend.lse)
    )

    # Synthetic profiling bucket B=1, Q=4 must use a matching (4, 128) staging buffer.
    backend.forward(
        [
            torch.randn((1, 4, 128, 576), dtype=torch.bfloat16),
            torch.zeros((1, 4), dtype=torch.int32),
            torch.full((1,), 128, dtype=torch.int32),
            torch.empty((1, 4, 128, 512), dtype=torch.bfloat16),
        ]
    )
    # Matching caller batch B=2, Q=4 retains caller's lse buffer directly.
    backend.forward(
        [
            torch.randn((2, 4, 128, 576), dtype=torch.bfloat16),
            torch.zeros((2, 4), dtype=torch.int32),
            torch.full((2,), 128, dtype=torch.int32),
            torch.empty((2, 4, 128, 512), dtype=torch.bfloat16),
        ]
    )
    assert seen_lse_shapes == [
        ((1, 4, 128, 576), (4, 128), False),
        ((2, 4, 128, 576), (8, 128), True),
    ]


def test_sm120_dsv4_functional_api_accepts_runtime_heads_for_fp8_only(
    monkeypatch,
) -> None:
    import flashinfer.mla._core as mla_core

    forwarded = []

    def fake_sm120(**kwargs):
        forwarded.append((kwargs["query"].shape, kwargs["kv_cache_format"]))
        q = kwargs["query"]
        return torch.zeros(
            (q.shape[0], q.shape[1], q.shape[2], 512), dtype=torch.bfloat16
        )

    monkeypatch.setattr(mla_core, "_trtllm_batch_decode_sparse_mla_sm120", fake_sm120)

    ws = torch.empty(1024, dtype=torch.uint8)
    swa_idx = torch.zeros((4, 128), dtype=torch.int32)
    swa_lens = torch.full((4,), 128, dtype=torch.int32)

    for kv_fmt, row_bytes in (
        ("fp8", 584),
        ("fp8_dsv41", 528),
        ("fp8_dsv41_inline", 528),
    ):
        kv = torch.zeros((2, 64, 1, row_bytes), dtype=torch.uint8)
        for heads in (1, 3, 24, 48, 96, 127):
            q = torch.randn((4, heads, 512), dtype=torch.bfloat16)
            out = mla_core._trtllm_batch_decode_sparse_mla_dsv4_sm120(
                query=q,
                swa_kv_cache=kv,
                workspace_buffer=ws,
                sparse_indices=swa_idx,
                compressed_kv_cache=None,
                swa_topk_lens=swa_lens,
                extra_sparse_indices=None,
                extra_sparse_topk_lens=None,
                out=None,
                bmm1_scale=512**-0.5,
                bmm2_scale=1.0,
                lse_scale=1.0,
                sinks=None,
                kv_layout="NHD",
                kv_cache_format=kv_fmt,
                backend="sparse",
            )
            assert out.shape == (4, heads, 512)
    assert len(forwarded) == 18

    # Heads outside 1..128 are rejected for FP8.
    fp8_kv = torch.zeros((2, 64, 1, 584), dtype=torch.uint8)
    for bad_heads in (0, 129):
        with pytest.raises(ValueError, match=r"1 <= num_heads <= 128"):
            mla_core._trtllm_batch_decode_sparse_mla_dsv4_sm120(
                query=torch.randn((4, bad_heads, 512), dtype=torch.bfloat16),
                swa_kv_cache=fp8_kv,
                workspace_buffer=ws,
                sparse_indices=swa_idx,
                compressed_kv_cache=None,
                swa_topk_lens=swa_lens,
                extra_sparse_indices=None,
                extra_sparse_topk_lens=None,
                out=None,
                bmm1_scale=512**-0.5,
                bmm2_scale=1.0,
                lse_scale=1.0,
                sinks=None,
                kv_layout="NHD",
                kv_cache_format="fp8",
                backend="sparse",
            )

    # NVFP4 still rejects non-{16,32,64,128} and preserves its H=8 diagnostic.
    nvfp4_kv = torch.zeros((2, 64, 1, 384), dtype=torch.uint8)
    with pytest.raises(ValueError, match="NVFP4 sparse MLA does not yet support 8"):
        mla_core._trtllm_batch_decode_sparse_mla_dsv4_sm120(
            query=torch.randn((4, 8, 512), dtype=torch.bfloat16),
            swa_kv_cache=nvfp4_kv,
            workspace_buffer=ws,
            sparse_indices=swa_idx,
            compressed_kv_cache=None,
            swa_topk_lens=swa_lens,
            extra_sparse_indices=None,
            extra_sparse_topk_lens=None,
            out=None,
            bmm1_scale=512**-0.5,
            bmm2_scale=1.0,
            lse_scale=1.0,
            sinks=None,
            kv_layout="NHD",
            kv_cache_format="nvfp4",
            backend="sparse",
        )
    with pytest.raises(ValueError, match="NVFP4 sparse MLA"):
        mla_core._trtllm_batch_decode_sparse_mla_dsv4_sm120(
            query=torch.randn((4, 96, 512), dtype=torch.bfloat16),
            swa_kv_cache=nvfp4_kv,
            workspace_buffer=ws,
            sparse_indices=swa_idx,
            compressed_kv_cache=None,
            swa_topk_lens=swa_lens,
            extra_sparse_indices=None,
            extra_sparse_topk_lens=None,
            out=None,
            bmm1_scale=512**-0.5,
            bmm2_scale=1.0,
            lse_scale=1.0,
            sinks=None,
            kv_layout="NHD",
            kv_cache_format="nvfp4",
            backend="sparse",
        )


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
