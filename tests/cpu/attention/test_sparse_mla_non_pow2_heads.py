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
    _resolve_trtllm_gen_sparse_mla_padded_heads,
    _trtllm_gen_mla_incompatibility_reason,
    _trtllm_gen_sparse_mla_min_padded_heads,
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
    "num_heads,sparse_mla_top_k,num_tokens,sm_count,expected",
    [
        # Dense MLA never pads internally.
        (96, 0, 1, 148, 96),
        (96, 0, 64, 148, 96),
        (70, 0, 1, 148, 70),
        # Sparse <= 64 and 128 stay native at any batch size.
        (1, 128, 1, 148, 1),
        (24, 128, 64, 148, 24),
        (48, 128, 64, 148, 48),
        (64, 128, 64, 148, 64),
        (128, 128, 64, 148, 128),
        # Small-batch regime (num_tokens * 16 <= sm_count): H=96 runs zero-copy 3xQ32;
        # 65..95 (including Q8/Q16 multiples 72/80/88) pad to 96; 97..127 pad to 128.
        (65, 128, 1, 148, 96),
        (70, 128, 1, 148, 96),
        (72, 128, 1, 148, 96),
        (80, 128, 4, 148, 96),
        (88, 128, 8, 148, 96),
        (95, 128, 9, 148, 96),
        (96, 2048, 1, 148, 96),
        (96, 2048, 9, 148, 96),
        (97, 128, 1, 148, 128),
        (100, 2048, 1, 148, 128),
        (104, 128, 1, 148, 128),
        (112, 128, 1, 148, 128),
        (120, 128, 1, 148, 128),
        (127, 128, 1, 148, 128),
        # 2CTA regime (num_tokens * 16 > sm_count): all 65..127 pad to 128 for 2CTA Q64.
        (65, 2048, 10, 148, 128),
        (72, 2048, 16, 148, 128),
        (80, 2048, 16, 148, 128),
        (95, 2048, 10, 148, 128),
        (96, 2048, 10, 148, 128),
        (96, 2048, 64, 148, 128),
        (120, 2048, 16, 148, 128),
    ],
)
def test_trtllm_gen_sparse_mla_padded_heads(
    num_heads: int,
    sparse_mla_top_k: int,
    num_tokens: int,
    sm_count: int,
    expected: int,
) -> None:
    assert (
        _trtllm_gen_sparse_mla_padded_heads(
            num_heads,
            sparse_mla_top_k,
            num_tokens=num_tokens,
            sm_count=sm_count,
        )
        == expected
    )


def _make_mock_trtllm_runner(
    *,
    native_run,
    kv_cache: torch.Tensor,
    max_seq_len: int = 128,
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
        max_seq_len=max_seq_len,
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


def test_trtllm_gen_runner_zero_copy_native_for_h96_small_batch_and_pads_for_2cta() -> (
    None
):
    captured = {}

    def fake_native_run(*args):
        captured["out"] = args[0]
        captured["query"] = args[2]
        captured["counter"] = args[6]
        captured["sinks"] = args[22]
        captured["lse"] = args[28]

    num_heads = 96
    kv_cache = torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16)
    sinks = torch.randn(num_heads, dtype=torch.float32)
    lse = torch.empty((2, num_heads), dtype=torch.float32)
    runner = _make_mock_trtllm_runner(
        native_run=fake_native_run,
        kv_cache=kv_cache,
        sm_count=148,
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

    # Once num_tokens * 16 > sm_count (B=16 on 148 SMs), H=96 pads to 128 for 2CTA Q64
    # when the workspace fits the wider execution width.
    captured.clear()
    lse_large = torch.empty((16, num_heads), dtype=torch.float32)
    runner_large = _make_mock_trtllm_runner(
        native_run=fake_native_run,
        kv_cache=kv_cache,
        sm_count=148,
        sinks=sinks,
        return_lse=True,
        lse=lse_large,
        workspace_size=32 * 1024 * 1024,
    )
    q_large = torch.randn((16, 1, num_heads, 576), dtype=torch.bfloat16)
    bt_large = torch.zeros((16, 1, 128), dtype=torch.int32)
    sl_large = torch.full((16,), 128, dtype=torch.int32)
    out_large = torch.empty((16, 1, num_heads, 512), dtype=torch.bfloat16)
    ret_large = runner_large.forward([q_large, bt_large, sl_large, out_large])
    assert ret_large is out_large
    assert tuple(captured["query"].shape) == (16, 128, 576)
    assert tuple(captured["out"].shape) == (16, 1, 128, 512)
    assert tuple(captured["lse"].shape) == (16, 128)
    assert tuple(captured["sinks"].shape) == (128,)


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
    from flashinfer.autotuner.autotuner import _profile_measurement_scope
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

    bucket_b1 = [
        torch.randn((1, 4, 128, 576), dtype=torch.bfloat16),
        torch.zeros((1, 4), dtype=torch.int32),
        torch.full((1,), 128, dtype=torch.int32),
        torch.empty((1, 4, 128, 512), dtype=torch.bfloat16),
    ]
    # Synthetic profiling bucket B=1, Q=4 under active profiling of this runner
    # (and under do_preparation=True) uses a matching (4, 128) staging buffer.
    with _profile_measurement_scope(backend):
        backend.forward(bucket_b1)
    backend.forward(bucket_b1, do_preparation=True)
    # Direct call outside profiling with mismatched B=1, Q=4 never silently swaps.
    backend.forward(bucket_b1)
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
        ((1, 4, 128, 576), (4, 128), False),
        ((1, 4, 128, 576), (8, 128), True),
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


# ── Round 2 Hardening Regressions (P1-A/B/C, P2-2/3/4) ──────────────────────


@pytest.mark.parametrize("offset_elems", [1, 2, 3])
def test_trtllm_gen_sparse_misaligned_contiguous_indices_staged_uniform_and_ragged(
    monkeypatch, offset_elems: int
) -> None:
    """P1-A: Contiguous offset-backed sparse indices violate 16B cp.async alignment and must be staged."""
    import flashinfer.mla._core as mla_core
    import flashinfer.mla._batch_mla._backends.trtllm_gen_backend as trtllm_mod

    captured_tables: list[torch.Tensor] = []

    def fake_native_run(*args):
        captured_tables.append(args[7])

    class _FakeMod:
        trtllm_paged_attention_decode = staticmethod(fake_native_run)

    monkeypatch.setattr(mla_core, "device_support_pdl", lambda device: False)
    monkeypatch.setattr(mla_core, "get_device_sm_count", lambda device: 148)
    monkeypatch.setattr(trtllm_mod, "get_trtllm_gen_fmha_module", lambda: _FakeMod)

    kv_cache = torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16)
    ws = torch.zeros(16 * 1024 * 1024, dtype=torch.uint8)
    seq_lens = torch.full((2,), 128, dtype=torch.int32)

    backing = torch.arange(512 + offset_elems, dtype=torch.int32)
    misaligned_uniform = backing[offset_elems:].view(2, 2, 128)
    assert misaligned_uniform.is_contiguous()
    assert misaligned_uniform.data_ptr() % 16 == (offset_elems * 4) % 16

    mla_core._mla_with_kv_cache_impl(
        query=torch.randn((2, 2, 96, 576), dtype=torch.bfloat16),
        kv_cache=kv_cache,
        workspace_buffer=ws,
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_tables=misaligned_uniform,
        seq_lens=seq_lens,
        max_seq_len=128,
        sparse_mla_top_k=128,
        backend="trtllm-gen",
    )
    assert len(captured_tables) == 1
    assert captured_tables[0].is_contiguous()
    assert captured_tables[0].data_ptr() % 16 == 0
    assert captured_tables[0].data_ptr() != misaligned_uniform.data_ptr()
    assert torch.equal(captured_tables[0], misaligned_uniform)

    # Ragged path with contiguous misaligned sparse indices.
    misaligned_ragged = backing[offset_elems:].view(4, 128)
    assert misaligned_ragged.is_contiguous()
    assert misaligned_ragged.data_ptr() % 16 == (offset_elems * 4) % 16
    cum_q = torch.tensor([0, 2, 4], dtype=torch.int32)
    mla_core._mla_with_kv_cache_impl(
        query=torch.randn((4, 96, 576), dtype=torch.bfloat16),
        kv_cache=kv_cache,
        workspace_buffer=ws,
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_tables=misaligned_ragged,
        seq_lens=seq_lens,
        max_seq_len=128,
        sparse_mla_top_k=128,
        cum_seq_lens_q=cum_q,
        max_q_len=2,
        backend="trtllm-gen",
    )
    assert len(captured_tables) == 2
    assert captured_tables[1].is_contiguous()
    assert captured_tables[1].data_ptr() % 16 == 0
    assert captured_tables[1].data_ptr() != misaligned_ragged.data_ptr()
    assert torch.equal(captured_tables[1], misaligned_ragged)

    # Aligned contiguous indices remain zero-copy.
    aligned_uniform = backing[:512].view(2, 2, 128)
    assert aligned_uniform.is_contiguous() and aligned_uniform.data_ptr() % 16 == 0
    mla_core._mla_with_kv_cache_impl(
        query=torch.randn((2, 2, 96, 576), dtype=torch.bfloat16),
        kv_cache=kv_cache,
        workspace_buffer=ws,
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_tables=aligned_uniform,
        seq_lens=seq_lens,
        max_seq_len=128,
        sparse_mla_top_k=128,
        backend="trtllm-gen",
    )
    assert captured_tables[2].data_ptr() == aligned_uniform.data_ptr()


def test_trtllm_gen_lse_autotune_workspace_accounts_for_split_kv_scratch() -> None:
    """P1-B: Bucket capping and get_valid_tactics must account for split-KV GMEM scratch."""
    import flashinfer.mla._core as mla_core

    ws_4m = torch.zeros(4 * 1024 * 1024, dtype=torch.uint8)
    # Reproducer: SM=148, H=97->128, Q=1, K=2048, workspace=4 MiB, LSE=True.
    # B=12 exhausts 4 MiB on LSE stats alone leaving 0 scratch bytes; only B=1, 2 fit.
    buckets_4m = mla_core._compute_mla_decode_buckets(
        ws_4m,
        ("trtllm-gen",),
        q_len=1,
        num_heads=97,
        kv_lora_rank=512,
        max_seq_len=2048,
        device=torch.device("cpu"),
        cute_dsl_impl="auto",
        sinks=None,
        lse_requested=True,
        sparse_mla_top_k=2048,
        sm_count=148,
        qk_rope_head_dim=64,
        page_size=32,
    )
    assert buckets_4m == (1, 2)

    runner_4m_lse = _make_mock_trtllm_runner(
        native_run=lambda *a: None,
        kv_cache=torch.zeros((64, 1, 32, 576), dtype=torch.bfloat16),
        max_seq_len=2048,
        sparse_mla_top_k=2048,
        return_lse=True,
        workspace_size=4 * 1024 * 1024,
        sm_count=148,
    )
    for b in (1, 2):
        assert runner_4m_lse.get_valid_tactics(
            [torch.empty((b, 1, 97, 576), dtype=torch.bfloat16)], None
        ) == [-1]
    for b in (4, 8, 12):
        assert (
            runner_4m_lse.get_valid_tactics(
                [torch.empty((b, 1, 97, 576), dtype=torch.bfloat16)], None
            )
            == []
        )

    # Non-monotonic workspace (15 MiB): B=56 disables split-KV (0 scratch, 15 MiB LSE),
    # while B=32 still splits KV (9 MiB LSE + >8 MiB scratch > 15 MiB) and must be skipped.
    ws_15m = torch.zeros(15 * 1024 * 1024, dtype=torch.uint8)
    buckets_15m = mla_core._compute_mla_decode_buckets(
        ws_15m,
        ("trtllm-gen",),
        q_len=1,
        num_heads=97,
        kv_lora_rank=512,
        max_seq_len=2048,
        device=torch.device("cpu"),
        cute_dsl_impl="auto",
        sinks=None,
        lse_requested=True,
        sparse_mla_top_k=2048,
        sm_count=148,
        qk_rope_head_dim=64,
        page_size=32,
    )
    assert max(buckets_15m) == 56
    runner_15m_lse = _make_mock_trtllm_runner(
        native_run=lambda *a: None,
        kv_cache=torch.zeros((64, 1, 32, 576), dtype=torch.bfloat16),
        max_seq_len=2048,
        sparse_mla_top_k=2048,
        return_lse=True,
        workspace_size=15 * 1024 * 1024,
        sm_count=148,
    )
    for b in (1, 2, 4, 8, 16, 56):
        assert runner_15m_lse.get_valid_tactics(
            [torch.empty((b, 1, 97, 576), dtype=torch.bfloat16)], None
        ) == [-1]
    assert (
        runner_15m_lse.get_valid_tactics(
            [torch.empty((32, 1, 97, 576), dtype=torch.bfloat16)], None
        )
        == []
    )

    # Under-provisioned 2 MiB workspace: even B=1 needs >2 MiB (LSE + split-KV scratch).
    ws_2m = torch.zeros(2 * 1024 * 1024, dtype=torch.uint8)
    buckets_2m = mla_core._compute_mla_decode_buckets(
        ws_2m,
        ("trtllm-gen",),
        q_len=1,
        num_heads=97,
        kv_lora_rank=512,
        max_seq_len=2048,
        device=torch.device("cpu"),
        cute_dsl_impl="auto",
        sinks=None,
        lse_requested=True,
        sparse_mla_top_k=2048,
        sm_count=148,
        qk_rope_head_dim=64,
        page_size=32,
    )
    assert buckets_2m == (1,)
    runner_2m_lse = _make_mock_trtllm_runner(
        native_run=lambda *a: None,
        kv_cache=torch.zeros((64, 1, 32, 576), dtype=torch.bfloat16),
        max_seq_len=2048,
        sparse_mla_top_k=2048,
        return_lse=True,
        workspace_size=2 * 1024 * 1024,
        sm_count=148,
    )
    assert (
        runner_2m_lse.get_valid_tactics(
            [torch.empty((1, 1, 97, 576), dtype=torch.bfloat16)], None
        )
        == []
    )

    # LSE=False with constrained 4 MiB workspace still rejects split-KV-overflowing batches
    # while accepting B=1, 2 (small split) and B=75 (no split-KV).
    runner_4m_nolse = _make_mock_trtllm_runner(
        native_run=lambda *a: None,
        kv_cache=torch.zeros((64, 1, 32, 576), dtype=torch.bfloat16),
        max_seq_len=2048,
        sparse_mla_top_k=2048,
        return_lse=False,
        workspace_size=4 * 1024 * 1024,
        sm_count=148,
    )
    for b in (1, 2, 75):
        assert runner_4m_nolse.get_valid_tactics(
            [torch.empty((b, 1, 97, 576), dtype=torch.bfloat16)], None
        ) == [-1]
    for b in (4, 8, 12):
        assert (
            runner_4m_nolse.get_valid_tactics(
                [torch.empty((b, 1, 97, 576), dtype=torch.bfloat16)], None
            )
            == []
        )

    # Native H=96 (3 x Q32) uses less LSE + scratch than padded H=97->128 at 4 MiB.
    buckets_h96 = mla_core._compute_mla_decode_buckets(
        ws_4m,
        ("trtllm-gen",),
        q_len=1,
        num_heads=96,
        kv_lora_rank=512,
        max_seq_len=2048,
        device=torch.device("cpu"),
        cute_dsl_impl="auto",
        sinks=None,
        lse_requested=True,
        sparse_mla_top_k=2048,
        sm_count=148,
        qk_rope_head_dim=64,
        page_size=32,
    )
    assert max(buckets_h96) >= max(buckets_4m)
    for b in buckets_h96:
        assert runner_4m_lse.get_valid_tactics(
            [torch.empty((b, 1, 96, 576), dtype=torch.bfloat16)], None
        ) == [-1]


def test_mla_kv_head_and_device_validation(monkeypatch) -> None:
    """P1-C: Reject non-unit MLA KV heads (including 0) and mismatched query/KV devices."""
    import flashinfer.mla._core as mla_core
    import flashinfer.mla._utils as mla_utils
    import flashinfer.mla._batch_mla._backends.trtllm_gen_backend as trtllm_mod

    launch_calls = 0

    def fake_native_run(*args):
        nonlocal launch_calls
        launch_calls += 1

    class _FakeMod:
        trtllm_paged_attention_decode = staticmethod(fake_native_run)

    monkeypatch.setattr(mla_core, "device_support_pdl", lambda device: False)
    monkeypatch.setattr(mla_core, "get_device_sm_count", lambda device: 148)
    monkeypatch.setattr(trtllm_mod, "get_trtllm_gen_fmha_module", lambda: _FakeMod)

    q = torch.randn((2, 1, 96, 576), dtype=torch.bfloat16)
    bt = torch.zeros((2, 1, 128), dtype=torch.int32)
    sl = torch.full((2,), 128, dtype=torch.int32)
    ws = torch.zeros(1024, dtype=torch.uint8)

    for bad_kv_heads in (0, 2):
        bad_kv = torch.zeros((4, bad_kv_heads, 32, 576), dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="1 KV head"):
            mla_utils._check_mla_query_kv_shape(q, bad_kv, 512, 64)
        with pytest.raises(ValueError, match="1 KV head"):
            mla_core._mla_with_kv_cache_impl(
                query=q,
                kv_cache=bad_kv,
                workspace_buffer=ws,
                qk_nope_head_dim=128,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                block_tables=bt,
                seq_lens=sl,
                max_seq_len=128,
                sparse_mla_top_k=128,
                backend="trtllm-gen",
            )
        runner = _make_mock_trtllm_runner(native_run=fake_native_run, kv_cache=bad_kv)
        with pytest.raises(ValueError, match="kv_cache must have shape"):
            runner.forward(
                [q, bt, sl, torch.empty((2, 1, 96, 512), dtype=torch.bfloat16)]
            )

    # Mismatched query/KV devices (cpu vs meta).
    meta_kv = torch.empty((4, 1, 32, 576), dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="same device"):
        mla_utils._check_mla_query_kv_shape(q, meta_kv, 512, 64)
    with pytest.raises(ValueError, match="same device"):
        mla_core._mla_with_kv_cache_impl(
            query=q,
            kv_cache=meta_kv,
            workspace_buffer=ws,
            qk_nope_head_dim=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            block_tables=bt,
            seq_lens=sl,
            max_seq_len=128,
            sparse_mla_top_k=128,
            backend="trtllm-gen",
        )
    runner_meta = _make_mock_trtllm_runner(native_run=fake_native_run, kv_cache=meta_kv)
    with pytest.raises(ValueError, match="same device"):
        runner_meta.forward(
            [q, bt, sl, torch.empty((2, 1, 96, 512), dtype=torch.bfloat16)]
        )

    # Zero query heads rejected cleanly before native launch.
    good_kv = torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16)
    runner_good = _make_mock_trtllm_runner(native_run=fake_native_run, kv_cache=good_kv)
    with pytest.raises(ValueError, match="num_qo_heads must be positive"):
        runner_good.forward(
            [
                torch.empty((2, 1, 0, 576), dtype=torch.bfloat16),
                bt,
                sl,
                torch.empty((2, 1, 0, 512), dtype=torch.bfloat16),
            ]
        )
    assert launch_calls == 0


def test_mla_overlapping_lse_and_out_views_rejected_before_launch(monkeypatch) -> None:
    """P2-2: Reject overlapping/broadcast LSE and output views before staging or launch."""
    import flashinfer.mla._core as mla_core
    import flashinfer.mla._batch_mla._backends.trtllm_gen_backend as trtllm_mod

    launch_calls = 0

    def fake_native_run(*args):
        nonlocal launch_calls
        launch_calls += 1
        out_exec = args[0]
        lse_exec = args[28]
        out_exec.fill_(1.0)
        if lse_exec is not None:
            lse_exec.copy_(
                torch.arange(lse_exec.numel(), dtype=torch.float32).reshape_as(lse_exec)
            )

    class _FakeMod:
        trtllm_paged_attention_decode = staticmethod(fake_native_run)

    monkeypatch.setattr(mla_core, "device_support_pdl", lambda device: False)
    monkeypatch.setattr(mla_core, "get_device_sm_count", lambda device: 148)
    monkeypatch.setattr(trtllm_mod, "get_trtllm_gen_fmha_module", lambda: _FakeMod)

    kv_cache = torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16)
    query = torch.randn((2, 2, 96, 576), dtype=torch.bfloat16)
    block_tables = torch.zeros((2, 2, 128), dtype=torch.int32)
    seq_lens = torch.full((2,), 128, dtype=torch.int32)
    ws = torch.zeros(16 * 1024 * 1024, dtype=torch.uint8)

    bad_lse_views = [
        # 2D unfold (4, 96) with strides (1, 1)
        torch.empty(99, dtype=torch.float32).unfold(0, 96, 1),
        # 3D broadcast (2, 2, 96) with strides (0, 0, 1)
        torch.empty((1, 1, 96), dtype=torch.float32).expand(2, 2, 96),
        # 3D unfold (2, 2, 96) with strides (2, 1, 1)
        torch.empty(99, dtype=torch.float32).unfold(0, 96, 1).view(2, 2, 96),
        # 2D 1-element row overlap (4, 96) with strides (95, 1)
        torch.empty(400, dtype=torch.float32).as_strided((4, 96), (95, 1)),
    ]
    for bad_lse in bad_lse_views:
        with pytest.raises(ValueError, match="overlapping|broadcast"):
            mla_core._mla_with_kv_cache_impl(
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
                lse=bad_lse,
                return_lse=True,
                backend="trtllm-gen",
            )
    assert launch_calls == 0

    # Direct runner path also rejects 2D unfold LSE before native launch.
    direct_unfold = torch.empty(99, dtype=torch.float32).unfold(0, 96, 1)
    runner = _make_mock_trtllm_runner(
        native_run=fake_native_run,
        kv_cache=kv_cache,
        return_lse=True,
        lse=direct_unfold,
    )
    with pytest.raises(ValueError, match="overlapping"):
        runner.forward(
            [
                query,
                block_tables,
                seq_lens,
                torch.empty((2, 2, 96, 512), dtype=torch.bfloat16),
            ]
        )
    assert launch_calls == 0

    # Overlapping / broadcast output views rejected before launch.
    broadcast_out = torch.empty((1, 1, 96, 512), dtype=torch.bfloat16).expand(
        2, 2, 96, 512
    )
    with pytest.raises(ValueError, match="overlapping|broadcast"):
        mla_core._mla_with_kv_cache_impl(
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
            out=broadcast_out,
            backend="trtllm-gen",
        )
    assert launch_calls == 0

    # Non-overlapping strided LSE views (transposed, step-2, padded) still succeed.
    for valid_lse in (
        torch.empty((96, 4), dtype=torch.float32).t(),
        torch.empty((4, 192), dtype=torch.float32)[:, ::2],
        torch.empty((4, 128), dtype=torch.float32)[:, :96],
    ):
        _, ret_lse = mla_core._mla_with_kv_cache_impl(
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
            lse=valid_lse,
            return_lse=True,
            backend="trtllm-gen",
        )
        assert ret_lse is valid_lse
    assert launch_calls == 3


def test_cute_dsl_ragged_supplied_lse_validated_unconditionally_and_no_silent_swap(
    monkeypatch,
) -> None:
    """P2-3: Validate ragged supplied LSE even when return_lse=False; restrict _profile_lse swap."""
    import flashinfer.mla._core as mla_core
    from flashinfer.mla._batch_mla._backends.cute_dsl_monolithic_backend import (
        _BatchMLAPagedAttentionCuteDslMonolithicBackend,
    )

    # 1. Dispatcher ragged path must reject wrong-sized and overlapping lse even when return_lse=False.
    monkeypatch.setattr(mla_core, "device_support_pdl", lambda device: False)
    monkeypatch.setattr(mla_core, "get_device_sm_count", lambda device: 148)
    monkeypatch.setattr(
        mla_core, "_cute_dsl_incompatibility_reason", lambda *a, **kw: None
    )
    runner_constructed = False

    def fail_from_functional(*args, **kwargs):
        nonlocal runner_constructed
        runner_constructed = True
        raise AssertionError("CuTe runner should not be constructed for invalid LSE")

    monkeypatch.setattr(
        _BatchMLAPagedAttentionCuteDslMonolithicBackend,
        "from_functional",
        classmethod(fail_from_functional),
    )

    q_rag = torch.randn((4, 128, 576), dtype=torch.bfloat16)
    kv = torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16)
    ws = torch.zeros(16 * 1024 * 1024, dtype=torch.uint8)
    bt = torch.zeros((2, 4), dtype=torch.int32)
    sl = torch.full((2,), 64, dtype=torch.int32)
    cum_q = torch.tensor([0, 2, 4], dtype=torch.int32)

    with pytest.raises(ValueError):
        mla_core._mla_with_kv_cache_impl(
            query=q_rag,
            kv_cache=kv,
            workspace_buffer=ws,
            qk_nope_head_dim=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            block_tables=bt,
            seq_lens=sl,
            max_seq_len=128,
            cum_seq_lens_q=cum_q,
            max_q_len=2,
            lse=torch.empty((99, 128), dtype=torch.float32),
            return_lse=False,
            backend="cute-dsl",
        )
    with pytest.raises(ValueError, match="overlapping|broadcast"):
        mla_core._mla_with_kv_cache_impl(
            query=q_rag,
            kv_cache=kv,
            workspace_buffer=ws,
            qk_nope_head_dim=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            block_tables=bt,
            seq_lens=sl,
            max_seq_len=128,
            cum_seq_lens_q=cum_q,
            max_q_len=2,
            lse=torch.empty(131, dtype=torch.float32).unfold(0, 128, 1),
            return_lse=False,
            backend="cute-dsl",
        )
    assert not runner_constructed

    # 2. Direct CuTe backend must NEVER substitute _profile_lse on ragged calls or wrong-head LSE.
    backend = _BatchMLAPagedAttentionCuteDslMonolithicBackend(ws)
    backend._is_planned = False
    backend.kv_cache = kv
    backend.kv_lora_rank = 512
    backend.qk_rope_head_dim = 64
    backend.max_seq_len = 128
    backend.softmax_scale = 1.0
    backend.output_scale = 1.0
    backend.out_dtype = torch.bfloat16
    backend.is_var_seq = False
    backend.enable_pdl = False
    backend.return_lse = False
    backend.return_lse_base = "basee"
    backend.enable_dcp = False
    backend.cp_world = 1
    backend.cp_rank = 0
    backend._profile_lse = None

    seen_lse: list[torch.Tensor] = []
    backend._functional_run = lambda **kw: seen_lse.append(kw["lse"])

    wrong_ragged_lse = torch.empty((99, 128), dtype=torch.float32)
    backend.lse = wrong_ragged_lse
    backend.forward(
        [q_rag, bt, sl, torch.empty((4, 128, 512), dtype=torch.bfloat16)],
        cum_seq_lens_q=cum_q,
        max_q_len=2,
    )
    assert seen_lse[-1] is wrong_ragged_lse

    wrong_head_lse = torch.empty((8, 64), dtype=torch.float32)
    backend.lse = wrong_head_lse
    backend.forward(
        [
            torch.randn((2, 4, 128, 576), dtype=torch.bfloat16),
            bt,
            sl,
            torch.empty((2, 4, 128, 512), dtype=torch.bfloat16),
        ]
    )
    assert seen_lse[-1] is wrong_head_lse

    # Valid caller LSE is still shielded by _profile_lse during do_preparation=True
    # even when the profiling batch equals the caller batch.
    valid_uniform_lse = torch.empty((8, 128), dtype=torch.float32)
    backend.lse = valid_uniform_lse
    backend.forward(
        [
            torch.randn((2, 4, 128, 576), dtype=torch.bfloat16),
            bt,
            sl,
            torch.empty((2, 4, 128, 512), dtype=torch.bfloat16),
        ],
        do_preparation=True,
    )
    assert seen_lse[-1] is not valid_uniform_lse
    assert tuple(seen_lse[-1].shape) == (8, 128)


@pytest.mark.parametrize("q_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_trtllm_gen_singleton_query_invalid_token_stride_compacted(
    q_dtype: torch.dtype,
) -> None:
    """P2-4: Singleton token views with non-16B-aligned token stride must get contiguous strides."""
    kv_cache = torch.zeros((4, 1, 32, 576), dtype=q_dtype)
    captured_queries: list[torch.Tensor] = []

    def fake_native_run(*args):
        captured_queries.append(args[2])

    runner = _make_mock_trtllm_runner(native_run=fake_native_run, kv_cache=kv_cache)

    raw = (
        torch.arange(55297, dtype=torch.int32)
        .remainder(17)
        .to(torch.float32)
        .to(q_dtype)
    )
    # Ragged 3D singleton [1, 96, 576] with invalid stride (55297, 576, 1) that is_contiguous().
    q_ragged = raw.as_strided((1, 96, 576), (55297, 576, 1))
    assert q_ragged.is_contiguous()
    assert (q_ragged.stride(0) * q_ragged.element_size()) % 16 != 0
    runner.forward(
        [
            q_ragged,
            torch.zeros((1, 128), dtype=torch.int32),
            torch.tensor([128], dtype=torch.int32),
            torch.empty((1, 96, 512), dtype=torch.bfloat16),
        ],
        cum_seq_lens_q=torch.tensor([0, 1], dtype=torch.int32),
        max_q_len=1,
    )
    q_exec_rag = captured_queries[-1]
    assert q_exec_rag.stride() == (96 * 576, 576, 1)
    assert (q_exec_rag.stride(0) * q_exec_rag.element_size()) % 16 == 0
    assert q_exec_rag.data_ptr() % 16 == 0
    assert torch.equal(q_exec_rag.view(torch.uint8), q_ragged.view(torch.uint8))

    # Uniform 4D singleton [1, 1, 96, 576] with invalid token stride (55297, 55297, 576, 1).
    q_uniform = raw.as_strided((1, 1, 96, 576), (55297, 55297, 576, 1))
    assert q_uniform.is_contiguous()
    runner.forward(
        [
            q_uniform,
            torch.zeros((1, 1, 128), dtype=torch.int32),
            torch.tensor([128], dtype=torch.int32),
            torch.empty((1, 1, 96, 512), dtype=torch.bfloat16),
        ]
    )
    q_exec_uni = captured_queries[-1]
    assert q_exec_uni.stride() == (96 * 576, 576, 1)
    assert (q_exec_uni.stride(0) * q_exec_uni.element_size()) % 16 == 0
    assert q_exec_uni.data_ptr() % 16 == 0
    assert torch.equal(q_exec_uni.view(torch.uint8), q_ragged.view(torch.uint8))


def test_trtllm_gen_split_kv_scratch_respects_grouped_mla_dtype_gate() -> None:
    """Dense grouped-MLA scratch heuristic must match fmhaKernels.cuh dtype eligibility."""
    import flashinfer.mla._core as mla_core
    import flashinfer.mla._batch_mla._backends.trtllm_gen_backend as trtllm_mod

    # At B=16, Q=4, H=32, K=2048, page=32, D=576/512, SM=148:
    # - BF16/BF16 and E4M3/E4M3 select grouped Q64 (32 base CTAs -> 4 KV splits, >8 MiB scratch).
    # - FP16/FP16 and mixed BF16/E4M3 are ineligible for grouped MLA and select SwapsMmaAb Q16
    #   (128 base CTAs -> 1 KV split, 0 scratch).
    for q_dt, kv_dt in (
        (torch.bfloat16, torch.bfloat16),
        (torch.float8_e4m3fn, torch.float8_e4m3fn),
    ):
        scratch = trtllm_mod._trtllm_gen_mla_split_kv_scratch_bytes(
            batch_size=16,
            q_len=4,
            padded_heads=32,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            page_size=32,
            max_seq_len=2048,
            sparse_mla_top_k=0,
            sm_count=148,
            q_dtype=q_dt,
            kv_dtype=kv_dt,
            out_dtype=torch.bfloat16,
        )
        assert scratch > 8 * 1024 * 1024

    for q_dt, kv_dt in (
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.float8_e4m3fn),
    ):
        scratch = trtllm_mod._trtllm_gen_mla_split_kv_scratch_bytes(
            batch_size=16,
            q_len=4,
            padded_heads=32,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            page_size=32,
            max_seq_len=2048,
            sparse_mla_top_k=0,
            sm_count=148,
            q_dtype=q_dt,
            kv_dtype=kv_dt,
            out_dtype=torch.bfloat16,
        )
        assert scratch == 0

    # With a 4 MiB workspace (LSE=False), B=16 fits for FP16 (0 scratch) but not BF16 (>8 MiB).
    runner_bf16 = _make_mock_trtllm_runner(
        native_run=lambda *a: None,
        kv_cache=torch.zeros((64, 1, 32, 576), dtype=torch.bfloat16),
        max_seq_len=2048,
        sparse_mla_top_k=0,
        return_lse=False,
        workspace_size=4 * 1024 * 1024,
        sm_count=148,
    )
    runner_fp16 = _make_mock_trtllm_runner(
        native_run=lambda *a: None,
        kv_cache=torch.zeros((64, 1, 32, 576), dtype=torch.float16),
        max_seq_len=2048,
        sparse_mla_top_k=0,
        return_lse=False,
        workspace_size=4 * 1024 * 1024,
        sm_count=148,
    )
    assert (
        runner_bf16.get_valid_tactics(
            [torch.empty((16, 4, 32, 576), dtype=torch.bfloat16)], None
        )
        == []
    )
    assert runner_fp16.get_valid_tactics(
        [torch.empty((16, 4, 32, 576), dtype=torch.float16)], None
    ) == [-1]

    # With a 2 MiB workspace and LSE=True (lse_cap == 16 at Q=4->256, H=32):
    # FP16 fits B=16 (SwapsMmaAb, 0 scratch, 2 MiB LSE) while BF16 uses grouped Q64
    # for every batch <= 16 and cannot reach B=16.
    ws_2m = torch.zeros(2 * 1024 * 1024, dtype=torch.uint8)
    buckets_bf16 = mla_core._compute_mla_decode_buckets(
        ws_2m,
        ("trtllm-gen",),
        q_len=4,
        num_heads=32,
        kv_lora_rank=512,
        max_seq_len=2048,
        device=torch.device("cpu"),
        cute_dsl_impl="auto",
        sinks=None,
        lse_requested=True,
        sparse_mla_top_k=0,
        sm_count=148,
        qk_rope_head_dim=64,
        page_size=32,
        q_dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
    )
    buckets_fp16 = mla_core._compute_mla_decode_buckets(
        ws_2m,
        ("trtllm-gen",),
        q_len=4,
        num_heads=32,
        kv_lora_rank=512,
        max_seq_len=2048,
        device=torch.device("cpu"),
        cute_dsl_impl="auto",
        sinks=None,
        lse_requested=True,
        sparse_mla_top_k=0,
        sm_count=148,
        qk_rope_head_dim=64,
        page_size=32,
        q_dtype=torch.float16,
        kv_dtype=torch.float16,
    )
    assert max(buckets_fp16) == 16
    assert max(buckets_bf16) < 16


def test_direct_runners_never_mask_invalid_lse_or_overlapping_out() -> None:
    """Direct TRTLLM-GEN and CuTe runners must not silently swap invalid caller LSE or launch on overlapping out."""
    from flashinfer.autotuner.autotuner import _profile_measurement_scope
    from flashinfer.mla._batch_mla._backends.cute_dsl_monolithic_backend import (
        _BatchMLAPagedAttentionCuteDslMonolithicBackend,
    )
    import flashinfer.mla._utils as mla_utils

    ws = torch.zeros(16 * 1024 * 1024, dtype=torch.uint8)
    kv = torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16)
    q = torch.randn((2, 4, 96, 576), dtype=torch.bfloat16)
    bt = torch.zeros((2, 4, 128), dtype=torch.int32)
    sl = torch.full((2,), 128, dtype=torch.int32)
    out = torch.empty((2, 4, 96, 512), dtype=torch.bfloat16)

    launch_calls = 0

    def fake_run(*args):
        nonlocal launch_calls
        launch_calls += 1

    # 1. Direct TRTLLM-GEN runner rejects invalid caller LSE (non-multiple-of-q_len, wrong dtype/device, overlap).
    bad_trt_lses = [
        torch.empty((5, 96), dtype=torch.float32),
        torch.empty((4, 96), dtype=torch.float16),
        torch.empty((4, 96), dtype=torch.float32, device="meta"),
        torch.empty(99, dtype=torch.float32).unfold(0, 96, 1),
    ]
    for bad_lse in bad_trt_lses:
        runner = _make_mock_trtllm_runner(
            native_run=fake_run,
            kv_cache=kv,
            return_lse=False,
            lse=bad_lse,
        )
        with pytest.raises(ValueError):
            runner.forward([q, bt, sl, out])

    # 2. Direct TRTLLM-GEN runner rejects overlapping/broadcast out BEFORE native launch.
    runner_no_lse = _make_mock_trtllm_runner(native_run=fake_run, kv_cache=kv)
    for bad_out in (
        torch.empty(2 * 4 * 96 * 512, dtype=torch.bfloat16).as_strided(
            (2, 4, 96, 512), (512, 512, 512, 1)
        ),
        torch.empty((1, 1, 96, 512), dtype=torch.bfloat16).expand(2, 4, 96, 512),
    ):
        with pytest.raises(ValueError, match="overlapping|broadcast"):
            runner_no_lse.forward([q, bt, sl, bad_out])

    # 3. Zero page_size rejected cleanly with ValueError in both _utils and functional validator.
    for bad_kv in (
        torch.zeros((4, 0, 576), dtype=torch.bfloat16),
        torch.zeros((4, 1, 0, 576), dtype=torch.bfloat16),
    ):
        with pytest.raises(ValueError, match="page_size"):
            mla_utils._check_mla_query_kv_shape(q, bad_kv, 512, 64)
    runner_zero_ps = _make_mock_trtllm_runner(
        native_run=fake_run,
        kv_cache=torch.zeros((4, 1, 0, 576), dtype=torch.bfloat16),
    )
    with pytest.raises(ValueError, match="page_size"):
        runner_zero_ps.forward([q, bt, sl, out])
    assert launch_calls == 0

    # 4. Direct CuTe monolithic runner never substitutes _profile_lse for invalid caller LSE
    # and never leaks mutable _profile_lse when self.lse is None outside profiling.
    backend = _BatchMLAPagedAttentionCuteDslMonolithicBackend(ws)
    backend._is_planned = False
    backend.kv_cache = kv
    backend.kv_lora_rank = 512
    backend.qk_rope_head_dim = 64
    backend.max_seq_len = 128
    backend.softmax_scale = 1.0
    backend.output_scale = 1.0
    backend.out_dtype = torch.bfloat16
    backend.is_var_seq = False
    backend.enable_pdl = False
    backend.return_lse = False
    backend.return_lse_base = "basee"
    backend.enable_dcp = False
    backend.cp_world = 1
    backend.cp_rank = 0
    backend._profile_lse = None

    seen_lse: list[object] = []
    backend._functional_run = lambda **kw: seen_lse.append(kw["lse"])

    q_cute = torch.randn((2, 4, 128, 576), dtype=torch.bfloat16)
    bt_cute = torch.zeros((2, 4), dtype=torch.int32)
    out_cute = torch.empty((2, 4, 128, 512), dtype=torch.bfloat16)
    for bad_cute_lse in (
        torch.empty((4, 128), dtype=torch.float16),
        torch.empty((4, 128), dtype=torch.float32, device="meta"),
        torch.empty((128, 4), dtype=torch.float32).t(),
        torch.empty(131, dtype=torch.float32).unfold(0, 128, 1),
    ):
        backend.lse = bad_cute_lse
        backend.forward([q_cute, bt_cute, sl, out_cute])
        assert seen_lse[-1] is bad_cute_lse

    # When lse=None and return_lse=True: real execution (including inside an
    # unrelated measurement scope) passes None (no shared _profile_lse alias),
    # while profiling this runner (do_preparation or _profile_measurement_scope(backend))
    # reuses _profile_lse.
    backend.lse = None
    backend.return_lse = True
    backend.forward([q_cute, bt_cute, sl, out_cute])
    assert seen_lse[-1] is None
    with _profile_measurement_scope():
        backend.forward([q_cute, bt_cute, sl, out_cute])
    assert seen_lse[-1] is None
    backend.forward([q_cute, bt_cute, sl, out_cute], do_preparation=True)
    assert seen_lse[-1] is backend._profile_lse
    assert tuple(backend._profile_lse.shape) == (8, 128)
    with _profile_measurement_scope(backend):
        backend.forward([q_cute, bt_cute, sl, out_cute])
    assert seen_lse[-1] is backend._profile_lse


def test_trtllm_gen_autotune_v2_skips_infeasible_workspace_buckets(
    monkeypatch,
) -> None:
    """P1-B: End-to-end autotune_v2 must never prepare or profile infeasible split-KV buckets."""
    from flashinfer.autotune_cache import autotune_v2
    from flashinfer.autotuner import AutoTuner
    import flashinfer.mla._batch_mla._backends.trtllm_gen_backend as trtllm_mod
    import flashinfer.mla._core as mla_core

    monkeypatch.setattr(mla_core, "device_support_pdl", lambda device: False)
    monkeypatch.setattr(mla_core, "get_device_sm_count", lambda device: 148)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    profiled_batches: list[int] = []

    def fake_profile(self, runner, inputs, tactic, tuning_config, **kwargs):
        profiled_batches.append(int(inputs[0].size(0)))
        runner(inputs, tactic=tactic, **kwargs)
        return 1.0

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)

    def _run_v2_case(
        *, ws_mib: int, use_lse: bool, cap_max_batch: int | None = None
    ) -> tuple[list[int], list[int], torch.Tensor | None]:
        AutoTuner._instance = None
        profiled_batches.clear()
        ws_bytes = ws_mib * 1024 * 1024
        usable_bytes = trtllm_mod._trtllm_gen_usable_workspace_bytes(
            torch.empty(ws_bytes, dtype=torch.uint8)
        )
        launched_batches: list[int] = []

        def fake_native_run(*args):
            b = int(args[16])
            lse_arg = args[28]
            req = trtllm_mod._trtllm_gen_mla_required_workspace_bytes(
                batch_size=b,
                q_len=1,
                padded_heads=128,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                page_size=32,
                max_seq_len=2048,
                sparse_mla_top_k=2048,
                sm_count=148,
                lse_requested=use_lse,
                q_dtype=torch.bfloat16,
                kv_dtype=torch.bfloat16,
                out_dtype=torch.bfloat16,
            )
            if req > usable_bytes:
                raise RuntimeError(
                    f"Workspace too small for B={b}: required {req} > {usable_bytes}"
                )
            launched_batches.append(b)
            if lse_arg is not None:
                lse_arg.fill_(float(b))

        class _FakeMod:
            trtllm_paged_attention_decode = staticmethod(fake_native_run)

        monkeypatch.setattr(trtllm_mod, "get_trtllm_gen_fmha_module", lambda: _FakeMod)
        if cap_max_batch is not None:
            monkeypatch.setattr(mla_core, "_TRTLLM_GEN_MLA_MAX_BATCH", cap_max_batch)

        q = torch.randn((1, 1, 97, 576), dtype=torch.bfloat16)
        kv = torch.zeros((64, 1, 32, 576), dtype=torch.bfloat16)
        bt = torch.zeros((1, 1, 2048), dtype=torch.int32)
        sl = torch.full((1,), 2048, dtype=torch.int32)
        ws = torch.zeros(ws_bytes, dtype=torch.uint8)
        caller_lse = (
            torch.full((1, 97), -123.0, dtype=torch.float32) if use_lse else None
        )
        try:
            with autotune_v2(persistent_cache=False):
                mla_core._mla_with_kv_cache_impl(
                    query=q,
                    kv_cache=kv,
                    workspace_buffer=ws,
                    qk_nope_head_dim=128,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    block_tables=bt,
                    seq_lens=sl,
                    max_seq_len=2048,
                    sparse_mla_top_k=2048,
                    lse=caller_lse,
                    return_lse=use_lse,
                    backend="trtllm-gen",
                )
        finally:
            AutoTuner._instance = None
        return list(profiled_batches), launched_batches, caller_lse

    # Config 1: 15 MiB + LSE — natural buckets (1, 2, 4, 8, 16, 32, 56).
    # B=32 requires ~17.9 MiB and must be skipped; B=56 disables split-KV and passes.
    prof_15m, launched_15m, lse_15m = _run_v2_case(ws_mib=15, use_lse=True)
    assert prof_15m == [1, 2, 4, 8, 16, 56]
    assert 32 not in launched_15m
    assert 56 in launched_15m
    assert lse_15m is not None
    assert torch.equal(lse_15m, torch.ones((1, 97), dtype=torch.float32))

    # Config 2: 4 MiB without LSE — B=4, 8, 16, 32 overflow split-KV scratch and
    # must be skipped while B=1, 2 and B=64, 128 (split-KV disabled) pass cleanly.
    prof_4m, launched_4m, _ = _run_v2_case(ws_mib=4, use_lse=False, cap_max_batch=128)
    assert prof_4m == [1, 2, 64, 128]
    for bad_b in (4, 8, 16, 32):
        assert bad_b not in launched_4m
    assert 64 in launched_4m
    assert 128 in launched_4m


def test_lse_profile_substitution_scoped_to_active_runner(monkeypatch) -> None:
    """P2-A: Direct mismatched LSE must fail outside profiling, and nested public
    MLA calls inside another tactic's measurement scope must write caller LSE."""
    from flashinfer.autotuner.autotuner import _profile_measurement_scope
    from flashinfer.mla._batch_mla._backends.cute_dsl_monolithic_backend import (
        _BatchMLAPagedAttentionCuteDslMonolithicBackend,
    )
    import flashinfer.mla._batch_mla._backends.trtllm_gen_backend as trtllm_mod
    import flashinfer.mla._core as mla_core

    ws = torch.zeros(16 * 1024 * 1024, dtype=torch.uint8)
    kv = torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16)
    sl = torch.full((2,), 128, dtype=torch.int32)

    # 1. Direct uniform runner calls with B=2, Q=4 and mismatched FP32 LSE [4, H]
    # outside profiling must NOT silently substitute scratch storage.
    for heads in (96, 97):
        q = torch.randn((2, 4, heads, 576), dtype=torch.bfloat16)
        bt = torch.zeros((2, 4, 128), dtype=torch.int32)
        out = torch.empty((2, 4, heads, 512), dtype=torch.bfloat16)
        wrong_lse = torch.full((4, heads), -77.0, dtype=torch.float32)
        seen_trt_lse: list[torch.Tensor | None] = []
        runner_trt = _make_mock_trtllm_runner(
            native_run=lambda *args: seen_trt_lse.append(args[28]),
            kv_cache=kv,
            return_lse=True,
            lse=wrong_lse,
        )
        with pytest.raises(ValueError, match="Invalid shape of lse"):
            runner_trt.forward([q, bt, sl, out])
        assert seen_trt_lse == []

        # Under active profiling of this exact runner (or do_preparation=True),
        # valid uniform-layout caller LSE for another batch bucket is substituted
        # without mutating caller storage.
        with _profile_measurement_scope(runner_trt):
            runner_trt.forward([q, bt, sl, out])
        assert len(seen_trt_lse) == 1
        assert seen_trt_lse[0] is not None
        assert seen_trt_lse[0].shape[0] == 8
        assert torch.equal(
            wrong_lse, torch.full((4, heads), -77.0, dtype=torch.float32)
        )

    # Direct CuTe monolithic runner outside profiling passes mismatched [4, 128]
    # caller LSE through unmodified (no silent _profile_lse substitution).
    cute = _BatchMLAPagedAttentionCuteDslMonolithicBackend(ws)
    cute._is_planned = False
    cute.kv_cache = kv
    cute.kv_lora_rank = 512
    cute.qk_rope_head_dim = 64
    cute.max_seq_len = 128
    cute.softmax_scale = 1.0
    cute.output_scale = 1.0
    cute.out_dtype = torch.bfloat16
    cute.is_var_seq = False
    cute.enable_pdl = False
    cute.return_lse = True
    cute.return_lse_base = "basee"
    cute.enable_dcp = False
    cute.cp_world = 1
    cute.cp_rank = 0
    cute._profile_lse = None
    seen_cute_lse: list[object] = []
    cute._functional_run = lambda **kw: seen_cute_lse.append(kw["lse"])

    q_cute = torch.randn((2, 4, 128, 576), dtype=torch.bfloat16)
    bt_cute = torch.zeros((2, 4), dtype=torch.int32)
    out_cute = torch.empty((2, 4, 128, 512), dtype=torch.bfloat16)
    wrong_cute_lse = torch.full((4, 128), -55.0, dtype=torch.float32)
    cute.lse = wrong_cute_lse
    cute.forward([q_cute, bt_cute, sl, out_cute])
    assert seen_cute_lse[-1] is wrong_cute_lse

    # Inside an unrelated measurement scope (another runner), CuTe also passes
    # caller LSE directly; only its own measurement scope substitutes _profile_lse.
    other_runner = object()
    with _profile_measurement_scope(other_runner):
        cute.forward([q_cute, bt_cute, sl, out_cute])
    assert seen_cute_lse[-1] is wrong_cute_lse
    with _profile_measurement_scope(cute):
        cute.forward([q_cute, bt_cute, sl, out_cute])
    assert seen_cute_lse[-1] is cute._profile_lse
    assert tuple(cute._profile_lse.shape) == (8, 128)

    # 2. Public MLA call nested inside another tactic's measurement scope (both
    # bare scope and another runner's scope) must write caller LSE for H=96 and H=97.
    monkeypatch.setattr(mla_core, "device_support_pdl", lambda device: False)
    monkeypatch.setattr(mla_core, "get_device_sm_count", lambda device: 148)

    def fake_native_write_lse(*args):
        lse_arg = args[28]
        assert lse_arg is not None
        lse_arg.fill_(42.5)

    class _FakeMod:
        trtllm_paged_attention_decode = staticmethod(fake_native_write_lse)

    monkeypatch.setattr(trtllm_mod, "get_trtllm_gen_fmha_module", lambda: _FakeMod)

    for scope_runner in (None, other_runner):
        for heads in (96, 97):
            caller_lse = torch.full((2, heads), -999.0, dtype=torch.float32)
            with _profile_measurement_scope(scope_runner):
                _, lse_ret = mla_core._mla_with_kv_cache_impl(
                    query=torch.randn((2, 1, heads, 576), dtype=torch.bfloat16),
                    kv_cache=kv,
                    workspace_buffer=ws,
                    qk_nope_head_dim=128,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    block_tables=torch.zeros((2, 1, 128), dtype=torch.int32),
                    seq_lens=sl,
                    max_seq_len=128,
                    sparse_mla_top_k=128,
                    lse=caller_lse,
                    return_lse=True,
                    backend="trtllm-gen",
                )
            assert lse_ret is caller_lse
            assert torch.equal(
                caller_lse, torch.full((2, heads), 42.5, dtype=torch.float32)
            )

            # Non-flattenable 3D caller LSE nested inside another scope also copies back cleanly.
            backing = torch.full((2, 3, heads), -888.0, dtype=torch.float32)
            caller_lse_3d = backing[:, :2, :]
            with _profile_measurement_scope(scope_runner):
                _, lse_ret_3d = mla_core._mla_with_kv_cache_impl(
                    query=torch.randn((2, 2, heads, 576), dtype=torch.bfloat16),
                    kv_cache=kv,
                    workspace_buffer=ws,
                    qk_nope_head_dim=128,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    block_tables=torch.zeros((2, 2, 128), dtype=torch.int32),
                    seq_lens=sl,
                    max_seq_len=128,
                    sparse_mla_top_k=128,
                    lse=caller_lse_3d,
                    return_lse=True,
                    backend="trtllm-gen",
                )
            assert lse_ret_3d is caller_lse_3d
            assert torch.equal(
                caller_lse_3d, torch.full((2, 2, heads), 42.5, dtype=torch.float32)
            )
            assert torch.equal(
                backing[:, 2:, :],
                torch.full((2, 1, heads), -888.0, dtype=torch.float32),
            )

    # 3. Nested public TRTLLM-GEN call inside BOTH autotune_v2() and another
    # runner's measurement scope profiles with scratch and writes caller LSE on
    # the real launch.
    from flashinfer.autotune_cache import autotune_v2
    from flashinfer.autotuner import AutoTuner

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(mla_core, "_TRTLLM_GEN_MLA_MAX_BATCH", 4)
    monkeypatch.setattr(
        AutoTuner,
        "_profile_single_kernel",
        lambda self, runner, inputs, tactic, cfg, **kw: (
            runner(inputs, tactic=tactic, **kw),
            1.0,
        )[1],
    )
    try:
        for heads in (96, 97):
            AutoTuner._instance = None
            caller_lse = torch.full((2, heads), -777.0, dtype=torch.float32)
            with (
                autotune_v2(persistent_cache=False),
                _profile_measurement_scope(other_runner),
            ):
                _, lse_ret = mla_core._mla_with_kv_cache_impl(
                    query=torch.randn((2, 1, heads, 576), dtype=torch.bfloat16),
                    kv_cache=kv,
                    workspace_buffer=ws,
                    qk_nope_head_dim=128,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    block_tables=torch.zeros((2, 1, 128), dtype=torch.int32),
                    seq_lens=sl,
                    max_seq_len=128,
                    sparse_mla_top_k=128,
                    lse=caller_lse,
                    return_lse=True,
                    backend="trtllm-gen",
                )
            assert lse_ret is caller_lse
            assert torch.equal(
                caller_lse, torch.full((2, heads), 42.5, dtype=torch.float32)
            )
    finally:
        AutoTuner._instance = None


def test_trtllm_gen_workspace_cache_revalidation_and_stage_two_incumbent(
    monkeypatch,
) -> None:
    """P1-B: Cached TRTLLM-GEN winners fail revalidation on smaller workspaces
    and stage-2 incumbent never prepares or races an infeasible runners[0]."""
    from flashinfer.autotune_cache import autotune_v2
    from flashinfer.autotuner import (
        AutoTuner,
        DynamicTensorSpec,
        TunableRunner,
        TuningConfig,
    )
    import flashinfer.mla._batch_mla._backends.trtllm_gen_backend as trtllm_mod
    import flashinfer.mla._core as mla_core

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    class _FakeMod:
        trtllm_paged_attention_decode = staticmethod(lambda *args: None)

    monkeypatch.setattr(trtllm_mod, "get_trtllm_gen_fmha_module", lambda: _FakeMod)

    class _FakeCuteRunner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [-1]

        def get_cache_key_extras(self, inputs):
            return ("fake_cute",)

        def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
            return inputs[3]

    class _FakeCakeRunner(TunableRunner):
        def _serves_bucket(self, inputs, b, profile):
            return True

        def get_valid_tactics(self, inputs, profile):
            return [("cake_tactic",)]

        def forward(self, inputs, tactic=-1, **kwargs):
            return inputs[3]

    def fake_profile(self, runner, inputs, tactic, cfg, **kw):
        runner(inputs, tactic=tactic, **kw)
        if isinstance(runner, trtllm_mod._BatchMLAPagedAttentionTrtllmGenBackend):
            return 1.0
        return 2.0

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)

    kv = torch.zeros((64, 1, 32, 576), dtype=torch.bfloat16)

    def make_trt(ws_mib: int, *, fail_b32: bool = False):
        runner = trtllm_mod._BatchMLAPagedAttentionTrtllmGenBackend.from_functional(
            kv_cache=kv,
            workspace_buffer=torch.zeros(ws_mib * 1024 * 1024, dtype=torch.uint8),
            sm_count=148,
            qk_nope_head_dim=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            max_seq_len=2048,
            sparse_mla_top_k=2048,
            bmm1_scale=1.0,
            bmm2_scale=1.0,
            sinks=None,
            skip_softmax_threshold_scale_factor=None,
            enable_pdl=False,
            is_var_seq=True,
            uses_shared_paged_kv_idx=True,
            return_lse=True,
            lse=torch.zeros((32, 97), dtype=torch.float32),
            return_lse_base="basee",
            use_fp16_softmax=False,
        )
        if fail_b32:

            def guard_b32(*args):
                if int(args[16]) == 32:
                    raise RuntimeError("TRTLLM workspace overflow at B=32")

            runner._native_run = guard_b32
        return runner

    cfg = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                (0, 1, 2, 3),
                (0, 0, 0, 0),
                (1, 32),
                lambda x: 32 if x > 1 else 1,
            ),
        )
    )
    inputs32 = [
        torch.randn((32, 1, 97, 576), dtype=torch.bfloat16),
        torch.zeros((32, 1, 2048), dtype=torch.int32),
        torch.full((32,), 2048, dtype=torch.int32),
        torch.empty((32, 1, 97, 512), dtype=torch.bfloat16),
    ]

    try:
        # 1. Tune with 128 MiB -> TRTLLM-GEN wins B=32.
        AutoTuner._instance = None
        tuner = AutoTuner.get()
        with autotune_v2(persistent_cache=False):
            r1, t1 = tuner.choose_one(
                "test::mla_ws_reval", [make_trt(128), _FakeCuteRunner()], cfg, inputs32
            )
        assert isinstance(r1, trtllm_mod._BatchMLAPagedAttentionTrtllmGenBackend)
        assert t1 == -1

        # 2. Direct cache lookup with 15 MiB at B=32 must reject the stale 128 MiB entry.
        trt15 = make_trt(15, fail_b32=True)
        hit, _, _, _ = tuner.search_cache(
            "test::mla_ws_reval",
            [trt15, _FakeCuteRunner()],
            tuner._get_input_sizes(inputs32),
            cfg,
            inputs=inputs32,
        )
        assert not hit

        # 3. Retuning with 15 MiB under autotune_v2 revalidates B=32 as a miss,
        # skips infeasible TRTLLM-GEN, and selects the feasible second runner.
        with autotune_v2(persistent_cache=False):
            r2, t2 = tuner.choose_one(
                "test::mla_ws_reval", [trt15, _FakeCuteRunner()], cfg, inputs32
            )
        assert isinstance(r2, _FakeCuteRunner) and t2 == -1

        # 4. Stage-2 incumbent wrapping [infeasible TRTLLM-GEN, feasible Cute]
        # must not prepare or race -1 on B=32 where TRTLLM-GEN is infeasible.
        AutoTuner._instance = None
        tuner = AutoTuner.get()
        trt15_s2 = make_trt(15, fail_b32=True)
        cute_s2 = _FakeCuteRunner()
        with autotune_v2(persistent_cache=False):
            r_s1, _ = tuner.choose_one(
                mla_core._MLA_DECODE_OP, [trt15_s2, cute_s2], cfg, inputs32
            )
        assert r_s1 is cute_s2
        cake = _FakeCakeRunner()
        incumbent = mla_core._MlaStageOneWinnerRunner(
            [trt15_s2, cute_s2], cfg, inputs32, cake
        )
        with autotune_v2(persistent_cache=False):
            r_s2, t_s2 = tuner.choose_one(
                mla_core._MLA_CAKE_MARGIN_OP, [incumbent, cake], cfg, inputs32
            )
        assert r_s2 is incumbent and t_s2 == ("_FakeCuteRunner", -1)
    finally:
        AutoTuner._instance = None


def test_has_overlapping_strides_exact_2d_gcd(monkeypatch) -> None:
    """P2-B: Exact 2D GCD + coalescing/peeling overlap test accepts disjoint
    interleaved 2D/3D views and rejects all true overlaps."""
    import flashinfer.mla._batch_mla._backends.trtllm_gen_backend as trtllm_mod
    import flashinfer.mla._core as mla_core
    import flashinfer.mla._utils as mla_utils

    # Disjoint interleaved 2D view: row 0 hits even offsets 0..190, row 1 hits odd offsets 3..193.
    interleaved_disjoint = torch.empty(194, dtype=torch.float32).as_strided(
        (2, 96), (3, 2)
    )
    assert not mla_utils._has_overlapping_strides(interleaved_disjoint)
    # Adding a 3rd row causes (0, 3) and (2, 0) to collide at offset 6.
    assert mla_utils._has_overlapping_strides(
        torch.empty(200, dtype=torch.float32).as_strided((3, 96), (3, 2))
    )
    # Disjoint 3D MLA LSE views via prefix/suffix peeling and contiguous coalescing.
    assert not mla_utils._has_overlapping_strides(
        torch.empty(10 * 96, dtype=torch.float32).as_strided((2, 4, 96), (288, 192, 1))
    )
    assert mla_utils._has_overlapping_strides(
        torch.empty(16 * 96, dtype=torch.float32).as_strided((3, 4, 96), (288, 192, 1))
    )
    assert not mla_utils._has_overlapping_strides(
        torch.empty(194, dtype=torch.float32).as_strided((2, 2, 48), (3, 96, 2))
    )
    assert not mla_utils._has_overlapping_strides(
        torch.empty(388, dtype=torch.float32).as_strided((2, 2, 96), (3, 194, 2))
    )
    assert mla_utils._has_overlapping_strides(
        torch.empty(388, dtype=torch.float32).as_strided((2, 2, 96), (3, 193, 2))
    )
    # Boundary around coprime and non-coprime strides.
    assert not mla_utils._has_overlapping_strides(
        torch.empty(16, dtype=torch.float32).as_strided((3, 3), (3, 2))
    )
    assert mla_utils._has_overlapping_strides(
        torch.empty(16, dtype=torch.float32).as_strided((3, 4), (3, 2))
    )
    assert not mla_utils._has_overlapping_strides(
        torch.empty(32, dtype=torch.float32).as_strided((4, 3), (6, 4))
    )
    assert mla_utils._has_overlapping_strides(
        torch.empty(32, dtype=torch.float32).as_strided((4, 4), (6, 4))
    )
    # Classic overlapping 2D layouts stay rejected.
    assert mla_utils._has_overlapping_strides(
        torch.empty(99, dtype=torch.float32).unfold(0, 96, 1)
    )
    assert mla_utils._has_overlapping_strides(
        torch.empty((1, 96), dtype=torch.float32).expand(2, 96)
    )
    assert mla_utils._has_overlapping_strides(
        torch.empty(32, dtype=torch.float32).as_strided((2, 2), (5, 5))
    )

    # Exhaustive brute-force check over all 2D shapes 1..6 x 1..6 and strides 0..8,
    # including singleton-padded 3D views (1, n0, n1).
    storage = torch.empty(128, dtype=torch.float32)
    for n0 in range(1, 7):
        for n1 in range(1, 7):
            for s0 in range(0, 9):
                for s1 in range(0, 9):
                    offsets = {i * s0 + j * s1 for i in range(n0) for j in range(n1)}
                    expected_overlap = len(offsets) < n0 * n1
                    view_2d = storage.as_strided((n0, n1), (s0, s1))
                    assert (
                        mla_utils._has_overlapping_strides(view_2d) is expected_overlap
                    ), f"2D mismatch for shape={(n0, n1)} stride={(s0, s1)}"
                    view_3d = storage.as_strided((1, n0, n1), (0, s0, s1))
                    assert (
                        mla_utils._has_overlapping_strides(view_3d) is expected_overlap
                    ), (
                        f"3D singleton mismatch for shape={(1, n0, n1)} stride={(0, s0, s1)}"
                    )

    # Exhaustive 3D soundness check (zero false negatives) over 1..3 x 1..3 x 1..3, strides 0..6.
    for n0 in range(1, 4):
        for n1 in range(1, 4):
            for n2 in range(1, 4):
                for s0 in range(0, 7):
                    for s1 in range(0, 7):
                        for s2 in range(0, 7):
                            offsets = {
                                i * s0 + j * s1 + k * s2
                                for i in range(n0)
                                for j in range(n1)
                                for k in range(n2)
                            }
                            if len(offsets) < n0 * n1 * n2:
                                view = storage.as_strided((n0, n1, n2), (s0, s1, s2))
                                assert mla_utils._has_overlapping_strides(view), (
                                    f"3D false negative for shape={(n0, n1, n2)} stride={(s0, s1, s2)}"
                                )

    # End-to-end public MLA dispatch accepts disjoint interleaved LSE [2, 96] stride (3, 2).
    monkeypatch.setattr(mla_core, "device_support_pdl", lambda device: False)
    monkeypatch.setattr(mla_core, "get_device_sm_count", lambda device: 148)
    captured_lse: list[torch.Tensor | None] = []

    def fake_native_run(*args):
        captured_lse.append(args[28])
        if args[28] is not None:
            args[28].fill_(7.0)

    class _FakeMod:
        trtllm_paged_attention_decode = staticmethod(fake_native_run)

    monkeypatch.setattr(trtllm_mod, "get_trtllm_gen_fmha_module", lambda: _FakeMod)
    interleaved_disjoint.zero_()
    _, lse_ret = mla_core._mla_with_kv_cache_impl(
        query=torch.randn((2, 1, 96, 576), dtype=torch.bfloat16),
        kv_cache=torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16),
        workspace_buffer=torch.zeros(16 * 1024 * 1024, dtype=torch.uint8),
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_tables=torch.zeros((2, 1, 128), dtype=torch.int32),
        seq_lens=torch.full((2,), 128, dtype=torch.int32),
        max_seq_len=128,
        sparse_mla_top_k=128,
        lse=interleaved_disjoint,
        return_lse=True,
        backend="trtllm-gen",
    )
    assert lse_ret is interleaved_disjoint
    assert captured_lse == [interleaved_disjoint]
    assert torch.equal(
        interleaved_disjoint, torch.full((2, 96), 7.0, dtype=torch.float32)
    )


def test_trtllm_gen_sparse_mla_bf16_d512_crossover_and_workspace_fallback() -> None:
    """BF16 D512 switches early to 128; tight workspaces fall back to narrower widths."""
    import flashinfer.mla._core as mla_core

    # BF16 D512 (qk_rope_head_dim=0, effective_kv > 512): threshold_mul=48 -> B>=4 on 148 SMs.
    for num_tokens, expected in ((1, 96), (2, 96), (3, 96), (4, 128), (8, 128)):
        assert (
            _trtllm_gen_sparse_mla_padded_heads(
                96,
                2048,
                num_tokens=num_tokens,
                sm_count=148,
                qk_rope_head_dim=0,
                q_dtype=torch.bfloat16,
                max_seq_len=8192,
            )
            == expected
        )
    # K<=512, FP8 D512, and BF16 D576 keep threshold_mul=16 (switch at num_tokens >= 10).
    assert (
        _trtllm_gen_sparse_mla_padded_heads(
            96,
            512,
            num_tokens=8,
            sm_count=148,
            qk_rope_head_dim=0,
            q_dtype=torch.bfloat16,
            max_seq_len=8192,
        )
        == 96
    )
    assert (
        _trtllm_gen_sparse_mla_padded_heads(
            96,
            2048,
            num_tokens=8,
            sm_count=148,
            qk_rope_head_dim=0,
            q_dtype=torch.float8_e4m3fn,
            max_seq_len=8192,
        )
        == 96
    )
    assert (
        _trtllm_gen_sparse_mla_padded_heads(
            96,
            2048,
            num_tokens=8,
            sm_count=148,
            qk_rope_head_dim=64,
            q_dtype=torch.bfloat16,
            max_seq_len=8192,
        )
        == 96
    )

    # Workspace-aware fallback preserves every previously feasible SM103 workspace.
    mib = 1024 * 1024
    fallback_cases = [
        (96, 10, True, 8 * mib, 96),
        (96, 16, True, 12 * mib, 96),
        (96, 32, False, 8 * mib, 96),
        (96, 32, True, 16 * mib, 96),
        (96, 512, True, 128 * mib, 96),
        (112, 512, True, 128 * mib, 112),
        # Ample workspace keeps the fast 128 promotion.
        (96, 16, True, 32 * mib, 128),
        (96, 32, False, 32 * mib, 128),
    ]
    for heads, batch, lse_req, ws_bytes, expected_heads in fallback_cases:
        resolved = _resolve_trtllm_gen_sparse_mla_padded_heads(
            heads,
            2048,
            usable_workspace_bytes=ws_bytes,
            batch_size=batch,
            q_len=1,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            page_size=64,
            max_seq_len=8192,
            sm_count=148,
            lse_requested=lse_req,
            q_dtype=torch.bfloat16,
            kv_dtype=torch.bfloat16,
            out_dtype=torch.bfloat16,
        )
        assert resolved == expected_heads, (
            f"heads={heads}, batch={batch}, lse={lse_req}, ws={ws_bytes}"
        )

    # Verify runner.forward() and _supports_batch_workspace() both honor fallback.
    kv_cache = torch.zeros((4, 1, 64, 576), dtype=torch.bfloat16)
    seen_q_heads: list[int] = []
    runner_tight = _make_mock_trtllm_runner(
        native_run=lambda *args: seen_q_heads.append(args[2].size(1)),
        kv_cache=kv_cache,
        max_seq_len=8192,
        sparse_mla_top_k=2048,
        sm_count=148,
        return_lse=True,
        lse=torch.empty((16, 96), dtype=torch.float32),
        workspace_size=12 * mib,
    )
    inputs_16 = [
        torch.randn((16, 1, 96, 576), dtype=torch.bfloat16),
        torch.zeros((16, 1, 2048), dtype=torch.int32),
        torch.full((16,), 8192, dtype=torch.int32),
        torch.empty((16, 1, 96, 512), dtype=torch.bfloat16),
    ]
    assert runner_tight._supports_batch_workspace(inputs_16, 16) is True
    runner_tight.forward(inputs_16)
    assert seen_q_heads == [96]

    # _trtllm_gen_mla_max_supported_batch matches for max_seq_len=0 and 8192 (no over-estimation).
    cap_zero = mla_core._trtllm_gen_mla_max_supported_batch(
        128 * mib,
        q_len=1,
        num_heads=96,
        sparse_mla_top_k=2048,
        lse_requested=True,
        page_size=64,
        max_seq_len=0,
        sm_count=148,
    )
    cap_8192 = mla_core._trtllm_gen_mla_max_supported_batch(
        128 * mib,
        q_len=1,
        num_heads=96,
        sparse_mla_top_k=2048,
        lse_requested=True,
        page_size=64,
        max_seq_len=8192,
        sm_count=148,
    )
    assert cap_zero == 677
    assert cap_8192 == 677
    assert _trtllm_gen_sparse_mla_min_padded_heads(96, 2048) == 96
    assert _trtllm_gen_sparse_mla_min_padded_heads(112, 2048) == 112
    assert _trtllm_gen_sparse_mla_min_padded_heads(95, 2048) == 96
    assert _trtllm_gen_sparse_mla_min_padded_heads(97, 2048) == 128


def test_trtllm_gen_rejects_sinks_aliasing_lse_or_out() -> None:
    """P2-3: Reject overlapping sinks/lse or sinks/out storage before native launch."""
    kv_cache = torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16)
    q = torch.randn((2, 1, 96, 576), dtype=torch.bfloat16)
    bt = torch.zeros((2, 1, 128), dtype=torch.int32)
    sl = torch.full((2,), 128, dtype=torch.int32)
    out = torch.empty((2, 1, 96, 512), dtype=torch.bfloat16)
    lse = torch.empty((2, 96), dtype=torch.float32)

    launch_calls = 0

    def forbid_launch(*args):
        nonlocal launch_calls
        launch_calls += 1

    # Aliasing sinks = lse[0] must raise ValueError.
    runner_lse_alias = _make_mock_trtllm_runner(
        native_run=forbid_launch,
        kv_cache=kv_cache,
        sinks=lse[0],
        return_lse=True,
        lse=lse,
    )
    with pytest.raises(ValueError, match="sinks and lse must not share overlapping"):
        runner_lse_alias.forward([q, bt, sl, out])

    # Aliasing sinks with out storage must also raise ValueError.
    out_alias_sinks = out.view(torch.float32).reshape(-1)[:96]
    runner_out_alias = _make_mock_trtllm_runner(
        native_run=forbid_launch,
        kv_cache=kv_cache,
        sinks=out_alias_sinks,
        return_lse=False,
    )
    with pytest.raises(ValueError, match="sinks and out must not share overlapping"):
        runner_out_alias.forward([q, bt, sl, out])

    # Disjoint slices of the same backing storage must still be allowed.
    backing = torch.zeros((3, 96), dtype=torch.float32)
    disjoint_lse = backing[:2]
    disjoint_sinks = backing[2]
    called = []
    runner_disjoint = _make_mock_trtllm_runner(
        native_run=lambda *args: called.append(True),
        kv_cache=kv_cache,
        sinks=disjoint_sinks,
        return_lse=True,
        lse=disjoint_lse,
    )
    runner_disjoint.forward([q, bt, sl, out])
    assert called == [True]
    assert launch_calls == 0

    # P1-1: Planned backend _run() rejects sinks/lse overlap even when return_lse=False.
    planned = _BatchMLAPagedAttentionTrtllmGenBackend(
        torch.zeros(16 * 1024 * 1024, dtype=torch.uint8)
    )
    planned._is_planned = True
    planned._native_run = forbid_launch
    planned._sm_count = 148
    planned._kv_lora_rank = 512
    planned._qk_rope_head_dim = 64
    planned._page_size = 32
    planned._max_seq_len = 128
    planned._bmm1_scale = 1.0
    planned._bmm2_scale = 1.0
    planned._enable_pdl = False
    planned._batch_size = 2
    planned._q_len = 1
    planned._has_ragged_query = False
    planned._max_q_len = 1
    planned._total_q = 2
    planned._num_heads = 96
    planned._q_data_type = torch.bfloat16
    planned._kv_data_type = torch.bfloat16
    planned._block_tables = torch.zeros((2, 4), dtype=torch.int32)
    planned._seq_lens = torch.full((2,), 128, dtype=torch.int32)
    planned._cum_seq_lens_q = torch.tensor([0, 1, 2], dtype=torch.int32)
    planned._multi_ctas_kv_counter_buffer = torch.zeros(4096, dtype=torch.uint8)
    planned._sparse_mla_top_k = 0
    planned._uses_shared_paged_kv_idx = True
    planned._use_fp16_softmax = None
    planned_q = torch.randn((2, 96, 576), dtype=torch.bfloat16)
    planned_kv = torch.zeros((4, 32, 576), dtype=torch.bfloat16)
    planned_out = torch.empty((2, 96, 512), dtype=torch.bfloat16)
    for ret_lse in (False, True):
        with pytest.raises(
            ValueError, match="sinks and lse must not share overlapping"
        ):
            planned._run(
                query=planned_q,
                kv_cache=planned_kv,
                out=planned_out,
                lse=lse,
                return_lse=ret_lse,
                sinks=lse[0],
            )

    # P1-3: DLPack-wrapped view sharing virtual memory with different storage object.
    dlpack_sinks = torch.from_dlpack(lse[1])
    assert dlpack_sinks.data_ptr() == lse[1].data_ptr()
    runner_dlpack = _make_mock_trtllm_runner(
        native_run=forbid_launch,
        kv_cache=kv_cache,
        sinks=dlpack_sinks,
        return_lse=True,
        lse=lse,
    )
    with pytest.raises(ValueError, match="sinks and lse must not share overlapping"):
        runner_dlpack.forward([q, bt, sl, out])

    # P2-5: Valid disjoint strided views with intersecting byte envelopes must pass.
    col_backing = torch.zeros((2, 192), dtype=torch.float32)
    lse_left = col_backing[:, :96]
    sinks_right = col_backing[0, 96:]
    called.clear()
    runner_col_disjoint = _make_mock_trtllm_runner(
        native_run=lambda *args: called.append(True),
        kv_cache=kv_cache,
        sinks=sinks_right,
        return_lse=True,
        lse=lse_left,
    )
    runner_col_disjoint.forward([q, bt, sl, out])
    assert called == [True]

    lse_even = col_backing[:, 0::2]
    sinks_odd = col_backing[0, 1::2]
    called.clear()
    runner_interleaved = _make_mock_trtllm_runner(
        native_run=lambda *args: called.append(True),
        kv_cache=kv_cache,
        sinks=sinks_odd,
        return_lse=True,
        lse=lse_even,
    )
    runner_interleaved.forward([q, bt, sl, out])
    assert called == [True]

    # Smaller-first binary-search-pruned overlap handles large disjoint strided views
    # without hitting the interval cap (e.g., H=96/128 or B=512 strided LSE vs 1D slice).
    from flashinfer.utils import _tensors_share_overlapping_memory

    for h in (8, 88, 96, 128):
        grid = torch.zeros((h, 2 * h), dtype=torch.float32)
        assert not _tensors_share_overlapping_memory(grid[:, 1], grid[:, ::2])
        assert not _tensors_share_overlapping_memory(grid[:, ::2], grid[:, 1])
        assert _tensors_share_overlapping_memory(grid[:, 0], grid[:, ::2])
        assert _tensors_share_overlapping_memory(grid[:, ::2], grid[:, 0])
    big_grid = torch.zeros((512, 192), dtype=torch.float32)
    assert not _tensors_share_overlapping_memory(big_grid[0, 1::2], big_grid[:, 0::2])
    assert _tensors_share_overlapping_memory(big_grid[511, 0::2], big_grid[:, 0::2])
    assert launch_calls == 0


def test_trtllm_gen_staged_3d_lse_and_non_mla_sink_aliasing(monkeypatch) -> None:
    """P1-2 & P1-4: Catch 3D staged LSE aliasing in MLA and sink aliasing in non-MLA FMHA."""
    import flashinfer.decode as fi_decode
    import flashinfer.mla._batch_mla._backends.trtllm_gen_backend as trtllm_mod
    import flashinfer.mla._core as mla_core
    import flashinfer.prefill as fi_prefill
    from flashinfer.utils import _check_trtllm_gen_sink_aliasing

    monkeypatch.setattr(mla_core, "device_support_pdl", lambda device: False)
    monkeypatch.setattr(mla_core, "get_device_sm_count", lambda device: 148)
    launch_calls = 0

    def record_launch(*args):
        nonlocal launch_calls
        launch_calls += 1

    class _FakeMod:
        trtllm_paged_attention_decode = staticmethod(record_launch)
        trtllm_paged_attention_context = staticmethod(record_launch)
        trtllm_ragged_attention = staticmethod(record_launch)

    monkeypatch.setattr(trtllm_mod, "get_trtllm_gen_fmha_module", lambda: _FakeMod)

    # P1-2: Non-flattenable 3D user_lse (backing[:, :2, :]) with sinks = backing[0, 0].
    backing = torch.zeros((2, 3, 96), dtype=torch.float32)
    lse_3d = backing[:, :2, :]
    q = torch.randn((2, 2, 96, 576), dtype=torch.bfloat16)
    kv = torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16)
    bt = torch.zeros((2, 2, 128), dtype=torch.int32)
    sl = torch.full((2,), 128, dtype=torch.int32)
    ws = torch.zeros(16 * 1024 * 1024, dtype=torch.uint8)
    with pytest.raises(ValueError, match="sinks and lse must not share overlapping"):
        mla_core._mla_with_kv_cache_impl(
            query=q,
            kv_cache=kv,
            workspace_buffer=ws,
            qk_nope_head_dim=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            block_tables=bt,
            seq_lens=sl,
            max_seq_len=128,
            sparse_mla_top_k=128,
            sinks=backing[0, 0],
            lse=lse_3d,
            return_lse=True,
            backend="trtllm-gen",
        )
    assert launch_calls == 0

    # Disjoint slice backing[0, 2, :] of the same 3D buffer must succeed.
    mla_core._mla_with_kv_cache_impl(
        query=q,
        kv_cache=kv,
        workspace_buffer=ws,
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_tables=bt,
        seq_lens=sl,
        max_seq_len=128,
        sparse_mla_top_k=128,
        sinks=backing[0, 2, :],
        lse=lse_3d,
        return_lse=True,
        backend="trtllm-gen",
    )
    assert launch_calls == 1

    # P1-4: Non-MLA trtllm-gen decode & prefill reject sinks aliasing lse / out.
    monkeypatch.setattr(fi_decode, "device_support_pdl", lambda device: False)
    monkeypatch.setattr(fi_decode, "get_device_sm_count", lambda device: 148)
    monkeypatch.setattr(fi_decode, "get_trtllm_gen_fmha_module", lambda: _FakeMod)
    monkeypatch.setattr(fi_prefill, "device_support_pdl", lambda device: False)
    monkeypatch.setattr(fi_prefill, "get_device_sm_count", lambda device: 148)
    monkeypatch.setattr(fi_prefill, "get_trtllm_gen_fmha_module", lambda: _FakeMod)

    non_mla_lse = torch.zeros((4, 8), dtype=torch.float32)
    non_mla_out = torch.empty((4, 8, 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="sinks and lse must not share overlapping"):
        _check_trtllm_gen_sink_aliasing(
            non_mla_lse[0], out=non_mla_out, lse=non_mla_lse
        )
    with pytest.raises(ValueError, match="sinks and lse must not share overlapping"):
        fi_decode.trtllm_batch_decode_with_kv_cache(
            query=torch.randn((2, 8, 128), dtype=torch.bfloat16),
            kv_cache=torch.zeros((4, 2, 1, 16, 128), dtype=torch.bfloat16),
            workspace_buffer=torch.zeros(1024 * 1024, dtype=torch.uint8),
            block_tables=torch.zeros((2, 2), dtype=torch.int32),
            seq_lens=torch.full((2,), 16, dtype=torch.int32),
            max_seq_len=32,
            bmm1_scale=1.0,
            bmm2_scale=1.0,
            sinks=non_mla_lse[0],
            lse=non_mla_lse[:2],
            return_lse=True,
            backend="trtllm-gen",
        )
    with pytest.raises(ValueError, match="sinks and lse must not share overlapping"):
        fi_prefill.trtllm_batch_context_with_kv_cache(
            query=torch.randn((4, 8, 128), dtype=torch.bfloat16),
            kv_cache=torch.zeros((4, 2, 1, 16, 128), dtype=torch.bfloat16),
            workspace_buffer=torch.zeros(1024 * 1024, dtype=torch.uint8),
            block_tables=torch.zeros((2, 2), dtype=torch.int32),
            seq_lens=torch.full((2,), 16, dtype=torch.int32),
            max_q_len=2,
            max_kv_len=32,
            bmm1_scale=1.0,
            bmm2_scale=1.0,
            batch_size=2,
            cum_seq_lens_q=torch.tensor([0, 2, 4], dtype=torch.int32),
            cum_seq_lens_kv=torch.tensor([0, 16, 32], dtype=torch.int32),
            sinks=non_mla_lse[0],
            lse=non_mla_lse,
            return_lse=True,
            backend="trtllm-gen",
        )
    with pytest.raises(ValueError, match="sinks and lse must not share overlapping"):
        fi_prefill.trtllm_ragged_attention_deepseek(
            query=torch.randn((4, 8, 128), dtype=torch.bfloat16),
            key=torch.randn((4, 1, 128), dtype=torch.bfloat16),
            value=torch.randn((4, 1, 128), dtype=torch.bfloat16),
            workspace_buffer=torch.zeros(1024 * 1024, dtype=torch.uint8),
            seq_lens=torch.tensor([2, 2], dtype=torch.int32),
            max_q_len=2,
            max_kv_len=2,
            bmm1_scale=1.0,
            bmm2_scale=1.0,
            o_sf_scale=1.0,
            batch_size=2,
            window_left=-1,
            cum_seq_lens_q=torch.tensor([0, 2, 4], dtype=torch.int32),
            cum_seq_lens_kv=torch.tensor([0, 2, 4], dtype=torch.int32),
            enable_pdl=False,
            is_causal=True,
            attention_sinks=non_mla_lse[0],
            lse=non_mla_lse,
            return_lse=True,
            backend="trtllm-gen",
        )
    # Non-contiguous attention_sinks must be rejected in trtllm-gen ragged attention
    # (otherwise packed stride-1 kernel reads would alias interleaved LSE columns).
    interleaved_buf = torch.zeros((4, 16), dtype=torch.float32)
    with pytest.raises(ValueError, match="attention_sinks must be contiguous"):
        fi_prefill.trtllm_ragged_attention_deepseek(
            query=torch.randn((4, 8, 128), dtype=torch.bfloat16),
            key=torch.randn((4, 1, 128), dtype=torch.bfloat16),
            value=torch.randn((4, 1, 128), dtype=torch.bfloat16),
            workspace_buffer=torch.zeros(1024 * 1024, dtype=torch.uint8),
            seq_lens=torch.tensor([2, 2], dtype=torch.int32),
            max_q_len=2,
            max_kv_len=2,
            bmm1_scale=1.0,
            bmm2_scale=1.0,
            o_sf_scale=1.0,
            batch_size=2,
            window_left=-1,
            cum_seq_lens_q=torch.tensor([0, 2, 4], dtype=torch.int32),
            cum_seq_lens_kv=torch.tensor([0, 2, 4], dtype=torch.int32),
            enable_pdl=False,
            is_causal=True,
            attention_sinks=interleaved_buf[0, 1::2],
            lse=interleaved_buf[:, ::2],
            return_lse=True,
            backend="trtllm-gen",
        )
    assert launch_calls == 1

    # trtllm_batch_context_with_kv_cache with lse=None (both return_lse=False and True)
    # must succeed cleanly without touching lse.stride on None.
    for ret_lse in (False, True):
        res = fi_prefill.trtllm_batch_context_with_kv_cache(
            query=torch.randn((4, 8, 128), dtype=torch.bfloat16),
            kv_cache=torch.zeros((4, 2, 1, 16, 128), dtype=torch.bfloat16),
            workspace_buffer=torch.zeros(1024 * 1024, dtype=torch.uint8),
            block_tables=torch.zeros((2, 2), dtype=torch.int32),
            seq_lens=torch.full((2,), 16, dtype=torch.int32),
            max_q_len=2,
            max_kv_len=32,
            bmm1_scale=1.0,
            bmm2_scale=1.0,
            batch_size=2,
            cum_seq_lens_q=torch.tensor([0, 2, 4], dtype=torch.int32),
            cum_seq_lens_kv=torch.tensor([0, 16, 32], dtype=torch.int32),
            lse=None,
            return_lse=ret_lse,
            backend="trtllm-gen",
        )
        if ret_lse:
            assert isinstance(res, tuple) and len(res) == 2
            assert res[1].shape == (4, 8)
        else:
            assert isinstance(res, torch.Tensor)
    assert launch_calls == 3


def test_trtllm_gen_bf16_d512_split_v_crossover_and_fast_path_agreement() -> None:
    """P2-10 & P2-11: Split-V-aware BF16 D512 crossover and fast-path exactness."""
    from flashinfer.mla._batch_mla._backends.trtllm_gen_backend import (
        _trtllm_gen_mla_required_workspace_bytes,
    )

    # K=768 (3 KV splits -> threshold_mul=18 -> switches at B>=9 on 148 SMs).
    assert (
        _trtllm_gen_sparse_mla_padded_heads(
            96,
            768,
            num_tokens=4,
            sm_count=148,
            qk_rope_head_dim=0,
            q_dtype=torch.bfloat16,
            max_seq_len=8192,
        )
        == 96
    )
    assert (
        _trtllm_gen_sparse_mla_padded_heads(
            96,
            768,
            num_tokens=9,
            sm_count=148,
            qk_rope_head_dim=0,
            q_dtype=torch.bfloat16,
            max_seq_len=8192,
        )
        == 128
    )
    # K=1024 (4 KV splits -> threshold_mul=24 -> switches at B>=7 on 148 SMs).
    assert (
        _trtllm_gen_sparse_mla_padded_heads(
            96,
            1024,
            num_tokens=6,
            sm_count=148,
            qk_rope_head_dim=0,
            q_dtype=torch.bfloat16,
            max_seq_len=8192,
        )
        == 96
    )
    assert (
        _trtllm_gen_sparse_mla_padded_heads(
            96,
            1024,
            num_tokens=7,
            sm_count=148,
            qk_rope_head_dim=0,
            q_dtype=torch.bfloat16,
            max_seq_len=8192,
        )
        == 128
    )
    # max_seq_len clamping effective_kv to 512 keeps H=96 at B=8.
    assert (
        _trtllm_gen_sparse_mla_padded_heads(
            96,
            2048,
            num_tokens=8,
            sm_count=148,
            qk_rope_head_dim=0,
            q_dtype=torch.bfloat16,
            max_seq_len=512,
        )
        == 96
    )

    # Verify O(1) fast path never returns a head width exceeding usable_workspace_bytes.
    for sm in (72, 148, 216):
        for batch in (1, 4, 10, 16, 32, 64, 128, 512):
            for lse_req in (False, True):
                for ws_mib in (8, 12, 16, 32, 128):
                    ws_bytes = ws_mib * 1024 * 1024
                    h = _resolve_trtllm_gen_sparse_mla_padded_heads(
                        96,
                        2048,
                        usable_workspace_bytes=ws_bytes,
                        batch_size=batch,
                        q_len=1,
                        kv_lora_rank=512,
                        qk_rope_head_dim=64,
                        page_size=64,
                        max_seq_len=8192,
                        sm_count=sm,
                        lse_requested=lse_req,
                    )
                    req_h = _trtllm_gen_mla_required_workspace_bytes(
                        batch_size=batch,
                        q_len=1,
                        padded_heads=h,
                        kv_lora_rank=512,
                        qk_rope_head_dim=64,
                        page_size=64,
                        max_seq_len=8192,
                        sparse_mla_top_k=2048,
                        sm_count=sm,
                        lse_requested=lse_req,
                    )
                    req_96 = _trtllm_gen_mla_required_workspace_bytes(
                        batch_size=batch,
                        q_len=1,
                        padded_heads=96,
                        kv_lora_rank=512,
                        qk_rope_head_dim=64,
                        page_size=64,
                        max_seq_len=8192,
                        sparse_mla_top_k=2048,
                        sm_count=sm,
                        lse_requested=lse_req,
                    )
                    if req_96 <= ws_bytes:
                        assert req_h <= ws_bytes
