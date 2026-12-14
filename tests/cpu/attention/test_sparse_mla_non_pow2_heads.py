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

    key_none = runner_none.get_cache_key_extras(inputs)
    key_tensor = runner_tensor.get_cache_key_extras(inputs)
    key_list = runner_list.get_cache_key_extras(inputs)

    # sinks_key is at index 14; 1D tensor must hash in O(1) as ((96,), float32),
    # not iterate element-by-element across 96 scalar entries.
    assert key_none[14] is None
    assert key_tensor[14] == ((96,), torch.float32)
    assert key_list[14] == (((96,), torch.float32),)
    assert len({key_none, key_tensor, key_list}) == 3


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


def test_trtllm_gen_runner_internal_head_padding_noncontiguous_out_and_empty_batch() -> (
    None
):
    def fake_native_run(*args):
        out_exec = args[0]
        lse_exec = args[28]
        if out_exec.numel() > 0:
            out_exec.copy_(
                torch.arange(out_exec.shape[-2], dtype=torch.bfloat16)
                .view(1, 1, out_exec.shape[-2], 1)
                .expand_as(out_exec)
            )
        if lse_exec is not None and lse_exec.numel() > 0:
            lse_exec.copy_(
                torch.arange(lse_exec.shape[-1], dtype=torch.float32)
                .view(1, lse_exec.shape[-1])
                .expand_as(lse_exec)
            )

    num_heads = 70
    kv_cache = torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16)
    # Non-contiguous out view (sliced out of a wider buffer) and 3D-backed lse view.
    out_backing = torch.full((2, 2, num_heads + 4, 512), -99.0, dtype=torch.bfloat16)
    out = out_backing[:, :, :num_heads, :]
    assert not out.is_contiguous()
    lse_3d = torch.full((2, 2, num_heads), -99.0, dtype=torch.float32)
    lse_2d = lse_3d.view(4, num_heads)
    runner = _make_mock_trtllm_runner(
        native_run=fake_native_run,
        kv_cache=kv_cache,
        return_lse=True,
        lse=lse_2d,
    )
    query = torch.randn((2, 2, num_heads, 576), dtype=torch.bfloat16)
    block_tables = torch.zeros((2, 2, 128), dtype=torch.int32)
    seq_lens = torch.full((2,), 128, dtype=torch.int32)

    ret = runner.forward([query, block_tables, seq_lens, out])
    assert ret is out
    expected_out = (
        torch.arange(num_heads, dtype=torch.bfloat16)
        .view(1, 1, num_heads, 1)
        .expand_as(out)
    )
    assert torch.equal(out, expected_out)
    # Untouched sentinel columns in backing buffer must stay intact.
    assert torch.equal(
        out_backing[:, :, num_heads:, :],
        torch.full((2, 2, 4, 512), -99.0, dtype=torch.bfloat16),
    )
    expected_lse = (
        torch.arange(num_heads, dtype=torch.float32)
        .view(1, 1, num_heads)
        .expand_as(lse_3d)
    )
    assert torch.equal(lse_3d, expected_lse)

    # Empty batch (batch_size == 0) with padded head count must not crash.
    empty_q = torch.empty((0, 1, num_heads, 576), dtype=torch.bfloat16)
    empty_bt = torch.empty((0, 1, 128), dtype=torch.int32)
    empty_sl = torch.empty((0,), dtype=torch.int32)
    empty_out = torch.empty((0, 1, num_heads, 512), dtype=torch.bfloat16)
    empty_runner = _make_mock_trtllm_runner(
        native_run=fake_native_run, kv_cache=kv_cache, return_lse=False
    )
    assert (
        empty_runner.forward([empty_q, empty_bt, empty_sl, empty_out]).shape
        == empty_out.shape
    )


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
