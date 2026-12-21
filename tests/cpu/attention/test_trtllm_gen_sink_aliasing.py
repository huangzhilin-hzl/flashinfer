"""CPU tests for trtllm-gen attention sink aliasing validation."""

from __future__ import annotations

import pytest
import torch

import flashinfer.decode as fi_decode
import flashinfer.mla._batch_mla._backends.trtllm_gen_backend as trtllm_mod
import flashinfer.mla._core as mla_core
import flashinfer.prefill as fi_prefill
from flashinfer.mla._batch_mla._backends.trtllm_gen_backend import (
    _BatchMLAPagedAttentionTrtllmGenBackend,
)
from flashinfer.utils import (
    _check_trtllm_gen_output_lse_aliasing,
    _check_trtllm_gen_sink_aliasing,
    _contiguous_range_overlaps_tensor,
    _sink_overlaps_tensor,
    _tensors_share_overlapping_memory,
)


def _make_mock_trtllm_runner(
    *,
    native_run,
    kv_cache: torch.Tensor,
    sinks,
    return_lse: bool,
    lse: torch.Tensor | None = None,
    workspace_buffer: torch.Tensor | None = None,
) -> _BatchMLAPagedAttentionTrtllmGenBackend:
    ws = (
        torch.zeros(16 * 1024 * 1024, dtype=torch.uint8)
        if workspace_buffer is None
        else workspace_buffer
    )
    runner = _BatchMLAPagedAttentionTrtllmGenBackend(ws)
    runner._is_planned = False
    runner._initialize_execution(
        native_run=native_run,
        sm_count=148,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        page_size=kv_cache.shape[-2],
        max_seq_len=128,
        sparse_mla_top_k=0,
        bmm1_scale=1.0,
        bmm2_scale=1.0,
        enable_pdl=False,
        uses_shared_paged_kv_idx=True,
        use_fp16_softmax=None,
    )
    runner.kv_cache = kv_cache
    runner._qk_nope_head_dim = 128
    runner.sinks = sinks
    runner.skip_softmax_threshold_scale_factor = None
    runner._is_var_seq = True
    runner.return_lse = return_lse
    runner.lse = lse
    runner.return_lse_base = "basee"
    runner._multi_ctas_kv_counter_buffer = torch.zeros(4096, dtype=torch.uint8)
    return runner


def test_sink_overlap_helper_exact_views_and_edge_cases() -> None:
    """Verify exact byte-range overlap detection on contiguous, strided, flipped, and DLPack views."""
    buf = torch.zeros((4, 128), dtype=torch.float32)

    # Identical and partial slice overlaps.
    assert _sink_overlaps_tensor(buf[0], buf)
    assert _sink_overlaps_tensor(buf[2, :64], buf[2:])
    assert not _sink_overlaps_tensor(buf[3], buf[:3])

    # Empty tensors and cross-type byte views.
    assert not _sink_overlaps_tensor(buf[0, :0], buf)
    assert not _sink_overlaps_tensor(buf[0], buf[:0])
    byte_view = buf.view(torch.uint8)
    assert _sink_overlaps_tensor(buf[1], byte_view)
    assert _contiguous_range_overlaps_tensor(
        buf[1].data_ptr(), buf[1].data_ptr() + 4, byte_view
    )
    assert not _contiguous_range_overlaps_tensor(
        buf[1].data_ptr(), buf[1].data_ptr(), byte_view
    )

    # Disjoint interleaved columns with intersecting bounding boxes.
    for h in (8, 64, 128):
        grid = torch.zeros((h, 2 * h), dtype=torch.float32)
        assert not _sink_overlaps_tensor(grid[0, 1::2], grid[:, 0::2])
        assert _sink_overlaps_tensor(grid[0, 0::2], grid[:, 0::2])
        assert not _sink_overlaps_tensor(grid[:, 1], grid[:, ::2])
        assert _sink_overlaps_tensor(grid[:, 0], grid[:, ::2])

    big_grid = torch.zeros((512, 256), dtype=torch.float32)
    assert not _sink_overlaps_tensor(big_grid[0, 1::2], big_grid[:, 0::2])
    assert _sink_overlaps_tensor(big_grid[511, 0::2], big_grid[:, 0::2])

    # Negative-stride view (e.g. DLPack/external reversed buffer) sharing buf[1].
    class _NegStrideView:
        def __init__(self, target: torch.Tensor):
            self.device = target.device
            self.shape = (target.numel(),)
            self._ptr = target[-1].data_ptr()
            self._elem = target.element_size()

        def numel(self) -> int:
            return self.shape[0]

        def element_size(self) -> int:
            return self._elem

        def data_ptr(self) -> int:
            return self._ptr

        def stride(self) -> tuple[int, ...]:
            return (-1,)

    neg_view = _NegStrideView(buf[1])
    assert _sink_overlaps_tensor(neg_view, buf)  # type: ignore[arg-type]
    assert not _sink_overlaps_tensor(neg_view, buf[2:])  # type: ignore[arg-type]
    assert _sink_overlaps_tensor(buf[1], neg_view)  # type: ignore[arg-type]
    assert not _sink_overlaps_tensor(buf[2], neg_view)  # type: ignore[arg-type]

    # Independent DLPack wrapper sharing the same virtual address.
    dlpack_sink = torch.from_dlpack(buf[2])
    assert _sink_overlaps_tensor(dlpack_sink, buf)
    with pytest.raises(ValueError, match="sinks and lse must not share overlapping"):
        _check_trtllm_gen_sink_aliasing(dlpack_sink, lse=buf)

    # Workspace aliasing rejection.
    ws = torch.zeros(4096, dtype=torch.uint8)
    ws_sink = ws[:512].view(torch.float32)
    with pytest.raises(
        ValueError, match="sinks and workspace_buffer must not share overlapping"
    ):
        _check_trtllm_gen_sink_aliasing(ws_sink, workspace_buffer=ws)


def test_trtllm_gen_mla_runner_and_wrapper_sink_aliasing() -> None:
    """Reject sinks aliasing lse, out, or workspace_buffer while allowing disjoint slices."""
    num_heads = 128
    kv_cache = torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16)
    q = torch.randn((2, 1, num_heads, 576), dtype=torch.bfloat16)
    bt = torch.zeros((2, 4), dtype=torch.int32)
    sl = torch.full((2,), 128, dtype=torch.int32)
    out = torch.empty((2, 1, num_heads, 512), dtype=torch.bfloat16)
    lse = torch.empty((2, num_heads), dtype=torch.float32)

    launch_calls = 0

    def forbid_launch(*args):
        nonlocal launch_calls
        launch_calls += 1

    # Functional runner: sinks aliasing lse, out, or workspace_buffer.
    runner_lse = _make_mock_trtllm_runner(
        native_run=forbid_launch,
        kv_cache=kv_cache,
        sinks=[lse[0]],
        return_lse=True,
        lse=lse,
    )
    assert runner_lse.get_cache_key_extras([q, bt, sl, out]) is not None
    with pytest.raises(ValueError, match="sinks and lse must not share overlapping"):
        runner_lse.forward([q, bt, sl, out])

    out_alias_sinks = out.view(torch.float32).reshape(-1)[:num_heads]
    runner_out = _make_mock_trtllm_runner(
        native_run=forbid_launch,
        kv_cache=kv_cache,
        sinks=out_alias_sinks,
        return_lse=False,
    )
    with pytest.raises(ValueError, match="sinks and out must not share overlapping"):
        runner_out.forward([q, bt, sl, out])

    ws = torch.zeros(16 * 1024 * 1024, dtype=torch.uint8)
    ws_sinks = ws[: num_heads * 4].view(torch.float32)
    runner_ws = _make_mock_trtllm_runner(
        native_run=forbid_launch,
        kv_cache=kv_cache,
        sinks=ws_sinks,
        return_lse=False,
        workspace_buffer=ws,
    )
    with pytest.raises(
        ValueError, match="sinks and workspace_buffer must not share overlapping"
    ):
        runner_ws.forward([q, bt, sl, out])

    # Disjoint slices and disjoint interleaved columns succeed.
    backing = torch.zeros((3, num_heads), dtype=torch.float32)
    called: list[bool] = []
    runner_disjoint = _make_mock_trtllm_runner(
        native_run=lambda *args: called.append(True),
        kv_cache=kv_cache,
        sinks=backing[2],
        return_lse=True,
        lse=backing[:2],
    )
    runner_disjoint.forward([q, bt, sl, out])
    assert called == [True]

    col_backing = torch.zeros((2, 2 * num_heads), dtype=torch.float32)
    called.clear()
    runner_interleaved = _make_mock_trtllm_runner(
        native_run=lambda *args: called.append(True),
        kv_cache=kv_cache,
        sinks=col_backing[0, 1::2],
        return_lse=True,
        lse=col_backing[:, 0::2],
    )
    runner_interleaved.forward([q, bt, sl, out])
    assert called == [True]

    # Planned wrapper _run() rejects sinks/lse overlap even when return_lse=False.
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
    planned._num_heads = num_heads
    planned._q_data_type = torch.bfloat16
    planned._kv_data_type = torch.bfloat16
    planned._block_tables = bt
    planned._seq_lens = sl
    planned._cum_seq_lens_q = torch.tensor([0, 1, 2], dtype=torch.int32)
    planned._multi_ctas_kv_counter_buffer = torch.zeros(4096, dtype=torch.uint8)
    planned._sparse_mla_top_k = 0
    planned._uses_shared_paged_kv_idx = True
    planned._use_fp16_softmax = None
    planned_q = torch.randn((2, num_heads, 576), dtype=torch.bfloat16)
    planned_kv = torch.zeros((4, 32, 576), dtype=torch.bfloat16)
    planned_out = torch.empty((2, num_heads, 512), dtype=torch.bfloat16)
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
    assert launch_calls == 0


def test_trtllm_gen_staged_3d_lse_and_non_mla_sink_aliasing(monkeypatch) -> None:
    """Catch 3D staged LSE aliasing in MLA and sink/contiguity validation in non-MLA FMHA."""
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

    # Non-flattenable 3D user_lse (backing[:, :2, :]) with sinks = backing[0, 0].
    num_heads = 128
    backing = torch.zeros((2, 3, num_heads), dtype=torch.float32)
    lse_3d = backing[:, :2, :]
    q = torch.randn((2, 2, num_heads, 576), dtype=torch.bfloat16)
    kv = torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16)
    bt = torch.zeros((2, 4), dtype=torch.int32)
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
            sinks=backing[0, 0],
            lse=lse_3d,
            return_lse=True,
            backend="trtllm-gen",
        )
    assert launch_calls == 0

    # Disjoint slice backing[0, 2, :] of the same 3D buffer succeeds.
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
        sinks=backing[0, 2, :],
        lse=lse_3d,
        return_lse=True,
        backend="trtllm-gen",
    )
    assert launch_calls == 1

    # Non-MLA trtllm-gen decode, context prefill, and ragged prefill.
    monkeypatch.setattr(fi_decode, "device_support_pdl", lambda device: False)
    monkeypatch.setattr(fi_decode, "get_device_sm_count", lambda device: 148)
    monkeypatch.setattr(fi_decode, "get_trtllm_gen_fmha_module", lambda: _FakeMod)
    monkeypatch.setattr(fi_prefill, "device_support_pdl", lambda device: False)
    monkeypatch.setattr(fi_prefill, "get_device_sm_count", lambda device: 148)
    monkeypatch.setattr(fi_prefill, "get_trtllm_gen_fmha_module", lambda: _FakeMod)

    non_mla_lse = torch.zeros((4, 8), dtype=torch.float32)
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


def test_trtllm_gen_rejects_strided_out_broadcast_lse_counter_and_remap_alias() -> None:
    """Reject packed-output gaps, broadcast LSE write races, out/lse overlap, and scratch aliases."""
    from flashinfer.utils import (
        _check_trtllm_gen_output_lse_aliasing,
        _has_overlapping_strides,
    )

    num_heads = 128
    kv_cache = torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16)
    q = torch.randn((2, 1, num_heads, 576), dtype=torch.bfloat16)
    bt = torch.zeros((2, 4), dtype=torch.int32)
    sl = torch.full((2,), 128, dtype=torch.int32)
    out = torch.empty((2, 1, num_heads, 512), dtype=torch.bfloat16)

    def forbid_launch(*args):
        raise AssertionError("native launch must not be called")

    # 1. Non-contiguous output with gap containing sinks:
    #    - functional forward() stages into a contiguous, disjoint buffer and
    #      copies back without touching gap_sinks;
    #    - planned _run() rejects non-contiguous out before launch.
    storage = torch.zeros((2, 1, num_heads, 1024), dtype=torch.bfloat16)
    strided_out = storage[..., :512]
    gap_sinks = storage[0, 0, 0, 512:768].view(torch.float32)
    gap_sinks.fill_(1.5)
    staged_calls = 0

    def staged_launch(out_arg, *args):
        nonlocal staged_calls
        staged_calls += 1
        assert out_arg.is_contiguous()
        assert not _sink_overlaps_tensor(gap_sinks, out_arg)
        out_arg.fill_(3.0)

    runner_strided = _make_mock_trtllm_runner(
        native_run=staged_launch,
        kv_cache=kv_cache,
        sinks=gap_sinks,
        return_lse=False,
    )
    ret = runner_strided.forward([q, bt, sl, strided_out])
    assert ret is strided_out
    assert staged_calls == 1
    assert torch.all(strided_out == 3.0)
    assert torch.all(gap_sinks == 1.5)

    runner_planned = _make_mock_trtllm_runner(
        native_run=forbid_launch,
        kv_cache=kv_cache,
        sinks=gap_sinks,
        return_lse=False,
    )
    runner_planned._num_heads = num_heads
    runner_planned._total_q = 2
    runner_planned._q_data_type = torch.bfloat16
    runner_planned._kv_data_type = torch.bfloat16
    with pytest.raises(ValueError, match="out must be contiguous"):
        runner_planned._run(
            query=q.reshape(2, num_heads, 576),
            kv_cache=kv_cache.squeeze(1),
            out=storage[:, 0, :, :512],
            sinks=gap_sinks,
        )

    # 2. Broadcast LSE (stride (0, 1)) must be rejected before launch.
    broadcast_lse = torch.empty((1, num_heads), dtype=torch.float32).expand(
        2, num_heads
    )
    assert _has_overlapping_strides(broadcast_lse)
    runner_bcast = _make_mock_trtllm_runner(
        native_run=forbid_launch,
        kv_cache=kv_cache,
        sinks=None,
        return_lse=True,
        lse=broadcast_lse,
    )
    with pytest.raises(ValueError, match="overlapping, negative, or broadcast strides"):
        runner_bcast.forward([q, bt, sl, out])

    # 3. Cross-aliasing between out and lse must be rejected.
    lse_on_out = out.view(torch.float32).reshape(-1)[: 2 * num_heads].view(2, num_heads)
    with pytest.raises(ValueError, match="out and lse must not share overlapping"):
        _check_trtllm_gen_output_lse_aliasing(out, lse_on_out)

    # 4. Sinks aliasing multi_ctas_kv_counter_buffer or DSv4 remapped_sparse_indices_buffer.
    counter = torch.zeros(4096, dtype=torch.uint8)
    counter_sinks = counter[: num_heads * 4].view(torch.float32)
    with pytest.raises(
        ValueError,
        match="sinks and multi_ctas_kv_counter_buffer must not share overlapping",
    ):
        _check_trtllm_gen_sink_aliasing(
            counter_sinks, multi_ctas_kv_counter_buffer=counter
        )

    remap_buf = torch.zeros((2, 128), dtype=torch.int32)
    remap_sinks = remap_buf[0].view(torch.float32)
    with pytest.raises(
        ValueError,
        match="sinks and remapped_sparse_indices_buffer must not share overlapping",
    ):
        _check_trtllm_gen_sink_aliasing(
            remap_sinks, remapped_sparse_indices_buffer=remap_buf
        )


def test_trtllm_gen_mla_return_lse_false_ignores_unused_aliased_lse(
    monkeypatch,
) -> None:
    """When return_lse=False, unused lse buffer must not trigger sink/output aliasing errors."""
    num_heads = 128
    kv_cache = torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16)
    q = torch.randn((2, 1, num_heads, 576), dtype=torch.bfloat16)
    bt = torch.zeros((2, 4), dtype=torch.int32)
    sl = torch.full((2,), 128, dtype=torch.int32)
    ws = torch.zeros(16 * 1024 * 1024, dtype=torch.uint8)
    unused_lse = torch.zeros((2, num_heads), dtype=torch.float32)

    launch_calls = 0

    class _FakeMod:
        @staticmethod
        def trtllm_paged_attention_decode(*args):
            nonlocal launch_calls
            launch_calls += 1

    monkeypatch.setattr(mla_core, "get_compute_capability", lambda dev: (10, 0))
    monkeypatch.setattr(mla_core, "get_device_sm_count", lambda dev: 148)
    monkeypatch.setattr(mla_core, "device_support_pdl", lambda dev: False)
    monkeypatch.setattr(trtllm_mod, "get_trtllm_gen_fmha_module", lambda: _FakeMod)

    out = mla_core.trtllm_batch_decode_with_kv_cache_mla(
        query=q,
        kv_cache=kv_cache,
        workspace_buffer=ws,
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_tables=bt,
        seq_lens=sl,
        max_seq_len=128,
        sinks=unused_lse[0],
        lse=unused_lse,
        return_lse=False,
        backend="trtllm-gen",
    )
    assert out.shape == (2, 1, num_heads, 512)
    assert launch_calls == 1


def test_trtllm_gen_rejects_non_contiguous_workspace_buffer(monkeypatch) -> None:
    """Reject strided workspace_buffer before native flat scratch writes can hit gaps."""
    non_contig_ws = torch.zeros((4096, 2), dtype=torch.uint8)[:, 0]
    out = torch.empty((2, 1, 128, 512), dtype=torch.bfloat16)
    sinks = torch.zeros((128,), dtype=torch.float32)

    with pytest.raises(
        ValueError, match="workspace_buffer must be contiguous for trtllm-gen backend"
    ):
        _check_trtllm_gen_output_lse_aliasing(out, None, non_contig_ws)
    with pytest.raises(
        ValueError, match="workspace_buffer must be contiguous for trtllm-gen backend"
    ):
        _check_trtllm_gen_sink_aliasing(sinks, workspace_buffer=non_contig_ws)

    monkeypatch.setattr(mla_core, "get_compute_capability", lambda dev: (10, 0))
    monkeypatch.setattr(mla_core, "get_device_sm_count", lambda dev: 148)
    monkeypatch.setattr(mla_core, "device_support_pdl", lambda dev: False)
    with pytest.raises(
        ValueError, match="workspace_buffer must be contiguous for trtllm-gen backend"
    ):
        mla_core.trtllm_batch_decode_with_kv_cache_mla(
            query=torch.randn((2, 1, 128, 576), dtype=torch.bfloat16),
            kv_cache=torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16),
            workspace_buffer=non_contig_ws,
            qk_nope_head_dim=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            block_tables=torch.zeros((2, 4), dtype=torch.int32),
            seq_lens=torch.full((2,), 128, dtype=torch.int32),
            max_seq_len=128,
            backend="trtllm-gen",
        )


def test_large_batch_disjoint_2d_strided_views_no_false_overlap() -> None:
    """Disjoint strided/interleaved 2D views at B=100, H=96 must not hit visit-cap false positives."""
    grid = torch.zeros((100, 192), dtype=torch.float32)
    assert not _tensors_share_overlapping_memory(grid[:, :96], grid[:, 96:])
    assert not _tensors_share_overlapping_memory(grid[:, 0::2], grid[:, 1::2])
    assert _tensors_share_overlapping_memory(grid[:, :97], grid[:, 96:])

    pitched = torch.zeros((100, 200), dtype=torch.float32)
    assert not _tensors_share_overlapping_memory(
        pitched[:, :192:2], pitched[:, 1:192:2]
    )
    assert _tensors_share_overlapping_memory(pitched[:, :192:2], pitched[:, 2:194:2])


def test_cute_only_route_rejects_out_overlapping_staged_3d_lse(monkeypatch) -> None:
    """Reject out/user_lse aliasing even when TRTLLM-GEN is ineligible and CuTe-DSL runs."""
    monkeypatch.setattr(mla_core, "get_compute_capability", lambda dev: (10, 0))
    monkeypatch.setattr(mla_core, "get_device_sm_count", lambda dev: 148)
    monkeypatch.setattr(mla_core, "device_support_pdl", lambda dev: False)

    out = torch.empty((2, 2, 96, 512), dtype=torch.bfloat16)
    backing = out.view(torch.float32).flatten()[: 6 * 96].view(2, 3, 96)
    aliased_lse = backing[:, :2, :]
    with pytest.raises(ValueError, match="out and lse must not share overlapping"):
        mla_core.trtllm_batch_decode_with_kv_cache_mla(
            query=torch.randn((2, 2, 96, 576), dtype=torch.bfloat16),
            kv_cache=torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16),
            workspace_buffer=torch.zeros(16 * 1024 * 1024, dtype=torch.uint8),
            qk_nope_head_dim=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            block_tables=torch.zeros((2, 4), dtype=torch.int32),
            seq_lens=torch.full((2,), 128, dtype=torch.int32),
            max_seq_len=128,
            out=out,
            lse=aliased_lse,
            return_lse=True,
            backend="auto",
        )
