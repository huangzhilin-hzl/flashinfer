"""CPU unit tests for TRTLLM-GEN sparse MLA non-power-of-two query heads (65..127)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

import flashinfer.mla._core as mla_core
from flashinfer.mla._batch_mla._backends.trtllm_gen_backend import (
    _BatchMLAPagedAttentionTrtllmGenBackend,
    _get_sparse_mla_multi_tile_size_q,
    _resolve_trtllm_gen_sparse_mla_padded_heads_with_bytes,
    _trtllm_gen_mla_incompatibility_reason,
    _trtllm_gen_mla_lse_workspace_bytes,
    _trtllm_gen_mla_required_workspace_bytes,
    _trtllm_gen_mla_split_kv_scratch_bytes,
    _trtllm_gen_sparse_mla_min_padded_heads,
    _trtllm_gen_sparse_mla_padded_heads,
    _trtllm_gen_usable_workspace_bytes,
    _workspace_disjoint_from_tensors,
)
from flashinfer.mla._core import _trtllm_gen_mla_max_supported_batch
from flashinfer.mla._utils import _has_overlapping_strides, _normalize_optional_mla_sink


class TestSparseMlaCompatibilityAndMultiTile:
    @pytest.mark.parametrize("num_heads", [65, 70, 72, 80, 95, 96, 97, 112, 120, 127])
    def test_dense_rejected_and_sparse_accepted_in_65_to_127(
        self, num_heads: int
    ) -> None:
        dense_reason = _trtllm_gen_mla_incompatibility_reason(
            num_heads, block_size=32, sparse_mla_top_k=0
        )
        assert dense_reason is not None and "64 < num_heads_q < 128" in dense_reason

        for kv_lora_rank, qk_rope_head_dim in ((512, 64), (512, 0)):
            for dtype in (torch.bfloat16, torch.float8_e4m3fn):
                sparse_reason = _trtllm_gen_mla_incompatibility_reason(
                    num_heads,
                    block_size=32,
                    sparse_mla_top_k=2048,
                    kv_lora_rank=kv_lora_rank,
                    qk_rope_head_dim=qk_rope_head_dim,
                    q_dtype=dtype,
                    kv_dtype=dtype,
                )
                assert sparse_reason is None

    def test_sparse_dimension_and_dtype_guards(self) -> None:
        assert (
            _trtllm_gen_mla_incompatibility_reason(
                96,
                block_size=32,
                sparse_mla_top_k=2048,
                kv_lora_rank=256,
                qk_rope_head_dim=64,
            )
            is not None
        )
        assert (
            _trtllm_gen_mla_incompatibility_reason(
                96,
                block_size=32,
                sparse_mla_top_k=2048,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                q_dtype=torch.bfloat16,
                kv_dtype=torch.float8_e4m3fn,
            )
            is not None
        )
        assert (
            _trtllm_gen_mla_incompatibility_reason(
                96,
                block_size=32,
                sparse_mla_top_k=2048,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                q_dtype=torch.float16,
                kv_dtype=torch.float16,
            )
            is not None
        )

    def test_multi_tile_q_only_enables_96_heads(self) -> None:
        for h in range(1, 129):
            expected = 32 if h == 96 else 0
            assert _get_sparse_mla_multi_tile_size_q(h) == expected

    def test_min_padded_heads_matches_supported_widths(self) -> None:
        for h in range(65, 97):
            assert _trtllm_gen_sparse_mla_min_padded_heads(h, 2048) == 96
        for h in range(97, 128):
            assert _trtllm_gen_sparse_mla_min_padded_heads(h, 2048) == 128
        for h in (1, 16, 64, 128):
            assert _trtllm_gen_sparse_mla_min_padded_heads(h, 2048) == h
        assert _trtllm_gen_sparse_mla_min_padded_heads(96, 0) == 96


class TestHybridRoutingCrossoversAndWorkspaceFallback:
    @pytest.mark.parametrize(
        "num_heads,num_tokens,sm_count,expected",
        [
            # General D576 crossover: threshold_mul = 16
            (96, 1, 148, 96),
            (96, 9, 148, 96),  # 9 * 16 = 144 <= 148
            (96, 10, 148, 128),  # 10 * 16 = 160 > 148
            (70, 9, 148, 96),
            (70, 10, 148, 128),
            (97, 1, 148, 128),
            (127, 1, 148, 128),
            # Unknown sm_count preserves narrow width for <= 96
            (96, 64, 0, 96),
            (70, 64, 0, 96),
            (97, 64, 0, 128),
        ],
    )
    def test_general_d576_crossover(
        self, num_heads: int, num_tokens: int, sm_count: int, expected: int
    ) -> None:
        assert (
            _trtllm_gen_sparse_mla_padded_heads(
                num_heads,
                2048,
                num_tokens=num_tokens,
                sm_count=sm_count,
                qk_rope_head_dim=64,
                q_dtype=torch.bfloat16,
                max_seq_len=8192,
            )
            == expected
        )

    @pytest.mark.parametrize(
        "effective_kv,b_keep96,b_pad128",
        [
            (512, 9, 10),  # effective_kv <= 512 -> general mul=16
            (768, 8, 9),  # splits=3 -> mul=18 -> 148 // 18 = 8
            (1024, 6, 7),  # splits=4 -> mul=24 -> 148 // 24 = 6
            (2048, 3, 4),  # splits=8 -> mul=48 -> 148 // 48 = 3
        ],
    )
    def test_bf16_d512_split_v_crossover(
        self, effective_kv: int, b_keep96: int, b_pad128: int
    ) -> None:
        assert (
            _trtllm_gen_sparse_mla_padded_heads(
                96,
                2048,
                num_tokens=b_keep96,
                sm_count=148,
                qk_rope_head_dim=0,
                q_dtype=torch.bfloat16,
                max_seq_len=effective_kv,
            )
            == 96
        )
        assert (
            _trtllm_gen_sparse_mla_padded_heads(
                96,
                2048,
                num_tokens=b_pad128,
                sm_count=148,
                qk_rope_head_dim=0,
                q_dtype=torch.bfloat16,
                max_seq_len=effective_kv,
            )
            == 128
        )
        # FP8 D512 uses general threshold_mul=16 (no BF16 full-V512 penalty)
        assert (
            _trtllm_gen_sparse_mla_padded_heads(
                96,
                2048,
                num_tokens=9,
                sm_count=148,
                qk_rope_head_dim=0,
                q_dtype=torch.float8_e4m3fn,
                max_seq_len=effective_kv,
            )
            == 96
        )

    def test_workspace_upper_bound_fast_path_and_tight_fallback(self) -> None:
        sm_count = 148
        batch_size = 16
        req_96 = _trtllm_gen_mla_required_workspace_bytes(
            batch_size=batch_size,
            q_len=1,
            padded_heads=96,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            page_size=32,
            max_seq_len=2048,
            sparse_mla_top_k=2048,
            sm_count=sm_count,
            lse_requested=True,
        )
        req_128 = _trtllm_gen_mla_required_workspace_bytes(
            batch_size=batch_size,
            q_len=1,
            padded_heads=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            page_size=32,
            max_seq_len=2048,
            sparse_mla_top_k=2048,
            sm_count=sm_count,
            lse_requested=True,
        )
        assert req_96 < req_128

        # Large workspace takes O(1) upper-bound fast path -> 128
        h_big, bytes_big = _resolve_trtllm_gen_sparse_mla_padded_heads_with_bytes(
            96,
            2048,
            usable_workspace_bytes=128 * 1024 * 1024,
            batch_size=batch_size,
            q_len=1,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            page_size=32,
            max_seq_len=2048,
            sm_count=sm_count,
            lse_requested=True,
        )
        assert h_big == 128
        assert bytes_big >= req_128

        # Tight workspace between req_96 and req_128 degrades 128 -> 96
        for h_in in (70, 95, 96):
            h_tight, bytes_tight = (
                _resolve_trtllm_gen_sparse_mla_padded_heads_with_bytes(
                    h_in,
                    2048,
                    usable_workspace_bytes=req_96,
                    batch_size=batch_size,
                    q_len=1,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    page_size=32,
                    max_seq_len=2048,
                    sm_count=sm_count,
                    lse_requested=True,
                )
            )
            assert h_tight == 96
            assert bytes_tight == req_96

    def test_max_supported_batch_tracks_lse_and_split_kv_workspace(self) -> None:
        ws_64mb = 64 * 1024 * 1024
        cap = _trtllm_gen_mla_max_supported_batch(
            workspace_bytes=ws_64mb,
            q_len=1,
            num_heads=96,
            sparse_mla_top_k=2048,
            lse_requested=True,
            max_seq_len=2048,
            sm_count=148,
        )
        assert 1 <= cap < 8192
        _, req_at_cap = _resolve_trtllm_gen_sparse_mla_padded_heads_with_bytes(
            96,
            2048,
            usable_workspace_bytes=ws_64mb,
            batch_size=cap,
            q_len=1,
            max_seq_len=2048,
            sm_count=148,
            lse_requested=True,
        )
        assert req_at_cap <= ws_64mb
        assert (
            _trtllm_gen_mla_max_supported_batch(
                workspace_bytes=ws_64mb,
                q_len=1,
                num_heads=96,
                sparse_mla_top_k=2048,
                lse_requested=False,
            )
            == 8192
        )


class TestRunnerDispatchAndInputHelpers:
    def test_overlapping_strides_and_workspace_disjointness(self) -> None:
        base = torch.zeros((4, 8), dtype=torch.float32)
        assert not _has_overlapping_strides(base)
        assert not _has_overlapping_strides(base[:, ::2])
        assert _has_overlapping_strides(base[:1, :].expand(4, 8))
        assert _has_overlapping_strides(base.as_strided((4, 4), (1, 1)))

        ws = torch.zeros(1024, dtype=torch.uint8)
        other = torch.zeros(1024, dtype=torch.uint8)
        assert _workspace_disjoint_from_tensors(ws, other, None)
        assert not _workspace_disjoint_from_tensors(ws, ws[64:128])
        assert _trtllm_gen_usable_workspace_bytes(ws) <= 1024

    def test_sink_normalization(self) -> None:
        s = torch.zeros(96, dtype=torch.float32)
        assert _normalize_optional_mla_sink(None, "trtllm-gen") is None
        assert _normalize_optional_mla_sink(s, "trtllm-gen") is s
        assert _normalize_optional_mla_sink([s], "trtllm-gen") is s
        with pytest.raises(ValueError):
            _normalize_optional_mla_sink([s, s], "trtllm-gen")
        with pytest.raises(TypeError):
            _normalize_optional_mla_sink("bad", "trtllm-gen")  # type: ignore[arg-type]

    def test_functional_runner_padding_and_empty_batch_on_cpu_mock(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple] = []

        def fake_native_run(*args):
            out, _, q = args[0], args[1], args[2]
            lse = args[28]
            sinks = args[22]
            calls.append(
                (
                    tuple(q.shape),
                    tuple(out.shape),
                    None if lse is None else tuple(lse.shape),
                    None if sinks is None else tuple(sinks.shape),
                )
            )
            out.fill_(1.5)
            if lse is not None:
                lse.fill_(2.25)

        fake_mod = SimpleNamespace(trtllm_paged_attention_decode=fake_native_run)
        monkeypatch.setattr(
            "flashinfer.mla._batch_mla._backends.trtllm_gen_backend.get_trtllm_gen_fmha_module",
            lambda: fake_mod,
        )

        kv = torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16)
        ws = torch.zeros(16 * 1024 * 1024, dtype=torch.uint8)
        runner = _BatchMLAPagedAttentionTrtllmGenBackend.from_functional(
            kv_cache=kv,
            workspace_buffer=ws,
            sm_count=148,
            qk_nope_head_dim=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            max_seq_len=128,
            sparse_mla_top_k=128,
            bmm1_scale=1.0 / math.sqrt(192.0),
            bmm2_scale=1.0,
            sinks=torch.ones(70, dtype=torch.float32),
            skip_softmax_threshold_scale_factor=None,
            enable_pdl=False,
            is_var_seq=False,
            uses_shared_paged_kv_idx=True,
            return_lse=True,
            lse=torch.empty((2, 70), dtype=torch.float32),
            return_lse_base="basee",
        )
        q = torch.ones((2, 1, 70, 576), dtype=torch.bfloat16)
        bt = torch.zeros((2, 1, 128), dtype=torch.int32)
        sl = torch.full((2,), 128, dtype=torch.int32)
        out = torch.empty((2, 1, 70, 512), dtype=torch.bfloat16)
        ret = runner([q, bt, sl, out], tactic=-1)
        assert ret is out
        assert calls == [((2, 96, 576), (2, 1, 96, 512), (2, 96), (96,))]
        assert torch.all(out == 1.5)
        assert runner.lse is not None and torch.all(runner.lse == 2.25)

        # Empty batch exits cleanly without invoking native kernel
        calls.clear()
        q0 = torch.empty((0, 1, 70, 576), dtype=torch.bfloat16)
        bt0 = torch.empty((0, 1, 128), dtype=torch.int32)
        sl0 = torch.empty((0,), dtype=torch.int32)
        out0 = torch.empty((0, 1, 70, 512), dtype=torch.bfloat16)
        runner.lse = torch.empty((0, 70), dtype=torch.float32)
        ret0 = runner([q0, bt0, sl0, out0], tactic=-1)
        assert ret0 is out0
        assert calls == []

    def test_lse_workspace_and_split_kv_scratch_invariants(self) -> None:
        assert (
            _trtllm_gen_mla_lse_workspace_bytes(1, 96, 1) == 8 * 96 * 256 + 1024 * 1024
        )
        assert (
            _trtllm_gen_mla_split_kv_scratch_bytes(
                batch_size=0,
                q_len=1,
                padded_heads=96,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                page_size=32,
                max_seq_len=2048,
                sparse_mla_top_k=2048,
                sm_count=148,
            )
            == 0
        )
        # B > sm_count disables multi-CTA KV split -> 0 split-KV scratch
        assert (
            _trtllm_gen_mla_split_kv_scratch_bytes(
                batch_size=200,
                q_len=1,
                padded_heads=128,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                page_size=32,
                max_seq_len=2048,
                sparse_mla_top_k=2048,
                sm_count=148,
            )
            == 0
        )


def test_trtllm_gen_workspace_tail_aliasing_cross_output_kv_align_and_nested_profile() -> (
    None
):
    """Regression coverage for workspace/input aliasing, out/lse overlap, KV alignment, and nested profiling."""
    from flashinfer.autotuner.autotuner import _profile_measurement_scope
    from flashinfer.mla._batch_mla._backends.trtllm_gen_backend import (
        _BatchMLAPagedAttentionTrtllmGenBackend,
    )

    ws = torch.zeros(16 << 20, dtype=torch.uint8)
    kv = torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16)
    q = torch.randn((1, 1, 70, 576), dtype=torch.bfloat16)
    sl = torch.full((1,), 128, dtype=torch.int32)
    out = torch.empty((1, 1, 70, 512), dtype=torch.bfloat16)

    def make_runner(native_run, *, lse=None, return_lse=False, kv_cache=kv):
        r = _BatchMLAPagedAttentionTrtllmGenBackend(ws)
        r._is_planned = False
        r._initialize_execution(
            native_run=native_run,
            sm_count=148,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            page_size=32,
            max_seq_len=128,
            sparse_mla_top_k=128,
            bmm1_scale=1.0,
            bmm2_scale=1.0,
            enable_pdl=False,
            uses_shared_paged_kv_idx=True,
            use_fp16_softmax=None,
        )
        r.kv_cache = kv_cache
        r._qk_nope_head_dim = 128
        r.sinks = None
        r.skip_softmax_threshold_scale_factor = None
        r._is_var_seq = True
        r.return_lse = return_lse
        r.lse = lse
        r.return_lse_base = "basee"
        r._multi_ctas_kv_counter_buffer = torch.zeros(4096, dtype=torch.uint8)
        return r

    def forbid(*args):
        raise AssertionError("native launch must not execute")

    # 1. block_tables carved out of workspace tail must be rejected.
    bt_in_ws = ws[-208896:-208384].view(torch.int32).view(1, 1, 128)
    with pytest.raises(
        ValueError, match="workspace_buffer and block_tables must not share overlapping"
    ):
        make_runner(forbid).forward([q, bt_in_ws, sl, out])

    # 2. Cross-aliasing between out and lse must be rejected.
    bt = torch.zeros((1, 1, 128), dtype=torch.int32)
    lse_on_out = out.view(torch.float32).reshape(-1)[:70].view(1, 70)
    with pytest.raises(ValueError, match="out and lse must not share overlapping"):
        make_runner(forbid, lse=lse_on_out, return_lse=True).forward([q, bt, sl, out])

    # 3. Misaligned kv_cache base pointer must be rejected for TMA.
    kv_backing = torch.zeros(4 * 32 * 576 + 8, dtype=torch.bfloat16)
    misaligned_kv = kv_backing[1 : 1 + 4 * 32 * 576].view(4, 1, 32, 576)
    assert misaligned_kv.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="kv_cache must be 16-byte aligned"):
        make_runner(forbid, kv_cache=misaligned_kv).forward([q, bt, sl, out])

    # 4. Nested real invocation inside another runner's profiling scope writes caller LSE.
    caller_lse = torch.full((1, 70), -99.0, dtype=torch.float32)

    def write_lse(*args):
        lse_arg = args[28]
        assert lse_arg is not None
        lse_arg.fill_(2.25)

    nested_runner = make_runner(write_lse, lse=caller_lse, return_lse=True)
    with _profile_measurement_scope():
        nested_runner.forward([q, bt, sl, out])
    torch.testing.assert_close(
        caller_lse, torch.full_like(caller_lse, 2.25), rtol=0, atol=0
    )

    # 5. do_preparation=True is a safe no-op even on an oversized batch for tight workspace.
    tight_runner = make_runner(forbid)
    big_q = torch.randn((64, 1, 96, 576), dtype=torch.bfloat16)
    big_bt = torch.zeros((64, 1, 128), dtype=torch.int32)
    big_sl = torch.full((64,), 128, dtype=torch.int32)
    big_out = torch.empty((64, 1, 96, 512), dtype=torch.bfloat16)
    assert (
        tight_runner.forward([big_q, big_bt, big_sl, big_out], do_preparation=True)
        is big_out
    )

    # 6. Raw tensor bmm1_scale / bmm2_scale inside workspace_buffer must be rejected before lowering.
    ws_bmm = torch.zeros(16 * 1024 * 1024, dtype=torch.uint8)
    aliased_scale = ws_bmm[-4:].view(torch.float32)
    with pytest.raises(
        ValueError, match="workspace_buffer and bmm1_scale must not share overlapping"
    ):
        _BatchMLAPagedAttentionTrtllmGenBackend.from_functional(
            kv_cache=kv,
            workspace_buffer=ws_bmm,
            sm_count=148,
            qk_nope_head_dim=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            max_seq_len=128,
            sparse_mla_top_k=128,
            bmm1_scale=aliased_scale,
            bmm2_scale=1.0,
            sinks=None,
            skip_softmax_threshold_scale_factor=None,
            enable_pdl=False,
            is_var_seq=False,
            uses_shared_paged_kv_idx=True,
            return_lse=False,
            lse=None,
            return_lse_base="basee",
        )
    with pytest.raises(
        ValueError, match="workspace_buffer and bmm2_scale must not share overlapping"
    ):
        _BatchMLAPagedAttentionTrtllmGenBackend.from_functional(
            kv_cache=kv,
            workspace_buffer=ws_bmm,
            sm_count=148,
            qk_nope_head_dim=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            max_seq_len=128,
            sparse_mla_top_k=128,
            bmm1_scale=1.0,
            bmm2_scale=aliased_scale,
            sinks=None,
            skip_softmax_threshold_scale_factor=None,
            enable_pdl=False,
            is_var_seq=False,
            uses_shared_paged_kv_idx=True,
            return_lse=False,
            lse=None,
            return_lse_base="basee",
        )


def test_strided_sparse_topk_lens_aliasing_workspace_rejected_before_reshape(
    monkeypatch,
) -> None:
    """Strided sparse_mla_top_k_lens inside workspace_buffer must fail before .contiguous()/.reshape copies it."""
    monkeypatch.setattr(mla_core, "get_compute_capability", lambda dev: (10, 0))
    monkeypatch.setattr(mla_core, "get_device_sm_count", lambda dev: 148)
    monkeypatch.setattr(mla_core, "device_support_pdl", lambda dev: False)

    ws = torch.zeros(16 * 1024 * 1024, dtype=torch.uint8)
    # 4 int32 elements for B=2, Q=2 with stride 2 (cannot be reshaped without copying).
    strided_lens = ws.view(torch.int32)[-8::2]
    strided_lens.fill_(64)

    with pytest.raises(
        ValueError,
        match="workspace_buffer and sparse_mla_top_k_lens must not share overlapping",
    ):
        mla_core.trtllm_batch_decode_with_kv_cache_mla(
            query=torch.randn((2, 2, 96, 512), dtype=torch.bfloat16),
            kv_cache=torch.zeros((4, 1, 32, 512), dtype=torch.bfloat16),
            workspace_buffer=ws,
            qk_nope_head_dim=128,
            kv_lora_rank=512,
            qk_rope_head_dim=0,
            block_tables=torch.zeros((2, 2, 128), dtype=torch.int32),
            seq_lens=torch.full((2,), 128, dtype=torch.int32),
            max_seq_len=128,
            sparse_mla_top_k=128,
            sparse_mla_top_k_lens=strided_lens,
            backend="trtllm-gen",
        )

    # Ragged path must also reject strided sparse_mla_top_k_lens aliasing workspace_buffer.
    with pytest.raises(
        ValueError,
        match="workspace_buffer and sparse_mla_top_k_lens must not share overlapping",
    ):
        mla_core.trtllm_batch_decode_with_kv_cache_mla(
            query=torch.randn((4, 96, 512), dtype=torch.bfloat16),
            kv_cache=torch.zeros((4, 1, 32, 512), dtype=torch.bfloat16),
            workspace_buffer=ws,
            qk_nope_head_dim=128,
            kv_lora_rank=512,
            qk_rope_head_dim=0,
            block_tables=torch.zeros((4, 128), dtype=torch.int32),
            seq_lens=torch.full((2,), 128, dtype=torch.int32),
            max_seq_len=128,
            cum_seq_lens_q=torch.tensor([0, 2, 4], dtype=torch.int32),
            max_q_len=2,
            sparse_mla_top_k=128,
            sparse_mla_top_k_lens=strided_lens,
            backend="trtllm-gen",
        )


def test_auto_dispatch_allows_staged_3d_lse_for_cute_dsl_when_trtllm_ineligible(
    monkeypatch,
) -> None:
    """Dense B=2, Q=2, H=96 with sliced 3D lse stages contiguous lse and must remain cute-dsl eligible."""
    monkeypatch.setattr(mla_core, "get_compute_capability", lambda dev: (10, 0))
    monkeypatch.setattr(mla_core, "get_device_sm_count", lambda dev: 148)
    monkeypatch.setattr(mla_core, "device_support_pdl", lambda dev: False)
    monkeypatch.setattr(
        mla_core, "_cute_dsl_incompatibility_reason", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(mla_core, "_cake_mla_auto_batch_ranges", lambda *a, **k: ())
    monkeypatch.setattr(mla_core, "_build_mla_decode_tuning_config", lambda **kw: None)

    recorded_lse: list[torch.Tensor] = []

    class _FakeCuteRunner:
        @classmethod
        def from_functional(cls, **kwargs):
            inst = cls()
            inst._lse = kwargs["lse"]
            return inst

        def __call__(self, inputs, tactic=-1):
            assert self._lse is not None
            assert self._lse.is_contiguous()
            recorded_lse.append(self._lse)
            inputs[3].fill_(7.0)
            self._lse.fill_(3.25)

    class _FakeTuner:
        is_tuning_mode = False

        @staticmethod
        def choose_one(custom_op, runners, tuning_config, inputs):
            assert len(runners) == 1
            return runners[0], 0

    monkeypatch.setattr(
        mla_core,
        "_BatchMLAPagedAttentionCuteDslMonolithicBackend",
        _FakeCuteRunner,
    )
    monkeypatch.setattr(mla_core.AutoTuner, "get", staticmethod(lambda: _FakeTuner()))

    lse_backing = torch.full((2, 3, 96), -7.0, dtype=torch.float32)
    user_lse = lse_backing[:, :2, :]
    assert not user_lse.is_contiguous()

    out, ret_lse = mla_core.trtllm_batch_decode_with_kv_cache_mla(
        query=torch.randn((2, 2, 96, 576), dtype=torch.bfloat16),
        kv_cache=torch.zeros((4, 1, 32, 576), dtype=torch.bfloat16),
        workspace_buffer=torch.zeros(16 * 1024 * 1024, dtype=torch.uint8),
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_tables=torch.zeros((2, 4), dtype=torch.int32),
        seq_lens=torch.full((2,), 128, dtype=torch.int32),
        max_seq_len=128,
        lse=user_lse,
        return_lse=True,
        backend="auto",
    )
    assert out.shape == (2, 2, 96, 512)
    assert ret_lse is user_lse
    assert len(recorded_lse) == 1
    assert torch.all(out == 7.0)
    assert torch.all(user_lse == 3.25)
    assert torch.all(lse_backing[:, 2, :] == -7.0)

    # Overlapping out and sliced 3D lse on the same CuTe-only route must be rejected.
    aliased_out = torch.empty((2, 2, 96, 512), dtype=torch.bfloat16)
    aliased_lse = (
        aliased_out.view(torch.float32).flatten()[: 6 * 96].view(2, 3, 96)[:, :2, :]
    )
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
            out=aliased_out,
            lse=aliased_lse,
            return_lse=True,
            backend="auto",
        )
