"""CPU tests for SM120 sparse MLA FP8 prefill runtime query heads (1..128)."""

from __future__ import annotations

import pytest
import torch

import flashinfer.mla._core as mla_core
import flashinfer.mla._sparse_mla_sm120._policy as sm120_policy


def test_sm120_dsv4_functional_api_accepts_runtime_heads_for_fp8_only(
    monkeypatch,
) -> None:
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


def test_sm120_prepared_rejects_sink_aliasing_output_lse_and_workspace(
    monkeypatch,
) -> None:
    """Reject attention sinks overlapping writable output, LSE, or workspace buffers."""
    from types import SimpleNamespace

    import flashinfer.mla._sparse_mla_sm120._execution as sm120_exec
    import flashinfer.mla._sparse_mla_sm120._prepared as sm120_prepared

    executed = 0

    def forbid_execute(*args):
        nonlocal executed
        executed += 1
        raise AssertionError("SM120 execute must not be called on aliased sink")

    fake_plan = SimpleNamespace(
        workspace=[
            ((2, 1, 96, 512), torch.float32, 2 * 1 * 96 * 512 * 4, 16),
            ((2, 1, 96), torch.float32, 2 * 1 * 96 * 4, 16),
            ((2, 96), torch.float32, 2 * 96 * 4, 16),
        ],
        execute=forbid_execute,
    )
    monkeypatch.setattr(sm120_exec, "check_inline_scale_caches", lambda *a, **k: None)
    monkeypatch.setattr(sm120_exec, "resolve_model_type", lambda *a, **k: 2)
    monkeypatch.setattr(sm120_prepared, "_functional_plan", lambda *a, **k: fake_plan)
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda *a, **k: False
    )

    q = torch.zeros((2, 96, 576), dtype=torch.bfloat16)
    cache = torch.zeros((4, 584), dtype=torch.uint8)
    indices = torch.zeros((2, 128), dtype=torch.int32)
    output = torch.zeros((2, 96, 512), dtype=torch.bfloat16)
    lse = torch.zeros((2, 96), dtype=torch.float32)
    workspace = torch.zeros(1024 * 1024, dtype=torch.uint8)

    with pytest.raises(
        ValueError, match="sink must not share overlapping memory with output"
    ):
        sm120_prepared.functional_run(
            q,
            cache,
            indices,
            output,
            workspace,
            1.0,
            sink=output[0, 0, :192].view(torch.float32),
            lse=lse,
        )

    with pytest.raises(
        ValueError, match="sink must not share overlapping memory with lse"
    ):
        sm120_prepared.functional_run(
            q,
            cache,
            indices,
            output,
            workspace,
            1.0,
            sink=lse[0],
            lse=lse,
        )

    with pytest.raises(
        ValueError,
        match="sink must not share overlapping memory with (lse|mid_out|workspace)",
    ):
        sm120_prepared.functional_run(
            q,
            cache,
            indices,
            output,
            workspace,
            1.0,
            sink=workspace[: 96 * 4].view(torch.float32),
            lse=None,
        )

    # Disjoint sink, non-overlapping capacity-LSE tail, and disjoint pitched LSE are accepted.
    ok_calls = 0

    def allow_execute(*args):
        nonlocal ok_calls
        ok_calls += 1

    fake_plan.execute = allow_execute
    lse_cap = torch.zeros((4, 96), dtype=torch.float32)
    sm120_prepared.functional_run(
        q,
        cache,
        indices,
        output,
        workspace,
        1.0,
        sink=lse_cap[2],
        lse=lse_cap,
    )
    pitched_buf = torch.zeros((2, 192), dtype=torch.float32)
    sm120_prepared.functional_run(
        q,
        cache,
        indices,
        output,
        workspace,
        1.0,
        sink=pitched_buf[0, 96:],
        lse=pitched_buf[:, :96],
    )
    assert ok_calls == 2
    assert executed == 0

    # wrapper_run / run_mega must check actual mega quantized output & output_scales against sink.
    mega_exec_calls = 0

    class _FakeMegaMod:
        @staticmethod
        def execute_attention_rope_fp8(*args):
            nonlocal mega_exec_calls
            mega_exec_calls += 1

    monkeypatch.setattr(
        sm120_prepared, "get_sparse_mla_sm120_module", lambda: _FakeMegaMod
    )
    monkeypatch.setattr(sm120_prepared.calibration, "refresh_store", lambda: None)
    monkeypatch.setattr(sm120_prepared, "prefix_scratch", lambda cur, mo, ml: (mo, ml))
    monkeypatch.setattr(
        sm120_prepared,
        "_wrapper_scratch",
        lambda w, cur, mo, ml, dev, cap: (cur, mo, ml),
    )
    monkeypatch.setattr(sm120_prepared, "tuning_enabled", lambda *a, **k: False)
    mega_plan = SimpleNamespace(
        plan=object(),
        epoch=sm120_prepared.calibration._constants_version,
        workspace=(
            ((0,), torch.uint8, 0, 16),
            ((0,), torch.uint8, 0, 16),
            ((2, 96), torch.float32, 2 * 96 * 4, 16),
        ),
        lse=torch.zeros((2, 96), dtype=torch.float32),
    )
    fake_wrapper = SimpleNamespace(
        _kv_cache_format="fp8_dsv41",
        _kv_scale_format="ue8m0_g32",
        _device=torch.device("cpu"),
        _max_num_tokens=None,
        _max_num_heads=None,
        _model_type=5,
        _is_dsv4_nvfp4=False,
        _extra_kv_fp4=False,
        _d_v=512,
        _compute_precision="fp8",
        _prepared_calls={},
    )
    q_mega = torch.zeros((2, 96, 512), dtype=torch.bfloat16)
    positions = torch.zeros((2,), dtype=torch.int32)
    cos_sin = torch.zeros((4, 64), dtype=torch.float32)
    fp8_out = torch.zeros((2, 96, 512), dtype=torch.uint8)
    out_scales = torch.zeros((2, 96, 16), dtype=torch.uint8)
    pref = 0
    impl_id = "auto"
    key_out = (
        pref,
        impl_id,
        tuple(
            sm120_prepared.tensor_signature(x)
            for x in (
                q_mega,
                cache,
                indices,
                q_mega,
                None,
                fp8_out[0, 0, : 96 * 4].view(torch.float32),
                None,
                None,
                None,
                None,
                None,
                None,
            )
        ),
    )
    fake_wrapper._prepared_calls[key_out] = mega_plan
    with pytest.raises(
        ValueError, match="sink must not share overlapping memory with output"
    ):
        sm120_prepared.wrapper_run(
            fake_wrapper,
            q_mega,
            cache,
            indices,
            q_mega,
            1.0,
            attn_sink=fp8_out[0, 0, : 96 * 4].view(torch.float32),
            mega=(positions, cos_sin, fp8_out, out_scales),
        )
    key_sc = (
        pref,
        impl_id,
        tuple(
            sm120_prepared.tensor_signature(x)
            for x in (
                q_mega,
                cache,
                indices,
                q_mega,
                None,
                out_scales.reshape(-1)[: 96 * 4].view(torch.float32),
                None,
                None,
                None,
                None,
                None,
                None,
            )
        ),
    )
    fake_wrapper._prepared_calls[key_sc] = mega_plan
    with pytest.raises(
        ValueError, match="sink must not share overlapping memory with output_scales"
    ):
        sm120_prepared.wrapper_run(
            fake_wrapper,
            q_mega,
            cache,
            indices,
            q_mega,
            1.0,
            attn_sink=out_scales.reshape(-1)[: 96 * 4].view(torch.float32),
            mega=(positions, cos_sin, fp8_out, out_scales),
        )
    assert mega_exec_calls == 0

    # Zero-workspace prefill must ignore unused caller mid_out/mid_lse, and non-zero
    # scratch must only check the active [:need_bytes] prefix against attn_sink.
    scratch_exec_calls = 0

    def allow_scratch_exec(*args):
        nonlocal scratch_exec_calls
        scratch_exec_calls += 1

    oversized_mid = torch.zeros(4096, dtype=torch.uint8)
    unused_mid_sink = oversized_mid[: 96 * 4].view(torch.float32)
    zero_ws_plan = SimpleNamespace(
        plan=object(),
        execute=allow_scratch_exec,
        epoch=sm120_prepared.calibration._constants_version,
        workspace=(
            ((0,), torch.uint8, 0, 16),
            ((0,), torch.uint8, 0, 16),
            ((2, 96), torch.float32, 2 * 96 * 4, 16),
        ),
        lse=torch.zeros((2, 96), dtype=torch.float32),
    )
    key_zero_ws = (
        pref,
        impl_id,
        tuple(
            sm120_prepared.tensor_signature(x)
            for x in (
                q,
                cache,
                indices,
                output,
                None,
                unused_mid_sink,
                None,
                None,
                None,
                None,
                oversized_mid,
                None,
            )
        ),
    )
    fake_wrapper._prepared_calls[key_zero_ws] = zero_ws_plan
    sm120_prepared.wrapper_run(
        fake_wrapper,
        q,
        cache,
        indices,
        output,
        1.0,
        attn_sink=unused_mid_sink,
        mid_out=oversized_mid,
    )
    assert scratch_exec_calls == 1

    # Non-zero active scratch prefix (256 bytes): tail [256:] is disjoint, [:256] rejects.
    active_ws_plan = SimpleNamespace(
        plan=object(),
        execute=allow_scratch_exec,
        epoch=sm120_prepared.calibration._constants_version,
        workspace=(
            ((256,), torch.uint8, 256, 16),
            ((0,), torch.uint8, 0, 16),
            ((2, 96), torch.float32, 2 * 96 * 4, 16),
        ),
        lse=torch.zeros((2, 96), dtype=torch.float32),
    )
    tail_sink = oversized_mid[256 : 256 + 96 * 4].view(torch.float32)
    key_tail = (
        pref,
        impl_id,
        tuple(
            sm120_prepared.tensor_signature(x)
            for x in (
                q,
                cache,
                indices,
                output,
                None,
                tail_sink,
                None,
                None,
                None,
                None,
                oversized_mid,
                None,
            )
        ),
    )
    fake_wrapper._prepared_calls[key_tail] = active_ws_plan
    sm120_prepared.wrapper_run(
        fake_wrapper,
        q,
        cache,
        indices,
        output,
        1.0,
        attn_sink=tail_sink,
        mid_out=oversized_mid,
    )
    assert scratch_exec_calls == 2

    fake_wrapper._prepared_calls[key_zero_ws] = active_ws_plan
    with pytest.raises(
        ValueError, match="sink must not share overlapping memory with mid_out"
    ):
        sm120_prepared.wrapper_run(
            fake_wrapper,
            q,
            cache,
            indices,
            output,
            1.0,
            attn_sink=unused_mid_sink,
            mid_out=oversized_mid,
        )
    assert scratch_exec_calls == 2

    # Disjoint strided/interleaved 2D views at B=100, H=96 must not hit visit-cap false overlap.
    grid = torch.zeros((100, 192), dtype=torch.float32)
    assert not sm120_prepared._tensors_overlap(grid[:, :96], grid[:, 96:])
    assert not sm120_prepared._tensors_overlap(grid[:, 0::2], grid[:, 1::2])
    assert sm120_prepared._tensors_overlap(grid[:, :97], grid[:, 96:])
