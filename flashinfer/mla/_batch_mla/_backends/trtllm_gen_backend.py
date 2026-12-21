"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
"""

from __future__ import annotations

import functools
import math
import os
from typing import Callable, ClassVar, List, Literal, Optional, Union
import torch

from flashinfer.autotuner import TunableRunner, is_in_profile_measurement
from flashinfer.jit import gen_trtllm_gen_fmha_module, setup_cubin_loader
from flashinfer.utils import (
    _check_block_tables_shape,
    _check_trtllm_gen_output_lse_aliasing,
    _check_trtllm_gen_sink_aliasing,
    _get_trtllm_gen_multi_ctas_kv_counter_buffer,
    _get_trtllm_gen_workspace_counter_buffer,
    _tensors_share_overlapping_memory,
    check_shape_dtype_device,
    device_support_pdl,
    get_compute_capability,
    get_device_sm_count,
    get_trtllm_gen_multi_ctas_kv_counter_bytes,
    log2e,
)

from ..._utils import (
    _has_overlapping_strides,
    _normalize_optional_mla_sink,
    _round_to_seq_len_bucket,
    _check_mla_query_kv_shape,
    _check_mla_dense_page_table_shape,
)
from .._contracts import _resolve_structural_mla_input
from .._planning import _MLAPlanArguments, _audit_plan_from_wrapper_arguments
from ._capabilities import (
    _BackendPlanUnsupportedError,
    MLAPlanCapabilities,
    plan_capability_rejection_reason,
)

_SUPPORTED_MLA_DIMENSIONS = frozenset({(512, 64), (256, 64)})
_SUPPORTED_SPARSE_MLA_DIMENSIONS = frozenset({(512, 64), (512, 0)})
_TRTLLM_GEN_SOFTMAX_STATS_GUARD_BYTES = 1 * 1024 * 1024


def _trtllm_gen_mla_lse_workspace_bytes(
    batch_size: int, padded_heads: int, q_len: int
) -> int:
    """Softmax-stats workspace reservation matching trtllm_fmha_kernel_launcher.cu."""
    q_rounded = ((q_len + 255) // 256) * 256
    return (
        8 * padded_heads * batch_size * q_rounded
        + _TRTLLM_GEN_SOFTMAX_STATS_GUARD_BYTES
    )


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _up_power_of_two(x: int) -> int:
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()


def _get_sparse_mla_multi_tile_size_q(num_heads_q: int) -> int:
    if 64 < num_heads_q < 128 and num_heads_q % 32 == 0:
        return 32
    return 0


def _get_padded_mla_tile_size_q(num_heads_q: int) -> int:
    if num_heads_q >= 128 or (
        num_heads_q >= 8 and (num_heads_q & (num_heads_q - 1)) == 0
    ):
        return 0
    if num_heads_q > 64:
        return 0
    return max(8, _up_power_of_two(num_heads_q))


def _trtllm_gen_mla_split_kv_scratch_bytes(
    *,
    batch_size: int,
    q_len: int,
    padded_heads: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    page_size: int,
    max_seq_len: int,
    sparse_mla_top_k: int,
    sm_count: int,
    q_dtype: torch.dtype = torch.bfloat16,
    kv_dtype: torch.dtype = torch.bfloat16,
    out_dtype: torch.dtype = torch.bfloat16,
) -> int:
    """Split-KV GMEM reduction scratch bytes matching fmhaKernels.cuh."""
    if (
        batch_size <= 0
        or q_len <= 0
        or padded_heads <= 0
        or kv_lora_rank <= 0
        or max_seq_len <= 0
        or sm_count <= 0
    ):
        return 0

    head_dim_v = kv_lora_rank
    head_dim_qk = kv_lora_rank + qk_rope_head_dim
    is_sparse = sparse_mla_top_k > 0
    is_dsv3_min_latency = (
        batch_size == 1
        and 1 <= q_len <= 16
        and head_dim_qk == 576
        and head_dim_v == 512
    )
    use_tile_size_kv_64 = os.environ.get("TRTLLM_GEN_ENABLE_TILE_SIZE_KV64") == "1"
    uses_supported_grouped_dtypes = (
        q_dtype == torch.bfloat16
        and kv_dtype == torch.bfloat16
        and out_dtype == torch.bfloat16
    ) or (
        q_dtype == torch.float8_e4m3fn
        and kv_dtype == torch.float8_e4m3fn
        and out_dtype == torch.bfloat16
    )

    multi_ctas_kv_enabled = True
    head_dim_per_cta_v = head_dim_v
    tile_size_kv = 128
    tile_size_q = 128
    uses_2cta_mma = False
    groups_tokens_heads_q = False

    num_ctas_x = 0
    num_ctas_y = 0
    num_ctas_z = 0
    for _ in range(4):
        uses_grouped = (
            not is_sparse
            and q_len > 1
            and padded_heads in (8, 16, 32)
            and 1 <= batch_size <= 16
            and page_size == 32
            and head_dim_qk == 576
            and head_dim_v == 512
            and uses_supported_grouped_dtypes
        )
        if uses_grouped:
            tile_size_q = 64
            tile_size_kv = 128
            groups_tokens_heads_q = True
            uses_2cta_mma = False
            grouped_rows = q_len * padded_heads
            base_grouped_ctas = batch_size * _ceil_div(grouped_rows, 64)
            if base_grouped_ctas <= 1:
                head_dim_per_cta_v = 128
            elif base_grouped_ctas <= 4:
                head_dim_per_cta_v = 256
            else:
                head_dim_per_cta_v = 512
            head_dim_per_cta_v = min(head_dim_per_cta_v, head_dim_v)
        else:
            groups_tokens_heads_q = False
            if is_sparse:
                multi_tile_q = _get_sparse_mla_multi_tile_size_q(padded_heads)
                if multi_tile_q != 0:
                    tile_size_q = multi_tile_q
                    tile_size_kv = 128
                elif padded_heads <= 32:
                    tile_size_kv = 128
                    full_tile_q = padded_heads
                    half_tile_q = full_tile_q // 2
                    effective_seq_len_kv = min(max_seq_len, sparse_mla_top_k)
                    max_num_ctas_kv_h = _ceil_div(effective_seq_len_kv, tile_size_kv)
                    use_half = (
                        half_tile_q >= 8
                        and batch_size * max_num_ctas_kv_h <= sm_count // 8
                        and q_len <= 16
                    )
                    tile_size_q = half_tile_q if use_half else full_tile_q
                    padded_tile_q = _get_padded_mla_tile_size_q(padded_heads)
                    if padded_tile_q != 0:
                        tile_size_q = padded_tile_q
                else:
                    tile_size_q = 64
                    tile_size_kv = 128
                    num_ctas_per_token = padded_heads // 64
                    use_2cta = padded_heads == 128 and (
                        q_len > 1 or batch_size * num_ctas_per_token * 8 > sm_count
                    )
                    if use_2cta:
                        uses_2cta_mma = True
                        head_dim_per_cta_v = 256
                    padded_tile_q = _get_padded_mla_tile_size_q(padded_heads)
                    if padded_tile_q != 0:
                        tile_size_q = padded_tile_q
            else:
                padded_tile_q = _get_padded_mla_tile_size_q(padded_heads)
                if padded_tile_q != 0:
                    use_swaps = padded_tile_q <= 32
                elif padded_heads <= 32:
                    use_swaps = True
                else:
                    max_ctas_kv_sw = _ceil_div(max_seq_len, 256)
                    num_ctas_sw = batch_size * q_len * _ceil_div(padded_heads, 16)
                    splits_sw = min(max_ctas_kv_sw, max(1, sm_count // num_ctas_sw))
                    seq_len_per_cta_kv = _ceil_div(max_seq_len, splits_sw)
                    use_swaps = seq_len_per_cta_kv <= 1024 and num_ctas_sw <= sm_count
                if use_swaps:
                    tile_size_q = (
                        padded_tile_q
                        if padded_tile_q != 0
                        else (8 if padded_heads <= 8 else 16)
                    )
                else:
                    tile_size_q = 64
                    if padded_heads == 128:
                        uses_2cta_mma = True
                        head_dim_per_cta_v = 256

        select_new_kernel = False
        if q_len > 1:
            if not groups_tokens_heads_q:
                num_ctas_per_seq_q = q_len
            else:
                num_tokens_per_cta_q = max(1, tile_size_q // padded_heads)
                num_ctas_per_seq_q = _ceil_div(q_len, num_tokens_per_cta_q)
        else:
            num_ctas_per_seq_q = _ceil_div(q_len, tile_size_q)

        num_heads_per_cta = min(padded_heads, tile_size_q)
        num_ctas_for_all_heads_q = _ceil_div(padded_heads, num_heads_per_cta)
        num_ctas_per_head_dim = head_dim_v // head_dim_per_cta_v

        num_ctas_x = num_ctas_per_seq_q
        num_ctas_y = num_ctas_for_all_heads_q * num_ctas_per_head_dim
        num_ctas_z = batch_size
        if uses_2cta_mma:
            num_ctas_x *= 2
            num_ctas_y = max(
                1, num_ctas_y // (num_ctas_for_all_heads_q * num_ctas_per_head_dim)
            )

        num_ctas_per_seq_kv = 1
        if multi_ctas_kv_enabled:
            max_attn_window = (
                min(max_seq_len, sparse_mla_top_k) if is_sparse else max_seq_len
            )
            max_num_ctas_per_seq_kv = _ceil_div(max_attn_window, 2 * tile_size_kv)
            base_num_ctas = num_ctas_x * num_ctas_y * num_ctas_z
            one_wave_splits = sm_count // base_num_ctas
            num_ctas_per_seq_kv = min(max_num_ctas_per_seq_kv, max(1, one_wave_splits))
            num_ctas_x *= num_ctas_per_seq_kv
            total_num_ctas = num_ctas_x * num_ctas_y * num_ctas_z
            if num_ctas_per_seq_kv <= 1:
                multi_ctas_kv_enabled = False
                select_new_kernel = True
            elif (
                total_num_ctas < sm_count
                and not is_sparse
                and tile_size_kv == 128
                and use_tile_size_kv_64
            ):
                tile_size_kv = 64
                select_new_kernel = True

        total_num_ctas = num_ctas_x * num_ctas_y * num_ctas_z
        if not groups_tokens_heads_q and not select_new_kernel and not uses_2cta_mma:
            corr_factor = 1 if is_dsv3_min_latency else 2
            if head_dim_per_cta_v == 512 and total_num_ctas * corr_factor <= sm_count:
                head_dim_per_cta_v = (
                    128 if total_num_ctas * 2 * corr_factor <= sm_count else 256
                )
                select_new_kernel = True

        if not select_new_kernel:
            break

    if not multi_ctas_kv_enabled:
        return 0

    num_ctas = num_ctas_x * num_ctas_y * num_ctas_z
    stats_bytes = sm_count * tile_size_q * 8
    partial_o_bytes = (
        num_ctas * tile_size_q * head_dim_per_cta_v * (2 if uses_2cta_mma else 1) * 2
    )
    return stats_bytes + partial_o_bytes


def _trtllm_gen_mla_required_workspace_bytes(
    *,
    batch_size: int,
    q_len: int,
    padded_heads: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    page_size: int,
    max_seq_len: int,
    sparse_mla_top_k: int,
    sm_count: int,
    lse_requested: bool,
    q_dtype: torch.dtype = torch.bfloat16,
    kv_dtype: torch.dtype = torch.bfloat16,
    out_dtype: torch.dtype = torch.bfloat16,
) -> int:
    """Total usable workspace bytes needed for LSE stats plus split-KV scratch."""
    lse_bytes = (
        _trtllm_gen_mla_lse_workspace_bytes(batch_size, padded_heads, q_len)
        if lse_requested
        else 0
    )
    scratch_bytes = _trtllm_gen_mla_split_kv_scratch_bytes(
        batch_size=batch_size,
        q_len=q_len,
        padded_heads=padded_heads,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        page_size=page_size,
        max_seq_len=max_seq_len,
        sparse_mla_top_k=sparse_mla_top_k,
        sm_count=sm_count,
        q_dtype=q_dtype,
        kv_dtype=kv_dtype,
        out_dtype=out_dtype,
    )
    return lse_bytes + scratch_bytes


def _trtllm_gen_usable_workspace_bytes(workspace_buffer: torch.Tensor) -> int:
    """Usable bytes after 16-byte base alignment in AlignedAllocator."""
    total_bytes = workspace_buffer.numel() * workspace_buffer.element_size()
    if total_bytes == 0:
        return 0
    data_ptr_fn = getattr(workspace_buffer, "data_ptr", None)
    if data_ptr_fn is None:
        return total_bytes
    align_pad = (-data_ptr_fn()) % 16
    return max(0, total_bytes - align_pad)


def _tensor_byte_envelope(t: torch.Tensor) -> tuple[int, int]:
    base = t.data_ptr()
    elem = t.element_size()
    neg_span = 0
    pos_span = 0
    for sz, st in zip(t.shape, t.stride(), strict=True):
        if sz > 1:
            if st < 0:
                neg_span += (sz - 1) * st
            elif st > 0:
                pos_span += (sz - 1) * st
    return base + neg_span * elem, base + (pos_span + 1) * elem


def _workspace_disjoint_from_tensors(
    workspace_buffer: torch.Tensor, *tensors: Optional[torch.Tensor]
) -> bool:
    ws_bytes = workspace_buffer.numel() * workspace_buffer.element_size()
    if ws_bytes == 0:
        return True
    ws_lo = workspace_buffer.data_ptr()
    ws_hi = ws_lo + ws_bytes
    for t in tensors:
        if t is None or t.numel() == 0 or t.device != workspace_buffer.device:
            continue
        t_lo, t_hi = _tensor_byte_envelope(t)
        if ws_lo < t_hi and t_lo < ws_hi:
            return False
    return True


def _validate_trtllm_gen_tensor_scale(
    name: str,
    scale: Union[float, torch.Tensor],
    device: torch.device,
) -> Union[float, torch.Tensor]:
    """Validate optional device-side BMM scale tensor and compact strided views."""
    if not isinstance(scale, torch.Tensor):
        return scale
    if scale.dtype != torch.float32 or scale.device != device or scale.numel() != 1:
        raise ValueError(f"{name} must be a single-element float32 tensor on {device}.")
    return scale if scale.is_contiguous() else scale.contiguous()


def _validate_trtllm_gen_functional_inputs(
    *,
    query: torch.Tensor,
    num_tokens: int,
    kv_cache: torch.Tensor,
    workspace_buffer: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    batch_size: int,
    num_qo_heads: int,
    sinks: Optional[Union[List[torch.Tensor], tuple[torch.Tensor, ...], torch.Tensor]],
    bmm1_scale: Union[float, torch.Tensor],
    bmm2_scale: Union[float, torch.Tensor],
    cum_seq_lens_q: Optional[torch.Tensor],
    sparse_mla_top_k_lens: Optional[torch.Tensor],
    lse: Optional[torch.Tensor],
    sparse_mla_top_k: int = 0,
    out: Optional[torch.Tensor] = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Union[float, torch.Tensor],
    Union[float, torch.Tensor],
]:
    """Validate and normalize functional inputs before empty-batch exit or native launch."""
    device = query.device
    if num_qo_heads <= 0:
        raise ValueError(
            f"num_qo_heads must be positive for trtllm-gen MLA backend, got {num_qo_heads}."
        )
    if kv_cache.device != device:
        raise ValueError(
            "kv_cache must be on the same device as query, "
            f"got {kv_cache.device} and {device}."
        )
    if kv_cache.ndim != 4 or kv_cache.shape[1] != 1 or kv_cache.shape[2] <= 0:
        raise ValueError(
            "kv_cache must have shape [num_pages, 1, page_size, head_dim] with positive page_size "
            f"for trtllm-gen MLA backend, got {tuple(kv_cache.shape)}."
        )
    if out is not None:
        if out.device != device:
            raise ValueError(
                "out must be on the same device as query, "
                f"got {out.device} and {device}."
            )
        if _has_overlapping_strides(out):
            raise ValueError(
                "out must not have overlapping or broadcast strides, "
                f"got shape={tuple(out.shape)} and strides={tuple(out.stride())}."
            )
    if query.stride(-1) != 1:
        raise ValueError(
            "query must have unit innermost stride (stride(-1) == 1) "
            f"for trtllm-gen backend, got stride(-1)={query.stride(-1)}."
        )
    if kv_cache.stride(-1) != 1:
        raise ValueError(
            "kv_cache must have unit innermost stride (stride(-1) == 1) "
            f"for trtllm-gen backend, got stride(-1)={kv_cache.stride(-1)}."
        )
    if kv_cache.numel() > 0 and kv_cache.data_ptr() % 16 != 0:
        raise ValueError(
            "kv_cache must be 16-byte aligned for trtllm-gen TMA backend, "
            f"got data_ptr() % 16 == {kv_cache.data_ptr() % 16}."
        )
    if workspace_buffer.device != device:
        raise ValueError(
            "workspace_buffer must be on the same device as query, "
            f"got {workspace_buffer.device} and {device}."
        )
    if not workspace_buffer.is_contiguous():
        raise ValueError("workspace_buffer must be contiguous for trtllm-gen backend.")

    for live_name, live_tensor in (
        ("query", query),
        ("kv_cache", kv_cache),
        ("block_tables", block_tables),
        ("seq_lens", seq_lens),
        ("cum_seq_lens_q", cum_seq_lens_q),
        ("sparse_mla_top_k_lens", sparse_mla_top_k_lens),
        ("bmm1_scale", bmm1_scale if isinstance(bmm1_scale, torch.Tensor) else None),
        ("bmm2_scale", bmm2_scale if isinstance(bmm2_scale, torch.Tensor) else None),
    ):
        if _tensors_share_overlapping_memory(workspace_buffer, live_tensor):
            raise ValueError(
                f"workspace_buffer and {live_name} must not share overlapping memory "
                "for trtllm-gen backend."
            )

    check_shape_dtype_device(block_tables, None, torch.int32, device, "block_tables")
    if not block_tables.is_contiguous() or (
        sparse_mla_top_k > 0
        and block_tables.numel() > 0
        and block_tables.data_ptr() % 16 != 0
    ):
        block_tables = block_tables.clone(memory_format=torch.contiguous_format)

    check_shape_dtype_device(seq_lens, (batch_size,), torch.int32, device, "seq_lens")
    if not seq_lens.is_contiguous():
        seq_lens = seq_lens.contiguous()

    if cum_seq_lens_q is not None:
        check_shape_dtype_device(
            cum_seq_lens_q, None, torch.int32, device, "cum_seq_lens_q"
        )
        if cum_seq_lens_q.ndim != 1:
            raise ValueError(
                "cum_seq_lens_q must be a 1D tensor for trtllm-gen backend, "
                f"got ndim={cum_seq_lens_q.ndim}."
            )
        if not cum_seq_lens_q.is_contiguous():
            cum_seq_lens_q = cum_seq_lens_q.contiguous()

    if sparse_mla_top_k_lens is not None:
        if cum_seq_lens_q is None and sparse_mla_top_k_lens.ndim == 2:
            check_shape_dtype_device(
                sparse_mla_top_k_lens,
                (batch_size, query.size(1)),
                torch.int32,
                device,
                "sparse_mla_top_k_lens",
            )
            sparse_mla_top_k_lens = sparse_mla_top_k_lens.reshape(-1)
        else:
            check_shape_dtype_device(
                sparse_mla_top_k_lens,
                (num_tokens,),
                torch.int32,
                device,
                "sparse_mla_top_k_lens",
            )
        if not sparse_mla_top_k_lens.is_contiguous():
            sparse_mla_top_k_lens = sparse_mla_top_k_lens.contiguous()

    sink = _normalize_optional_mla_sink(sinks, "trtllm-gen")
    if sink is not None:
        check_shape_dtype_device(sink, (num_qo_heads,), torch.float32, device, "sinks")

    if lse is not None:
        check_shape_dtype_device(
            lse, (num_tokens, num_qo_heads), torch.float32, device, "lse"
        )
        if lse.numel() > 0 and (
            any(s < 0 for s in lse.stride()) or _has_overlapping_strides(lse)
        ):
            raise ValueError(
                "lse must not have overlapping, negative, or broadcast strides for "
                f"trtllm-gen backend, got shape={tuple(lse.shape)} and "
                f"strides={tuple(lse.stride())}."
            )

    _check_trtllm_gen_output_lse_aliasing(out, lse, workspace_buffer)
    _check_trtllm_gen_sink_aliasing(
        sink, out=out, lse=lse, workspace_buffer=workspace_buffer
    )

    bmm1_scale = _validate_trtllm_gen_tensor_scale("bmm1_scale", bmm1_scale, device)
    bmm2_scale = _validate_trtllm_gen_tensor_scale("bmm2_scale", bmm2_scale, device)

    return (
        block_tables,
        seq_lens,
        cum_seq_lens_q,
        sparse_mla_top_k_lens,
        sink,
        bmm1_scale,
        bmm2_scale,
    )


def _ensure_tma_aligned_query(query_flat: torch.Tensor) -> torch.Tensor:
    """Return a 16-byte-aligned query view with TMA-valid non-innermost strides."""
    elem_size = query_flat.element_size()
    tma_ok = (
        query_flat.data_ptr() % 16 == 0
        and query_flat.stride(1) > 0
        and (query_flat.stride(1) * elem_size) % 16 == 0
        and query_flat.stride(0) >= 0
        and (query_flat.size(0) <= 1 or query_flat.stride(0) > 0)
        and (query_flat.stride(0) * elem_size) % 16 == 0
    )
    if tma_ok:
        return query_flat
    return query_flat.clone(memory_format=torch.contiguous_format)


@functools.lru_cache(maxsize=1)
def get_trtllm_gen_fmha_module():
    mod = gen_trtllm_gen_fmha_module()
    op = mod.build_and_load()
    for library_path in mod.get_library_paths():
        setup_cubin_loader(library_path)
    return op


def _prepare_trtllm_gen_mla_output(
    out: Optional[torch.Tensor],
    expected_shape: tuple[int, ...],
    device: torch.device,
) -> torch.Tensor:
    """Allocate functional output or validate caller-owned BF16 storage.

    Adapters retain their own contiguity and required-output contracts.
    """
    if out is None:
        return torch.empty(expected_shape, dtype=torch.bfloat16, device=device)
    check_shape_dtype_device(out, expected_shape, torch.bfloat16, device, "out")
    if _has_overlapping_strides(out):
        raise ValueError(
            "out must not have overlapping or broadcast strides, "
            f"got shape={tuple(out.shape)} and strides={tuple(out.stride())}."
        )
    return out


def _lower_bmm1_scale(scale):
    # Scalar conversion is performed by the native launcher. Device values must
    # be converted in the execution graph, never read back or frozen at plan time.
    return scale * log2e


class _BatchMLAPagedAttentionTrtllmGenBackend(TunableRunner):
    """TRTLLM-GEN execution shared by planned and functional MLA APIs.

    ``plan_from_wrapper`` prepares persistent metadata and counters. Wrapper
    calls use ``run_from_wrapper``; planned autotuning passes
    ``[query, kv_cache, out, lse, sinks]`` to ``forward``, optionally followed by
    the current tensor BMM scales. It uses the prepared metadata and scalar run
    options supplied through ``configure_tuning`` while profiling, or the
    current call's ``run_options`` when executing a retained selection.

    ``from_functional`` binds the request's normalized KV cache and execution
    options without wrapper planning. Functional calls pass
    ``[query, block_tables, seq_lens, out]`` to ``forward``, optionally followed
    by sparse lengths. Ragged calls also pass query offsets and a validated
    maximum query length directly, bypassing the autotuner.

    Both factories initialize common workspace state and set the instance mode.
    Shared execution and cache-key methods branch on that mode, preserving the
    distinct input contracts and tuning identities.

    Before functional construction, the dispatcher normalizes KV cache through
    ``_check_mla_functional_shape`` and computes ``sm_count``. Both adapters use
    shared execution configuration and scale lowering without repeating wrapper
    metadata preparation.
    """

    # Capabilities and common state

    _is_planned: bool
    kv_cache: torch.Tensor
    _qk_nope_head_dim: int
    sinks: Optional[Union[List[torch.Tensor], tuple[torch.Tensor, ...], torch.Tensor]]
    skip_softmax_threshold_scale_factor: Optional[float]
    _is_var_seq: bool
    return_lse: bool
    lse: Optional[torch.Tensor]
    return_lse_base: Optional[Literal["basee", "base2"]]

    _plan_capability_error_type = _BackendPlanUnsupportedError
    _plan_capabilities: ClassVar[MLAPlanCapabilities] = MLAPlanCapabilities(
        backend_name="trtllm-gen",
        lse_modes=frozenset({"none", "base2", "basee"}),
        kv_layouts=frozenset({"combined", "adjacent-split"}),
        output_scales=frozenset({"none"}),
        scale_modes=frozenset({"default", "bmm-scalar", "bmm-tensor"}),
        supports_skip_softmax=True,
        supports_skip_softmax_with_lse=False,
        supports_enable_pdl=True,
        supports_sinks=True,
        requires_packed_query=True,
        requires_packed_kv_cache=True,
    )

    def __init__(self, workspace_buffer: torch.Tensor) -> None:
        self._backend = "trtllm-gen"
        self._workspace_buffer = workspace_buffer
        self.device = workspace_buffer.device
        # Functional profiling allocates counters lazily; wrapper planning
        # prepares them up front. Both paths retain them for ordered launches.
        self._multi_ctas_kv_counter_buffer: Optional[torch.Tensor] = None

    def _initialize_execution(
        self,
        *,
        native_run: Callable,
        padded_native_run: Optional[Callable] = None,
        sm_count: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        page_size: int,
        max_seq_len: int,
        bmm1_scale,
        bmm2_scale,
        enable_pdl: bool,
        sparse_mla_top_k: int = 0,
        uses_shared_paged_kv_idx: bool = True,
        use_fp16_softmax: Optional[bool] = None,
    ) -> None:
        """Bind native configuration after adapter-specific lowering.

        This never inspects or copies query metadata. The wrapper retains its
        prepared tensors; functional profiling supplies metadata on each call.
        """
        self._native_run = native_run
        self._default_native_run = native_run
        self._padded_native_run = padded_native_run
        self._sm_count = sm_count
        self._kv_lora_rank = kv_lora_rank
        self._qk_rope_head_dim = qk_rope_head_dim
        self._page_size = page_size
        self._max_seq_len = max_seq_len
        self._bmm1_scale = bmm1_scale
        self._bmm2_scale = bmm2_scale
        self._enable_pdl = enable_pdl
        self._sparse_mla_top_k = sparse_mla_top_k
        self._uses_shared_paged_kv_idx = uses_shared_paged_kv_idx
        self._use_fp16_softmax = use_fp16_softmax

    # Wrapper planning and execution

    @classmethod
    @_audit_plan_from_wrapper_arguments
    def plan_from_wrapper(
        cls, args: _MLAPlanArguments
    ) -> "_BatchMLAPagedAttentionTrtllmGenBackend":
        cls._validate_plan_arguments_before_metadata(args)
        if reason := plan_capability_rejection_reason(args, cls._plan_capabilities):
            raise _BackendPlanUnsupportedError(reason)
        args.require_cuda_graph_dense_metadata("trtllm-gen")
        dense = args.native_dense()
        backend = cls(args._float_workspace_buffer)
        backend._is_planned = True
        backend._plan(
            cum_seq_lens_q=dense.cum_seq_lens_q,
            block_tables=dense.block_tables,
            seq_lens=dense.seq_lens,
            max_q_len=dense.max_q_len,
            num_heads=args.num_heads,
            head_dim_ckv=args.head_dim_ckv,
            head_dim_kpe=args.head_dim_kpe,
            page_size=args.page_size,
            causal=args.causal,
            sm_scale=args.sm_scale,
            q_data_type=args.q_data_type,
            kv_data_type=args.kv_data_type,
            lse_mode=args.lse_mode,
            enable_pdl=args.enable_pdl,
            skip_softmax=args.skip_softmax,
        )
        return backend

    @classmethod
    def _validate_plan_arguments_before_metadata(cls, args: _MLAPlanArguments) -> None:
        if args.output_dtype != torch.bfloat16:
            raise _BackendPlanUnsupportedError(
                "trtllm-gen backend requires a bfloat16 output contract without o_scale."
            )
        if (
            not isinstance(args.page_size, int)
            or isinstance(args.page_size, bool)
            or args.page_size <= 0
        ):
            raise ValueError(
                f"page_size must be a positive int, got {args.page_size!r}."
            )
        if args.page_size > 128 or 128 % args.page_size != 0:
            raise _BackendPlanUnsupportedError(
                "trtllm-gen dense metadata requires page_size to divide 128, "
                f"got {args.page_size}."
            )
        if args.use_profiler:
            raise _BackendPlanUnsupportedError(
                "use_profiler is not supported by the trtllm-gen backend."
            )
        major, minor = get_compute_capability(args._float_workspace_buffer.device)
        if (major, minor) not in ((10, 0), (10, 3), (10, 7)):
            raise _BackendPlanUnsupportedError(
                "trtllm-gen MLA requires SM100/SM103/SM107, got compute capability "
                f"SM{major}{minor}."
            )
        if args.enable_pdl is not None and not isinstance(args.enable_pdl, bool):
            raise TypeError(
                "trtllm-gen backend expects enable_pdl to be bool or None, got "
                f"{args.enable_pdl!r}."
            )
        if not isinstance(args.use_sinks, bool):
            raise TypeError(
                f"trtllm-gen backend expects use_sinks to be bool, got {args.use_sinks!r}."
            )
        if reason := _trtllm_gen_mla_incompatibility_reason(
            args.num_heads, args.page_size
        ):
            raise _BackendPlanUnsupportedError(reason)
        if args.q_data_type != args.kv_data_type or args.q_data_type not in (
            torch.bfloat16,
            torch.float8_e4m3fn,
        ):
            raise _BackendPlanUnsupportedError(
                "trtllm-gen backend requires matching bfloat16 or float8_e4m3fn "
                f"query and KV tensors, got q_data_type={args.q_data_type} and "
                f"kv_data_type={args.kv_data_type}."
            )
        if args.scale_mode == "bmm-tensor" and args.q_data_type != torch.float8_e4m3fn:
            raise _BackendPlanUnsupportedError(
                "trtllm-gen wrapper tensor BMM scales require float8_e4m3fn query and KV tensors."
            )
        if (args.head_dim_ckv, args.head_dim_kpe) not in _SUPPORTED_MLA_DIMENSIONS:
            raise _BackendPlanUnsupportedError(
                "trtllm-gen backend expects supported MLA dimensions "
                "(head_dim_ckv, head_dim_kpe) in "
                f"{sorted(_SUPPORTED_MLA_DIMENSIONS)}, got "
                f"({args.head_dim_ckv}, {args.head_dim_kpe})."
            )
        if type(args.sm_scale) is not float or not math.isfinite(args.sm_scale):
            raise TypeError(
                "trtllm-gen backend expects sm_scale to be a finite Python float, "
                f"got {args.sm_scale!r}."
            )

    def _plan(
        self,
        *,
        cum_seq_lens_q: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        max_q_len: int,
        num_heads: int,
        head_dim_ckv: int,
        head_dim_kpe: int,
        page_size: int,
        causal: bool,
        sm_scale: float,
        q_data_type: torch.dtype,
        kv_data_type: torch.dtype,
        lse_mode: str,
        enable_pdl: Optional[bool] = None,
        skip_softmax: bool = False,
    ) -> None:
        for name, tensor in (
            ("cum_seq_lens_q", cum_seq_lens_q),
            ("block_tables", block_tables),
            ("seq_lens", seq_lens),
        ):
            if tensor.dtype != torch.int32:
                raise _BackendPlanUnsupportedError(
                    f"trtllm-gen backend expects {name} to have dtype "
                    f"torch.int32, got {tensor.dtype}."
                )
        batch_size, total_q, actual_max_q_len, is_uniform, q_len = _get_q_layout(
            cum_seq_lens_q
        )
        if reason := _trtllm_gen_mla_incompatibility_reason(
            num_heads,
            page_size,
            has_var_q=not is_uniform,
            lse_requested=lse_mode != "none",
            causal=causal,
            max_q_len=actual_max_q_len,
        ):
            raise _BackendPlanUnsupportedError(reason)
        if max_q_len < actual_max_q_len:
            raise _BackendPlanUnsupportedError(
                "trtllm-gen backend expects max_q_len to be at least the "
                f"maximum query length {actual_max_q_len}, got {max_q_len}."
            )
        if seq_lens.ndim != 1:
            raise _BackendPlanUnsupportedError(
                "trtllm-gen backend expects seq_lens to be rank-1, "
                f"got rank {seq_lens.ndim}."
            )
        if seq_lens.numel() != batch_size:
            raise _BackendPlanUnsupportedError(
                "trtllm-gen backend expects seq_lens.shape[0] == batch_size, "
                f"got {seq_lens.numel()} and {batch_size}."
            )
        try:
            _check_block_tables_shape(block_tables, True)
        except ValueError as error:
            raise _BackendPlanUnsupportedError(str(error)) from error
        if block_tables.shape[0] != batch_size:
            raise _BackendPlanUnsupportedError(
                "trtllm-gen backend expects block_tables batch dimension "
                f"{batch_size}, got {tuple(block_tables.shape)}."
            )
        if block_tables.shape[-1] == 0:
            raise _BackendPlanUnsupportedError(
                "trtllm-gen backend expects block_tables width to be positive."
            )
        # Match the initial native launch selection exactly. Uniform Q uses its
        # actual length; ragged Q and KV use the declared dense capacities.
        native_max_q_len = q_len if is_uniform else max_q_len
        native_max_kv_len = int(block_tables.shape[-1] * page_size)
        sm_count = get_device_sm_count(self.device)
        module = get_trtllm_gen_fmha_module()
        # A skip-softmax plan allows both zero and nonzero runtime thresholds,
        # which select different native metadata. Preserve its existing behavior
        # until that run-time variant is known. Limit the new planning check to
        # SM100; other architectures retain their existing planning behavior.
        if not skip_softmax and get_compute_capability(self.device) == (10, 0):
            heads_per_cta = module._mla_plan_head_divisor(
                self._workspace_buffer,
                q_data_type == torch.float8_e4m3fn,
                batch_size,
                native_max_q_len,
                native_max_kv_len,
                num_heads,
                head_dim_ckv + head_dim_kpe,
                head_dim_ckv,
                page_size,
                sm_count,
            )
            if num_heads % heads_per_cta:
                raise _BackendPlanUnsupportedError(
                    f"trtllm-gen requires query heads ({num_heads}) to be divisible "
                    f"by the initial native kernel's heads per CTA ({heads_per_cta})."
                )
        self._block_tables = block_tables.to(
            device=self.device, dtype=torch.int32, non_blocking=True
        ).contiguous()
        self._seq_lens = seq_lens.to(
            device=self.device, dtype=torch.int32, non_blocking=True
        ).contiguous()
        self._cum_seq_lens_q = cum_seq_lens_q.to(
            device=self.device, dtype=torch.int32, non_blocking=True
        ).contiguous()

        self._batch_size = batch_size
        self._q_len = q_len
        self._has_ragged_query = not is_uniform
        # Without query offsets, the native launcher uses this as the exact
        # per-request length rather than an upper bound.
        self._max_q_len = native_max_q_len
        self._total_q = total_q
        self._num_heads = num_heads
        self._q_data_type = q_data_type
        self._kv_data_type = kv_data_type
        self._initialize_execution(
            native_run=module.trtllm_paged_attention_decode,
            sm_count=sm_count,
            kv_lora_rank=head_dim_ckv,
            qk_rope_head_dim=head_dim_kpe,
            page_size=page_size,
            max_seq_len=native_max_kv_len,
            bmm1_scale=float(sm_scale),
            bmm2_scale=1.0,
            enable_pdl=device_support_pdl(self.device)
            if enable_pdl is None
            else enable_pdl,
        )
        self._multi_ctas_kv_counter_buffer = (
            _get_trtllm_gen_multi_ctas_kv_counter_buffer(
                batch_size, num_heads, self._sm_count, self.device
            )
        )

    def run_from_wrapper(
        self,
        *,
        query: object,
        kv_cache: object,
        out: Optional[torch.Tensor],
        lse: Optional[torch.Tensor],
        return_lse: bool,
        profiler_buffer: Optional[torch.Tensor],
        kv_len: Optional[torch.Tensor],
        page_table: Optional[torch.Tensor],
        return_lse_base_on_e: bool,
        o_scale: Optional[float],
        ckv_scale: Optional[float],
        ckv_scale_arr: Optional[torch.Tensor],
        kpe_scale: Optional[float],
        sinks: Optional[torch.Tensor],
        skip_softmax_threshold_scale_factor: Optional[float],
        bmm1_scale: Optional[Union[float, torch.Tensor]],
        bmm2_scale: Optional[Union[float, torch.Tensor]],
    ) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if profiler_buffer is not None:
            raise ValueError(
                "profiler_buffer is not supported with trtllm-gen backend."
            )
        if kv_len is not None:
            raise ValueError(
                "kv_len is not supported with trtllm-gen backend; KV lengths "
                "are captured from seq_lens at plan time."
            )
        if page_table is not None:
            raise ValueError(
                "page_table is not supported with trtllm-gen backend; "
                "block_tables are captured at plan time."
            )
        # Plan capabilities and the wrapper's run contract enforce scale modes,
        # sink presence, and LSE/skip-softmax compatibility before backend entry.
        packed_query = _resolve_structural_mla_input(
            query,
            desired="packed",
            widths=(self._kv_lora_rank, self._qk_rope_head_dim),
            name="query",
        )
        packed_kv_cache = _resolve_structural_mla_input(
            kv_cache,
            desired="packed",
            widths=(self._kv_lora_rank, self._qk_rope_head_dim),
            name="KV cache",
        )
        return self._run(
            query=packed_query,
            kv_cache=packed_kv_cache,
            out=out,
            lse=lse,
            return_lse=return_lse,
            return_lse_base_on_e=return_lse_base_on_e,
            sinks=sinks,
            skip_softmax_threshold_scale_factor=skip_softmax_threshold_scale_factor,
            bmm1_scale=bmm1_scale,
            bmm2_scale=bmm2_scale,
        )

    def _run(
        self,
        *,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        out: Optional[torch.Tensor],
        lse: Optional[torch.Tensor] = None,
        return_lse: bool = False,
        return_lse_base_on_e: bool = False,
        sinks: Optional[torch.Tensor] = None,
        skip_softmax_threshold_scale_factor: Optional[float] = None,
        bmm1_scale: Optional[Union[float, torch.Tensor]] = None,
        bmm2_scale: Optional[Union[float, torch.Tensor]] = None,
    ) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if not hasattr(self, "_native_run"):
            raise RuntimeError(
                "_BatchMLAPagedAttentionTrtllmGenBackend._run() called before _plan()."
            )
        if bmm1_scale is not None:
            if isinstance(
                bmm1_scale, torch.Tensor
            ) and _tensors_share_overlapping_memory(self._workspace_buffer, bmm1_scale):
                raise ValueError(
                    "workspace_buffer and bmm1_scale must not share overlapping memory "
                    "for trtllm-gen backend."
                )
            bmm1_scale = _validate_trtllm_gen_tensor_scale(
                "bmm1_scale", bmm1_scale, self.device
            )
        if bmm2_scale is not None:
            if isinstance(
                bmm2_scale, torch.Tensor
            ) and _tensors_share_overlapping_memory(self._workspace_buffer, bmm2_scale):
                raise ValueError(
                    "workspace_buffer and bmm2_scale must not share overlapping memory "
                    "for trtllm-gen backend."
                )
            bmm2_scale = _validate_trtllm_gen_tensor_scale(
                "bmm2_scale", bmm2_scale, self.device
            )
        if out is None:
            raise ValueError(
                "out must be provided for trtllm-gen planned backend runs."
            )
        if return_lse and lse is None:
            raise ValueError(
                "lse must be provided when return_lse=True for trtllm-gen planned backend runs."
            )
        if sinks is not None:
            sinks = _normalize_optional_mla_sink(sinks, "trtllm-gen")
            assert sinks is not None
            check_shape_dtype_device(
                sinks,
                (self._num_heads,),
                torch.float32,
                self.device,
                "sinks",
            )
            _check_trtllm_gen_sink_aliasing(
                sinks,
                out=out,
                lse=lse,
                workspace_buffer=self._workspace_buffer,
                multi_ctas_kv_counter_buffer=(
                    self._multi_ctas_kv_counter_buffer
                    if isinstance(self._multi_ctas_kv_counter_buffer, torch.Tensor)
                    else None
                ),
            )
            if not sinks.is_contiguous():
                sinks = sinks.contiguous()

        resolved_bmm1_scale = self._bmm1_scale if bmm1_scale is None else bmm1_scale
        resolved_bmm2_scale = self._bmm2_scale if bmm2_scale is None else bmm2_scale

        check_shape_dtype_device(
            query,
            (
                self._total_q,
                self._num_heads,
                self._kv_lora_rank + self._qk_rope_head_dim,
            ),
            self._q_data_type,
            self.device,
            "query",
        )
        check_shape_dtype_device(
            kv_cache,
            (
                kv_cache.shape[0],
                self._page_size,
                self._kv_lora_rank + self._qk_rope_head_dim,
            ),
            self._kv_data_type,
            self.device,
            "kv_cache",
        )

        out = _prepare_trtllm_gen_mla_output(
            out, query.shape[:-1] + (self._kv_lora_rank,), self.device
        )
        if not out.is_contiguous():
            raise ValueError("out must be contiguous for trtllm-gen backend.")

        kv_cache = _check_trtllm_gen_mla_shape(
            query,
            kv_cache,
            kv_lora_rank=self._kv_lora_rank,
            qk_rope_head_dim=self._qk_rope_head_dim,
            page_size=self._page_size,
            block_tables=self._block_tables,
            batch_size=self._batch_size,
            max_q_len=self._max_q_len,
        )
        out_view = (
            out
            if self._has_ragged_query
            else out.reshape(
                self._batch_size, self._q_len, self._num_heads, self._kv_lora_rank
            )
        )

        if lse is not None:
            check_shape_dtype_device(
                lse,
                (self._total_q, self._num_heads),
                torch.float32,
                self.device,
                "lse",
            )
        if kv_cache.numel() > 0 and kv_cache.data_ptr() % 16 != 0:
            raise ValueError(
                "kv_cache must be 16-byte aligned for trtllm-gen TMA backend, "
                f"got data_ptr() % 16 == {kv_cache.data_ptr() % 16}."
            )
        _check_trtllm_gen_output_lse_aliasing(out, lse, self._workspace_buffer)
        for live_name, live_tensor in (
            ("query", query),
            ("kv_cache", kv_cache),
            ("block_tables", self._block_tables),
            ("seq_lens", self._seq_lens),
            (
                "cum_seq_lens_q",
                self._cum_seq_lens_q if self._has_ragged_query else None,
            ),
            ("multi_ctas_kv_counter_buffer", self._multi_ctas_kv_counter_buffer),
            (
                "bmm1_scale",
                resolved_bmm1_scale
                if isinstance(resolved_bmm1_scale, torch.Tensor)
                else None,
            ),
            (
                "bmm2_scale",
                resolved_bmm2_scale
                if isinstance(resolved_bmm2_scale, torch.Tensor)
                else None,
            ),
        ):
            if isinstance(
                live_tensor, torch.Tensor
            ) and _tensors_share_overlapping_memory(
                self._workspace_buffer, live_tensor
            ):
                raise ValueError(
                    f"workspace_buffer and {live_name} must not share overlapping memory "
                    "for trtllm-gen backend."
                )
        self._execute(
            query=query,
            kv_cache=kv_cache,
            out=out_view,
            block_tables=self._block_tables,
            seq_lens=self._seq_lens,
            batch_size=self._batch_size,
            max_q_len=self._max_q_len,
            counter_buffer=self._multi_ctas_kv_counter_buffer,
            bmm1_scale=(
                _lower_bmm1_scale(resolved_bmm1_scale)
                if isinstance(resolved_bmm1_scale, torch.Tensor)
                else resolved_bmm1_scale
            ),
            bmm2_scale=resolved_bmm2_scale,
            sinks=sinks,
            cum_seq_lens_q=self._cum_seq_lens_q if self._has_ragged_query else None,
            skip_softmax_threshold_scale_factor=skip_softmax_threshold_scale_factor,
            lse=lse,
            lse_base_e=return_lse_base_on_e,
        )
        return (out, lse) if return_lse else out

    # Functional construction

    @classmethod
    def from_functional(
        cls,
        *,
        kv_cache: torch.Tensor,
        workspace_buffer: torch.Tensor,
        sm_count: int,
        qk_nope_head_dim: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        max_seq_len: int,
        sparse_mla_top_k: int,
        bmm1_scale,
        bmm2_scale,
        sinks: Optional[
            Union[List[torch.Tensor], tuple[torch.Tensor, ...], torch.Tensor]
        ],
        skip_softmax_threshold_scale_factor: Optional[float],
        enable_pdl: bool,
        is_var_seq: bool,
        uses_shared_paged_kv_idx: bool,
        return_lse: bool,
        lse: Optional[torch.Tensor],
        return_lse_base: Optional[Literal["basee", "base2"]] = None,
        use_fp16_softmax: Optional[bool] = None,
    ) -> "_BatchMLAPagedAttentionTrtllmGenBackend":
        """Bind call-local configuration without preparing a wrapper plan."""
        backend = cls(workspace_buffer)
        if isinstance(bmm1_scale, torch.Tensor) and _tensors_share_overlapping_memory(
            workspace_buffer, bmm1_scale
        ):
            raise ValueError(
                "workspace_buffer and bmm1_scale must not share overlapping memory "
                "for trtllm-gen backend."
            )
        if isinstance(bmm2_scale, torch.Tensor) and _tensors_share_overlapping_memory(
            workspace_buffer, bmm2_scale
        ):
            raise ValueError(
                "workspace_buffer and bmm2_scale must not share overlapping memory "
                "for trtllm-gen backend."
            )
        bmm1_scale = _validate_trtllm_gen_tensor_scale(
            "bmm1_scale", bmm1_scale, kv_cache.device
        )
        bmm2_scale = _validate_trtllm_gen_tensor_scale(
            "bmm2_scale", bmm2_scale, kv_cache.device
        )
        if isinstance(bmm1_scale, torch.Tensor):
            bmm1_scale = _lower_bmm1_scale(bmm1_scale)
        backend._is_planned = False
        module = get_trtllm_gen_fmha_module()
        backend._initialize_execution(
            native_run=module.trtllm_paged_attention_decode,
            padded_native_run=getattr(
                module, "_trtllm_paged_attention_decode_mla_padded", None
            ),
            sm_count=sm_count,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            page_size=kv_cache.shape[-2],
            max_seq_len=max_seq_len,
            sparse_mla_top_k=sparse_mla_top_k,
            bmm1_scale=bmm1_scale,
            bmm2_scale=bmm2_scale,
            enable_pdl=enable_pdl,
            uses_shared_paged_kv_idx=uses_shared_paged_kv_idx,
            use_fp16_softmax=use_fp16_softmax,
        )
        backend.kv_cache = kv_cache
        backend._qk_nope_head_dim = qk_nope_head_dim
        backend.sinks = _normalize_optional_mla_sink(sinks, "trtllm-gen")
        backend.skip_softmax_threshold_scale_factor = (
            skip_softmax_threshold_scale_factor
        )
        backend._is_var_seq = is_var_seq
        backend.return_lse = return_lse
        backend.lse = lse
        backend.return_lse_base = return_lse_base
        return backend

    def _writes_lse(self) -> bool:
        return bool(self.return_lse)

    # Shared callable execution
    # Used by the autotuner and directly by functional ragged calls via
    # TunableRunner.__call__, which bypass tuning and pass query offsets here.

    def forward(
        self,
        inputs,
        tactic: int = -1,
        do_preparation: bool = False,
        multi_ctas_kv_counter_buffer: Optional[torch.Tensor] = None,
        cum_seq_lens_q: Optional[torch.Tensor] = None,
        max_q_len: Optional[int] = None,
        run_options=None,
        **kwargs,
    ):
        if self._is_planned:
            if tactic != -1:
                raise ValueError(f"Unsupported trtllm-gen MLA tactic: {tactic!r}.")
            query, kv_cache, out, lse, sinks = inputs[:5]
            options = self._planned_run_options if run_options is None else run_options
            if len(inputs) == 7:
                options = dict(options, bmm1_scale=inputs[5], bmm2_scale=inputs[6])
            return self.run_from_wrapper(
                query=query,
                kv_cache=kv_cache,
                out=out,
                lse=lse,
                sinks=sinks,
                profiler_buffer=None,
                kv_len=None,
                page_table=None,
                ckv_scale_arr=None,
                **options,
            )

        query, block_tables, seq_lens, out = inputs[:4]
        sparse_mla_top_k_lens = inputs[4] if len(inputs) == 5 else None
        if do_preparation:
            return out
        if cum_seq_lens_q is None:
            batch_size = query.size(0)
            max_q_len = query.size(1)
            num_qo_heads = query.size(2)
            num_tokens = batch_size * max_q_len
        else:
            # Core validates offsets and resolves the maximum before dispatch.
            # Keep ragged metadata call-local; uniform tuning profiles must not
            # inherit offsets or lengths from a previous real request.
            if max_q_len is None:
                raise ValueError(
                    "max_q_len is required for ragged TRTLLM-GEN execution"
                )
            if max_q_len < 0 or (query.size(0) > 0 and max_q_len <= 0):
                raise ValueError(
                    "max_q_len must be positive for non-empty ragged "
                    f"TRTLLM-GEN execution, got max_q_len={max_q_len} "
                    f"with total_q={query.size(0)}."
                )
            if self._writes_lse():
                raise NotImplementedError(
                    "trtllm-gen MLA does not support return_lse/lse with cum_seq_lens_q"
                )
            batch_size = cum_seq_lens_q.numel() - 1
            num_qo_heads = query.size(1)
            num_tokens = query.size(0)

        if self._writes_lse():
            lse_shape = (num_tokens, num_qo_heads)
            try:
                in_profile = is_in_profile_measurement(self)
            except TypeError:
                in_profile = (
                    bool(getattr(self, "_in_mla_autotune", False))
                    and is_in_profile_measurement()
                )
            is_profiling = do_preparation or in_profile
            if self.lse is None:
                lse = torch.empty(lse_shape, dtype=torch.float32, device=query.device)
            elif is_profiling:
                q_len = query.size(1) if cum_seq_lens_q is None else 0
                lse_valid_for_profile = (
                    cum_seq_lens_q is None
                    and query.ndim == 4
                    and self.lse.ndim == 2
                    and self.lse.dtype == torch.float32
                    and self.lse.device == query.device
                    and self.lse.size(1) == num_qo_heads
                    and (
                        (q_len > 0 and self.lse.size(0) % q_len == 0)
                        or (q_len == 0 and self.lse.size(0) == 0)
                    )
                    and not any(s < 0 for s in self.lse.stride())
                    and not _has_overlapping_strides(self.lse)
                )
                lse = (
                    torch.empty(lse_shape, dtype=torch.float32, device=query.device)
                    if lse_valid_for_profile
                    else self.lse
                )
            else:
                lse = self.lse
        else:
            lse = None

        (
            block_tables,
            seq_lens,
            cum_seq_lens_q,
            sparse_mla_top_k_lens,
            sink,
            bmm1_scale,
            bmm2_scale,
        ) = _validate_trtllm_gen_functional_inputs(
            query=query,
            num_tokens=num_tokens,
            kv_cache=self.kv_cache,
            workspace_buffer=self._workspace_buffer,
            block_tables=block_tables,
            seq_lens=seq_lens,
            batch_size=batch_size,
            num_qo_heads=num_qo_heads,
            sinks=self.sinks,
            bmm1_scale=self._bmm1_scale,
            bmm2_scale=self._bmm2_scale,
            cum_seq_lens_q=cum_seq_lens_q,
            sparse_mla_top_k_lens=sparse_mla_top_k_lens,
            lse=lse,
            sparse_mla_top_k=self._sparse_mla_top_k,
            out=out,
        )

        # Empty requests (B == 0, Q == 0, or total_q == 0) must never enter the
        # native C++ grid scheduler, where zero base CTAs would divide by zero.
        if batch_size == 0 or num_tokens == 0:
            return out

        query_flat = query.flatten(0, 1) if cum_seq_lens_q is None else query

        usable_workspace_bytes = (
            _trtllm_gen_usable_workspace_bytes(self._workspace_buffer)
            if self._sparse_mla_top_k > 0 and 64 < num_qo_heads < 128
            else None
        )
        padded_heads, required_fmha_ws_bytes = (
            _resolve_trtllm_gen_sparse_mla_padded_heads_with_bytes(
                num_qo_heads,
                self._sparse_mla_top_k,
                usable_workspace_bytes=usable_workspace_bytes,
                batch_size=batch_size,
                q_len=max_q_len,
                num_tokens=query_flat.size(0),
                kv_lora_rank=self._kv_lora_rank,
                qk_rope_head_dim=self._qk_rope_head_dim,
                page_size=self._page_size,
                max_seq_len=self._max_seq_len,
                sm_count=self._sm_count,
                lse_requested=lse is not None,
                q_dtype=query.dtype,
                kv_dtype=self.kv_cache.dtype,
                out_dtype=out.dtype,
            )
        )
        needs_head_pad = padded_heads != num_qo_heads
        # Native TMA output descriptors and split-KV reduction assume packed,
        # 16-byte-aligned output strides; stage non-contiguous or misaligned
        # views independently of head padding so adjacent storage is never
        # overwritten and caller object identity is preserved.
        needs_out_staging = (
            needs_head_pad
            or not out.is_contiguous()
            or (out.numel() > 0 and out.data_ptr() % 16 != 0)
        )

        required_counter_bytes = get_trtllm_gen_multi_ctas_kv_counter_bytes(
            batch_size, padded_heads, self._sm_count
        )
        counter_buffer = multi_ctas_kv_counter_buffer
        if counter_buffer is None or (
            needs_head_pad
            and counter_buffer.numel() * counter_buffer.element_size()
            < required_counter_bytes
        ):
            if query.device.type == "cuda":
                # Functional calls construct a fresh runner per invocation; store
                # zero-once counters on the caller's workspace so repeated calls
                # and CUDA graphs avoid per-call allocation and memset.
                counter_buffer = _get_trtllm_gen_workspace_counter_buffer(
                    self._workspace_buffer,
                    batch_size,
                    padded_heads,
                    self._sm_count,
                    query.device,
                )
            else:
                counter_buffer = self._multi_ctas_kv_counter_buffer
                counter_buffer_bytes = (
                    0
                    if counter_buffer is None
                    else counter_buffer.numel() * counter_buffer.element_size()
                )
                if (
                    counter_buffer is None
                    or counter_buffer_bytes < required_counter_bytes
                ):
                    counter_buffer = _get_trtllm_gen_multi_ctas_kv_counter_buffer(
                        batch_size,
                        padded_heads,
                        self._sm_count,
                        query.device,
                    )
                    self._multi_ctas_kv_counter_buffer = counter_buffer

        if isinstance(
            counter_buffer, torch.Tensor
        ) and _tensors_share_overlapping_memory(self._workspace_buffer, counter_buffer):
            raise ValueError(
                "workspace_buffer and multi_ctas_kv_counter_buffer must not share "
                "overlapping memory for trtllm-gen backend."
            )
        _check_trtllm_gen_sink_aliasing(
            sink,
            multi_ctas_kv_counter_buffer=(
                counter_buffer if isinstance(counter_buffer, torch.Tensor) else None
            ),
        )

        if needs_head_pad:
            q_elem = query_flat.element_size()
            o_elem = out.element_size()
            num_tokens_q = query_flat.size(0)
            sink_contig = (
                None
                if sink is None
                else (sink if sink.is_contiguous() else sink.contiguous())
            )
            query_exec_bytes = (
                (num_tokens_q * padded_heads * query_flat.size(2) * q_elem + 15) // 16
            ) * 16
            out_exec_bytes = (
                (num_tokens_q * padded_heads * out.size(-1) * o_elem + 15) // 16
            ) * 16
            sinks_exec_bytes = (
                ((padded_heads * 4 + 15) // 16) * 16 if sink_contig is not None else 0
            )
            staging_bytes = query_exec_bytes + out_exec_bytes + sinks_exec_bytes
            can_use_fused_cpp_pad = (
                self._padded_native_run is not None
                and self._native_run is self._default_native_run
                and query_flat.device.type == "cuda"
                and query_flat.is_contiguous()
                and query_flat.data_ptr() % 16 == 0
                and (query_flat.size(2) * q_elem) % 16 == 0
                and out.is_contiguous()
                and out.data_ptr() % 16 == 0
                and (out.size(-1) * o_elem) % 16 == 0
                and usable_workspace_bytes is not None
                and usable_workspace_bytes
                >= required_fmha_ws_bytes + staging_bytes + 64
                and _workspace_disjoint_from_tensors(
                    self._workspace_buffer,
                    query_flat,
                    self.kv_cache,
                    block_tables,
                    seq_lens,
                    out,
                    lse,
                    sink_contig,
                    cum_seq_lens_q,
                    sparse_mla_top_k_lens,
                    counter_buffer,
                    bmm1_scale if isinstance(bmm1_scale, torch.Tensor) else None,
                    bmm2_scale if isinstance(bmm2_scale, torch.Tensor) else None,
                )
            )
            if can_use_fused_cpp_pad:
                self._execute_padded(
                    query=query_flat,
                    kv_cache=self.kv_cache,
                    out=out.reshape(num_tokens_q, num_qo_heads, out.size(-1)),
                    block_tables=block_tables,
                    seq_lens=seq_lens,
                    batch_size=batch_size,
                    max_q_len=max_q_len,
                    counter_buffer=counter_buffer,
                    bmm1_scale=bmm1_scale,
                    bmm2_scale=bmm2_scale,
                    sinks=sink_contig,
                    cum_seq_lens_q=cum_seq_lens_q,
                    skip_softmax_threshold_scale_factor=self.skip_softmax_threshold_scale_factor,
                    lse=lse,
                    lse_base_e=self.return_lse_base == "basee",
                    sparse_mla_top_k_lens=sparse_mla_top_k_lens,
                    padded_heads=padded_heads,
                )
                return out

            use_vec16_pad = (
                query_flat.device.type == "cuda"
                and query_flat.is_contiguous()
                and query_flat.data_ptr() % 16 == 0
                and (query_flat.size(2) * q_elem) % 16 == 0
            )
            if use_vec16_pad:
                query_exec = torch.empty(
                    (num_tokens_q, padded_heads, query_flat.size(2)),
                    dtype=query_flat.dtype,
                    device=query_flat.device,
                )
                if query_exec.data_ptr() % 16 == 0:
                    get_trtllm_gen_fmha_module()._mla_pad_query_heads(
                        query_flat, query_exec, self._enable_pdl
                    )
                else:
                    query_exec.zero_()
                    query_exec[:, :num_qo_heads, :].copy_(query_flat)
            else:
                query_exec = torch.zeros(
                    (num_tokens_q, padded_heads, query_flat.size(2)),
                    dtype=query_flat.dtype,
                    device=query_flat.device,
                )
                query_exec[:, :num_qo_heads, :].copy_(query_flat)
            lse_exec = (
                torch.empty(
                    (lse.size(0), padded_heads),
                    dtype=lse.dtype,
                    device=lse.device,
                )
                if lse is not None
                else None
            )
            if sink_contig is not None:
                sinks_exec = torch.zeros(
                    (padded_heads,),
                    dtype=sink_contig.dtype,
                    device=sink_contig.device,
                )
                sinks_exec[:num_qo_heads].copy_(sink_contig)
            else:
                sinks_exec = None
        else:
            query_exec = _ensure_tma_aligned_query(query_flat)
            lse_exec = lse
            sinks_exec = (
                None
                if sink is None
                else (sink if sink.is_contiguous() else sink.contiguous())
            )

        if needs_out_staging:
            out_exec = torch.empty(
                out.shape[:-2] + (padded_heads, out.shape[-1]),
                dtype=out.dtype,
                device=out.device,
            )
        else:
            out_exec = out

        self._execute(
            query=query_exec,
            kv_cache=self.kv_cache,
            out=out_exec,
            block_tables=block_tables,
            seq_lens=seq_lens,
            batch_size=batch_size,
            max_q_len=max_q_len,
            counter_buffer=counter_buffer,
            bmm1_scale=bmm1_scale,
            bmm2_scale=bmm2_scale,
            sinks=sinks_exec,
            cum_seq_lens_q=cum_seq_lens_q,
            skip_softmax_threshold_scale_factor=self.skip_softmax_threshold_scale_factor,
            lse=lse_exec,
            lse_base_e=self.return_lse_base == "basee",
            sparse_mla_top_k_lens=sparse_mla_top_k_lens,
        )
        if needs_out_staging:
            use_vec16_unpad = (
                needs_head_pad
                and out.device.type == "cuda"
                and out.is_contiguous()
                and out.data_ptr() % 16 == 0
                and out_exec.data_ptr() % 16 == 0
                and (out.size(-1) * out.element_size()) % 16 == 0
            )
            if use_vec16_unpad:
                get_trtllm_gen_fmha_module()._mla_unpad_output_heads(
                    out_exec.reshape(query_flat.size(0), padded_heads, out.size(-1)),
                    out.reshape(query_flat.size(0), num_qo_heads, out.size(-1)),
                    self._enable_pdl,
                )
            else:
                out.copy_(out_exec[..., :num_qo_heads, :])
        if needs_head_pad and lse is not None and lse_exec is not None:
            lse.copy_(lse_exec[:, :num_qo_heads])
        return out

    def _execute_padded(
        self,
        *,
        query,
        kv_cache,
        out,
        block_tables,
        seq_lens,
        batch_size,
        max_q_len,
        counter_buffer,
        bmm1_scale,
        bmm2_scale,
        sinks,
        cum_seq_lens_q,
        skip_softmax_threshold_scale_factor,
        lse,
        lse_base_e,
        sparse_mla_top_k_lens=None,
        padded_heads: int,
    ) -> None:
        assert self._padded_native_run is not None
        self._padded_native_run(
            out,
            None,  # out_scale_factor
            query,
            kv_cache,  # key_cache
            kv_cache,  # value_cache
            self._workspace_buffer,
            counter_buffer,
            block_tables,
            seq_lens,
            max_q_len,
            self._max_seq_len,
            bmm1_scale,
            bmm2_scale,
            -1,  # o_sf_scale
            -1,  # o_sf_vec_size
            0,  # o_sf_start_index
            batch_size,
            -1,  # window_left
            self._sparse_mla_top_k,
            self._sm_count,
            self._enable_pdl,
            self._workspace_buffer.numel() * self._workspace_buffer.element_size(),
            sinks,
            cum_seq_lens_q,
            None,  # key_block_scales
            None,  # value_block_scales
            skip_softmax_threshold_scale_factor,
            self._uses_shared_paged_kv_idx,
            lse,
            1.0 / log2e if lse_base_e else 1.0,
            0 if lse is None else lse.stride(0),
            0 if lse is None else lse.stride(1),
            False,  # enable_block_sparse_attention
            sparse_mla_top_k_lens,
            0,  # bf16q_fp8kv_transform_mode
            self._use_fp16_softmax,
            padded_heads,
        )

    def _execute(
        self,
        *,
        query,
        kv_cache,
        out,
        block_tables,
        seq_lens,
        batch_size,
        max_q_len,
        counter_buffer,
        bmm1_scale,
        bmm2_scale,
        sinks,
        cum_seq_lens_q,
        skip_softmax_threshold_scale_factor,
        lse,
        lse_base_e,
        sparse_mla_top_k_lens=None,
    ) -> None:
        """Lower dynamic options and launch using the shared native configuration.

        Adapters lower device scales at their execution boundary: once per
        functional invocation or wrapper run. Profiling reuses the functional
        conversion; graph replay retains the device conversion operation.
        """
        self._native_run(
            out,
            None,  # out_scale_factor
            query,
            kv_cache,  # key_cache
            kv_cache,  # value_cache
            self._workspace_buffer,
            counter_buffer,
            block_tables,
            seq_lens,
            max_q_len,
            self._max_seq_len,
            bmm1_scale,
            bmm2_scale,
            -1,  # o_sf_scale
            -1,  # o_sf_vec_size
            0,  # o_sf_start_index
            batch_size,
            -1,  # window_left
            self._sparse_mla_top_k,
            self._sm_count,
            self._enable_pdl,
            self._workspace_buffer.numel() * self._workspace_buffer.element_size(),
            sinks,
            cum_seq_lens_q,
            None,  # key_block_scales
            None,  # value_block_scales
            skip_softmax_threshold_scale_factor,
            self._uses_shared_paged_kv_idx,
            lse,
            1.0 / log2e if lse_base_e else 1.0,
            0 if lse is None else lse.stride(0),
            0 if lse is None else lse.stride(1),
            False,  # enable_block_sparse_attention
            sparse_mla_top_k_lens,
            0,  # bf16q_fp8kv_transform_mode
            self._use_fp16_softmax,
        )

    # Autotuning support

    def configure_tuning(self, *, cache_key: tuple, run_options: dict) -> None:
        """Bind scalar options for profiling the already prepared workload.

        The selection policy owns workload identity and calls this outside the
        warmed execution path. Query, KV, output, LSE and sinks remain call-local
        inputs, so a cached selection never captures another request's tensors.
        """
        if any(isinstance(value, torch.Tensor) for value in run_options.values()):
            raise TypeError("Planned tuning options must not contain tensors.")
        self._planned_tuning_key = cache_key
        self._planned_run_options = dict(run_options)

    def _supports_batch_workspace(self, inputs, batch_size: int) -> bool:
        if self._is_planned:
            out = _prepare_trtllm_gen_mla_output(
                inputs[2],
                (self._total_q, self._num_heads, self._kv_lora_rank),
                self.device,
            )
            return bool(out.is_contiguous())
        query = inputs[0]
        if query.ndim != 4:
            return True
        usable_workspace_bytes = _trtllm_gen_usable_workspace_bytes(
            self._workspace_buffer
        )
        out_dtype = inputs[3].dtype if len(inputs) >= 4 else torch.bfloat16
        _, required_workspace_bytes = (
            _resolve_trtllm_gen_sparse_mla_padded_heads_with_bytes(
                query.size(2),
                self._sparse_mla_top_k,
                usable_workspace_bytes=usable_workspace_bytes,
                batch_size=batch_size,
                q_len=query.size(1),
                num_tokens=batch_size * query.size(1),
                kv_lora_rank=self._kv_lora_rank,
                qk_rope_head_dim=self._qk_rope_head_dim,
                page_size=self._page_size,
                max_seq_len=self._max_seq_len,
                sm_count=self._sm_count,
                lse_requested=self._writes_lse(),
                q_dtype=query.dtype,
                kv_dtype=self.kv_cache.dtype,
                out_dtype=out_dtype,
            )
        )
        return required_workspace_bytes <= usable_workspace_bytes

    def get_valid_tactics(self, inputs, profile) -> List[int]:
        batch_size = 0 if self._is_planned else int(inputs[0].size(0))
        return [-1] if self._supports_batch_workspace(inputs, batch_size) else []

    def validate_tactic(self, inputs, tactic) -> bool:
        if tactic != -1:
            return False
        batch_size = 0 if self._is_planned else int(inputs[0].size(0))
        return self._supports_batch_workspace(inputs, batch_size)

    def validate_tactic_for_profile(self, inputs, tactic, profile) -> bool:
        if tactic != -1:
            return False
        if self._is_planned:
            return self._supports_batch_workspace(inputs, 0)
        batch_size = int(profile.get_opt_shapes()[0][0])
        return self._supports_batch_workspace(inputs, batch_size)

    def get_cache_key_extras(self, inputs):
        if self._is_planned:
            return ("planned", self._planned_tuning_key)

        q, _, _, out = inputs[:4]
        sink = _normalize_optional_mla_sink(self.sinks, "trtllm-gen")
        sinks_key: Optional[tuple] = (
            None if sink is None else ((tuple(sink.shape), sink.dtype),)
        )
        return (
            q.dtype,
            self.kv_cache.dtype,
            out.dtype,
            self._qk_nope_head_dim,
            self._kv_lora_rank,
            self._qk_rope_head_dim,
            self._page_size,
            _round_to_seq_len_bucket(self._max_seq_len),
            self._sparse_mla_top_k,
            self._is_var_seq,
            self._uses_shared_paged_kv_idx,
            self._enable_pdl,
            (
                "bmm1_tensor"
                if isinstance(self._bmm1_scale, torch.Tensor)
                else "bmm1_float"
            ),
            (
                "bmm2_tensor"
                if isinstance(self._bmm2_scale, torch.Tensor)
                else "bmm2_float"
            ),
            sinks_key,
            self.skip_softmax_threshold_scale_factor,
            self._writes_lse(),
            len(inputs) == 5,
            bool(self._use_fp16_softmax),
        )

    def __hash__(self):
        # The default `TunableRunner.__hash__` walks `self.__dict__` and falls
        # back to `id(...)` for unhashable values; our kv_cache / workspace /
        # sinks attributes are tensors or lists whose `id()` differs per
        # dispatcher call, which would poison the autotune cache key. All
        # tactic-determining state is already captured by
        # `get_cache_key_extras`, so return a class-stable hash here.
        return hash(type(self))


def _get_q_layout(qo_indptr: torch.Tensor) -> tuple[int, int, int, bool, int]:
    if qo_indptr.ndim != 1:
        raise _BackendPlanUnsupportedError(
            f"trtllm-gen backend expects cum_seq_lens_q.ndim == 1, got {qo_indptr.ndim}."
        )
    if qo_indptr.numel() < 2:
        raise _BackendPlanUnsupportedError(
            "trtllm-gen backend expects cum_seq_lens_q to contain at least two entries."
        )

    qo_indptr_host = qo_indptr.to(device="cpu", dtype=torch.int64)
    if int(qo_indptr_host[0].item()) != 0:
        raise _BackendPlanUnsupportedError(
            "trtllm-gen backend expects cum_seq_lens_q to start at zero."
        )
    q_lens = qo_indptr_host[1:] - qo_indptr_host[:-1]
    if torch.any(q_lens < 0).item():
        raise _BackendPlanUnsupportedError(
            "trtllm-gen backend expects nondecreasing cum_seq_lens_q."
        )
    max_q_len = int(q_lens.max().item())
    if max_q_len <= 0:
        raise _BackendPlanUnsupportedError(
            f"trtllm-gen backend expects positive query length, got {max_q_len}."
        )
    q_len = int(q_lens[0].item())
    is_uniform = not torch.any(q_lens != q_len).item()
    batch_size = qo_indptr.numel() - 1
    total_q = int(qo_indptr_host[-1].item())
    return batch_size, total_q, max_q_len, is_uniform, q_len


def _check_trtllm_gen_mla_shape(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    *,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    page_size: int,
    block_tables: torch.Tensor,
    batch_size: Optional[int] = None,
    max_q_len: Optional[int] = None,
) -> torch.Tensor:
    # The adapter retains its narrower planned dimensions and dense metadata
    # contract; structural checks are shared with functional MLA backends.
    if (kv_lora_rank, qk_rope_head_dim) not in _SUPPORTED_MLA_DIMENSIONS:
        raise ValueError(
            "Unsupported MLA dimensions for trtllm-gen backend, got "
            f"kv_lora_rank={kv_lora_rank} and qk_rope_head_dim={qk_rope_head_dim}."
        )
    kv_cache = _check_mla_query_kv_shape(
        query, kv_cache, kv_lora_rank, qk_rope_head_dim, batch_size, max_q_len
    )
    if query.ndim == 4:
        batch_size = query.shape[0]
    _check_mla_dense_page_table_shape(block_tables, batch_size, page_size, True, False)
    if block_tables.shape[-1] == 0:
        raise ValueError("Expected block_tables to have positive width.")
    if page_size <= 0:
        raise ValueError(f"Expected positive page_size, got {page_size}.")
    return kv_cache


def _trtllm_gen_sparse_mla_min_padded_heads(
    num_heads_q: int, sparse_mla_top_k: int
) -> int:
    """Minimum execution head width used by the sparse MLA padding policy."""
    if sparse_mla_top_k <= 0 or not (64 < num_heads_q < 128):
        return num_heads_q
    return 96 if num_heads_q <= 96 else 128


def _trtllm_gen_sparse_mla_padded_heads(
    num_heads_q: int,
    sparse_mla_top_k: int,
    *,
    num_tokens: int = 1,
    sm_count: int = 0,
    qk_rope_head_dim: int = 64,
    q_dtype: torch.dtype = torch.bfloat16,
    max_seq_len: int = 0,
) -> int:
    """Return the preferred native head count for TRTLLM-GEN sparse MLA execution."""
    if sparse_mla_top_k <= 0 or not (64 < num_heads_q < 128):
        return num_heads_q
    effective_kv = (
        min(max_seq_len, sparse_mla_top_k) if max_seq_len > 0 else sparse_mla_top_k
    )
    if q_dtype == torch.bfloat16 and qk_rope_head_dim == 0 and effective_kv > 512:
        max_kv_splits = (effective_kv + 255) // 256
        threshold_mul = max(16, min(48, 6 * max_kv_splits))
    else:
        threshold_mul = 16
    if sm_count > 0 and num_tokens * threshold_mul > sm_count:
        return 128
    return 96 if num_heads_q <= 96 else 128


_TRTLLM_GEN_SPARSE_MLA_SCRATCH_UPPER_PER_SM = 64 * 8 + 64 * 512 * 2


def _resolve_trtllm_gen_sparse_mla_padded_heads_with_bytes(
    num_heads_q: int,
    sparse_mla_top_k: int,
    *,
    usable_workspace_bytes: Optional[int] = None,
    batch_size: int = 1,
    q_len: int = 1,
    num_tokens: Optional[int] = None,
    kv_lora_rank: int = 512,
    qk_rope_head_dim: int = 64,
    page_size: int = 32,
    max_seq_len: int = 0,
    sm_count: int = 0,
    lse_requested: bool = False,
    q_dtype: torch.dtype = torch.bfloat16,
    kv_dtype: torch.dtype = torch.bfloat16,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[int, int]:
    """Resolve native head width and required (or conservative upper-bound) workspace bytes."""
    resolved_tokens = batch_size * q_len if num_tokens is None else num_tokens
    preferred = _trtllm_gen_sparse_mla_padded_heads(
        num_heads_q,
        sparse_mla_top_k,
        num_tokens=resolved_tokens,
        sm_count=sm_count,
        qk_rope_head_dim=qk_rope_head_dim,
        q_dtype=q_dtype,
        max_seq_len=max_seq_len,
    )
    if (
        usable_workspace_bytes is None
        or sparse_mla_top_k <= 0
        or not (64 < num_heads_q < 128)
    ):
        required = _trtllm_gen_mla_required_workspace_bytes(
            batch_size=batch_size,
            q_len=q_len,
            padded_heads=preferred,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            page_size=page_size,
            max_seq_len=max_seq_len,
            sparse_mla_top_k=sparse_mla_top_k,
            sm_count=sm_count,
            lse_requested=lse_requested,
            q_dtype=q_dtype,
            kv_dtype=kv_dtype,
            out_dtype=out_dtype,
        )
        return preferred, required

    if kv_lora_rank <= 512:
        lse_upper = (
            _trtllm_gen_mla_lse_workspace_bytes(batch_size, preferred, q_len)
            if lse_requested
            else 0
        )
        scratch_upper = (
            0
            if (sm_count <= 0 or max_seq_len <= 0 or batch_size * q_len > sm_count)
            else _TRTLLM_GEN_SPARSE_MLA_SCRATCH_UPPER_PER_SM * sm_count
        )
        upper_bound = lse_upper + scratch_upper
        if usable_workspace_bytes >= upper_bound:
            return preferred, upper_bound

    candidates = [preferred]
    if preferred == 128 and num_heads_q <= 96:
        candidates.append(96)
    min_heads = _trtllm_gen_sparse_mla_min_padded_heads(num_heads_q, sparse_mla_top_k)
    if min_heads not in candidates:
        candidates.append(min_heads)

    last_required = 0
    for cand in candidates:
        last_required = _trtllm_gen_mla_required_workspace_bytes(
            batch_size=batch_size,
            q_len=q_len,
            padded_heads=cand,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            page_size=page_size,
            max_seq_len=max_seq_len,
            sparse_mla_top_k=sparse_mla_top_k,
            sm_count=sm_count,
            lse_requested=lse_requested,
            q_dtype=q_dtype,
            kv_dtype=kv_dtype,
            out_dtype=out_dtype,
        )
        if last_required <= usable_workspace_bytes:
            return cand, last_required
    return candidates[-1], last_required


def _resolve_trtllm_gen_sparse_mla_padded_heads(
    num_heads_q: int,
    sparse_mla_top_k: int,
    *,
    usable_workspace_bytes: Optional[int] = None,
    batch_size: int = 1,
    q_len: int = 1,
    num_tokens: Optional[int] = None,
    kv_lora_rank: int = 512,
    qk_rope_head_dim: int = 64,
    page_size: int = 32,
    max_seq_len: int = 0,
    sm_count: int = 0,
    lse_requested: bool = False,
    q_dtype: torch.dtype = torch.bfloat16,
    kv_dtype: torch.dtype = torch.bfloat16,
    out_dtype: torch.dtype = torch.bfloat16,
) -> int:
    """Resolve native sparse-MLA head width while preserving workspace feasibility."""
    if (
        usable_workspace_bytes is None
        or sparse_mla_top_k <= 0
        or not (64 < num_heads_q < 128)
    ):
        resolved_tokens = batch_size * q_len if num_tokens is None else num_tokens
        return _trtllm_gen_sparse_mla_padded_heads(
            num_heads_q,
            sparse_mla_top_k,
            num_tokens=resolved_tokens,
            sm_count=sm_count,
            qk_rope_head_dim=qk_rope_head_dim,
            q_dtype=q_dtype,
            max_seq_len=max_seq_len,
        )
    padded_heads, _ = _resolve_trtllm_gen_sparse_mla_padded_heads_with_bytes(
        num_heads_q,
        sparse_mla_top_k,
        usable_workspace_bytes=usable_workspace_bytes,
        batch_size=batch_size,
        q_len=q_len,
        num_tokens=num_tokens,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        page_size=page_size,
        max_seq_len=max_seq_len,
        sm_count=sm_count,
        lse_requested=lse_requested,
        q_dtype=q_dtype,
        kv_dtype=kv_dtype,
        out_dtype=out_dtype,
    )
    return padded_heads


def _trtllm_gen_mla_incompatibility_reason(
    num_heads_q: int,
    block_size: int,
    *,
    has_var_q: bool = False,
    lse_requested: bool = False,
    causal: bool = True,
    max_q_len: int = 1,
    sparse_mla_top_k: int = 0,
    kv_lora_rank: Optional[int] = None,
    qk_rope_head_dim: Optional[int] = None,
    q_dtype: Optional[torch.dtype] = None,
    kv_dtype: Optional[torch.dtype] = None,
) -> Optional[str]:
    """Native restrictions shared by functional selection and wrapper planning.

    Uses host facts only: no executable acquisition or metadata preparation.
    Wrapper-only feature restrictions are checked by the wrapper adapter.
    """
    if not causal and max_q_len > 1:
        return "trtllm-gen supports multi-Q only with causal=True."
    if has_var_q and lse_requested:
        return "trtllm-gen MLA does not support return_lse/lse with cum_seq_lens_q"
    if 64 < num_heads_q < 128 and sparse_mla_top_k <= 0:
        return (
            "trtllm-gen MLA decode does not support 64 < num_heads_q < 128; "
            f"got num_heads_q={num_heads_q}."
        )
    if sparse_mla_top_k > 0:
        if (
            kv_lora_rank is not None
            and qk_rope_head_dim is not None
            and (kv_lora_rank, qk_rope_head_dim) not in _SUPPORTED_SPARSE_MLA_DIMENSIONS
        ):
            return (
                "trtllm-gen sparse MLA requires (kv_lora_rank, qk_rope_head_dim) in "
                f"{sorted(_SUPPORTED_SPARSE_MLA_DIMENSIONS)}, got "
                f"({kv_lora_rank}, {qk_rope_head_dim})."
            )
        if (
            q_dtype is not None
            and kv_dtype is not None
            and (
                q_dtype != kv_dtype
                or q_dtype not in (torch.bfloat16, torch.float8_e4m3fn)
            )
        ):
            return (
                "trtllm-gen sparse MLA requires matching bfloat16 or float8_e4m3fn "
                f"query and KV tensors, got q_dtype={q_dtype} and kv_dtype={kv_dtype}."
            )
    if block_size not in (32, 64):
        return f"trtllm-gen requires block_size in (32, 64), got {block_size}"
    return None
