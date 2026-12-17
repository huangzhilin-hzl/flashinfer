"""Shared internal MLA utilities without backend dependencies."""

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple, Union

import torch

from ..utils import _check_block_tables_shape


def _normalize_optional_mla_sink(
    sinks: Optional[Union[List[torch.Tensor], Tuple[torch.Tensor, ...], torch.Tensor]],
    backend_name: str,
) -> Optional[torch.Tensor]:
    if sinks is None:
        return None
    if isinstance(sinks, (list, tuple)):
        if len(sinks) != 1:
            raise ValueError(
                f"{backend_name} expects sinks to be a single tensor or a "
                f"length-1 list/tuple; got len={len(sinks)}."
            )
        sinks = sinks[0]
    if not isinstance(sinks, torch.Tensor):
        raise TypeError(
            f"{backend_name} expects sinks to be a torch.Tensor or a "
            f"length-1 list/tuple of torch.Tensor; got {type(sinks).__name__}."
        )
    return sinks


def _round_to_seq_len_bucket(x: int) -> int:
    """Power-of-2 bucket for max_seq_len in autotune cache keys.

    Collapses small variations across deployments so they can share cache
    entries (e.g., max_seq_len=16385 and 32768 hash to the same bucket).
    """
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()


@dataclass(frozen=True)
class MLAHeadDimensions:
    """
    The dimensions of a single MLA head.

    Args:
        qk_nope_head_dim (int): The number of input channels without positional information in non-absorb mode.
        qk_rope_head_dim (int): The number of channels carrying positional information for both absorb and non-absorb modes.
        v_head_dim (int): The number of value channels, which is also the output head dimension in non-absorb mode.
        kv_lora_rank (int): The dimension of the compressed key-value representation across heads.
    """

    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    kv_lora_rank: int


deepseek_mla_dimensions = MLAHeadDimensions(
    qk_nope_head_dim=128,
    qk_rope_head_dim=64,
    v_head_dim=128,
    kv_lora_rank=512,
)

smaller_mla_dimensions = MLAHeadDimensions(
    qk_nope_head_dim=64,
    qk_rope_head_dim=64,
    v_head_dim=128,
    kv_lora_rank=256,
)

compact_query_mla_dimensions = MLAHeadDimensions(
    qk_nope_head_dim=64,
    qk_rope_head_dim=64,
    v_head_dim=128,
    kv_lora_rank=512,
)

nope_mla_dimensions = MLAHeadDimensions(
    qk_nope_head_dim=256,
    qk_rope_head_dim=0,
    v_head_dim=256,
    kv_lora_rank=512,
)

supported_mla_head_dimensions = [
    deepseek_mla_dimensions,
    smaller_mla_dimensions,
    compact_query_mla_dimensions,
    nope_mla_dimensions,
]

# Preserve the public type identity after moving its implementation.
MLAHeadDimensions.__module__ = "flashinfer.mla._core"


def _has_overlapping_strides(tensor: torch.Tensor) -> bool:
    """Return True if a tensor view may alias multiple logical elements to one slot."""
    if tensor.numel() <= 1:
        return False
    active: List[Tuple[int, int]] = []
    for size, stride in zip(tensor.shape, tensor.stride(), strict=True):
        if size <= 1:
            continue
        if stride <= 0:
            return True
        active.append((stride, size))
    while True:
        if len(active) <= 1:
            return False
        active.sort()
        # Equal strides on two active dims always collide at offset `stride`.
        for i in range(len(active) - 1):
            if active[i][0] == active[i + 1][0]:
                return True
        # Exact coalescing: (s, n) + (s * n, m) <-> (s, n * m).
        merged = False
        for i in range(len(active)):
            si, ni = active[i]
            target = si * ni
            for j in range(i + 1, len(active)):
                if active[j][0] == target:
                    active[i] = (si, ni * active[j][1])
                    active.pop(j)
                    merged = True
                    break
            if merged:
                break
        if merged:
            continue
        # Exact suffix peel: largest stride strictly exceeds max span of rest.
        rest_span = sum((n - 1) * s for s, n in active[:-1])
        if active[-1][0] > rest_span:
            active.pop()
            continue
        # Exact prefix peel: smallest dim's span sits strictly below gcd of rest.
        if len(active) >= 3:
            s0, n0 = active[0]
            rest_gcd = math.gcd(*(s for s, _ in active[1:]))
            if (n0 - 1) * s0 < rest_gcd:
                active.pop(0)
                continue
        break
    if len(active) == 2:
        # Exact 2D overlap criterion: delta_i * s0 == delta_j * s1 with
        # 1 <= delta_i < n0 and 1 <= delta_j < n1 has a solution iff the
        # minimal positive solution (s1 / gcd, s0 / gcd) fits within (n0, n1).
        (s0, n0), (s1, n1) = active
        g = math.gcd(s0, s1)
        return (s1 // g) < n0 and (s0 // g) < n1
    # Conservative fallback for irreducible >=3D layouts (suffix peel already
    # verified active[-1][0] <= rest_span).
    return True


def _normalize_mla_kv_cache(kv_cache: torch.Tensor) -> torch.Tensor:
    """Expose the native KV head axis without copying caller storage."""
    if kv_cache.ndim == 3:
        return kv_cache.unsqueeze(1)
    if kv_cache.ndim != 4:
        raise ValueError(f"Expected kv_cache.ndim == 3 or 4, got {kv_cache.ndim}")
    if kv_cache.shape[1] != 1:
        raise ValueError(
            "Expected MLA kv_cache to have 1 KV head (shape[1] == 1), "
            f"got {kv_cache.shape[1]} (shape={tuple(kv_cache.shape)})"
        )
    return kv_cache


def _check_mla_query_kv_shape(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    batch_size: Optional[int] = None,
    max_q_len: Optional[int] = None,
) -> torch.Tensor:
    """Validate common query/KV shapes and expose 4D KV storage."""
    if query.ndim == 4:
        qk_head_dim = query.shape[-1]
    elif query.ndim == 3:
        if batch_size is None or max_q_len is None:
            raise ValueError(
                "batch_size and max_q_len are required when query.ndim == 3"
            )
        _, _, qk_head_dim = query.shape
    else:
        raise ValueError(f"Expected query.ndim == 3 or 4, got {query.ndim}")

    kv_cache = _normalize_mla_kv_cache(kv_cache)
    if kv_cache.shape[2] <= 0:
        raise ValueError(
            "Expected MLA kv_cache to have positive page_size (shape[2] > 0), "
            f"got {kv_cache.shape[2]} (shape={tuple(kv_cache.shape)})"
        )
    if kv_cache.device != query.device:
        raise ValueError(
            "Expected query and kv_cache to be on the same device, "
            f"got {query.device} and {kv_cache.device}"
        )

    is_deepseek_dimensions = (
        kv_lora_rank == deepseek_mla_dimensions.kv_lora_rank
        and qk_rope_head_dim == deepseek_mla_dimensions.qk_rope_head_dim
    )
    is_smaller_mla_dimensions = (
        kv_lora_rank == smaller_mla_dimensions.kv_lora_rank
        and qk_rope_head_dim == smaller_mla_dimensions.qk_rope_head_dim
    )
    is_nope_mla_dimensions = (
        kv_lora_rank == nope_mla_dimensions.kv_lora_rank
        and qk_rope_head_dim == nope_mla_dimensions.qk_rope_head_dim
    )
    if not (
        is_deepseek_dimensions or is_smaller_mla_dimensions or is_nope_mla_dimensions
    ):
        raise ValueError(
            f"Unsupported MLA dimensions, got kv_lora_rank={kv_lora_rank} and qk_rope_head_dim={qk_rope_head_dim}, supported dimensions are: {supported_mla_head_dimensions}"
        )

    ckv_dim = kv_cache.shape[3]
    expected_qk_head_dim = kv_lora_rank + qk_rope_head_dim
    if qk_head_dim != expected_qk_head_dim or ckv_dim != expected_qk_head_dim:
        raise ValueError(
            f"Expected head dim {expected_qk_head_dim} for query and kv_cache, got {qk_head_dim} and {ckv_dim}"
        )

    return kv_cache


def _check_mla_dense_page_table_shape(
    page_table: torch.Tensor,
    num_seqs: int,
    page_size: int,
    uses_shared_paged_kv_idx: bool,
    require_aligned_block_table: bool,
) -> None:
    """Validate dense page mappings with the caller's layout/alignment policy."""
    _check_block_tables_shape(page_table, uses_shared_paged_kv_idx)
    B_block_table = page_table.shape[0]
    block_num = page_table.shape[-1]
    block_size = page_size
    if num_seqs != B_block_table:
        raise ValueError(
            f"Expected batch size {num_seqs} for query and block_table, got {num_seqs} and {B_block_table}"
        )
    if require_aligned_block_table and block_num % (128 / block_size) != 0:
        raise ValueError(
            f"Expected block_num % (128 / block_size) == 0, got {block_num=} and {block_size=}"
        )


def _check_mla_sparse_index_shape(
    query: torch.Tensor, page_table: torch.Tensor, sparse_mla_top_k: int
) -> None:
    """Validate sparse indices for an already validated uniform or flat query."""
    page_table_shape = page_table.shape
    expected_page_table_shape = (
        (query.size(0), sparse_mla_top_k)
        if query.ndim == 3
        else (query.size(0), query.size(1), sparse_mla_top_k)
    )
    if page_table_shape != expected_page_table_shape:
        raise ValueError(
            "Expected page_table.shape == "
            f"{expected_page_table_shape}" + f", got {page_table_shape}"
        )
