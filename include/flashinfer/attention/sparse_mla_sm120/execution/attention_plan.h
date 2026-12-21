// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "../model/model_type.h"
#include "prefill_result.h"

namespace flashinfer::sparse_mla_sm120::execution {

constexpr int DecodeMaxHeads = 128;
constexpr int FixedPageSize = 64;
constexpr bool runtime_page(ModelType model) {
  return model == ModelType::DSV4 || is_dsv41(model) || model == ModelType::DSV3_2 ||
         model == ModelType::GLM_NSA || model == ModelType::GLM53_NOPE ||
         model == ModelType::DOTS3_SWA;
}

constexpr bool main_page_supported(ModelType model, int page) {
  return runtime_page(model) ? page > 0 : page == FixedPageSize;
}

template <ModelType MT, int Variant, typename F>
PrefillLaunchResult visit_prefill_heads(int heads, F&& call) {
  constexpr bool inline_scale =
      MT == ModelType::DSV3_2 || MT == ModelType::GLM_NSA || MT == ModelType::GLM53_NOPE;
  constexpr bool sg = Variant == 1;
  constexpr bool mg = Variant == 2 || Variant == 3;
  constexpr bool swap = Variant == 4;
#define HEAD(H) \
  if (heads == H) return call(std::integral_constant<int, H>{});
  if constexpr ((sg && (inline_scale || is_dsv41(MT) || MT == ModelType::DOTS3_SWA)) ||
                (mg && MT == ModelType::DSV4)) {
    HEAD(8) HEAD(16)
  }
  if constexpr ((sg && (is_dsv41(MT) || MT == ModelType::DOTS3_SWA)) ||
                (mg && (inline_scale || MT == ModelType::DSV4))) {
    HEAD(32) HEAD(64)
  }
  if constexpr (swap && inline_scale) {
    HEAD(64) HEAD(128)
  }
  if constexpr (mg && (inline_scale || MT == ModelType::DSV4)) {
    HEAD(128)
  }
#undef HEAD
  // Runtime-head-count instantiation (NUM_HEADS == 0) covers all remaining
  // 1 <= heads <= DecodeMaxHeads for SG and MG prefill; swapAB stays {64, 128}.
  if constexpr (sg && inline_scale) {
    if (heads >= 1 && heads < 16) return call(std::integral_constant<int, 0>{});
  }
  if constexpr (Variant == 2 && inline_scale) {
    if (heads > 16 && heads <= DecodeMaxHeads) return call(std::integral_constant<int, 0>{});
  }
  if constexpr ((sg && (is_dsv41(MT) || MT == ModelType::DOTS3_SWA)) ||
                (mg && MT == ModelType::DSV4)) {
    if (heads >= 1 && heads <= DecodeMaxHeads) return call(std::integral_constant<int, 0>{});
  }
  return false;
}

inline int resolve_prefill_heads(ModelType model, int variant, int heads) {
  int specialized = -1;
  auto record = [&](auto head) {
    specialized = decltype(head)::value;
    return true;
  };
#define MODEL(M)                                           \
  case ModelType::M:                                       \
    if (variant == 1)                                      \
      visit_prefill_heads<ModelType::M, 1>(heads, record); \
    else if (variant == 4)                                 \
      visit_prefill_heads<ModelType::M, 4>(heads, record); \
    else if (variant == 3)                                 \
      visit_prefill_heads<ModelType::M, 3>(heads, record); \
    else                                                   \
      visit_prefill_heads<ModelType::M, 2>(heads, record); \
    return specialized
  switch (model) {
    MODEL(DSV3_2);
    MODEL(DSV4);
    MODEL(GLM_NSA);
    MODEL(GLM53_NOPE);
    MODEL(DOTS3_SWA);
    MODEL(DSV4_1);
    MODEL(DSV4_1_INLINE);
  }
#undef MODEL
  return -1;
}

inline bool has_prefill_heads(ModelType model, int variant, int heads) {
  return resolve_prefill_heads(model, variant, heads) >= 0;
}

#define SPARSE_MLA_EXTRA_PAGES(F) F(64) F(32) F(2)

template <typename F>
PrefillLaunchResult visit_extra_page(int page, F&& call) {
#define PAGE(P) \
  if (page == P) return call(std::integral_constant<int, P>{});
  SPARSE_MLA_EXTRA_PAGES(PAGE)
#undef PAGE
  return false;
}

template <ModelType MT, typename F>
auto visit_decode_heads(int heads, F&& call) {
#define HEAD(H) \
  if (heads == H) return call(std::integral_constant<int, H>{});
  HEAD(8);
  HEAD(16);
  HEAD(32);
  HEAD(64);
  if constexpr (MT != ModelType::GLM53_NOPE && MT != ModelType::DOTS3_SWA) {
    HEAD(128);
  }
#undef HEAD
  return call(std::integral_constant<int, 0>{});
}

constexpr int decode_scratch_heads(int heads) { return heads == 8 ? 8 : (heads + 15) / 16 * 16; }

enum class NumericRoute : int64_t { FP8, QkBF16PvFP8, FullBF16, NVFP4 };
// Kernel families, independent of whether the call enables the mega prologue
// and epilogue. NVFP4 entries consume the DSV4 packed FP4 cache: Decode uses
// the base head tile, GroupedDecode shares KV across a larger head group, and
// Prefill uses its streaming prefill kernel. The FP8 entries consume homogeneous
// DSV4_1 / DSV4_1_INLINE caches: SplitKVDecode is the cooperative decode kernel,
// while Decode reuses the prefill pipeline without KV splitting. Mixed-cache
// and full-BF16 arithmetic retain separate routes.
enum class Implementation : int64_t {
  Ordinary,
  MixedCache,
  FullBF16,
  Dsv4Nvfp4Decode,
  Dsv4Nvfp4GroupedDecode,
  SG,
  MG,
  FullTile,
  SwapAB,
  Dsv4Nvfp4Prefill,
  Dsv4Fp8SplitKVDecode,
  Dsv4Fp8Decode
};
enum class Merge : int64_t { Direct, Merge2, General, Stage1 };

struct AttentionMetadata {
  int model;
  int tokens;
  int heads;
  int topk;
  int extra_topk;
  int page_size;
  int extra_page_size;
  size_t page_stride_bytes;
  size_t extra_page_stride_bytes;
  int row_stride_bytes;
  size_t indices_stride;
  size_t extra_indices_stride;
  size_t lse_stride;
  bool has_lengths;
  bool has_extra_lengths;
  bool has_sink;
  bool extra_fp4;
  int variant;
  // Extra-cache row advance: the record width for footer caches, the
  // validated row pitch for inline-scale records; zero without an extra cache.
  size_t extra_row_stride_bytes = 0;
};

struct DeviceCaps {
  int sm_count;
  size_t max_shared_bytes;
};

int resolve_wave_cpb(int tokens, int head_blocks, int chunks, int requested_cpb, int sm_count);

struct ExecutionPlan {
  NumericRoute numeric;
  Implementation implementation;
  int cpb;
  int chunk_capacity;
  int active_splits;
  int scratch_split_stride;
  int scratch_heads;
  Merge merge;
  int head_blocks;
  int block_threads;
  size_t shared_bytes;
  size_t partial_bytes;
  size_t lse_bytes;
  int alignment;
  int specialized_heads;
  int specialized_topk;
  AttentionMetadata metadata{};
};

// Shared predicate for DSV4_1 / DSV4_1_INLINE CuTe FP8 prefill dispatch so the
// host resolver reports the same shared-memory/thread/head-block geometry that
// dispatch_prefill launches.
inline bool uses_dsv41_cute_prefill(const AttentionMetadata& m, const ExecutionPlan& plan) {
  const auto mt = static_cast<ModelType>(m.model);
  return is_dsv41(mt) && !m.extra_fp4 &&
         (m.heads % 32 == 0 || plan.implementation == Implementation::Dsv4Fp8Decode) &&
         plan.numeric == NumericRoute::FP8 &&
         (mt == ModelType::DSV4_1 ||
          (m.page_stride_bytes % m.row_stride_bytes == 0 &&
           (!m.extra_topk || m.extra_page_stride_bytes % m.extra_row_stride_bytes == 0))) &&
         m.indices_stride == size_t(m.topk) &&
         (!m.extra_topk || m.extra_indices_stride == size_t(m.extra_topk));
}

// QkBF16PvFP8 as a request permits that route; the resolver may still select FP8.
void set_fp8_decode_resources(ExecutionPlan& plan);
void set_fp8_prefill_resources(ExecutionPlan& plan);

ExecutionPlan resolve_attention(const AttentionMetadata& metadata, NumericRoute requested,
                                int requested_cpb, DeviceCaps caps);

ExecutionPlan resolve_dsv4_nvfp4(int tokens, int heads, int topk, int extra_topk, int page_size,
                                 int extra_page_size, size_t page_stride_bytes,
                                 size_t extra_page_stride_bytes, int cpb, int sm_count,
                                 size_t max_shared_bytes, bool prefill, bool stage1_only);

}  // namespace flashinfer::sparse_mla_sm120::execution
