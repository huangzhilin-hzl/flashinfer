/*
 * Copyright (c) 2024 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef FLASHINFER_ATTENTION_HOPPER_PAGED_TMA_MAINLOOP_CUH_
#define FLASHINFER_ATTENTION_HOPPER_PAGED_TMA_MAINLOOP_CUH_

#include <cuda.h>
#include <cuda_runtime.h>
#include <cutlass/array.h>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/numeric_types.h>

#include <algorithm>
#include <cstdint>
#include <cutlass/cuda_host_adapter.hpp>
#include <sstream>

#include "../../exception.h"
#include "../../math.cuh"
#include "cute/arch/copy_sm90_tma.hpp"
#include "cute/atom/copy_traits_sm90_tma.hpp"
#include "cute/tensor.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/pipeline/pipeline.hpp"
#include "named_barrier.cuh"
#include "utils.cuh"

namespace flashinfer {

using namespace cute;

template <typename AdditionalParams, typename Ktraits, bool CAUSAL>
struct PagedTmaCollectiveMainloop {
  using DTypeQ = typename Ktraits::DTypeQ;
  using DTypeKV = typename Ktraits::DTypeKV;
  using IdType = typename Ktraits::IdType;
  using TileShape_QKD = typename Ktraits::TileShape_QKD;
  using TileShape_PDV = typename Ktraits::TileShape_PDV;
  static constexpr int CTA_Q = get<0>(TileShape_QKD{});
  static constexpr int CTA_KV = get<1>(TileShape_QKD{});

  static constexpr int NUM_STAGES = Ktraits::NUM_STAGES;
  static constexpr int NUM_MMA_THREADS = Ktraits::NUM_MMA_THREADS;
  static constexpr int HEAD_DIM_QK = Ktraits::HEAD_DIM_QK;
  static constexpr int HEAD_DIM_VO = Ktraits::HEAD_DIM_VO;

  static_assert(sizeof(DTypeKV) == 2,
                "PagedTmaCollectiveMainloop only supports 16-bit KV data types");
  static_assert(HEAD_DIM_QK % 64 == 0 && HEAD_DIM_VO % 64 == 0,
                "PagedTmaCollectiveMainloop requires HEAD_DIM divisible by 64");
  static_assert(CTA_KV % 8 == 0, "PagedTmaCollectiveMainloop requires CTA_KV divisible by 8");

  using GmemTiledCopyQ = cute::SM90_TMA_LOAD;

  using SmemLayoutQ = typename Ktraits::SmemLayoutQ;
  using SmemLayoutK = typename Ktraits::SmemLayoutK;
  using SmemLayoutV = typename Ktraits::SmemLayoutV;
  using SmemLayoutVt = typename Ktraits::SmemLayoutVt;

  static_assert(cute::cosize_v<decltype(take<0, 2>(SmemLayoutK{}))> == CTA_KV * HEAD_DIM_QK,
                "SmemLayoutK stage must be compact");
  static_assert(cute::cosize_v<decltype(take<0, 2>(SmemLayoutV{}))> == CTA_KV * HEAD_DIM_VO,
                "SmemLayoutV stage must be compact");

  using ShapeT = cute::Shape<int32_t, int32_t, int32_t>;
  using StrideT = cute::Shape<int64_t, _1, int64_t>;  // (N, D, H)
  using LayoutT = cute::Layout<ShapeT, StrideT>;

  using TMA_Q = decltype(make_tma_copy(
      GmemTiledCopyQ{},
      make_tensor(make_gmem_ptr(static_cast<DTypeQ const*>(nullptr)),
                  repeat_like(StrideT{}, int32_t(0)), StrideT{}),
      SmemLayoutQ{}, select<0, 2>(TileShape_QKD{}), _1{}));  // no mcast for Q

  static constexpr bool USE_TMA_LOAD_KV = true;
  static constexpr bool SANITIZE_PARTIAL_V = true;

  using MainloopPipeline = typename Ktraits::MainloopPipeline;
  using PipelineParams = typename MainloopPipeline::Params;
  using PipelineState = typename MainloopPipeline::PipelineState;

  static constexpr uint32_t TmaTransactionBytesQ =
      static_cast<uint32_t>(size(SmemLayoutQ{}) * cutlass::sizeof_bits_v<DTypeQ> / 8);
  static constexpr uint32_t TmaTransactionBytesK =
      static_cast<uint32_t>(CTA_KV * HEAD_DIM_QK * sizeof(DTypeKV));
  static constexpr uint32_t TmaTransactionBytesV =
      static_cast<uint32_t>(CTA_KV * HEAD_DIM_VO * sizeof(DTypeKV));

  static constexpr bool UseSchedulerBarrier =
      cutlass::sizeof_bits_v<DTypeQ> == 8 ? HEAD_DIM_VO >= 128 : HEAD_DIM_VO <= 128;
  using WarpScheduler = WarpScheduler<Ktraits, UseSchedulerBarrier>;

  struct Arguments {
    DTypeQ const* Q_ptr;
    LayoutT layout_Q;
    DTypeKV const* K_ptr;
    DTypeKV const* V_ptr;
    IdType const* kv_indices;
    int window_left;
    int64_t k_stride_n;
    int64_t k_stride_h;
    int64_t k_page_stride;
    int64_t v_stride_n;
    int64_t v_stride_h;
    int64_t v_page_stride;
    uint32_t page_size;
    int32_t num_kv_heads;
    int32_t num_pages;
    AdditionalParams additional_params;
  };

  struct Params {
    LayoutT layout_Q;
    TMA_Q tma_load_Q;
    alignas(64) CUtensorMap tma_desc_K;
    alignas(64) CUtensorMap tma_desc_V;
    IdType const* kv_indices;
    int window_left;
    uint32_t box_rows;
    uint32_t num_sub_tiles;
    uint32_t log2_page_size;
    uint32_t page_size_mask;
    int32_t num_pages;
    AdditionalParams additional_params;
  };

  template <typename PagedParams>
  static bool can_use(PagedParams const& params) {
    if constexpr (sizeof(DTypeKV) != 2 || HEAD_DIM_QK % 64 != 0 || HEAD_DIM_VO % 64 != 0) {
      return false;
    }
    if (params.num_pages <= 0 || params.num_kv_heads <= 0) {
      return false;
    }
    if (params.page_size < 8 || (params.page_size & (params.page_size - 1)) != 0) {
      return false;
    }
    const uint32_t page_size = static_cast<uint32_t>(params.page_size);
    const uint32_t box_rows = std::min<uint32_t>(page_size, static_cast<uint32_t>(CTA_KV));
    if (box_rows < 8 || box_rows > 256 || (static_cast<uint32_t>(CTA_KV) % box_rows != 0) ||
        (page_size % box_rows != 0)) {
      return false;
    }
    if ((reinterpret_cast<uintptr_t>(params.k_ptr) % 16 != 0) ||
        (reinterpret_cast<uintptr_t>(params.v_ptr) % 16 != 0)) {
      return false;
    }
    auto valid_stride = [](int64_t stride_elems) -> bool {
      if (stride_elems <= 0) {
        return false;
      }
      uint64_t bytes = static_cast<uint64_t>(stride_elems) * sizeof(DTypeKV);
      return (bytes % 16 == 0) && (bytes < (1ULL << 40));
    };
    return valid_stride(params.k_stride_n) && valid_stride(params.k_stride_h) &&
           valid_stride(params.k_page_stride) && valid_stride(params.v_stride_n) &&
           valid_stride(params.v_stride_h) && valid_stride(params.v_page_stride);
  }

  template <int HEAD_DIM>
  static CUtensorMap encode_paged_tma_desc(DTypeKV const* ptr, int64_t stride_n, int64_t stride_h,
                                           int64_t page_stride, uint32_t page_size,
                                           int32_t num_kv_heads, int32_t num_pages,
                                           uint32_t box_rows) {
    CUtensorMap tma_desc{};
    CUtensorMapDataType tma_format = cute::TMA::to_CUtensorMapDataType<DTypeKV>();
    const cuuint64_t global_dim[4] = {
        static_cast<cuuint64_t>(HEAD_DIM), static_cast<cuuint64_t>(page_size),
        static_cast<cuuint64_t>(num_kv_heads), static_cast<cuuint64_t>(num_pages)};
    const cuuint64_t global_strides[3] = {static_cast<cuuint64_t>(stride_n) * sizeof(DTypeKV),
                                          static_cast<cuuint64_t>(stride_h) * sizeof(DTypeKV),
                                          static_cast<cuuint64_t>(page_stride) * sizeof(DTypeKV)};
    const cuuint32_t box_dim[4] = {64U, static_cast<cuuint32_t>(box_rows), 1U, 1U};
    const cuuint32_t elem_strides[4] = {1U, 1U, 1U, 1U};

    const uint64_t total_bytes =
        static_cast<uint64_t>(num_pages) * static_cast<uint64_t>(page_stride) * sizeof(DTypeKV);
    CUtensorMapL2promotion l2_promotion = (total_bytes < 131072ULL)
                                              ? CU_TENSOR_MAP_L2_PROMOTION_NONE
                                              : CU_TENSOR_MAP_L2_PROMOTION_L2_128B;

    CUresult result = CUTLASS_CUDA_DRIVER_WRAPPER_CALL(cuTensorMapEncodeTiled)(
        &tma_desc, tma_format, 4U, const_cast<DTypeKV*>(ptr), global_dim, global_strides, box_dim,
        elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, l2_promotion,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (result != CUDA_SUCCESS) {
      std::ostringstream oss;
      oss << "cuTensorMapEncodeTiled failed for paged KV TMA with CUresult=" << int(result)
          << " (HEAD_DIM=" << HEAD_DIM << ", page_size=" << page_size
          << ", num_kv_heads=" << num_kv_heads << ", num_pages=" << num_pages
          << ", box_rows=" << box_rows << ", stride_n=" << stride_n << ", stride_h=" << stride_h
          << ", page_stride=" << page_stride << ")";
      FLASHINFER_ERROR(oss.str());
    }

    // Work around driver <= 13010 small-tensor (<128KB) L2 promotion bit issue (see CuTe TMA).
    int driver_version = 0;
    if (cudaDriverGetVersion(&driver_version) == cudaSuccess && driver_version <= 13010 &&
        total_bytes < 131072ULL) {
      reinterpret_cast<uint64_t*>(&tma_desc)[1] &= ~(1llu << 21);
    }
    return tma_desc;
  }

  static Params to_underlying_arguments(Arguments const& args) {
    Tensor mQ = make_tensor(make_gmem_ptr(args.Q_ptr), args.layout_Q);
    TMA_Q tma_load_Q =
        make_tma_copy(GmemTiledCopyQ{}, mQ, SmemLayoutQ{}, select<0, 2>(TileShape_QKD{}), _1{});

    const uint32_t box_rows = std::min<uint32_t>(args.page_size, static_cast<uint32_t>(CTA_KV));
    const uint32_t num_sub_tiles = static_cast<uint32_t>(CTA_KV) / box_rows;
    const uint32_t log2_page_size = static_cast<uint32_t>(__builtin_ctz(args.page_size));
    const uint32_t page_size_mask = args.page_size - 1U;

    CUtensorMap tma_desc_K = encode_paged_tma_desc<HEAD_DIM_QK>(
        args.K_ptr, args.k_stride_n, args.k_stride_h, args.k_page_stride, args.page_size,
        args.num_kv_heads, args.num_pages, box_rows);
    CUtensorMap tma_desc_V = encode_paged_tma_desc<HEAD_DIM_VO>(
        args.V_ptr, args.v_stride_n, args.v_stride_h, args.v_page_stride, args.page_size,
        args.num_kv_heads, args.num_pages, box_rows);

    return {args.layout_Q,   tma_load_Q,       tma_desc_K,     tma_desc_V,
            args.kv_indices, args.window_left, box_rows,       num_sub_tiles,
            log2_page_size,  page_size_mask,   args.num_pages, args.additional_params};
  }

  CUTLASS_DEVICE
  static void prefetch_tma_descriptors(Params const& mainloop_params) {
    cute::prefetch_tma_descriptor(mainloop_params.tma_load_Q.get_tma_descriptor());
    cute::prefetch_tma_descriptor(&mainloop_params.tma_desc_K);
    cute::prefetch_tma_descriptor(&mainloop_params.tma_desc_V);
  }

  CUTLASS_DEVICE
  int get_num_kv_tiles(Params const& mainloop_params, int q_tile_idx, const int qo_len,
                       const int kv_len) {
    const int cta_q = CTA_Q;
    const int cta_kv = CTA_KV;
    int num_kv_tiles = cute::ceil_div(kv_len, cta_kv);
    if constexpr (CAUSAL) {
      num_kv_tiles = std::min(num_kv_tiles,
                              cute::ceil_div((q_tile_idx + 1) * cta_q + kv_len - qo_len, cta_kv));
    }
    return num_kv_tiles;
  }

  template <int HEAD_DIM>
  CUTLASS_DEVICE static void issue_tma_tile(CUtensorMap const* desc_ptr, DTypeKV* stage_smem_ptr,
                                            uint64_t* mbar_ptr, int tile_idx, int kv_head_idx,
                                            int kv_len, IdType const* kv_indices_ptr,
                                            uint32_t box_rows, uint32_t num_sub_tiles,
                                            uint32_t log2_page_size, uint32_t page_size_mask,
                                            int32_t oob_page_id) {
    constexpr int NUM_D_BLOCKS = HEAD_DIM / 64;
    constexpr uint64_t kCacheHint = static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL);

    for (uint32_t sub = 0; sub < num_sub_tiles; ++sub) {
      const int row_offset = static_cast<int>(sub * box_rows);
      const int kv_row = tile_idx * CTA_KV + row_offset;
      int32_t page_id = oob_page_id;
      int32_t entry_offset = 0;
      if (kv_row < kv_len) {
        const uint32_t urow = static_cast<uint32_t>(kv_row);
        page_id = static_cast<int32_t>(kv_indices_ptr[urow >> log2_page_size]);
        entry_offset = static_cast<int32_t>(urow & page_size_mask);
      }
#pragma unroll
      for (int d_block = 0; d_block < NUM_D_BLOCKS; ++d_block) {
        DTypeKV* dst = stage_smem_ptr + d_block * (CTA_KV * 64) + row_offset * 64;
        cute::SM90_TMA_LOAD_4D::copy(desc_ptr, mbar_ptr, kCacheHint, dst, d_block * 64,
                                     entry_offset, kv_head_idx, page_id);
      }
    }
  }

  template <bool LEFT_SLIDING_WINDOW, typename BlockCoord, typename Scheduler,
            typename SharedStorage>
  CUTLASS_DEVICE void load(Params const& mainloop_params, MainloopPipeline pipeline_k,
                           MainloopPipeline pipeline_v, PipelineState& smem_pipe_write_k,
                           PipelineState& smem_pipe_write_v, SharedStorage& shared_storage,
                           Scheduler& scheduler, typename Scheduler::Params const& scheduler_params,
                           typename Scheduler::WorkTileInfo& work_tile_info,
                           BlockCoord const& block_coord, int work_idx, int begin_kv_tile_idx,
                           int end_kv_tile_idx) {
    Tensor sQ = make_tensor(make_smem_ptr(shared_storage.smem_q.data()), SmemLayoutQ{});
    Tensor mQ = mainloop_params.tma_load_Q.get_tma_tensor(mainloop_params.layout_Q.shape());

    auto [q_tile_idx, qo_head_idx, kv_head_idx, qo_indptr, kv_indptr, qo_len, kv_len, batch_idx] =
        block_coord;

    Tensor gQ = get_local_tile_tensor(mQ, select<0, 2>(TileShape_QKD{}), qo_head_idx, qo_indptr,
                                      qo_len)(_, _, q_tile_idx);
    Tensor sQ_x = make_tensor(sQ.data(), make_layout(sQ.layout(), Layout<_1>{}));
    Tensor gQ_x = make_tensor(gQ.data(), make_layout(gQ.layout(), Layout<_1>{}));
    auto [tQgQ, tQsQ] = tma_partition(mainloop_params.tma_load_Q, _0{}, Layout<_1>{},
                                      group_modes<0, 2>(sQ_x), group_modes<0, 2>(gQ_x));

    IdType const* kv_indices_ptr = mainloop_params.kv_indices + kv_indptr;
    const uint32_t box_rows = mainloop_params.box_rows;
    const uint32_t num_sub_tiles = mainloop_params.num_sub_tiles;
    const uint32_t log2_page_size = mainloop_params.log2_page_size;
    const uint32_t page_size_mask = mainloop_params.page_size_mask;
    const int32_t oob_page_id = mainloop_params.num_pages;

    DTypeKV* smem_k_base = shared_storage.smem_k.data();
    DTypeKV* smem_v_base = shared_storage.smem_v.data();
    CUtensorMap const* desc_k = &mainloop_params.tma_desc_K;
    CUtensorMap const* desc_v = &mainloop_params.tma_desc_V;

    int kv_tile_idx = end_kv_tile_idx - 1;
    int lane_predicate = cute::elect_one_sync();
    if (lane_predicate) {
      pipeline_k.producer_acquire(smem_pipe_write_k);
      uint64_t* mbar_k =
          reinterpret_cast<uint64_t*>(pipeline_k.producer_get_barrier(smem_pipe_write_k));
      DTypeKV* stage_k = smem_k_base + smem_pipe_write_k.index() * (CTA_KV * HEAD_DIM_QK);
      issue_tma_tile<HEAD_DIM_QK>(desc_k, stage_k, mbar_k, kv_tile_idx, kv_head_idx, kv_len,
                                  kv_indices_ptr, box_rows, num_sub_tiles, log2_page_size,
                                  page_size_mask, oob_page_id);
      ++smem_pipe_write_k;
    }

    // Wait for the MMA warpgroups to say that smem_q is ready
    cutlass::arch::NamedBarrier::sync(NUM_MMA_THREADS + Ktraits::NUM_PRODUCER_THREADS,
                                      static_cast<int>(NamedBarriers::kQueryEmpty));

    if (lane_predicate) {
      shared_storage.barrier_Q.arrive_and_expect_tx(TmaTransactionBytesQ);
      copy(mainloop_params.tma_load_Q.with(
               reinterpret_cast<cutlass::arch::ClusterTransactionBarrier::ValueType&>(
                   shared_storage.barrier_Q),
               /*mcast_mask=*/0),
           tQgQ, tQsQ);
    }

    shared_storage.barrier_O.wait((work_idx + 1) % 2);

    if (lane_predicate) {
#pragma unroll 2
      for (; kv_tile_idx > begin_kv_tile_idx; --kv_tile_idx) {
        pipeline_k.producer_acquire(smem_pipe_write_k);
        uint64_t* mbar_k =
            reinterpret_cast<uint64_t*>(pipeline_k.producer_get_barrier(smem_pipe_write_k));
        DTypeKV* stage_k = smem_k_base + smem_pipe_write_k.index() * (CTA_KV * HEAD_DIM_QK);
        issue_tma_tile<HEAD_DIM_QK>(desc_k, stage_k, mbar_k, kv_tile_idx - 1, kv_head_idx, kv_len,
                                    kv_indices_ptr, box_rows, num_sub_tiles, log2_page_size,
                                    page_size_mask, oob_page_id);
        ++smem_pipe_write_k;

        pipeline_v.producer_acquire(smem_pipe_write_v);
        uint64_t* mbar_v =
            reinterpret_cast<uint64_t*>(pipeline_v.producer_get_barrier(smem_pipe_write_v));
        DTypeKV* stage_v = smem_v_base + smem_pipe_write_v.index() * (CTA_KV * HEAD_DIM_VO);
        issue_tma_tile<HEAD_DIM_VO>(desc_v, stage_v, mbar_v, kv_tile_idx, kv_head_idx, kv_len,
                                    kv_indices_ptr, box_rows, num_sub_tiles, log2_page_size,
                                    page_size_mask, oob_page_id);
        ++smem_pipe_write_v;
      }
    }
    scheduler.prefetch_next_work(scheduler_params, work_tile_info);
    if (lane_predicate) {
      pipeline_v.producer_acquire(smem_pipe_write_v);
      uint64_t* mbar_v =
          reinterpret_cast<uint64_t*>(pipeline_v.producer_get_barrier(smem_pipe_write_v));
      DTypeKV* stage_v = smem_v_base + smem_pipe_write_v.index() * (CTA_KV * HEAD_DIM_VO);
      issue_tma_tile<HEAD_DIM_VO>(desc_v, stage_v, mbar_v, kv_tile_idx, kv_head_idx, kv_len,
                                  kv_indices_ptr, box_rows, num_sub_tiles, log2_page_size,
                                  page_size_mask, oob_page_id);
      ++smem_pipe_write_v;
    }
    scheduler.broadcast_next_work(work_tile_info);
  }

  CUTLASS_DEVICE void load_tail(MainloopPipeline pipeline_k, MainloopPipeline pipeline_v,
                                PipelineState& smem_pipe_write_k,
                                PipelineState& smem_pipe_write_v) {
    int lane_predicate = cute::elect_one_sync();
    int warp_idx_in_warpgroup = __shfl_sync(0xffffffff, (threadIdx.x / 32) % 4, 0);
    if (warp_idx_in_warpgroup == 0 && lane_predicate) {
      pipeline_k.producer_tail(smem_pipe_write_k);
      pipeline_v.producer_tail(smem_pipe_write_v);
    }
  }
};

}  // namespace flashinfer

#endif  // FLASHINFER_ATTENTION_HOPPER_PAGED_TMA_MAINLOOP_CUH_
