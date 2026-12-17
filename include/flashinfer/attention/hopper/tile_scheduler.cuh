/*
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri
 * Dao. Licensed under the BSD 3-Clause.
 *
 * Modified by the FlashInfer team.
 */
#ifndef FLASHINFER_ATTENTION_HOPPER_TILE_SCHEDULER_CUH_
#define FLASHINFER_ATTENTION_HOPPER_TILE_SCHEDULER_CUH_

#include <climits>

#include "cutlass/arch/barrier.h"
#include "cutlass/fast_math.h"
#include "named_barrier.cuh"

namespace flashinfer {

struct SingleTileScheduler {
 public:
  // Host side kernel arguments
  struct Arguments {
    int const num_qo_tiles, num_qo_heads, qo_len, kv_len;
    cutlass::FastDivmod group_size_fastdiv;
  };

  // Device side kernel params
  struct Params {
    int const qo_len, kv_len;
    cutlass::FastDivmod group_size_fastdiv;
  };

  static Params to_underlying_arguments(Arguments const& args) {
    return {args.qo_len, args.kv_len, args.group_size_fastdiv};
  }

  static dim3 get_grid_dim(Arguments const& args, int num_sm) {
    return {uint32_t(args.num_qo_tiles), uint32_t(args.num_qo_heads)};
  }

  struct WorkTileInfo {
    int q_tile_idx = 0;
    int qo_head_idx = 0;
    int kv_head_idx = 0;
    bool is_valid_tile = false;

    CUTLASS_DEVICE
    bool is_valid(Params const& params) const { return is_valid_tile; }

    CUTLASS_DEVICE
    auto get_block_coord(Params const& params) const {
      return cute::tuple{q_tile_idx,      qo_head_idx,   kv_head_idx,   /*qo_indptr=*/0,
                         /*kv_indptr=*/0, params.qo_len, params.kv_len, /*batch_idx=*/0};
    }

    CUTLASS_DEVICE
    int get_kv_token_start() const { return 0; }

    CUTLASS_DEVICE
    int get_kv_token_end() const { return INT_MAX; }

    CUTLASS_DEVICE
    int get_partial_slot_offset() const { return -1; }

    CUTLASS_DEVICE
    int get_partial_slot_stride() const { return 0; }
  };

  CUTLASS_DEVICE
  SingleTileScheduler() {}

  CUTLASS_DEVICE
  WorkTileInfo get_initial_work(Params const& params) const {
    int qo_head_idx = blockIdx.y;
    int kv_head_idx = params.group_size_fastdiv.divide(qo_head_idx);
    return {/*q_tile_idx=*/int(blockIdx.x), qo_head_idx, kv_head_idx, /*is_valid_tile*/ true};
  }

  CUTLASS_DEVICE
  void init_consumer() const {}

  CUTLASS_DEVICE
  void prefetch_next_work(Params const& params, WorkTileInfo& current_work) const {}

  CUTLASS_DEVICE
  void broadcast_next_work(WorkTileInfo& current_work) const {}

  template <bool is_producer = false>
  CUTLASS_DEVICE WorkTileInfo get_next_work(Params const& params,
                                            WorkTileInfo const& current_work) const {
    return {-1, -1, false};
  }
};

template <typename IdType>
struct BatchPrefillPersistentTileScheduler {
 public:
  // Host side kernel arguments
  struct Arguments {
    IdType *work_indptr, *head_indices, *qo_tile_indices, *qo_indptr, *kv_indptr, *qo_lens,
        *kv_lens, *batch_indices;
    cutlass::FastDivmod group_size_fastdiv;
    int num_qo_heads;  // placeholder
    IdType *kv_start_indices = nullptr, *kv_end_indices = nullptr, *partial_slot_offsets = nullptr,
           *partial_slot_strides = nullptr;
  };

  // Device side kernel params
  struct Params {
    IdType *work_indptr, *head_indices, *qo_tile_indices, *qo_indptr, *kv_indptr, *qo_lens,
        *kv_lens, *batch_indices;
    cutlass::FastDivmod group_size_fastdiv;
    IdType *kv_start_indices, *kv_end_indices, *partial_slot_offsets, *partial_slot_strides;
  };

  static Params to_underlying_arguments(Arguments const& args) {
    return {args.work_indptr,
            args.head_indices,
            args.qo_tile_indices,
            args.qo_indptr,
            args.kv_indptr,
            args.qo_lens,
            args.kv_lens,
            args.batch_indices,
            args.group_size_fastdiv,
            args.kv_start_indices,
            args.kv_end_indices,
            args.partial_slot_offsets,
            args.partial_slot_strides};
  }

  static dim3 get_grid_dim(Arguments const& args, int num_sm) { return {(unsigned)num_sm}; }

  struct WorkTileInfo {
    int q_tile_idx = 0;
    int qo_head_idx = 0;
    int kv_head_idx = 0;
    int qo_indptr = 0;
    int kv_indptr = 0;
    int qo_len = 0;
    int kv_len = 0;
    int batch_idx = 0;
    int counter = 0;
    int ptr_begin = 0;
    int ptr_end = 0;
    int kv_token_start = 0;
    int kv_token_end = INT_MAX;
    int partial_slot_offset = -1;
    int partial_slot_stride = 0;

    CUTLASS_DEVICE
    bool is_valid(Params const& params) const { return counter + ptr_begin < ptr_end; }

    CUTLASS_DEVICE
    auto get_block_coord(Params const& params) const {
      return cute::tuple{q_tile_idx, qo_head_idx, kv_head_idx, qo_indptr,
                         kv_indptr,  qo_len,      kv_len,      batch_idx};
    }

    CUTLASS_DEVICE
    int get_kv_token_start() const { return kv_token_start; }

    CUTLASS_DEVICE
    int get_kv_token_end() const { return kv_token_end; }

    CUTLASS_DEVICE
    int get_partial_slot_offset() const { return partial_slot_offset; }

    CUTLASS_DEVICE
    int get_partial_slot_stride() const { return partial_slot_stride; }
  };

  CUTLASS_DEVICE
  BatchPrefillPersistentTileScheduler() {}

  CUTLASS_DEVICE
  WorkTileInfo get_initial_work(Params const& params) const {
    int ptr_begin = params.work_indptr[blockIdx.x];
    int ptr_end = params.work_indptr[blockIdx.x + 1];
    if (ptr_begin < ptr_end) {
      int work_idx = ptr_begin;
      int qo_head_idx = params.head_indices[work_idx];
      int kv_head_idx = params.group_size_fastdiv.divide(qo_head_idx);
      int kv_start =
          params.kv_start_indices ? static_cast<int>(params.kv_start_indices[work_idx]) : 0;
      int kv_end =
          params.kv_end_indices ? static_cast<int>(params.kv_end_indices[work_idx]) : INT_MAX;
      int partial_slot = params.partial_slot_offsets
                             ? static_cast<int>(params.partial_slot_offsets[work_idx])
                             : -1;
      int partial_stride =
          params.partial_slot_strides ? static_cast<int>(params.partial_slot_strides[work_idx]) : 0;
      return {params.qo_tile_indices[work_idx],
              qo_head_idx,
              kv_head_idx,
              params.qo_indptr[work_idx],
              params.kv_indptr[work_idx],
              params.qo_lens[work_idx],
              params.kv_lens[work_idx],
              params.batch_indices[work_idx],
              /*counter=*/0,
              ptr_begin,
              ptr_end,
              kv_start,
              kv_end,
              partial_slot,
              partial_stride};
    } else {
      return {-1, -1, -1, -1, -1, -1, -1, -1, 0, ptr_begin, ptr_end, 0, 0, -1, 0};
    }
  }

  CUTLASS_DEVICE
  void init_consumer() const {}

  CUTLASS_DEVICE
  void prefetch_next_work(Params const& params, WorkTileInfo& current_work) const {}

  CUTLASS_DEVICE
  void broadcast_next_work(WorkTileInfo& current_work) const {}

  template <bool is_producer = false>
  CUTLASS_DEVICE WorkTileInfo get_next_work(Params const& params,
                                            WorkTileInfo const& current_work) const {
    int work_idx = current_work.ptr_begin + current_work.counter + 1;
    if (work_idx < current_work.ptr_end) {
      int qo_head_idx = params.head_indices[work_idx];
      int kv_head_idx = params.group_size_fastdiv.divide(qo_head_idx);
      int kv_start =
          params.kv_start_indices ? static_cast<int>(params.kv_start_indices[work_idx]) : 0;
      int kv_end =
          params.kv_end_indices ? static_cast<int>(params.kv_end_indices[work_idx]) : INT_MAX;
      int partial_slot = params.partial_slot_offsets
                             ? static_cast<int>(params.partial_slot_offsets[work_idx])
                             : -1;
      int partial_stride =
          params.partial_slot_strides ? static_cast<int>(params.partial_slot_strides[work_idx]) : 0;
      return {params.qo_tile_indices[work_idx],
              qo_head_idx,
              kv_head_idx,
              params.qo_indptr[work_idx],
              params.kv_indptr[work_idx],
              params.qo_lens[work_idx],
              params.kv_lens[work_idx],
              params.batch_indices[work_idx],
              current_work.counter + 1,
              current_work.ptr_begin,
              current_work.ptr_end,
              kv_start,
              kv_end,
              partial_slot,
              partial_stride};
    } else {
      return {-1,
              -1,
              -1,
              -1,
              -1,
              -1,
              -1,
              -1,
              current_work.counter + 1,
              current_work.ptr_begin,
              current_work.ptr_end,
              0,
              0,
              -1,
              0};
    }
  }
};

/*!
 * \brief Tile scheduler that maps q/o head to blockIdx.y
 */
template <typename IdType>
struct BatchPrefillTileScheduler {
 public:
  // Host side kernel arguments
  struct Arguments {
    IdType *work_indptr, *head_indices, *qo_tile_indices, *qo_indptr, *kv_indptr, *qo_lens,
        *kv_lens, *batch_indices;  // head_indices is a placeholder
    cutlass::FastDivmod group_size_fastdiv;
    int num_qo_heads;
    IdType *kv_start_indices = nullptr, *kv_end_indices = nullptr, *partial_slot_offsets = nullptr,
           *partial_slot_strides = nullptr;
  };

  // Device side kernel params
  struct Params {
    IdType *work_indptr, *qo_tile_indices, *qo_indptr, *kv_indptr, *qo_lens, *kv_lens,
        *batch_indices;
    cutlass::FastDivmod group_size_fastdiv;
    int num_qo_heads;
    IdType *kv_start_indices, *kv_end_indices, *partial_slot_offsets, *partial_slot_strides;
  };

  static Params to_underlying_arguments(Arguments const& args) {
    return {args.work_indptr,
            args.qo_tile_indices,
            args.qo_indptr,
            args.kv_indptr,
            args.qo_lens,
            args.kv_lens,
            args.batch_indices,
            args.group_size_fastdiv,
            args.num_qo_heads,
            args.kv_start_indices,
            args.kv_end_indices,
            args.partial_slot_offsets,
            args.partial_slot_strides};
  }

  static dim3 get_grid_dim(Arguments const& args, int num_sm) {
    return {(unsigned)num_sm, (unsigned)args.num_qo_heads};
  }

  struct WorkTileInfo {
    int q_tile_idx = 0;
    int qo_head_idx = 0;
    int kv_head_idx = 0;
    int qo_indptr = 0;
    int kv_indptr = 0;
    int qo_len = 0;
    int kv_len = 0;
    int batch_idx = 0;
    int counter = 0;
    int ptr_begin = 0;
    int ptr_end = 0;
    int kv_token_start = 0;
    int kv_token_end = INT_MAX;
    int partial_slot_offset = -1;
    int partial_slot_stride = 0;

    CUTLASS_DEVICE
    bool is_valid(Params const& params) const { return counter + ptr_begin < ptr_end; }

    CUTLASS_DEVICE
    auto get_block_coord(Params const& params) const {
      return cute::tuple{q_tile_idx, qo_head_idx, kv_head_idx, qo_indptr,
                         kv_indptr,  qo_len,      kv_len,      batch_idx};
    }

    CUTLASS_DEVICE
    int get_kv_token_start() const { return kv_token_start; }

    CUTLASS_DEVICE
    int get_kv_token_end() const { return kv_token_end; }

    CUTLASS_DEVICE
    int get_partial_slot_offset() const { return partial_slot_offset; }

    CUTLASS_DEVICE
    int get_partial_slot_stride() const { return partial_slot_stride; }
  };

  CUTLASS_DEVICE
  BatchPrefillTileScheduler() {}

  CUTLASS_DEVICE
  WorkTileInfo get_initial_work(Params const& params) const {
    int ptr_begin = params.work_indptr[blockIdx.x];
    int ptr_end = params.work_indptr[blockIdx.x + 1];
    if (ptr_begin < ptr_end) {
      int work_idx = ptr_begin;
      int qo_head_idx = blockIdx.y;
      int kv_head_idx = params.group_size_fastdiv.divide(qo_head_idx);
      int kv_start =
          params.kv_start_indices ? static_cast<int>(params.kv_start_indices[work_idx]) : 0;
      int kv_end =
          params.kv_end_indices ? static_cast<int>(params.kv_end_indices[work_idx]) : INT_MAX;
      int partial_slot = params.partial_slot_offsets
                             ? static_cast<int>(params.partial_slot_offsets[work_idx])
                             : -1;
      int partial_stride =
          params.partial_slot_strides ? static_cast<int>(params.partial_slot_strides[work_idx]) : 0;
      return {params.qo_tile_indices[work_idx],
              /*qo_head_idx=*/qo_head_idx,
              /*kv_head_idx=*/kv_head_idx,
              params.qo_indptr[work_idx],
              params.kv_indptr[work_idx],
              params.qo_lens[work_idx],
              params.kv_lens[work_idx],
              params.batch_indices[work_idx],
              /*counter=*/0,
              ptr_begin,
              ptr_end,
              kv_start,
              kv_end,
              partial_slot,
              partial_stride};
    } else {
      return {-1, -1, -1, -1, -1, -1, -1, -1, 0, ptr_begin, ptr_end, 0, 0, -1, 0};
    }
  }

  CUTLASS_DEVICE
  void init_consumer() const {}

  CUTLASS_DEVICE
  void prefetch_next_work(Params const& params, WorkTileInfo& current_work) const {}

  CUTLASS_DEVICE
  void broadcast_next_work(WorkTileInfo& current_work) const {}

  template <bool is_producer = false>
  CUTLASS_DEVICE WorkTileInfo get_next_work(Params const& params,
                                            WorkTileInfo const& current_work) const {
    int work_idx = current_work.ptr_begin + current_work.counter + 1;
    if (work_idx < current_work.ptr_end) {
      int kv_start =
          params.kv_start_indices ? static_cast<int>(params.kv_start_indices[work_idx]) : 0;
      int kv_end =
          params.kv_end_indices ? static_cast<int>(params.kv_end_indices[work_idx]) : INT_MAX;
      int partial_slot = params.partial_slot_offsets
                             ? static_cast<int>(params.partial_slot_offsets[work_idx])
                             : -1;
      int partial_stride =
          params.partial_slot_strides ? static_cast<int>(params.partial_slot_strides[work_idx]) : 0;
      return {params.qo_tile_indices[work_idx],
              current_work.qo_head_idx,
              current_work.kv_head_idx,
              params.qo_indptr[work_idx],
              params.kv_indptr[work_idx],
              params.qo_lens[work_idx],
              params.kv_lens[work_idx],
              params.batch_indices[work_idx],
              current_work.counter + 1,
              current_work.ptr_begin,
              current_work.ptr_end,
              kv_start,
              kv_end,
              partial_slot,
              partial_stride};
    } else {
      return {-1,
              -1,
              -1,
              -1,
              -1,
              -1,
              -1,
              -1,
              current_work.counter + 1,
              current_work.ptr_begin,
              current_work.ptr_end,
              0,
              0,
              -1,
              0};
    }
  }
};

}  // namespace flashinfer

#endif  // FLASHINFER_ATTENTION_HOPPER_TILE_SCHEDULER_CUH_
