// Copyright (c) 2026 by FlashInfer team.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cuda_runtime.h>

#include <cmath>

namespace flashinfer::sparse_mla_sm120 {

// Only final LSE stores change base; split softmax state stays in log2 space.
// Preserve the empty-row sentinel used by the sparse kernels exactly.
__device__ __forceinline__ float scale_output_lse(float lse, float scale) {
  return lse == -1e30f ? lse : scale * lse;
}

// Compute 1 / (l + exp2(sink_log2 - m)) while matching the kernel's FP32
// LOG2E frame whenever sink_raw * LOG2E is finite, falling back to FP64 only
// when |sink_raw| would overflow FP32 LOG2E (e.g. 3e38).
__device__ __forceinline__ float sink_inv_denom_from_raw(float m, float l, float sink_raw) {
  if (isnan(sink_raw)) return sink_raw;
  if (!(l > 0.f) || sink_raw == INFINITY) return 0.f;
  if (sink_raw == -INFINITY || m == INFINITY) return 1.f / l;
  if (!isfinite(m)) return 0.f;
  constexpr float kLog2Ef = 1.4426950408889634f;
  constexpr double kLog2Ed = 1.44269504088896340736;
  const float sink_log2_f = sink_raw * kLog2Ef;
  const double sink_log2 = isfinite(sink_log2_f) ? static_cast<double>(sink_log2_f)
                                                 : (static_cast<double>(sink_raw) * kLog2Ed);
  const double m_d = static_cast<double>(m);
  const double l_d = static_cast<double>(l);
  const double weight = exp2(-fabs(sink_log2 - m_d));
  const double numerator = sink_log2 > m_d ? weight : 1.0;
  const double denom = sink_log2 > m_d ? l_d * weight + 1.0 : l_d + weight;
  return static_cast<float>(numerator / denom);
}

// Merge a row's log2 softmax state (row_m, row_l) with an optional natural-log
// attention sink and apply lse_scale. Uses the kernel's FP32 LOG2E frame when
// finite and promotes to FP64 when sink_raw * LOG2E overflows FP32 so large
// finite base-e sinks (e.g. 3e38) remain finite without distorting custom scales.
__device__ __forceinline__ float merge_sink_and_scale_output_lse(float row_m, float row_l,
                                                                 float sink_raw, bool has_sink,
                                                                 float lse_scale) {
  constexpr float kLog2Ef = 1.4426950408889634f;
  constexpr double kLog2Ed = 1.44269504088896340736;
  constexpr float kLn2f = 0.6931471824645996f;
  const double scale_d = static_cast<double>(lse_scale);
  const bool has_row = (row_l > 0.f) && isfinite(row_m);
  const double row_lse_log2 =
      has_row ? (static_cast<double>(row_m) + log2(static_cast<double>(row_l))) : -INFINITY;

  if (!has_sink) {
    if (!has_row) {
      return (row_l > 0.f && row_m == INFINITY) ? INFINITY : -INFINITY;
    }
    return static_cast<float>(row_lse_log2 * scale_d);
  }

  if (isnan(sink_raw)) return sink_raw;
  if (sink_raw == INFINITY) return INFINITY;
  if (sink_raw == -INFINITY) {
    if (!has_row) {
      return (row_l > 0.f && row_m == INFINITY) ? INFINITY : -INFINITY;
    }
    return static_cast<float>(row_lse_log2 * scale_d);
  }

  const float sink_log2_f = sink_raw * kLog2Ef;
  const bool sink_log2_finite = isfinite(sink_log2_f);
  const double sink_log2 = sink_log2_finite ? static_cast<double>(sink_log2_f)
                                            : (static_cast<double>(sink_raw) * kLog2Ed);
  if (!has_row) {
    if (row_l > 0.f && row_m == INFINITY) return INFINITY;
    if (!sink_log2_finite && lse_scale == kLn2f) return sink_raw;
    return static_cast<float>(sink_log2 * scale_d);
  }
  const double max_lse = fmax(row_lse_log2, sink_log2);
  const double diff = fabs(sink_log2 - row_lse_log2);
  const double merged_log2 = max_lse + log2(1.0 + exp2(-diff));
  if (!sink_log2_finite && lse_scale == kLn2f && sink_log2 >= row_lse_log2 && diff > 60.0) {
    return sink_raw;
  }
  return static_cast<float>(merged_log2 * scale_d);
}

}  // namespace flashinfer::sparse_mla_sm120
