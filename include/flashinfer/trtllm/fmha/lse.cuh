/*
Copyright (c) 2025 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/
#ifndef FLASHINFER_TRTLLM_FMHA_LSE_CUH
#define FLASHINFER_TRTLLM_FMHA_LSE_CUH

#include <cuda.h>

#include "../../math.cuh"
#include "../../utils.cuh"

namespace flashinfer {

// md is a contiguous [num_tokens, md_stride_heads] float2 buffer (max/sum per (token, head)),
// where md_stride_heads >= num_heads_q (allowing direct write-out of the first num_heads_q
// logical heads when the FMHA kernel ran with padded query heads).
// lse is a user-provided [num_tokens, num_heads_q] float buffer with arbitrary strides:
// lse[token_idx, head_idx] lives at
//     lse + token_idx * lse_stride_tokens + head_idx * lse_stride_heads.
// Each thread handles one (token, head) pair indexed by elem_idx in [0, num_tokens*num_heads_q).
// Compute scaled log-sum-exp from natural-log max `m` and denominator `d`:
//   lse = lse_scale * (log2e * m + log2(d)) = (lse_scale * log2e) * m + lse_scale * log2(d).
// Precomputing m_scale = float(double(lse_scale) * log2e_d) avoids intermediate FP32 saturation
// in `log2e * m` when computing natural-log LSE (m_scale == 1.0f) for extreme finite sinks
// (e.g. m = 3e38, d = 1), while preserving exact base-2 behavior (lse_scale == 1.0f -> log2e).
__global__ void ComputeLSEFromMDKernel(float2* __restrict__ md, float* __restrict__ lse,
                                       int num_heads_q, int64_t lse_stride_tokens, float m_scale,
                                       float lse_scale, int64_t lse_stride_heads, int n,
                                       float const* __restrict__ attention_sinks,
                                       int md_stride_heads) {
  int elem_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (elem_idx >= n) return;
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  asm volatile("griddepcontrol.wait;");
#endif
  int token_idx = elem_idx / num_heads_q;
  int head_idx = elem_idx - token_idx * num_heads_q;
  int64_t md_idx = static_cast<int64_t>(token_idx) * md_stride_heads + head_idx;
  float2 md_elem = md[md_idx];
  float m = md_elem.x;
  float d = md_elem.y;
  int64_t out_idx = static_cast<int64_t>(token_idx) * lse_stride_tokens +
                    static_cast<int64_t>(head_idx) * lse_stride_heads;
  // Prebuilt TRTLLM-GEN cubins evaluate `d = sum_i exp(logit_i - m) + exp(sink - m)` without
  // rebasing `m` onto `max(m, sink)`. Since `sum_i exp(logit_i - m) <= N_kv << FLT_MAX`,
  // `d == INFINITY` with finite/neg-inf `m` occurs only when `exp(sink - m)` saturated FP32 to
  // +inf, where `ln(sum_i exp(logit_i) + exp(sink))` equals `sink` to full FP32 precision.
  float lse_val = (attention_sinks != nullptr && !isnan(m) && m < INFINITY && d == INFINITY)
                      ? (m_scale * attention_sinks[head_idx])
                      : (m_scale * m + lse_scale * math::ptx_log2(d));
  lse[out_idx] = lse_val;
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

inline cudaError_t ComputeLSEFromMD(float2* md, float* lse, int num_tokens, int num_heads_q,
                                    int64_t lse_stride_tokens, float lse_scale,
                                    int64_t lse_stride_heads, bool launch_with_pdl,
                                    cudaStream_t stream, float const* attention_sinks = nullptr,
                                    int md_stride_heads = 0) {
  int n = num_tokens * num_heads_q;
  int const effective_md_stride = md_stride_heads > 0 ? md_stride_heads : num_heads_q;
  int num_threads = std::min(1024, UpPowerOfTwo(n));
  int num_blocks = ceil_div(n, num_threads);
  cudaLaunchConfig_t config;
  config.gridDim = num_blocks;
  config.blockDim = num_threads;
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = launch_with_pdl;
  config.numAttrs = 1;
  config.attrs = attrs;
  float const m_scale = static_cast<float>(static_cast<double>(lse_scale) * math::log2e_d);

  FLASHINFER_CUDA_CALL(cudaLaunchKernelEx(&config, ComputeLSEFromMDKernel, md, lse, num_heads_q,
                                          lse_stride_tokens, m_scale, lse_scale, lse_stride_heads,
                                          n, attention_sinks, effective_md_stride));
  return cudaSuccess;
}

};  // namespace flashinfer

#endif  // FLASHINFER_TRTLLM_FMHA_LSE_CUH
