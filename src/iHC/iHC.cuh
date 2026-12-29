// Copyright 2026 Tencent
// Copyright 2026, The FlagOS Contributors.

#ifndef SRC_IHC_IHC_CUH_
#define SRC_IHC_IHC_CUH_

#include "cute/arch/simd_sm100.hpp"
#include "cute/tensor.hpp"
#include "src/iHC/iHC.h"
#include "src/utils/utils.cuh"

namespace hpc {
namespace iHC {

inline constexpr int kElementsPerVector = kInputAlignment / sizeof(__nv_bfloat16);

template <int Rows, int Cols>
using RowMajorLayout = decltype(cute::make_layout(cute::Shape<cute::Int<Rows>, cute::Int<Cols>>{},
                                                  cute::LayoutRight{}));

// Eight FP32 weights match one 128-bit BF16 input vector.
template <bool kWeightsAligned32 = false>
__device__ __forceinline__ vec_t<float, 8> ihc_load_weight8(const float* weight_ptr) {
  vec_t<float, 8> weights;
#if defined(CUTE_ARCH_LOAD256_SM100A_ENABLED)
  if constexpr (kWeightsAligned32) {
    asm volatile("ld.global.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
                 : "=f"(weights[0]), "=f"(weights[1]), "=f"(weights[2]), "=f"(weights[3]),
                   "=f"(weights[4]), "=f"(weights[5]), "=f"(weights[6]), "=f"(weights[7])
                 : "l"(weight_ptr));
    return weights;
  }
#endif
  auto& halves = reshape<2, 4>(weights);
  halves[0] = load<float, 4>(weight_ptr);
  halves[1] = load<float, 4>(weight_ptr + 4);
  return weights;
}

template <int N>
__device__ __forceinline__ float ihc_dot(float acc, const vec_t<float, N>& x,
                                         const vec_t<float, N>& w) {
#pragma unroll
  for (int i = 0; i < N; ++i) {
    acc += x[i] * w[i];
  }
  return acc;
}

__device__ __forceinline__ float2 ihc_fma2(float2 lhs, float2 rhs, float2 addend) {
  float2 result;
  cute::fma(result, lhs, rhs, addend);
  return result;
}

__device__ __forceinline__ float2 ihc_mul2(float2 lhs, float2 rhs) {
  float2 result;
  cute::mul(result, lhs, rhs);
  return result;
}

template <int N>
__device__ __forceinline__ void ihc_dot_pair(float& acc0, float& acc1, const vec_t<float, N>& x,
                                             const vec_t<float, N>& w0, const vec_t<float, N>& w1) {
  float2 acc = make_float2(acc0, acc1);
#pragma unroll
  for (int i = 0; i < N; ++i) {
#if defined(CUTE_ARCH_FLOAT2_MATH_ENABLED)
    acc = ihc_fma2(make_float2(x[i], x[i]), make_float2(w0[i], w1[i]), acc);
#else
    acc.x += x[i] * w0[i];
    acc.y += x[i] * w1[i];
#endif
  }
  acc0 = acc.x;
  acc1 = acc.y;
}

template <int N>
__device__ __forceinline__ vec_t<float, N> ihc_scale_add(float scale, const vec_t<float, N>& x,
                                                         const vec_t<float, N>& bias) {
  static_assert(N % 2 == 0);
  vec_t<float, N> result;
#pragma unroll
  for (int i = 0; i < N; i += 2) {
    const auto pair = ihc_fma2(make_float2(scale, scale), make_float2(x[i], x[i + 1]),
                               make_float2(bias[i], bias[i + 1]));
    result[i] = pair.x;
    result[i + 1] = pair.y;
  }
  return result;
}

template <int N>
__device__ __forceinline__ vec_t<float, N> ihc_apply_rms(const vec_t<float, N>& x, float scale,
                                                         const vec_t<float, N>& weight) {
  static_assert(N % 2 == 0);
  vec_t<float, N> result;
#pragma unroll
  for (int i = 0; i < N; i += 2) {
    const auto normalized = ihc_mul2(make_float2(x[i], x[i + 1]), make_float2(scale, scale));
    const auto pair = ihc_mul2(normalized, make_float2(weight[i], weight[i + 1]));
    result[i] = pair.x;
    result[i + 1] = pair.y;
  }
  return result;
}

// Lane zero publishes one projection vector and its sum of squares per warp.
// The caller synchronizes once after writing all rows in the tile.
template <int kProjRows, int kWarps>
__device__ __forceinline__ void ihc_store_warp_sums(const float (&dot)[kProjRows], float sqsum,
                                                    float (&partial)[kProjRows + 1][kWarps]) {
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
#pragma unroll
  for (int proj = 0; proj < kProjRows; ++proj) {
    const float sum = warp_reduce_sum_xor(dot[proj]);
    if (lane == 0) partial[proj][warp] = sum;
  }
  const float sum = warp_reduce_sum_xor(sqsum);
  if (lane == 0) partial[kProjRows][warp] = sum;
}

template <int kHiddenDim, bool kHasPost, bool kFuseReduction, int kRows, int kSlots, int kWarps,
          int kHCMult, typename Row>
__device__ __forceinline__ void ihc_compute_gates(float (&partial)[kRows][kSlots][kWarps],
                                                  float (&pre_gates)[kRows][kHCMult],
                                                  float* post_out, Row row_base, int valid_rows,
                                                  const float* scale, const float* base,
                                                  float norm_eps, float hc_eps, float magnitude) {
  constexpr int kProjRows = kHasPost ? 2 * kHCMult : kHCMult;
  static_assert(kSlots == kProjRows + 1);
  constexpr int kThreads = 32 * kWarps;
  constexpr float kInvHCDim = 1.f / (kHCMult * kHiddenDim);
  const int tid = threadIdx.x;
  // A separate reduction leaves the total in warp slot zero.
  if constexpr (!kFuseReduction) {
    for (int i = tid; i < kRows * kSlots; i += kThreads) {
      auto& sums = partial[i / kSlots][i % kSlots];
      float total = 0.f;
#pragma unroll
      for (int warp = 0; warp < kWarps; ++warp) {
        total += sums[warp];
      }
      sums[0] = total;
    }
    __syncthreads();
  }
  for (int i = tid; i < valid_rows * kHCMult; i += kThreads) {
    const int row = i / kHCMult;
    const int channel = i % kHCMult;
    float pre = 0.f;
    float post = 0.f;
    float sqsum = 0.f;
#pragma unroll
    for (int warp = 0; warp < (kFuseReduction ? kWarps : 1); ++warp) {
      pre += partial[row][channel][warp];
      if constexpr (kHasPost) post += partial[row][kHCMult + channel][warp];
      sqsum += partial[row][kProjRows][warp];
    }
    const float inv_rms = rsqrtf_ftz(sqsum * kInvHCDim + norm_eps);
    pre_gates[row][channel] = sigmoid(scale[0] * (pre * inv_rms) + base[channel]) + hc_eps;
    if constexpr (kHasPost) {
      post_out[(row_base + row) * kHCMult + channel] =
          magnitude * sigmoid(scale[1] * (post * inv_rms) + base[kHCMult + channel]) + hc_eps;
    }
  }
}

namespace detail {

// Scale token thresholds to keep the work per SM constant.
constexpr int sm90_token_threshold(int tokens, int sms) {
  constexpr int kReferenceSms = 132;
  return cute::ceil_div(tokens * sms, kReferenceSms);
}

template <typename Launch>
cudaError_t dispatch_hidden(int hc_mult, int hidden_dim, Launch launch) {
  if (hc_mult != kChannelCount) return cudaErrorInvalidValue;
  switch (hidden_dim) {
    case 6144:
      return launch.template operator()<6144>();
    case 4096:
      return launch.template operator()<4096>();
    case 3072:
      return launch.template operator()<3072>();
    default:
      return cudaErrorInvalidValue;
  }
}

template <typename Launch>
cudaError_t dispatch_hidden_and_norm(int hc_mult, int hidden_dim, const __nv_bfloat16* rms_weight,
                                     bool cast_bfloat_for_norm, Launch launch) {
  return dispatch_hidden(hc_mult, hidden_dim, [&]<int kHiddenDim>() {
    if (!rms_weight) return launch.template operator()<kHiddenDim, false, false>();
    if (cast_bfloat_for_norm) return launch.template operator()<kHiddenDim, true, true>();
    return launch.template operator()<kHiddenDim, true, false>();
  });
}

struct PreHeadParams {
  __nv_bfloat16* y;
  float* post_out;
  const __nv_bfloat16* x;
  const float* weight;
  const float* scale;
  const float* base;
  int num_batch;
  float norm_eps;
  float hc_eps;
  float magnitude;
  cudaStream_t stream;
  const __nv_bfloat16* rms_weight;
  float rms_eps;
  bool use_pdl;
};

struct LaunchConfig {
  dim3 grid;
  dim3 block;
  cudaStream_t stream;
  int cluster_size = 1;
  size_t smem_bytes = 0;
};

template <bool kUsePDL, typename Kernel, typename... Args>
inline cudaError_t launch_ihc_kernel(const LaunchConfig& launch, Kernel kernel, Args... args) {
  cudaLaunchConfig_t config{};
  config.gridDim = launch.grid;
  config.blockDim = launch.block;
  config.stream = launch.stream;
  config.dynamicSmemBytes = launch.smem_bytes;
  cudaLaunchAttribute attrs[2]{};
  if constexpr (kUsePDL) {
    auto& attr = attrs[config.numAttrs++];
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
  }
  if (launch.cluster_size > 1) {
    auto& attr = attrs[config.numAttrs++];
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {static_cast<unsigned>(launch.cluster_size), 1, 1};
  }
  if (config.numAttrs) config.attrs = attrs;
  return cudaLaunchKernelEx(&config, kernel, args...);
}

}  // namespace detail
}  // namespace iHC
}  // namespace hpc

#endif  // SRC_IHC_IHC_CUH_
