// Copyright 2026 Tencent
// Copyright 2026, The FlagOS Contributors.

#include <cuda.h>

#include <algorithm>
#include <limits>
#include <type_traits>

#include "cute/tensor.hpp"
#include "cutlass/fast_math.h"
#include "src/iHC/iHC.h"
#include "src/iHC/post_pre.cuh"
#include "src/utils/utils.cuh"

namespace hpc {
namespace iHC {

namespace kernels {

template <int kHCMult, int kHiddenDim, int kElementsPerThread, int kRowsPerBlock,
          int kThreadsPerBlock, int kProjRows, int kActiveRows>
__device__ __forceinline__ void ihc_pre_accumulate(const __nv_bfloat16* x_ptr, const float* w_ptr,
                                                   int row_base,
                                                   float (&acc_dot)[kRowsPerBlock][kProjRows],
                                                   float (&acc_sqsum)[kRowsPerBlock],
                                                   int row_offset) {
  constexpr int kHCDim = kHCMult * kHiddenDim;
  constexpr int kSpan = kThreadsPerBlock * kElementsPerThread;
  constexpr int kSteps = kHCDim / kSpan;
  constexpr int kHalf = kElementsPerThread / 2;

  static_assert(kHCDim % kSpan == 0, "the block's span must divide hc_mult * hidden_dim");

  auto gW = cute::make_tensor(cute::make_gmem_ptr(w_ptr),
                              cute::Shape<cute::Int<kProjRows>, cute::Int<kHCDim>>{},
                              cute::LayoutRight{});
  const auto tid = threadIdx.x;
  for (int step = 0; step < kSteps; ++step) {
    const int iflat = step * kSpan + tid * kElementsPerThread;

    vec_t<float, kElementsPerThread> reg_w[kProjRows];
#pragma unroll
    for (int proj = 0; proj < kProjRows; ++proj) {
      const float* w_row_ptr = &gW(proj, iflat);
      *reinterpret_cast<vec_t<float, kHalf>*>(&reg_w[proj][0]) = load<float, kHalf>(w_row_ptr);
      *reinterpret_cast<vec_t<float, kHalf>*>(&reg_w[proj][kHalf]) =
          load<float, kHalf>(w_row_ptr + kHalf);
    }

#pragma unroll
    for (int active_row = 0; active_row < kActiveRows; ++active_row) {
      const int row_idx = row_offset + active_row;
      auto reg_x = to<float>(load<__nv_bfloat16, kElementsPerThread>(
          x_ptr + static_cast<int64_t>(row_base + row_idx) * kHCDim + iflat));
      const auto* x2 = reinterpret_cast<const float2*>(&reg_x[0]);
#pragma unroll
      for (int pair_idx = 0; pair_idx < kElementsPerThread / 2; ++pair_idx) {
        acc_sqsum[row_idx] += x2[pair_idx].x * x2[pair_idx].x;
        acc_sqsum[row_idx] += x2[pair_idx].y * x2[pair_idx].y;
      }
#pragma unroll
      for (int proj = 0; proj < kProjRows; ++proj) {
        const auto* w2 = reinterpret_cast<const float2*>(&reg_w[proj][0]);
#pragma unroll
        for (int pair_idx = 0; pair_idx < kElementsPerThread / 2; ++pair_idx) {
          acc_dot[row_idx][proj] += x2[pair_idx].x * w2[pair_idx].x;
          acc_dot[row_idx][proj] += x2[pair_idx].y * w2[pair_idx].y;
        }
      }
    }
  }
}

template <int kHCMult, int kHiddenDim, int kElementsPerThread, int kRowsPerBlock,
          int kThreadsPerBlock, bool kHasPost, bool kUsePDL = false, bool kFuseRmsNorm = false,
          bool kCastBfloatForNorm = false>
__global__ void __launch_bounds__(kThreadsPerBlock)
    fuse_ihc_pre_or_head_kernel(__nv_bfloat16* output_y_ptr, float* output_H_post_ptr,
                                const __nv_bfloat16* x_ptr, const float* w_ptr,
                                const float* hc_scale_ptr, const float* hc_base_ptr, int num_batch,
                                float norm_eps, float hc_eps, float magnitude,
                                const __nv_bfloat16* rms_weight_ptr = nullptr,
                                float rms_eps = 0.f) {
  constexpr int kProjRows = kHasPost ? 2 * kHCMult : kHCMult;
  constexpr int kHCDim = kHCMult * kHiddenDim;
  constexpr int kChunks = kHiddenDim / (kThreadsPerBlock * kElementsPerThread);
  constexpr int kWarpSize = 32;
  constexpr int kWarpsPerBlock = kThreadsPerBlock / kWarpSize;
  constexpr float kInvHCDim = 1.0f / kHCDim;
  constexpr float kInvHiddenDim = 1.0f / kHiddenDim;

  static_assert(kHiddenDim % (kThreadsPerBlock * kElementsPerThread) == 0,
                "kThreadsPerBlock * kElementsPerThread must divide kHiddenDim");
  static_assert(kThreadsPerBlock % kWarpSize == 0, "block must be whole warps");

  if constexpr (kUsePDL) {
    cudaGridDependencySynchronize();
  }

  const int row_base = blockIdx.x * kRowsPerBlock;
  const int num_valid_rows = min(kRowsPerBlock, num_batch - row_base);

  const auto tid = threadIdx.x;
  const int warp = tid / kWarpSize;
  const int lane = tid % kWarpSize;

  __shared__ float smem_partial[kRowsPerBlock][kProjRows + 1][kWarpsPerBlock];
  __shared__ __align__(sizeof(float) * kHCMult) float smem_H_pre[kRowsPerBlock][kHCMult];

  float acc_dot[kRowsPerBlock][kProjRows];
  float acc_sqsum[kRowsPerBlock];
#pragma unroll
  for (int row_idx = 0; row_idx < kRowsPerBlock; ++row_idx) {
    acc_sqsum[row_idx] = 0.f;
#pragma unroll
    for (int proj = 0; proj < kProjRows; ++proj) {
      acc_dot[row_idx][proj] = 0.f;
    }
  }

  if (num_valid_rows == kRowsPerBlock) {
    ihc_pre_accumulate<kHCMult, kHiddenDim, kElementsPerThread, kRowsPerBlock, kThreadsPerBlock,
                       kProjRows, kRowsPerBlock>(x_ptr, w_ptr, row_base, acc_dot, acc_sqsum, 0);
  } else {
    for (int row_idx = 0; row_idx < num_valid_rows; ++row_idx) {
      ihc_pre_accumulate<kHCMult, kHiddenDim, kElementsPerThread, kRowsPerBlock, kThreadsPerBlock,
                         kProjRows, 1>(x_ptr, w_ptr, row_base, acc_dot, acc_sqsum, row_idx);
    }
  }

#pragma unroll
  for (int row_idx = 0; row_idx < kRowsPerBlock; ++row_idx) {
#pragma unroll
    for (int proj = 0; proj < kProjRows; ++proj) {
      float warp_sum = warp_reduce_sum_xor(acc_dot[row_idx][proj]);
      if (lane == 0) {
        smem_partial[row_idx][proj][warp] = warp_sum;
      }
    }
    float warp_sum = warp_reduce_sum_xor(acc_sqsum[row_idx]);
    if (lane == 0) {
      smem_partial[row_idx][kProjRows][warp] = warp_sum;
    }
  }
  __syncthreads();

  const cutlass::FastDivmod proj_divmod(kProjRows + 1);
  for (int idx = tid; idx < kRowsPerBlock * (kProjRows + 1); idx += kThreadsPerBlock) {
    int row_idx, proj;
    proj_divmod(row_idx, proj, idx);  // row_idx = idx / (kProjRows+1), proj = idx % (kProjRows+1)
    float sum = 0.f;
#pragma unroll
    for (int warp_idx = 0; warp_idx < kWarpsPerBlock; ++warp_idx) {
      sum += smem_partial[row_idx][proj][warp_idx];
    }
    smem_partial[row_idx][proj][0] = sum;
  }
  __syncthreads();

  const cutlass::FastDivmod hc_divmod(kHCMult);
  for (int idx = tid; idx < num_valid_rows * kHCMult; idx += kThreadsPerBlock) {
    int row_idx, channel;
    hc_divmod(row_idx, channel, idx);  // row_idx = idx / kHCMult, channel = idx % kHCMult
    const float rms_scale = rsqrtf_ftz(smem_partial[row_idx][kProjRows][0] * kInvHCDim + norm_eps);

    const float mixes_pre = smem_partial[row_idx][channel][0] * rms_scale;
    smem_H_pre[row_idx][channel] =
        sigmoid(hc_scale_ptr[0] * mixes_pre + hc_base_ptr[channel]) + hc_eps;

    if constexpr (kHasPost) {
      const float mixes_post = smem_partial[row_idx][kHCMult + channel][0] * rms_scale;
      output_H_post_ptr[(row_base + row_idx) * kHCMult + channel] =
          magnitude * sigmoid(hc_scale_ptr[1] * mixes_post + hc_base_ptr[kHCMult + channel]) +
          hc_eps;
    }
  }
  __syncthreads();

  for (int row_idx = 0; row_idx < num_valid_rows; ++row_idx) {
    vec_t<float, kHCMult> reg_H_pre = load<float, kHCMult>(&smem_H_pre[row_idx][0]);
    const auto* x_row_ptr = x_ptr + (row_base + row_idx) * kHCDim;
    auto gX = cute::make_tensor(cute::make_gmem_ptr(x_row_ptr),
                                cute::Shape<cute::Int<kHCMult>, cute::Int<kHiddenDim>>{},
                                cute::LayoutRight{});
    __nv_bfloat16* y_row_ptr = output_y_ptr + (row_base + row_idx) * kHiddenDim;

    vec_t<float, kElementsPerThread> reg_y[kChunks];
    float y_sqsum = 0.f;

#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
      const int col = (ch * kThreadsPerBlock + tid) * kElementsPerThread;

#pragma unroll
      for (int elem = 0; elem < kElementsPerThread; ++elem) {
        reg_y[ch][elem] = 0.f;
      }
      auto* y2 = reinterpret_cast<float2*>(&reg_y[ch][0]);

#pragma unroll
      for (int channel = 0; channel < kHCMult; ++channel) {
        auto gChannel = gX(channel, cute::_);
        auto reg_x = to<float>(load<__nv_bfloat16, kElementsPerThread>(&gChannel(col)));
        const float gate = reg_H_pre[channel];
        const auto* x2 = reinterpret_cast<const float2*>(&reg_x[0]);
#pragma unroll
        for (int elem = 0; elem < kElementsPerThread / 2; ++elem) {
          y2[elem].x += gate * x2[elem].x;
          y2[elem].y += gate * x2[elem].y;
        }
      }

      if constexpr (kFuseRmsNorm) {
#pragma unroll
        for (int elem = 0; elem < kElementsPerThread / 2; ++elem) {
          if constexpr (kCastBfloatForNorm) {
            y2[elem].x = __bfloat162float(__float2bfloat16(y2[elem].x));
            y2[elem].y = __bfloat162float(__float2bfloat16(y2[elem].y));
          }
          y_sqsum += y2[elem].x * y2[elem].x;
          y_sqsum += y2[elem].y * y2[elem].y;
        }
      } else {
        store(y_row_ptr + col, to<__nv_bfloat16>(reg_y[ch]));
      }
    }

    if constexpr (kFuseRmsNorm) {
      float warp_sum = warp_reduce_sum_xor(y_sqsum);
      if (lane == 0) {
        smem_partial[row_idx][0][warp] = warp_sum;
      }
      __syncthreads();
      float total = 0.f;
#pragma unroll
      for (int warp_idx = 0; warp_idx < kWarpsPerBlock; ++warp_idx) {
        total += smem_partial[row_idx][0][warp_idx];
      }
      const float rms_scale = rsqrtf_ftz(total * kInvHiddenDim + rms_eps);

#pragma unroll
      for (int ch = 0; ch < kChunks; ++ch) {
        const int col = (ch * kThreadsPerBlock + tid) * kElementsPerThread;
        auto reg_g = to<float>(load<__nv_bfloat16, kElementsPerThread>(rms_weight_ptr + col));
        auto* y2 = reinterpret_cast<float2*>(&reg_y[ch][0]);
        const auto* g2 = reinterpret_cast<const float2*>(&reg_g[0]);
#pragma unroll
        for (int elem = 0; elem < kElementsPerThread / 2; ++elem) {
          y2[elem].x = y2[elem].x * rms_scale * g2[elem].x;
          y2[elem].y = y2[elem].y * rms_scale * g2[elem].y;
        }
        store(y_row_ptr + col, to<__nv_bfloat16>(reg_y[ch]));
      }
    }
  }

  if constexpr (kUsePDL) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
}

template <int kHCMult, int kHiddenDim, int kElementsPerThread, int kThreadsPerBlock,
          bool kUsePDL = false>
__global__ void __launch_bounds__(kThreadsPerBlock)
    fuse_ihc_post_kernel(__nv_bfloat16* output_ptr, const __nv_bfloat16* x_ptr,
                         const __nv_bfloat16* residual_ptr, const float* H_post_ptr) {
  if constexpr (kUsePDL) {
    cudaGridDependencySynchronize();
  }
  const int row = blockIdx.x;
  auto reg_H_post = load<float, kHCMult>(H_post_ptr + row * kHCMult);

  const auto tid = threadIdx.x;
  const int col = (blockIdx.y * blockDim.x + tid) * kElementsPerThread;
  // The launch tiles the hidden dimension exactly; no column bounds check is needed.
  const __nv_bfloat16* x_row_ptr = x_ptr + row * kHiddenDim + col;
  constexpr auto channels = cute::make_layout(
      cute::Shape<cute::Int<kHCMult>, cute::Int<kHiddenDim>>{}, cute::LayoutRight{});
  const int offset = row * cute::cosize(channels);
  auto gRes = cute::make_tensor(cute::make_gmem_ptr(residual_ptr + offset), channels);
  auto gY = cute::make_tensor(cute::make_gmem_ptr(output_ptr + offset), channels);
  auto gResCol = gRes(cute::_, col);
  auto gYCol = gY(cute::_, col);

  auto reg_x = to<float>(load<__nv_bfloat16, kElementsPerThread>(x_row_ptr));

#pragma unroll
  for (int channel = 0; channel < kHCMult; ++channel) {
    auto reg_residual = to<float>(load<__nv_bfloat16, kElementsPerThread>(&gResCol(channel)));

    vec_t<float, kElementsPerThread> reg_output;
    auto* o2 = reinterpret_cast<float2*>(&reg_output[0]);
    const auto* x2 = reinterpret_cast<const float2*>(&reg_x[0]);
    const auto* r2 = reinterpret_cast<const float2*>(&reg_residual[0]);
    const float gate = reg_H_post[channel];
#pragma unroll
    for (int pair_idx = 0; pair_idx < kElementsPerThread / 2; ++pair_idx) {
      o2[pair_idx].x = gate * x2[pair_idx].x + r2[pair_idx].x;
      o2[pair_idx].y = gate * x2[pair_idx].y + r2[pair_idx].y;
    }

    store(&gYCol(channel), to<__nv_bfloat16>(reg_output));
  }

  if constexpr (kUsePDL) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
}

}  // namespace kernels

static constexpr int kElementsPerThread = 8;
static constexpr int kPostThreadsPerBlock = 128;

// Row kernels use 32-bit element offsets. Split only when the widest input
// would overflow, keeping the original tile selection for all chunks.
template <int kHiddenDim, typename Launch>
static cudaError_t launch_row_chunks(int num_batch, Launch launch) {
  constexpr int kMaxRows = std::numeric_limits<int>::max() / (kChannelCount * kHiddenDim);
  for (int64_t first = 0; first < num_batch; first += kMaxRows) {
    const int rows = std::min<int64_t>(num_batch - first, kMaxRows);
    const cudaError_t status = launch(first, rows);
    if (status != cudaSuccess) return status;
  }
  return cudaSuccess;
}

template <int kHiddenDim, int kRowsPerBlock, bool kHasPost, bool kFuseRmsNorm,
          bool kCastBfloatForNorm, int kThreads = 256>
static cudaError_t launch_pre_head_rows(__nv_bfloat16* output_y_ptr, float* output_H_post_ptr,
                                        const __nv_bfloat16* x_ptr, const float* w_ptr,
                                        const float* hc_scale_ptr, const float* hc_base_ptr,
                                        int num_batch, float norm_eps, float hc_eps,
                                        float magnitude, const __nv_bfloat16* rms_weight_ptr,
                                        float rms_eps, cudaStream_t stream, bool use_pdl) {
  const int num_block = (num_batch + kRowsPerBlock - 1) / kRowsPerBlock;
  auto launch = [&](auto pdl_tag) {
    constexpr bool kUsePDL = decltype(pdl_tag)::value;
    auto kernel =
        kernels::fuse_ihc_pre_or_head_kernel<kChannelCount, kHiddenDim, kElementsPerThread,
                                             kRowsPerBlock, kThreads, kHasPost, kUsePDL,
                                             kFuseRmsNorm, kCastBfloatForNorm>;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(num_block);
    config.blockDim = dim3(kThreads);
    config.stream = stream;
    cudaLaunchAttribute attr[1];
    config.numAttrs = 0;
    if constexpr (kUsePDL) {
      attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attr[0].val.programmaticStreamSerializationAllowed = 1;
      config.attrs = attr;
      config.numAttrs = 1;
    }
    return cudaLaunchKernelEx(&config, kernel, output_y_ptr, output_H_post_ptr, x_ptr, w_ptr,
                              hc_scale_ptr, hc_base_ptr, num_batch, norm_eps, hc_eps, magnitude,
                              rms_weight_ptr, rms_eps);
  };
  return use_pdl ? launch(std::true_type{}) : launch(std::false_type{});
}

template <int kRows, int kThreads>
struct PreHeadTile {};

template <int kHiddenDim, bool kHasPost, bool kFuseRmsNorm, bool kCastBfloatForNorm>
static cudaError_t launch_pre_head(__nv_bfloat16* output_y_ptr, float* output_H_post_ptr,
                                   const __nv_bfloat16* x_ptr, const float* w_ptr,
                                   const float* hc_scale_ptr, const float* hc_base_ptr,
                                   int num_batch, float norm_eps, float hc_eps, float magnitude,
                                   const __nv_bfloat16* rms_weight_ptr, float rms_eps,
                                   cudaStream_t stream, bool use_pdl) {
  // Each tile selects a compile-time (rows, threads) specialization.
  auto launch = [&]<int kRows, int kThreads>(PreHeadTile<kRows, kThreads>) -> cudaError_t {
    return launch_row_chunks<kHiddenDim>(num_batch, [&](int64_t first, int rows) {
      return launch_pre_head_rows<kHiddenDim, kRows, kHasPost, kFuseRmsNorm, kCastBfloatForNorm,
                                  kThreads>(
          output_y_ptr + first * kHiddenDim,
          kHasPost ? output_H_post_ptr + first * kChannelCount : nullptr,
          x_ptr + first * kChannelCount * kHiddenDim, w_ptr, hc_scale_ptr, hc_base_ptr, rows,
          norm_eps, hc_eps, magnitude, rms_weight_ptr, rms_eps, stream, use_pdl);
    });
  };

  if constexpr (HPC_TARGET_ARCH == 90) {
    // Keep the tuned SM90 Pre window around 1024 tokens for 4096 and 6144.
    const bool prefer_eight_rows = num_batch >= 896 && num_batch < 1152;
    if constexpr (!kHasPost) {
      constexpr int kThreads = kHiddenDim == 3072 ? 128 : 256;
      if (num_batch < 320) return launch(PreHeadTile<1, kThreads>{});
      if constexpr (kHiddenDim == 6144) {
        if (num_batch >= 1024) return launch(PreHeadTile<4, kThreads>{});
      }
      return launch(PreHeadTile<2, kThreads>{});
    } else if constexpr (kHiddenDim == 3072) {
      if (num_batch < (kFuseRmsNorm ? 192 : 64)) return launch(PreHeadTile<1, 128>{});
      if (num_batch < 320) return launch(PreHeadTile<2, 128>{});
      return launch(PreHeadTile<4, 128>{});
    } else if constexpr (kHiddenDim == 6144) {
      if (num_batch < 192) return launch(PreHeadTile<2, 256>{});
      if (num_batch < 320) return launch(PreHeadTile<4, 384>{});
      if (num_batch < 512) return launch(PreHeadTile<6, 256>{});
      if (num_batch < 768) return launch(PreHeadTile<4, 256>{});
      if (prefer_eight_rows) return launch(PreHeadTile<8, 192>{});
      if (num_batch < 12288) return launch(PreHeadTile<6, 192>{});
      return launch(PreHeadTile<8, 128>{});
    } else {
      static_assert(kHiddenDim == 4096);
      if (num_batch < 384) return launch(PreHeadTile<2, 256>{});
      if (num_batch < 768) return launch(PreHeadTile<4, 256>{});
      if (prefer_eight_rows) return launch(PreHeadTile<8, 128>{});
      if (num_batch < 12288) return launch(PreHeadTile<6, 128>{});
      return launch(PreHeadTile<4, 256>{});
    }
  } else if constexpr (HPC_ARCH_IN((100, 103))) {
    const int sm_count = get_sm_count();
    if constexpr (kHiddenDim == 3072) {
      if (num_batch <= sm_count || (!kHasPost && num_batch < 320))
        return launch(PreHeadTile<1, 384>{});
      if constexpr (kHasPost) {
        if (num_batch < 320) return launch(PreHeadTile<2, 384>{});
        if (num_batch <= 8 * sm_count) return launch(PreHeadTile<4, 192>{});
      } else {
        if (num_batch < 1024) return launch(PreHeadTile<2, 192>{});
      }
      return launch(PreHeadTile<4, 128>{});
    } else if constexpr (kHiddenDim == 6144) {
      if (num_batch <= sm_count) return launch(PreHeadTile<1, 768>{});
      if (num_batch < (kHasPost ? 320 : 768)) return launch(PreHeadTile<2, 384>{});
      if constexpr (kHasPost) {
        if (num_batch < 768) return launch(PreHeadTile<4, 384>{});
        if (kFuseRmsNorm && num_batch >= 2048) return launch(PreHeadTile<4, 128>{});
      } else {
        if (kFuseRmsNorm && num_batch >= 2048 && num_batch < 8192)
          return launch(PreHeadTile<4, 192>{});
      }
      return launch(PreHeadTile<4, 256>{});
    } else {
      static_assert(kHiddenDim == 4096);
      if (num_batch <= sm_count) return launch(PreHeadTile<1, 512>{});
      if (num_batch < 320) {
        if constexpr (!kHasPost && kFuseRmsNorm) return launch(PreHeadTile<1, 256>{});
        return launch(PreHeadTile<2, 512>{});
      }
      if constexpr (kHasPost) {
        if (num_batch < (kFuseRmsNorm ? 2048 : 4096)) return launch(PreHeadTile<4, 256>{});
      } else {
        if (num_batch < 1024) return launch(PreHeadTile<2, 256>{});
        if (num_batch >= 4096) {
          if (!kFuseRmsNorm) return launch(PreHeadTile<2, 256>{});
          if (num_batch < 8192) return launch(PreHeadTile<2, 128>{});
        }
      }
      return launch(PreHeadTile<4, 128>{});
    }
  } else {
    constexpr int kThreads = kHiddenDim == 3072 ? 192 : 256;
    return launch(PreHeadTile<1, kThreads>{});
  }
}

template <int kHiddenDim, int kThreads>
static cudaError_t launch_post_shape(__nv_bfloat16* output_ptr, const __nv_bfloat16* x_ptr,
                                     const __nv_bfloat16* residual_ptr, const float* H_post_ptr,
                                     int num_batch, int block_per_row, cudaStream_t stream,
                                     bool use_pdl) {
  dim3 block(kThreads);
  dim3 grid(num_batch, block_per_row, 1);

  auto launch = [&](auto pdl_tag) {
    constexpr bool kUsePDL = decltype(pdl_tag)::value;
    auto kernel = kernels::fuse_ihc_post_kernel<kChannelCount, kHiddenDim, kElementsPerThread,
                                                kThreads, kUsePDL>;
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = block;
    config.stream = stream;
    cudaLaunchAttribute attr[1];
    config.numAttrs = 0;
    if constexpr (kUsePDL) {
      attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attr[0].val.programmaticStreamSerializationAllowed = 1;
      config.attrs = attr;
      config.numAttrs = 1;
    }
    return cudaLaunchKernelEx(&config, kernel, output_ptr, x_ptr, residual_ptr, H_post_ptr);
  };
  return use_pdl ? launch(std::true_type{}) : launch(std::false_type{});
}

template <int kHiddenDim>
static cudaError_t launch_post(__nv_bfloat16* output_ptr, const __nv_bfloat16* x_ptr,
                               const __nv_bfloat16* residual_ptr, const float* H_post_ptr,
                               int num_batch, cudaStream_t stream, bool use_pdl) {
  auto launch = [&]<int kThreads>() -> cudaError_t {
    constexpr int kBlockWidth = kThreads * kElementsPerThread;
    static_assert(kHiddenDim % kBlockWidth == 0);
    return launch_row_chunks<kHiddenDim>(num_batch, [&](int64_t first, int rows) {
      const int64_t offset = first * kHiddenDim;
      return launch_post_shape<kHiddenDim, kThreads>(
          output_ptr + offset * kChannelCount, x_ptr + offset,
          residual_ptr + offset * kChannelCount, H_post_ptr + first * kChannelCount, rows,
          kHiddenDim / kBlockWidth, stream, use_pdl);
    });
  };
  if constexpr (HPC_ARCH_IN((100, 103)) && kHiddenDim == 4096) {
    if (num_batch >= 4096) return launch.template operator()<256>();
  }
  return launch.template operator()<kPostThreadsPerBlock>();
}

cudaError_t fuse_ihc_pre_async(__nv_bfloat16* output_y_ptr, float* output_H_post_ptr,
                               const __nv_bfloat16* x_ptr, const float* w_ptr,
                               const float* hc_scale_ptr, const float* hc_base_ptr, int num_batch,
                               int hc_mult, int hidden_dim, float norm_eps, float hc_eps,
                               float magnitude, cudaStream_t stream,
                               const __nv_bfloat16* rms_weight_ptr, float rms_eps,
                               bool cast_bfloat_for_norm, bool use_pdl) {
  return detail::dispatch_hidden_and_norm(
      hc_mult, hidden_dim, rms_weight_ptr, cast_bfloat_for_norm,
      [&]<int kHidden, bool kFuseNorm, bool kCastBF16>() {
        return launch_pre_head<kHidden, true, kFuseNorm, kCastBF16>(
            output_y_ptr, output_H_post_ptr, x_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch,
            norm_eps, hc_eps, magnitude, rms_weight_ptr, rms_eps, stream, use_pdl);
      });
}

#if !HPC_ARCH_IN((90, 100, 103))
cudaError_t detail::launch_post_pre(const PostPreParams& p) {
  return dispatch_post_pre(p, [&]<int kHidden, bool kFuse, bool kCast, bool kUsePDL>() {
    // One CTA per row. This path needs neither clusters nor dynamic shared memory.
    constexpr int kThreads = kHidden == 3072 ? 192 : 256;
    using Config = PostPreRowsConfig<kHidden, 1, kThreads, kThreads, kFuse, kCast, kUsePDL>;
    return launch_rows<Config>(p);
  });
}
#endif

cudaError_t fuse_ihc_post_pre_async(__nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr,
                                    float* H_post_out_ptr, const __nv_bfloat16* xa_ptr,
                                    const __nv_bfloat16* residual_ptr, const float* H_post_in_ptr,
                                    const float* w_ptr, const float* hc_scale_ptr,
                                    const float* hc_base_ptr, int num_batch, int hc_mult,
                                    int hidden_dim, float norm_eps, float hc_eps, float magnitude,
                                    cudaStream_t stream, const __nv_bfloat16* rms_weight_ptr,
                                    float rms_eps, bool cast_bfloat_for_norm, bool use_pdl) {
  if (hc_mult != kChannelCount) return cudaErrorInvalidValue;
  return detail::launch_post_pre({y_ptr, z_ptr, H_post_out_ptr, xa_ptr, residual_ptr, H_post_in_ptr,
                                  w_ptr, hc_scale_ptr, hc_base_ptr, num_batch, hidden_dim, norm_eps,
                                  hc_eps, magnitude, stream, rms_weight_ptr, rms_eps,
                                  cast_bfloat_for_norm, use_pdl});
}

cudaError_t fuse_ihc_post_async(__nv_bfloat16* output_ptr, const __nv_bfloat16* x_ptr,
                                const __nv_bfloat16* residual_ptr, const float* H_post_ptr,
                                int num_batch, int hc_mult, int hidden_dim, cudaStream_t stream,
                                bool use_pdl) {
  return detail::dispatch_hidden(hc_mult, hidden_dim, [&]<int kHidden>() {
    return launch_post<kHidden>(output_ptr, x_ptr, residual_ptr, H_post_ptr, num_batch, stream,
                                use_pdl);
  });
}

cudaError_t fuse_ihc_head_async(__nv_bfloat16* output_ptr, const __nv_bfloat16* x_ptr,
                                const float* w_ptr, const float* hc_scale_ptr,
                                const float* hc_base_ptr, int num_batch, int hc_mult,
                                int hidden_dim, float norm_eps, float hc_eps, cudaStream_t stream,
                                const __nv_bfloat16* rms_weight_ptr, float rms_eps,
                                bool cast_bfloat_for_norm, bool use_pdl) {
  return detail::dispatch_hidden_and_norm(
      hc_mult, hidden_dim, rms_weight_ptr, cast_bfloat_for_norm,
      [&]<int kHidden, bool kFuseNorm, bool kCastBF16>() {
        return launch_pre_head<kHidden, false, kFuseNorm, kCastBF16>(
            output_ptr, nullptr, x_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch, norm_eps,
            hc_eps, 0.f, rms_weight_ptr, rms_eps, stream, use_pdl);
      });
}

}  // namespace iHC
}  // namespace hpc
