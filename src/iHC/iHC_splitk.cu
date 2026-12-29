// Copyright 2026 Tencent
// Copyright 2026, The FlagOS Contributors.

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cmath>

#include "cute/tensor.hpp"
#include "src/iHC/iHC.cuh"
#include "src/iHC/iHC.h"
#include "src/utils/utils.cuh"

namespace hpc {
namespace iHC {
namespace splitk {

// Each token has kNumSplits slots of [sum of squares, projections...].
template <int kHCMult, bool kHasPost>
struct PartialSlot {
  static constexpr int kProjRows = kHasPost ? 2 * kHCMult : kHCMult;
  static constexpr int kStride = 1 + kProjRows;

  template <int kNumSplits, typename T>
  __device__ __forceinline__ static T* slot(T* ptr, int token, int split) {
    return ptr + (static_cast<int64_t>(token) * kNumSplits + split) * kStride;
  }

  template <int kNumSplits, typename T>
  __device__ __forceinline__ static auto make_tensor(T* ptr, int token) {
    using LayoutPartial = RowMajorLayout<kNumSplits, kStride>;
    return cute::make_tensor(cute::make_gmem_ptr(slot<kNumSplits>(ptr, token, 0)), LayoutPartial{});
  }
};

template <int kHCMult, int kHiddenDim, int kElementsPerThread, int kThreadsPerBlock, int kBlockK,
          bool kUsePDL, bool kHasPost, bool kSeparateSplitOffset>
__global__ void __launch_bounds__(kThreadsPerBlock)
    ihc_pre_or_head_stage1_splitk_kernel(float* partial_ptr, const __nv_bfloat16* x_ptr,
                                         const float* w_ptr, int num_batch) {
  constexpr int kHCDim = kHCMult * kHiddenDim;
  constexpr int kNumSplits = kHCDim / kBlockK;
  using Slot = PartialSlot<kHCMult, kHasPost>;
  constexpr int kProjRows = Slot::kProjRows;
  constexpr int kWarpSize = 32;
  constexpr int kWarpsPerBlock = kThreadsPerBlock / kWarpSize;
  constexpr int kElementsPerIter = kThreadsPerBlock * kElementsPerThread;

  static_assert(kBlockK % kElementsPerIter == 0,
                "kBlockK must be a multiple of the per-iteration span");
  static_assert(kHCDim % kBlockK == 0, "kBlockK must divide hc_mult * hidden_dim");
  static_assert(kThreadsPerBlock % kWarpSize == 0, "block must be whole warps");

  if constexpr (kUsePDL) {
    cudaGridDependencySynchronize();
  }

  const int token_idx = blockIdx.x;
  const int split_idx = blockIdx.y;
  if (token_idx >= num_batch) {
    return;
  }

  const int tid = threadIdx.x;
  const int split_start = split_idx * kBlockK;

  float acc_sqsum = 0.f;
  float acc_dot[kProjRows] = {};

  auto gW = cute::make_tensor(cute::make_gmem_ptr(w_ptr), RowMajorLayout<kProjRows, kHCDim>{});
  const __nv_bfloat16* x_row = x_ptr + static_cast<int64_t>(token_idx) * kHCDim;

#pragma unroll
  for (int iter = 0; iter < kBlockK / kElementsPerIter; ++iter) {
    const int flat = split_start + iter * kElementsPerIter + tid * kElementsPerThread;

    auto reg_x = to<float>(load<__nv_bfloat16, kElementsPerThread>(x_row + flat));
    acc_sqsum = ihc_dot(acc_sqsum, reg_x, reg_x);

#pragma unroll
    for (int proj = 0; proj < kProjRows; ++proj) {
      const auto reg_w = ihc_load_weight8(&gW(proj, flat));
      acc_dot[proj] = ihc_dot(acc_dot[proj], reg_x, reg_w);
    }
  }

  __shared__ float smem[kProjRows + 1][kWarpsPerBlock];
  ihc_store_warp_sums(acc_dot, acc_sqsum, smem);
  __syncthreads();

  if (tid < kProjRows + 1) {
    float sum = 0.f;
#pragma unroll
    for (int warp_idx = 0; warp_idx < kWarpsPerBlock; ++warp_idx) {
      sum += smem[tid][warp_idx];
    }
    const int out_idx = tid == kProjRows ? 0 : tid + 1;
    if constexpr (kSeparateSplitOffset) {
      auto gPartial = Slot::template make_tensor<kNumSplits>(partial_ptr, token_idx);
      gPartial(split_idx, out_idx) = sum;
    } else {
      Slot::template slot<kNumSplits>(partial_ptr, token_idx, split_idx)[out_idx] = sum;
    }
  }

  if constexpr (kUsePDL) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
}

template <int kHCMult, int kHiddenDim, int kElementsPerThread, int kThreadsPerBlock, int kNumSplits,
          bool kUsePDL = false, bool kFuseRmsNorm = false, bool kCastBfloatForNorm = false,
          bool kHasPost = true>
__global__ void __launch_bounds__(kThreadsPerBlock)
    ihc_pre_or_head_stage2_splitk_kernel(__nv_bfloat16* y_ptr, float* post_out_ptr,
                                         const __nv_bfloat16* x_ptr, const float* partial_ptr,
                                         const float* hc_scale_ptr, const float* hc_base_ptr,
                                         int num_batch, float norm_eps, float hc_eps,
                                         float magnitude,
                                         const __nv_bfloat16* rms_weight_ptr = nullptr,
                                         float rms_eps = 0.f) {
  constexpr int kHCDim = kHCMult * kHiddenDim;
  using Slot = PartialSlot<kHCMult, kHasPost>;
  constexpr int kBlockD = kThreadsPerBlock * kElementsPerThread;
  constexpr float kInvHCDim = 1.0f / kHCDim;
  constexpr float kInvHiddenDim = 1.0f / kHiddenDim;
  constexpr int kWarpSize = 32;
  constexpr int kWarpsPerBlock = kThreadsPerBlock / kWarpSize;

  static_assert(!kFuseRmsNorm || kBlockD == kHiddenDim,
                "the RMSNorm fold needs the whole row in one block, so a folded launch must "
                "size the block as kHiddenDim / kElementsPerThread");

  static_assert(kHiddenDim % kBlockD == 0,
                "kThreadsPerBlock * kElementsPerThread must divide kHiddenDim");

  if constexpr (kUsePDL) {
    cudaGridDependencySynchronize();
  }

  const int token_idx = blockIdx.x;
  if (token_idx >= num_batch) {
    return;
  }

  [[maybe_unused]] __shared__ float smem_reduced[Slot::kStride];
  __shared__ float smem_pre_gates[kHCMult];
  const int tid = threadIdx.x;
  auto gPartial = Slot::template make_tensor<kNumSplits>(partial_ptr, token_idx);
  auto sum_splits = [&](int slot) {
    float sum = 0.f;
#pragma unroll
    for (int split = 0; split < kNumSplits; ++split) {
      sum += gPartial(split, slot);
    }
    return sum;
  };

  if constexpr (HPC_TARGET_ARCH == 90) {
    // Lane zero broadcasts the sum of squares to the projection lanes.
    static_assert(Slot::kStride < kWarpSize);
    if (tid < Slot::kStride) {
      constexpr unsigned kSlotMask = (1u << Slot::kStride) - 1;
      const int proj = tid == 0 ? 0 : tid - 1;
      const float scale = hc_scale_ptr[proj / kHCMult];
      const float bias = hc_base_ptr[proj];
      const float sum = sum_splits(tid);
      const float sqsum = __shfl_sync(kSlotMask, sum, 0);
      const float inv_rms = rsqrtf_ftz(sqsum * kInvHCDim + norm_eps);
      const float gate = sigmoid(scale * (sum * inv_rms) + bias);
      if (tid > 0 && proj < kHCMult) smem_pre_gates[proj] = gate + hc_eps;
      if constexpr (kHasPost) {
        if (blockIdx.y == 0 && proj >= kHCMult) {
          post_out_ptr[static_cast<int64_t>(token_idx) * kHCMult + (proj - kHCMult)] =
              magnitude * gate + hc_eps;
        }
      }
    }
  } else {
    if (tid < Slot::kStride) {
      smem_reduced[tid] = sum_splits(tid);
    }
    __syncthreads();

    const float rms_scale = rsqrtf_ftz(smem_reduced[0] * kInvHCDim + norm_eps);
    if (tid < kHCMult) {
      const int channel = tid;
      const float mixes_pre = smem_reduced[1 + channel] * rms_scale;
      smem_pre_gates[channel] =
          sigmoid(hc_scale_ptr[0] * mixes_pre + hc_base_ptr[channel]) + hc_eps;

      if constexpr (kHasPost) {
        if (blockIdx.y == 0) {
          const float mixes_post = smem_reduced[1 + kHCMult + channel] * rms_scale;
          post_out_ptr[static_cast<int64_t>(token_idx) * kHCMult + channel] =
              magnitude * sigmoid(hc_scale_ptr[1] * mixes_post + hc_base_ptr[kHCMult + channel]) +
              hc_eps;
        }
      }
    }
  }
  __syncthreads();

  float pre_gates[kHCMult];
#pragma unroll
  for (int channel = 0; channel < kHCMult; ++channel) {
    pre_gates[channel] = smem_pre_gates[channel];
  }

  const auto* x_row = x_ptr + static_cast<int64_t>(token_idx) * kHCDim;
  auto gX = cute::make_tensor(cute::make_gmem_ptr(x_row), RowMajorLayout<kHCMult, kHiddenDim>{});
  __nv_bfloat16* y_row = y_ptr + static_cast<int64_t>(token_idx) * kHiddenDim;
  const int col = blockIdx.y * kBlockD + tid * kElementsPerThread;

  vec_t<float, kElementsPerThread> acc{};
#pragma unroll
  for (int channel = 0; channel < kHCMult; ++channel) {
    const auto reg_x = to<float>(load<__nv_bfloat16, kElementsPerThread>(&gX(channel, col)));
#pragma unroll
    for (int elem = 0; elem < kElementsPerThread; ++elem) {
      acc[elem] += pre_gates[channel] * reg_x[elem];
    }
  }

  if constexpr (kFuseRmsNorm) {
    if constexpr (kCastBfloatForNorm) {
      acc = to<float>(to<__nv_bfloat16>(acc));
    }
    const float y_sqsum = ihc_dot(0.f, acc, acc);

    __shared__ float smem_sqsum[kWarpsPerBlock];
    const float warp_sum = warp_reduce_sum_xor(y_sqsum);
    const int warp = tid / kWarpSize;
    const int lane = tid % kWarpSize;
    if (lane == 0) {
      smem_sqsum[warp] = warp_sum;
    }
    __syncthreads();

    float total = 0.f;
#pragma unroll
    for (int warp_idx = 0; warp_idx < kWarpsPerBlock; ++warp_idx) {
      total += smem_sqsum[warp_idx];
    }
    const float y_scale = rsqrtf_ftz(total * kInvHiddenDim + rms_eps);

    const auto rms_weights =
        to<float>(load<__nv_bfloat16, kElementsPerThread>(rms_weight_ptr + col));
#pragma unroll
    for (int elem = 0; elem < kElementsPerThread; ++elem) {
      acc[elem] = acc[elem] * y_scale * rms_weights[elem];
    }
  }
  store(y_row + col, to<__nv_bfloat16>(acc));

  if constexpr (kUsePDL) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
}

static constexpr int kStage1Threads = 128;
static constexpr int kDefaultStage2Threads = 256;

// The workspace query and both kernels must agree on the split width.
template <bool kHasPost>
static constexpr int splitk_block_k(int num_batch, int hidden_dim, int sms) {
  if constexpr (HPC_TARGET_ARCH == 90) {
    if (num_batch < 2) return 1024;
    return num_batch < detail::sm90_token_threshold(48, sms) ? 2048 : 4096;
  } else if constexpr (kHasPost) {
    return num_batch < 48 ? 1024 : 4096;
  } else {
    if (hidden_dim == 6144) {
      if (num_batch < 16) return 1024;
      return num_batch < 96 ? 2048 : 4096;
    }
    if (num_batch < 48) return 1024;
    return num_batch < 160 ? 2048 : 4096;
  }
}

template <bool kHasPost>
static int splitk_token_threshold(int hidden_dim, bool fuse_rms_norm, int sms) {
  if constexpr (HPC_TARGET_ARCH == 90) {
    if constexpr (kHasPost) {
      if (hidden_dim == 3072) return fuse_rms_norm ? 3 * sms / 4 : 2 * sms / 3;
      return 5 * sms / 6;
    } else {
      if (hidden_dim == 3072) return sms / 3;
      if (hidden_dim == 4096) return fuse_rms_norm ? 5 * sms / 12 : sms / 2;
      return 2 * sms / 3;
    }
  } else {
    constexpr float kHiddenRef = 6144.f;
    const float hidden_scale = hidden_dim / kHiddenRef;
    if constexpr (kHasPost) {
      const float fold_scale = fuse_rms_norm ? 1.2f : 1.f;
      if (hidden_dim == 3072) return static_cast<int>(sms * (2.f / 3.f) * fold_scale);
      return static_cast<int>(sms * 1.2f * sqrtf(hidden_scale) * fold_scale);
    } else {
      if (hidden_dim == 3072 && !fuse_rms_norm) return sms / 3;
      const float fold_scale = fuse_rms_norm ? 0.8f : 1.f;
      return static_cast<int>(sms * 0.75f * hidden_scale * fold_scale);
    }
  }
}

template <int kHiddenDim, int kBlockK, bool kFuseRmsNorm = false, bool kCastBfloatForNorm = false,
          bool kHasPost = true>
static cudaError_t launch_splitk(const detail::PreHeadParams& p, float* scratch_ptr, int sms) {
  if (p.num_batch == 0) return cudaSuccess;
  constexpr int kHCMult = kChannelCount;
  constexpr int kHCDim = kHCMult * kHiddenDim;
  constexpr int kNumSplits = kHCDim / kBlockK;

  auto launch = [&]<bool kUsePDL>() -> cudaError_t {
    constexpr bool kSeparateSplitOffset =
        HPC_TARGET_ARCH == 90 && (kHasPost ? kBlockK == 2048 : kBlockK == 4096);
    auto stage1 = ihc_pre_or_head_stage1_splitk_kernel<kHCMult, kHiddenDim, kElementsPerVector,
                                                       kStage1Threads, kBlockK, kUsePDL, kHasPost,
                                                       kSeparateSplitOffset>;
    if constexpr (HPC_TARGET_ARCH == 90 && kHasPost && kHiddenDim == 6144 && kBlockK == 4096) {
      if (p.num_batch > sms / 2) {
        stage1 =
            ihc_pre_or_head_stage1_splitk_kernel<kHCMult, kHiddenDim, kElementsPerVector,
                                                 kStage1Threads, kBlockK, kUsePDL, kHasPost, true>;
      }
    }
    const auto status = detail::launch_ihc_kernel<kUsePDL>(
        {dim3(p.num_batch, kNumSplits), dim3(kStage1Threads), p.stream}, stage1, scratch_ptr, p.x,
        p.weight, p.num_batch);
    if (status != cudaSuccess) {
      return status;
    }

    // RMSNorm uses one CTA per token because the reduction spans the hidden row.
    constexpr int kRowThreads = kHiddenDim / kElementsPerVector;
    constexpr int kTileThreads =
        kRowThreads % kDefaultStage2Threads == 0 ? kDefaultStage2Threads : 192;
    constexpr int kStage2Threads = kFuseRmsNorm ? kRowThreads : kTileThreads;
    constexpr int kBlockD = kStage2Threads * kElementsPerVector;
    constexpr int kHiddenBlocks = kHiddenDim / kBlockD;
    static_assert(kStage2Threads <= 1024, "stage2 block exceeds the CUDA limit");

    auto stage2 = ihc_pre_or_head_stage2_splitk_kernel<kHCMult, kHiddenDim, kElementsPerVector,
                                                       kStage2Threads, kNumSplits, kUsePDL,
                                                       kFuseRmsNorm, kCastBfloatForNorm, kHasPost>;
    return detail::launch_ihc_kernel<kUsePDL>(
        {dim3(p.num_batch, kHiddenBlocks), dim3(kStage2Threads), p.stream}, stage2, p.y, p.post_out,
        p.x, static_cast<const float*>(scratch_ptr), p.scale, p.base, p.num_batch, p.norm_eps,
        p.hc_eps, p.magnitude, p.rms_weight, p.rms_eps);
  };

  return p.use_pdl ? launch.template operator()<true>() : launch.template operator()<false>();
}

template <int kHiddenDim, bool kFuseRmsNorm, bool kCastBfloatForNorm, bool kHasPost = true>
static cudaError_t dispatch_splitk(const detail::PreHeadParams& p, float* scratch_ptr) {
  int sms = 0;
  if constexpr (HPC_TARGET_ARCH == 90) {
    sms = get_sm_count();
    if (sms <= 0) return cudaErrorInvalidDevice;
  }
  auto launch = [&]<int kBlockK>() -> cudaError_t {
    return launch_splitk<kHiddenDim, kBlockK, kFuseRmsNorm, kCastBfloatForNorm, kHasPost>(
        p, scratch_ptr, sms);
  };
  switch (splitk_block_k<kHasPost>(p.num_batch, kHiddenDim, sms)) {
    case 1024:
      return launch.template operator()<1024>();
    case 2048:
      if constexpr (HPC_TARGET_ARCH == 90 || !kHasPost) {
        return launch.template operator()<2048>();
      }
      return cudaErrorInvalidValue;
    case 4096:
      return launch.template operator()<4096>();
    default:
      return cudaErrorInvalidValue;
  }
}

template <bool kHasPost>
static size_t scratch_floats(int num_batch, int hc_mult, int hidden_dim, bool fuse_rms_norm,
                             DispatchMode mode) {
  if (mode == DispatchMode::kRow || num_batch <= 0 || hc_mult != kChannelCount) return 0;
  if (!is_supported_hidden_dim(hidden_dim)) return 0;
  int sms = 0;
  if (HPC_TARGET_ARCH == 90 || mode == DispatchMode::kAuto) {
    sms = get_sm_count();
    if (sms <= 0) return 0;
  }
  if (mode == DispatchMode::kAuto &&
      num_batch >= splitk_token_threshold<kHasPost>(hidden_dim, fuse_rms_norm, sms)) {
    return 0;
  }
  constexpr int kSlotSize = PartialSlot<kChannelCount, kHasPost>::kStride;
  const int num_splits =
      hc_mult * hidden_dim / splitk_block_k<kHasPost>(num_batch, hidden_dim, sms);
  return static_cast<size_t>(num_batch) * num_splits * kSlotSize;
}

size_t ihc_pre_splitk_scratch_floats(int num_batch, int hc_mult, int hidden_dim, bool fuse_rms_norm,
                                     DispatchMode mode) {
  return scratch_floats<true>(num_batch, hc_mult, hidden_dim, fuse_rms_norm, mode);
}

size_t ihc_head_splitk_scratch_floats(int num_batch, int hc_mult, int hidden_dim,
                                      bool fuse_rms_norm, DispatchMode mode) {
  return scratch_floats<false>(num_batch, hc_mult, hidden_dim, fuse_rms_norm, mode);
}

cudaError_t fuse_ihc_pre_splitk_async(
    __nv_bfloat16* y_ptr, float* post_out_ptr, const __nv_bfloat16* x_ptr, const float* w_ptr,
    const float* hc_scale_ptr, const float* hc_base_ptr, int num_batch, int hc_mult, int hidden_dim,
    float norm_eps, float hc_eps, float magnitude, float* scratch_ptr, cudaStream_t stream,
    bool use_pdl, const __nv_bfloat16* rms_weight_ptr, float rms_eps, bool cast_bfloat_for_norm) {
  return detail::dispatch_hidden_and_norm(
      hc_mult, hidden_dim, rms_weight_ptr, cast_bfloat_for_norm,
      [&]<int kHiddenDim, bool kFuseRmsNorm, bool kCastBF16>() {
        return dispatch_splitk<kHiddenDim, kFuseRmsNorm, kCastBF16, true>(
            {y_ptr, post_out_ptr, x_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch, norm_eps,
             hc_eps, magnitude, stream, rms_weight_ptr, rms_eps, use_pdl},
            scratch_ptr);
      });
}

cudaError_t fuse_ihc_head_splitk_async(__nv_bfloat16* output_ptr, const __nv_bfloat16* x_ptr,
                                       const float* w_ptr, const float* hc_scale_ptr,
                                       const float* hc_base_ptr, int num_batch, int hc_mult,
                                       int hidden_dim, float norm_eps, float hc_eps,
                                       float* scratch_ptr, cudaStream_t stream, bool use_pdl,
                                       const __nv_bfloat16* rms_weight_ptr, float rms_eps,
                                       bool cast_bfloat_for_norm) {
  return detail::dispatch_hidden_and_norm(
      hc_mult, hidden_dim, rms_weight_ptr, cast_bfloat_for_norm,
      [&]<int kHiddenDim, bool kFuseRmsNorm, bool kCastBF16>() {
        return dispatch_splitk<kHiddenDim, kFuseRmsNorm, kCastBF16, false>(
            {output_ptr, nullptr, x_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch, norm_eps,
             hc_eps, 0.f, stream, rms_weight_ptr, rms_eps, use_pdl},
            scratch_ptr);
      });
}

}  // namespace splitk
}  // namespace iHC
}  // namespace hpc
