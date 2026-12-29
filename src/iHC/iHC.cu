// Copyright 2026 Tencent
// Copyright 2026, The FlagOS Contributors.

#include <cuda.h>

#include <algorithm>
#include <limits>

#include "cute/tensor.hpp"
#include "src/iHC/iHC.cuh"
#include "src/iHC/iHC.h"
#include "src/iHC/post_pre.cuh"
#include "src/utils/utils.cuh"

namespace hpc {
namespace iHC {

enum class PreHeadSchedule { kDefault, kUnrollHead, kSeparateReduction };

namespace kernels {

template <int kHCDim, int kElementsPerThread, int kThreadsPerBlock, int kActiveRows, bool kUnroll,
          int kRowsPerBlock, int kProjRows>
__device__ __forceinline__ void ihc_pre_accumulate(const __nv_bfloat16* x_ptr, const float* w_ptr,
                                                   int row_base,
                                                   float (&acc_dot)[kRowsPerBlock][kProjRows],
                                                   float (&acc_sqsum)[kRowsPerBlock],
                                                   int row_offset, int valid_rows = kRowsPerBlock) {
  constexpr int kSpan = kThreadsPerBlock * kElementsPerThread;
  constexpr int kSteps = kHCDim / kSpan;

  static_assert(kHCDim % kSpan == 0, "the block's span must divide hc_mult * hidden_dim");

  auto gW = cute::make_tensor(cute::make_gmem_ptr(w_ptr), RowMajorLayout<kProjRows, kHCDim>{});
  const auto tid = threadIdx.x;
  auto accumulate = [&](int step) {
    const int iflat = step * kSpan + tid * kElementsPerThread;

    vec_t<float, kElementsPerThread> reg_w[kProjRows];
#pragma unroll
    for (int proj = 0; proj < kProjRows; ++proj) {
      reg_w[proj] = ihc_load_weight8(&gW(proj, iflat));
    }

#pragma unroll
    for (int active_row = 0; active_row < kActiveRows; ++active_row) {
      const int row_idx = row_offset + active_row;
      if (active_row >= valid_rows) break;
      const auto reg_x = to<float>(load<__nv_bfloat16, kElementsPerThread>(
          x_ptr + static_cast<int64_t>(row_base + row_idx) * kHCDim + iflat));
      acc_sqsum[row_idx] = ihc_dot(acc_sqsum[row_idx], reg_x, reg_x);
#pragma unroll
      for (int proj = 0; proj < kProjRows; ++proj) {
        acc_dot[row_idx][proj] = ihc_dot(acc_dot[row_idx][proj], reg_x, reg_w[proj]);
      }
    }
  };

  if constexpr (kUnroll) {
    cute::for_each(cute::make_seq<kSteps>{}, accumulate);
  } else {
    for (int step = 0; step < kSteps; ++step) {
      accumulate(step);
    }
  }
}

template <int kHCMult, int kHiddenDim, int kElementsPerThread, int kRowsPerBlock,
          int kThreadsPerBlock, bool kHasPost, bool kUsePDL = false, bool kFuseRmsNorm = false,
          bool kCastBfloatForNorm = false, bool kShareTail = false,
          PreHeadSchedule kSchedule = PreHeadSchedule::kDefault>
__global__ void __launch_bounds__(kThreadsPerBlock)
    fuse_ihc_pre_or_head_kernel(__nv_bfloat16* y_ptr, float* post_out_ptr,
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
  constexpr float kInvHiddenDim = 1.0f / kHiddenDim;

  static_assert(kHiddenDim % (kThreadsPerBlock * kElementsPerThread) == 0,
                "kThreadsPerBlock * kElementsPerThread must divide kHiddenDim");
  static_assert(kThreadsPerBlock % kWarpSize == 0, "block must be whole warps");

  if constexpr (kUsePDL) {
    cudaGridDependencySynchronize();
  }

  const int row_base = blockIdx.x * kRowsPerBlock;
  const int valid_rows = min(kRowsPerBlock, num_batch - row_base);

  const auto tid = threadIdx.x;
  const int warp = tid / kWarpSize;
  const int lane = tid % kWarpSize;

  __shared__ float smem_partial[kRowsPerBlock][kProjRows + 1][kWarpsPerBlock];
  __shared__ __align__(sizeof(float) * kHCMult) float smem_pre_gates[kRowsPerBlock][kHCMult];

  float acc_dot[kRowsPerBlock][kProjRows] = {};
  float acc_sqsum[kRowsPerBlock] = {};

  constexpr bool kUnrollHead = kSchedule == PreHeadSchedule::kUnrollHead;
  constexpr bool kUnroll =
      kUnrollHead || (HPC_TARGET_ARCH == 90 && !kHasPost && kRowsPerBlock == 2 && kChunks == 1);
  auto accumulate = [&](auto rows, int offset = 0, int valid_rows = kRowsPerBlock) {
    constexpr int kRows = decltype(rows)::value;
    ihc_pre_accumulate<kHCDim, kElementsPerThread, kThreadsPerBlock, kRows, kUnroll>(
        x_ptr, w_ptr, row_base, acc_dot, acc_sqsum, offset, valid_rows);
  };
  auto accumulate_rows = [&] {
    for (int row = 0; row < valid_rows; ++row) {
      accumulate(cute::_1{}, row);
    }
  };

  if (valid_rows == kRowsPerBlock) {
    accumulate(cute::Int<kRowsPerBlock>{});
  } else if constexpr (kUnrollHead) {
    accumulate(cute::_1{});
  } else if constexpr (kShareTail && kRowsPerBlock == 4 && kHiddenDim != 4096) {
    if (valid_rows == 3) {
      accumulate(cute::_3{});
    } else if (valid_rows == 2) {
      accumulate(cute::_2{});
    } else {
      accumulate_rows();
    }
  } else if constexpr (kShareTail) {
    accumulate(cute::Int<kRowsPerBlock - 1>{}, 0, valid_rows);
  } else {
    accumulate_rows();
  }

#pragma unroll
  for (int row_idx = 0; row_idx < kRowsPerBlock; ++row_idx) {
    ihc_store_warp_sums(acc_dot[row_idx], acc_sqsum[row_idx], smem_partial[row_idx]);
  }
  __syncthreads();

  constexpr bool kFuseReduction =
      HPC_TARGET_ARCH == 90 && kSchedule != PreHeadSchedule::kSeparateReduction;
  ihc_compute_gates<kHiddenDim, kHasPost, kFuseReduction>(
      smem_partial, smem_pre_gates, post_out_ptr, row_base, valid_rows, hc_scale_ptr, hc_base_ptr,
      norm_eps, hc_eps, magnitude);
  __syncthreads();

  for (int row_idx = 0; row_idx < valid_rows; ++row_idx) {
    const auto pre_gates = load<float, kHCMult>(&smem_pre_gates[row_idx][0]);
    const auto* x_row_ptr = x_ptr + (row_base + row_idx) * kHCDim;
    auto gX =
        cute::make_tensor(cute::make_gmem_ptr(x_row_ptr), RowMajorLayout<kHCMult, kHiddenDim>{});
    __nv_bfloat16* y_row_ptr = y_ptr + (row_base + row_idx) * kHiddenDim;

    vec_t<float, kElementsPerThread> reg_y[kChunks] = {};
    float y_sqsum = 0.f;

#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
      const int col = (ch * kThreadsPerBlock + tid) * kElementsPerThread;

#pragma unroll
      for (int channel = 0; channel < kHCMult; ++channel) {
        const auto reg_x = to<float>(load<__nv_bfloat16, kElementsPerThread>(&gX(channel, col)));
        reg_y[ch] = ihc_scale_add(pre_gates[channel], reg_x, reg_y[ch]);
      }

      if constexpr (kFuseRmsNorm) {
        if constexpr (kCastBfloatForNorm) {
          reg_y[ch] = to<float>(to<__nv_bfloat16>(reg_y[ch]));
        }
        y_sqsum = ihc_dot(y_sqsum, reg_y[ch], reg_y[ch]);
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
        const auto rms_weights =
            to<float>(load<__nv_bfloat16, kElementsPerThread>(rms_weight_ptr + col));
        reg_y[ch] = ihc_apply_rms(reg_y[ch], rms_scale, rms_weights);
        store(y_row_ptr + col, to<__nv_bfloat16>(reg_y[ch]));
      }
    }
  }

  if constexpr (kUsePDL) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
}

template <int kHCMult, int kHiddenDim, int kElementsPerThread, int kThreadsPerBlock, bool kUsePDL,
          bool kGroupByRow>
__global__ void __launch_bounds__(kThreadsPerBlock)
    fuse_ihc_post_kernel(__nv_bfloat16* output_ptr, const __nv_bfloat16* x_ptr,
                         const __nv_bfloat16* residual_ptr, const float* post_gates_ptr) {
  if constexpr (kUsePDL) {
    cudaGridDependencySynchronize();
  }
  constexpr int kBlocksPerRow = kHiddenDim / (kThreadsPerBlock * kElementsPerThread);
  const int row = kGroupByRow ? blockIdx.x / kBlocksPerRow : blockIdx.x;
  const int block_col = kGroupByRow ? blockIdx.x % kBlocksPerRow : blockIdx.y;
  const auto post_gates = load<float, kHCMult>(post_gates_ptr + row * kHCMult);

  const auto tid = threadIdx.x;
  const int col = (block_col * blockDim.x + tid) * kElementsPerThread;
  const __nv_bfloat16* x_row_ptr = x_ptr + row * kHiddenDim + col;
  constexpr RowMajorLayout<kHCMult, kHiddenDim> channels{};
  const int offset = row * cute::cosize(channels);
  auto gRes = cute::make_tensor(cute::make_gmem_ptr(residual_ptr + offset), channels);
  auto gY = cute::make_tensor(cute::make_gmem_ptr(output_ptr + offset), channels);
  auto gResCol = gRes(cute::_, col);
  auto gYCol = gY(cute::_, col);

  const auto reg_x = to<float>(load<__nv_bfloat16, kElementsPerThread>(x_row_ptr));

#pragma unroll
  for (int channel = 0; channel < kHCMult; ++channel) {
    const auto reg_residual = to<float>(load<__nv_bfloat16, kElementsPerThread>(&gResCol(channel)));

    const auto reg_output = ihc_scale_add(post_gates[channel], reg_x, reg_residual);
    store(&gYCol(channel), to<__nv_bfloat16>(reg_output));
  }

  if constexpr (kUsePDL) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
}

}  // namespace kernels

namespace detail {

static constexpr int kPostThreadsPerBlock = 128;

template <int kHiddenDim>
inline constexpr int kDefaultRowThreads = kHiddenDim == 3072 ? 192 : 256;

// Row kernels use 32-bit element offsets within each launch.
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
          bool kCastBfloatForNorm, int kThreads, PreHeadSchedule kSchedule>
static cudaError_t launch_pre_head_rows(const PreHeadParams& p, int64_t first, int rows,
                                        int min_shared_tail_rows) {
  const int blocks = (rows + kRowsPerBlock - 1) / kRowsPerBlock;
  const int64_t offset = first * kHiddenDim;
  auto launch = [&]<bool kUsePDL, bool kShareTail = false>() -> cudaError_t {
    auto kernel = kernels::fuse_ihc_pre_or_head_kernel<
        kChannelCount, kHiddenDim, kElementsPerVector, kRowsPerBlock, kThreads, kHasPost, kUsePDL,
        kFuseRmsNorm, kCastBfloatForNorm, kShareTail, kSchedule>;
    return launch_ihc_kernel<kUsePDL>({dim3(blocks), dim3(kThreads), p.stream}, kernel,
                                      p.y + offset,
                                      kHasPost ? p.post_out + first * kChannelCount : nullptr,
                                      p.x + offset * kChannelCount, p.weight, p.scale, p.base, rows,
                                      p.norm_eps, p.hc_eps, p.magnitude, p.rms_weight, p.rms_eps);
  };
  if constexpr (HPC_TARGET_ARCH == 90 && kRowsPerBlock > 2) {
    if (rows % kRowsPerBlock >= min_shared_tail_rows) {
      return p.use_pdl ? launch.template operator()<true, true>()
                       : launch.template operator()<false, true>();
    }
  }
  return p.use_pdl ? launch.template operator()<true>() : launch.template operator()<false>();
}

template <int kRows, int kThreads, PreHeadSchedule kSchedule = PreHeadSchedule::kDefault>
struct PreHeadTile {
  static_assert(kSchedule != PreHeadSchedule::kUnrollHead || kRows == 2);
  int min_shared_tail_rows = 2;  // Zero selects the shared-tail kernel even for full tiles.
};

template <int kHiddenDim, bool kHasPost, bool kFuseRmsNorm, typename Launch>
static cudaError_t dispatch_pre_head_sm90(int num_batch, Launch launch) {
  const int sms = get_sm_count();
  if (sms <= 0) return cudaErrorInvalidDevice;
  // Count token waves before grouping rows into CTAs.
  const int waves = 1 + (num_batch - 1) / sms;
  constexpr int kRowThreads = kHiddenDim / kElementsPerVector;

  if (waves == 1) {
    if constexpr (kHasPost && kHiddenDim == 4096) {
      if (num_batch * 10 >= sms * 9) return launch(PreHeadTile<2, kRowThreads>{});
    }
    if constexpr (!kHasPost && kHiddenDim == 6144 && !kFuseRmsNorm) {
      if (sms - num_batch < sms / 16) return launch(PreHeadTile<2, 384>{});
    }
    return launch(PreHeadTile<1, kRowThreads>{});
  }

  if (waves == 2) {
    if constexpr (kHasPost && kHiddenDim == 6144 && !kFuseRmsNorm) {
      if (4 * num_batch >= 7 * sms) return launch(PreHeadTile<4, 384>{});
    }
    constexpr int kThreads = !kHasPost && kHiddenDim == 6144 ? 384 : kRowThreads;
    return launch(PreHeadTile<2, kThreads>{});
  }

  if constexpr (kHiddenDim == 3072) {
    if constexpr (kHasPost) {
      if (waves <= 4) return launch(PreHeadTile<2, 384>{});
      if ((waves > 8 && waves <= 16) || (waves > 24 && waves <= 30)) {
        return launch(PreHeadTile<4, 128>{});
      }
    } else {
      if (waves <= 6 || (waves > 8 && waves <= 14)) return launch(PreHeadTile<2, 128>{});
    }
    return launch(PreHeadTile<4, 192>{});
  } else if constexpr (!kHasPost) {
    if constexpr (kHiddenDim == 4096) {
      const bool near_six_waves = waves == 6 && 6 * sms - num_batch <= sms / 16;
      const bool unroll =
          kFuseRmsNorm ? (waves <= 6 || waves > 10) : (waves <= 4 || near_six_waves);
      if (unroll) return launch(PreHeadTile<2, 256, PreHeadSchedule::kUnrollHead>{});
    } else {
      static_assert(kHiddenDim == 6144);
      if (kFuseRmsNorm && waves == 9) return launch(PreHeadTile<4, 256>{});
      if (waves <= 4 || waves >= 8) return launch(PreHeadTile<2, 384>{});
    }
    return launch(PreHeadTile<2, 256>{});
  } else {
    if constexpr (kHiddenDim == 6144) {
      if (waves <= 4) return launch(PreHeadTile<4, 384>{});
      if (num_batch > 4 * sms + 1 && waves <= 6) return launch(PreHeadTile<3, 256>{});
      if (waves > 8 && waves <= 12) {
        const int min_shared_tail_rows = kFuseRmsNorm && waves == 9 ? 3 : 2;
        return launch(PreHeadTile<6, 192>{min_shared_tail_rows});
      }
    } else {
      static_assert(kHiddenDim == 4096);
      if (waves == 3 || waves == 6 || (num_batch > 16 * sms + 1 && waves <= 18)) {
        return launch(PreHeadTile<3, 256>{});
      }
      if (waves > 8 && waves <= 12) return launch(PreHeadTile<4, 128>{});
      if (kFuseRmsNorm && num_batch >= sm90_token_threshold(12288, sms)) {
        return launch(PreHeadTile<4, 256, PreHeadSchedule::kSeparateReduction>{0});
      }
    }
    return launch(PreHeadTile<4, 256>{});
  }
}

template <int kHiddenDim, bool kHasPost, bool kFuseRmsNorm, typename Launch>
static cudaError_t dispatch_pre_head_sm100(int num_batch, Launch launch) {
  const int sms = get_sm_count();
  if constexpr (kHiddenDim == 3072) {
    if (num_batch <= sms || (!kHasPost && num_batch < 320)) {
      return launch(PreHeadTile<1, 384>{});
    }
    if constexpr (kHasPost) {
      if (num_batch < 320) return launch(PreHeadTile<2, 384>{});
      if (num_batch <= 8 * sms) return launch(PreHeadTile<4, 192>{});
    } else {
      if (num_batch < 1024) return launch(PreHeadTile<2, 192>{});
    }
    return launch(PreHeadTile<4, 128>{});
  } else if constexpr (kHiddenDim == 6144) {
    if (num_batch <= sms) return launch(PreHeadTile<1, 768>{});
    if (num_batch < (kHasPost ? 320 : 768)) return launch(PreHeadTile<2, 384>{});
    if constexpr (kHasPost) {
      if (num_batch < 768) return launch(PreHeadTile<4, 384>{});
      if (kFuseRmsNorm && num_batch >= 2048) return launch(PreHeadTile<4, 128>{});
    } else {
      if (kFuseRmsNorm && num_batch >= 2048 && num_batch < 8192) {
        return launch(PreHeadTile<4, 192>{});
      }
    }
    return launch(PreHeadTile<4, 256>{});
  } else {
    static_assert(kHiddenDim == 4096);
    if (num_batch <= sms) return launch(PreHeadTile<1, 512>{});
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
}

template <int kHiddenDim, bool kHasPost, bool kFuseRmsNorm, bool kCastBfloatForNorm>
static cudaError_t launch_pre_head(const PreHeadParams& p) {
  auto launch = [&]<int kRows, int kThreads, PreHeadSchedule kSchedule>(
                    PreHeadTile<kRows, kThreads, kSchedule> tile) -> cudaError_t {
    return launch_row_chunks<kHiddenDim>(p.num_batch, [&](int64_t first, int rows) {
      return launch_pre_head_rows<kHiddenDim, kRows, kHasPost, kFuseRmsNorm, kCastBfloatForNorm,
                                  kThreads, kSchedule>(p, first, rows, tile.min_shared_tail_rows);
    });
  };

  if constexpr (HPC_TARGET_ARCH == 90) {
    return dispatch_pre_head_sm90<kHiddenDim, kHasPost, kFuseRmsNorm>(p.num_batch, launch);
  } else if constexpr (HPC_ARCH_IN((100, 103))) {
    return dispatch_pre_head_sm100<kHiddenDim, kHasPost, kFuseRmsNorm>(p.num_batch, launch);
  } else {
    return launch(PreHeadTile<1, kDefaultRowThreads<kHiddenDim>>{});
  }
}

template <int kHiddenDim, int kThreads, bool kGroupByRow>
static cudaError_t launch_post_shape(__nv_bfloat16* output_ptr, const __nv_bfloat16* x_ptr,
                                     const __nv_bfloat16* residual_ptr, const float* post_gates_ptr,
                                     int num_batch, cudaStream_t stream, bool use_pdl) {
  constexpr int kBlockWidth = kThreads * kElementsPerVector;
  static_assert(kHiddenDim % kBlockWidth == 0);
  constexpr int kBlocksPerRow = kHiddenDim / kBlockWidth;
  const dim3 block(kThreads);
  const dim3 grid = kGroupByRow ? dim3(num_batch * kBlocksPerRow) : dim3(num_batch, kBlocksPerRow);

  auto launch = [&]<bool kUsePDL>() -> cudaError_t {
    auto kernel = kernels::fuse_ihc_post_kernel<kChannelCount, kHiddenDim, kElementsPerVector,
                                                kThreads, kUsePDL, kGroupByRow>;
    return launch_ihc_kernel<kUsePDL>({grid, block, stream}, kernel, output_ptr, x_ptr,
                                      residual_ptr, post_gates_ptr);
  };
  return use_pdl ? launch.template operator()<true>() : launch.template operator()<false>();
}

inline bool should_group_post_by_row(int64_t residual_bytes) {
  static const int64_t threshold_bytes = []() -> int64_t {
    constexpr int64_t kReferenceThresholdBytes = 32 * 1024 * 1024;
    constexpr int64_t kReferenceL2Bytes = 50 * 1024 * 1024;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return kReferenceThresholdBytes;
    return kReferenceThresholdBytes * prop.l2CacheSize / kReferenceL2Bytes;
  }();
  return residual_bytes >= threshold_bytes;
}

template <int kHiddenDim>
static cudaError_t launch_post(__nv_bfloat16* output_ptr, const __nv_bfloat16* x_ptr,
                               const __nv_bfloat16* residual_ptr, const float* post_gates_ptr,
                               int num_batch, cudaStream_t stream, bool use_pdl) {
  auto launch = [&]<int kThreads, bool kGroupByRow = false>() -> cudaError_t {
    return launch_row_chunks<kHiddenDim>(num_batch, [&](int64_t first, int rows) {
      const int64_t offset = first * kHiddenDim;
      return launch_post_shape<kHiddenDim, kThreads, kGroupByRow>(
          output_ptr + offset * kChannelCount, x_ptr + offset,
          residual_ptr + offset * kChannelCount, post_gates_ptr + first * kChannelCount, rows,
          stream, use_pdl);
    });
  };
  if constexpr (HPC_TARGET_ARCH == 90) {
    // Group blocks by row to keep accesses to large residual tensors contiguous.
    constexpr int kRowBytes = kChannelCount * kHiddenDim * sizeof(__nv_bfloat16);
    if (should_group_post_by_row(static_cast<int64_t>(num_batch) * kRowBytes)) {
      return launch.template operator()<kPostThreadsPerBlock, true>();
    }
  } else if constexpr (HPC_ARCH_IN((100, 103)) && kHiddenDim == 4096) {
    if (num_batch >= 4096) return launch.template operator()<256>();
  }
  return launch.template operator()<kPostThreadsPerBlock>();
}

}  // namespace detail

cudaError_t fuse_ihc_pre_async(__nv_bfloat16* y_ptr, float* post_out_ptr,
                               const __nv_bfloat16* x_ptr, const float* w_ptr,
                               const float* hc_scale_ptr, const float* hc_base_ptr, int num_batch,
                               int hc_mult, int hidden_dim, float norm_eps, float hc_eps,
                               float magnitude, cudaStream_t stream,
                               const __nv_bfloat16* rms_weight_ptr, float rms_eps,
                               bool cast_bfloat_for_norm, bool use_pdl) {
  return detail::dispatch_hidden_and_norm(
      hc_mult, hidden_dim, rms_weight_ptr, cast_bfloat_for_norm,
      [&]<int kHiddenDim, bool kFuseRmsNorm, bool kCastBF16>() {
        return detail::launch_pre_head<kHiddenDim, true, kFuseRmsNorm, kCastBF16>(
            {y_ptr, post_out_ptr, x_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch, norm_eps,
             hc_eps, magnitude, stream, rms_weight_ptr, rms_eps, use_pdl});
      });
}

#if !HPC_ARCH_IN((90, 100, 103))
cudaError_t detail::launch_post_pre(const PostPreParams& p) {
  return dispatch_post_pre(
      p, [&]<int kHiddenDim, bool kFuseRmsNorm, bool kCastBF16, bool kUsePDL>() {
        constexpr int kThreads = kDefaultRowThreads<kHiddenDim>;
        using Config =
            PostPreRowsConfig<kHiddenDim, 1, kThreads, kThreads, kFuseRmsNorm, kCastBF16, kUsePDL>;
        return launch_rows<Config>(p);
      });
}
#endif

cudaError_t fuse_ihc_post_pre_async(__nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr, float* post_out_ptr,
                                    const __nv_bfloat16* xa_ptr, const __nv_bfloat16* residual_ptr,
                                    const float* post_in_ptr, const float* w_ptr,
                                    const float* hc_scale_ptr, const float* hc_base_ptr,
                                    int num_batch, int hc_mult, int hidden_dim, float norm_eps,
                                    float hc_eps, float magnitude, cudaStream_t stream,
                                    const __nv_bfloat16* rms_weight_ptr, float rms_eps,
                                    bool cast_bfloat_for_norm, bool use_pdl) {
  if (hc_mult != kChannelCount) return cudaErrorInvalidValue;
  return detail::launch_post_pre({y_ptr, z_ptr, post_out_ptr, xa_ptr, residual_ptr, post_in_ptr,
                                  w_ptr, hc_scale_ptr, hc_base_ptr, num_batch, hidden_dim, norm_eps,
                                  hc_eps, magnitude, stream, rms_weight_ptr, rms_eps,
                                  cast_bfloat_for_norm, use_pdl});
}

cudaError_t fuse_ihc_post_async(__nv_bfloat16* output_ptr, const __nv_bfloat16* x_ptr,
                                const __nv_bfloat16* residual_ptr, const float* post_gates_ptr,
                                int num_batch, int hc_mult, int hidden_dim, cudaStream_t stream,
                                bool use_pdl) {
  return detail::dispatch_hidden(hc_mult, hidden_dim, [&]<int kHiddenDim>() {
    return detail::launch_post<kHiddenDim>(output_ptr, x_ptr, residual_ptr, post_gates_ptr,
                                           num_batch, stream, use_pdl);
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
      [&]<int kHiddenDim, bool kFuseRmsNorm, bool kCastBF16>() {
        return detail::launch_pre_head<kHiddenDim, false, kFuseRmsNorm, kCastBF16>(
            {output_ptr, nullptr, x_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch, norm_eps,
             hc_eps, 0.f, stream, rms_weight_ptr, rms_eps, use_pdl});
      });
}

}  // namespace iHC
}  // namespace hpc
