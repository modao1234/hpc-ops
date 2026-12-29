// Copyright 2026 Tencent
// Copyright 2026, The FlagOS Contributors.

#ifndef SRC_IHC_POST_PRE_CUH_
#define SRC_IHC_POST_PRE_CUH_

#include <cooperative_groups.h>
#include <cuda.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include "cute/tensor.hpp"
#include "src/iHC/iHC.cuh"
#include "src/iHC/iHC.h"
#include "src/utils/utils.cuh"

namespace hpc {
namespace iHC {

inline constexpr int kPostPreElementsPerThread = kElementsPerVector;

template <int kHiddenDim_>
struct PostPreLayouts {
  static constexpr int kHiddenDim = kHiddenDim_;
  static constexpr int kHCMult = kChannelCount;
  static constexpr int kProjRows = 2 * kHCMult;

  // Keep the leading stride 64-bit even for batches with more than 2^31 elements.
  template <typename Rows>
  CUTE_HOST_DEVICE static constexpr auto row_layout(Rows rows) {
    return cute::make_layout(cute::make_shape(rows, cute::Int<kHiddenDim>{}),
                             cute::Stride<cute::C<int64_t{kHiddenDim}>, cute::Int<1>>{});
  }

  template <typename Rows>
  CUTE_HOST_DEVICE static constexpr auto channel_layout(Rows rows) {
    using Stride = cute::Stride<cute::C<int64_t{kHCMult * kHiddenDim}>,
                                cute::C<int64_t{kHiddenDim}>, cute::Int<1>>;
    return cute::make_layout(cute::make_shape(rows, cute::Int<kHCMult>{}, cute::Int<kHiddenDim>{}),
                             Stride{});
  }

  using LayoutRow = decltype(row_layout(cute::Int<1>{}));
  using LayoutChannels = decltype(channel_layout(cute::Int<1>{}));
  using LayoutWeight = decltype(channel_layout(cute::Int<kProjRows>{}));
  using LayoutChannelRow = RowMajorLayout<kHCMult, kHiddenDim>;

  __device__ __forceinline__ static auto make_gmem_tensors(const __nv_bfloat16* xa,
                                                           const __nv_bfloat16* residual,
                                                           __nv_bfloat16* y, __nv_bfloat16* z,
                                                           const float* weight, int num_batch) {
    const auto rows = row_layout(num_batch);
    const auto channels = channel_layout(num_batch);
    return cute::make_tuple(cute::make_tensor(cute::make_gmem_ptr(xa), rows),
                            cute::make_tensor(cute::make_gmem_ptr(residual), channels),
                            cute::make_tensor(cute::make_gmem_ptr(y), channels),
                            cute::make_tensor(cute::make_gmem_ptr(z), rows),
                            cute::make_tensor(cute::make_gmem_ptr(weight), LayoutWeight{}));
  }
};

template <int kHiddenDim_, int kClusterX_, bool kFuseRmsNorm_, bool kCastBfloatForNorm_,
          bool kUsePDL_ = false, int kMinBlocksPerSm_ = 0>
struct PostPreClusterConfig : PostPreLayouts<kHiddenDim_> {
  using PostPreLayouts<kHiddenDim_>::kHiddenDim;
  static constexpr int kClusterX = kClusterX_;
  static constexpr int kElementsPerThread = kPostPreElementsPerThread;
  static constexpr int kHiddenPerBlock = kHiddenDim / kClusterX;
  static constexpr int kThreadsPerBlock = kHiddenPerBlock / kElementsPerThread;
  static constexpr int kWarpsPerBlock = kThreadsPerBlock / 32;
  static constexpr int kMinBlocksPerSm = kMinBlocksPerSm_;
  static constexpr bool kFuseRmsNorm = kFuseRmsNorm_;
  static constexpr bool kCastBfloatForNorm = kCastBfloatForNorm_;
  static constexpr bool kUsePDL = kUsePDL_;

  static_assert(kHiddenDim % (kClusterX * kElementsPerThread) == 0 && kThreadsPerBlock % 32 == 0,
                "shards must contain whole warps");
  static_assert(kClusterX <= 8, "use a portable cluster size");
};

template <int kHiddenDim_, int kThreadsPerBlock_, bool kFuseRmsNorm_, bool kCastBfloatForNorm_,
          bool kUsePDL_ = false, bool kWeightsAligned32_ = false, bool kUsePairFma_ = false,
          bool kRetainPostOutput_ = true, int kMinBlocksPerSm_ = 0>
struct PostPreSingleRowConfig : PostPreLayouts<kHiddenDim_> {
  using PostPreLayouts<kHiddenDim_>::kHiddenDim;
  static constexpr int kThreadsPerBlock = kThreadsPerBlock_;
  static constexpr int kElementsPerThread = kPostPreElementsPerThread;
  static constexpr int kChunksPerRow = kHiddenDim / (kThreadsPerBlock * kElementsPerThread);
  static constexpr int kWarpsPerBlock = kThreadsPerBlock / 32;
  static constexpr int kMinBlocksPerSm = kMinBlocksPerSm_;
  static constexpr bool kFuseRmsNorm = kFuseRmsNorm_;
  static constexpr bool kCastBfloatForNorm = kCastBfloatForNorm_;
  static constexpr bool kUsePDL = kUsePDL_;
  static constexpr bool kWeightsAligned32 = kWeightsAligned32_;
  static constexpr bool kUsePairFma = kUsePairFma_;
  static constexpr bool kRetainPostOutput = kRetainPostOutput_;

  static_assert(kThreadsPerBlock % 32 == 0 &&
                    kHiddenDim % (kThreadsPerBlock * kElementsPerThread) == 0,
                "whole warps and complete column tiles");
};

template <int kHiddenDim_, int kRowsPerBlock_, int kThreadsPerBlock_, int kEpilogueThreadsPerRow_,
          bool kFuseRmsNorm_, bool kCastBfloatForNorm_, bool kUsePDL_ = false,
          bool kWeightsAligned32_ = false, bool kSharedPost_ = false, int kMinBlocksPerSm_ = 0,
          bool kFullTiles_ = false>
struct PostPreRowsConfig : PostPreLayouts<kHiddenDim_> {
  using PostPreLayouts<kHiddenDim_>::kHiddenDim;
  static constexpr int kRowsPerBlock = kRowsPerBlock_;
  static constexpr int kThreadsPerBlock = kThreadsPerBlock_;
  static constexpr int kEpilogueThreadsPerRow = kEpilogueThreadsPerRow_;
  static constexpr int kElementsPerThread = kPostPreElementsPerThread;
  static constexpr int kWarpsPerBlock = kThreadsPerBlock / 32;
  static constexpr int kChunksPerRow = kHiddenDim / (kThreadsPerBlock * kElementsPerThread);
  static constexpr int kRowGroups = kThreadsPerBlock / kEpilogueThreadsPerRow;
  static constexpr int kEpilogueWarpsPerRow = kEpilogueThreadsPerRow / 32;
  static constexpr int kEpilogueChunksPerRow =
      kHiddenDim / (kEpilogueThreadsPerRow * kElementsPerThread);
  static constexpr int kMinBlocksPerSm = kMinBlocksPerSm_;
  static constexpr bool kFuseRmsNorm = kFuseRmsNorm_;
  static constexpr bool kCastBfloatForNorm = kCastBfloatForNorm_;
  static constexpr bool kUsePDL = kUsePDL_;
  static constexpr bool kWeightsAligned32 = kWeightsAligned32_;
  static constexpr bool kSharedPost = kSharedPost_;
  static constexpr bool kSkipFirstRowCheck =
      HPC_TARGET_ARCH == 90 && kSharedPost && kThreadsPerBlock == 256;
  static constexpr bool kFuseGateReduction = HPC_TARGET_ARCH == 90;
  static constexpr bool kFullTiles =
      kFullTiles_ ||
      (kRowsPerBlock == 1 && (HPC_TARGET_ARCH == 90 || (kHiddenDim == 4096 && kFuseRmsNorm)));
  static constexpr bool kUnrollChannels = HPC_TARGET_ARCH == 90 && kFullTiles;

  using SLayoutPost = decltype(cute::make_layout(
      cute::Shape<cute::Int<kRowsPerBlock>, cute::Int<kChannelCount>, cute::Int<kHiddenDim>>{},
      cute::LayoutRight{}));
  static constexpr size_t kShmSize =
      kSharedPost ? sizeof(__nv_bfloat16) * cute::cosize_v<SLayoutPost> : 0;

  static_assert(is_supported_hidden_dim(kHiddenDim), "supported hidden dimensions");
  static_assert(kHiddenDim % (kThreadsPerBlock * kElementsPerThread) == 0,
                "block span must divide hidden size");
  static_assert(kEpilogueThreadsPerRow % 32 == 0 && kThreadsPerBlock % kEpilogueThreadsPerRow == 0,
                "each row group must contain whole warps");
  static_assert(kHiddenDim % (kEpilogueThreadsPerRow * kElementsPerThread) == 0,
                "row span must divide hidden size");
};

namespace kernels {

template <typename Config, typename TensorZ, typename TensorY>
__device__ __forceinline__ void ihc_mix_epilogue(TensorZ& gZ, const TensorY& post,
                                                 const float* pre_gates_ptr, int row_base,
                                                 int valid_rows,
                                                 const __nv_bfloat16* rms_weight_ptr, float rms_eps,
                                                 float* norm_partial) {
  constexpr int kHCMult = Config::kHCMult;
  constexpr int kHiddenDim = Config::kHiddenDim;
  constexpr int kElementsPerThread = Config::kElementsPerThread;
  constexpr int kRowsPerBlock = Config::kRowsPerBlock;
  constexpr int kThreadsPerRow = Config::kEpilogueThreadsPerRow;
  constexpr int kRowGroups = Config::kRowGroups;
  constexpr int kWarpsPerRow = Config::kEpilogueWarpsPerRow;
  constexpr int kChunksPerRow = Config::kEpilogueChunksPerRow;
  constexpr bool kFuseRmsNorm = Config::kFuseRmsNorm;
  constexpr bool kCastBfloatForNorm = Config::kCastBfloatForNorm;

  const auto idx = threadIdx.x;
  const int igroup = idx / kThreadsPerRow;
  const int idx_in_row = idx % kThreadsPerRow;
  const int ilane = idx_in_row % 32;
  const int iwarp = idx_in_row / 32;

#pragma unroll 1
  for (int iwave = 0; iwave < (kRowsPerBlock + kRowGroups - 1) / kRowGroups; ++iwave) {
    const int irow_local = iwave * kRowGroups + igroup;
    const bool is_valid = irow_local < valid_rows;
    using SavedOutput =
        std::conditional_t<kFuseRmsNorm && kCastBfloatForNorm, __nv_bfloat16, float>;
    vec_t<SavedOutput, kElementsPerThread> saved[kChunksPerRow];
    float output_sqsum = 0.f;

    if (is_valid) {
      const auto gates = load<float, kHCMult>(pre_gates_ptr + irow_local * kHCMult);
      const int y_row = Config::kSharedPost ? irow_local : row_base + irow_local;
      const int z_row = row_base + irow_local;
#pragma unroll
      for (int ichunk = 0; ichunk < kChunksPerRow; ++ichunk) {
        const int icol = (ichunk * kThreadsPerRow + idx_in_row) * kElementsPerThread;
        vec_t<float, kElementsPerThread> rOut{};
#pragma unroll
        for (int ichannel = 0; ichannel < kHCMult; ++ichannel) {
          const auto values =
              to<float>(load<__nv_bfloat16, kElementsPerThread>(&post(y_row, ichannel, icol)));
          rOut = ihc_scale_add(gates[ichannel], values, rOut);
        }
        if constexpr (kFuseRmsNorm) {
          if constexpr (kCastBfloatForNorm) {
            saved[ichunk] = to<__nv_bfloat16>(rOut);
            rOut = to<float>(saved[ichunk]);
          } else {
            saved[ichunk] = rOut;
          }
          output_sqsum = ihc_dot(output_sqsum, rOut, rOut);
        } else {
          store(&gZ(z_row, icol), to<__nv_bfloat16>(rOut));
        }
      }
    }

    if constexpr (kFuseRmsNorm) {
      const float warp_sum = warp_reduce_sum_xor(output_sqsum);
      if (ilane == 0 && irow_local < kRowsPerBlock) {
        norm_partial[irow_local * kWarpsPerRow + iwarp] = warp_sum;
      }
      __syncthreads();
      if (is_valid) {
        float total = 0.f;
#pragma unroll
        for (int iw = 0; iw < kWarpsPerRow; ++iw) {
          total += norm_partial[irow_local * kWarpsPerRow + iw];
        }
        const float rms_scale = rsqrtf_ftz(total * (1.f / kHiddenDim) + rms_eps);
        const int z_row = row_base + irow_local;
#pragma unroll
        for (int ichunk = 0; ichunk < kChunksPerRow; ++ichunk) {
          const int icol = (ichunk * kThreadsPerRow + idx_in_row) * kElementsPerThread;
          const auto rms_weights =
              to<float>(load<__nv_bfloat16, kElementsPerThread>(rms_weight_ptr + icol));
          auto rOut = to<float>(saved[ichunk]);
          rOut = ihc_apply_rms(rOut, rms_scale, rms_weights);
          store(&gZ(z_row, icol), to<__nv_bfloat16>(rOut));
        }
      }
    }
  }
}

template <typename Config>
__global__ void __launch_bounds__(Config::kThreadsPerBlock, Config::kMinBlocksPerSm)
    fuse_ihc_post_pre_cluster_kernel(__nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr,
                                     float* post_out_ptr, const __nv_bfloat16* xa_ptr,
                                     const __nv_bfloat16* residual_ptr, const float* post_in_ptr,
                                     const float* w_ptr, const float* hc_scale_ptr,
                                     const float* hc_base_ptr, int num_batch, float norm_eps,
                                     float hc_eps, float magnitude,
                                     const __nv_bfloat16* rms_weight_ptr = nullptr,
                                     float rms_eps = 0.f) {
  constexpr int kHCMult = Config::kHCMult;
  constexpr int kProjRows = Config::kProjRows;
  constexpr int kHiddenDim = Config::kHiddenDim;
  constexpr int kClusterX = Config::kClusterX;
  constexpr int kElementsPerThread = Config::kElementsPerThread;
  constexpr int kHiddenPerBlock = Config::kHiddenPerBlock;
  constexpr int kWarpsPerBlock = Config::kWarpsPerBlock;
  constexpr bool kFuseRmsNorm = Config::kFuseRmsNorm;
  constexpr bool kCastBfloatForNorm = Config::kCastBfloatForNorm;
  constexpr bool kUsePDL = Config::kUsePDL;

  auto [gXa, gRes, gY, gZ, gW] =
      Config::make_gmem_tensors(xa_ptr, residual_ptr, y_ptr, z_ptr, w_ptr, num_batch);

  const auto cluster = cooperative_groups::this_cluster();
  const int icta_in_cluster = cluster.block_rank();
  const int irow = blockIdx.x / kClusterX;
  const int idx = threadIdx.x;
  const int ilane = idx % 32;
  const int iwarp = idx / 32;
  const int icol = icta_in_cluster * kHiddenPerBlock + idx * kElementsPerThread;

  struct SharedStorage {
    float partial[kProjRows + 1][kWarpsPerBlock];
    float sums[kProjRows + 1];
    float pre_gates[kHCMult];
    float norm[kWarpsPerBlock];
    float norm_sum;
    float norm_scale;
  };
  __shared__ SharedStorage smem;

  if constexpr (kUsePDL) {
    cudaGridDependencySynchronize();
  }

  float acc_dot[kProjRows] = {};
  float acc_sqsum = 0.f;
  vec_t<__nv_bfloat16, kElementsPerThread> rPostCache[kHCMult];

  const auto rXa = to<float>(load<__nv_bfloat16, kElementsPerThread>(&gXa(irow, icol)));
  const auto gates = load<float, kHCMult>(post_in_ptr + irow * kHCMult);

#pragma unroll
  for (int ichannel = 0; ichannel < kHCMult; ++ichannel) {
    const auto rRes =
        to<float>(load<__nv_bfloat16, kElementsPerThread>(&gRes(irow, ichannel, icol)));
    const auto rPostBf16 = to<__nv_bfloat16>(ihc_scale_add(gates[ichannel], rXa, rRes));
    store(&gY(irow, ichannel, icol), rPostBf16);
    rPostCache[ichannel] = rPostBf16;
    const auto rPost = to<float>(rPostBf16);

    acc_sqsum = ihc_dot(acc_sqsum, rPost, rPost);
#pragma unroll
    for (int iproj = 0; iproj < kProjRows; ++iproj) {
      const auto rW = ihc_load_weight8(&gW(iproj, ichannel, icol));
      acc_dot[iproj] = ihc_dot(acc_dot[iproj], rPost, rW);
    }
  }

  ihc_store_warp_sums(acc_dot, acc_sqsum, smem.partial);
  __syncthreads();

  if (idx < kProjRows + 1) {
    float total = 0.f;
#pragma unroll
    for (int iw = 0; iw < kWarpsPerBlock; ++iw) {
      total += smem.partial[idx][iw];
    }
    smem.sums[idx] = total;
  }
  // Publish all projection and input-norm partials before any DSM reads.
  cluster.sync();

  if constexpr (HPC_TARGET_ARCH == 90 && kClusterX == 8) {
    // Read one projection per lane and broadcast the sum of squares within the warp.
    if (idx <= kProjRows) {
      constexpr unsigned kProjectionMask = (1u << (kProjRows + 1)) - 1;
      const int proj = idx == kProjRows ? 0 : idx;
      const float scale = hc_scale_ptr[proj / kHCMult];
      const float bias = hc_base_ptr[proj];
      float sum = 0.f;
#pragma unroll
      for (int ipeer = 0; ipeer < kClusterX; ++ipeer) {
        sum += cluster.map_shared_rank(&smem, ipeer)->sums[idx];
      }
      const float sqsum = __shfl_sync(kProjectionMask, sum, kProjRows);
      const float inv_rms = rsqrtf_ftz(sqsum * (1.f / (kHCMult * kHiddenDim)) + norm_eps);
      const float gate = sigmoid(scale * (sum * inv_rms) + bias);
      if (idx < kHCMult) smem.pre_gates[idx] = gate + hc_eps;
      if (idx >= kHCMult && idx < kProjRows && icta_in_cluster == 0) {
        post_out_ptr[irow * kHCMult + (idx - kHCMult)] = magnitude * gate + hc_eps;
      }
    }
  } else if (idx < kHCMult) {
    float pre = 0.f;
    float post = 0.f;
    float total = 0.f;
#pragma unroll
    for (int ipeer = 0; ipeer < kClusterX; ++ipeer) {
      const auto* peer = cluster.map_shared_rank(&smem, ipeer);
      pre += peer->sums[idx];
      post += peer->sums[idx + kHCMult];
      total += peer->sums[kProjRows];
    }
    const float inv_rms = rsqrtf_ftz(total * (1.f / (kHCMult * kHiddenDim)) + norm_eps);
    smem.pre_gates[idx] = sigmoid(hc_scale_ptr[0] * (pre * inv_rms) + hc_base_ptr[idx]) + hc_eps;
    if (icta_in_cluster == 0) {
      post_out_ptr[irow * kHCMult + idx] =
          magnitude * sigmoid(hc_scale_ptr[1] * (post * inv_rms) + hc_base_ptr[idx + kHCMult]) +
          hc_eps;
    }
  }
  __syncthreads();

  vec_t<float, kElementsPerThread> rOut{};
#pragma unroll
  for (int ichannel = 0; ichannel < kHCMult; ++ichannel) {
    const auto rIn = to<float>(rPostCache[ichannel]);
    rOut = ihc_scale_add(smem.pre_gates[ichannel], rIn, rOut);
  }

  if constexpr (kFuseRmsNorm) {
    if constexpr (kCastBfloatForNorm) {
      rOut = to<float>(to<__nv_bfloat16>(rOut));
    }
    const float output_sqsum = ihc_dot(0.f, rOut, rOut);
    const float norm_warp_sum = warp_reduce_sum_xor(output_sqsum);
    if (ilane == 0) {
      smem.norm[iwarp] = norm_warp_sum;
    }
    __syncthreads();

    if (idx == 0) {
      float total = 0.f;
#pragma unroll
      for (int iw = 0; iw < kWarpsPerBlock; ++iw) {
        total += smem.norm[iw];
      }
      smem.norm_sum = total;
    }
    // Publish output-norm partials before reading peer CTAs.
    cluster.sync();

    if (idx == 0) {
      float total = 0.f;
#pragma unroll
      for (int ipeer = 0; ipeer < kClusterX; ++ipeer) {
        total += cluster.map_shared_rank(&smem, ipeer)->norm_sum;
      }
      smem.norm_scale = rsqrtf_ftz(total * (1.f / kHiddenDim) + rms_eps);
    }
    __syncthreads();

    cluster.barrier_arrive();
    const auto rms_weights =
        to<float>(load<__nv_bfloat16, kElementsPerThread>(rms_weight_ptr + icol));
    rOut = ihc_apply_rms(rOut, smem.norm_scale, rms_weights);
  } else {
    cluster.barrier_arrive();
  }

  store(&gZ(irow, icol), to<__nv_bfloat16>(rOut));
  // Remote DSM readers must finish before any owning CTA exits.
  cluster.barrier_wait();

  if constexpr (kUsePDL) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
}

template <typename Config>
__global__ void __launch_bounds__(Config::kThreadsPerBlock, Config::kMinBlocksPerSm)
    fuse_ihc_post_pre_single_row_kernel(__nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr,
                                        float* post_out_ptr, const __nv_bfloat16* xa_ptr,
                                        const __nv_bfloat16* residual_ptr, const float* post_in_ptr,
                                        const float* w_ptr, const float* hc_scale_ptr,
                                        const float* hc_base_ptr, int num_batch, float norm_eps,
                                        float hc_eps, float magnitude,
                                        const __nv_bfloat16* rms_weight_ptr = nullptr,
                                        float rms_eps = 0.f) {
  constexpr int kHCMult = Config::kHCMult;
  constexpr int kProjRows = Config::kProjRows;
  constexpr int kHiddenDim = Config::kHiddenDim;
  constexpr int kThreadsPerBlock = Config::kThreadsPerBlock;
  constexpr int kElementsPerThread = Config::kElementsPerThread;
  constexpr int kChunksPerRow = Config::kChunksPerRow;
  constexpr int kWarpsPerBlock = Config::kWarpsPerBlock;
  constexpr bool kFuseRmsNorm = Config::kFuseRmsNorm;
  constexpr bool kCastBfloatForNorm = Config::kCastBfloatForNorm;
  constexpr bool kUsePDL = Config::kUsePDL;
  constexpr bool kWeightsAligned32 = Config::kWeightsAligned32;
  constexpr bool kUsePairFma = Config::kUsePairFma;
  constexpr bool kRetainPostOutput = Config::kRetainPostOutput;

  auto [gXa, gRes, gY, gZ, gW] =
      Config::make_gmem_tensors(xa_ptr, residual_ptr, y_ptr, z_ptr, w_ptr, num_batch);

  const int irow = blockIdx.x;
  const int idx = threadIdx.x;
  const int ilane = idx % 32;
  const int iwarp = idx / 32;

  if constexpr (kUsePDL) {
    cudaGridDependencySynchronize();
  }

  __shared__ float smem_partial[kProjRows + 1][kWarpsPerBlock];
  __shared__ float smem_pre_gates[kHCMult];
  __shared__ float smem_norm_partial[kWarpsPerBlock];
  [[maybe_unused]] __shared__ float smem_rms_scale;

  vec_t<__nv_bfloat16, kElementsPerThread> rPostCache[kChunksPerRow][kHCMult];
  float acc_dot[kProjRows] = {};
  float acc_sqsum = 0.f;
  const auto gates = load<float, kHCMult>(post_in_ptr + irow * kHCMult);

#pragma unroll
  for (int ichunk = 0; ichunk < kChunksPerRow; ++ichunk) {
    const int icol = (ichunk * kThreadsPerBlock + idx) * kElementsPerThread;
    const auto rXa = to<float>(load<__nv_bfloat16, kElementsPerThread>(&gXa(irow, icol)));
#pragma unroll
    for (int ichannel = 0; ichannel < kHCMult; ++ichannel) {
      const auto rRes =
          to<float>(load<__nv_bfloat16, kElementsPerThread>(&gRes(irow, ichannel, icol)));
      const auto rPostBf16 = to<__nv_bfloat16>(ihc_scale_add(gates[ichannel], rXa, rRes));
      if constexpr (kRetainPostOutput) {
        rPostCache[ichunk][ichannel] = rPostBf16;
      }
      store(&gY(irow, ichannel, icol), rPostBf16);
      const auto rPost = to<float>(rPostBf16);

      acc_sqsum = ihc_dot(acc_sqsum, rPost, rPost);
      if constexpr (kUsePairFma) {
#pragma unroll
        for (int iproj = 0; iproj < kProjRows; iproj += 2) {
          const auto w0 = ihc_load_weight8<kWeightsAligned32>(&gW(iproj, ichannel, icol));
          const auto w1 = ihc_load_weight8<kWeightsAligned32>(&gW(iproj + 1, ichannel, icol));
          ihc_dot_pair(acc_dot[iproj], acc_dot[iproj + 1], rPost, w0, w1);
        }
      } else {
#pragma unroll
        for (int iproj = 0; iproj < kProjRows; ++iproj) {
          const auto rW = ihc_load_weight8<kWeightsAligned32>(&gW(iproj, ichannel, icol));
          acc_dot[iproj] = ihc_dot(acc_dot[iproj], rPost, rW);
        }
      }
    }
  }

  ihc_store_warp_sums(acc_dot, acc_sqsum, smem_partial);
  __syncthreads();

  if (idx < kHCMult) {
    float pre = 0.f;
    float post = 0.f;
    float total = 0.f;
#pragma unroll
    for (int iw = 0; iw < kWarpsPerBlock; ++iw) {
      pre += smem_partial[idx][iw];
      post += smem_partial[idx + kHCMult][iw];
      total += smem_partial[kProjRows][iw];
    }
    const float inv_rms = rsqrtf_ftz(total * (1.f / (kHCMult * kHiddenDim)) + norm_eps);
    smem_pre_gates[idx] = sigmoid(hc_scale_ptr[0] * (pre * inv_rms) + hc_base_ptr[idx]) + hc_eps;
    post_out_ptr[irow * kHCMult + idx] =
        magnitude * sigmoid(hc_scale_ptr[1] * (post * inv_rms) + hc_base_ptr[idx + kHCMult]) +
        hc_eps;
  }
  __syncthreads();

  using SavedOutput = std::conditional_t<kFuseRmsNorm && kCastBfloatForNorm, __nv_bfloat16, float>;
  vec_t<SavedOutput, kElementsPerThread> saved[kChunksPerRow];
  float output_sqsum = 0.f;

#pragma unroll
  for (int ichunk = 0; ichunk < kChunksPerRow; ++ichunk) {
    const int icol = (ichunk * kThreadsPerBlock + idx) * kElementsPerThread;
    vec_t<float, kElementsPerThread> rOut{};
#pragma unroll
    for (int ichannel = 0; ichannel < kHCMult; ++ichannel) {
      vec_t<__nv_bfloat16, kElementsPerThread> values;
      if constexpr (kRetainPostOutput) {
        values = rPostCache[ichunk][ichannel];
      } else {
        values = load<__nv_bfloat16, kElementsPerThread>(&gY(irow, ichannel, icol));
      }
      const auto rIn = to<float>(values);
      rOut = ihc_scale_add(smem_pre_gates[ichannel], rIn, rOut);
    }
    if constexpr (kFuseRmsNorm) {
      if constexpr (kCastBfloatForNorm) {
        saved[ichunk] = to<__nv_bfloat16>(rOut);
        rOut = to<float>(saved[ichunk]);
      } else {
        saved[ichunk] = rOut;
      }
      output_sqsum = ihc_dot(output_sqsum, rOut, rOut);
    } else {
      store(&gZ(irow, icol), to<__nv_bfloat16>(rOut));
    }
  }

  if constexpr (kFuseRmsNorm) {
    const float norm_warp_sum = warp_reduce_sum_xor(output_sqsum);
    if (ilane == 0) {
      smem_norm_partial[iwarp] = norm_warp_sum;
    }
    __syncthreads();

    constexpr bool kComputeRmsPerThread = HPC_TARGET_ARCH == 90 && kChunksPerRow == 1;
    float rms_scale = 0.f;
    if (kComputeRmsPerThread || idx == 0) {
      float total = 0.f;
#pragma unroll
      for (int iw = 0; iw < kWarpsPerBlock; ++iw) {
        total += smem_norm_partial[iw];
      }
      rms_scale = rsqrtf_ftz(total * (1.f / kHiddenDim) + rms_eps);
      if constexpr (!kComputeRmsPerThread) smem_rms_scale = rms_scale;
    }
    if constexpr (!kComputeRmsPerThread) __syncthreads();

#pragma unroll
    for (int ichunk = 0; ichunk < kChunksPerRow; ++ichunk) {
      const int icol = (ichunk * kThreadsPerBlock + idx) * kElementsPerThread;
      const auto rms_weights =
          to<float>(load<__nv_bfloat16, kElementsPerThread>(rms_weight_ptr + icol));
      auto rOut = to<float>(saved[ichunk]);
      rOut = ihc_apply_rms(rOut, kComputeRmsPerThread ? rms_scale : smem_rms_scale, rms_weights);
      store(&gZ(irow, icol), to<__nv_bfloat16>(rOut));
    }
  }

  if constexpr (kUsePDL) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
}

template <typename Config>
__global__ void __launch_bounds__(Config::kThreadsPerBlock, Config::kMinBlocksPerSm)
    fuse_ihc_post_pre_rows_kernel(__nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr, float* post_out_ptr,
                                  const __nv_bfloat16* xa_ptr, const __nv_bfloat16* residual_ptr,
                                  const float* post_in_ptr, const float* w_ptr,
                                  const float* hc_scale_ptr, const float* hc_base_ptr,
                                  int num_batch, float norm_eps, float hc_eps, float magnitude,
                                  const __nv_bfloat16* rms_weight_ptr = nullptr,
                                  float rms_eps = 0.f) {
  constexpr int kHCMult = Config::kHCMult;
  constexpr int kProjRows = Config::kProjRows;
  constexpr int kHiddenDim = Config::kHiddenDim;
  constexpr int kRowsPerBlock = Config::kRowsPerBlock;
  constexpr int kThreadsPerBlock = Config::kThreadsPerBlock;
  constexpr int kElementsPerThread = Config::kElementsPerThread;
  constexpr int kWarpsPerBlock = Config::kWarpsPerBlock;
  constexpr int kChunksPerRow = Config::kChunksPerRow;
  constexpr bool kUsePDL = Config::kUsePDL;
  constexpr bool kWeightsAligned32 = Config::kWeightsAligned32;
  constexpr bool kSharedPost = Config::kSharedPost;
  constexpr bool kFuseGateReduction = Config::kFuseGateReduction;
  constexpr bool kUnrollChannels = Config::kUnrollChannels;
  constexpr bool kFullTiles = Config::kFullTiles;

  if constexpr (kUsePDL) {
    cudaGridDependencySynchronize();
  }

  auto [gXa, gRes, gY, gZ, gW] =
      Config::make_gmem_tensors(xa_ptr, residual_ptr, y_ptr, z_ptr, w_ptr, num_batch);

  const int row_base = blockIdx.x * kRowsPerBlock;
  const int valid_rows = kFullTiles ? kRowsPerBlock : min(kRowsPerBlock, num_batch - row_base);
  const auto idx = threadIdx.x;

  __shared__ float smem_partial[kRowsPerBlock][kProjRows + 1][kWarpsPerBlock];
  __shared__ __align__(16) float smem_pre_gates[kRowsPerBlock][kHCMult];
  __shared__ float smem_norm_partial[kRowsPerBlock * Config::kEpilogueWarpsPerRow];
  extern __shared__ __align__(16) __nv_bfloat16 shm_post[];
  auto sPost = cute::make_tensor(cute::make_smem_ptr(shm_post), typename Config::SLayoutPost{});

  float acc_dot[kRowsPerBlock][kProjRows] = {};
  float acc_sqsum[kRowsPerBlock] = {};

#pragma unroll 1
  for (int ichunk = 0; ichunk < kChunksPerRow; ++ichunk) {
    const int icol = (ichunk * kThreadsPerBlock + idx) * kElementsPerThread;
    vec_t<__nv_bfloat16, kElementsPerThread> rXa[kRowsPerBlock];
#pragma unroll
    for (int irow_local = 0; irow_local < kRowsPerBlock; ++irow_local) {
      if (irow_local < valid_rows) {
        rXa[irow_local] =
            load<__nv_bfloat16, kElementsPerThread>(&gXa(row_base + irow_local, icol));
      }
    }
#pragma unroll(kUnrollChannels ? kHCMult : 1)
    for (int ichannel = 0; ichannel < kHCMult; ++ichannel) {
      vec_t<float, kElementsPerThread> rY[kRowsPerBlock];
#pragma unroll
      for (int irow_local = 0; irow_local < kRowsPerBlock; ++irow_local) {
        if (irow_local < valid_rows) {
          const int64_t irow = row_base + irow_local;
          const auto xa = to<float>(rXa[irow_local]);
          const auto res =
              to<float>(load<__nv_bfloat16, kElementsPerThread>(&gRes(irow, ichannel, icol)));
          const float gate = post_in_ptr[irow * kHCMult + ichannel];
          const auto rPostBf16 = to<__nv_bfloat16>(ihc_scale_add(gate, xa, res));
          store(&gY(irow, ichannel, icol), rPostBf16);
          if constexpr (kSharedPost) {
            store(&sPost(irow_local, ichannel, icol), rPostBf16);
          }
          rY[irow_local] = to<float>(rPostBf16);
          acc_sqsum[irow_local] = ihc_dot(acc_sqsum[irow_local], rY[irow_local], rY[irow_local]);
        }
      }
#pragma unroll
      for (int iproj = 0; iproj < kProjRows; iproj += 2) {
        const auto w0 = ihc_load_weight8<kWeightsAligned32>(&gW(iproj, ichannel, icol));
        const auto w1 = ihc_load_weight8<kWeightsAligned32>(&gW(iproj + 1, ichannel, icol));
#pragma unroll
        for (int irow_local = 0; irow_local < kRowsPerBlock; ++irow_local) {
          // The first row of every launched tile is valid.
          if ((Config::kSkipFirstRowCheck && irow_local == 0) || irow_local < valid_rows) {
            ihc_dot_pair(acc_dot[irow_local][iproj], acc_dot[irow_local][iproj + 1], rY[irow_local],
                         w0, w1);
          }
        }
      }
    }
  }

#pragma unroll
  for (int irow_local = 0; irow_local < kRowsPerBlock; ++irow_local) {
    ihc_store_warp_sums(acc_dot[irow_local], acc_sqsum[irow_local], smem_partial[irow_local]);
  }
  __syncthreads();

  ihc_compute_gates<kHiddenDim, true, kFuseGateReduction>(
      smem_partial, smem_pre_gates, post_out_ptr, static_cast<int64_t>(row_base), valid_rows,
      hc_scale_ptr, hc_base_ptr, norm_eps, hc_eps, magnitude);
  __syncthreads();

  const auto post = cute::conditional_return<kSharedPost>(sPost, gY);
  ihc_mix_epilogue<Config>(gZ, post, &smem_pre_gates[0][0], row_base, valid_rows, rms_weight_ptr,
                           rms_eps, smem_norm_partial);

  if constexpr (kUsePDL) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
}

}  // namespace kernels

namespace detail {

struct PostPreParams {
  __nv_bfloat16* y;
  __nv_bfloat16* z;
  float* post_out;
  const __nv_bfloat16* xa;
  const __nv_bfloat16* residual;
  const float* post_in;
  const float* weight;
  const float* scale;
  const float* base;
  int num_batch;
  int hidden_dim;
  float norm_eps;
  float hc_eps;
  float magnitude;
  cudaStream_t stream;
  const __nv_bfloat16* rms_weight;
  float rms_eps;
  bool cast_bfloat_for_norm;
  bool use_pdl;
};

cudaError_t launch_post_pre(const PostPreParams& params);

template <typename Launch>
cudaError_t dispatch_post_pre(const PostPreParams& p, Launch launch) {
  return dispatch_hidden_and_norm(
      kChannelCount, p.hidden_dim, p.rms_weight, p.cast_bfloat_for_norm,
      [&]<int kHiddenDim, bool kFuseRmsNorm, bool kCastBF16>() {
        if (p.num_batch == 0) return cudaSuccess;
        return p.use_pdl ? launch.template operator()<kHiddenDim, kFuseRmsNorm, kCastBF16, true>()
                         : launch.template operator()<kHiddenDim, kFuseRmsNorm, kCastBF16, false>();
      });
}

inline bool post_gates_aligned(const PostPreParams& p) {
  return reinterpret_cast<uintptr_t>(p.post_in) % (kChannelCount * sizeof(float)) == 0;
}

template <typename Config, typename Kernel>
cudaError_t launch_post_pre_kernel(const PostPreParams& p, Kernel kernel, int blocks,
                                   int cluster_size = 1, size_t smem_bytes = 0) {
  return launch_ihc_kernel<Config::kUsePDL>(
      {dim3(blocks), dim3(Config::kThreadsPerBlock), p.stream, cluster_size, smem_bytes}, kernel,
      p.y, p.z, p.post_out, p.xa, p.residual, p.post_in, p.weight, p.scale, p.base, p.num_batch,
      p.norm_eps, p.hc_eps, p.magnitude, p.rms_weight, p.rms_eps);
}

template <typename Config>
cudaError_t launch_rows(const PostPreParams& p) {
  auto kernel = kernels::fuse_ihc_post_pre_rows_kernel<Config>;
  constexpr int kRows = Config::kRowsPerBlock;
  constexpr size_t kSharedBytes = Config::kShmSize;
  if constexpr (kSharedBytes > 0) {
    const cudaError_t status =
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes);
    if (status != cudaSuccess) return status;
  }
  return launch_post_pre_kernel<Config>(p, kernel, 1 + (p.num_batch - 1) / kRows, 1, kSharedBytes);
}

template <typename Config>
cudaError_t launch_cluster(const PostPreParams& p) {
  return launch_post_pre_kernel<Config>(p, kernels::fuse_ihc_post_pre_cluster_kernel<Config>,
                                        p.num_batch * Config::kClusterX, Config::kClusterX);
}

template <typename Config>
cudaError_t launch_single_row(const PostPreParams& p) {
  return launch_post_pre_kernel<Config>(p, kernels::fuse_ihc_post_pre_single_row_kernel<Config>,
                                        p.num_batch);
}

}  // namespace detail
}  // namespace iHC
}  // namespace hpc

#endif  // SRC_IHC_POST_PRE_CUH_
