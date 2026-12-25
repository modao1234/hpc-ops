// Copyright 2026 Tencent
// Copyright 2026, The FlagOS Contributors.

#include <cooperative_groups.h>
#include <cuda.h>

#include <algorithm>
#include <cstdint>

#include "cute/arch/copy_sm100.hpp"
#include "cute/arch/tmem_allocator_sm100.hpp"
#include "cute/atom/mma_traits_sm100.hpp"
#include "cute/tensor.hpp"
#include "cutlass/arch/barrier.h"
#include "cutlass/arch/reg_reconfig.h"
#include "src/iHC/iHC.h"
#include "src/iHC/post_pre.cuh"

namespace hpc {
namespace iHC {

// ============================================================================
// SM100 / SM103 Kernel Configs
// ============================================================================

template <int kHiddenDim_, bool kFuseRmsNorm_>
struct PostPreUmmaConfig : PostPreLayouts<kHiddenDim_> {
  using TA = cute::bfloat16_t;
  using TB = cute::bfloat16_t;
  using TAcc = float;

  using PostPreLayouts<kHiddenDim_>::kHCMult;
  using PostPreLayouts<kHiddenDim_>::kProjRows;
  using PostPreLayouts<kHiddenDim_>::kHiddenDim;
  static constexpr int kElementsPerThread = kPostPreElementsPerThread;
  static constexpr int kThreadsPerBlock = 256;
  static constexpr int kMinBlocksPerSm = 2;
  static constexpr int kClusterX = ihc_post_pre_cluster_size(kHiddenDim);
  static constexpr int kTileM = 64;
  static constexpr int kTileK = 128;
  static constexpr int kParts = 3;
  static constexpr int kStageAB = 2;
  static constexpr int kAccumulatorGroups = 8;
  static constexpr int kTmemColumns = 128;
  static constexpr uint32_t kTmemAccWidth = kProjRows * kParts;
  static constexpr int kTmemHalfSubpartition = 16;
  // Select the lower or upper 16 datapaths within each 32-datapath subpartition.
  static constexpr uint32_t kTmemPartitionStride =
      kTmemHalfSubpartition * cute::TMEM::DP<TAcc>::value;
  static constexpr int kSliceK = kHiddenDim / kClusterX;
  static constexpr int kTilesPerChannel = kSliceK / kTileK;
  static constexpr int kVecsPerTile = kTileK / kElementsPerThread;
  static constexpr int kRowsPerThread = kTileM * kVecsPerTile / kThreadsPerBlock;
  static constexpr bool kUsePDL = true;
  static constexpr bool kFuseRmsNorm = kFuseRmsNorm_;

  static_assert(kHiddenDim == 3072 || kHiddenDim == 4096 || kHiddenDim == 6144,
                "supported UMMA layout");
  static_assert(kSliceK % kTileK == 0 && kSliceK % (32 * kElementsPerThread) == 0,
                "slice must hold whole K tiles");

  using SLayoutA = decltype(cute::tile_to_shape(
      cute::UMMA::Layout_K_SW128_Atom<TA>{},
      cute::make_shape(cute::Int<kTileM>{}, cute::Int<kTileK>{}, cute::Int<kStageAB>{})));
  using SLayoutB =
      decltype(cute::tile_to_shape(cute::UMMA::Layout_K_SW128_Atom<TB>{},
                                   cute::make_shape(cute::Int<kProjRows * kParts>{},
                                                    cute::Int<kTileK>{}, cute::Int<kStageAB>{})));

  static_assert((cute::cosize_v<SLayoutA> * sizeof(TA)) % 1024 == 0,
                "sA stages must stay 1024B aligned");
  static_assert((cute::cosize_v<SLayoutB> * sizeof(TB)) % 1024 == 0,
                "sB stages must stay 1024B aligned");

  using MmaAtom = cute::SM100_MMA_F16BF16_SS<TA, TB, TAcc, kTileM, kProjRows * kParts,
                                             cute::UMMA::Major::K, cute::UMMA::Major::K>;
  using TiledMma = decltype(cute::make_tiled_mma(MmaAtom{}));
  using TmemLayoutAll = decltype(cute::make_layout(
      cute::make_shape(cute::Int<128>{}, cute::Int<kAccumulatorGroups / 2 * kProjRows * kParts>{}),
      cute::make_stride(cute::TMEM::DP<TAcc>{}, cute::_1{})));
  using TmemCopyAtom = cute::SM100_TMEM_LOAD_32dp32b8x;

  struct SharedStorage {
    __align__(1024) TA shm_a[cute::cosize_v<SLayoutA>];
    __align__(1024) TB shm_b[cute::cosize_v<SLayoutB>];
    __align__(8) uint64_t ab_writable[kStageAB];
    uint32_t shm_tmem_addr;
    float sq[kTileM];
    float projection[kTileM][kProjRows];
    float normsum[kTileM];
    __align__(16) float gate[kTileM][kHCMult];
  };

  static constexpr size_t kShmSize = sizeof(SharedStorage);
  static_assert(kShmSize <= 48 * 1024, "larger dynamic shared memory requires explicit opt-in");
};

struct PostPreWarpgroupPipelineConfig : PostPreLayouts<4096> {
  static constexpr int kElementsPerThread = kPostPreElementsPerThread;
  static constexpr int kThreadsPerWarpgroup = 128;
  static constexpr int kWarpsPerWarpgroup = kThreadsPerWarpgroup / 32;
  static constexpr int kNumWarpgroups = 3;
  static constexpr int kThreadsPerBlock = kNumWarpgroups * kThreadsPerWarpgroup;
  static constexpr int kMinBlocksPerSm = 2;
  static constexpr int kChunkSize = kThreadsPerWarpgroup * kElementsPerThread;
  static constexpr int kPostRegisters = 32;
  static constexpr int kProjRegisters = 64;
  static constexpr int kPostReadyBarrier = 1;
  static constexpr bool kUsePDL = true;

  // One warpgroup computes Post. The others compute the projections.
  static_assert(kMinBlocksPerSm * (kThreadsPerWarpgroup * kPostRegisters +
                                   (kNumWarpgroups - 1) * kThreadsPerWarpgroup * kProjRegisters) <=
                    65536,
                "warpgroup pipeline exceeds the SM register budget");

  using SLayoutPost = LayoutChannelRow;

  struct SharedStorage {
    __align__(16) __nv_bfloat16 shm_post[cute::cosize_v<SLayoutPost>];
    float partial[kProjRows + 1][kWarpsPerWarpgroup];
    __align__(16) float pre_gates[kHCMult];
  };

  static constexpr size_t kShmSize = sizeof(SharedStorage);
  static_assert(kShmSize <= 48 * 1024, "larger dynamic shared memory requires explicit opt-in");
};

namespace kernels {

__device__ __forceinline__ void ihc_tmem_fence_before_sync() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void ihc_tmem_fence_after_sync() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

// M64 accumulators use half the TMEM datapaths. Interleave independent
// accumulators across both halves to shorten the FP32 summation chains.
template <typename Config>
__global__ void __launch_bounds__(Config::kThreadsPerBlock, Config::kMinBlocksPerSm)
    fuse_ihc_post_pre_umma_kernel(__nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr, float* H_post_out_ptr,
                                  const __nv_bfloat16* xa_ptr, const __nv_bfloat16* residual_ptr,
                                  const float* H_post_in_ptr, const float* w_ptr,
                                  const float* hc_scale_ptr, const float* hc_base_ptr,
                                  int num_batch, float norm_eps, float hc_eps, float magnitude,
                                  const __nv_bfloat16* rms_weight_ptr, float rms_eps) {
  using namespace cute;  // NOLINT

  using TAcc = typename Config::TAcc;
  constexpr typename Config::LayoutRow layout_row{};
  constexpr typename Config::LayoutChannels layout_channels{};
  constexpr typename Config::LayoutWeight layout_weight{};
  using SLayoutA = typename Config::SLayoutA;
  using SLayoutB = typename Config::SLayoutB;
  using TiledMma = typename Config::TiledMma;
  using TmemLayoutAll = typename Config::TmemLayoutAll;
  using TmemCopyAtom = typename Config::TmemCopyAtom;
  using SharedStorage = typename Config::SharedStorage;

  constexpr int kHCMult = Config::kHCMult;
  constexpr int kProjRows = Config::kProjRows;
  constexpr int kHiddenDim = Config::kHiddenDim;
  constexpr int kElementsPerThread = Config::kElementsPerThread;
  constexpr int kThreadsPerBlock = Config::kThreadsPerBlock;
  constexpr int kClusterX = Config::kClusterX;
  constexpr int kTileM = Config::kTileM;
  constexpr int kTileK = Config::kTileK;
  constexpr int kParts = Config::kParts;
  constexpr int kStageAB = Config::kStageAB;
  constexpr int kAccumulatorGroups = Config::kAccumulatorGroups;
  constexpr int kTmemColumns = Config::kTmemColumns;
  constexpr uint32_t kTmemAccWidth = Config::kTmemAccWidth;
  constexpr int kTmemHalfSubpartition = Config::kTmemHalfSubpartition;
  constexpr uint32_t kTmemPartitionStride = Config::kTmemPartitionStride;
  constexpr int kSliceK = Config::kSliceK;
  constexpr int kTilesPerChannel = Config::kTilesPerChannel;
  constexpr int kVecsPerTile = Config::kVecsPerTile;
  constexpr int kRowsPerThread = Config::kRowsPerThread;
  constexpr bool kUsePDL = Config::kUsePDL;
  constexpr bool kFuseRmsNorm = Config::kFuseRmsNorm;

  // Coordinates & storage
  const auto cluster = cooperative_groups::this_cluster();
  const int icta_in_cluster = cluster.block_rank();
  const int idx = threadIdx.x;
  const int iwarp = idx / 32;
  const int ilane = idx % 32;
  const int row_base = (blockIdx.x / kClusterX) * kTileM;
  const int num_valid_rows = min(kTileM, num_batch - row_base);

  extern __shared__ __align__(1024) unsigned char shm_data[];
  auto& smem = *reinterpret_cast<SharedStorage*>(shm_data);

  // GMEM & SMEM tensors
  auto sA = make_tensor(make_smem_ptr(smem.shm_a), SLayoutA{});
  auto sB = make_tensor(make_smem_ptr(smem.shm_b), SLayoutB{});

  // TMEM allocation & barrier initialization
  if constexpr (kUsePDL) {
    cudaGridDependencySynchronize();
  }
  if (iwarp == 0) {
    cute::TMEM::Allocator1Sm alloc;
    alloc.allocate(kTmemColumns, &smem.shm_tmem_addr);
    alloc.release_allocation_lock();
    ihc_tmem_fence_before_sync();
  }
  // Only the UMMA warp signals each stage's ab_writable barrier on completion.
  if (idx == 0) {
#pragma unroll
    for (int istage = 0; istage < kStageAB; ++istage) {
      cutlass::arch::ClusterBarrier::init(&smem.ab_writable[istage], 1);
    }
  }
  float sq[kRowsPerThread] = {};
  __syncthreads();
  ihc_tmem_fence_after_sync();

  // UMMA partition
  TiledMma tiled_mma;
  auto thr_mma = tiled_mma.get_slice(0);
  const auto tAccTmemLayout =
      thr_mma
          .partition_fragment_C(make_tensor(make_gmem_ptr(static_cast<TAcc*>(nullptr)),
                                            make_shape(Int<kTileM>{}, Int<kProjRows * kParts>{}),
                                            make_stride(Int<kProjRows * kParts>{}, Int<1>{})))
          .layout();

  // Mainloop: stage post output & 3-part BF16 weights, then issue UMMA.
  // Each stage alternates barrier parity on every reuse. Derive it from the
  // tile index to avoid a dynamically indexed array in thread-local memory.
  constexpr int kTiles = kTilesPerChannel * kHCMult;
  static_assert(kStageAB == 2 && kTiles % kStageAB == 0);
  constexpr int kLastPhase = (kTiles / kStageAB - 1) & 1;
  // Reuse each XA tile across channels for hidden size 6144.
  constexpr bool kTileFirst = kHiddenDim == 6144;
  constexpr int kOuter = kTileFirst ? kTilesPerChannel : kHCMult;
  constexpr int kInner = kTileFirst ? kHCMult : kTilesPerChannel;
#pragma unroll 1
  for (int iouter = 0; iouter < kOuter; ++iouter) {
#pragma unroll 1
    for (int iinner = 0; iinner < kInner; ++iinner) {
      const int ichannel = kTileFirst ? iinner : iouter;
      const int k_offset = (kTileFirst ? iouter : iinner) * kTileK;
      const int itile = iouter * kInner + iinner;
      const int istage = itile & 1;

      if (itile >= kStageAB) {
        // Wait for the previous UMMA to finish reading this stage before refilling it.
        if (iwarp == 0) {
          const int previous_phase = (itile / kStageAB - 1) & 1;
          cutlass::arch::ClusterBarrier::wait(&smem.ab_writable[istage], previous_phase);
        }
        __syncthreads();
      }

      // Bind a compile-time stage slice outside the element loops so swizzle offsets stay static.
      auto fill_stage = [&](auto sA_stage, auto sB_stage) {
#pragma unroll
        for (int irow_iter = 0; irow_iter < kRowsPerThread; ++irow_iter) {
          const int linear_idx = irow_iter * kThreadsPerBlock + idx;
          const int irow_local = linear_idx / kVecsPerTile;
          const int tile_col = (linear_idx % kVecsPerTile) * kElementsPerThread;
          const int icol = icta_in_cluster * kSliceK + k_offset + tile_col;
          vec_t<__nv_bfloat16, kElementsPerThread> rPostBf16{};
          if (irow_local < num_valid_rows) {
            const int64_t irow = row_base + irow_local;
            const auto rXa = to<float>(load<__nv_bfloat16, kElementsPerThread>(
                xa_ptr + layout_row(static_cast<int64_t>(irow), icol)));
            const auto rRes = to<float>(load<__nv_bfloat16, kElementsPerThread>(
                residual_ptr + layout_channels(static_cast<int64_t>(irow), ichannel, icol)));
            const float gate = H_post_in_ptr[irow * kHCMult + ichannel];
            vec_t<float, kElementsPerThread> rPost;
            auto* post_pairs = reinterpret_cast<float2*>(&rPost[0]);
            const auto* xa_pairs = reinterpret_cast<const float2*>(&rXa[0]);
            const auto* res_pairs = reinterpret_cast<const float2*>(&rRes[0]);
#pragma unroll
            for (int elem = 0; elem < kElementsPerThread / 2; ++elem) {
              post_pairs[elem] = ihc_fma2(make_float2(gate, gate), xa_pairs[elem], res_pairs[elem]);
            }
            rPostBf16 = to<__nv_bfloat16>(rPost);
            store(y_ptr + layout_channels(static_cast<int64_t>(irow), ichannel, icol), rPostBf16);
            rPost = to<float>(rPostBf16);
#pragma unroll
            for (int elem = 0; elem < kElementsPerThread; ++elem) {
              sq[irow_iter] += rPost[elem] * rPost[elem];
            }
          }
          store(reinterpret_cast<__nv_bfloat16*>(&sA_stage(irow_local, tile_col)), rPostBf16);
        }
        // Split FP32 weights into BF16 residual terms for UMMA.
        for (int linear_idx = idx; linear_idx < kProjRows * kVecsPerTile;
             linear_idx += kThreadsPerBlock) {
          const int iproj = linear_idx / kVecsPerTile;
          const int tile_col = (linear_idx % kVecsPerTile) * kElementsPerThread;
          const int icol = icta_in_cluster * kSliceK + k_offset + tile_col;
          auto rW = ihc_load_weight8<true>(w_ptr + layout_weight(iproj, ichannel, icol));
#pragma unroll
          for (int ipart = 0; ipart < kParts; ++ipart) {
            const auto rWBf16 = to<__nv_bfloat16>(rW);
            store(reinterpret_cast<__nv_bfloat16*>(&sB_stage(ipart * kProjRows + iproj, tile_col)),
                  rWBf16);
            const auto rounded = to<float>(rWBf16);
#pragma unroll
            for (int elem = 0; elem < kElementsPerThread; ++elem) {
              rW[elem] -= rounded[elem];
            }
          }
        }
      };

      if (istage == 0) {
        fill_stage(sA(_, _, _0{}), sB(_, _, _0{}));
      } else {
        fill_stage(sA(_, _, _1{}), sB(_, _, _1{}));
      }
      cutlass::arch::fence_view_async_shared();
      __syncthreads();

      // UMMA warp
      if (iwarp == 0) {
        auto sA_stage = sA(_, _, istage);
        auto sB_stage = sB(_, _, istage);
        auto tAs = thr_mma.make_fragment_A(thr_mma.partition_A(sA_stage));
        auto tBs = thr_mma.make_fragment_B(thr_mma.partition_B(sB_stage));
        const int igroup = itile % kAccumulatorGroups;
        const uint32_t tmem_offset =
            (igroup / 2) * kTmemAccWidth + (igroup & 1) * kTmemPartitionStride;
        auto tAccTmem =
            make_tensor(make_tmem_ptr<TAcc>(smem.shm_tmem_addr + tmem_offset), tAccTmemLayout);
        // The first tile in each group initializes its TMEM accumulator.
        tiled_mma.accumulate_ =
            itile < kAccumulatorGroups ? cute::UMMA::ScaleOut::Zero : cute::UMMA::ScaleOut::One;
#pragma unroll
        for (int ik = 0; ik < size<2>(tAs); ++ik) {
          cute::gemm(tiled_mma, tAs(_, _, ik), tBs(_, _, ik), tAccTmem);
          tiled_mma.accumulate_ = cute::UMMA::ScaleOut::One;
        }
        cutlass::arch::umma_arrive(&smem.ab_writable[istage]);
      }
      __syncthreads();
    }
  }

  // Drain UMMA & reduce sqsum / TMEM projections
  if (iwarp == 0) {
#pragma unroll
    for (int istage = 0; istage < kStageAB; ++istage) {
      cutlass::arch::ClusterBarrier::wait(&smem.ab_writable[istage], kLastPhase);
    }
    ihc_tmem_fence_before_sync();
  }
  __syncthreads();
  ihc_tmem_fence_after_sync();

#pragma unroll
  for (int irow_iter = 0; irow_iter < kRowsPerThread; ++irow_iter) {
    constexpr int kWidth = kVecsPerTile < 32 ? kVecsPerTile : 32;
    float total = sq[irow_iter];
#pragma unroll
    for (int mask = kWidth / 2; mask > 0; mask /= 2) {
      total += __shfl_xor_sync(0xffffffff, total, mask);
    }
    if (idx % kVecsPerTile == 0) {
      smem.sq[(irow_iter * kThreadsPerBlock + idx) / kVecsPerTile] = total;
    }
  }
  __syncthreads();

  if (idx < 128) {
    // Each warp loads one 32-datapath TMEM subpartition.
    auto tAccAll = make_tensor(make_tmem_ptr<TAcc>(smem.shm_tmem_addr), TmemLayoutAll{});
    auto tiled_t2r = make_tmem_copy(TmemCopyAtom{}, tAccAll);
    auto thr_t2r = tiled_t2r.get_slice(idx);
    auto tCt4r = thr_t2r.partition_S(tAccAll);
    auto tCr4t = make_fragment_like<TAcc>(thr_t2r.partition_D(tAccAll));
    cute::copy(tiled_t2r, tCt4r, tCr4t);
    cutlass::arch::fence_view_async_tmem_load();

    // TMEM columns repeat the eight projection channels for each part and group.
    float projection[kProjRows] = {};
#pragma unroll
    for (int igroup_part = 0; igroup_part < size<2>(tCr4t); ++igroup_part) {
#pragma unroll
      for (int iproj = 0; iproj < kProjRows; ++iproj) {
        projection[iproj] += tCr4t(iproj, 0, igroup_part);
      }
    }
#pragma unroll
    for (int iproj = 0; iproj < kProjRows; ++iproj) {
      projection[iproj] += __shfl_xor_sync(0xffffffff, projection[iproj], kTmemHalfSubpartition);
    }
    const int irow_local = iwarp * kTmemHalfSubpartition + ilane;
    if (ilane < kTmemHalfSubpartition) {
#pragma unroll
      for (int iproj = 0; iproj < kProjRows; ++iproj) {
        smem.projection[irow_local][iproj] = projection[iproj];
      }
    }
    ihc_tmem_fence_before_sync();
  }
  __syncthreads();

  if (iwarp == 0) {
    ihc_tmem_fence_after_sync();
    cute::TMEM::Allocator1Sm alloc;
    alloc.free(smem.shm_tmem_addr, kTmemColumns);
  }
  cluster.sync();

  // Cluster gate reduction
  if (icta_in_cluster == 0 && idx < num_valid_rows) {
    float projection[kProjRows] = {};
    float total = 0.f;
#pragma unroll
    for (int ipeer = 0; ipeer < kClusterX; ++ipeer) {
      const auto* peer = cluster.map_shared_rank(&smem, ipeer);
      total += peer->sq[idx];
#pragma unroll
      for (int iproj = 0; iproj < kProjRows; ++iproj) {
        projection[iproj] += peer->projection[idx][iproj];
      }
    }
    const float inv_rms = rsqrtf_ftz(total * (1.f / (kHCMult * kHiddenDim)) + norm_eps);
#pragma unroll
    for (int ichannel = 0; ichannel < kHCMult; ++ichannel) {
      smem.gate[idx][ichannel] =
          sigmoid(hc_scale_ptr[0] * (projection[ichannel] * inv_rms) + hc_base_ptr[ichannel]) +
          hc_eps;
      H_post_out_ptr[(row_base + idx) * kHCMult + ichannel] =
          magnitude * sigmoid(hc_scale_ptr[1] * (projection[ichannel + kHCMult] * inv_rms) +
                              hc_base_ptr[ichannel + kHCMult]) +
          hc_eps;
    }
  }
  cluster.sync();

  // Epilogue: mix & optional cluster RMSNorm
  const auto* root = cluster.map_shared_rank(&smem, 0);
  constexpr int kChunksPerSlice = kSliceK / (32 * kElementsPerThread);
#pragma unroll 1
  for (int irow_local = iwarp; irow_local < num_valid_rows; irow_local += 8) {
    const int64_t irow = row_base + irow_local;
    const auto gates = load<float, kHCMult>(&root->gate[irow_local][0]);
    float total = 0.f;
#pragma unroll
    for (int ichunk = 0; ichunk < kChunksPerSlice; ++ichunk) {
      const int icol = icta_in_cluster * kSliceK + (ichunk * 32 + ilane) * kElementsPerThread;
      vec_t<float, kElementsPerThread> rOut{};
      auto* out_pairs = reinterpret_cast<float2*>(&rOut[0]);
#pragma unroll
      for (int ichannel = 0; ichannel < kHCMult; ++ichannel) {
        const auto rIn = to<float>(load<__nv_bfloat16, kElementsPerThread>(
            y_ptr + layout_channels(static_cast<int64_t>(irow), ichannel, icol)));
        const auto* in_pairs = reinterpret_cast<const float2*>(&rIn[0]);
#pragma unroll
        for (int elem = 0; elem < kElementsPerThread / 2; ++elem) {
          out_pairs[elem] = ihc_fma2(make_float2(gates[ichannel], gates[ichannel]), in_pairs[elem],
                                     out_pairs[elem]);
        }
      }
      const auto rOutBf16 = to<__nv_bfloat162>(rOut);
      store(z_ptr + layout_row(static_cast<int64_t>(irow), icol), rOutBf16);
      if constexpr (kFuseRmsNorm) {
        rOut = to<float>(rOutBf16);
#pragma unroll
        for (int elem = 0; elem < kElementsPerThread; ++elem) {
          total += rOut[elem] * rOut[elem];
        }
      }
    }
    if constexpr (kFuseRmsNorm) {
      total = warp_reduce_sum_xor(total);
      if (ilane == 0) {
        smem.normsum[irow_local] = total;
      }
    }
  }

  if constexpr (kFuseRmsNorm) {
    cluster.sync();
    if (icta_in_cluster == 0 && idx < num_valid_rows) {
      float total = 0.f;
#pragma unroll
      for (int ipeer = 0; ipeer < kClusterX; ++ipeer) {
        total += cluster.map_shared_rank(&smem, ipeer)->normsum[idx];
      }
      smem.normsum[idx] = rsqrtf_ftz(total * (1.f / kHiddenDim) + rms_eps);
    }
    cluster.sync();

#pragma unroll 1
    for (int irow_local = iwarp; irow_local < num_valid_rows; irow_local += 8) {
      const int64_t irow = row_base + irow_local;
      const float inv_rms = root->normsum[irow_local];
#pragma unroll
      for (int ichunk = 0; ichunk < kChunksPerSlice; ++ichunk) {
        const int icol = icta_in_cluster * kSliceK + (ichunk * 32 + ilane) * kElementsPerThread;
        auto rOut = to<float>(load<__nv_bfloat16, kElementsPerThread>(
            z_ptr + layout_row(static_cast<int64_t>(irow), icol)));
        const auto rms_weights =
            to<float>(load<__nv_bfloat16, kElementsPerThread>(rms_weight_ptr + icol));
        auto* out_pairs = reinterpret_cast<float2*>(&rOut[0]);
        const auto* weight_pairs = reinterpret_cast<const float2*>(&rms_weights[0]);
#pragma unroll
        for (int elem = 0; elem < kElementsPerThread / 2; ++elem) {
          out_pairs[elem] = ihc_mul2(ihc_mul2(out_pairs[elem], make_float2(inv_rms, inv_rms)),
                                     weight_pairs[elem]);
        }
        store(z_ptr + layout_row(static_cast<int64_t>(irow), icol), to<__nv_bfloat16>(rOut));
      }
    }
  }

  // Finalize cluster & PDL
  cluster.sync();
  if constexpr (kUsePDL) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
}

template <typename Config>
__global__ void __launch_bounds__(Config::kThreadsPerBlock, Config::kMinBlocksPerSm)
    fuse_ihc_post_pre_warpgroup_pipeline_kernel(__nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr,
                                                float* H_post_out_ptr, const __nv_bfloat16* xa_ptr,
                                                const __nv_bfloat16* residual_ptr,
                                                const float* H_post_in_ptr, const float* w_ptr,
                                                const float* hc_scale_ptr, const float* hc_base_ptr,
                                                float norm_eps, float hc_eps, float magnitude) {
  using namespace cute;  // NOLINT

  constexpr typename Config::LayoutRow layout_row{};
  constexpr typename Config::LayoutChannels layout_channels{};
  constexpr typename Config::LayoutWeight layout_weight{};
  using SLayoutPost = typename Config::SLayoutPost;
  using SharedStorage = typename Config::SharedStorage;

  constexpr int kHCMult = Config::kHCMult;
  constexpr int kProjRows = Config::kProjRows;
  constexpr int kHiddenDim = Config::kHiddenDim;
  constexpr int kElementsPerThread = Config::kElementsPerThread;
  constexpr int kThreadsPerWarpgroup = Config::kThreadsPerWarpgroup;
  constexpr int kWarpsPerWarpgroup = Config::kWarpsPerWarpgroup;
  constexpr int kThreadsPerBlock = Config::kThreadsPerBlock;
  constexpr int kChunkSize = Config::kChunkSize;
  constexpr int kPostRegisters = Config::kPostRegisters;
  constexpr int kProjRegisters = Config::kProjRegisters;
  constexpr int kPostReadyBarrier = Config::kPostReadyBarrier;
  constexpr bool kUsePDL = Config::kUsePDL;

  // Coordinates & storage
  extern __shared__ __align__(16) unsigned char shm_pipeline[];
  auto& smem = *reinterpret_cast<SharedStorage*>(shm_pipeline);

  const int idx = threadIdx.x;
  const int iwarpgroup = idx / kThreadsPerWarpgroup;
  const int idx_in_warpgroup = idx % kThreadsPerWarpgroup;
  const int ilane = idx_in_warpgroup % 32;
  const int iwarp = idx_in_warpgroup / 32;
  const int irow = blockIdx.x;

  auto sPost = make_tensor(make_smem_ptr(smem.shm_post), SLayoutPost{});

  if constexpr (kUsePDL) {
    cudaGridDependencySynchronize();
  }

  // Warpgroup roles: WG0 produces post output & sqsum; WG1/WG2 compute projections.
  // WG0 publishes each chunk before WG1/WG2 read it. Chunks stay live for the final mix.
  if (iwarpgroup == 0) {
    cutlass::arch::warpgroup_reg_dealloc<kPostRegisters>();
    float sq = 0.f;
#pragma unroll 1
    for (int chunk = 0; chunk < kHiddenDim; chunk += kChunkSize) {
      const int icol = chunk + idx_in_warpgroup * kElementsPerThread;
      const auto rXa = to<float>(load<__nv_bfloat16, kElementsPerThread>(
          xa_ptr + layout_row(static_cast<int64_t>(irow), icol)));
#pragma unroll
      for (int ichannel = 0; ichannel < kHCMult; ++ichannel) {
        const auto rRes = to<float>(load<__nv_bfloat16, kElementsPerThread>(
            residual_ptr + layout_channels(static_cast<int64_t>(irow), ichannel, icol)));
        const float gate = H_post_in_ptr[irow * kHCMult + ichannel];
        vec_t<float, kElementsPerThread> rPost;
        auto* post_pairs = reinterpret_cast<float2*>(&rPost[0]);
        const auto* xa_pairs = reinterpret_cast<const float2*>(&rXa[0]);
        const auto* res_pairs = reinterpret_cast<const float2*>(&rRes[0]);
#pragma unroll
        for (int ipair = 0; ipair < kElementsPerThread / 2; ++ipair) {
          post_pairs[ipair] = ihc_fma2(make_float2(gate, gate), xa_pairs[ipair], res_pairs[ipair]);
        }
        const auto rPostBf16 = to<__nv_bfloat16>(rPost);
        store(y_ptr + layout_channels(static_cast<int64_t>(irow), ichannel, icol), rPostBf16);
        store(&sPost(ichannel, icol), rPostBf16);
        const auto values = to<float>(rPostBf16);
#pragma unroll
        for (int elem = 0; elem < kElementsPerThread; ++elem) {
          sq += values[elem] * values[elem];
        }
      }
      bar_sync<kThreadsPerBlock>(kPostReadyBarrier);
    }
    const float warp_sum = warp_reduce_sum_xor(sq);
    if (ilane == 0) {
      smem.partial[kProjRows][iwarp] = warp_sum;
    }
  } else {
    cutlass::arch::warpgroup_reg_alloc<kProjRegisters>();
    float acc_dot[kHCMult] = {};
#pragma unroll 1
    for (int chunk = 0; chunk < kHiddenDim; chunk += kChunkSize) {
      const int icol = chunk + idx_in_warpgroup * kElementsPerThread;
      bar_sync<kThreadsPerBlock>(kPostReadyBarrier);
#pragma unroll 1
      for (int ichannel = 0; ichannel < kHCMult; ++ichannel) {
        const auto values =
            to<float>(load<__nv_bfloat16, kElementsPerThread>(&sPost(ichannel, icol)));
#pragma unroll
        for (int iproj_local = 0; iproj_local < kHCMult; ++iproj_local) {
          const int iproj = (iwarpgroup - 1) * kHCMult + iproj_local;
          const auto weights = ihc_load_weight8<true>(w_ptr + layout_weight(iproj, ichannel, icol));
#pragma unroll
          for (int elem = 0; elem < kElementsPerThread; ++elem) {
            acc_dot[iproj_local] += values[elem] * weights[elem];
          }
        }
      }
    }
#pragma unroll
    for (int iproj_local = 0; iproj_local < kHCMult; ++iproj_local) {
      const float warp_sum = warp_reduce_sum_xor(acc_dot[iproj_local]);
      if (ilane == 0) {
        smem.partial[(iwarpgroup - 1) * kHCMult + iproj_local][iwarp] = warp_sum;
      }
    }
    cutlass::arch::warpgroup_reg_dealloc<kPostRegisters>();
  }
  __syncthreads();

  // Gate reduction
  if (idx < kHCMult) {
    float pre = 0.f;
    float post = 0.f;
    float sq = 0.f;
#pragma unroll
    for (int iw = 0; iw < kWarpsPerWarpgroup; ++iw) {
      pre += smem.partial[idx][iw];
      post += smem.partial[idx + kHCMult][iw];
      sq += smem.partial[kProjRows][iw];
    }
    const float inv_rms = rsqrtf_ftz(sq * (1.f / (kHCMult * kHiddenDim)) + norm_eps);
    smem.pre_gates[idx] = sigmoid(hc_scale_ptr[0] * (pre * inv_rms) + hc_base_ptr[idx]) + hc_eps;
    H_post_out_ptr[irow * kHCMult + idx] =
        magnitude * sigmoid(hc_scale_ptr[1] * (post * inv_rms) + hc_base_ptr[idx + kHCMult]) +
        hc_eps;
  }
  __syncthreads();

  // Epilogue: mix from shared post output
  const auto gates = load<float, kHCMult>(smem.pre_gates);
#pragma unroll
  for (int chunk = 0; chunk < kHiddenDim; chunk += kThreadsPerBlock * kElementsPerThread) {
    const int icol = chunk + idx * kElementsPerThread;
    if (icol < kHiddenDim) {
      vec_t<float, kElementsPerThread> rOut = {};
      auto* out_pairs = reinterpret_cast<float2*>(&rOut[0]);
#pragma unroll
      for (int ichannel = 0; ichannel < kHCMult; ++ichannel) {
        const auto values =
            to<float>(load<__nv_bfloat16, kElementsPerThread>(&sPost(ichannel, icol)));
        const auto* in_pairs = reinterpret_cast<const float2*>(&values[0]);
        const float2 gate = make_float2(gates[ichannel], gates[ichannel]);
#pragma unroll
        for (int ipair = 0; ipair < kElementsPerThread / 2; ++ipair) {
          out_pairs[ipair] = ihc_fma2(gate, in_pairs[ipair], out_pairs[ipair]);
        }
      }
      store(z_ptr + layout_row(static_cast<int64_t>(irow), icol), to<__nv_bfloat16>(rOut));
    }
  }

  if constexpr (kUsePDL) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
}

}  // namespace kernels

// ============================================================================
// Host Launchers
// ============================================================================

namespace detail {

// Keep the tuned token cutoffs fixed. Only the wave limits scale with SM count.
template <int kHiddenDim, bool kFuseRmsNorm>
struct Sm100PostPreTuning {
  static constexpr int kUmmaMin = kHiddenDim == 3072 ? 8960 : 8192;
  static constexpr int kClusterMax = kHiddenDim == 6144 ? 79 : 128;
  static constexpr int kPairFmaMin =
      kHiddenDim == 6144 ? kClusterMax + 1 : (kFuseRmsNorm ? 48 : 72);
  static constexpr int kPairFmaWaves = kHiddenDim == 3072 ? 4 : (kHiddenDim == 6144 ? 2 : 0);
  static constexpr int kSingleRowWaves = 2;
  static constexpr int kChunksPerRow = 2;
  static constexpr int kRowThreads = kHiddenDim / (kChunksPerRow * kPostPreElementsPerThread);
};

template <typename Config>
static cudaError_t launch_umma(const PostPreParams& p) {
  auto kernel = kernels::fuse_ihc_post_pre_umma_kernel<Config>;
  const int tiles = 1 + (p.num_batch - 1) / Config::kTileM;
  return launch_post_pre_kernel<Config>(p, kernel, tiles * Config::kClusterX, Config::kClusterX,
                                        Config::kShmSize);
}

static cudaError_t launch_warpgroup_pipeline(const PostPreParams& p) {
  using Config = PostPreWarpgroupPipelineConfig;
  auto kernel = kernels::fuse_ihc_post_pre_warpgroup_pipeline_kernel<Config>;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(p.num_batch);
  cfg.blockDim = dim3(Config::kThreadsPerBlock);
  cfg.dynamicSmemBytes = Config::kShmSize;
  cfg.stream = p.stream;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = Config::kUsePDL;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, kernel, p.y, p.z, p.post_out, p.xa, p.residual, p.post_in,
                            p.weight, p.scale, p.base, p.norm_eps, p.hc_eps, p.magnitude);
}

template <int kHiddenDim, bool kFuseRmsNorm, bool kCastBF16, bool kUsePDL>
static cudaError_t launch_sm100(const PostPreParams& p) {
  using Tuning = Sm100PostPreTuning<kHiddenDim, kFuseRmsNorm>;
  const int tokens = p.num_batch;
  const bool weights_aligned32 = reinterpret_cast<uintptr_t>(p.weight) % 32 == 0;
  const bool gates_aligned = post_gates_aligned(p);
  const int sms = get_sm_count();
  const int single_row_max = Tuning::kSingleRowWaves * sms;

  // These paths require PDL and, for fused RMSNorm, a BF16 intermediate.
  // Only pair FMA needs aligned gates. It precedes the cluster path for 3072.
  if constexpr (kUsePDL && (!kFuseRmsNorm || kCastBF16)) {
    if (weights_aligned32 && tokens >= Tuning::kUmmaMin) {
      using Config = PostPreUmmaConfig<kHiddenDim, kFuseRmsNorm>;
      return launch_umma<Config>(p);
    }
    if constexpr (kHiddenDim == PostPreWarpgroupPipelineConfig::kHiddenDim && !kFuseRmsNorm) {
      // Use the 4096 pipeline directly after the cluster range, through two CTA waves.
      if (weights_aligned32 && tokens > Tuning::kClusterMax && tokens <= single_row_max) {
        return launch_warpgroup_pipeline(p);
      }
    }
    if constexpr (Tuning::kPairFmaWaves > 0) {
      if (weights_aligned32 && gates_aligned && tokens >= Tuning::kPairFmaMin &&
          tokens <= Tuning::kPairFmaWaves * sms) {
        constexpr int kThreads = 384;
        constexpr int kMinBlocks = kHiddenDim == 6144 ? 1 : 2;
        constexpr bool kWeightsAligned32 = true;
        constexpr bool kUsePairFma = true;
        constexpr bool kRetainPostOutput = true;
        using Config =
            PostPreSingleRowConfig<kHiddenDim, kThreads, kFuseRmsNorm, kCastBF16, kUsePDL,
                                   kWeightsAligned32, kUsePairFma, kRetainPostOutput, kMinBlocks>;
        return launch_single_row<Config>(p);
      }
    }
  }

  if (gates_aligned && tokens <= Tuning::kClusterMax) {
    using Config = PostPreClusterConfig<kHiddenDim, ihc_post_pre_cluster_size(kHiddenDim),
                                        kFuseRmsNorm, kCastBF16, kUsePDL>;
    return launch_cluster<Config>(p);
  }

  auto launch_by_alignment = [&]<bool kWeightsAligned32>() -> cudaError_t {
    constexpr int kThreads = Tuning::kRowThreads;
    if constexpr (kHiddenDim == 6144) {
      if (gates_aligned && tokens <= single_row_max) {
        constexpr int kSingleRowThreads = kHiddenDim / kPostPreElementsPerThread;
        using Config = PostPreSingleRowConfig<kHiddenDim, kSingleRowThreads, kFuseRmsNorm,
                                              kCastBF16, kUsePDL, kWeightsAligned32>;
        return launch_single_row<Config>(p);
      }
    } else if (tokens <= single_row_max) {
      using Config = PostPreRowsConfig<kHiddenDim, 1, kThreads, kThreads, kFuseRmsNorm, kCastBF16,
                                       kUsePDL, kWeightsAligned32>;
      return launch_rows<Config>(p);
    }
    using Config = PostPreRowsConfig<kHiddenDim, 2, kThreads, kThreads, kFuseRmsNorm, kCastBF16,
                                     kUsePDL, kWeightsAligned32>;
    return launch_rows<Config>(p);
  };
  // The 4096 row kernels use two 128-bit loads even for 32-byte aligned weights.
  if constexpr (kHiddenDim != 4096) {
    if (weights_aligned32) return launch_by_alignment.template operator()<true>();
  }
  return launch_by_alignment.template operator()<false>();
}

cudaError_t launch_post_pre(const PostPreParams& p) {
  return dispatch_post_pre(p,
                           [&]<int kHiddenDim, bool kFuseRmsNorm, bool kCastBF16, bool kUsePDL>() {
                             return launch_sm100<kHiddenDim, kFuseRmsNorm, kCastBF16, kUsePDL>(p);
                           });
}

}  // namespace detail
}  // namespace iHC
}  // namespace hpc
