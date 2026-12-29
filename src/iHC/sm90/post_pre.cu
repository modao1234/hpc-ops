// Copyright 2026 Tencent
// Copyright 2026, The FlagOS Contributors.

#include <limits>

#include "src/iHC/post_pre.cuh"

namespace hpc {
namespace iHC {
namespace detail {

template <int kHiddenDim, bool kFuseRmsNorm, bool kCastBF16>
struct Sm90PostPreTuning {
  static constexpr int kRowThreads = kHiddenDim == 3072 ? 192 : 256;
  static constexpr int kSingleRowThreads = kHiddenDim / kPostPreElementsPerThread;

  static constexpr bool kFirstWaveHalfWidth =
      kHiddenDim == 4096 || (kHiddenDim == 6144 && !kFuseRmsNorm);
  static constexpr int kFirstWaveThreads =
      kFirstWaveHalfWidth ? kSingleRowThreads / 2 : kSingleRowThreads;
  static constexpr int kFirstWaveMinBlocks =
      kFirstWaveHalfWidth ? (kHiddenDim == 4096 && !kFuseRmsNorm ? 2 : 1) : 0;

  static constexpr int kClusterX = kHiddenDim == 6144 ? 8 : 4;
  static constexpr int kTwoRowMinBlocks = kHiddenDim == 6144 ? 0 : 1;
  static constexpr int kHalfWidthReloadMinBlocks = kHiddenDim == 3072 ? 4 : 3;
  static constexpr int kReloadMinBlocks = kHiddenDim == 4096 ? 4 : 0;

  static constexpr int compact_shared_min_tokens(int sms) {
    return sm90_token_threshold(3072, sms);
  }

  static constexpr int cluster_max(int sms) { return kHiddenDim == 6144 ? 3 * sms / 5 : sms / 2; }

  static constexpr bool use_full_row_pairs(int waves) {
    if constexpr (kHiddenDim == 3072) return waves == 2;
    if (waves == 2) return kFuseRmsNorm;
    if (waves == 5) return !(kFuseRmsNorm && kCastBF16);
    return (waves >= 6 && waves <= 8) || waves == 10 || waves == 16;
  }
};

template <int kHiddenDim, bool kFuseRmsNorm, bool kCastBF16, bool kUsePDL>
static cudaError_t launch_sm90(const PostPreParams& p) {
  using Tuning = Sm90PostPreTuning<kHiddenDim, kFuseRmsNorm, kCastBF16>;
  constexpr int kThreads = Tuning::kRowThreads;
  constexpr int kSingleRowThreads = Tuning::kSingleRowThreads;
  constexpr bool kWeightsAligned32 = false;
  constexpr bool kSharedPost = true;

  using ProjectRow =
      PostPreRowsConfig<kHiddenDim, 1, kThreads, kThreads, kFuseRmsNorm, kCastBF16, kUsePDL>;
  using ProjectTwoRows =
      PostPreRowsConfig<kHiddenDim, 2, kThreads, kThreads, kFuseRmsNorm, kCastBF16, kUsePDL>;
  using WideRows =
      PostPreRowsConfig<kHiddenDim, 2, kSingleRowThreads, kSingleRowThreads, kFuseRmsNorm,
                        kCastBF16, kUsePDL, kWeightsAligned32, false, Tuning::kTwoRowMinBlocks>;
  using SharedRows = PostPreRowsConfig<kHiddenDim, 2, kThreads, kThreads / 2, kFuseRmsNorm,
                                       kCastBF16, kUsePDL, kWeightsAligned32, kSharedPost, 2>;

  constexpr bool kUsePairFma = false;
  constexpr bool kRetainPostOutput = true;
  using FirstWaveRow = PostPreSingleRowConfig<kHiddenDim, Tuning::kFirstWaveThreads, kFuseRmsNorm,
                                              kCastBF16, kUsePDL, kWeightsAligned32, kUsePairFma,
                                              kRetainPostOutput, Tuning::kFirstWaveMinBlocks>;
  using HalfWidthReloadRow =
      PostPreSingleRowConfig<kHiddenDim, kSingleRowThreads / 2, kFuseRmsNorm, kCastBF16, kUsePDL,
                             kWeightsAligned32, kUsePairFma, !kRetainPostOutput,
                             Tuning::kHalfWidthReloadMinBlocks>;
  using ReloadRow =
      PostPreSingleRowConfig<kHiddenDim, 128, kFuseRmsNorm, kCastBF16, kUsePDL, kWeightsAligned32,
                             kUsePairFma, !kRetainPostOutput, Tuning::kReloadMinBlocks>;

  // Only the rows kernel supports unaligned gates and offsets beyond 32 bits.
  constexpr int kMaxGateRows = std::numeric_limits<int>::max() / kChannelCount;
  const int tokens = p.num_batch;
  if (!post_gates_aligned(p) || tokens > kMaxGateRows) return launch_rows<ProjectRow>(p);
  const int sms = get_sm_count();
  if (sms <= 0) return cudaErrorInvalidDevice;
  const int waves = 1 + (tokens - 1) / sms;

  if constexpr (kHiddenDim != 3072) {
    if (tokens <= Tuning::cluster_max(sms)) {
      using Config =
          PostPreClusterConfig<kHiddenDim, Tuning::kClusterX, kFuseRmsNorm, kCastBF16, kUsePDL>;
      return launch_cluster<Config>(p);
    }
  }
  if (waves == 1) return launch_single_row<FirstWaveRow>(p);
  if constexpr (kHiddenDim != 6144) {
    if (tokens % 2 == 0 && Tuning::use_full_row_pairs(waves)) {
      constexpr bool kFullTiles = true;
      using FullRowPairs =
          PostPreRowsConfig<kHiddenDim, 2, kSingleRowThreads, kSingleRowThreads / 2, kFuseRmsNorm,
                            kCastBF16, kUsePDL, kWeightsAligned32, false, Tuning::kTwoRowMinBlocks,
                            kFullTiles>;
      return launch_rows<FullRowPairs>(p);
    }
  }
  if (waves == 2) return launch_rows<WideRows>(p);

  if constexpr (kHiddenDim == 6144) {
    constexpr bool kFp32Norm = kFuseRmsNorm && !kCastBF16;
    if (kFp32Norm && waves == 3 && tokens >= 2 * sms + sms / 2) {
      using Config = PostPreRowsConfig<kHiddenDim, 1, kThreads, kThreads, kFuseRmsNorm, kCastBF16,
                                       kUsePDL, kWeightsAligned32, false, 3>;
      return launch_rows<Config>(p);
    }
    if (waves == 4 && (kFp32Norm || tokens >= 4 * sms - sms / 8)) {
      return launch_rows<SharedRows>(p);
    }
    if (waves <= 4) return launch_rows<ProjectRow>(p);
    if (waves == 5) {
      if constexpr (kFuseRmsNorm) {
        using Config = PostPreRowsConfig<kHiddenDim, 1, 96, 96, kFuseRmsNorm, kCastBF16, kUsePDL,
                                         kWeightsAligned32, false, 5>;
        return launch_rows<Config>(p);
      } else {
        return launch_rows<ProjectTwoRows>(p);
      }
    }
    constexpr int kHalfThreads = kSingleRowThreads / 2;
    using Config = PostPreRowsConfig<kHiddenDim, 1, kHalfThreads, kHalfThreads, kFuseRmsNorm,
                                     kCastBF16, kUsePDL, kWeightsAligned32, false, 2>;
    return launch_rows<Config>(p);
  } else if constexpr (kHiddenDim == 4096) {
    if (kFuseRmsNorm && ((waves == 3 && kCastBF16) || waves == 7 || waves == 8)) {
      return launch_single_row<ReloadRow>(p);
    }
    if (tokens >= 3 * sms && tokens <= 4 * sms) return launch_rows<SharedRows>(p);
    if (waves <= 3) return launch_rows<ProjectRow>(p);
    if (!kFuseRmsNorm && waves <= 8) return launch_rows<WideRows>(p);
    if (waves == 5 && kFuseRmsNorm && kCastBF16) return launch_rows<ProjectTwoRows>(p);
    if (waves == 5 || waves == 10 || waves == 16) {
      using HalfWidthRow = PostPreSingleRowConfig<kHiddenDim, kSingleRowThreads / 2, kFuseRmsNorm,
                                                  kCastBF16, kUsePDL>;
      return launch_single_row<HalfWidthRow>(p);
    }
    return launch_single_row<HalfWidthReloadRow>(p);
  } else {
    static_assert(kHiddenDim == 3072);
    using CompactSharedRows = PostPreRowsConfig<kHiddenDim, 2, 128, 64, kFuseRmsNorm, kCastBF16,
                                                kUsePDL, kWeightsAligned32, kSharedPost, 3>;
    if (waves == 4 || (waves == 5 && tokens <= 4 * sms + sms / 16)) {
      using Config =
          PostPreRowsConfig<kHiddenDim, 2, kSingleRowThreads, kSingleRowThreads / 2, kFuseRmsNorm,
                            kCastBF16, kUsePDL, kWeightsAligned32, kSharedPost, 2>;
      return launch_rows<Config>(p);
    }
    if (tokens >= Tuning::compact_shared_min_tokens(sms) || waves == 8 || waves == 16 ||
        (waves == 6 && tokens <= 5 * sms + sms / 2)) {
      return launch_rows<CompactSharedRows>(p);
    }
    if (waves == 3 || (kFuseRmsNorm && waves >= 11 && waves <= 13)) {
      using Config =
          PostPreRowsConfig<kHiddenDim, 2, kSingleRowThreads, kSingleRowThreads, kFuseRmsNorm,
                            kCastBF16, kUsePDL, kWeightsAligned32, false, 2>;
      return launch_rows<Config>(p);
    }
    if (waves == 5) {
      if (tokens <= 4 * sms + sms / 2) return launch_single_row<ReloadRow>(p);
      return launch_rows<ProjectRow>(p);
    }
    if (waves == 7) return launch_single_row<ReloadRow>(p);
    if (waves == 9) {
      using Config = PostPreRowsConfig<kHiddenDim, 1, kSingleRowThreads, kSingleRowThreads,
                                       kFuseRmsNorm, kCastBF16, kUsePDL>;
      return launch_rows<Config>(p);
    }
    return launch_single_row<HalfWidthReloadRow>(p);
  }
}

cudaError_t launch_post_pre(const PostPreParams& p) {
  return dispatch_post_pre(p,
                           [&]<int kHiddenDim, bool kFuseRmsNorm, bool kCastBF16, bool kUsePDL>() {
                             return launch_sm90<kHiddenDim, kFuseRmsNorm, kCastBF16, kUsePDL>(p);
                           });
}

}  // namespace detail
}  // namespace iHC
}  // namespace hpc
