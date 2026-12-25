// Copyright 2026 Tencent
// Copyright 2026, The FlagOS Contributors.

#include "src/iHC/post_pre.cuh"

namespace hpc {
namespace iHC {
namespace detail {

// Waves below count tokens per SM before tiling. Preserve fractional wave
// boundaries exactly so that a different SM count does not round them up.
template <int kHidden, bool kFuse, bool kCast, bool kUsePDL>
struct Sm90PostPreLauncher {
  const PostPreParams& p;
  static constexpr int kThreads = kHidden == 3072 ? 192 : 256;
  static constexpr int kHiddenThreads = kHidden / kPostPreElementsPerThread;
  static constexpr bool kSm90Rows = true;
  static constexpr bool kWideLoads = false;

  template <int kBlockThreads, int kRows = 1, int kMinBlocks = 0>
  cudaError_t rows() const {
    using Config = PostPreRowsConfig<kHidden, kRows, kBlockThreads, kBlockThreads, kFuse, kCast,
                                     kUsePDL, kWideLoads, false, kSm90Rows, kMinBlocks>;
    return launch_rows<Config>(p);
  }

  template <int kBlockThreads, int kMinBlocks, int kEpilogueThreads>
  cudaError_t shared() const {
    using Config = PostPreRowsConfig<kHidden, 2, kBlockThreads, kEpilogueThreads, kFuse, kCast,
                                     kUsePDL, kWideLoads, true, kSm90Rows, kMinBlocks>;
    return launch_rows<Config>(p);
  }

  // Leave the minimum CTA count unspecified. Forcing two causes ptxas to spill.
  template <int kBlockThreads, bool kRetain = true>
  cudaError_t single() const {
    using Config = PostPreSingleRowConfig<kHidden, kBlockThreads, kFuse, kCast, kUsePDL, kWideLoads,
                                          false, kRetain>;
    return launch_single_row<Config>(p);
  }

  cudaError_t run() const {
    if (!post_gates_aligned(p)) return rows<kThreads>();
    const int sms = get_sm_count();
    if (sms <= 0) return cudaErrorInvalidDevice;
    const int64_t tokens = p.num_batch;
    const int waves = 1 + (p.num_batch - 1) / sms;

    // Cluster and single-row paths expose parallelism for short sequences.
    if constexpr (kHidden != 3072) {
      const int cluster_limit = kHidden == 6144 ? 3 * sms / 5 : sms / 2;
      if (tokens <= cluster_limit) {
        constexpr int kClusterX = kHidden == 6144 ? 8 : 4;
        using Config = PostPreClusterConfig<kHidden, kClusterX, kFuse, kCast, kUsePDL>;
        return launch_cluster<Config>(p);
      }
    }
    if (tokens <= sms) return single<kHiddenThreads>();
    if (waves == 2) {
      constexpr int kMinBlocks = kHidden == 6144 ? 0 : 1;
      return rows<kHiddenThreads, 2, kMinBlocks>();
    }

    if constexpr (kHidden == 6144) {
      if (waves == 4 && ((kFuse && !kCast) || 8 * tokens >= 31 * sms)) {
        return shared<kThreads, 2, 128>();
      }
      if (waves <= 4) return rows<kThreads>();
      if (waves == 5) {
        if constexpr (kFuse) {
          return rows<96>();
        } else {
          return rows<kThreads, 2>();
        }
      }
      return rows<kHiddenThreads / 2, 1, 2>();
    } else if constexpr (kHidden == 4096) {
      if (tokens >= 3 * sms && waves <= 4) {
        return shared<kThreads, 2, 128>();
      }
      if (waves <= 3) return rows<kThreads>();
      if (waves == 5 && kFuse && kCast) return rows<kThreads, 2>();
      return single<kHiddenThreads / 2>();
    } else {
      static_assert(kHidden == 3072);
      // Tuned shared-output windows extend through 4 1/16 and 5 1/2 waves.
      if (waves == 4 || (waves == 5 && 16 * tokens <= 65 * sms)) {
        return shared<kHiddenThreads, 2, kHiddenThreads / 2>();
      }
      if ((waves == 6 && 2 * tokens <= 11 * sms) || waves == 8 || waves == 16 || tokens >= 3072) {
        return shared<128, 3, 64>();
      }
      if (waves == 3 || (kFuse && waves >= 11 && waves <= 13)) {
        return rows<kHiddenThreads, 2, 2>();
      }
      if ((waves == 5 && 2 * tokens <= 9 * sms) || waves == 7) {
        // Reload y to reduce register pressure and increase CTA residency.
        return single<128, false>();
      }
      if (waves == 5) return rows<kThreads>();
      if (waves == 9) return rows<kHiddenThreads>();
      return single<kHiddenThreads / 2>();
    }
  }
};

cudaError_t launch_post_pre(const PostPreParams& p) {
  return dispatch_post_pre(p, [&]<int kHidden, bool kFuse, bool kCast, bool kUsePDL>() {
    return Sm90PostPreLauncher<kHidden, kFuse, kCast, kUsePDL>{p}.run();
  });
}

}  // namespace detail
}  // namespace iHC
}  // namespace hpc
