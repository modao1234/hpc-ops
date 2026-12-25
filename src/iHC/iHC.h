// Copyright 2026 Tencent
// Copyright 2026, The FlagOS Contributors.

#ifndef SRC_IHC_IHC_H_
#define SRC_IHC_IHC_H_

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

namespace hpc {
namespace iHC {

inline constexpr int kChannelCount = 4;

// Vectorized inputs (BF16 data, projection weights and standalone Post gates)
// require 16-byte alignment. The PyTorch entry points handle offset views.
// Unsupported shapes launch nothing.
[[nodiscard]] cudaError_t fuse_ihc_pre_async(
    __nv_bfloat16* output_y_ptr, float* output_H_post_ptr, const __nv_bfloat16* x_ptr,
    const float* w_ptr, const float* hc_scale_ptr, const float* hc_base_ptr, int num_batch,
    int hc_mult, int hidden_dim, float norm_eps, float hc_eps, float magnitude, cudaStream_t stream,
    const __nv_bfloat16* rms_weight_ptr = nullptr, float rms_eps = 0.f,
    bool cast_bfloat_for_norm = false, bool use_pdl = true);

[[nodiscard]] cudaError_t fuse_ihc_post_pre_async(
    __nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr, float* H_post_out_ptr, const __nv_bfloat16* xa_ptr,
    const __nv_bfloat16* residual_ptr, const float* H_post_in_ptr, const float* w_ptr,
    const float* hc_scale_ptr, const float* hc_base_ptr, int num_batch, int hc_mult, int hidden_dim,
    float norm_eps, float hc_eps, float magnitude, cudaStream_t stream,
    const __nv_bfloat16* rms_weight_ptr = nullptr, float rms_eps = 0.f,
    bool cast_bfloat_for_norm = false, bool use_pdl = true);

[[nodiscard]] cudaError_t fuse_ihc_post_async(__nv_bfloat16* output_ptr, const __nv_bfloat16* x_ptr,
                                              const __nv_bfloat16* residual_ptr,
                                              const float* H_post_ptr, int num_batch, int hc_mult,
                                              int hidden_dim, cudaStream_t stream,
                                              bool use_pdl = true);

[[nodiscard]] cudaError_t fuse_ihc_head_async(
    __nv_bfloat16* output_ptr, const __nv_bfloat16* x_ptr, const float* w_ptr,
    const float* hc_scale_ptr, const float* hc_base_ptr, int num_batch, int hc_mult, int hidden_dim,
    float norm_eps, float hc_eps, cudaStream_t stream,
    const __nv_bfloat16* rms_weight_ptr = nullptr, float rms_eps = 0.f,
    bool cast_bfloat_for_norm = false, bool use_pdl = true);

namespace splitk {

enum class DispatchMode { kAuto = 0, kSplitK = 1, kRow = 2 };

size_t ihc_pre_splitk_scratch_floats(int num_batch, int hc_mult, int hidden_dim, bool fuse_rms_norm,
                                     DispatchMode mode);

[[nodiscard]] cudaError_t fuse_ihc_pre_splitk_async(
    __nv_bfloat16* output_y_ptr, float* output_H_post_ptr, const __nv_bfloat16* x_ptr,
    const float* w_ptr, const float* hc_scale_ptr, const float* hc_base_ptr, int num_batch,
    int hc_mult, int hidden_dim, float norm_eps, float hc_eps, float magnitude, float* scratch_ptr,
    cudaStream_t stream, bool use_pdl = true, const __nv_bfloat16* rms_weight_ptr = nullptr,
    float rms_eps = 0.f, bool cast_bfloat_for_norm = false);

size_t ihc_head_splitk_scratch_floats(int num_batch, int hc_mult, int hidden_dim,
                                      bool fuse_rms_norm, DispatchMode mode);

[[nodiscard]] cudaError_t fuse_ihc_head_splitk_async(
    __nv_bfloat16* output_ptr, const __nv_bfloat16* x_ptr, const float* w_ptr,
    const float* hc_scale_ptr, const float* hc_base_ptr, int num_batch, int hc_mult, int hidden_dim,
    float norm_eps, float hc_eps, float* scratch_ptr, cudaStream_t stream, bool use_pdl = true,
    const __nv_bfloat16* rms_weight_ptr = nullptr, float rms_eps = 0.f,
    bool cast_bfloat_for_norm = false);

}  // namespace splitk

namespace detail {

// Convert runtime dimensions and the three supported normalization modes once.
template <typename Launch>
cudaError_t dispatch_hidden(int hc_mult, int hidden_dim, Launch launch) {
  if (hc_mult != kChannelCount) return cudaErrorInvalidValue;
  // Keep this instantiation order stable for the SM100 UMMA instruction schedule.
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
                                     bool cast_bfloat, Launch launch) {
  return dispatch_hidden(hc_mult, hidden_dim, [&]<int kHidden>() {
    if (!rms_weight) return launch.template operator()<kHidden, false, false>();
    if (cast_bfloat) return launch.template operator()<kHidden, true, true>();
    return launch.template operator()<kHidden, true, false>();
  });
}

}  // namespace detail

}  // namespace iHC
}  // namespace hpc

#endif  // SRC_IHC_IHC_H_
