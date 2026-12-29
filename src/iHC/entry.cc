// Copyright 2026 Tencent
// Copyright 2026, The FlagOS Contributors.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>
#include <torch/all.h>
#include <torch/library.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>

#include "src/iHC/iHC.h"
#include "src/utils/utils.h"

#define HPC_IHC_ARCHS (90, 100, 103, 120)

namespace hpc {
namespace iHC {

static splitk::DispatchMode parse_splitk_mode(int64_t mode) {
  TORCH_CHECK(mode >= 0 && mode <= 2, "splitk_mode must be 0 (auto), 1 (split-K), or 2 (row), got ",
              mode);
  return static_cast<splitk::DispatchMode>(mode);
}

static void check_input(const torch::Tensor &t, const char *name, torch::Device device,
                        torch::ScalarType dtype, int rank) {
  TORCH_CHECK(t.device() == device, "all inputs must be on the same CUDA device");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.scalar_type() == dtype, name, " must have dtype ", dtype);
  TORCH_CHECK(t.dim() == rank, name, " must have ", rank, " dimensions");
}

// A contiguous view can start at an unaligned address.
static torch::Tensor ensure_aligned_input(const torch::Tensor &t) {
  if (reinterpret_cast<uintptr_t>(t.const_data_ptr()) % kInputAlignment == 0) return t;
  return t.clone();
}

static void check_channels(const torch::Tensor &channels, const char *name) {
  TORCH_CHECK(channels.is_cuda(), name, " must be on CUDA");
  check_input(channels, name, channels.device(), torch::kBFloat16, 3);
  TORCH_CHECK(channels.size(0) <= std::numeric_limits<int>::max(), "too many input rows");
  TORCH_CHECK(channels.size(1) == kChannelCount, "hc_mult must be ", kChannelCount);
  const auto hidden_dim = channels.size(2);
  TORCH_CHECK(is_supported_hidden_dim(hidden_dim), "hidden dim must be 3072, 4096 or 6144, got ",
              hidden_dim);
}

static void check_projection(const torch::Tensor &channels, const torch::Tensor &w,
                             const torch::Tensor &scale, const torch::Tensor &base,
                             int num_scales) {
  const auto device = channels.device();
  check_input(w, "w", device, torch::kFloat32, 2);
  check_input(scale, "hc_scale", device, torch::kFloat32, 1);
  check_input(base, "hc_base", device, torch::kFloat32, 1);
  const int rows = num_scales * channels.size(1);
  TORCH_CHECK(w.size(0) == rows && w.size(1) == channels.size(1) * channels.size(2),
              "w must have shape (", rows, ", ", channels.size(1) * channels.size(2), ")");
  TORCH_CHECK(scale.size(0) == num_scales, "hc_scale must have ", num_scales, " elements");
  TORCH_CHECK(base.size(0) == rows, "hc_base must have ", rows, " elements");
}

static void check_post(const torch::Tensor &x, const torch::Tensor &residual,
                       const torch::Tensor &gates, const char *x_name, const char *gates_name) {
  check_channels(residual, "residual");
  check_input(x, x_name, residual.device(), torch::kBFloat16, 2);
  check_input(gates, gates_name, residual.device(), torch::kFloat32, 2);
  TORCH_CHECK(x.size(0) == residual.size(0) && x.size(1) == residual.size(2), x_name,
              " must have shape (num_batch, hidden_dim)");
  TORCH_CHECK(gates.size(0) == residual.size(0) && gates.size(1) == residual.size(1), gates_name,
              " must have shape (num_batch, hc_mult)");
}

static const __nv_bfloat16 *bf16_data(const torch::Tensor &t) {
  return reinterpret_cast<const __nv_bfloat16 *>(t.const_data_ptr());
}

static __nv_bfloat16 *mutable_bf16_data(torch::Tensor &t) {
  return reinterpret_cast<__nv_bfloat16 *>(t.mutable_data_ptr());
}

static const __nv_bfloat16 *prepare_rms_weight(std::optional<torch::Tensor> &weight,
                                               const torch::Tensor &channels) {
  if (!weight) return nullptr;
  check_input(*weight, "rms_weight", channels.device(), torch::kBFloat16, 1);
  TORCH_CHECK(weight->size(0) == channels.size(2), "rms_weight must have hidden_dim elements");
  *weight = ensure_aligned_input(*weight);
  return bf16_data(*weight);
}

template <bool kHasPost>
static std::tuple<torch::Tensor, torch::Tensor> pre_or_head(
    const torch::Tensor &x, const torch::Tensor &w, const torch::Tensor &hc_scale,
    const torch::Tensor &hc_base, double norm_eps, double hc_eps, double magnitude,
    std::optional<torch::Tensor> &rms_weight, double rms_eps, bool cast_bfloat_for_norm,
    int64_t splitk_mode) {
  constexpr bool kUsePDL = true;
  constexpr const char *kOp = kHasPost ? "fuse_ihc_pre" : "fuse_ihc_head";
  const auto mode = parse_splitk_mode(splitk_mode);
  check_channels(x, "x");
  check_projection(x, w, hc_scale, hc_base, kHasPost ? 2 : 1);
  const c10::cuda::CUDAGuard device_guard(x.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto *rms_weight_ptr = prepare_rms_weight(rms_weight, x);
  const auto channels = ensure_aligned_input(x);
  const auto weight = ensure_aligned_input(w);
  const int num_batch = x.size(0);
  const int hc_mult = x.size(1);
  const int hidden_dim = x.size(2);
  const auto scratch_size_fn =
      kHasPost ? splitk::ihc_pre_splitk_scratch_floats : splitk::ihc_head_splitk_scratch_floats;
  const size_t scratch_floats =
      scratch_size_fn(num_batch, hc_mult, hidden_dim, rms_weight_ptr != nullptr, mode);
  TORCH_CHECK(mode != splitk::DispatchMode::kSplitK || scratch_floats != 0, kOp,
              " splitk_mode=1 is not supported for num_batch=", num_batch,
              ", hidden_dim=", hidden_dim);

  auto y = torch::empty({num_batch, hidden_dim}, x.options());
  torch::Tensor post_out;
  if constexpr (kHasPost) {
    post_out = torch::empty({num_batch, hc_mult}, x.options().dtype(torch::kFloat32));
  }
  torch::Tensor scratch;
  float *scratch_ptr = nullptr;
  if (scratch_floats) {
    scratch =
        torch::empty({static_cast<int64_t>(scratch_floats)}, x.options().dtype(torch::kFloat32));
    scratch_ptr = scratch.mutable_data_ptr<float>();
  }
  auto *y_ptr = mutable_bf16_data(y);
  const auto *x_ptr = bf16_data(channels);
  const auto *w_ptr = weight.const_data_ptr<float>();
  const auto *hc_scale_ptr = hc_scale.const_data_ptr<float>();
  const auto *hc_base_ptr = hc_base.const_data_ptr<float>();
  cudaError_t status = cudaSuccess;
  HPC_ARCH_DISPATCH_ANY(kOp, HPC_IHC_ARCHS, {
    if constexpr (kHasPost) {
      auto *post_out_ptr = post_out.mutable_data_ptr<float>();
      if (scratch_ptr) {
        status = splitk::fuse_ihc_pre_splitk_async(
            y_ptr, post_out_ptr, x_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch, hc_mult,
            hidden_dim, norm_eps, hc_eps, magnitude, scratch_ptr, stream, kUsePDL, rms_weight_ptr,
            rms_eps, cast_bfloat_for_norm);
      } else {
        status = fuse_ihc_pre_async(y_ptr, post_out_ptr, x_ptr, w_ptr, hc_scale_ptr, hc_base_ptr,
                                    num_batch, hc_mult, hidden_dim, norm_eps, hc_eps, magnitude,
                                    stream, rms_weight_ptr, rms_eps, cast_bfloat_for_norm, kUsePDL);
      }
    } else {
      if (scratch_ptr) {
        status = splitk::fuse_ihc_head_splitk_async(y_ptr, x_ptr, w_ptr, hc_scale_ptr, hc_base_ptr,
                                                    num_batch, hc_mult, hidden_dim, norm_eps,
                                                    hc_eps, scratch_ptr, stream, kUsePDL,
                                                    rms_weight_ptr, rms_eps, cast_bfloat_for_norm);
      } else {
        status = fuse_ihc_head_async(y_ptr, x_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch,
                                     hc_mult, hidden_dim, norm_eps, hc_eps, stream, rms_weight_ptr,
                                     rms_eps, cast_bfloat_for_norm, kUsePDL);
      }
    }
  });
  TORCH_CHECK(status == cudaSuccess, kOp, " CUDA launch failed: ", cudaGetErrorString(status));
  return std::make_tuple(y, post_out);
}

std::tuple<torch::Tensor, torch::Tensor> fuse_ihc_pre_entry(
    const torch::Tensor &x, const torch::Tensor &w, const torch::Tensor &hc_scale,
    const torch::Tensor &hc_base, double norm_eps, double hc_eps, double magnitude,
    std::optional<torch::Tensor> rms_weight, double rms_eps, bool cast_bfloat_for_norm,
    int64_t splitk_mode) {
  return pre_or_head<true>(x, w, hc_scale, hc_base, norm_eps, hc_eps, magnitude, rms_weight,
                           rms_eps, cast_bfloat_for_norm, splitk_mode);
}

torch::Tensor fuse_ihc_head_entry(const torch::Tensor &x, const torch::Tensor &w,
                                  const torch::Tensor &hc_scale, const torch::Tensor &hc_base,
                                  double norm_eps, double hc_eps,
                                  std::optional<torch::Tensor> rms_weight, double rms_eps,
                                  bool cast_bfloat_for_norm, int64_t splitk_mode) {
  return std::get<0>(pre_or_head<false>(x, w, hc_scale, hc_base, norm_eps, hc_eps, 0., rms_weight,
                                        rms_eps, cast_bfloat_for_norm, splitk_mode));
}

torch::Tensor fuse_ihc_post_entry(const torch::Tensor &x, const torch::Tensor &residual,
                                  const torch::Tensor &post_gates) {
  check_post(x, residual, post_gates, "x", "H_post");
  const c10::cuda::CUDAGuard device_guard(x.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto input = ensure_aligned_input(x);
  const auto channels = ensure_aligned_input(residual);
  const auto gates = ensure_aligned_input(post_gates);
  auto output = torch::empty(residual.sizes(), x.options());
  cudaError_t status = cudaSuccess;
  HPC_ARCH_DISPATCH_ANY(
      "fuse_ihc_post", HPC_IHC_ARCHS,
      status = fuse_ihc_post_async(mutable_bf16_data(output), bf16_data(input), bf16_data(channels),
                                   gates.const_data_ptr<float>(), residual.size(0),
                                   residual.size(1), residual.size(2), stream));
  TORCH_CHECK(status == cudaSuccess,
              "fuse_ihc_post CUDA launch failed: ", cudaGetErrorString(status));
  return output;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> fuse_ihc_post_pre_entry(
    const torch::Tensor &xa, const torch::Tensor &residual, const torch::Tensor &post_in,
    const torch::Tensor &w, const torch::Tensor &hc_scale, const torch::Tensor &hc_base,
    double norm_eps, double hc_eps, double magnitude, std::optional<torch::Tensor> rms_weight,
    double rms_eps, bool cast_bfloat_for_norm) {
  check_post(xa, residual, post_in, "xa", "H_post_in");
  check_projection(residual, w, hc_scale, hc_base, 2);
  const c10::cuda::CUDAGuard device_guard(xa.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto input = ensure_aligned_input(xa);
  const auto channels = ensure_aligned_input(residual);
  const auto weight = ensure_aligned_input(w);
  const auto *rms_weight_ptr = prepare_rms_weight(rms_weight, residual);
  auto y = torch::empty(residual.sizes(), xa.options());
  auto z = torch::empty(xa.sizes(), xa.options());
  auto post_out = torch::empty(post_in.sizes(), xa.options().dtype(torch::kFloat32));

  // The fused kernel accepts unaligned gates via scalar loads.
  cudaError_t status = cudaSuccess;
  HPC_ARCH_DISPATCH_ANY(
      "fuse_ihc_post_pre", HPC_IHC_ARCHS,
      status = fuse_ihc_post_pre_async(
          mutable_bf16_data(y), mutable_bf16_data(z), post_out.mutable_data_ptr<float>(),
          bf16_data(input), bf16_data(channels), post_in.const_data_ptr<float>(),
          weight.const_data_ptr<float>(), hc_scale.const_data_ptr<float>(),
          hc_base.const_data_ptr<float>(), residual.size(0), residual.size(1), residual.size(2),
          norm_eps, hc_eps, magnitude, stream, rms_weight_ptr, rms_eps, cast_bfloat_for_norm));
  TORCH_CHECK(status == cudaSuccess,
              "fuse_ihc_post_pre CUDA launch failed: ", cudaGetErrorString(status));
  return std::make_tuple(y, z, post_out);
}

}  // namespace iHC
}  // namespace hpc

TORCH_LIBRARY_FRAGMENT(hpc, m) {
  m.def(
      "fuse_ihc_pre(Tensor x, Tensor w, Tensor hc_scale, Tensor hc_base, float norm_eps, float "
      "hc_eps, float magnitude, Tensor? rms_weight=None, float rms_eps=0.0, "
      "bool cast_bfloat_for_norm=False, *, int splitk_mode=0) "
      "-> (Tensor output_y, Tensor output_H_post)");
  m.impl("fuse_ihc_pre", torch::kCUDA, &hpc::iHC::fuse_ihc_pre_entry);

  m.def(
      "fuse_ihc_post_pre(Tensor xa, Tensor residual, Tensor H_post_in, Tensor w, "
      "Tensor hc_scale, Tensor hc_base, float norm_eps, float hc_eps, float magnitude, "
      "Tensor? rms_weight=None, float rms_eps=0.0, bool cast_bfloat_for_norm=False) "
      "-> (Tensor y, Tensor z, Tensor H_post_out)");
  m.impl("fuse_ihc_post_pre", torch::kCUDA, &hpc::iHC::fuse_ihc_post_pre_entry);

  m.def("fuse_ihc_post(Tensor x, Tensor residual, Tensor H_post) -> Tensor output");
  m.impl("fuse_ihc_post", torch::kCUDA, &hpc::iHC::fuse_ihc_post_entry);

  m.def(
      "fuse_ihc_head(Tensor x, Tensor w, Tensor hc_scale, Tensor hc_base, float norm_eps, float "
      "hc_eps, Tensor? rms_weight=None, float rms_eps=0.0, bool cast_bfloat_for_norm=False, "
      "*, int splitk_mode=0) "
      "-> Tensor output");
  m.impl("fuse_ihc_head", torch::kCUDA, &hpc::iHC::fuse_ihc_head_entry);
}
