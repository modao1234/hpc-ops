// Copyright 2026 Tencent
// Copyright 2026, The FlagOS Contributors.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>
#include <torch/all.h>
#include <torch/library.h>

#include <cstdint>
#include <tuple>

#include "src/iHC/iHC.h"

namespace hpc {
namespace iHC {

static splitk::DispatchMode parse_splitk_mode(int64_t mode) {
  TORCH_CHECK(mode >= 0 && mode <= 2, "splitk_mode must be 0 (auto), 1 (split-K), or 2 (row), got ",
              mode);
  return static_cast<splitk::DispatchMode>(mode);
}

static void check_input(const torch::Tensor &tensor, const char *name, torch::ScalarType dtype,
                        int rank, torch::Device device) {
  TORCH_CHECK(tensor.is_contiguous(), name, " tensor must be contiguous");
  TORCH_CHECK(tensor.device() == device && device.is_cuda(), name,
              " tensor must be on the same CUDA device as the primary input");
  TORCH_CHECK(tensor.scalar_type() == dtype, name, " tensor data type must be ", dtype);
  TORCH_CHECK(tensor.dim() == rank, name, " tensor's dim must be ", rank);
}

template <typename DType>
static const DType *aligned_input_ptr(torch::Tensor &tensor) {
  if (reinterpret_cast<uintptr_t>(tensor.const_data_ptr()) % alignof(uint4) != 0) {
    tensor = tensor.clone();
  }
  return reinterpret_cast<const DType *>(tensor.const_data_ptr());
}

static const __nv_bfloat16 *prepare_rms_weight(std::optional<torch::Tensor> &rms_weight,
                                              torch::Device device, int hidden_dim) {
  if (!rms_weight) return nullptr;
  check_input(*rms_weight, "rms_weight", torch::kBFloat16, 1, device);
  TORCH_CHECK(rms_weight->size(0) == hidden_dim, "rms_weight must have hidden_dim elements");
  return aligned_input_ptr<__nv_bfloat16>(*rms_weight);
}

std::tuple<torch::Tensor, torch::Tensor> fuse_ihc_pre_entry(
    torch::Tensor x, torch::Tensor w, const torch::Tensor &hc_scale,
    const torch::Tensor &hc_base, double norm_eps, double hc_eps, double magnitude,
    std::optional<torch::Tensor> rms_weight, double rms_eps, bool cast_bfloat_for_norm,
    int64_t splitk_mode) {
  const auto mode = parse_splitk_mode(splitk_mode);
  const auto device = x.device();
  check_input(x, "x", torch::kBFloat16, 3, device);
  check_input(w, "w", torch::kFloat32, 2, device);
  check_input(hc_scale, "hc_scale", torch::kFloat32, 1, device);
  check_input(hc_base, "hc_base", torch::kFloat32, 1, device);

  int num_batch = x.size(0);
  int hc_mult = x.size(1);
  int hidden_dim = x.size(2);

  TORCH_CHECK(hc_mult == 4, "hc_mult must be 4");
  TORCH_CHECK(hidden_dim == 3072 || hidden_dim == 4096 || hidden_dim == 6144,
              "hidden dim must be 6144 (HYV4), 3072 (HY4 Flash) or 4096, got ", hidden_dim);
  TORCH_CHECK(w.size(0) == 2 * hc_mult, "w tensor's first dim must be 2 * hc_mult");
  TORCH_CHECK(w.size(1) == hc_mult * hidden_dim,
              "w tensor's second dim must be hc_mult * hidden_dim");
  TORCH_CHECK(hc_scale.size(-1) == 2, "hc_scale tensor's last dim must be 2");
  TORCH_CHECK(hc_base.size(-1) == 2 * hc_mult, "hc_base tensor's last dim must be 2 * hc_mult");

  const c10::cuda::CUDAGuard guard(device);
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto *rms_weight_ptr = prepare_rms_weight(rms_weight, device, hidden_dim);

  auto options = x.options();
  torch::Tensor output_y = torch::empty({num_batch, hidden_dim}, options);
  torch::Tensor output_H_post = torch::empty({num_batch, hc_mult}, options.dtype(torch::kFloat32));

  const auto *x_ptr = aligned_input_ptr<__nv_bfloat16>(x);
  const auto *w_ptr = aligned_input_ptr<float>(w);
  const auto *hc_scale_ptr = reinterpret_cast<const float *>(hc_scale.const_data_ptr());
  const auto *hc_base_ptr = reinterpret_cast<const float *>(hc_base.const_data_ptr());
  auto *output_y_ptr = reinterpret_cast<__nv_bfloat16 *>(output_y.mutable_data_ptr());
  auto *output_H_post_ptr = reinterpret_cast<float *>(output_H_post.mutable_data_ptr());

  const bool fuse_rms_norm = rms_weight_ptr != nullptr;
  const size_t scratch_floats =
      splitk::ihc_pre_splitk_scratch_floats(num_batch, hc_mult, hidden_dim, fuse_rms_norm, mode);
  if (scratch_floats != 0) {
    torch::Tensor scratch =
        torch::empty({static_cast<int64_t>(scratch_floats)}, options.dtype(torch::kFloat32));
    splitk::fuse_ihc_pre_splitk_async(
        output_y_ptr, output_H_post_ptr, x_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch,
        hc_mult, hidden_dim, norm_eps, hc_eps, magnitude,
        reinterpret_cast<float *>(scratch.mutable_data_ptr()), stream, true, rms_weight_ptr,
        static_cast<float>(rms_eps), cast_bfloat_for_norm);
  } else {
    fuse_ihc_pre_async(output_y_ptr, output_H_post_ptr, x_ptr, w_ptr, hc_scale_ptr, hc_base_ptr,
                       num_batch, hc_mult, hidden_dim, norm_eps, hc_eps, magnitude, stream,
                       rms_weight_ptr, rms_eps, cast_bfloat_for_norm);
  }

  return std::make_tuple(output_y, output_H_post);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> fuse_ihc_post_pre_entry(
    torch::Tensor xa, torch::Tensor residual, torch::Tensor H_post_in, torch::Tensor w,
    const torch::Tensor &hc_scale, const torch::Tensor &hc_base,
    double norm_eps, double hc_eps, double magnitude, std::optional<torch::Tensor> rms_weight,
    double rms_eps, bool cast_bfloat_for_norm) {
  const auto device = xa.device();
  check_input(xa, "xa", torch::kBFloat16, 2, device);
  check_input(residual, "residual", torch::kBFloat16, 3, device);
  check_input(H_post_in, "H_post_in", torch::kFloat32, 2, device);
  check_input(w, "w", torch::kFloat32, 2, device);
  check_input(hc_scale, "hc_scale", torch::kFloat32, 1, device);
  check_input(hc_base, "hc_base", torch::kFloat32, 1, device);

  const int num_batch = xa.size(0);
  const int hidden_dim = xa.size(1);
  const int hc_mult = residual.size(1);

  TORCH_CHECK(hc_mult == 4, "hc_mult must be 4");
  TORCH_CHECK(hidden_dim == 3072 || hidden_dim == 4096 || hidden_dim == 6144,
              "hidden dim must be 6144 (HYV4), 3072 (HY4 Flash) or 4096, got ", hidden_dim);
  TORCH_CHECK(residual.size(0) == num_batch && residual.size(2) == hidden_dim,
              "residual must be (num_batch, hc_mult, hidden_dim)");
  TORCH_CHECK(H_post_in.size(0) == num_batch && H_post_in.size(1) == hc_mult,
              "H_post_in must be (num_batch, hc_mult)");
  TORCH_CHECK(w.size(0) == 2 * hc_mult, "w tensor's first dim must be 2 * hc_mult");
  TORCH_CHECK(w.size(1) == hc_mult * hidden_dim,
              "w tensor's second dim must be hc_mult * hidden_dim");
  TORCH_CHECK(hc_scale.size(-1) == 2, "hc_scale tensor's last dim must be 2");
  TORCH_CHECK(hc_base.size(-1) == 2 * hc_mult, "hc_base tensor's last dim must be 2 * hc_mult");

  const c10::cuda::CUDAGuard guard(device);
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto *rms_weight_ptr = prepare_rms_weight(rms_weight, device, hidden_dim);

  auto options = xa.options();
  torch::Tensor y = torch::empty({num_batch, hc_mult, hidden_dim}, options);
  torch::Tensor z = torch::empty({num_batch, hidden_dim}, options);
  torch::Tensor H_post_out = torch::empty({num_batch, hc_mult}, options.dtype(torch::kFloat32));

  const auto *xa_ptr = aligned_input_ptr<__nv_bfloat16>(xa);
  const auto *residual_ptr = aligned_input_ptr<__nv_bfloat16>(residual);
  const auto *H_post_in_ptr = aligned_input_ptr<float>(H_post_in);
  const auto *w_ptr = aligned_input_ptr<float>(w);
  fuse_ihc_post_pre_async(reinterpret_cast<__nv_bfloat16 *>(y.mutable_data_ptr()),
                          reinterpret_cast<__nv_bfloat16 *>(z.mutable_data_ptr()),
                          reinterpret_cast<float *>(H_post_out.mutable_data_ptr()), xa_ptr,
                          residual_ptr, H_post_in_ptr, w_ptr,
                          reinterpret_cast<const float *>(hc_scale.const_data_ptr()),
                          reinterpret_cast<const float *>(hc_base.const_data_ptr()), num_batch,
                          hc_mult, hidden_dim, norm_eps, hc_eps, magnitude, stream, rms_weight_ptr,
                          rms_eps, cast_bfloat_for_norm);

  return std::make_tuple(y, z, H_post_out);
}

torch::Tensor fuse_ihc_post_entry(torch::Tensor x, torch::Tensor residual, torch::Tensor H_post) {
  const auto device = x.device();
  check_input(x, "x", torch::kBFloat16, 2, device);
  check_input(residual, "residual", torch::kBFloat16, 3, device);
  check_input(H_post, "H_post", torch::kFloat32, 2, device);

  int num_batch = residual.size(0);
  int hc_mult = residual.size(1);
  int hidden_dim = residual.size(2);

  TORCH_CHECK(hc_mult == 4, "hc_mult must be 4");
  TORCH_CHECK(hidden_dim == 3072 || hidden_dim == 4096 || hidden_dim == 6144,
              "hidden dim must be 6144 (HYV4), 3072 (HY4 Flash) or 4096, got ", hidden_dim);
  TORCH_CHECK(x.size(0) == num_batch, "x tensor's first dim must be num_batch");
  TORCH_CHECK(x.size(1) == hidden_dim, "x tensor's second dim must be hidden_dim");
  TORCH_CHECK(H_post.size(0) == num_batch, "H_post tensor's first dim must be num_batch");
  TORCH_CHECK(H_post.size(1) == hc_mult, "H_post tensor's second dim must be hc_mult");

  const c10::cuda::CUDAGuard guard(device);
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto options = x.options();
  torch::Tensor output = torch::empty({num_batch, hc_mult, hidden_dim}, options);

  const auto *x_ptr = aligned_input_ptr<__nv_bfloat16>(x);
  const auto *residual_ptr = aligned_input_ptr<__nv_bfloat16>(residual);
  const auto *H_post_ptr = aligned_input_ptr<float>(H_post);
  auto *output_ptr = reinterpret_cast<__nv_bfloat16 *>(output.mutable_data_ptr());

  fuse_ihc_post_async(output_ptr, x_ptr, residual_ptr, H_post_ptr, num_batch, hc_mult, hidden_dim,
                      stream);

  return output;
}

torch::Tensor fuse_ihc_head_entry(torch::Tensor x, torch::Tensor w,
                                  const torch::Tensor &hc_scale, const torch::Tensor &hc_base,
                                  double norm_eps, double hc_eps,
                                  std::optional<torch::Tensor> rms_weight, double rms_eps,
                                  bool cast_bfloat_for_norm, int64_t splitk_mode) {
  const auto mode = parse_splitk_mode(splitk_mode);
  const auto device = x.device();
  check_input(x, "x", torch::kBFloat16, 3, device);
  check_input(w, "w", torch::kFloat32, 2, device);
  check_input(hc_scale, "hc_scale", torch::kFloat32, 1, device);
  check_input(hc_base, "hc_base", torch::kFloat32, 1, device);

  int num_batch = x.size(0);
  int hc_mult = x.size(1);
  int hidden_dim = x.size(2);

  TORCH_CHECK(hc_mult == 4, "hc_mult must be 4");
  TORCH_CHECK(hidden_dim == 3072 || hidden_dim == 4096 || hidden_dim == 6144,
              "hidden dim must be 6144 (HYV4), 3072 (HY4 Flash) or 4096, got ", hidden_dim);
  TORCH_CHECK(w.size(0) == hc_mult, "w tensor's first dim must be hc_mult");
  TORCH_CHECK(w.size(1) == hc_mult * hidden_dim,
              "w tensor's second dim must be hc_mult * hidden_dim");
  TORCH_CHECK(hc_scale.size(-1) == 1, "hc_scale tensor's last dim must be 1");
  TORCH_CHECK(hc_base.size(-1) == hc_mult, "hc_base tensor's last dim must be hc_mult");

  const c10::cuda::CUDAGuard guard(device);
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto *rms_weight_ptr = prepare_rms_weight(rms_weight, device, hidden_dim);

  auto options = x.options();
  torch::Tensor output = torch::empty({num_batch, hidden_dim}, options);

  const auto *x_ptr = aligned_input_ptr<__nv_bfloat16>(x);
  const auto *w_ptr = aligned_input_ptr<float>(w);
  const auto *hc_scale_ptr = reinterpret_cast<const float *>(hc_scale.const_data_ptr());
  const auto *hc_base_ptr = reinterpret_cast<const float *>(hc_base.const_data_ptr());
  auto *output_ptr = reinterpret_cast<__nv_bfloat16 *>(output.mutable_data_ptr());

  const bool fuse_rms_norm = rms_weight_ptr != nullptr;
  const size_t scratch_floats =
      splitk::ihc_head_splitk_scratch_floats(num_batch, hc_mult, hidden_dim, fuse_rms_norm, mode);
  if (scratch_floats != 0) {
    torch::Tensor scratch =
        torch::empty({static_cast<int64_t>(scratch_floats)}, options.dtype(torch::kFloat32));
    splitk::fuse_ihc_head_splitk_async(
        output_ptr, x_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch, hc_mult, hidden_dim,
        norm_eps, hc_eps, reinterpret_cast<float *>(scratch.mutable_data_ptr()), stream, true,
        rms_weight_ptr, static_cast<float>(rms_eps), cast_bfloat_for_norm);
  } else {
    fuse_ihc_head_async(output_ptr, x_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch, hc_mult,
                        hidden_dim, norm_eps, hc_eps, stream, rms_weight_ptr, rms_eps,
                        cast_bfloat_for_norm);
  }

  return output;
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
