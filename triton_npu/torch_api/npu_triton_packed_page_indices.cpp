/* Copyright 2026 The xLLM Authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://github.com/jd-opensource/xllm/blob/main/LICENSE
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * ==============================================================================
 */

#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <cstdint>
#include <limits>
#include <vector>

#include "operation_factory.h"
#include "triton_ops_api.h"

namespace xllm::kernel::npu {
namespace {

// Match the two fixed block sizes in triton_src/packed_page_indices.py.
constexpr int64_t kFusedBlock = 64;
constexpr int64_t kPackBlock = 256;
constexpr int64_t kGatherElements = 32768;
constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();

void validate_tensor(const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.defined(), name, " must be defined");
  TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1,
              name,
              " must be on NPU");
  TORCH_CHECK(tensor.scalar_type() == torch::kInt32, name, " must be int32");
  TORCH_CHECK(tensor.is_contiguous() &&
                  at_npu::native::get_npu_format(tensor) == ACL_FORMAT_ND,
              name,
              " must be contiguous in ND format");
  TORCH_CHECK(tensor.numel() <= kInt32Max, name, " exceeds int32 indexing");
}

}  // namespace

torch::Tensor npu_packed_page_indices(const torch::Tensor& x,
                                      const torch::Tensor& mapping,
                                      const torch::Tensor& cu,
                                      int64_t num_pages) {
  validate_tensor(x, "X");
  validate_tensor(mapping, "mapping");
  validate_tensor(cu, "cu");
  TORCH_CHECK(mapping.device() == x.device() && cu.device() == x.device(),
              "X, mapping and cu must be on the same NPU");
  TORCH_CHECK(x.dim() == 2, "X must have shape [R, C]");
  TORCH_CHECK((mapping.dim() == 1 || mapping.dim() == 2) && mapping.numel() > 0,
              "mapping must have shape [B] or [L, B] with positive dimensions");
  TORCH_CHECK(cu.dim() == 1 && cu.numel() == x.size(0) + 1,
              "cu must have shape [R+1]");
  TORCH_CHECK(num_pages >= 0 && num_pages <= x.numel(),
              "num_pages must be between zero and X.numel()");

  const bool single = mapping.dim() == 1;
  const int64_t layers = single ? 1 : mapping.size(0);
  TORCH_CHECK(layers * num_pages <= kInt32Max, "output exceeds int32 indexing");
  const c10_npu::NPUGuard guard(x.device());
  auto shape = mapping.sizes().vec();
  shape.back() = num_pages;
  if (num_pages == 0) {
    return torch::empty(shape, x.options());
  }

  const int32_t rows = static_cast<int32_t>(x.size(0));
  const int32_t columns = static_cast<int32_t>(x.size(1));
  const int32_t blocks = static_cast<int32_t>(mapping.size(-1));
  const int32_t pages = static_cast<int32_t>(num_pages);
  const int32_t chunks = (columns + kFusedBlock - 1) / kFusedBlock;
  auto stream =
      static_cast<rtStream_t>(c10_npu::getCurrentNPUStream().stream());
  auto& factory = OperationFactory::instance();

  // A sparse batch can have many more row tiles than packed pages.
  if (layers * num_pages < kGatherElements &&
      layers * rows * chunks <= kInt32Max) {
    auto output = torch::full(shape, -1, x.options());
    const auto ret = factory.packed_page_translate().execute(
        stream,
        rows,
        chunks,
        static_cast<int32_t>(layers),
        [&](ArgsBuilder& args) {
          args.constructArgs(x.data_ptr(),
                             mapping.data_ptr(),
                             cu.data_ptr(),
                             output.data_ptr(),
                             columns,
                             blocks,
                             pages);
        });
    TORCH_CHECK(
        ret == RT_ERROR_NONE, "packed_page_translate_kernel failed with ", ret);
    return output;
  }

  // Pack once for all layers. Malformed offsets cannot leave uninitialized
  // indices for the native Gather to consume.
  auto indices = torch::zeros({num_pages}, x.options().dtype(torch::kInt64));
  auto padding = torch::ones({num_pages}, x.options().dtype(torch::kBool));
  const int32_t pack_chunks = (columns + kPackBlock - 1) / kPackBlock;
  const auto ret = factory.packed_page_indices().execute(
      stream, rows, pack_chunks, 1, [&](ArgsBuilder& args) {
        args.constructArgs(x.data_ptr(),
                           cu.data_ptr(),
                           indices.data_ptr(),
                           padding.data_ptr(),
                           columns,
                           blocks,
                           pages);
      });
  TORCH_CHECK(
      ret == RT_ERROR_NONE, "packed_page_indices_kernel failed with ", ret);
  auto output = mapping.view({layers, blocks}).index_select(1, indices);
  output.masked_fill_(padding.view({1, num_pages}), -1);
  return output.view(shape);
}

}  // namespace xllm::kernel::npu
