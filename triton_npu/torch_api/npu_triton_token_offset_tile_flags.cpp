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

#include "operation_factory.h"
#include "triton_ops_api.h"

namespace xllm::kernel::npu {
namespace {

constexpr int64_t kBlockLane = 256;
constexpr int64_t kTilesPerProgram = 16;
constexpr int64_t kMaxTileSize = 4096;
constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();

void validate_tensor(const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.defined(), name, " must be defined");
  TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1,
              name,
              " must be on NPU");
  TORCH_CHECK(tensor.scalar_type() == torch::kInt32, name, " must be int32");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
  const aclFormat format =
      static_cast<aclFormat>(at_npu::native::get_npu_format(tensor));
  TORCH_CHECK(format == ACL_FORMAT_ND, name, " must use ND storage format");
  TORCH_CHECK(tensor.dim() == 1, name, " must be 1-D");
  TORCH_CHECK(tensor.numel() <= kInt32Max, name, " must be int32-indexable");
}

int32_t cdiv(int64_t a, int64_t b) {
  return static_cast<int32_t>((a + b - 1) / b);
}

}  // namespace

torch::Tensor npu_token_offset_tile_flags(const torch::Tensor& offsets,
                                          const torch::Tensor& indptr,
                                          const torch::Tensor& lengths,
                                          const torch::Tensor& tileptr,
                                          int64_t tile_size,
                                          int64_t max_tiles_per_seq) {
  validate_tensor(offsets, "offsets");
  validate_tensor(indptr, "indptr");
  validate_tensor(lengths, "lengths");
  validate_tensor(tileptr, "tileptr");

  TORCH_CHECK(indptr.device() == offsets.device() &&
                  lengths.device() == offsets.device() &&
                  tileptr.device() == offsets.device(),
              "inputs must share the same NPU device");
  TORCH_CHECK(tile_size >= 1 && tile_size <= kMaxTileSize,
              "tile_size must be in [1, 4096]");
  TORCH_CHECK(max_tiles_per_seq >= 1 && max_tiles_per_seq <= kInt32Max,
              "max_tiles_per_seq must be in [1, INT32_MAX]");

  const int64_t requests = lengths.numel();
  TORCH_CHECK(indptr.numel() == requests + 1 && tileptr.numel() == requests + 1,
              "indptr and tileptr must have R + 1 entries");
  TORCH_CHECK(requests <= kInt32Max / max_tiles_per_seq,
              "output must not exceed INT32_MAX elements");
  TORCH_CHECK(max_tiles_per_seq <= kInt32Max / tile_size,
              "max_tiles_per_seq * tile_size must fit in INT32");

  c10_npu::NPUGuard guard(offsets.device());
  const torch::TensorOptions out_options =
      offsets.options().dtype(torch::kUInt8);
  const int64_t output_numel = requests * max_tiles_per_seq;
  if (requests == 0) {
    return torch::empty({0}, out_options);
  }
  if (offsets.numel() == 0) {
    return torch::zeros({output_numel}, out_options);
  }

  torch::Tensor output = torch::empty({output_numel}, out_options);
  const int32_t grid_x = static_cast<int32_t>(requests);
  const int32_t grid_y = cdiv(max_tiles_per_seq, kTilesPerProgram);
  const int32_t num_lane_chunks = cdiv(tile_size, kBlockLane);

  rtStream_t stream =
      static_cast<rtStream_t>(c10_npu::getCurrentNPUStream().stream());
  auto& op = OperationFactory::instance().token_offset_tile_flags();
  const rtError_t ret =
      op.execute(stream,
                 grid_x,
                 grid_y,
                 /*gridZ=*/1,
                 [&](ArgsBuilder& ab) {
                   ab.constructArgs(offsets.data_ptr(),
                                    indptr.data_ptr(),
                                    lengths.data_ptr(),
                                    tileptr.data_ptr(),
                                    output.data_ptr(),
                                    static_cast<int32_t>(tile_size),
                                    static_cast<int32_t>(max_tiles_per_seq),
                                    static_cast<int32_t>(offsets.numel()),
                                    num_lane_chunks);
                 });
  TORCH_CHECK(ret == RT_ERROR_NONE,
              "token_offset_tile_flag_kernel launch failed");
  return output;
}

}  // namespace xllm::kernel::npu
