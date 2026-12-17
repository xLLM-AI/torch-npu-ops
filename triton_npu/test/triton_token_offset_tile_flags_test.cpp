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

#include <glog/logging.h>
#include <gtest/gtest.h>
#include <torch/torch.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "kernel_registry.h"
#include "test/test_utils.h"
#include "tests/npu_test_environment.h"
#include "torch_api/triton_ops_api.h"

namespace xllm::kernel::npu {
namespace {

constexpr int32_t kDeviceId = 0;

torch::Tensor reference(const std::vector<int32_t>& offsets,
                        const std::vector<int32_t>& indptr,
                        const std::vector<int32_t>& lengths,
                        const std::vector<int32_t>& tileptr,
                        int64_t tile_size,
                        int64_t max_tiles) {
  const int64_t requests = static_cast<int64_t>(lengths.size());
  std::vector<uint8_t> result(static_cast<size_t>(requests * max_tiles),
                              /*value=*/0);
  for (int64_t req = 0; req < requests; ++req) {
    const int64_t seg_start = indptr[static_cast<size_t>(req)];
    const int64_t length = lengths[static_cast<size_t>(req)];
    const int64_t out_base = tileptr[static_cast<size_t>(req)];
    for (int64_t tile = 0; tile < max_tiles; ++tile) {
      const int64_t begin = tile * tile_size;
      if (begin + tile_size > length) {
        continue;
      }
      const int64_t base = seg_start + begin;
      const int32_t first = offsets[static_cast<size_t>(base)];
      bool ok = (first >= 0) && ((first % tile_size) == 0);
      for (int64_t lane = 1; lane < tile_size && ok; ++lane) {
        const int64_t curr = offsets[static_cast<size_t>(base + lane)];
        const int64_t prev = offsets[static_cast<size_t>(base + lane - 1)];
        if (curr - prev != 1) {
          ok = false;
        }
      }
      result[static_cast<size_t>(out_base + tile)] = ok ? 1 : 0;
    }
  }
  torch::Tensor out = torch::empty({requests * max_tiles},
                                   torch::TensorOptions().dtype(torch::kUInt8));
  if (!result.empty()) {
    std::memcpy(out.data_ptr<uint8_t>(), result.data(), result.size());
  }
  return out;
}

struct LayoutData {
  std::vector<int32_t> offsets;
  std::vector<int32_t> indptr;
  std::vector<int32_t> lengths;
  std::vector<int32_t> tileptr;
};

LayoutData make_layout(int64_t requests,
                       int64_t tile_size,
                       int64_t max_tiles,
                       uint32_t seed) {
  std::mt19937 rng(seed);
  LayoutData data;
  data.indptr.reserve(static_cast<size_t>(requests + 1));
  data.lengths.reserve(static_cast<size_t>(requests));
  data.tileptr.reserve(static_cast<size_t>(requests + 1));
  data.indptr.emplace_back(0);
  data.tileptr.emplace_back(0);

  for (int64_t req = 0; req < requests; ++req) {
    int64_t value =
        req * max_tiles * tile_size + static_cast<int64_t>(rng() % tile_size);
    std::vector<int32_t> segment;
    segment.reserve(static_cast<size_t>(max_tiles * tile_size));
    for (int64_t tile = 0; tile < max_tiles; ++tile) {
      const int64_t aligned_start = value - (value % tile_size);
      const uint32_t mode = rng() % 4;
      int64_t start = aligned_start;
      if (mode == 0) {
        start = aligned_start + 1;
      } else if (mode == 3) {
        start = aligned_start + static_cast<int64_t>(rng() % tile_size);
      }
      const size_t tile_begin = segment.size();
      for (int64_t lane = 0; lane < tile_size; ++lane) {
        segment.emplace_back(static_cast<int32_t>(start + lane));
      }
      if (mode == 1 && tile_size > 1) {
        const size_t idx = tile_begin + static_cast<size_t>(rng() % tile_size);
        segment[idx] += 1;
      }
      value = static_cast<int64_t>(segment.back()) + 1 +
              static_cast<int64_t>(rng() % 3);
    }
    const int64_t length = static_cast<int64_t>(rng() % (segment.size() + 1));
    data.offsets.insert(
        data.offsets.end(), segment.begin(), segment.begin() + length);
    data.indptr.emplace_back(static_cast<int32_t>(data.offsets.size()));
    data.lengths.emplace_back(static_cast<int32_t>(length));
    data.tileptr.emplace_back(static_cast<int32_t>((req + 1) * max_tiles));
  }
  return data;
}

torch::Tensor vec_to_npu(const std::vector<int32_t>& values,
                         const torch::Device& device) {
  torch::Tensor cpu = torch::empty({static_cast<int64_t>(values.size())},
                                   torch::TensorOptions().dtype(torch::kInt32));
  if (!values.empty()) {
    std::memcpy(cpu.data_ptr<int32_t>(),
                values.data(),
                values.size() * sizeof(int32_t));
  }
  return cpu.to(device).contiguous();
}

}  // namespace

class TritonTokenOffsetTileFlagsTest
    : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {
 protected:
  static bool npu_initialized_;

  static void SetUpTestSuite() {
    try {
      torch::zeros({1}, torch::TensorOptions().device("npu:0"));
      auto& reg = KernelRegistry::get_instance();
      npu_initialized_ = reg.register_kernel(
          "token_offset_tile_flag_kernel",
          GetKernelBinaryPath("token_offset_tile_flag_kernel.npubin"));
    } catch (...) {
      npu_initialized_ = false;
    }
  }

  static void TearDownTestSuite() {
    if (npu_initialized_) {
      KernelRegistry::get_instance().cleanup();
    }
  }
};

bool TritonTokenOffsetTileFlagsTest::npu_initialized_ = false;

TEST_P(TritonTokenOffsetTileFlagsTest, MatchesCpuReference) {
  if (!npu_initialized_) {
    GTEST_SKIP() << "NPU device not available";
  }
  const auto [requests, tile_size, max_tiles] = GetParam();
  const torch::Device device("npu:" + std::to_string(kDeviceId));
  const LayoutData data = make_layout(
      requests,
      tile_size,
      max_tiles,
      static_cast<uint32_t>(requests * 1009 + tile_size * 37 + max_tiles));

  const torch::Tensor expected = reference(data.offsets,
                                           data.indptr,
                                           data.lengths,
                                           data.tileptr,
                                           tile_size,
                                           max_tiles);
  const torch::Tensor actual =
      npu_token_offset_tile_flags(vec_to_npu(data.offsets, device),
                                  vec_to_npu(data.indptr, device),
                                  vec_to_npu(data.lengths, device),
                                  vec_to_npu(data.tileptr, device),
                                  tile_size,
                                  max_tiles);

  auto npu_stream = c10_npu::getCurrentNPUStream(kDeviceId);
  aclrtSynchronizeStream(npu_stream.stream());

  EXPECT_TRUE(torch::equal(actual.cpu(), expected));
}

class TritonTokenOffsetTileFlagsEdgeTest : public ::testing::Test {
 protected:
  static bool npu_initialized_;

  static void SetUpTestSuite() {
    try {
      torch::zeros({1}, torch::TensorOptions().device("npu:0"));
      auto& reg = KernelRegistry::get_instance();
      npu_initialized_ = reg.register_kernel(
          "token_offset_tile_flag_kernel",
          GetKernelBinaryPath("token_offset_tile_flag_kernel.npubin"));
    } catch (...) {
      npu_initialized_ = false;
    }
  }

  static void TearDownTestSuite() {
    if (npu_initialized_) {
      KernelRegistry::get_instance().cleanup();
    }
  }
};

bool TritonTokenOffsetTileFlagsEdgeTest::npu_initialized_ = false;

TEST_F(TritonTokenOffsetTileFlagsEdgeTest, HandlesEmptyAndInt32MaxBoundary) {
  if (!npu_initialized_) {
    GTEST_SKIP() << "NPU device not available";
  }
  const torch::Device device("npu:" + std::to_string(kDeviceId));

  // Empty requests.
  {
    const torch::Tensor out =
        npu_token_offset_tile_flags(vec_to_npu({}, device),
                                    vec_to_npu({0}, device),
                                    vec_to_npu({}, device),
                                    vec_to_npu({0}, device),
                                    /*tile_size=*/4,
                                    /*max_tiles_per_seq=*/2);
    EXPECT_EQ(out.numel(), 0);
    EXPECT_EQ(out.scalar_type(), torch::kUInt8);
  }

  // Empty offsets with non-empty requests.
  {
    const torch::Tensor out =
        npu_token_offset_tile_flags(vec_to_npu({}, device),
                                    vec_to_npu({0, 0, 0}, device),
                                    vec_to_npu({0, 0}, device),
                                    vec_to_npu({0, 2, 4}, device),
                                    /*tile_size=*/4,
                                    /*max_tiles_per_seq=*/2);
    auto npu_stream = c10_npu::getCurrentNPUStream(kDeviceId);
    aclrtSynchronizeStream(npu_stream.stream());
    EXPECT_TRUE(torch::equal(out.cpu(), torch::zeros({4}, torch::kUInt8)));
  }

  // Offsets near INT32_MAX with non-power-of-two tile_size=3.
  {
    const std::vector<int32_t> offsets = {2147483643,
                                          2147483644,
                                          2147483645,
                                          2147483646,
                                          2147483647,
                                          0,
                                          2147483644,
                                          2147483645,
                                          2147483646};
    const std::vector<int32_t> indptr = {0, 9};
    const std::vector<int32_t> lengths = {9};
    const std::vector<int32_t> tileptr = {0, 3};
    const torch::Tensor expected = reference(
        offsets, indptr, lengths, tileptr, /*tile_size=*/3, /*max_tiles=*/3);
    const torch::Tensor out =
        npu_token_offset_tile_flags(vec_to_npu(offsets, device),
                                    vec_to_npu(indptr, device),
                                    vec_to_npu(lengths, device),
                                    vec_to_npu(tileptr, device),
                                    /*tile_size=*/3,
                                    /*max_tiles_per_seq=*/3);
    auto npu_stream = c10_npu::getCurrentNPUStream(kDeviceId);
    aclrtSynchronizeStream(npu_stream.stream());
    EXPECT_TRUE(torch::equal(out.cpu(), expected));
  }
}

INSTANTIATE_TEST_SUITE_P(TokenOffsetTileFlagCases,
                         TritonTokenOffsetTileFlagsTest,
                         ::testing::Values(std::make_tuple(5, 1, 17),
                                           std::make_tuple(5, 3, 5),
                                           std::make_tuple(5, 128, 3),
                                           std::make_tuple(9, 255, 19),
                                           std::make_tuple(9, 257, 19),
                                           std::make_tuple(2, 4096, 2)));

}  // namespace xllm::kernel::npu

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  xllm::testing::init_npu_test_runtime();

  bool npu_available = false;
  const std::string device_str =
      "npu:" + std::to_string(xllm::kernel::npu::kDeviceId);
  try {
    torch::Tensor test_tensor =
        torch::zeros({1}, torch::TensorOptions().device(device_str));
    (void)test_tensor;
    npu_available = true;
  } catch (...) {
    npu_available = false;
  }
  if (!npu_available) {
    LOG(WARNING) << "NPU device not available, skipping all tests.";
    return 0;
  }
  return RUN_ALL_TESTS();
}
