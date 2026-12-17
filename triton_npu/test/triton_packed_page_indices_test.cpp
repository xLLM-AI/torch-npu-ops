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

#include <gtest/gtest.h>
#include <torch/torch.h>
#include <torch_npu/csrc/core/npu/NPUFunctions.h>

#include <cstdint>
#include <limits>

#include "test/test_utils.h"
#include "tests/npu_test_environment.h"
#include "torch_api/triton_ops_api.h"

namespace xllm::kernel::npu {
namespace {

const auto kInt = torch::TensorOptions().dtype(torch::kInt32);
constexpr int32_t kMaxPage = std::numeric_limits<int32_t>::max();

class PackedPageIndicesTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (c10_npu::device_count() == 0) {
      GTEST_SKIP() << "No visible NPU";
    }
  }
};

torch::Tensor offset_copy(const torch::Tensor& cpu) {
  auto storage = torch::empty({cpu.numel() + 1}, kInt.device("npu:0"));
  auto view = storage.narrow(0, 1, cpu.numel()).view(cpu.sizes());
  view.copy_(cpu);
  return view;
}

TEST_F(PackedPageIndicesTest, FusedRaggedPrefixes) {
  ASSERT_TRUE(KernelBinaryExists("packed_page_translate_kernel.npubin"));
  auto x = offset_copy(torch::tensor(
      {{0, -7, 2}, {3, 1, kMaxPage}, {1, kMaxPage, kMaxPage}}, kInt));
  auto mapping = offset_copy(torch::tensor({{3, 0, 6, 1}, {5, 2, 7, 4}}, kInt));
  auto cu = offset_copy(torch::tensor({0, 3, 3, 4}, kInt));
  auto first = npu_packed_page_indices(x, mapping, cu, 4);
  EXPECT_EQ(first.scalar_type(), torch::kInt32);
  EXPECT_EQ(first.device(), x.device());
  EXPECT_TRUE(first.is_contiguous());

  // Change counts without changing the total. The earlier output stays live.
  cu.copy_(torch::tensor({0, 2, 3, 4}, kInt));
  auto next = npu_packed_page_indices(x, mapping, cu, 4);
  EXPECT_NE(first.data_ptr(), next.data_ptr());
  EXPECT_TRUE(torch::equal(
      first.cpu(), torch::tensor({{3, -1, 6, 0}, {5, -1, 7, 2}}, kInt)));
  EXPECT_TRUE(torch::equal(
      next.cpu(), torch::tensor({{3, -1, 1, 0}, {5, -1, 4, 2}}, kInt)));
}

TEST_F(PackedPageIndicesTest, DispatchBoundary) {
  ASSERT_TRUE(KernelBinaryExists("packed_page_indices_kernel.npubin"));
  ASSERT_TRUE(KernelBinaryExists("packed_page_translate_kernel.npubin"));
  auto table = torch::arange(32 * 67, kInt).reshape({32, 67});
  auto mapping = offset_copy(table);
  auto logical = torch::arange(3 * 385, kInt).remainder(67).view({3, 385});
  logical[1][256] = -9;
  auto x = offset_copy(logical);
  for (const int32_t total : {1023, 1024}) {
    auto cu = offset_copy(torch::tensor({0, 385, 770, total}, kInt));
    auto ids = logical.flatten().narrow(0, 0, total).to(torch::kInt64);
    auto expected = table.index_select(1, ids.clamp_min(0));
    expected.masked_fill_(ids.lt(0).unsqueeze(0), -1);
    auto result = npu_packed_page_indices(x, mapping, cu, total);
    EXPECT_TRUE(torch::equal(result.cpu(), expected)) << "total = " << total;
  }
}

TEST_F(PackedPageIndicesTest, MappingRankAndEmptyOutput) {
  auto x = torch::zeros({1, 32768}, kInt.device("npu:0"));
  auto mapping = offset_copy(torch::tensor({kMaxPage}, kInt));
  for (const int32_t total : {0, 1, 32768}) {
    auto cu = offset_copy(torch::tensor({0, total}, kInt));
    auto expected = torch::full({total}, kMaxPage, kInt);
    auto vector_result = npu_packed_page_indices(x, mapping, cu, total);
    auto matrix_result =
        npu_packed_page_indices(x, mapping.view({1, 1}), cu, total);
    EXPECT_TRUE(torch::equal(vector_result.cpu(), expected));
    EXPECT_TRUE(torch::equal(matrix_result.cpu(), expected.unsqueeze(0)));
  }
}

TEST_F(PackedPageIndicesTest, RejectInvalidMetadata) {
  auto x = torch::zeros({2, 2}, kInt.device("npu:0"));
  auto mapping = offset_copy(torch::tensor({7}, kInt));
  auto cu = offset_copy(torch::tensor({0, 1, 1}, kInt));
  EXPECT_THROW(npu_packed_page_indices(x.cpu(), mapping, cu, 1), c10::Error);
  EXPECT_THROW(npu_packed_page_indices(x.t(), mapping, cu, 1), c10::Error);
  EXPECT_THROW(npu_packed_page_indices(x, mapping, cu.to(torch::kInt64), 1),
               c10::Error);
  EXPECT_THROW(npu_packed_page_indices(x, mapping, cu, -1), c10::Error);
  EXPECT_THROW(npu_packed_page_indices(x, mapping, cu, 5), c10::Error);
  EXPECT_THROW(npu_packed_page_indices(x, mapping, mapping, 1), c10::Error);
  EXPECT_TRUE(torch::equal(npu_packed_page_indices(x, mapping, cu, 1).cpu(),
                           torch::tensor({7}, kInt)));
}

}  // namespace
}  // namespace xllm::kernel::npu

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  xllm::testing::init_npu_test_runtime();
  return RUN_ALL_TESTS();
}
