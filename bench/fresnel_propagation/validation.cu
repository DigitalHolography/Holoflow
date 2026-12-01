// Copyright 2026 Digital Holography Foundation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "support.cuh"
#include <gtest/gtest.h>

TEST(FresnelBenchmark, SupportedDescriptorsPreserveAccuracyAndReplay) {
  EXPECT_NO_THROW(run(nullptr, true));
}

TEST(FresnelBenchmark, DeviceChecksReportNumericalAndBitwiseFailures) {
  curaii::CudaStream         stream;
  DeviceValidation           checks(stream.get());
  auto                       actual    = curaii::make_unique_device_ptr<HalfComplex>(2);
  auto                       reference = curaii::make_unique_device_ptr<float2>(2);
  std::array<HalfComplex, 2> values{};
  std::array<float2, 2>      expected{};

  auto compare_values = [&] {
    CUDA_CHECK(cudaMemcpyAsync(actual.get(), values.data(), sizeof(values), cudaMemcpyHostToDevice,
                               stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(reference.get(), expected.data(), sizeof(expected),
                               cudaMemcpyHostToDevice, stream.get()));
    checks.compare(actual.get(), reference.get(), int(values.size()));
    return checks.read_error();
  };

  EXPECT_EQ(compare_values().relative(), 0);
  values[0].real = __float2half(1.f);
  EXPECT_TRUE(std::isinf(compare_values().relative()));
  expected[0].x = 2.f;
  EXPECT_DOUBLE_EQ(compare_values().relative(), .5);
  values[0].real             = __float2half(INFINITY);
  const auto infinite_output = compare_values();
  EXPECT_EQ(infinite_output.nonfinite, 1);
  EXPECT_TRUE(std::isinf(infinite_output.relative()));
  expected[1].y = std::numeric_limits<float>::quiet_NaN();
  EXPECT_EQ(compare_values().nonfinite_reference, 1);

  auto replay = curaii::make_unique_device_ptr<HalfComplex>(values.size());
  CUDA_CHECK(cudaMemcpyAsync(replay.get(), actual.get(), sizeof(values), cudaMemcpyDeviceToDevice,
                             stream.get()));
  checks.reset_mismatches();
  checks.compare_bits(replay.get(), actual.get(), sizeof(values), DeviceValidation::ReplayOutput);
  EXPECT_EQ(checks.read_mismatches(), 0u);

  // Signed zero compares numerically equal but must fail a bitwise replay comparison.
  values[1].imag = __float2half(-0.f);
  CUDA_CHECK(cudaMemcpyAsync(replay.get(), values.data(), sizeof(values), cudaMemcpyHostToDevice,
                             stream.get()));
  checks.compare_bits(replay.get(), actual.get(), sizeof(values), DeviceValidation::ReplayOutput);
  checks.compare_bits(actual.get(), replay.get(), sizeof(values), DeviceValidation::HalfInput);
  EXPECT_EQ(checks.read_mismatches(), DeviceValidation::ReplayOutput | DeviceValidation::HalfInput);
}
