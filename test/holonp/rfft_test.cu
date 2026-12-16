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

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include <nlohmann/json.hpp>

#include "holoflow/core/tasks.hh"
#include "holoflow/core/tensor.hh"
#include "holonp/rfft.hh"

#include "reference_ops.hh"
#include "sync_task_runner.hh"

using holoflow::core::DType;
using holoflow::core::MemLoc;
using holoflow::core::TaskKind;
using holoflow::core::TDesc;

static TDesc device_desc(std::vector<size_t> shape, DType dtype) {
  return TDesc(std::move(shape), dtype, MemLoc::Device);
}

template <typename T> static std::vector<std::byte> as_bytes(const std::vector<T> &v) {
  std::vector<std::byte> out(v.size() * sizeof(T));
  std::memcpy(out.data(), v.data(), out.size());
  return out;
}

static void expect_cf32_near(const std::vector<std::byte> &actual,
                             const std::vector<std::byte> &expected, float rtol = 1e-4f) {
  ASSERT_EQ(actual.size(), expected.size());
  const size_t n = actual.size() / sizeof(float);
  const auto  *a = reinterpret_cast<const float *>(actual.data());
  const auto  *e = reinterpret_cast<const float *>(expected.data());
  for (size_t i = 0; i < n; ++i) {
    const float tol = rtol * std::max(std::abs(e[i]), 1.0f);
    EXPECT_NEAR(a[i], e[i], tol);
  }
}

class RFFTInferTest : public ::testing::Test {
protected:
  holonp::RFFTFactory factory;
};

TEST_F(RFFTInferTest, ShrinksTransformAxisAndOutputsComplex) {
  const std::vector<TDesc> in = {device_desc({2, 6}, DType::F32)};
  const auto               r  = factory.infer(in, nlohmann::json{{"axis", 1}});
  EXPECT_EQ(r.kind, TaskKind::Sync);
  EXPECT_EQ(r.output_descs[0].shape, (std::vector<size_t>{2, 4}));
  EXPECT_EQ(r.output_descs[0].dtype, DType::CF32);
}

TEST_F(RFFTInferTest, RejectsNonRealInput) {
  const std::vector<TDesc> in = {device_desc({2, 6}, DType::CF32)};
  EXPECT_THROW(factory.infer(in, nlohmann::json::object()), std::invalid_argument);
}

class RFFTReferenceTest : public ::testing::Test {
protected:
  holonp::RFFTFactory factory;
};

TEST_F(RFFTReferenceTest, F32Axis1) {
  const TDesc d = device_desc({2, 6}, DType::F32);
  const auto  data =
      as_bytes(std::vector<float>{1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 0.f, -1.f, 2.f, -3.f, 1.f, 4.f});
  const auto j   = nlohmann::json{{"axis", 1}};
  const auto run = holonp_test::run_sync_factory(factory, std::vector<TDesc>{d},
                                                 std::vector<std::vector<std::byte>>{data}, j);

  holonp_test::ReferenceInput oi;
  oi.op                = "rfft";
  oi.n_outputs         = 1;
  oi.input_descs       = {d};
  oi.input_bytes       = {data};
  oi.settings          = j;
  const auto reference = holonp_test::invoke_reference(oi);
  expect_cf32_near(run.output_bytes[0], reference.output_bytes[0]);
}

class RFFTUpdateTest : public ::testing::Test {
protected:
  holonp::RFFTFactory factory;
};

TEST_F(RFFTUpdateTest, ReusesTaskWithSameConfig) {
  const TDesc d = device_desc({2, 6}, DType::F32);
  const auto  data =
      as_bytes(std::vector<float>{1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 0.f, -1.f, 2.f, -3.f, 1.f, 4.f});
  const auto j   = nlohmann::json{{"axis", 1}};
  const auto run = holonp_test::run_sync_factory_update(
      factory, std::vector<TDesc>{d}, std::vector<std::vector<std::byte>>{data}, j);

  holonp_test::ReferenceInput oi;
  oi.op                = "rfft";
  oi.n_outputs         = 1;
  oi.input_descs       = {d};
  oi.input_bytes       = {data};
  oi.settings          = j;
  const auto reference = holonp_test::invoke_reference(oi);
  expect_cf32_near(run.output_bytes[0], reference.output_bytes[0]);
}

// ---- Integer input: camera samples read through the load callback -------------------------------

// [1, 6, 3] samples transformed along axis 1, the layout of the time transform input.
static std::vector<float> integer_samples() {
  std::vector<float> v;
  for (int i = 0; i < 6 * 3; ++i) {
    v.push_back(static_cast<float>((i * 37) % 251));
  }
  return v;
}

template <typename T> static std::vector<std::byte> samples_as(const std::vector<float> &v) {
  std::vector<T> out;
  for (const float f : v) {
    out.push_back(static_cast<T>(f));
  }
  return as_bytes(out);
}

static void expect_integer_matches_f32(const holoflow::core::ISyncTaskFactory &factory,
                                       DType dtype, const nlohmann::json &j) {
  const auto values = integer_samples();
  const auto f32    = holonp_test::run_sync_factory(
      factory, std::vector<TDesc>{device_desc({1, 6, 3}, DType::F32)},
      std::vector<std::vector<std::byte>>{as_bytes(values)}, j);
  const auto bytes = dtype == DType::U8 ? samples_as<std::uint8_t>(values)
                                        : samples_as<std::uint16_t>(values);
  const auto run   = holonp_test::run_sync_factory(
      factory, std::vector<TDesc>{device_desc({1, 6, 3}, dtype)},
      std::vector<std::vector<std::byte>>{bytes}, j);
  expect_cf32_near(run.output_bytes[0], f32.output_bytes[0]);
}

TEST(RFFTIntegerInputTest, U8MatchesF32) {
  expect_integer_matches_f32(holonp::RFFTFactory{}, DType::U8, nlohmann::json{{"axis", 1}});
}

TEST(RFFTIntegerInputTest, U16MatchesF32) {
  expect_integer_matches_f32(holonp::RFFTFactory{}, DType::U16,
                             nlohmann::json{{"axis", 1}, {"norm", "ortho"}});
}

TEST(RFFTIntegerInputTest, RejectsLeadingAxesLargerThanOne) {
  const std::vector<TDesc> in = {device_desc({2, 6, 3}, DType::U8)};
  EXPECT_THROW(holonp::RFFTFactory{}.infer(in, nlohmann::json{{"axis", 1}}),
               std::invalid_argument);
}
