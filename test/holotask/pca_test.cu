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

#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <cuda_fp16.h>
#include <random>
#include <vector>

#include <spdlog/spdlog.h>

#include "../../src/holotask/src/pca_capture.hh"
#include "curaii/cuda.hh"
#include "holoflow/core/tasks.hh"
#include "holoflow/core/tensor.hh"
#include "holotask/syncs/pca.hh"

#include "sync_task_runner.hh"
#include "tensor_test_buffer.hh"

using holoflow::core::DType;
using holoflow::core::MemLoc;
using holoflow::core::TDesc;

namespace {

TDesc device_desc(std::vector<size_t> shape, DType dtype = DType::F32) {
  return TDesc(std::move(shape), dtype, MemLoc::Device);
}

template <typename T> std::vector<std::byte> as_bytes(const std::vector<T> &values) {
  std::vector<std::byte> bytes(values.size() * sizeof(T));
  std::memcpy(bytes.data(), values.data(), bytes.size());
  return bytes;
}

std::vector<float> as_floats(const std::vector<std::byte> &bytes) {
  std::vector<float> values(bytes.size() / sizeof(float));
  std::memcpy(values.data(), bytes.data(), bytes.size());
  return values;
}

nlohmann::json settings(int begin, int end) {
  return holotask::syncs::PcaSettings{
      .begin = begin,
      .end   = end,
  };
}

float dot(const float *lhs, const float *rhs, size_t size) {
  float result = 0.0f;
  for (size_t i = 0; i < size; ++i) {
    result += lhs[i] * rhs[i];
  }
  return result;
}

std::vector<float> covariance_two_by_two_input(float scale = 1.0f) {
  const float sqrt_two         = std::sqrt(2.0f);
  const float inverse_sqrt_two = 1.0f / sqrt_two;
  const float sqrt_three_half  = std::sqrt(1.5f);
  return {
      scale * sqrt_two,
      0.0f,
      scale * inverse_sqrt_two,
      scale * sqrt_three_half,
  };
}

std::vector<float> diagonal_covariance_input(size_t depth, float scale = 1.0f) {
  std::vector<float> input(depth * depth, 0.0f);
  for (size_t feature = 0; feature < depth; ++feature) {
    input[feature * depth + feature] = scale * std::sqrt(static_cast<float>(feature + 1));
  }
  return input;
}

std::vector<float> execute_once(holoflow::core::ISyncTask     &task,
                                holonp_test::TensorTestBuffer &input,
                                holonp_test::TensorTestBuffer &output, cudaStream_t stream) {
  std::vector<holoflow::core::TView> inputs  = {input.view()};
  std::vector<holoflow::core::TView> outputs = {output.view()};
  std::atomic<bool>                  cancelled{false};
  holoflow::core::SyncCtx            ctx{
      .inputs       = inputs,
      .outputs      = outputs,
      .cancelled    = &cancelled,
      .event_writer = nullptr,
      .event_reader = nullptr,
  };

  EXPECT_EQ(task.execute(ctx), holoflow::core::OpResult::Ok);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return as_floats(output.download());
}

} // namespace

class PcaInferTest : public ::testing::Test {
protected:
  holotask::syncs::PcaFactory factory;
};

TEST_F(PcaInferTest, AcceptsF32AndPreservesBatchShape) {
  const std::vector<TDesc> inputs = {device_desc({3, 4, 5, 6})};
  const auto               result = factory.infer(inputs, settings(1, 3));

  ASSERT_EQ(result.output_descs.size(), 1);
  EXPECT_EQ(result.output_descs[0].shape, (std::vector<size_t>{3, 2, 5, 6}));
  EXPECT_EQ(result.output_descs[0].dtype, DType::F32);
}

TEST_F(PcaInferTest, RejectsComplexInput) {
  const std::vector<TDesc> inputs = {device_desc({2, 1, 2}, DType::CF32)};
  EXPECT_THROW(factory.infer(inputs, settings(0, 2)), std::invalid_argument);
}

class PcaExecuteTest : public ::testing::Test {
protected:
  holotask::syncs::PcaFactory factory;
};

TEST_F(PcaExecuteTest, ProducesOrthogonalComponentsWithExpectedEigenvalueEnergy) {
  const TDesc input_desc = device_desc({2, 1, 2});
  const auto  result     = holonp_test::run_sync_factory(
      factory, std::vector<TDesc>{input_desc},
      std::vector<std::vector<std::byte>>{as_bytes(covariance_two_by_two_input())}, settings(0, 2));

  const auto output = as_floats(result.output_bytes[0]);
  ASSERT_EQ(output.size(), 4);
  EXPECT_NEAR(dot(output.data(), output.data(), 2), 1.0f, 2e-2f);
  EXPECT_NEAR(dot(output.data() + 2, output.data() + 2, 2), 3.0f, 2e-2f);
  EXPECT_NEAR(dot(output.data(), output.data() + 2, 2), 0.0f, 2e-2f);
}

TEST_F(PcaExecuteTest, SelectsNonzeroBeginAcrossBatchedAndTailKernels) {
  constexpr size_t   batches = 33;
  std::vector<float> input;
  input.reserve(batches * 4);
  for (size_t batch = 0; batch < batches; ++batch) {
    const auto values = covariance_two_by_two_input(batch + 1 == batches ? 2.0f : 1.0f);
    input.insert(input.end(), values.begin(), values.end());
  }

  const TDesc input_desc = device_desc({batches, 2, 1, 2});
  const auto  result     = holonp_test::run_sync_factory(
      factory, std::vector<TDesc>{input_desc}, std::vector<std::vector<std::byte>>{as_bytes(input)},
      settings(1, 2));

  const auto output = as_floats(result.output_bytes[0]);
  ASSERT_EQ(output.size(), batches * 2);
  for (size_t batch = 0; batch + 1 < batches; ++batch) {
    EXPECT_NEAR(dot(output.data() + batch * 2, output.data() + batch * 2, 2), 3.0f, 2e-2f);
  }
  EXPECT_NEAR(dot(output.data() + (batches - 1) * 2, output.data() + (batches - 1) * 2, 2), 12.0f,
              5e-2f);
}

TEST_F(PcaExecuteTest, ProducesOrthogonalComponentsForEveryBatch) {
  constexpr size_t   batches = 3;
  std::vector<float> input;
  input.reserve(batches * 4);
  for (size_t batch = 0; batch < batches; ++batch) {
    const auto values = covariance_two_by_two_input(static_cast<float>(batch + 1));
    input.insert(input.end(), values.begin(), values.end());
  }

  const TDesc input_desc = device_desc({batches, 2, 1, 2});
  const auto  result     = holonp_test::run_sync_factory(
      factory, std::vector<TDesc>{input_desc}, std::vector<std::vector<std::byte>>{as_bytes(input)},
      settings(0, 2));

  const auto output = as_floats(result.output_bytes[0]);
  ASSERT_EQ(output.size(), batches * 4);
  for (size_t batch = 0; batch < batches; ++batch) {
    const auto *batch_output = output.data() + batch * 4;
    const auto  scale_sq     = static_cast<float>((batch + 1) * (batch + 1));
    EXPECT_NEAR(dot(batch_output, batch_output, 2), scale_sq, 2e-2f * scale_sq);
    EXPECT_NEAR(dot(batch_output + 2, batch_output + 2, 2), 3.0f * scale_sq, 2e-2f * scale_sq);
    EXPECT_NEAR(dot(batch_output, batch_output + 2, 2), 0.0f, 2e-2f * scale_sq);
  }
}

TEST_F(PcaExecuteTest, SupportsDepthsAtAndAboveCusolverFallbackBoundary) {
  for (const size_t depth : {size_t{256}, size_t{512}}) {
    const TDesc input_desc = device_desc({depth, 1, depth});
    const auto  result     = holonp_test::run_sync_factory(
        factory, std::vector<TDesc>{input_desc},
        std::vector<std::vector<std::byte>>{as_bytes(diagonal_covariance_input(depth))},
        settings(static_cast<int>(depth - 1), static_cast<int>(depth)));

    const auto output = as_floats(result.output_bytes[0]);
    ASSERT_EQ(output.size(), depth);
    EXPECT_NEAR(dot(output.data(), output.data(), output.size()), static_cast<float>(depth),
                5e-2f * static_cast<float>(depth));
  }
}

TEST_F(PcaExecuteTest, RecomputesEigenvectorsOnEveryExecution) {
  const TDesc input_desc = device_desc({2, 1, 2});
  const auto  inferred   = factory.infer(std::vector<TDesc>{input_desc}, settings(0, 2));

  curaii::CudaStream stream;
  auto task = factory.create(std::vector<TDesc>{input_desc}, settings(0, 2), {stream.get()});
  task->bind_logger(spdlog::default_logger());

  holonp_test::TensorTestBuffer input(input_desc);
  holonp_test::TensorTestBuffer output(inferred.output_descs[0]);

  input.upload(as_bytes(covariance_two_by_two_input()));
  (void)execute_once(*task, input, output, stream.get());

  input.upload(as_bytes(std::vector<float>{3.0f, 0.0f, 0.0f, 1.0f}));
  const auto updated = execute_once(*task, input, output, stream.get());
  ASSERT_EQ(updated.size(), 4);
  EXPECT_NEAR(dot(updated.data(), updated.data(), 2), 1.0f, 2e-2f);
  EXPECT_NEAR(dot(updated.data() + 2, updated.data() + 2, 2), 9.0f, 3e-2f);
}

TEST_F(PcaExecuteTest, CudaGraphReplaysCusolverFallbackWithCurrentData) {
  constexpr size_t depth      = 256;
  const TDesc      input_desc = device_desc({depth, 1, depth});
  const auto       inferred   = factory.infer(std::array{input_desc}, settings(depth - 1, depth));

  curaii::CudaStream stream;
  auto task = factory.create(std::array{input_desc}, settings(depth - 1, depth), {stream.get()});
  task->bind_logger(spdlog::default_logger());
  holonp_test::TensorTestBuffer input(input_desc);
  holonp_test::TensorTestBuffer output(inferred.output_descs[0]);

  input.upload(as_bytes(diagonal_covariance_input(depth)));
  (void)execute_once(*task, input, output, stream.get());

  input.upload(as_bytes(diagonal_covariance_input(depth, 2.0f)));
  const auto replayed = execute_once(*task, input, output, stream.get());
  EXPECT_NEAR(dot(replayed.data(), replayed.data(), replayed.size()), 4.0f * depth, 5e-2f * depth);
}

TEST_F(PcaExecuteTest, CudaGraphCachesRotatingInputAndOutputBuffers) {
  const TDesc input_desc = device_desc({2, 1, 2});
  const auto  inferred   = factory.infer(std::array{input_desc}, settings(0, 2));

  curaii::CudaStream stream;
  auto               task = factory.create(std::array{input_desc}, settings(0, 2), {stream.get()});
  task->bind_logger(spdlog::default_logger());
  holonp_test::TensorTestBuffer input_a(input_desc);
  holonp_test::TensorTestBuffer input_b(input_desc);
  holonp_test::TensorTestBuffer output_a(inferred.output_descs[0]);
  holonp_test::TensorTestBuffer output_b(inferred.output_descs[0]);

  input_a.upload(as_bytes(covariance_two_by_two_input()));
  input_b.upload(as_bytes(covariance_two_by_two_input(2.0f)));
  (void)execute_once(*task, input_a, output_a, stream.get());
  (void)execute_once(*task, input_b, output_b, stream.get());

  input_a.upload(as_bytes(std::vector<float>{3.0f, 0.0f, 0.0f, 1.0f}));
  input_b.upload(as_bytes(std::vector<float>{4.0f, 0.0f, 0.0f, 2.0f}));
  const auto replayed_a = execute_once(*task, input_a, output_a, stream.get());
  const auto replayed_b = execute_once(*task, input_b, output_b, stream.get());
  EXPECT_NEAR(dot(replayed_a.data() + 2, replayed_a.data() + 2, 2), 9.0f, 3e-2f);
  EXPECT_NEAR(dot(replayed_b.data() + 2, replayed_b.data() + 2, 2), 16.0f, 5e-2f);
}

TEST_F(PcaExecuteTest, QueuesOuterGraphsWithoutHostWaitForDxAndCusolverPaths) {
  for (const size_t depth : {size_t{2}, size_t{256}}) {
    const TDesc        input_desc = device_desc({depth, 1, depth});
    const auto         config     = settings(static_cast<int>(depth - 1), static_cast<int>(depth));
    const auto         inferred   = factory.infer(std::array{input_desc}, config);
    curaii::CudaStream stream;
    auto               task = factory.create(std::array{input_desc}, config, {stream.get()});
    task->bind_logger(spdlog::default_logger());
    holonp_test::TensorTestBuffer input(input_desc);
    holonp_test::TensorTestBuffer output(inferred.output_descs[0]);
    holonp_test::TensorTestBuffer next_input(input_desc);
    holonp_test::TensorTestBuffer next_output(inferred.output_descs[0]);
    input.upload(as_bytes(diagonal_covariance_input(depth)));
    next_input.upload(as_bytes(diagonal_covariance_input(depth, 2.0f)));
    std::array              inputs{input.view()};
    std::array              outputs{output.view()};
    std::atomic<bool>       cancelled{false};
    holoflow::core::SyncCtx ctx{inputs, outputs, &cancelled, nullptr, nullptr};

    std::array<cudaGraph_t, 2>     graphs{};
    std::array<cudaGraphExec_t, 2> executables{};
    for (size_t i = 0; i < graphs.size(); ++i) {
      if (i == 1) {
        inputs[0]  = next_input.view();
        outputs[0] = next_output.view();
      }
      graphs[i] = holotask::detail::capture_cuda_graph(
          stream.get(), [&] { EXPECT_EQ(task->execute(ctx), holoflow::core::OpResult::Ok); });
      CUDA_CHECK(cudaGraphInstantiateWithFlags(&executables[i], graphs[i], 0));
    }
    // Both variants share the task's workspace. Stream ordering must protect it without a
    // host barrier between launches, just as in a prequeued scheduler section.
    CUDA_CHECK(cudaGraphLaunch(executables[0], stream.get()));
    CUDA_CHECK(cudaGraphLaunch(executables[1], stream.get()));
    CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    const auto captured = as_floats(output.download());
    EXPECT_NEAR(dot(captured.data(), captured.data(), captured.size()), static_cast<float>(depth),
                5e-2f * depth);
    const auto next_captured = as_floats(next_output.download());
    EXPECT_NEAR(dot(next_captured.data(), next_captured.data(), next_captured.size()), 4.0f * depth,
                5e-2f * depth);
    for (size_t i = 0; i < graphs.size(); ++i) {
      CUDA_CHECK(cudaGraphExecDestroy(executables[i]));
      CUDA_CHECK(cudaGraphDestroy(graphs[i]));
    }
  }
}

TEST(PcaCaptureCleanup, PreservesFailureAndRestoresStreamAfterInvalidation) {
  const auto                    desc = device_desc({2});
  holonp_test::TensorTestBuffer buffer(desc);
  curaii::CudaStream            stream;
  for (const bool invalidate : {false, true}) {
    try {
      (void)holotask::detail::capture_cuda_graph(stream.get(), [&] {
        CUDA_CHECK(cudaMemsetAsync(buffer.view().data(), 0, desc.num_bytes(), stream.get()));
        if (invalidate)
          EXPECT_NE(cudaStreamSynchronize(stream.get()), cudaSuccess);
        throw std::runtime_error("injected capture failure");
      });
      FAIL() << "Capture should propagate the injected error";
    } catch (const std::runtime_error &error) {
      EXPECT_STREQ(error.what(), "injected capture failure");
    }
    cudaStreamCaptureStatus status{};
    CUDA_CHECK(cudaStreamIsCapturing(stream.get(), &status));
    EXPECT_EQ(status, cudaStreamCaptureStatusNone);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    CUDA_CHECK(cudaMemsetAsync(buffer.view().data(), 0, desc.num_bytes(), stream.get()));
    CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    EXPECT_EQ(as_floats(buffer.download()), (std::vector<float>{0.0F, 0.0F}));
  }
  // Exercise failure from EndCapture itself, rather than a thrown callback.
  EXPECT_THROW(
      (void)holotask::detail::capture_cuda_graph(
          stream.get(), [&] { EXPECT_NE(cudaStreamSynchronize(stream.get()), cudaSuccess); }),
      curaii::CudaError);
  cudaStreamCaptureStatus status{};
  CUDA_CHECK(cudaStreamIsCapturing(stream.get(), &status));
  EXPECT_EQ(status, cudaStreamCaptureStatusNone);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  CUDA_CHECK(cudaMemsetAsync(buffer.view().data(), 0, desc.num_bytes(), stream.get()));
  CUDA_CHECK(cudaStreamSynchronize(stream.get()));
  EXPECT_EQ(as_floats(buffer.download()), (std::vector<float>{0.0F, 0.0F}));
}

TEST_F(PcaExecuteTest, FallsBackOnDefaultStream) {
  constexpr size_t depth      = 256;
  const TDesc      input_desc = device_desc({depth, 1, depth});
  const auto       config     = settings(depth - 1, depth);
  const auto       inferred   = factory.infer(std::array{input_desc}, config);
  auto             task       = factory.create(std::array{input_desc}, config, {.stream = nullptr});
  task->bind_logger(spdlog::default_logger());
  holonp_test::TensorTestBuffer input(input_desc);
  holonp_test::TensorTestBuffer output(inferred.output_descs[0]);
  input.upload(as_bytes(diagonal_covariance_input(depth)));
  std::array              inputs{input.view()};
  std::array              outputs{output.view()};
  std::atomic<bool>       cancelled{false};
  holoflow::core::SyncCtx ctx{inputs, outputs, &cancelled, nullptr, nullptr};

  ASSERT_EQ(task->execute(ctx), holoflow::core::OpResult::Ok);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto direct = as_floats(output.download());
  EXPECT_NEAR(dot(direct.data(), direct.data(), direct.size()), static_cast<float>(depth),
              5e-2f * depth);
}

TEST_F(PcaExecuteTest, ReusesCompiledTaskWhenComponentSelectionChanges) {
  const std::vector<TDesc> input_descs = {device_desc({2, 1, 2})};
  const auto               selected    = factory.infer(input_descs, settings(1, 2));

  curaii::CudaStream stream;
  auto               task = factory.create(input_descs, settings(0, 2), {stream.get()});
  task->bind_logger(spdlog::default_logger());
  const auto *original_task = task.get();

  task = factory.update(std::move(task), input_descs, settings(1, 2), {stream.get()});
  ASSERT_EQ(task.get(), original_task);

  holonp_test::TensorTestBuffer input(input_descs[0]);
  holonp_test::TensorTestBuffer output(selected.output_descs[0]);
  input.upload(as_bytes(covariance_two_by_two_input()));

  const auto projected = execute_once(*task, input, output, stream.get());
  ASSERT_EQ(projected.size(), 2);
  EXPECT_NEAR(dot(projected.data(), projected.data(), projected.size()), 3.0f, 2e-2f);

  task = factory.update(std::move(task), input_descs, settings(0, 1), {stream.get()});
  EXPECT_EQ(task.get(), original_task);
  const auto reconfigured = execute_once(*task, input, output, stream.get());
  ASSERT_EQ(reconfigured.size(), 2);
  EXPECT_NEAR(dot(reconfigured.data(), reconfigured.data(), reconfigured.size()), 1.0f, 2e-2f);
}

TEST(EighUpdate, CompatibleSolverReplaysWithNewEigenvaluesAndEigenvectors) {
  using namespace holoflow::core;
  holotask::syncs::EighFactory factory;
  ASSERT_EQ(factory.execution_update_policy(), ExecutionUpdatePolicy::ExplicitInvalidation);
  const std::array              descs{device_desc({1, 2, 2})};
  const nlohmann::json          upper{{"uplo", "U"}};
  const auto                    inferred = factory.infer(descs, upper);
  curaii::CudaStream            stream;
  auto                          task = factory.create(descs, upper, {stream.get()});
  holonp_test::TensorTestBuffer input(descs[0]);
  holonp_test::TensorTestBuffer values(inferred.output_descs[0]);
  holonp_test::TensorTestBuffer vectors(inferred.output_descs[1]);
  std::array                    inputs{input.view()};
  std::array                    outputs{values.view(), vectors.view()};
  CudaGraphCtx                  ctx{inputs, outputs, stream.get(), nullptr};
  auto                          graph =
      holotask::detail::capture_cuda_graph(stream.get(), [&] { task->record_cuda_graph(ctx); });
  cudaGraphExec_t executable{};
  CUDA_CHECK(cudaGraphInstantiateWithFlags(&executable, graph, 0));
  CUDA_CHECK(cudaGraphDestroy(graph));

  // Reversing the diagonal swaps the eigenvector columns. Their signs are arbitrary.
  auto replay = [&](float x, float y, std::array<float, 4> expected_vectors) {
    input.upload(as_bytes<float>({x, 0, 0, y}));
    CUDA_CHECK(cudaGraphLaunch(executable, stream.get()));
    CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    const auto w = as_floats(values.download());
    const auto v = as_floats(vectors.download());
    ASSERT_EQ(w.size(), 2);
    ASSERT_EQ(v.size(), 4);
    EXPECT_NEAR(w[0], std::fmin(x, y), 1e-4f);
    EXPECT_NEAR(w[1], std::fmax(x, y), 1e-4f);
    for (size_t i = 0; i < v.size(); ++i)
      EXPECT_NEAR(std::abs(v[i]), expected_vectors[i], 1e-4f);
  };
  replay(1, 3, {1, 0, 0, 1});
  const auto           *original = task.get();
  ExecutionInvalidation invalidation;
  task = factory.update(std::move(task), descs, upper, {stream.get(), &invalidation});
  ASSERT_EQ(task.get(), original);
  ASSERT_FALSE(invalidation.invalidated);
  replay(6, 2, {0, 1, 1, 0});
  CUDA_CHECK(cudaGraphExecDestroy(executable));
}

TEST(EighUpdate, InvalidatesOnTriangleStreamShapeChangeOrFailure) {
  using namespace holoflow::core;
  holotask::syncs::EighFactory factory;
  curaii::CudaStream           stream, other;
  const std::array             descs{device_desc({2, 2})};
  const nlohmann::json         upper{{"uplo", "U"}};
  auto                         task = factory.create(descs, upper, {stream.get()});
  ExecutionInvalidation        triangle, binding, shape, failure;
  const auto                   lower = nlohmann::json::object();
  task = factory.update(std::move(task), descs, lower, {stream.get(), &triangle});
  EXPECT_TRUE(triangle.invalidated);
  task = factory.update(std::move(task), descs, lower, {other.get(), &binding});
  EXPECT_TRUE(binding.invalidated);
  task = factory.update(std::move(task), std::array{device_desc({2, 2, 2})}, lower,
                        {other.get(), &shape});
  EXPECT_TRUE(shape.invalidated);
  EXPECT_THROW(factory.update(std::move(task), descs, {{"uplo", "bad"}}, {other.get(), &failure}),
               std::invalid_argument);
  EXPECT_TRUE(failure.invalidated);
}

TEST(FusedMatmulUpdate, ReplaysGramAndProjectionWithChangedInputs) {
  using namespace holoflow::core;
  holotask::syncs::FusedMatmulFactory factory;
  ASSERT_EQ(factory.execution_update_policy(), ExecutionUpdatePolicy::ExplicitInvalidation);
  constexpr size_t     samples = 320 * 512;
  const std::array     gram_descs{device_desc({1, 32, samples}, DType::U8)};
  const std::array     projection_descs{device_desc({1, 1, 32}), gram_descs[0]};
  const nlohmann::json gram_settings{{"gram", true}}, projection_settings{{"gram", false}};
  curaii::CudaStream   stream;
  auto                 gram = factory.create(gram_descs, gram_settings, {stream.get()});
  auto projection           = factory.create(projection_descs, projection_settings, {stream.get()});
  holonp_test::TensorTestBuffer x(gram_descs[0]), weights(projection_descs[0]);
  holonp_test::TensorTestBuffer matrix(device_desc({1, 32, 32}));
  holonp_test::TensorTestBuffer result(device_desc({1, 1, samples}, DType::F16));
  std::array                    gram_inputs{x.view()};
  std::array                    gram_outputs{matrix.view()};
  std::array                    projection_inputs{weights.view(), x.view()};
  std::array                    projection_outputs{result.view()};
  CudaGraphCtx                  gram_ctx{gram_inputs, gram_outputs, stream.get(), nullptr};
  CudaGraphCtx    projection_ctx{projection_inputs, projection_outputs, stream.get(), nullptr};
  auto            graph = holotask::detail::capture_cuda_graph(stream.get(), [&] {
    gram->record_cuda_graph(gram_ctx);
    projection->record_cuda_graph(projection_ctx);
  });
  cudaGraphExec_t executable{};
  CUDA_CHECK(cudaGraphInstantiateWithFlags(&executable, graph, 0));
  CUDA_CHECK(cudaGraphDestroy(graph));
  ExecutionInvalidation invalidation{[&] { CUDA_CHECK_NT(cudaGraphExecDestroy(executable)); }};
  auto                  replay = [&](uint8_t value, float scale) {
    x.upload(std::vector<std::byte>(gram_descs[0].num_bytes(), std::byte{value}));
    std::vector<float> coefficients(32, 0.f);
    coefficients.back() = scale;
    weights.upload(as_bytes(coefficients));
    CUDA_CHECK(cudaGraphLaunch(executable, stream.get()));
    CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    // Both products are exactly representable for these small integer operands.
    const auto dot_product = static_cast<float>(samples * value * value);
    EXPECT_EQ(as_floats(matrix.download()), std::vector<float>(32 * 32, dot_product));
    EXPECT_EQ(result.download(),
              as_bytes(std::vector<__half>(samples, __float2half(scale * value))));
  };
  replay(2, 1);
  const auto *old_gram       = gram.get();
  const auto *old_projection = projection.get();
  gram = factory.update(std::move(gram), gram_descs, gram_settings, {stream.get(), &invalidation});
  projection = factory.update(std::move(projection), projection_descs, projection_settings,
                              {stream.get(), &invalidation});
  ASSERT_FALSE(invalidation.invalidated);
  ASSERT_EQ(gram.get(), old_gram);
  ASSERT_EQ(projection.get(), old_projection);
  replay(3, -2);
  invalidation.invalidate();
}

TEST(FusedMatmulUpdate, InvalidatesOnBatchModeLayoutStreamAndFailedUpdates) {
  using namespace holoflow::core;
  holotask::syncs::FusedMatmulFactory factory;
  curaii::CudaStream                  stream, other;
  const nlohmann::json                gram{{"gram", true}}, projection{{"gram", false}};
  std::array                          x{device_desc({1, 32, 320 * 512}, DType::U8)};
  auto                                task = factory.create(x, gram, {stream.get()});
  ExecutionInvalidation               batch, mode, strides, offset, binding, failure;
  x[0].shape[0] = 2;
  task          = factory.update(std::move(task), x, gram, {stream.get(), &batch});
  EXPECT_TRUE(batch.invalidated);
  std::array inputs{device_desc({2, 2, 32}), x[0]};
  task = factory.update(std::move(task), inputs, projection, {stream.get(), &mode});
  EXPECT_TRUE(mode.invalidated);
  inputs[0].strides = {4096, 4, 128};
  task              = factory.update(std::move(task), inputs, projection, {stream.get(), &strides});
  EXPECT_TRUE(strides.invalidated);
  inputs[0].offset = sizeof(float);
  task             = factory.update(std::move(task), inputs, projection, {stream.get(), &offset});
  EXPECT_TRUE(offset.invalidated);
  task = factory.update(std::move(task), inputs, projection, {other.get(), &binding});
  EXPECT_TRUE(binding.invalidated);
  EXPECT_THROW(factory.update(std::move(task), inputs, gram, {other.get(), &failure}),
               std::invalid_argument);
  EXPECT_TRUE(failure.invalidated);

  ExecutionInvalidation default_stream;
  task = factory.create(inputs, projection, {});
  task = factory.update(std::move(task), inputs, projection, {nullptr, &default_stream});
  EXPECT_TRUE(default_stream.invalidated);
}

TEST(PcaF16Production, BatchedU8InputProducesHalfProjections) {
  const TDesc            input_desc = device_desc({4, 32, 320, 512}, DType::U8);
  std::vector<std::byte> input(input_desc.num_bytes());
  std::mt19937           rng(42);
  for (auto &v : input)
    v = std::byte(rng() % 256);
  holotask::syncs::PcaFactory        factory;
  const holotask::syncs::PcaSettings config{0, 16, true, DType::F16};
  const auto                         result = holonp_test::run_sync_factory(
      factory, std::vector<TDesc>{input_desc}, std::vector<std::vector<std::byte>>{input}, config);
  ASSERT_EQ(result.output_bytes[0].size(), size_t(4 * 16 * 320 * 512 * 2));
  std::vector<__half> output(result.output_bytes[0].size() / 2);
  std::memcpy(output.data(), result.output_bytes[0].data(), result.output_bytes[0].size());
  EXPECT_TRUE(std::all_of(output.begin(), output.end(),
                          [](auto v) { return std::isfinite(__half2float(v)); }));
}
