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

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

#include "holoflow/core/graph_spec.hh"
#include "holoflow/core/registry.hh"
#include "holoflow/core/tasks.hh"
#include "holoflow/core/tensor.hh"
#include "holoflow/runtime/compiler.hh"
#include "holoflow/runtime/graph_exec.hh"

namespace {

using holoflow::core::ConstInferenceState;
using holoflow::core::DType;
using holoflow::core::GraphSpec;
using holoflow::core::InferResult;
using holoflow::core::MemLoc;
using holoflow::core::NodeSpec;
using holoflow::core::OpResult;
using holoflow::core::TaskKind;
using holoflow::core::TDesc;

struct Counter {
  std::atomic<int> calls{0};
};

struct ConstTaskRaceGate {
  std::atomic<bool> first_chain_task_started{false};
  std::atomic<bool> wait_timed_out{false};
};

class CountingTask final : public holoflow::core::ISyncTask {
public:
  explicit CountingTask(std::shared_ptr<Counter>                           counter,
                        std::function<OpResult(holoflow::core::SyncCtx &)> on_execute = {})
      : counter_(std::move(counter)), on_execute_(std::move(on_execute)) {}

  OpResult execute(holoflow::core::SyncCtx &ctx) override {
    ++counter_->calls;
    if (!ctx.outputs.empty() && ctx.outputs[0].desc.mem_loc == MemLoc::Host) {
      auto *output = reinterpret_cast<float *>(ctx.outputs[0].data());
      output[0]    = 42.0F;
    }
    if (on_execute_) {
      return on_execute_(ctx);
    }
    return OpResult::Ok;
  }

private:
  std::shared_ptr<Counter>                           counter_;
  std::function<OpResult(holoflow::core::SyncCtx &)> on_execute_;
};

class TestFactory final : public holoflow::core::ISyncTaskFactory {
public:
  TestFactory(std::shared_ptr<Counter> counter, ConstInferenceState constness, size_t input_count,
              bool has_output, std::function<OpResult(holoflow::core::SyncCtx &)> on_execute = {},
              bool owned_output = false)
      : counter_(std::move(counter)), constness_(constness), input_count_(input_count),
        has_output_(has_output), on_execute_(std::move(on_execute)), owned_output_(owned_output) {}

  InferResult infer(std::span<const TDesc> inputs, const nlohmann::json &settings) const override {
    if (inputs.size() != input_count_) {
      throw std::invalid_argument("unexpected test task input count");
    }

    return InferResult{
        .input_descs        = std::vector<TDesc>(inputs.begin(), inputs.end()),
        .output_descs       = has_output_ ? std::vector<TDesc>{TDesc({1}, DType::F32, MemLoc::Host)}
                                          : std::vector<TDesc>{},
        .in_place           = {},
        .owned_inputs       = std::vector<bool>(inputs.size(), false),
        .owned_outputs      = has_output_ ? std::vector<bool>{owned_output_} : std::vector<bool>{},
        .kind               = TaskKind::Sync,
        .constness          = constness_,
        .supports_on_change = settings.contains("pure"),
        .requires_semi_constant_inputs =
            settings.contains("live")
                ? (inputs.size() == 2 ? std::vector<size_t>{0, 1} : std::vector<size_t>{0})
                : std::vector<size_t>{},
    };
  }

  std::unique_ptr<holoflow::core::ISyncTask>
  create(std::span<const TDesc>, const nlohmann::json &,
         const holoflow::core::SyncCreateCtx &) const override {
    return std::make_unique<CountingTask>(counter_, on_execute_);
  }

private:
  std::shared_ptr<Counter>                           counter_;
  ConstInferenceState                                constness_;
  size_t                                             input_count_;
  bool                                               has_output_;
  std::function<OpResult(holoflow::core::SyncCtx &)> on_execute_;
  bool                                               owned_output_;
};

class NoOpAsyncTask final : public holoflow::core::IAsyncTask {
public:
  OpResult try_push(holoflow::core::AsyncPushCtx &) override { return OpResult::Eof; }
  OpResult try_pop(holoflow::core::AsyncPopCtx &) override { return OpResult::Eof; }
};

class AsyncTestFactory final : public holoflow::core::IAsyncTaskFactory {
public:
  InferResult infer(std::span<const TDesc> inputs, const nlohmann::json &) const override {
    return InferResult{
        .input_descs   = std::vector<TDesc>(inputs.begin(), inputs.end()),
        .output_descs  = {TDesc({1}, DType::F32, MemLoc::Host)},
        .in_place      = {},
        .owned_inputs  = std::vector<bool>(inputs.size(), false),
        .owned_outputs = {false},
        .kind          = TaskKind::Async,
        .constness     = ConstInferenceState::Constant,
    };
  }

  std::unique_ptr<holoflow::core::IAsyncTask>
  create(std::span<const TDesc>, const nlohmann::json &,
         const holoflow::core::AsyncCreateCtx &) const override {
    return std::make_unique<NoOpAsyncTask>();
  }
};

TEST(ConstTasksTest, SemiConstantRunsPureDescendantsOncePerAdmittedRevision) {
  using holoflow::runtime::Scheduler;
  holoflow::core::Registry registry;
  auto                     calls   = std::make_shared<Counter>();
  auto                     packets = std::make_shared<Counter>();
  std::vector<float>       results;
  Scheduler               *running = nullptr;
  registry.register_sync(
      "double",
      std::make_unique<TestFactory>(calls, ConstInferenceState::Undefined, 1, true, [](auto &ctx) {
        *reinterpret_cast<float *>(ctx.outputs[0].data()) =
            2.F * *reinterpret_cast<float *>(ctx.inputs[0].data());
        return OpResult::Ok;
      }));
  registry.register_sync("read",
                         std::make_unique<TestFactory>(
                             packets, ConstInferenceState::Undefined, 1, false, [&](auto &ctx) {
                               results.push_back(*reinterpret_cast<float *>(ctx.inputs[0].data()));
                               if (results.size() == 1) {
                                 running->set_parameter("z", 8.F);
                                 running->set_parameter("z", 3.F);
                               } else if (results.size() == 2) {
                                 running->set_parameter("z", 4.F);
                               } else if (results.size() == 4) {
                                 running->set_parameter("z", 3.F);
                               }
                               return results.size() == 5 ? OpResult::Eof : OpResult::Ok;
                             }));

  GraphSpec  graph;
  const auto source = add_vertex(
      NodeSpec{"z",
               "semi_constant",
               {{"key", "z"}, {"initial", 3.F}, {"mem_loc", "Host"}, {"positive", true}}},
      graph);
  const auto pure = add_vertex(NodeSpec{"pure", "double", {{"live", true}, {"pure", true}}}, graph);
  const auto sink = add_vertex(NodeSpec{"sink", "read", {{"live", true}}}, graph);
  add_edge(source, pure, {0, 0}, graph);
  add_edge(pure, sink, {0, 0}, graph);
  holoflow::runtime::Compiler compiler(registry, {.dump_dot_on_failure = false});
  auto                        out = compiler.compile(graph);
  ASSERT_TRUE(out->graph[pure].on_change);
  EXPECT_FALSE(out->graph[pure].can_evaluate);
  EXPECT_EQ(calls->calls.load(), 0);
  Scheduler scheduler(out->graph, out->sections, out->resources);
  running = &scheduler;
  EXPECT_TRUE(scheduler.has_parameter("z"));
  EXPECT_THROW(scheduler.set_parameter("unknown", 1.F), std::invalid_argument);
  EXPECT_THROW(scheduler.set_parameter("z", 0.F), std::invalid_argument);
  EXPECT_THROW(scheduler.set_parameter("z", std::numeric_limits<float>::infinity()),
               std::invalid_argument);
  scheduler.start();
  scheduler.wait();
  EXPECT_EQ(calls->calls.load(), 3);
  EXPECT_EQ(results, (std::vector<float>{6.F, 6.F, 8.F, 8.F, 6.F}));
}

TEST(ConstTasksTest, SemiConstantRefreshesOnlyChangedInputsAndRejectsPartialEdits) {
  holoflow::core::Registry      registry;
  auto                          calls = std::make_shared<Counter>();
  std::vector<float>            results;
  holoflow::runtime::Scheduler *running = nullptr;
  registry.register_sync(
      "square",
      std::make_unique<TestFactory>(calls, ConstInferenceState::Undefined, 1, true, [](auto &ctx) {
        const auto x = *reinterpret_cast<float *>(ctx.inputs[0].data());
        *reinterpret_cast<float *>(ctx.outputs[0].data()) = x * x;
        return OpResult::Ok;
      }));
  registry.register_sync(
      "sum",
      std::make_unique<TestFactory>(
          std::make_shared<Counter>(), ConstInferenceState::Undefined, 2, false, [&](auto &ctx) {
            const auto squared = *reinterpret_cast<float *>(ctx.inputs[0].data());
            const auto bias    = *reinterpret_cast<uint16_t *>(ctx.inputs[1].data());
            results.push_back(squared + bias);
            if (results.size() == 1)
              running->set_parameter("bias", 1);
            else if (results.size() == 2)
              running->set_parameters({{"x", 4.F}, {"bias", 10}});
            else if (results.size() == 3)
              EXPECT_THROW(running->set_parameters({{"bias", 99}, {"x", 0.F}}),
                           std::invalid_argument);
            return results.size() == 4 ? OpResult::Eof : OpResult::Ok;
          }));
  GraphSpec graph;
  auto      x = add_vertex(
      NodeSpec{"x",
               "semi_constant",
               {{"key", "x"}, {"initial", 3.F}, {"mem_loc", "Host"}, {"positive", true}}},
      graph);
  auto bias =
      add_vertex(NodeSpec{"bias",
                          "semi_constant",
                          {{"key", "bias"}, {"initial", 0}, {"mem_loc", "Host"}, {"dtype", "U16"}}},
                 graph);
  auto square = add_vertex(NodeSpec{"square", "square", {{"live", true}, {"pure", true}}}, graph);
  auto sink   = add_vertex(NodeSpec{"sink", "sum", {{"live", true}}}, graph);
  add_edge(x, square, {0, 0}, graph);
  add_edge(square, sink, {0, 0}, graph);
  add_edge(bias, sink, {0, 1}, graph);
  holoflow::runtime::Compiler  compiler(registry, {.dump_dot_on_failure = false});
  auto                         out = compiler.compile(graph);
  holoflow::runtime::Scheduler scheduler(out->graph, out->sections, out->resources);
  running = &scheduler;
  EXPECT_TRUE(scheduler.has_parameter("bias"));
  EXPECT_THROW(scheduler.set_parameter("bias", -1), std::invalid_argument);
  EXPECT_THROW(scheduler.set_parameter("bias", 65536), std::invalid_argument);
  EXPECT_THROW(scheduler.set_parameter("bias", 1.5), std::invalid_argument);
  EXPECT_THROW(scheduler.set_parameter("bias", true), std::invalid_argument);
  EXPECT_THROW(scheduler.set_parameters({{"x", 8.0}, {"unknown", 1}}), std::invalid_argument);
  scheduler.start();
  scheduler.wait();
  EXPECT_EQ(calls->calls.load(), 2);
  EXPECT_EQ(results, (std::vector<float>{9.F, 10.F, 26.F, 26.F}));
}

TEST(ConstTasksTest, SemiConstantPreservesFullIntegerAndComplexPrecision) {
  holoflow::core::Registry registry;
  auto                     calls = std::make_shared<Counter>();
  registry.register_sync(
      "read",
      std::make_unique<TestFactory>(calls, ConstInferenceState::Undefined, 2, false, [](auto &ctx) {
        EXPECT_EQ(*reinterpret_cast<const uint32_t *>(ctx.inputs[0].data()), 4294967295U);
        const auto *pair = reinterpret_cast<const float *>(ctx.inputs[1].data());
        EXPECT_FLOAT_EQ(pair[0], -2.5F);
        EXPECT_FLOAT_EQ(pair[1], 3.75F);
        return OpResult::Eof;
      }));
  GraphSpec graph;
  auto      u =
      add_vertex(NodeSpec{"u",
                          "semi_constant",
                          {{"key", "u"}, {"initial", 0}, {"mem_loc", "Host"}, {"dtype", "U32"}}},
                 graph);
  auto c =
      add_vertex(NodeSpec{"c",
                          "semi_constant",
                          {{"key", "c"}, {"initial", 0}, {"mem_loc", "Host"}, {"dtype", "CF32"}}},
                 graph);
  auto sink = add_vertex(NodeSpec{"sink", "read", {{"live", true}}}, graph);
  add_edge(u, sink, {0, 0}, graph);
  add_edge(c, sink, {0, 1}, graph);
  holoflow::runtime::Compiler  compiler(registry, {.dump_dot_on_failure = false});
  auto                         out = compiler.compile(graph);
  holoflow::runtime::Scheduler scheduler(out->graph, out->sections, out->resources);
  scheduler.set_parameters({{"u", 4294967295U}, {"c", {-2.5, 3.75}}});
  scheduler.start();
  scheduler.wait();
  EXPECT_EQ(calls->calls.load(), 1);
}

TEST(ConstTasksTest, SemiConstantOnlyGraphPreparesOnceBeforeCompletion) {
  holoflow::core::Registry registry;
  auto                     calls    = std::make_shared<Counter>();
  float                    observed = 0.f;
  registry.register_sync(
      "pure",
      std::make_unique<TestFactory>(calls, ConstInferenceState::Undefined, 1, true, [&](auto &ctx) {
        observed = *reinterpret_cast<float *>(ctx.inputs[0].data());
        return OpResult::Ok;
      }));
  GraphSpec graph;
  auto      z = add_vertex(
      NodeSpec{"z", "semi_constant", {{"key", "z"}, {"initial", 3.F}, {"mem_loc", "Host"}}}, graph);
  auto output = add_vertex(NodeSpec{"pure", "pure", {{"live", true}, {"pure", true}}}, graph);
  add_edge(z, output, {0, 0}, graph);
  auto other = add_vertex(NodeSpec{"other", "pure", {{"live", true}, {"pure", true}}}, graph);
  add_edge(z, other, {0, 0}, graph);
  holoflow::runtime::Compiler  compiler(registry, {.dump_dot_on_failure = false});
  auto                         out = compiler.compile(graph);
  holoflow::runtime::Scheduler scheduler(out->graph, out->sections, out->resources);
  scheduler.set_parameter("z", 5.F);
  scheduler.start();
  scheduler.wait();
  EXPECT_EQ(calls->calls.load(), 2);
  EXPECT_EQ(observed, 5.F);
}

TEST(ConstTasksTest, CompilerPropagatesConstnessButKeepsSinkMutable) {
  auto                     counter = std::make_shared<Counter>();
  holoflow::core::Registry factories;
  factories.register_sync(
      "constant", std::make_unique<TestFactory>(counter, ConstInferenceState::Constant, 0, true));
  factories.register_sync(
      "transform", std::make_unique<TestFactory>(counter, ConstInferenceState::Undefined, 1, true));
  factories.register_sync(
      "sink", std::make_unique<TestFactory>(counter, ConstInferenceState::Undefined, 1, false));

  GraphSpec  graph;
  const auto source    = add_vertex(NodeSpec{"source", "constant", {}}, graph);
  const auto transform = add_vertex(NodeSpec{"transform", "transform", {}}, graph);
  const auto sink      = add_vertex(NodeSpec{"sink", "sink", {}}, graph);
  add_edge(source, transform, {0, 0}, graph);
  add_edge(transform, sink, {0, 0}, graph);

  holoflow::runtime::Compiler compiler(factories, {.dump_dot_on_failure = false});
  const auto                  output = compiler.compile(graph);

  EXPECT_EQ(output->graph[source].infer.constness, ConstInferenceState::Constant);
  EXPECT_EQ(output->graph[transform].infer.constness, ConstInferenceState::Constant);
  EXPECT_EQ(output->graph[sink].infer.constness, ConstInferenceState::Mutable);
}

TEST(ConstTasksTest, UnspecifiedSourceDefaultsMutableAndPreventsPropagation) {
  auto                     counter = std::make_shared<Counter>();
  holoflow::core::Registry factories;
  factories.register_sync(
      "constant", std::make_unique<TestFactory>(counter, ConstInferenceState::Constant, 0, true));
  factories.register_sync(
      "unspecified_source",
      std::make_unique<TestFactory>(counter, ConstInferenceState::Undefined, 0, true));
  factories.register_sync(
      "combine", std::make_unique<TestFactory>(counter, ConstInferenceState::Undefined, 2, true));

  GraphSpec  graph;
  const auto constant = add_vertex(NodeSpec{"constant", "constant", {}}, graph);
  const auto mutable_source =
      add_vertex(NodeSpec{"mutable_source", "unspecified_source", {}}, graph);
  const auto combine = add_vertex(NodeSpec{"combine", "combine", {}}, graph);
  add_edge(constant, combine, {0, 0}, graph);
  add_edge(mutable_source, combine, {0, 1}, graph);

  holoflow::runtime::Compiler compiler(factories, {.dump_dot_on_failure = false});
  const auto                  output = compiler.compile(graph);

  EXPECT_EQ(output->graph[constant].infer.constness, ConstInferenceState::Constant);
  EXPECT_EQ(output->graph[mutable_source].infer.constness, ConstInferenceState::Mutable);
  EXPECT_EQ(output->graph[combine].infer.constness, ConstInferenceState::Mutable);
}

TEST(ConstTasksTest, RejectsConstantTaskWithMutableInput) {
  auto                     counter = std::make_shared<Counter>();
  holoflow::core::Registry factories;
  factories.register_sync(
      "mutable", std::make_unique<TestFactory>(counter, ConstInferenceState::Mutable, 0, true));
  factories.register_sync(
      "constant", std::make_unique<TestFactory>(counter, ConstInferenceState::Constant, 1, true));

  GraphSpec  graph;
  const auto source   = add_vertex(NodeSpec{"mutable", "mutable", {}}, graph);
  const auto constant = add_vertex(NodeSpec{"constant", "constant", {}}, graph);
  add_edge(source, constant, {0, 0}, graph);

  holoflow::runtime::Compiler compiler(factories, {.dump_dot_on_failure = false});
  EXPECT_THROW((void)compiler.compile(graph), std::exception);
}

TEST(ConstTasksTest, AsyncTaskIsAlwaysMutable) {
  holoflow::core::Registry factories;
  factories.register_async("async", std::make_unique<AsyncTestFactory>());

  GraphSpec  graph;
  const auto async = add_vertex(NodeSpec{"async", "async", {}}, graph);

  holoflow::runtime::Compiler compiler(factories, {.dump_dot_on_failure = false});
  const auto                  output = compiler.compile(graph);

  EXPECT_EQ(output->graph[async].infer.constness, ConstInferenceState::Mutable);
}

TEST(ConstTasksTest, OwnedOutputIsNotClassifiedAsCachedConstant) {
  auto                     counter = std::make_shared<Counter>();
  holoflow::core::Registry factories;
  factories.register_sync(
      "owned_constant",
      std::make_unique<TestFactory>(counter, ConstInferenceState::Constant, 0, true,
                                    std::function<OpResult(holoflow::core::SyncCtx &)>{}, true));
  factories.register_sync(
      "transform", std::make_unique<TestFactory>(counter, ConstInferenceState::Undefined, 1, true));

  GraphSpec  graph;
  const auto source    = add_vertex(NodeSpec{"source", "owned_constant", {}}, graph);
  const auto transform = add_vertex(NodeSpec{"transform", "transform", {}}, graph);
  add_edge(source, transform, {0, 0}, graph);

  holoflow::runtime::Compiler compiler(factories, {.dump_dot_on_failure = false});
  const auto                  output = compiler.compile(graph);

  EXPECT_EQ(output->graph[source].infer.constness, ConstInferenceState::Mutable);
  EXPECT_EQ(output->graph[transform].infer.constness, ConstInferenceState::Mutable);
}

TEST(ConstTasksTest, SchedulerExecutesConstantOnlyGraphOnce) {
  auto                     counter = std::make_shared<Counter>();
  holoflow::core::Registry factories;
  factories.register_sync(
      "constant", std::make_unique<TestFactory>(counter, ConstInferenceState::Constant, 0, true));

  GraphSpec graph;
  add_vertex(NodeSpec{"constant", "constant", {}}, graph);

  holoflow::runtime::Compiler compiler(factories, {.dump_dot_on_failure = false});
  const auto                  output = compiler.compile(graph);

  ASSERT_EQ(output->sections.size(), 1);
  EXPECT_EQ(output->sections[0].const_sync_topo.size(), 1);
  EXPECT_TRUE(output->sections[0].sync_topo.empty());

  holoflow::runtime::Scheduler scheduler(output->graph, output->sections, output->resources);
  scheduler.start();
  scheduler.wait();

  EXPECT_EQ(counter->calls.load(), 1);

  // A completed constant result remains cached across restarts of this scheduler.
  scheduler.start();
  scheduler.wait();
  EXPECT_EQ(counter->calls.load(), 1);
}

TEST(ConstTasksTest, CompileEvaluatesOnlyRequestedPureDependenciesOnce) {
  class ScalarFactory final : public holoflow::core::ISyncTaskFactory {
  public:
    explicit ScalarFactory(std::shared_ptr<Counter> calls) : calls_(std::move(calls)) {}

    InferResult infer(std::span<const TDesc> inputs,
                      const nlohmann::json  &settings) const override {
      const bool sink = settings.contains("sink");
      return {.input_descs   = std::vector<TDesc>(inputs.begin(), inputs.end()),
              .output_descs  = sink ? std::vector<TDesc>{}
                                    : std::vector<TDesc>{TDesc({1}, DType::F32, MemLoc::Device)},
              .owned_inputs  = std::vector<bool>(inputs.size(), false),
              .owned_outputs = std::vector<bool>(sink ? 0 : 1, false),
              .kind          = TaskKind::Sync,
              .constness     = sink ? ConstInferenceState::Mutable : ConstInferenceState::Constant,
              .supports_constant_evaluation = !sink && !settings.contains("external"),
              .specialize_scalar_inputs     = sink};
    }

    std::unique_ptr<holoflow::core::ISyncTask>
    create(std::span<const TDesc>, const nlohmann::json &settings,
           const holoflow::core::SyncCreateCtx &ctx) const override {
      if (settings.contains("sink")) {
        EXPECT_EQ(ctx.constant_scalars.size(), 3);
        if (ctx.constant_scalars.size() == 3) {
          EXPECT_EQ(ctx.constant_scalars[0], 0.0F);
          EXPECT_FALSE(ctx.constant_scalars[1]);
          EXPECT_EQ(ctx.constant_scalars[2], 0.0F);
        }
        return std::make_unique<CountingTask>(calls_, [](auto &) { return OpResult::Eof; });
      }
      return std::make_unique<CountingTask>(calls_, [stream = ctx.stream](auto &execution) {
        EXPECT_EQ(cudaMemsetAsync(execution.outputs[0].data(), 0, sizeof(float), stream),
                  cudaSuccess);
        return OpResult::Ok;
      });
    }

  private:
    std::shared_ptr<Counter> calls_;
  };

  auto                     early = std::make_shared<Counter>();
  auto                     late  = std::make_shared<Counter>();
  holoflow::core::Registry factories;
  factories.register_sync("early", std::make_unique<ScalarFactory>(early));
  factories.register_sync("late", std::make_unique<ScalarFactory>(late));
  factories.register_sync("sink", std::make_unique<ScalarFactory>(std::make_shared<Counter>()));
  GraphSpec  graph;
  const auto source   = add_vertex(NodeSpec{"source", "early", {}}, graph);
  const auto shared   = add_vertex(NodeSpec{"shared", "early", {}}, graph);
  const auto external = add_vertex(NodeSpec{"external", "late", {{"external", true}}}, graph);
  const auto derived  = add_vertex(NodeSpec{"derived", "late", {}}, graph);
  const auto sink     = add_vertex(NodeSpec{"sink", "sink", {{"sink", true}}}, graph);
  add_edge(source, shared, {0, 0}, graph);
  add_edge(external, derived, {0, 0}, graph);
  add_edge(shared, sink, {0, 0}, graph);
  add_edge(derived, sink, {0, 1}, graph);
  add_edge(shared, sink, {0, 2}, graph);

  holoflow::runtime::Compiler compiler(factories, {.dump_dot_on_failure = false});
  const auto                  output = compiler.compile(graph);
  EXPECT_EQ(early->calls.load(), 2);
  EXPECT_EQ(late->calls.load(), 0);
  holoflow::runtime::Scheduler scheduler(output->graph, output->sections, output->resources);
  for (int i = 0; i < 2; ++i) {
    scheduler.start();
    scheduler.wait();
    EXPECT_EQ(early->calls.load(), 2);
    EXPECT_EQ(late->calls.load(), 2);
  }
}

TEST(ConstTasksTest, FinishesConstantInitializationAcrossSections) {
  constexpr auto wait_timeout = std::chrono::seconds{3};

  auto gate               = std::make_shared<ConstTaskRaceGate>();
  auto independent_calls  = std::make_shared<Counter>();
  auto chain_source_calls = std::make_shared<Counter>();
  auto chain_first_calls  = std::make_shared<Counter>();
  auto chain_last_calls   = std::make_shared<Counter>();

  auto wait_for = [gate, wait_timeout](const std::function<bool()> &condition) {
    const auto deadline = std::chrono::steady_clock::now() + wait_timeout;
    while (!condition() && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    if (!condition()) {
      gate->wait_timed_out.store(true);
    }
  };

  holoflow::core::Registry factories;
  factories.register_sync("independent_constant",
                          std::make_unique<TestFactory>(
                              independent_calls, ConstInferenceState::Constant, 0, true,
                              [wait_for, gate](holoflow::core::SyncCtx &) {
                                // Let the chained section reach its first task before this section
                                // finishes.
                                wait_for([&] { return gate->first_chain_task_started.load(); });
                                return OpResult::Ok;
                              }));
  factories.register_sync(
      "chain_source",
      std::make_unique<TestFactory>(chain_source_calls, ConstInferenceState::Constant, 0, true));
  factories.register_sync(
      "chain_first",
      std::make_unique<TestFactory>(chain_first_calls, ConstInferenceState::Undefined, 1, true,
                                    [gate](holoflow::core::SyncCtx &) {
                                      gate->first_chain_task_started.store(true);
                                      // Keep this section in initialization while the independent
                                      // section finishes.
                                      std::this_thread::sleep_for(std::chrono::milliseconds{50});
                                      return OpResult::Ok;
                                    }));
  factories.register_sync(
      "chain_last",
      std::make_unique<TestFactory>(chain_last_calls, ConstInferenceState::Undefined, 1, true));

  GraphSpec graph;
  add_vertex(NodeSpec{"independent", "independent_constant", {}}, graph);
  const auto source = add_vertex(NodeSpec{"chain-source", "chain_source", {}}, graph);
  const auto first  = add_vertex(NodeSpec{"chain-first", "chain_first", {}}, graph);
  const auto last   = add_vertex(NodeSpec{"chain-last", "chain_last", {}}, graph);
  add_edge(source, first, {0, 0}, graph);
  add_edge(first, last, {0, 0}, graph);

  holoflow::runtime::Compiler compiler(factories, {.dump_dot_on_failure = false});
  const auto                  output = compiler.compile(graph);

  ASSERT_EQ(output->sections.size(), 2);
  holoflow::runtime::Scheduler scheduler(output->graph, output->sections, output->resources);
  scheduler.start();
  scheduler.wait();

  EXPECT_FALSE(gate->wait_timed_out.load());
  EXPECT_EQ(independent_calls->calls.load(), 1);
  EXPECT_EQ(chain_source_calls->calls.load(), 1);
  EXPECT_EQ(chain_first_calls->calls.load(), 1);
  // The early stop must not prevent the rest of the other section's constants from initializing.
  EXPECT_EQ(chain_last_calls->calls.load(), 1);
}

TEST(ConstTasksTest, InitializesIndependentConstantSections) {
  auto                     calls_a = std::make_shared<Counter>();
  auto                     calls_b = std::make_shared<Counter>();
  auto                     calls_c = std::make_shared<Counter>();
  holoflow::core::Registry factories;
  factories.register_sync(
      "constant-a", std::make_unique<TestFactory>(calls_a, ConstInferenceState::Constant, 0, true));
  factories.register_sync(
      "constant-b", std::make_unique<TestFactory>(calls_b, ConstInferenceState::Constant, 0, true));
  factories.register_sync(
      "constant-c", std::make_unique<TestFactory>(calls_c, ConstInferenceState::Constant, 0, true));

  GraphSpec graph;
  add_vertex(NodeSpec{"a", "constant-a", {}}, graph);
  add_vertex(NodeSpec{"b", "constant-b", {}}, graph);
  add_vertex(NodeSpec{"c", "constant-c", {}}, graph);

  holoflow::runtime::Compiler compiler(factories, {.dump_dot_on_failure = false});
  const auto                  output = compiler.compile(graph);
  ASSERT_EQ(output->sections.size(), 3);

  holoflow::runtime::Scheduler scheduler(output->graph, output->sections, output->resources);
  scheduler.start();
  scheduler.wait();

  EXPECT_EQ(calls_a->calls.load(), 1);
  EXPECT_EQ(calls_b->calls.load(), 1);
  EXPECT_EQ(calls_c->calls.load(), 1);
}

TEST(ConstTasksTest, ReusesConstantResultWhileMutableWorkRepeats) {
  constexpr int iterations           = 3;
  auto          constant_calls       = std::make_shared<Counter>();
  auto          mutable_source_calls = std::make_shared<Counter>();
  auto          sink_calls           = std::make_shared<Counter>();

  holoflow::core::Registry factories;
  factories.register_sync("constant", std::make_unique<TestFactory>(
                                          constant_calls, ConstInferenceState::Constant, 0, true));
  factories.register_sync(
      "mutable",
      std::make_unique<TestFactory>(mutable_source_calls, ConstInferenceState::Mutable, 0, true));
  factories.register_sync(
      "sink", std::make_unique<TestFactory>(sink_calls, ConstInferenceState::Undefined, 1, false,
                                            [sink_calls, iterations](holoflow::core::SyncCtx &) {
                                              return sink_calls->calls.load() >= iterations
                                                         ? OpResult::Eof
                                                         : OpResult::Ok;
                                            }));

  GraphSpec graph;
  add_vertex(NodeSpec{"constant", "constant", {}}, graph);
  const auto mutable_source = add_vertex(NodeSpec{"mutable", "mutable", {}}, graph);
  const auto sink           = add_vertex(NodeSpec{"sink", "sink", {}}, graph);
  add_edge(mutable_source, sink, {0, 0}, graph);

  holoflow::runtime::Compiler compiler(factories, {.dump_dot_on_failure = false});
  const auto                  output = compiler.compile(graph);
  ASSERT_EQ(output->sections.size(), 2);
  holoflow::runtime::Scheduler scheduler(output->graph, output->sections, output->resources);
  scheduler.start();
  scheduler.wait();

  EXPECT_EQ(constant_calls->calls.load(), 1);
  EXPECT_EQ(mutable_source_calls->calls.load(), iterations);
  EXPECT_EQ(sink_calls->calls.load(), iterations);
}

} // namespace
