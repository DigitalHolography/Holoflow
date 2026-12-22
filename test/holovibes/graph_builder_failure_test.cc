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

#include <memory>
#include <stdexcept>
#include <utility>

#include "holoflow/runtime/probes.hh"
#include "holotask/asyncs/batch_queue.hh"
#include "pipeline/graph_builder_tracer.hh"

namespace holovibes::pipeline {
namespace {

class TensorFactory : public holoflow::core::ISyncTaskFactory {
public:
  explicit TensorFactory(holoflow::core::TDesc output) : output_(std::move(output)) {}

  holoflow::core::InferResult infer(std::span<const holoflow::core::TDesc> inputs,
                                    const nlohmann::json &) const override {
    using namespace holoflow::core;
    return {.input_descs   = std::vector<TDesc>(inputs.begin(), inputs.end()),
            .output_descs  = {output_},
            .in_place      = {},
            .owned_inputs  = std::vector<bool>(inputs.size(), false),
            .owned_outputs = {false},
            .kind          = TaskKind::Sync};
  }

  std::unique_ptr<holoflow::core::ISyncTask>
  create(std::span<const holoflow::core::TDesc>, const nlohmann::json &,
         const holoflow::core::SyncCreateCtx &) const override {
    return nullptr;
  }

private:
  holoflow::core::TDesc output_;
};

class TestGraphBuilder : public GraphBuilderTracer {
public:
  using GraphBuilderTracer::failure_graph_dot;
  using GraphBuilderTracer::GraphBuilderTracer;

  nlohmann::json preview(size_t frames, size_t average, size_t discard, bool correction) {
    const auto source =
        make_source_sync_node("source", "Source", "Source", nlohmann::json::object()).at(0);
    const auto input = measure_input(source);
    const auto image = make_unary_async_node("preview", "BatchQueue", "BatchQueue", input,
                                             holotask::asyncs::BatchQueueSettings{64, 1, 1})
                           .at(0);
    measure_preview(image, frames, average, discard, correction);
    return holoflow::core::to_json(g_).at("nodes");
  }

  void build() {
    const auto source = make_source_sync_node("coefficients", "Coefficients", "Coefficients",
                                              nlohmann::json::object())
                            .at(0);
    const auto reshaped =
        make_unary_sync_node("reshape", "Reshape", "Reshape", source, nlohmann::json::object())
            .at(0);
    (void)make_unary_async_node("batch_queue", "BatchQueue", "BatchQueue", reshaped,
                                holotask::asyncs::BatchQueueSettings{2, 1, 1});
  }
};

TEST(GraphBuilderMetricsTest, CountsFramesAndMapsPreviewWindows) {
  holoflow::core::Registry registry;
  using namespace holoflow::core;
  registry.register_sync(
      "Source", std::make_unique<TensorFactory>(TDesc({32, 8, 8}, DType::U8, MemLoc::Host)));
  registry.register_async("BatchQueue", std::make_unique<holotask::asyncs::BatchQueueFactory>());
  holoflow::runtime::register_probes(registry);

  const auto raw = TestGraphBuilder(registry).preview(1, 1, 0, false);
  EXPECT_EQ(raw.at("source_0").at("type"), "Source");
  EXPECT_EQ(raw.at("ingress").at("type"), "LatencyStart");
  EXPECT_EQ(raw.at("input_fps").at("params").at("axis"), 0);
  EXPECT_TRUE(raw.at("output_fps").at("params").at("axis").is_null());
  EXPECT_EQ(raw.at("latency").at("params").at("source_node_id"), "ingress");
  EXPECT_EQ(raw.at("latency").at("params").at("window_frames"), 1);
  EXPECT_EQ(raw.at("latency").at("params").at("stride_frames"), 1);

  const auto check = [&](size_t discard, bool correction, size_t first, size_t window) {
    const auto  graph  = TestGraphBuilder(registry).preview(32, 32, discard, correction);
    const auto &params = graph.at("latency").at("params");
    EXPECT_EQ(params.at("first_frame"), first);
    EXPECT_EQ(params.at("window_frames"), window);
    EXPECT_EQ(params.at("stride_frames"), 32);
  };
  check(0, false, 0, 1024);
  check(31, true, 0, 2016);
  check(31, false, 512, 1024); // Zero phase, delayed packet only.
}

TEST(GraphBuilderMetricsTest, RetainsLongWindowsWithSingleFrameInputBatches) {
  using namespace holoflow::core;
  Registry registry;
  registry.register_sync(
      "Source", std::make_unique<TensorFactory>(TDesc({1, 8, 8}, DType::U8, MemLoc::Host)));
  registry.register_async("BatchQueue", std::make_unique<holotask::asyncs::BatchQueueFactory>());
  holoflow::runtime::register_probes(registry);

  const auto check = [&](size_t discard, bool correction, size_t required_batches) {
    const auto graph   = TestGraphBuilder(registry).preview(32, 300, discard, correction);
    const auto history = graph.at("ingress").at("params").at("history_batches").get<size_t>();
    EXPECT_GE(history, required_batches + 8192);
  };
  check(0, false, 9600);
  check(299, true, 19168);
  check(299, false, 14368); // 300 averaged + 149 delayed packets.
}

TEST(GraphBuilderFailureTest, ShowsRejectedTensorAtTheFailedNode) {
  holoflow::core::Registry registry;
  using holoflow::core::DType;
  using holoflow::core::MemLoc;
  using holoflow::core::TDesc;
  registry.register_sync("Coefficients",
                         std::make_unique<TensorFactory>(TDesc({1}, DType::F32, MemLoc::Host)));
  registry.register_sync(
      "Reshape", std::make_unique<TensorFactory>(TDesc({1, 1}, DType::F32, MemLoc::Host, {4, 1})));
  registry.register_async("BatchQueue", std::make_unique<holotask::asyncs::BatchQueueFactory>());

  TestGraphBuilder builder(registry);
  try {
    builder.build();
    FAIL() << "BatchQueue should reject the malformed tensor";
  } catch (const std::invalid_argument &e) {
    EXPECT_NE(std::string(e.what()).find("must be contiguous"), std::string::npos);
  }

  const auto dot = builder.failure_graph_dot({});
  EXPECT_NE(dot.find("Graph construction failed (partial graph)"), std::string::npos);
  EXPECT_NE(dot.find("v0 -> v1"), std::string::npos);
  EXPECT_NE(dot.find("v1 -> v2"), std::string::npos);
  EXPECT_NE(dot.find("batch_queue_2 (BatchQueue)"), std::string::npos);
  EXPECT_NE(dot.find("shape=[1,1], dtype=F32"), std::string::npos);
  EXPECT_NE(dot.find("byte strides=[4,1], contiguous byte strides=[4,4]"), std::string::npos);
  EXPECT_NE(dot.find("fillcolor=\"#ffe1e1\""), std::string::npos);
}

} // namespace
} // namespace holovibes::pipeline
