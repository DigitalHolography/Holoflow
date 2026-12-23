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

#include <algorithm>
#include <array>
#include <boost/graph/adjacency_list.hpp>
#include <chrono>
#include <fstream>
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
#include "holoflow/runtime/cooperative_fusion.hh"
#include "holoflow/runtime/diagnostics.hh"
#include "holoflow/runtime/graph_exec.hh"

namespace {

using holoflow::core::DType;
using holoflow::core::GraphSpec;
using holoflow::core::InferResult;
using holoflow::core::MemLoc;
using holoflow::core::NodeSpec;
using holoflow::core::TaskKind;
using holoflow::core::TDesc;

class NoopTask final : public holoflow::core::ISyncTask {
public:
  holoflow::core::OpResult execute(holoflow::core::SyncCtx &) override {
    return holoflow::core::OpResult::Ok;
  }
};

class NoopAsyncTask final : public holoflow::core::IAsyncTask {
public:
  holoflow::core::OpResult try_push(holoflow::core::AsyncPushCtx &) override {
    return holoflow::core::OpResult::Ok;
  }
  holoflow::core::OpResult try_pop(holoflow::core::AsyncPopCtx &) override {
    return holoflow::core::OpResult::Ok;
  }
};

class AsyncFactory final : public holoflow::core::IAsyncTaskFactory {
public:
  explicit AsyncFactory(bool synchronizes_producer_stream)
      : synchronizes_producer_stream_(synchronizes_producer_stream) {}

  InferResult infer(std::span<const TDesc> inputs, const nlohmann::json &) const override {
    if (inputs.size() != 1) {
      throw std::invalid_argument("async task requires one input");
    }
    return {
        .input_descs                  = {inputs[0]},
        .output_descs                 = {inputs[0]},
        .in_place                     = {},
        .owned_inputs                 = {false},
        .owned_outputs                = {false},
        .kind                         = TaskKind::Async,
        .synchronizes_producer_stream = synchronizes_producer_stream_,
    };
  }

  std::unique_ptr<holoflow::core::IAsyncTask>
  create(std::span<const TDesc>, const nlohmann::json &,
         const holoflow::core::AsyncCreateCtx &) const override {
    return std::make_unique<NoopAsyncTask>();
  }

private:
  bool synchronizes_producer_stream_;
};

class SourceFactory final : public holoflow::core::ISyncTaskFactory {
public:
  InferResult infer(std::span<const TDesc> inputs, const nlohmann::json &) const override {
    if (!inputs.empty()) {
      throw std::invalid_argument("source has no inputs");
    }
    return {
        .input_descs   = {},
        .output_descs  = {TDesc({4}, DType::F32, MemLoc::Host)},
        .in_place      = {},
        .owned_inputs  = {},
        .owned_outputs = {false},
        .kind          = TaskKind::Sync,
    };
  }

  std::unique_ptr<holoflow::core::ISyncTask>
  create(std::span<const TDesc>, const nlohmann::json &,
         const holoflow::core::SyncCreateCtx &) const override {
    return std::make_unique<NoopTask>();
  }
};

class UnaryFactory final : public holoflow::core::ISyncTaskFactory {
public:
  mutable unsigned creations = 0;

  InferResult infer(std::span<const TDesc> inputs, const nlohmann::json &) const override {
    if (inputs.size() != 1) {
      throw std::invalid_argument("unary requires one input");
    }
    return {
        .input_descs   = {inputs[0]},
        .output_descs  = {inputs[0]},
        .in_place      = {},
        .owned_inputs  = {false},
        .owned_outputs = {false},
        .kind          = TaskKind::Sync,
    };
  }

  std::unique_ptr<holoflow::core::ISyncTask>
  create(std::span<const TDesc>, const nlohmann::json &,
         const holoflow::core::SyncCreateCtx &) const override {
    ++creations;
    return std::make_unique<NoopTask>();
  }
};

class SinkFactory final : public holoflow::core::ISyncTaskFactory {
public:
  InferResult infer(std::span<const TDesc> inputs, const nlohmann::json &) const override {
    if (inputs.size() != 1) {
      throw std::invalid_argument("sink requires one input");
    }
    return {
        .input_descs   = {inputs[0]},
        .output_descs  = {},
        .in_place      = {},
        .owned_inputs  = {false},
        .owned_outputs = {},
        .kind          = TaskKind::Sync,
    };
  }

  std::unique_ptr<holoflow::core::ISyncTask>
  create(std::span<const TDesc>, const nlohmann::json &,
         const holoflow::core::SyncCreateCtx &) const override {
    return std::make_unique<NoopTask>();
  }
};

holoflow::core::Registry registry() {
  holoflow::core::Registry value;
  value.register_sync("source", std::make_unique<SourceFactory>());
  value.register_sync("unary", std::make_unique<UnaryFactory>());
  value.register_sync("sink", std::make_unique<SinkFactory>());
  return value;
}

GraphSpec linear_graph() {
  GraphSpec  graph;
  const auto source = add_vertex(
      NodeSpec{.name = "source", .kind = "source", .settings = nlohmann::json::object()}, graph);
  const auto unary = add_vertex(
      NodeSpec{.name = "unary", .kind = "unary", .settings = nlohmann::json::object()}, graph);
  const auto sink = add_vertex(
      NodeSpec{.name = "sink", .kind = "sink", .settings = nlohmann::json::object()}, graph);
  add_edge(source, unary, holoflow::core::EdgeSpec{.out_idx = 0, .in_idx = 0}, graph);
  add_edge(unary, sink, holoflow::core::EdgeSpec{.out_idx = 0, .in_idx = 0}, graph);
  return graph;
}

} // namespace

TEST(CompilerTest, CompilesLinearGraphIntoTasksSectionsAndStorage) {
  auto                        factories = registry();
  holoflow::runtime::Compiler compiler(
      factories,
      {.dump_dot_on_failure = false, .verbose_tracing = false, .enable_profiling = false});

  const auto output = compiler.compile(linear_graph());

  ASSERT_NE(output, nullptr);
  EXPECT_EQ(num_vertices(output->graph), 3);
  EXPECT_EQ(num_edges(output->graph), 2);
  EXPECT_EQ(output->resources.tasks.size(), 3);
  EXPECT_FALSE(output->sections.empty());
  EXPECT_EQ(output->resources.tensor_descs.size(), 2);
}

TEST(CompilerTest, OpaqueFactoryOwnsDiagnosticLookingSettings) {
  using namespace holoflow::runtime;
  for (bool joint : {false, true}) {
    auto factories = registry();
    auto graph = linear_graph();
    graph[0].settings = {{"_value", "sensor"}, {"_origins", {2, "tag"}}};
    graph[1].settings = {{"_value", "input"}, {"_origins", {"one", "two"}},
                         {"_alternative", {{"members", {"actual", "inputs"}}}},
                         {"_display", {{"mode", 7}}}};
    Compiler::Config config{.dump_dot_on_failure = false, .verbose_tracing = false,
                            .enable_profiling = false};
    config.simplify_tasks = [&](const auto &, const auto &) {
      auto changed = graph;
      changed[1].settings["_value"] = "output";
      return std::optional<GraphSpec>{std::move(changed)};
    };
    config.lower_cooperative_tasks = [&](const GraphPlan &g, const auto &) {
      EXPECT_EQ(g[0].spec.settings, graph[0].settings);
      return std::optional<GraphSpec>{};
    };
    nlohmann::json report;
    if (joint) {
      config.selection.alternative = [&](const auto &, const auto &) {
        auto changed = graph;
        changed[1].settings["_alternative"]["members"] = {"other", "inputs"};
        return std::optional<GraphSpec>{std::move(changed)};
      };
      config.selection.cost = [&](const GraphPlan &g) {
        return PlanSelection::Cost{g[1].spec.settings.at("_value") == "output" ? 1u : 2u, 1};
      };
      config.selection.observe = [&](const auto &data) { report = data; };
    }
    Compiler compiler(factories, config);
    auto output = compiler.compile(graph);
    EXPECT_EQ(output->graph[0].spec.settings, graph[0].settings);
    graph[1].settings["_value"] = "output";
    EXPECT_EQ(output->graph[1].spec.settings, graph[1].settings);
    EXPECT_EQ(dynamic_cast<const UnaryFactory &>(factories.get_sync("unary")).creations, 1u);
    if (joint) {
      const auto &forms = report.at("forms");
      ASSERT_EQ(forms.size(), 3);
      EXPECT_NE(forms.at(0).at("id"), forms.at(1).at("id"));
      EXPECT_NE(forms.at(1).at("id"), forms.at(2).at("id"));
      EXPECT_NE(forms.at(0).at("id"), forms.at(2).at("id"));
    }
  }
}

TEST(CompilerTest, UnsupportedTrialsKeepValidatedSourceAndInstantiateOnce) {
  using namespace holoflow::runtime;
  for (std::string mode : {"kind", "descriptor", "fusion", "cost", "all", "winner",
                           "unchanged", "overflow"}) {
    SCOPED_TRACE(mode);
    auto factories = registry();
    Compiler::Config config{.dump_dot_on_failure = false, .verbose_tracing = false,
                            .enable_profiling = false};
    config.simplify_tasks = [&](const auto &, const auto &) -> std::optional<GraphSpec> {
      if (mode == "unchanged")
        return {};
      auto graph = linear_graph();
      graph[1].settings["trial"] = true;
      if (mode == "kind")
        graph[1].kind = "unknown";
      if (mode == "descriptor")
        clear_in_edges(1, graph);
      return graph;
    };
    unsigned calls = 0;
    config.lower_cooperative_tasks = [&](const GraphPlan &g, const auto &) {
      ++calls;
      if (mode == "all" || mode == "unchanged" ||
          (mode == "fusion" && g[1].spec.settings.contains("trial")))
        throw std::invalid_argument("unsupported fusion");
      return std::optional<GraphSpec>{};
    };
    config.selection.launch_bytes = mode == "overflow" ? 64 : 0;
    config.selection.cost = [&](const GraphPlan &g) {
      const auto trial = g[1].spec.settings.contains("trial");
      if (trial && mode == "overflow")
        return PlanSelection::Cost{1, std::numeric_limits<std::uint64_t>::max() / 64 + 1};
      if (trial && mode == "cost")
        throw std::invalid_argument("unsupported cost");
      return PlanSelection::Cost{trial ? 64u : 32u, 1};
    };
    nlohmann::json report;
    config.selection.observe = [&](const auto &data) { report = data; };
    Compiler compiler(factories, config);
    auto output = compiler.compile(linear_graph());
    const bool fallback = mode == "all" || mode == "unchanged";
    EXPECT_EQ(report.at("selected"), fallback ? "unfused" : "original");
    EXPECT_EQ(report.at("fusion_trials"), calls);
    if (mode == "unchanged")
      EXPECT_EQ(calls, 1u);
    if (fallback)
      EXPECT_EQ(report.at("forms"), nlohmann::json::array());
    if (mode == "overflow")
      EXPECT_EQ(report.at("forms").at(0).at("score"), std::numeric_limits<std::uint64_t>::max());
    else if (mode != "winner")
      EXPECT_TRUE(report.at("pruned").contains("heuristic"));
    EXPECT_FALSE(output->graph[1].spec.settings.contains("trial"));
    EXPECT_EQ(dynamic_cast<const UnaryFactory &>(factories.get_sync("unary")).creations, 1u);
    auto invalid = linear_graph();
    invalid[1].kind = "missing";
    EXPECT_THROW((void)compiler.compile(invalid), std::runtime_error);
  }
}

TEST(CompilerTest, FailedValidationSupersedesSelectionInReusedDirectory) {
  using namespace holoflow::runtime;
  auto factories = registry();
  auto directory = std::filesystem::temp_directory_path() /
                   ("holoflow-selection-" +
                    std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  ASSERT_TRUE(std::filesystem::create_directory(directory));
  {
    Compiler::Config config{.log_dir = directory, .dump_dot_on_failure = false,
                            .enable_profiling = false};
    config.simplify_tasks = config.lower_cooperative_tasks =
        [](const auto &, const auto &) { return std::optional<GraphSpec>{}; };
    config.selection.cost = [](const auto &) { return PlanSelection::Cost{32, 1}; };
    Compiler compiler(factories, config);
    auto read = [&] {
      flush_diagnostics();
      std::ifstream input(directory / "plan_selection.json");
      return nlohmann::json::parse(input);
    };
    EXPECT_NE(compiler.compile(linear_graph()), nullptr);
    EXPECT_EQ(read().at("selected"), "heuristic");
    for (bool source_available : {false, true}) {
      EXPECT_NE(compiler.compile(linear_graph()), nullptr);
      holoflow::runtime::detail::dump_stages_async(
          directory, linear_graph(), {{0, "Pixels"}, {1, "Projection"}}, {});
      holoflow::runtime::detail::precompile_failure(directory, source_available);
      auto report = read();
      EXPECT_EQ(report.at("status"), "failed");
      EXPECT_EQ(report.at("failure_pass"),
                source_available ? "Compiler configuration" : "Graph construction");
      EXPECT_FALSE(report.contains("selected"));
      std::ifstream stages(directory / "stages.dot");
      std::string dot((std::istreambuf_iterator<char>(stages)), {});
      EXPECT_NE(dot.find(source_available ? "Projection" : "Graph construction failed"),
                std::string::npos);
    }
    auto invalid = linear_graph();
    invalid[1].kind = "missing";
    EXPECT_THROW((void)compiler.compile(invalid), std::runtime_error);
    auto report = read();
    EXPECT_EQ(report.at("status"), "failed");
    EXPECT_FALSE(report.contains("selected"));
  }
  std::filesystem::remove_all(directory);
}

TEST(CompilerTest, DisjointOffersUseTheSamePrefixCycleDecisionsAsPhysicalContraction) {
  namespace cf = holoflow::runtime::cooperative;
  cf::Graph graph(6);
  const TDesc value({1}, DType::F32, MemLoc::Device);
  for (auto v : boost::make_iterator_range(vertices(graph)))
    graph[v].infer.output_descs = {value};
  for (auto v : {0, 2, 4})
    add_edge(v, v + 1, holoflow::runtime::EdgePlan{{0, 0}, value}, graph);
  // Two logical ports sharing a physical operand must not inflate indegree.
  add_edge(0, 1, holoflow::runtime::EdgePlan{{0, 1}, value}, graph);
  auto offer = [&](cf::Vertex x, cf::Vertex y) {
    cf::Offer result;
    result.nodes = {x, y};
    for (auto v : result.nodes) {
      result.outputs.emplace(cf::Port{v, 0}, static_cast<int>(result.outputs.size()));
      for (auto edge : boost::make_iterator_range(in_edges(v, graph))) {
        result.bindings.emplace(cf::Port{v, graph[edge].spec.in_idx}, 0);
        if (result.inputs.empty())
          result.inputs.emplace_back(source(edge, graph), 0);
      }
    }
    return result;
  };
  // A and B separately pass. Together they create A -> B -> A. Rejecting
  // B frees vertex 1 for the lower-priority C. A later C also conflicts with B.
  const auto a = offer(0, 3), b = offer(1, 2), c = offer(1, 4);
  const std::array<const cf::Offer *, 3> choices{&a, &b, &c};
  for (auto entry : choices)
    ASSERT_TRUE(cf::matches_boundary(graph, *entry));
  EXPECT_EQ(cf::select_ordered(graph, choices), (std::vector<const cf::Offer *>{&a, &c}));
  std::array order{0, 1, 2};
  do {
    std::vector<const cf::Offer *> priority, expected;
    std::array<bool, 6> used{};
    for (auto index : order) {
      auto *entry = choices[index];
      priority.push_back(entry);
      if (std::ranges::any_of(entry->nodes, [&](auto v) { return used[v]; }))
        continue;
      expected.push_back(entry);
      auto spec = cf::contract(graph, expected);
      std::vector<cf::Vertex> sorted;
      try {
        boost::topological_sort(spec, std::back_inserter(sorted));
        for (auto v : entry->nodes)
          used[v] = true;
      } catch (const boost::not_a_dag &) {
        expected.pop_back();
      }
    }
    EXPECT_EQ(cf::select_ordered(graph, priority), expected);
  } while (std::next_permutation(order.begin(), order.end()));
  graph[0].on_change = true;
  EXPECT_EQ(cf::select_ordered(graph, choices), (std::vector<const cf::Offer *>{&b}));
}

TEST(CompilerTest, StageOverviewPreservesFanOutAndSharedRegionOrigins) {
  GraphSpec graph;
  for (auto name : {"camera", "a", "b", "c", "readout"})
    add_vertex(NodeSpec{name, "unary", {}}, graph);
  add_edge(0, 1, holoflow::core::EdgeSpec{1, 0}, graph);
  add_edge(0, 2, holoflow::core::EdgeSpec{1, 1}, graph);
  add_edge(1, 2, holoflow::core::EdgeSpec{0, 0}, graph);
  add_edge(2, 3, holoflow::core::EdgeSpec{0, 0}, graph);
  add_edge(3, 4, holoflow::core::EdgeSpec{0, 0}, graph);
  auto dot = holoflow::runtime::detail::stages_dot(
      graph, {{0, "Input"}, {1, "Lens"}, {2, "Lens"}, {3, "Scale"}, {4, "Lens"}},
      {{"c", {"a", "b", "c"}}}, {{"c", "cuda-map"}});
  EXPECT_NE(dot.find("S1  Lens"), std::string::npos);
  EXPECT_NE(dot.find("S3  Lens"), std::string::npos);
  EXPECT_NE(dot.find("v0:1\" headlabel=\"v1:0"), std::string::npos);
  EXPECT_NE(dot.find("v0:1\" headlabel=\"v2:1"), std::string::npos);
  EXPECT_EQ(dot.find("v1 -> v1"), std::string::npos);
  EXPECT_NE(dot.find("Shared c  cuda-map  S1  S2"), std::string::npos);
  EXPECT_NE(dot.find("Shares c with S1"), std::string::npos);
  EXPECT_EQ(dot.find("cuda-map"), dot.rfind("cuda-map"));
  holoflow::core::GraphSpecDumpPreferences minimal;
  minimal.dump_node_name = false;
  minimal.dump_node_kind = false;
  auto hidden = holoflow::runtime::detail::stages_dot(
      graph, {{0, "Input"}, {1, "Lens"}, {2, "Lens"}, {3, "Scale"}, {4, "Lens"}},
      {{"c", {"a", "b", "c"}}}, {{"c", "cuda-map"}}, minimal);
  EXPECT_NE(hidden.find("S1  Lens"), std::string::npos);
  EXPECT_NE(hidden.find("2 operations, v1-v2"), std::string::npos);
  EXPECT_NE(hidden.find("Shared c  cuda-map  S1  S2"), std::string::npos);
  EXPECT_NE(hidden.find("Shares c with S1"), std::string::npos);
}

TEST(CompilerTest, OrdersSynchronizingAsyncProducerBeforeOrdinaryProducer) {
  auto factories = registry();
  factories.register_async("ordinary", std::make_unique<AsyncFactory>(false));
  factories.register_async("synchronizing", std::make_unique<AsyncFactory>(true));

  GraphSpec  graph;
  const auto source             = add_vertex(NodeSpec{"source", "source", {}}, graph);
  const auto ordinary           = add_vertex(NodeSpec{"ordinary", "ordinary", {}}, graph);
  const auto synchronizing      = add_vertex(NodeSpec{"synchronizing", "synchronizing", {}}, graph);
  const auto ordinary_sink      = add_vertex(NodeSpec{"ordinary-sink", "sink", {}}, graph);
  const auto synchronizing_sink = add_vertex(NodeSpec{"synchronizing-sink", "sink", {}}, graph);
  add_edge(source, ordinary, holoflow::core::EdgeSpec{0, 0}, graph);
  add_edge(source, synchronizing, holoflow::core::EdgeSpec{0, 0}, graph);
  add_edge(ordinary, ordinary_sink, holoflow::core::EdgeSpec{0, 0}, graph);
  add_edge(synchronizing, synchronizing_sink, holoflow::core::EdgeSpec{0, 0}, graph);

  holoflow::runtime::Compiler       compiler(factories, {.dump_dot_on_failure = false});
  const auto                        output         = compiler.compile(graph);
  const holoflow::runtime::Section *source_section = nullptr;
  for (const auto &section : output->sections) {
    if (std::find(section.sync_topo.begin(), section.sync_topo.end(), source) !=
        section.sync_topo.end()) {
      source_section = &section;
      break;
    }
  }

  ASSERT_NE(source_section, nullptr);
  ASSERT_EQ(source_section->async_prod.size(), 2);
  EXPECT_TRUE(source_section->has_synchronizing_async_producer);
  EXPECT_EQ(output->graph[source_section->async_prod[0]].spec.name, "synchronizing");
  EXPECT_EQ(output->graph[source_section->async_prod[1]].spec.name, "ordinary");
}

TEST(CompilerTest, RejectsUnknownFactory) {
  auto                        factories = registry();
  holoflow::runtime::Compiler compiler(factories, {.dump_dot_on_failure = false});
  GraphSpec                   graph;
  add_vertex(NodeSpec{.name = "bad", .kind = "missing", .settings = nlohmann::json::object()},
             graph);

  EXPECT_THROW((void)compiler.compile(graph), std::exception);
}

TEST(CompilerTest, RejectsCycles) {
  auto                        factories = registry();
  holoflow::runtime::Compiler compiler(factories, {.dump_dot_on_failure = false});
  auto                        graph = linear_graph();
  add_edge(2, 0, holoflow::core::EdgeSpec{.out_idx = 0, .in_idx = 0}, graph);

  EXPECT_THROW((void)compiler.compile(graph), std::exception);
}

TEST(CompilerTest, RejectsOutOfRangeTensorPorts) {
  auto                        factories = registry();
  holoflow::runtime::Compiler compiler(factories, {.dump_dot_on_failure = false});
  auto                        graph  = linear_graph();
  graph[*edges(graph).first].out_idx = 5;

  EXPECT_THROW((void)compiler.compile(graph), std::exception);
}

TEST(SchedulerTest, StartsStopsAndPublishesNodeMetrics) {
  auto                         factories = registry();
  holoflow::runtime::Compiler  compiler(factories, {.dump_dot_on_failure = false});
  auto                         output = compiler.compile(linear_graph());
  holoflow::runtime::Scheduler scheduler(output->graph, output->sections, output->resources,
                                         std::chrono::milliseconds{5});

  scheduler.start();
  EXPECT_TRUE(scheduler.is_running());
  std::this_thread::sleep_for(std::chrono::milliseconds{20});
  scheduler.request_stop();
  scheduler.wait();

  EXPECT_FALSE(scheduler.is_running());
  EXPECT_TRUE(scheduler.stop_requested());
  const auto metrics = scheduler.metrics();
  EXPECT_TRUE(metrics.contains("source"));
  EXPECT_TRUE(metrics.contains("unary"));
  EXPECT_TRUE(metrics.contains("sink"));
}
