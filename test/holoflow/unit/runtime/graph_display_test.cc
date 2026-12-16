// Copyright 2026 Digital Holography Foundation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

#include <gtest/gtest.h>

#include <memory>

#include "holoflow/core/cooperative_fusion.hh"
#include "holoflow/runtime/compiler.hh"
#include "holoflow/runtime/graph_display.hh"
#include "support/math_tasks.hh"

TEST(CompiledGraphDisplayTest, RendersSyncAsyncEdgesSectionsAndResources) {
  auto                     state = std::make_shared<holoflow::test::MathState>();
  holoflow::core::Registry registry;
  registry.register_async("bridge", std::make_unique<holoflow::test::AsyncBridgeFactory>(state));

  holoflow::runtime::CompilerOutput output;
  holoflow::runtime::NodePlan       source{
      .spec     = {"source", "sync", {{"text", "quoted\"\nvalue"}}},
      .infer    = {{}, {}, {}, {}, {}, holoflow::core::TaskKind::Sync},
      .in_tids  = {},
      .out_tids = {0},
  };
  holoflow::runtime::NodePlan bridge{
      .spec     = {"bridge", "bridge", {}},
      .infer    = {{}, {}, {}, {}, {}, holoflow::core::TaskKind::Async},
      .in_tids  = {0},
      .out_tids = {1},
  };
  auto source_v = add_vertex(source, output.graph);
  auto bridge_v = add_vertex(bridge, output.graph);
  add_edge(source_v, bridge_v,
           holoflow::runtime::EdgePlan{
               {0, 0},
               holoflow::core::TDesc({4}, holoflow::core::DType::F32, holoflow::core::MemLoc::Host),
               0},
           output.graph);
  output.sections.push_back({.id              = 3,
                             .name            = "producer",
                             .stream          = nullptr,
                             .const_sync_topo = {source_v},
                             .async_cons      = {},
                             .async_prod      = {bridge_v}});
  output.resources.tensor_descs.emplace(
      0, holoflow::core::TDesc({4}, holoflow::core::DType::F32, holoflow::core::MemLoc::Host));
  output.resources.tid_to_sid.emplace(0, 9);

  const auto dot = holoflow::runtime::to_dot(output, {}, "holoflow_compiled");
  EXPECT_NE(dot.find("digraph holoflow_compiled"), std::string::npos);
  EXPECT_NE(dot.find("shape=invhouse"), std::string::npos);
  EXPECT_NE(dot.find("(bridge/Write)"), std::string::npos);
  EXPECT_NE(dot.find("(bridge/Read)"), std::string::npos);
  EXPECT_NE(dot.find("color=\"#0066cc\""), std::string::npos);
  EXPECT_NE(dot.find("tid:0"), std::string::npos);
  EXPECT_NE(dot.find("Section 3: producer"), std::string::npos);
  EXPECT_NE(dot.find("quoted"), std::string::npos);
  EXPECT_NE(dot.find("value"), std::string::npos);
  EXPECT_NE(dot.find("(sync)\\nConstant (runs once per scheduler)"), std::string::npos);
  EXPECT_EQ(dot.find("Constant (runs once per scheduler)"),
            dot.rfind("Constant (runs once per scheduler)"));
  EXPECT_NE(dot.find("fillcolor=\"#dcefdc\""), std::string::npos);

  const auto failure_dot =
      holoflow::runtime::to_dot(output, {}, "runtime_failure", "source", "test failure",
                                holoflow::runtime::GraphFailureKind::Runtime);
  EXPECT_NE(failure_dot.find("fillcolor=\"#ff9999\""), std::string::npos);
  EXPECT_EQ(failure_dot.find("fillcolor=\"#dcefdc\""), std::string::npos);
}

TEST(CompiledGraphDisplayTest, RoutesHostExportsAndRepeatedMapArgumentsInsideFusionClusters) {
  using namespace holoflow::runtime;
  CompilerOutput output;
  auto           node = [&](const char *name, const char *kind, nlohmann::json settings = {}) {
    return add_vertex(
        NodePlan{.spec = {name, kind, settings}, .infer = {.kind = holoflow::core::TaskKind::Sync}},
        output.graph);
  };
  const auto                  source = node("data", "input");
  const auto                  side   = node("weight", "constant");
  const auto                  host = node("fft", "CooperativeFusion", nlohmann::json::parse(R"({
    "absorbed":["scale","fft"], "anchor":1, "exports":[0,1], "value":1.234567,
    "stages":[{"kind":"multiply","side_port":1},{"kind":"transform","settings":{"axis":2}}]
  })"));
  const auto                  map  = node("sum", "CooperativeFusion", nlohmann::json::parse(R"({
    "absorbed":["square","sum"], "exports":[1],
    "stages":[{"kind":"multiply","args":[-1,-1]},{"kind":"add","args":[-2,0],"settings":[]}]
  })"));
  const holoflow::core::TDesc desc({4}, holoflow::core::DType::F32, holoflow::core::MemLoc::Host);
  add_edge(source, host, EdgePlan{{0, 0}, desc, 0}, output.graph);
  add_edge(side, host, EdgePlan{{0, 1}, desc, 1}, output.graph);
  add_edge(host, map, EdgePlan{{1, 0}, desc, 2}, output.graph);
  add_edge(host, map, EdgePlan{{0, 1}, desc, 3}, output.graph);
  output.graph[host].in_tids  = {0, 1};
  output.graph[host].out_tids = {3, 2};
  output.graph[map].in_tids   = {2, 3};
  output.graph[map].out_tids  = {4};
  output.resources.tid_to_sid.emplace(2, 8);
  output.sections.push_back({.id = 3, .sync_topo = {source, side, host, map}});

  const auto dot = to_dot(output);
  EXPECT_EQ(to_dot(*make_graph_compiled_dump_snapshot(output)), dot);
  EXPECT_LT(dot.find("subgraph cluster_section_3"), dot.find("subgraph cluster_fusion_v2"));
  EXPECT_NE(dot.find("subgraph cluster_fusion_v2"), std::string::npos);
  EXPECT_NE(dot.find("subgraph cluster_fusion_v3"), std::string::npos);
  EXPECT_NE(dot.find(R"(color="#b77912"; bgcolor="#fff8e6")"), std::string::npos);
  EXPECT_NE(
      dot.find(R"(v2_s0 [label="scale\n(multiply)\nIn: [0,1]\nOut: [3]\n", fillcolor="#ccffcc")"),
      std::string::npos);
  EXPECT_NE(
      dot.find(R"(v2_s1 [label="fft\n{\l  \"axis\": 2\l}\l\n(transform)\nIn: [3]\nOut: [2(s:8)])"),
      std::string::npos);
  EXPECT_NE(dot.find(R"(v3_s0 [label="square\n(multiply)\nIn: [2(s:8),2(s:8)]\nOut: [square])"),
            std::string::npos);
  EXPECT_NE(dot.find(R"(v3_s1 [label="sum\n[]\l\n(add)\nIn: [3,square]\nOut: [4])"),
            std::string::npos);
  EXPECT_NE(dot.find("v1 -> v2_s0 "), std::string::npos);
  EXPECT_NE(dot.find("v2_s0 -> v2_s1 "), std::string::npos);
  EXPECT_NE(dot.find("v2_s0 -> v3_s1 "), std::string::npos);
  EXPECT_NE(dot.find("v3_s0 -> v3_s1 "), std::string::npos);
  EXPECT_NE(dot.find(R"(v2_s1 -> v3_s0 [taillabel="1", headlabel="0"])"), std::string::npos);
  EXPECT_NE(dot.find(R"(v2_s1 -> v3_s0 [taillabel="1", headlabel="1"])"), std::string::npos);
  EXPECT_NE(dot.find("tid:2"), std::string::npos);
  EXPECT_EQ(dot.find("tid:2"), dot.rfind("tid:2"));

  GraphCompiledDumpPreferences prefs;
  prefs.layout                   = GraphCompiledDumpPreferences::Layout::Block;
  prefs.floating_point_precision = 2;
  const auto compact             = to_dot(output, prefs);
  EXPECT_EQ(compact.find("subgraph cluster_fusion_"), std::string::npos);
  EXPECT_NE(compact.find(R"("value":1.23})"), std::string::npos);
  prefs.dump_section_info = false;
  EXPECT_NE(to_dot(output, prefs).find("subgraph cluster_fusion_v3"), std::string::npos);
  prefs.dump_node_name        = false;
  prefs.dump_node_in_out_tids = false;
  const auto kinds            = to_dot(output, prefs);
  EXPECT_NE(kinds.find(R"(v3_s1 [label="[]\l\n(add)\n")"), std::string::npos);
  EXPECT_EQ(kinds.find("In: ["), std::string::npos);
  prefs.dump_node_settings = false;
  EXPECT_EQ(to_dot(output, prefs).find("absorbed"), std::string::npos);
  EXPECT_NE(to_dot(output, prefs).find("v2 -> v3 "), std::string::npos);

  output.graph[map].spec.settings["stages"][0]["args"][0] = -9;
  const auto partial                                      = to_dot(output);
  EXPECT_EQ(partial.find("subgraph cluster_fusion_v3"), std::string::npos);
  EXPECT_NE(partial.find("v2_s1 -> v3 "), std::string::npos);
}

TEST(CompiledGraphDisplayTest, UsesInstantiatedBackendForCompilerAnnotations) {
  using namespace holoflow::runtime;
  struct Fallback : holoflow::core::ITask, holoflow::core::fusion::ExecutionPath {
    std::string_view execution_path() const override { return "separate"; }
  };
  CompilerOutput output;
  auto           recipe = nlohmann::json::parse(R"({
    "absorbed":["scale"], "exports":[0], "stages":[{"kind":"multiply","args":[]}],
    "annotations":{
      "preferred":{"summary":"Estimate", "stages":["Load callback"]},
      "separate":{"summary":"Standalone", "stages":["Scale kernel"]}
    }
  })");
  auto           v      = add_vertex(NodePlan{.spec  = {"scale", "CooperativeFusion", recipe},
                                              .infer = {.kind = holoflow::core::TaskKind::Sync}},
                                     output.graph);
  output.sections.push_back({.id = 0, .sync_topo = {v}});
  EXPECT_EQ(to_dot(output).find("Backend:"), std::string::npos);
  output.resources.tasks["scale"] = std::make_unique<Fallback>();
  const auto snapshot             = make_graph_compiled_dump_snapshot(output);
  const auto dot                  = to_dot(output);
  EXPECT_NE(dot.find(R"(Backend: separate\nStandalone)"), std::string::npos);
  EXPECT_NE(dot.find(R"(fontcolor="#0b4982")"), std::string::npos);
  EXPECT_NE(dot.find(R"((multiply)\nExec: Scale kernel)"), std::string::npos);
  EXPECT_EQ(dot.find("Exec: Load callback"), std::string::npos);
  GraphCompiledDumpPreferences prefs;
  prefs.layout = GraphCompiledDumpPreferences::Layout::Block;
  EXPECT_NE(to_dot(output, prefs).find(R"(Backend: separate\nStandalone)"), std::string::npos);
  prefs.dump_node_settings = false;
  EXPECT_EQ(to_dot(output, prefs).find("Backend:"), std::string::npos);
  output.graph[v].spec.settings["annotations"]["separate"] = 42;
  EXPECT_NE(to_dot(output).find("Backend: separate"), std::string::npos);
  output.resources.tasks.clear();
  EXPECT_EQ(to_dot(*snapshot), dot);
}

TEST(CompiledGraphDisplayTest, RendersEmptyOutput) {
  holoflow::runtime::CompilerOutput output;
  // holoflow::core::Registry          registry;
  const auto dot = holoflow::runtime::to_dot(output, {}, "holoflow_compiled");
  EXPECT_NE(dot.find("// streams:"), std::string::npos);
  EXPECT_NE(dot.find("// tasks:"), std::string::npos);
  EXPECT_NE(dot.find("}\n"), std::string::npos);
}

TEST(CompiledGraphDisplayTest, HighlightsRuntimeFailureNodeAndContext) {
  holoflow::runtime::CompilerOutput output;
  holoflow::runtime::NodePlan       source{
      .spec     = {"source", "sync", {}},
      .infer    = {{}, {}, {}, {}, {}, holoflow::core::TaskKind::Sync},
      .in_tids  = {},
      .out_tids = {0},
  };
  holoflow::runtime::NodePlan failing_node{
      .spec     = {"failing_node", "sync", {}},
      .infer    = {{}, {}, {}, {}, {}, holoflow::core::TaskKind::Sync},
      .in_tids  = {0},
      .out_tids = {},
  };

  const auto source_v  = add_vertex(source, output.graph);
  const auto failing_v = add_vertex(failing_node, output.graph);
  add_edge(source_v, failing_v,
           holoflow::runtime::EdgePlan{
               {0, 0},
               holoflow::core::TDesc({4}, holoflow::core::DType::F32, holoflow::core::MemLoc::Host),
               0,
           },
           output.graph);

  const auto dot = holoflow::runtime::to_dot(
      output, {}, "runtime_failure", "failing_node",
      "Thread: Scheduler::run_section\nNode: failing_node\nError: test failure",
      holoflow::runtime::GraphFailureKind::Runtime);

  EXPECT_NE(dot.find("label=\"RUNTIME FAILURE\\nThread: Scheduler::run_section"),
            std::string::npos);
  EXPECT_NE(dot.find("label=\"failing_node\\n(sync)"), std::string::npos);
  EXPECT_NE(dot.find("fillcolor=\"#ccffcc\""), std::string::npos);
  EXPECT_NE(dot.find("fillcolor=\"#ff9999\""), std::string::npos);
  EXPECT_NE(dot.find("color=\"#cc0000\""), std::string::npos);
  EXPECT_NE(dot.find("Error: test failure"), std::string::npos);
}

TEST(CompiledGraphDisplayTest, UsesExplicitCompilationFailureKind) {
  holoflow::runtime::CompilerOutput output;
  const auto dot = holoflow::runtime::to_dot(output, {}, "compilation_failure", {},
                                             "Unexpected validation error",
                                             holoflow::runtime::GraphFailureKind::Compilation);

  EXPECT_NE(dot.find("COMPILATION FAILURE"), std::string::npos);
  EXPECT_NE(dot.find("Unexpected validation error"), std::string::npos);
  EXPECT_EQ(dot.find("RUNTIME FAILURE"), std::string::npos);
}

TEST(CompiledGraphDisplayTest, SnapshotMatchesEmptyAndPartialOutputAcrossPreferences) {
  holoflow::runtime::CompilerOutput output;
  auto empty = holoflow::runtime::make_graph_compiled_dump_snapshot(output);
  EXPECT_EQ(holoflow::runtime::to_dot(*empty), holoflow::runtime::to_dot(output));
  holoflow::runtime::NodePlan node{.spec  = {"source", "partial", {{"value", 1.23456789}}},
                                   .infer = {{}, {}, {}, {}, {}, holoflow::core::TaskKind::Sync}};
  auto                        vertex = add_vertex(node, output.graph);
  output.sections.push_back({.id        = 4,
                             .name      = "partial",
                             .stream    = reinterpret_cast<cudaStream_t>(uintptr_t{0x5678}),
                             .sync_topo = {vertex}});
  auto snapshot     = holoflow::runtime::make_graph_compiled_dump_snapshot(output);
  using Preferences = holoflow::runtime::GraphCompiledDumpPreferences;
  for (auto layout : {Preferences::Layout::Normal, Preferences::Layout::Stairs,
                      Preferences::Layout::Block, Preferences::Layout::Snake}) {
    for (bool details : {false, true}) {
      Preferences prefs;
      prefs.layout                   = layout;
      prefs.rankdir                  = Preferences::Rankdir::TopToBottom;
      prefs.floating_point_precision = 3;
      prefs.dump_section_stream_addr = details;
      prefs.dump_resource_info       = details;
      prefs.dump_node_settings       = details;
      EXPECT_EQ(holoflow::runtime::to_dot(*snapshot, prefs, "partial"),
                holoflow::runtime::to_dot(output, prefs, "partial"));
    }
  }
}

TEST(CompiledGraphDisplayTest, ShowsCudaGraphPreparationBySection) {
  using namespace holoflow::runtime;
  CompilerOutput output;
  output.sections.push_back({.id = 7, .name = "compute", .stream = nullptr});
  auto  graphs = std::make_unique<SectionCudaGraphs>();
  auto &report = graphs->diagnostics;
  output.resources.section_cuda_graphs.emplace(7, std::move(graphs));
  EXPECT_EQ(to_dot(output).find("CUDA graphs"), std::string::npos);

  report = {{"status", "planned"}, {"pruned_count", nullptr}};
  EXPECT_NE(to_dot(output).find("unknown planned"), std::string::npos);

  report             = {{"status", "planned"}, {"pruned_count", size_t{6}}};
  const auto planned = make_graph_compiled_dump_snapshot(output);
  EXPECT_NE(to_dot(*planned).find("CUDA graphs (planned): 6 planned"), std::string::npos);
  EXPECT_EQ(to_dot(*planned), to_dot(output));

  report = {
      {"status", "ready"}, {"variants", 6}, {"created", 2}, {"reused", 4}, {"node_count", 12}};
  EXPECT_NE(to_dot(output).find("6 installed, 2 created, 4 reused, 12 CUDA nodes"),
            std::string::npos);
  EXPECT_NE(to_dot(*planned).find("6 planned"), std::string::npos);

  report              = {{"status", "fallback"}, {"fallback_reason", "Task \"compute\" failed"}};
  const auto fallback = to_dot(output);
  EXPECT_NE(fallback.find("CUDA graphs (fallback): 0 installed"), std::string::npos);
  EXPECT_NE(fallback.find(R"(Task \"compute\" failed)"), std::string::npos);
  GraphCompiledDumpPreferences prefs;
  prefs.dump_section_info = false;
  EXPECT_EQ(to_dot(output, prefs).find("CUDA graphs"), std::string::npos);
}
