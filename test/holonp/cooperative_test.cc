// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#include "holoflow/runtime/cooperative_fusion.hh"
#include "holonp/abs.hh"
#include "holonp/cooperative.hh"
#include "holonp/fft.hh"
#include "holonp/mean.hh"
#include "holonp/square.hh"
#include "holonp/window_ops.hh"
#include <gtest/gtest.h>

namespace {
namespace planner = holoflow::runtime::cooperative;
namespace core    = holoflow::core;

TEST(CooperativePlanner, PreservesProducerPortsAndEverySpectrumConsumer) {
  core::Registry registry;
  registry.register_sync("FFT", std::make_unique<holonp::FFTFactory>());
  registry.register_sync("Abs", std::make_unique<holonp::AbsFactory>());
  registry.register_sync("Square", std::make_unique<holonp::SquareFactory>());
  registry.register_sync("CooperativeFusion", std::make_unique<holonp::fusion::Factory>(registry));
  planner::Graph    graph(7);
  const core::TDesc complex({16, 8}, core::DType::CF32, core::MemLoc::Device);
  const core::TDesc real({16, 8}, core::DType::F32, core::MemLoc::Device);
  graph[0].spec.name          = "source";
  graph[0].infer.output_descs = {real, complex};
  graph[1].spec               = {"spectrum", "FFT", nlohmann::json::object()};
  graph[2].spec               = {"magnitude", "Abs", nlohmann::json::object()};
  graph[3].spec               = {"power", "Square", nlohmann::json::object()};
  for (int v = 1; v <= 3; ++v) {
    auto port  = v == 1 ? 1 : 0;
    auto input = graph[v - 1].infer.output_descs[port];
    graph[v].infer =
        registry.get_sync(graph[v].spec.kind).infer(std::span(&input, 1), graph[v].spec.settings);
    add_edge(v - 1, v, {.spec = {port, 0}}, graph);
  }
  for (int v = 4; v <= 6; ++v) {
    graph[v].spec.name = std::to_string(v);
    add_edge(v == 4 ? 3 : 1, v, {.spec = {0, 0}}, graph);
  }
  auto offers = planner::discover(graph, registry);
  auto chosen = planner::select(graph, offers);
  ASSERT_EQ(chosen.size(), 1u);
  auto offer = *chosen.front();
  EXPECT_EQ(offer.nodes, (std::vector<planner::Vertex>{1, 2, 3}));
  EXPECT_EQ(offer.inputs.at(0), (planner::Port{0, 1}));
  auto                       result = planner::contract(graph, chosen);
  std::map<std::string, int> ports;
  for (auto e : boost::make_iterator_range(edges(result)))
    ports[result[target(e, result)].name] = result[e].out_idx;
  EXPECT_EQ(ports, (std::map<std::string, int>{{"power", 1}, {"4", 1}, {"5", 0}, {"6", 0}}));
  offer.outputs.erase({1, 0});
  EXPECT_TRUE(planner::select(graph, {offer}).empty());

  // Contracting non-adjacent stages around an outside dependency would create a cycle.
  offer       = *chosen.front();
  offer.nodes = {1, 3};
  EXPECT_TRUE(planner::select(graph, {offer}).empty());

  for (int v = 0; v <= 3; ++v)
    graph[v].infer.constness = core::ConstInferenceState::Constant;
  EXPECT_TRUE(planner::discover(graph, registry).empty());
}

TEST(CooperativePlanner, TappedTemporalMeanFeedsBothConsumersFromOneMaterializedPort) {
  core::Registry registry;
  registry.register_sync("Mean", std::make_unique<holonp::MeanFactory>());
  registry.register_sync("Square", std::make_unique<holonp::SquareFactory>());
  registry.register_sync("Correlate1d", std::make_unique<holonp::Correlate1dFactory>());
  registry.register_sync("CooperativeFusion", std::make_unique<holonp::fusion::Factory>(registry));
  planner::Graph graph(10);
  graph[0].infer.output_descs = {{{16, 3, 7}, core::DType::F32, core::MemLoc::Device}};
  auto stage = [&](int v, int from, std::string name, std::string kind, nlohmann::json settings) {
    graph[v].spec  = {name, kind, settings};
    graph[v].infer = registry.get_sync(kind).infer(graph[from].infer.output_descs, settings);
    add_edge(from, v, {.spec = {0, 0}}, graph);
  };
  nlohmann::json mean = {{"axis", 0}, {"keepdims", false}};
  stage(1, 0, "first", "Mean", mean);
  stage(2, 0, "square", "Square", nlohmann::json::object());
  stage(3, 2, "second", "Mean", mean);
  nlohmann::json box = {{"weights", {1., 1., 1.}}, {"mode", "constant"}, {"axis", 0}};
  stage(4, 1, "vertical", "Correlate1d", box);
  box["axis"] = 1;
  stage(5, 4, "horizontal", "Correlate1d", box);
  for (auto [v, from] : {std::pair{6, 1}, {7, 1}, {8, 3}, {9, 5}}) {
    graph[v].spec.name = "sink" + std::to_string(v);
    add_edge(from, v, {.spec = {0, 0}}, graph);
  }
  auto offers   = planner::discover(graph, registry);
  auto selected = planner::select(graph, offers);
  ASSERT_EQ(selected.size(), 2u);
  auto                                 result = planner::contract(graph, selected);
  std::map<std::string, planner::Port> sinks;
  for (auto edge : boost::make_iterator_range(edges(result)))
    sinks[result[target(edge, result)].name] = {source(edge, result), result[edge].out_idx};
  EXPECT_EQ(sinks.at("sink6"), sinks.at("sink7"));
  EXPECT_EQ(sinks.at("sink6").first, sinks.at("sink8").first);
  EXPECT_NE(sinks.at("sink6").second, sinks.at("sink8").second);

  for (int v = 0; v <= 5; ++v)
    graph[v].infer.constness = core::ConstInferenceState::Constant;
  EXPECT_TRUE(planner::discover(graph, registry).empty());
}

TEST(CooperativePlanner, StridedSourceCannotEnterContiguousHost) {
  core::Registry registry;
  registry.register_sync("Square", std::make_unique<holonp::SquareFactory>());
  holonp::fusion::Factory factory(registry);
  nlohmann::json          stage  = {{"kind", "Square"}, {"settings", nlohmann::json::object()}};
  nlohmann::json          recipe = {{"anchor", -1}, {"exports", {1}}, {"stages", {stage, stage}}};
  core::TDesc input({12}, core::DType::F32, core::MemLoc::Device, core::TDesc::Strides{8});
  EXPECT_THROW((void)factory.infer(std::span(&input, 1), recipe), std::invalid_argument);
}
} // namespace
