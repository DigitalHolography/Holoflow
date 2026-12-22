// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "holoflow/core/registry.hh"
#include "holoflow/runtime/graph_exec.hh"
#include "holoflow/runtime/latency.hh"
#include "holoflow/runtime/throughput.hh"
#include <set>

namespace holoflow::runtime {

inline void register_probes(core::Registry &registry) {
  registry.register_sync("Throughput", std::make_unique<ThroughputFactory>());
  registry.register_sync("LatencyStart", std::make_unique<LatencyMarkerFactory>());
  registry.register_sync("LatencyEnd", std::make_unique<LatencyMarkerFactory>());
}

inline std::map<std::string, ThroughputTask *> throughput_probes(const ExecResouces &resources) {
  std::map<std::string, ThroughputTask *> result;
  for (const auto &[id, task] : resources.tasks)
    if (auto *probe = dynamic_cast<ThroughputTask *>(task.get()))
      result.emplace(id, probe);
  return result;
}

struct LatencyMarkers {
  using Vertex = GraphPlan::vertex_descriptor;
  Vertex start, end;

  static std::optional<LatencyMarkers> find(const GraphPlan &graph) {
    std::optional<Vertex> ingress, egress;
    for (auto v : boost::make_iterator_range(vertices(graph))) {
      const auto &kind = graph[v].spec.kind;
      if (kind != "LatencyStart" && kind != "LatencyEnd")
        continue;
      auto &marker = kind == "LatencyStart" ? ingress : egress;
      if (marker)
        throw std::invalid_argument("Only one latency probe pair is supported");
      marker = v;
    }
    if (!ingress && !egress)
      return std::nullopt;
    if (!ingress || !egress)
      throw std::invalid_argument("Latency requires both a start and an end probe");
    if (graph[*egress].spec.settings.at("source_node_id") != graph[*ingress].spec.name)
      throw std::invalid_argument("Latency source_node_id must identify the start probe");
    return LatencyMarkers{*ingress, *egress};
  }

  // The caller validates its source and sink. An already published queue can be
  // observed immediately, while device work in the same section needs its barrier.
  std::shared_ptr<LatencyMeasurement> observe(const GraphPlan &graph, Scheduler &scheduler,
                                              bool after_barrier) const {
    std::set<Vertex>    upstream;
    std::vector<Vertex> pending{end};
    while (!pending.empty()) {
      const auto v = pending.back();
      pending.pop_back();
      if (upstream.insert(v).second)
        for (auto e : boost::make_iterator_range(in_edges(v, graph)))
          pending.push_back(source(e, graph));
    }
    if (!upstream.contains(start))
      throw std::invalid_argument("Latency end must depend on the start probe");
    const auto &settings = graph[end].spec.settings;
    auto        probe    = std::make_shared<LatencyMeasurement>(
        graph[end].spec.name, graph[start].infer.input_descs.at(0).shape.at(0),
        setting(graph[start].spec.settings, "history_batches", 1,
                std::numeric_limits<size_t>::max()),
        setting(settings, "first_frame", 0), setting(settings, "window_frames", 1),
        setting(settings, "stride_frames", 1),
        static_cast<int>(setting(settings, "interval_ms", 1, std::numeric_limits<int>::max())));
    scheduler.observe_sync_node(start, false, [probe](auto now) { probe->input(now); });
    scheduler.observe_sync_node(end, after_barrier, [probe](auto now) { probe->output(now); });
    return probe;
  }

private:
  static uint64_t setting(const nlohmann::json &settings, const char *key, uint64_t minimum,
                          uint64_t maximum = std::numeric_limits<uint64_t>::max()) {
    const auto &value = settings.at(key);
    if (!value.is_number_integer() || (!value.is_number_unsigned() && value.get<int64_t>() < 0))
      throw std::invalid_argument(std::string("Invalid latency setting: ") + key);
    const auto result = value.get<uint64_t>();
    if (result < minimum || result > maximum)
      throw std::invalid_argument(std::string("Invalid latency setting: ") + key);
    return result;
  }
};

} // namespace holoflow::runtime
