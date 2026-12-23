// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "holoflow/core/cooperative_fusion.hh"
#include "holoflow/core/registry.hh"
#include "holoflow/runtime/graph_exec_types.hh"
#include <boost/graph/topological_sort.hpp>
#include <map>
#include <set>

namespace holoflow::runtime::cooperative {
using Graph  = holoflow::runtime::GraphPlan;
using Vertex = Graph::vertex_descriptor;
using Port   = std::pair<Vertex, int>;

struct Offer {
  std::vector<Vertex> nodes;
  std::vector<Port>   inputs;
  std::map<Port, int> bindings; // (member, original input port) -> replacement input
  std::map<Port, int> outputs;
  core::NodeSpec      replacement;
  std::string         rejection;
};

// Optional backend offers use the same boundary, conflict and cycle checks as host offers.
struct OfferProvider {
  virtual ~OfferProvider()                                 = default;
  virtual void propose_regions(const Graph &, std::span<const Vertex>,
                               std::vector<Offer> &) const = 0;
};

void discover_tiles(const Graph &, const core::Registry &, std::span<const Vertex>,
                    std::vector<Offer> &);

void prioritize_tiles(const Graph &, const core::Registry &, std::vector<Offer> &);

inline std::vector<Offer> discover(const Graph &graph, const core::Registry &registry) {
  const auto         &factory = registry.get_sync("CooperativeFusion");
  std::vector<Offer>  offers;
  std::vector<Vertex> order;
  boost::topological_sort(graph, std::back_inserter(order));
  std::reverse(order.begin(), order.end());
  std::map<Vertex, const core::fusion::Host *> hosts;
  std::set<Vertex>                             scalars;
  for (auto v : order) {
    const auto &node = graph[v];
    if (node.on_change || !node.infer.requires_semi_constant_inputs.empty() ||
        node.infer.constness == core::ConstInferenceState::Constant ||
        node.infer.input_descs.empty() || node.infer.input_descs.size() > 2 ||
        in_degree(v, graph) != node.infer.input_descs.size() ||
        node.infer.output_descs.size() != 1 || !registry.is_sync_registered(node.spec.kind))
      continue;
    const auto &f = registry.get_sync(node.spec.kind);
    if (auto host = dynamic_cast<const core::fusion::Host *>(&f))
      hosts[v] = host;
    if (f.pointwise(node.infer.input_descs, node.spec.settings))
      scalars.insert(v);
  }

  auto propose = [&](const std::vector<Vertex> &nodes, int anchor) {
    Offer offer{.nodes = nodes, .replacement = graph[nodes.back()].spec};
    auto &spec   = offer.replacement;
    spec.kind    = "CooperativeFusion";
    auto &recipe = spec.settings = nlohmann::json::object();
    recipe["anchor"]             = anchor;
    recipe["host"]               = anchor < 0 ? "cuda-map" : graph[nodes[anchor]].spec.kind;
    std::vector<int> exports;
    for (int i = 0; i < static_cast<int>(nodes.size()); ++i) {
      auto v = nodes[i];
      recipe["stages"].push_back(
          {{"kind", graph[v].spec.kind}, {"settings", graph[v].spec.settings}});
      recipe["absorbed"].push_back(graph[v].spec.name);
      for (int p = 0; p < static_cast<int>(graph[v].infer.input_descs.size()); ++p) {
        auto [begin, end] = in_edges(v, graph);
        auto edge = std::find_if(begin, end, [&](auto e) { return graph[e].spec.in_idx == p; });
        if (edge == end)
          return;
        auto producer = source(*edge, graph);
        Port value{producer, graph[*edge].spec.out_idx};
        if (p == 0 && i) {
          if (value != Port{nodes[i - 1], 0})
            return;
        } else {
          if (std::ranges::find(nodes, producer) != nodes.end())
            return;
          int port = static_cast<int>(offer.inputs.size());
          offer.inputs.push_back(value);
          offer.bindings[{v, p}] = port;
          if (p == 1)
            recipe["stages"].back()["side_port"] = port;
        }
      }
      // Published Python tensors have explicit sink edges in the finite graph.
      bool live = out_degree(v, graph) == 0;
      for (auto e : boost::make_iterator_range(out_edges(v, graph)))
        if (std::ranges::find(nodes, target(e, graph)) == nodes.end())
          live = true;
      if (live) {
        offer.outputs[{v, 0}] = static_cast<int>(exports.size());
        exports.push_back(i);
      }
    }
    recipe["exports"] = exports;
    std::vector<core::TDesc> inputs;
    for (auto [source, port] : offer.inputs)
      inputs.push_back(graph[source].infer.output_descs.at(port));
    try {
      auto inferred = factory.infer(inputs, recipe);
      for (const auto &[original, mapped] : offer.outputs)
        if (nlohmann::json(inferred.output_descs.at(mapped)) !=
            nlohmann::json(graph[original.first].infer.output_descs.at(original.second)))
          throw std::invalid_argument("Export descriptor mismatch");
    } catch (const std::invalid_argument &e) {
      offer.rejection = e.what();
    }
    offers.push_back(std::move(offer));
  };
  using Position = core::fusion::Host::Position;
  for (auto start : order) {
    const bool host_start = hosts.contains(start) && hosts.at(start)->position() != Position::Last;
    const bool reduce     = hosts.contains(start) && hosts.at(start)->supports_reduction_epilogue();
    if (!host_start && !reduce && !scalars.contains(start))
      continue;
    std::vector<Vertex> path{start};
    auto                visit = [&](auto &self, Vertex v, int anchor, bool binary) -> void {
      for (auto edge : boost::make_iterator_range(out_edges(v, graph))) {
        if (graph[edge].spec.in_idx != 0 || graph[edge].spec.out_idx != 0)
          continue;
        auto next = target(edge, graph);
        if (scalars.contains(next)) {
          bool side = graph[next].infer.input_descs.size() == 2;
          if (side && (anchor >= 0 || binary))
            continue;
          path.push_back(next);
          if ((anchor >= 0 || !(binary || side)) && (!reduce || host_start))
            propose(path, anchor);
          self(self, next, anchor, binary || side);
          path.pop_back();
        }
        if (anchor >= 0 && hosts.at(path[anchor])->supports_reduction_epilogue() &&
            hosts.contains(next) && dynamic_cast<const core::fusion::Reduction *>(hosts.at(next))) {
          path.push_back(next);
          propose(path, anchor);
          path.pop_back();
        }
        if (anchor < 0 && hosts.contains(next)) {
          auto pos = hosts.at(next)->position();
          if (pos == Position::First || (binary && pos != Position::Both))
            continue;
          path.push_back(next);
          int index = static_cast<int>(path.size()) - 1;
          propose(path, index);
          if (pos == Position::Both)
            self(self, next, index, binary);
          path.pop_back();
        }
      }
    };
    visit(visit, start, host_start || reduce ? 0 : -1, graph[start].infer.input_descs.size() == 2);
  }
  if (auto *provider = dynamic_cast<const OfferProvider *>(&factory))
    provider->propose_regions(graph, order, offers);
  discover_tiles(graph, registry, order, offers);
  std::map<Vertex, size_t> rank;
  for (size_t i = 0; i < order.size(); ++i)
    rank[order[i]] = i;
  std::stable_sort(offers.begin(), offers.end(), [&](const Offer &a, const Offer &b) {
    if (a.nodes.size() != b.nodes.size())
      return a.nodes.size() > b.nodes.size();
    if (a.nodes.front() != b.nodes.front())
      return rank.at(a.nodes.front()) < rank.at(b.nodes.front());
    return std::tie(a.replacement.settings.at("host"), a.nodes) <
           std::tie(b.replacement.settings.at("host"), b.nodes);
  });
  prioritize_tiles(graph, registry, offers);
  return offers;
}

// Validate the proposed physical interface independently of the host recipe.
inline bool matches_boundary(const Graph &graph, const Offer &offer) {
  if (offer.nodes.empty())
    return false;
  std::set<Vertex> members(offer.nodes.begin(), offer.nodes.end());
  std::set<Port>   required;
  for (auto v : members) {
    for (auto e : boost::make_iterator_range(in_edges(v, graph))) {
      auto from = source(e, graph);
      if (!members.contains(from)) {
        auto it = offer.bindings.find({v, graph[e].spec.in_idx});
        if (it == offer.bindings.end() || it->second < 0 ||
            size_t(it->second) >= offer.inputs.size() ||
            offer.inputs[it->second] != Port{from, graph[e].spec.out_idx})
          return false;
      }
    }
    for (auto e : boost::make_iterator_range(out_edges(v, graph)))
      if (!members.contains(target(e, graph)))
        required.emplace(v, graph[e].spec.out_idx);
    if (out_degree(v, graph) == 0)
      for (int p = 0; p < static_cast<int>(graph[v].infer.output_descs.size()); ++p)
        required.emplace(v, p);
  }
  std::set<int> ports;
  for (const auto &[value, index] : offer.outputs) {
    if (!required.erase(value) || index < 0 || index >= static_cast<int>(offer.outputs.size()) ||
        !ports.insert(index).second)
      return false;
  }
  return required.empty();
}

inline core::GraphSpec contract(const Graph &graph, const std::vector<const Offer *> &selected) {
  std::map<Vertex, const Offer *> owner;
  for (auto *offer : selected)
    for (auto v : offer->nodes)
      owner.emplace(v, offer);
  core::GraphSpec          result;
  std::map<Vertex, Vertex> mapped;
  for (auto v : boost::make_iterator_range(vertices(graph))) {
    if (!owner.contains(v))
      mapped[v] = add_vertex(graph[v].spec, result);
    else if (v == owner.at(v)->nodes.front()) {
      auto *offer = owner.at(v);
      auto  fused = add_vertex(offer->replacement, result);
      for (auto member : offer->nodes)
        mapped[member] = fused;
    }
  }
  std::set<Port> connected_inputs;
  for (auto e : boost::make_iterator_range(edges(graph))) {
    auto from = source(e, graph), to = target(e, graph);
    auto ports = graph[e].spec;
    if (mapped.at(from) == mapped.at(to))
      continue;
    if (owner.contains(from))
      ports.out_idx = owner.at(from)->outputs.at({from, ports.out_idx});
    if (owner.contains(to)) {
      ports.in_idx = owner.at(to)->bindings.at({to, ports.in_idx});
      if (!connected_inputs.emplace(mapped.at(to), ports.in_idx).second)
        continue;
    }
    add_edge(mapped.at(from), mapped.at(to), ports, result);
  }
  return result;
}

// Check the quotient directly, without copying recipes or tensor descriptors.
// GraphPlan has dense vertex indices. Use each group's first vertex as the
// representative, then link its members for Kahn's outgoing-edge walk.
inline bool acyclic_quotient(const Graph &graph, std::span<const Offer *const> selected) {
  if (selected.empty())
    return true;
  const auto          size = num_vertices(graph);
  std::vector<Vertex> owner(size), first(size, size), next(size);
  for (auto v : boost::make_iterator_range(vertices(graph)))
    owner[v] = v;
  for (auto *offer : selected)
    for (auto v : offer->nodes)
      owner[v] = offer->nodes.front();

  std::vector<Vertex> ready;
  std::vector<size_t> incoming(size, 0);
  // Parallel edges are counted on both passes. Deduplicating input bindings
  // changes their multiplicity but never the existence of a dependency.
  for (auto e : boost::make_iterator_range(edges(graph))) {
    auto from = owner[source(e, graph)], to = owner[target(e, graph)];
    if (from != to)
      ++incoming[to];
  }
  size_t remaining = 0;
  for (auto v : boost::make_iterator_range(vertices(graph))) {
    next[v]         = first[owner[v]];
    first[owner[v]] = v;
    if (v == owner[v]) {
      ++remaining;
      if (!incoming[v])
        ready.push_back(v);
    }
  }
  while (!ready.empty()) {
    auto group = ready.back();
    ready.pop_back();
    --remaining;
    for (auto v = first[group]; v != size; v = next[v])
      for (auto e : boost::make_iterator_range(out_edges(v, graph))) {
        auto to = owner[target(e, graph)];
        if (group != to && --incoming[to] == 0)
          ready.push_back(to);
      }
  }
  return remaining == 0;
}

// A provider may compare several priorities over the same immutable offers.
// Every order must pass the same boundary, conflict and quotient-DAG checks.
inline std::vector<const Offer *> select_ordered(const Graph &graph,
                                                 std::span<const Offer *const> priority) {
  auto greedy = [&](bool incremental) {
    std::vector<bool>          used(num_vertices(graph));
    std::vector<const Offer *> selected;
    for (auto *offer : priority) {
      if (!offer->rejection.empty() ||
          std::ranges::any_of(offer->nodes, [&](auto v) {
            return v >= used.size() || used[v] || graph[v].on_change ||
                   !graph[v].infer.requires_semi_constant_inputs.empty();
          }) || !matches_boundary(graph, *offer))
        continue;
      selected.push_back(offer);
      if (incremental && !acyclic_quotient(graph, selected)) {
        selected.pop_back();
        continue;
      }
      for (auto v : offer->nodes)
        used[v] = true;
    }
    return selected;
  };
  // In a source DAG every prefix cycle contains a contracted group. Later,
  // disjoint contractions cannot absorb that group, so the cycle survives.
  // Only a cyclic final cover needs replay with per-offer rejection.
  auto selected = greedy(false);
  if (!acyclic_quotient(graph, selected))
    return greedy(true);
  return selected;
}

inline std::vector<const Offer *> select(const Graph &graph, const std::vector<Offer> &offers) {
  std::vector<const Offer *> priority;
  priority.reserve(offers.size());
  for (const auto &offer : offers)
    priority.push_back(&offer);
  return select_ordered(graph, priority);
}

inline std::optional<core::GraphSpec> lower(const Graph &graph, const core::Registry &registry) {
  auto offers   = discover(graph, registry);
  auto selected = select(graph, offers);
  if (selected.empty())
    return {};
  return contract(graph, selected);
}
} // namespace holoflow::runtime::cooperative
