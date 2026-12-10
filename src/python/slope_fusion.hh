// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "slope_recipe.hh"
#include <algorithm>
#include <map>
#include <set>

namespace holoflow::python {
namespace slope {

class RecipeMatch {
public:
  RecipeMatch(const runtime::GraphPlan &graph, const Recipe &recipe, const core::TDesc &input)
      : graph_(graph), recipe_(recipe), input_desc_(input), bindings_(recipe.steps.size() + 1) {}

  bool match(size_t slot, Port port) {
    auto &bound = bindings_.at(slot);
    if (bound)
      return *bound == port;
    if (slot == 0) {
      if (!same_desc(input_desc_, desc(port)) || interior_.contains(port.first))
        return false;
      bound = port;
      return true;
    }

    const auto [vertex, output] = port;
    const auto &step            = recipe_.steps[slot - 1];
    const auto &node            = graph_[vertex].spec;
    if (output != 0 || step.kind != node.kind || step.settings != node.settings ||
        step.inputs.size() != in_degree(vertex, graph_) ||
        (bindings_[0] && bindings_[0]->first == vertex) || !interior_.insert(vertex).second)
      return false;
    bound = port;
    for (auto edge : boost::make_iterator_range(in_edges(vertex, graph_))) {
      const auto &spec = graph_[edge].spec;
      if (!match(step.inputs.at(spec.in_idx), {source(edge, graph_), spec.out_idx}))
        return false;
    }
    return true;
  }

  const core::TDesc &desc(Port port) const {
    return graph_[port.first].infer.output_descs.at(port.second);
  }

  std::optional<Port>     binding(size_t slot) const { return bindings_.at(slot); }
  const std::set<Vertex> &interior() const { return interior_; }

private:
  const runtime::GraphPlan        &graph_;
  const Recipe                    &recipe_;
  const core::TDesc               &input_desc_;
  std::vector<std::optional<Port>> bindings_;
  std::set<Vertex>                 interior_;
};

} // namespace slope

inline std::optional<core::GraphSpec> lower_slope_tasks(const runtime::GraphPlan &graph,
                                                        const core::Registry     &registry) {
  using namespace slope;
  struct Replacement {
    core::NodeSpec node;
    Port           input;
  };
  std::map<Vertex, Replacement> replacements;
  std::map<Vertex, Port>        output_redirects;
  std::set<Vertex>              removed;

  for (auto vertex : boost::make_iterator_range(vertices(graph))) {
    const auto &spec = graph[vertex].spec;
    if (spec.kind != "Reshape" || !spec.settings.contains(recipe_key))
      continue;

    // Metadata suggests a candidate. The complete recipe and all edges must still match.
    try {
      const auto &tag = spec.settings.at(recipe_key);
      if (tag.at("output") != 0)
        continue;
      const auto  kind       = tag.at("kind").get<std::string>();
      const auto  input_desc = tag.at("input_desc").get<core::TDesc>();
      const auto &params     = tag.at("params");
      const auto  recipe     = make_recipe(kind, input_desc, params);
      RecipeMatch match(graph, recipe, input_desc);
      if (!match.match(recipe.outputs.front(), {vertex, 0}) || !match.binding(0))
        continue;

      std::vector<Vertex> terminals{vertex};
      if (recipe.outputs.size() == 2) {
        const auto  maps_slot   = recipe.outputs[1];
        const auto &maps_step   = recipe.steps[maps_slot - 1];
        const auto  parent_slot = maps_step.inputs.front();
        auto        parent      = match.binding(parent_slot);
        // Multiple displacement batches are joined only on the diagnostic output branch.
        if (!parent && parent_slot > 0 && recipe.steps.at(parent_slot - 1).kind == "Concatenate") {
          const auto &join = recipe.steps[parent_slot - 1];
          if (const auto first = match.binding(join.inputs.front())) {
            for (auto edge : boost::make_iterator_range(out_edges(first->first, graph))) {
              const auto consumer = target(edge, graph);
              if (graph[consumer].spec.kind == join.kind && graph[edge].spec.in_idx == 0) {
                if (parent) {
                  parent.reset();
                  break;
                }
                parent = Port{consumer, 0};
              }
            }
          }
        }
        if (!parent)
          continue;
        std::optional<Vertex> maps;
        for (auto edge : boost::make_iterator_range(out_edges(parent->first, graph))) {
          const auto consumer = target(edge, graph);
          if (graph[consumer].spec.kind == maps_step.kind &&
              graph[consumer].spec.settings == maps_step.settings) {
            if (maps) {
              maps.reset();
              break;
            }
            maps = consumer;
          }
        }
        if (!maps || !match.match(maps_slot, {*maps, 0}))
          continue;
        terminals.push_back(*maps);
      }

      bool safe = true;
      for (auto inside : match.interior()) {
        if (removed.contains(inside) || replacements.contains(inside)) {
          safe = false;
          break;
        }
        if (std::ranges::find(terminals, inside) != terminals.end())
          continue;
        for (auto edge : boost::make_iterator_range(out_edges(inside, graph)))
          safe &= match.interior().contains(target(edge, graph));
      }
      if (!safe)
        continue;

      const std::string fused_kind = "Fused" + kind;
      const auto inferred = registry.get_sync(fused_kind).infer(std::span(&input_desc, 1), params);
      if (inferred.output_descs.size() != terminals.size())
        continue;
      for (size_t i = 0; i < terminals.size(); ++i)
        safe &= same_desc(inferred.output_descs[i], match.desc({terminals[i], 0}));
      if (!safe)
        continue;

      auto absorbed = Json::array();
      for (auto inside : match.interior()) {
        absorbed.push_back(graph[inside].spec.name);
        if (inside != vertex)
          removed.insert(inside);
      }
      if (terminals.size() == 2)
        output_redirects.emplace(terminals[1], Port{vertex, 1});
      auto settings        = params;
      settings["absorbed"] = std::move(absorbed);
      auto node            = spec;
      node.kind            = fused_kind;
      node.settings        = std::move(settings);
      replacements.emplace(vertex, Replacement{std::move(node), *match.binding(0)});
    } catch (const std::invalid_argument &) {
      // An unsupported recipe remains executable as ordinary operations.
    } catch (const Json::exception &) {
      // A graph loaded from JSON need not carry valid fusion metadata.
    }
  }

  if (replacements.empty())
    return {};
  core::GraphSpec                                      result;
  std::map<Vertex, core::GraphSpec::vertex_descriptor> mapped;
  for (auto vertex : boost::make_iterator_range(vertices(graph))) {
    if (removed.contains(vertex))
      continue;
    const auto replacement = replacements.find(vertex);
    mapped.emplace(vertex, add_vertex(replacement == replacements.end() ? graph[vertex].spec
                                                                        : replacement->second.node,
                                      result));
  }

  const auto connect = [&](Port from, Vertex to, int input) {
    if (const auto redirect = output_redirects.find(from.first); redirect != output_redirects.end())
      from = redirect->second;
    if (mapped.contains(from.first))
      add_edge(mapped.at(from.first), mapped.at(to), core::EdgeSpec{from.second, input}, result);
  };
  for (auto edge : boost::make_iterator_range(edges(graph))) {
    const auto to = target(edge, graph);
    if (!removed.contains(to) && !replacements.contains(to))
      connect({source(edge, graph), graph[edge].spec.out_idx}, to, graph[edge].spec.in_idx);
  }
  for (const auto &[vertex, replacement] : replacements)
    connect(replacement.input, vertex, 0);
  return result;
}

} // namespace holoflow::python
