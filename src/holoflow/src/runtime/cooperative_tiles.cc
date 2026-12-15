// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#include "holoflow/runtime/cooperative_fusion.hh"
#include <cuda_runtime_api.h>

namespace holoflow::runtime::cooperative {
namespace {
using Region = std::map<Vertex, std::string>;

struct Stage {
  std::vector<Port>                              args;
  bool                                           scalar{};
  std::optional<core::fusion::AdditiveReduction> reduction;
  std::optional<core::fusion::BoxFootprint>      box;
};

bool temporal(const Stage &s, const core::TDesc &input) {
  return s.reduction && input.rank() == 3 && !s.reduction->keepdims &&
         (s.reduction->axes == std::vector<int>{0} || s.reduction->axes == std::vector<int>{-3});
}

bool image_wide(const Stage &s, const core::TDesc &input) {
  if (!s.reduction || input.rank() != 2)
    return false;
  std::set<int> axes;
  for (int a : s.reduction->axes)
    axes.insert(a < 0 ? a + 2 : a);
  return axes.empty() || axes == std::set<int>{0, 1};
}

struct Box {
  Vertex vertical, horizontal;
  Port   input;
};
} // namespace

void discover_tiles(const Graph &g, const core::Registry &registry, std::span<const Vertex> order,
                    std::vector<Offer> &offers) {
  std::vector<Stage>  stages(num_vertices(g));
  std::vector<Box>    boxes;
  std::vector<Vertex> reductions;
  for (auto v : order) {
    auto       &s = stages[v];
    const auto &n = g[v];
    if (n.infer.constness == core::ConstInferenceState::Constant ||
        !registry.is_sync_registered(n.spec.kind) || n.infer.output_descs.size() != 1 ||
        n.infer.input_descs.empty() || in_degree(v, g) != n.infer.input_descs.size())
      continue;
    s.args.resize(in_degree(v, g));
    for (auto edge : boost::make_iterator_range(in_edges(v, g)))
      s.args.at(g[edge].spec.in_idx) = {source(edge, g), g[edge].spec.out_idx};
    const auto &f = registry.get_sync(n.spec.kind);
    s.scalar      = f.pointwise(n.infer.input_descs, n.spec.settings).has_value();
    if (auto *r = dynamic_cast<const core::fusion::Reduction *>(&f)) {
      s.reduction = r->reduction(n.spec.settings);
      if (temporal(s, n.infer.input_descs.front()))
        reductions.push_back(v);
    }
    if (auto *b = dynamic_cast<const core::fusion::Stencil *>(&f))
      s.box = b->footprint(n.infer.input_descs, n.spec.settings);
    if (!s.box || s.box->axis != 1)
      continue;
    auto  vertical = s.args[0].first;
    auto &up       = stages[vertical];
    if (up.box && up.box->axis == 0 && up.box->symmetric == s.box->symmetric)
      boxes.push_back({vertical, v, up.args.front()});
  }

  std::set<Region> seen;
  auto             propose = [&](const Region &region) {
    if (region.size() < 2 || !seen.insert(region).second)
      return;
    Offer offer;
    auto &spec   = offer.replacement;
    auto &recipe = spec.settings = nlohmann::json::object();
    recipe["host"]               = "tile";
    std::map<Vertex, int> ids;
    for (auto v : order) {
      if (!region.contains(v))
        continue;
      const int i = static_cast<int>(offer.nodes.size());
      ids[v]      = i;
      offer.nodes.push_back(v);
      auto args = nlohmann::json::array();
      for (int p = 0; p < static_cast<int>(stages[v].args.size()); ++p) {
        auto src = stages[v].args[p];
        if (ids.contains(src.first)) {
          args.push_back(ids.at(src.first));
        } else {
          auto it   = std::ranges::find(offer.inputs, src);
          int  port = static_cast<int>(it - offer.inputs.begin());
          if (it == offer.inputs.end())
            offer.inputs.push_back(src);
          offer.bindings[{v, p}] = port;
          args.push_back(-1 - port);
        }
      }
      recipe["stages"].push_back({{"kind", g[v].spec.kind},
                                  {"settings", g[v].spec.settings},
                                  {"phase", region.at(v)},
                                  {"args", args}});
      recipe["absorbed"].push_back(g[v].spec.name);
      bool live = out_degree(v, g) == 0;
      for (auto edge : boost::make_iterator_range(out_edges(v, g)))
        live |= !region.contains(target(edge, g));
      if (live) {
        offer.outputs[{v, 0}] = static_cast<int>(offer.outputs.size());
        recipe["exports"].push_back(i);
      }
    }
    spec.debug = g[offer.nodes.back()].spec.debug;
    spec.name  = g[offer.nodes.back()].spec.name;
    spec.kind  = "CooperativeFusion";
    std::vector<core::TDesc> inputs;
    for (auto [v, p] : offer.inputs)
      inputs.push_back(g[v].infer.output_descs.at(p));
    try {
      auto inferred = registry.get_sync(spec.kind).checked_infer(spec.kind, inputs, recipe);
      for (const auto &[value, index] : offer.outputs)
        if (nlohmann::json(inferred.output_descs.at(index)) !=
            nlohmann::json(g[value.first].infer.output_descs.at(value.second)))
          throw std::invalid_argument("Tile export descriptor mismatch");
    } catch (const std::invalid_argument &e) {
      offer.rejection = e.what();
    }
    offers.push_back(std::move(offer));
  };

  // Grow only from the completed spatial outputs. A frame-wide result starts a new phase.
  auto epilogue = [&](Region region, std::set<Vertex> pixels) {
    propose(region);
    std::set<Vertex> finals;
    for (auto v : order) {
      const auto &s = stages[v];
      if (s.args.empty() || region.contains(v))
        continue;
      if (s.scalar && s.args.size() == 1 && finals.contains(s.args.front().first)) {
        region[v] = "finish";
        finals.insert(v);
      } else if (std::ranges::any_of(s.args,
                                     [&](Port arg) { return pixels.contains(arg.first); })) {
        // A broadcast of a completed image-wide result needs a subsequent kernel.
        if (std::ranges::any_of(s.args, [&](Port p) { return finals.contains(p.first); }))
          continue;
        if (s.scalar && g[v].infer.output_descs[0].rank() == 2) {
          pixels.insert(v);
          region[v] = "pixel";
        } else if (finals.empty() && image_wide(s, g[v].infer.input_descs[0])) {
          // A legal split materializes the image before the statistic's scalar lift.
          auto split = region;
          auto lift  = s.args[0].first;
          if (stages[lift].scalar && stages[lift].args.size() == 1 && out_degree(lift, g) == 1)
            split.erase(lift);
          propose(split);
          region[v] = "global";
          finals.insert(v);
        } else
          continue;
      } else
        continue;
    }
    propose(region);
  };

  // Two reductions share a field when one input is a scalar transform of the other,
  // or both are transforms of the same field.
  auto moment_region = [&](std::vector<Vertex> rs) -> Region {
    Region              result;
    std::map<Port, int> votes;
    for (auto v : rs) {
      auto arg = stages[v].args[0];
      ++votes[arg];
      if (stages[arg.first].scalar && stages[arg.first].args.size() == 1)
        ++votes[stages[arg.first].args[0]];
    }
    auto common = stages[rs.front()].args[0];
    if (rs.size() > 1 && votes[common] != rs.size()) {
      auto it = std::ranges::find_if(votes, [&](const auto &p) { return p.second == rs.size(); });
      if (it == votes.end())
        return {};
      common = it->first;
    }
    for (auto v : rs) {
      result[v] = "temporal";
      auto arg  = stages[v].args[0];
      if (arg != common)
        result[arg.first] = "load";
    }
    // A compact field conversion or window-wide scalar shift can run on the tile load.
    auto &s = stages[common.first];
    if (s.scalar &&
        (s.args.size() == 1 ||
         (s.args.size() == 2 && g[common.first].infer.input_descs[1].num_elements() == 1))) {
      bool local = true;
      for (auto e : boost::make_iterator_range(out_edges(common.first, g)))
        local &= result.contains(target(e, g));
      if (local)
        result[common.first] = "load";
    }
    return result;
  };
  for (size_t i = 0; i < reductions.size(); ++i)
    for (size_t j = 0; j < i; ++j)
      propose(moment_region({reductions[j], reductions[i]}));

  auto box_region = [&](std::vector<Box> group) {
    Region              spatial;
    std::set<Vertex>    pixels;
    std::vector<Vertex> rs;
    for (auto b : group) {
      spatial[b.vertical]   = "vertical";
      spatial[b.horizontal] = "horizontal";
      pixels.insert(b.horizontal);
      if (std::ranges::find(reductions, b.input.first) != reductions.end())
        rs.push_back(b.input.first);
    }
    Region moments;
    if (rs.size() == group.size())
      moments = moment_region(rs);
    if (group.size() > 1 && moments.empty())
      return;
    epilogue(spatial, pixels);
    if (!moments.empty()) {
      moments.insert(spatial.begin(), spatial.end());
      epilogue(moments, pixels);
    }
  };
  // A separately materialized image uses the same block partials and final combine.
  for (auto v : order) {
    auto &s = stages[v];
    if (s.args.empty() || !image_wide(s, g[v].infer.input_descs.front()))
      continue;
    auto lift = s.args[0].first;
    if (!stages[lift].scalar || stages[lift].args.size() != 1)
      continue;
    Region region{{lift, "pixel"}, {v, "global"}};
    for (auto edge : boost::make_iterator_range(out_edges(v, g))) {
      auto next = target(edge, g);
      if (stages[next].scalar && stages[next].args.size() == 1)
        region[next] = "finish";
    }
    propose(region);
  }
  for (size_t i = 0; i < boxes.size(); ++i) {
    box_region({boxes[i]});
    for (size_t j = 0; j < i; ++j)
      if (boxes[i].input != boxes[j].input &&
          stages[boxes[i].vertical].box->symmetric == stages[boxes[j].vertical].box->symmetric)
        box_region({boxes[j], boxes[i]});
  }
}
// Prefer a materialized pair only in the measured SM120 regime. Both offers remain legal.
void prioritize_tiles(const Graph &g, const core::Registry &registry, std::vector<Offer> &offers) {
  using Pair = std::vector<Vertex>;
  std::set<Pair> inspected, materialize, gather;
  auto           members = [](const Offer &offer, std::string_view phase) {
    Pair        result;
    const auto &recipe = offer.replacement.settings;
    if (recipe.at("host") == "tile") {
      const auto &stages = recipe.at("stages");
      for (size_t i = 0; i < offer.nodes.size(); ++i)
        if (stages[i].at("phase").get_ref<const std::string &>() == phase)
          result.push_back(offer.nodes[i]);
    }
    return result;
  };
  for (const auto &offer : offers) {
    if (!offer.rejection.empty())
      continue;
    auto moments = members(offer, "temporal"), spatial = members(offer, "horizontal");
    if (moments.size() != 2 || spatial.size() != 2 || !inspected.insert(moments).second)
      continue;
    const auto &plane  = g[moments[0]].infer.output_descs[0];
    const auto  pixels = plane.num_elements();
    if (pixels < 256 * 1024)
      continue; // Below this size kernel launch cost dominates the comparison.
    size_t resident_bytes = 2 * plane.num_bytes(), raw_bytes = 0;
    for (auto [v, p] : offer.inputs) {
      auto &d = g[v].infer.output_descs[p];
      resident_bytes += d.num_bytes();
      if (d.rank() == 3)
        raw_bytes += d.num_bytes();
    }
    for (const auto &[port, index] : offer.outputs)
      resident_bytes += g[port.first].infer.output_descs[port.second].num_bytes();
    if (!raw_bytes)
      continue;
    int device = 0, major = 0, minor = 0, cache = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&cache, cudaDevAttrL2CacheSize, device) != cudaSuccess ||
        major != 12 || minor != 0 || cache != 96 * 1024 * 1024)
      continue;
    auto radius = [&](Vertex v) {
      const auto &n = g[v];
      const auto &b = dynamic_cast<const core::fusion::Stencil &>(registry.get_sync(n.spec.kind));
      return b.footprint(n.infer.input_descs, n.spec.settings)->radius;
    };
    auto vertical = members(offer, "vertical");
    if (vertical.size() != 2 || radius(vertical[0]) != 2 || radius(vertical[1]) != 2 ||
        radius(spatial[0]) != 2 || radius(spatial[1]) != 2)
      continue;
    // A 32x16 tile requests 36x20 temporal groups. Compare the duplicate loads to
    // writing and reading both F32 moment planes once.
    double halo_bytes = double(raw_bytes) * (36 * 20 - 32 * 16) / (32 * 16);
    if (resident_bytes <= static_cast<size_t>(cache) || halo_bytes > 4.0 * plane.num_bytes()) {
      materialize.insert(moments);
      gather.insert(spatial);
    }
  }
  if (materialize.empty())
    return;
  std::stable_partition(offers.begin(), offers.end(), [&](const Offer &offer) {
    auto moments = members(offer, "temporal"), spatial = members(offer, "horizontal");
    return (spatial.empty() && materialize.contains(moments)) ||
           (moments.empty() && gather.contains(spatial));
  });
}
} // namespace holoflow::runtime::cooperative
