// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#include "numpy/optimizer.hh"
#include "numpy/detail/u8_product.hh"
#include "holoflow/core/tensor_transport.hh"
#include "holoflow/runtime/cooperative_fusion.hh"
#include "global_sum.hh"
#include "planner.hh"
#include "project_fft.hh"
#include "range.cuh"
#include "map.hh"
#include "sensor_layout.hh"
#include <bit>
#include <cmath>
#include <format>
#include <numeric>
#include <ranges>

namespace numpy::opt {
namespace {
enum class Readers { transport, nonexpansive };
bool compatible_readers(const planning::coop::Graph &, const hc::Registry &,
                        planning::coop::Vertex, Readers);
}

// -------------------------------------------------------------------------------------------------
// Spectral reductions and sensor FFT
// -------------------------------------------------------------------------------------------------

namespace spectral {
namespace {
using namespace holoflow::runtime::cooperative;
using D = hc::DType;

Port input(const Graph &g, Vertex v, int port) {
  for (auto e : boost::make_iterator_range(in_edges(v, g))) {
    auto from = source(e, g);
    int  out  = g[e].spec.out_idx;
    if (g[e].spec.in_idx == port && out >= 0 && size_t(out) < g[from].infer.output_descs.size())
      return {from, out};
  }
  throw std::invalid_argument("Missing spectral input");
}

bool constant(const Graph &g, Vertex v) {
  return g[v].infer.constness == hc::ConstInferenceState::Constant;
}

void bind_input(const Graph &g, Offer &offer, Vertex v, int port) {
  offer.bindings[{v, port}] = static_cast<int>(offer.inputs.size());
  offer.inputs.push_back(input(g, v, port));
}

void submit(const Graph &g, Offer offer, std::vector<Offer> &offers, const char *schedule,
            bool callbacks = true, Json plan = {}, Json annotations = {}) {
  auto &spec = offer.replacement = g[offer.nodes.back()].spec;
  spec.kind                      = "CooperativeFusion";
  spec.settings = {{"host", "spectral"}, {"schedule", schedule}, {"callbacks", callbacks}};
  if (!plan.is_null())
    spec.settings["plan"] = std::move(plan);
  std::map<Vertex, int> indices;
  std::vector<int>      exports(offer.outputs.size());
  for (auto v : offer.nodes) {
    const auto &node = g[v];
    if (node.on_change || !node.infer.requires_semi_constant_inputs.empty() ||
        node.infer.output_descs.size() != 1 || in_degree(v, g) != node.infer.input_descs.size())
      return;
    std::vector<int> args;
    for (int p = 0; p < static_cast<int>(node.infer.input_descs.size()); ++p) {
      if (auto it = offer.bindings.find({v, p}); it != offer.bindings.end())
        args.push_back(-1 - it->second);
      else if (auto producer = indices.find(input(g, v, p).first); producer != indices.end())
        args.push_back(producer->second);
      else
        return;
    }
    int index = static_cast<int>(indices.size());
    indices.emplace(v, index);
    if (auto out = offer.outputs.find({v, 0}); out != offer.outputs.end())
      exports[out->second] = index;
    spec.settings["absorbed"].push_back(g[v].spec.name);
    spec.settings["stages"].push_back(
        {{"kind", node.spec.kind}, {"settings", node.spec.settings}, {"args", args}});
  }
  spec.settings["exports"] = exports;

  std::vector<hc::TDesc> inputs;
  for (auto [v, p] : offer.inputs)
    inputs.push_back(g[v].infer.output_descs.at(p));
  if (spec.settings.at("schedule") == "sensor")
    spec.settings["callback_aligned"] = sensor_callback_eligible(inputs.front(), true);
  auto result = infer(inputs, spec.settings);
  for (const auto &[port, index] : offer.outputs)
    if (Json(result.output_descs.at(index)) !=
        Json(g[port.first].infer.output_descs.at(port.second)))
      return;
  if (!annotations.is_null())
    spec.settings["annotations"] = std::move(annotations);
  offers.push_back(std::move(offer));
}

// A sample callback can implement a numeric load through private copies.
// The same capability applies to dense and compact transforms.
template <class Operation>
std::vector<Vertex> sample_load(const Graph &g, Vertex fft, Operation operation) {
  std::vector<Vertex> path;
  bool converted = false;
  auto v = input(g, fft, 0).first;
  while (out_degree(v, g) == 1 && path.size() < 64 && !g[v].on_change) {
    auto op = operation(v);
    if (op == Primitive::convert && !converted) {
      auto type = g[v].infer.input_descs.at(0).dtype;
      if ((type != D::U8 && type != D::U16) || g[v].infer.output_descs.front().dtype != D::F32 ||
          g[v].spec.settings.value("strategy", "Real") != "Real")
        break;
      converted = true;
    } else if (op != Primitive::copy) {
      break;
    }
    path.push_back(v);
    v = input(g, v, 0).first;
  }
  if (!converted)
    return {};
  std::ranges::reverse(path);
  return path;
}

void sensor_fft(const Graph &g, const hc::Registry &registry, Vertex fft,
                std::vector<Offer> &offers) {
  const auto &j    = g[fft].spec.settings;
  const int   axis = j.value("axis", 1);
  const auto norm = j.value("norm", "backward");
  const auto &x = g[fft].infer.input_descs.front();
  const int temporal = int(x.rank()) - 3;
  if (!planning::valid_fft_controls(j) || j.value("inverse", false) ||
      (axis != temporal && axis != -3) ||
      (temporal && (temporal != 1 || x.shape.front() != 1)))
    return;
  Offer offer;
  auto operation = [&](Vertex v) { return planning::primitive(registry, g[v].spec); };
  offer.nodes = sample_load(g, fft, operation);
  // Float input still needs a real-to-complex load. The strided plan
  // avoids packing pixels and unpacking the spectrum around the FFT.
  if (offer.nodes.empty() && (operation(fft) != Primitive::fourier ||
                              g[fft].infer.input_descs.front().dtype != D::F32))
    return;
  offer.nodes.push_back(fft);
  bind_input(g, offer, offer.nodes.front(), 0);
  offer.outputs[{fft, 0}] = 0;
  if (operation(fft) == Primitive::real_fourier) {
    if (j.contains("_alternative") || norm != "backward")
      return;
    Json plan  = {{"compact_output", true},
                  {"bins", Json::array()},
                  {"temporal_norm", "backward"},
                  {"paired", false}};
    auto count = g[fft].infer.output_descs.front().shape[temporal];
    auto r2c =
        std::format("R2C | {} -> {} planes", x.shape[temporal], count);
    Json notes = {
        {"cufft-r2c-load",
         {{"summary", "Compact Hermitian output"},
          {"stages", {"Temporal FFT load callback", r2c}}}},
        {"fft-r2c-separate",
         {{"summary", "Compact Hermitian output"}, {"stages", {"Conversion kernel", r2c}}}}};
    submit(g, std::move(offer), offers, "hermitian", j.value("allow_load_callback", true),
           std::move(plan), std::move(notes));
  } else {
    float length = float(x.shape[temporal]);
    float scale = norm == "ortho" ? 1.f / std::sqrt(length) : norm == "forward" ? 1.f / length : 1.f;
    Json plan{{"output_scale", scale}, {"store_callback", j.value("allow_store_callback", true)}};
    submit(g, std::move(offer), offers, "sensor", j.value("allow_load_callback", true),
           std::move(plan));
  }
}

// ---- Packed spatial transforms -----------------------------------------------------------------

// Keep the packed result private to the two plans. A destructive inverse
// can then reuse the forward workspace, including with callbacks disabled.
void packed_pair(const Graph &g, const hc::Registry &registry, Vertex inverse,
                 std::vector<Offer> &offers) {
  auto operation = [&](Vertex v) { return planning::primitive(registry, g[v].spec); };
  const auto product = input(g, inverse, 0).first;
  if (operation(product) != Primitive::multiply || out_degree(product, g) != 1 ||
      in_degree(product, g) != 2 || !g[product].spec.settings.empty())
    return;
  const int data = g[product].infer.input_descs[0].dtype == D::CF32 ? 0 : 1;
  const auto forward = input(g, product, data).first;
  if (operation(forward) != Primitive::real_fourier2 || out_degree(forward, g) != 1 ||
      constant(g, forward))
    return;
  const auto &f = g[forward].spec.settings;
  const auto &i = g[inverse].spec.settings;
  if (!planning::valid_fft_controls(f) || !planning::valid_fft_controls(i) ||
      f.value("prefer_fp16", false) || i.value("prefer_fp16", false) ||
      f.value("norm", "backward") != "backward")
    return;
  Offer offer;
  offer.nodes = {forward, product, inverse};
  bind_input(g, offer, forward, 0);
  bind_input(g, offer, product, 1 - data);
  offer.outputs[{inverse, 0}] = 0;
  if (!matches_boundary(g, offer))
    return;
  const auto before = offers.size();
  submit(g, std::move(offer), offers, "packed_pair", i.value("allow_load_callback", true),
         {{"inverse_norm", i.value("norm", "backward")}},
         {{"cufft-rfft2-irfft2-load", {{"summary", "Private spectrum, weighted inverse load"}}},
          {"fft-rfft2-irfft2-separate", {{"summary", "Private spectrum, in-place weights"}}}});
  if (offers.size() == before)
    return;
  auto &recipe = offers.back().replacement.settings;
  auto packed = g[forward].infer.output_descs.front().logical_bytes();
  auto real = g[inverse].infer.output_descs.front().logical_bytes();
  const bool scale = i.value("norm", "backward") != "forward";
  recipe["scratch_bytes"] = packed + real;
  recipe["estimated_bytes"] = 2 * packed + (scale ? 4 : 2) * real +
                              g[product].infer.input_descs[1 - data].logical_bytes();
  recipe["estimated_launches"] = scale ? 4 : 3;
}

// ---- Hermitian expansion -----------------------------------------------------------------------

// Compose leading-axis maps in logical coordinates. A materialized endpoint
// can replace a whole branching expression when every other value is private.
// Use inferred descriptors so nested slices inherit normalized signed strides.
std::vector<int> select_planes(const Graph &g, Vertex &cursor, Offer &offer,
                               std::span<const Vertex> order, const planning::Values &facts) {
  const auto root  = cursor;
  const auto &base = g[root].infer.output_descs.front();
  const int t = int(base.rank()) - 3;
  auto n = base.shape[t];
  std::map<Vertex, std::vector<int>> maps;
  maps[root].resize(n);
  std::iota(maps[root].begin(), maps[root].end(), 0);
  std::set<Vertex> selected;
  constexpr size_t max_maps = 64;
  for (auto v : order) {
    if (maps.size() > max_maps)
      break;
    const auto &node = g[v];
    if (v == root || node.on_change || !in_degree(v, g) || node.infer.output_descs.size() != 1)
      continue;
    const auto &out = node.infer.output_descs.front();
    if (out.rank() != base.rank() || (t && out.shape[0] != 1) ||
        out.dtype != D::CF32 || out.shape[t] > n ||
        out.shape[t + 1] != base.shape[t + 1] || out.shape[t + 2] != base.shape[t + 2])
      continue;
    auto first = input(g, v, 0).first;
    if (!maps.contains(first))
      continue;
    const auto &prev = maps.at(first);
    const auto &j    = node.spec.settings;
    auto        op   = facts.at({v, 0}).op;
    std::vector<int> bins;
    if (op == Primitive::slice) {
      const auto &in = node.infer.input_descs.front();
      auto stride = in.strides[t], delta = std::ptrdiff_t(out.offset) - std::ptrdiff_t(in.offset);
      if (!stride || delta % stride || out.strides[t] % stride ||
          out.strides[t + 1] != in.strides[t + 1] || out.strides[t + 2] != in.strides[t + 2])
        continue;
      for (size_t i = 0; i < out.shape[t]; ++i) {
        auto k = delta / stride + std::ptrdiff_t(i) * (out.strides[t] / stride);
        if (k < 0 || size_t(k) >= prev.size())
          break;
        bins.push_back(prev[k]);
      }
    } else if (op == Primitive::gather) {
      int axis = j.at("axis");
      auto indices = input(g, v, 1).first;
      if ((axis != t && axis != -3) || facts.at({indices, 0}).op != Primitive::literal ||
          g[indices].infer.output_descs.front().rank() != 1)
        continue;
      for (auto &value : g[indices].spec.settings.at("values")) {
        auto k = value.get<uint32_t>();
        if (k >= prev.size())
          break;
        bins.push_back(prev[k]);
      }
    } else if (op == Primitive::concatenate) {
      int axis = j.value("axis", 0);
      if (axis != t && axis != -3)
        continue;
      for (int p = 0; p < int(in_degree(v, g)); ++p) {
        auto arg = maps.find(input(g, v, p).first);
        if (arg == maps.end())
          break;
        bins.insert(bins.end(), arg->second.begin(), arg->second.end());
      }
    } else if (op == Primitive::copy || op == Primitive::reshape) {
      bins = prev;
    } else {
      continue;
    }
    if (bins.size() != out.shape[t])
      continue;
    auto &map = maps[v] = std::move(bins);
    if (!node.infer.in_place.empty() || (first == root && op == Primitive::copy) ||
        std::set<int>(map.begin(), map.end()).size() != map.size())
      continue;

    std::set<Vertex> inside{v};
    std::vector<Vertex> todo{v};
    while (!todo.empty()) {
      auto u = todo.back();
      todo.pop_back();
      if (u == root)
        continue;
      for (auto e : boost::make_iterator_range(in_edges(u, g)))
        if (inside.insert(source(e, g)).second)
          todo.push_back(source(e, g));
    }
    auto escapes = [&](Vertex u) {
      return u != v && std::ranges::any_of(boost::make_iterator_range(out_edges(u, g)),
                                            [&](auto e) { return !inside.contains(target(e, g)); });
    };
    if (inside.size() <= max_maps && !std::ranges::any_of(inside, escapes)) {
      selected = std::move(inside);
      cursor   = v;
    }
  }
  if (cursor == root)
    return {};
  for (auto v : order)
    if (v != root && selected.contains(v))
      offer.nodes.push_back(v);
  return std::move(maps.at(cursor));
}
// Describe the chosen work, including where the requested dense planes reappear.
// Task creation can still fall back to separate kernels after planning.
Json hermitian_notes(const Graph &g, const Offer &offer, size_t n, const Expansion &e,
                     const SpectrumWork &w, const SpectralCost &cost, const planning::Values &facts) {
  const auto unique = e.unique.size(), count = e.lookup.size();
  const bool expand_inverse = w.inverse && !w.preserved;
  const auto expand = unique == count
                          ? std::format("Reconstruct {} requested planes", count)
                          : std::format("Hermitian expansion {} -> {} planes", unique, count);
  Json       notes;
  auto       describe = [&](bool callbacks) {
    std::string summary = "Hermitian symmetry";
    if (w.selection)
      summary += std::format(" | {} selected planes, {} representatives", count, unique);
    if (callbacks == w.callbacks && cost.full.bytes) {
      double      full = double(cost.full.bytes), compact = double(cost.compact.bytes);
      const char *unit = "B";
      for (auto next : {"KiB", "MiB", "GiB"}) {
        if (full < 1024)
          break;
        full /= 1024;
        compact /= 1024;
        unit = next;
      }
      summary += std::format("\nEst. logical traffic: {:.2f} -> {:.2f} {} ({:+.1f}%)", full,
                             compact, unit, 100 * (compact / full - 1));
    }
    std::string projection = "Projection kernel";
    if (callbacks && !w.transpose && (w.inverse || w.product))
      projection = w.product ? "Forward FFT store callback" : "Inverse FFT store callback";
    std::vector<std::string> stages;
    bool                     after_inverse = false;
    for (auto v : offer.nodes) {
      const auto &spec = g[v].spec;
      const auto  op   = facts.at({v, 0}).op;
      auto       &note = stages.emplace_back();
      if (op == Primitive::convert) {
        const auto src = g[v].infer.input_descs.front().dtype == D::U8 ? "U8" : "U16";
        note = std::format("{} -> F32 | {}", src,
                           callbacks ? "Temporal FFT load callback" : "Conversion kernel");
      } else if (op == Primitive::fourier) {
        note = std::format("R2C | {} -> {} planes", n, n / 2 + 1);
        if (v == offer.nodes.front())
          note += callbacks ? "\nF32 sample load callback" : "\nF32 input kernel";
      } else if (op == Primitive::fourier2) {
        if (spec.settings.value("inverse", false)) {
          note          = std::format("Inverse | {} transforms", expand_inverse ? count : unique);
          after_inverse = true;
        } else {
          note =
              std::format("Forward | {} transforms", w.spatial && !after_inverse ? unique : count);
        }
      } else if (op == Primitive::multiply) {
        if (w.inverse && !after_inverse) {
          note = expand_inverse ? expand : "Symmetry preserved";
          note += callbacks ? "\nInverse FFT load callback" : "\nTransfer kernel";
        } else {
          note = expand;
          if (!callbacks)
            note += "\nProduct kernel";
          else if (!w.paired)
            note += "\nForward FFT load callback";
          else
            note += w.inverse ? "\nPaired products | Inverse FFT store callback"
                              : "\nPaired products | Temporal FFT store callback";
        }
      } else if (op == Primitive::magnitude || op == Primitive::square ||
                 op == Primitive::conjugate) {
        note = projection;
      }
    }
    auto &last = stages.back();
    if (last != projection)
      last += (last.empty() ? "" : "\n") + projection;
    if (!expand_inverse && !w.product)
      last += "\n" + expand + " at output";
    auto path                = hermitian_path(callbacks, w.product, w.paired, expand_inverse);
    notes[std::string(path)] = {{"summary", summary}, {"stages", stages}};
  };
  describe(false);
  if (w.callbacks)
    describe(true);
  return notes;
}

// Retain the source products, then form only the requested Fourier rows.
// Even an orthogonal projector can produce perfectly cancelling data.
void projected_rows(const Graph &g, const hc::Registry &registry, Vertex fft, const Offer &selection,
                    const std::vector<int> &bins, planning::Values &facts,
                    std::vector<Offer> &offers) {
  const auto &x = g[fft].infer.input_descs.front();
  auto        n = x.shape[0];
  // Within the validated lengths, two real rows per representative must
  // produce at most half the packet. Wider selections keep the FFT.
  if (bins.empty() || (n != 32 && n != 64) || expansion(int(n), bins).unique.size() > n / 4)
    return;
  const auto &map = facts.at(input(g, fft, 0)).linear;
  if (!map)
    return;
  const auto &[source, port] = map->samples;
  const auto &matrix = g[source].infer.output_descs.at(port);
  if (matrix.rank() != 2 || matrix.shape.front() != n || matrix.num_elements() != x.num_elements())
    return;
  if (!compatible_readers(g, registry, selection.nodes.back(), Readers::nonexpansive)) {
    facts.at({fft, 0}).projection_blocked = true;
    return;
  }
  auto last = std::find_if(map->members.rbegin(), map->members.rend(), [&](Vertex v) {
    return g[v].infer.output_descs.front().rank() == 2;
  });
  if (last == map->members.rend() || g[*last].infer.output_descs.front().shape.front() != n)
    return;
  Offer o;
  o.inputs.emplace_back(*last, 0);
  o.nodes.assign(last.base(), map->members.end());
  o.nodes.insert(o.nodes.end(), selection.nodes.begin(), selection.nodes.end());
  for (auto v : o.nodes)
    for (int p = 0; p < int(in_degree(v, g)); ++p) {
      auto arg = std::ranges::find(o.inputs, input(g, v, p));
      if (arg != o.inputs.end())
        o.bindings[{v, p}] = int(arg - o.inputs.begin());
    }
  o.outputs[{o.nodes.back(), 0}] = 0;
  o.replacement                  = g[o.nodes.back()].spec;
  o.replacement.settings         = {{"host", "projected_rows"},
                                    {"bins", bins},
                                    {"length", n},
                                    {"norm", g[fft].spec.settings.value("norm", "backward")}};
  offers.push_back(std::move(o));
}

// The physical backend has two optional input slots for plane-wise factors,
// a forward/inverse pair and a final forward transform. Interpret each
// primitive as an action on those resources. Score every complete prefix,
// even if a later operation cannot consume the current representation.
void hermitian(const Graph &g, const hc::Registry &registry, Vertex fft, std::span<const Vertex> order,
               planning::Values &facts, std::vector<Offer> &offers) {
  const auto &j    = g[fft].spec.settings;
  const auto &x    = g[fft].infer.input_descs.at(0);
  int         axis = j.at("axis");
  const int t = int(x.rank()) - 3;
  if (!planning::valid_fft_controls(j) || x.dtype != D::F32 || (axis != t && axis != -3) ||
      j.value("inverse", false) ||
      !j.value("allow_hermitian", true) || x.shape[t] < 3 || x.shape[t] > 65536 ||
      x.num_elements() > INT_MAX || x.offset % hc::size_of(D::F32))
    return;
  Offer offer;
  offer.nodes = sample_load(g, fft, [&](Vertex v) { return facts.at({v, 0}).op; });
  offer.nodes.push_back(fft);
  bind_input(g, offer, offer.nodes.front(), 0);
  Vertex cursor = fft;
  auto bins = select_planes(g, cursor, offer, order, facts);
  if (t == 0)
    projected_rows(g, registry, fft, offer, bins, facts, offers);
  if (facts.at({fft, 0}).projection_blocked)
    return;

  auto n = int(x.shape[t]), pixels = int(x.shape[t + 1] * x.shape[t + 2]);
  auto e = expansion(n, bins);
  auto norm = j.value("norm", "backward");
  Json recipe = {{"bins", bins}, {"temporal_norm", norm}, {"selection_end", offer.nodes.size()}};
  Symmetry relation = facts.at({fft, 0}).reflection.value();
  SpectrumWork work{.selection = !bins.empty(), .scale = norm != "backward",
                    .preserved = true, .callbacks = j.value("allow_load_callback", true)};
  std::optional<Port> factor;
  bool view = false;
  auto advance = [&](Vertex v, int port) {
    const auto &op = facts.at({v, 0});
    const auto &s  = g[v].spec.settings;
    bool projected = work.transpose || work.magnitude || work.conjugate;
    if (op.op == Primitive::copy) {
      view = false;
      return true;
    }
    if (op.op == Primitive::multiply) {
      if (projected || work.product || factor || !relation.axes)
        return false;
      int side = 1 - port;
      const auto &d = g[v].infer.input_descs.at(side);
      if (d.shape != std::vector<size_t>{x.shape[t + 1], x.shape[t + 2]} ||
          (d.dtype != D::F32 && d.dtype != D::CF32))
        return false;
      factor = input(g, v, side);
      bind_input(g, offer, v, side);
      return true;
    }
    if (op.op == Primitive::fourier2) {
      if (projected || work.product || !planning::valid_fft_controls(s) ||
          s.value("prefer_fp16", false))
        return false;
      auto inverse = s.value("inverse", false);
      auto scale   = s.value("norm", "backward");
      if (!factor && !work.spatial && !inverse) {
        work.spatial = true;
        recipe["forward_norm"] = scale;
        relation = relation.fourier(6);
      } else if (factor && work.spatial && !work.inverse && inverse) {
        work.inverse   = true;
        work.preserved = facts.at(*factor).even;
        recipe["inverse_norm"] = scale;
        relation = work.preserved ? relation.fourier(6) : Symmetry{};
      } else if (factor && relation.axes == 1 && !inverse) {
        work.product     = true;
        work.real_factor = facts.at(*factor).real;
        recipe["product_norm"] = scale;
        relation = {};
      } else {
        return false;
      }
      work.callbacks &= s.value("allow_load_callback", true) && s.value("allow_store_callback", true);
      factor.reset();
      return true;
    }
    if (factor)
      return false;
    // Projection can fold independent pointwise operations on either side
    // of a plane transpose. A view alone cannot replace a dense output.
    if (op.op == Primitive::permute && !work.transpose && relation.axes &&
        op.permutation == std::vector<int>{0, 2, 1}) {
      recipe["transpose"] = work.transpose = true;
      relation = relation.transpose(1, 2);
      view = true;
      return true;
    }
    if (op.op == Primitive::conjugate && !work.conjugate && !work.magnitude) {
      recipe["conj"] = work.conjugate = true;
    } else if (op.op == Primitive::magnitude && !work.magnitude) {
      recipe["abs"] = work.magnitude = true;
      relation = relation.magnitude();
    } else if (op.op == Primitive::square && work.magnitude && !recipe.contains("square")) {
      recipe["square"] = true;
    } else {
      return false;
    }
    view = false;
    return true;
  };

  struct Choice {
    Offer        offer;
    SpectralCost cost;
    SpectrumWork work;
    Symmetry     relation;
    Json         recipe;
  };
  std::optional<Choice> best;
  auto consider = [&] {
    if (factor || view || (!work.spatial && !work.product && !work.selection && !work.magnitude))
      return;
    auto schedule = work;
    auto cost = spectral_cost(n, pixels, e, schedule);
    if (work.product && (work.spatial || j.value("allow_store_callback", true)) &&
        j.value("pair_products", work.inverse && e.unique.size() < e.lookup.size())) {
      schedule.paired = true;
      auto paired = spectral_cost(n, pixels, e, schedule);
      if (paired.improves() && (paired.compact <= cost.compact || j.value("pair_products", false)))
        cost = paired;
      else
        schedule.paired = false;
    }
    if (!cost.improves())
      return;
    auto saved = [](const SpectralCost &c) { return c.full.bytes - c.compact.bytes; };
    if (!best || saved(cost) >= saved(best->cost))
      best = Choice{offer, cost, schedule, relation, recipe};
  };
  consider();
  constexpr size_t max_steps = 64;
  while (out_degree(cursor, g) == 1 && offer.nodes.size() < max_steps) {
    auto edge = *out_edges(cursor, g).first;
    auto v    = target(edge, g);
    if (g[v].on_change || !g[v].infer.requires_semi_constant_inputs.empty() ||
        g[v].infer.output_descs.size() != 1 || !advance(v, g[edge].spec.in_idx))
      break;
    cursor = v;
    offer.nodes.push_back(v);
    consider();
  }
  if (!best)
    return;
  auto &[selected, cost, schedule, symmetry, plan] = *best;
  plan["preserved"]        = schedule.preserved;
  plan["paired"]           = schedule.paired;
  plan["axes"]             = symmetry.axes;
  plan["conjugate"]        = symmetry.conjugate;
  plan["representatives"]  = e.unique.size();
  plan["estimated_bytes"]  = {cost.full.bytes, cost.compact.bytes};
  plan["estimated_launches"] = {cost.full.launches, cost.compact.launches};
  selected.outputs[{selected.nodes.back(), 0}] = 0;
  auto notes = hermitian_notes(g, selected, n, e, schedule, cost, facts);
  submit(g, std::move(selected), offers, "hermitian", schedule.callbacks,
         std::move(plan), std::move(notes));
}
// Start with an already compact value, even if a queue separates it
// from its producer. A spatial coefficient need not be real or even.
void signed_product(const Graph &g, const hc::Registry &registry, Vertex root,
                    std::vector<Offer> &offers) {
  const auto &j = g[root].spec.settings;
  const auto &x = g[root].infer.input_descs.front();
  if (x.dtype != D::CF32 || j.at("spatial") || !planning::valid_fft_controls(j))
    return;
  Offer offer;
  bind_input(g, offer, root, 0);
  offer.nodes.push_back(root);
  auto append = [&](Primitive op) {
    auto v = offer.nodes.back();
    if (out_degree(v, g) != 1)
      return false;
    auto next = target(*out_edges(v, g).first, g);
    if (planning::primitive(registry, g[next].spec) != op)
      return false;
    offer.nodes.push_back(next);
    return true;
  };
  if (!append(Primitive::multiply))
    return;
  auto product = offer.nodes.back();
  int side = 1 - g[*out_edges(root, g).first].spec.in_idx;
  bind_input(g, offer, product, side);
  if (!append(Primitive::fourier2))
    return;
  const auto &fft = g[offer.nodes.back()].spec.settings;
  if (!planning::valid_fft_controls(fft) || fft.value("inverse", false) ||
      fft.value("prefer_fp16", false) || !fft.value("allow_hermitian", true))
    return;
  bool magnitude = append(Primitive::magnitude);
  bool paired = j.value("pair_products", false);
  bool callbacks = fft.value("allow_load_callback", true) && fft.value("allow_store_callback", true);
  Json plan{{"lookup", j.at("lookup")}, {"product_norm", fft.value("norm", "backward")},
            {"paired", paired}, {"abs", magnitude}};
  offer.outputs[{offer.nodes.back(), 0}] = 0;
  submit(g, std::move(offer), offers, "hermitian", callbacks, std::move(plan));
}

// Gather one leading-axis sum per lane. Its operand may be copied, or
// multiplied by one broadcast coefficient per plane. The executable kernel
// accepts two to four lanes, including at most one unit coefficient.
struct PlaneSum {
  Vertex sum;
  std::vector<Vertex> nodes;
  std::optional<Port> weight;
};

void propose(const Graph &g, const hc::Registry &registry, std::span<const Vertex> order,
             std::vector<Offer> &offers) {
  auto operation = [&](Vertex v) { return planning::primitive(registry, g[v].spec); };
  std::map<Port, std::vector<PlaneSum>> groups;
  for (auto v : order) {
    const auto &node = g[v];
    if (node.on_change || constant(g, v) || node.infer.output_descs.size() != 1)
      continue;
    auto op = operation(v);
    if (((op == Primitive::fourier || op == Primitive::real_fourier) &&
         (node.infer.output_descs.front().rank() == 3 ||
          node.infer.output_descs.front().rank() == 4)) ||
        op == Primitive::signed_planes || op == Primitive::inverse_real_fourier2) {
      try {
        if (op == Primitive::inverse_real_fourier2)
          packed_pair(g, registry, v, offers);
        else if (op == Primitive::signed_planes)
          signed_product(g, registry, v, offers);
        else
          sensor_fft(g, registry, v, offers);
      } catch (const std::invalid_argument &) {
        // Keep layouts unsupported by the load callback as ordinary tasks.
      } catch (const Json::exception &) {
        // Unknown settings are not eligible for this schedule.
      }
    }
    if (op != Primitive::sum)
      continue;
    const auto &x = node.infer.input_descs.front();
    auto axes = node.spec.settings.value("axis", std::vector<int>{});
    if (x.rank() != 3 || x.dtype != D::F32 || axes.size() != 1 ||
        (axes.front() != 0 && axes.front() != -3))
      continue;

    PlaneSum term{v, {v}};
    auto field = input(g, v, 0);
    while (out_degree(field.first, g) == 1 && term.nodes.size() < 64) {
      auto u = field.first;
      auto action = operation(u);
      if (action == Primitive::copy) {
        field = input(g, u, 0);
      } else if (action == Primitive::multiply && !term.weight) {
        for (int p : {0, 1}) {
          auto coefficient = input(g, u, p);
          const auto &d = g[u].infer.input_descs.at(p);
          if ((constant(g, coefficient.first) || g[coefficient.first].on_change) &&
              d.shape == std::vector<size_t>{x.shape[0], 1, 1} && d.dtype == D::F32 &&
              g[u].infer.input_descs.at(1 - p).shape == x.shape) {
            term.weight = coefficient;
            field = input(g, u, 1 - p);
            break;
          }
        }
        if (!term.weight)
          break;
      } else {
        break;
      }
      term.nodes.push_back(u);
    }
    groups[field].push_back(std::move(term));
  }

  for (auto &[field, lanes] : groups) {
    if (lanes.size() < 2 || lanes.size() != out_degree(field.first, g) ||
        constant(g, field.first) || g[field.first].on_change)
      continue;
    auto plain = std::stable_partition(lanes.begin(), lanes.end(),
                                       [](const PlaneSum &s) { return !s.weight; });
    if (plain - lanes.begin() > 1)
      continue;
    for (size_t first = 0; first < lanes.size();) {
      auto remaining = lanes.size() - first;
      size_t count = remaining == 5 ? 3 : std::min<size_t>(4, remaining);
      Offer offer;
      offer.inputs.push_back(field);
      Json plan = {{"plain", !lanes[first].weight}};
      for (size_t lane = 0; lane < count; ++lane) {
        const auto &term = lanes[first + lane];
        if (term.weight)
          offer.inputs.push_back(*term.weight);
        for (auto v : std::views::reverse(term.nodes)) {
          offer.nodes.push_back(v);
          for (int p = 0; p < int(in_degree(v, g)); ++p) {
            auto arg = input(g, v, p);
            if (arg == field)
              offer.bindings[{v, p}] = 0;
            else if (term.weight == arg)
              offer.bindings[{v, p}] = int(offer.inputs.size() - 1);
          }
        }
        offer.outputs[{term.sum, 0}] = int(lane);
        plan["keepdims"].push_back(g[term.sum].spec.settings.value("keepdims", false));
      }
      first += count;
      try {
        submit(g, std::move(offer), offers, "weighted", false, std::move(plan));
      } catch (const std::invalid_argument &) {
        // The primitive remains available for noncompact or single-pixel inputs.
      }
    }
  }
}
} // namespace
} // namespace spectral

// -------------------------------------------------------------------------------------------------
// Algebra and product regions
// -------------------------------------------------------------------------------------------------

namespace {
using namespace holoflow::runtime::cooperative;
constexpr size_t limit = 64;

void check(bool valid) {
  if (!valid)
    throw std::invalid_argument("Unsupported NumPy region");
}

struct Plan : Region {
  struct Samples {
    int                         cast;
    const hc::ISyncTaskFactory *convert;
  };
  struct Broadcast {
    int  reduction;
    bool mean;
  };
  std::vector<int>                             exports;
  std::vector<int>                             sums;
  const ProductBackend                        *backend{};
  std::optional<Broadcast>                     broadcast;
  std::optional<Samples>                       u8_product;
  bool                                         source_rounding{};
  std::array<int, 2>                           ports{};
  std::array<hc::TDesc, 2>                     operands;
  unsigned                                     absorbable{};
  Cost                                         baseline;
  Placement                                    placement{};
};

uint64_t bytes(const hc::TDesc &desc) { return desc.num_elements() * hc::size_of(desc.dtype); }

bool compact(const hc::TDesc &x) {
  return x.mem_loc == hc::MemLoc::Device && !x.offset &&
         x.strides == hc::TDesc(x.shape, x.dtype, x.mem_loc).strides;
}

// Match reduce_planes in reduction.cu. A singleton prefix does not change
// the tree. Other batches and noncompact fields use a different primitive.
bool plane_order(const hc::TDesc &input, const hc::TDesc &output, const Json &settings) {
  const auto axes = settings.value("axis", std::vector<int>{});
  if (axes.size() != 1 || input.dtype != hc::DType::F32 || !compact(input) ||
      output.dtype != hc::DType::F32 || output.num_elements() <= 1)
    return false;
  auto axis = axes.front();
  if (axis < 0)
    axis += int(input.rank());
  return axis >= 0 && size_t(axis) < input.rank() &&
         input.strides[axis] == std::ptrdiff_t(output.num_elements() * sizeof(float));
}

bool byte_stack(const hc::TDesc &x) {
  return x.dtype == hc::DType::U8 && x.rank() > 1 && x.shape[0] <= 64 &&
         std::has_single_bit(x.shape[0]) && compact(x);
}

bool leading_broadcast(Inputs in) {
  if (in.size() != 2 || in[0].rank() < 2 || in[0].rank() != in[1].rank())
    return false;
  const auto &a = in[0].shape, &b = in[1].shape;
  return in[0].dtype == hc::DType::F32 && in[1].dtype == hc::DType::F32 &&
         (a[0] == 1) != (b[0] == 1) && std::equal(a.begin() + 1, a.end(), b.begin() + 1) &&
         compact(in[0]) && compact(in[1]);
}

// A leading-axis statistic may be consumed on either port. Both occurrences
// of the wide operand must name the same output, including the port number.
std::optional<std::pair<Vertex, Vertex>> broadcast_operands(const Graph &g, Vertex v,
                                                            const hc::Registry &registry) {
  if (in_degree(v, g) != 2 || !leading_broadcast(g[v].infer.input_descs))
    return {};
  int  side   = g[v].infer.input_descs[0].shape[0] == 1 ? 0 : 1;
  auto x      = spectral::input(g, v, 1 - side);
  auto reduce = spectral::input(g, v, side).first;
  if (out_degree(x.first, g) != 2 || g[x.first].infer.output_descs.size() != 1 ||
      out_degree(reduce, g) != 1 || in_degree(reduce, g) != 1 ||
      spectral::input(g, reduce, 0) != x ||
      !dynamic_cast<const hc::fusion::Reduction *>(&registry.get(g[reduce].spec.kind)))
    return {};
  return std::pair{x.first, reduce};
}

// Charge a buffer once per pass that consumes it. A two-pass reduction
// rereads the inputs used to recompute shared pointwise expressions.
Cost map_cost(const Plan &r, const Graph &g, const Offer &offer) {
  auto input_bytes = [&](size_t i) {
    auto [v, port] = offer.inputs[i];
    return g[v].constant_scalar(port) ? uint64_t{0} : bytes(r.inputs[i]);
  };
  const auto &out = r.stages.back().output;
  Cost        cost;
  if (r.reduction < 0 || out.num_elements() <= extrema::max_samples) {
    uint64_t reads = 0;
    for (size_t i = 0; i < r.inputs.size(); ++i)
      reads += input_bytes(i);
    uint64_t writes = 0;
    for (auto index : r.exports)
      writes += bytes(r.desc(index));
    if (r.sums.empty()) {
      cost.pass(reads, writes);
    } else {
      auto n       = r.desc(r.stages[r.sums.front()].args.front()).num_elements();
      auto results = r.sums.size() * sizeof(float);
      auto partial = results * GlobalSum::blocks(n);
      cost.pass(reads, writes - results + partial);
      cost.pass(partial, results);
    }
    return cost;
  }
  auto reads = [&](int root, bool reduce) {
    std::set<int> seen;
    auto          visit = [&](auto &self, int ref) -> uint64_t {
      if (!seen.insert(ref).second)
        return 0;
      if (ref < 0)
        return input_bytes(-1 - ref);
      const auto &stage = r.stages[ref];
      if (!reduce && is_extremum(stage.law))
        return 0;
      uint64_t traffic = 0;
      for (int arg : stage.args)
        traffic += self(self, arg);
      return traffic;
    };
    return visit(visit, root);
  };
  constexpr auto partial = extrema::tiles * sizeof(float2);
  cost.pass(reads(r.reduction, true), partial);
  cost.pass(partial + reads(static_cast<int>(r.stages.size()) - 1, false), bytes(out));
  return cost;
}

void plan_product(Plan &plan, int product, const hc::Registry &registry, const Json &recipe) {
  const auto &steps = recipe.at("stages");
  const auto &gemm  = plan.stages[product];
  if (gemm.output.dtype == hc::DType::F32) {
    // Trace storage through any number of permutations. The byte backend
    // accepts X @ X.T and V @ X. Validate the final physical orientation,
    // since the same source can occur on either port of a legal matrix product.
    check(plan.exports == std::vector<int>{product} && gemm.args.size() == 2 &&
          planning::default_product_math(gemm.settings) &&
          (plan.inputs.size() == 1 || plan.inputs.size() == 2));
    auto origin = [&](int ref) {
      while (ref >= 0 && plan.stages[ref].law == Law::permutation) {
        check(plan.stages[ref].args.size() == 1);
        ref = plan.stages[ref].args.front();
      }
      return ref;
    };
    const bool gram    = plan.inputs.size() == 1;
    const int  samples = gemm.args[gram ? 0 : 1];
    const int  cast_id = origin(samples);
    check(cast_id >= 0);
    const auto &cast    = plan.stages[cast_id];
    const auto &convert = registry.get_sync(steps[cast_id].at("kind").get<std::string>());
    check(planning::primitive(convert) == Primitive::convert &&
          cast.settings.value("strategy", "Real") == "Real" &&
          cast.output.dtype == hc::DType::F32 && (cast.output.rank() == 2 || cast.output.rank() == 3) &&
          cast.args.size() == 1 && cast.args.front() < 0 && compact(cast.output) &&
          Json(plan.desc(samples)) == Json(cast.output));
    plan.ports[1] = -1 - cast.args.front();
    if (gram) {
      auto transposed = cast.output;
      auto row = transposed.rank() - 2;
      std::swap(transposed.shape[row], transposed.shape.back());
      std::swap(transposed.strides[row], transposed.strides.back());
      check(origin(gemm.args[1]) == cast_id && Json(plan.desc(gemm.args[1])) == Json(transposed));
      plan.ports[0] = plan.ports[1];
    } else {
      check(gemm.args[0] < 0 && gemm.args[0] != cast.args.front());
      plan.ports[0] = -1 - gemm.args[0];
    }
    // Both paths read the U8 input and write the result. The source cast
    // writes scratch once, read by one operand or both in the Gram product.
    plan.baseline.pass((gram ? 2 : 1) * bytes(cast.output), bytes(cast.output));
    plan.placement.cost = u8_product_cost(plan.inputs.at(plan.ports[1]),
                                          gram ? nullptr : &plan.inputs.at(plan.ports[0]));
    check(plan.placement.cost < plan.baseline);
    plan.u8_product      = Plan::Samples{cast_id, &convert};
    plan.source_rounding = recipe.value("source_rounding", false);
    if (plan.source_rounding)
      plan.placement.cost = plan.baseline;
    return;
  }
  check(gemm.output.dtype == hc::DType::CF32);
  unsigned mask   = 0;
  auto     toggle = [&](unsigned bit, const Stage &step) {
    check(step.law == Law::conjugate);
    mask ^= bit;
    plan.baseline.pass(bytes(step.output), bytes(step.output));
  };
  for (int i = product + 1; i < static_cast<int>(plan.stages.size()); ++i)
    toggle(4, plan.stages[i]);
  for (unsigned i = 0; i < 2; ++i) {
    int              ref = gemm.args[i];
    std::vector<int> views;
    while (ref >= 0) {
      auto &stage = plan.stages[ref];
      if (stage.law == Law::permutation)
        views.push_back(ref);
      else
        toggle(1u << i, stage);
      ref = stage.args.front();
    }
    plan.ports[i] = -1 - ref;
    auto &desc = plan.operands[i] = plan.desc(ref);
    // Removing a materialization changes strides. Replay views on the actual storage.
    for (auto it = views.rbegin(); it != views.rend(); ++it) {
      const auto &view = registry.get_sync(steps[*it].at("kind").get<std::string>());
      desc             = view.infer({&desc, 1}, plan.stages[*it].settings).output_descs.front();
    }
    check(!desc.has_negative_strides());
    if (plan.backend->absorbs(desc))
      plan.absorbable |= 1u << i;
  }
  const bool preserve_sign = recipe.value("preserve_imaginary_sign", false);
  if (recipe.contains("transforms")) {
    unsigned selected = recipe.at("transforms");
    check(selected == mask || (!preserve_sign && selected == (mask ^ 7u)));
    plan.placement.transforms = selected;
    return;
  }
  plan.placement = choose({{bytes(plan.operands[0]), bytes(plan.operands[1]), bytes(gemm.output)},
                           mask,
                           plan.absorbable,
                           plan.baseline,
                           preserve_sign});
  check(plan.placement.improves);
}

Plan resolve(const hc::Registry &registry, Inputs inputs, const Json &recipe) {
  Plan plan;
  plan.inputs.assign(inputs.begin(), inputs.end());
  const auto &steps = recipe.at("stages");
  check(steps.is_array() && !steps.empty() && steps.size() <= limit);
  plan.exports = recipe.at("exports").get<std::vector<int>>();
  check(!plan.exports.empty() && plan.exports.back() == static_cast<int>(steps.size()) - 1);
  check(plan.exports.front() >= 0 && std::ranges::is_sorted(plan.exports) &&
        std::ranges::adjacent_find(plan.exports) == plan.exports.end());
  const bool joint_sums = recipe.contains("joint_sums");
  const bool plane = recipe.value("plane_sum", false);
  check(!plane || !joint_sums);
  int               product = -1;
  std::vector<bool> used(steps.size());
  for (const auto &step : steps) {
    const auto  kind    = step.at("kind").get<std::string>();
    const auto &factory = registry.get_sync(kind);
    auto       *meta    = dynamic_cast<const Metadata *>(&factory);
    auto       *reduce  = dynamic_cast<const hc::fusion::Reduction *>(&factory);
    const bool  sum     = (joint_sums || plane) && dynamic_cast<const GlobalSum *>(&factory);
    check(meta != nullptr || (reduce && !joint_sums) || sum);
    auto                   args = step.at("args").get<std::vector<int>>();
    std::vector<hc::TDesc> in;
    for (int ref : args) {
      if (ref >= 0) {
        check(size_t(ref) < plan.stages.size() && !std::ranges::binary_search(plan.sums, ref));
        used[ref] = true;
      } else
        check(size_t(-1 - ref) < inputs.size());
      in.push_back(plan.desc(ref));
    }
    const auto &settings = step.at("settings");
    auto        output   = factory.checked_infer(kind, in, settings).output_descs.at(0);
    auto        scalar   = factory.pointwise(in, settings);
    int         index    = static_cast<int>(plan.stages.size());

    if (sum) {
      check(in.size() == 1);
      if (plane) {
        check(plan.plane_sum < 0 && plane_order(in[0], output, settings));
        plan.plane_sum = index;
      } else {
        check(GlobalSum::supports(in[0], output));
        plan.sums.push_back(index);
      }
      plan.stages.push_back({Law::unknown, std::move(args), output, {}, settings});
      continue;
    }
    if (reduce) {
      auto spec = reduce->reduction(settings);
      check(!plane && !joint_sums && !plan.broadcast && in.size() == 1 && spec.keepdims &&
            spec.axes.size() == 1 && (spec.axes[0] == 0 || spec.axes[0] == -int(in[0].rank())) &&
            output.dtype == hc::DType::F32);
      plan.broadcast = Plan::Broadcast{index, spec.mean};
      plan.stages.push_back({Law::unknown, std::move(args), output, {}, settings});
      continue;
    }
    if (meta->law() == Law::product) {
      check(product < 0);
      product      = index;
      plan.backend = dynamic_cast<const ProductBackend *>(meta);
      check(plan.backend != nullptr);
    } else if (is_extremum(meta->law())) {
      check(output.num_elements() == 1);
      if (plan.reduction < 0)
        plan.reduction = index;
      else
        check(args == plan.stages[plan.reduction].args);
    } else if (meta->law() != Law::permutation)
      check(scalar.has_value());
    plan.stages.push_back({meta->law(), std::move(args), output, scalar, settings});
  }
  for (int ref : plan.exports)
    used.at(ref) = true;
  check(std::ranges::all_of(used, [](bool b) { return b; }));
  if (steps.size() == 1)
    check(plan.stages.front().scalar && leading_broadcast(inputs));
  if (plan.broadcast) {
    // The byte accumulator owns one column. Its scalar consumer must read
    // both the statistic and the very same converted sample, in either order.
    const int  reduce = plan.broadcast->reduction;
    const int  value  = plan.stages[reduce].args.front();
    const auto &last  = plan.stages.back();
    check(inputs.size() == 1 && byte_stack(inputs.front()) && value >= 0 &&
          plan.exports.size() == 1 && last.scalar && last.output.dtype == hc::DType::F32 &&
          last.output.shape == inputs.front().shape && last.args.size() == 2 &&
          ((last.args[0] == reduce && last.args[1] == value) ||
           (last.args[1] == reduce && last.args[0] == value)));
    const auto &cast = plan.stages[value];
    check(cast.scalar && cast.output.dtype == hc::DType::F32 &&
          cast.args == std::vector<int>{-1} && cast.settings.value("strategy", "Real") == "Real" &&
          planning::primitive(registry.get_sync(steps[value].at("kind").get<std::string>())) ==
              Primitive::convert);
  }
  if (plane) {
    check(plan.plane_sum >= 0 && product < 0 && plan.reduction < 0);
    const auto &sum = plan.stages[plan.plane_sum];
    const auto &field = plan.desc(sum.args.front());
    for (int i = 0; i < int(plan.stages.size()); ++i) {
      if (i == plan.plane_sum)
        continue;
      const auto &stage = plan.stages[i];
      check(stage.scalar && compact(stage.output) &&
            stage.output.shape == (i < plan.plane_sum ? field.shape : sum.output.shape));
      if (i > plan.plane_sum)
        for (auto arg : stage.args)
          check(arg < 0 || arg >= plan.plane_sum);
    }
  } else if (joint_sums) {
    check(!plan.sums.empty() && plan.sums.size() <= GlobalSum::max_lanes &&
          plan.sums.size() == recipe.at("joint_sums").get<size_t>() && product < 0 &&
          plan.reduction < 0);
    const auto &domain = plan.desc(plan.stages[plan.sums.front()].args.front());
    for (int i = 0; i < int(plan.stages.size()); ++i) {
      const auto &stage = plan.stages[i];
      if (std::ranges::binary_search(plan.sums, i))
        check(std::ranges::binary_search(plan.exports, i) &&
              plan.desc(stage.args.front()).shape == domain.shape);
      else
        check(stage.scalar && compact(stage.output) && stage.output.shape == domain.shape);
    }
  } else if (plan.exports.size() > 1) {
    check(product < 0 && plan.reduction < 0 && !plan.broadcast);
    for (const auto &stage : plan.stages)
      check(stage.scalar && compact(stage.output) &&
            stage.output.shape == plan.stages.back().output.shape);
  }
  check(plan.stages.back().law != Law::permutation);
  if (product >= 0)
    plan_product(plan, product, registry, recipe);
  else if (plan.reduction >= 0)
    check(plan.desc(plan.stages[plan.reduction].args.front()).shape ==
          plan.stages.back().output.shape);
  return plan;
}

struct ProductTask final : hc::ISyncTask, hc::fusion::ExecutionPath {
  std::array<int, 2>                         ports;
  std::array<TaskPtr, 3>                     maps;
  std::array<std::unique_ptr<hc::Tensor>, 2> scratch;
  TaskPtr                                    gemm;
  std::optional<hc::TDesc>                   transpose;
  std::string_view                           backend;

  ProductTask(const Plan &plan, const hc::SyncCreateCtx &ctx)
      : ports(plan.ports) {
    if (plan.source_rounding) {
      // Reuse the primitive cast and BLAS implementation on this section's
      // stream. The conversion is recorded on every replay, including when
      // a byte queue rotates to a new packet.
      const bool  gram = plan.inputs.size() == 1;
      const int   slot = gram ? 0 : 1;
      const auto &cast = plan.stages.at(plan.u8_product->cast);
      backend          = gram ? "cuda-u8-gram" : "cuda-u8-projection";
      scratch[slot]    = std::make_unique<hc::Tensor>(cast.output);
      maps[slot] = plan.u8_product->convert->create({&plan.inputs.at(ports[slot]), 1},
                                                   cast.settings, ctx);
      const auto &args = plan.stages.back().args;
      if (gram)
        transpose = plan.desc(args[1]);
      std::array<hc::TDesc, 2> operands{plan.desc(args[0]), plan.desc(args[1])};
      gemm = plan.backend->product(operands, 0, ctx);
      return;
    }
    auto           operands    = plan.operands;
    const unsigned mask        = plan.placement.transforms;
    auto           materialize = [&](unsigned i, const hc::TDesc &desc) {
      hc::TDesc dense(desc.shape, desc.dtype, desc.mem_loc);
      maps[i] = make_map({{desc}, {{Law::conjugate, {-1}, dense, {}, {}}}}, ctx);
      return dense;
    };
    for (unsigned i = 0; i < 2; ++i)
      if ((mask & ~plan.absorbable) & (1u << i)) {
        operands[i] = materialize(i, operands[i]);
        scratch[i]  = std::make_unique<hc::Tensor>(operands[i]);
      }
    gemm = plan.backend->product(operands, mask & plan.absorbable, ctx);
    if (mask & 4)
      materialize(2, plan.stages.back().output);
    backend = maps[2] ? "cublas-conjugate-output" : "cublas-transform";
  }
  std::string_view execution_path() const override { return backend; }
  template <class Context> void run(Context &ctx) {
    auto invoke = [&](TaskPtr &task, std::span<hc::TView> in, std::span<hc::TView> out) {
      auto bindings    = ctx;
      bindings.inputs  = in;
      bindings.outputs = out;
      if constexpr (std::is_same_v<Context, hc::CudaGraphCtx>)
        task->record_cuda_graph(bindings);
      else
        (void)task->execute(bindings);
    };
    std::array<hc::TView, 2> inputs{ctx.inputs[ports[0]], ctx.inputs[ports[1]]};
    for (size_t i = 0; i < 2; ++i)
      if (maps[i]) {
        auto temp = scratch[i]->view();
        invoke(maps[i], {&inputs[i], 1}, {&temp, 1});
        inputs[i] = temp;
      }
    if (transpose)
      inputs[1] = {*transpose, inputs[0].storage};
    invoke(gemm, inputs, ctx.outputs);
    if (maps[2])
      invoke(maps[2], ctx.outputs, ctx.outputs);
  }
  hc::OpResult execute(hc::SyncCtx &ctx) override {
    run(ctx);
    return hc::OpResult::Ok;
  }
  bool supports_cuda_graph() const noexcept override { return true; }
  void record_cuda_graph(hc::CudaGraphCtx &ctx) override { run(ctx); }
};

// ---- Matrix product feeding a spatial transform -------------------------------------------------

constexpr auto project_path = "cufftdx-product-fft2";

int rows_per_block(size_t rows) { return rows == 1 ? 1 : rows <= 4 ? 4 : 8; }

struct TransformPlan {
  ProjectFFT         kernel;
  std::array<int, 2> ports;
  hc::TDesc          output;
};

// Re-infer the entire recipe at both factory boundaries. The byte product owns
// its normal layout and rounding checks. Its result may only be reinterpreted
// through compact, non-writing views before the transform's load operation.
TransformPlan transform_plan(const hc::Registry &registry, Inputs inputs, const Json &recipe) {
  using D = hc::DType;
  const auto &steps = recipe.at("stages");
  check(inputs.size() == 3 && steps.is_array() && steps.size() <= limit &&
        recipe.at("exports") == Json::array({int(steps.size()) - 1}) &&
        recipe.at("u8_product") == true && !recipe.value("source_rounding", false));
  const auto count = recipe.at("product_steps").get<size_t>();
  check(count >= 2 && count < steps.size());
  const auto &rounding = steps[count - 1].at("settings");
  check(rounding.value("allow_u8_rounding", rounding.value("_allow_product_fft_rounding", Json(false))) == true);
  Json prefix{{"stages", Json(steps.begin(), steps.begin() + count)}, {"exports", {count - 1}}};
  auto product = resolve(registry, inputs.first(2), prefix);
  check(product.u8_product && !product.source_rounding && product.ports[0] != product.ports[1]);
  const auto &a = inputs[product.ports[0]], &x = inputs[product.ports[1]], &weight = inputs[2];
  check(compact(x) && a.shape.back() == 32 && weight.rank() == 2 && compact(weight) &&
        weight.dtype == D::CF32 && weight.shape[0] <= INT_MAX && weight.shape[1] <= INT_MAX &&
        x.shape.back() == weight.num_elements());
  const int k = int(a.shape[a.rank() - 2]);
  auto stride = [&](size_t i) {
    auto n = a.strides.at(i) / std::ptrdiff_t(sizeof(float));
    check(n >= 0 && n <= INT_MAX);
    return int(n);
  };
  ProjectFFT plan{a.rank() == 3 ? int(a.shape[0]) : 1, int(weight.shape[0]), int(weight.shape[1]),
                  k, rows_per_block(k), a.rank() == 3 ? stride(0) : 0,
                  stride(a.rank() - 2), stride(a.rank() - 1), false};
  check(supports_project_fft(plan) && recipe.at("group") == plan.group);
  auto result = product.stages.back().output;
  auto expected = result.shape;
  expected.back() = weight.shape[0];
  expected.push_back(weight.shape[1]);
  bool loaded = false, transformed = false;
  for (size_t i = count; i < steps.size(); ++i) {
    const auto &step = steps[i];
    auto kind = step.at("kind").get<std::string>();
    const auto &factory = registry.get_sync(kind);
    auto op = planning::primitive(factory);
    const auto &settings = step.at("settings");
    const int previous = int(i) - 1;
    const bool load = op == Primitive::multiply;
    if (!loaded && !load)
      check(op == Primitive::reshape);
    check(step.at("args") == (load ? Json::array({previous, -3}) : Json::array({previous})));
    std::array operands{result, weight};
    auto in = Inputs(operands).first(load ? 2 : 1);
    auto inf = factory.checked_infer(kind, in, settings);
    check(inf.output_descs.size() == 1 && compact(inf.output_descs[0]));
    const auto &out = inf.output_descs[0];
    if (!loaded && !load) {
      check(inf.in_place.size() == 1 && inf.in_place[0].read_only_alias &&
            out.dtype == D::F32 && out.num_elements() == result.num_elements());
    } else if (load) {
      check(!loaded && result.shape == expected && out.shape == expected && out.dtype == D::CF32 &&
            factory.pointwise(in, settings).has_value());
      loaded = true;
    } else if (!transformed) {
      check(op == Primitive::fourier2 && planning::valid_fft_controls(settings) &&
            !settings.value("inverse", false) && settings.value("allow_load_callback", true) &&
            settings.value("allow_store_callback", true) && !settings.value("prefer_fp16", false) &&
            out.shape == expected && out.dtype == D::CF32);
      auto norm = settings.value("norm", "backward");
      check(norm == "backward" || norm == "ortho");
      if (norm == "ortho")
        plan.scale = 1.f / std::sqrt(float(weight.num_elements()));
      transformed = true;
    } else {
      check(!plan.magnitude && op == Primitive::magnitude && out.shape == expected &&
            out.dtype == D::F32 && factory.pointwise(in, settings).has_value());
      plan.magnitude = true;
    }
    result = out;
  }
  check(transformed);
  return {plan, product.ports, result};
}

struct TransformTask final : hc::ISyncTask, hc::fusion::ExecutionPath {
  std::array<int, 2> ports;
  ProjectFFTLaunch   launch;
  hc::Tensor         rows;
  TransformTask(const TransformPlan &plan, cudaStream_t stream)
      : ports(plan.ports), launch(make_project_fft(plan.kernel, stream)),
        rows(hc::TDesc(plan.output.shape, hc::DType::CF32, hc::MemLoc::Device)) {}
  std::string_view execution_path() const override { return project_path; }
  template <class Context> void run(Context &ctx) {
    launch(ctx.inputs[ports[1]].data(), reinterpret_cast<const float *>(ctx.inputs[ports[0]].data()),
           reinterpret_cast<const float2 *>(ctx.inputs[2].data()), nullptr,
           static_cast<float2 *>(rows.data()), ctx.outputs[0].data());
  }
  hc::OpResult execute(hc::SyncCtx &ctx) override {
    run(ctx);
    return hc::OpResult::Ok;
  }
  bool supports_cuda_graph() const noexcept override { return true; }
  void record_cuda_graph(hc::CudaGraphCtx &ctx) override { run(ctx); }
};

class Optimizer final : public hc::ISyncTaskFactory, public OfferProvider {
  const hc::Registry   &registry;
  hc::Registry::SyncPtr fallback;

public:
  Optimizer(const hc::Registry &reg, hc::Registry::SyncPtr base)
      : registry(reg), fallback(std::move(base)) {}
  // Only algebra maps support signed inputs. Other recipes retain their own layout checks.
  bool            supports_negative_strides() const noexcept override { return true; }
  hc::InferResult infer(Inputs in, const Json &settings) const override {
    if (settings.value("host", "") == "project_fft") {
      auto plan = transform_plan(registry, in, settings);
      return {{in.begin(), in.end()}, {plan.output}, {}, std::vector<bool>(in.size()),
              {false}, hc::TaskKind::Sync};
    }
    if (settings.value("host", "") == "spectral")
      return spectral::infer(in, settings);
    if (settings.value("host", "") != "algebra")
      return fallback->checked_infer("CooperativeFusion", in, settings);
    auto            plan = resolve(registry, in, settings);
    std::vector<hc::TDesc> outputs;
    for (auto index : plan.exports)
      outputs.push_back(plan.desc(index));
    hc::InferResult result{plan.inputs, std::move(outputs), {}, std::vector<bool>(in.size()),
                           std::vector<bool>(plan.exports.size()), hc::TaskKind::Sync};
    result.specialize_scalar_inputs = !plan.u8_product && !plan.backend && !plan.broadcast;
    return result;
  }
  TaskPtr create(Inputs in, const Json &settings, const hc::SyncCreateCtx &ctx) const override {
    if (settings.value("host", "") == "project_fft")
      return std::make_unique<TransformTask>(transform_plan(registry, in, settings), ctx.stream);
    if (settings.value("host", "") == "spectral")
      return spectral::create(in, settings, ctx);
    if (settings.value("host", "") != "algebra")
      return fallback->create(in, settings, ctx);
    auto plan = resolve(registry, in, settings);
    if (plan.u8_product && !plan.source_rounding)
      return make_u8_product(in, plan.ports, ctx);
    if (plan.backend)
      return std::make_unique<ProductTask>(plan, ctx);
    if (plan.broadcast)
      return make_broadcast(plan, plan.broadcast->reduction, plan.broadcast->mean, ctx);
    if (!plan.sums.empty())
      return make_sums(plan, plan.exports, plan.sums, ctx);
    return make_map(plan, plan.exports, ctx);
  }
  void propose_regions(const Graph &, std::span<const Vertex>, std::vector<Offer> &) const override;
};

struct Proposal {
  std::vector<Vertex> nodes;
  bool                product{}, specialize{}, horizontal{};
  size_t              sums{};
  bool                plane{};
};

// Build one expression on each side of the change of iteration domain.
// Other readers keep their exports. Stop at a shared map producer so that
// independent reductions can still share it in a horizontal schedule.
void plane_maps(const Graph &g, Vertex sum, const std::map<Vertex, Law> &laws,
                const std::map<Vertex, size_t> &rank, std::vector<Proposal> &proposals) {
  const auto &field  = g[sum].infer.input_descs.front();
  const auto &result = g[sum].infer.output_descs.front();
  auto map = [&](Vertex v, const hc::TDesc &domain) {
    auto it = laws.find(v);
    if (it == laws.end() || it->second == Law::permutation || it->second == Law::product ||
        is_extremum(it->second))
      return false;
    const auto &i = g[v].infer;
    return i.in_place.empty() && compact(i.output_descs.front()) &&
           i.output_descs.front().shape == domain.shape &&
           std::ranges::none_of(i.owned_inputs, [](bool x) { return x; }) &&
           std::ranges::none_of(i.owned_outputs, [](bool x) { return x; });
  };
  std::vector<Vertex> nodes{sum};
  std::set<Vertex> seen{sum};
  bool multiple_inputs = false;
  for (size_t i = 0; i < nodes.size() && nodes.size() < limit; ++i)
    for (auto e : boost::make_iterator_range(in_edges(nodes[i], g))) {
      auto u = source(e, g);
      if (nodes.size() == limit || seen.contains(u) || !map(u, field))
        continue;
      auto other = [&](auto edge) {
        auto user = target(edge, g);
        return !seen.contains(user) && !g[user].infer.output_descs.empty();
      };
      if (std::ranges::any_of(boost::make_iterator_range(out_edges(u, g)), other))
        continue;
      seen.insert(u);
      nodes.push_back(u);
      multiple_inputs |= in_degree(u, g) > 1;
    }

  auto last = sum;
  while (nodes.size() < limit) {
    std::optional<Vertex> next;
    for (auto e : boost::make_iterator_range(out_edges(last, g))) {
      auto user = target(e, g);
      if (!map(user, result))
        continue;
      if (next && *next != user) {
        next.reset();
        break;
      }
      next = user;
    }
    if (!next)
      break;
    // Keep an independent full-sized sibling expression available to
    // other covers. A scalar side input can be supplied on either port.
    bool compatible = true;
    for (auto edge : boost::make_iterator_range(in_edges(*next, g)))
      if (source(edge, g) != last && g[edge].desc.num_elements() != 1)
        compatible = false;
    if (!compatible)
      break;
    last = *next;
    nodes.push_back(last);
  }
  if (!multiple_inputs && last == sum)
    return; // The ordinary unary host covers the one-input case.
  std::ranges::sort(nodes, {}, [&](Vertex v) { return rank.at(v); });
  proposals.push_back({.nodes = std::move(nodes), .plane = true});
}

// Equal-domain scalar tasks can share a launch through either a dependency
// or a common input port. Keep dependency edges intact: the normal contraction
// check still rejects a component crossed by an intervening external task.
void horizontal_maps(const Graph &g, std::span<const Vertex> order,
                     const std::map<Vertex, Law> &laws, const std::map<Vertex, size_t> &rank,
                     const std::vector<Vertex> &sums, std::vector<Proposal> &proposals) {
  std::vector<Vertex> parent(num_vertices(g));
  std::vector<size_t> count(num_vertices(g));
  auto root = [&](Vertex v) {
    while (parent[v] != v)
      v = parent[v];
    return v;
  };
  auto join = [&](Vertex a, Vertex b) {
    a = root(a);
    b = root(b);
    if (a == b)
      return true;
    if (count[a] + count[b] > limit)
      return false;
    if (count[a] < count[b])
      std::swap(a, b);
    parent[b] = a;
    count[a] += count[b];
    return true;
  };
  auto owns = [](const auto &ports) { return std::ranges::any_of(ports, [](bool b) { return b; }); };
  std::map<Port, Vertex> reader;
  for (auto v : order) {
    if (!laws.contains(v))
      continue;
    const auto &inf = g[v].infer;
    auto law = laws.at(v);
    if (law == Law::permutation || law == Law::product || is_extremum(law) ||
        !inf.in_place.empty() || owns(inf.owned_inputs) || owns(inf.owned_outputs) ||
        !compact(inf.output_descs.front()))
      continue;
    parent[v] = v;
    count[v]  = 1;
    for (auto edge : boost::make_iterator_range(in_edges(v, g))) {
      auto u = source(edge, g);
      auto p = g[edge].spec.out_idx;
      // Prepared values may be replicated into independent packet sections.
      // For async producers the port identifies a single consumer group.
      if (g[u].on_change || g[u].infer.constness == hc::ConstInferenceState::Constant ||
          g[u].infer.output_descs.at(p).shape != inf.output_descs.front().shape)
        continue;
      if (count[u])
        join(v, u);
      auto [it, first] = reader.try_emplace(Port{u, p}, v);
      if (!first && !join(v, it->second))
        it->second = v;
    }
  }
  std::map<Vertex, std::vector<Vertex>> groups;
  for (auto v : order)
    if (count[v] && count[root(v)] > 1)
      groups[root(v)].push_back(v);
  for (auto &[_, nodes] : groups)
    proposals.push_back({.nodes = std::move(nodes), .horizontal = true});

  // A direct field sum can join a mapped sum on the same input port. Within
  // each group keep just the requested reductions and their map ancestors.
  std::map<Port, std::vector<Vertex>> sinks;
  for (auto v : sums) {
    const auto &inf = g[v].infer;
    if (!inf.in_place.empty() || owns(inf.owned_inputs) || owns(inf.owned_outputs))
      continue;
    auto port = spectral::input(g, v, 0);
    auto u    = port.first;
    if (g[u].on_change || g[u].infer.constness == hc::ConstInferenceState::Constant)
      continue;
    if (count[u])
      port = {root(u), -1};
    else if (reader.contains(port))
      port = {root(reader.at(port)), -1};
    sinks[port].push_back(v);
  }
  for (const auto &[group, endpoints] : sinks) {
    for (size_t first = 0; first < endpoints.size();) {
      auto remaining = endpoints.size() - first;
      auto lanes     = std::min<size_t>(GlobalSum::max_lanes, remaining);
      if (remaining == lanes + 1)
        --lanes; // Leave a pair instead of a singleton.
      std::vector<Vertex> nodes(endpoints.begin() + first, endpoints.begin() + first + lanes);
      first += lanes;
      std::set<Vertex> seen;
      for (size_t i = 0; i < nodes.size(); ++i)
        for (auto e : boost::make_iterator_range(in_edges(nodes[i], g))) {
          auto u = source(e, g);
          if (count[u] && group == Port{root(u), -1} && seen.insert(u).second)
            nodes.push_back(u);
        }
      if (nodes.size() < 2 || nodes.size() > limit)
        continue;
      std::ranges::sort(nodes, {}, [&](Vertex v) { return rank.at(v); });
      proposals.push_back({.nodes = std::move(nodes), .horizontal = lanes > 1, .sums = lanes});
    }
  }
}

// A downstream decision can amplify even a one-ULP difference. Follow all
// aliases and transports, using the arithmetic contract of each alternative.
bool compatible_readers(const Graph &g, const hc::Registry &registry, Vertex product,
                        Readers readers) {
  std::set<Vertex> seen;
  std::vector<Vertex> pending{product};
  while (!pending.empty()) {
    auto v = pending.back();
    pending.pop_back();
    for (auto e : boost::make_iterator_range(out_edges(v, g))) {
      auto u = target(e, g);
      const auto &inf = g[u].infer;
      bool view = inf.input_descs.size() == 1 && inf.output_descs.size() == 1 &&
                  inf.in_place.size() == 1 && inf.in_place[0].read_only_alias;
      auto op = planning::primitive(registry, g[u].spec);
      bool reindex = op == Primitive::reshape || op == Primitive::copy ||
                     op == Primitive::shift || op == Primitive::permute ||
                     op == Primitive::concatenate || op == Primitive::slice ||
                     (op == Primitive::gather && g[e].spec.in_idx == 0);
      // Only allow non-expansive maps. Even a constant scale factor can
      // overflow after reassociation. A later decision still vetoes the sum.
      bool simple = readers != Readers::transport &&
                    (op == Primitive::magnitude ||
                     (op == Primitive::clip && g[e].spec.in_idx == 0));
      if (!view && !reindex && !simple &&
          !dynamic_cast<const hc::TensorTransport *>(&registry.get(g[u].spec.kind)))
        return false;
      if (seen.insert(u).second)
        pending.push_back(u);
    }
  }
  return true;
}

bool shared_packet(const Graph &g, const hc::Registry &registry, Vertex v) {
  const auto &inf = g[v].infer;
  // Reading bytes from an existing shared packet does not require the
  // input and output batch sizes to match. Moving a conversion across the
  // queue still requires packet_queue(), including its parameter contract.
  return inf.kind == hc::TaskKind::Async && inf.read_only_outputs &&
         inf.output_descs.size() > 1 && inf.output_groups.size() == inf.output_descs.size() &&
         inf.owned_inputs == std::vector<bool>{true} &&
         inf.owned_outputs == std::vector<bool>(inf.output_descs.size(), true) &&
         in_degree(v, g) == 1 &&
         dynamic_cast<const hc::TensorTransport *>(&registry.get_async(g[v].spec.kind));
}

void regions(const Graph &g, const hc::Registry &registry, std::span<const Vertex> order,
             std::vector<Offer> &offers, const planning::Values *product_facts = nullptr) {
  const bool plan_products = product_facts != nullptr;
  std::map<Vertex, Law>                 laws;
  std::map<Vertex, size_t>              rank;
  std::map<Vertex, std::vector<size_t>> byte_readers;
  std::vector<Vertex>                   sums, planes;
  for (auto v : order) {
    rank.emplace(v, rank.size());
    const auto &node = g[v];
    if (node.on_change || !node.infer.requires_semi_constant_inputs.empty() ||
        node.infer.constness == hc::ConstInferenceState::Constant ||
        !registry.is_sync_registered(node.spec.kind) || node.infer.output_descs.size() != 1 ||
        in_degree(v, g) != node.infer.input_descs.size())
      continue;
    const auto &f    = registry.get_sync(node.spec.kind);
    if (!plan_products && dynamic_cast<const GlobalSum *>(&f) &&
        node.infer.input_descs.size() == 1) {
      auto &x = node.infer.input_descs.front();
      auto &y = node.infer.output_descs.front();
      if (GlobalSum::supports(x, y))
        sums.push_back(v);
      else if (plane_order(x, y, node.spec.settings))
        planes.push_back(v);
    }
    auto       *meta = dynamic_cast<const Metadata *>(&f);
    if (!meta)
      continue;
    auto law = meta->law();
    if (law == Law::product || law == Law::permutation || is_extremum(law) ||
        f.pointwise(node.infer.input_descs, node.spec.settings))
      laws[v] = law;
  }
  std::vector<Proposal> proposals;
  for (auto root : order) {
    if (!laws.contains(root) || laws.at(root) == Law::permutation || is_extremum(laws.at(root)))
      continue;
    bool product      = laws.at(root) == Law::product;
    if (product && !planning::default_product_math(g[root].spec.settings))
      continue;
    bool real_product = product && g[root].infer.output_descs.front().dtype == hc::DType::F32;
    if (plan_products != (product && !real_product))
      continue;
    // cuBLAS may use a different reduction order when absorbing or moving
    // conjugations. Preserve the source layout before a branch or quantizer.
    if (product_facts && product_facts->at({root, 0}).decision_reader)
      continue;
    auto can_absorb = [&](Vertex v) {
      auto law = laws.at(v);
      if (!product)
        return law != Law::product;
      if (real_product && planning::primitive(registry, g[v].spec) == Primitive::convert)
        return g[v].infer.input_descs.front().dtype == hc::DType::U8;
      return out_degree(v, g) == 1 && (law == Law::conjugate || law == Law::permutation);
    };
    auto last = root;
    if (product) {
      while (out_degree(last, g) == 1) {
        auto next = target(*out_edges(last, g).first, g);
        if (!laws.contains(next) || laws.at(next) != Law::conjugate)
          break;
        last = next;
      }
    }
    auto earlier = [&](Vertex a, Vertex b) { return rank.at(a) < rank.at(b); };
    std::set<Vertex, decltype(earlier)> members(earlier);
    // Visit users before producers. An intermediate may be read repeatedly,
    // provided every use is inside this offer.
    std::set<Vertex, decltype(earlier)> frontier(earlier);
    auto shared    = !product ? broadcast_operands(g, root, registry) : std::nullopt;
    bool broadcast = shared && planning::primitive(registry, g[shared->first].spec) == Primitive::convert &&
                     g[shared->first].infer.input_descs.size() == 1 &&
                     byte_stack(g[shared->first].infer.input_descs.front());
    // Outside the single-pass domain, specialize only the indexing in the
    // final scalar combination. Larger regions still have priority over this map.
    bool specialize = shared && !broadcast;
    if (broadcast)
      members.insert({shared->first, shared->second, root});
    else
      frontier.insert(root);
    while (!frontier.empty() && members.size() < limit) {
      auto v = *frontier.rbegin();
      frontier.erase(v);
      if (v != root) {
        if (!laws.contains(v))
          continue;
        auto law = laws.at(v);
        if (!can_absorb(v))
          continue;
        // A shared phase screen is evaluated once per pixel. Inlining the exponential
        // across a broadcast would repeat its trigonometry for every plane.
        if (planning::primitive(registry, g[v].spec) == Primitive::exponential &&
            g[v].infer.output_descs[0].num_elements() <
                g[root].infer.output_descs[0].num_elements())
          continue;
        if (std::ranges::any_of(boost::make_iterator_range(out_edges(v, g)),
                                [&](auto edge) { return !members.contains(target(edge, g)); }))
          continue;
        if (product && law == Law::permutation) {
          auto u = source(*in_edges(v, g).first, g);
          if (!laws.contains(u) || !can_absorb(u))
            continue;
        }
        if (is_extremum(law) &&
            (g[v].infer.output_descs[0].num_elements() != 1 ||
             g[v].infer.input_descs[0].shape != g[root].infer.output_descs[0].shape))
          continue;
      }
      members.insert(v);
      for (auto e : boost::make_iterator_range(in_edges(v, g)))
        frontier.insert(source(e, g));
    }
    for (auto v = root; v != last && members.size() < limit;) {
      v = target(*out_edges(v, g).first, g);
      members.insert(v);
    }
    if ((members.size() < 2 && !specialize) || !members.contains(last))
      continue;
    proposals.push_back({{members.begin(), members.end()}, product, specialize});
  }
  if (!plan_products)
    horizontal_maps(g, order, laws, rank, sums, proposals);
  for (auto v : planes)
    plane_maps(g, v, laws, rank, proposals);
  for (auto &[nodes, product, specialize, horizontal, lanes, plane] : proposals) {
    Offer offer;
    offer.replacement      = g[nodes.back()].spec;
    offer.replacement.kind = "CooperativeFusion";
    auto &recipe           = offer.replacement.settings =
        Json{{"host", "algebra"}, {"exports", Json::array()}};
    if (horizontal)
      recipe["horizontal"] = true;
    if (lanes)
      recipe["joint_sums"] = lanes;
    if (plane)
      recipe["plane_sum"] = true;
    std::map<Vertex, int> indices;
    for (size_t i = 0; i < nodes.size(); ++i)
      indices.emplace(nodes[i], static_cast<int>(i));
    offer.nodes = std::move(nodes);
    for (auto v : offer.nodes) {
      bool live = !out_degree(v, g) ||
                  std::ranges::any_of(boost::make_iterator_range(out_edges(v, g)), [&](auto edge) {
                    return !indices.contains(target(edge, g));
                  });
      if (live) {
        offer.outputs[{v, 0}] = static_cast<int>(recipe["exports"].size());
        recipe["exports"].push_back(indices.at(v));
      }
      std::vector<int> args(g[v].infer.input_descs.size());
      for (auto e : boost::make_iterator_range(in_edges(v, g))) {
        auto u = source(e, g);
        int  p = g[e].spec.in_idx;
        if (indices.contains(u))
          args[p] = indices.at(u);
        else {
          Port from{u, g[e].spec.out_idx};
          auto pos  = std::ranges::find(offer.inputs, from);
          int  port = static_cast<int>(pos - offer.inputs.begin());
          if (pos == offer.inputs.end())
            offer.inputs.push_back(from);
          offer.bindings[{v, p}] = port;
          args[p]                = -1 - port;
        }
      }
      recipe["absorbed"].push_back(g[v].spec.name);
      recipe["stages"].push_back(
          {{"kind", g[v].spec.kind}, {"settings", g[v].spec.settings}, {"args", args}});
    }
    if (offer.inputs.empty() || (horizontal && offer.outputs.size() < 2))
      continue;
    // A caller can explicitly request a correctly rounded integer Gram
    // or an F32 FMA projection even when downstream arithmetic is sensitive.
    // Ordinary matmul retains its original SGEMM rounding contract.
    if (product && !plan_products &&
        g[offer.nodes.back()].spec.settings.value("allow_u8_rounding", Json(false)) != true &&
        !compatible_readers(g, registry, offer.nodes.back(), Readers::transport))
      recipe["source_rounding"] = true;
    if (product && plan_products) {
      // Only a proven conjugation invariant can hide the sign of a
      // cancelled imaginary component. An exported value has no such proof.
      auto last = offer.nodes.back();
      if (!out_degree(last, g) ||
          !std::ranges::all_of(boost::make_iterator_range(out_edges(last, g)), [&](auto e) {
            auto reader = laws.find(target(e, g));
            return reader != laws.end() && reader->second == Law::invariant;
          }))
        recipe["preserve_imaginary_sign"] = true;
    }
    std::vector<hc::TDesc> inputs;
    for (auto [v, p] : offer.inputs)
      inputs.push_back(g[v].infer.output_descs.at(p));
    try {
      auto plan = resolve(registry, inputs, recipe);
      if (product) {
        if (plan.u8_product) {
          auto gram      = plan.inputs.size() == 1;
          auto path      = gram ? "cuda-u8-gram" : "cuda-u8-projection";
          auto algorithm = plan.source_rounding ? "source SGEMM" : gram ? "wide integer" : "FP32 FMA";
          recipe["u8_product"]                   = true;
          recipe["algorithm"]                    = algorithm;
          recipe["annotations"][path]["summary"] = algorithm;
          if (plan.source_rounding)
            recipe["scratch_bytes"] = bytes(plan.stages.at(plan.u8_product->cast).output);
          auto [v, p]          = offer.inputs.at(plan.ports[1]);
          bool private_reader  = true;
          // A shared view still identifies its queue. Stopping at that view
          // would incorrectly treat its Gram as a standalone product.
          for (;;) {
            const auto &aliases = g[v].infer.in_place;
            auto        alias   = std::ranges::find(aliases, p, &hc::InPlace::out_idx);
            if (alias == aliases.end())
              break;
            private_reader &= alias->read_only_alias && out_degree(v, g) == 1;
            std::tie(v, p) = spectral::input(g, v, alias->in_idx);
          }
          if (g[v].infer.kind == hc::TaskKind::Async && g[v].infer.output_descs.size() > 1) {
            if (!shared_packet(g, registry, v))
              continue;
            int uses = 0;
            for (auto edge : boost::make_iterator_range(out_edges(v, g)))
              uses += g[edge].spec.out_idx == p;
            if (!private_reader || uses != 1)
              continue;
            byte_readers[v].push_back(offers.size());
          }
        }
        recipe["transforms"]        = plan.placement.transforms;
        recipe["absorbable"]        = plan.absorbable;
        recipe["extra_bytes"]       = plan.placement.cost.bytes;
        recipe["extra_launches"]    = plan.placement.cost.launches;
        recipe["original_bytes"]    = plan.baseline.bytes;
        recipe["original_launches"] = plan.baseline.launches;
      } else {
        Cost original;
        for (const auto &stage : plan.stages) {
          if (stage.law == Law::permutation)
            continue;
          uint64_t reads = 0;
          for (auto it = stage.args.begin(); it != stage.args.end(); ++it)
            if (std::find(stage.args.begin(), it, *it) == it)
              reads += bytes(plan.desc(*it));
          // A compact global sum always uses a final block. Extrema need
          // one only when the first pass has multiple blocks.
          const bool sum = lanes && !stage.scalar;
          if (sum || is_extremum(stage.law)) {
            auto n      = plan.desc(stage.args.front()).num_elements();
            auto blocks = GlobalSum::blocks(n);
            if (sum || blocks > 1) {
              auto partial = blocks * sizeof(float);
              if (sum)
                recipe["scratch_bytes"] = lanes * partial;
              original.pass(reads, partial);
              reads = partial;
            }
          }
          original.pass(reads, bytes(stage.output));
        }
        auto fused = map_cost(plan, g, offer);
        if (!specialize && (original.launches < 2 || !(fused < original)))
          continue;
        recipe["original_bytes"]     = original.bytes;
        recipe["original_launches"]  = original.launches;
        recipe["estimated_bytes"]    = fused.bytes;
        recipe["estimated_launches"] = fused.launches;
      }
      offers.push_back(std::move(offer));
    } catch (const std::invalid_argument &) {
      // Retain original nodes when layouts, reductions or costs rule out this offer.
    }
  }
  if (byte_readers.empty())
    return;
  // An integer Gram rounds only once. Require an uncontested private product
  // on every reader. Only the product escapes, so contraction cannot introduce
  // a cycle. Tile discovery cannot absorb these matrix-only cast consumers.
  std::vector<size_t> candidates(num_vertices(g));
  for (const auto &offer : offers)
    if (offer.rejection.empty())
      for (auto v : offer.nodes)
        ++candidates[v];
  for (const auto &[queue, readers] : byte_readers) {
    auto eligible = [&](size_t i) {
      return matches_boundary(g, offers[i]) &&
             std::ranges::all_of(offers[i].nodes, [&](Vertex v) { return candidates[v] == 1; });
    };
    if (readers.size() != g[queue].infer.output_descs.size() ||
        !std::ranges::all_of(readers, eligible))
      for (auto i : readers)
        offers[i].rejection = "Incomplete byte-product coverage of shared packet";
  }
}

void Optimizer::propose_regions(const Graph &g, std::span<const Vertex> order,
                                std::vector<Offer> &offers) const {
  planning::recover(g, offers);
  spectral::propose(g, registry, order, offers);
  regions(g, registry, order, offers);
}

// Compose only already accepted offers. An exported intermediate or a second
// consumer must keep its own allocation and disqualifies this composition.
void compose_transforms(const Graph &g, const hc::Registry &registry, std::vector<Offer> &offers,
                        const std::vector<bool> &sensitive) {
  std::map<Port, const Offer *> products;
  for (const auto &offer : offers) {
    const auto &s = offer.replacement.settings;
    if (offer.rejection.empty() && offer.inputs.size() == 2 && offer.outputs.size() == 1 &&
        s.value("host", "") == "algebra" && s.value("u8_product", false) &&
        matches_boundary(g, offer))
      products.emplace(offer.outputs.begin()->first, &offer);
  }
  std::optional<std::vector<bool>> protected_inputs;
  std::vector<Offer> composed;
  for (auto &fft : offers) {
    const auto &settings = fft.replacement.settings;
    if (!fft.rejection.empty() || !settings.contains("fft2_work"))
      continue;
    const auto anchor = fft.nodes.at(settings.at("anchor").get<size_t>());
    if (sensitive[anchor])
      fft.rejection = "A downstream decision requires the source product or FFT order";
    if (products.empty() || settings.value("anchor", -1) != 1 ||
        fft.inputs.size() != 2 || fft.outputs.size() != 1 ||
        fft.nodes.size() > 3 || !settings.at("fft2_work").at("callbacks").get<bool>() ||
        !matches_boundary(g, fft))
      continue;
    auto port = fft.inputs.front();
    std::vector<Vertex> views;
    while (!products.contains(port) && views.size() < limit) {
      auto v = port.first;
      const auto &inf = g[v].infer;
      if (inf.kind != hc::TaskKind::Sync || inf.in_place.size() != 1 ||
          !inf.in_place[0].read_only_alias || inf.input_descs.size() != 1 ||
          inf.output_descs.size() != 1 || in_degree(v, g) != 1 || out_degree(v, g) != 1 ||
          planning::primitive(registry, g[v].spec) != Primitive::reshape ||
          !compact(inf.output_descs[0]))
        break;
      views.push_back(v);
      port = spectral::input(g, v, 0);
    }
    if (!products.contains(port) || out_degree(port.first, g) != 1)
      continue;
    // A caller may allow a different FP32 order only when both operations
    // compose. Keep the ordinary FFT veto and standalone SGEMM intact.
    const auto &rounding = g[port.first].spec.settings;
    const bool scoped = rounding.value("_allow_product_fft_rounding", Json(false)) == true;
    if (!scoped && (sensitive[anchor] || rounding.value("allow_u8_rounding", Json(false)) != true))
      continue;
    if (sensitive[anchor]) {
      if (!protected_inputs)
        protected_inputs = planning::decision_inputs(g, registry, true);
      if (protected_inputs->at(anchor))
        continue;
    }
    const auto &product = *products.at(port);
    Offer joined = product;
    joined.replacement = fft.replacement;
    joined.outputs = fft.outputs;
    joined.inputs.push_back(fft.inputs[1]);
    joined.bindings[{fft.nodes.front(), 1}] = 2;
    joined.nodes.insert(joined.nodes.end(), views.rbegin(), views.rend());
    joined.nodes.insert(joined.nodes.end(), fft.nodes.begin(), fft.nodes.end());
    if (!matches_boundary(g, joined))
      continue;
    const auto &source = product.replacement.settings;
    const auto &matrix = g[port.first].infer.output_descs.at(port.second);
    const auto k = matrix.shape[matrix.rank() - 2];
    const int group = rows_per_block(k);
    auto &recipe = joined.replacement.settings =
        Json{{"host", "project_fft"}, {"group", group}, {"algorithm", "FP32 FMA"},
             {"product_steps", product.nodes.size()}, {"u8_product", true},
             {"stages", source.at("stages")}, {"absorbed", source.at("absorbed")},
             {"exports", {joined.nodes.size() - 1}}};
    for (size_t i = product.nodes.size(); i < joined.nodes.size(); ++i) {
      const auto &node = g[joined.nodes[i]].spec;
      auto args = Json::array({i - 1});
      if (joined.nodes[i] == fft.nodes.front())
        args.push_back(-3);
      recipe["absorbed"].push_back(node.name);
      recipe["stages"].push_back({{"kind", node.kind}, {"settings", node.settings}, {"args", args}});
    }
    std::vector<hc::TDesc> inputs;
    for (auto [v, p] : joined.inputs)
      inputs.push_back(g[v].infer.output_descs.at(p));
    try {
      auto plan = transform_plan(registry, inputs, recipe);
      if (Json(plan.output) != Json(g[fft.nodes.back()].infer.output_descs.front()))
        continue;
      auto scratch = plan.output.num_elements() * sizeof(float2);
      recipe["scratch_bytes"] = scratch;
      recipe["estimated_bytes"] = bytes(inputs[0]) + bytes(inputs[1]) + bytes(inputs[2]) +
                                  2 * scratch + bytes(plan.output);
      recipe["estimated_launches"] = 2;
      recipe["annotations"][project_path]["summary"] =
          std::format("FP32 FMA, {} rows per block, two FFT axes", group);
      composed.push_back(std::move(joined));
    } catch (const std::invalid_argument &) {
      // Retain both independent offers.
    } catch (const Json::exception &) {
      // Unrecognized operator controls.
    }
  }
  // Longer FFT offers (including the store) retain discovery priority.
  offers.insert(offers.begin(), std::make_move_iterator(composed.begin()),
                std::make_move_iterator(composed.end()));
}

// Try a byte queue instead of a float queue. Move each cast to the first
// non-view consumer so region discovery can prove that all casts disappear.
// Only a sole upload producer may hand ownership to the queue.
bool sink_packet_cast(Graph &g, const hc::Registry &registry, Vertex queue,
                      std::map<Vertex, std::string> &casts) {
  auto       cast     = spectral::input(g, queue, 0).first;
  const auto original = g[cast];
  if (planning::primitive(registry, original.spec) != Primitive::convert ||
      original.on_change || out_degree(cast, g) != 1 ||
      original.infer.input_descs.front().dtype != hc::DType::U8 ||
      original.infer.output_descs.front().dtype != hc::DType::F32 ||
      original.spec.settings.value("strategy", "Real") != "Real")
    return false;
  auto        upload   = spectral::input(g, cast, 0);
  const auto &bytes    = original.infer.input_descs.front();
  const auto &producer = g[upload.first].infer;
  if (producer.kind != hc::TaskKind::Sync || producer.input_descs.size() != 1 ||
      !dynamic_cast<const hc::TensorTransport *>(&registry.get_sync(g[upload.first].spec.kind)) ||
      g[upload.first].on_change || out_degree(upload.first, g) != 1 ||
      !producer.in_place.empty() || producer.owned_outputs.at(upload.second) ||
      producer.constness == hc::ConstInferenceState::Constant || !compact(bytes) ||
      bytes.shape.empty() || !planning::packet_queue(g, queue, bytes.shape.front()))
    return false;
  auto &q = g[queue];
  const int count = int(q.infer.output_descs.size());
  q.infer =
      registry.get_async(q.spec.kind).checked_infer(q.spec.kind, {&bytes, 1}, q.spec.settings);
  if (int(q.infer.output_descs.size()) != count)
    return false;
  clear_vertex(cast, g);
  add_edge(upload.first, queue, holoflow::runtime::EdgePlan{{upload.second, 0}, bytes}, g);
  std::set<std::string> names;
  for (auto v : boost::make_iterator_range(vertices(g)))
    names.insert(g[v].spec.name);
  for (int port = 0; port < count; ++port) {
    // Follow this reader's private, order-preserving aliases. The original
    // consumer layout and all other queue ports must stay unchanged.
    Vertex from = queue;
    int slot = port;
    auto matrix = g[queue].infer.output_descs.at(port);
    for (;;) {
      std::vector<Graph::edge_descriptor> users;
      for (auto edge : boost::make_iterator_range(out_edges(from, g)))
        if (g[edge].spec.out_idx == slot)
          users.push_back(edge);
      if (users.empty())
        return false;
      if (users.size() > 1)
        break;
      auto &view = g[target(users.front(), g)];
      auto &inf  = view.infer;
      if (view.on_change || inf.input_descs.size() != 1 || inf.output_descs.size() != 1 ||
          inf.in_place.size() != 1 || !inf.in_place.front().read_only_alias ||
          planning::primitive(registry, view.spec) == Primitive::opaque ||
          !compact(inf.output_descs.front()) ||
          inf.output_descs.front().num_elements() != matrix.num_elements())
        break;
      const auto &s = view.spec;
      inf = registry.get_sync(s.kind).checked_infer(s.kind, {&matrix, 1}, s.settings);
      if (inf.in_place.size() != 1 || !inf.in_place.front().read_only_alias ||
          inf.output_descs.size() != 1 || !compact(inf.output_descs.front()) ||
          inf.output_descs.front().dtype != hc::DType::U8)
        return false;
      g[users.front()].desc = matrix;
      matrix = inf.output_descs.front();
      from = target(users.front(), g);
      slot = 0;
    }
    auto copy = cast;
    if (port != 0) {
      auto node = original;
      node.spec.name += "_reader_" + std::to_string(port);
      while (!names.insert(node.spec.name).second)
        node.spec.name += "_";
      copy = add_vertex(std::move(node), g);
    }
    g[copy].infer = registry.get_sync(original.spec.kind)
                        .checked_infer(original.spec.kind, {&matrix, 1}, original.spec.settings);
    for (auto e : boost::make_iterator_range(out_edges(from, g))) {
      auto edge = g[e];
      if (edge.spec.out_idx != slot)
        continue;
      edge.spec.out_idx = 0;
      add_edge(copy, target(e, g), edge, g);
    }
    remove_out_edge_if(from, [&](auto e) { return g[e].spec.out_idx == slot; }, g);
    add_edge(from, copy, holoflow::runtime::EdgePlan{{slot, 0}, matrix}, g);
    casts.emplace(copy, original.spec.name);
  }
  return true;
}
} // namespace

void planning::alternatives(const Graph &g, const hc::Registry &registry,
                            std::span<const Vertex> order, Values &facts,
                            std::vector<Offer> &offers) {
  for (auto v : order) {
    if (g[v].on_change || g[v].infer.output_descs.size() != 1 ||
        facts.at({v, 0}).op != Primitive::fourier || spectral::constant(g, v) ||
        !facts.at({v, 0}).reflection || facts.at({v, 0}).decision_reader)
      continue;
    try {
      spectral::hermitian(g, registry, v, order, facts, offers);
    } catch (const std::invalid_argument &) {
      // The physical graph remains dense when the layout cannot be lowered.
    } catch (const Json::exception &) {
      // Unrecognized FFT settings.
    }
  }
  regions(g, registry, order, offers, &facts);
}
} // namespace numpy::opt

namespace numpy {
bool detail::supports_weighted_fft2_product(size_t batches, size_t inner, size_t rows,
                                            size_t height, size_t width) {
  if (inner != 32 || batches > INT_MAX || rows > inner || height > INT_MAX || width > INT_MAX)
    return false;
  return opt::supports_project_fft({int(batches), int(height), int(width), int(rows),
                                    opt::rows_per_block(rows), int(inner * inner), 1, int(inner), true});
}

std::optional<holoflow::core::GraphSpec>
lower_cooperative(const holoflow::runtime::GraphPlan &g, const holoflow::core::Registry &registry) {
  using namespace holoflow::runtime::cooperative;
  // The legacy tile and transform hosts use a different reduction tree. A
  // compact scalar result must use the exact two-pass global tree. A strided
  // scalar result keeps its original warp tree. This also covers a partial
  // reduction with singleton dimensions on every unreduced axis.
  auto candidates = [&](const Graph &graph) {
    auto offers = discover(graph, registry);
    auto sensitive = opt::planning::decision_inputs(graph, registry);
    for (auto &offer : offers) {
      if (!offer.rejection.empty())
        continue;
      auto &recipe = offer.replacement.settings;
      auto host = recipe.value("host", "");
      auto schedule = recipe.value("schedule", "");
      if (host == "spectral" && schedule == "packed_pair") {
        if (sensitive[offer.nodes.back()])
          recipe["callbacks"] = false;
        if (!recipe.at("callbacks").get<bool>()) {
          auto packed = graph[offer.nodes.front()].infer.output_descs.front().logical_bytes();
          recipe["estimated_bytes"] = recipe.at("estimated_bytes").get<uint64_t>() + 2 * packed;
        }
      }
      if (host == "spectral" && (schedule == "sensor" || schedule == "hermitian") &&
          sensitive[offer.nodes.back()]) {
        offer.rejection = "A downstream decision requires the source FFT order";
        continue;
      }
      // Algebra sums use the original tree or an exact byte accumulator.
      // The weighted spectral backend checks the plane-sum layout itself.
      if (host == "algebra" || host == "spectral")
        continue;
      // Product epilogues implement the array sum's warp order. An unrelated
      // reduction can use a different primitive schedule even at the same
      // shape. Keep its original task unless it declares the matching tree.
      if (int anchor = recipe.value("anchor", -1); anchor >= 0) {
        const auto &host_spec = graph[offer.nodes.at(anchor)].spec;
        const auto &factory = registry.get(host_spec.kind);
        auto *backend = dynamic_cast<const holoflow::core::fusion::Host *>(&factory);
        const auto &last = graph[offer.nodes.back()].spec;
        const auto &sink = registry.get(last.kind);
        auto *reduction = dynamic_cast<const holoflow::core::fusion::Reduction *>(&sink);
        if (sensitive[offer.nodes.at(anchor)] && dynamic_cast<const opt::ProductBackend *>(&factory)) {
          offer.rejection = "A downstream decision requires the source product or FFT order";
          continue;
        }
        if (dynamic_cast<const opt::ProductBackend *>(&factory) && reduction) {
          if (!opt::compatible_readers(graph, registry, offer.nodes.back(),
                                       opt::Readers::nonexpansive)) {
            offer.rejection = "A dependent computation requires the source product order";
            continue;
          }
          // The fast row kernel bounds the norm of the dot product. A map
          // that amplifies one component independently (e.g. complex exp)
          // or raises the magnitude above degree two needs the source product.
          bool squared = false;
          for (size_t i = size_t(anchor) + 1; i + 1 < offer.nodes.size(); ++i) {
            auto op = opt::planning::primitive(registry, graph[offer.nodes[i]].spec);
            if (op == opt::Primitive::square) {
              if (squared) {
                offer.rejection = "Product epilogue exceeds the quadratic error bound";
                break;
              }
              squared = true;
              continue;
            }
            if (op != opt::Primitive::conjugate && op != opt::Primitive::magnitude) {
              offer.rejection = "Product epilogue needs a component-wise precision guarantee";
              break;
            }
          }
          if (!offer.rejection.empty())
            continue;
        }
        if (opt::planning::primitive(factory) == opt::Primitive::fourier2) {
          const auto &settings = host_spec.settings;
          if (!opt::planning::valid_fft_controls(settings)) {
            offer.rejection = "Unsupported FFT optimization controls";
            continue;
          }
          auto        norm     = settings.value("norm", "backward");
          auto        inverse  = settings.value("inverse", false);
          const auto &input = graph[offer.nodes.at(anchor)].infer.input_descs.front();
          bool        project = size_t(anchor + 1) < offer.nodes.size();
          bool        scale = !project && (input.shape.back() > 1 || input.shape[input.rank() - 2] > 1) &&
                              (norm == "ortho" || norm == (inverse ? "backward" : "forward"));
          recipe["fft2_work"] = {{"load", anchor > 0}, {"project", project}, {"scale", scale},
                                 {"reduction", reduction != nullptr},
                                 {"callbacks", settings.value("allow_store_callback", true) &&
                                                   (!anchor || settings.value("allow_load_callback", true))}};
        }
        if (backend && backend->supports_reduction_epilogue() && reduction &&
            !reduction->reduction(last.settings).mean) {
          if (dynamic_cast<const opt::ProductBackend *>(&factory)) {
            if (!dynamic_cast<const opt::GlobalSum *>(&sink))
              offer.rejection = "Product epilogue requires the source warp sum tree";
          } else if (!host_spec.settings.contains("allow_atomic_sum") ||
                     host_spec.settings.at("allow_atomic_sum") != true) {
            // Even nonnegative terms can overflow under a different order.
            // Keep the ordinary reduction and fuse any eligible map prefix.
            offer.rejection = "Unordered accumulation requires explicit opt-in";
          } else if (!opt::compatible_readers(graph, registry, offer.nodes.back(),
                                               opt::Readers::nonexpansive)) {
            offer.rejection = "A dependent computation requires the source reduction order";
          }
          if (!offer.rejection.empty())
            continue;
        }
      }
      for (auto v : offer.nodes) {
        const auto &node = graph[v];
        if (host == "tile" && dynamic_cast<const holoflow::core::fusion::Reduction *>(
                                  &registry.get(node.spec.kind))) {
          // A tile accumulates one time series per pixel in increasing
          // order. Only the source's adjacent-output schedule is identical.
          const auto &input = node.infer.input_descs.front();
          auto rows = node.infer.output_descs.front().num_elements();
          if (input.rank() != 3 || rows < 2 || input.shape.front() > 1024 ||
              (rows < 256 && input.shape.front() > 32)) {
            offer.rejection = "Tile cannot preserve the source block or split reduction";
            break;
          }
        }
        if (dynamic_cast<const opt::GlobalSum *>(&registry.get(node.spec.kind)) &&
            (host == "tile" || node.infer.output_descs.front().num_elements() == 1)) {
          offer.rejection = "Host cannot preserve the source sum tree";
          break;
        }
      }
    }
    opt::compose_transforms(graph, registry, offers, sensitive);
    return offers;
  };
  std::optional<Graph>                     plan;
  std::optional<holoflow::core::GraphSpec> result;
  std::map<Vertex, std::string>            moved;
  for (auto v : boost::make_iterator_range(vertices(g))) {
    if (!opt::shared_packet(g, registry, v) ||
        opt::planning::primitive(registry, g[source(*in_edges(v, g).first, g)].spec) !=
            opt::Primitive::convert)
      continue;
    Graph trial = plan ? *plan : g;
    auto  casts = moved;
    if (!opt::sink_packet_cast(trial, registry, v, casts))
      continue;
    auto offers   = candidates(trial);
    auto selected = opt::planning::select_cover(trial, offers);
    auto pending  = casts;
    for (auto offer : selected)
      if (offer->replacement.settings.value("u8_product", false))
        for (auto node : offer->nodes)
          pending.erase(node);
    // Neither a competing region nor an unsupported reader may leave behind
    // an extra conversion or change the precision of just the Gram product.
    if (pending.empty()) {
      for (auto &offer : offers)
        for (auto node : offer.nodes) {
          auto it = casts.find(node);
          const auto &name = trial[node].spec.name;
          if (it != casts.end() && name != it->second)
            offer.replacement.settings["annotations"]["origins"][name] = {it->second};
        }
      result = contract(trial, selected);
      plan   = std::move(trial);
      moved  = std::move(casts);
    }
  }
  if (result)
    return result;
  auto offers   = candidates(g);
  auto selected = opt::planning::select_cover(g, offers);
  if (selected.empty())
    return {};
  return contract(g, selected);
}

holoflow::core::Registry::SyncPtr optimizer(const holoflow::core::Registry   &registry,
                                            holoflow::core::Registry::SyncPtr fallback) {
  return std::make_unique<opt::Optimizer>(registry, std::move(fallback));
}
} // namespace numpy
