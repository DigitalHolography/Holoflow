// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#include "numpy/optimizer.hh"
#include "holoflow/runtime/cooperative_fusion.hh"
#include "planner.hh"
#include "range.cuh"
#include "region.hh"
#include <bit>
#include <format>

namespace numpy::opt {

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
    if (node.infer.output_descs.size() != 1 || in_degree(v, g) != node.infer.input_descs.size())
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
  auto result = infer(inputs, spec.settings);
  for (const auto &[port, index] : offer.outputs)
    if (Json(result.output_descs.at(index)) !=
        Json(g[port.first].infer.output_descs.at(port.second)))
      return;
  if (!annotations.is_null())
    spec.settings["annotations"] = std::move(annotations);
  offers.push_back(std::move(offer));
}

void sensor_fft(const Graph &g, Vertex fft, std::vector<Offer> &offers) {
  const auto &j    = g[fft].spec.settings;
  auto        cast = input(g, fft, 0).first;
  const int   axis = j.value("axis", 1);
  if (j.value("inverse", false) || j.value("norm", "backward") != "backward" ||
      (axis != 0 && axis != -3) || g[cast].spec.kind != "numpy.astype" ||
      out_degree(cast, g) != 1 || g[cast].infer.output_descs.front().dtype != D::F32 ||
      (g[cast].infer.input_descs.at(0).dtype != D::U8 &&
       g[cast].infer.input_descs.at(0).dtype != D::U16) ||
      g[cast].spec.settings.value("strategy", "Real") != "Real")
    return;
  Offer offer;
  offer.nodes = {cast, fft};
  bind_input(g, offer, cast, 0);
  offer.outputs[{fft, 0}] = 0;
  if (g[fft].spec.kind == "numpy._r2c") {
    if (j.contains("_alternative"))
      return;
    Json plan  = {{"compact_output", true},
                  {"bins", Json::array()},
                  {"temporal_norm", "backward"},
                  {"paired", false}};
    auto count = g[fft].infer.output_descs.front().shape[0];
    auto r2c =
        std::format("R2C | {} -> {} planes", g[fft].infer.input_descs.front().shape[0], count);
    Json notes = {
        {"cufft-r2c-load",
         {{"summary", "Compact Hermitian output"},
          {"stages", {"Temporal FFT load callback", r2c}}}},
        {"fft-r2c-separate",
         {{"summary", "Compact Hermitian output"}, {"stages", {"Conversion kernel", r2c}}}}};
    submit(g, std::move(offer), offers, "hermitian", j.value("allow_load_callback", true),
           std::move(plan), std::move(notes));
  } else
    submit(g, std::move(offer), offers, "sensor", j.value("allow_load_callback", true));
}

// ---- Hermitian expansion -----------------------------------------------------------------------

// Restrict expansion to the requested planes. Use inferred slice descriptors
// so negative bounds and empty slice fields follow the original normalization.
std::vector<int> select_planes(const Graph &g, Vertex &cursor, Offer &offer) {
  std::vector<int> bins;
  if (!out_degree(cursor, g))
    return bins;
  const auto &whole = g[cursor].infer.output_descs[0];
  auto        slice = target(*out_edges(cursor, g).first, g);
  if (g[slice].spec.kind == "numpy.take" && out_degree(cursor, g) == 1 &&
      g[slice].spec.settings.at("axis") == 0) {
    auto indices = input(g, slice, 1).first;
    if (g[indices].spec.kind != "numpy.array" || out_degree(indices, g) != 1 ||
        g[indices].infer.output_descs.front().rank() != 1)
      return bins;
    for (auto &value : g[indices].spec.settings.at("values")) {
      auto k = value.get<uint32_t>();
      if (k >= whole.shape[0])
        return {};
      bins.push_back(int(k));
    }
    offer.nodes.push_back(indices);
    offer.nodes.push_back(slice);
    cursor = slice;
    return bins;
  }
  if (g[slice].spec.kind != "numpy.slice" || out_degree(slice, g) != 1)
    return bins;
  auto  join = target(*out_edges(slice, g).first, g);
  auto &spec = g[join].spec;
  if (spec.kind != "numpy.copy" && spec.kind != "numpy.concatenate")
    return bins;
  int axis = spec.settings.value("axis", 0);
  if ((axis != 0 && axis != -3) || in_degree(join, g) != out_degree(cursor, g))
    return bins;
  for (int p = 0; p < int(in_degree(join, g)); ++p) {
    auto part = input(g, join, p).first;
    if (g[part].spec.kind != "numpy.slice" || input(g, part, 0).first != cursor ||
        out_degree(part, g) != 1)
      throw std::invalid_argument("Nonlocal slice");
    const auto &d = g[part].infer.output_descs[0];
    if (d.rank() != 3 || d.shape[1] != whole.shape[1] || d.shape[2] != whole.shape[2] ||
        d.strides != whole.strides || d.offset % whole.strides[0] != 0 ||
        bins.size() + d.shape[0] > whole.shape[0])
      throw std::invalid_argument("Non-planar slice");
    for (size_t i = 0; i < d.shape[0]; ++i)
      bins.push_back(int(d.offset / whole.strides[0] + i));
    offer.nodes.push_back(part);
  }
  offer.nodes.push_back(join);
  cursor = join;
  return bins;
}

// Describe the chosen work, including where the requested dense planes reappear.
// Task creation can still fall back to separate kernels after planning.
Json hermitian_notes(const Graph &g, const Offer &offer, size_t n, const Expansion &e,
                     const SpectrumWork &w, const SpectralCost &cost) {
  const auto unique = e.unique.size(), count = e.lookup.size();
  const bool expand_inverse = w.inverse && !w.preserved;
  const auto expand         = unique == count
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
      auto       &note = stages.emplace_back();
      if (spec.kind == "numpy.astype") {
        const auto src = g[v].infer.input_descs.front().dtype == D::U8 ? "U8" : "U16";
        note           = std::format("{} -> F32 | {}", src,
                           callbacks ? "Temporal FFT load callback" : "Conversion kernel");
      } else if (spec.kind == "numpy.fft.fft") {
        note = std::format("R2C | {} -> {} planes", n, n / 2 + 1);
        if (v == offer.nodes.front())
          note += callbacks ? "\nF32 sample load callback" : "\nF32 input kernel";
      } else if (spec.kind == "numpy.fft.fft2") {
        if (spec.settings.value("inverse", false)) {
          note = std::format("Inverse | {} transforms", expand_inverse ? count : unique);
          after_inverse = true;
        } else {
          note =
              std::format("Forward | {} transforms", w.spatial && !after_inverse ? unique : count);
        }
      } else if (spec.kind == "numpy.multiply") {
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
      } else if (spec.kind == "numpy.abs" || spec.kind == "numpy.square" ||
                 spec.kind == "numpy.conj") {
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

// Compose sparse Fourier rows with a chain of short-axis linear maps
// before applying it to the wide sample matrix. The ordinary offer boundary
// checks protect other users of any intermediate product.
void projected_rows(const Graph &g, Vertex fft, const Offer &selection,
                    const std::vector<int> &bins, const planning::Values &facts,
                    std::vector<Offer> &offers) {
  const auto &x = g[fft].infer.input_descs.front();
  auto        n = x.shape[0];
  // Within the validated lengths, two real rows per representative must
  // produce at most half the packet. Wider selections keep the FFT.
  if (bins.empty() || (n != 32 && n != 64) || expansion(int(n), bins).unique.size() > n / 4)
    return;
  auto view = input(g, fft, 0).first;
  if (g[view].spec.kind != "numpy.reshape")
    return;
  auto  result      = input(g, view, 0).first;
  bool  residual    = g[result].spec.kind == "numpy.subtract";
  auto  samples     = residual ? input(g, result, 1) : input(g, view, 0);
  bool  contraction = false;
  Offer o;
  o.inputs.resize(1);
  while (g[samples.first].spec.kind == "numpy.matmul") {
    auto        v           = samples.first;
    const auto &product     = g[v];
    const auto &a           = product.infer.input_descs[0];
    auto        coefficient = input(g, v, 0);
    if (product.spec.settings.value("math_mode", "default") != "default" ||
        facts.at(coefficient).bound == planning::MatrixBound::unknown || a.rank() != 2 ||
        a.shape[0] > 64 || a.shape[1] > 64 || product.infer.input_descs[1].rank() != 2 ||
        product.infer.input_descs[1].dtype != D::F32)
      return;
    contraction |= facts.at(coefficient).bound == planning::MatrixBound::contraction;
    o.nodes.push_back(v);
    o.bindings[{v, 0}] = int(o.inputs.size());
    o.inputs.push_back(coefficient);
    samples = input(g, v, 1);
  }
  if (o.nodes.empty() || !facts.at(samples).centered ||
      (residual && input(g, result, 0) != samples))
    return;
  const auto &matrix = g[samples.first].infer.output_descs[samples.second];
  if (matrix.shape[0] != n || matrix.num_elements() != x.num_elements() ||
      g[o.nodes.front()].infer.output_descs.front().shape != matrix.shape)
    return;
  std::reverse(o.nodes.begin(), o.nodes.end());
  o.inputs[0]                      = samples;
  o.bindings[{o.nodes.front(), 1}] = 0;
  if (residual) {
    // D - D @ A loses precision for near-identity A. Require a strict
    // contraction, or an orthogonal projector B @ B.T with whole columns.
    if (!contraction &&
        (o.inputs.size() != 3 ||
         facts.at(o.inputs[1]).bound != planning::MatrixBound::orthonormal_or_zero ||
         facts.at(o.inputs[2]).permutation != std::vector<int>{1, 0} ||
         input(g, o.inputs[2].first, 0) != o.inputs[1]))
      return;
    o.nodes.push_back(result);
    o.bindings[{result, 0}] = 0;
  }
  o.nodes.push_back(view);
  o.nodes.insert(o.nodes.end(), selection.nodes.begin(), selection.nodes.end());
  o.outputs[{o.nodes.back(), 0}] = 0;
  o.replacement                  = g[o.nodes.back()].spec;
  o.replacement.settings         = {{"host", "projected_rows"},
                                    {"bins", bins},
                                    {"residual", residual},
                                    {"norm", g[fft].spec.settings.value("norm", "backward")}};
  offers.push_back(std::move(o));
}

void hermitian(const Graph &g, Vertex fft, const planning::Values &facts,
               std::vector<Offer> &offers) {
  const auto &j    = g[fft].spec.settings;
  const auto &x    = g[fft].infer.input_descs.at(0);
  int         axis = j.at("axis");
  if (x.dtype != D::F32 || (axis != 0 && axis != -3) || j.value("inverse", false) ||
      !j.value("allow_hermitian", true) || x.shape[0] < 3 || x.shape[0] > 65536 ||
      x.num_elements() > INT_MAX || x.offset % hc::size_of(D::F32))
    return;
  Offer offer;
  auto  cast = input(g, fft, 0).first;
  if (g[cast].spec.kind == "numpy.astype" && out_degree(cast, g) == 1 &&
      g[cast].spec.settings.value("strategy", "Real") == "Real") {
    auto type = g[cast].infer.input_descs.at(0).dtype;
    if (type == D::U8 || type == D::U16)
      offer.nodes.push_back(cast);
  }
  offer.nodes.push_back(fft);
  bind_input(g, offer, offer.nodes.front(), 0);
  Vertex cursor = fft;
  auto   bins   = select_planes(g, cursor, offer);
  projected_rows(g, fft, offer, bins, facts, offers);
  auto next = [&](std::string_view kind) -> std::optional<Vertex> {
    if (out_degree(cursor, g) != 1)
      return {};
    auto v = target(*out_edges(cursor, g).first, g);
    if (g[v].spec.kind != kind)
      return {};
    return v;
  };
  auto take = [&](Vertex v) {
    cursor = v;
    offer.nodes.push_back(v);
  };
  auto fft2 = [&](bool inverse) -> std::optional<Vertex> {
    auto v = next("numpy.fft.fft2");
    if (v && g[*v].spec.settings.value("inverse", false) == inverse &&
        !g[*v].spec.settings.value("prefer_fp16", false))
      return v;
    return {};
  };
  auto multiply = [&]() -> std::optional<std::pair<Vertex, int>> {
    auto v = next("numpy.multiply");
    if (!v)
      return {};
    int         side    = 1 - g[*out_edges(cursor, g).first].spec.in_idx;
    const auto &operand = g[*v].infer.input_descs.at(side);
    if (operand.shape != std::vector<size_t>{x.shape[1], x.shape[2]} ||
        (operand.dtype != D::F32 && operand.dtype != D::CF32))
      return {};
    return std::pair{*v, side};
  };
  auto norm      = [&](Vertex v) { return g[v].spec.settings.value("norm", "backward"); };
  bool callbacks = j.value("allow_load_callback", true);
  Json recipe    = {{"bins", bins}, {"temporal_norm", norm(fft)}};
  auto transform = [&](Vertex v, const char *key) {
    const auto &s = g[v].spec.settings;
    callbacks &= s.value("allow_load_callback", true) && s.value("allow_store_callback", true);
    recipe[key] = norm(v);
    take(v);
  };
  Symmetry relation = facts.at({fft, 0}).reflection.value();
  bool     spatial = false, inverse = false, preserved = true, chirp = false;
  if (auto forward = fft2(false)) {
    transform(*forward, "forward_norm");
    spatial  = true;
    relation = relation.fourier(6);
    if (auto m = multiply()) {
      // Only cross the product when the inverse consumes it immediately.
      auto previous = cursor;
      cursor        = m->first;
      auto back     = fft2(true);
      cursor        = previous;
      if (back) {
        bind_input(g, offer, m->first, m->second);
        take(m->first);
        preserved = facts.at(input(g, m->first, m->second)).even;
        inverse   = true;
        transform(*back, "inverse_norm");
        relation = preserved ? relation.fourier(6) : Symmetry{};
      }
    }
  }
  if (relation.axes == 1) {
    if (auto m = multiply()) {
      auto previous = cursor;
      cursor        = m->first;
      auto forward  = fft2(false);
      cursor        = previous;
      if (forward) {
        bind_input(g, offer, m->first, m->second);
        take(m->first);
        transform(*forward, "product_norm");
        chirp    = true;
        relation = {};
      }
    }
  }
  if (auto v = next("numpy.conj")) {
    take(*v);
    recipe["conj"] = true;
  }
  if (auto v = next("numpy.abs")) {
    take(*v);
    recipe["abs"] = true;
    relation      = relation.magnitude();
    if (auto square = next("numpy.square")) {
      take(*square);
      recipe["square"] = true;
    }
  }
  if (!spatial && !chirp && bins.empty() && !recipe.contains("abs"))
    return;
  if (relation.axes) {
    if (auto t = next("numpy.transpose")) {
      if (g[*t].spec.settings.at("axes") == Json::array({0, 2, 1}) && out_degree(*t, g) == 1) {
        auto copy = target(*out_edges(*t, g).first, g);
        if (g[copy].spec.kind == "numpy.copy") {
          take(*t);
          take(copy);
          relation            = relation.transpose(1, 2);
          recipe["transpose"] = true;
        }
      }
    }
  }
  auto         e = expansion(int(x.shape[0]), bins);
  SpectrumWork work{!bins.empty(),
                    norm(fft) != "backward",
                    spatial,
                    inverse,
                    preserved,
                    chirp,
                    false,
                    recipe.contains("abs"),
                    recipe.contains("transpose"),
                    recipe.contains("conj"),
                    callbacks};
  if (chirp) {
    auto [source, port] = offer.inputs.back();
    work.real_factor    = g[source].infer.output_descs.at(port).dtype == D::F32;
  }
  auto estimate = [&] {
    return spectral_cost(int(x.shape[0]), int(x.shape[1] * x.shape[2]), e, work);
  };
  auto cost = estimate();
  // Sharing complex coefficient reads can offset the expanded producer
  // stores. On ties prefer fewer products after a compact inverse. For
  // standalone products keep the load path unless explicitly benchmarked.
  if (chirp && j.value("pair_products", inverse && e.unique.size() < e.lookup.size())) {
    work.paired = true;
    auto paired = estimate();
    if (paired.improves() && (paired.compact <= cost.compact || j.value("pair_products", false)))
      cost = paired;
    else
      work.paired = false;
  }
  if (!cost.improves())
    return;
  recipe["preserved"]        = preserved;
  recipe["paired"]           = work.paired;
  recipe["axes"]             = relation.axes;
  recipe["conjugate"]        = relation.conjugate;
  recipe["representatives"]  = e.unique.size();
  recipe["estimated_bytes"]  = {cost.full.bytes, cost.compact.bytes};
  offer.outputs[{cursor, 0}] = 0;
  auto notes                 = hermitian_notes(g, offer, x.shape[0], e, work, cost);
  submit(g, std::move(offer), offers, "hermitian", callbacks, std::move(recipe), std::move(notes));
}

bool leading_sum(const Graph &g, Vertex v) {
  const auto &s = g[v].spec;
  if (s.kind != "numpy.sum" || s.settings.value("keepdims", false))
    return false;
  auto axes = s.settings.value("axis", std::vector<int>{});
  return axes.size() == 1 && (axes.front() == 0 || axes.front() == -3);
}

// Share a plane read between sibling reductions. The first input is the stack,
// followed by coefficients in output order. Only the optional first sum is unweighted.
void sums(const Graph &g, Vertex power, std::vector<Offer> &offers) {
  std::optional<Vertex> plain;
  struct Branch {
    Vertex mul, sum;
    int    data;
  };
  std::vector<Branch> weighted;
  for (auto e : boost::make_iterator_range(out_edges(power, g))) {
    auto v    = target(e, g);
    int  data = g[e].spec.in_idx;
    if (leading_sum(g, v)) {
      if (plain)
        return;
      plain = v;
      continue;
    }
    if (g[v].spec.kind != "numpy.multiply" || out_degree(v, g) != 1 ||
        !constant(g, input(g, v, 1 - data).first))
      return;
    auto sum = target(*out_edges(v, g).first, g);
    if (!leading_sum(g, sum))
      return;
    weighted.push_back({v, sum, data});
  }
  if (weighted.empty())
    return;
  Offer offer;
  offer.inputs.emplace_back(power, 0);
  int port = 0;
  if (plain) {
    offer.nodes.push_back(*plain);
    offer.outputs[{*plain, 0}]  = port++;
    offer.bindings[{*plain, 0}] = 0;
  }
  for (auto [mul, sum, data] : weighted) {
    offer.nodes.push_back(mul);
    offer.nodes.push_back(sum);
    offer.bindings[{mul, data}] = 0;
    bind_input(g, offer, mul, 1 - data);
    offer.outputs[{sum, 0}] = port++;
  }
  submit(g, std::move(offer), offers, "weighted", false, {{"plain", plain.has_value()}});
}

void propose(const Graph &g, std::span<const Vertex> order, std::vector<Offer> &offers) {
  for (auto v : order) {
    const auto &outputs = g[v].infer.output_descs;
    if (constant(g, v) || outputs.size() != 1 || outputs.front().rank() != 3)
      continue;
    try {
      if (g[v].spec.kind == "numpy.fft.fft" || g[v].spec.kind == "numpy._r2c")
        sensor_fft(g, v, offers);
      if (outputs.front().dtype == hc::DType::F32 && out_degree(v, g) >= 2)
        sums(g, v, offers);
    } catch (const std::invalid_argument &) {
      // Unsupported layouts retain the original graph.
    } catch (const Json::exception &) {
      // Unknown settings are not eligible for these schedules.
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
  const ProductBackend                        *backend{};
  std::optional<hc::fusion::AdditiveReduction> broadcast;
  bool                                         u8_product{};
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

// Match x op reduce(x) in either operand order, with no external consumers of
// x or the statistic. Only a private cast can be absorbed into the reduction.
std::optional<std::pair<Vertex, Vertex>> broadcast_operands(const Graph &g, Vertex v) {
  if (in_degree(v, g) != 2 || !leading_broadcast(g[v].infer.input_descs))
    return {};
  auto edge   = in_edges(v, g).first;
  auto x      = source(*edge++, g);
  auto reduce = source(*edge, g);
  if (out_degree(reduce, g) == 2)
    std::swap(x, reduce);
  if (out_degree(x, g) != 2 || g[x].infer.output_descs.size() != 1 ||
      (g[reduce].spec.kind != "Mean" && g[reduce].spec.kind != "numpy.sum") ||
      out_degree(reduce, g) != 1 || in_degree(reduce, g) != 1 ||
      source(*in_edges(reduce, g).first, g) != x)
    return {};
  return std::pair{x, reduce};
}

// Charge a buffer once per pass that consumes it. A two-pass reduction
// rereads the inputs used to recompute shared pointwise expressions.
Cost map_cost(const Region &r, const Graph &g, const Offer &offer) {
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
    cost.pass(reads, bytes(out));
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
    // The first external input is the U8 matrix X. Keep a transposed coefficient
    // slice as the second external input so the task sees its real offset and strides.
    const auto &cast = plan.stages.front();
    check(product + 1 == int(plan.stages.size()) && steps[product].at("kind") == "numpy.matmul" &&
          gemm.settings.is_object() &&
          (!gemm.settings.contains("math_mode") || gemm.settings.at("math_mode") == "default") &&
          steps[0].at("kind") == "numpy.astype" &&
          cast.settings.value("strategy", "Real") == "Real" &&
          cast.output.dtype == hc::DType::F32 && cast.args == std::vector<int>{-1});
    if (product == 2) {
      const auto &view = plan.stages[1];
      check(plan.inputs.size() == 1 && steps[1].at("kind") == "numpy.transpose" &&
            view.args == std::vector<int>{0} && view.settings.at("axes") == Json::array({1, 0}) &&
            gemm.args == std::vector<int>{0, 1});
    } else {
      check(product == 1 && plan.inputs.size() == 2 && gemm.args == std::vector<int>{-2, 0});
    }
    plan.baseline.pass(bytes(plan.inputs.front()), bytes(cast.output));
    plan.placement.cost = u8_product_cost(plan.inputs);
    check(plan.placement.cost < plan.baseline);
    plan.u8_product = true;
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
  if (recipe.contains("transforms")) {
    unsigned selected = recipe.at("transforms");
    check(selected == mask || selected == (mask ^ 7u));
    plan.placement.transforms = selected;
    return;
  }
  plan.placement = choose({{bytes(plan.operands[0]), bytes(plan.operands[1]), bytes(gemm.output)},
                           mask,
                           plan.absorbable,
                           plan.baseline});
  check(plan.placement.improves);
}

Plan resolve(const hc::Registry &registry, Inputs inputs, const Json &recipe) {
  Plan plan;
  plan.inputs.assign(inputs.begin(), inputs.end());
  const auto &steps = recipe.at("stages");
  check(steps.is_array() && !steps.empty() && steps.size() <= limit);
  check(recipe.at("exports") == Json::array({steps.size() - 1}));
  if (steps.size() == 1)
    check(steps[0].at("kind") == "numpy.subtract" && leading_broadcast(inputs));
  if (steps.size() == 3 && (steps[1].at("kind") == "Mean" || steps[1].at("kind") == "numpy.sum")) {
    check(inputs.size() == 1 && byte_stack(inputs.front()));
    check(
        steps[0].at("kind") == "numpy.astype" && steps[0].at("args") == Json::array({-1}) &&
        steps[1].at("args") == Json::array({0}) &&
        (steps[2].at("args") == Json::array({0, 1}) || steps[2].at("args") == Json::array({1, 0})));
    const auto &reducer = registry.get_sync(steps[1].at("kind").get<std::string>());
    const auto *meta    = dynamic_cast<const hc::fusion::Reduction *>(&reducer);
    check(meta != nullptr);
    const auto spec = meta->reduction(steps[1].at("settings"));
    check(spec.keepdims && spec.axes.size() == 1 &&
          (spec.axes[0] == 0 || spec.axes[0] == -int(inputs.front().rank())));
    plan.broadcast = spec;
  }
  int               product = -1;
  std::vector<bool> used(steps.size());
  for (const auto &step : steps) {
    const auto  kind    = step.at("kind").get<std::string>();
    const auto &factory = registry.get_sync(kind);
    auto       *meta    = dynamic_cast<const Metadata *>(&factory);
    const bool  reduce  = plan.broadcast && plan.stages.size() == 1;
    check(meta != nullptr || reduce);
    auto                   args = step.at("args").get<std::vector<int>>();
    std::vector<hc::TDesc> in;
    for (int ref : args) {
      if (ref >= 0) {
        check(size_t(ref) < plan.stages.size());
        used[ref] = true;
      } else
        check(size_t(-1 - ref) < inputs.size());
      in.push_back(plan.desc(ref));
    }
    const auto &settings = step.at("settings");
    auto        output   = factory.checked_infer(kind, in, settings).output_descs.at(0);
    auto        scalar   = factory.pointwise(in, settings);
    int         index    = static_cast<int>(plan.stages.size());

    if (plan.broadcast) {
      check(output.dtype == hc::DType::F32 && (reduce || scalar.has_value()));
      plan.stages.push_back({Law::unknown, std::move(args), output, scalar, settings});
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
  check(std::all_of(used.begin(), used.end() - 1, [](bool b) { return b; }));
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

  ProductTask(const Plan &plan, const hc::SyncCreateCtx &ctx) : ports(plan.ports) {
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
  }
  std::string_view execution_path() const override {
    return maps[2] ? "cublas-conjugate-output" : "cublas-transform";
  }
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

class Optimizer final : public hc::ISyncTaskFactory, public OfferProvider {
  const hc::Registry   &registry;
  hc::Registry::SyncPtr fallback;

public:
  Optimizer(const hc::Registry &reg, hc::Registry::SyncPtr base)
      : registry(reg), fallback(std::move(base)) {}
  // Only algebra maps support signed inputs. Other recipes retain their own layout checks.
  bool            supports_negative_strides() const noexcept override { return true; }
  hc::InferResult infer(Inputs in, const Json &settings) const override {
    if (settings.value("host", "") == "spectral")
      return spectral::infer(in, settings);
    if (settings.value("host", "") != "algebra")
      return fallback->checked_infer("CooperativeFusion", in, settings);
    auto            plan = resolve(registry, in, settings);
    hc::InferResult result{plan.inputs, {plan.stages.back().output},
                           {},          std::vector<bool>(in.size()),
                           {false},     hc::TaskKind::Sync};
    result.specialize_scalar_inputs = !plan.u8_product && !plan.backend && !plan.broadcast;
    return result;
  }
  TaskPtr create(Inputs in, const Json &settings, const hc::SyncCreateCtx &ctx) const override {
    if (settings.value("host", "") == "spectral")
      return spectral::create(in, settings, ctx);
    if (settings.value("host", "") != "algebra")
      return fallback->create(in, settings, ctx);
    auto plan = resolve(registry, in, settings);
    if (plan.u8_product)
      return make_u8_product(in, ctx);
    if (plan.backend)
      return std::make_unique<ProductTask>(plan, ctx);
    if (plan.broadcast)
      return make_broadcast(plan, plan.broadcast->mean, ctx);
    return make_map(plan, ctx);
  }
  void propose_regions(const Graph &, std::span<const Vertex>, std::vector<Offer> &) const override;
};

void regions(const Graph &g, const hc::Registry &registry, std::span<const Vertex> order,
             std::vector<Offer> &offers, bool plan_products) {
  std::map<Vertex, Law>                   laws;
  std::map<Vertex, size_t>                rank;
  std::map<Vertex, std::vector<size_t>> byte_readers;
  for (auto v : order) {
    rank.emplace(v, rank.size());
    const auto &node = g[v];
    if (node.on_change || !node.infer.requires_semi_constant_inputs.empty() ||
        node.infer.constness == hc::ConstInferenceState::Constant ||
        !registry.is_sync_registered(node.spec.kind) || node.infer.output_descs.size() != 1 ||
        in_degree(v, g) != node.infer.input_descs.size())
      continue;
    const auto &f    = registry.get_sync(node.spec.kind);
    auto       *meta = dynamic_cast<const Metadata *>(&f);
    if (!meta)
      continue;
    auto law = meta->law();
    if (law == Law::product || law == Law::permutation || is_extremum(law) ||
        f.pointwise(node.infer.input_descs, node.spec.settings))
      laws[v] = law;
  }
  for (auto root : order) {
    if (!laws.contains(root) || laws.at(root) == Law::permutation || is_extremum(laws.at(root)))
      continue;
    bool product      = laws.at(root) == Law::product;
    bool real_product = product && g[root].infer.output_descs.front().dtype == hc::DType::F32;
    if (plan_products != (product && !real_product))
      continue;
    auto can_absorb = [&](Vertex v) {
      auto law = laws.at(v);
      if (!product)
        return law != Law::product;
      if (real_product && g[v].spec.kind == "numpy.astype")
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
    auto shared    = !product ? broadcast_operands(g, root) : std::nullopt;
    bool broadcast = shared && g[shared->first].spec.kind == "numpy.astype" &&
                     g[shared->first].infer.input_descs.size() == 1 &&
                     byte_stack(g[shared->first].infer.input_descs.front());
    // Outside the single-pass domain, specialize only the indexing in the
    // final subtraction. Larger regions still have priority over this map.
    bool specialize = shared && !broadcast && g[root].spec.kind == "numpy.subtract";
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
        if (g[v].spec.kind == "numpy.exp" && g[v].infer.output_descs[0].num_elements() <
                                                 g[root].infer.output_descs[0].num_elements())
          continue;
        if (std::ranges::any_of(boost::make_iterator_range(out_edges(v, g)),
                                [&](auto edge) { return !members.contains(target(edge, g)); }))
          continue;
        if (product && law == Law::permutation) {
          auto u = source(*in_edges(v, g).first, g);
          if (!laws.contains(u) || !can_absorb(u) || (!product && out_degree(u, g) != 1))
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
    Offer offer;
    offer.replacement      = g[last].spec;
    offer.replacement.kind = "CooperativeFusion";
    auto &recipe           = offer.replacement.settings =
        Json{{"host", "algebra"}, {"exports", {members.size() - 1}}};
    std::map<Vertex, int> indices;
    for (auto v : members) {
      indices[v] = static_cast<int>(offer.nodes.size());
      offer.nodes.push_back(v);
      std::vector<int> args(g[v].infer.input_descs.size());
      for (auto e : boost::make_iterator_range(in_edges(v, g))) {
        auto u = source(e, g);
        int  p = g[e].spec.in_idx;
        if (members.contains(u))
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
    offer.outputs[{last, 0}] = 0;
    if (offer.inputs.empty())
      continue;
    std::vector<hc::TDesc> inputs;
    for (auto [v, p] : offer.inputs)
      inputs.push_back(g[v].infer.output_descs.at(p));
    try {
      auto plan = resolve(registry, inputs, recipe);
      if (product) {
        if (plan.u8_product) {
          recipe["u8_product"] = true;
          auto [v, p] = offer.inputs.front();
          bool private_reader = true;
          // A shared view still identifies its queue. Stopping at that view
          // would incorrectly treat its Gram as a standalone product.
          for (;;) {
            const auto &aliases = g[v].infer.in_place;
            auto alias = std::ranges::find(aliases, p, &hc::InPlace::out_idx);
            if (alias == aliases.end())
              break;
            private_reader &= g[v].spec.kind == "numpy.reshape" && out_degree(v, g) == 1;
            std::tie(v, p) = spectral::input(g, v, alias->in_idx);
          }
          if (g[v].spec.kind == "MultiReaderBatchQueue") {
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
          for (int arg : stage.args)
            reads += bytes(plan.desc(arg));
          // A standalone global extremum first writes one float per block,
          // then launches a second reduction over those partial results.
          if (is_extremum(stage.law)) {
            auto n      = plan.desc(stage.args.front()).num_elements();
            auto blocks = std::min<size_t>(1 + (n - 1) / 256, 1024);
            if (blocks > 1) {
              auto partial = blocks * sizeof(float);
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
    if (readers.size() != g[queue].infer.output_descs.size() || !std::ranges::all_of(readers, eligible))
      for (auto i : readers)
        offers[i].rejection = "Incomplete byte-product coverage of shared packet";
  }
}

void Optimizer::propose_regions(const Graph &g, std::span<const Vertex> order,
                                std::vector<Offer> &offers) const {
  planning::recover(g, offers);
  spectral::propose(g, order, offers);
  regions(g, registry, order, offers, false);
}

// Try a byte queue instead of a float queue. Keep each cast after a private
// reshape so ordinary region discovery can prove whether the consumer absorbs
// it. Only a sole upload producer may hand ownership to the queue.
bool sink_packet_cast(Graph &g, const hc::Registry &registry, Vertex queue,
                      std::set<Vertex> &casts) {
  auto       cast     = spectral::input(g, queue, 0).first;
  const auto original = g[cast];
  if (original.spec.kind != "numpy.astype" || out_degree(cast, g) != 1 ||
      original.infer.input_descs.front().dtype != hc::DType::U8 ||
      original.infer.output_descs.front().dtype != hc::DType::F32 ||
      original.spec.settings.value("strategy", "Real") != "Real")
    return false;
  auto        upload   = spectral::input(g, cast, 0);
  const auto &bytes    = original.infer.input_descs.front();
  const auto &producer = g[upload.first].infer;
  if (g[upload.first].spec.kind != "Memcpy" || out_degree(upload.first, g) != 1 ||
      !producer.in_place.empty() || producer.owned_outputs.at(upload.second) ||
      producer.constness == hc::ConstInferenceState::Constant || !compact(bytes) ||
      bytes.shape.empty() || !planning::packet_queue(g, queue, bytes.shape.front()))
    return false;
  auto                 &q = g[queue];
  std::map<int, Vertex> readers;
  for (auto e : boost::make_iterator_range(out_edges(queue, g))) {
    auto v = target(e, g);
    if (g[v].spec.kind != "numpy.reshape" || g[v].infer.in_place.empty() ||
        !readers.emplace(g[e].spec.out_idx, v).second)
      return false;
  }
  if (readers.size() != q.infer.output_descs.size())
    return false;
  q.infer =
      registry.get_async(q.spec.kind).checked_infer(q.spec.kind, {&bytes, 1}, q.spec.settings);
  clear_vertex(cast, g);
  add_edge(upload.first, queue, holoflow::runtime::EdgePlan{{upload.second, 0}, bytes}, g);
  for (auto e : boost::make_iterator_range(out_edges(queue, g)))
    g[e].desc = bytes;
  std::set<std::string> names;
  for (auto v : boost::make_iterator_range(vertices(g)))
    names.insert(g[v].spec.name);
  for (auto [port, view] : readers) {
    auto copy = cast;
    if (port != 0) {
      auto node = original;
      node.spec.name += "_reader_" + std::to_string(port);
      while (!names.insert(node.spec.name).second)
        node.spec.name += "_";
      copy = add_vertex(std::move(node), g);
    }
    auto &s       = g[view].spec;
    g[view].infer = registry.get_sync(s.kind).checked_infer(s.kind, {&bytes, 1}, s.settings);
    auto &matrix  = g[view].infer.output_descs.front();
    g[copy].infer = registry.get_sync(original.spec.kind)
                        .checked_infer(original.spec.kind, {&matrix, 1}, original.spec.settings);
    for (auto e : boost::make_iterator_range(out_edges(view, g))) {
      auto edge = g[e];
      add_edge(copy, target(e, g), edge, g);
    }
    clear_out_edges(view, g);
    add_edge(view, copy, holoflow::runtime::EdgePlan{{0, 0}, matrix}, g);
    casts.insert(copy);
  }
  return true;
}
} // namespace

void planning::alternatives(const Graph &g, const hc::Registry &registry,
                            std::span<const Vertex> order, const Values &facts,
                            std::vector<Offer> &offers) {
  for (auto v : order) {
    if (g[v].spec.kind != "numpy.fft.fft" || spectral::constant(g, v) ||
        !facts.at({v, 0}).reflection)
      continue;
    try {
      spectral::hermitian(g, v, facts, offers);
    } catch (const std::invalid_argument &) {
      // The physical graph remains dense when the layout cannot be lowered.
    } catch (const Json::exception &) {
      // Unrecognized FFT settings.
    }
  }
  regions(g, registry, order, offers, true);
}
} // namespace numpy::opt

namespace numpy {
std::optional<holoflow::core::GraphSpec>
lower_cooperative(const holoflow::runtime::GraphPlan &g, const holoflow::core::Registry &registry) {
  using namespace holoflow::runtime::cooperative;
  std::optional<Graph>                     plan;
  std::optional<holoflow::core::GraphSpec> result;
  std::set<Vertex>                         moved;
  for (auto v : boost::make_iterator_range(vertices(g))) {
    if (g[v].spec.kind != "MultiReaderBatchQueue" ||
        g[source(*in_edges(v, g).first, g)].spec.kind != "numpy.astype")
      continue;
    Graph trial = plan ? *plan : g;
    auto  casts = moved;
    if (!opt::sink_packet_cast(trial, registry, v, casts))
      continue;
    auto offers   = discover(trial, registry);
    auto selected = select(trial, offers);
    auto pending  = casts;
    for (auto offer : selected)
      if (offer->replacement.settings.value("u8_product", false))
        for (auto node : offer->nodes)
          pending.erase(node);
    // Neither a competing region nor an unsupported reader may leave behind
    // an extra conversion or change the precision of just the Gram product.
    if (pending.empty()) {
      result = contract(trial, selected);
      plan   = std::move(trial);
      moved  = std::move(casts);
    }
  }
  if (result)
    return result;
  return lower(g, registry);
}

holoflow::core::Registry::SyncPtr optimizer(const holoflow::core::Registry   &registry,
                                            holoflow::core::Registry::SyncPtr fallback) {
  return std::make_unique<opt::Optimizer>(registry, std::move(fallback));
}
} // namespace numpy
