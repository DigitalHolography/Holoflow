// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#include "planner.hh"
#include "global_sum.hh"
#include "holoflow/core/tensor_transport.hh"
#include "metadata.hh"
#include "numpy/detail/decision.hh"
#include "numpy/optimizer.hh"
#include "sensor_layout.hh"
#include <cmath>
#include <format>
#include <limits>
#include <numbers>
#include <numeric>

namespace numpy::detail {
namespace hc = holoflow::core;
hc::Registry::SyncPtr decision(hc::Registry::SyncPtr factory) {
  class Decision final : public hc::ISyncTaskFactory, public opt::PrimitiveInfo {
    hc::Registry::SyncPtr factory_;

  public:
    explicit Decision(hc::Registry::SyncPtr f) : factory_(std::move(f)) {}
    opt::Primitive primitive() const noexcept override { return opt::Primitive::decision; }
    bool supports_negative_strides() const noexcept override {
      return factory_->supports_negative_strides();
    }
    Pointwise pointwise(std::span<const hc::TDesc> inputs,
                        const nlohmann::json &settings) const override {
      return factory_->pointwise(inputs, settings);
    }
    FftFusion fft_fusion() const noexcept override { return factory_->fft_fusion(); }
    hc::ExecutionUpdatePolicy execution_update_policy() const noexcept override {
      return factory_->execution_update_policy();
    }
    hc::InferResult infer(std::span<const hc::TDesc> inputs,
                          const nlohmann::json &settings) const override {
      return factory_->infer(inputs, settings);
    }
    std::unique_ptr<hc::ISyncTask> create(std::span<const hc::TDesc> inputs,
                                         const nlohmann::json &settings,
                                         const hc::SyncCreateCtx &ctx) const override {
      return factory_->create(inputs, settings, ctx);
    }
    std::unique_ptr<hc::ISyncTask> update(std::unique_ptr<hc::ISyncTask> task,
                                         std::span<const hc::TDesc> inputs,
                                         const nlohmann::json &settings,
                                         const hc::SyncCreateCtx &ctx) const override {
      return factory_->update(std::move(task), inputs, settings, ctx);
    }
  };
  return std::make_unique<Decision>(std::move(factory));
}
} // namespace numpy::detail

namespace numpy::opt::planning {
// A presentation byte can round differently. Require a private path all the
// way to the display, including across queues and read-only timing probes.
static bool preview_only(const coop::Graph &graph, const hc::Registry &registry, coop::Vertex v) {
  while (out_degree(v, graph) == 1) {
    auto edge = *out_edges(v, graph).first;
    if (graph[edge].spec.in_idx != 0)
      return false;
    v = target(edge, graph);
    const auto &factory = registry.get(graph[v].spec.kind);
    const auto &io = graph[v].infer;
    if (dynamic_cast<const numpy::detail::PreviewSink *>(&factory))
      return !out_degree(v, graph) && io.output_descs.empty();
    if (io.input_descs.size() != 1 || io.output_descs.size() != 1 ||
        io.output_descs.front().dtype != hc::DType::U8)
      return false;
    const bool alias = io.in_place.size() == 1 && io.in_place.front().read_only_alias;
    if (!alias && !dynamic_cast<const hc::TensorTransport *>(&factory))
      return false;
  }
  return false;
}

// A one-ULP perturbation can become a different branch or integer part.
// A selection depends on its predicate, a gather on its index, and division
// on which side of zero the denominator falls. Guard those inputs separately.
std::vector<bool> decision_inputs(const coop::Graph &graph, const hc::Registry &registry,
                                  bool product_fft) {
  std::vector<bool> sensitive(num_vertices(graph));
  std::vector<coop::Vertex> pending;
  auto visit = [&](coop::Vertex v) {
    if (!sensitive[v]) {
      sensitive[v] = true;
      pending.push_back(v);
    }
  };
  for (auto v : boost::make_iterator_range(vertices(graph))) {
    const auto &spec = graph[v].spec;
    const auto &io   = graph[v].infer;
    bool preview = false;
    auto op = Primitive::opaque;
    int guarded_port = -1;
    if (registry.is_sync_registered(spec.kind)) {
      const auto &factory = registry.get_sync(spec.kind);
      op = primitive(factory);
      if (op == Primitive::select)
        guarded_port = 0;
      if (op == Primitive::gather || op == Primitive::divide)
        guarded_port = 1;
      // Only a composed product/FFT can opt in, and only for a float guard
      // explicitly marked by its caller. Other decisions still traverse it.
      if (product_fft && (op == Primitive::select || op == Primitive::divide) &&
          spec.settings.contains("_allow_product_fft_rounding") &&
          spec.settings.at("_allow_product_fft_rounding") == true &&
          io.input_descs.at(guarded_port).dtype == hc::DType::F32 &&
          io.output_descs.at(0).dtype == hc::DType::F32)
        guarded_port = -1;
      if (auto *conditional = dynamic_cast<const numpy::detail::ConditionalDecision *>(&factory)) {
        if (conditional->sensitive(spec.settings)) {
          guarded_port = conditional->input_port();
          if (guarded_port < 0)
            op = Primitive::decision;
        } else {
          preview = io.input_descs.size() == 1 && io.output_descs.size() == 1 &&
                    io.input_descs.front().dtype == hc::DType::F32 &&
                    io.output_descs.front().dtype == hc::DType::U8 &&
                    conditional->preview_quantization(spec.settings) && preview_only(graph, registry, v);
        }
      }
    }
    // Infer quantization from actual input and output types, independently
    // of the factory's algebraic law or the label of its output.
    auto discrete = [](const hc::TDesc &d) {
      return d.dtype == hc::DType::U8 || d.dtype == hc::DType::U16 || d.dtype == hc::DType::U32;
    };
    bool quantized = !preview && std::ranges::any_of(io.output_descs, discrete) &&
                     !std::ranges::all_of(io.input_descs, discrete);
    // A typed transport can emit a host validity byte alongside unchanged
    // packets. This byte describes queue history. Numeric consumers of the
    // packets still propagate their own precision requirements upstream.
    if (quantized && io.kind == hc::TaskKind::Async && io.input_descs.size() == 1 &&
        io.output_descs.size() > 1 &&
        dynamic_cast<const hc::TensorTransport *>(&registry.get(spec.kind)) &&
        std::ranges::any_of(io.output_descs, [&](const auto &d) {
          return d.dtype == io.input_descs.front().dtype;
        }) &&
        std::ranges::all_of(io.output_descs, [&](const auto &d) {
          return d.dtype == io.input_descs.front().dtype ||
                 (d.mem_loc == hc::MemLoc::Host && d.dtype == hc::DType::U8 && d.num_elements() == 1);
        }))
      quantized = false;
    auto wide = [](const hc::TDesc &d) {
      return d.dtype == hc::DType::F32 || d.dtype == hc::DType::CF32;
    };
    auto half = [](const hc::TDesc &d) {
      return d.dtype == hc::DType::F16 || d.dtype == hc::DType::CF16;
    };
    bool narrowed = std::ranges::any_of(io.output_descs, half) &&
                    std::ranges::any_of(io.input_descs, wide);
    if (op == Primitive::decision || op == Primitive::eigenbasis || quantized || narrowed)
      visit(v);
    else if (guarded_port >= 0 || (op == Primitive::opaque && io.input_descs.size() > 1)) {
      // This also covers masked extrema and unclassified where/gather
      // implementations. Only their mask/index ancestors require guarding.
      for (auto e : boost::make_iterator_range(in_edges(v, graph))) {
        int port = graph[e].spec.in_idx;
        // A display can take a second input to acknowledge focus updates.
        // Its image is never an index or predicate. The conversion above
        // still protects it unless the entire preview path was verified.
        if (guarded_port < 0 && port == 0 && io.output_descs.empty() &&
            dynamic_cast<const numpy::detail::PreviewSink *>(&registry.get(spec.kind)))
          continue;
        if (guarded_port >= 0 ? port == guarded_port : discrete(io.input_descs.at(port)))
          visit(source(e, graph));
      }
    }
  }
  while (!pending.empty()) {
    auto v = pending.back();
    pending.pop_back();
    for (auto e : boost::make_iterator_range(in_edges(v, graph)))
      visit(source(e, graph));
  }
  return sensitive;
}

bool packet_queue(const coop::Graph &g, coop::Vertex v, size_t n) {
  const auto &inf = g[v].infer;
  if (inf.kind != holoflow::core::TaskKind::Async || !inf.carries_parameter ||
      inf.input_descs.size() != 1 || inf.output_descs.empty())
    return false;
  const auto &x = inf.input_descs.front();
  return x.rank() && x.shape[0] == n &&
         std::ranges::all_of(inf.output_descs, [&](const auto &out) {
           return out.shape == x.shape && out.dtype == x.dtype && out.mem_loc == x.mem_loc;
         });
}

namespace {
using namespace holoflow::runtime::cooperative;
using Json = nlohmann::json;
using D    = hc::DType;

Port input(const Graph &g, Vertex v, int port) {
  for (auto e : boost::make_iterator_range(in_edges(v, g))) {
    auto from = source(e, g);
    int  out  = g[e].spec.out_idx;
    if (g[e].spec.in_idx == port && out >= 0 && size_t(out) < g[from].infer.output_descs.size())
      return {from, out};
  }
  throw std::invalid_argument("Missing spectral input");
}

// Propagate small, one-dimensional literal values through order-preserving
// maps. Reflection is a property of the resulting coordinates, independent
// of how many ranges or literals contributed to them.
using Lines = std::map<Vertex, std::vector<float>>;
void line_facts(const Graph &g, Vertex v, Lines &lines, Facts &f) {
  const auto &node = g[v];
  const auto &d    = node.infer.output_descs.front();
  auto        n    = d.num_elements();
  constexpr size_t max_line = 65536;
  if (d.dtype != D::F32 || !n || n > max_line ||
      std::ranges::count_if(d.shape, [](auto dim) { return dim > 1; }) > 1)
    return;
  const auto &j = node.spec.settings;
  std::vector<float> line;
  if (f.op == Primitive::range) {
    // Stay in the exact integer domain of the double range generator.
    double start = j.at("start"), step = j.at("step");
    if (std::trunc(start) != start || std::trunc(step) != step ||
        std::abs(start) > 0x1p24 || std::abs(step) > 0x1p24)
      return;
    line.reserve(n);
    for (size_t i = 0; i < n; ++i)
      line.push_back(float(start + double(i) * step));
  } else if (f.op == Primitive::literal) {
    line = j.at("values").get<std::vector<float>>();
  } else if (f.op == Primitive::scalar) {
    line.push_back(j.at("value").get<float>());
  } else if (f.op == Primitive::reshape || f.op == Primitive::copy ||
             f.op == Primitive::permute || f.op == Primitive::concatenate) {
    for (int p = 0; p < int(in_degree(v, g)); ++p) {
      auto arg = lines.find(input(g, v, p).first);
      if (arg == lines.end())
        return;
      line.insert(line.end(), arg->second.begin(), arg->second.end());
    }
  }
  if (line.size() != n || !std::ranges::all_of(line, [](float x) { return std::isfinite(x); }))
    return;
  f.even = f.signed_grid = true;
  // DC and the even-length Nyquist sample coincide with their reflection.
  for (size_t i = 1; i < n - i; ++i) {
    f.even        &= line[i] == line[n - i];
    f.signed_grid &= line[i] == -line[n - i];
  }
  lines.emplace(v, std::move(line));
}

bool even_transfer(const Graph &g, Vertex v, const Values &facts) {
  const auto &d = g[v].infer.output_descs.front();
  if (d.dtype != D::F32)
    return false;
  if (d.num_elements() == 1)
    return true;
  auto op = facts.at({v, 0}).op;
  if ((op == Primitive::square || op == Primitive::magnitude ||
       (op == Primitive::multiply && input(g, v, 0) == input(g, v, 1))) &&
      facts.at(input(g, v, 0)).signed_grid)
    return true;
  if (op != Primitive::square && op != Primitive::clip && op != Primitive::multiply &&
      op != Primitive::subtract && op != Primitive::add && op != Primitive::magnitude &&
      op != Primitive::copy && op != Primitive::permute)
    return false;
  return std::ranges::all_of(boost::make_iterator_range(in_edges(v, g)), [&](auto e) {
    return facts.at({source(e, g), g[e].spec.out_idx}).even;
  });
}
std::vector<Vertex> order_of(const Graph &g) {
  std::vector<Vertex> order;
  boost::topological_sort(g, std::back_inserter(order));
  std::reverse(order.begin(), order.end());
  return order;
}

Law law(const hc::Registry &registry, const hc::NodeSpec &s) {
  if (registry.is_sync_registered(s.kind))
    if (auto *meta = dynamic_cast<const Metadata *>(&registry.get_sync(s.kind)))
      return meta->law();
  return Law::unknown;
}

std::vector<int> axes(const hc::NodeSpec &s) {
  auto a = s.settings.at("axes").get<std::vector<int>>();
  for (int &i : a)
    if (i < 0)
      i += int(a.size());
  return a;
}

// Cancel deferred transforms only at a proven invariant or inverse. Keeping the
// original operations elsewhere also preserves the physical layouts of exports.
bool canonicalize(Graph &g, const hc::Registry &registry) {
  std::set<Vertex>                   remove;
  std::map<Vertex, std::set<Vertex>> pending;
  std::vector<bool>                  crossed_arithmetic(num_vertices(g));
  auto                               order = order_of(g);
  // A conjugation also allocates a fresh result. Trace consumer ownership
  // requirements back through aliases before eliminating that allocation.
  std::set<Port> protected_outputs;
  auto           owned = [](const std::vector<bool> &ports, size_t i) {
    return i < ports.size() && ports[i];
  };
  for (auto it = order.rbegin(); it != order.rend(); ++it) {
    auto        v   = *it;
    const auto &inf = g[v].infer;
    for (auto e : boost::make_iterator_range(in_edges(v, g))) {
      auto i = g[e].spec.in_idx;
      if (owned(inf.owned_inputs, i) || std::ranges::any_of(inf.in_place, [&](const auto &a) {
            return a.in_idx == i && (!a.read_only_alias || owned(inf.owned_outputs, a.out_idx) ||
                                     protected_outputs.contains({v, int(a.out_idx)}));
          }))
        protected_outputs.insert({source(e, g), g[e].spec.out_idx});
    }
  }
  for (auto v : order) {
    auto &node = g[v];
    auto  op   = law(registry, node.spec);
    if (node.on_change || !node.infer.requires_semi_constant_inputs.empty() ||
        op == Law::unknown || op == Law::product || in_degree(v, g) > 3 ||
        node.infer.output_descs.size() != 1 ||
        node.infer.constness == hc::ConstInferenceState::Constant)
      continue;
    if (op == Law::permutation) {
      auto u = input(g, v, 0).first;
      if (!g[u].on_change && law(registry, g[u].spec) == Law::permutation && out_degree(u, g) == 1) {
        auto a = axes(g[u].spec), b = axes(node.spec);
        for (int &i : b)
          i = a[i];
        node.spec.settings["axes"] = b;
        node.infer.input_descs     = g[u].infer.input_descs;
        remove.insert(u);
      }
    }
    unsigned         complex = 0, mask = 0;
    std::set<Vertex> transforms;
    for (int p = 0; p < int(in_degree(v, g)); p++) {
      auto [u, slot] = input(g, v, p);
      if (g[u].infer.output_descs[slot].dtype != D::CF32)
        continue;
      complex |= 1u << p;
      if (pending.contains(u) &&
          std::ranges::all_of(boost::make_iterator_range(out_edges(u, g)),
                              [&](auto edge) { return target(edge, g) == v; })) {
        mask |= 1u << p;
        auto &prior = pending.at(u);
        transforms.insert(prior.begin(), prior.end());
      }
    }
    if (!complex)
      continue;
    auto t = propagate(op, complex, mask);
    if (t.apply)
      continue;
    // Algebraic equivariance does not preserve the sign of a cancelling
    // imaginary component. An invariant such as abs can ignore that sign,
    // but cancelling the outer conjugation would expose it to other readers.
    crossed_arithmetic[v] = op == Law::equivariant ||
        std::ranges::any_of(boost::make_iterator_range(in_edges(v, g)), [&](auto e) {
          auto u = source(e, g);
          return pending.contains(u) && crossed_arithmetic[u];
        });
    if (op == Law::conjugate) {
      if (!t.pending && crossed_arithmetic[v])
        continue;
      // Dropping a copy cannot change the consumer's stride or alias contract.
      if (!out_degree(v, g) || protected_outputs.contains({v, 0}))
        continue;
      if (Json(node.infer.input_descs[0]) != Json(node.infer.output_descs[0]) &&
          !std::ranges::all_of(boost::make_iterator_range(out_edges(v, g)),
                               [&](auto e) {
            return primitive(registry, g[target(e, g)].spec) == Primitive::magnitude;
          }))
        continue;
      transforms.insert(v);
    }
    if (t.pending)
      pending.emplace(v, std::move(transforms));
    else if (op == Law::invariant || op == Law::conjugate)
      remove.insert(transforms.begin(), transforms.end());
  }
  if (remove.empty())
    return false;
  Graph                result;
  std::map<Port, Port> mapped;
  for (auto v : order_of(g)) {
    if (remove.contains(v)) {
      mapped[{v, 0}] = mapped.at(input(g, v, 0));
      continue;
    }
    auto nv = add_vertex(g[v], result);
    for (int p = 0; p < int(g[v].infer.output_descs.size()); p++)
      mapped[{v, p}] = {nv, p};
    for (auto e : boost::make_iterator_range(in_edges(v, g))) {
      auto edge         = g[e];
      auto [u, p]       = mapped.at({source(e, g), edge.spec.out_idx});
      edge.spec.out_idx = p;
      edge.desc         = result[u].infer.output_descs[p];
      add_edge(u, nv, edge, result);
    }
  }
  g = std::move(result);
  return true;
}

// A matrix with both absolute row and column sums <= 1 has spectral
// norm <= 1. This sufficient bound is cheap for short-axis coefficients.
// The bound alone cannot protect a weak signal encoded by slightly
// unequal coefficients. Track signed coordinate selections separately from
// uniform averages. The latter must run in source order before projection.
MatrixBound constant_bound(const Json &entries, size_t rows, size_t cols) {
  if (!rows || !cols || rows > 64 || cols > 64 || entries.size() != rows * cols)
    return MatrixBound::unknown;
  std::vector<double> columns(cols);
  double              max_row = 0;
  float               scale   = 0;
  for (size_t r = 0; r < rows; ++r) {
    double sum = 0;
    for (size_t c = 0; c < cols; ++c) {
      auto &entry = entries[r * cols + c];
      if (!entry.is_number())
        return MatrixBound::unknown;
      auto x = std::abs(entry.get<float>());
      if (!std::isfinite(x) || (sum += x) > 1 || (columns[c] += x) > 1)
        return MatrixBound::unknown;
      if (x == 0)
        continue;
      if (scale == 0) {
        int exponent;
        if (std::frexp(x, &exponent) != 0.5f)
          return MatrixBound::unknown;
        scale = x;
      } else if (x != scale)
        return MatrixBound::unknown;
    }
    max_row = std::max(max_row, sum);
  }
  // Require a normalized row or column. Arbitrarily small uniform
  // weights can underflow when composed with the Fourier rows.
  const auto max_column = std::ranges::max(columns);
  if (max_row != 1 && max_column != 1)
    return MatrixBound::unknown;
  if (scale == 1)
    return MatrixBound::coordinates; // At most one signed unit per row and column.
  // ||A||_2^2 <= ||A||_1 ||A||_inf. Reserve a margin for subtraction:
  // ||(I - A)x|| >= (1 - 1/sqrt(2)) ||x|| for a contraction in this class.
  return max_row * max_column <= 0.5 ? MatrixBound::contraction : MatrixBound::averaging;
}

MatrixBound restricted_bound(MatrixBound bound, bool keeps_whole_columns) {
  if (!keeps_whole_columns && bound == MatrixBound::orthonormal_or_zero)
    return MatrixBound::nonexpansive;
  return bound;
}

// Reassociating a linear map can be inaccurate on a large stationary
// background or if coefficients amplify errors. Track these facts by value.
void linear_facts(const Graph &g, const hc::Registry &registry, Vertex v, int port,
                  const Values &values, Facts &f) {
  const auto &node = g[v];
  auto op = f.op;
  const auto &d    = node.infer.output_descs[port];
  if (d.dtype != D::F32)
    return;
  auto arg = [&](int p) -> const Facts & { return values.at(input(g, v, p)); };
  if (op == Primitive::convert) {
    // A mean subtraction alone does not bound the values. Reassociating
    // Fourier rows on arbitrarily scaled data can amplify a rounding error
    // at a cancelled frequency. Restrict this law to exact sensor samples.
    auto dtype = node.infer.input_descs.front().dtype;
    f.integer_samples = (dtype == D::U8 || dtype == D::U16) &&
                        node.spec.settings.value("strategy", "Real") == "Real";
  } else if (op == Primitive::subtract) {
    auto m = input(g, v, 1).first;
    if (registry.is_sync_registered(g[m].spec.kind) && in_degree(m, g) == 1 &&
        input(g, m, 0) == input(g, v, 0)) {
      auto &factory = registry.get_sync(g[m].spec.kind);
      if (auto *r = dynamic_cast<const hc::fusion::Reduction *>(&factory)) {
        auto reduction = r->reduction(g[m].spec.settings);
        f.centered = arg(0).integer_samples && reduction.mean && reduction.keepdims &&
                     reduction.axes.size() == 1 &&
                     (reduction.axes.front() == 0 || reduction.axes.front() == -int(d.rank()));
      }
    }
  } else if (op == Primitive::reshape || op == Primitive::copy) {
    const auto &source = node.infer.input_descs.front();
    f.integer_samples = arg(0).integer_samples;
    if (source.shape == d.shape)
      f.bound = arg(0).bound;
    f.centered = arg(0).centered && source.rank() && d.rank() && source.shape[0] == d.shape[0];
    f.binary   = arg(0).binary;
  } else if (node.infer.kind == hc::TaskKind::Async && in_degree(v, g) == 1 &&
             dynamic_cast<const hc::TensorTransport *>(&registry.get_async(node.spec.kind))) {
    if (d.rank() && packet_queue(g, v, d.shape[0])) {
      f.integer_samples = arg(0).integer_samples;
      f.centered = arg(0).centered;
      f.bound    = arg(0).bound;
      f.binary   = arg(0).binary;
    }
  } else if (op == Primitive::scalar) {
    const auto &value = node.spec.settings.at("value");
    f.binary          = value == 0 || value == 1;
  } else if (op == Primitive::select) {
    f.binary = arg(1).binary && arg(2).binary;
  } else if (op == Primitive::permute || op == Primitive::slice) {
    f.binary = arg(0).binary;
    if (d.rank() == 2)
      f.bound = restricted_bound(
          arg(0).bound, op == Primitive::slice && d.shape[0] == node.infer.input_descs[0].shape[0]);
  } else if (d.rank() == 2) {
    if (op == Primitive::literal)
      f.bound = constant_bound(node.spec.settings.at("values"), d.shape[0], d.shape[1]);
    else if (op == Primitive::eigenbasis && port == 1)
      f.bound = MatrixBound::orthonormal_or_zero;
    else if (op == Primitive::multiply) {
      // A binary row or column mask is multiplication by a diagonal contraction.
      for (int p : {0, 1}) {
        const auto &mask    = node.infer.input_descs[1 - p];
        bool        columns = mask.rank() < 2 || mask.shape[0] == 1;
        if (arg(p).bound != MatrixBound::unknown && node.infer.input_descs[p].shape == d.shape &&
            arg(1 - p).binary && (columns || mask.shape[1] == 1))
          f.bound = restricted_bound(arg(p).bound, columns);
      }
    }
  }
}

// Build a bounded linear expression for each value independently of its
// consumers. A row-preserving view or copy changes neither samples nor factors.
void linear_map(const Graph &g, Vertex v, const Values &facts, Facts &f) {
  const auto &node = g[v];
  const auto &out  = node.infer.output_descs.front();
  if (out.dtype != D::F32 || out.rank() < 2)
    return;
  auto operand = [&](int p) -> const Facts & { return facts.at(input(g, v, p)); };
  constexpr size_t max_members = 64;
  std::optional<LinearMap> map;
  if (f.op == Primitive::reshape || f.op == Primitive::copy) {
    const auto &in = node.infer.input_descs.front();
    if (in.rank() < 2 || in.shape.front() != out.shape.front())
      return;
    map = operand(0).linear;
  } else if (f.op == Primitive::matrix_product) {
    const auto &a = node.infer.input_descs.front();
    auto bound = operand(0).bound;
    if (bound == MatrixBound::unknown || a.rank() != 2 || a.shape[0] > 64 || a.shape[1] > 64 ||
        !default_product_math(node.spec.settings))
      return;
    if (operand(1).centered)
      map = LinearMap{.samples = input(g, v, 1)};
    else
      map = operand(1).linear;
    if (!map || map->residual)
      return;
    map->contraction |= bound == MatrixBound::contraction;
    map->factors.push_back(input(g, v, 0));
    const auto &factors = map->factors;
    map->projector = factors.size() == 2 && bound == MatrixBound::orthonormal_or_zero &&
                     facts.at(factors[0]).permutation == std::vector<int>{1, 0} &&
                     input(g, factors[0].first, 0) == factors[1];
  } else if (f.op == Primitive::subtract) {
    map = operand(1).linear;
    if (!map || map->residual || map->samples != input(g, v, 0) ||
        node.infer.input_descs[0].shape != node.infer.input_descs[1].shape)
      return;
    // D - D @ A loses precision near identity. Require a strict contraction
    // or an orthogonal projector B @ B.T with whole columns.
    if (!map->contraction && !map->projector)
      return;
    map->residual = true;
  }
  if (map && map->members.size() < max_members) {
    map->members.push_back(v);
    f.linear = std::move(map);
  }
}

Values analyze(const Graph &g, const hc::Registry &registry, std::span<const Vertex> order) {
  auto sensitive = decision_inputs(g, registry);
  Values values;
  Lines lines;
  for (auto v : order) {
    const auto &n    = g[v];
    auto op = primitive(registry, n.spec);
    const auto &j    = n.spec.settings;
    for (int p = 0; p < int(n.infer.output_descs.size()); ++p) {
      const auto &d = n.infer.output_descs[p];
      auto       &f = values[{v, p}];
      f.op = op;
      f.decision_reader = sensitive[v];
      linear_facts(g, registry, v, p, values, f);
      f.real        = d.dtype != D::CF32;
      f.nonnegative = (op == Primitive::magnitude || (op == Primitive::square && f.real));
      if (n.infer.output_descs.size() != 1 || op == Primitive::opaque)
        continue;
      linear_map(g, v, values, f);
      line_facts(g, v, lines, f);
      f.even |= even_transfer(g, v, values);
      if (!in_degree(v, g))
        continue;
      const auto &in = values.at(input(g, v, 0));
      if (op == Primitive::permute)
        f.permutation = axes(n.spec);
      // Reflection bits refer to [T,H,W], independent of a singleton
      // leading packet dimension. A general strided batch stays dense.
      if (d.rank() != 3 && (d.rank() != 4 || d.shape.front() != 1))
        continue;
      if (op == Primitive::fourier && !j.value("inverse", false) &&
          (j.at("axis") == int(d.rank()) - 3 || j.at("axis") == -3) &&
          n.infer.input_descs[0].dtype == D::F32) {
        f.reflection = Symmetry{1, true};
      } else if (op == Primitive::multiply) {
        for (int i = 0; i < 2; ++i)
          if (n.infer.input_descs[i].shape == d.shape && n.infer.input_descs[1 - i].rank() <= 2 &&
              values.at(input(g, v, 1 - i)).even)
            f.reflection = values.at(input(g, v, i)).reflection;
      } else if (in.reflection) {
        if (op == Primitive::fourier2 && in.reflection->conjugate)
          f.reflection = in.reflection->fourier(6);
        else if (op == Primitive::magnitude)
          f.reflection = in.reflection->magnitude();
        else if (op == Primitive::permute && d.rank() == 3) {
          unsigned mask = 0;
          for (int i = 0; i < 3; i++)
            if (in.reflection->axes & (1u << f.permutation[i]))
              mask |= 1u << i;
          f.reflection = Symmetry{mask, in.reflection->conjugate};
        } else if (op == Primitive::conjugate || op == Primitive::copy || op == Primitive::square)
          f.reflection = in.reflection;
      }
    }
  }
  return values;
}
using Node = hc::NodeSpec;

std::string note(const hc::TDesc &logical, size_t planes, Symmetry relation, bool dense = false,
                 size_t original = 0, std::span<const int> bins = {}) {
  auto shape = logical.shape;
  shape[logical.rank() - 3] = planes;
  std::string axes;
  for (unsigned i = 0; i < 3; i++)
    if (relation.axes & (1u << i))
      axes += (axes.empty() ? "" : ",") + std::to_string(i + logical.rank() - 3);
  auto text =
      std::format("{} | {}reflection axes {}\n{} | Logical {} | Physical {}",
                  relation.conjugate ? "Hermitian" : "Even", bins.empty() ? "" : "source ", axes,
                  dense ? "Dense" : "Compact", Json(logical.shape).dump(), Json(shape).dump());
  if (!bins.empty()) {
    text += std::format("\nSource N={} | bins", original);
    for (size_t i = 0; i < bins.size() && i < 16; ++i)
      text += std::format(" {}", bins[i]);
    if (bins.size() > 16)
      text += " ...";
  }
  return text;
}

// A value can be demanded both as representatives and as a dense tensor.
// Materialize on first dense use, then share that conversion with all other uses.
struct Storage {
  Port                    physical;
  std::optional<Port>     dense;
  std::optional<Symmetry> reflection;
};

struct Builder {
  const Graph            &g;
  const Values           &facts;
  bool                    cooperative;
  hc::GraphSpec           out;
  std::map<Port, Storage> values;
  std::set<std::string>   names;
  size_t                  serial = 0;
  explicit Builder(const Graph &graph, const Values &analysis, bool fusion)
      : g(graph), facts(analysis), cooperative(fusion) {
    for (auto v : boost::make_iterator_range(vertices(g)))
      names.insert(g[v].spec.name);
  }

  std::string name() {
    std::string s;
    do
      s = "__algebra_" + std::to_string(serial++);
    while (!names.insert(s).second);
    return s;
  }

  Port emit(Node spec, std::vector<Port> args) {
    auto v    = add_vertex(std::move(spec), out);
    int  slot = 0;
    for (auto [u, p] : args)
      add_edge(u, v, hc::EdgeSpec{p, slot++}, out);
    return {v, 0};
  }

  static Node reindex(std::string name, std::vector<int> lookup, bool spatial,
                      bool gather = false) {
    return {std::move(name),
            gather ? "numpy._representatives" : "numpy._expand",
            {{"_display", {{"planes", lookup.size()}, {"spatial", spatial}}},
             {"lookup", std::move(lookup)},
             {"spatial", spatial}}};
  }

  Port dense(Port from) {
    auto &value = values.at(from);
    if (!value.reflection)
      return value.physical;
    if (!value.dense) {
      auto &d = g[from.first].infer.output_descs.at(from.second);
      auto  n = d.shape[d.rank() - 3];
      auto  e = expansion(int(n), {});
      value.dense =
          emit(reindex(name(), std::move(e.lookup), value.reflection->axes == 7), {value.physical});
      out[value.dense->first].settings["_value"] = note(d, n, *value.reflection, true);
      if (cooperative)
        out[value.dense->first].settings["_origins"] = {g[from.first].spec.name};
    }
    return *value.dense;
  }

  // Keep the optimized implementation available as an alternative over these
  // physical operations. No layout assumption is made by the fusion selector.
  void alternative(Vertex first, Vertex anchor, const Offer &offer,
                   const std::vector<Port> &inputs) {
    auto last                       = num_vertices(out) - 1;
    values[{offer.nodes.back(), 0}] = {{last, 0}};
    if (!cooperative || std::set<Port>(inputs.begin(), inputs.end()).size() != inputs.size())
      return;
    Json a = {{"recipe", offer.replacement.settings}};
    for (auto v = first; v <= last; ++v) {
      a["members"].push_back(out[v].name);
      for (auto e : boost::make_iterator_range(in_edges(v, out))) {
        auto u = source(e, out);
        if (u >= first)
          continue;
        auto it = std::ranges::find(inputs, Port{u, out[e].out_idx});
        if (it == inputs.end())
          return;
        a["bindings"].push_back({v - first, out[e].in_idx, int(it - inputs.begin())});
      }
    }
    out[anchor].settings["_alternative"] = std::move(a);
  }

  void projected_rows(const Offer &o, const std::vector<Port> &ins) {
    const auto &j     = o.replacement.settings;
    auto        n     = j.at("length").get<int>();
    auto        e     = expansion(n, j.at("bins").get<std::vector<int>>());
    auto        rows  = e.unique.size();
    auto        norm  = j.at("norm").get<std::string>();
    double      scale = norm == "ortho" ? 1.0 / std::sqrt(n) : norm == "forward" ? 1.0 / n : 1.0;
    auto samples = ins.front();
    int  width   = 0;
    std::vector<std::pair<int, int>> ranges(rows, {0, n});
    // Fold opposite samples before applying a non-dyadic coefficient.
    // A fused multiply-add can otherwise leave a residual even for x-x
    // at a cancelled frequency. Even bins recurse on the half sums,
    // odd bins use the half differences. Keep only the groups requested.
    std::vector<Port> groups;
    for (int length = n, divisor = 1; length; length /= 2, divisor *= 2) {
      int half = length / 2;
      auto interval = [&](int start) {
        Json slice{{"start", start}, {"stop", start + half}};
        return emit({name(), "numpy.slice", {{"slices", Json::array({slice})}}}, {samples});
      };
      bool take = false, descend = false;
      for (size_t r = 0; r < rows; ++r) {
        int step = std::gcd(e.unique[r].bin, n);
        if (step == divisor) {
          take = true;
          ranges[r] = {width, half ? half : 1};
        }
        descend |= step > divisor;
      }
      if (!half) {
        groups.push_back(samples);
        ++width;
        break;
      }
      auto a = interval(0), b = interval(half);
      if (take) {
        groups.push_back(emit({name(), "numpy.subtract", Json::object()}, {a, b}));
        width += half;
      }
      if (!descend)
        break;
      samples = emit({name(), "numpy.add", Json::object()}, {a, b});
    }
    samples = groups.size() == 1 ? groups.front()
                                 : emit({name(), "numpy.concatenate", {{"axis", 0}}}, groups);
    // Stack real and imaginary rows so the only product touching X is real.
    // Reduce phases before evaluating the trigonometry, keeping DC and
    // Nyquist exactly real.
    std::vector<float> dft(2 * rows * width);
    for (size_t r = 0; r < rows; ++r)
      for (int t = 0; t < ranges[r].second; ++t) {
        auto column = ranges[r].first + t;
        int    k                = (e.unique[r].bin * t) % n;
        double phase            = -2 * std::numbers::pi * k / n;
        dft[r * width + column] = (4 * k) % (2 * n) == n ? 0.f : float(scale * std::cos(phase));
        dft[(r + rows) * width + column] = (2 * k) % n == 0 ? 0.f : float(scale * std::sin(phase));
      }
    auto d       = emit({name(),
                         "numpy.array",
                         {{"dtype", "F32"},
                          {"shape", {2 * rows, width}},
                          {"values", std::move(dft)},
                          {"_display", {{"Fourier rows", rows}, {"length", n}, {"norm", norm}}}}},
                        {});
    auto packed = emit({name(), "numpy.matmul", {{"math_mode", "default"}}}, {d, samples});
    auto part   = [&](size_t start) {
      Json interval{{"start", start}, {"stop", start + rows}};
      return emit({name(), "numpy.slice", {{"slices", Json::array({interval})}}}, {packed});
    };
    auto real = part(0), imag = part(rows);
    auto unit = emit({name(), "numpy.scalar", {{"dtype", "CF32"}, {"value", 0}, {"imag", 1}}}, {});
    auto imaginary    = emit({name(), "numpy.multiply", Json::object()}, {imag, unit});
    auto spectrum     = emit({name(), "numpy.add", Json::object()}, {real, imaginary});
    auto last         = o.nodes.back();
    auto shape        = g[last].infer.output_descs.front().shape;
    shape.front()     = rows;
    auto planes       = emit({name(), "numpy.reshape", {{"shape", shape}}}, {spectrum});
    auto output       = emit(reindex(g[last].spec.name, std::move(e.lookup), false), {planes});
    values[{last, 0}] = {output};
  }

  void spectrum(const Offer &o, const std::vector<Port> &ins) {
    const auto &recipe = o.replacement.settings;
    const auto &j      = recipe.at("plan");
    auto        first  = num_vertices(out);
    auto        x      = ins[0];
    size_t i = 0;
    while (facts.at({o.nodes.at(i), 0}).op != Primitive::fourier)
      x = emit(g[o.nodes[i++]].spec, {x});
    auto fft = o.nodes.at(i);
    auto temporal = g[fft].infer.output_descs.front().rank() - 3;
    auto n = g[fft].infer.output_descs.front().shape[temporal];
    auto     bins = j.at("bins").get<std::vector<int>>();
    auto     e    = expansion(int(n), bins);
    auto     k    = n / 2 + 1;
    Symmetry relation{1, true};
    auto     r2c           = g[fft].spec;
    r2c.kind               = "numpy._r2c";
    if (!r2c.settings.contains("_value"))
      r2c.settings["_value"] = note(g[fft].infer.output_descs.front(), k, relation);
    x                      = emit(r2c, {x});
    auto anchor            = x.first;
    bool compact = true, inverse = false;
    int  side             = 1;
    auto logical          = g[fft].infer.output_descs.front();
    logical.shape[temporal] = e.lookup.size();
    auto expand           = [&](std::string id) {
      x = emit(reindex(std::move(id), e.lookup, relation.axes == 7), {x});
      out[x.first].settings["_value"] = note(logical, e.lookup.size(), relation, true, n, bins);
      compact                         = false;
    };
    const auto selection_end = j.at("selection_end").get<size_t>();
    for (++i; i < o.nodes.size(); ++i) {
      auto        v    = o.nodes[i];
      auto        s    = g[v].spec;
      const auto &d    = g[v].infer.output_descs.front();
      auto        op   = facts.at({v, 0}).op;
      if (i + 1 < selection_end)
        continue;
      if (!bins.empty() && i + 1 == selection_end) {
        std::vector<int> table;
        for (auto rep : e.unique)
          table.push_back(rep.bin + 1);
        auto select               = reindex(s.name, std::move(table), false, true);
        select.settings["_value"] = note(d, e.unique.size(), relation, false, n, bins);
        x                         = emit(select, {x});
        continue;
      }
      std::vector<Port> args;
      if (op == Primitive::multiply) {
        if (inverse || !j.contains("inverse_norm") || !j.at("preserved").get<bool>())
          expand(name());
        args = {x, ins.at(side++)};
        if (o.bindings.contains({v, 0}))
          std::swap(args[0], args[1]);
      } else {
        if (op == Primitive::fourier2) {
          inverse = s.settings.value("inverse", false);
          if (compact)
            relation = relation.fourier(6);
        }
        if (op == Primitive::magnitude)
          relation = relation.magnitude();
        args = {x};
      }
      logical = d;
      if (compact) {
        if (s.settings.empty())
          s.settings = Json::object();
        if (!s.settings.contains("_value"))
          s.settings["_value"] = note(d, e.unique.size(), relation, false, n, bins);
        if (v == o.nodes.back())
          s.name = name();
      }
      x = emit(std::move(s), args);
    }
    if (compact) {
      auto id = g[o.nodes.back()].spec.name;
      if (out[x.first].name == id) {
        if (cooperative && !out[x.first].settings.contains("_origins"))
          out[x.first].settings["_origins"] = {id};
        out[x.first].name = name();
      }
      expand(id);
    }
    alternative(first, anchor, o, ins);
  }

  void product(const Offer &o, const std::vector<Port> &ins) {
    auto                  &recipe = o.replacement.settings;
    const unsigned         mask = recipe.at("transforms"), absorb = recipe.at("absorbable");
    auto                   first = num_vertices(out);
    std::map<Vertex, Port> operands;
    Vertex                 anchor{};
    for (auto v : o.nodes) {
      auto s   = g[v].spec;
      auto arg = [&](int i) {
        if (auto it = o.bindings.find({v, i}); it != o.bindings.end())
          return ins.at(it->second);
        return operands.at(input(g, v, i).first);
      };
      auto op = facts.at({v, 0}).op;
      if (op == Primitive::conjugate)
        operands[v] = arg(0);
      else if (op == Primitive::permute)
        operands[v] = emit(s, {arg(0)});
      else {
        if (op != Primitive::matrix_product)
          throw std::invalid_argument("Expected a product or a declared operand transform");
        std::vector<Port> args;
        for (int i = 0; i < 2; ++i) {
          auto a = arg(i);
          if (mask & ~absorb & (1u << i))
            a = emit({name(), "numpy.conj", Json::object()}, {a});
          args.push_back(a);
        }
        auto id  = g[o.nodes.back()].spec.name;
        auto val = emit(
            {mask & 4 ? name() : id, "numpy._matmul", {{"conjugations", mask & absorb}}}, args);
        anchor = val.first;
        if (mask & 4)
          emit({id, "numpy.conj", Json::object()}, {val});
        break;
      }
    }
    alternative(first, anchor, o, ins);
  }

  void ordinary(Vertex v, bool compact) {
    auto              s = g[v].spec;
    std::vector<Port> args;
    for (int i = 0; i < int(in_degree(v, g)); i++) {
      auto port = input(g, v, i);
      if (compact && facts.at({v, 0}).op != Primitive::fourier && values.at(port).reflection)
        args.push_back(values.at(port).physical);
      else
        args.push_back(dense(port));
    }
    std::optional<Symmetry> relation;
    if (compact) {
      auto &d  = g[v].infer.output_descs.front();
      relation = facts.at({v, 0}).reflection;
      if (facts.at({v, 0}).op == Primitive::fourier)
        s.kind = "numpy._r2c";
      if (s.settings.empty())
        s.settings = Json::object();
      if (!s.settings.contains("_value"))
        s.settings["_value"] = note(d, d.shape[d.rank() - 3] / 2 + 1, *relation);
    }
    if (!compact && !g[v].on_change && g[v].infer.output_descs.size() == 1 &&
        facts.at({v, 0}).reflection && !s.settings.contains("_value")) {
      auto &d = g[v].infer.output_descs.front();
      if (s.settings.empty())
        s.settings = Json::object();
      s.settings["_value"] = note(d, d.shape[d.rank() - 3], *facts.at({v, 0}).reflection, true);
      if (facts.at({v, 0}).op == Primitive::fourier && facts.at({v, 0}).decision_reader)
        s.settings["_value"].get_ref<std::string &>() += "\nSource FFT order | downstream decision";
      else if (facts.at({v, 0}).projection_blocked)
        s.settings["_value"].get_ref<std::string &>() += "\nDFT rows blocked | unbounded projection consumer";
    }
    auto nv = emit(std::move(s), args);
    for (int p = 0; p < int(g[v].infer.output_descs.size()); p++)
      values[{v, p}] = {{nv.first, p}, {}, relation};
  }
};

// Account for a compact producer once, and one dense copy per requested value,
// regardless of how many branches consume it. One read/write pass per FFT axis.
std::set<Vertex> shared_chain(const Graph &g, const Values &facts, Vertex root) {
  auto &n = g[root];
  if (n.on_change || n.infer.output_descs.size() != 1 || facts.at({root, 0}).decision_reader ||
      facts.at({root, 0}).op != Primitive::fourier ||
      n.infer.constness == hc::ConstInferenceState::Constant ||
      !facts.at({root, 0}).reflection || !valid_fft_controls(n.spec.settings) ||
      !n.spec.settings.value("allow_hermitian", true))
    return {};
  auto &x      = n.infer.input_descs.front();
  auto  length = x.shape[x.rank() - 3];
  if (length < 3 || length > 65536 || x.num_elements() > INT_MAX ||
      x.offset % hc::size_of(D::F32) || x.strides != hc::TDesc(x.shape, x.dtype, x.mem_loc).strides)
    return {};
  std::set<Vertex>    compact{root};
  std::vector<Vertex> todo{root};
  bool                shared = false;
  Cost                full, reduced;
  while (!todo.empty()) {
    auto v = todo.back();
    todo.pop_back();
    auto &node      = g[v];
    bool  expansion = false;
    shared |= out_degree(v, g) > 1;
    auto bytes  = node.infer.output_descs.front().logical_bytes();
    auto half   = bytes / length * (length / 2 + 1);
    auto passes = facts.at({v, 0}).op == Primitive::fourier2 ? 2 : 1;
    for (int i = 0; i < passes; i++) {
      full.pass(bytes, bytes);
      reduced.pass(half, half);
    }
    for (auto edge : boost::make_iterator_range(out_edges(v, g))) {
      auto        u   = target(edge, g);
      const auto &out = g[u].infer.output_descs;
      // Copies own a new allocation and a new 1-D transform establishes
      // its own symmetry, with independent layout and precision eligibility.
      // A terminal producer is an exported value even without an explicit
      // sink. Expand once at its input to keep its public descriptor dense.
      if (out_degree(u, g) && !g[u].on_change && out.size() == 1 && out.front().shape == x.shape &&
          facts.at({u, 0}).reflection && facts.at({u, 0}).op != Primitive::permute &&
          facts.at({u, 0}).op != Primitive::copy && facts.at({u, 0}).op != Primitive::fourier &&
          (facts.at({u, 0}).op != Primitive::fourier2 ||
           (valid_fft_controls(g[u].spec.settings) &&
            !g[u].spec.settings.value("prefer_fp16", false)))) {
        if (compact.insert(u).second)
          todo.push_back(u);
      } else
        expansion = true;
    }
    if (expansion)
      reduced.pass(bytes, bytes);
  }
  if (!shared || !(reduced < full))
    return {};
  return compact;
}

std::optional<hc::GraphSpec> lower(const Graph &input_graph, const hc::Registry &registry,
                                   bool cooperative) {
  Graph g       = input_graph;
  bool  changed = false;
  while (canonicalize(g, registry))
    changed = true;
  auto             order = order_of(g);
  auto             facts = analyze(g, registry, order);
  std::set<Vertex> compact;
  for (auto v : order)
    compact.merge(shared_chain(g, facts, v));

  std::vector<Offer> candidates;
  alternatives(g, registry, order, facts, candidates);
  std::map<Vertex, const Offer *> owner;
  for (auto o : select(g, candidates)) {
    if (std::ranges::any_of(o->nodes, [&](Vertex v) {
          return compact.contains(v) || g[v].on_change ||
                 !g[v].infer.requires_semi_constant_inputs.empty();
        }))
      continue;
    for (auto v : o->nodes)
      owner[v] = o;
  }
  if (!changed && compact.empty() && owner.empty() &&
      std::ranges::none_of(facts, [](const auto &f) { return f.second.reflection.has_value(); }))
    return {};
  Builder b(g, facts, cooperative);
  for (auto v : order) {
    auto entry = owner.find(v);
    if (entry == owner.end()) {
      b.ordinary(v, compact.contains(v));
      continue;
    }
    auto &o = *entry->second;
    if (v != o.nodes.back())
      continue;
    std::vector<Port> inputs;
    for (auto port : o.inputs)
      inputs.push_back(b.dense(port));
    const auto first = num_vertices(b.out);
    if (o.replacement.settings.at("host") == "projected_rows")
      b.projected_rows(o, inputs);
    else if (o.replacement.settings.at("host") == "spectral")
      b.spectrum(o, inputs);
    else
      b.product(o, inputs);
    if (cooperative) {
      // Recovered backends already name the source members. Synthetic
      // arithmetic selected independently must also retain that provenance.
      std::vector<std::string> origins;
      for (auto node : o.nodes)
        origins.push_back(g[node].spec.name);
      for (auto p = first; p < num_vertices(b.out); ++p) {
        auto &node = b.out[p];
        if (!node.settings.contains("_origins") &&
            std::ranges::find(origins, node.name) == origins.end())
          node.settings["_origins"] = origins;
      }
    }
  }
  return std::move(b.out);
}

// Keep all legal canonical cancellations but defer product layout and compact
// representations. This leaves fusion free to place producers differently.
std::optional<hc::GraphSpec> canonical_form(const Graph &input_graph, const hc::Registry &registry) {
  Graph g = input_graph;
  if (!canonicalize(g, registry))
    return {};
  while (canonicalize(g, registry)) {
  }
  return contract(g, {});
}

// Extra passes beyond one primitive input read and output write. Transform
// in fft.cu scales while unpacking and needs two complex scratch round trips.
Cost transform_overhead(const holoflow::runtime::NodePlan &node) {
  const auto &kind = node.spec.kind;
  if (kind == "numpy.sum" &&
      GlobalSum::supports(node.infer.input_descs.front(), node.infer.output_descs.front())) {
    auto n = node.infer.input_descs.front().num_elements();
    return {2 * sizeof(float) * GlobalSum::blocks(n), 1};
  }
  const bool spatial = kind == "numpy.fft.fft2", real = kind == "numpy._r2c";
  if (!spatial && !real && kind != "numpy.fft.fft")
    return {};
  const auto &x = node.infer.input_descs.front();
  const auto &j = node.spec.settings;
  auto output = node.infer.output_descs.front().logical_bytes();
  Cost cost;
  if (!real && (x.dtype != D::CF32 || x.strides != hc::TDesc(x.shape, x.dtype, x.mem_loc).strides)) {
    cost.pass(output, output);
    cost.pass(output, output);
    return cost;
  }
  auto d = spatial ? int(x.rank()) - 2 : j.at("axis").get<int>();
  if (d < 0)
    d += int(x.rank());
  auto length = x.shape.at(d) * (spatial ? x.shape.back() : size_t{1});
  if (!spatial && !real) {
    // A strided C2C call processes one group per leading index.
    size_t outer = 1;
    for (int i = 0; i < d; ++i)
      outer *= x.shape[i];
    if (x.num_elements() > outer * length)
      cost.launches = static_cast<unsigned>(std::min<size_t>(outer - 1, UINT_MAX - 1));
  }
  auto norm = j.value("norm", std::string("backward"));
  if (length > 1 && (norm == "ortho" || norm == (j.value("inverse", false) ? "backward" : "forward")))
    cost.pass(output, output);
  return cost;
}

// Logical traffic is a deterministic ranking proxy. A backend that knows
// about extra passes, compact domains or recomputation supplies its own bill.
using Cover = std::vector<const Offer *>;
holoflow::runtime::PlanSelection::Cost estimate(const Graph &g, const Cover &cover,
                                                bool price_axes = false) {
  std::uint64_t traffic = 0, launches = 0;
  auto charge = [](std::uint64_t &sum, std::uint64_t amount) {
    constexpr auto max = std::numeric_limits<std::uint64_t>::max();
    sum = amount > max - sum ? max : sum + amount;
  };
  // The host and the primitive already charge the first input/output pass.
  // Price the second complex axis in joint trials without inventing a launch
  // or changing the independent fusion and algebra heuristic controls.
  auto complex_pass = [&](std::uint64_t values) {
    constexpr auto bytes = 2 * sizeof(float) * 2; // complex read and write
    constexpr auto max   = std::numeric_limits<std::uint64_t>::max();
    charge(traffic, values > max / bytes ? max : values * bytes);
  };
  // Price the entire cover. A plain stage outside either competing group
  // still reads its inputs and writes its outputs on every packet.
  std::vector<const Offer *> owner(num_vertices(g));
  for (auto offer : cover)
    for (auto v : offer->nodes)
      owner[v] = offer;
  auto desc = [&](Port p) -> const hc::TDesc & { return g[p.first].infer.output_descs.at(p.second); };
  for (auto v : boost::make_iterator_range(vertices(g))) {
    auto offer = owner[v];
    if (offer && v != offer->nodes.front())
      continue;
    const auto &node = g[v];
    const auto &inf  = node.infer;
    if (node.on_change || inf.kind != hc::TaskKind::Sync ||
        inf.constness == hc::ConstInferenceState::Constant ||
        inf.input_descs.empty() || inf.output_descs.empty())
      continue;
    const auto &s = offer ? offer->replacement.settings : node.spec.settings;
    if (offer || node.spec.kind == "CooperativeFusion") {
      const auto &input = offer ? desc(offer->inputs.front()) : inf.input_descs.front();
      if (price_axes && s.contains("fft2_work")) {
        const auto &work = s.at("fft2_work");
        auto        n    = input.num_elements();
        complex_pass(n); // Second axis. Count the cuFFT call as one logical launch.
        if (work.at("callbacks").get<bool>()) {
          charge(launches, 1); // Bind current input and output slots for replay.
          if (work.at("reduction").get<bool>()) {
            // The common output write covers clearing the destination.
            // Count one read and one write per sample, excluding retries.
            charge(traffic, n * sizeof(float));
            charge(traffic, n * sizeof(float));
            charge(launches, 1);
          }
        } else {
          // One complex scratch round trip per separate input or output map.
          for (auto key : {"load", "project"})
            if (work.at(key).get<bool>()) {
              complex_pass(n);
              charge(launches, 1);
            }
        }
        if (work.at("scale").get<bool>()) {
          complex_pass(n);
          charge(launches, 1);
        }
      }
      if (s.value("host", "") == "spectral") {
        bool callbacks = s.value("callbacks", true);
        if (s.at("schedule") == "sensor") {
          bool load = sensor_callback_eligible(input, callbacks);
          if (!load) {
            complex_pass(input.num_elements()); // Conversion scratch before cuFFT.
            charge(launches, 1);
          }
          if (s.contains("plan") && s.at("plan").at("output_scale").get<float>() != 1.f &&
              (!load || !s.at("plan").at("store_callback").get<bool>())) {
            complex_pass(input.num_elements()); // Separate normalization after cuFFT.
            charge(launches, 1);
          }
        }
        if (s.at("schedule") == "hermitian") {
          // bind_slots or Samples precedes every compact temporal transform.
          charge(launches, 1);
          if (!callbacks) {
            auto scratch = input.num_elements() * hc::size_of(D::F32);
            charge(traffic, scratch);
            charge(traffic, scratch);
          }
        }
      }
      if (s.contains("estimated_bytes") && s.contains("estimated_launches")) {
        charge(traffic, s.at("estimated_bytes").get<std::uint64_t>());
        charge(launches, s.at("estimated_launches").get<std::uint64_t>());
        continue;
      }
      if (s.contains("plan") && s.at("plan").contains("estimated_bytes") &&
          s.at("plan").contains("estimated_launches")) {
        const auto &compact = s.at("plan");
        if (price_axes && s.at("schedule") == "hermitian") {
          auto length = input.shape[input.rank() - 3];
          auto pixels = input.num_elements() / length;
          auto unique = compact.at("representatives").get<size_t>();
          auto count  = compact.at("bins").empty() ? length : compact.at("bins").size();
          if (compact.contains("forward_norm"))
            complex_pass(unique * pixels);
          if (compact.contains("inverse_norm"))
            complex_pass((compact.at("preserved").get<bool>() ? unique : count) * pixels);
          if (compact.contains("product_norm"))
            complex_pass(count * pixels);
        }
        // The spectral estimate omits the common read of the temporal source.
        charge(traffic, input.logical_bytes());
        charge(traffic, compact.at("estimated_bytes").at(1).get<std::uint64_t>());
        charge(launches, compact.at("estimated_launches").at(1).get<std::uint64_t>());
        continue;
      }
      // Product placement reports the overhead in addition to the BLAS call.
      charge(traffic, s.value("extra_bytes", std::uint64_t{}));
      charge(launches, s.value("extra_launches", std::uint64_t{}));
      if (offer) {
        std::set<Port> accessed;
        for (auto port : offer->inputs)
          if (accessed.insert(port).second)
            charge(traffic, desc(port).logical_bytes());
        for (auto [port, _] : offer->outputs)
          charge(traffic, desc(port).logical_bytes());
        charge(launches, 1);
        continue;
      }
    }
    bool writes = false;
    for (size_t i = 0; i < inf.output_descs.size(); ++i) {
      if (std::ranges::any_of(inf.in_place, [i](const auto &alias) {
            return alias.read_only_alias && alias.out_idx == int(i);
          }))
        continue;
      charge(traffic, inf.output_descs[i].logical_bytes());
      writes = true;
    }
    if (!writes)
      continue;
    if (price_axes && (node.spec.kind == "numpy.fft.fft2" || node.spec.kind == "numpy.fft.irfft2"))
      complex_pass(inf.input_descs.front().num_elements());
    if (price_axes && node.spec.kind == "numpy.fft.rfft2")
      complex_pass(inf.output_descs.front().num_elements());
    const auto overhead = transform_overhead(node);
    charge(traffic, overhead.bytes);
    charge(launches, overhead.launches);
    charge(launches, 1);
    std::set<Port> accessed;
    for (auto edge : boost::make_iterator_range(in_edges(v, g))) {
      auto u = source(edge, g);
      auto p = g[edge].spec.out_idx;
      if (!accessed.emplace(u, p).second || (inf.specialize_scalar_inputs && g[u].constant_scalar(p)))
        continue;
      const bool indexed = node.spec.kind == "numpy._expand" || node.spec.kind == "numpy._representatives";
      charge(traffic, indexed ? inf.output_descs.front().logical_bytes()
                              : g[u].infer.output_descs.at(p).logical_bytes());
    }
  }
  return {traffic, launches};
}

auto plan_cost(const Graph &g) { return estimate(g, {}, true); }
} // namespace

// A horizontal launch may save a read but displace several disjoint fusions.
// Compare complete legal plans in stable discovery order. Keep the existing
// priority on exact ties. With multiple independent conflicts, also try a
// bounded number of single changes to the cheapest complete plan so far.
Cover select_cover(const Graph &g, const std::vector<Offer> &offers) {
  auto best = select(g, offers);
  Cover siblings, ordinary;
  for (const auto &offer : offers)
    if (offer.rejection.empty())
      (offer.replacement.settings.value("horizontal", false) ? siblings : ordinary).push_back(&offer);
  if (siblings.empty() || (siblings.size() == 1 && ordinary.empty()))
    return best;
  auto cost = estimate(g, best);
  auto consider = [&](Cover priority) {
    // Deprioritize conflicting siblings without dropping independent groups
    // that happen to be beyond the single-change search budget.
    std::set<const Offer *> first(priority.begin(), priority.end());
    priority.insert(priority.end(), ordinary.begin(), ordinary.end());
    for (auto sibling : siblings)
      if (!first.contains(sibling))
        priority.push_back(sibling);
    auto trial = select_ordered(g, priority);
    if (trial == best)
      return;
    auto price = estimate(g, trial);
    if (price < cost) {
      cost = price;
      best = std::move(trial);
    }
  };
  consider({});
  consider(siblings);
  if (siblings.size() > 1) {
    constexpr size_t max_changes = 5;
    for (size_t i = 0; i < std::min(max_changes, siblings.size()); ++i) {
      Cover priority;
      if (std::ranges::find(best, siblings[i]) == best.end())
        priority.push_back(siblings[i]);
      for (auto offer : siblings)
        if (offer != siblings[i] && std::ranges::find(best, offer) != best.end())
          priority.push_back(offer);
      consider(std::move(priority));
    }
  }
  return best;
}

// Recover an optional execution alternative over the rewritten graph. Intervening
// compiler passes may have replaced some of its stages. The unfused operations
// remain executable in that case, as well as when a competing offer wins.
void recover(const Graph &g, std::vector<Offer> &offers) {
  std::map<std::string, Vertex> names;
  for (auto v : boost::make_iterator_range(vertices(g)))
    names.emplace(g[v].spec.name, v);
  for (auto v : boost::make_iterator_range(vertices(g))) {
    auto &s = g[v].spec;
    if ((s.kind != "numpy._r2c" && s.kind != "numpy._matmul") ||
        !s.settings.contains("_alternative"))
      continue;
    auto &a = s.settings.at("_alternative");
    Offer o;
    for (auto &name : a.at("members")) {
      auto it = names.find(name.get<std::string>());
      if (it == names.end())
        break;
      o.nodes.push_back(it->second);
    }
    if (o.nodes.size() != a.at("members").size())
      continue;
    for (const auto &entry : a.at("bindings")) {
      auto stage = o.nodes.at(entry.at(0).get<size_t>());
      int  port = entry.at(1), index = entry.at(2);
      o.bindings[{stage, port}] = index;
      if (o.inputs.size() <= size_t(index))
        o.inputs.resize(index + 1);
      o.inputs[index] = input(g, stage, port);
    }
    o.outputs[{o.nodes.back(), 0}] = 0;
    o.replacement                  = g[o.nodes.back()].spec;
    o.replacement.kind             = "CooperativeFusion";
    o.replacement.settings         = a.at("recipe");
    offers.push_back(std::move(o));
  }
}
} // namespace numpy::opt::planning

namespace numpy {
holoflow::runtime::PlanSelection plan_selection() {
  // Two independent resident probes measured 1.15–1.18 us/launch and
  // 803–835 GB/s for streaming reads/writes. Round to one MiB per launch.
  constexpr std::uint64_t launch_bytes = 1u << 20;
  return {.alternative = opt::planning::canonical_form, .cost = opt::planning::plan_cost,
          .launch_bytes = launch_bytes};
}

void configure_passes(holoflow::runtime::Compiler::Config &config, bool algebra, bool fusion,
                      bool joint_selection) {
  config.simplify_tasks = {};
  if (algebra)
    config.simplify_tasks = [fusion](const auto &graph, const auto &registry) {
      return simplify(graph, registry, fusion);
    };
  config.lower_cooperative_tasks = fusion ? lower_cooperative : nullptr;
  config.selection = {};
  if (joint_selection && algebra && fusion)
    config.selection = plan_selection();
}

std::optional<holoflow::core::GraphSpec> simplify(const holoflow::runtime::GraphPlan &g,
                                                  const holoflow::core::Registry     &registry,
                                                  bool                                cooperative) {
  return opt::planning::lower(g, registry, cooperative);
}
} // namespace numpy
