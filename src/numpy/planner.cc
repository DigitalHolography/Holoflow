// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#include "planner.hh"
#include "metadata.hh"
#include "numpy/optimizer.hh"
#include <format>

namespace numpy::opt::planning {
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

// Prove modular evenness for real transfer expressions. A square of an exact
// signed unit frequency grid is even, including the unpaired Nyquist sample.
// Arbitrary arrays (even constant ones) carry no such guarantee.
bool even_transfer(const Graph &g, Vertex v, const Values &facts) {
  const auto &node = g[v];
  if (node.infer.output_descs.size() != 1)
    return false;
  const auto &d = node.infer.output_descs[0];
  if (d.dtype != D::F32)
    return false;
  if (d.num_elements() == 1)
    return true;
  const auto &kind = node.spec.kind;
  if (kind == "numpy.square") {
    auto grid = input(g, v, 0).first;
    while (g[grid].spec.kind == "numpy.reshape")
      grid = input(g, grid, 0).first;
    if (g[grid].spec.kind == "numpy.concatenate" && in_degree(grid, g) == 2 &&
        std::ranges::count_if(d.shape, [](auto n) { return n > 1; }) == 1) {
      auto range = [&](int p, double start, size_t count) {
        const auto &r = g[input(g, grid, p).first];
        return r.spec.kind == "numpy.arange" && r.spec.settings.at("start") == start &&
               r.spec.settings.at("step") == 1 &&
               r.infer.output_descs[0].shape == std::vector<size_t>{count};
      };
      auto n = d.num_elements();
      if (range(0, 0, (n + 1) / 2) && range(1, -double(n / 2), n / 2))
        return true;
    }
  }
  if (kind != "numpy.square" && kind != "numpy.clip" && kind != "numpy.multiply" &&
      kind != "numpy.subtract" && kind != "numpy.add")
    return false;
  for (auto e : boost::make_iterator_range(in_edges(v, g)))
    if (!facts.at({source(e, g), g[e].spec.out_idx}).even)
      return false;
  return true;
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
    if (op == Law::unknown || op == Law::product || in_degree(v, g) > 3 ||
        node.infer.output_descs.size() != 1 ||
        node.infer.constness == hc::ConstInferenceState::Constant)
      continue;
    if (op == Law::permutation) {
      auto u = input(g, v, 0).first;
      if (g[u].spec.kind == node.spec.kind && out_degree(u, g) == 1) {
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
    if (op == Law::conjugate) {
      // Dropping a copy cannot change the consumer's stride or alias contract.
      if (!out_degree(v, g) || protected_outputs.contains({v, 0}))
        continue;
      if (Json(node.infer.input_descs[0]) != Json(node.infer.output_descs[0]) &&
          !std::ranges::all_of(boost::make_iterator_range(out_edges(v, g)),
                               [&](auto e) { return g[target(e, g)].spec.kind == "numpy.abs"; }))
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

Values analyze(const Graph &g, std::span<const Vertex> order) {
  Values values;
  for (auto v : order) {
    const auto &n    = g[v];
    const auto &kind = n.spec.kind;
    const auto &j    = n.spec.settings;
    for (int p = 0; p < int(n.infer.output_descs.size()); ++p) {
      const auto &d = n.infer.output_descs[p];
      auto       &f = values[{v, p}];
      f.real        = d.dtype != D::CF32;
      f.nonnegative = (kind == "numpy.abs" || (kind == "numpy.square" && f.real));
      if (n.infer.output_descs.size() != 1 || !kind.starts_with("numpy."))
        continue;
      f.even = even_transfer(g, v, values);
      if (!in_degree(v, g))
        continue;
      const auto &in = values.at(input(g, v, 0));
      if (kind == "numpy.transpose")
        f.permutation = axes(n.spec);
      if (d.rank() != 3)
        continue;
      if (kind == "numpy.fft.fft" && !j.value("inverse", false) &&
          (j.at("axis") == 0 || j.at("axis") == -3) && n.infer.input_descs[0].dtype == D::F32) {
        f.reflection = Symmetry{1, true};
      } else if (in.reflection) {
        if (kind == "numpy.fft.fft2" && in.reflection->conjugate)
          f.reflection = in.reflection->fourier(6);
        else if (kind == "numpy.abs")
          f.reflection = in.reflection->magnitude();
        else if (kind == "numpy.transpose") {
          unsigned mask = 0;
          for (int i = 0; i < 3; i++)
            if (in.reflection->axes & (1u << f.permutation[i]))
              mask |= 1u << i;
          f.reflection = Symmetry{mask, in.reflection->conjugate};
        } else if (kind == "numpy.conj" || kind == "numpy.copy" || kind == "numpy.square" ||
                   (kind == "numpy.multiply" && values.at(input(g, v, 1)).even &&
                    n.infer.input_descs[1].rank() <= 2 && n.infer.input_descs[0].shape == d.shape))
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
  shape[0]   = planes;
  std::string axes;
  for (unsigned i = 0; i < 3; i++)
    if (relation.axes & (1u << i))
      axes += (axes.empty() ? "" : ",") + std::to_string(i);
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
      auto  e = expansion(int(d.shape.front()), {});
      value.dense =
          emit(reindex(name(), std::move(e.lookup), value.reflection->axes == 7), {value.physical});
      out[value.dense->first].settings["_value"] = note(d, d.shape[0], *value.reflection, true);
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

  void spectrum(const Offer &o, const std::vector<Port> &ins) {
    const auto &recipe = o.replacement.settings;
    const auto &j      = recipe.at("plan");
    auto        first  = num_vertices(out);
    auto        x      = ins[0];
    auto        fft    = o.nodes.front();
    if (g[fft].spec.kind == "numpy.astype") {
      x   = emit(g[fft].spec, {x});
      fft = o.nodes[1];
    }
    auto     n    = g[fft].infer.output_descs.front().shape[0];
    auto     bins = j.at("bins").get<std::vector<int>>();
    auto     e    = expansion(int(n), bins);
    auto     k    = n / 2 + 1;
    Symmetry relation{1, true};
    auto     r2c           = g[fft].spec;
    r2c.kind               = "numpy._r2c";
    r2c.settings["_value"] = note(g[fft].infer.output_descs.front(), k, relation);
    x                      = emit(r2c, {x});
    auto anchor            = x.first;
    bool compact = true, inverse = false, gathered = false;
    int  side             = 1;
    auto logical          = g[fft].infer.output_descs.front();
    logical.shape.front() = e.lookup.size();
    auto expand           = [&](std::string id) {
      x = emit(reindex(std::move(id), e.lookup, relation.axes == 7), {x});
      out[x.first].settings["_value"] = note(logical, e.lookup.size(), relation, true, n, bins);
      compact                         = false;
    };
    for (auto v : o.nodes) {
      auto        s    = g[v].spec;
      const auto &d    = g[v].infer.output_descs.front();
      const auto &kind = s.kind;
      if (kind == "numpy.astype" || v == fft || kind == "numpy.slice")
        continue;
      if (!bins.empty() && !gathered && (kind == "numpy.copy" || kind == "numpy.concatenate")) {
        std::vector<int> table;
        for (auto rep : e.unique)
          table.push_back(rep.bin + 1);
        auto select               = reindex(s.name, std::move(table), false, true);
        select.settings["_value"] = note(d, e.unique.size(), relation, false, n, bins);
        x                         = emit(select, {x});
        gathered                  = true;
        continue;
      }
      std::vector<Port> args;
      if (kind == "numpy.multiply") {
        if (inverse || !j.contains("inverse_norm") || !j.at("preserved").get<bool>())
          expand(name());
        args = {x, ins.at(side++)};
      } else {
        if (kind == "numpy.fft.fft2") {
          inverse = s.settings.value("inverse", false);
          if (compact)
            relation = relation.fourier(6);
        }
        if (kind == "numpy.abs")
          relation = relation.magnitude();
        args = {x};
      }
      logical = d;
      if (compact) {
        if (s.settings.empty())
          s.settings = Json::object();
        s.settings["_value"] = note(d, e.unique.size(), relation, false, n, bins);
        if (v == o.nodes.back())
          s.name = name();
      }
      x = emit(std::move(s), args);
    }
    if (compact) {
      auto id = g[o.nodes.back()].spec.name;
      if (out[x.first].name == id)
        out[x.first].name = name();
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
      if (s.kind == "numpy.conj")
        operands[v] = arg(0);
      else if (s.kind == "numpy.transpose")
        operands[v] = emit(s, {arg(0)});
      else {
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
      if (compact && i == 0 && s.kind != "numpy.fft.fft")
        args.push_back(values.at(port).physical);
      else
        args.push_back(dense(port));
    }
    std::optional<Symmetry> relation;
    if (compact) {
      auto &d  = g[v].infer.output_descs.front();
      relation = facts.at({v, 0}).reflection;
      if (s.kind == "numpy.fft.fft")
        s.kind = "numpy._r2c";
      if (s.settings.empty())
        s.settings = Json::object();
      s.settings["_value"] = note(d, d.shape[0] / 2 + 1, *relation);
    }
    if (!compact && g[v].infer.output_descs.size() == 1 && facts.at({v, 0}).reflection) {
      auto &d = g[v].infer.output_descs.front();
      if (s.settings.empty())
        s.settings = Json::object();
      s.settings["_value"] = note(d, d.shape.front(), *facts.at({v, 0}).reflection, true);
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
  if (n.spec.kind != "numpy.fft.fft" || n.infer.constness == hc::ConstInferenceState::Constant ||
      !facts.at({root, 0}).reflection || !n.spec.settings.value("allow_hermitian", true))
    return {};
  auto &x      = n.infer.input_descs.front();
  auto  length = x.shape.front();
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
    auto passes = node.spec.kind == "numpy.fft.fft2" ? 2 : 1;
    for (int i = 0; i < passes; i++) {
      full.pass(bytes, bytes);
      reduced.pass(half, half);
    }
    for (auto edge : boost::make_iterator_range(out_edges(v, g))) {
      auto        u   = target(edge, g);
      const auto &s   = g[u].spec;
      const auto &out = g[u].infer.output_descs;
      if (g[edge].spec.in_idx == 0 && out.size() == 1 && out.front().shape == x.shape &&
          facts.at({u, 0}).reflection &&
          ((s.kind == "numpy.fft.fft2" && !s.settings.value("prefer_fp16", false)) ||
           s.kind == "numpy.abs" || s.kind == "numpy.square" || s.kind == "numpy.conj" ||
           s.kind == "numpy.multiply")) {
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
  auto             facts = analyze(g, order);
  std::set<Vertex> compact;
  for (auto v : order)
    compact.merge(shared_chain(g, facts, v));

  std::vector<Offer> candidates;
  alternatives(g, registry, order, facts, candidates);
  std::map<Vertex, const Offer *> owner;
  for (auto o : select(g, candidates)) {
    if (std::ranges::any_of(o->nodes, [&](Vertex v) { return compact.contains(v); }))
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
    if (o.replacement.settings.at("host") == "spectral")
      b.spectrum(o, inputs);
    else
      b.product(o, inputs);
  }
  return std::move(b.out);
}
} // namespace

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
std::optional<holoflow::core::GraphSpec> simplify(const holoflow::runtime::GraphPlan &g,
                                                  const holoflow::core::Registry     &registry,
                                                  bool                                cooperative) {
  return opt::planning::lower(g, registry, cooperative);
}
} // namespace numpy
