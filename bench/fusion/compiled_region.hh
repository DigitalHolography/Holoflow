// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "holoflow/core/tensor_transport.hh"
#include "holoflow/runtime/compiler.hh"
#include "holoflow/runtime/cooperative_fusion.hh"
#include "holoflow/runtime/latency.hh"
#include "holonp/abs.hh"
#include "holonp/add.hh"
#include "holonp/clip.hh"
#include "holonp/cooperative.hh"
#include "holonp/divide.hh"
#include "holonp/exp.hh"
#include "holonp/fft2.hh"
#include "holonp/indexed_ops.hh"
#include "holonp/irfft2.hh"
#include "holonp/math_unary.hh"
#include "holonp/mean.hh"
#include "holonp/multiply.hh"
#include "holonp/rfft2.hh"
#include "holonp/square.hh"
#include "holonp/subtract.hh"
#include "holotask/syncs/correct_phase.hh"
#include "holotask/syncs/filter2d.hh"
#include "holotask/syncs/flatfield.hh"
#include "holotask/syncs/pca.hh"
#include "numpy/detail/decision.hh"
#include "numpy/nodes.hh"
#include "numpy/optimizer.hh"
#include "scipy/nodes.hh"
#include <algorithm>
#include <map>
#include <optional>
#include <set>

namespace fusion_study {
namespace core = holoflow::core;
namespace rt   = holoflow::runtime;
using Json     = nlohmann::json;
using Exports  = std::vector<std::pair<std::string, int>>;

// Explicit graph boundaries keep resident inputs mutable and outputs observable
// to the production compiler. Neither boundary issues any timed GPU work.
class Boundary : public core::ISyncTask {
public:
  core::OpResult execute(core::SyncCtx &) override { return core::OpResult::Ok; }
};

class BoundaryFactory : public core::ISyncTaskFactory, public core::TensorTransport {
public:
  core::InferResult infer(std::span<const core::TDesc> inputs,
                          const Json                  &settings) const override {
    core::InferResult r{};
    r.kind      = core::TaskKind::Sync;
    r.constness = settings.value("constant", false) ? core::ConstInferenceState::Constant
                                                    : core::ConstInferenceState::Mutable;
    r.input_descs.assign(inputs.begin(), inputs.end());
    // The resident sink supplies a fresh allocation for every compact export.
    // Keep that ownership visible during algebra so an output-producing copy
    // cannot disappear into the source or a second observable result.
    for (const auto &d : inputs)
      r.owned_inputs.push_back(d.offset == 0 &&
                               d.strides == core::TDesc(d.shape, d.dtype, d.mem_loc).strides);
    if (settings.contains("descriptor")) {
      r.output_descs.push_back(settings.at("descriptor").get<core::TDesc>());
      r.owned_outputs.push_back(false);
    }
    return r;
  }
  std::unique_ptr<core::ISyncTask> create(std::span<const core::TDesc>, const Json &,
                                          const core::SyncCreateCtx &) const override {
    return std::make_unique<Boundary>();
  }
};

class CompiledRegion {
  core::Registry                      registry_;
  std::unique_ptr<rt::CompilerOutput> plan_;
  std::map<size_t, std::string>       inputs_;
  std::map<size_t, size_t>            outputs_;
  std::vector<int>                    output_tids_;

  void bind_boundaries(size_t inputs, size_t exports) {
    const auto &res = plan_->resources;
    if (inputs_.size() != inputs || output_tids_.size() != exports)
      throw std::runtime_error("Missing resident boundary");
    for (size_t i = 0; i < exports; ++i) {
      auto        tid  = output_tids_[i];
      auto        sid  = res.tid_to_sid.at(tid);
      const auto &desc = res.tensor_descs.at(tid);
      if (inputs_.contains(sid) || !outputs_.emplace(sid, i).second)
        throw std::invalid_argument("Study exports must have distinct, non-input storage");
      if (desc.mem_loc != core::MemLoc::Device || desc.offset ||
          desc.num_bytes() != desc.logical_bytes() ||
          desc.num_bytes() < res.storages.at(sid)->bytes ||
          (!desc.shape.empty() &&
           desc.strides != core::TDesc(desc.shape, desc.dtype, desc.mem_loc).strides))
        throw std::invalid_argument("Study exports must cover compact device storage. Use numpy.copy");
    }

    // Rebind a producer together with all of its read-only views. A writable
    // alias or a second lifetime on this SID could overwrite a resident slot.
    std::set<size_t> producers;
    for (auto v : boost::make_iterator_range(vertices(plan_->graph))) {
      const auto &n = plan_->graph[v];
      for (size_t i = 0; i < n.out_tids.size(); ++i) {
        auto sid = res.tid_to_sid.at(n.out_tids[i]);
        if (!inputs_.contains(sid) && !outputs_.contains(sid))
          continue;
        const auto &aliases = n.infer.in_place;
        auto alias = std::ranges::find_if(aliases, [i](auto a) { return a.out_idx == int(i); });
        if (alias == aliases.end() ? !producers.insert(sid).second : !alias->read_only_alias)
          throw std::invalid_argument("Writable or reused resident storage on " + n.spec.name);
      }
    }
  }

public:
  Json evidence;
  CompiledRegion(const std::map<std::string, core::TDesc> &descs, const Json &stages,
                 std::optional<Exports> exports, bool algebra, bool cooperative,
                 const std::set<std::string> &constants, bool joint) {
    if (!stages.is_array() || stages.empty())
      throw std::invalid_argument("Expected at least one study operation");
    for (const auto &name : constants)
      if (!descs.contains(name))
        throw std::invalid_argument("Missing study constant: " + name);
    scipy::register_nodes(registry_);
    numpy::register_nodes(registry_, holonp::fusion::make_array_fft2_host(),
                          holonp::fusion::make_array_sum_host(),
                          holonp::fusion::make_matmul_reduction_host());
    registry_.register_sync("FrameBoundary", std::make_unique<BoundaryFactory>());
    registry_.register_sync("LatencyStart", std::make_unique<rt::LatencyMarkerFactory>());
    for (auto [name, op] : {std::pair{"Take", holonp::ArrayOperation::Take},
                            std::pair{"Cast", holonp::ArrayOperation::Cast},
                            std::pair{"SortFlattened", holonp::ArrayOperation::SortFlattened},
                            std::pair{"RoundToU8", holonp::ArrayOperation::RoundToU8}})
      registry_.register_sync(name, std::make_unique<holonp::ArrayOperationFactory>(op));
    registry_.register_sync("Matmul", std::make_unique<holonp::MatmulFactory>());
    registry_.register_sync("Slice", std::make_unique<holonp::SliceFactory>());
    registry_.register_sync("Transpose", std::make_unique<holonp::TransposeFactory>());
    registry_.register_sync("Pad", std::make_unique<holonp::PadFactory>());
    registry_.register_sync("SlidingWindowView",
                            std::make_unique<holonp::SlidingWindowViewFactory>());
    registry_.register_sync("Sum", std::make_unique<holonp::SumFactory>());
    registry_.register_sync("RFFT2", std::make_unique<holonp::RFFT2Factory>());
    registry_.register_sync("IRFFT2", std::make_unique<holonp::IRFFT2Factory>());
    registry_.register_sync("Eigh", numpy::detail::decision_factory<holotask::syncs::EighFactory>());
    registry_.register_sync("FusedMatmul", std::make_unique<holotask::syncs::FusedMatmulFactory>());
    registry_.register_sync("FusedPhaseCorrection",
                            std::make_unique<holotask::syncs::FusedPhaseCorrectionFactory>());
    registry_.register_sync("FusedSpatialFlatfield",
                            std::make_unique<holotask::syncs::FusedSpatialFlatfieldFactory>());
    registry_.register_sync("FusedFilter2D",
                            std::make_unique<holotask::syncs::Filter2DFactory>(true));
    registry_.register_sync("Abs", std::make_unique<holonp::AbsFactory>());
    registry_.register_sync("Mean", std::make_unique<holonp::MeanFactory>());
    registry_.register_sync("Square", std::make_unique<holonp::SquareFactory>());
    registry_.register_sync("Add", std::make_unique<holonp::AddFactory>());
    registry_.register_sync("Subtract", std::make_unique<holonp::SubtractFactory>());
    registry_.register_sync("Divide", numpy::detail::decision_input<holonp::DivideFactory, 1>());
    registry_.register_sync("Sqrt", std::make_unique<holonp::SqrtFactory>());
    registry_.register_sync("Log", std::make_unique<holonp::LogFactory>());
    registry_.register_sync("Clip", std::make_unique<holonp::ClipFactory>());
    registry_.register_sync("Multiply", std::make_unique<holonp::MultiplyFactory>());
    registry_.register_sync("Exp", std::make_unique<holonp::ExpFactory>());
    registry_.register_sync("FFT2", std::make_unique<holonp::FFT2Factory>());
    registry_.register_sync(
        "CooperativeFusion",
        numpy::optimizer(registry_, std::make_unique<holonp::fusion::Factory>(registry_)));
    core::GraphSpec                                           graph;
    std::map<std::string, core::GraphSpec::vertex_descriptor> nodes;
    for (const auto &[name, desc] : descs)
      nodes[name] =
          add_vertex(core::NodeSpec{name,
                                    "FrameBoundary",
                                    {{"descriptor", desc},
                                     {"input_slot", nodes.size()},
                                     {"constant", constants.contains(name)}}},
                     graph);
    std::string previous = "input";
    for (const auto &stage : stages) {
      auto name = stage.at("name").get<std::string>();
      if (stage.at("kind") == "FrameBoundary")
        throw std::invalid_argument("FrameBoundary is reserved for study inputs and exports");
      auto v    = add_vertex(core::NodeSpec{name, stage.at("kind"), stage.at("settings")}, graph);
      auto sources = stage.value("inputs", std::vector<std::string>{previous});
      auto ports   = stage.value("source_ports", std::vector<int>(sources.size(), 0));
      if (ports.size() != sources.size())
        throw std::invalid_argument("Expected one output port per study input");
      for (size_t port = 0; port < sources.size(); ++port) {
        if (ports[port] < 0 || !nodes.contains(sources[port]))
          throw std::invalid_argument("Unknown study input or port on " + name);
        add_edge(nodes.at(sources[port]), v, core::EdgeSpec{ports[port], int(port)}, graph);
      }
      if (!nodes.emplace(name, v).second)
        throw std::invalid_argument("Duplicate study graph node: " + name);
      previous = name;
    }
    if (!exports)
      exports = Exports{{previous, 0}};
    if (exports->empty() || nodes.contains("output"))
      throw std::invalid_argument("Expected study exports and an unused output boundary name");
    auto sink = add_vertex(core::NodeSpec{"output", "FrameBoundary", Json::object()}, graph);
    std::set<Exports::value_type> seen;
    for (size_t i = 0; i < exports->size(); ++i) {
      const auto &[name, port] = exports->at(i);
      if (!nodes.contains(name) || descs.contains(name) || port < 0 ||
          !seen.emplace(name, port).second)
        throw std::invalid_argument("Unknown or duplicate study export: " + name);
      add_edge(nodes.at(name), sink, core::EdgeSpec{port, int(i)}, graph);
    }
    rt::Compiler::Config config{};
    config.dump_dot_on_failure = config.verbose_tracing = config.enable_profiling = false;
    config.max_section_cuda_graphs = 0; // The shared benchmark timer captures every candidate.
    if (joint && (!algebra || !cooperative))
      throw std::invalid_argument("Joint selection needs both algebra and fusion");
    numpy::configure_passes(config, algebra, cooperative, joint);
    unsigned algebraic_calls       = 0;
    Json rewrites = Json::array();
    if (algebra) {
      rewrites.push_back("algebraic_simplification");
      config.simplify_tasks = [&, simplify = std::move(config.simplify_tasks)](
                                  const rt::GraphPlan &g, const core::Registry &registry) {
        ++algebraic_calls;
        auto simplified = simplify(g, registry);
        evidence["algebraic_changed"] = simplified.has_value();
        return simplified;
      };
    }
    unsigned cooperative_calls = 0;
    if (cooperative) {
      rewrites.push_back("cooperative");
      config.lower_cooperative_tasks = [&, fuse = std::move(config.lower_cooperative_tasks)](
                                           const rt::GraphPlan &plan, const core::Registry &registry) {
        ++cooperative_calls;
        return fuse(plan, registry);
      };
    }
    if (config.lower_tasks || config.lower_matmul_tasks || config.lower_phase_tasks ||
        config.lower_slope_tasks || config.lower_spatial_flatfield_tasks)
      throw std::logic_error("A specialized fusion hook was enabled in the study compiler");
    if (joint)
      config.selection.observe = [&](const Json &record) { evidence["joint_selection"] = record; };
    evidence = {{"enabled_rewrites", rewrites},
                {"input_graph", stages},
                {"requested_outputs", *exports},
                {"constant_inputs", constants},
                {"stages", Json::array()}};
    plan_    = rt::Compiler(registry_, config).compile(graph);
    evidence["cooperative_pass_calls"] = cooperative_calls;
    evidence["algebraic_pass_calls"]   = algebraic_calls;
    if (plan_->sections.size() != 1)
      throw std::runtime_error("Expected one resident section");
    for (auto v : plan_->sections.front().const_sync_topo) {
      const auto &n = plan_->graph[v];
      if (n.evaluated && n.spec.kind == "numpy.scalar")
        continue;
      if (!constants.contains(n.spec.name))
        throw std::runtime_error("Unexpected hoisted computation: " + n.spec.name);
      inputs_.emplace(plan_->resources.tid_to_sid.at(n.out_tids.at(0)), n.spec.name);
    }
    for (auto v : plan_->sections.front().sync_topo) {
      const auto &n = plan_->graph[v];
      if (descs.contains(n.spec.name)) {
        inputs_.emplace(plan_->resources.tid_to_sid.at(n.out_tids.at(0)), n.spec.name);
        continue;
      }
      if (n.spec.name == "output") {
        output_tids_ = n.in_tids;
        continue;
      }
      Json info = {{"kind", n.spec.kind},
                   {"name", n.spec.name},
                   {"settings", n.spec.settings},
                   {"physical_outputs", n.infer.output_descs}};
      if (auto *path = dynamic_cast<holonp::fusion::ExecutionPath *>(
              plan_->resources.tasks.at(n.spec.name).get())) {
        auto backend = path->execution_path();
        info["backend"] = backend;
        const auto &s = n.spec.settings;
        if (n.spec.kind == "CooperativeFusion" && s.value("u8_product", false))
          info["algorithm"] = s.at("algorithm");
        if (n.spec.kind == "CooperativeFusion" && s.value("host", "") == "spectral" &&
            (s.at("schedule") == "sensor" || s.at("schedule") == "hermitian"))
          info["callback_status"] = !s.value("callbacks", true)         ? "disabled"
                                    : !s.value("callback_aligned", true) ? "ineligible-layout"
                                    : backend.starts_with("cufft-")       ? "active"
                                                                         : "fallback";
      }
      evidence["stages"].push_back(info);
    }
    bind_boundaries(descs.size(), exports->size());
    evidence["cooperative_region_selected"] =
        std::ranges::any_of(evidence["stages"], [](const Json &stage) {
          return stage.at("kind") == "CooperativeFusion";
        });
  }
  auto take_stream() { return std::move(plan_->resources.streams.at(plan_->sections.front().id)); }
  const auto &outputs() const { return output_tids_; }
  const auto &desc(int tid) const { return plan_->resources.tensor_descs.at(tid); }
  void enqueue(const std::map<std::string, core::TView> &inputs,
               const std::vector<core::TView> &outputs, std::atomic<bool> &cancelled) {
    auto &res   = plan_->resources;
    auto  views = [&](const std::vector<int> &tids) {
      std::vector<core::TView> values;
      for (int tid : tids) {
        auto  sid     = res.tid_to_sid.at(tid);
        auto *storage = inputs_.contains(sid)  ? inputs.at(inputs_.at(sid)).storage
                        : outputs_.contains(sid) ? outputs.at(outputs_.at(sid)).storage
                                              : res.storages.at(sid).get();
        values.push_back({res.tensor_descs.at(tid), storage});
      }
      return values;
    };
    for (auto v : plan_->sections.front().sync_topo) {
      const auto &n = plan_->graph[v];
      if (n.spec.kind == "FrameBoundary")
        continue;
      auto          in = views(n.in_tids), out = views(n.out_tids);
      core::SyncCtx ctx{in, out, &cancelled, nullptr, nullptr};
      auto         &task = dynamic_cast<core::ISyncTask &>(*res.tasks.at(n.spec.name));
      if (task.execute(ctx) != core::OpResult::Ok)
        throw std::runtime_error("Compiled task failed");
    }
  }
};
} // namespace fusion_study
