// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "holoflow/runtime/compiler.hh"
#include "holoflow/runtime/cooperative_fusion.hh"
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
#include "numpy/nodes.hh"
#include "numpy/optimizer.hh"
#include "scipy/nodes.hh"
#include <algorithm>
#include <map>
#include <set>

namespace fusion_study {
namespace core = holoflow::core;
namespace rt   = holoflow::runtime;
using Json     = nlohmann::json;

// Explicit graph boundaries keep resident inputs mutable and outputs observable
// to the production compiler. Neither boundary issues any timed GPU work.
class Boundary : public core::ISyncTask {
public:
  core::OpResult execute(core::SyncCtx &) override { return core::OpResult::Ok; }
};

class BoundaryFactory : public core::ISyncTaskFactory {
public:
  core::InferResult infer(std::span<const core::TDesc> inputs,
                          const Json                  &settings) const override {
    core::InferResult r{};
    r.kind      = core::TaskKind::Sync;
    r.constness = settings.value("constant", false) ? core::ConstInferenceState::Constant
                                                    : core::ConstInferenceState::Mutable;
    r.input_descs.assign(inputs.begin(), inputs.end());
    r.owned_inputs.resize(inputs.size(), false);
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
  std::map<int, std::string>          inputs_;
  int                                 output_tid_ = -1;

public:
  Json evidence;
  CompiledRegion(const std::map<std::string, core::TDesc> &descs, const Json &stages,
                 bool cooperative, const std::set<std::string> &constants) {
    scipy::register_nodes(registry_);
    using FFT2 = holonp::FFT2Factory;
    numpy::register_nodes(registry_, std::make_unique<FFT2>(FFT2::AtomicSum::Automatic),
                          std::make_unique<holonp::SumFactory>(),
                          holonp::fusion::make_matmul_reduction_host());
    registry_.register_sync("FrameBoundary", std::make_unique<BoundaryFactory>());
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
    registry_.register_sync("Divide", std::make_unique<holonp::DivideFactory>());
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
                                    {{"descriptor", desc}, {"constant", constants.contains(name)}}},
                     graph);
    std::string previous = "input";
    for (const auto &stage : stages) {
      auto name = stage.at("name").get<std::string>();
      auto v    = add_vertex(core::NodeSpec{name, stage.at("kind"), stage.at("settings")}, graph);
      auto sources = stage.value("inputs", std::vector<std::string>{previous});
      auto ports   = stage.value("source_ports", std::vector<int>(sources.size(), 0));
      if (ports.size() != sources.size())
        throw std::invalid_argument("Expected one output port per study input");
      for (size_t port = 0; port < sources.size(); ++port)
        add_edge(nodes.at(sources[port]), v, core::EdgeSpec{ports[port], int(port)}, graph);
      if (!nodes.emplace(name, v).second)
        throw std::invalid_argument("Duplicate study graph node: " + name);
      previous = name;
    }
    auto sink = add_vertex(core::NodeSpec{"output", "FrameBoundary", Json::object()}, graph);
    add_edge(nodes.at(previous), sink, core::EdgeSpec{0, 0}, graph);
    rt::Compiler::Config config{};
    config.dump_dot_on_failure = config.verbose_tracing = config.enable_profiling = false;
    config.max_section_cuda_graphs = 0; // The shared benchmark timer captures every candidate.
    unsigned algebraic_calls       = 0;
    if (cooperative)
      config.simplify_tasks = [&](const rt::GraphPlan &g, const core::Registry &registry) {
        ++algebraic_calls;
        return numpy::simplify(g, registry, true);
      };
    unsigned cooperative_calls = 0;
    if (cooperative)
      config.lower_cooperative_tasks = [&](const rt::GraphPlan  &plan,
                                           const core::Registry &registry) {
        ++cooperative_calls;
        return rt::cooperative::lower(plan, registry);
      };
    if (config.lower_tasks || config.lower_matmul_tasks || config.lower_phase_tasks ||
        config.lower_slope_tasks || config.lower_spatial_flatfield_tasks)
      throw std::logic_error("A specialized fusion hook was enabled in the study compiler");
    evidence = {{"enabled_rewrites", config.lower_cooperative_tasks
                                         ? Json::array({"algebraic_simplification", "cooperative"})
                                         : Json::array()},
                {"input_graph", stages},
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
      inputs_.emplace(n.out_tids.at(0), n.spec.name);
    }
    for (auto v : plan_->sections.front().sync_topo) {
      const auto &n = plan_->graph[v];
      if (descs.contains(n.spec.name)) {
        inputs_.emplace(n.out_tids.at(0), n.spec.name);
        continue;
      }
      if (n.spec.name == "output") {
        output_tid_ = n.in_tids.at(0);
        continue;
      }
      Json info = {{"kind", n.spec.kind},
                   {"name", n.spec.name},
                   {"settings", n.spec.settings},
                   {"physical_outputs", n.infer.output_descs}};
      if (auto *path = dynamic_cast<holonp::fusion::ExecutionPath *>(
              plan_->resources.tasks.at(n.spec.name).get()))
        info["backend"] = path->execution_path();
      evidence["stages"].push_back(info);
    }
    if (inputs_.size() != descs.size() || output_tid_ < 0)
      throw std::runtime_error("Missing resident boundary");
    // Views of resident graph inputs must follow ring-slot rebinding as well.
    for (auto v : plan_->sections.front().sync_topo) {
      const auto &n = plan_->graph[v];
      for (const auto &alias : n.infer.in_place) {
        int         src = n.in_tids.at(alias.in_idx), dst = n.out_tids.at(alias.out_idx);
        const auto &sids = plan_->resources.tid_to_sid;
        if (alias.read_only_alias && inputs_.contains(src) && sids.at(src) == sids.at(dst))
          inputs_.emplace(dst, inputs_.at(src));
      }
    }
    evidence["cooperative_region_selected"] =
        std::ranges::any_of(evidence["stages"], [](const Json &stage) {
          return stage.at("kind") == "CooperativeFusion";
        });
  }
  auto take_stream() { return std::move(plan_->resources.streams.at(plan_->sections.front().id)); }
  const auto &output_desc() const { return plan_->resources.tensor_descs.at(output_tid_); }
  void        enqueue(const std::map<std::string, core::TView> &inputs, core::TView output,
                      std::atomic<bool> &cancelled) {
    auto &res   = plan_->resources;
    auto  views = [&](const std::vector<int> &tids) {
      std::vector<core::TView> values;
      for (int tid : tids) {
        auto  sid     = res.tid_to_sid.at(tid);
        auto *storage = inputs_.contains(tid) ? inputs.at(inputs_.at(tid)).storage
                        : tid == output_tid_  ? output.storage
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
