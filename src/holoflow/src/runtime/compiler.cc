// Copyright 2025 Digital Holography Foundation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "holoflow/runtime/compiler.hh"
#include "../core/parameter.hh"
#include "compatibility_passes.hh"
#include "diagnostics_file_writer.hh"
#include "holoflow/runtime/diagnostics.hh"
#include "holoflow/runtime/tracing.hh"
#include "section_cuda_graph.hh"

#include <algorithm>
#include <atomic>
#include <boost/graph/adjacency_list.hpp>
#include <boost/graph/breadth_first_search.hpp>
#include <boost/graph/topological_sort.hpp>
#include <chrono>
#include <format>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <queue>
#include <ranges>
#include <set>
#include <stack>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>

#include "curaii/cuda.hh"
#include "holoflow/core/graph_spec.hh"
#include "holoflow/core/registry.hh"
#include "holoflow/core/tasks.hh"
#include "holoflow/core/tensor.hh"
#include "holoflow/runtime/graph_display.hh"
#include "holoflow/runtime/graph_exec.hh"
#include "native_logging.hh"
#include "console_sink.hh"
#include "spdlog/sinks/base_sink.h"
#include "spdlog/spdlog.h"

namespace holoflow::runtime {

// -------------------------------------------------------------------------------------------------
// Internal Types & Error Handling
// -------------------------------------------------------------------------------------------------

class CompilerException : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

using tracing::ScopedTrace;

namespace {
// A pass may annotate newly emitted nodes, but an existing factory owns its
// entire input JSON. Even a string called "_value" can be an actual argument.
class SourceSettings {
  std::map<std::string_view, const nlohmann::json *> annotated_;

public:
  explicit SourceSettings(const core::GraphSpec &graph) {
    for (auto v : boost::make_iterator_range(vertices(graph))) {
      const auto &s = graph[v].settings;
      if (s.contains("_display") || s.contains("_value") || s.contains("_origins") ||
          s.contains("_alternative"))
        annotated_.emplace(graph[v].name, &s);
    }
  }
  bool owns(std::string_view name, const char *key) const {
    auto it = annotated_.find(name);
    return it != annotated_.end() && it->second->contains(key);
  }
  static bool origins(const nlohmann::json &value) {
    return value.is_array() &&
           std::all_of(value.begin(), value.end(), [](const auto &v) { return v.is_string(); });
  }
  void strip(std::string_view name, nlohmann::json &s) const {
    if (auto it = s.find("_value"); it != s.end() && it->is_string() && !owns(name, "_value"))
      s.erase(it);
    if (auto it = s.find("_display"); it != s.end() && it->is_object() && !owns(name, "_display"))
      s.erase(it);
    if (auto it = s.find("_origins"); it != s.end() && origins(*it) && !owns(name, "_origins"))
      s.erase(it);
  }
};

// Diagnostic identity only. Walk back from ordered exports, numbering shared
// producers on first use. Internal vertex IDs, generated names and display
// notes are irrelevant. Ports, operand order, settings and layouts are not.
std::string form_id(const GraphPlan &graph, const SourceSettings &source_settings) {
  using Vertex = GraphPlan::vertex_descriptor;
  std::vector<Vertex> order;
  std::vector<size_t> index(num_vertices(graph), num_vertices(graph));
  auto visit = [&](Vertex v) {
    if (index[v] == num_vertices(graph)) {
      index[v] = order.size();
      order.push_back(v);
    }
    return index[v];
  };
  for (auto v : boost::make_iterator_range(vertices(graph)))
    if (!out_degree(v, graph))
      visit(v);
  // FNV-1a is a compact display key. It is never used to prove equivalence
  // or discard a form. CBOR retains exact scalar bits and descriptor types.
  constexpr std::uint64_t basis = 14695981039346656037ull, prime = 1099511628211ull;
  auto hash = basis;
  using Json = nlohmann::json;
  auto strip_recipe = [&](Json &recipe) {
    if (recipe.contains("stages") && recipe.contains("absorbed")) {
      const auto &names = recipe.at("absorbed");
      size_t i = 0;
      for (auto &stage : recipe.at("stages")) {
        if (names.is_array() && i < names.size() && names[i].is_string() &&
            stage.contains("settings"))
          source_settings.strip(names[i].get_ref<const std::string &>(), stage["settings"]);
        ++i;
      }
    }
    for (auto key : {"absorbed", "annotations", "estimated_bytes", "estimated_launches",
                     "original_bytes", "original_launches"})
      recipe.erase(key);
  };
  for (size_t i = 0; i < order.size(); ++i) {
    auto v = order[i];
    const auto &node = graph[v];
    auto params = node.spec.settings;
    if (params.is_object()) {
      source_settings.strip(node.spec.name, params);
      if (node.spec.kind == "CooperativeFusion")
        strip_recipe(params);
      if (params.contains("_alternative") && params["_alternative"].is_object() &&
          !source_settings.owns(node.spec.name, "_alternative")) {
        auto &alt = params["_alternative"];
        alt.erase("members");
        if (alt.contains("recipe") && alt["recipe"].is_object())
          strip_recipe(alt["recipe"]);
      }
    }
    std::vector<std::tuple<int, Vertex, int>> inputs;
    for (auto edge : boost::make_iterator_range(in_edges(v, graph)))
      inputs.emplace_back(graph[edge].spec.in_idx, source(edge, graph), graph[edge].spec.out_idx);
    std::ranges::sort(inputs);
    auto bindings = Json::array();
    for (auto [input, from, output] : inputs)
      bindings.push_back({input, visit(from), output});
    auto row = Json::array({node.spec.kind, params, node.infer.output_descs, bindings});
    for (auto byte : Json::to_cbor(row)) {
      hash ^= byte;
      hash *= prime;
    }
  }
  return std::format("v1-{:016x}", hash);
}

// Compare executable nodes and ordered bindings. DOT labels and value notes
// must never turn two copies of the same form into distinct trials.
bool same_form(const core::GraphSpec &a, const core::GraphSpec &b,
               const SourceSettings &source_settings) {
  if (num_vertices(a) != num_vertices(b) || num_edges(a) != num_edges(b))
    return false;
  auto settings = [&](const core::NodeSpec &node) {
    auto params = node.settings;
    source_settings.strip(node.name, params);
    return params;
  };
  std::map<std::string_view, core::GraphSpec::vertex_descriptor> nodes;
  for (auto v : boost::make_iterator_range(vertices(b)))
    nodes.emplace(b[v].name, v);
  for (auto v : boost::make_iterator_range(vertices(a))) {
    auto entry = nodes.find(a[v].name);
    if (entry == nodes.end())
      return false;
    auto u = entry->second;
    if (a[v].kind != b[u].kind || settings(a[v]) != settings(b[u]) ||
        in_degree(v, a) != in_degree(u, b))
      return false;
    for (auto e : boost::make_iterator_range(in_edges(v, a)))
      if (!std::ranges::any_of(boost::make_iterator_range(in_edges(u, b)), [&](auto f) {
            return a[e].in_idx == b[f].in_idx && a[e].out_idx == b[f].out_idx &&
                   a[source(e, a)].name == b[source(f, b)].name;
          }))
        return false;
  }
  return true;
}

// Packet operations may use prepared values as external operands. Freeze the
// entire preparation ancestry (including constants), declared parameter ports,
// validators and the inferred revision dependencies of queues and histories.
using Preparation = std::map<std::string, nlohmann::json>;
Preparation preparation(const GraphPlan &plan) {
  std::vector<GraphPlan::vertex_descriptor> order;
  boost::topological_sort(plan, std::back_inserter(order));
  std::vector<bool> ancestor(num_vertices(plan));
  Preparation       result;
  for (auto v : order) {
    const auto &node     = plan[v];
    const auto &ports    = node.infer.requires_semi_constant_inputs;
    const bool  prepared = node.on_change || ancestor[v];
    if (!prepared && ports.empty() && node.parameter_keys.empty())
      continue;
    auto &entry = result[node.spec.name];
    entry = {{"kind", node.spec.kind}, {"settings", node.spec.settings},
             {"on_change", node.on_change}, {"keys", node.parameter_keys},
             {"validator", node.validation_key}};
    for (auto edge : boost::make_iterator_range(in_edges(v, plan))) {
      const auto &port = plan[edge].spec;
      if (!prepared && std::ranges::find(ports, port.in_idx) == ports.end())
        continue;
      auto u = source(edge, plan);
      ancestor[u] = true;
      entry["inputs"][std::to_string(port.in_idx)] = {plan[u].spec.name, port.out_idx};
    }
  }
  return result;
}

class CompilerLogBufferSink final : public spdlog::sinks::base_sink<std::mutex> {
public:
  void clear() {
    std::lock_guard lock(mutex_);
    buffer_.clear();
  }
  std::string take() {
    std::lock_guard lock(mutex_);
    return std::exchange(buffer_, {});
  }

private:
  void sink_it_(const spdlog::details::log_msg &message) override {
    spdlog::memory_buf_t text;
    formatter_->format(message, text);
    buffer_.append(text.data(), text.size());
  }
  void        flush_() override {}
  std::string buffer_;
};
} // namespace

// -------------------------------------------------------------------------------------------------
// Storage Adapter for owning tasks
// -------------------------------------------------------------------------------------------------
class TaskStorageAdapter : public core::IOStorageAccess {
public:
  TaskStorageAdapter(std::vector<int> in_tids, std::vector<int> out_tids, ExecResouces &resources);
  [[nodiscard]] core::Storage &owned_input_storage(size_t index) override;
  [[nodiscard]] core::Storage &owned_output_storage(size_t index) override;

private:
  std::vector<int> in_tids_;
  std::vector<int> out_tids_;
  ExecResouces    &res_;
};

TaskStorageAdapter::TaskStorageAdapter(std::vector<int> in_tids, std::vector<int> out_tids,
                                       ExecResouces &resources)
    : in_tids_(std::move(in_tids)), out_tids_(std::move(out_tids)), res_(resources) {}

core::Storage &TaskStorageAdapter::owned_input_storage(size_t index) {
  if (index >= in_tids_.size()) {
    throw std::out_of_range("Input index out of range in TaskStorageAdapter");
  }
  size_t tid = in_tids_[index];
  size_t sid = res_.tid_to_sid.at(tid);
  return *res_.storages.at(sid);
}

core::Storage &TaskStorageAdapter::owned_output_storage(size_t index) {
  if (index >= out_tids_.size()) {
    throw std::out_of_range("Output index out of range in TaskStorageAdapter");
  }
  size_t tid = out_tids_[index];
  size_t sid = res_.tid_to_sid.at(tid);
  return *res_.storages.at(sid);
}

// -------------------------------------------------------------------------------------------------
// Compiler Declaration (PIMPL)
// -------------------------------------------------------------------------------------------------

class Compiler::Impl {
public:
  Impl(core::Registry &registry, Compiler::Config config);
  ~Impl() {
    // Also covers exceptions raised while reporting a compilation failure.
    if (out_)
      out_->resources.section_cuda_graphs.clear();
    prev_.reset(); // Retire old tasks while transferred streams are still owned by out_.
  }

  std::unique_ptr<CompilerOutput> run(const core::GraphSpec          &gspec,
                                      std::unique_ptr<CompilerOutput> prev);

private:
  // --- State ---
  core::Registry                        &registry_;
  Compiler::Config                       config_;
  std::shared_ptr<spdlog::logger>        logger_;
  std::shared_ptr<CompilerLogBufferSink> log_buffer_;
  std::string                            failure_pass_name_;
  std::string                            failure_node_name_;

  const core::GraphSpec          *gspec_ = nullptr;
  std::unique_ptr<CompilerOutput> prev_;
  std::unique_ptr<CompilerOutput> out_;
  // Unused allocations stay alive until their executable dependencies have been retired.
  std::multimap<std::pair<core::MemLoc, size_t>, MemoryBlock> retired_blocks_;
  uint64_t                                                    compilation_generation_ = 1;

  // Auxiliary Map: Node Name -> Section ID
  std::unordered_map<std::string, size_t> node_to_section_map_;

  // --- Helpers ---
  void        setup_logging();
  void        publish_log() noexcept;
  ScopedTrace trace_scope(std::string name, std::string category = "pass");
  void        dump_graphviz(std::string_view filename, std::string_view failure_node = {},
                            std::string_view failure_context = {});
  void        dump_json(const std::string &filename, const core::GraphSpec &gspec);
  template <class TaskInterface, class Factory, class Ctx>
  std::unique_ptr<core::ITask> create_or_update_task(Factory &factory, const NodePlan &np,
                                                     const Ctx &ctx, bool defer_sync = false);

  // --- Pass Declarations ---
  void validate_spec();
  void build_graph_structure();
  void run_type_inference();
  void deduce_const_tasks();
  void localize_parameters();
  void assign_tensor_ids();
  void assign_storage_ids();
  void verify_buffer_consistency();
  void allocate_buffers();
  void create_storage_adapters();
  void partition_sections();
  void assign_streams();
  void evaluate_constants(std::map<int, float> &scalars);
  void instantiate_tasks(const std::map<int, float> &scalars);
  void bind_tasks();
  void invalidate_task_graphs(std::string_view name) noexcept;
  void carry_section_cuda_graphs();

  // Generic Pass Runner
  template <typename Func> void run_pass(const char *name, Func &&fn) {
    failure_pass_name_ = name;
    failure_node_name_.clear();
    auto scope = trace_scope(name, "pass");
    fn();
  }
};

// -------------------------------------------------------------------------------------------------
// Compiler Implementation (PIMPL)
// -------------------------------------------------------------------------------------------------

Compiler::Impl::Impl(core::Registry &registry, Compiler::Config config)
    : registry_(registry), config_(std::move(config)) {
  ScopedTrace initialization("Compiler Initialization");
  ScopedTrace logging("Setup Compiler Logging");
  setup_logging();
}

std::unique_ptr<CompilerOutput> Compiler::Impl::run(const core::GraphSpec          &gspec,
                                                    std::unique_ptr<CompilerOutput> prev) {
  if (log_buffer_)
    log_buffer_->clear();
  // Publish on every exit, including exceptions during failure reporting/cleanup.
  struct LogPublication {
    Impl &compiler;
    ~LogPublication() { compiler.publish_log(); }
  } log_publication{*this};
  tracing::Capture capture(config_.log_dir.empty() ? std::filesystem::path{}
                                                   : config_.log_dir / config_.trace_filename,
                           config_.enable_profiling);
  std::optional<ScopedTrace> total_trace;
  total_trace.emplace("Total Compilation");

  try {
    run_pass("Initialize Compilation", [&] {
      gspec_                  = &gspec;
      prev_                   = std::move(prev);
      out_                    = std::make_unique<CompilerOutput>();
      compilation_generation_ = prev_ ? prev_->resources.compilation_generation + 1 : 1;
    });
    run_pass("Dump Graph Spec", [&] { dump_json("graph_spec.json", gspec); });
    if (prev_) {
      // Stop/wait is the caller's responsibility. Drain before any dependent resources change.
      run_pass("Drain Previous CUDA Streams", [&] {
        for (auto &[id, stream] : prev_->resources.streams) {
          auto scope = trace_scope(std::format("Synchronize Previous Stream {}", id), "detail");
          CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        }
      });
    }
    run_pass("Validate Spec", [&] { validate_spec(); });
    run_pass("Build Graph Plan", [&] { build_graph_structure(); });
    run_pass("Type Inference", [&] { run_type_inference(); });
    run_pass("Const Deduction", [&] { deduce_const_tasks(); });

    // Validate parameter dependencies after every rewrite, before creating tasks.
    const bool live = std::ranges::any_of(boost::make_iterator_range(vertices(out_->graph)),
                                          [&](auto v) { return out_->graph[v].on_change; });
    struct Notes {
      std::map<std::string, std::string>              values;
      std::map<std::string, std::vector<std::string>> origins;
    };
    std::optional<core::GraphSpec> lowered;
    const SourceSettings           source_settings(gspec);
    Notes                          notes;
    const auto &policy = config_.selection;
    const auto compatibility = detail::compatibility_passes(config_);
    const auto prepared = live ? preparation(out_->graph) : Preparation{};
    const bool joint = policy.cost && config_.simplify_tasks &&
                       config_.lower_cooperative_tasks &&
                       std::ranges::none_of(compatibility, [](const auto &pass) {
                         return bool(pass.apply);
                       });
    auto install = [&](core::GraphSpec replacement, bool algebra) {
      lowered = std::move(replacement);
      // Algebraic diagnostics must not affect primitive eligibility or kernel keys.
      if (algebra) {
        for (auto v : boost::make_iterator_range(vertices(*lowered))) {
          auto &node = (*lowered)[v];
          if (auto it = node.settings.find("_value");
              it != node.settings.end() && it->is_string() &&
              !source_settings.owns(node.name, "_value")) {
            notes.values.emplace(node.name, it->get<std::string>());
            node.settings.erase(it);
          }
          if (auto it = node.settings.find("_origins");
              it != node.settings.end() && SourceSettings::origins(*it) &&
              !source_settings.owns(node.name, "_origins")) {
            notes.origins.emplace(node.name, it->get<std::vector<std::string>>());
            node.settings.erase(it);
          }
        }
      }
      gspec_      = &*lowered;
      out_->graph = {};
      validate_spec();
      build_graph_structure();
      run_type_inference();
      deduce_const_tasks();
      if (live && preparation(out_->graph) != prepared)
        throw std::invalid_argument("Rewrite changed parameter preparation or revision dependencies");
    };
    const auto lower = [&](const auto &pass, const char *name, bool algebra = false) {
      if (!pass)
        return;
      run_pass(name, [&] {
        if (auto replacement = pass(out_->graph, registry_)) {
          if (!live || joint) {
            install(std::move(*replacement), algebra);
            return;
          }
          // A single optional pass has no joint candidate to fall back to.
          auto previous = std::move(out_->graph);
          auto previous_notes = notes;
          auto restore  = [&] {
            gspec_      = &gspec;
            out_->graph = std::move(previous);
            notes       = std::move(previous_notes);
          };
          try {
            install(std::move(*replacement), algebra);
          } catch (const std::invalid_argument &) {
            restore();
          } catch (const CompilerException &) {
            restore();
          }
        }
      });
    };
    auto fuse = [&] { lower(config_.lower_cooperative_tasks, "Cooperative Task Fusion"); };
    if (!joint) {
      // Reusing a log directory must supersede a previous joint selection.
      // The writer serializes replacements by path, including pending reports.
      if (!config_.log_dir.empty())
        section_diagnostics_file_writer().submit(
            config_.log_dir / "plan_selection.json",
            {{"status", "not_applicable"}, {"compilation_generation", compilation_generation_},
             {"forms", nlohmann::json::array()}, {"fusion_trials", 0}});
      lower(config_.simplify_tasks, "Algebraic Simplification", true);
      for (const auto &pass : compatibility)
        lower(pass.apply, pass.name);
      fuse();
    } else {
      // All forms go through exactly the same inference and fusion hooks. No
      // allocation, task creation, or kernel compilation occurs until selection.
      using Clock = std::chrono::steady_clock;
      nlohmann::json report;
      const bool record = policy.observe || !config_.log_dir.empty();
      if (record)
        report["forms"] = nlohmann::json::array();
      // Initial validation and type inference have already succeeded. Limit
      // recovery to unsupported optional rewrites. Resource and logic errors
      // must propagate even when another candidate would be available.
      auto attempt = [&](const char *label, auto trial) {
        try {
          trial();
          return true;
        } catch (const std::invalid_argument &error) {
          if (record)
            report["pruned"][label] = error.what();
        } catch (const CompilerException &error) {
          if (record)
            report["pruned"][label] = error.what();
        }
        return false;
      };
      std::optional<core::GraphSpec> heuristic, canonical;
      bool proposed = attempt("heuristic", [&] {
        run_pass("Algebraic Simplification", [&] {
          heuristic = config_.simplify_tasks(out_->graph, registry_);
        });
      });
      const bool changed = heuristic && !same_form(gspec, *heuristic, source_settings);
      if (changed && policy.alternative) {
        attempt("canonical", [&] {
          auto other = policy.alternative(out_->graph, registry_);
          if (other && !same_form(*other, *heuristic, source_settings) &&
              !same_form(*other, gspec, source_settings))
            canonical = std::move(other);
          else if (record)
            report["pruned"]["canonical"] = "unchanged or duplicate";
        });
      } else if (record) {
        report["pruned"]["canonical"] = "not applicable";
      }
      struct Result {
        const char         *label;
        std::uint64_t       score;
        PlanSelection::Cost cost;
        GraphPlan           graph;
        Notes               notes;
      };
      std::optional<Result> best;
      unsigned trials = 0;
      auto evaluate = [&](const char *label) {
        auto id = record ? form_id(out_->graph, source_settings) : std::string{};
        auto start = record ? Clock::now() : Clock::time_point{};
        ++trials;
        fuse();
        auto cost = policy.cost(out_->graph);
        constexpr auto ceiling = std::numeric_limits<std::uint64_t>::max();
        const auto score = policy.launch_bytes &&
                                   cost.second > (ceiling - cost.first) / policy.launch_bytes
                               ? ceiling
                               : cost.first + policy.launch_bytes * cost.second;
        if (record) {
          auto count = std::ranges::count_if(boost::make_iterator_range(vertices(out_->graph)),
                                             [&](auto v) {
            return out_->graph[v].spec.kind == "CooperativeFusion";
          });
          auto elapsed = std::chrono::duration<double, std::micro>(Clock::now() - start);
          report["forms"].push_back({{"label", label}, {"id", id},
                                      {"fused_id", form_id(out_->graph, source_settings)},
                                      {"bytes", cost.first},
                                      {"launches", cost.second}, {"score", score}, {"regions", count},
                                      {"fusion_us", elapsed.count()}});
        }
        // The heuristic is first and stays selected on ties.
        if (!best || std::tie(score, cost) < std::tie(best->score, best->cost))
          best = Result{label, score, cost, std::move(out_->graph), std::move(notes)};
      };
      std::optional<GraphPlan> original;
      if (changed)
        original = std::move(out_->graph);
      if (proposed)
        attempt("heuristic", [&] {
          if (heuristic)
            install(std::move(*heuristic), true);
          evaluate("heuristic");
        });
      if (original || !trials) {
        notes = {};
        if (original)
          out_->graph = std::move(*original);
        else
          install(gspec, false);
        attempt("original", [&] { evaluate("original"); });
      } else if (record) {
        report["pruned"]["original"] = "unchanged";
      }
      if (canonical)
        attempt("canonical", [&] {
          notes = {};
          install(std::move(*canonical), true);
          evaluate("canonical");
        });
      if (best) {
        gspec_      = &gspec;
        out_->graph = std::move(best->graph);
        notes       = std::move(best->notes);
      } else {
        notes = {};
        install(gspec, false);
      }
      if (record) {
        report["status"]        = "completed";
        report["schema"]        = 2;
        report["launch_bytes"]  = policy.launch_bytes;
        report["live"]          = live;
        report["selected"]      = best ? best->label : "unfused";
        report["fusion_trials"] = trials;
        report["compilation_generation"] = compilation_generation_;
        if (policy.observe)
          policy.observe(report);
        if (!config_.log_dir.empty())
          section_diagnostics_file_writer().submit(config_.log_dir / "plan_selection.json",
                                                   std::move(report));
      }
    }

    if (live)
      run_pass("Localize Parameter Inputs", [&] { localize_parameters(); });
    run_pass("Tensor IDs", [&] { assign_tensor_ids(); });
    run_pass("Storage Mapping", [&] { assign_storage_ids(); });
    run_pass("Buffer Consistency", [&] { verify_buffer_consistency(); });
    run_pass("Buffer Allocation", [&] { allocate_buffers(); });

    run_pass("Storage Adapters", [&] { create_storage_adapters(); });

    run_pass("Section Partitioning", [&] { partition_sections(); });
    run_pass("Stream Assignment", [&] { assign_streams(); });
    std::map<int, float> scalars;
    run_pass("Evaluate Constant Scalars", [&] { evaluate_constants(scalars); });
    run_pass("Task Instantiation", [&] { instantiate_tasks(scalars); });
    run_pass("Task Binding", [&] { bind_tasks(); });
    run_pass("Carry Compatible Section CUDA Graphs", [&] { carry_section_cuda_graphs(); });
    run_pass("Inspect Section CUDA Graphs", [&] {
      out_->resources.max_section_cuda_graphs    = config_.max_section_cuda_graphs;
      out_->resources.section_cuda_graph_log_dir = config_.log_dir;
      refresh_section_cuda_graphs(out_->graph, out_->sections, out_->resources, false);
    });

    // Resolve exported ports by their logical producer even when a fusion
    // selected a different stage as the name of the replacement task.
    const auto &value_notes = notes.values;
    if (!value_notes.empty() || !notes.origins.empty()) {
      for (auto v : boost::make_iterator_range(vertices(out_->graph))) {
        auto &node = out_->graph[v].spec;
        auto &s    = node.settings;
        if (node.kind == "CooperativeFusion" && s.contains("absorbed") && s.contains("exports")) {
          auto &names = s.at("absorbed");
          for (size_t i = 0; i < names.size(); ++i) {
            const auto &name = names[i].get_ref<const std::string &>();
            if (auto it = value_notes.find(name); it != value_notes.end())
              s["stages"][i]["value"] = it->second;
            if (auto origin = notes.origins.find(name); origin != notes.origins.end())
              s["annotations"]["origins"][name] = origin->second;
          }
          size_t p = 0;
          for (auto &id : s.at("exports")) {
            auto name = names.at(id.get<size_t>()).get<std::string>();
            if (auto it = value_notes.find(name); it != value_notes.end())
              s["_outputs"][p] = it->second;
            ++p;
          }
        } else if (auto it = value_notes.find(node.name); it != value_notes.end() && s.is_object())
          s["_outputs"][0] = it->second;
      }
    }
    if (config_.dump_dot_on_failure) {
      if (!config_.log_dir.empty())
        out_->resources.compilation_success_dot = config_.log_dir / "compilation_success.dot";
      run_pass("Dump Graphviz", [&] { dump_graphviz("compilation_success.dot"); });
    }
  } catch (const std::exception &e) {
    logger_->error("Compilation Failed: {}", e.what());
    if (!config_.log_dir.empty())
      section_diagnostics_file_writer().submit(
          config_.log_dir / "plan_selection.json",
          {{"status", "failed"}, {"compilation_generation", compilation_generation_},
           {"forms", nlohmann::json::array()}, {"failure_pass", failure_pass_name_}});
    if (config_.dump_dot_on_failure) {
      const auto context = std::format(
          "Compilation failed during {}{}: {}", failure_pass_name_,
          failure_node_name_.empty() ? "" : std::format(" at node '{}'", failure_node_name_),
          e.what());
      auto dump_trace = trace_scope("Dump Graphviz", "pass");
      dump_graphviz("compilation_failure.dot", failure_node_name_, context);
    }

    total_trace->set_outcome(tracing::Outcome::Failure);
    total_trace.reset(); // Close the measured scope before cleanup/export.

    try {
      CUDA_CHECK(cudaDeviceSynchronize());
    } catch (const std::exception &cuda_e) {
      logger_->error("CUDA error during cleanup: {}", cuda_e.what());
    }

    // Clear graphs before releasing tasks or retired buffers, including partially transferred
    // state.
    if (out_)
      out_->resources.section_cuda_graphs.clear();
    prev_.reset();
    retired_blocks_.clear();

    try {
      CUDA_CHECK(cudaGetLastError());
    } catch (const std::exception &cuda_e) {
      logger_->error("CUDA error during cleanup: {}", cuda_e.what());
    }

    logger_->flush();
    throw;
  }

  total_trace->set_outcome(tracing::Outcome::Success);
  total_trace.reset();

  return std::move(out_);
}

void Compiler::Impl::setup_logging() {
  {
    ScopedTrace retirement("Retire Compiler Logger", "detail");
    spdlog::drop("compiler");
  }
  if (!config_.log_dir.empty()) {
    ScopedTrace buffer("Create Compiler Log Buffer", "detail");
    log_buffer_ = std::make_shared<CompilerLogBufferSink>();
    logger_     = std::make_shared<spdlog::logger>("compiler", log_buffer_);
    spdlog::initialize_logger(logger_);
  } else if (logging::file_sink()) {
    logger_ = std::make_shared<spdlog::logger>("compiler");
    spdlog::initialize_logger(logger_);
  } else {
    logger_ = std::make_shared<spdlog::logger>("compiler", logging::console_sink());
    spdlog::initialize_logger(logger_);
  }
  if (auto sink = logging::file_sink())
    logger_->sinks().push_back(std::move(sink));
  ScopedTrace configuration("Configure Compiler Logger", "detail");
  logger_->set_level(config_.verbose_tracing ? spdlog::level::trace : spdlog::level::info);
}

void Compiler::Impl::publish_log() noexcept {
  if (!log_buffer_)
    return;
  try {
    ScopedTrace submission("Submit Compiler Log", "detail");
    section_diagnostics_file_writer().submit_text(
        config_.log_dir / "compiler.log",
        [text = log_buffer_->take()]() mutable { return std::move(text); });
  } catch (...) {
    // Diagnostic failures must not mask a successful compilation or its original exception.
    try {
      logging::sink_diagnostics()->warn("Could not submit compiler log for background writing");
    } catch (...) {
    }
  }
}

ScopedTrace Compiler::Impl::trace_scope(std::string name, std::string category) {
  return ScopedTrace(std::move(name), category);
}

void Compiler::Impl::dump_graphviz(std::string_view filename, std::string_view failure_node,
                                   std::string_view failure_context) {
  if (config_.log_dir.empty()) {
    logger_->warn("Graphviz dump '{}' skipped: no log directory is configured", filename);
    return;
  }

  if (!out_) {
    logger_->warn("Graphviz dump '{}' skipped: compilation output is unavailable", filename);
    return;
  }

  const auto dump_path  = config_.log_dir / std::string{filename};
  const auto graph_name = dump_path.stem().string();
  if (!out_)
    return;

  dump_compiled_graph_async(dump_path, *out_, {}, graph_name, std::string{failure_node},
                            std::string{failure_context}, GraphFailureKind::Compilation);
  if (!failure_node.empty() || !failure_context.empty())
    logger_->info("Compilation failure graph queued for {}", dump_path.string());
}

// -------------------------------------------------------------------------------------------------
// Pass: Validate Spec
// -------------------------------------------------------------------------------------------------
void Compiler::Impl::validate_spec() {
  std::unordered_set<std::string> names;
  std::unordered_set<std::string> edge_dsts;

  auto vertices = boost::make_iterator_range(boost::vertices(*gspec_));
  for (const auto &v : vertices) {
    const auto &ns = (*gspec_)[v];
    if (!names.insert(ns.name).second) {
      throw CompilerException(std::format("Duplicate node name: '{}'", ns.name));
    }
    if (!registry_.is_registered(ns.kind)) {
      throw CompilerException(std::format("Unknown node kind '{}'", ns.kind));
    }
  }

  auto edges = boost::make_iterator_range(boost::edges(*gspec_));
  for (const auto &e : edges) {
    const auto &es    = (*gspec_)[e];
    const auto  dst   = (*gspec_)[boost::target(e, *gspec_)];
    std::string label = std::format("{}:{}", dst.name, es.in_idx);

    if (!edge_dsts.insert(label).second) {
      throw CompilerException(std::format("Multiple edges targeting: {}", label));
    }
  }
}

// -------------------------------------------------------------------------------------------------
// Pass: Build Graph Structure
// -------------------------------------------------------------------------------------------------
void Compiler::Impl::build_graph_structure() {
  using VSpec = core::GraphSpec::vertex_descriptor;
  using VPlan = GraphPlan::vertex_descriptor;
  std::map<VSpec, VPlan> v_map;
  auto                  &g = out_->graph;

  for (auto v : boost::make_iterator_range(boost::vertices(*gspec_))) {
    NodePlan np;
    np.spec  = (*gspec_)[v];
    v_map[v] = boost::add_vertex(np, g);
  }

  for (auto e : boost::make_iterator_range(boost::edges(*gspec_))) {
    const auto &es  = (*gspec_)[e];
    const auto  src = v_map.at(boost::source(e, *gspec_));
    const auto  dst = v_map.at(boost::target(e, *gspec_));
    EdgePlan    ep;
    ep.spec = es;
    boost::add_edge(src, dst, ep, g);
  }
}

// -------------------------------------------------------------------------------------------------
// Pass: Type Inference
// -------------------------------------------------------------------------------------------------
void Compiler::Impl::run_type_inference() {
  auto                                     &g = out_->graph;
  std::vector<GraphPlan::vertex_descriptor> topo_order;

  try {
    boost::topological_sort(g, std::back_inserter(topo_order));
  } catch (const boost::not_a_dag &) {
    throw CompilerException("Graph contains a cycle (loop), which is not allowed.");
  }

  for (auto v : std::views::reverse(topo_order)) {
    auto &node         = g[v];
    failure_node_name_ = node.spec.name;
    auto node_trace    = trace_scope(std::format("Infer: {}", node.spec.name), "detail");

    auto                     in_degree = boost::in_degree(v, g);
    std::vector<core::TDesc> input_descs(in_degree);

    for (auto e : boost::make_iterator_range(boost::in_edges(v, g))) {
      const auto &edge_plan = g[e];
      if (edge_plan.spec.in_idx >= input_descs.size()) {
        throw CompilerException("Input index out of bounds");
      }
      input_descs[edge_plan.spec.in_idx] = edge_plan.desc;
    }

    const auto &factory = registry_.get(node.spec.kind);
    node.infer          = factory.checked_infer(node.spec.kind, input_descs, node.spec.settings);
    if (!node.infer.output_groups.empty()) {
      std::vector<bool> seen(node.infer.output_descs.size());
      for (const auto &group : node.infer.output_groups) {
        if (group.empty())
          throw CompilerException("Empty output group on " + node.spec.name);
        for (const auto port : group) {
          if (port >= seen.size() || seen[port])
            throw CompilerException("Invalid output group port on " + node.spec.name);
          seen[port] = true;
        }
      }
      if (std::ranges::find(seen, false) != seen.end())
        throw CompilerException("Missing output group port on " + node.spec.name);
    }

    for (auto e : boost::make_iterator_range(boost::out_edges(v, g))) {
      auto &edge_plan = g[e];
      if (edge_plan.spec.out_idx >= node.infer.output_descs.size()) {
        throw CompilerException("Output index out of bounds");
      }
      edge_plan.desc = node.infer.output_descs[edge_plan.spec.out_idx];
    }
  }
}

// -------------------------------------------------------------------------------------------------
// Pass: Deduce constant tasks
// -------------------------------------------------------------------------------------------------
void Compiler::Impl::deduce_const_tasks() {
  auto &g = out_->graph;

  std::vector<GraphPlan::vertex_descriptor> topo;
  boost::topological_sort(g, std::back_inserter(topo));

  // Follow unsafe storage back through views before estimating any fusion costs. An input
  // acquired by another task may have no backing memory yet. A writable alias can change
  // the value observed by sibling consumers after the compiler has read it.
  std::set<GraphPlan::vertex_descriptor> blocked;
  auto                                   owned = [](const std::vector<bool> &ports, size_t index) {
    return index < ports.size() && ports[index];
  };
  for (auto v : topo) {
    const auto &infer = g[v].infer;
    for (auto edge : boost::make_iterator_range(boost::in_edges(v, g))) {
      const auto input = g[edge].spec.in_idx;
      if (owned(infer.owned_inputs, input) ||
          std::ranges::any_of(infer.in_place, [&](const auto &alias) {
            return alias.in_idx == input && (!alias.read_only_alias || blocked.contains(v) ||
                                             owned(infer.owned_outputs, alias.out_idx));
          }))
        blocked.insert(boost::source(edge, g));
    }
  }

  const bool finite = std::ranges::any_of(boost::make_iterator_range(vertices(g)),
                                          [&](auto v) { return g[v].infer.finite_source; });
  auto       unsafe = blocked;
  std::vector<std::set<std::string>>            dependencies(num_vertices(g));
  std::map<std::string, const core::NodeSpec *> parameters;
  for (auto v : std::views::reverse(topo)) {
    auto      &node              = g[v];
    const auto in_degree         = boost::in_degree(v, g);
    const auto predecessor_const = [&] {
      return std::ranges::all_of(boost::make_iterator_range(boost::in_edges(v, g)), [&](auto edge) {
        return g[boost::source(edge, g)].infer.constness == core::ConstInferenceState::Constant;
      });
    };

    std::set<std::string> prepared;
    bool                  unsafe_ancestor = false;
    bool                  has_change = false, has_packet = false;
    for (auto e : boost::make_iterator_range(in_edges(v, g))) {
      const auto &source_node = g[source(e, g)];
      const auto &keys        = dependencies[source(e, g)];
      dependencies[v].insert(keys.begin(), keys.end());
      unsafe_ancestor |= unsafe.contains(source(e, g));
      has_change |= source_node.on_change;
      has_packet |= !source_node.on_change &&
                    source_node.infer.constness != core::ConstInferenceState::Constant;
      const auto &required = node.infer.requires_semi_constant_inputs;
      if (std::ranges::find(required, g[e].spec.in_idx) != required.end()) {
        prepared.insert(keys.begin(), keys.end());
        if (node.infer.validate_parameter) {
          if (required.size() != 1 || source_node.spec.kind != "semi_constant" ||
              g[e].desc.dtype != core::DType::F32)
            throw CompilerException("Expected a direct F32 parameter for " + node.spec.name);
          node.validation_key = source_node.spec.settings.at("key").get<std::string>();
          node.infer.validate_parameter(source_node.spec.settings.at("initial").get<float>());
        }
      } else if (source_node.on_change && g[e].desc.mem_loc == core::MemLoc::Host)
        throw CompilerException("Host parameter needs a synchronous reader on " + node.spec.name);
    }
    for (auto port : node.infer.requires_semi_constant_inputs) {
      if (!std::ranges::any_of(boost::make_iterator_range(in_edges(v, g)), [&](auto e) {
            return g[e].spec.in_idx == port && g[source(e, g)].on_change;
          }))
        throw CompilerException("Missing semi-constant input on " + node.spec.name);
    }
    if (!dependencies[v].empty() && node.infer.retains_history &&
        node.infer.requires_semi_constant_inputs.empty())
      throw CompilerException("History needs an explicit reset on parameter changes at " +
                              node.spec.name);
    if (unsafe_ancestor && !has_packet)
      unsafe.insert(v);
    if (node.spec.kind == "semi_constant") {
      const auto &s             = node.spec.settings;
      const auto  key           = s.at("key").get<std::string>();
      const auto [it, inserted] = parameters.try_emplace(key, &node.spec);
      if (!inserted) {
        const auto &first = it->second->settings;
        if (first.value("dtype", core::DType::F32) != s.value("dtype", core::DType::F32) ||
            first.value("units", "") != s.value("units", "") ||
            core::encode_parameter(first, first.at("initial")) !=
                core::encode_parameter(s, s.at("initial")))
          throw CompilerException("Conflicting declarations for parameter " + key);
      }
      dependencies[v].insert(key);
      node.on_change = true;
    } else if (node.infer.kind == core::TaskKind::Sync && has_change && !has_packet &&
               !node.infer.output_descs.empty()) {
      // A packet task with no changing input ends after one execution in a finite graph.
      // Refuse to treat that single output as a reusable parameter for later batches.
      if (finite && !node.infer.supports_on_change && out_degree(v, g))
        throw CompilerException("No on-change evaluation for " + node.spec.name);
      node.on_change = node.infer.supports_on_change;
    }
    // Pure producers and histories depend on every input. Native preparation, such as a
    // lens refresh, only depends on the declared ports, even if packet data has other keys.
    const auto &keys =
        node.on_change || node.infer.retains_history || node.infer.kind == core::TaskKind::Async
            ? dependencies[v]
            : prepared;
    node.parameter_keys.assign(keys.begin(), keys.end());
    if (node.on_change &&
        (unsafe.contains(v) ||
         std::ranges::any_of(node.infer.owned_inputs, [](bool x) { return x; }) ||
         std::ranges::any_of(node.infer.owned_outputs, [](bool x) { return x; }) ||
         std::ranges::any_of(node.infer.in_place, [](auto a) { return !a.read_only_alias; })))
      throw CompilerException("Unsafe semi-constant ownership or alias on " + node.spec.name);

    if (node.infer.kind == core::TaskKind::Async) {
      node.infer.constness = core::ConstInferenceState::Mutable;
      continue;
    }

    // A task with no outputs is a sink/side-effect. Even when its inputs are
    // constant, executing it may still be required on every iteration.
    if (node.infer.output_descs.empty()) {
      node.infer.constness = core::ConstInferenceState::Mutable;
      continue;
    }

    if (node.infer.constness == core::ConstInferenceState::Constant) {
      if (in_degree != 0 && !predecessor_const()) {
        throw CompilerException(std::format(
            "Node '{}' is marked constant but has a non-constant predecessor", node.spec.name));
      }
    } else if (node.infer.constness == core::ConstInferenceState::Undefined) {
      node.infer.constness = (in_degree != 0 && predecessor_const())
                                 ? core::ConstInferenceState::Constant
                                 : core::ConstInferenceState::Mutable;
    }

    // The one-time path cannot safely release or reacquire owned task memory.
    // Keep such tasks in the recurring path; this also makes their descendants
    // mutable as they are visited later in topological order.
    if (node.infer.constness == core::ConstInferenceState::Constant &&
        (std::ranges::any_of(node.infer.owned_inputs, [](bool owned) { return owned; }) ||
         std::ranges::any_of(node.infer.owned_outputs, [](bool owned) { return owned; }))) {
      node.infer.constness = core::ConstInferenceState::Mutable;
    }

    // Scheduler constness alone does not guarantee that an external source has data yet.
    node.can_evaluate =
        node.infer.constness == core::ConstInferenceState::Constant &&
        node.infer.supports_constant_evaluation && !blocked.contains(v) &&
        std::ranges::all_of(boost::make_iterator_range(boost::in_edges(v, g)),
                            [&](auto edge) { return g[boost::source(edge, g)].can_evaluate; });
  }
}

// -------------------------------------------------------------------------------------------------
// Pass: Assign Tensor IDs
// -------------------------------------------------------------------------------------------------
void Compiler::Impl::assign_tensor_ids() {
  auto &g        = out_->graph;
  auto &res      = out_->resources;
  int   next_tid = 0;

  std::vector<GraphPlan::vertex_descriptor> topo;
  boost::topological_sort(g, std::back_inserter(topo));

  for (auto v : std::views::reverse(topo)) {
    auto &node = g[v];

    node.in_tids.resize(node.infer.input_descs.size());
    for (auto e : boost::make_iterator_range(boost::in_edges(v, g))) {
      const auto &ep               = g[e];
      node.in_tids[ep.spec.in_idx] = ep.tid;
      res.tensor_descs[ep.tid]     = ep.desc;
    }

    node.out_tids.resize(node.infer.output_descs.size());
    auto out_edges = boost::out_edges(v, g);

    for (size_t i = 0; i < node.out_tids.size(); ++i) {
      int tid               = next_tid++;
      node.out_tids[i]      = tid;
      res.tensor_descs[tid] = node.infer.output_descs[i];

      for (auto e : boost::make_iterator_range(out_edges)) {
        if (g[e].spec.out_idx == static_cast<int>(i)) {
          g[e].tid = tid;
        }
      }
    }
  }
}

// -------------------------------------------------------------------------------------------------
// Pass: Assign Storage IDs
// -------------------------------------------------------------------------------------------------
void Compiler::Impl::assign_storage_ids() {
  auto &g   = out_->graph;
  auto &res = out_->resources;

  res.tid_to_sid.clear();
  int next_sid = 0;

  std::vector<GraphPlan::vertex_descriptor> topo;
  boost::topological_sort(g, std::back_inserter(topo));

  for (auto v : std::views::reverse(topo)) {
    auto &node = g[v];

    for (size_t out_idx = 0; out_idx < node.out_tids.size(); ++out_idx) {
      int out_tid = node.out_tids[out_idx];
      int sid     = -1;

      for (const auto &ip : node.infer.in_place) {
        if (ip.out_idx == static_cast<int>(out_idx)) {
          int in_tid = node.in_tids[ip.in_idx];

          if (res.tid_to_sid.contains(in_tid)) {
            sid = (int)res.tid_to_sid.at(in_tid);
          } else {
            throw CompilerException(
                std::format("Node '{}': In-place input TID {} has no Storage ID assigned.",
                            node.spec.name, in_tid));
          }
          break;
        }
      }

      if (sid == -1) {
        sid = next_sid++;
      }
      res.tid_to_sid[out_tid] = sid;
    }
  }
}

void Compiler::Impl::verify_buffer_consistency() {
  std::map<size_t, std::vector<std::string>> owners;
  auto                                      &g   = out_->graph;
  auto                                      &res = out_->resources;

  for (auto v : boost::make_iterator_range(boost::vertices(g))) {
    const auto &node = g[v];
    for (size_t i = 0; i < node.infer.owned_inputs.size(); ++i) {
      if (node.infer.owned_inputs[i]) {
        owners[res.tid_to_sid.at(node.in_tids[i])].push_back(node.spec.name + ":in");
      }
    }
    for (size_t i = 0; i < node.infer.owned_outputs.size(); ++i) {
      if (node.infer.owned_outputs[i]) {
        owners[res.tid_to_sid.at(node.out_tids[i])].push_back(node.spec.name + ":out");
      }
    }
  }

  std::set<size_t> read_only;
  for (auto v : boost::make_iterator_range(boost::vertices(g)))
    if (g[v].infer.read_only_outputs)
      for (const auto tid : g[v].out_tids)
        read_only.insert(res.tid_to_sid.at(tid));
  for (auto v : boost::make_iterator_range(boost::vertices(g)))
    for (const auto &alias : g[v].infer.in_place)
      if (!alias.read_only_alias &&
          read_only.contains(res.tid_to_sid.at(g[v].in_tids[alias.in_idx])))
        throw CompilerException("Writable alias of a shared async output on " + g[v].spec.name);

  for (const auto &[sid, nodeList] : owners) {
    if (nodeList.size() > 1) {
      throw CompilerException(std::format("Storage ID {} has multiple owners ({} and {})", sid,
                                          nodeList.front(), nodeList.back()));
    }
  }
}

// void Compiler::Impl::allocate_buffers() {
//   auto &g   = out_->graph;
//   auto &res = out_->resources;

//   res.memory_blocks.clear();
//   res.storages.clear();

//   std::unordered_set<size_t> user_managed_sids;
//   for (auto v : boost::make_iterator_range(boost::vertices(g))) {
//     const auto &node = g[v];
//     for (size_t i = 0; i < node.out_tids.size(); ++i) {
//       if (node.infer.owned_outputs[i]) {
//         int    tid = node.out_tids[i];
//         size_t sid = res.tid_to_sid.at(tid);
//         user_managed_sids.insert(sid);
//       }
//     }
//     for (size_t i = 0; i < node.in_tids.size(); ++i) {
//       if (node.infer.owned_inputs[i]) {
//         int    tid = node.in_tids[i];
//         size_t sid = res.tid_to_sid.at(tid);
//         user_managed_sids.insert(sid);
//       }
//     }
//   }

//   std::map<size_t, size_t> sid_to_rep_tid;
//   for (const auto &[tid, sid] : res.tid_to_sid) {
//     if (!sid_to_rep_tid.count(sid))
//       sid_to_rep_tid[sid] = tid;
//   }

//   for (const auto &[sid, tid] : sid_to_rep_tid) {
//     auto        alloc_scope = trace_scope(std::format("Alloc SID {}", sid), "detail");
//     const auto &desc        = res.tensor_descs.at(tid);

//     auto storage     = std::make_unique<core::Storage>();
//     storage->mem_loc = desc.mem_loc;
//     storage->bytes   = desc.num_bytes();
//     storage->ptr     = nullptr;

//     if (!user_managed_sids.contains(sid)) {
//       MemoryBlock block;
//       block.mem_loc    = desc.mem_loc;
//       block.size_bytes = desc.num_bytes();

//       logger_->info("Allocating {} bytes for SID {} at {:?} memory", block.size_bytes, sid,
//                     to_string(desc.mem_loc));

//       // Use a standard scope block to control the RAII timer
//       {
//         auto sys_scope = trace_scope(
//             desc.mem_loc == core::MemLoc::Host ? "Host Malloc" : "Device Malloc", "syscall");
//         if (desc.mem_loc == core::MemLoc::Host) {
//           block.h_data = curaii::make_unique_host_ptr<std::byte>(block.size_bytes);
//         } else {
//           block.d_data = curaii::make_unique_device_ptr<std::byte>(block.size_bytes);
//         }
//       } // sys_scope naturally destructs here!

//       storage->ptr = static_cast<std::byte *>(block.get());
//       res.memory_blocks.emplace(sid, std::move(block));
//     } else {
//       logger_->info("SID {} is user-managed; skipping allocation.", sid);
//     }

//     res.storages.emplace(sid, std::move(storage));
//   }

//   // Temp test, trigger a 1b cuda memcopy to see how it shows up in the profiler
//   CUDA_CHECK(cudaDeviceSynchronize());
//   if (res.memory_blocks.size() >= 2) {
//     auto &block1 = res.memory_blocks.begin()->second;
//     auto &block2 = std::next(res.memory_blocks.begin())->second;
//     if (block1.mem_loc == core::MemLoc::Device && block2.mem_loc == core::MemLoc::Device) {
//       auto sys_scope = trace_scope("Test Memcpy", "syscall");
//       CUDA_CHECK(cudaMemcpy(block2.get(), block1.get(), 1, cudaMemcpyDeviceToDevice));
//       CUDA_CHECK(cudaDeviceSynchronize());
//     }
//   }
// }

void Compiler::Impl::allocate_buffers() {
  auto &g   = out_->graph;
  auto &res = out_->resources;

  res.memory_blocks.clear();
  res.storages.clear();

  // 1. Map SID to representative TID
  std::map<size_t, size_t> sid_to_rep_tid;
  for (const auto &[tid, sid] : res.tid_to_sid) {
    if (!sid_to_rep_tid.count(sid)) {
      sid_to_rep_tid[sid] = tid;
    }
  }

  // TIDs follow topological order, so the first descriptor owns the storage.
  // A view's first logical element can be near either end of that allocation.
  std::map<size_t, size_t> allocation_bytes;
  for (const auto &[sid, tid] : sid_to_rep_tid) {
    const auto &root      = res.tensor_descs.at(tid);
    allocation_bytes[sid] = std::max(root.num_bytes(), root.storage_end());
  }
  for (const auto &[tid, sid] : res.tid_to_sid)
    if (res.tensor_descs.at(tid).storage_end() > allocation_bytes.at(sid))
      throw CompilerException("Tensor view exceeds its backing allocation");

  // 2. Identify user-managed SIDs
  std::unordered_set<size_t> user_managed_sids;
  for (auto v : boost::make_iterator_range(boost::vertices(g))) {
    const auto &node = g[v];
    for (size_t i = 0; i < node.out_tids.size(); ++i) {
      if (node.infer.owned_outputs[i]) {
        user_managed_sids.insert(res.tid_to_sid.at(node.out_tids[i]));
      }
    }
    for (size_t i = 0; i < node.in_tids.size(); ++i) {
      if (node.infer.owned_inputs[i]) {
        const auto tid = node.in_tids[i];
        const auto sid = res.tid_to_sid.at(tid);
        user_managed_sids.insert(sid);
        // An input owner lends a slot to the upstream producer. A smaller subview
        // cannot safely narrow that write, even if its own strides are contiguous.
        const auto &slot = res.tensor_descs.at(tid);
        const auto &root = res.tensor_descs.at(sid_to_rep_tid.at(sid));
        // The origin is a lower bound only for a forward writer. Input owners
        // supply forward slots, so require a copy for a custom reversed writer.
        if (root.has_negative_strides() || root.offset < slot.offset ||
            root.storage_end() > slot.storage_end())
          throw CompilerException(node.spec.kind +
                                  " input slot does not cover the producer. Use hnp.copy(x) "
                                  "before passing a subview to this operation.");
      }
    }
  }

  // 3. Build a pool of scavengable blocks from prev_
  // Key: {MemLoc, size_in_bytes}
  auto &free_blocks = retired_blocks_;
  free_blocks.clear();
  if (prev_) {
    for (auto &[prev_sid, block] : prev_->resources.memory_blocks) {
      free_blocks.emplace(std::make_pair(block.mem_loc, block.size_bytes), std::move(block));
    }
  }

  // 4. Allocate or Scavenge
  for (const auto &[sid, tid] : sid_to_rep_tid) {
    auto        alloc_scope = trace_scope(std::format("Alloc SID {}", sid), "detail");
    const auto &desc        = res.tensor_descs.at(tid);

    auto storage     = std::make_unique<core::Storage>();
    storage->mem_loc = desc.mem_loc;
    storage->bytes   = allocation_bytes.at(sid);
    storage->ptr     = nullptr;

    if (!user_managed_sids.contains(sid)) {
      MemoryBlock                 block;
      core::ExecutionInvalidation allocation_failure{[this]() noexcept {
        if (prev_)
          prev_->resources.section_cuda_graphs.clear();
      }};
      // A scavenged block may temporarily be local before insertion into the output map.
      core::ExecutionUpdateGuard allocation_guard(&allocation_failure);
      auto                       pool_key = std::make_pair(desc.mem_loc, storage->bytes);
      auto                       it       = free_blocks.find(pool_key);

      if (it != free_blocks.end()) {
        // We found an exact match! Scavenge it.
        logger_->info("Reusing {} bytes for SID {} at {:?} memory", storage->bytes, sid,
                      to_string(desc.mem_loc));
        block = std::move(it->second);
        free_blocks.erase(it);
      } else {
        // No match found, allocate fresh memory.
        block.mem_loc    = desc.mem_loc;
        block.size_bytes = storage->bytes;

        logger_->info("Allocating {} bytes for SID {} at {:?} memory", block.size_bytes, sid,
                      to_string(desc.mem_loc));

        {
          auto sys_scope = trace_scope(
              desc.mem_loc == core::MemLoc::Host ? "Host Malloc" : "Device Malloc", "syscall");
          if (desc.mem_loc == core::MemLoc::Host) {
            block.h_data = curaii::make_unique_host_ptr<std::byte>(block.size_bytes);
          } else {
            block.d_data = curaii::make_unique_device_ptr<std::byte>(block.size_bytes);
          }
        }
      }

      storage->ptr = static_cast<std::byte *>(block.get());
      res.memory_blocks.emplace(sid, std::move(block));
    } else {
      logger_->info("SID {} is user-managed; skipping allocation.", sid);
    }

    res.storages.emplace(sid, std::move(storage));
  }

  // Temp test, trigger a 1b cuda memcopy to see how it shows up in the profiler
  CUDA_CHECK(cudaDeviceSynchronize());
  if (res.memory_blocks.size() >= 2) {
    auto &block1 = res.memory_blocks.begin()->second;
    auto &block2 = std::next(res.memory_blocks.begin())->second;
    if (block1.mem_loc == core::MemLoc::Device && block2.mem_loc == core::MemLoc::Device) {
      auto sys_scope = trace_scope("Test Memcpy", "syscall");
      CUDA_CHECK(cudaMemcpy(block2.get(), block1.get(), 1, cudaMemcpyDeviceToDevice));
      CUDA_CHECK(cudaDeviceSynchronize());
    }
  }

  // Leftovers are retired only after dependent graph caches have been destroyed.
}

// -------------------------------------------------------------------------------------------------
// Pass: Section Partitioning
// -------------------------------------------------------------------------------------------------
namespace {

// Include downstream queues even after the last explicit parameter port. A later
// warm-up gate still needs the revision, and rebatching may mix different values.
void plan_parameter_paths(const GraphPlan &graph, std::vector<Section> &sections,
                          const std::map<GraphPlan::vertex_descriptor, size_t> &producers,
                          const std::vector<std::vector<size_t>>               &successors) {
  std::set<size_t> readers;
  for (const auto &section : sections)
    if (!section.prepare_topo.empty() || std::ranges::any_of(section.async_cons, [&](auto v) {
          return !graph[v].parameter_keys.empty();
        }))
      readers.insert(section.id);
  if (readers.empty())
    return;

  auto                upstream = readers;
  std::vector<size_t> pending(readers.begin(), readers.end());
  while (!pending.empty()) {
    const auto id = pending.back();
    pending.pop_back();
    for (auto v : sections[id].async_cons)
      if (auto it = producers.find(v); it != producers.end() && upstream.insert(it->second).second)
        pending.push_back(it->second);
  }
  auto affected = readers;
  pending.assign(readers.begin(), readers.end());
  while (!pending.empty()) {
    const auto id = pending.back();
    pending.pop_back();
    for (auto next : successors[id])
      if (upstream.contains(next) && affected.insert(next).second)
        pending.push_back(next);
  }

  size_t admissions = 0;
  for (auto id : affected) {
    auto &section = sections[id];
    for (auto v : section.async_cons) {
      auto it = producers.find(v);
      if (it == producers.end() || !affected.contains(it->second))
        continue;
      if (!graph[v].infer.carries_parameter || section.parameter_input)
        throw CompilerException("Unsupported parameter queue or join on " + graph[v].spec.name);
      section.parameter_input = v;
      sections[it->second].parameter_outputs.push_back(v);
    }
    if (!section.parameter_input)
      ++admissions;
  }
  if (admissions != 1)
    throw CompilerException("A live parameter needs one ordered admission point");
  for (auto id : affected) {
    auto current = id;
    for (size_t depth = 0; sections[current].parameter_input; ++depth) {
      if (depth >= affected.size())
        throw CompilerException("Cyclic parameter path. Use separate references across queues");
      current = producers.at(*sections[current].parameter_input);
    }
  }
}

bool is_prepared(const NodePlan &node) {
  return node.on_change || node.infer.constness == core::ConstInferenceState::Constant;
}

size_t consumer_group(const NodePlan &node, size_t port) {
  const auto &groups = node.infer.output_groups;
  for (size_t group = 0; group < groups.size(); ++group)
    if (std::ranges::find(groups[group], port) != groups[group].end())
      return group;
  return 0;
}

// First identify sections from the packet flow alone. After localization, include the
// resulting local producers to assign stream ownership and build the execution order.
std::vector<size_t> section_components(const GraphPlan &g, bool packet_only) {
  for (auto e : boost::make_iterator_range(boost::edges(g))) {
    const auto source = boost::source(e, g);
    const auto target = boost::target(e, g);
    if (g[source].infer.kind == core::TaskKind::Async &&
        g[target].infer.kind == core::TaskKind::Async) {
      throw CompilerException(
          std::format("Consecutive asynchronous nodes '{}' and '{}' are not supported",
                      g[source].spec.name, g[target].spec.name));
    }
  }

  std::vector<size_t> parent(boost::num_vertices(g));
  std::iota(parent.begin(), parent.end(), 0);

  auto find = [&](size_t i) {
    while (i != parent[i]) {
      parent[i] = parent[parent[i]];
      i         = parent[i];
    }
    return i;
  };

  auto unite = [&](size_t i, size_t j) {
    if (packet_only && (is_prepared(g[i]) || is_prepared(g[j])))
      return;
    size_t root_i = find(i);
    size_t root_j = find(j);
    if (root_i != root_j)
      parent[root_i] = root_j;
  };

  for (auto e : boost::make_iterator_range(boost::edges(g))) {
    auto u = boost::source(e, g);
    auto v = boost::target(e, g);
    if (g[u].infer.kind == core::TaskKind::Sync && g[v].infer.kind == core::TaskKind::Sync) {
      unite(u, v);
    }
  }

  for (auto v : boost::make_iterator_range(boost::vertices(g))) {
    if (g[v].infer.kind == core::TaskKind::Async) {
      std::vector<size_t> sync_preds;
      for (auto e : boost::make_iterator_range(boost::in_edges(v, g))) {
        auto p = boost::source(e, g);
        if (g[p].infer.kind == core::TaskKind::Sync)
          sync_preds.push_back(p);
      }
      // The push side of an async node belongs to its producer section.
      for (auto pred : sync_preds)
        unite(pred, v);

      std::map<size_t, std::vector<size_t>> sync_succs;
      for (auto e : boost::make_iterator_range(boost::out_edges(v, g))) {
        auto s = boost::target(e, g);
        if (g[s].infer.kind == core::TaskKind::Sync)
          sync_succs[consumer_group(g[v], g[e].spec.out_idx)].push_back(s);
      }
      if (g[v].infer.output_groups.size() > 1 &&
          sync_succs.size() != g[v].infer.output_groups.size())
        throw CompilerException("Unconnected output group on " + g[v].spec.name);
      for (const auto &[group, successors] : sync_succs)
        for (size_t i = 1; i < successors.size(); ++i)
          unite(successors[0], successors[i]);
    }
  }

  for (size_t i = 0; i < parent.size(); ++i)
    parent[i] = find(i);
  return parent;
}

} // namespace

void Compiler::Impl::localize_parameters() {
  auto &g = out_->graph;
  if (std::ranges::none_of(boost::make_iterator_range(vertices(g)),
                           [&](auto v) { return g[v].infer.kind == core::TaskKind::Async; }))
    return;
  auto component   = section_components(g, true);
  using Vertex     = GraphPlan::vertex_descriptor;
  using Connection = std::pair<Vertex, EdgePlan>;
  std::vector<Vertex> order;
  boost::topological_sort(g, std::back_inserter(order));
  std::set<std::string> names;
  for (auto v : order)
    names.insert(g[v].spec.name);

  // Visit consumers first. Each shared pure expression gets one instance per consuming
  // section, including its inputs. Keep original vertex numbers for exported values.
  std::set<Vertex> required;
  for (auto v : order) {
    if (!g[v].on_change && !required.contains(v))
      continue;
    std::map<size_t, std::vector<Connection>> uses;
    for (auto e : boost::make_iterator_range(out_edges(v, g))) {
      auto dst = target(e, g);
      uses[component.at(dst)].emplace_back(dst, g[e]);
    }
    if (uses.empty())
      continue;
    component[v] = uses.begin()->first;
    std::vector<Connection> inputs;
    for (auto e : boost::make_iterator_range(in_edges(v, g))) {
      auto src = source(e, g);
      required.insert(src);
      inputs.emplace_back(src, g[e]);
    }
    if (uses.size() == 1)
      continue;
    if (!g[v].on_change && !g[v].can_evaluate)
      throw CompilerException("Cannot replicate this constant across sections: " + g[v].spec.name);
    boost::clear_out_edges(v, g);
    for (const auto &[section, consumers] : uses) {
      auto instance = v;
      if (section != component[v]) {
        auto replica = g[v];
        replica.spec.name += std::format("_section_{}", section);
        while (!names.insert(replica.spec.name).second)
          replica.spec.name += "_";
        instance = boost::add_vertex(std::move(replica), g);
        component.push_back(section);
        for (const auto &[src, edge] : inputs)
          boost::add_edge(src, instance, edge, g);
      }
      for (const auto &[dst, edge] : consumers)
        boost::add_edge(instance, dst, edge, g);
    }
  }
}

void Compiler::Impl::partition_sections() {
  auto                    &g          = out_->graph;
  const auto               components = section_components(g, false);
  std::map<size_t, size_t> root_to_section_id;
  out_->sections.clear();
  int next_sec_id = 0;
  node_to_section_map_.clear();

  auto get_section_id = [&](size_t v_idx) {
    size_t root = components[v_idx];
    if (root_to_section_id.find(root) == root_to_section_id.end()) {
      Section s;
      s.id   = next_sec_id;
      s.name = std::format("section-{}", next_sec_id);
      out_->sections.push_back(s);
      root_to_section_id[root] = next_sec_id++;
    }
    return root_to_section_id[root];
  };

  std::vector<GraphPlan::vertex_descriptor> topo;
  boost::topological_sort(g, std::back_inserter(topo));

  for (auto v : std::views::reverse(topo)) {
    auto &np = g[v];
    if (np.infer.kind == core::TaskKind::Sync) {
      size_t sec_id = get_section_id(v);
      if (np.on_change || !np.infer.requires_semi_constant_inputs.empty())
        out_->sections[sec_id].prepare_topo.push_back(v);
      if (np.infer.constness == core::ConstInferenceState::Constant) {
        out_->sections[sec_id].const_sync_topo.push_back(v);
      } else if (!np.on_change) {
        out_->sections[sec_id].sync_topo.push_back(v);
      }
      node_to_section_map_[np.spec.name] = sec_id;
    }
  }

  for (auto v : boost::make_iterator_range(boost::vertices(g))) {
    if (g[v].infer.kind != core::TaskKind::Async)
      continue;

    std::set<std::pair<size_t, size_t>> unique_cons_sections;
    for (auto e : boost::make_iterator_range(boost::out_edges(v, g))) {
      auto s = boost::target(e, g);
      if (g[s].infer.kind == core::TaskKind::Sync) {
        unique_cons_sections.emplace(get_section_id(s), consumer_group(g[v], g[e].spec.out_idx));
      }
    }
    for (auto [sec_id, group] : unique_cons_sections) {
      auto &section = out_->sections[sec_id];
      section.async_cons.push_back(v);
      section.async_cons_groups.push_back(group);
      section.requires_reservations |= g[v].infer.output_groups.size() > 1;
    }

    std::set<size_t> unique_prod_sections;
    for (auto e : boost::make_iterator_range(boost::in_edges(v, g))) {
      auto p = boost::source(e, g);
      if (g[p].infer.kind == core::TaskKind::Sync) {
        unique_prod_sections.insert(get_section_id(p));
      }
    }
    for (size_t sec_id : unique_prod_sections) {
      out_->sections[sec_id].async_prod.push_back(v);
    }
  }

  std::map<GraphPlan::vertex_descriptor, size_t> producer_sections;
  for (const auto &section : out_->sections)
    for (auto v : section.async_prod)
      producer_sections.emplace(v, section.id);
  std::vector<std::vector<size_t>> successors(out_->sections.size());
  for (const auto &section : out_->sections)
    for (auto v : section.async_cons)
      if (auto producer = producer_sections.find(v); producer != producer_sections.end())
        successors[producer->second].push_back(section.id);
  plan_parameter_paths(g, out_->sections, producer_sections, successors);
  for (const auto &section : out_->sections) {
    if (!section.requires_reservations)
      continue;
    std::set<size_t> reachable;
    auto             pending = successors[section.id];
    while (!pending.empty()) {
      const auto next = pending.back();
      pending.pop_back();
      if (next == section.id)
        throw CompilerException("Cyclic section dependency at " + section.name);
      if (reachable.insert(next).second)
        pending.insert(pending.end(), successors[next].begin(), successors[next].end());
    }
  }

  for (auto &section : out_->sections) {
    // A synchronizing producer must run before ordinary producers: its barrier covers all preceding
    // sync-node work before an ordinary queue is allowed to publish its GPU-backed input.
    const auto ordinary_begin =
        std::stable_partition(section.async_prod.begin(), section.async_prod.end(),
                              [&](auto v) { return g[v].infer.synchronizes_producer_stream; });
    section.has_synchronizing_async_producer = ordinary_begin != section.async_prod.begin();
    section.supports_prequeue                = true;
    const auto block_prequeue                = [&](const std::string &reason) {
      section.supports_prequeue = false;
      if (section.prequeue_fallback_reason.empty())
        section.prequeue_fallback_reason = reason;
    };
    for (auto v : section.async_prod)
      if (!g[v].infer.supports_prequeued_push)
        block_prequeue(g[v].spec.name + " does not support prequeued pushes");
    for (auto v : section.async_cons)
      if (!g[v].infer.supports_prequeued_pop)
        block_prequeue(g[v].spec.name + " does not support reserved pops");
    for (auto v : section.sync_topo)
      if (std::ranges::any_of(g[v].infer.owned_inputs, [](bool owned) { return owned; }))
        block_prequeue(g[v].spec.name + " requires synchronous input acquisition");
    if (section.requires_reservations && !section.supports_prequeue)
      throw CompilerException(section.name + " requires rollback-capable boundaries: " +
                              section.prequeue_fallback_reason);

    for (size_t i = 0; i < section.async_cons.size(); ++i) {
      const auto v = section.async_cons[i];
      for (auto edge : boost::make_iterator_range(boost::out_edges(v, g))) {
        const auto port = g[edge].spec.out_idx;
        if (consumer_group(g[v], port) == section.async_cons_groups[i] &&
            !g[v].infer.owned_outputs.at(port))
          block_prequeue(g[v].spec.name + " has a connected non-owned output");
      }
    }
  }
}

// void Compiler::Impl::assign_streams() {
//   out_->resources.streams.clear();
//   for (auto &sec : out_->sections) {
//     curaii::CudaStream stream;
//     sec.stream = stream.get();
//     out_->resources.streams.emplace(sec.id, std::move(stream));
//   }
// }

void Compiler::Impl::assign_streams() {
  out_->resources.streams.clear();

  // 1. Only set up the iterators if prev_ actually exists
  if (prev_) {
    auto prev_it  = prev_->resources.streams.begin();
    auto prev_end = prev_->resources.streams.end();

    for (auto &sec : out_->sections) {
      if (prev_it != prev_end) {
        // Scavenge an existing stream
        auto &old_stream = prev_it->second;
        sec.stream       = old_stream.get();

        out_->resources.streams.emplace(sec.id, std::move(old_stream));
        ++prev_it;
      } else {
        // Fallback: Create a new stream (ran out of old ones)
        curaii::CudaStream stream;
        sec.stream = stream.get();
        out_->resources.streams.emplace(sec.id, std::move(stream));
      }
    }
  } else {
    // 2. No previous graph at all, just create fresh streams for everything
    for (auto &sec : out_->sections) {
      curaii::CudaStream stream;
      sec.stream = stream.get();
      out_->resources.streams.emplace(sec.id, std::move(stream));
    }
  }
}

void Compiler::Impl::create_storage_adapters() {
  auto &g   = out_->graph;
  auto &res = out_->resources;

  res.node_storage_adapters.clear();

  for (auto v : boost::make_iterator_range(boost::vertices(g))) {
    const auto &np      = g[v];
    auto        adapter = std::make_unique<TaskStorageAdapter>(np.in_tids, np.out_tids, res);
    res.node_storage_adapters.emplace(np.spec.name, std::move(adapter));
  }
}

template <class To, class From>
std::unique_ptr<To> dynamic_unique_ptr_cast(std::unique_ptr<From> &&ptr) noexcept {
  if (auto casted = dynamic_cast<To *>(ptr.get())) {
    ptr.release();
    return std::unique_ptr<To>(casted);
  }
  return nullptr;
}

template <class TaskInterface, class Factory, class Ctx>
std::unique_ptr<core::ITask>
Compiler::Impl::create_or_update_task(Factory &factory, const NodePlan &np, const Ctx &ctx,
                                      bool defer_sync) {
  // Construct the callback before moving any captured task out of the previous resource map.
  core::ExecutionInvalidation invalidation{
      [this, &np]() noexcept { invalidate_task_graphs(np.spec.name); }};

  // 1. Helper to synchronize the correct streams based on Ctx type
  auto sync_streams = [&]() {
    if (defer_sync)
      return;
    if constexpr (std::is_same_v<Ctx, core::SyncCreateCtx>) {
      if (ctx.stream) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
      } else {
        logger_->warn("SyncCreateCtx has null stream; skipping synchronization.");
      }
    } else if constexpr (std::is_same_v<Ctx, core::AsyncCreateCtx>) {
      if (ctx.producer_stream) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.producer_stream));
      } else {
        logger_->warn("AsyncCreateCtx has null producer_stream; skipping synchronization.");
      }
      for (const auto stream : ctx.consumer_streams)
        if (stream)
          CUDA_CHECK(cudaStreamSynchronize(stream));
    }
  };

  // 2. Helper to accurately profile Task Creation
  auto do_create = [&]() {
    auto scope = trace_scope(std::format("Create Task: {}", np.spec.name), "detail");
    auto task  = factory.create(np.infer.input_descs, np.spec.settings, ctx);
    sync_streams();
    return task;
  }; // scope naturally destructs here, capturing the fully synced time

  // 3. Helper to accurately profile Task Updating
  auto do_update = [&](std::unique_ptr<TaskInterface> prev_task) {
    core::ExecutionUpdateGuard ownership_guard(&invalidation);
    auto scope      = trace_scope(std::format("Update Task: {}", np.spec.name), "detail");
    auto update_ctx = ctx;
    update_ctx.execution_invalidation = &invalidation;
    if (factory.execution_update_policy() == core::ExecutionUpdatePolicy::AlwaysInvalidate)
      invalidation.invalidate();
    auto task =
        factory.update(std::move(prev_task), np.infer.input_descs, np.spec.settings, update_ctx);
    // A post-update synchronization error must invalidate before the returned task is unwound.
    core::ExecutionUpdateGuard update_guard(&invalidation);
    sync_streams();
    return task;
  };

  // --- Main Logic ---

  std::unique_ptr<core::ITask> *prev_ptr_ref = nullptr;
  if (prev_ && !prev_->resources.tasks.empty()) {
    auto &prev_tasks = prev_->resources.tasks;
    if (auto it = prev_tasks.find(np.spec.name); it != prev_tasks.end()) {
      prev_ptr_ref = &it->second;
    }
  }

  if (!prev_ptr_ref) {
    return do_create();
  }

  bool kind_mismatch       = false;
  bool found_in_prev_graph = false;

  auto [vi, vi_end] = boost::vertices(prev_->graph);
  for (; vi != vi_end; ++vi) {
    const NodePlan &prev_node = prev_->graph[*vi];
    if (prev_node.spec.name == np.spec.name) {
      found_in_prev_graph = true;
      if (prev_node.spec.kind != np.spec.kind) {
        kind_mismatch = true;
      }
      break;
    }
  }

  if (!found_in_prev_graph || kind_mismatch) {
    invalidate_task_graphs(np.spec.name);
    return do_create();
  }

  if (!dynamic_cast<TaskInterface *>(prev_ptr_ref->get()))
    invalidate_task_graphs(np.spec.name);
  auto prev_task_typed = dynamic_unique_ptr_cast<TaskInterface>(std::move(*prev_ptr_ref));

  if (!prev_task_typed) {
    return do_create();
  }

  return do_update(std::move(prev_task_typed));
}

// -------------------------------------------------------------------------------------------------
// Execution cache compatibility
// -------------------------------------------------------------------------------------------------

void Compiler::Impl::invalidate_task_graphs(std::string_view name) noexcept {
  if (!prev_)
    return;
  for (const auto &section : prev_->sections) {
    auto it = prev_->resources.section_cuda_graphs.find(section.id);
    if (it == prev_->resources.section_cuda_graphs.end())
      continue;
    auto &graphs  = *it->second;
    bool  depends = false;
    for (auto v : section.sync_topo)
      depends |= prev_->graph[v].spec.name == name;
    for (auto v : boost::make_iterator_range(boost::vertices(prev_->graph))) {
      const auto &node = prev_->graph[v];
      if (node.spec.name != name)
        continue;
      auto owns_domain = [&](const auto &tids, const auto &owned) {
        for (size_t port = 0; port < tids.size(); ++port) {
          if (!owned[port])
            continue;
          auto sid = prev_->resources.tid_to_sid.at(tids[port]);
          if (std::ranges::find(graphs.storage_ids, sid) != graphs.storage_ids.end())
            return true;
        }
        return false;
      };
      depends |= owns_domain(node.in_tids, node.infer.owned_inputs) ||
                 owns_domain(node.out_tids, node.infer.owned_outputs);
    }
    if (!depends)
      continue;
    graphs.clear();
    try {
      graphs.compilation_invalidation_reason = "task_update: " + std::string(name);
      logger_->info("[CUDA graphs] Invalidated section {} before updating {}", section.name, name);
    } catch (...) {
      // Invalidation also runs during exception unwinding; reporting must never block cleanup.
    }
  }
}

namespace {

// This describes the current unfused recording plan, independently of factory configuration.
// Future lowering/fusion must include generated-kernel identity and specialization constants here.
nlohmann::json section_structure(const CompilerOutput &output, const Section &section) {
  auto                  result = nlohmann::json::array();
  std::set<std::string> names;
  for (const auto *vertices : {&section.sync_topo, &section.async_cons, &section.async_prod}) {
    auto tasks = nlohmann::json::array();
    for (auto v : *vertices) {
      const auto &node = output.graph[v];
      tasks.push_back({node.spec.name, node.spec.kind});
      names.insert(node.spec.name);
    }
    result.push_back(std::move(tasks));
  }
  result.push_back(section.async_cons_groups);
  std::set<std::tuple<std::string, int, std::string, int>> wiring;
  for (auto edge : boost::make_iterator_range(boost::edges(output.graph))) {
    const auto &source = output.graph[boost::source(edge, output.graph)].spec.name;
    const auto &target = output.graph[boost::target(edge, output.graph)].spec.name;
    if (names.contains(source) || names.contains(target)) {
      const auto &ports = output.graph[edge].spec;
      wiring.emplace(source, ports.out_idx, target, ports.in_idx);
    }
  }
  result.push_back(wiring);
  return result;
}

nlohmann::json section_bindings(const CompilerOutput &output, const Section &section) {
  auto result = nlohmann::json::array();
  for (auto v : section.sync_topo) {
    const auto &node     = output.graph[v];
    auto        bindings = nlohmann::json::array();
    for (const auto *tids : {&node.in_tids, &node.out_tids}) {
      auto ports = nlohmann::json::array();
      for (int tid : *tids) {
        const auto &desc = output.resources.tensor_descs.at(tid);
        // The public TDesc serializer intentionally excludes offsets; captures cannot exclude them.
        ports.push_back({output.resources.tid_to_sid.at(tid), desc, desc.offset});
      }
      bindings.push_back(std::move(ports));
    }
    bindings.push_back(node.infer.owned_inputs);
    bindings.push_back(node.infer.owned_outputs);
    result.push_back(std::move(bindings));
  }
  return result;
}

} // namespace

void Compiler::Impl::carry_section_cuda_graphs() {
  out_->resources.compilation_generation = compilation_generation_;
  // Destroy executables referencing allocations that will not survive compilation, before free.
  if (prev_) {
    for (auto &[id, graphs] : prev_->resources.section_cuda_graphs) {
      bool retires_resource = false;
      for (auto &[key, block] : retired_blocks_)
        for (const auto &domain : graphs->pointers)
          retires_resource |=
              std::ranges::find(domain, static_cast<std::byte *>(block.get())) != domain.end();
      if (retires_resource) {
        graphs->clear();
        graphs->compilation_invalidation_reason = "resource_retirement";
      }
    }
  }
  for (const auto &section : out_->sections) {
    auto        graphs = std::make_unique<SectionCudaGraphs>();
    std::string reason = prev_ ? "section_structure" : "initial_compilation";
    if (prev_) {
      for (const auto &old_section : prev_->sections) {
        if (section_structure(*prev_, old_section) != section_structure(*out_, section))
          continue;
        auto it = prev_->resources.section_cuda_graphs.find(old_section.id);
        if (it == prev_->resources.section_cuda_graphs.end())
          continue;
        if (old_section.stream != section.stream)
          reason = "stream_change";
        else if (section_bindings(*prev_, old_section) != section_bindings(*out_, section))
          reason = "descriptor_or_binding_change";
        else if (it->second->executables.empty())
          reason = it->second->compilation_invalidation_reason.empty()
                       ? "no_cached_executables"
                       : it->second->compilation_invalidation_reason;
        else {
          graphs = std::move(it->second);
          prev_->resources.section_cuda_graphs.erase(it);
          graphs->carried_from_previous_compilation = true;
          reason.clear();
        }
        break;
      }
    }
    graphs->compilation_generation          = compilation_generation_;
    graphs->compilation_invalidation_reason = std::move(reason);
    graphs->launches.store(0);
    for (auto &count : graphs->mode_launches)
      count.store(0);
    graphs->ordinary_iterations.store(0);
    graphs->pointer_misses.store(0);
    graphs->tuple_misses.store(0);
    graphs->prequeue_depth.store(1);
    graphs->prequeue_peak.store(0);
    graphs->prequeue_submissions.store(0);
    graphs->prequeue_retirements.store(0);
    graphs->refresh_count = 0;
    logger_->info("[CUDA graphs] {} compilation {}: carried {}, reason {}", section.name,
                  compilation_generation_, graphs->carried_from_previous_compilation,
                  graphs->compilation_invalidation_reason);
    out_->resources.section_cuda_graphs.emplace(section.id, std::move(graphs));
  }
  // Removed tasks may still synchronize a stream that was transferred to the new output.
  // Retire them before returning that output to the caller.
  prev_.reset();
  retired_blocks_.clear();
}

// -------------------------------------------------------------------------------------------------
// Evaluate constant scalar inputs
// -------------------------------------------------------------------------------------------------
void Compiler::Impl::evaluate_constants(std::map<int, float> &scalars) {
  auto &g    = out_->graph;
  auto &res  = out_->resources;
  auto  view = [&](int tid) {
    return core::TView{res.tensor_descs.at(tid), res.storages.at(res.tid_to_sid.at(tid)).get()};
  };
  auto views = [&](const std::vector<int> &tids) {
    std::vector<core::TView> result;
    for (int tid : tids)
      result.push_back(view(tid));
    return result;
  };
  for (const auto &section : out_->sections) {
    // A view can share storage owned by another task. Never evaluate such a chain early.
    for (auto v : section.const_sync_topo) {
      auto &np = g[v];
      np.can_evaluate =
          np.can_evaluate &&
          std::ranges::all_of(
              np.out_tids,
              [&](int tid) { return res.memory_blocks.contains(res.tid_to_sid.at(tid)); }) &&
          std::ranges::all_of(boost::make_iterator_range(in_edges(v, g)),
                              [&](auto e) { return g[source(e, g)].can_evaluate; });
    }

    std::set<int>                          requested;
    std::set<GraphPlan::vertex_descriptor> required;
    for (auto v : section.sync_topo) {
      if (!g[v].infer.specialize_scalar_inputs)
        continue;
      for (auto e : boost::make_iterator_range(in_edges(v, g))) {
        auto u = source(e, g);
        if (g[u].constant_scalar(g[e].spec.out_idx)) {
          required.insert(u);
          requested.insert(g[e].tid);
        }
      }
    }
    if (requested.empty())
      continue;

    // Synchronous edges stay in one section. Walk its existing topological order twice to
    // collect and then execute the union of the requested dependencies, including shared ones.
    for (auto v : std::views::reverse(section.const_sync_topo))
      if (required.contains(v))
        for (auto e : boost::make_iterator_range(in_edges(v, g)))
          required.insert(source(e, g));

    auto              host = curaii::make_unique_host_ptr<float>(requested.size());
    std::atomic<bool> cancelled{false};
    for (auto v : section.const_sync_topo) {
      if (!required.contains(v))
        continue;
      auto &np                    = g[v];
      failure_node_name_          = np.spec.name;
      auto               &factory = registry_.get_sync(np.spec.kind);
      core::SyncCreateCtx ctx{.stream = section.stream};
      auto               &task = res.tasks[np.spec.name];
      task                     = create_or_update_task<core::ISyncTask>(factory, np, ctx, true);
      auto          inputs = views(np.in_tids), outputs = views(np.out_tids);
      core::SyncCtx execution{inputs, outputs, &cancelled, nullptr, nullptr};
      if (static_cast<core::ISyncTask &>(*task).execute(execution) != core::OpResult::Ok)
        throw CompilerException("Constant evaluation failed on " + np.spec.name);
      np.evaluated = true;
    }

    // Keep the staging buffer alive even when enqueueing a later copy fails.
    size_t i = 0;
    try {
      for (int tid : requested)
        CUDA_CHECK(cudaMemcpyAsync(host.get() + i++, view(tid).data(), sizeof(float),
                                   cudaMemcpyDeviceToHost, section.stream));
    } catch (...) {
      (void)cudaStreamSynchronize(section.stream);
      throw;
    }
    CUDA_CHECK(cudaStreamSynchronize(section.stream));
    i = 0;
    for (int tid : requested)
      scalars.emplace(tid, host.get()[i++]);
  }
}

void Compiler::Impl::instantiate_tasks(const std::map<int, float> &scalars) {
  auto &g     = out_->graph;
  auto &tasks = out_->resources.tasks;

  for (auto v : boost::make_iterator_range(boost::vertices(g))) {
    const auto &np = g[v];
    if (np.evaluated)
      continue;

    if (np.infer.kind == core::TaskKind::Sync) {
      size_t sid    = node_to_section_map_.at(np.spec.name);
      auto   stream = out_->resources.streams.at(sid).get();

      std::vector<std::optional<float>> values;
      if (np.infer.specialize_scalar_inputs && !scalars.empty()) {
        values.resize(np.in_tids.size());
        for (size_t i = 0; i < np.in_tids.size(); ++i)
          if (auto it = scalars.find(np.in_tids[i]); it != scalars.end())
            values[i] = it->second;
      }
      core::SyncCreateCtx ctx{.stream = stream, .constant_scalars = values};
      auto               &factory = registry_.get_sync(np.spec.kind);

      auto task = create_or_update_task<core::ISyncTask>(factory, np, ctx);
      tasks.emplace(np.spec.name, std::move(task));

    } else if (np.infer.kind == core::TaskKind::Async) {
      void *prod_stream = nullptr;
      for (auto e : boost::make_iterator_range(boost::in_edges(v, g))) {
        auto p = boost::source(e, g);
        if (g[p].infer.kind == core::TaskKind::Sync) {
          size_t sid  = node_to_section_map_.at(g[p].spec.name);
          prod_stream = out_->resources.streams.at(sid).get();
          break;
        }
      }

      std::vector<cudaStream_t> consumer_streams(
          (std::max)(size_t{1}, np.infer.output_groups.size()), nullptr);
      for (const auto &section : out_->sections)
        for (size_t i = 0; i < section.async_cons.size(); ++i)
          if (section.async_cons[i] == v)
            consumer_streams[section.async_cons_groups[i]] = section.stream;
      core::AsyncCreateCtx ctx{.producer_stream  = static_cast<cudaStream_t>(prod_stream),
                               .consumer_stream  = consumer_streams[0],
                               .consumer_streams = consumer_streams};

      auto &factory = registry_.get_async(np.spec.kind);

      auto task = create_or_update_task<core::IAsyncTask>(factory, np, ctx);
      tasks.emplace(np.spec.name, std::move(task));
    }
  }
}

std::shared_ptr<spdlog::logger> create_task_logger(const std::string &node_name,
                                                   const std::string &node_kind) {
  auto sink        = logging::native_sink();
  auto logger_name = fmt::format("TaskLogger-{}-{}", node_kind, node_name);
  auto logger      = std::make_shared<spdlog::logger>(logger_name, sink);
  logger->set_level(spdlog::default_logger()->level());
  return logger;
}

void Compiler::Impl::bind_tasks() {
  auto &g   = out_->graph;
  auto &res = out_->resources;

  for (auto v : boost::make_iterator_range(boost::vertices(g))) {
    const auto &np = g[v];

    auto it_task = res.tasks.find(np.spec.name);
    if (it_task == res.tasks.end())
      continue;
    core::ITask *task = it_task->second.get();

    if (auto it_adapter = res.node_storage_adapters.find(np.spec.name);
        it_adapter != res.node_storage_adapters.end()) {
      task->bind_storage_access(it_adapter->second.get());
    }

    auto logger = create_task_logger(np.spec.name, np.spec.kind);
    task->bind_logger(std::move(logger));
  }
}

// -------------------------------------------------------------------------------------------------
void Compiler::Impl::dump_json(const std::string &filename, const core::GraphSpec &gspec) {
  if (!config_.log_dir.empty())
    dump_graph_spec_async(config_.log_dir / filename, gspec);
}

// -------------------------------------------------------------------------------------------------
// Public API PIMPL forwarding
// -------------------------------------------------------------------------------------------------

Compiler::Compiler(core::Registry &registry, Config config)
    : impl_(std::make_unique<Impl>(registry, std::move(config))) {}

Compiler::~Compiler() = default;

std::unique_ptr<CompilerOutput> Compiler::compile(const core::GraphSpec          &gspec,
                                                  std::unique_ptr<CompilerOutput> prev) {
  return impl_->run(gspec, std::move(prev));
}

} // namespace holoflow::runtime
