// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0

#include "holoflow/runtime/diagnostics.hh"
#include "../logger.hh"
#include "diagnostics_file_writer.hh"
#include "holoflow/core/cooperative_fusion.hh"
#include "holoflow/runtime/compiler.hh"
#include "holoflow/runtime/tracing.hh"
#include <memory>

namespace holoflow::runtime {

void flush_diagnostics() { section_diagnostics_file_writer().flush(); }

void detail::precompile_failure(const std::filesystem::path &log_dir, bool source_available) noexcept {
  if (log_dir.empty())
    return;
  try {
    auto phase = source_available ? "Compiler configuration" : "Graph construction";
    section_diagnostics_file_writer().submit(
        log_dir / "plan_selection.json", {{"status", "failed"}, {"failure_pass", phase},
                                          {"forms", nlohmann::json::array()}, {"fusion_trials", 0}});
    if (!source_available)
      section_diagnostics_file_writer().submit_text(log_dir / "stages.dot", [] {
        return "digraph holoflow_graph { label=\"Graph construction failed\"; }\n";
      });
  } catch (...) {
    // Keep the original application error.
  }
}

detail::StageRegions detail::stage_regions(const GraphPlan &graph) {
  StageRegions regions;
  for (auto v : boost::make_iterator_range(vertices(graph))) {
    const auto &node = graph[v].spec;
    if (node.kind != "CooperativeFusion")
      continue;
    auto &sources = regions[node.name];
    auto  notes = node.settings.find("annotations");
    for (const auto &entry : node.settings.at("absorbed")) {
      const auto &member = entry.get_ref<const std::string &>();
      if (notes != node.settings.end() && notes->contains("origins") &&
          notes->at("origins").contains(member)) {
        for (const auto &source : notes->at("origins").at(member))
          sources.push_back(source.get<std::string>());
      } else {
        sources.push_back(member);
      }
    }
  }
  return regions;
}

void detail::dump_stages_async(const std::filesystem::path &log_dir, const core::GraphSpec &source,
                               const StageLabels &labels,
                               const core::GraphSpecDumpPreferences &preferences,
                               const CompilerOutput *compiled) {
  if (log_dir.empty())
    return;
  // The writer only needs source names and edges. Omit settings, which can
  // contain entire constant arrays, and never capture live tasks.
  auto graph = std::make_shared<core::GraphSpec>();
  for (auto v : boost::make_iterator_range(vertices(source)))
    add_vertex(core::NodeSpec{source[v].name, source[v].kind, {}}, *graph);
  for (auto edge : boost::make_iterator_range(edges(source)))
    add_edge(boost::source(edge, source), target(edge, source), source[edge], *graph);
  StageRegions regions;
  StagePaths paths;
  if (compiled) {
    regions = stage_regions(compiled->graph);
    for (auto v : boost::make_iterator_range(vertices(compiled->graph))) {
      const auto &node = compiled->graph[v].spec;
      if (node.kind != "CooperativeFusion")
        continue;
      auto task = compiled->resources.tasks.find(node.name);
      if (task != compiled->resources.tasks.end())
        if (auto *path = dynamic_cast<const core::fusion::ExecutionPath *>(task->second.get()))
          paths.emplace(node.name, path->execution_path());
    }
  }
  section_diagnostics_file_writer().submit_text(
      log_dir / "stages.dot", [graph, labels, preferences, regions = std::move(regions),
                                paths = std::move(paths)] {
        return stages_dot(*graph, labels, regions, paths, preferences);
      });
}

namespace {
void submit_json(const std::filesystem::path           &path,
                 std::shared_ptr<const core::GraphSpec> snapshot) {
  section_diagnostics_file_writer().submit_text(path, [snapshot = std::move(snapshot)] {
    tracing::ScopedTrace format("Format Graph Spec JSON", "detail");
    return core::to_json(*snapshot).dump(2);
  });
}
} // namespace

void dump_graph_spec_async(const std::filesystem::path &json_path, const core::GraphSpec &graph) {
  tracing::ScopedTrace snapshot_trace("Copy Graph Spec Snapshot", "detail");
  submit_json(json_path, std::make_shared<const core::GraphSpec>(graph));
}

void dump_pipeline_graph_async(const std::filesystem::path &log_dir, const core::GraphSpec &graph,
                               const core::GraphSpecDumpPreferences &preferences) {
  tracing::ScopedTrace snapshot_trace("Copy Pipeline Graph Snapshot", "detail");
  auto                 snapshot = std::make_shared<const core::GraphSpec>(graph);
  submit_json(log_dir / "pipeline.json", snapshot);
  section_diagnostics_file_writer().submit_text(log_dir / "pipeline.dot", [snapshot, preferences] {
    tracing::ScopedTrace format("Format Pipeline Graph DOT", "detail");
    return core::to_dot(*snapshot, preferences);
  });
}

void dump_compiled_graph_async(const std::filesystem::path &dot_path, const CompilerOutput &output,
                               const GraphCompiledDumpPreferences &preferences,
                               std::string                         graph_name) noexcept {
  dump_compiled_graph_async(dot_path, output, preferences, std::move(graph_name), {}, {},
                            GraphFailureKind::Runtime);
}

namespace {
void submit_compiled_dump(const std::filesystem::path &dot_path, auto capture_snapshot,
                          const GraphCompiledDumpPreferences &preferences, std::string graph_name,
                          std::string failure_node, std::string failure_context,
                          GraphFailureKind failure_kind) noexcept {
  try {
    std::shared_ptr<const GraphCompiledDumpSnapshot> snapshot;
    {
      tracing::ScopedTrace copy("Copy Compiled Graph Snapshot", "detail");
      snapshot = capture_snapshot();
    }
    tracing::ScopedTrace submit("Submit Compiled Graph Dump", "detail");
    section_diagnostics_file_writer().submit_text(
        dot_path, [snapshot = std::move(snapshot), preferences, graph_name = std::move(graph_name),
                   failure_node    = std::move(failure_node),
                   failure_context = std::move(failure_context), failure_kind] {
          tracing::ScopedTrace format("Format Compiled Graph DOT", "detail");
          return to_dot(*snapshot, preferences, graph_name, failure_node, failure_context,
                        failure_kind);
        });
  } catch (...) {
    try {
      holoflow::logger()->warn("Could not submit compiled graph dump for background writing");
    } catch (...) {
    }
  }
}
} // namespace

void dump_compiled_graph_async(const std::filesystem::path &dot_path, const CompilerOutput &output,
                               const GraphCompiledDumpPreferences &preferences,
                               std::string graph_name, std::string failure_node,
                               std::string      failure_context,
                               GraphFailureKind failure_kind) noexcept {
  submit_compiled_dump(
      dot_path, [&] { return make_graph_compiled_dump_snapshot(output); }, preferences,
      std::move(graph_name), std::move(failure_node), std::move(failure_context), failure_kind);
}

void detail::refresh_compilation_success_dot(const GraphPlan            &graph,
                                             const std::vector<Section> &sections,
                                             const ExecResouces         &resources) noexcept {
  if (resources.compilation_success_dot.empty())
    return;
  submit_compiled_dump(
      resources.compilation_success_dot,
      [&] { return detail::make_graph_compiled_dump_snapshot(graph, sections, resources); }, {},
      "compilation_success", {}, {}, GraphFailureKind::Compilation);
}
} // namespace holoflow::runtime
