// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "holoflow/runtime/graph_display.hh"
#include "holoflow/runtime/graph_exec_types.hh"
#include <filesystem>
#include <map>
#include <vector>

namespace holoflow::runtime {

// Explicit readers call this only after diagnostic producers have stopped.
void flush_diagnostics();

// Copy graph values before enqueueing; serialization and file I/O run in the background.
void dump_graph_spec_async(const std::filesystem::path &json_path, const core::GraphSpec &graph);
void dump_pipeline_graph_async(const std::filesystem::path &log_dir, const core::GraphSpec &graph,
                               const core::GraphSpecDumpPreferences &preferences);
// Best-effort capture/submission; background failures also warn without affecting compilation.
void dump_compiled_graph_async(const std::filesystem::path &dot_path, const CompilerOutput &output,
                               const GraphCompiledDumpPreferences &preferences = {},
                               std::string graph_name = "compiled") noexcept;
void dump_compiled_graph_async(const std::filesystem::path &dot_path, const CompilerOutput &output,
                               const GraphCompiledDumpPreferences &preferences,
                               std::string graph_name, std::string failure_node,
                               std::string failure_context, GraphFailureKind failure_kind) noexcept;

namespace detail {
// Source construction intervals are display metadata. They are never part
// of the task settings, cache keys, or the graph handed to the compiler.
using StageLabels  = std::map<size_t, std::string>;
using StageRegions = std::map<std::string, std::vector<std::string>>;
using StagePaths   = std::map<std::string, std::string>;
StageRegions stage_regions(const GraphPlan &graph);
std::string stages_dot(const core::GraphSpec &source, const StageLabels &labels,
                       const StageRegions &regions = {}, const StagePaths &paths = {},
                       const core::GraphSpecDumpPreferences &preferences = {});
void dump_stages_async(const std::filesystem::path &log_dir, const core::GraphSpec &source,
                       const StageLabels &labels, const core::GraphSpecDumpPreferences &preferences,
                       const CompilerOutput *compiled = nullptr);
void precompile_failure(const std::filesystem::path &log_dir, bool source_available) noexcept;

std::shared_ptr<const GraphCompiledDumpSnapshot>
make_graph_compiled_dump_snapshot(const GraphPlan &graph, const std::vector<Section> &sections,
                                  const ExecResouces &resources);
void refresh_compilation_success_dot(const GraphPlan &graph, const std::vector<Section> &sections,
                                     const ExecResouces &resources) noexcept;
} // namespace detail

} // namespace holoflow::runtime
