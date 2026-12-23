// Copyright 2025 Digital Holography Foundation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "holoflow/runtime/graph_display.hh"
#include "holoflow/runtime/diagnostics.hh"

#include "holoflow/core/cooperative_fusion.hh"
#include "holoflow/core/tensor.hh"

#include <algorithm>
#include <boost/graph/graph_traits.hpp>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <format>
#include <functional>
#include <iomanip>
#include <memory>
#include <optional>
#include <queue>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_set>
#include <vector>

#include "holoflow/runtime/compiler.hh"

namespace {

using namespace holoflow::core;
using GraphCompiledDumpPreferences = holoflow::runtime::GraphCompiledDumpPreferences;

constexpr std::string_view kFailureFillColor         = "#ff9999";
constexpr std::string_view kFailureBorderColor       = "#cc0000";
constexpr std::string_view kAsyncProducerFillColor   = "#e6f2ff";
constexpr std::string_view kAsyncProducerBorderColor = "#0066cc";
constexpr std::string_view kAsyncConsumerFillColor   = "#ffe6e6";
constexpr std::string_view kAsyncConsumerBorderColor = "#cc0000";
constexpr std::string_view kAsyncSignalColor         = "#888888";
constexpr std::string_view kSyncFillColor            = "#ccffcc";
constexpr std::string_view kConstantSyncFillColor    = "#dcefdc";
constexpr std::string_view kSyncBorderColor          = "#333333";
constexpr std::string_view kExecutionFont            = "fontcolor=\"#0b4982\"";
constexpr std::string_view kSectionBorderColor       = "gray";
constexpr std::string_view kSectionFillColor         = "#f8f8f8";

struct CompiledGraphDumpMetadata {
  std::vector<size_t>                stream_ids;
  std::vector<std::string>           task_names;
  std::vector<uintptr_t>             section_stream_addresses;
  std::map<int, std::string>         section_cuda_graph_labels;
  std::map<std::string, std::string> execution_paths;
};

static std::string replace_newlines_escaped_with_l(const std::string &s) {
  std::string out;
  out.reserve(s.size());
  for (auto it = s.begin(); it != s.end(); ++it) {
    const char c = *it;
    if (c == '\\') {
      if (it + 1 != s.end() && *(it + 1) == 'n') {
        out += "\\l";
        ++it;
      } else {
        out += "\\";
      }
    } else {
      out += c;
    }
  }
  return out;
}

static std::string replace_newlines_with_l(const std::string &s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (c == '\n') {
      out += "\\l";
    } else {
      out += c;
    }
  }
  return out;
}

// reuse escape helper
static std::string escape_for_label(const std::string &s) {
  std::string out;
  out.reserve(s.size());
  for (auto it = s.begin(); it != s.end(); ++it) {
    const char c = *it;
    switch (c) {
    case '\\':
      if (it + 1 != s.end() && *(it + 1) == 'l') {
        out += "\\l";
        ++it;
      } else {
        out += "\\\\";
      }
      break;
    case '"':
      out += "\\\"";
      break;
    case '\n':
      out += "\\n";
      break;
    case '\r':
      break;
    default:
      out += c;
      break;
    }
  }
  return out;
}

static void round_json_floating_point_values(nlohmann::json &value, int precision) {
  if (value.is_array() || value.is_object()) {
    for (auto &child : value) {
      round_json_floating_point_values(child, precision);
    }
    return;
  }

  if (!value.is_number_float()) {
    return;
  }

  const double number = value.get<double>();
  if (!std::isfinite(number)) {
    return;
  }

  char       buffer[64];
  const auto result = std::to_chars(buffer, buffer + sizeof(buffer), number,
                                    std::chars_format::scientific, precision);
  if (result.ec != std::errc{}) {
    return;
  }

  double     rounded = number;
  const auto parsed  = std::from_chars(buffer, result.ptr, rounded, std::chars_format::scientific);
  if (parsed.ec == std::errc{}) {
    value = rounded;
  }
}

static std::string dump_json_with_floating_point_precision(const nlohmann::json &value,
                                                           int                   precision) {
  auto rounded = value;
  round_json_floating_point_values(rounded, precision);
  return rounded.dump(2);
}

std::string tdesc_to_string(const TDesc &d) {
  std::ostringstream ss;
  ss << "{" << "\\n";
  ss << "  shape: " << escape_for_label(nlohmann::json(d.shape).dump()) << ",\\n";
  ss << "  dtype: " << escape_for_label(nlohmann::json(d.dtype).dump()) << ",\\n";
  ss << "  mem_loc: " << escape_for_label(nlohmann::json(d.mem_loc).dump()) << ",\\n";
  ss << "  strides: " << escape_for_label(nlohmann::json(d.strides).dump()) << "\\n";
  ss << "}";

  return ss.str();
}

std::string format_tdesc(const TDesc &d) {
  std::ostringstream ss;
  ss << "{\\n";
  ss << "  shape: " << escape_for_label(nlohmann::json(d.shape).dump()) << ",\\n";
  ss << "  dtype: " << escape_for_label(nlohmann::json(d.dtype).dump()) << "\\n";
  ss << "  mem_loc: " << escape_for_label(nlohmann::json(d.mem_loc).dump()) << "\\n";
  ss << "  strides: " << escape_for_label(nlohmann::json(d.strides).dump()) << "\\n";
  ss << "  offset: " << d.offset << "\\n";
  ss << "}";
  return ss.str();
}

} // namespace
namespace holoflow::runtime {

struct GraphCompiledDumpSnapshot {
  GraphPlan                 graph;
  std::vector<Section>      sections;
  std::map<size_t, size_t>  tid_to_sid;
  CompiledGraphDumpMetadata metadata;
};

static std::string cuda_graph_label(const SectionCudaGraphs &graphs) {
  std::lock_guard lock(graphs.diagnostic_mutex);
  const auto     &report = graphs.diagnostics;
  const auto      status = report.value("status", std::string{});
  if (status.empty())
    return {};

  std::string label   = "CUDA graphs (" + status + ")";
  const auto  planned = report.find("pruned_count");
  if (status == "planned") {
    return label + ": " +
           (planned != report.end() && planned->is_number_integer() ? planned->dump()
                                                                    : std::string{"unknown"}) +
           " planned";
  }
  label += std::format(": {} installed, {} created, {} reused, {} CUDA nodes",
                       report.value("variants", size_t{0}), report.value("created", size_t{0}),
                       report.value("reused", size_t{0}), report.value("node_count", size_t{0}));
  const auto reason = report.value("fallback_reason", std::string{});
  if (!reason.empty())
    label += "\n" + reason;
  return label;
}

static CompiledGraphDumpMetadata snapshot_compiled_metadata(const std::vector<Section> &sections,
                                                            const ExecResouces         &resources) {
  CompiledGraphDumpMetadata metadata;
  metadata.stream_ids.reserve(resources.streams.size());
  for (const auto &[id, stream] : resources.streams)
    metadata.stream_ids.push_back(id);
  metadata.task_names.reserve(resources.tasks.size());
  for (const auto &[name, task] : resources.tasks) {
    metadata.task_names.push_back(name);
    if (auto *path = dynamic_cast<const core::fusion::ExecutionPath *>(task.get()))
      metadata.execution_paths.emplace(name, path->execution_path());
  }
  metadata.section_stream_addresses.reserve(sections.size());
  for (const auto &section : sections) {
    metadata.section_stream_addresses.push_back(reinterpret_cast<uintptr_t>(section.stream));
    const auto found = resources.section_cuda_graphs.find(section.id);
    if (found != resources.section_cuda_graphs.end() && found->second) {
      auto label = cuda_graph_label(*found->second);
      if (!label.empty())
        metadata.section_cuda_graph_labels.emplace(section.id, std::move(label));
    }
  }
  return metadata;
}

std::shared_ptr<const GraphCompiledDumpSnapshot>
make_graph_compiled_dump_snapshot(const CompilerOutput &out) {
  return detail::make_graph_compiled_dump_snapshot(out.graph, out.sections, out.resources);
}

std::shared_ptr<const GraphCompiledDumpSnapshot> detail::make_graph_compiled_dump_snapshot(
    const GraphPlan &graph, const std::vector<Section> &sections, const ExecResouces &resources) {
  auto snapshot        = std::make_shared<GraphCompiledDumpSnapshot>();
  snapshot->graph      = graph;
  snapshot->sections   = sections;
  snapshot->tid_to_sid = resources.tid_to_sid;
  snapshot->metadata   = snapshot_compiled_metadata(sections, resources);
  for (auto &section : snapshot->sections)
    section.stream = nullptr;
  return snapshot;
}

static bool uses_section_layout(const GraphCompiledDumpPreferences &prefs) {
  return prefs.dump_section_info && prefs.layout != GraphCompiledDumpPreferences::Layout::Normal;
}

static bool uses_block_layout(const GraphCompiledDumpPreferences &prefs) {
  return prefs.dump_section_info && prefs.layout == GraphCompiledDumpPreferences::Layout::Block;
}

static bool uses_snake_layout(const GraphCompiledDumpPreferences &prefs) {
  return prefs.dump_section_info && prefs.layout == GraphCompiledDumpPreferences::Layout::Snake;
}

static void write_compiled_graph_header(std::ostringstream                 &ss,
                                        const GraphCompiledDumpPreferences &prefs,
                                        std::string_view title = "holoflow_compiled_graph") {
  ss << "digraph " << title << " {\n";
  if (!uses_section_layout(prefs) &&
      prefs.rankdir == GraphCompiledDumpPreferences::Rankdir::LeftToRight)
    ss << "  rankdir=LR;\n";
  else
    ss << "  rankdir=TB;\n";

  ss << "  compound=true;\n";
  if (uses_block_layout(prefs) || uses_snake_layout(prefs)) {
    ss << "  newrank=true;\n";
  }
  if (uses_block_layout(prefs)) {
    ss << "  splines=polyline;\n";
  } else if (uses_snake_layout(prefs) && prefs.dump_edge_descriptions) {
    ss << "  splines=line;\n";
  }
  if (uses_section_layout(prefs)) {
    ss << "  nodesep=0.8;\n";
    ss << "  ranksep=1.2;\n";
  }
  ss << "  node [fontname=\"Helvetica\", shape=box, style=filled];\n";
  ss << "  edge [fontname=\"Helvetica\"];\n\n";
}

static bool has_settings(const nlohmann::json &settings) {
  return !settings.is_null() && !(settings.is_object() && settings.empty());
}

static nlohmann::json display_settings(nlohmann::json settings) {
  if (settings.is_object()) {
    settings.erase("_alternative");
    settings.erase("_outputs");
    if (auto summary = settings.find("_display"); summary != settings.end() && summary->is_object())
      return *summary;
  }
  return settings;
}

static void write_sync_node(std::ostringstream &ss, std::string_view id, const std::string &label,
                            bool failed = false, bool constant = false, bool annotated = false) {
  const auto fill = constant ? kConstantSyncFillColor : kSyncFillColor;
  ss << std::format("  {} [label=\"{}\", fillcolor=\"{}\", color=\"{}\", penwidth={}", id,
                    escape_for_label(label), failed ? kFailureFillColor : fill,
                    failed ? kFailureBorderColor : kSyncBorderColor, failed ? 3 : 1);
  if (annotated && !failed)
    ss << ", " << kExecutionFont;
  ss << "];\n";
}

// A single compiled port can feed several stage arguments. Keep that mapping until the
// surrounding graph's edges have been routed, then place the cluster in its owning section.
struct FusionView {
  std::vector<std::vector<std::pair<std::string, int>>> inputs;
  std::vector<std::string>                              outputs;
  std::string                                           cluster;
};
using FusionViews = std::map<std::string, FusionView>;

// Choose notes only for the instantiated backend. A recipe can describe both a
// preferred path and its fallback, or have no annotations at all.
struct FusionNotes {
  std::string           header;
  const nlohmann::json *stages = nullptr;
};

static FusionNotes fusion_notes(const CompiledGraphDumpMetadata &metadata,
                                const core::NodeSpec            &spec) {
  FusionNotes result;
  auto        path = metadata.execution_paths.find(spec.name);
  if (path == metadata.execution_paths.end() || path->second.empty())
    return result;
  result.header = "\nBackend: " + path->second;
  auto notes    = spec.settings.find("annotations");
  if (notes == spec.settings.end() || !notes->contains(path->second))
    return result;
  const auto &selected = notes->at(path->second);
  if (auto it = selected.find("summary"); it != selected.end() && it->is_string())
    result.header += "\n" + it->get<std::string>();
  if (auto it = selected.find("stages"); it != selected.end() && it->is_array())
    result.stages = &*it;
  return result;
}

static std::optional<FusionView> fusion_view(const GraphPlan &g, size_t v,
                                             const nlohmann::json &recipe, const FusionNotes &notes,
                                             const GraphCompiledDumpPreferences &prefs,
                                             const std::string &ids, const auto &fmt_id,
                                             bool failed) {
  const auto &spec = g[v].spec;
  for (auto key : {"stages", "absorbed", "exports"})
    if (!recipe.contains(key) || !recipe[key].is_array())
      return {};
  const auto &stages = recipe["stages"];
  const auto &names  = recipe["absorbed"];
  if (stages.empty() || stages.size() != names.size())
    return {};

  FusionView view;
  view.inputs.resize(in_degree(v, g));
  auto               id = [v](size_t i) { return std::format("v{}_s{}", v, i); };
  std::ostringstream cluster;
  auto               title = prefs.dump_node_name ? spec.name + "  |  " : std::string{};
  title += std::format("CooperativeFusion  |  {} stages", stages.size()) + notes.header + ids;
  cluster << std::format("    subgraph cluster_fusion_v{} {{\n"
                         "      label=\"{}\"; style=rounded; color=\"{}\"; bgcolor=\"{}\"; "
                         "penwidth={}; fontname=\"Helvetica\"; margin=14;\n",
                         v, escape_for_label(title), failed ? kFailureBorderColor : "#b77912",
                         failed ? kFailureFillColor : "#fff8e6", failed ? 3 : 2);
  if (!failed && !notes.header.empty())
    cluster << "      " << kExecutionFont << ";\n";
  // Keep the full recipe available in the DOT source without typesetting it in the diagram.
  cluster << "      // " << recipe.dump() << "\n";
  // Only exported stages have compiled tensor IDs. Name intermediate results after
  // their producers so that both ends of each internal edge use the same reference.
  std::vector<std::string> values(stages.size());
  for (const auto &index : recipe["exports"]) {
    if (!index.is_number_integer() || index.get<size_t>() >= stages.size())
      return {};
    const size_t stage = index.get<size_t>();
    const size_t port  = view.outputs.size();
    if (port < g[v].out_tids.size())
      values[stage] = fmt_id(g[v].out_tids[port]);
    view.outputs.push_back(id(stage));
  }
  for (size_t i = 0; i < stages.size(); ++i) {
    const auto &stage = stages[i];
    if (!names[i].is_string() || !stage.contains("kind") || !stage["kind"].is_string())
      return {};
    auto label = prefs.dump_node_name ? names[i].get<std::string>() : std::string{};
    if (values[i].empty())
      values[i] = label.empty() ? std::format("stage {}", i) : label;
    auto settings =
        display_settings(stage.contains("settings") ? stage["settings"] : nlohmann::json{});
    if (has_settings(settings)) {
      if (!label.empty())
        label += "\n";
      label += replace_newlines_with_l(settings.dump(2)) + "\\l";
    }
    label += "\n(" + stage["kind"].get<std::string>() + ")";
    bool annotated = false;
    if (notes.stages && notes.stages->size() == stages.size()) {
      const auto &note = notes.stages->at(i);
      if (note.is_string() && !note.get_ref<const std::string &>().empty()) {
        annotated = true;
        label += "\nExec: " + note.get<std::string>();
      }
    }
    std::string inputs;

    // Algebra and tile recipes store explicit references. A host chain consumes the
    // previous stage (input zero for its first stage) plus an optional side input.
    auto connect = [&](int64_t ref, int port) {
      if (ref < -static_cast<int64_t>(view.inputs.size()) || ref >= static_cast<int64_t>(i))
        return false;
      if (port)
        inputs += ",";
      if (ref < 0) {
        const auto input = static_cast<size_t>(-1 - ref);
        view.inputs[input].emplace_back(id(i), port);
        inputs += input < g[v].in_tids.size() ? fmt_id(g[v].in_tids[input])
                                              : std::format("input {}", input);
      } else {
        inputs += values[ref];
        cluster << std::format("      {} -> {}", id(ref), id(i));
        if (auto info = stages[ref].find("value");
            info != stages[ref].end() && info->is_string() && prefs.dump_edge_descriptions) {
          // A fused stage can index its producer directly without allocating a tensor.
          auto                       description = info->get<std::string>();
          constexpr std::string_view physical    = " | Physical ";
          if (auto pos = description.find(physical); pos != std::string::npos)
            description.replace(pos, physical.size(), " | Virtual ");
          cluster << std::format(" [label=\"{}\"]", escape_for_label(description));
        }
        if (prefs.dump_edge_indices)
          cluster << std::format(" [headlabel=\"{}\"]", port);
        cluster << ";\n";
      }
      return true;
    };
    if (stage.contains("args")) {
      if (!stage["args"].is_array())
        return {};
      int port = 0;
      for (const auto &arg : stage["args"])
        if (!arg.is_number_integer() || !connect(arg.get<int64_t>(), port++))
          return {};
    } else {
      if (!recipe.contains("anchor") || !connect(static_cast<int64_t>(i) - 1, 0))
        return {};
      if (stage.contains("side_port")) {
        const auto &side = stage["side_port"];
        if (!side.is_number_integer() || side.get<size_t>() >= view.inputs.size())
          return {};
        connect(-1 - side.get<int64_t>(), 1);
      }
    }
    if (prefs.dump_node_in_out_tids)
      label += std::format("\nIn: [{}]\nOut: [{}]", inputs, values[i]);
    cluster << "    ";
    write_sync_node(cluster, id(i), label + "\n", false, false, annotated && !failed);
  }
  // Partial compilation failures can leave a recipe inconsistent with the graph.
  // Fall back to the original node in that case, preserving every external edge.
  if (std::ranges::any_of(view.inputs, [](const auto &ports) { return ports.empty(); }))
    return {};
  for (auto e : boost::make_iterator_range(in_edges(v, g)))
    if (static_cast<size_t>(g[e].spec.in_idx) >= view.inputs.size())
      return {};
  for (auto e : boost::make_iterator_range(out_edges(v, g)))
    if (static_cast<size_t>(g[e].spec.out_idx) >= view.outputs.size())
      return {};
  cluster << "    }\n";
  view.cluster = cluster.str();
  return view;
}

static FusionViews write_compiled_nodes(std::ostringstream &ss, const runtime::GraphPlan &g,
                                        const std::map<size_t, size_t>      &tid_to_sid,
                                        const CompiledGraphDumpMetadata     &metadata,
                                        const GraphCompiledDumpPreferences  &prefs,
                                        const std::vector<runtime::Section> &sections,
                                        std::string_view                     failure_node) {
  std::unordered_set<runtime::GraphPlan::vertex_descriptor> constant_nodes;
  for (const auto &section : sections)
    constant_nodes.insert(section.const_sync_topo.begin(), section.const_sync_topo.end());

  auto fmt_id = [&](int tid) -> std::string {
    if (tid_to_sid.contains(tid)) {
      return std::format("{}(s:{})", tid, tid_to_sid.at(tid));
    }
    return std::to_string(tid);
  };

  FusionViews fusions;
  std::string ids_line = "";
  for (auto v : boost::make_iterator_range(boost::vertices(g))) {
    const auto &np = g[v];

    std::ostringstream label_base;
    if (prefs.dump_node_name)
      label_base << (np.spec.name.empty() ? "(unnamed)" : np.spec.name);

    if (np.spec.kind != "CooperativeFusion" && prefs.dump_node_settings && np.spec.debug &&
        has_settings(np.spec.settings)) {
      if (!label_base.str().empty()) {
        label_base << "\n";
      }
      auto settings = display_settings(np.spec.settings);
      if (has_settings(settings))
        label_base << replace_newlines_with_l(dump_json_with_floating_point_precision(
                          settings, prefs.floating_point_precision))
                   << "\\l";
    }

    if (prefs.dump_node_in_out_tids) {
      std::string in_str = "[";
      for (size_t i = 0; i < np.in_tids.size(); ++i) {
        in_str += (i ? "," : "") + fmt_id(np.in_tids[i]);
      }
      in_str += "]";

      std::string out_str = "[";
      for (size_t i = 0; i < np.out_tids.size(); ++i) {
        const int   out_tid = np.out_tids[i];
        std::string id_text = fmt_id(out_tid);

        bool is_alias = false;
        if (tid_to_sid.count(out_tid)) {
          const size_t out_sid = tid_to_sid.at(out_tid);
          for (int in_tid : np.in_tids) {
            if (tid_to_sid.count(in_tid) && tid_to_sid.at(in_tid) == out_sid) {
              is_alias = true;
              break;
            }
          }
        }

        out_str += (i ? "," : "") + id_text + (is_alias ? "*" : "");
      }
      out_str += "]";

      ids_line = "\nIn: " + in_str + "\nOut: " + out_str;
    }

    if (prefs.dump_node_kind) {
      const bool is_failure_node = !failure_node.empty() && np.spec.name == failure_node;
      if (np.infer.kind == core::TaskKind::Async) {
        const std::string label_in =
            label_base.str() + "\n(" + np.spec.kind + "/Write)" + ids_line + "\n";
        ss << std::format("  v{}_in [label=\"{}\", shape=invhouse, fillcolor=\"{}\", color=\"{}\", "
                          "penwidth={}, style=\"filled,dashed\"];\n",
                          v, escape_for_label(label_in),
                          is_failure_node ? kFailureFillColor : kAsyncProducerFillColor,
                          is_failure_node ? kFailureBorderColor : kAsyncProducerBorderColor,
                          is_failure_node ? 3 : 1);

        const auto group_count = (std::max)(size_t{1}, np.infer.output_groups.size());
        for (size_t group = 0; group < group_count; ++group) {
          const auto endpoint =
              group == 0 ? std::format("v{}_out", v) : std::format("v{}_out{}", v, group);
          const auto label_out = label_base.str() + "\n(" + np.spec.kind + "/Read" +
                                 (group_count > 1 ? std::format(" {}", group) : "") + ")" +
                                 ids_line + "\n";
          ss << std::format("  {} [label=\"{}\", shape=house, fillcolor=\"{}\", color=\"{}\", "
                            "penwidth={}, style=\"filled,dashed\"];\n",
                            endpoint, escape_for_label(label_out),
                            is_failure_node ? kFailureFillColor : kAsyncConsumerFillColor,
                            is_failure_node ? kFailureBorderColor : kAsyncConsumerBorderColor,
                            is_failure_node ? 3 : 1);
          if (uses_block_layout(prefs)) {
            ss << std::format("  v{}_in:e -> {}:w [style=dotted, color=\"{}\", "
                              "penwidth=2, arrowhead=none, label=\"Async Signal\", "
                              "constraint=false];\n",
                              v, endpoint, kAsyncSignalColor);
          } else {
            ss << std::format("  v{}_in -> {} [style=dotted, color=\"{}\", penwidth=2, "
                              "arrowhead=none, label=\"Async Signal\"];\n",
                              v, endpoint, kAsyncSignalColor);
          }
        }
      } else {
        if (np.spec.kind == "CooperativeFusion" && prefs.dump_node_settings && np.spec.debug) {
          auto notes  = fusion_notes(metadata, np.spec);
          auto recipe = np.spec.settings;
          round_json_floating_point_values(recipe, prefs.floating_point_precision);
          // Row layouts constrain every task in a section to one rank.
          if (!uses_section_layout(prefs)) {
            if (auto view =
                    fusion_view(g, v, recipe, notes, prefs, ids_line, fmt_id, is_failure_node)) {
              fusions.emplace(std::format("v{}", v), std::move(*view));
              continue;
            }
          }
          label_base << notes.header;
          ss << "  // " << recipe.dump() << "\n";
        }
        const bool is_constant    = constant_nodes.contains(v);
        const auto constant_label = np.evaluated ? "\nConstant (evaluated during compilation)"
                                                 : "\nConstant (runs once per scheduler)";
        const std::string label   = label_base.str() + "\n(" + np.spec.kind + ")" +
                                    (is_constant ? constant_label : "") + ids_line + "\n";
        write_sync_node(ss, std::format("v{}", v), label, is_failure_node, is_constant);
      }
    }
  }
  return fusions;
}

static std::vector<size_t> get_section_layout_order(const std::vector<runtime::Section> &sections);

static void write_compiled_edges(std::ostringstream &ss, const runtime::GraphPlan &g,
                                 const std::map<size_t, size_t>      &tid_to_sid,
                                 const GraphCompiledDumpPreferences  &prefs,
                                 const FusionViews                   &fusions,
                                 const std::vector<runtime::Section> &sections) {

  auto get_visual_id = [&](size_t v, bool is_source) -> std::string {
    if (g[v].infer.kind == core::TaskKind::Async) {
      return is_source ? std::format("v{}_out", v) : std::format("v{}_in", v);
    }
    return std::format("v{}", v);
  };

  std::vector<size_t> section_positions(sections.size());
  if (uses_snake_layout(prefs)) {
    const auto order = get_section_layout_order(sections);
    for (size_t position = 0; position < order.size(); ++position) {
      section_positions[order[position]] = position;
    }
  }

  auto contains_vertex = [](const auto &vertices, auto vertex) {
    return std::find(vertices.begin(), vertices.end(), vertex) != vertices.end();
  };

  for (auto e : boost::make_iterator_range(boost::edges(g))) {
    const auto  u  = boost::source(e, g);
    const auto  v  = boost::target(e, g);
    const auto &ep = g[e];

    size_t      group  = 0;
    const auto &groups = g[u].infer.output_groups;
    for (size_t i = 0; i < groups.size(); ++i)
      if (std::ranges::find(groups[i], static_cast<size_t>(ep.spec.out_idx)) != groups[i].end())
        group = i;
    auto u_vis = group == 0 ? get_visual_id(u, true) : std::format("v{}_out{}", u, group);
    if (auto it = fusions.find(u_vis); it != fusions.end())
      u_vis = it->second.outputs.at(ep.spec.out_idx);
    const std::string v_vis = get_visual_id(v, false);

    bool reverse_edge = false;
    if (uses_snake_layout(prefs)) {
      for (size_t section_idx = 0; section_idx < sections.size(); ++section_idx) {
        const auto &section = sections[section_idx];
        const bool  contains_source =
            g[u].infer.kind == core::TaskKind::Async
                ? [&] {
                    for (size_t i = 0; i < section.async_cons.size(); ++i)
                      if (section.async_cons[i] == u &&
                          (section.async_cons_groups.empty() ? 0 : section.async_cons_groups[i]) ==
                              group)
                        return true;
                    return false;
                  }()
                : contains_vertex(section.const_sync_topo, u) || contains_vertex(section.sync_topo, u);
        const bool contains_target = g[v].infer.kind == core::TaskKind::Async
                                         ? contains_vertex(section.async_prod, v)
                                         : contains_vertex(section.const_sync_topo, v) ||
                                               contains_vertex(section.sync_topo, v);
        if (contains_source && contains_target) {
          reverse_edge = section_positions[section_idx] % 2 != 0;
          break;
        }
      }
    }

    std::ostringstream edge_lbl;
    edge_lbl << "tid:" << ep.tid;
    if (tid_to_sid.count(ep.tid)) {
      edge_lbl << " (s:" << tid_to_sid.at(ep.tid) << ")";
    }
    edge_lbl << "\\n" << format_tdesc(ep.desc);

    const auto &producer = g[u].spec;
    if (prefs.dump_node_settings && producer.debug) {
      auto outputs = producer.settings.find("_outputs");
      auto index   = static_cast<size_t>(ep.spec.out_idx);
      if (outputs != producer.settings.end() && outputs->is_array() && index < outputs->size() &&
          outputs->at(index).is_string())
        edge_lbl << "\\n" << escape_for_label(outputs->at(index).get<std::string>());
    }
    bool describe = prefs.dump_edge_descriptions;
    auto emit     = [&](const std::string &target_id, int input) {
      ss << std::format("  {} -> {} ", reverse_edge ? target_id : u_vis,
                        reverse_edge ? u_vis : target_id);
      if (reverse_edge) {
        ss << "[dir=back]";
      }
      if (prefs.dump_edge_indices) {
        ss << std::format("[taillabel=\"{}\", headlabel=\"{}\"]",
                          reverse_edge ? input : ep.spec.out_idx,
                          reverse_edge ? ep.spec.out_idx : input);
      }
      if (describe) {
        ss << std::format("[label=\"{}\\l\"]", replace_newlines_escaped_with_l(edge_lbl.str()));
        describe = false; // One descriptor per compiled edge, even with multiple stage uses.
      }
      ss << ";\n";
    };
    if (auto it = fusions.find(v_vis); it != fusions.end()) {
      for (const auto &[stage, port] : it->second.inputs.at(ep.spec.in_idx))
        emit(stage, port);
    } else {
      emit(v_vis, ep.spec.in_idx);
    }
  }
}

static void write_compiled_resources(std::ostringstream              &ss,
                                     const CompiledGraphDumpMetadata &metadata) {
  ss << "  // --- resources summary ---\n";

  ss << "  // streams: ";
  bool first = true;
  for (const auto id : metadata.stream_ids) {
    ss << (first ? "" : ", ") << id;
    first = false;
  }
  ss << "\n";

  ss << "  // tasks: ";
  // Graphviz scanners can reject long single-line comments in large graphs.
  size_t line_size = 0;
  for (const auto &name : metadata.task_names) {
    if (line_size && line_size + name.size() > 4096) {
      ss << ",\n  //        ";
      line_size = 0;
    }
    ss << (line_size ? ", " : "") << name;
    line_size += name.size() + 2;
  }
  ss << "\n\n";
}

static std::vector<size_t> get_section_layout_order(const std::vector<runtime::Section> &sections) {
  std::vector<std::vector<size_t>> successors(sections.size());
  std::vector<size_t>              indegrees(sections.size(), 0);

  for (size_t source_idx = 0; source_idx < sections.size(); ++source_idx) {
    for (const auto vertex : sections[source_idx].async_prod) {
      for (size_t target_idx = 0; target_idx < sections.size(); ++target_idx) {
        if (source_idx == target_idx ||
            std::find(sections[target_idx].async_cons.begin(),
                      sections[target_idx].async_cons.end(),
                      vertex) == sections[target_idx].async_cons.end() ||
            std::find(successors[source_idx].begin(), successors[source_idx].end(), target_idx) !=
                successors[source_idx].end()) {
          continue;
        }

        successors[source_idx].push_back(target_idx);
        ++indegrees[target_idx];
      }
    }
  }

  std::priority_queue<size_t, std::vector<size_t>, std::greater<>> ready;
  for (size_t section_idx = 0; section_idx < sections.size(); ++section_idx) {
    if (indegrees[section_idx] == 0) {
      ready.push(section_idx);
    }
  }

  std::vector<size_t> order;
  order.reserve(sections.size());
  while (!ready.empty()) {
    const size_t section_idx = ready.top();
    ready.pop();
    order.push_back(section_idx);

    for (const size_t successor : successors[section_idx]) {
      if (--indegrees[successor] == 0) {
        ready.push(successor);
      }
    }
  }

  if (order.size() != sections.size()) {
    for (size_t section_idx = 0; section_idx < sections.size(); ++section_idx) {
      if (std::find(order.begin(), order.end(), section_idx) == order.end()) {
        order.push_back(section_idx);
      }
    }
  }
  return order;
}

static void write_compiled_sections(std::ostringstream                  &ss,
                                    const std::vector<runtime::Section> &sections,
                                    const GraphCompiledDumpPreferences &prefs, FusionViews &fusions,
                                    const CompiledGraphDumpMetadata &metadata) {
  const bool row_layout   = uses_section_layout(prefs);
  const bool block_layout = uses_block_layout(prefs);
  const bool snake_layout = uses_snake_layout(prefs);

  std::vector<size_t> section_positions(sections.size());
  if (snake_layout) {
    const auto order = get_section_layout_order(sections);
    for (size_t position = 0; position < order.size(); ++position) {
      section_positions[order[position]] = position;
    }
  }

  for (size_t section_idx = 0; section_idx < sections.size(); ++section_idx) {
    const auto &sec = sections[section_idx];
    ss << std::format("  subgraph cluster_section_{} {{\n", sec.id);

    ss << std::format("    label=\"Section {}", sec.id);
    if (!sec.name.empty()) {
      ss << ": " << escape_for_label(sec.name);
    }
    if (prefs.dump_section_stream_addr) {
      ss << std::format(" (Stream {})",
                        reinterpret_cast<void *>(metadata.section_stream_addresses[section_idx]));
    }
    const auto cuda_graphs = metadata.section_cuda_graph_labels.find(sec.id);
    if (cuda_graphs != metadata.section_cuda_graph_labels.end())
      ss << "\\l" << escape_for_label(cuda_graphs->second);
    ss << std::format("\\l\";\n");

    ss << std::format("    style=rounded; color={}; bgcolor=\"{}\";\n", kSectionBorderColor,
                      kSectionFillColor);

    if (row_layout) {
      ss << "    { rank=same;\n";
    }

    std::vector<std::string> visual_ids;
    auto append_visual_ids = [&](const auto &vertices, std::string_view suffix) {
      for (const auto vertex : vertices) {
        visual_ids.push_back(std::format("v{}{}", vertex, suffix));
      }
    };
    auto append_visual_ids_reversed = [&](const auto &vertices, std::string_view suffix) {
      for (auto vertex = vertices.rbegin(); vertex != vertices.rend(); ++vertex) {
        visual_ids.push_back(std::format("v{}{}", *vertex, suffix));
      }
    };

    const auto append_consumers = [&](bool reverse) {
      const auto count = sec.async_cons.size();
      for (size_t offset = 0; offset < count; ++offset) {
        const auto i     = reverse ? count - 1 - offset : offset;
        const auto group = sec.async_cons_groups.empty() ? 0 : sec.async_cons_groups[i];
        visual_ids.push_back(group == 0 ? std::format("v{}_out", sec.async_cons[i])
                                        : std::format("v{}_out{}", sec.async_cons[i], group));
      }
    };

    if (block_layout) {
      ss << std::format("      section_layout_{}_left [shape=point, width=0, height=0, "
                        "label=\"\", style=invis, group=section_layout_left];\n",
                        section_idx);
      append_consumers(false);
      append_visual_ids(sec.const_sync_topo, "");
      append_visual_ids(sec.sync_topo, "");
      append_visual_ids(sec.async_prod, "_in");
    } else if (snake_layout && section_positions[section_idx] % 2 != 0) {
      append_visual_ids_reversed(sec.async_prod, "_in");
      append_visual_ids_reversed(sec.sync_topo, "");
      append_visual_ids_reversed(sec.const_sync_topo, "");
      append_consumers(true);
    } else if (snake_layout) {
      append_consumers(false);
      append_visual_ids(sec.const_sync_topo, "");
      append_visual_ids(sec.sync_topo, "");
      append_visual_ids(sec.async_prod, "_in");
    } else {
      append_visual_ids(sec.const_sync_topo, "");
      append_visual_ids(sec.sync_topo, "");
      append_visual_ids(sec.async_prod, "_in");
      append_consumers(false);
    }

    for (const auto &visual_id : visual_ids) {
      if (auto fusion = fusions.extract(visual_id); !fusion.empty())
        ss << fusion.mapped().cluster;
      else
        ss << std::format("      {};\n", visual_id);
    }

    if (block_layout && !visual_ids.empty()) {
      ss << std::format("      section_layout_{}_left", section_idx);
      for (const auto &visual_id : visual_ids) {
        ss << " -> " << visual_id;
      }
      ss << " [style=invis, weight=1000];\n";
    } else if (snake_layout && visual_ids.size() > 1) {
      ss << "      " << visual_ids.front();
      for (size_t visual_idx = 1; visual_idx < visual_ids.size(); ++visual_idx) {
        ss << " -> " << visual_ids[visual_idx];
      }
      ss << " [style=invis, weight=1000];\n";
    }
    if (row_layout) {
      ss << "    }\n";
    }
    ss << "  }\n";
  }

  if (block_layout && sections.size() > 1) {
    const auto order = get_section_layout_order(sections);
    ss << std::format("  section_layout_{}_left", order.front());
    for (size_t order_idx = 1; order_idx < order.size(); ++order_idx) {
      ss << std::format(" -> section_layout_{}_left", order[order_idx]);
    }
    ss << " [style=invis, weight=100000];\n";
  }
}

static std::string
render_compiled_graph(const GraphPlan &graph, const std::vector<Section> &sections,
                      const std::map<size_t, size_t>     &tid_to_sid,
                      const CompiledGraphDumpMetadata    &metadata,
                      const GraphCompiledDumpPreferences &prefs, std::string_view filename,
                      std::string_view failure_node = {}, std::string_view failure_context = {},
                      GraphFailureKind failure_kind = GraphFailureKind::Runtime) {
  std::ostringstream ss;
  write_compiled_graph_header(ss, prefs, filename);

  if (!failure_context.empty()) {
    const auto failure_title = failure_kind == GraphFailureKind::Compilation
                                   ? "COMPILATION FAILURE\n"
                                   : "RUNTIME FAILURE\n";
    ss << std::format("  labelloc=\"t\";\n  label=\"{}\";\n",
                      escape_for_label(std::string{failure_title} + std::string{failure_context}));
  }

  if (prefs.dump_resource_info) {
    write_compiled_resources(ss, metadata);
  }
  auto fusions =
      write_compiled_nodes(ss, graph, tid_to_sid, metadata, prefs, sections, failure_node);
  ss << "\n";
  write_compiled_edges(ss, graph, tid_to_sid, prefs, fusions, sections);
  ss << "\n";
  if (prefs.dump_section_info) {
    write_compiled_sections(ss, sections, prefs, fusions, metadata);
  }
  for (const auto &[id, view] : fusions)
    ss << view.cluster;
  ss << "}\n";
  return ss.str();
}

std::string to_dot(const CompilerOutput &out, const GraphCompiledDumpPreferences &prefs,
                   std::string_view filename) {
  return render_compiled_graph(out.graph, out.sections, out.resources.tid_to_sid,
                               snapshot_compiled_metadata(out.sections, out.resources), prefs,
                               filename);
}

std::string to_dot(const CompilerOutput &out, const GraphCompiledDumpPreferences &prefs,
                   std::string_view filename, std::string_view failure_node,
                   std::string_view failure_context, GraphFailureKind failure_kind) {
  return render_compiled_graph(out.graph, out.sections, out.resources.tid_to_sid,
                               snapshot_compiled_metadata(out.sections, out.resources), prefs,
                               filename, failure_node, failure_context, failure_kind);
}

std::string to_dot(const GraphCompiledDumpSnapshot    &snapshot,
                   const GraphCompiledDumpPreferences &prefs, std::string filename) {
  return render_compiled_graph(snapshot.graph, snapshot.sections, snapshot.tid_to_sid,
                               snapshot.metadata, prefs, filename);
}

std::string to_dot(const GraphCompiledDumpSnapshot    &snapshot,
                   const GraphCompiledDumpPreferences &prefs, std::string filename,
                   std::string_view failure_node, std::string_view failure_context,
                   GraphFailureKind failure_kind) {
  return render_compiled_graph(snapshot.graph, snapshot.sections, snapshot.tid_to_sid,
                               snapshot.metadata, prefs, filename, failure_node, failure_context,
                               failure_kind);
}

} // namespace holoflow::runtime

namespace holoflow::core {

static void write_graph_header(std::ostringstream &ss, const GraphSpecDumpPreferences &dump_prefs) {
  ss << "digraph holoflow_graph {\n";
  if (dump_prefs.rankdir == GraphSpecDumpPreferences::Rankdir::LeftToRight) {
    ss << "  rankdir=LR;\n";
  } else {
    ss << "  rankdir=TB;\n";
  }
  ss << "  node [shape=box, fontname=\"Helvetica\"];\n";
  ss << "  edge [fontname=\"Helvetica\"];\n\n";
}

static void write_nodes(std::ostringstream &ss, const GraphSpec &g,
                        const GraphSpecDumpPreferences &dump_prefs) {
  using vertex_iter_t = boost::graph_traits<GraphSpec>::vertex_iterator;
  vertex_iter_t vi, vi_end;
  for (boost::tie(vi, vi_end) = boost::vertices(g); vi != vi_end; ++vi) {
    auto            v  = *vi;
    const NodeSpec &ns = g[v];

    std::ostringstream label;
    if (dump_prefs.dump_node_name) {
      if (!ns.name.empty())
        label << ns.name;
      else
        label << "(unnamed)";
    }

    if (dump_prefs.dump_node_kind && !ns.kind.empty()) {
      if (!label.str().empty())
        label << "\n";
      label << "(" << ns.kind << ")\n";
    }

    if (dump_prefs.dump_node_settings && ns.debug && !ns.settings.is_null() &&
        !(ns.settings.is_object() && ns.settings.empty())) {
      std::string settings_dump =
          dump_json_with_floating_point_precision(ns.settings, dump_prefs.floating_point_precision);
      label << replace_newlines_with_l(settings_dump) << "\\l";
    }

    std::string esc_label = escape_for_label(label.str());
    ss << "  v" << v << " [label=\"" << esc_label << "\"];\n";
  }
  ss << "\n";
}

static void write_edges(std::ostringstream &ss, const GraphSpec &g,
                        const GraphSpecDumpPreferences &dump_prefs) {
  using edge_iter_t = boost::graph_traits<GraphSpec>::edge_iterator;
  edge_iter_t ei, ei_end;
  for (boost::tie(ei, ei_end) = boost::edges(g); ei != ei_end; ++ei) {
    auto            e  = *ei;
    auto            s  = boost::source(e, g);
    auto            t  = boost::target(e, g);
    const EdgeSpec &es = g[e];

    ss << "  v" << s << " -> v" << t;
    if (dump_prefs.dump_edge_indices) {
      ss << " [taillabel=\"" << escape_for_label(std::to_string(es.out_idx)) << "\""
         << " headlabel=\"" << escape_for_label(std::to_string(es.in_idx)) << "\"]";
    }
    ss << ";\n";
  }
}

std::string to_dot(const GraphSpec &g, const GraphSpecDumpPreferences &dump_prefs) {
  std::ostringstream ss;
  write_graph_header(ss, dump_prefs);
  write_nodes(ss, g, dump_prefs);
  write_edges(ss, g, dump_prefs);
  ss << "}\n";
  return ss.str();
}

} // namespace holoflow::core

namespace holoflow::runtime::detail {
std::string stages_dot(const core::GraphSpec &source, const StageLabels &labels,
                       const StageRegions &regions, const StagePaths &paths,
                       const core::GraphSpecDumpPreferences &preferences) {
  // Both front ends append producers before readers. Merging only contiguous
  // runs preserves that order, including repeated calls to the same stage.
  core::GraphSpec summary;
  std::vector<size_t> owner(num_vertices(source));
  std::map<std::string, size_t> by_name;
  for (size_t first = 0, end; first < owner.size(); first = end) {
    end = first + 1;
    auto label = labels.find(first);
    if (label != labels.end())
      while (end < owner.size() && labels.contains(end) && labels.at(end) == label->second)
        ++end;
    const auto id = num_vertices(summary);
    auto title = label == labels.end() ? source[first].kind : label->second;
    auto range = end == first + 1 ? std::format("v{}", first)
                                  : std::format("{} operations, v{}-v{}", end - first, first, end - 1);
    add_vertex(core::NodeSpec{std::format("S{}  {}", id, title), range, {}}, summary);
    for (size_t i = first; i < end; ++i) {
      owner[i] = id;
      by_name.emplace(source[i].name, id);
    }
  }
  for (const auto &[name, members] : regions) {
    std::set<size_t> origins;
    for (const auto &member : members)
      if (auto it = by_name.find(member); it != by_name.end())
        origins.insert(it->second);
    if (origins.size() > 1) {
      auto &title = summary[*origins.begin()].name;
      title += "\nShared " + name;
      if (auto path = paths.find(name); path != paths.end())
        title += "  " + path->second;
      for (auto index : origins) {
        title += std::format("  S{}", index);
        if (index != *origins.begin())
          summary[index].name += std::format("\nShares {} with S{}", name, *origins.begin());
      }
    }
  }
  std::ostringstream out;
  core::write_graph_header(out, preferences);
  // The compact graph's title and source range are its navigation keys.
  // Node name/kind preferences apply to the detailed graph only.
  auto labels_visible = preferences;
  labels_visible.dump_node_name = true;
  labels_visible.dump_node_kind = true;
  core::write_nodes(out, summary, labels_visible);
  for (auto e : boost::make_iterator_range(edges(source))) {
    auto u = boost::source(e, source), v = boost::target(e, source);
    if (owner[u] == owner[v])
      continue;
    out << std::format("  v{} -> v{}", owner[u], owner[v]);
    // Keep source vertex and port together, so fan-out of an output and
    // independent inputs to the same stage remain distinguishable.
    if (preferences.dump_edge_indices)
      out << std::format(" [taillabel=\"v{}:{}\" headlabel=\"v{}:{}\"]",
                         u, source[e].out_idx, v, source[e].in_idx);
    out << ";\n";
  }
  out << "}\n";
  return out.str();
}
} // namespace holoflow::runtime::detail
