// Copyright 2026 Digital Holography Foundation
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

#include "graph_builder_tracer.hh"

#include <algorithm>
#include <sstream>

namespace holovibes::pipeline {

GraphBuilderTracer::GraphBuilderTracer(holoflow::core::Registry &registry) : reg_(registry) {}

GraphBuilderTracer::TDesc GraphBuilderTracer::probe(const std::string &name,
                                                    const std::string &kind, const TDesc &input,
                                                    const nlohmann::json &settings) {
  auto output = make_unary_sync_node(name, kind, kind, input, settings).at(0);
  // The manager and the latency pair use stable IDs across graph variants.
  g_[output.producer->vertex].name = name;
  return output;
}

GraphBuilderTracer::TDesc GraphBuilderTracer::measure_input(const TDesc &frames) {
  const auto ingress = probe("ingress", "LatencyStart", frames, nlohmann::json::object());
  ingress_vertex_    = ingress.producer->vertex;
  input_batch_size_  = frames.shape.at(0);
  return probe("input_fps", "Throughput", ingress, {{"axis", 0}, {"interval_ms", 1000}});
}

GraphBuilderTracer::TDesc GraphBuilderTracer::measure_preview(const TDesc &image,
                                                              size_t       frames_per_packet,
                                                              size_t       average_packets,
                                                              size_t       discard_first,
                                                              bool         sensor_correction,
                                                              size_t       stride_frames) {
  if (!stride_frames)
    stride_frames = frames_per_packet;
  const auto output =
      probe("output_fps", "Throughput", image, {{"axis", nullptr}, {"interval_ms", 1000}});
  // Warmup packets contribute to the first causal correction. With no
  // selected Zernike modes, only the delayed image contributes instead.
  const size_t first = sensor_correction ? 0 : discard_first - discard_first / 2;
  const size_t span  = average_packets + (sensor_correction ? discard_first : 0);

  // Keep the entire window (including any delayed-reader lag) plus room for
  // queued batches. Bound timestamp storage at 64 MiB for extreme settings.
  HOLOVIBES_CHECK(input_batch_size_ > 0);
  const size_t history_frames =
      frames_per_packet + (average_packets + discard_first - first - 1) * stride_frames;
  const size_t history_batches = 1 + (history_frames - 1) / input_batch_size_;
  g_[ingress_vertex_].settings["history_batches"] =
      std::min<size_t>(history_batches + 8192, 8 * 1024 * 1024);

  return probe("latency", "LatencyEnd", output,
               {{"source_node_id", "ingress"},
                {"first_frame", first * stride_frames},
                {"window_frames", frames_per_packet + (span - 1) * stride_frames},
                {"stride_frames", stride_frames},
                {"interval_ms", 1000}});
}

holoflow::core::TDesc GraphBuilderTracer::TDesc::as_core() const {
  holoflow::core::TDesc t{};
  t.shape   = shape;
  t.dtype   = dtype;
  t.mem_loc = mem_loc;
  t.strides = strides;
  t.offset  = offset;
  return t;
}

GraphBuilderTracer::TDesc GraphBuilderTracer::TDesc::from_core(const holoflow::core::TDesc &base) {
  TDesc t;
  static_cast<holoflow::core::TDesc &>(t) = base;
  return t;
}

std::vector<holoflow::core::TDesc> GraphBuilderTracer::to_core_descs(std::span<const TDesc> src) {
  std::vector<holoflow::core::TDesc> out;
  out.reserve(src.size());
  for (const auto &t : src) {
    out.push_back(t.as_core());
  }
  return out;
}

std::string
GraphBuilderTracer::failure_graph_dot(const holoflow::core::GraphSpecDumpPreferences &prefs) const {
  if (!inference_failure_) {
    return {};
  }

  const auto        &failure = *inference_failure_;
  const auto        &node    = g_[failure.vertex];
  std::ostringstream label;
  label << node.name << " (" << node.kind << ")\nInference failed: " << failure.message;
  for (size_t i = 0; i < failure.inputs.size(); ++i) {
    const auto                 &input = failure.inputs[i];
    const holoflow::core::TDesc contiguous{input.shape, input.dtype, input.mem_loc, input.offset};
    label << "\nInput " << i << ": shape=" << nlohmann::json(input.shape)
          << ", dtype=" << holoflow::core::to_string(input.dtype)
          << ", memory=" << holoflow::core::to_string(input.mem_loc)
          << "\n  byte strides=" << nlohmann::json(input.strides)
          << ", contiguous byte strides=" << nlohmann::json(contiguous.strides)
          << ", offset=" << input.offset;
  }

  auto       dot = holoflow::core::to_dot(g_, prefs);
  const auto end = dot.rfind('}');
  if (end == std::string::npos) {
    return {};
  }

  std::ostringstream annotation;
  annotation << "  graph [label=\"Graph construction failed (partial graph)\", labelloc=t];\n"
             << "  v" << failure.vertex << " [label=" << nlohmann::json(label.str()).dump()
             << ", style=\"filled,bold\", fillcolor=\"#ffe1e1\", color=\"#b00020\", "
                "penwidth=2];\n";
  dot.insert(end, annotation.str());
  return dot;
}

} // namespace holovibes::pipeline
