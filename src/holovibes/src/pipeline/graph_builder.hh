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

#pragma once

#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "holoflow/core/graph_spec.hh"
#include "holoflow/runtime/graph_display.hh"

namespace holoflow::core {
class Registry;
}

namespace holovibes::pipeline {

struct Settings;

// The two explicit study arms override automatic application selection.
enum class MomentsImplementation { task, numpy, automatic };

/// Node of the 3D cuts: it takes "set_cut_ranges" events, so the X, Y and Z bands move live.
inline constexpr const char *kCutsNodeName = "cuts";

// GraphBuilder defines the holographic computation pipeline.
//
// It translates a Settings snapshot into a GraphSpec by wiring together the acquisition,
// preprocessing, time-frequency analysis, spatial propagation, and display stages.
class GraphBuilder {
public:
  GraphBuilder(const Settings &settings, holoflow::core::Registry &registry);
  GraphBuilder(const Settings &settings, holoflow::core::Registry &registry,
               MomentsImplementation moments);
  ~GraphBuilder();

  GraphBuilder(GraphBuilder &&) noexcept;
  GraphBuilder &operator=(GraphBuilder &&) noexcept;

  GraphBuilder(const GraphBuilder &)            = delete;
  GraphBuilder &operator=(const GraphBuilder &) = delete;

  holoflow::core::GraphSpec build();
  [[nodiscard]] const std::map<size_t, std::string> &stage_labels() const;
  [[nodiscard]] std::size_t frame_bytes() const noexcept;
  [[nodiscard]] std::size_t effective_source_batch() const noexcept;

  /// Return the partial graph when a task rejects its input during graph construction.
  [[nodiscard]] std::string
  failure_graph_dot(const holoflow::core::GraphSpecDumpPreferences &prefs) const;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace holovibes::pipeline
