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

#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <spdlog/fmt/fmt.h>
#include <string>
#include <string_view>
#include <vector>

#include "holoflow/runtime/graph_exec_types.hh"
#include "holoflow_event/router.hh"

namespace holoflow::runtime {

struct NodeMetrics {
  double   average_duration_ms                = 0.0;
  double   runs_per_second                    = 0.0;
  double   host_throughput_bytes_per_second   = 0.0;
  double   device_throughput_bytes_per_second = 0.0;
  uint64_t sample_count                       = 0;
  bool     individual_timing_available        = true;
};

class Scheduler {
public:
  enum class FailurePolicy { Abort, Capture };
  /// Called once before a fatal runtime abort, while the compiled graph is still available.
  using FailureCallback = std::function<void(
      std::string_view thread_name, std::string_view node_name, std::string_view error_message)>;

  Scheduler(const GraphPlan &graph, const std::vector<Section> &sections, ExecResouces &res,
            std::chrono::milliseconds metrics_interval = std::chrono::milliseconds{1000});
  Scheduler(const GraphPlan &graph, const std::vector<Section> &sections, ExecResouces &res,
            std::chrono::milliseconds metrics_interval, FailureCallback failure_callback,
            FailurePolicy failure_policy = FailurePolicy::Abort);

  /// Report a captured worker failure on the calling thread. Does not join workers.
  void rethrow_failure() const;

  /// Publish validated scalar edits. A batch is applied atomically or rejected in full.
  [[nodiscard]] bool has_parameter(std::string_view key) const noexcept;
  void               set_parameter(std::string_view key, const nlohmann::json &value);
  void               set_parameters(const nlohmann::json &values);

  ~Scheduler();

  void set_metrics_interval(std::chrono::milliseconds interval);
  [[nodiscard]] std::map<std::string, NodeMetrics> metrics() const;
  /// Cumulative successful emissions, independent of interval metrics; timestamps in seconds.
  [[nodiscard]] nlohmann::json progress() const;
  /// Register before start. Barrier observers run only after the section synchronizes.
  void observe_sync_node(GraphPlan::vertex_descriptor node, bool after_barrier,
                         std::function<void(std::chrono::steady_clock::time_point)> observer);
  /// Host submission timing/counts for section graph launches, not GPU execution duration.
  [[nodiscard]] std::map<std::string, NodeMetrics> section_graph_metrics() const;
  [[nodiscard]] nlohmann::json                     section_graph_diagnostics() const;

  void start();
  /// Call task pause callbacks, then suspend with acquired buffers and completed operations
  /// retained for start().
  void request_pause();
  void request_stop();
  void wait();

  /// True only after every finite execution section has drained successfully.
  bool completed() const;
  bool is_running() const;
  bool stop_requested() const;

  /// Returns the node currently executing on the calling scheduler thread.
  /// The view remains valid while the compiled graph is alive.
  [[nodiscard]] std::string_view current_node_name() const noexcept;

  [[nodiscard]] bool ui_try_send(const std::string &node_id, nlohmann::json &&data) noexcept;

  [[nodiscard]] std::optional<holoflow_event::Event> ui_try_receive() noexcept;

  Scheduler(const Scheduler &)            = delete;
  Scheduler &operator=(const Scheduler &) = delete;
  Scheduler(Scheduler &&)                 = delete;
  Scheduler &operator=(Scheduler &&)      = delete;

  /// run cancel callback of a sync node
  /// @warning This function must be called after having cancelled the node
  void cancel_sync(GraphPlan::vertex_descriptor v);

  /// run cancel callback of a async producer | consumer
  /// @warning This function must be called after having cancelled the node
  void cancel_async(GraphPlan::vertex_descriptor v);

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace holoflow::runtime

template <> struct fmt::formatter<holoflow::runtime::NodeMetrics> {
  constexpr auto parse(format_parse_context &ctx) { return ctx.begin(); }

  template <typename FormatContext>
  auto format(const holoflow::runtime::NodeMetrics &m, FormatContext &ctx) const {
    if (!m.individual_timing_available) {
      return fmt::format_to(ctx.out(),
                            "{{avg: n/a (section graph), rps: {:.3f}, host: {:.3f} B/s, device: "
                            "{:.3f} B/s, samples: {}}}",
                            m.runs_per_second, m.host_throughput_bytes_per_second,
                            m.device_throughput_bytes_per_second, m.sample_count);
    }
    return fmt::format_to(
        ctx.out(),
        "{{avg: {:.3f} ms, rps: {:.3f}, host: {:.3f} B/s, device: {:.3f} B/s, samples: {}}}",
        m.average_duration_ms, m.runs_per_second, m.host_throughput_bytes_per_second,
        m.device_throughput_bytes_per_second, m.sample_count);
  }
};
