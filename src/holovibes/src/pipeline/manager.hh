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

#include <QObject>
#include <QStringList>
#include <atomic>
#include <concepts>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>

#include "holoflow/core/graph_spec.hh"
#include "holoflow/core/registry.hh"
#include "holoflow/runtime/compiler.hh"
#include "holoflow/runtime/graph_display.hh"
#include "holoflow/runtime/graph_exec.hh"
#include "pipeline/settings.hh"

namespace holoflow::runtime {
class LatencyMeasurement;
class ThroughputTask;
} // namespace holoflow::runtime

namespace holovibes::ui {
class AutoFocusWidget;
class TensorDisplayWidget;
class ZernikeHistoryWidget;
struct SignalHistoryDispatcherProvider;
} // namespace holovibes::ui

class QTimer;

namespace holovibes::pipeline {

/// @brief Manages the lifecycle, execution, and updating of the Holoflow pipeline.
class Manager : public QObject {
  Q_OBJECT

public:
  Manager(ui::AutoFocusWidget *autofocus_widget, ui::TensorDisplayWidget *xy_processed_widget,
          ui::TensorDisplayWidget *xz_processed_widget,
          ui::TensorDisplayWidget *yz_processed_widget, ui::TensorDisplayWidget *xy_raw_widget,
          ui::TensorDisplayWidget  *raw_spectrum_widget,
          ui::TensorDisplayWidget  *processed_spectrum_widget,
          ui::TensorDisplayWidget  *shack_hartmann_widget,
          ui::TensorDisplayWidget  *shack_hartmann_xcorr_widget,
          ui::TensorDisplayWidget  *registration_xcorr_widget,
          ui::TensorDisplayWidget  *zernike_phase_widget,
          ui::ZernikeHistoryWidget *zernike_history_widget);

  ~Manager() override;

  /// @brief Compiles and starts the pipeline graph.
  void start_pipeline();

  /// @brief Requests a stop and waits for the pipeline to halt cleanly.
  void stop_pipeline();

  /// @brief Requests a pause and waits for the pipeline to halt cleanly.
  void pause_pipeline();

  /// @brief Restarts execution from the retained compiled graph and task state.
  void resume_pipeline(std::optional<float> focus = std::nullopt);

  /// @brief Updates settings and dynamically rebuilds/restarts the pipeline if currently running.
  void update_pipeline(const Settings &settings);

  /// @brief Sends an event to the pipeline to start writing raw data to disk.
  void start_raw_record(std::filesystem::path record_path);

  /// @brief Sends an event to the pipeline to stop writing raw data.
  void stop_raw_record();

  using GraphSpecDumpPreferences     = holoflow::core::GraphSpecDumpPreferences;
  using GraphCompiledDumpPreferences = holoflow::runtime::GraphCompiledDumpPreferences;

  /// @brief Returns the current graph spec dump preferences
  const GraphSpecDumpPreferences &get_graph_spec_dump_preferences() const {
    return graph_spec_dump_prefs_;
  }
  void update_graph_spec_dump_preferences(const GraphSpecDumpPreferences &prefs);

  const GraphCompiledDumpPreferences &get_graph_compiled_dump_preferences() const {
    return graph_compiled_dump_prefs_;
  }
  void update_graph_compiled_dump_preferences(const GraphCompiledDumpPreferences &prefs);

  /// @brief Returns whether failure diagnostics should be captured at runtime.
  bool dump_runtime_failure_graphs() const noexcept { return dump_runtime_failure_graphs_; }

  /// @brief Enables or disables runtime failure diagnostics.
  void set_dump_runtime_failure_graphs(bool enabled) noexcept {
    dump_runtime_failure_graphs_ = enabled;
  }

  /// @brief Emits Graphviz DOT for the current compiled pipeline graph.
  void request_compiled_graph_visualization();

  void update_recording_path(const std::string &new_path);

  /// @brief Moves the 3D cut bands of the running graph without rebuilding it.
  ///
  /// Only valid when `settings` differs from the running ones by its cut ranges and the 3D cuts
  /// are open. Falls back to update_pipeline() when the graph cannot take the new bands.
  void update_cut_ranges(const Settings &settings);

  /// @brief Updates propagation distance without rebuilding the running pipeline.
  void update_focus(float z);

signals:
  // Lifecycle signals
  void start_pipeline_success();
  void start_pipeline_failure(const QString &error);
  void stop_pipeline_success();
  void stop_pipeline_failure(const QString &error);
  void resume_pipeline_success();
  void resume_requires_rebuild();
  void focus_rejected(float requested, float accepted);
  void resume_pipeline_failure(const QString &error);
  void update_pipeline_success();
  void update_pipeline_failure(const QString &error);

  // Metric signals
  // A negative latency indicates there were no matched outputs this interval.
  void metrics_updated(double input_fps, double output_fps, double oldest_ms, double newest_ms);
  void memory_metrics_updated(qulonglong used_vram, qulonglong total_vram, qulonglong used_ram,
                              qulonglong total_ram);

  // Recording signals
  void raw_record_started_success();
  void raw_record_started_failure(const QString &error);
  void raw_record_stopped_success();
  void raw_record_stopped_failure(const QString &error, std::optional<size_t> id);

  // record monitor signals
  void update_record(size_t id, size_t recorded_frames, size_t writing_speed, size_t elapsed_time);
  void update_acquisition(size_t id, size_t acquired_frames);
  void raw_record_flushing_finished(size_t id);

  // Graph visualization signals
  void graph_visualization_ready(const QString &dot);
  void failure_graph_ready(const QString &dot);
  void graph_visualization_failed(const QString &error);

private:
  using V = holoflow::core::GraphSpec::vertex_descriptor;

  // --- Initialization Helpers ---
  void register_components();

  // --- Polling Helpers ---
  void start_metrics_updates();
  void stop_metrics_updates();
  void poll_metrics();

  void start_event_polling();
  void stop_event_polling();
  void poll_events();

  // --- Graph Management ---
  void build_and_run(bool reuse_file_graph = false);
  void run_compiled_graph();
  void build_graph_spec(const std::filesystem::path &log_dir, std::map<size_t, std::string> &labels);
  void reset_graph_spec();
  void guess_optimizations();
  void guess_source_dims();
  void configure_zernike_history(bool start_run);
  void resume_zernike_history();
  void stop_zernike_history(bool cancel_run = false);

  // --- Logging Helpers ---
  void dump_graph_logs(const std::filesystem::path &log_dir);

#if defined(_WIN32)
  void install_windows_crash_handler();
  void uninstall_windows_crash_handler();
  void dump_windows_crash_graph(unsigned long exception_code) noexcept;
#endif

  const std::string &get_record_node_name();

  /// Stop the running live graph and its polling; the compiled graph is kept for a resume.
  void stop_live_pipeline();

  // --- UI Elements ---
  ui::AutoFocusWidget                                 *autofocus_widget_;
  ui::TensorDisplayWidget                             *xy_processed_widget_;
  ui::TensorDisplayWidget                             *xz_processed_widget_;
  ui::TensorDisplayWidget                             *yz_processed_widget_;
  ui::TensorDisplayWidget                             *xy_raw_widget_;
  ui::TensorDisplayWidget                             *raw_spectrum_widget_;
  ui::TensorDisplayWidget                             *processed_spectrum_widget_;
  ui::TensorDisplayWidget                             *shack_hartmann_widget_;
  ui::TensorDisplayWidget                             *shack_hartmann_xcorr_widget_;
  ui::TensorDisplayWidget                             *registration_xcorr_widget_;
  ui::TensorDisplayWidget                             *zernike_phase_widget_;
  ui::ZernikeHistoryWidget                            *zernike_history_widget_;
  std::shared_ptr<ui::SignalHistoryDispatcherProvider> history_dispatchers_;

  // --- State & Configuration ---
  Settings    s_;
  std::size_t planned_frame_bytes_    = 0;
  std::size_t effective_source_batch_ = 1;
  std::size_t planned_source_batch_   = 1;
  int         src_width_              = 0;
  int         src_height_             = 0;

  GraphSpecDumpPreferences     graph_spec_dump_prefs_     = {};
  GraphCompiledDumpPreferences graph_compiled_dump_prefs_ = {};
  std::filesystem::path        log_root_;

  /// @brief Enables the main branch's pipeline debug dumps and compiler tracing.
  bool dump_debug_graphs_ = true;

  /// @brief Toggles compiler/runtime failure diagnostics (.dot and tracing) to disk.
  bool dump_runtime_failure_graphs_ = false;

  /// @brief Mutex to protect state shared between the main UI thread and pipeline callbacks.
  std::mutex mtx_;
  bool       settings_dirty_       = false;
  bool       raw_recording_active_ = false;

  // Optimizations
  bool opti_cpu_stride_ = false;
  bool opti_gpu_stride_ = false;

  // --- Holoflow Core Components ---
  holoflow::core::Registry                                   registry_;
  holoflow::core::GraphSpec                                  spec_;
  std::unique_ptr<holoflow::runtime::CompilerOutput>         compiler_output_;
  std::map<std::string, holoflow::runtime::ThroughputTask *> probes_;
  std::shared_ptr<holoflow::runtime::LatencyMeasurement>     latency_;
  std::unique_ptr<holoflow::runtime::Scheduler>              scheduler_;

  // Timers for regular UI updates
  QTimer *metrics_timer_ = nullptr;
  QTimer *events_timer_  = nullptr;
};

} // namespace holovibes::pipeline
