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

#include <QCheckBox>
#include <QCloseEvent>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QLabel>
#include <QLineEdit>
#include <QMainWindow>
#include <QProgressBar>
#include <QPushButton>
#include <QSlider>
#include <QSpinBox>
#include <QToolButton>
#include <QUrl>
#include <QWidget>
#include <cstddef>
#include <optional>

#include "pipeline/cut_geometry.hh"
#include "pipeline/manager.hh"
#include "pipeline/settings.hh"
#include "pipeline/validation.hh"
#include "ui/recording_updates.hh"
#include "ui/settings_file_service.hh"
#include "ui/source_info_reader.hh"
#include "ui/widgets/export_widget.hh"
#include "ui/widgets/image_rendering_widget.hh"
#include "ui/widgets/import_widget.hh"
#include "ui/widgets/pipeline_queues_widget.hh"
#include "ui/widgets/record_monitor_widget.hh"
#include "ui/widgets/system_monitor_widget.hh"
#include "ui/widgets/view_widget.hh"

class QSplitter;

namespace holovibes::ui {

class ZernikeHistoryWidget;
class SelectedWidgetSettingsPanel;
class VisualizationWorkspace;
class ControlsPanel;
class UpdateChecker;
class GraphVisualizerWidget;

class MainWindow : public QMainWindow {
  Q_OBJECT
public:
  explicit MainWindow(QWidget *parent = nullptr);
  ~MainWindow() override = default;

protected:
  void closeEvent(QCloseEvent *event) override;

private slots:
  void on_import_start_clicked();
  void on_import_stop_clicked();
  void on_metrics_updated(double input_fps, double output_fps, double oldest_ms, double newest_ms);
  void on_memory_metrics_updated(qulonglong used_vram, qulonglong total_vram, qulonglong used_ram,
                                 qulonglong total_ram);
  void update_queue_memory_estimate();
  void on_export_record_clicked();
  void on_export_stop_clicked();
  void on_raw_record_started_success();
  void on_raw_record_started_failure(const QString &error);
  void on_raw_record_stopped_success();
  void on_raw_record_stopped_failure(const QString &error, std::optional<size_t> id);

private:
  void show_pipeline_error_popup(const QString &message);
  void on_start_pipeline_success();
  void on_start_pipeline_failure(const QString &error);
  void on_stop_pipeline_success();
  void on_stop_pipeline_failure(const QString &error);
  void on_resume_pipeline_success();
  void on_resume_pipeline_failure(const QString &error);
  void on_update_pipeline_success();
  void on_update_pipeline_failure(const QString &error);

  void on_update_record(size_t id, size_t frame_recorded, size_t writing_speed,
                        size_t elapsed_time);
  void on_update_acquisition(size_t id, size_t frame_acquired);
  void on_raw_record_flushing_finished(size_t id);

  bool validate_inputs(bool show_source_error = false);
  void log_input_frame_size_once(const std::filesystem::path &path, size_t width, size_t height);
  pipeline::ValidationContext build_validation_context(const pipeline::Settings &settings) const;
  void                        setup_validation_connections();
  void                        setup_update_connections();
  void                        update_if_running();
  void                        submit_pipeline_settings();
  bool                        optical_settings_pending() const;
  void                        apply_pending_updates();
  void                        apply_focus();
  void                        recording_file_path_changed();
  int                         estimate_pipeline_start_duration();

  QSize              guess_source_dims();
  QSize              processed_display_dims(QSize source_dims) const;
  pipeline::Settings get_pipeline_settings();
  void               set_pipeline_settings(const pipeline::Settings &s);

  void setup_main_layout();
  void initialize_display_widgets();
  void initialize_pipeline_manager();
  void connect_manager_signals();
  void connect_import_controls();
  void connect_export_controls();
  void configure_window();
  void check_for_updates();
  void show_fft_frequency_tool();
  void show_preferences();
  void reload_settings_file();
  void save_settings_file();
  void load_settings_file();
  bool load_settings_file_from_path(const QString &path, bool show_error);
  void show_pipeline_graph();
  void open_dot_file();

  void    refresh_visualization_availability();
  void    select_configurable_widget(ZernikeHistoryWidget *widget);
  void    on_selected_visualization_changed(const QString &visualization_id);
  void    reset_pipeline_ui_after_stop();
  void    reset_recording_state();
  void    configure_unsupported_features();
  void    save_persistent_state(bool           controls_only = false,
                                const QString &group         = QStringLiteral("ui/current"));
  void    restore_persistent_state(bool controls_only = false);
  QString recording_file_name(int acquisition_id) const;
  void    update_recording_path_preview();
  void    update_processed_recording_frame_count();
  bool    can_pause() const;
  void    refresh_command_bar();
  void    set_status_label(QLabel *label, const QString &text, const char *tone);

  // 3D cut navigation
  /// Take the cut volume extents from the running pipeline's settings and processed dims.
  void refresh_cut_geometry(const pipeline::Settings &settings, QSize processed_dims);
  /// Centre the View bands on the clicked normalized positions; absent axes keep their band.
  void move_cut_slices(std::optional<double> x, std::optional<double> y, std::optional<double> z);
  /// Grow (positive) or shrink the X and Y bands, or the Z band, by `steps` planes.
  void resize_cut_slices(bool xy, int steps);
  void clear_cut_geometry();
  void refresh_cut_guides();

  std::filesystem::path makeRecordingPath(const QString &userText);
  QStringList           load_available_camera_configs();
  std::string           get_selected_camera_config_path();

private:
  mutable SourceInfoCache      source_info_cache_;
  ImportWidget                *import_widget_;
  ExportWidget                *export_widget_;
  ImageRenderingWidget        *render_widget_;
  PipelineQueuesWidget        *pipeline_queues_widget_;
  ViewWidget                  *view_widget_;
  SystemMonitorWidget         *monitor_widget_;
  RecordMonitorWidget         *record_widget_;
  SelectedWidgetSettingsPanel *selected_widget_settings_panel_;

  // Current state
  bool                  update_in_progress_ = false;
  bool                  loading_holofile_   = false;
  std::filesystem::path logged_input_path_;
  bool                  pending_import_update_           = false;
  bool                  pipeline_running_                = false;
  bool                  pipeline_paused_                 = false;
  bool                  pause_requested_                 = false;
  bool                  resume_in_progress_              = false;
  bool                  paused_settings_dirty_           = false;
  bool                  export_in_progress_              = false;
  bool                  geometry_restored_               = false;
  bool                  dump_runtime_failure_graphs_     = false;
  bool                  failure_graph_available_         = false;
  double                last_input_fps_                  = 0.0;
  ArrayProcessingOptions array_options_{pipeline::Settings{}};
  double                 signal_plot_time_window_seconds_ = 8.0;
  QString               session_date_;
  int                   next_acquisition_id_ = 1;
  std::optional<int>    pending_recording_acquisition_id_;
  RecordingUpdates      recording_updates_;

  std::optional<int> submitted_fps_limit_;

  // 3D cut navigation: set while a running pipeline computes the cuts.
  bool                                 cut_update_pending_ = false;
  std::optional<pipeline::CutGeometry> cut_geometry_;
  /// Settings last sent to the Manager, to tell cut-only updates from the others.
  std::optional<pipeline::Settings> applied_settings_;

  // Workers
  pipeline::Manager *pipeline_manager_        = nullptr;
  QThread           *pipeline_manager_thread_ = nullptr;

  // Display widgets
  TensorDisplayWidget  *xy_processed_widget_;
  TensorDisplayWidget  *xz_processed_widget_;
  TensorDisplayWidget  *yz_processed_widget_;
  TensorDisplayWidget  *xy_raw_widget_;
  TensorDisplayWidget  *raw_spectrum_widget_;
  TensorDisplayWidget  *processed_spectrum_widget_;
  TensorDisplayWidget  *shack_hartmann_widget_;
  TensorDisplayWidget  *shack_hartmann_xcorr_widget_;
  TensorDisplayWidget  *registration_xcorr_widget_;
  TensorDisplayWidget  *zernike_phase_widget_;
  ZernikeHistoryWidget *zernike_history_widget_;
  // Application columns and central visualization workspace
  QPushButton            *start_command_button_       = nullptr;
  QPushButton            *stop_command_button_        = nullptr;
  QPushButton            *record_command_button_      = nullptr;
  QPushButton            *stop_record_command_button_ = nullptr;
  QPushButton            *reload_settings_button_     = nullptr;
  QLabel                 *pipeline_status_label_      = nullptr;
  QLabel                 *source_status_label_        = nullptr;
  QLabel                 *view_status_label_          = nullptr;
  QLabel                 *fps_status_label_           = nullptr;
  QLabel                 *recording_status_label_     = nullptr;
  VisualizationWorkspace *display_workspace_          = nullptr;
  ControlsPanel          *controls_panel_             = nullptr;
  QSplitter              *controls_splitter_          = nullptr;
  QWidget                *right_sidebar_              = nullptr;
  bool                    splitter_manually_resized_  = false;
  QToolButton            *update_indicator_           = nullptr;
  UpdateChecker          *update_checker_             = nullptr;
  GraphVisualizerWidget  *graph_visualizer_widget_    = nullptr;
  QUrl                    available_update_url_;
};

} // namespace holovibes::ui
