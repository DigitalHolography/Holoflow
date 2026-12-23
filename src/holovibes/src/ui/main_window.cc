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

#include "ui/main_window.hh"
#include "ui/pipeline_queue_estimator.hh"

#include <QAction>
#include <QCheckBox>
#include <QCloseEvent>
#include <QComboBox>
#include <QCoreApplication>
#include <QDateTime>
#include <QDesktopServices>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDir>
#include <QDirIterator>
#include <QDoubleSpinBox>
#include <QEvent>
#include <QFile>
#include <QFileDialog>
#include <QFileInfoList>
#include <QFormLayout>
#include <QFrame>
#include <QFutureWatcher>
#include <QHBoxLayout>
#include <QKeyEvent>
#include <QKeySequence>
#include <QLabel>
#include <QLineEdit>
#include <QMenu>
#include <QMenuBar>
#include <QMessageBox>
#include <QProgressBar>
#include <QPushButton>
#include <QScopedValueRollback>
#include <QSettings>
#include <QSignalBlocker>
#include <QSizePolicy>
#include <QSlider>
#include <QSpinBox>
#include <QSplitter>
#include <QStandardPaths>
#include <QStringList>
#include <QStyle>
#include <QThread>
#include <QTimer>
#include <QToolButton>
#include <QVBoxLayout>
#include <QWidgetAction>
#include <QtConcurrent>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <cuda_runtime.h>
#include <windows.h>

#include "bug.hh"
#include "holocam/camera_info.hh"
#include "holofile/holofile.hh"
#include "logger.hh"
#include "settings_loader.hh"
#include "ui/controls_panel.hh"
#include "ui/graph_visualizer_widget.hh"
#include "ui/preferences_dialog.hh"
#include "ui/recording_name.hh"
#include "ui/settings_file_service.hh"
#include "ui/settings_file_ui_state.hh"
#include "ui/source_info_reader.hh"
#include "ui/update_checker.hh"
#include "ui/validation_presenter.hh"
#include "ui/visualization_workspace.hh"
#include "ui/widgets/selected_widget_settings_panel.hh"
#include "ui/widgets/tensor_display_widget.hh"
#include "ui/widgets/zernike_history_widget.hh"

namespace {

constexpr int   kLargeSpinMax                = 1024 * 1024;
constexpr int   kTopBarHeight                = 30;
constexpr auto  kDefaultSamplingFrequency    = 37'000.0;
constexpr int   kDefaultTimeAccumulation     = 4;
constexpr float kPctClipLowerPercent         = 0.02f;
constexpr float kPctClipUpperPercent         = 99.98f;
constexpr auto  kKeepCurrentConfigKey        = "preferences/always_keep_current_config";
constexpr auto  kSaveControlsLayoutKey       = "preferences/save_controls_layout_on_exit";
constexpr auto  kAutoProcessedRecordCountKey = "preferences/auto_processed_record_count";
constexpr auto  kFocusSliderMinKey           = "preferences/image_rendering/focus_slider_min";
constexpr auto  kFocusSliderMaxKey           = "preferences/image_rendering/focus_slider_max";
constexpr int   kDefaultFocusSliderMin       = 1;
constexpr int   kDefaultFocusSliderMax       = 1000;
constexpr auto  kLastSettingsFileKey         = "settings/last_file";
constexpr auto  kLastLoadedSettingsFileKey   = "settings/last_loaded_file";
constexpr auto  kCurrentUiGroup              = "ui/current";
constexpr auto  kDefaultUiGroup              = "ui/defaults";

QString settings_directory() {
  return QDir(QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation))
      .filePath(QCoreApplication::applicationVersion() + QStringLiteral("/saved_settings"));
}

void install_default_presets() {

  using namespace holovibes;
  const QString preset_directory = settings_directory();
  if (!QDir().mkpath(preset_directory)) {
    logger()->warn("Could not create default preset directory '{}'",
                   preset_directory.toStdString());
    return;
  }

  const QString resource_directory = QStringLiteral(":/resources/holovibes/pipeline_presets");
  QDirIterator  presets(resource_directory, QDir::Files);
  while (presets.hasNext()) {
    const QString source_path = presets.next();
    const QString target_path = QDir(preset_directory).filePath(QFileInfo(source_path).fileName());
    if (QFileInfo::exists(target_path)) {
      logger()->info("Skipping existing default preset '{}'", target_path.toStdString());
      continue;
    }
    if (!QFile::copy(source_path, target_path)) {
      logger()->warn("Could not install default preset '{}'", target_path.toStdString());
      continue;
    }

    if (!QFile::setPermissions(target_path,
                               QFile::permissions(target_path) | QFileDevice::WriteOwner)) {
      logger()->warn("Could not make default preset writable '{}'", target_path.toStdString());
    }
    logger()->info("Installed default preset '{}'", target_path.toStdString());
  }
}

QSpinBox *create_spin_box(QWidget *parent, int minimum, int maximum, int value) {
  auto *spin_box = new QSpinBox(parent);
  spin_box->setRange(minimum, maximum);
  spin_box->setValue(value);
  return spin_box;
}

QDoubleSpinBox *create_double_spin_box(QWidget *parent, double minimum, double maximum, double step,
                                       double value, int decimals = 2) {
  auto *spin_box = new QDoubleSpinBox(parent);
  spin_box->setDecimals(decimals);
  spin_box->setRange(minimum, maximum);
  spin_box->setSingleStep(step);
  spin_box->setValue(value);
  return spin_box;
}

QComboBox *create_combo_box(QWidget *parent, const QStringList &items) {
  auto *combo_box = new QComboBox(parent);
  combo_box->addItems(items);
  return combo_box;
}

QLabel *create_result_label(QWidget *parent) {
  auto *label = new QLabel("-", parent);
  label->setTextInteractionFlags(Qt::TextSelectableByMouse);
  return label;
}

QString format_decimal(double value, int decimals = 6) {
  QString text = QString::number(value, 'f', decimals);
  while (text.contains('.') && text.endsWith('0')) {
    text.chop(1);
  }
  if (text.endsWith('.')) {
    text.chop(1);
  }
  return text;
}

void restore_combo_text(QSettings &settings, const char *key, QComboBox *combo_box) {
  const QString text = settings.value(key).toString();
  if (text.isEmpty()) {
    return;
  }

  int index = combo_box->findText(text);
  if (index < 0)
    index = combo_box->findData(text);
  if (index >= 0) {
    combo_box->setCurrentIndex(index);
  }
}

class FftFrequencyToolDialog : public QDialog {
public:
  using ApplyHandler = std::function<void(int, int)>;

  FftFrequencyToolDialog(double sampling_frequency_hz, int window_size, double start_frequency_hz,
                         double end_frequency_hz, const QString &time_transform,
                         ApplyHandler apply_handler, QWidget *parent)
      : QDialog(parent), apply_handler_(std::move(apply_handler)) {
    setWindowTitle(tr("FFT Frequency Range to Bins"));
    setMinimumWidth(420);

    auto *dialog_layout = new QVBoxLayout(this);

    auto *input_form = new QFormLayout();
    input_form->setFieldGrowthPolicy(QFormLayout::ExpandingFieldsGrow);

    sampling_frequency_spin_ =
        create_double_spin_box(this, 0.000001, 1.0e12, 100.0, sampling_frequency_hz, 6);
    sampling_frequency_spin_->setSuffix(" Hz");

    sampling_frequency_spin_->setToolTip(tr("The sampling frequency of the input signal. This is "
                                            "always set to the input sampling frequency."));
    sampling_frequency_spin_->setEnabled(false);

    input_form->addRow(tr("Sampling frequency"), sampling_frequency_spin_);

    window_size_spin_ = create_spin_box(this, 1, std::numeric_limits<int>::max(), window_size);
    input_form->addRow(tr("Window size"), window_size_spin_);
    window_size_spin_->setToolTip(
        tr("The number of samples in the FFT window. This is always set to the "
           "time window."));
    window_size_spin_->setEnabled(false);

    // Keep at least one decimal place finer than a bin so reopening the
    // tool and applying unchanged endpoints preserves the selected band.
    const double spacing = sampling_frequency_spin_->value() / window_size_spin_->value();
    const int decimals = std::max(2, 1 - static_cast<int>(std::floor(std::log10(spacing))));
    start_frequency_spin_ =
        create_double_spin_box(this, -1.0e12, 1.0e12, 1.0, start_frequency_hz, decimals);
    start_frequency_spin_->setSuffix(" Hz");
    input_form->addRow(tr("F0"), start_frequency_spin_);

    end_frequency_spin_ =
        create_double_spin_box(this, -1.0e12, 1.0e12, 1.0, end_frequency_hz, decimals);
    end_frequency_spin_->setSuffix(" Hz");
    input_form->addRow(tr("F1"), end_frequency_spin_);

    transform_combo_ = create_combo_box(this, QStringList{"RFFT", "FFT"});
    if (time_transform == "FFT") {
      transform_combo_->setCurrentText("FFT");
    }
    // Applying a bin range never changes the active transform.
    transform_combo_->setEnabled(time_transform != "FFT" && time_transform != "RFFT");
    input_form->addRow(tr("Transform"), transform_combo_);

    dialog_layout->addLayout(input_form);

    auto *result_form = new QFormLayout();
    result_form->setFieldGrowthPolicy(QFormLayout::ExpandingFieldsGrow);

    bin_spacing_value_     = create_result_label(this);
    fractional_bin_value_  = create_result_label(this);
    pipeline_start_value_  = create_result_label(this);
    pipeline_width_value_  = create_result_label(this);
    pipeline_end_value_    = create_result_label(this);
    full_fft_bin_value_    = create_result_label(this);
    bin_frequency_value_   = create_result_label(this);
    frequency_error_value_ = create_result_label(this);

    result_form->addRow(tr("Bin spacing"), bin_spacing_value_);
    result_form->addRow(tr("Fractional bins"), fractional_bin_value_);
    result_form->addRow(tr("Pipeline Z start"), pipeline_start_value_);
    result_form->addRow(tr("Pipeline Z width"), pipeline_width_value_);
    result_form->addRow(tr("Pipeline Z end"), pipeline_end_value_);
    result_form->addRow(tr("Full FFT bins"), full_fft_bin_value_);
    result_form->addRow(tr("Selected frequency range"), bin_frequency_value_);
    result_form->addRow(tr("Endpoint error"), frequency_error_value_);
    dialog_layout->addLayout(result_form);

    message_label_ = new QLabel(this);
    message_label_->setWordWrap(true);
    dialog_layout->addWidget(message_label_);

    auto_apply_check_ = new QCheckBox(tr("Auto write Z range to settings"), this);
    auto_apply_check_->setToolTip(
        tr("When enabled, valid calculator results are written to View Z and Width immediately."));
    dialog_layout->addWidget(auto_apply_check_);

    auto *button_box = new QDialogButtonBox(QDialogButtonBox::Close, this);
    apply_button_    = button_box->addButton(tr("Set Z Range"), QDialogButtonBox::ActionRole);
    apply_button_->setToolTip(tr("Writes the calculated Z start and width to the View settings."));
    dialog_layout->addWidget(button_box);

    connect(sampling_frequency_spin_, qOverload<double>(&QDoubleSpinBox::valueChanged), this,
            [this](double) { update_result(); });
    connect(window_size_spin_, qOverload<int>(&QSpinBox::valueChanged), this,
            [this](int) { update_result(); });
    connect(start_frequency_spin_, qOverload<double>(&QDoubleSpinBox::valueChanged), this,
            [this](double) { update_result(); });
    connect(end_frequency_spin_, qOverload<double>(&QDoubleSpinBox::valueChanged), this,
            [this](double) { update_result(); });
    connect(transform_combo_, qOverload<int>(&QComboBox::currentIndexChanged), this,
            [this](int) { update_result(); });
    connect(auto_apply_check_, &QCheckBox::toggled, this, [this](bool checked) {
      if (checked && result_valid_) {
        apply_result();
      }
    });
    connect(apply_button_, &QPushButton::clicked, this, [this]() { apply_result(); });
    connect(button_box, &QDialogButtonBox::rejected, this, &QDialog::reject);

    update_result();
  }

private:
  bool is_fft_transform() const { return transform_combo_->currentText() == "FFT"; }

  void apply_result() {
    if (result_valid_ && apply_handler_) {
      apply_handler_(pipeline_bin_start_, pipeline_bin_width_);
    }
  }

  void update_result() {
    const double sampling_frequency_hz = sampling_frequency_spin_->value();
    const int    window_size           = window_size_spin_->value();
    const double start_frequency_hz    = start_frequency_spin_->value();
    const double end_frequency_hz      = end_frequency_spin_->value();
    const double bin_spacing_hz        = sampling_frequency_hz / window_size;
    const double nyquist_hz            = sampling_frequency_hz / 2.0;
    const double range_start_hz =
        std::min(std::abs(start_frequency_hz), std::abs(end_frequency_hz));
    const double range_end_hz = std::max(std::abs(start_frequency_hz), std::abs(end_frequency_hz));
    const bool fft_transform = is_fft_transform();
    using holovibes::pipeline::TimeMethod;
    const int max_pipeline_end = holovibes::pipeline::time_band_end(
        fft_transform ? TimeMethod::FFT : TimeMethod::RFFT, window_size);

    // RFFT's last coefficient is selectable, so its exclusive upper
    // endpoint can be one bin above the Nyquist frequency.
    const double upper_hz = fft_transform ? nyquist_hz : max_pipeline_end * bin_spacing_hz;
    const int decimals = end_frequency_spin_->decimals();
    const auto format_frequency = [decimals](double value) {
      return QString("%1 Hz").arg(format_decimal(value, std::max(3, decimals)));
    };
    // Allow half a displayed unit plus one rounding step in binary.
    const auto rounded_limit = [half_unit = 0.5 * std::pow(10., -decimals)](double limit) {
      return std::nextafter(limit + half_unit, std::numeric_limits<double>::infinity());
    };
    const bool endpoints_in_range = range_start_hz <= rounded_limit(nyquist_hz) &&
                                    range_end_hz <= rounded_limit(upper_hz);
    const auto rounded_start = std::llround(std::min(range_start_hz, upper_hz) / bin_spacing_hz);
    const auto rounded_end = std::llround(std::min(range_end_hz, upper_hz) / bin_spacing_hz);

    pipeline_bin_start_ =
        static_cast<int>(std::clamp(rounded_start, 0LL, static_cast<long long>(max_pipeline_end)));
    pipeline_bin_end_ =
        static_cast<int>(std::clamp(rounded_end, 0LL, static_cast<long long>(max_pipeline_end)));
    if (pipeline_bin_end_ <= pipeline_bin_start_) {
      pipeline_bin_end_ = std::min(max_pipeline_end, pipeline_bin_start_ + 1);
    }
    pipeline_bin_width_ = pipeline_bin_end_ - pipeline_bin_start_;

    result_valid_ = endpoints_in_range && pipeline_bin_width_ > 0;
    apply_button_->setEnabled(result_valid_);

    const double  selected_start_hz  = pipeline_bin_start_ * bin_spacing_hz;
    const double  selected_end_hz    = pipeline_bin_end_ * bin_spacing_hz;
    const double  start_endpoint_err = selected_start_hz - range_start_hz;
    const double  end_endpoint_err   = selected_end_hz - range_end_hz;
    const QString full_fft_bins_text = fft_transform && result_valid_
                                           ? QString("[%1, %2) and [%3, %4)")
                                                 .arg(pipeline_bin_start_)
                                                 .arg(pipeline_bin_end_)
                                                 .arg(window_size - pipeline_bin_end_)
                                                 .arg(window_size - pipeline_bin_start_)
                                           : tr("N/A");

    bin_spacing_value_->setText(format_frequency(bin_spacing_hz));
    fractional_bin_value_->setText(QString("%1 to %2")
                                       .arg(format_decimal(range_start_hz / bin_spacing_hz, 6),
                                            format_decimal(range_end_hz / bin_spacing_hz, 6)));
    pipeline_start_value_->setText(result_valid_ ? QString::number(pipeline_bin_start_) : "-");
    pipeline_width_value_->setText(result_valid_ ? QString::number(pipeline_bin_width_) : "-");
    pipeline_end_value_->setText(result_valid_ ? QString::number(pipeline_bin_end_) : "-");
    full_fft_bin_value_->setText(full_fft_bins_text);
    bin_frequency_value_->setText(result_valid_ ? QString("[%1, %2)")
                                                      .arg(format_frequency(selected_start_hz),
                                                           format_frequency(selected_end_hz))
                                                : "-");
    frequency_error_value_->setText(
        result_valid_ ? QString("%1, %2").arg(format_frequency(start_endpoint_err),
                                              format_frequency(end_endpoint_err))
                      : "-");

    if (!endpoints_in_range) {
      message_label_->setText(tr("Start at or below %1 and end at or below %2.")
                                  .arg(format_frequency(nyquist_hz), format_frequency(upper_hz)));
    } else if (!result_valid_) {
      message_label_->setText(tr("Choose a start below the exclusive upper bin %1.")
                                  .arg(max_pipeline_end));
    } else if (!fft_transform && (start_frequency_hz < 0.0 || end_frequency_hz < 0.0)) {
      message_label_->setText(tr(
          "RFFT exposes non-negative frequencies; negative inputs are converted to magnitudes."));
    } else if (fft_transform) {
      message_label_->setText(
          tr("The pipeline stores the positive range and mirrors the negative FFT range."));
    } else {
      message_label_->clear();
    }

    if (auto_apply_check_->isChecked() && result_valid_) {
      apply_result();
    }
  }

  QDoubleSpinBox *sampling_frequency_spin_ = nullptr;
  QSpinBox       *window_size_spin_        = nullptr;
  QDoubleSpinBox *start_frequency_spin_    = nullptr;
  QDoubleSpinBox *end_frequency_spin_      = nullptr;
  QComboBox      *transform_combo_         = nullptr;
  QLabel         *bin_spacing_value_       = nullptr;
  QLabel         *fractional_bin_value_    = nullptr;
  QLabel         *pipeline_start_value_    = nullptr;
  QLabel         *pipeline_width_value_    = nullptr;
  QLabel         *pipeline_end_value_      = nullptr;
  QLabel         *full_fft_bin_value_      = nullptr;
  QLabel         *bin_frequency_value_     = nullptr;
  QLabel         *frequency_error_value_   = nullptr;
  QLabel         *message_label_           = nullptr;
  QCheckBox      *auto_apply_check_        = nullptr;
  QPushButton    *apply_button_            = nullptr;
  ApplyHandler    apply_handler_;
  int             pipeline_bin_start_ = 0;
  int             pipeline_bin_width_ = 1;
  int             pipeline_bin_end_   = 1;
  bool            result_valid_       = false;
};

} // namespace

namespace holovibes::ui {

MainWindow::MainWindow(QWidget *parent)
    : QMainWindow(parent), session_date_(QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss")) {
  install_default_presets();
  setup_main_layout();
  initialize_display_widgets();
  const QSettings settings;
  int             minimum = settings.value(kFocusSliderMinKey, kDefaultFocusSliderMin).toInt();
  int             maximum = settings.value(kFocusSliderMaxKey, kDefaultFocusSliderMax).toInt();
  if (minimum <= 0 || minimum >= maximum) {
    minimum = kDefaultFocusSliderMin;
    maximum = kDefaultFocusSliderMax;
  }
  render_widget_->set_focus_slider_range(minimum, maximum);
  save_persistent_state(true, QString::fromLatin1(kDefaultUiGroup));
  restore_persistent_state();
  configure_unsupported_features();
  initialize_pipeline_manager();

  connect_manager_signals();
  connect_import_controls();
  connect_export_controls();
  setup_validation_connections();
  setup_update_connections();

  connect(import_widget_, &ImportWidget::settings_changed, this,
          &MainWindow::update_processed_recording_frame_count);
  connect(render_widget_, &ImageRenderingWidget::settings_changed, this,
          &MainWindow::update_processed_recording_frame_count);
  connect(export_widget_, &ExportWidget::settings_changed, this,
          &MainWindow::update_processed_recording_frame_count);
  update_processed_recording_frame_count();

  validate_inputs();
  refresh_command_bar();
  configure_window();
  check_for_updates();
}

void MainWindow::setup_main_layout() {
  auto *central_widget = new QWidget(this);
  setCentralWidget(central_widget);

  auto *main_layout = new QVBoxLayout(central_widget);
  main_layout->setContentsMargins(8, 6, 8, 8);
  main_layout->setSpacing(4);

  render_widget_          = new ImageRenderingWidget(this);
  pipeline_queues_widget_ = new PipelineQueuesWidget(this);
  view_widget_            = new ViewWidget(this);
  import_widget_          = new ImportWidget(this);
  export_widget_          = new ExportWidget(this);

  auto *command_bar = new QFrame(central_widget);
  command_bar->setObjectName("commandBar");
  command_bar->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
  command_bar->setFixedHeight(kTopBarHeight);
  auto *command_layout = new QHBoxLayout(command_bar);
  command_layout->setContentsMargins(8, 2, 8, 2);
  command_layout->setSpacing(6);

  start_command_button_       = new QPushButton("Start", command_bar);
  stop_command_button_        = new QPushButton("Stop", command_bar);
  record_command_button_      = new QPushButton("Record", command_bar);
  stop_record_command_button_ = new QPushButton("Stop Rec", command_bar);
  reload_settings_button_     = new QPushButton(tr("Reload Settings"), command_bar);
  reload_settings_button_->setToolTip(tr("Reload the last successfully loaded settings file."));
  reload_settings_button_->setEnabled(
      QFileInfo::exists(QSettings().value(kLastLoadedSettingsFileKey).toString()));
  start_command_button_->setObjectName("primaryCommand");
  record_command_button_->setObjectName("recordCommand");

  command_layout->addWidget(start_command_button_);
  command_layout->addWidget(stop_command_button_);
  command_layout->addSpacing(8);
  command_layout->addWidget(record_command_button_);
  command_layout->addWidget(stop_record_command_button_);
  command_layout->addWidget(reload_settings_button_);
  command_layout->addSpacing(16);

  auto add_status_field = [&](const QString &label, QLabel *&value_label) {
    auto *name_label = new QLabel(label, command_bar);
    name_label->setObjectName("commandLabel");
    value_label = new QLabel(command_bar);
    value_label->setObjectName("commandValue");
    command_layout->addWidget(name_label);
    command_layout->addWidget(value_label);
    command_layout->addSpacing(12);
  };

  add_status_field("Status", pipeline_status_label_);
  add_status_field("Source", source_status_label_);
  add_status_field("View", view_status_label_);
  add_status_field("FPS", fps_status_label_);
  add_status_field("Recording", recording_status_label_);
  command_layout->addStretch(1);

  update_indicator_ = new QToolButton(command_bar);
  update_indicator_->setObjectName("updateIndicator");
  update_indicator_->setToolButtonStyle(Qt::ToolButtonTextBesideIcon);
  update_indicator_->setIcon(
      QIcon(QStringLiteral(":/resources/holovibes/assets/download_update.svg")));
  update_indicator_->setIconSize(QSize(14, 14));
  update_indicator_->setCursor(Qt::PointingHandCursor);
  update_indicator_->setVisible(false);
  update_indicator_->setToolTip(tr("Open the Holoflow release page"));
  command_layout->addWidget(update_indicator_);
  main_layout->addWidget(command_bar, 0);

  connect(start_command_button_, &QPushButton::clicked, this, &MainWindow::on_import_start_clicked);
  connect(stop_command_button_, &QPushButton::clicked, this, &MainWindow::on_import_stop_clicked);
  connect(record_command_button_, &QPushButton::clicked, this,
          &MainWindow::on_export_record_clicked);
  connect(stop_record_command_button_, &QPushButton::clicked, this,
          &MainWindow::on_export_stop_clicked);
  connect(reload_settings_button_, &QPushButton::clicked, this, &MainWindow::reload_settings_file);
  connect(update_indicator_, &QToolButton::clicked, this, [this]() {
    if (available_update_url_.isValid()) {
      QDesktopServices::openUrl(available_update_url_);
    }
  });

  auto *content_splitter = new QSplitter(Qt::Horizontal, central_widget);
  controls_splitter_     = content_splitter;
  content_splitter->setChildrenCollapsible(false);
  main_layout->addWidget(content_splitter, 1);

  controls_panel_ = new ControlsPanel(
      {import_widget_, export_widget_, view_widget_, view_widget_->post_processing_group(),
       render_widget_, pipeline_queues_widget_, render_widget_->autofocus_widget()});
  const int controls_width = controls_panel_->preferred_width();

  display_workspace_ = new VisualizationWorkspace();

  right_sidebar_ = new QWidget();
  right_sidebar_->setObjectName("rightSidebar");
  right_sidebar_->setMinimumWidth(280);
  right_sidebar_->setSizePolicy(QSizePolicy::Preferred, QSizePolicy::Expanding);
  auto *right_sidebar_layout = new QVBoxLayout(right_sidebar_);
  right_sidebar_layout->setContentsMargins(0, 0, 0, 0);
  right_sidebar_layout->setSpacing(8);

  monitor_widget_ = new SystemMonitorWidget(right_sidebar_);
  monitor_widget_->setObjectName("systemMonitorPanel");
  monitor_widget_->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Maximum);

  record_widget_ = new RecordMonitorWidget(right_sidebar_);
  record_widget_->setObjectName("recordMonitorPanel");
  record_widget_->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Maximum);

  selected_widget_settings_panel_ = new SelectedWidgetSettingsPanel(right_sidebar_);
  right_sidebar_layout->addWidget(monitor_widget_);
  right_sidebar_layout->addWidget(record_widget_);
  right_sidebar_layout->addWidget(selected_widget_settings_panel_, 1);

  const int right_sidebar_width = std::max(280, right_sidebar_->sizeHint().width());
  content_splitter->addWidget(controls_panel_);
  content_splitter->addWidget(display_workspace_);
  content_splitter->addWidget(right_sidebar_);
  content_splitter->setStretchFactor(0, 0);
  content_splitter->setStretchFactor(1, 1);
  content_splitter->setStretchFactor(2, 0);
  content_splitter->setSizes({controls_width, 1000, right_sidebar_width});
  connect(content_splitter, &QSplitter::splitterMoved, this,
          [this](int, int) { splitter_manually_resized_ = true; });
}

void MainWindow::refresh_visualization_availability() {
  if (display_workspace_ == nullptr || view_widget_ == nullptr || render_widget_ == nullptr) {
    return;
  }

  auto      *autofocus         = render_widget_->autofocus_widget();
  const bool autofocus_enabled = autofocus->is_enabled();
  const bool has_zernike_order =
      autofocus->is_z2_enabled() || autofocus->is_z3_enabled() || autofocus->is_z4_enabled() ||
      autofocus->is_z5_enabled() || autofocus->is_z6_enabled() || autofocus->is_z7_enabled() ||
      autofocus->is_z8_enabled() || autofocus->is_z9_enabled() || autofocus->is_z10_enabled();
  const bool single_reference_slopes = !autofocus->use_graph_laplacian();
  const bool registration_enabled    = view_widget_->is_registration_enabled();
  const bool cuts_supported          = render_widget_->is_3d_cuts_supported();

  const auto autofocus_message = tr("Enable Auto Focus to generate this visualization.");
  const auto zernike_order_message =
      tr("Select at least one Zernike coefficient to generate the metrics plot.");
  const auto xcorr_message =
      tr("Cross-correlation is available only in Single reference slope recovery mode.");
  const auto spectrum_message =
      tr("Spectrum visualizations are not generated by the current pipeline.");
  const auto cuts_message =
      tr("3D cuts need a processed image with an FFT, RFFT or Global PCA time transform.");

  display_workspace_->set_visualization_content_expectations({
      {"xy_processed", {true, {}}},
      {"zernike_a4",
       {autofocus_enabled && has_zernike_order,
        autofocus_enabled ? zernike_order_message : autofocus_message}},
      {"zernike_phase", {autofocus_enabled, autofocus_message}},
      {"shack_hartmann", {autofocus_enabled, autofocus_message}},
      {"shack_hartmann_xcorr",
       {autofocus_enabled && single_reference_slopes,
        autofocus_enabled ? xcorr_message : autofocus_message}},
      {"registration_xcorr",
       {registration_enabled, registration_enabled
                                  ? QString{}
                                  : tr("Enable Registration to generate this visualization.")}},
      {"xy_raw", {true, {}}},
      {"raw_spectrum", {false, spectrum_message}},
      {"processed_spectrum", {false, spectrum_message}},
      {"xz_processed", {cuts_supported, cuts_message}},
      {"yz_processed", {cuts_supported, cuts_message}},
      {"pipeline_graph", {true, {}}},
  });
}

// -------------------------------------------------------------------------------------------------
// 3D cut navigation
// -------------------------------------------------------------------------------------------------

void MainWindow::refresh_cut_geometry(const pipeline::Settings &settings, QSize processed_dims) {
  if (settings.view_3d_cuts) {
    cut_geometry_.emplace(pipeline::time_transform_depth(settings), processed_dims.height(),
                          processed_dims.width(), settings.time_method == pipeline::TimeMethod::FFT);
  } else {
    cut_geometry_.reset();
  }
  for (auto *widget : {xy_processed_widget_, xz_processed_widget_, yz_processed_widget_}) {
    widget->set_slice_navigation_enabled(cut_geometry_.has_value());
  }
  refresh_cut_guides();
}

void MainWindow::move_cut_slices(std::optional<double> x, std::optional<double> y,
                                 std::optional<double> z) {
  if (!cut_geometry_ || !(x || y || z)) {
    return;
  }
  const auto &geometry = *cut_geometry_;
  {
    // One pipeline update for the whole move, sent below.
    const QSignalBlocker blocker(view_widget_);
    if (x) {
      const auto band = geometry.centred(*x, view_widget_->get_x_width(), geometry.width());
      view_widget_->set_x_width(band.count());
      view_widget_->set_x_origin(band.begin);
    }
    if (y) {
      const auto band = geometry.centred(*y, view_widget_->get_y_width(), geometry.height());
      view_widget_->set_y_width(band.count());
      view_widget_->set_y_origin(band.begin);
    }
    if (z) {
      const auto band = geometry.centred_z(*z, view_widget_->get_z_width());
      view_widget_->set_z_band(band.begin, band.count());
    }
  }
  // The running pipeline takes the new cut ranges live, without a rebuild.
  emit view_widget_->settings_changed();
}

void MainWindow::resize_cut_slices(bool xy, int steps) {
  if (!cut_geometry_ || steps == 0) {
    return;
  }
  const auto &geometry = *cut_geometry_;
  const auto  resize   = [&](int origin, int width, int extent, auto set_width, auto set_origin) {
    const pipeline::Band band =
        geometry.resized({.begin = origin, .end = origin + width}, steps, extent);
    (view_widget_->*set_width)(band.count());
    (view_widget_->*set_origin)(band.begin);
  };
  {
    // One pipeline update for the whole resize, sent below.
    const QSignalBlocker blocker(view_widget_);
    if (xy) {
      resize(view_widget_->get_x_origin(), view_widget_->get_x_width(), geometry.width(),
             &ViewWidget::set_x_width, &ViewWidget::set_x_origin);
      resize(view_widget_->get_y_origin(), view_widget_->get_y_width(), geometry.height(),
             &ViewWidget::set_y_width, &ViewWidget::set_y_origin);
    } else {
      const int origin = view_widget_->get_z_origin();
      const auto band = geometry.resized({origin, origin + view_widget_->get_z_width()}, steps,
                                         geometry.selectable_depth());
      view_widget_->set_z_band(band.begin, band.count());
    }
  }
  // The running pipeline takes the new cut ranges live, without a rebuild.
  emit view_widget_->settings_changed();
}

void MainWindow::clear_cut_geometry() {
  cut_update_pending_ = false;
  cut_geometry_.reset();
  for (auto *widget : {xy_processed_widget_, xz_processed_widget_, yz_processed_widget_}) {
    widget->set_slice_navigation_enabled(false);
  }
  refresh_cut_guides();
}

void MainWindow::refresh_cut_guides() {
  if (!cut_geometry_) {
    for (auto *widget : {xy_processed_widget_, xz_processed_widget_, yz_processed_widget_}) {
      widget->set_slice_guides({});
    }
    return;
  }
  const auto &geometry = *cut_geometry_;
  // [begin, end) of a View band as a fraction of its axis.
  const auto fraction = [&](int origin, int band_width, int extent) {
    const pipeline::Band band =
        geometry.clamp({.begin = origin, .end = origin + band_width}, extent);
    return std::pair{double(band.begin) / extent, double(band.count()) / extent};
  };
  const auto [x, x_size] =
      fraction(view_widget_->get_x_origin(), view_widget_->get_x_width(), geometry.width());
  const auto [y, y_size] =
      fraction(view_widget_->get_y_origin(), view_widget_->get_y_width(), geometry.height());
  const auto [z, z_size] =
      fraction(view_widget_->get_z_origin(), view_widget_->get_z_width(), geometry.depth());
  const auto columns = [](double start, double size) { return QRectF(start, 0.0, size, 1.0); };
  const auto rows    = [](double start, double size) { return QRectF(0.0, start, 1.0, size); };
  xy_processed_widget_->set_slice_guides({columns(x, x_size), rows(y, y_size)});
  // XZ and YZ only show the depth band, the only one their mouse moves.
  std::vector<QRectF> xz{rows(z, z_size)}, yz{columns(z, z_size)};
  if (geometry.mirror_z()) {
    xz.push_back(rows(1 - z - z_size, z_size));
    yz.push_back(columns(1 - z - z_size, z_size));
  }
  xz_processed_widget_->set_slice_guides(xz);
  yz_processed_widget_->set_slice_guides(yz);
}

void MainWindow::select_configurable_widget(ZernikeHistoryWidget *widget) {
  if (widget == nullptr) {
    selected_widget_settings_panel_->clear_selection();
    return;
  }

  display_workspace_->select_visualization("zernike_a4");
}

void MainWindow::on_selected_visualization_changed(const QString &visualization_id) {
  if (visualization_id == "zernike_a4") {
    selected_widget_settings_panel_->set_selected_widget(zernike_history_widget_);
  } else if (visualization_id == "xy_processed") {
    selected_widget_settings_panel_->set_selected_widget(xy_processed_widget_);
  } else if (visualization_id.isEmpty()) {
    selected_widget_settings_panel_->clear_selection();
  } else {
    selected_widget_settings_panel_->show_no_configurable_settings();
  }
}

QString MainWindow::recording_file_name(int acquisition_id) const {
  return holovibes::ui::recording_file_name(export_widget_->get_file_name_template(), session_date_,
                                            export_widget_->get_format(), acquisition_id);
}

void MainWindow::update_recording_path_preview() {
  if (export_widget_ == nullptr) {
    return;
  }

  QFileInfo info(export_widget_->get_file_path());
  QString   directory = info.absolutePath();
  if (directory.isEmpty() || directory == ".") {
    directory = QDir::currentPath();
  }

  while (QFileInfo::exists(QDir(directory).filePath(recording_file_name(next_acquisition_id_))))
    ++next_acquisition_id_;
  export_widget_->set_file_path(
      QDir(directory).filePath(recording_file_name(next_acquisition_id_)));
  refresh_command_bar();
}

void MainWindow::set_status_label(QLabel *label, const QString &text, const char *tone) {
  if (label == nullptr) {
    return;
  }

  label->setText(text);
  label->setProperty("statusTone", QString::fromLatin1(tone));
  label->style()->unpolish(label);
  label->style()->polish(label);
  label->update();
}

void MainWindow::configure_unsupported_features() {
  if (view_widget_ == nullptr || render_widget_ == nullptr) {
    return;
  }

  const QString convolution_tooltip =
      tr("Visible for planned support. The current pipeline does not support convolution kernels "
         "yet.");

  {
    QSignalBlocker blocker(render_widget_->convolution_combo());
    render_widget_->set_convolution(QStringLiteral("None"));
  }
  {
    QSignalBlocker blocker(render_widget_->convolution_divide_check());
    render_widget_->set_convolution_divide(false);
  }
  render_widget_->convolution_combo()->setEnabled(false);
  render_widget_->convolution_combo()->setToolTip(convolution_tooltip);
  render_widget_->convolution_divide_check()->setEnabled(false);
  render_widget_->convolution_divide_check()->setToolTip(convolution_tooltip);
  refresh_visualization_availability();
}

bool MainWindow::can_pause() const {
  return pipeline_running_ && !pause_requested_ && !update_in_progress_ &&
         import_widget_->is_stop_enabled() &&
         !recording_updates_.busy(export_in_progress_ || pending_recording_acquisition_id_);
}

void MainWindow::refresh_command_bar() {
  if (start_command_button_ == nullptr || import_widget_ == nullptr || render_widget_ == nullptr ||
      view_widget_ == nullptr || export_widget_ == nullptr) {
    return;
  }

  const QString primary_action = pipeline_running_  ? QStringLiteral("Pause")
                                 : pipeline_paused_ ? QStringLiteral("Resume")
                                                    : QStringLiteral("Start");
  import_widget_->start_button()->setText(primary_action);
  if (pipeline_running_)
    import_widget_->set_start_enabled(can_pause());
  start_command_button_->setText(primary_action);
  start_command_button_->setEnabled(import_widget_->start_button()->isEnabled());
  stop_command_button_->setEnabled(import_widget_->stop_button()->isEnabled());
  if (recording_updates_.pending() || pause_requested_)
    export_widget_->set_record_enabled(false);
  record_command_button_->setEnabled(export_widget_->record_button()->isEnabled());
  stop_record_command_button_->setEnabled(export_widget_->stop_button()->isEnabled());
  render_widget_->set_spatial_contrast_appearance_locked(
      export_in_progress_ || update_in_progress_ || pending_recording_acquisition_id_.has_value());

  if (pause_requested_) {
    set_status_label(pipeline_status_label_, "Pausing", "warning");
  } else if (resume_in_progress_) {
    set_status_label(pipeline_status_label_, "Resuming", "warning");
  } else if (update_in_progress_) {
    set_status_label(pipeline_status_label_, "Updating", "warning");
  } else if (pipeline_running_) {
    set_status_label(pipeline_status_label_, "Live", "success");
  } else if (pipeline_paused_) {
    set_status_label(pipeline_status_label_, "Paused", "warning");
  } else {
    set_status_label(pipeline_status_label_, "Idle", "muted");
  }

  QString source_text;
  if (import_widget_->is_camera_mode()) {
    source_text = import_widget_->get_camera_type();
  } else {
    const QFileInfo file_info(import_widget_->get_file_path());
    source_text = file_info.fileName().isEmpty() ? QStringLiteral("File") : file_info.fileName();
  }
  source_status_label_->setText(source_text);

  view_status_label_->setText(
      QString("%1 %2").arg(render_widget_->get_image_mode(), view_widget_->get_image_type()));

  if (!pipeline_running_) {
    fps_status_label_->setText("--");
  }

  if (export_in_progress_) {
    set_status_label(recording_status_label_, "Recording", "danger");
  } else if (export_widget_->isChecked()) {
    set_status_label(recording_status_label_, "Armed", "warning");
  } else {
    set_status_label(recording_status_label_, "Off", "muted");
  }
}

void MainWindow::save_persistent_state(bool controls_only, const QString &group) {
  QSettings settings;

  if (!controls_only) {
    settings.beginGroup("preferences");
    array_options_.save(settings);
    settings.setValue("dump_runtime_failure_graphs",
                      pipeline_manager_ ? pipeline_manager_->dump_runtime_failure_graphs()
                                        : dump_runtime_failure_graphs_);
    settings.endGroup();

    const bool save_controls_layout = settings.value(kSaveControlsLayoutKey, false).toBool();
    settings.beginGroup("main_window");
    settings.setValue("geometry", saveGeometry());
    // Presets carry these cuts in processing settings. Keep the session
    // copy separate so loading a preset cannot override its own cuts.
    settings.setValue("cuts/x_origin", view_widget_->get_x_origin());
    settings.setValue("cuts/x_width", view_widget_->get_x_width());
    settings.setValue("cuts/y_origin", view_widget_->get_y_origin());
    settings.setValue("cuts/y_width", view_widget_->get_y_width());
    if (export_widget_->supports_multiple_queues())
      settings.setValue("recording_queue_count", export_widget_->get_queue_count());
    if (save_controls_layout) {
      settings.beginGroup("controls_layout");
      settings.setValue("splitter_state", controls_splitter_->saveState());
      controls_panel_->save_expanded_state(settings);
      settings.endGroup();
    }
    settings.endGroup();
  }
  settings.beginGroup(group);

  settings.beginGroup("import");
  settings.setValue("camera_mode", import_widget_->is_camera_mode());
  settings.setValue("file_path", import_widget_->get_file_path());
  settings.setValue("start_index", import_widget_->get_start_index());
  settings.setValue("end_index", import_widget_->get_end_index());
  settings.setValue("fps_limit", import_widget_->get_fps_limit().value_or(0));
  settings.setValue("pixel_pitch_x_um", import_widget_->pixel_pitch_x_um());
  settings.setValue("pixel_pitch_y_um", import_widget_->pixel_pitch_y_um());
  settings.setValue("sampling_frequency_hz", import_widget_->get_sampling_frequency_hz());
  settings.setValue("load_method", import_widget_->get_load_method());
  settings.setValue("camera_type", import_widget_->get_camera_type());
  settings.setValue("camera_config", import_widget_->get_camera_config());
  settings.endGroup();

  settings.beginGroup("pipeline_queues");
  settings.remove("automatic");
  settings.remove("max_vram_percent");
  settings.remove("max_ram_percent");
  settings.remove("target_frames_per_batch");
  QVariantList manual_depths;
  for (const int depth : pipeline_queues_widget_->manual_queue_depths()) {
    manual_depths.append(depth);
  }
  settings.setValue("manual_depths", manual_depths);
  settings.endGroup();

  settings.beginGroup("rendering");
  settings.setValue("image_mode", render_widget_->get_image_mode());
  settings.setValue("batch_size", pipeline_queues_widget_->input_batch_size());
  settings.setValue("time_stride", render_widget_->get_time_stride());
  settings.setValue("filter_2d", render_widget_->is_filter_2d_enabled());
  settings.setValue("filter_inner", render_widget_->get_filter_inner());
  settings.setValue("filter_outer", render_widget_->get_filter_outer());
  settings.setValue("filter_outer_auto", render_widget_->filter_outer_auto());
  settings.setValue("space_transform", render_widget_->get_space_transform());
  settings.setValue("time_transform", render_widget_->get_time_transform());
  settings.setValue("time_window", render_widget_->get_time_window());
  settings.setValue("lambda_nm", render_widget_->get_lambda());
  settings.setValue("focus_mm", render_widget_->get_focus());
  settings.setValue("asp_padding_enabled", render_widget_->is_asp_padding_enabled());
  settings.setValue("asp_padded_width", render_widget_->get_asp_padded_width());
  settings.setValue("asp_padded_height", render_widget_->get_asp_padded_height());
  settings.setValue("convolution", render_widget_->get_convolution());
  settings.setValue("convolution_divide", render_widget_->is_convolution_divide());
  settings.endGroup();

  settings.beginGroup("view");
  settings.setValue("image_type", view_widget_->get_image_type());
  settings.setValue("z_origin", view_widget_->get_z_origin());
  settings.setValue("z_width", view_widget_->get_z_width());
  settings.setValue("accumulation", view_widget_->get_accumulation());
  settings.setValue("flatfield", view_widget_->is_flatfield_enabled());
  settings.setValue("flatfield_cutoff_period_um", view_widget_->get_flatfield_cutoff_period_um());
  settings.remove("spatial_contrast");
  settings.setValue("spatial_contrast_window_size",
                    render_widget_->get_spatial_contrast_window_size());
  settings.remove("spatial_contrast_dimensions");
  settings.remove("spatial_contrast_temporal_frames");
  settings.setValue("spatial_contrast_method", render_widget_->get_spatial_contrast_method());
  settings.setValue("local_pca_kernel", render_widget_->get_local_pca_kernel());
  settings.setValue("local_pca_stride", render_widget_->get_local_pca_stride());
  settings.setValue("local_pca_rank_factor", render_widget_->get_local_pca_rank_factor());
  settings.setValue("local_pca_rectangular", render_widget_->is_local_pca_rectangular());
  settings.setValue("local_pca_width_x", render_widget_->get_local_pca_kernel_width());
  settings.setValue("local_pca_width_y", render_widget_->get_local_pca_kernel_height());
  settings.setValue("local_pca_stride_x", render_widget_->get_local_pca_step_width());
  settings.setValue("local_pca_stride_y", render_widget_->get_local_pca_step_height());
  settings.setValue("spatial_contrast_display_max",
                    render_widget_->get_spatial_contrast_display_max());
  settings.setValue("spatial_contrast_invert_display",
                    render_widget_->is_spatial_contrast_display_inverted());
  settings.setValue("range_start", view_widget_->get_range_start());
  settings.setValue("range_end", view_widget_->get_range_end());
  settings.setValue("registration", view_widget_->is_registration_enabled());
  settings.setValue("registration_radius", view_widget_->get_registration_radius());
  settings.setValue("registration_ellipse", view_widget_->is_registration_ellipse_enabled());
  settings.setValue("reticle", view_widget_->is_reticle_enabled());
  settings.setValue("reticle_radius", view_widget_->get_reticle_radius());
  settings.setValue("xy_processed_flip_x", xy_processed_widget_->flip_x_enabled());
  settings.setValue("xy_processed_flip_y", xy_processed_widget_->flip_y_enabled());
  settings.setValue("pct", view_widget_->is_pct_enabled());
  settings.setValue("pct_radius", view_widget_->get_pct_radius());
  settings.endGroup();

  settings.beginGroup("export");
  settings.setValue("enabled", export_widget_->isChecked());
  settings.setValue("image_type", export_widget_->get_image_type());
  settings.setValue("format", export_widget_->get_format());
  settings.setValue("codec", export_widget_->get_codec());
  settings.setValue("resize_algorithm", export_widget_->get_resize_algorithm());
  settings.setValue("file_path", export_widget_->get_file_path());
  settings.setValue("file_name_template", export_widget_->get_file_name_template());
  settings.setValue("tag", export_widget_->get_tag());
  settings.setValue("frame_count_enabled", export_widget_->is_frame_count_enabled());
  settings.setValue("frame_count", export_widget_->get_frame_count());
  settings.setValue("motion_compensation", export_widget_->is_motion_compensation_enabled());
  settings.setValue("motion_compensation_radius", export_widget_->get_motion_compensation_radius());
  settings.endGroup();

  auto *autofocus = render_widget_->autofocus_widget();
  settings.beginGroup("autofocus");
  settings.setValue("enabled", autofocus->is_enabled());
  settings.setValue("nb_subaps", autofocus->get_nb_subaps());
  settings.setValue("nb_iter", autofocus->get_nb_iter());
  settings.setValue("skip_subapertures_outside_pupil",
                    autofocus->skip_subapertures_outside_pupil());
  settings.setValue("use_graph_laplacian", autofocus->use_graph_laplacian());
  settings.setValue("z2_enabled", autofocus->is_z2_enabled());
  settings.setValue("z3_enabled", autofocus->is_z3_enabled());
  settings.setValue("z4_enabled", autofocus->is_z4_enabled());
  settings.setValue("z5_enabled", autofocus->is_z5_enabled());
  settings.setValue("z6_enabled", autofocus->is_z6_enabled());
  settings.setValue("z7_enabled", autofocus->is_z7_enabled());
  settings.setValue("z8_enabled", autofocus->is_z8_enabled());
  settings.setValue("z9_enabled", autofocus->is_z9_enabled());
  settings.setValue("z10_enabled", autofocus->is_z10_enabled());
  settings.endGroup();

  settings.beginGroup("zernike_history_display");
  const auto display_settings = zernike_history_widget_->display_settings();
  settings.setValue("time_window_seconds", display_settings.time_window_seconds);
  settings.setValue("y_scaling_mode", static_cast<int>(display_settings.y_scaling_mode));
  settings.setValue("manual_y_minimum", display_settings.manual_y_minimum);
  settings.setValue("manual_y_maximum", display_settings.manual_y_maximum);
  settings.setValue("show_statistics", display_settings.show_statistics);
  settings.endGroup();

  display_workspace_->save_persistent_state(settings);
  settings.endGroup();

  settings.sync();
}

void MainWindow::restore_persistent_state(bool controls_only) {
  QSettings           settings;
  std::optional<bool> legacy_raw_view;
  std::optional<bool> legacy_raw_spectrum;
  std::optional<bool> legacy_processed_spectrum;
  std::optional<bool> legacy_3d_cuts;
  std::optional<bool> legacy_zernike_metrics;
  std::optional<bool> legacy_zernike_phase;
  std::optional<bool> legacy_shack_hartmann;
  std::optional<bool> legacy_shack_hartmann_xcorr;

  if (!controls_only) {
    settings.beginGroup("preferences");
    array_options_.restore(settings);
    dump_runtime_failure_graphs_ = settings.value("dump_runtime_failure_graphs", false).toBool();
    settings.endGroup();

    const bool save_controls_layout = settings.value(kSaveControlsLayoutKey, false).toBool();
    settings.beginGroup("main_window");
    if (settings.contains("geometry")) {
      geometry_restored_ = restoreGeometry(settings.value("geometry").toByteArray());
    }
    view_widget_->set_x_origin(settings.value("cuts/x_origin", view_widget_->get_x_origin()).toInt());
    view_widget_->set_x_width(settings.value("cuts/x_width", view_widget_->get_x_width()).toInt());
    view_widget_->set_y_origin(settings.value("cuts/y_origin", view_widget_->get_y_origin()).toInt());
    view_widget_->set_y_width(settings.value("cuts/y_width", view_widget_->get_y_width()).toInt());
    if (save_controls_layout) {
      settings.beginGroup("controls_layout");
      const QByteArray splitter_state = settings.value("splitter_state").toByteArray();
      if (!splitter_state.isEmpty()) {
        const QSignalBlocker blocker(controls_splitter_);
        splitter_manually_resized_ = controls_splitter_->restoreState(splitter_state);
      }
      controls_panel_->restore_expanded_state(settings);
      settings.endGroup();
    }
    settings.endGroup();
  }
  settings.beginGroup(QString::fromLatin1(kCurrentUiGroup));
  display_workspace_->restore_persistent_state(settings);

  settings.beginGroup("import");
  import_widget_->set_camera_mode(
      settings.value("camera_mode", import_widget_->is_camera_mode()).toBool());
  import_widget_->set_file_path(
      settings.value("file_path", import_widget_->get_file_path()).toString());
  if (!controls_only) {
    const int end = settings.value("end_index", import_widget_->get_end_index()).toInt();
    const auto path = import_widget_->get_file_path();
    if (!path.isEmpty()) {
      try {
        const auto info = source_info_cache_.holofile(path.toStdString());
        import_widget_->set_end_index_range(0, info.frame_count);
      } catch (const std::exception &) {
        // Keep the saved selection for an unavailable file. Source validation reports it.
        auto *spin = import_widget_->end_index_spin();
        spin->setRange(0, std::max(end, spin->maximum()));
      }
    }
    import_widget_->set_start_index(
        settings.value("start_index", import_widget_->get_start_index()).toInt());
    import_widget_->set_end_index(end);
  }
  import_widget_->set_fps_limit(settings.value("fps_limit", 0).toInt());
  restore_combo_text(settings, "load_method", import_widget_->load_method_combo());
  restore_combo_text(settings, "camera_type", import_widget_->camera_combo());
  restore_combo_text(settings, "camera_config", import_widget_->camera_config_combo());
  import_widget_->set_pixel_pitch_um(
      settings.value("pixel_pitch_x_um", import_widget_->pixel_pitch_x_um()).toDouble(),
      settings.value("pixel_pitch_y_um", import_widget_->pixel_pitch_y_um()).toDouble());
  import_widget_->set_sampling_frequency_hz(
      settings.value("sampling_frequency_hz", import_widget_->get_sampling_frequency_hz())
          .toDouble());
  settings.endGroup();

  settings.beginGroup("pipeline_queues");
  const QVariantList manual_depths = settings.value("manual_depths").toList();
  if (manual_depths.size() == pipeline::kManualQueueDepthCount) {
    auto depths = pipeline_queues_widget_->manual_queue_depths();
    for (int i = 0; i < manual_depths.size(); ++i) {
      depths[i] = manual_depths[i].toInt();
    }
    pipeline_queues_widget_->set_manual_queue_depths(depths);
  }
  settings.endGroup();

  settings.beginGroup("rendering");
  restore_combo_text(settings, "image_mode", render_widget_->image_combo());
  pipeline_queues_widget_->set_input_batch_size(
      settings.value("batch_size", pipeline_queues_widget_->input_batch_size()).toInt());
  render_widget_->set_time_stride(
      settings.value("time_stride", render_widget_->get_time_stride()).toInt());
  render_widget_->set_filter_2d_enabled(
      settings.value("filter_2d", render_widget_->is_filter_2d_enabled()).toBool());
  render_widget_->set_filter_inner(
      settings.value("filter_inner", render_widget_->get_filter_inner()).toInt());
  const auto outer = settings.value("filter_outer", pipeline::kLegacyFilterOuterRadius).toInt();
  render_widget_->set_filter_outer(
      outer,
      settings.value("filter_outer_auto", outer == pipeline::kLegacyFilterOuterRadius).toBool());
  restore_combo_text(settings, "space_transform", render_widget_->space_transform_combo());
  render_widget_->set_time_transform(settings.value("time_transform", "None").toString());
  render_widget_->set_time_window(
      settings.value("time_window", render_widget_->get_time_window()).toInt());
  render_widget_->set_lambda(settings.value("lambda_nm", render_widget_->get_lambda()).toInt());
  render_widget_->set_focus(settings.value("focus_mm", render_widget_->get_focus()).toInt());
  render_widget_->set_asp_padding_enabled(
      settings.value("asp_padding_enabled", render_widget_->is_asp_padding_enabled()).toBool());
  render_widget_->set_asp_padded_width(
      settings.value("asp_padded_width", render_widget_->get_asp_padded_width()).toInt());
  render_widget_->set_asp_padded_height(
      settings.value("asp_padded_height", render_widget_->get_asp_padded_height()).toInt());
  restore_combo_text(settings, "convolution", render_widget_->convolution_combo());
  render_widget_->set_convolution_divide(
      settings.value("convolution_divide", render_widget_->is_convolution_divide()).toBool());
  settings.endGroup();

  settings.beginGroup("view");
  restore_combo_text(settings, "image_type", view_widget_->image_type_combo());
  if (settings.contains("cuts_3d")) {
    legacy_3d_cuts = settings.value("cuts_3d").toBool();
  }
  if (settings.contains("raw_view")) {
    legacy_raw_view = settings.value("raw_view").toBool();
  }
  if (settings.contains("raw_spectrum")) {
    legacy_raw_spectrum = settings.value("raw_spectrum").toBool();
  }
  if (settings.contains("processed_spectrum")) {
    legacy_processed_spectrum = settings.value("processed_spectrum").toBool();
  }
  view_widget_->set_z_band(settings.value("z_origin", view_widget_->get_z_origin()).toInt(),
                           settings.value("z_width", view_widget_->get_z_width()).toInt());
  view_widget_->set_accumulation(
      settings.value("accumulation", view_widget_->get_accumulation()).toInt());
  view_widget_->set_flatfield_enabled(
      settings.value("flatfield", view_widget_->is_flatfield_enabled()).toBool());
  view_widget_->set_flatfield_cutoff_period_um(
      settings.value("flatfield_cutoff_period_um", view_widget_->get_flatfield_cutoff_period_um())
          .toDouble());
  const bool has_legacy_spatial_contrast     = settings.contains("spatial_contrast");
  const bool legacy_spatial_contrast_enabled = settings.value("spatial_contrast", false).toBool();
  const int  legacy_spatial_contrast_dimensions =
      settings.value("spatial_contrast_dimensions", 2).toInt();
  if (has_legacy_spatial_contrast) {
    render_widget_->set_spatial_contrast_mode(legacy_spatial_contrast_enabled,
                                              legacy_spatial_contrast_dimensions);
  }
  render_widget_->set_spatial_contrast_window_size(
      settings
          .value("spatial_contrast_window_size", render_widget_->get_spatial_contrast_window_size())
          .toInt());
  render_widget_->set_spatial_contrast_method(
      settings.value("spatial_contrast_method", render_widget_->get_spatial_contrast_method())
          .toString());
  render_widget_->set_local_pca_parameters(
      settings.value("local_pca_kernel", settings.value("holovibe_pca_kernel", 32)).toInt(),
      settings.value("local_pca_stride", settings.value("holovibe_pca_stride", 16)).toInt(),
      settings.value("local_pca_rank_factor", settings.value("holovibe_pca_rank_factor", 1.0))
          .toDouble());
  render_widget_->set_local_pca_rectangular(
      settings.value("local_pca_rectangular", false).toBool());
  render_widget_->set_local_pca_kernel_width(settings.value("local_pca_width_x", 5).toInt());
  render_widget_->set_local_pca_kernel_height(settings.value("local_pca_width_y", 5).toInt());
  render_widget_->set_local_pca_step_width(settings.value("local_pca_stride_x", 1).toInt());
  render_widget_->set_local_pca_step_height(settings.value("local_pca_stride_y", 1).toInt());
  render_widget_->spatial_contrast_display_max()->setValue(
      settings
          .value("spatial_contrast_display_max", render_widget_->get_spatial_contrast_display_max())
          .toDouble());
  render_widget_->set_spatial_contrast_display_inverted(
      settings.value("spatial_contrast_invert_display", false).toBool());
  view_widget_->range_start_spin()->setValue(
      settings.value("range_start", view_widget_->get_range_start()).toInt());
  view_widget_->range_end_spin()->setValue(
      settings.value("range_end", view_widget_->get_range_end()).toInt());
  view_widget_->set_registration_enabled(
      settings.value("registration", view_widget_->is_registration_enabled()).toBool());
  view_widget_->registration_radius()->setValue(
      settings.value("registration_radius", view_widget_->get_registration_radius()).toDouble());
  view_widget_->set_registration_ellipse_enabled(
      settings.value("registration_ellipse", false).toBool());
  view_widget_->reticle_check()->setChecked(
      settings.value("reticle", view_widget_->is_reticle_enabled()).toBool());
  view_widget_->reticle_radius()->setValue(
      settings.value("reticle_radius", view_widget_->get_reticle_radius()).toDouble());
  xy_processed_widget_->set_axis_flips(settings.value("xy_processed_flip_x", false).toBool(),
                                       settings.value("xy_processed_flip_y", true).toBool());
  view_widget_->set_pct_enabled(settings.value("pct", view_widget_->is_pct_enabled()).toBool());
  view_widget_->set_pct_radius(
      settings.value("pct_radius", view_widget_->get_pct_radius()).toDouble());
  settings.endGroup();

  settings.beginGroup("export");
  export_widget_->setChecked(settings.value("enabled", export_widget_->isChecked()).toBool());
  restore_combo_text(settings, "image_type", export_widget_->image_type_combo());
  restore_combo_text(settings, "format", export_widget_->format_combo());
  restore_combo_text(settings, "codec", export_widget_->codec_combo());
  restore_combo_text(settings, "resize_algorithm", export_widget_->resize_algorithm_combo());
  export_widget_->set_file_path(
      settings.value("file_path", export_widget_->get_file_path()).toString());
  export_widget_->set_file_name_template(
      settings.value("file_name_template", export_widget_->get_file_name_template()).toString());
  restore_combo_text(settings, "tag", export_widget_->tag_combo());
  export_widget_->frames_check()->setChecked(
      settings.value("frame_count_enabled", export_widget_->is_frame_count_enabled()).toBool());
  export_widget_->set_frame_count(
      settings.value("frame_count", export_widget_->get_frame_count()).toInt());
  export_widget_->set_motion_compensation_radius(
      settings.value("motion_compensation_radius", export_widget_->get_motion_compensation_radius())
          .toDouble());
  export_widget_->set_motion_compensation_enabled(
      settings.value("motion_compensation", export_widget_->is_motion_compensation_enabled())
          .toBool());

  export_widget_->set_camera_recording_enabled(import_widget_->is_camera_mode());
  settings.endGroup();
  if (!controls_only && export_widget_->supports_multiple_queues()) {
    export_widget_->queues_spin()->setValue(
        QSettings().value("main_window/recording_queue_count", export_widget_->get_queue_count()).toInt());
  }
  record_widget_->reset(export_widget_->get_queue_count());

  auto *autofocus = render_widget_->autofocus_widget();
  settings.beginGroup("autofocus");
  autofocus->nb_subaps_spin()->setValue(
      settings.value("nb_subaps", autofocus->get_nb_subaps()).toInt());
  autofocus->nb_iter_spin()->setValue(settings.value("nb_iter", autofocus->get_nb_iter()).toInt());
  autofocus->set_skip_subapertures_outside_pupil(
      settings
          .value("skip_subapertures_outside_pupil", autofocus->skip_subapertures_outside_pupil())
          .toBool());
  autofocus->set_use_graph_laplacian(
      settings.value("use_graph_laplacian", autofocus->use_graph_laplacian()).toBool());
  autofocus->set_z2_enabled(settings.value("z2_enabled", autofocus->is_z2_enabled()).toBool());
  autofocus->set_z3_enabled(settings.value("z3_enabled", autofocus->is_z3_enabled()).toBool());
  autofocus->set_z4_enabled(settings.value("z4_enabled", autofocus->is_z4_enabled()).toBool());
  autofocus->set_z5_enabled(settings.value("z5_enabled", autofocus->is_z5_enabled()).toBool());
  autofocus->set_z6_enabled(settings.value("z6_enabled", autofocus->is_z6_enabled()).toBool());
  autofocus->set_z7_enabled(settings.value("z7_enabled", autofocus->is_z7_enabled()).toBool());
  autofocus->set_z8_enabled(settings.value("z8_enabled", autofocus->is_z8_enabled()).toBool());
  autofocus->set_z9_enabled(settings.value("z9_enabled", autofocus->is_z9_enabled()).toBool());
  autofocus->set_z10_enabled(settings.value("z10_enabled", autofocus->is_z10_enabled()).toBool());
  if (settings.contains("show_zernike_metrics")) {
    legacy_zernike_metrics = settings.value("show_zernike_metrics").toBool();
  }
  if (settings.contains("show_phase")) {
    legacy_zernike_phase = settings.value("show_phase").toBool();
  }
  if (settings.contains("show_shack_hartmann")) {
    legacy_shack_hartmann = settings.value("show_shack_hartmann").toBool();
  }
  if (settings.contains("show_xcorr")) {
    legacy_shack_hartmann_xcorr = settings.value("show_xcorr").toBool();
  }
  autofocus->set_enabled(settings.value("enabled", autofocus->is_enabled()).toBool());
  settings.endGroup();

  settings.beginGroup("zernike_history_display");
  auto display_settings = zernike_history_widget_->display_settings();
  display_settings.time_window_seconds =
      settings.value("time_window_seconds", display_settings.time_window_seconds).toDouble();
  const int scaling_mode =
      settings.value("y_scaling_mode", static_cast<int>(display_settings.y_scaling_mode)).toInt();
  if (scaling_mode >= static_cast<int>(YAxisScalingMode::VisibleWindow) &&
      scaling_mode <= static_cast<int>(YAxisScalingMode::Manual)) {
    display_settings.y_scaling_mode = static_cast<YAxisScalingMode>(scaling_mode);
  }
  display_settings.manual_y_minimum =
      settings.value("manual_y_minimum", display_settings.manual_y_minimum).toDouble();
  display_settings.manual_y_maximum =
      settings.value("manual_y_maximum", display_settings.manual_y_maximum).toDouble();
  display_settings.show_statistics =
      settings.value("show_statistics", display_settings.show_statistics).toBool();
  zernike_history_widget_->set_display_settings(display_settings);
  signal_plot_time_window_seconds_ =
      zernike_history_widget_->display_settings().time_window_seconds;
  settings.endGroup();

  settings.endGroup();
  const auto migrate_legacy_view_preference = [this, &settings](const QString      &id,
                                                                std::optional<bool> legacy_value) {
    if (!legacy_value.has_value()) {
      return;
    }

    const QString workspace_key =
        QStringLiteral("visualization_workspace/view_preferences/%1").arg(id);
    if (!settings.contains(workspace_key)) {
      display_workspace_->set_visualization_enabled(id, *legacy_value);
    }
  };
  migrate_legacy_view_preference(QStringLiteral("xy_raw"), legacy_raw_view);
  migrate_legacy_view_preference(QStringLiteral("raw_spectrum"), legacy_raw_spectrum);
  migrate_legacy_view_preference(QStringLiteral("processed_spectrum"), legacy_processed_spectrum);
  migrate_legacy_view_preference(QStringLiteral("xz_processed"), legacy_3d_cuts);
  migrate_legacy_view_preference(QStringLiteral("yz_processed"), legacy_3d_cuts);
  migrate_legacy_view_preference(QStringLiteral("zernike_a4"), legacy_zernike_metrics);
  migrate_legacy_view_preference(QStringLiteral("zernike_phase"), legacy_zernike_phase);
  migrate_legacy_view_preference(QStringLiteral("shack_hartmann"), legacy_shack_hartmann);
  migrate_legacy_view_preference(QStringLiteral("shack_hartmann_xcorr"),
                                 legacy_shack_hartmann_xcorr);

  update_recording_path_preview();
  refresh_visualization_availability();
  display_workspace_->set_pipeline_running(false);
}

void MainWindow::initialize_display_widgets() {
  xy_raw_widget_               = new TensorDisplayWidget(display_workspace_);
  xy_processed_widget_         = new TensorDisplayWidget(display_workspace_);
  xz_processed_widget_         = new TensorDisplayWidget(display_workspace_);
  yz_processed_widget_         = new TensorDisplayWidget(display_workspace_);
  raw_spectrum_widget_         = new TensorDisplayWidget(display_workspace_);
  processed_spectrum_widget_   = new TensorDisplayWidget(display_workspace_);
  shack_hartmann_widget_       = new TensorDisplayWidget(display_workspace_);
  shack_hartmann_xcorr_widget_ = new TensorDisplayWidget(display_workspace_);
  registration_xcorr_widget_   = new TensorDisplayWidget(display_workspace_);
  zernike_phase_widget_        = new TensorDisplayWidget(display_workspace_);
  zernike_history_widget_      = new ZernikeHistoryWidget(display_workspace_);
  graph_visualizer_widget_     = new GraphVisualizerWidget(display_workspace_);

  zernike_phase_widget_->set_colormap(Colormap::Twilight);
  zernike_phase_widget_->set_value_range(0.0f, 2 * static_cast<float>(M_PI));

  display_workspace_->register_visualization(
      {"xy_processed", "XY Processed", xy_processed_widget_, {}, DockPlacement::Root});
  display_workspace_->register_visualization({"zernike_a4", "Zernike Metrics",
                                              zernike_history_widget_, "xy_processed",
                                              DockPlacement::Right});
  display_workspace_->register_visualization({"zernike_phase", "Zernike Phase",
                                              zernike_phase_widget_, "xy_processed",
                                              DockPlacement::Below, false});
  display_workspace_->register_visualization({"shack_hartmann", "Shack Hartmann",
                                              shack_hartmann_widget_, "zernike_phase",
                                              DockPlacement::Right, false});
  display_workspace_->register_visualization({"shack_hartmann_xcorr", "Shack Hartmann XCorr",
                                              shack_hartmann_xcorr_widget_, "shack_hartmann",
                                              DockPlacement::Right, false});
  display_workspace_->register_visualization({"registration_xcorr", "Registration XCorr",
                                              registration_xcorr_widget_, "xy_processed",
                                              DockPlacement::Tab, false});

  // Optional current displays use the same registry and visibility model. They default to tabs so
  // enabling one does not disturb the requested five-display hierarchy.
  display_workspace_->register_visualization(
      {"xy_raw", "XY Raw", xy_raw_widget_, "xy_processed", DockPlacement::Tab, false});
  display_workspace_->register_visualization({"raw_spectrum", "Raw Spectrum", raw_spectrum_widget_,
                                              "zernike_phase", DockPlacement::Tab, false});
  display_workspace_->register_visualization({"processed_spectrum", "Processed Spectrum",
                                              processed_spectrum_widget_, "raw_spectrum",
                                              DockPlacement::Tab, false});
  display_workspace_->register_visualization({"xz_processed", "XZ Processed", xz_processed_widget_,
                                              "xy_processed", DockPlacement::Tab, false});
  display_workspace_->register_visualization({"yz_processed", "YZ Processed", yz_processed_widget_,
                                              "xy_processed", DockPlacement::Tab, false});
  display_workspace_->register_visualization({"pipeline_graph", "Pipeline Graph",
                                              graph_visualizer_widget_, "xy_processed",
                                              DockPlacement::Tab, false, false});
  display_workspace_->finalize_registration();

  connect(display_workspace_, &VisualizationWorkspace::selected_visualization_changed, this,
          &MainWindow::on_selected_visualization_changed);
  connect(zernike_history_widget_, &ZernikeHistoryWidget::configuration_requested, this,
          &MainWindow::select_configurable_widget);
  connect(zernike_history_widget_, &ZernikeHistoryWidget::display_settings_changed, this,
          [this](const ZernikeHistoryDisplaySettings &settings) {
            // Axis policy is GUI-only. Keeping this out of update_if_running avoids rebuilding or
            // restarting the processing pipeline for display changes.
            signal_plot_time_window_seconds_ = settings.time_window_seconds;
          });
  connect(graph_visualizer_widget_, &GraphVisualizerWidget::open_file_requested, this,
          &MainWindow::open_dot_file);
  connect(display_workspace_, &VisualizationWorkspace::visualization_preferences_changed, this,
          &MainWindow::refresh_visualization_availability);

  connect(render_widget_, &ImageRenderingWidget::settings_changed, this,
          &MainWindow::refresh_visualization_availability);
  connect(xy_processed_widget_, &TensorDisplayWidget::slice_position_requested, this,
          [this](double x, double y) { move_cut_slices(x, y, std::nullopt); });
  // XZ rows and YZ columns are depth.
  connect(xz_processed_widget_, &TensorDisplayWidget::slice_position_requested, this,
          [this](double, double depth) { move_cut_slices(std::nullopt, std::nullopt, depth); });
  connect(yz_processed_widget_, &TensorDisplayWidget::slice_position_requested, this,
          [this](double depth, double) { move_cut_slices(std::nullopt, std::nullopt, depth); });
  // The wheel sets the width of the bands the mouse moves in that view.
  connect(xy_processed_widget_, &TensorDisplayWidget::slice_width_requested, this,
          [this](int steps) { resize_cut_slices(true, steps); });
  for (auto *widget : {xz_processed_widget_, yz_processed_widget_}) {
    connect(widget, &TensorDisplayWidget::slice_width_requested, this,
            [this](int steps) { resize_cut_slices(false, steps); });
  }
  connect(view_widget_, &ViewWidget::settings_changed, this, &MainWindow::refresh_cut_guides);
  connect(view_widget_, &ViewWidget::reticle_toggled, this, [this](bool checked) {
    xy_processed_widget_->set_reticle_enabled(checked);
    if (checked) {
      xy_processed_widget_->set_reticle_radius(view_widget_->get_reticle_radius());
    }
  });
  connect(view_widget_, &ViewWidget::reticle_radius_changed, this, [this](double value) {
    if (view_widget_->is_reticle_enabled()) {
      xy_processed_widget_->set_reticle_radius(value);
    }
  });
  connect(render_widget_, &ImageRenderingWidget::spatial_contrast_display_range_changed, this,
          [this](float minimum, float maximum) {
            xy_processed_widget_->set_value_range(minimum, maximum);
          });
  xy_processed_widget_->set_value_range(0.0f, 1.0f);
  xy_processed_widget_->set_display_inverted(false);
  connect(view_widget_->registration_ellipse_check(), &QCheckBox::toggled, this,
          [this](bool checked) {
            const bool export_ellipse = export_widget_->is_motion_compensation_enabled();
            xy_processed_widget_->set_registration_ellipse_enabled(checked || export_ellipse);
            if (export_ellipse) {
              xy_processed_widget_->set_registration_ellipse_radius(
                  export_widget_->get_motion_compensation_radius());
            } else if (checked) {
              xy_processed_widget_->set_registration_ellipse_radius(
                  view_widget_->get_registration_radius());
            }
          });
  connect(view_widget_->registration_radius(), qOverload<double>(&QDoubleSpinBox::valueChanged),
          this, [this](double value) {
            if (export_widget_->is_motion_compensation_enabled()) {
              return;
            }
            if (view_widget_->is_registration_ellipse_enabled()) {
              xy_processed_widget_->set_registration_ellipse_radius(value);
            }
          });
  connect(export_widget_->motion_compensation_check(), &QCheckBox::toggled, this,
          [this](bool checked) {
            const bool view_ellipse = view_widget_->is_registration_ellipse_enabled();
            xy_processed_widget_->set_registration_ellipse_enabled(checked || view_ellipse);
            if (checked) {
              xy_processed_widget_->set_registration_ellipse_radius(
                  export_widget_->get_motion_compensation_radius());
            } else if (view_ellipse) {
              xy_processed_widget_->set_registration_ellipse_radius(
                  view_widget_->get_registration_radius());
            }
          });
  connect(export_widget_->motion_compensation_radius_spin(),
          qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this](double radius) {
            if (export_widget_->is_motion_compensation_enabled())
              xy_processed_widget_->set_registration_ellipse_radius(radius);
          });
}

void MainWindow::initialize_pipeline_manager() {
  pipeline_manager_ = new pipeline::Manager(
      render_widget_->autofocus_widget(), xy_processed_widget_, xz_processed_widget_,
      yz_processed_widget_, xy_raw_widget_, raw_spectrum_widget_, processed_spectrum_widget_,
      shack_hartmann_widget_, shack_hartmann_xcorr_widget_, registration_xcorr_widget_,
      zernike_phase_widget_, zernike_history_widget_);
  pipeline_manager_->set_dump_runtime_failure_graphs(dump_runtime_failure_graphs_);
  QSettings settings;
  auto      spec_preferences     = pipeline_manager_->get_graph_spec_dump_preferences();
  auto      compiled_preferences = pipeline_manager_->get_graph_compiled_dump_preferences();
  restore_graph_preferences(settings, spec_preferences, compiled_preferences);
  pipeline_manager_->update_graph_spec_dump_preferences(spec_preferences);
  pipeline_manager_->update_graph_compiled_dump_preferences(compiled_preferences);
  pipeline_manager_thread_ = new QThread(this);
  pipeline_manager_->moveToThread(pipeline_manager_thread_);
  pipeline_manager_thread_->start();
}

void MainWindow::connect_manager_signals() {
  connect(pipeline_manager_, &pipeline::Manager::start_pipeline_success, this,
          &MainWindow::on_start_pipeline_success);

  connect(pipeline_manager_, &pipeline::Manager::start_pipeline_failure, this,
          &MainWindow::on_start_pipeline_failure);

  connect(pipeline_manager_, &pipeline::Manager::stop_pipeline_success, this,
          &MainWindow::on_stop_pipeline_success);

  connect(pipeline_manager_, &pipeline::Manager::stop_pipeline_failure, this,
          &MainWindow::on_stop_pipeline_failure);

  connect(pipeline_manager_, &pipeline::Manager::resume_pipeline_success, this,
          &MainWindow::on_resume_pipeline_success);

  connect(pipeline_manager_, &pipeline::Manager::resume_pipeline_failure, this,
          &MainWindow::on_resume_pipeline_failure);

  connect(pipeline_manager_, &pipeline::Manager::resume_requires_rebuild, this, [this] {
    if (!pipeline_paused_ || !resume_in_progress_)
      return;
    resume_in_progress_    = false;
    paused_settings_dirty_ = true;
    import_widget_->set_start_enabled(true);
    import_widget_->set_stop_enabled(true);
    on_import_start_clicked();
  });
  connect(pipeline_manager_, &pipeline::Manager::focus_rejected, this,
          [this](float requested, float accepted) {
            if (!applied_settings_ || applied_settings_->spacial_z != requested)
              return;
            applied_settings_->spacial_z = accepted;
            if (static_cast<float>(render_widget_->get_focus()) * 1e-3f == requested) {
              const QSignalBlocker blocker(render_widget_);
              render_widget_->set_focus(static_cast<int>(std::lround(accepted * 1e3f)));
            }
          });

  connect(pipeline_manager_, &pipeline::Manager::update_pipeline_success, this,
          &MainWindow::on_update_pipeline_success);

  connect(pipeline_manager_, &pipeline::Manager::update_pipeline_failure, this,
          &MainWindow::on_update_pipeline_failure);

  connect(pipeline_manager_, &pipeline::Manager::update_record, this,
          &MainWindow::on_update_record);

  connect(pipeline_manager_, &pipeline::Manager::update_acquisition, this,
          &MainWindow::on_update_acquisition);

  connect(pipeline_manager_, &pipeline::Manager::raw_record_flushing_finished, this,
          &MainWindow::on_raw_record_flushing_finished);

  connect(pipeline_manager_, &pipeline::Manager::memory_metrics_updated, this,
          &MainWindow::on_memory_metrics_updated, Qt::QueuedConnection);

  connect(pipeline_manager_, &pipeline::Manager::metrics_updated, this,
          &MainWindow::on_metrics_updated, Qt::QueuedConnection);

  connect(pipeline_manager_, &pipeline::Manager::raw_record_started_success, this,
          &MainWindow::on_raw_record_started_success, Qt::QueuedConnection);

  connect(pipeline_manager_, &pipeline::Manager::raw_record_started_failure, this,
          &MainWindow::on_raw_record_started_failure, Qt::QueuedConnection);

  connect(pipeline_manager_, &pipeline::Manager::raw_record_stopped_success, this,
          &MainWindow::on_raw_record_stopped_success, Qt::QueuedConnection);

  connect(pipeline_manager_, &pipeline::Manager::raw_record_stopped_failure, this,
          &MainWindow::on_raw_record_stopped_failure, Qt::QueuedConnection);

  connect(graph_visualizer_widget_, &GraphVisualizerWidget::reload_requested, pipeline_manager_,
          &pipeline::Manager::request_compiled_graph_visualization, Qt::QueuedConnection);
  connect(pipeline_manager_, &pipeline::Manager::graph_visualization_ready, this,
          [this](const QString &dot) {
            if (graph_visualizer_widget_ != nullptr) {
              graph_visualizer_widget_->render_dot(dot);
            }
          });
  connect(pipeline_manager_, &pipeline::Manager::graph_visualization_failed, this,
          [this](const QString &error) {
            if (graph_visualizer_widget_ != nullptr) {
              graph_visualizer_widget_->show_error(error);
            }
          });
  connect(pipeline_manager_, &pipeline::Manager::failure_graph_ready, this,
          [this](const QString &dot) {
            if (graph_visualizer_widget_ == nullptr) {
              return;
            }
            failure_graph_available_ = true;
            graph_visualizer_widget_->set_reload_enabled(false);
            display_workspace_->set_visualization_title(QStringLiteral("pipeline_graph"),
                                                        tr("Failure Graph"));
            graph_visualizer_widget_->render_dot(dot);
          });
}

void MainWindow::connect_import_controls() {
  auto update_filter_default = [this]() {
    try {
      render_widget_->update_filter_outer_default(guess_source_dims());
    } catch (const std::exception &) {
      // The source may not yet be selected. Input validation handles unreadable files.
    }
  };
  connect(import_widget_, &ImportWidget::settings_changed, this, update_filter_default);
  connect(render_widget_, &ImageRenderingWidget::settings_changed, this, update_filter_default);
  update_filter_default();

  auto update_source_batch = [this]() {
    pipeline_queues_widget_->set_input_batch_available(!import_widget_->is_camera_mode());
    int parts = 1;
    if (import_widget_->is_camera_mode()) {
      try {
        parts = source_info_cache_
                    .camera(get_selected_camera_config_path(), import_widget_->get_camera_type())
                    .camera_batch_size;
      } catch (...) {
      }
    }
    pipeline_queues_widget_->set_camera_buffer_part_count(parts);
  };
  connect(import_widget_, &ImportWidget::settings_changed, this, update_source_batch);
  update_source_batch();
  connect(import_widget_, &ImportWidget::start_clicked, this, &MainWindow::on_import_start_clicked);
  connect(import_widget_, &ImportWidget::stop_clicked, this, &MainWindow::on_import_stop_clicked);
  connect(import_widget_, &ImportWidget::browse_clicked, this, [=]() {
    QString file = QFileDialog::getOpenFileName(this, tr("Select File"));
    if (file.isEmpty()) {
      return;
    }
    bool file_selected = false;
    try {
      auto       reader      = holofile::Reader(file.toStdString());
      const auto header      = reader.header();
      auto       frame_count = header.frame_count;
      {
        QScopedValueRollback<bool> loading(loading_holofile_, true);
        import_widget_->set_file_path(file);
        log_input_frame_size_once(std::filesystem::path(file.toStdString()), header.frame_width,
                                  header.frame_height);
        import_widget_->set_end_index_range(0, static_cast<int>(frame_count));
        import_widget_->set_end_index(static_cast<int>(frame_count));
        import_widget_->set_start_index(0);
        file_selected = true;

        if (!QSettings().value(kKeepCurrentConfigKey, false).toBool() &&
            reader.footer().has_value()) {
          auto               footer        = reader.footer().value();
          pipeline::Settings prev_settings = get_pipeline_settings();
          prev_settings.view_type          = pipeline::ViewType::PROCESSED;
          pipeline::Settings new_settings =
              pipeline::old_json_to_settings(footer.pipeline_settings, prev_settings);
          // ImportWidget already converted the footer pitch (micrometres) into UI values.
          // JSON processing settings use metres.
          new_settings.pixel_pitch_x = prev_settings.pixel_pitch_x;
          new_settings.pixel_pitch_y = prev_settings.pixel_pitch_y;
          set_pipeline_settings(new_settings);
        }
      }
    } catch (std::exception &e) {
      logger()->error("failed to open \"{}\": \"{}\"", file.toStdString(), e.what());
    }
    if (file_selected) {
      refresh_command_bar();
      if (update_in_progress_) {
        pending_import_update_ = true;
      } else {
        update_if_running();
      }
    }
  });
}

void MainWindow::connect_export_controls() {
  connect(export_widget_->file_name_template_edit(), &QLineEdit::textChanged, this,
          &MainWindow::update_recording_path_preview);

  connect(export_widget_->format_combo(), qOverload<int>(&QComboBox::currentIndexChanged), this,
          [this](int) { update_recording_path_preview(); });

  connect(export_widget_, &ExportWidget::record_clicked, this,
          &MainWindow::on_export_record_clicked);
  connect(export_widget_, &ExportWidget::stop_clicked, this, &MainWindow::on_export_stop_clicked);
  connect(export_widget_, &ExportWidget::browse_clicked, this, [=]() {
    QFileInfo current_info(export_widget_->get_file_path());
    QString   initial_directory = current_info.absolutePath();
    if (initial_directory.isEmpty() || initial_directory == ".") {
      initial_directory = QDir::currentPath();
    }

    QString directory = QFileDialog::getExistingDirectory(this, tr("Select Recording Directory"),
                                                          initial_directory);
    if (!directory.isEmpty()) {
      export_widget_->set_file_path(
          QDir(directory).filePath(recording_file_name(next_acquisition_id_)));
    }
  });
}

void MainWindow::configure_window() {
  setWindowTitle("Holovibes");

  auto *file_menu     = menuBar()->addMenu(tr("&File"));
  auto *settings_menu = file_menu->addMenu(tr("Settings"));
  connect(settings_menu->addAction(tr("Save Settings File...")), &QAction::triggered, this,
          &MainWindow::save_settings_file);
  auto *load_settings_menu = settings_menu->addMenu(tr("Load Settings File"));
  connect(load_settings_menu, &QMenu::aboutToShow, this, [this, load_settings_menu]() {
    load_settings_menu->clear();
    const auto files =
        QDir(settings_directory())
            .entryInfoList(QDir::Files | QDir::Readable, QDir::Name | QDir::IgnoreCase);
    bool has_settings_files = false;
    for (const QFileInfo &file : files) {
      if (file.suffix().compare(QStringLiteral("json"), Qt::CaseInsensitive) != 0)
        continue;
      has_settings_files = true;
      auto *action       = load_settings_menu->addAction(file.fileName());
      action->setToolTip(file.absoluteFilePath());
      connect(action, &QAction::triggered, this, [this, path = file.absoluteFilePath()]() {
        load_settings_file_from_path(path, true);
      });
    }
    if (!has_settings_files)
      load_settings_menu->addAction(tr("No saved settings files"))->setEnabled(false);
    load_settings_menu->addSeparator();
    auto *browse_action = new QWidgetAction(load_settings_menu);
    auto *browse_row    = new QWidget(load_settings_menu);
    browse_row->setObjectName(QStringLiteral("browseSettingsFileRow"));
    auto *browse_layout = new QHBoxLayout(browse_row);
    browse_layout->setContentsMargins(8, 6, 8, 6);
    auto *browse_button = new QPushButton(tr("Browse…"), browse_row);
    browse_button->setObjectName(QStringLiteral("browseSettingsFileButton"));
    browse_layout->addWidget(browse_button);
    browse_action->setDefaultWidget(browse_row);
    load_settings_menu->addAction(browse_action);
    connect(browse_button, &QPushButton::clicked, this, [this, load_settings_menu]() {
      load_settings_menu->close();
      load_settings_file();
    });
  });
  auto *preferences = file_menu->addAction(tr("Preferences"));
  preferences->setShortcut(QKeySequence(QStringLiteral("Ctrl+Alt+P")));
  preferences->setShortcutContext(Qt::ApplicationShortcut);
  connect(preferences, &QAction::triggered, this, &MainWindow::show_preferences);

  auto *view_menu = menuBar()->addMenu(tr("&View"));
  display_workspace_->populate_view_menu(view_menu);
  view_menu->addSeparator();
  auto *debug_menu              = view_menu->addMenu(tr("Debug"));
  auto *graph_visualizer_action = debug_menu->addAction(tr("Open Pipeline Graph..."));
  connect(graph_visualizer_action, &QAction::triggered, this, &MainWindow::show_pipeline_graph);
  auto *open_dot_action = debug_menu->addAction(tr("Open DOT File..."));
  connect(open_dot_action, &QAction::triggered, this, &MainWindow::open_dot_file);

  auto *tools_menu      = menuBar()->addMenu(tr("&Tools"));
  auto *fft_tool_action = tools_menu->addAction(tr("FFT Frequency Range to Bins..."));
  fft_tool_action->setShortcut(QKeySequence(QStringLiteral("Ctrl+Alt+F")));
  fft_tool_action->setShortcutContext(Qt::ApplicationShortcut);
  connect(fft_tool_action, &QAction::triggered, this, &MainWindow::show_fft_frequency_tool);

  const QSize minimum_size(960, 640);
  const QSize default_size = minimum_size.expandedTo(QSize(1280, 800));
  setMinimumSize(minimum_size);
  if (!geometry_restored_) {
    resize(default_size);
  }
}

void MainWindow::check_for_updates() {
  update_checker_ = new UpdateChecker(QCoreApplication::applicationVersion(), this);
  connect(update_checker_, &UpdateChecker::update_available, this,
          [this](const QString &version, const QUrl &page_url) {
            available_update_url_ = page_url;
            update_indicator_->setText(tr("Update available  v%1").arg(version));
            update_indicator_->setVisible(true);
          });
  QTimer::singleShot(0, update_checker_, &UpdateChecker::start);
}

void MainWindow::show_pipeline_graph() {
  graph_visualizer_widget_->set_reload_enabled(true);
  display_workspace_->set_visualization_title(QStringLiteral("pipeline_graph"),
                                              tr("Pipeline Graph"));
  display_workspace_->set_visualization_enabled(QStringLiteral("pipeline_graph"), true);
  display_workspace_->select_visualization(QStringLiteral("pipeline_graph"));

  auto request = [manager = pipeline_manager_]() {
    manager->request_compiled_graph_visualization();
  };
  HOLOVIBES_CHECK(
      QMetaObject::invokeMethod(pipeline_manager_, std::move(request), Qt::QueuedConnection));
}

void MainWindow::open_dot_file() {
  const QString path = QFileDialog::getOpenFileName(
      this, tr("Open Graphviz DOT File"), {}, tr("Graphviz DOT Files (*.dot);;All Files (*)"));
  if (path.isEmpty()) {
    return;
  }

  QFile dot_file(path);
  if (!dot_file.open(QIODevice::ReadOnly | QIODevice::Text)) {
    QMessageBox::warning(this, tr("Open Graphviz DOT File"),
                         tr("Could not open '%1': %2").arg(path, dot_file.errorString()));
    return;
  }

  display_workspace_->set_visualization_title(
      QStringLiteral("pipeline_graph"), tr("Pipeline Graph — %1").arg(QFileInfo(path).fileName()));
  graph_visualizer_widget_->set_reload_enabled(false);
  display_workspace_->set_visualization_enabled(QStringLiteral("pipeline_graph"), true);
  display_workspace_->select_visualization(QStringLiteral("pipeline_graph"));
  graph_visualizer_widget_->render_dot(QString::fromUtf8(dot_file.readAll()));
}

void MainWindow::show_fft_frequency_tool() {
  const double sampling_frequency_hz = import_widget_->get_sampling_frequency_hz();
  const int    window_size           = (std::max)(1, render_widget_->get_time_window());
  const double bin_spacing_hz        = sampling_frequency_hz / static_cast<double>(window_size);
  const double start_frequency_hz    = view_widget_->get_z_origin() * bin_spacing_hz;
  const double end_frequency_hz =
      (view_widget_->get_z_origin() + view_widget_->get_z_width()) * bin_spacing_hz;

  FftFrequencyToolDialog dialog(
      sampling_frequency_hz, window_size, start_frequency_hz, end_frequency_hz,
      render_widget_->get_time_transform(),
      [this](int z_start, int z_width) {
        if (view_widget_ != nullptr) {
          view_widget_->set_z_band(z_start, z_width);
        }
      },
      this);
  dialog.exec();
}

void MainWindow::save_settings_file() {
  const QString directory = settings_directory();
  QDir().mkpath(directory);
  const QString last_name =
      QFileInfo(QSettings().value(kLastSettingsFileKey).toString()).fileName();
  QString path = QFileDialog::getSaveFileName(
      this, tr("Save Settings File"),
      QDir(directory).filePath(last_name.isEmpty() ? QStringLiteral("settings.json") : last_name),
      tr("JSON settings (*.json)"));
  if (path.isEmpty()) {
    return;
  }
  if (!path.endsWith(QStringLiteral(".json"), Qt::CaseInsensitive)) {
    path += QStringLiteral(".json");
  }

  try {
    save_persistent_state(true);
    SettingsFileData snapshot;
    snapshot.processing        = get_pipeline_settings();
    snapshot.image_mode        = render_widget_->get_image_mode();
    snapshot.view_image_type   = view_widget_->get_image_type();
    snapshot.export_image_type = export_widget_->get_image_type();
    snapshot.load_method       = import_widget_->get_load_method();
    snapshot.ui_settings       = read_settings_file_ui_state(QString::fromLatin1(kCurrentUiGroup));
    write_settings_file(path, snapshot);
    QSettings().setValue(kLastSettingsFileKey, path);
  } catch (const std::exception &error) {
    QMessageBox::warning(this, tr("Save Settings File"), QString::fromUtf8(error.what()));
  }
}

bool MainWindow::load_settings_file_from_path(const QString &path, bool show_error) {
  try {
    const auto       current   = get_pipeline_settings();
    SettingsFileData snapshot  = holovibes::ui::load_settings_file(path, current);
    const auto validate_choice = [](const QString &value, QComboBox *combo, const char *name) {
      if (!value.isEmpty() && combo->findText(value) < 0)
        throw std::runtime_error(std::string("Unknown ") + name + " in Holoflow settings file");
    };
    validate_choice(snapshot.image_mode, render_widget_->image_combo(), "image mode");
    validate_choice(snapshot.view_image_type, view_widget_->image_type_combo(), "view image type");
    validate_choice(snapshot.export_image_type, export_widget_->image_type_combo(),
                    "export image type");
    validate_choice(snapshot.load_method, import_widget_->load_method_combo(), "load method");
    if (snapshot.ui_settings) {
      auto       known_values   = read_settings_file_ui_state(QString::fromLatin1(kDefaultUiGroup));
      const auto current_values = read_settings_file_ui_state(QString::fromLatin1(kCurrentUiGroup));
      for (auto it = current_values.cbegin(); it != current_values.cend(); ++it)
        known_values.insert(it.key(), it.value());
      validate_settings_file_ui_state(*snapshot.ui_settings, known_values);
    }
    {
      const QScopedValueRollback<bool> loading(loading_holofile_, true);
      const auto                       restore_combo = [](const QString &value, QComboBox *combo) {
        const int index = combo->findText(value);
        if (index >= 0) {
          combo->setCurrentIndex(index);
        }
      };
      // Settings files do not replace the input and recording paths selected in this session.
      retain_session_paths(snapshot, current);
      set_pipeline_settings(snapshot.processing);
      restore_combo(snapshot.image_mode, render_widget_->image_combo());
      restore_combo(snapshot.view_image_type, view_widget_->image_type_combo());
      restore_combo(snapshot.export_image_type, export_widget_->image_type_combo());
      restore_combo(snapshot.load_method, import_widget_->load_method_combo());
      if (snapshot.ui_settings) {
        save_persistent_state(true);
        apply_settings_file_ui_state(QString::fromLatin1(kCurrentUiGroup), *snapshot.ui_settings);
        restore_persistent_state(true);
      }
    }
    QSettings settings;
    settings.setValue(kLastSettingsFileKey, path);
    settings.setValue(kLastLoadedSettingsFileKey, path);
    reload_settings_button_->setEnabled(true);
    update_if_running();
    return true;
  } catch (const std::exception &error) {
    if (show_error) {
      QMessageBox::warning(this, tr("Load Settings File"), QString::fromUtf8(error.what()));
    } else {
      logger()->warn("Could not load settings file '{}': {}", path.toStdString(), error.what());
    }
    return false;
  }
}

void MainWindow::load_settings_file() {
  const QString directory = settings_directory();
  QDir().mkpath(directory);
  const QString path = QFileDialog::getOpenFileName(this, tr("Load Settings File"), directory,
                                                    tr("JSON settings (*.json)"));
  if (!path.isEmpty()) {
    load_settings_file_from_path(path, true);
  }
}

void MainWindow::reload_settings_file() {
  const QString path = QSettings().value(kLastLoadedSettingsFileKey).toString();
  if (!path.isEmpty())
    load_settings_file_from_path(path, true);
}

void MainWindow::show_preferences() {
  show_preferences_dialog(
      this, *pipeline_manager_, array_options_,
      [this](bool auto_count_changed) {
        if (auto_count_changed)
          update_processed_recording_frame_count();
        update_queue_memory_estimate();
        update_if_running();
      },
      [this](int minimum, int maximum) {
        render_widget_->set_focus_slider_range(minimum, maximum);
      });
}

void MainWindow::update_processed_recording_frame_count() {
  if (!QSettings().value(kAutoProcessedRecordCountKey, true).toBool() ||
      import_widget_->is_camera_mode() || export_widget_->get_image_type() != "Processed Image")
    return;

  const int range  = import_widget_->get_end_index() - import_widget_->get_start_index();
  const int stride = render_widget_->get_time_stride();
  if (range <= 0 || stride <= 0)
    return;

  if (export_widget_->get_frame_count() == range / stride)
    return;
  const QSignalBlocker blocker(export_widget_->frames_spin());
  export_widget_->set_frame_count(range / stride);
}

std::filesystem::path MainWindow::makeRecordingPath(const QString &userText) {
  namespace fs = std::filesystem;

  QFileInfo info(userText);

  fs::path dir = info.absolutePath().isEmpty() ? fs::current_path()
                                               : fs::path(info.absolutePath().toStdString());

  int      acquisition_id = next_acquisition_id_;
  QString  finalFileName  = recording_file_name(acquisition_id);
  fs::path candidate      = dir / finalFileName.toStdString();

  // Add suffix if needed
  while (fs::exists(candidate)) {
    ++acquisition_id;
    finalFileName = recording_file_name(acquisition_id);
    candidate     = dir / finalFileName.toStdString();
  }

  pending_recording_acquisition_id_ = acquisition_id;
  QSignalBlocker blocker(export_widget_->file_line_edit());
  export_widget_->set_file_path(QString::fromStdString(candidate.string()));

  logger()->info("[MainWindow::makeRecordingPath] Generated recording path: {}",
                 candidate.string());

  return candidate;
}

void MainWindow::show_pipeline_error_popup(const QString &message) {
  QMessageBox msgBox(this);
  msgBox.setIcon(QMessageBox::Critical);
  msgBox.setWindowTitle(tr("Pipeline Error"));
  msgBox.setText(message);
  msgBox.setStandardButtons(QMessageBox::Ok);
  msgBox.setDefaultButton(QMessageBox::Ok);
  msgBox.exec();
}

void MainWindow::on_start_pipeline_success() {
  logger()->info("[MainWindow::on_start_pipeline_success]");
  recording_updates_ = {};
  reset_recording_state();
  pipeline_running_      = true;
  pipeline_paused_       = false;
  pause_requested_       = false;
  resume_in_progress_    = false;
  paused_settings_dirty_ = false;
  import_widget_->set_start_enabled(true);
  import_widget_->set_stop_enabled(true);
  export_widget_->set_record_enabled(export_widget_->isChecked());
  export_widget_->set_stop_enabled(false);

  auto dims = guess_source_dims();
  xy_raw_widget_->set_fixed_aspect(dims);
  dims = processed_display_dims(dims);
  view_widget_->set_xy_extent(dims.width(), dims.height());
  xy_processed_widget_->set_fixed_aspect(dims);
  // The cuts' depth axis has no lateral pitch: stretch it so the cuts share the XY frame.
  xz_processed_widget_->set_fixed_aspect(dims);
  yz_processed_widget_->set_fixed_aspect(dims);
  refresh_cut_geometry(get_pipeline_settings(), dims);
  xy_raw_widget_->set_fixed_aspect(guess_source_dims());
  shack_hartmann_widget_->set_fixed_aspect(dims);
  shack_hartmann_xcorr_widget_->set_fixed_aspect(dims);
  zernike_phase_widget_->set_fixed_aspect(guess_source_dims());

  auto *autofocus_widget = render_widget_->autofocus_widget();
  if (autofocus_widget->is_enabled()) {
    const bool has_enabled_zernike =
        autofocus_widget->is_z2_enabled() || autofocus_widget->is_z3_enabled() ||
        autofocus_widget->is_z4_enabled() || autofocus_widget->is_z5_enabled() ||
        autofocus_widget->is_z6_enabled() || autofocus_widget->is_z7_enabled() ||
        autofocus_widget->is_z8_enabled() || autofocus_widget->is_z9_enabled() ||
        autofocus_widget->is_z10_enabled();
    if (!has_enabled_zernike) {
      autofocus_widget->reset_zernike_values();
    }
  } else {
    autofocus_widget->reset_zernike_values();
  }
  refresh_visualization_availability();
  display_workspace_->set_pipeline_running(true);
  refresh_command_bar();

  monitor_widget_->pipeline_progress_bar_finished();
  apply_pending_updates();
}

void MainWindow::on_start_pipeline_failure(const QString &error) {
  logger()->error("[MainWindow::on_start_pipeline_failure]");
  clear_cut_geometry();
  pipeline_running_      = false;
  pipeline_paused_       = false;
  pause_requested_       = false;
  resume_in_progress_    = false;
  paused_settings_dirty_ = false;
  reset_recording_state();
  import_widget_->set_start_enabled(true);
  import_widget_->set_stop_enabled(false);
  export_widget_->set_record_enabled(false);
  export_widget_->set_stop_enabled(false);
  display_workspace_->set_pipeline_running(false);
  refresh_command_bar();
  if (failure_graph_available_) {
    display_workspace_->set_visualization_enabled(QStringLiteral("pipeline_graph"), true);
    display_workspace_->select_visualization(QStringLiteral("pipeline_graph"));
    failure_graph_available_ = false;
  }

  show_pipeline_error_popup(tr("An error occurred while starting the pipeline:\n%1").arg(error));

  monitor_widget_->stop_pipeline_progress_bar();
}

void MainWindow::on_stop_pipeline_success() {
  logger()->info("[MainWindow::on_stop_pipeline_success]");
  if (pause_requested_) {
    pipeline_running_      = false;
    pipeline_paused_       = true;
    pause_requested_       = false;
    pending_import_update_ = false;
    import_widget_->set_start_enabled(true);
    import_widget_->set_stop_enabled(true);
    export_widget_->set_record_enabled(false);
    export_widget_->set_stop_enabled(false);
    on_metrics_updated(0.0, 0.0, -1.0, -1.0);
    refresh_command_bar();
    return;
  }

  reset_pipeline_ui_after_stop();
}

void MainWindow::on_stop_pipeline_failure(const QString &error) {
  logger()->error("[MainWindow::on_stop_pipeline_failure]");
  if (pause_requested_) {
    pipeline_running_      = false;
    pipeline_paused_       = true;
    pause_requested_       = false;
    pending_import_update_ = false;
    reset_recording_state();
    import_widget_->set_start_enabled(true);
    import_widget_->set_stop_enabled(true);
    export_widget_->set_record_enabled(false);
    export_widget_->set_stop_enabled(false);
    on_metrics_updated(0.0, 0.0, -1.0, -1.0);
    refresh_command_bar();
  } else {
    reset_pipeline_ui_after_stop();
  }

  show_pipeline_error_popup(error);
}

void MainWindow::on_resume_pipeline_success() {
  logger()->info("[MainWindow::on_resume_pipeline_success]");
  pipeline_running_   = true;
  pipeline_paused_    = false;
  resume_in_progress_ = false;
  import_widget_->set_start_enabled(true);
  import_widget_->set_stop_enabled(true);
  export_widget_->set_record_enabled(!export_in_progress_ && export_widget_->isChecked());
  export_widget_->set_stop_enabled(export_in_progress_);
  refresh_visualization_availability();
  display_workspace_->set_pipeline_running(true);
  refresh_command_bar();
  apply_pending_updates();
}

void MainWindow::on_resume_pipeline_failure(const QString &error) {
  logger()->error("[MainWindow::on_resume_pipeline_failure]");
  pipeline_running_   = false;
  pipeline_paused_    = true;
  resume_in_progress_ = false;
  reset_recording_state();
  import_widget_->set_start_enabled(true);
  import_widget_->set_stop_enabled(true);
  export_widget_->set_record_enabled(false);
  export_widget_->set_stop_enabled(false);
  refresh_command_bar();

  show_pipeline_error_popup(tr("An error occurred while resuming the pipeline:\n%1").arg(error));
}

void MainWindow::reset_recording_state() {
  export_in_progress_ = false;
  pending_recording_acquisition_id_.reset();
  import_widget_->fps_spin()->setEnabled(true);
}

void MainWindow::reset_pipeline_ui_after_stop() {
  recording_updates_ = {};
  clear_cut_geometry();
  pipeline_running_      = false;
  pipeline_paused_       = false;
  pause_requested_       = false;
  resume_in_progress_    = false;
  paused_settings_dirty_ = false;
  pending_import_update_ = false;
  reset_recording_state();
  import_widget_->set_start_enabled(true);
  import_widget_->set_stop_enabled(false);
  export_widget_->set_record_enabled(false);
  export_widget_->set_stop_enabled(false);
  on_metrics_updated(0.0, 0.0, -1.0, -1.0);

  display_workspace_->set_pipeline_running(false);
  render_widget_->autofocus_widget()->reset_zernike_values();
  refresh_command_bar();
  record_widget_->reset(export_widget_->get_queue_count());
}

void MainWindow::update_queue_memory_estimate() {
  QSize dims(0, 0);
  int   bits = kDefaultSourceBitsPerPixel;
  try {
    dims = guess_source_dims();
    bits = import_widget_->is_camera_mode()
               ? source_info_cache_
                     .camera(get_selected_camera_config_path(), import_widget_->get_camera_type())
                     .bits_per_pixel
               : source_info_cache_.holofile(import_widget_->get_file_path().toStdString())
                     .bits_per_pixel;
  } catch (...) {
  }
  const auto settings = get_pipeline_settings();
  const auto estimate = PipelineQueueEstimator::estimate(
      settings, static_cast<qulonglong>((std::max)(0, dims.width())),
      static_cast<qulonglong>((std::max)(0, dims.height())),
      static_cast<qulonglong>((std::max)(1, (bits + 7) / 8)));
  qulonglong     ram_total = 0, vram_total = 0;
  MEMORYSTATUSEX mem{};
  mem.dwLength = static_cast<DWORD>(sizeof(mem));
  if (GlobalMemoryStatusEx(&mem))
    ram_total = mem.ullTotalPhys;
  std::size_t free_bytes = 0, total_bytes = 0;
  if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess)
    vram_total = total_bytes;
  std::array<qulonglong, pipeline::kManualQueueDepthCount> bytes{};
  for (std::size_t i = 0; i < bytes.size(); ++i)
    bytes[i] = estimate.bytes[i];
  pipeline_queues_widget_->set_memory_estimates(bytes, estimate.active, ram_total, vram_total);
}

void MainWindow::on_memory_metrics_updated(qulonglong used_vram, qulonglong total_vram,
                                           qulonglong used_ram, qulonglong total_ram) {
  constexpr double gb = 1'000'000'000.0;
  monitor_widget_->set_vram_usage(QStringLiteral("%1 / %2 GB")
                                      .arg(static_cast<double>(used_vram) / gb, 0, 'f', 2)
                                      .arg(static_cast<double>(total_vram) / gb, 0, 'f', 2));
  monitor_widget_->set_vram_warning(pipeline_running_ ? used_vram : 0, total_vram);
  monitor_widget_->set_ram_usage(QStringLiteral("%1 / %2 GB")
                                     .arg(static_cast<double>(used_ram) / gb, 0, 'f', 2)
                                     .arg(static_cast<double>(total_ram) / gb, 0, 'f', 2));
}

void MainWindow::on_metrics_updated(double input_fps, double output_fps, double oldest_ms,
                                    double newest_ms) {
  input_fps       = std::max(0.0, input_fps);
  last_input_fps_ = input_fps;
  if (fps_status_label_ != nullptr) {
    fps_status_label_->setText(
        QString("%1 fps").arg(static_cast<int>(input_fps), 6, 10, QChar('0')));
  }
  monitor_widget_->update_metrics(input_fps, output_fps, oldest_ms, newest_ms);
  if (!pipeline_running_)
    monitor_widget_->set_vram_warning(0, 0);
  refresh_command_bar();
}

void MainWindow::on_update_pipeline_success() {
  logger()->info("[MainWindow::on_update_pipeline_success]");
  // Live updates replace the scheduler. An unchanged resume uses its own callback.
  if (pipeline_running_) {
    recording_updates_ = {};
    reset_recording_state();
  }
  update_in_progress_ = false;
  import_widget_->set_start_enabled(pipeline_running_);
  export_widget_->set_record_enabled(pipeline_running_ && export_widget_->isChecked());
  export_widget_->set_stop_enabled(false);

  auto dims = guess_source_dims();
  xy_raw_widget_->set_fixed_aspect(dims);
  dims = processed_display_dims(dims);
  view_widget_->set_xy_extent(dims.width(), dims.height());
  xy_processed_widget_->set_fixed_aspect(dims);
  // The cuts' depth axis has no lateral pitch: stretch it so the cuts share the XY frame.
  xz_processed_widget_->set_fixed_aspect(dims);
  yz_processed_widget_->set_fixed_aspect(dims);
  refresh_cut_geometry(get_pipeline_settings(), dims);

  shack_hartmann_widget_->set_fixed_aspect(dims);
  shack_hartmann_xcorr_widget_->set_fixed_aspect(dims);
  zernike_phase_widget_->set_fixed_aspect(guess_source_dims());

  auto *autofocus_widget = render_widget_->autofocus_widget();
  if (autofocus_widget->is_enabled()) {
    const bool has_enabled_zernike =
        autofocus_widget->is_z2_enabled() || autofocus_widget->is_z3_enabled() ||
        autofocus_widget->is_z4_enabled() || autofocus_widget->is_z5_enabled() ||
        autofocus_widget->is_z6_enabled() || autofocus_widget->is_z7_enabled() ||
        autofocus_widget->is_z8_enabled() || autofocus_widget->is_z9_enabled() ||
        autofocus_widget->is_z10_enabled();
    if (!has_enabled_zernike) {
      autofocus_widget->reset_zernike_values();
    }
  } else {
    autofocus_widget->reset_zernike_values();
  }
  refresh_visualization_availability();
  display_workspace_->set_pipeline_running(true);
  refresh_command_bar();
  if (cut_update_pending_) {
    cut_update_pending_ = false;
    update_if_running();
  }
  if (pending_import_update_) {
    pending_import_update_ = false;
    update_if_running();
  }
  apply_pending_updates();
}

void MainWindow::on_update_pipeline_failure(const QString &error) {
  logger()->error("[MainWindow::on_update_pipeline_failure]");
  clear_cut_geometry();
  pipeline_running_      = false;
  pipeline_paused_       = false;
  pause_requested_       = false;
  resume_in_progress_    = false;
  update_in_progress_    = false;
  pending_import_update_ = false;
  paused_settings_dirty_ = false;
  import_widget_->set_start_enabled(true);
  import_widget_->set_stop_enabled(false);
  reset_recording_state();
  export_widget_->set_record_enabled(false);
  export_widget_->set_stop_enabled(false);
  display_workspace_->set_pipeline_running(false);
  refresh_command_bar();
  if (failure_graph_available_) {
    display_workspace_->set_visualization_enabled(QStringLiteral("pipeline_graph"), true);
    display_workspace_->select_visualization(QStringLiteral("pipeline_graph"));
    failure_graph_available_ = false;
  }

  show_pipeline_error_popup(tr("An error occurred while updating the pipeline:\n%1").arg(error));
}

void MainWindow::on_update_record(size_t id, size_t frame_recorded, size_t writing_speed,
                                  size_t elapsed_time) {
  record_widget_->update_record_queue_recorded(id, static_cast<int>(frame_recorded));
  record_widget_->update_record_writing_speed(id, writing_speed);
  record_widget_->update_record_elapsed_time(id, elapsed_time);
  record_widget_->free(id, false);
}

void MainWindow::on_update_acquisition(size_t id, size_t frame_acquired) {
  const auto progress = std::min<size_t>(frame_acquired, std::numeric_limits<int>::max());
  record_widget_->update_record_queue_acquired(id, static_cast<int>(progress));
}

void MainWindow::on_raw_record_flushing_finished(size_t id) {
  logger()->info("[MainWindow::on_raw_record_flushing_finished] queue {} has been flushed to disk",
                 id);
  record_widget_->free(id, true);
  recording_updates_.camera_finished();
  refresh_command_bar();
  apply_pending_updates();
}

void MainWindow::closeEvent(QCloseEvent *event) {
  save_persistent_state();

  if (pipeline_manager_ && pipeline_running_) {
    pipeline_manager_->stop_pipeline();
  }

  if (pipeline_manager_thread_) {
    pipeline_manager_thread_->quit();
    pipeline_manager_thread_->wait();
  }

  QMainWindow::closeEvent(event);
  QCoreApplication::quit();
}

void MainWindow::on_import_start_clicked() {
  if (pipeline_running_) {
    if (!can_pause())
      return;
    pause_requested_ = true;
    import_widget_->set_start_enabled(false);
    import_widget_->set_stop_enabled(false);
    refresh_command_bar();
    auto pause = [manager = pipeline_manager_]() { manager->pause_pipeline(); };
    HOLOVIBES_CHECK(QMetaObject::invokeMethod(pipeline_manager_, pause, Qt::QueuedConnection));
    return;
  }

  const bool arrays_changed = applied_settings_ && array_options_ != ArrayProcessingOptions(*applied_settings_);
  const auto action = pipeline_paused_
                          ? recording_updates_.request_resume(paused_settings_dirty_ || arrays_changed,
                                                              export_in_progress_ || pending_recording_acquisition_id_)
                          : RecordingUpdates::Resume::rebuild;
  if (action == RecordingUpdates::Resume::wait) {
    import_widget_->set_start_enabled(false);
    refresh_command_bar();
    return;
  }
  if (action == RecordingUpdates::Resume::reuse) {
    resume_in_progress_ = true;
    import_widget_->set_start_enabled(false);
    import_widget_->set_stop_enabled(false);
    refresh_command_bar();
    std::optional<float> focus;
    if (applied_settings_ && applied_settings_->live_fresnel()) {
      focus                        = static_cast<float>(render_widget_->get_focus()) * 1e-3f;
      applied_settings_->spacial_z = *focus;
    }
    auto resume = [manager = pipeline_manager_, focus]() { manager->resume_pipeline(focus); };
    HOLOVIBES_CHECK(QMetaObject::invokeMethod(pipeline_manager_, resume, Qt::QueuedConnection));
    return;
  }

  if (!validate_inputs(true)) {
    import_widget_->set_start_enabled(true);
    refresh_command_bar();
    return;
  }

  pipeline_paused_       = false;
  paused_settings_dirty_ = false;
  import_widget_->set_start_enabled(false);
  import_widget_->set_stop_enabled(false);
  display_workspace_->reset_visualization_content();
  refresh_command_bar();
  submit_pipeline_settings();

  auto start_estimation = estimate_pipeline_start_duration();
  monitor_widget_->start_pipeline_progress_bar(start_estimation);
  logger()->info("[MainWindow::on_import_start_clicked] pipeline start is estimated to take {} s",
                 start_estimation);

  auto t0    = std::chrono::steady_clock::now();
  auto start = [=]() {
    pipeline_manager_->start_pipeline();

    auto t1       = std::chrono::steady_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::seconds>(t1 - t0).count();
    logger()->info("[MainWindow::on_import_start_clicked] pipeline start took {} s", duration);
  };

  HOLOVIBES_CHECK(QMetaObject::invokeMethod(pipeline_manager_, start, Qt::QueuedConnection));
}

void MainWindow::on_import_stop_clicked() {
  HOLOVIBES_CHECK(pipeline_running_ || pipeline_paused_);
  recording_updates_.cancel_resume();
  pause_requested_ = false;
  import_widget_->set_start_enabled(false);
  import_widget_->set_stop_enabled(false);
  refresh_command_bar();
  auto stop = [=]() { pipeline_manager_->stop_pipeline(); };
  HOLOVIBES_CHECK(QMetaObject::invokeMethod(pipeline_manager_, stop, Qt::QueuedConnection));
}

void MainWindow::on_export_record_clicked() {
  // An already queued click must not send a new start behind a pause or stop.
  if (pause_requested_ || !import_widget_->is_stop_enabled() || pending_recording_acquisition_id_)
    return;
  if (update_in_progress_ || recording_updates_.pending()) {
    logger()->warn("[MainWindow::on_export_record_clicked] Pipeline update in progress");
    return;
  }
  if (export_in_progress_) {
    logger()->warn("[MainWindow::on_export_record_clicked] Recording already in progress");
    return;
  }
  if (!pipeline_running_) {
    logger()->warn("[MainWindow::on_export_record_clicked] Pipeline is not running");
    return;
  }

  if (!validate_inputs()) {
    logger()->warn("[MainWindow::on_export_record_clicked] Validation failed");
    export_widget_->set_stop_enabled(pipeline_running_);
    return;
  }

  export_widget_->set_record_enabled(false);
  export_widget_->set_stop_enabled(false);
  refresh_command_bar();

  std::filesystem::path record_path = makeRecordingPath(export_widget_->get_file_path());
  // A filename collision can change the preview path after the first validation.
  if (!validate_inputs()) {
    pending_recording_acquisition_id_.reset();
    export_widget_->set_record_enabled(export_widget_->isChecked());
    export_widget_->set_stop_enabled(false);
    refresh_command_bar();
    return;
  }
  // A rate change would rebuild the writer, including while its start request is queued.
  import_widget_->fps_spin()->setEnabled(false);
  refresh_command_bar();
  std::optional<size_t> frame_count;
  if (export_widget_->is_frame_count_enabled()) {
    frame_count = static_cast<size_t>(export_widget_->get_frame_count());
  }

  auto start = [mgr         = pipeline_manager_, record_path,
                record_size = frame_count.has_value() ? *frame_count : 1,
                monitor     = record_widget_]() {
    mgr->start_raw_record(record_path);
    monitor->set_record_size(static_cast<int>(record_size));
  };
  HOLOVIBES_CHECK(QMetaObject::invokeMethod(pipeline_manager_, start, Qt::QueuedConnection));
}

void MainWindow::on_export_stop_clicked() {
  if (!export_in_progress_) {
    logger()->warn("[MainWindow::on_export_stop_clicked] No active recording to stop");
    return;
  }

  export_widget_->set_record_enabled(false);
  refresh_command_bar();
  auto stop = [mgr = pipeline_manager_]() { mgr->stop_raw_record(); };
  HOLOVIBES_CHECK(QMetaObject::invokeMethod(pipeline_manager_, stop, Qt::QueuedConnection));
}

void MainWindow::on_raw_record_started_success() {
  logger()->info("[MainWindow::on_raw_record_started_success]");
  if (applied_settings_ && applied_settings_->can_use_camera_record())
    recording_updates_.camera_started();
  export_in_progress_ = true;
  export_widget_->set_stop_enabled(true);
  export_widget_->set_record_enabled(false);
  refresh_command_bar();
}

void MainWindow::on_raw_record_started_failure(const QString &error) {
  logger()->error("[MainWindow::on_raw_record_started_failure]");
  reset_recording_state();
  export_widget_->set_record_enabled(pipeline_running_ && export_widget_->isChecked());
  export_widget_->set_stop_enabled(false);
  refresh_command_bar();

  apply_pending_updates();
  show_pipeline_error_popup(tr("An error occurred while starting raw recording:\n%1").arg(error));
}

void MainWindow::on_raw_record_stopped_success() {
  logger()->info("[MainWindow::on_raw_record_stopped_success]");
  export_in_progress_ = false;
  import_widget_->fps_spin()->setEnabled(true);
  if (pending_recording_acquisition_id_.has_value()) {
    next_acquisition_id_ = std::max(next_acquisition_id_, *pending_recording_acquisition_id_ + 1);
    pending_recording_acquisition_id_.reset();
    update_recording_path_preview();
  }
  export_widget_->set_record_enabled(pipeline_running_ && export_widget_->isChecked());
  export_widget_->set_stop_enabled(false);

  refresh_command_bar();
  apply_pending_updates();
}

void MainWindow::on_raw_record_stopped_failure(const QString &error, std::optional<size_t> id) {
  if (id.has_value()) {
    recording_updates_.camera_finished();
    record_widget_->free(*id, true);
    reset_recording_state();
    export_widget_->set_stop_enabled(false);
    export_widget_->set_record_enabled(pipeline_running_ && export_widget_->isChecked());
    apply_pending_updates();
    logger()->error("[MainWindow::on_raw_record_stopped_failure] record {} failed to stop: {}", *id,
                    error.toStdString());
  } else {
    // The stop request did not reach the writer. Keep its state and allow another stop.
    export_widget_->set_stop_enabled(pipeline_running_ && export_in_progress_);
    logger()->error("[MainWindow::on_raw_record_stopped_failure] record failed to stop: {}",
                    error.toStdString());
  }

  refresh_command_bar();
  show_pipeline_error_popup(tr("An error occurred while stopping raw recording:\n%1").arg(error));
}

void MainWindow::log_input_frame_size_once(const std::filesystem::path &path, size_t width,
                                           size_t height) {
  if (path.empty() || path == logged_input_path_)
    return;
  logger()->info("[Input] {}: frame size {} x {} pixels", path.string(), width, height);
  logged_input_path_ = path;
}

bool MainWindow::validate_inputs(bool show_source_error) {
  import_widget_->clear_validation_styles();
  export_widget_->clear_validation_styles();
  render_widget_->clear_validation_styles();
  pipeline_queues_widget_->clear_input_batch_validation();
  pipeline_queues_widget_->clear_manual_queue_validation();
  view_widget_->clear_validation_styles();
  render_widget_->autofocus_widget()->clear_validation_styles();
  configure_unsupported_features();

  pipeline::Settings settings     = get_pipeline_settings();
  bool               queues_valid = true;
  const auto         queue_depths = pipeline_queues_widget_->manual_queue_depths();
  for (std::size_t i = 0; i < queue_depths.size(); ++i) {
    if (queue_depths[i] < 1) {
      pipeline_queues_widget_->mark_manual_queue_invalid(
          i, tr("Queue capacity must be at least 1 frame."));
      queues_valid = false;
    }
  }
  const bool source_valid = import_widget_->is_source_valid();
  if (!source_valid) {
    auto fp = import_widget_->get_file_path();
    import_widget_->mark_file_invalid();
    if (show_source_error) {
      logger()->error("[MainWindow::validate_inputs] source path is not valid: {}",
                      fp.toStdString());
      show_pipeline_error_popup(tr("Invalid source file path:\n%1").arg(fp));
    }
  }
  export_widget_->set_frame_batch_size(
      settings.recording_method == pipeline::RecordingMethod::RAW ? settings.load_batch : 1);
  // Band limits depend only on the transform, even before selecting a recording.
  const auto context = source_valid ? build_validation_context(settings)
                                    : pipeline::ValidationContext{};
  if (settings.import_source == pipeline::ImportSource::HOLOFILE &&
      context.source_width.has_value() && context.source_height.has_value())
    log_input_frame_size_once(settings.load_path, *context.source_width, *context.source_height);
  int max_temporal_frames = std::numeric_limits<int>::max();
  if (settings.import_source == pipeline::ImportSource::HOLOFILE &&
      context.source_frame_count.has_value()) {
    const int selected_end = std::min(settings.load_end, *context.source_frame_count);
    max_temporal_frames    = std::max(selected_end - settings.load_begin, 3);
  }
  render_widget_->set_time_window_max_for_temporal_lscsi(max_temporal_frames);
  settings.time_window = render_widget_->get_time_window();

  QSize display_dims(context.source_width.value_or(1), context.source_height.value_or(1));
  if (settings.view_type == pipeline::ViewType::PROCESSED &&
      settings.spacial_method == pipeline::SpacialMethod::ANGULAR_SPECTRUM &&
      settings.asp_padding_enabled) {
    display_dims = QSize(settings.asp_padded_width, settings.asp_padded_height);
  }
  if (context.source_width.has_value() && context.source_height.has_value()) {
    settings.pp_spatial_contrast_window_size = render_widget_->get_spatial_contrast_window_size();
    view_widget_->set_xy_extent(display_dims.width(), display_dims.height());
  }
  const auto result = pipeline::validate_settings(settings, context);
  present_validation(result, {import_widget_, pipeline_queues_widget_, render_widget_, view_widget_,
                              export_widget_});
  configure_unsupported_features();
  return source_valid && result.ok() && queues_valid;
}

pipeline::ValidationContext
MainWindow::build_validation_context(const pipeline::Settings &settings) const {
  pipeline::ValidationContext context;

  if (settings.import_source == pipeline::ImportSource::HOLOFILE) {
    context.load_path_exists =
        !settings.load_path.empty() && std::filesystem::exists(settings.load_path);

    if (context.load_path_exists) {
      try {
        const auto info               = source_info_cache_.holofile(settings.load_path);
        context.source_width          = info.width;
        context.source_height         = info.height;
        context.source_frame_count    = info.frame_count;
        context.source_bits_per_pixel = info.bits_per_pixel;
      } catch (...) {
        context.load_path_exists = false;
      }
    }
  } else {
    context.camera_config_exists = !settings.camera_config_path.empty() &&
                                   std::filesystem::exists(settings.camera_config_path);

    if (context.camera_config_exists) {
      try {
        const auto info       = source_info_cache_.camera(settings.camera_config_path,
                                                          import_widget_->get_camera_type());
        context.source_width  = info.width;
        context.source_height = info.height;
        context.source_bits_per_pixel = info.bits_per_pixel;
        context.camera_config_valid   = true;
      } catch (...) {
        context.camera_config_valid = false;
      }
    }
  }

  if (settings.recording_method != pipeline::RecordingMethod::NONE) {
    if (!std::filesystem::exists(settings.recording_path))
      context.recording_path_error = pipeline::validate_recording_path(settings.recording_path);
  }

  return context;
}

void MainWindow::setup_validation_connections() {
  auto cb = [this]() { validate_inputs(); };

  connect(render_widget_->time_transform_combo(), qOverload<int>(&QComboBox::activated), this,
          [this](int) {
            if (render_widget_->is_local_pca_enabled()) {
              view_widget_->set_z_band(0, (std::max)(1, render_widget_->get_time_window()));
            }
          });
  // Connect to widget signals
  connect(import_widget_, &ImportWidget::settings_changed, this, cb);
  connect(export_widget_, &ExportWidget::settings_changed, this, cb);
  connect(render_widget_, &ImageRenderingWidget::settings_changed, this, cb);
  connect(render_widget_, &ImageRenderingWidget::focus_update, this, &MainWindow::apply_focus);
  connect(pipeline_queues_widget_, &PipelineQueuesWidget::settings_changed, this, cb);
  connect(view_widget_, &ViewWidget::settings_changed, this, cb);
  connect(display_workspace_, &VisualizationWorkspace::visualization_preferences_changed, this, cb);

  connect(import_widget_, &ImportWidget::settings_changed, this, &MainWindow::refresh_command_bar);
  connect(export_widget_, &ExportWidget::settings_changed, this, &MainWindow::refresh_command_bar);
  connect(render_widget_, &ImageRenderingWidget::settings_changed, this,
          &MainWindow::refresh_command_bar);
  connect(pipeline_queues_widget_, &PipelineQueuesWidget::settings_changed, this,
          &MainWindow::refresh_command_bar);
  connect(view_widget_, &ViewWidget::settings_changed, this, &MainWindow::refresh_command_bar);
  connect(display_workspace_, &VisualizationWorkspace::visualization_preferences_changed, this,
          &MainWindow::refresh_command_bar);
}

void MainWindow::setup_update_connections() {
  auto cb = [this]() {
    update_if_running();
    monitor_widget_->reset_pipeline_progress_bar();
    export_widget_->set_camera_recording_enabled(import_widget_->is_camera_mode());
  };

  connect(import_widget_, &ImportWidget::settings_changed, this, cb);

  connect(export_widget_, &ExportWidget::settings_changed, this, cb);
  connect(export_widget_, &ExportWidget::settings_changed, this,
          [this]() { record_widget_->reset(export_widget_->get_queue_count()); });
  update_queue_memory_estimate();

  connect(render_widget_, &ImageRenderingWidget::settings_changed, this, cb);
  connect(pipeline_queues_widget_, &PipelineQueuesWidget::settings_changed, this, cb);
  connect(import_widget_, &ImportWidget::settings_changed, this,
          &MainWindow::update_queue_memory_estimate);
  connect(render_widget_, &ImageRenderingWidget::settings_changed, this,
          &MainWindow::update_queue_memory_estimate);
  connect(pipeline_queues_widget_, &PipelineQueuesWidget::settings_changed, this,
          &MainWindow::update_queue_memory_estimate);
  connect(view_widget_, &ViewWidget::settings_changed, this, cb);
  connect(view_widget_, &ViewWidget::settings_changed, this,
          &MainWindow::update_queue_memory_estimate);
  connect(display_workspace_, &VisualizationWorkspace::visualization_preferences_changed, this, cb);

  void (MainWindow::*file_cb)() = &MainWindow::recording_file_path_changed;
  connect(export_widget_, &ExportWidget::file_path_changed, this, file_cb);
}

void MainWindow::recording_file_path_changed() {
  const bool valid = validate_inputs();
  if (!pipeline_running_ || !export_widget_->isChecked() || !valid)
    return;

  const auto path = export_widget_->get_file_path().toStdString();
  auto update     = [manager = pipeline_manager_, path]() { manager->update_recording_path(path); };
  HOLOVIBES_CHECK(QMetaObject::invokeMethod(pipeline_manager_, update, Qt::QueuedConnection));
}

int MainWindow::estimate_pipeline_start_duration() {
  if (!export_widget_->isChecked())
    return 30;

  const double frame_count = export_widget_->get_frame_count();

  constexpr double p1 = 32768.0;
  constexpr double p2 = 65536.0;
  constexpr double p3 = 163840.0;

  constexpr double t1 = 34.0;
  constexpr double t2 = 52.0;
  constexpr double t3 = 161.0;

  double estimated_time;

  if (frame_count <= p2) {
    estimated_time = t1 + (frame_count - p1) * (t2 - t1) / (p2 - p1);
  } else {
    estimated_time = t2 + (frame_count - p2) * (t3 - t2) / (p3 - p2);
  }

  return static_cast<int>(std::ceil(std::max(0.0, estimated_time)));
}

void MainWindow::update_if_running() {
  if (loading_holofile_) {
    return;
  }
  // A settings change can arrive while a pause acknowledgement is in flight.
  const bool paused = pipeline_paused_ || pause_requested_;
  if (paused)
    paused_settings_dirty_ = true;
  const bool deferred = recording_updates_.pending();
  if (recording_updates_.defer_if_busy(export_in_progress_ || pending_recording_acquisition_id_)) {
    refresh_command_bar();
    return;
  }
  if (paused)
    return;

  if (!pipeline_manager_ || !pipeline_running_) {
    return;
  }

  if (update_in_progress_) {
    // Cut moves arrive faster than rebuilds: apply the latest one when the current one ends.
    cut_update_pending_ = cut_geometry_.has_value();
    return;
  }

  if (deferred) {
    // Restore Record even if validation fails or only a live cut move follows.
    export_widget_->set_record_enabled(export_widget_->isChecked());
    refresh_command_bar();
  }
  if (!validate_inputs()) {
    return;
  }

  pipeline::Settings settings = get_pipeline_settings();
  const bool         only_cuts_moved =
      applied_settings_ && pipeline::only_cut_ranges_changed(*applied_settings_, settings);

  // With the 3D cuts open, the running graph moves its bands live: no rebuild, no pause.
  if (only_cuts_moved && settings.view_3d_cuts) {
    applied_settings_ = settings;
    auto move         = [=]() { pipeline_manager_->update_cut_ranges(settings); };
    HOLOVIBES_CHECK(QMetaObject::invokeMethod(pipeline_manager_, move, Qt::QueuedConnection));
    return;
  }

  // Moving the cuts keeps the views: the rebuilt pipeline replaces the last images when ready.
  if (!only_cuts_moved) {
    display_workspace_->reset_visualization_content();
  }
  update_in_progress_ = true;
  import_widget_->set_start_enabled(false);
  export_widget_->set_record_enabled(false);
  refresh_command_bar();
  submit_pipeline_settings();
}

void MainWindow::submit_pipeline_settings() {
  const auto settings  = get_pipeline_settings();
  applied_settings_    = settings;
  submitted_fps_limit_ = settings.load_fps_limit;
  auto update = [manager = pipeline_manager_, settings]() { manager->update_pipeline(settings); };
  HOLOVIBES_CHECK(QMetaObject::invokeMethod(pipeline_manager_, update, Qt::QueuedConnection));
}

void MainWindow::apply_focus() {
  if (loading_holofile_ || !applied_settings_)
    return;
  const auto z = static_cast<float>(render_widget_->get_focus()) * 1e-3f;
  if (applied_settings_->spacial_z == z)
    return;
  if (pipeline_paused_ || pause_requested_) {
    // The resume command binds the latest value before restarting the workers.
    if (applied_settings_->live_fresnel() && !paused_settings_dirty_)
      return;
    if (!recording_updates_.defer_if_busy(export_in_progress_ || pending_recording_acquisition_id_))
      paused_settings_dirty_ = true;
    return;
  }
  if (!pipeline_running_ || update_in_progress_ || !import_widget_->is_stop_enabled())
    return;

  if (applied_settings_->focus_requires_graph_update()) {
    update_if_running();
    return;
  }

  applied_settings_->spacial_z = z;
  auto update                  = [manager = pipeline_manager_, z]() { manager->update_focus(z); };
  HOLOVIBES_CHECK(QMetaObject::invokeMethod(pipeline_manager_, update, Qt::QueuedConnection));
}

bool MainWindow::optical_settings_pending() const {
  if (!applied_settings_)
    return false;
  const auto &s = *applied_settings_;
  return (s.focus_requires_graph_update() &&
          s.spacial_z != static_cast<float>(render_widget_->get_focus()) * 1e-3f) ||
         s.pixel_pitch_x != static_cast<float>(import_widget_->pixel_pitch_x_um() * 1e-6) ||
         s.pixel_pitch_y != static_cast<float>(import_widget_->pixel_pitch_y_um() * 1e-6) ||
         s.filter_r_outer != render_widget_->get_filter_outer() ||
         s.filter_outer_auto != render_widget_->filter_outer_auto();
}

void MainWindow::apply_pending_updates() {
  if (pipeline_paused_ && recording_updates_.resume_pending()) {
    on_import_start_clicked();
    return;
  }
  // A second edit can arrive while a start, resume or live update is still running.
  if (!pipeline_running_ || !import_widget_->is_stop_enabled() || update_in_progress_)
    return;
  const bool fps_changed = !import_widget_->is_camera_mode() &&
                           import_widget_->fps_spin()->isEnabled() &&
                           import_widget_->get_fps_limit() != submitted_fps_limit_;
  const bool arrays_changed = applied_settings_ && array_options_ != ArrayProcessingOptions(*applied_settings_);
  if (fps_changed || recording_updates_.pending() || optical_settings_pending() || arrays_changed) {
    update_if_running();
  } else {
    apply_focus();
  }
}

QSize MainWindow::guess_source_dims() {
  if (!import_widget_->is_camera_mode()) {
    const auto info = source_info_cache_.holofile(import_widget_->get_file_path().toStdString());
    return QSize(info.width, info.height);
  }
  const auto info = source_info_cache_.camera(get_selected_camera_config_path(),
                                              import_widget_->get_camera_type());
  return QSize(info.width, info.height);
}

QSize MainWindow::processed_display_dims(QSize source_dims) const {
  if (render_widget_->get_image_mode() == "Raw") {
    return source_dims;
  }
  if (render_widget_->get_space_transform() == "Fresnel Diffraction") {
    return QSize(source_dims.width(), source_dims.width());
  }
  if (render_widget_->get_space_transform() == "Angular Spectrum" &&
      render_widget_->is_asp_padding_enabled()) {
    return QSize(render_widget_->get_asp_padded_width(), render_widget_->get_asp_padded_height());
  }
  return source_dims;
}

pipeline::Settings MainWindow::get_pipeline_settings() {
  using namespace holovibes::pipeline;

  Settings s{};
  array_options_.apply(s);

  // Pipeline queues
  {
    s.manual_queue_depths = pipeline_queues_widget_->manual_queue_depths();
  }

  // Import Settings
  {
    std::map<std::string, LoadMethod> method_from_str{
        {"Read Live", LoadMethod::READ_LIVE},
        {"Load in CPU RAM", LoadMethod::LOAD_IN_CPU},
        {"Load in GPU RAM", LoadMethod::LOAD_IN_GPU},
    };
    std::map<std::string, ImportSource> source_from_str{
        {"Ametek S710 Euresys Coaxlink Octo", ImportSource::AMETEK_S710_EURESYS_COAXLINK_OCTO},
        {"Ametek S711 Euresys Coaxlink QSFP+", ImportSource::AMETEK_S711_EURESYS_COAXLINK_QSFP},
        {"Ametek S991 Euresys Coaxlink QSFP+", ImportSource::AMETEK_S991_EURESYS_COAXLINK_QSFP},
    };
    s.input_sampling_frequency_hz = import_widget_->get_sampling_frequency_hz();

    if (!import_widget_->is_camera_mode()) {
      s.import_source  = ImportSource::HOLOFILE;
      s.load_path      = import_widget_->get_file_path().toStdString();
      s.load_begin     = static_cast<size_t>(import_widget_->get_start_index());
      s.load_end       = static_cast<size_t>(import_widget_->get_end_index());
      s.load_fps_limit = import_widget_->get_fps_limit();
      QString method   = import_widget_->get_load_method();
      s.load_method    = method_from_str.at(method.toStdString());
      s.load_batch     = pipeline_queues_widget_->input_batch_size();

    } else {
      QString source       = import_widget_->get_camera_type();
      s.import_source      = source_from_str.at(source.toStdString());
      s.camera_config_path = get_selected_camera_config_path();
      s.load_batch         = 1;
      s.load_fps_limit     = std::nullopt;

      try {
        s.load_batch =
            source_info_cache_.camera(s.camera_config_path, import_widget_->get_camera_type())
                .camera_batch_size;
      } catch (const std::exception &) {
        // Validation reports a missing or invalid camera configuration separately.
      }
    }
  }

  // Image Rendering Settings
  {
    s.view_type = render_widget_->get_image_mode() == "Raw" ? ViewType::RAW : ViewType::PROCESSED;

    std::map<std::string, SpacialMethod> method_from_str{
        {"None", SpacialMethod::NONE},
        {"Fresnel Diffraction", SpacialMethod::FRESNEL_DIFFRACTION},
        {"Angular Spectrum", SpacialMethod::ANGULAR_SPECTRUM},
        {"LSCI (2D)", SpacialMethod::NONE},
    };
    QString method   = render_widget_->get_space_transform();
    s.spacial_method = method_from_str.at(method.toStdString());
    s.spacial_lambda = static_cast<float>(render_widget_->get_lambda()) * 1e-9f;
    s.spacial_z      = static_cast<float>(render_widget_->get_focus()) * 1e-3f;

    s.pixel_pitch_x = static_cast<float>(import_widget_->pixel_pitch_x_um() * 1e-6);
    s.pixel_pitch_y = static_cast<float>(import_widget_->pixel_pitch_y_um() * 1e-6);

    s.asp_padding_enabled = render_widget_->is_asp_padding_enabled();
    s.asp_padded_width    = render_widget_->get_asp_padded_width();
    s.asp_padded_height   = render_widget_->get_asp_padded_height();
  }
  {
    s.filter_2d           = render_widget_->is_filter_2d_enabled();
    s.filter_r_inner      = render_widget_->get_filter_inner();
    s.filter_r_outer      = render_widget_->get_filter_outer();
    s.filter_outer_auto   = render_widget_->filter_outer_auto();
    s.filter_smooth_inner = 0;
    s.filter_smooth_outer = 1;
  }
  {
    std::map<std::string, TimeMethod> method_from_str{
        {"None", TimeMethod::NONE},      {"Global PCA", TimeMethod::PRINCIPAL_COMPONENT_ANALYSIS},
        {"RFFT", TimeMethod::RFFT},      {"FFT", TimeMethod::FFT},
        {"LSCI (3D)", TimeMethod::NONE}, {"Local PCA", TimeMethod::NONE},
    };
    s.time_window       = render_widget_->get_time_window();
    s.time_stride       = render_widget_->get_time_stride();
    s.time_accumulation = kDefaultTimeAccumulation; // TODO: expose in UI
    QString method      = render_widget_->get_time_transform();
    s.time_method       = method_from_str.at(method.toStdString());
    s.time_x_begin      = view_widget_->get_x_origin();
    s.time_x_end        = s.time_x_begin + view_widget_->get_x_width();
    s.time_y_begin      = view_widget_->get_y_origin();
    s.time_y_end        = s.time_y_begin + view_widget_->get_y_width();
    s.time_z_begin      = view_widget_->get_z_origin();
    s.time_z_end        = s.time_z_begin + view_widget_->get_z_width();
  }

  // View Settings
  {
    std::map<std::string, MomentType> moment_from_str{
        {"M0", MomentType::M0},
        {"M1", MomentType::M1},
        {"M2", MomentType::M2},
    };
    const auto view_enabled = [this](const QString &id, bool fallback) {
      return display_workspace_ == nullptr ? fallback
                                           : display_workspace_->is_visualization_enabled(id);
    };

    s.view_3d_cuts              = view_enabled(QStringLiteral("xz_processed"), false) ||
                                  view_enabled(QStringLiteral("yz_processed"), false);
    s.raw_view                  = view_enabled(QStringLiteral("xy_raw"), false);
    s.moment_type               = moment_from_str.at(view_widget_->get_image_type().toStdString());
    s.view_raw_spectrum         = view_enabled(QStringLiteral("raw_spectrum"), false);
    s.view_processed_spectrum   = view_enabled(QStringLiteral("processed_spectrum"), false);
    s.view_zernike_metrics      = view_enabled(QStringLiteral("zernike_a4"), true);
    s.view_zernike_phase        = view_enabled(QStringLiteral("zernike_phase"), false);
    s.view_shack_hartmann       = view_enabled(QStringLiteral("shack_hartmann"), false);
    s.view_shack_hartmann_xcorr = view_enabled(QStringLiteral("shack_hartmann_xcorr"), false);
  }

  // Post-processing Settings
  {
    QString     appDataBase = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation);
    QString     appDataPath = appDataBase + "/" + QCoreApplication::applicationVersion();
    QString     convolutionsKernelsPath = appDataPath + "/" + "convolution_kernels/";
    std::string kernel_path             = convolutionsKernelsPath.toStdString() +
                                          render_widget_->get_convolution().toStdString() + ".json";

    s.pp_fft_shift = s.spacial_method == SpacialMethod::FRESNEL_DIFFRACTION;
    s.pp_flatfield = view_widget_->is_flatfield_enabled();
    s.pp_flatfield_cutoff_period_m =
        static_cast<float>(view_widget_->get_flatfield_cutoff_period_um() * 1e-6);
    s.pp_spatial_contrast   = render_widget_->is_spatial_contrast_enabled();
    s.pp_local_pca          = render_widget_->is_local_pca_enabled();
    s.local_pca_width_x     = render_widget_->is_local_pca_rectangular()
                                  ? render_widget_->get_local_pca_kernel_width()
                                  : render_widget_->get_local_pca_kernel();
    s.local_pca_width_y     = render_widget_->is_local_pca_rectangular()
                                  ? render_widget_->get_local_pca_kernel_height()
                                  : render_widget_->get_local_pca_kernel();
    s.local_pca_stride_x    = render_widget_->is_local_pca_rectangular()
                                  ? render_widget_->get_local_pca_step_width()
                                  : render_widget_->get_local_pca_stride();
    s.local_pca_stride_y    = render_widget_->is_local_pca_rectangular()
                                  ? render_widget_->get_local_pca_step_height()
                                  : render_widget_->get_local_pca_stride();
    s.local_pca_rank_factor = static_cast<float>(render_widget_->get_local_pca_rank_factor());
    s.pp_spatial_contrast_window_size = render_widget_->get_spatial_contrast_window_size();
    s.pp_spatial_contrast_dimensions  = render_widget_->get_spatial_contrast_dimensions();
    s.pp_spatial_contrast_method = render_widget_->get_spatial_contrast_method() == "FFT" ? 1 : 0;
    s.pp_spatial_contrast_display_max =
        static_cast<float>(render_widget_->get_spatial_contrast_display_max());
    s.pp_spatial_contrast_invert_display = render_widget_->is_spatial_contrast_display_inverted();
    s.pp_accumulation                    = static_cast<size_t>(view_widget_->get_accumulation());
    s.pp_convolution                     = render_widget_->get_convolution() != "None";
    s.pp_convolution_path                = kernel_path;
    s.pp_convolution_divide              = render_widget_->is_convolution_divide();
    s.pp_pctclip                         = view_widget_->is_pct_enabled();
    s.pp_pctclip_lower                   = kPctClipLowerPercent;
    s.pp_pctclip_upper                   = kPctClipUpperPercent;
    s.pp_pctclip_radius                  = view_widget_->get_pct_radius();
    s.pp_registration                    = view_widget_->is_registration_enabled();
    s.pp_registration_radius             = view_widget_->get_registration_radius();
  }

  // Recording Settings
  {
    if (export_widget_->isChecked()) {

      s.recording_method = export_widget_->get_image_type() == "Raw Image"
                               ? RecordingMethod::RAW
                               : RecordingMethod::PROCESSED;
    } else {
      s.recording_method = RecordingMethod::NONE;
    }
    s.recording_path                = export_widget_->get_file_path().toStdString();
    s.recording_count               = export_widget_->get_frame_count();
    s.recording_format              = export_widget_->get_format().toStdString();
    s.recording_codec               = export_widget_->get_codec().toStdString();
    s.recording_motion_compensation = export_widget_->is_motion_compensation_enabled();
    s.recording_motion_compensation_radius =
        static_cast<float>(export_widget_->get_motion_compensation_radius());
    s.recording_resize_algorithm = export_widget_->get_resize_algorithm().toStdString();
    s.recording_queue_count      = export_widget_->get_queue_count();
  }

  // Auto-Focus Settings
  {
    s.autofocus_enabled        = render_widget_->autofocus_widget()->is_enabled();
    s.autofocus_nb_subaps      = render_widget_->autofocus_widget()->get_nb_subaps();
    s.autofocus_nb_iter        = render_widget_->autofocus_widget()->get_nb_iter();
    s.autofocus_zernike_orders = std::vector<int>();
    s.autofocus_skip_subapertures_outside_pupil =
        render_widget_->autofocus_widget()->skip_subapertures_outside_pupil();
    s.autofocus_use_graph_laplacian = render_widget_->autofocus_widget()->use_graph_laplacian();

    if (render_widget_->autofocus_widget()->is_z2_enabled()) {
      s.autofocus_zernike_orders.push_back(2);
    }

    if (render_widget_->autofocus_widget()->is_z3_enabled()) {
      s.autofocus_zernike_orders.push_back(3);
    }

    if (render_widget_->autofocus_widget()->is_z4_enabled()) {
      s.autofocus_zernike_orders.push_back(4);
    }

    if (render_widget_->autofocus_widget()->is_z5_enabled()) {
      s.autofocus_zernike_orders.push_back(5);
    }

    if (render_widget_->autofocus_widget()->is_z6_enabled()) {
      s.autofocus_zernike_orders.push_back(6);
    }

    if (render_widget_->autofocus_widget()->is_z7_enabled()) {
      s.autofocus_zernike_orders.push_back(7);
    }

    if (render_widget_->autofocus_widget()->is_z8_enabled()) {
      s.autofocus_zernike_orders.push_back(8);
    }

    if (render_widget_->autofocus_widget()->is_z9_enabled()) {
      s.autofocus_zernike_orders.push_back(9);
    }

    if (render_widget_->autofocus_widget()->is_z10_enabled()) {
      s.autofocus_zernike_orders.push_back(10);
    }

    s.signal_plot_time_window_seconds = signal_plot_time_window_seconds_;
  }

  return s;
}

void MainWindow::set_pipeline_settings(const pipeline::Settings &s) {
  using namespace holovibes::pipeline;

  array_options_                   = ArrayProcessingOptions(s);
  signal_plot_time_window_seconds_ = s.signal_plot_time_window_seconds;

  // --- Pipeline queues ---
  {
    pipeline_queues_widget_->set_manual_queue_depths(s.manual_queue_depths);
  }

  // --- Import Settings ---
  {
    // Source: camera or file
    if (s.import_source == ImportSource::HOLOFILE) {
      import_widget_->set_camera_mode(false);
      import_widget_->set_file_path(QString::fromStdString(s.load_path.string()));
      import_widget_->set_fps_limit(s.load_fps_limit);
      import_widget_->set_start_index(static_cast<int>(s.load_begin));
      import_widget_->set_end_index(static_cast<int>(s.load_end));

      QString method;
      switch (s.load_method) {
      case LoadMethod::READ_LIVE:
        method = "Read Live";
        break;
      case LoadMethod::LOAD_IN_CPU:
        method = "Load in CPU RAM";
        break;
      case LoadMethod::LOAD_IN_GPU:
        method = "Load in GPU RAM";
        break;
      default:
        method = "Read Live";
        break;
      }
      import_widget_->set_load_method(method);
    } else {
      import_widget_->set_camera_mode(true);
      import_widget_->set_fps_limit(std::nullopt);

      QString source;
      switch (s.import_source) {
      case ImportSource::AMETEK_S710_EURESYS_COAXLINK_OCTO:
        source = "Ametek S710 Euresys Coaxlink Octo";
        break;
      case ImportSource::AMETEK_S711_EURESYS_COAXLINK_QSFP:
        source = "Ametek S711 Euresys Coaxlink QSFP+";
        break;
      case ImportSource::AMETEK_S991_EURESYS_COAXLINK_QSFP:
        source = "Ametek S991 Euresys Coaxlink QSFP+";
        break;
      default:
        source = "Ametek S710 Euresys Coaxlink Octo";
        break;
      }
      import_widget_->set_camera_type(source);
    }
    import_widget_->set_pixel_pitch_um(s.pixel_pitch_x * 1e6, s.pixel_pitch_y * 1e6);
    import_widget_->set_sampling_frequency_hz(s.input_sampling_frequency_hz);
  }

  // --- Image Rendering Settings ---
  {
    QString method;
    switch (s.spacial_method) {
    case SpacialMethod::FRESNEL_DIFFRACTION:
      method = "Fresnel Diffraction";
      break;
    case SpacialMethod::ANGULAR_SPECTRUM:
      method = "Angular Spectrum";
      break;
    default:
      method = "None";
      break;
    }
    pipeline_queues_widget_->set_input_batch_size(s.load_batch);
    render_widget_->set_space_transform(method);
    render_widget_->set_lambda(s.spacial_lambda * 1e9); // nm
    render_widget_->set_focus(s.spacial_z * 1e3);       // mm
    render_widget_->set_asp_padding_enabled(s.asp_padding_enabled);
    render_widget_->set_asp_padded_width(s.asp_padded_width);
    render_widget_->set_asp_padded_height(s.asp_padded_height);
  }
  {
    render_widget_->set_filter_2d_enabled(s.filter_2d);
    render_widget_->set_filter_inner(s.filter_r_inner);
    render_widget_->set_filter_outer(s.filter_r_outer, s.filter_outer_auto);
    // smooth_inner/smooth_outer omitted since not exposed in UI
  }
  {
    QString method;
    switch (s.time_method) {
    case TimeMethod::PRINCIPAL_COMPONENT_ANALYSIS:
      method = "Global PCA";
      break;
    case TimeMethod::RFFT:
      method = "RFFT";
      break;
    case TimeMethod::FFT:
      method = "FFT";
      break;
    default:
      method = "None";
      break;
    }
    if (s.pp_local_pca)
      method = "Local PCA";
    render_widget_->set_time_transform(method);
    render_widget_->set_time_window(static_cast<int>(s.time_window));
    render_widget_->set_time_stride(static_cast<int>(s.time_stride));
    render_widget_->set_local_pca_parameters(s.local_pca_width_x, s.local_pca_stride_x,
                                             s.local_pca_rank_factor);

    view_widget_->set_x_origin(s.time_x_begin);
    view_widget_->set_x_width(s.time_x_end - s.time_x_begin);
    view_widget_->set_y_origin(s.time_y_begin);
    view_widget_->set_y_width(s.time_y_end - s.time_y_begin);
    view_widget_->set_z_band(s.time_z_begin, s.time_z_end - s.time_z_begin);
  }

  // --- View Settings ---
  {
    if (display_workspace_ != nullptr) {
      display_workspace_->set_visualization_enabled(QStringLiteral("xy_raw"), s.raw_view);
      display_workspace_->set_visualization_enabled(QStringLiteral("raw_spectrum"),
                                                    s.view_raw_spectrum);
      display_workspace_->set_visualization_enabled(QStringLiteral("processed_spectrum"),
                                                    s.view_processed_spectrum);
      display_workspace_->set_visualization_enabled(QStringLiteral("zernike_a4"),
                                                    s.view_zernike_metrics);
      display_workspace_->set_visualization_enabled(QStringLiteral("zernike_phase"),
                                                    s.view_zernike_phase);
      display_workspace_->set_visualization_enabled(QStringLiteral("shack_hartmann"),
                                                    s.view_shack_hartmann);
      display_workspace_->set_visualization_enabled(QStringLiteral("shack_hartmann_xcorr"),
                                                    s.view_shack_hartmann_xcorr);
      display_workspace_->set_visualization_enabled(QStringLiteral("xz_processed"), s.view_3d_cuts);
      display_workspace_->set_visualization_enabled(QStringLiteral("yz_processed"), s.view_3d_cuts);
    }
  }

  // --- Post-processing Settings ---
  {
    view_widget_->set_flatfield_enabled(s.pp_flatfield);
    view_widget_->set_flatfield_cutoff_period_um(s.pp_flatfield_cutoff_period_m * 1e6);
    render_widget_->set_spatial_contrast_mode(s.pp_spatial_contrast,
                                              s.pp_spatial_contrast_dimensions);
    render_widget_->set_local_pca_mode(s.pp_local_pca);
    render_widget_->set_local_pca_rectangular(s.local_pca_width_x != s.local_pca_width_y ||
                                              s.local_pca_stride_x != s.local_pca_stride_y);
    render_widget_->set_local_pca_kernel_width(s.local_pca_width_x);
    render_widget_->set_local_pca_kernel_height(s.local_pca_width_y);
    render_widget_->set_local_pca_step_width(s.local_pca_stride_x);
    render_widget_->set_local_pca_step_height(s.local_pca_stride_y);
    render_widget_->set_spatial_contrast_window_size(s.pp_spatial_contrast_window_size);
    render_widget_->set_spatial_contrast_method(s.pp_spatial_contrast_method == 1 ? "FFT"
                                                                                  : "Kernel");
    render_widget_->set_spatial_contrast_display_max(s.pp_spatial_contrast_display_max);
    render_widget_->set_spatial_contrast_display_inverted(s.pp_spatial_contrast_invert_display);
    view_widget_->set_accumulation(static_cast<int>(s.pp_accumulation));
    render_widget_->set_convolution_divide(s.pp_convolution_divide);

    // Select convolution kernel name from path
    QString convName = "None";
    if (s.pp_convolution && !s.pp_convolution_path.empty()) {
      auto fileName = QFileInfo(QString::fromStdString(s.pp_convolution_path)).baseName();
      convName      = fileName;
    }
    render_widget_->set_convolution(convName);

    view_widget_->set_pct_radius(s.pp_pctclip_radius);
    view_widget_->set_pct_enabled(s.pp_pctclip);
    view_widget_->set_registration_enabled(s.pp_registration);
    view_widget_->set_registration_radius(s.pp_registration_radius);
  }

  // --- Recording Settings ---
  {
    export_widget_->set_file_path(QString::fromStdString(s.recording_path.string()));
    export_widget_->set_frame_count(static_cast<int>(s.recording_count));
    const auto format_index =
        export_widget_->format_combo()->findData(QString::fromStdString(s.recording_format));
    if (format_index >= 0) {
      export_widget_->format_combo()->setCurrentIndex(format_index);
    }
    const auto codec_index =
        export_widget_->codec_combo()->findData(QString::fromStdString(s.recording_codec));
    if (codec_index >= 0) {
      export_widget_->codec_combo()->setCurrentIndex(codec_index);
    }
    export_widget_->set_motion_compensation_enabled(s.recording_motion_compensation);
    export_widget_->set_motion_compensation_radius(s.recording_motion_compensation_radius);
    export_widget_->set_resize_algorithm(QString::fromStdString(s.recording_resize_algorithm));
    // recording_method not exposed (always RAW in get_pipeline_settings)
  }

  // --- Auto-Focus Settings ---
  {
    auto *autofocus = render_widget_->autofocus_widget();
    autofocus->set_enabled(s.autofocus_enabled);
    autofocus->nb_subaps_spin()->setValue(s.autofocus_nb_subaps);
    autofocus->nb_iter_spin()->setValue(s.autofocus_nb_iter);
    autofocus->set_skip_subapertures_outside_pupil(s.autofocus_skip_subapertures_outside_pupil);
    autofocus->set_use_graph_laplacian(s.autofocus_use_graph_laplacian);
  }

  configure_unsupported_features();
}

std::string MainWindow::get_selected_camera_config_path() {
  QString     appDataBase      = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation);
  QString     appDataPath      = appDataBase + "/" + QCoreApplication::applicationVersion();
  QString     cameraConfigPath = appDataPath + "/" + "camera_configs/";
  std::string config_path =
      cameraConfigPath.toStdString() + import_widget_->get_camera_config().toStdString() + ".json";
  return config_path;
}

} // namespace holovibes::ui
