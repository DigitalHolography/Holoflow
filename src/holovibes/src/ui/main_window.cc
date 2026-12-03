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

#include <QAction>
#include <QBoxLayout>
#include <QCheckBox>
#include <QCloseEvent>
#include <QComboBox>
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
#include <QMenuBar>
#include <QMessageBox>
#include <QProgressBar>
#include <QPushButton>
#include <QRegularExpression>
#include <QResizeEvent>
#include <QSaveFile>
#include <QScopedValueRollback>
#include <QScrollArea>
#include <QScrollBar>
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
#include <QtConcurrent>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>

#include "bug.hh"
#include "holocam/camera_info.hh"
#include "holofile/holofile.hh"
#include "holotask/sinks/ffmpeg_formats.hh"
#include "logger.hh"
#include "settings_loader.hh"
#include "ui/advanced_settings_dialog.hh"
#include "ui/graph_visualizer_widget.hh"
#include "ui/preferences_dialog.hh"
#include "ui/settings_file_ui_state.hh"
#include "ui/update_checker.hh"
#include "ui/visualization_workspace.hh"
#include "ui/widgets/collapsible_section.hh"
#include "ui/widgets/selected_widget_settings_panel.hh"
#include "ui/widgets/tensor_display_widget.hh"
#include "ui/widgets/zernike_history_widget.hh"

namespace {

// Stack the complete processing column below acquisition when the splitter narrows controls.
class ControlsColumnResizer final : public QObject {
public:
  ControlsColumnResizer(QBoxLayout *layout, QWidget *divider, QObject *parent)
      : QObject(parent), layout_(layout), divider_(divider) {}

protected:
  bool eventFilter(QObject *watched, QEvent *event) override {
    if (event->type() == QEvent::Resize) {
      const int  width     = static_cast<QResizeEvent *>(event)->size().width();
      const bool stacked   = width < (layout_->direction() == QBoxLayout::TopToBottom ? 700 : 680);
      const auto direction = stacked ? QBoxLayout::TopToBottom : QBoxLayout::LeftToRight;
      if (layout_->direction() != direction) {
        layout_->setDirection(direction);
      }
      divider_->setVisible(!stacked);
    }
    return QObject::eventFilter(watched, event);
  }

private:
  QBoxLayout *layout_;
  QWidget    *divider_;
};

static const std::map<std::string, std::string> camera_type_to_config_key{
    {"Ametek S710 Euresys Coaxlink Octo", "s710"},
    {"Ametek S711 Euresys Coaxlink QSFP+", "s711"},
    {"Ametek S991 Euresys Coaxlink QSFP+", "s991"},
};

constexpr int        kLargeSpinMax             = 1024 * 1024;
constexpr int        kTopBarHeight             = 30;
constexpr auto       kDefaultSamplingFrequency = 37'000.0;
constexpr auto       kKeepCurrentConfigKey     = "preferences/always_keep_current_config";
constexpr auto       kSaveControlsLayoutKey    = "preferences/save_controls_layout_on_exit";
constexpr std::array kControlsGroupIds{"import",          "export",          "view",
                                       "post_processing", "image_rendering", "pipeline_queues",
                                       "auto_focus"};
constexpr auto       kAutoProcessedRecordCountKey = "preferences/auto_processed_record_count";
constexpr auto       kLastSettingsFileKey         = "settings/last_file";

QString settings_directory() {
  return QDir(QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation))
      .filePath(QCoreApplication::applicationVersion() + QStringLiteral("/saved_settings"));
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
  spin_box->setRange(minimum, maximum);
  spin_box->setSingleStep(step);
  spin_box->setDecimals(decimals);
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

QString format_frequency(double value) { return QString("%1 Hz").arg(format_decimal(value, 3)); }

struct FieldBinding {
  holovibes::pipeline::SettingsField field;
  QWidget                           *widget;
};

QString to_qstring(holovibes::pipeline::ValidationSeverity severity) {
  switch (severity) {
  case holovibes::pipeline::ValidationSeverity::Warning:
    return "Warning";
  case holovibes::pipeline::ValidationSeverity::Error:
    return "Error";
  }

  HOLOVIBES_UNREACHABLE();
}

QString build_field_tooltip(const holovibes::pipeline::FieldHelp                        &help,
                            std::span<const holovibes::pipeline::ValidationIssue *const> issues) {
  QStringList lines;
  lines << QString::fromStdString(help.title);
  lines << "";
  lines << QString::fromStdString(help.description);

  if (!help.constraints.empty()) {
    lines << "";
    lines << "Constraints:";
    for (const auto *constraint : help.constraints) {
      lines << QString("- %1").arg(constraint);
    }
  }

  if (!issues.empty()) {
    lines << "";
    lines << "Current issues:";
    for (const auto *issue : issues) {
      lines << QString("- %1: %2")
                   .arg(to_qstring(issue->severity), QString::fromStdString(issue->message));
    }
  }

  return lines.join('\n');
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

    start_frequency_spin_ =
        create_double_spin_box(this, -1.0e12, 1.0e12, 1.0, start_frequency_hz, 2);
    start_frequency_spin_->setSuffix(" Hz");
    input_form->addRow(tr("F0"), start_frequency_spin_);

    end_frequency_spin_ = create_double_spin_box(this, -1.0e12, 1.0e12, 1.0, end_frequency_hz, 2);
    end_frequency_spin_->setSuffix(" Hz");
    input_form->addRow(tr("F1"), end_frequency_spin_);

    transform_combo_ = create_combo_box(this, QStringList{"RFFT", "FFT"});
    if (time_transform == "FFT") {
      transform_combo_->setCurrentText("FFT");
    }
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
    const int    max_positive_bin = window_size / 2;
    const int    max_pipeline_end = max_positive_bin + 1;

    const bool endpoints_in_range = range_end_hz <= nyquist_hz;
    const auto rounded_start      = std::llround(range_start_hz / bin_spacing_hz);
    const auto rounded_end        = std::llround(range_end_hz / bin_spacing_hz);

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

    const bool    fft_transform      = is_fft_transform();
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
      message_label_->setText(tr("Frequency range is outside the Nyquist range of +/- %1.")
                                  .arg(format_frequency(nyquist_hz)));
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
  setup_main_layout();
  initialize_display_widgets();
  restore_persistent_state();
  current_mode_ = QStringLiteral("__defaults");
  save_persistent_state(true);
  current_mode_.clear();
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

  auto *session_bar = new QFrame(central_widget);
  session_bar->setObjectName("sessionBar");
  session_bar->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
  session_bar->setFixedHeight(kTopBarHeight);
  auto *session_layout = new QHBoxLayout(session_bar);
  session_layout->setContentsMargins(8, 2, 8, 2);
  session_layout->setSpacing(6);

  auto *patient_label = new QLabel("Patient", session_bar);
  patient_line_edit_  = new QLineEdit(session_bar);
  patient_line_edit_->setObjectName("patientField");
  patient_line_edit_->setText("PATIENT");
  patient_line_edit_->setPlaceholderText("PATIENT");
  patient_line_edit_->setMinimumWidth(180);
  patient_line_edit_->setMaximumWidth(260);

  auto *eye_label = new QLabel("Eye", session_bar);
  eye_side_combo_ = create_combo_box(session_bar, QStringList{"NA", "OD", "OS", "OU"});
  eye_side_combo_->setObjectName("eyeSideField");
  eye_side_combo_->setToolTip(
      "Eye side used in recording file names. OD: right eye, OS: left eye, OU: both eyes, NA: not "
      "specified.");

  auto *session_label  = new QLabel("Session", session_bar);
  session_value_label_ = new QLabel(session_date_, session_bar);
  session_value_label_->setObjectName("sessionValue");

  auto *next_acquisition_label = new QLabel("Next Acquisition", session_bar);
  acquisition_value_label_     = new QLabel(acquisition_label(next_acquisition_id_), session_bar);
  acquisition_value_label_->setObjectName("sessionValue");

  session_layout->addWidget(patient_label);
  session_layout->addWidget(patient_line_edit_);
  session_layout->addSpacing(8);
  session_layout->addWidget(eye_label);
  session_layout->addWidget(eye_side_combo_);
  session_layout->addSpacing(16);
  session_layout->addWidget(session_label);
  session_layout->addWidget(session_value_label_);
  session_layout->addSpacing(16);
  session_layout->addWidget(next_acquisition_label);
  session_layout->addWidget(acquisition_value_label_);
  session_layout->addStretch(1);

  update_indicator_ = new QToolButton(session_bar);
  update_indicator_->setObjectName("updateIndicator");
  update_indicator_->setToolButtonStyle(Qt::ToolButtonTextBesideIcon);
  update_indicator_->setIcon(
      QIcon(QStringLiteral(":/resources/holovibes/assets/download_update.svg")));
  update_indicator_->setIconSize(QSize(14, 14));
  update_indicator_->setCursor(Qt::PointingHandCursor);
  update_indicator_->setVisible(false);
  update_indicator_->setToolTip(tr("Open the Holoflow release page"));
  session_layout->addWidget(update_indicator_);
  main_layout->addWidget(session_bar, 0);

  render_widget_          = new ImageRenderingWidget(this);
  pipeline_queues_widget_ = new PipelineQueuesWidget(this);
  view_widget_            = new ViewWidget(this);
  connect(render_widget_->lscsi_mode_combo(), qOverload<int>(&QComboBox::currentIndexChanged), this,
          [this](int index) {
            lscsi_dimensions_ = index == 0 ? 2 : 3;
            update_processed_recording_frame_count();
          });
  connect(view_widget_->z_spin(), qOverload<int>(&QSpinBox::valueChanged),
          render_widget_->doppler_z_spin(), &QSpinBox::setValue);
  connect(render_widget_->doppler_z_spin(), qOverload<int>(&QSpinBox::valueChanged),
          view_widget_->z_spin(), &QSpinBox::setValue);
  connect(view_widget_->z_width_spin(), qOverload<int>(&QSpinBox::valueChanged),
          render_widget_->doppler_z_width_spin(), &QSpinBox::setValue);
  connect(render_widget_->doppler_z_width_spin(), qOverload<int>(&QSpinBox::valueChanged),
          view_widget_->z_width_spin(), &QSpinBox::setValue);
  import_widget_ = new ImportWidget(this);
  export_widget_ = new ExportWidget(this);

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
  start_command_button_->setObjectName("primaryCommand");
  record_command_button_->setObjectName("recordCommand");

  command_layout->addWidget(start_command_button_);
  command_layout->addWidget(stop_command_button_);
  command_layout->addSpacing(8);
  command_layout->addWidget(record_command_button_);
  command_layout->addWidget(stop_record_command_button_);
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
  main_layout->addWidget(command_bar, 0);

  connect(start_command_button_, &QPushButton::clicked, this, &MainWindow::on_import_start_clicked);
  connect(stop_command_button_, &QPushButton::clicked, this, &MainWindow::on_import_stop_clicked);
  connect(record_command_button_, &QPushButton::clicked, this,
          &MainWindow::on_export_record_clicked);
  connect(stop_record_command_button_, &QPushButton::clicked, this,
          &MainWindow::on_export_stop_clicked);
  connect(update_indicator_, &QToolButton::clicked, this, [this]() {
    if (available_update_url_.isValid()) {
      QDesktopServices::openUrl(available_update_url_);
    }
  });

  auto *content_splitter = new QSplitter(Qt::Horizontal, central_widget);
  controls_splitter_     = content_splitter;
  content_splitter->setChildrenCollapsible(false);
  main_layout->addWidget(content_splitter, 1);

  auto *controls_content = new QWidget();
  controls_content->setObjectName("controlsContent");
  controls_content->setSizePolicy(QSizePolicy::Preferred, QSizePolicy::Preferred);
  auto *controls_layout = new QHBoxLayout(controls_content);
  controls_layout->setContentsMargins(0, 0, 0, 0);
  controls_layout->setSpacing(12);
  controls_layout->setSizeConstraint(QLayout::SetNoConstraint);

  auto *acquisition_column = new QWidget(controls_content);
  acquisition_column->setObjectName("controlsColumn");
  auto *acquisition_layout = new QVBoxLayout(acquisition_column);
  acquisition_layout->setContentsMargins(0, 0, 0, 0);
  acquisition_layout->setSpacing(12);
  auto *import_group = new CollapsibleSection(tr("Import"), acquisition_column);
  import_group->setObjectName(QStringLiteral("import"));
  import_group->setContentWidget(import_widget_);
  acquisition_layout->addWidget(import_group);
  auto *export_group = new CollapsibleSection(tr("Export"), acquisition_column);
  export_group->setObjectName(QStringLiteral("export"));
  export_group->setContentWidget(export_widget_);
  acquisition_layout->addWidget(export_group);
  auto *view_group = new CollapsibleSection(tr("View"), acquisition_column);
  view_group->setObjectName(QStringLiteral("view"));
  view_group->setContentWidget(view_widget_);
  acquisition_layout->addWidget(view_group);
  auto *post_processing_group = new CollapsibleSection(tr("Post Processing"), acquisition_column);
  post_processing_group->setObjectName(QStringLiteral("post_processing"));
  post_processing_group->setContentWidget(view_widget_->post_processing_group());
  acquisition_layout->addWidget(post_processing_group);
  acquisition_layout->addStretch(1);

  auto *processing_column = new QWidget(controls_content);
  processing_column->setObjectName("controlsColumn");
  auto *processing_layout = new QVBoxLayout(processing_column);
  processing_layout->setContentsMargins(0, 0, 0, 0);
  processing_layout->setSpacing(12);
  auto *render_group = new CollapsibleSection(tr("Image Rendering"), processing_column);
  render_group->setObjectName(QStringLiteral("image_rendering"));
  render_group->setContentWidget(render_widget_);
  processing_layout->addWidget(render_group);
  auto *pipeline_queues_group = new CollapsibleSection(tr("Pipeline Queues"), processing_column);
  pipeline_queues_group->setObjectName(QStringLiteral("pipeline_queues"));
  pipeline_queues_group->setContentWidget(pipeline_queues_widget_);
  processing_layout->addWidget(pipeline_queues_group);
  auto *autofocus_group = new CollapsibleSection(tr("Auto Focus"), processing_column);
  autofocus_group->setObjectName(QStringLiteral("auto_focus"));
  autofocus_group->setContentWidget(render_widget_->autofocus_widget());
  processing_layout->addWidget(autofocus_group);
  processing_layout->addStretch(1);

  auto *controls_divider = new QFrame(controls_content);
  controls_divider->setObjectName("controlsColumnDivider");
  controls_divider->setFixedWidth(1);
  controls_divider->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Expanding);

  controls_layout->addWidget(acquisition_column);
  controls_layout->addWidget(controls_divider);
  controls_layout->addWidget(processing_column);

  auto *controls_scroll = new QScrollArea();
  controls_scroll->setObjectName("controlsScrollArea");
  controls_scroll->viewport()->setObjectName("controlsScrollViewport");
  controls_scroll->setWidgetResizable(true);
  controls_scroll->setFrameShape(QFrame::NoFrame);
  controls_scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAsNeeded);
  controls_scroll->setWidget(controls_content);
  controls_scroll->viewport()->installEventFilter(
      new ControlsColumnResizer(controls_layout, controls_divider, controls_scroll));
  const int controls_width =
      std::max(controls_content->sizeHint().width() +
                   controls_scroll->verticalScrollBar()->sizeHint().width() + 12,
               700);
  controls_scroll->setMinimumWidth(280);
  controls_scroll->setSizePolicy(QSizePolicy::Preferred, QSizePolicy::Expanding);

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
  content_splitter->addWidget(controls_scroll);
  content_splitter->addWidget(display_workspace_);
  content_splitter->addWidget(right_sidebar_);
  content_splitter->setStretchFactor(0, 0);
  content_splitter->setStretchFactor(1, 1);
  content_splitter->setStretchFactor(2, 0);
  content_splitter->setSizes({controls_width, 1000, right_sidebar_width});
  connect(content_splitter, &QSplitter::splitterMoved, this,
          [this](int, int) { splitter_manually_resized_ = true; });

  for (auto *group : {import_group, export_group, view_group, post_processing_group, render_group,
                      pipeline_queues_group, autofocus_group}) {
    connect(group, &CollapsibleSection::expandedChanged, controls_content,
            [controls_content]() { controls_content->updateGeometry(); });
  }

  connect(patient_line_edit_, &QLineEdit::textChanged, this,
          &MainWindow::update_recording_path_preview);
  connect(eye_side_combo_, qOverload<int>(&QComboBox::currentIndexChanged), this,
          [this](int) { update_recording_path_preview(); });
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
  const bool registration_enabled    = !lscsi_mode_ && view_widget_->is_registration_enabled();

  const auto autofocus_message = tr("Enable Auto Focus to generate this visualization.");
  const auto zernike_order_message =
      tr("Select at least one Zernike coefficient to generate the metrics plot.");
  const auto xcorr_message =
      tr("Cross-correlation is available only in Single reference slope recovery mode.");
  const auto spectrum_message =
      tr("Spectrum visualizations are not generated by the current pipeline.");
  const auto cuts_message =
      tr("3D cut visualizations are not currently supported by the pipeline.");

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
      {"xz_processed", {false, cuts_message}},
      {"yz_processed", {false, cuts_message}},
      {"pipeline_graph", {true, {}}},
  });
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

QString MainWindow::sanitize_recording_token(const QString &value) const {
  QString token = value.trimmed();
  if (token.isEmpty()) {
    token = "PATIENT";
  }

  token.replace(QRegularExpression(R"(\s+)"), "_");
  token.remove(QRegularExpression(R"([^A-Za-z0-9_-])"));
  token = token.left(64);

  if (token.isEmpty()) {
    token = "PATIENT";
  }

  return token;
}

QString MainWindow::find_patient(QString name) const {
  return name.replace("{patient}", sanitize_recording_token(patient_line_edit_->text()),
                      Qt::CaseInsensitive);
}

QString MainWindow::find_date(QString name) const {
  return name.replace("{date}", session_date_, Qt::CaseInsensitive);
}

QString MainWindow::find_eye(QString name) const {
  return name.replace("{eye}", sanitize_recording_token(eye_side_combo_->currentText()),
                      Qt::CaseInsensitive);
}

QString MainWindow::recording_file_name(int acquisition_id) const {
  QString name = export_widget_->get_file_name_template();
  name         = find_patient(name);
  name         = find_date(name);
  name         = find_eye(name);
  name         = QFileInfo(name).fileName();
  if (name.isEmpty()) {
    name = "recording";
  }
  const QString format      = export_widget_->get_format();
  const auto   *format_info = holotask::sinks::ffmpeg_format(format.toStdString());
  const QString extension =
      format_info == nullptr
          ? QStringLiteral("holo")
          : QString::fromUtf8(format_info->extension.data(), format_info->extension.size());
  return QString("%1_%2.%3").arg(name, acquisition_label(acquisition_id), extension);
}

QString MainWindow::acquisition_label(int acquisition_id) const {
  return QString("AQ%1").arg(std::max(acquisition_id, 1), 3, 10, QChar('0'));
}

void MainWindow::update_acquisition_label() {
  if (acquisition_value_label_ != nullptr) {
    acquisition_value_label_->setText(acquisition_label(next_acquisition_id_));
  }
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

  export_widget_->set_file_path(
      QDir(directory).filePath(recording_file_name(next_acquisition_id_)));
  update_acquisition_label();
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

void MainWindow::refresh_command_bar() {
  if (start_command_button_ == nullptr || import_widget_ == nullptr || render_widget_ == nullptr ||
      view_widget_ == nullptr || export_widget_ == nullptr) {
    return;
  }

  const QString primary_action = pipeline_running_  ? QStringLiteral("Pause")
                                 : pipeline_paused_ ? QStringLiteral("Resume")
                                                    : QStringLiteral("Start");
  import_widget_->start_button()->setText(primary_action);
  start_command_button_->setText(primary_action);
  start_command_button_->setEnabled(import_widget_->start_button()->isEnabled());
  stop_command_button_->setEnabled(import_widget_->stop_button()->isEnabled());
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

void MainWindow::save_persistent_state(bool mode_only) {
  QSettings settings;

  if (!mode_only) {
    settings.beginGroup("preferences");
    settings.setValue("dump_runtime_failure_graphs",
                      pipeline_manager_ ? pipeline_manager_->dump_runtime_failure_graphs()
                                        : dump_runtime_failure_graphs_);
    settings.endGroup();

    const bool save_controls_layout = settings.value(kSaveControlsLayoutKey, false).toBool();
    settings.beginGroup("main_window");
    settings.setValue("geometry", saveGeometry());
    if (save_controls_layout) {
      settings.beginGroup("controls_layout");
      settings.setValue("splitter_state", controls_splitter_->saveState());
      for (const char *id : kControlsGroupIds) {
        if (auto *group = findChild<CollapsibleSection *>(QString::fromLatin1(id))) {
          settings.setValue(QStringLiteral("expanded/%1").arg(QLatin1String(id)),
                            group->isExpanded());
        }
      }
      settings.endGroup();
    }
    settings.endGroup();
  }
  if (current_mode_.isEmpty())
    return;
  settings.beginGroup("modes");
  settings.beginGroup(current_mode_);

  settings.beginGroup("session");
  settings.setValue("patient", patient_line_edit_->text());
  settings.setValue("eye_side", eye_side_combo_->currentText());
  settings.endGroup();

  settings.beginGroup("import");
  settings.setValue("camera_mode", import_widget_->is_camera_mode());
  settings.setValue("file_path", import_widget_->get_file_path());
  settings.setValue("fps_limit", import_widget_->get_fps_limit().value_or(0));
  settings.setValue("sampling_frequency_hz", import_widget_->get_sampling_frequency_hz());
  settings.setValue("start_index", import_widget_->get_start_index());
  settings.setValue("end_index", import_widget_->get_end_index());
  settings.setValue("load_method", import_widget_->get_load_method());
  settings.setValue("camera_type", import_widget_->get_camera_type());
  settings.setValue("camera_config", import_widget_->get_camera_config());
  settings.endGroup();

  settings.beginGroup("pipeline_queues");
  settings.setValue("automatic", pipeline_queues_widget_->is_queue_sizing_auto());
  settings.setValue("max_vram_percent", pipeline_queues_widget_->max_vram_percent());
  settings.setValue("max_ram_percent", pipeline_queues_widget_->max_ram_percent());
  settings.setValue("target_frames_per_batch", pipeline_queues_widget_->target_frames_per_batch());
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
  settings.endGroup();

  settings.sync();
}

void MainWindow::restore_persistent_state(bool mode_only) {
  QSettings           settings;
  std::optional<bool> legacy_raw_view;
  std::optional<bool> legacy_raw_spectrum;
  std::optional<bool> legacy_processed_spectrum;
  std::optional<bool> legacy_3d_cuts;
  std::optional<bool> legacy_zernike_metrics;
  std::optional<bool> legacy_zernike_phase;
  std::optional<bool> legacy_shack_hartmann;
  std::optional<bool> legacy_shack_hartmann_xcorr;

  if (!mode_only) {
    settings.beginGroup("preferences");
    dump_runtime_failure_graphs_ = settings.value("dump_runtime_failure_graphs", false).toBool();
    settings.endGroup();

    const bool save_controls_layout = settings.value(kSaveControlsLayoutKey, false).toBool();
    settings.beginGroup("main_window");
    if (settings.contains("geometry")) {
      geometry_restored_ = restoreGeometry(settings.value("geometry").toByteArray());
    }
    if (save_controls_layout) {
      settings.beginGroup("controls_layout");
      const QByteArray splitter_state = settings.value("splitter_state").toByteArray();
      if (!splitter_state.isEmpty()) {
        const QSignalBlocker blocker(controls_splitter_);
        splitter_manually_resized_ = controls_splitter_->restoreState(splitter_state);
      }
      for (const char *id : kControlsGroupIds) {
        if (auto *group = findChild<CollapsibleSection *>(QString::fromLatin1(id))) {
          const bool expanded =
              settings.value(QStringLiteral("expanded/%1").arg(QLatin1String(id)), true).toBool();
          group->setExpanded(expanded);
        }
      }
      settings.endGroup();
    }
    settings.endGroup();
  }
  if (current_mode_.isEmpty())
    return;
  settings.beginGroup("modes");
  settings.beginGroup(current_mode_);
  display_workspace_->restore_persistent_state(settings);

  settings.beginGroup("session");
  patient_line_edit_->setText(settings.value("patient", patient_line_edit_->text()).toString());
  restore_combo_text(settings, "eye_side", eye_side_combo_);
  settings.endGroup();

  settings.beginGroup("import");
  import_widget_->set_camera_mode(
      settings.value("camera_mode", import_widget_->is_camera_mode()).toBool());
  import_widget_->set_file_path(
      settings.value("file_path", import_widget_->get_file_path()).toString());
  import_widget_->set_fps_limit(settings.value("fps_limit", 0).toInt());
  import_widget_->set_start_index(
      settings.value("start_index", import_widget_->get_start_index()).toInt());
  import_widget_->set_end_index(
      settings.value("end_index", import_widget_->get_end_index()).toInt());
  restore_combo_text(settings, "load_method", import_widget_->load_method_combo());
  restore_combo_text(settings, "camera_type", import_widget_->camera_combo());
  restore_combo_text(settings, "camera_config", import_widget_->camera_config_combo());
  import_widget_->set_sampling_frequency_hz(
      settings.value("sampling_frequency_hz", import_widget_->get_sampling_frequency_hz())
          .toDouble());
  settings.endGroup();

  settings.beginGroup("pipeline_queues");
  pipeline_queues_widget_->set_queue_sizing_auto(
      settings.value("automatic", pipeline_queues_widget_->is_queue_sizing_auto()).toBool());
  pipeline_queues_widget_->set_planner_settings(
      settings.value("max_vram_percent", pipeline_queues_widget_->max_vram_percent()).toInt(),
      settings.value("max_ram_percent", pipeline_queues_widget_->max_ram_percent()).toInt(),
      settings.value("target_frames_per_batch", pipeline_queues_widget_->target_frames_per_batch())
          .toInt());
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
  render_widget_->set_filter_outer(
      settings.value("filter_outer", render_widget_->get_filter_outer()).toInt());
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
  view_widget_->set_z_origin(settings.value("z_origin", view_widget_->get_z_origin()).toInt());
  view_widget_->set_z_width(settings.value("z_width", view_widget_->get_z_width()).toInt());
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

  export_widget_->set_camera_recording_enabled(import_widget_->is_camera_mode());
  settings.endGroup();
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
  connect(graph_visualizer_widget_, &GraphVisualizerWidget::reload_requested, this,
          &MainWindow::show_pipeline_graph);
  connect(graph_visualizer_widget_, &GraphVisualizerWidget::open_file_requested, this,
          &MainWindow::open_dot_file);
  connect(display_workspace_, &VisualizationWorkspace::visualization_preferences_changed, this,
          &MainWindow::refresh_visualization_availability);

  connect(render_widget_, &ImageRenderingWidget::settings_changed, this,
          &MainWindow::refresh_visualization_availability);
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
            xy_processed_widget_->set_registration_ellipse_enabled(checked);
            if (checked) {
              xy_processed_widget_->set_registration_ellipse_radius(
                  view_widget_->get_registration_radius());
            }
          });
  connect(view_widget_->registration_radius(), qOverload<double>(&QDoubleSpinBox::valueChanged),
          this, [this](double value) {
            if (view_widget_->is_registration_ellipse_enabled()) {
              xy_processed_widget_->set_registration_ellipse_radius(value);
            }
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

  connect(
      pipeline_manager_, &pipeline::Manager::auto_plan_updated, this,
      [this](const QStringList &queues, qulonglong target, qulonglong source) {
        pipeline_queues_widget_->set_auto_plan(queues, static_cast<int>(target),
                                               static_cast<int>(source));
      },
      Qt::QueuedConnection);
  connect(pipeline_queues_widget_, &PipelineQueuesWidget::copy_auto_values_requested, this,
          [this]() {
            const int batch = pipeline_queues_widget_->apply_auto_values();
            if (batch > 0) {
              const QSignalBlocker blocker(pipeline_queues_widget_->input_batch_size_spin());
              pipeline_queues_widget_->set_input_batch_size(batch);
            }
            emit pipeline_queues_widget_->settings_changed();
          });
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
  pipeline_queues_widget_->set_input_batch_available(!import_widget_->is_camera_mode());
  connect(import_widget_, &ImportWidget::settings_changed, this, [this]() {
    pipeline_queues_widget_->set_input_batch_available(!import_widget_->is_camera_mode());
  });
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
  connect(settings_menu->addAction(tr("Advanced Settings...")), &QAction::triggered, this,
          &MainWindow::show_advanced_settings);
  settings_menu->addSeparator();
  connect(settings_menu->addAction(tr("Save Settings File...")), &QAction::triggered, this,
          &MainWindow::save_settings_file);
  connect(settings_menu->addAction(tr("Load Settings File...")), &QAction::triggered, this,
          &MainWindow::load_settings_file);
  auto *preferences = file_menu->addAction(tr("Preferences"));
  preferences->setShortcut(QKeySequence(QStringLiteral("Ctrl+Alt+P")));
  preferences->setShortcutContext(Qt::ApplicationShortcut);
  connect(preferences, &QAction::triggered, this, &MainWindow::show_preferences);

  auto *view_menu = menuBar()->addMenu(tr("&View"));
  display_workspace_->populate_view_menu(view_menu);
  view_menu->addSeparator();
  auto *change_mode_action = view_menu->addAction(tr("Change Mode..."));
  connect(change_mode_action, &QAction::triggered, this, &MainWindow::change_mode_requested);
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

void MainWindow::set_mode(const QString &mode) {
  const bool clinical     = mode == "Doppler Clinical";
  const bool was_clinical = clinical_mode_;
  if (clinical_mode_ && !clinical) {
    export_widget_->setChecked(saved_export_enabled_);
  }
  if (!current_mode_.isEmpty()) {
    save_persistent_state(true);
  }
  const bool doppler             = mode == "Doppler" || clinical;
  const bool lscsi               = mode == "LSCI";
  const bool had_fixed_transform = doppler_mode_ || lscsi_mode_;
  if ((doppler || lscsi) && !had_fixed_transform) {
    saved_space_transform_ = render_widget_->get_space_transform();
    saved_time_transform_  = render_widget_->get_time_transform();
  }
  if (lscsi_mode_) {
    render_widget_->set_lscsi_mode(false);
    view_widget_->set_lscsi_mode(false);
    view_widget_->reticle_check()->setChecked(saved_reticle_enabled_);
    view_widget_->registration_ellipse_check()->setChecked(saved_registration_ellipse_enabled_);
  }
  if (doppler_mode_) {
    render_widget_->set_doppler_mode(false);
    view_widget_->set_doppler_mode(false);
  }
  if (doppler) {
    render_widget_->set_space_transform("Fresnel Diffraction");
    render_widget_->set_time_transform("Global PCA");
  } else if (!lscsi && had_fixed_transform) {
    render_widget_->set_space_transform(saved_space_transform_);
    render_widget_->set_time_transform(saved_time_transform_);
  }
  auto *autofocus = render_widget_->autofocus_widget();
  if (clinical_mode_ || lscsi_mode_) {
    autofocus->set_enabled(saved_autofocus_enabled_);
  }
  if (clinical || lscsi) {
    saved_autofocus_enabled_ = autofocus->is_enabled();
    autofocus->set_enabled(clinical);
  }
  if (lscsi) {
    saved_reticle_enabled_              = view_widget_->is_reticle_enabled();
    saved_registration_ellipse_enabled_ = view_widget_->is_registration_ellipse_enabled();
    view_widget_->reticle_check()->setChecked(false);
    view_widget_->registration_ellipse_check()->setChecked(false);
  }
  doppler_mode_  = doppler;
  clinical_mode_ = clinical;
  lscsi_mode_    = lscsi;
  if (clinical) {
    pipeline_queues_widget_->set_queue_sizing_auto(true);
  }
  if (auto *queues_group = findChild<CollapsibleSection *>(QStringLiteral("pipeline_queues"))) {
    queues_group->setVisible(!clinical);
  }
  if (auto *group = findChild<CollapsibleSection *>(QStringLiteral("view"))) {
    group->setVisible(!clinical);
  }
  for (const char *id : {"post_processing", "auto_focus"}) {
    if (auto *group = findChild<CollapsibleSection *>(QString::fromLatin1(id))) {
      group->setVisible(!clinical);
    }
  }
  view_widget_->setVisible(!doppler && !lscsi);
  if (lscsi) {
    view_widget_->set_lscsi_mode(true);
  } else {
    view_widget_->set_doppler_mode(doppler);
  }
  render_widget_->set_doppler_mode(doppler, clinical);
  if (lscsi) {
    render_widget_->set_lscsi_mode(true, lscsi_dimensions_);
  }
  autofocus->setVisible(!clinical && !lscsi);
  current_mode_ = (doppler ? QStringLiteral("Doppler") : mode);
  QSettings settings;
  settings.beginGroup(QStringLiteral("modes/%1").arg(current_mode_));
  const bool has_saved_profile = !settings.allKeys().isEmpty();
  settings.endGroup();
  if (!has_saved_profile) {
    settings.beginGroup(QStringLiteral("modes/__defaults"));
    const QStringList       keys = settings.allKeys();
    QMap<QString, QVariant> defaults;
    for (const QString &key : keys) {
      defaults.insert(key, settings.value(key));
    }
    settings.endGroup();
    settings.beginGroup(QStringLiteral("modes/%1").arg(current_mode_));
    for (auto it = defaults.cbegin(); it != defaults.cend(); ++it) {
      settings.setValue(it.key(), it.value());
    }
    settings.endGroup();
  }
  restore_persistent_state(true);
  if (clinical && !was_clinical) {
    saved_export_enabled_ = export_widget_->isChecked();
  }
  export_widget_->set_clinical_mode(clinical);
  // Restoring a saved profile can replace the fixed Doppler transforms.
  if (doppler) {
    render_widget_->set_space_transform(QStringLiteral("Fresnel Diffraction"));
    render_widget_->set_time_transform(QStringLiteral("Global PCA"));
    render_widget_->set_doppler_mode(true, clinical);
  }
  if (clinical)
    pipeline_queues_widget_->set_queue_sizing_auto(true);
  setWindowTitle(QString("Holoflow (%1)").arg(mode));
  update_processed_recording_frame_count();
  validate_inputs();
  refresh_visualization_availability();
  refresh_command_bar();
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
  const int    window_size           = std::max(1, render_widget_->get_time_window());
  const double bin_spacing_hz        = sampling_frequency_hz / static_cast<double>(window_size);
  const double start_frequency_hz    = view_widget_->get_z_origin() * bin_spacing_hz;
  const double end_frequency_hz =
      (view_widget_->get_z_origin() + view_widget_->get_z_width()) * bin_spacing_hz;

  FftFrequencyToolDialog dialog(
      sampling_frequency_hz, window_size, start_frequency_hz, end_frequency_hz,
      render_widget_->get_time_transform(),
      [this](int z_start, int z_width) {
        if (view_widget_ != nullptr) {
          view_widget_->set_z_origin(z_start);
          view_widget_->set_z_width(z_width);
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
    auto settings_json = pipeline::settings_to_old_json(get_pipeline_settings());
    settings_json["holoflow_settings_file"] = {
        {"version", 1},
        {"image_mode", render_widget_->get_image_mode().toStdString()},
        {"view_image_type", view_widget_->get_image_type().toStdString()},
        {"export_image_type", export_widget_->get_image_type().toStdString()},
        {"recording_format", export_widget_->get_format().toStdString()},
        {"recording_codec", export_widget_->get_codec().toStdString()},
        {"recording_resize_algorithm", export_widget_->get_resize_algorithm().toStdString()},
        {"load_method", import_widget_->get_load_method().toStdString()}};
    settings_json["holoflow_settings_file"]["ui_settings"] =
        export_settings_file_ui_state(current_mode_);
    const QByteArray settings_bytes = QByteArray::fromStdString(settings_json.dump(2));
    QSaveFile        file(path);
    if (!file.open(QIODevice::WriteOnly) || file.write(settings_bytes) != settings_bytes.size() ||
        !file.commit()) {
      QMessageBox::warning(this, tr("Save Settings File"), file.errorString());
      return;
    }
    QSettings().setValue(kLastSettingsFileKey, path);
  } catch (const std::exception &error) {
    QMessageBox::warning(this, tr("Save Settings File"), QString::fromUtf8(error.what()));
  }
}

bool MainWindow::load_settings_file_from_path(const QString &path, bool show_error) {
  try {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
      throw std::runtime_error(file.errorString().toStdString());
    }
    const auto json = nlohmann::json::parse(file.readAll().toStdString());
    if (!json.is_object() || !json.contains("compute_settings") ||
        !json.at("compute_settings").is_object()) {
      throw std::runtime_error("Invalid Holoflow settings file");
    }
    const auto &file_options = json.value("holoflow_settings_file", nlohmann::json::object());
    if (!file_options.is_object() ||
        (file_options.contains("version") && file_options.at("version") != 1)) {
      throw std::runtime_error("Unsupported Holoflow settings file version");
    }
    pipeline::Settings settings = pipeline::old_json_to_settings(json, get_pipeline_settings());
    settings.recording_format =
        pipeline::val(file_options, "recording_format", settings.recording_format);
    settings.recording_codec =
        pipeline::val(file_options, "recording_codec", settings.recording_codec);
    settings.recording_resize_algorithm = pipeline::val(file_options, "recording_resize_algorithm",
                                                        settings.recording_resize_algorithm);
    {
      const QScopedValueRollback<bool> loading(loading_holofile_, true);
      set_pipeline_settings(settings);
      const auto restore_combo = [&file_options](const char *key, QComboBox *combo) {
        const QString value = QString::fromStdString(pipeline::val(file_options, key, ""));
        const int     index = combo->findText(value);
        if (index >= 0) {
          combo->setCurrentIndex(index);
        }
      };
      restore_combo("image_mode", render_widget_->image_combo());
      restore_combo("view_image_type", view_widget_->image_type_combo());
      restore_combo("export_image_type", export_widget_->image_type_combo());
      restore_combo("load_method", import_widget_->load_method_combo());
      if (file_options.contains("ui_settings")) {
        save_persistent_state(true);
        import_settings_file_ui_state(current_mode_, file_options.at("ui_settings"));
        restore_persistent_state(true);
      }
      if (doppler_mode_) {
        render_widget_->set_space_transform(QStringLiteral("Fresnel Diffraction"));
        render_widget_->set_time_transform(QStringLiteral("Global PCA"));
      }
      if (clinical_mode_) {
        pipeline_queues_widget_->set_queue_sizing_auto(true);
        export_widget_->set_clinical_mode(true);
      }
    }
    QSettings().setValue(kLastSettingsFileKey, path);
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

void MainWindow::show_advanced_settings() {
  if (current_mode_.isEmpty())
    return;
  save_persistent_state(true);

  const auto items = [](QComboBox *combo) {
    QStringList values;
    for (int i = 0; i < combo->count(); ++i)
      values.append(combo->itemText(i));
    return values;
  };
  const auto data_items = [](QComboBox *combo) {
    QStringList values;
    for (int i = 0; i < combo->count(); ++i)
      values.append(combo->itemData(i).toString());
    return values;
  };
  QMap<QString, QStringList> choices{
      {QStringLiteral("import/load_method"), items(import_widget_->load_method_combo())},
      {QStringLiteral("import/camera_type"), items(import_widget_->camera_combo())},
      {QStringLiteral("import/camera_config"), items(import_widget_->camera_config_combo())},
      {QStringLiteral("rendering/image_mode"), items(render_widget_->image_combo())},
      {QStringLiteral("rendering/space_transform"), items(render_widget_->space_transform_combo())},
      {QStringLiteral("rendering/time_transform"),
       {QStringLiteral("None"), QStringLiteral("RFFT"), QStringLiteral("FFT"),
        QStringLiteral("Local PCA"), QStringLiteral("Global PCA"), QStringLiteral("LSCI (3D)")}},
      {QStringLiteral("rendering/convolution"), items(render_widget_->convolution_combo())},
      {QStringLiteral("view/image_type"), items(view_widget_->image_type_combo())},
      {QStringLiteral("view/spatial_contrast_method"),
       items(render_widget_->spatial_contrast_method())},
      {QStringLiteral("export/image_type"), items(export_widget_->image_type_combo())},
      {QStringLiteral("export/resize_algorithm"),
       data_items(export_widget_->resize_algorithm_combo())},
      {QStringLiteral("export/tag"), items(export_widget_->tag_combo())},
  };
  AdvancedSettingsDialog dialog(
      current_mode_, choices,
      [this](const AdvancedSettingsDialog::Values &values) {
        QSettings settings;
        settings.beginGroup(QStringLiteral("modes/%1").arg(current_mode_));
        for (auto it = values.cbegin(); it != values.cend(); ++it) {
          settings.setValue(it.key(), it.value());
        }
        settings.endGroup();
        settings.sync();
        {
          const QScopedValueRollback<bool> loading(loading_holofile_, true);
          restore_persistent_state(true);
        }
        if (doppler_mode_) {
          render_widget_->set_space_transform(QStringLiteral("Fresnel Diffraction"));
          render_widget_->set_time_transform(QStringLiteral("Global PCA"));
        }
        if (clinical_mode_) {
          pipeline_queues_widget_->set_queue_sizing_auto(true);
          export_widget_->set_clinical_mode(true);
        }
        update_if_running();
        validate_inputs();
      },
      this);
  dialog.exec();
}

void MainWindow::show_preferences() {
  show_preferences_dialog(this, *pipeline_manager_, [this]() {
    update_processed_recording_frame_count();
    update_if_running();
  });
}

void MainWindow::update_processed_recording_frame_count() {
  if (!QSettings().value(kAutoProcessedRecordCountKey, true).toBool() ||
      import_widget_->is_camera_mode() || export_widget_->get_image_type() != "Processed Image")
    return;

  const int range  = import_widget_->get_end_index() - import_widget_->get_start_index();
  const int stride = lscsi_mode_ && lscsi_dimensions_ == 2 ? 1 : render_widget_->get_time_stride();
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
  pipeline_running_      = true;
  pipeline_paused_       = false;
  pause_requested_       = false;
  resume_in_progress_    = false;
  paused_settings_dirty_ = false;
  import_widget_->set_start_enabled(true);
  import_widget_->set_stop_enabled(true);
  export_widget_->set_record_enabled(!export_in_progress_ && export_widget_->isChecked());
  export_widget_->set_stop_enabled(export_in_progress_);

  auto dims = guess_source_dims();
  xy_raw_widget_->set_fixed_aspect(dims);
  dims = processed_display_dims(dims);
  view_widget_->set_xy_extent(dims.width(), dims.height());
  xy_processed_widget_->set_fixed_aspect(dims);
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
}

void MainWindow::on_start_pipeline_failure(const QString &error) {
  logger()->error("[MainWindow::on_start_pipeline_failure]");
  pipeline_running_      = false;
  pipeline_paused_       = false;
  pause_requested_       = false;
  resume_in_progress_    = false;
  paused_settings_dirty_ = false;
  export_in_progress_    = false;
  pending_recording_acquisition_id_.reset();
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
    export_in_progress_    = false;
    pending_recording_acquisition_id_.reset();
    import_widget_->set_start_enabled(true);
    import_widget_->set_stop_enabled(true);
    export_widget_->set_record_enabled(false);
    export_widget_->set_stop_enabled(false);
    on_metrics_updated(0.0);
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
    export_in_progress_    = false;
    pending_recording_acquisition_id_.reset();
    import_widget_->set_start_enabled(true);
    import_widget_->set_stop_enabled(true);
    export_widget_->set_record_enabled(false);
    export_widget_->set_stop_enabled(false);
    on_metrics_updated(0.0);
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
}

void MainWindow::on_resume_pipeline_failure(const QString &error) {
  logger()->error("[MainWindow::on_resume_pipeline_failure]");
  pipeline_running_   = false;
  pipeline_paused_    = true;
  resume_in_progress_ = false;
  export_in_progress_ = false;
  pending_recording_acquisition_id_.reset();
  import_widget_->set_start_enabled(true);
  import_widget_->set_stop_enabled(true);
  export_widget_->set_record_enabled(false);
  export_widget_->set_stop_enabled(false);
  refresh_command_bar();

  show_pipeline_error_popup(tr("An error occurred while resuming the pipeline:\n%1").arg(error));
}

void MainWindow::reset_pipeline_ui_after_stop() {
  pipeline_running_      = false;
  pipeline_paused_       = false;
  pause_requested_       = false;
  resume_in_progress_    = false;
  paused_settings_dirty_ = false;
  pending_import_update_ = false;
  export_in_progress_    = false;
  pending_recording_acquisition_id_.reset();
  import_widget_->set_start_enabled(true);
  import_widget_->set_stop_enabled(false);
  export_widget_->set_record_enabled(false);
  export_widget_->set_stop_enabled(false);
  on_metrics_updated(0.0);

  display_workspace_->set_pipeline_running(false);
  render_widget_->autofocus_widget()->reset_zernike_values();
  refresh_command_bar();
  record_widget_->reset(export_widget_->get_queue_count());
}

void MainWindow::on_memory_metrics_updated(qulonglong used_vram, qulonglong total_vram,
                                           qulonglong used_ram, qulonglong total_ram,
                                           qulonglong frame_bytes,
                                           qulonglong target_frames_per_batch) {
  constexpr double gib = 1024.0 * 1024 * 1024;
  monitor_widget_->set_vram_usage(QStringLiteral("%1 / %2 GiB")
                                      .arg(static_cast<double>(used_vram) / gib, 0, 'f', 2)
                                      .arg(static_cast<double>(total_vram) / gib, 0, 'f', 2));
  monitor_widget_->set_ram_usage(QStringLiteral("%1 / %2 GiB")
                                     .arg(static_cast<double>(used_ram) / gib, 0, 'f', 2)
                                     .arg(static_cast<double>(total_ram) / gib, 0, 'f', 2));
  const double batch_bytes =
      static_cast<double>(frame_bytes) * static_cast<double>(target_frames_per_batch);
  monitor_widget_->set_batch_info(batch_bytes, target_frames_per_batch);
}

void MainWindow::on_metrics_updated(double input_fps) {
  if (input_fps < 0.0) {
    input_fps = 0.0;
  }
  last_input_fps_ = input_fps;

  int fps = static_cast<int>(input_fps);

  const QString text = QString("%1 fps").arg(fps, 6, 10, QChar('0'));

  if (fps_status_label_ != nullptr) {
    fps_status_label_->setText(text);
  }
  monitor_widget_->set_input_throughput_fps(text);

  monitor_widget_->set_gpu_load("N/A");
  monitor_widget_->set_cpu_load("N/A");
  monitor_widget_->set_input_throughput_bytes("N/A");
  monitor_widget_->set_cpu_throughput("N/A");
  monitor_widget_->set_gpu_throughput("N/A");

  monitor_widget_->set_dropped_frames("N/A");
  monitor_widget_->set_pipeline_latency("N/A");
  refresh_command_bar();
}

void MainWindow::on_update_pipeline_success() {
  logger()->info("[MainWindow::on_update_pipeline_success]");
  update_in_progress_ = false;
  import_widget_->set_start_enabled(pipeline_running_);
  export_widget_->set_record_enabled(!export_in_progress_ && export_widget_->isChecked());
  export_widget_->set_stop_enabled(export_in_progress_);

  auto dims = guess_source_dims();
  xy_raw_widget_->set_fixed_aspect(dims);
  dims = processed_display_dims(dims);
  view_widget_->set_xy_extent(dims.width(), dims.height());
  xy_processed_widget_->set_fixed_aspect(dims);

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
  if (pending_import_update_) {
    pending_import_update_ = false;
    update_if_running();
  }
}

void MainWindow::on_update_pipeline_failure(const QString &error) {
  logger()->error("[MainWindow::on_update_pipeline_failure]");
  pipeline_running_      = false;
  pipeline_paused_       = false;
  pause_requested_       = false;
  resume_in_progress_    = false;
  update_in_progress_    = false;
  pending_import_update_ = false;
  paused_settings_dirty_ = false;
  import_widget_->set_start_enabled(true);
  import_widget_->set_stop_enabled(false);
  export_in_progress_ = false;
  pending_recording_acquisition_id_.reset();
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
  record_widget_->update_record_queue_acquired(id, static_cast<int>(frame_acquired));
}

void MainWindow::on_raw_record_flushing_finished(size_t id) {
  logger()->info("[MainWindow::on_raw_record_flushing_finished] queue {} has been flushed to disk",
                 id);
  record_widget_->free(id, true);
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
    pause_requested_ = true;
    import_widget_->set_start_enabled(false);
    import_widget_->set_stop_enabled(false);
    refresh_command_bar();
    auto pause = [manager = pipeline_manager_]() { manager->pause_pipeline(); };
    HOLOVIBES_CHECK(QMetaObject::invokeMethod(pipeline_manager_, pause, Qt::QueuedConnection));
    return;
  }

  if (pipeline_paused_ && !paused_settings_dirty_) {
    resume_in_progress_ = true;
    import_widget_->set_start_enabled(false);
    import_widget_->set_stop_enabled(false);
    refresh_command_bar();
    auto resume = [manager = pipeline_manager_]() { manager->resume_pipeline(); };
    HOLOVIBES_CHECK(QMetaObject::invokeMethod(pipeline_manager_, resume, Qt::QueuedConnection));
    return;
  }

  if (!validate_inputs(true)) {
    return;
  }

  pipeline_paused_       = false;
  paused_settings_dirty_ = false;
  import_widget_->set_start_enabled(false);
  import_widget_->set_stop_enabled(false);
  display_workspace_->reset_visualization_content();
  refresh_command_bar();
  pipeline::Settings settings = get_pipeline_settings();
  auto               update   = [=]() { pipeline_manager_->update_pipeline(settings); };

  HOLOVIBES_CHECK(QMetaObject::invokeMethod(pipeline_manager_, update, Qt::QueuedConnection));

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
  if (pipeline_paused_) {
    reset_pipeline_ui_after_stop();
    return;
  }

  HOLOVIBES_CHECK(pipeline_running_);
  pause_requested_ = false;
  import_widget_->set_start_enabled(false);
  import_widget_->set_stop_enabled(false);
  refresh_command_bar();
  auto stop = [=]() { pipeline_manager_->stop_pipeline(); };
  HOLOVIBES_CHECK(QMetaObject::invokeMethod(pipeline_manager_, stop, Qt::QueuedConnection));
}

void MainWindow::on_export_record_clicked() {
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
  export_in_progress_ = true;
  export_widget_->set_stop_enabled(true);
  export_widget_->set_record_enabled(false);
  refresh_command_bar();
}

void MainWindow::on_raw_record_started_failure(const QString &error) {
  logger()->error("[MainWindow::on_raw_record_started_failure]");
  export_in_progress_ = false;
  pending_recording_acquisition_id_.reset();
  export_widget_->set_record_enabled(pipeline_running_ && export_widget_->isChecked());
  export_widget_->set_stop_enabled(false);
  refresh_command_bar();

  show_pipeline_error_popup(tr("An error occurred while starting raw recording:\n%1").arg(error));
}

void MainWindow::on_raw_record_stopped_success() {
  logger()->info("[MainWindow::on_raw_record_stopped_success]");
  export_in_progress_ = false;
  if (pending_recording_acquisition_id_.has_value()) {
    next_acquisition_id_ = std::max(next_acquisition_id_, *pending_recording_acquisition_id_ + 1);
    pending_recording_acquisition_id_.reset();
    update_recording_path_preview();
  }
  export_widget_->set_record_enabled(pipeline_running_ && export_widget_->isChecked());
  export_widget_->set_stop_enabled(false);

  refresh_command_bar();
}

void MainWindow::on_raw_record_stopped_failure(const QString &error, std::optional<size_t> id) {
  if (id.has_value()) {
    record_widget_->free(*id, true);
    logger()->error("[MainWindow::on_raw_record_stopped_failure] record {} failed to stop: {}", *id,
                    error.toStdString());
  } else {
    logger()->error("[MainWindow::on_raw_record_stopped_failure] record failed to stop: {}",
                    error.toStdString());
  }

  export_in_progress_ = false;
  export_widget_->set_stop_enabled(pipeline_running_);
  export_widget_->set_record_enabled(pipeline_running_ && export_widget_->isChecked());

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
  view_widget_->clear_validation_styles();
  render_widget_->autofocus_widget()->clear_validation_styles();
  configure_unsupported_features();

  if (!import_widget_->is_source_valid()) {
    auto fp = import_widget_->get_file_path();
    import_widget_->mark_file_invalid();
    if (show_source_error) {
      logger()->error("[MainWindow::validate_inputs] source path is not valid: {}",
                      fp.toStdString());
      show_pipeline_error_popup(tr("Invalid source file path:\n%1").arg(fp));
    }
    return false;
  }

  pipeline::Settings settings = get_pipeline_settings();
  export_widget_->set_frame_batch_size(
      settings.recording_method == pipeline::RecordingMethod::RAW ? settings.load_batch : 1);
  const auto context = build_validation_context(settings);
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
  settings.time_window =
      lscsi_mode_ && lscsi_dimensions_ == 2 ? 1 : render_widget_->get_time_window();

  QSize display_dims(context.source_width.value_or(1), context.source_height.value_or(1));
  if (settings.view_type != pipeline::ViewType::RAW &&
      settings.spacial_method == pipeline::SpacialMethod::ANGULAR_SPECTRUM &&
      settings.asp_padding_enabled) {
    display_dims = QSize(settings.asp_padded_width, settings.asp_padded_height);
  }
  if (context.source_width.has_value() && context.source_height.has_value())
    settings.pp_spatial_contrast_window_size = render_widget_->get_spatial_contrast_window_size();
  view_widget_->set_xy_extent(display_dims.width(), display_dims.height());
  const auto result = pipeline::validate_settings(settings, context);
  refresh_validation_tooltips(result);
  apply_validation_result(result);
  configure_unsupported_features();
  return result.ok();
}

void MainWindow::apply_validation_result(const pipeline::ValidationResult &result) {
  using pipeline::SettingsField;

  for (const auto &issue : result.issues) {
    for (const auto field : issue.fields) {
      switch (field) {
      case SettingsField::LoadPath:
        import_widget_->mark_file_invalid();
        break;
      case SettingsField::CameraConfigPath:
        import_widget_->mark_camera_config_invalid();
        break;
      case SettingsField::InputSamplingFrequency:
        import_widget_->mark_sampling_frequency_invalid();
        break;
      case SettingsField::LoadBegin:
        import_widget_->mark_start_index_invalid();
        break;
      case SettingsField::LoadEnd:
        import_widget_->mark_end_index_invalid();
        break;
      case SettingsField::LoadBatch:
        pipeline_queues_widget_->mark_input_batch_invalid();
        break;
      case SettingsField::Filter2D:
        render_widget_->mark_filter_2d_invalid();
        break;
      case SettingsField::Filter2DInnerRadius:
        render_widget_->mark_filter_inner_invalid();
        break;
      case SettingsField::Filter2DOuterRadius:
        render_widget_->mark_filter_outer_invalid();
        break;
      case SettingsField::SpacialMethod:
        render_widget_->mark_space_transform_invalid();
        break;
      case SettingsField::AspPadding:
        render_widget_->mark_asp_padding_invalid();
        break;
      case SettingsField::TimeMethod:
        render_widget_->mark_time_transform_invalid();
        break;
      case SettingsField::TimeWindow:
        render_widget_->mark_time_window_invalid();
        break;
      case SettingsField::TimeStride:
        render_widget_->mark_time_stride_invalid();
        break;
      case SettingsField::TimeZBegin:
        view_widget_->mark_z_invalid();
        break;
      case SettingsField::TimeZEnd:
        view_widget_->mark_z_width_invalid();
        break;
      case SettingsField::View3DCuts:
        break;
      case SettingsField::PpAccumulation:
        view_widget_->mark_accumulation_invalid();
        break;
      case SettingsField::PpFlatfieldCutoffPeriod:
        view_widget_->mark_flatfield_cutoff_period_invalid();
        break;
      case SettingsField::PpSpatialContrastWindowSize:
        render_widget_->mark_spatial_contrast_window_invalid();
        break;
      case SettingsField::PpSpatialContrastDimensions:
        render_widget_->mark_spatial_contrast_dimensions_invalid();
        break;
      case SettingsField::PpSpatialContrastMethod:
        render_widget_->mark_spatial_contrast_method_invalid();
        break;
      case SettingsField::PpConvolution:
        render_widget_->mark_convolution_invalid();
        break;
      case SettingsField::PpRegistration:
        view_widget_->mark_registration_invalid();
        break;
      case SettingsField::RecordingPath:
        export_widget_->mark_file_invalid();
        break;
      case SettingsField::RecordingCount:
        export_widget_->mark_frames_invalid();
        break;
      case SettingsField::AutofocusNbSubaps:
        render_widget_->autofocus_widget()->mark_nb_subaps_invalid();
        break;
      case SettingsField::AutofocusNbIter:
        render_widget_->autofocus_widget()->mark_nb_iter_invalid();
        break;
      }
    }
  }
}

void MainWindow::refresh_validation_tooltips(const pipeline::ValidationResult &result) {
  using pipeline::SettingsField;

  const std::array bindings = {
      FieldBinding{SettingsField::LoadPath, import_widget_->file_line_edit()},
      FieldBinding{SettingsField::CameraConfigPath, import_widget_->camera_config_combo()},
      FieldBinding{SettingsField::InputSamplingFrequency,
                   import_widget_->sampling_frequency_spin()},
      FieldBinding{SettingsField::LoadBegin, import_widget_->start_index_spin()},
      FieldBinding{SettingsField::LoadEnd, import_widget_->end_index_spin()},
      FieldBinding{SettingsField::LoadBatch, pipeline_queues_widget_->input_batch_size_spin()},
      FieldBinding{SettingsField::Filter2D, render_widget_->filter_2d_check()},
      FieldBinding{SettingsField::Filter2DInnerRadius, render_widget_->filter_2d_inner_spin()},
      FieldBinding{SettingsField::Filter2DOuterRadius, render_widget_->filter_2d_outer_spin()},
      FieldBinding{SettingsField::SpacialMethod, render_widget_->space_transform_combo()},
      FieldBinding{SettingsField::AspPadding, render_widget_->asp_padding_check()},
      FieldBinding{SettingsField::AspPadding, render_widget_->asp_padded_width_spin()},
      FieldBinding{SettingsField::AspPadding, render_widget_->asp_padded_height_spin()},
      FieldBinding{SettingsField::TimeMethod, render_widget_->time_transform_combo()},
      FieldBinding{SettingsField::TimeWindow, render_widget_->time_window_spin()},
      FieldBinding{SettingsField::TimeStride, render_widget_->time_stride_spin()},
      FieldBinding{SettingsField::TimeZBegin, view_widget_->z_spin()},
      FieldBinding{SettingsField::TimeZEnd, view_widget_->z_width_spin()},
      FieldBinding{SettingsField::PpAccumulation, view_widget_->accumulation_spin()},
      FieldBinding{SettingsField::PpFlatfieldCutoffPeriod,
                   view_widget_->flatfield_cutoff_period_um()},
      FieldBinding{SettingsField::PpSpatialContrastWindowSize,
                   render_widget_->spatial_contrast_window_size()},
      FieldBinding{SettingsField::PpSpatialContrastDimensions,
                   render_widget_->get_spatial_contrast_dimensions() == 3
                       ? static_cast<QWidget *>(render_widget_->time_transform_combo())
                       : static_cast<QWidget *>(render_widget_->space_transform_combo())},
      FieldBinding{SettingsField::PpSpatialContrastMethod,
                   render_widget_->spatial_contrast_method()},
      FieldBinding{SettingsField::PpConvolution, render_widget_->convolution_combo()},
      FieldBinding{SettingsField::PpRegistration, view_widget_->registration_check()},
      FieldBinding{SettingsField::RecordingPath, export_widget_->file_line_edit()},
      FieldBinding{SettingsField::RecordingCount, export_widget_->frames_spin()},
      FieldBinding{SettingsField::AutofocusNbSubaps,
                   render_widget_->autofocus_widget()->nb_subaps_spin()},
      FieldBinding{SettingsField::AutofocusNbIter,
                   render_widget_->autofocus_widget()->nb_iter_spin()},
  };

  for (const auto &binding : bindings) {
    const auto  issues  = result.issues_for(binding.field);
    const auto &help    = pipeline::get_field_help(binding.field);
    const auto  tooltip = build_field_tooltip(help, std::span{issues});
    binding.widget->setToolTip(tooltip);
  }
}

pipeline::ValidationContext
MainWindow::build_validation_context(const pipeline::Settings &settings) const {
  pipeline::ValidationContext context;

  if (settings.import_source == pipeline::ImportSource::HOLOFILE) {
    context.load_path_exists =
        !settings.load_path.empty() && std::filesystem::exists(settings.load_path);

    if (context.load_path_exists) {
      try {
        auto header                = holofile::Reader(settings.load_path.string()).header();
        context.source_width       = static_cast<int>(header.frame_width);
        context.source_height      = static_cast<int>(header.frame_height);
        context.source_frame_count = static_cast<int>(header.frame_count);
      } catch (...) {
        context.load_path_exists = false;
      }
    }
  } else {
    context.camera_config_exists = !settings.camera_config_path.empty() &&
                                   std::filesystem::exists(settings.camera_config_path);

    if (context.camera_config_exists) {
      try {
        std::ifstream cfg_file(settings.camera_config_path);
        auto          cfg_json = nlohmann::json::parse(cfg_file);

        auto        type = import_widget_->get_camera_type();
        auto        key  = camera_type_to_config_key.at(type.toStdString());
        const auto &cfg  = cfg_json.contains(key) ? cfg_json.at(key) : nlohmann::json();

        context.source_width        = cfg.at("Width").get<int>();
        context.source_height       = cfg.at("Height").get<int>();
        context.camera_config_valid = true;
      } catch (...) {
        context.camera_config_valid = false;
      }
    }
  }

  if (settings.recording_method != pipeline::RecordingMethod::NONE) {
    context.recording_path_error = pipeline::validate_recording_path(settings.recording_path);
  }

  return context;
}

void MainWindow::setup_validation_connections() {
  auto cb = [this]() { validate_inputs(); };

  connect(render_widget_->time_transform_combo(), qOverload<int>(&QComboBox::activated), this,
          [this](int) {
            if (render_widget_->is_local_pca_enabled()) {
              view_widget_->set_z_origin(0);
              view_widget_->set_z_width(std::max(1, render_widget_->get_time_window()));
            }
          });
  connect(render_widget_->pca_type_combo(), qOverload<int>(&QComboBox::activated), this,
          [this](int) {
            if (render_widget_->is_local_pca_enabled()) {
              view_widget_->set_z_origin(0);
              view_widget_->set_z_width(std::max(1, render_widget_->get_time_window()));
            }
          });

  // Connect to widget signals
  connect(import_widget_, &ImportWidget::settings_changed, this, cb);
  connect(export_widget_, &ExportWidget::settings_changed, this, cb);
  connect(render_widget_, &ImageRenderingWidget::settings_changed, this, cb);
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

  connect(render_widget_, &ImageRenderingWidget::settings_changed, this, cb);
  connect(pipeline_queues_widget_, &PipelineQueuesWidget::settings_changed, this, cb);
  connect(view_widget_, &ViewWidget::settings_changed, this, cb);
  connect(display_workspace_, &VisualizationWorkspace::visualization_preferences_changed, this, cb);

  void (MainWindow::*file_cb)() = &MainWindow::recording_file_path_changed;
  connect(export_widget_, &ExportWidget::file_path_changed, this, file_cb);
}

void MainWindow::recording_file_path_changed() {
  auto update = [=]() {
    if (pipeline_running_)
      pipeline_manager_->update_recording_path(export_widget_->get_file_path().toStdString());
  };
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
  if (pipeline_paused_) {
    paused_settings_dirty_ = true;
    return;
  }

  if (!pipeline_manager_ || !pipeline_running_) {
    return;
  }

  if (update_in_progress_) {
    return;
  }

  if (!validate_inputs()) {
    return;
  }

  display_workspace_->reset_visualization_content();
  update_in_progress_ = true;
  import_widget_->set_start_enabled(false);
  refresh_command_bar();
  pipeline::Settings settings = get_pipeline_settings();
  auto               update   = [=]() { pipeline_manager_->update_pipeline(settings); };
  HOLOVIBES_CHECK(QMetaObject::invokeMethod(pipeline_manager_, update, Qt::QueuedConnection));
}

QSize MainWindow::guess_source_dims() {
  if (!import_widget_->is_camera_mode()) {
    auto header     = holofile::Reader(import_widget_->get_file_path().toStdString()).header();
    int  src_width  = header.frame_width;
    int  src_height = header.frame_height;
    return QSize(src_width, src_height);
  }

  else if (import_widget_->is_camera_mode()) {
    auto path     = get_selected_camera_config_path();
    auto cfg_file = std::ifstream(path);
    if (!cfg_file.is_open()) {
      throw std::runtime_error(std::format("Could not open camera config file: {}", path));
    }

    auto type = import_widget_->get_camera_type();

    auto cfg_json = nlohmann::json::parse(cfg_file);

    auto cfg        = cfg_json.at(camera_type_to_config_key.at(type.toStdString()));
    int  src_width  = cfg.at("Width").get<int>();
    int  src_height = cfg.at("Height").get<int>();
    return QSize(src_width, src_height);
  }

  HOLOVIBES_UNIMPLEMENTED();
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
  update_processed_recording_frame_count();
  using namespace holovibes::pipeline;

  Settings s;

  // Advanced Settings
  {
    s.queue_sizing_auto       = clinical_mode_ || pipeline_queues_widget_->is_queue_sizing_auto();
    s.max_vram_percent        = pipeline_queues_widget_->max_vram_percent();
    s.max_ram_percent         = pipeline_queues_widget_->max_ram_percent();
    s.target_frames_per_batch = pipeline_queues_widget_->target_frames_per_batch();
    s.manual_queue_depths     = pipeline_queues_widget_->manual_queue_depths();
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

      std::ifstream cfg_file(s.camera_config_path);
      if (cfg_file.is_open()) {
        try {
          auto type     = import_widget_->get_camera_type();
          auto key      = camera_type_to_config_key.at(type.toStdString());
          auto cfg_json = nlohmann::json::parse(cfg_file);
          s.load_batch =
              cfg_json.contains(key) ? cfg_json.at(key).at("BufferPartCount").get<int>() : 1;
        } catch (...) {
        }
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

    s.spacial_pixel_size = import_widget_->get_pixel_space_size() * 1e-6;

    s.asp_padding_enabled = render_widget_->is_asp_padding_enabled();
    s.asp_padded_width    = render_widget_->get_asp_padded_width();
    s.asp_padded_height   = render_widget_->get_asp_padded_height();
  }
  {
    s.filter_2d           = render_widget_->is_filter_2d_enabled();
    s.filter_r_inner      = render_widget_->get_filter_inner();
    s.filter_r_outer      = render_widget_->get_filter_outer();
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
    s.time_accumulation = 4; // TODO: expose in UI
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

    s.view_3d_cuts              = false;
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

    s.pp_fps       = 60;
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
    s.pp_pctclip_lower                   = 0.02f;
    s.pp_pctclip_upper                   = 99.98f;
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
    s.recording_path             = export_widget_->get_file_path().toStdString();
    s.recording_count            = export_widget_->get_frame_count();
    s.recording_format           = export_widget_->get_format().toStdString();
    s.recording_codec            = export_widget_->get_codec().toStdString();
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

  if (lscsi_mode_) {
    if (lscsi_dimensions_ == 2) {
      s.time_stride = 1;
      s.time_window = 1;
    }
    s.filter_2d             = false;
    s.asp_padding_enabled   = false;
    s.pp_flatfield          = false;
    s.pp_local_pca          = false;
    s.pp_convolution        = false;
    s.pp_convolution_divide = false;
    s.pp_pctclip            = false;
    s.pp_registration       = false;
    s.autofocus_enabled     = false;
  }

  return s;
}

void MainWindow::set_pipeline_settings(const pipeline::Settings &s) {
  using namespace holovibes::pipeline;

  signal_plot_time_window_seconds_ = s.signal_plot_time_window_seconds;

  // --- Advanced Settings ---
  {
    pipeline_queues_widget_->set_queue_sizing_auto(clinical_mode_ || s.queue_sizing_auto);
    pipeline_queues_widget_->set_planner_settings(s.max_vram_percent, s.max_ram_percent,
                                                  s.target_frames_per_batch);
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
    render_widget_->set_filter_outer(s.filter_r_outer);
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

    view_widget_->set_z_origin(static_cast<int>(s.time_z_begin));
    view_widget_->set_z_width(static_cast<int>(s.time_z_end - s.time_z_begin));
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
  if (clinical_mode_) {
    export_widget_->set_clinical_mode(true);
  }
  if (doppler_mode_) {
    saved_space_transform_ = render_widget_->get_space_transform();
    saved_time_transform_  = render_widget_->get_time_transform();
    render_widget_->set_space_transform("Fresnel Diffraction");
    render_widget_->set_time_transform("Global PCA");
    render_widget_->set_doppler_mode(true, clinical_mode_);
  }
  if (clinical_mode_) {
    auto *autofocus          = render_widget_->autofocus_widget();
    saved_autofocus_enabled_ = autofocus->is_enabled();
    autofocus->set_enabled(true);
    autofocus->hide();
  } else if (lscsi_mode_) {
    saved_space_transform_ = render_widget_->get_space_transform();
    saved_time_transform_  = render_widget_->get_time_transform();
    render_widget_->set_lscsi_mode(true, lscsi_dimensions_);
    auto *autofocus          = render_widget_->autofocus_widget();
    saved_autofocus_enabled_ = autofocus->is_enabled();
    autofocus->set_enabled(false);
    autofocus->hide();
  }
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
