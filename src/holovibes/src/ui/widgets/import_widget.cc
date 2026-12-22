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

#include "ui/widgets/import_widget.hh"
#include "ui/widgets/validation_style.hh"

#include <filesystem>
#include <fstream>

#include <QCoreApplication>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLabel>
#include <QMessageBox>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QStackedLayout>
#include <QStandardPaths>
#include <QVBoxLayout>

#include "holocam/camera_info.hh"
#include "holofile/holofile.hh"
#include "logger.hh"
#include "pipeline/settings.hh"
#include "settings_loader.hh"

namespace holovibes::ui {

namespace {

QSpinBox *create_spin_box(QWidget *parent, int minimum, int maximum, int value) {
  auto *spin_box = new QSpinBox(parent);
  spin_box->setRange(minimum, maximum);
  spin_box->setValue(value);
  return spin_box;
}

QComboBox *create_combo_box(QWidget *parent, const QStringList &items) {
  auto *combo_box = new QComboBox(parent);
  combo_box->addItems(items);
  return combo_box;
}

constexpr double kDefaultPixelPitchUm = 20.0;

} // namespace

ImportWidget::ImportWidget(QWidget *parent) : QGroupBox("IMPORT", parent) {
  setup_ui();
  connect_signals();
}

bool               ImportWidget::is_camera_mode() const { return cam_check_->isChecked(); }
QString            ImportWidget::get_file_path() const { return file_line_edit_->text(); }
std::optional<int> ImportWidget::get_fps_limit() const {
  if (fps_spin_->value() <= 0) {
    return std::nullopt;
  }

  return fps_spin_->value();
}
double ImportWidget::get_sampling_frequency_hz() const { return sampling_frequency_spin_->value(); }
double ImportWidget::pixel_pitch_x_um() const { return pitch_x_spin_->value(); }
double ImportWidget::pixel_pitch_y_um() const { return pitch_y_spin_->value(); }

void ImportWidget::set_pixel_pitch_um(double dx, double dy) {
  const QSignalBlocker x(pitch_x_spin_), y(pitch_y_spin_);
  // Processed Fresnel files can have much larger pitches than the sensor.
  const auto set_axis = [](QDoubleSpinBox *spin, double pitch) {
    if (pitch > spin->maximum())
      spin->setMaximum(pitch);
    spin->setValue(pitch);
  };
  set_axis(pitch_x_spin_, dx);
  set_axis(pitch_y_spin_, dy);
  emit settings_changed();
}
int     ImportWidget::get_start_index() const { return start_index_spin_->value(); }
int     ImportWidget::get_end_index() const { return end_index_spin_->value(); }
QString ImportWidget::get_load_method() const { return load_method_combo_->currentText(); }
QString ImportWidget::get_camera_type() const { return camera_combo_->currentText(); }
QString ImportWidget::get_camera_config() const { return camera_config_combo_->currentText(); }

void ImportWidget::set_fps_limit(std::optional<int> value) {
  fps_spin_->setValue(value.value_or(0));
}
void ImportWidget::set_sampling_frequency_hz(double value) {
  sampling_frequency_spin_->setValue(value);
}
void ImportWidget::set_start_index(int value) { start_index_spin_->setValue(value); }
void ImportWidget::set_end_index(int value) { end_index_spin_->setValue(value); }
void ImportWidget::set_end_index_range(int min, int max) { end_index_spin_->setRange(min, max); }
void ImportWidget::set_load_method(const QString &method) {
  load_method_combo_->setCurrentText(method);
}
void ImportWidget::set_camera_type(const QString &type) {
  camera_combo_->setCurrentText(type);
  update_source();
}
void ImportWidget::set_camera_mode(bool enabled) { cam_check_->setChecked(enabled); }
void ImportWidget::set_start_enabled(bool enabled) { start_button_->setEnabled(enabled); }
void ImportWidget::set_stop_enabled(bool enabled) { stop_button_->setEnabled(enabled); }
bool ImportWidget::is_stop_enabled() const { return stop_button_->isEnabled(); }

void ImportWidget::mark_file_invalid() { mark_validation_error(file_line_edit_); }
void ImportWidget::mark_fps_invalid() { mark_validation_error(fps_spin_); }
void ImportWidget::mark_sampling_frequency_invalid() {
  mark_validation_error(sampling_frequency_spin_);
}
void ImportWidget::mark_start_index_invalid() { mark_validation_error(start_index_spin_); }
void ImportWidget::mark_end_index_invalid() { mark_validation_error(end_index_spin_); }
void ImportWidget::mark_camera_config_invalid() { mark_validation_error(camera_config_combo_); }

QLineEdit      *ImportWidget::file_line_edit() { return file_line_edit_; }
QPushButton    *ImportWidget::browse_button() { return browse_button_; }
QPushButton    *ImportWidget::start_button() { return start_button_; }
QPushButton    *ImportWidget::stop_button() { return stop_button_; }
QSpinBox       *ImportWidget::fps_spin() { return fps_spin_; }
QDoubleSpinBox *ImportWidget::sampling_frequency_spin() { return sampling_frequency_spin_; }
QSpinBox       *ImportWidget::start_index_spin() { return start_index_spin_; }
QSpinBox       *ImportWidget::end_index_spin() { return end_index_spin_; }
QComboBox      *ImportWidget::load_method_combo() { return load_method_combo_; }
QCheckBox      *ImportWidget::cam_check() { return cam_check_; }
QComboBox      *ImportWidget::camera_combo() { return camera_combo_; }
QComboBox      *ImportWidget::camera_config_combo() { return camera_config_combo_; }

namespace {
bool is_readable(const std::filesystem::path &p) {
  std::ifstream file(p);
  return file.good();
}
} // namespace

bool ImportWidget::is_source_valid() {
  if (!is_camera_mode()) {
    const std::filesystem::path fp = get_file_path().toStdString();
    return std::filesystem::exists(fp) && is_readable(fp);
  }

  return true;
}

void ImportWidget::setup_ui() {
  auto *main_layout = new QVBoxLayout(this);
  main_layout->setContentsMargins(0, 0, 0, 0);
  main_layout->setSpacing(6);

  cam_check_ = new QCheckBox("Use Camera", this);
  main_layout->addWidget(cam_check_);

  stack_ = new QStackedLayout();
  main_layout->addLayout(stack_);

  stack_->addWidget(create_file_page());
  stack_->addWidget(create_camera_page());

  auto *sampling_frequency_row = new QWidget(this);
  auto *frequency_layout       = new QHBoxLayout(sampling_frequency_row);
  frequency_layout->setContentsMargins(0, 0, 0, 0);
  frequency_layout->addWidget(new QLabel("Input sampling frequency", this));
  sampling_frequency_spin_ = new QDoubleSpinBox(this);
  sampling_frequency_spin_->setRange(0.001, 1.0e9);
  sampling_frequency_spin_->setDecimals(6);
  sampling_frequency_spin_->setValue(1.0e6 / 27.0);
  sampling_frequency_spin_->setSuffix(" Hz");
  frequency_layout->addWidget(sampling_frequency_spin_);
  main_layout->addWidget(sampling_frequency_row);

  main_layout->addWidget(new QLabel(tr("Pixel pitch (\u00b5m)"), this));
  auto      *pitch_layout = new QHBoxLayout();
  const auto add_pitch    = [&](const QString &axis) {
    auto *spin = new QDoubleSpinBox(this);
    spin->setDecimals(6);
    spin->setRange(1.0e-6, 1.0e3);
    spin->setValue(kDefaultPixelPitchUm);
    spin->setPrefix(axis);
    spin->setKeyboardTracking(false);
    pitch_layout->addWidget(spin);
    return spin;
  };
  pitch_y_spin_ = add_pitch(QStringLiteral("dy "));
  pitch_x_spin_ = add_pitch(QStringLiteral("dx "));
  main_layout->addLayout(pitch_layout);

  auto *button_layout = new QHBoxLayout();
  start_button_       = new QPushButton("Start", this);
  stop_button_        = new QPushButton("Stop", this);
  stop_button_->setEnabled(false);
  button_layout->addWidget(start_button_);
  button_layout->addWidget(stop_button_);
  main_layout->addLayout(button_layout);

  main_layout->addItem(new QSpacerItem(20, 40, QSizePolicy::Minimum, QSizePolicy::Expanding));

  stack_->setCurrentIndex(0);
}

void ImportWidget::connect_signals() {
  connect(cam_check_, &QCheckBox::toggled, this, [this](bool checked) {
    stack_->setCurrentIndex(checked ? 1 : 0);
    if (checked) {
      update_sampling_frequency_from_camera_config();
    }
    update_source();
  });

  connect(start_button_, &QPushButton::clicked, this, &ImportWidget::start_clicked);
  connect(stop_button_, &QPushButton::clicked, this, &ImportWidget::stop_clicked);
  connect(browse_button_, &QPushButton::clicked, this, &ImportWidget::browse_clicked);
  connect(camera_config_browse_button_, &QPushButton::clicked, this,
          &ImportWidget::browse_camera_config);

  // Emit settings_changed for all control changes
  connect(fps_spin_, qOverload<int>(&QSpinBox::valueChanged), this,
          &ImportWidget::settings_changed);
  connect(sampling_frequency_spin_, qOverload<double>(&QDoubleSpinBox::valueChanged), this,
          &ImportWidget::settings_changed);
  for (auto *pitch : {pitch_x_spin_, pitch_y_spin_})
    connect(pitch, &QDoubleSpinBox::valueChanged, this, &ImportWidget::settings_changed);
  connect(start_index_spin_, qOverload<int>(&QSpinBox::valueChanged), this,
          &ImportWidget::settings_changed);
  connect(end_index_spin_, qOverload<int>(&QSpinBox::valueChanged), this,
          &ImportWidget::settings_changed);
  connect(load_method_combo_, qOverload<int>(&QComboBox::currentIndexChanged), this,
          &ImportWidget::settings_changed);
  connect(camera_combo_, qOverload<int>(&QComboBox::currentIndexChanged), this,
          &ImportWidget::update_source);
  connect(camera_config_combo_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this]() {
    if (is_camera_mode()) {
      update_sampling_frequency_from_camera_config();
    }
    emit settings_changed();
  });
}

QWidget *ImportWidget::create_file_page() {
  auto *page = new QWidget(this);
  auto *grid = new QGridLayout(page);
  grid->setContentsMargins(0, 0, 0, 0);
  grid->setHorizontalSpacing(6);
  grid->setVerticalSpacing(4);
  int row = 0;

  file_line_edit_ = new QLineEdit(page);
  file_line_edit_->setPlaceholderText("Select File");
  file_line_edit_->setReadOnly(true);
  grid->addWidget(file_line_edit_, row, 0);

  browse_button_ = new QPushButton("...", page);
  browse_button_->setFixedWidth(30);
  grid->addWidget(browse_button_, row, 1);
  ++row;

  auto add_spin_row = [&](const QString &label, QSpinBox *&target, int minimum, int maximum,
                          int value) {
    grid->addWidget(new QLabel(label, page), row, 0);
    target = create_spin_box(page, minimum, maximum, value);
    grid->addWidget(target, row, 1);
    ++row;
  };

  add_spin_row("Input FPS Limit (0 = unlimited)", fps_spin_, 0, 999999, 0);
  // Apply a complete rate once instead of restarting playback for each digit.
  fps_spin_->setKeyboardTracking(false);
  fps_spin_->setToolTip("Press Enter or leave the field to apply the playback limit.");
  add_spin_row("Start Index", start_index_spin_, 0, 999999, 1);
  add_spin_row("End Index", end_index_spin_, 1, 999999, 60);

  auto load_methods  = QStringList{"Read Live", "Load in CPU RAM", "Load in GPU RAM"};
  load_method_combo_ = create_combo_box(page, load_methods);
  grid->addWidget(load_method_combo_, row, 0, 1, 2);
  ++row;

  grid->setRowStretch(row, 1);

  return page;
}

QWidget *ImportWidget::create_camera_page() {
  auto *page = new QWidget(this);
  auto *grid = new QGridLayout(page);
  grid->setContentsMargins(0, 0, 0, 0);
  grid->setHorizontalSpacing(6);
  grid->setVerticalSpacing(4);
  int row = 0;

  grid->addWidget(new QLabel("Camera", page), row, 0);
  camera_combo_ = create_combo_box(page, QStringList{"Ametek S710 Euresys Coaxlink Octo",
                                                     "Ametek S711 Euresys Coaxlink QSFP+",
                                                     "Ametek S991 Euresys Coaxlink QSFP+"});
  grid->addWidget(camera_combo_, row, 1);
  ++row;

  grid->addWidget(new QLabel("Config File", page), row, 0);
  auto *config_row    = new QWidget(page);
  auto *config_layout = new QHBoxLayout(config_row);
  config_layout->setContentsMargins(0, 0, 0, 0);
  config_layout->setSpacing(4);
  camera_config_combo_ = create_combo_box(config_row, load_available_camera_configs());
  config_layout->addWidget(camera_config_combo_, 1);
  camera_config_browse_button_ = new QPushButton("...", config_row);
  camera_config_browse_button_->setFixedWidth(30);
  camera_config_browse_button_->setToolTip("Browse for a camera configuration JSON file");
  config_layout->addWidget(camera_config_browse_button_);
  grid->addWidget(config_row, row, 1);
  ++row;

  grid->setRowStretch(row, 1);

  return page;
}

void ImportWidget::browse_camera_config() {
  const QString app_data_base = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation);
  const QString config_directory =
      QDir(app_data_base)
          .filePath(QCoreApplication::applicationVersion() + QStringLiteral("/camera_configs"));
  QDir().mkpath(config_directory);
  const QString source_path = QFileDialog::getOpenFileName(
      this, tr("Select Camera Configuration"), config_directory, tr("JSON files (*.json)"));
  if (source_path.isEmpty()) {
    return;
  }

  const QFileInfo source_info(source_path);
  const QString   target_path =
      QDir(config_directory).filePath(source_info.completeBaseName() + QStringLiteral(".json"));
  const QString source_canonical = source_info.canonicalFilePath();
  const QString target_canonical = QFileInfo(target_path).canonicalFilePath();
  const bool    same_file = !source_canonical.isEmpty() && source_canonical == target_canonical;
  if (!same_file) {
    if (QFileInfo::exists(target_path)) {
      const auto answer =
          QMessageBox::question(this, tr("Replace Camera Configuration"),
                                tr("A camera configuration named '%1' already exists. Replace it?")
                                    .arg(QFileInfo(target_path).fileName()),
                                QMessageBox::Yes | QMessageBox::No, QMessageBox::No);
      if (answer != QMessageBox::Yes) {
        return;
      }
      if (!QFile::remove(target_path)) {
        QMessageBox::warning(this, tr("Camera Configuration"),
                             tr("Could not replace the existing camera configuration."));
        return;
      }
    }
    if (!QFile::copy(source_path, target_path)) {
      QMessageBox::warning(this, tr("Camera Configuration"),
                           tr("Could not copy the selected camera configuration."));
      return;
    }
  }

  const QString config_name = QFileInfo(target_path).completeBaseName();
  if (camera_config_combo_->findText(config_name) < 0) {
    camera_config_combo_->addItem(config_name);
  }
  camera_config_combo_->setCurrentText(config_name);
}

QStringList ImportWidget::load_available_camera_configs() {
  QString appDataBase       = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation);
  QString appDataPath       = appDataBase + "/" + QCoreApplication::applicationVersion();
  QString cameraConfigsPath = appDataPath + "/" + "camera_configs";
  QDir    dir(cameraConfigsPath);

  QStringList filters;
  filters << QStringLiteral("*.json");
  QFileInfoList files = dir.entryInfoList(filters, QDir::Files | QDir::Readable, QDir::Name);

  QStringList names;
  for (const QFileInfo &fi : files) {
    names << fi.completeBaseName();
  }

  return names;
}

void ImportWidget::update_sampling_frequency_from_camera_config() {
  const QString app_data_base = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation);
  const QString config_path   = app_data_base + "/" + QCoreApplication::applicationVersion() +
                                "/camera_configs/" + camera_config_combo_->currentText() + ".json";
  QFile         config_file(config_path);
  if (!config_file.open(QIODevice::ReadOnly)) {
    return;
  }

  const auto document = QJsonDocument::fromJson(config_file.readAll());
  if (!document.isObject()) {
    return;
  }

  const auto  root = document.object();
  QJsonObject camera;
  if (root.value("s711").isObject()) {
    camera = root.value("s711").toObject();
  } else if (root.value("s710").isObject()) {
    camera = root.value("s710").toObject();
  } else if (root.value("s991").isObject()) {
    camera = root.value("s991").toObject();
  } else {
    return;
  }

  const double cycle_minimum_period_us = camera.value("CycleMinimumPeriod").toDouble();
  if (cycle_minimum_period_us > 0.0) {
    set_sampling_frequency_hz(1.0e6 / cycle_minimum_period_us);
  }
}

void ImportWidget::set_file_path(const QString &path) {
  file_line_edit_->setText(path);
  update_source();
}

void ImportWidget::clear_validation_styles() {
  clear_validation_error(file_line_edit_);
  clear_validation_error(fps_spin_);
  clear_validation_error(sampling_frequency_spin_);
  clear_validation_error(start_index_spin_);
  clear_validation_error(end_index_spin_);
  clear_validation_error(camera_config_combo_);
}

void ImportWidget::update_source() {
  std::map<std::string, pipeline::ImportSource> source_from_str{
      {"Ametek S710 Euresys Coaxlink Octo",
       pipeline::ImportSource::AMETEK_S710_EURESYS_COAXLINK_OCTO},
      {"Ametek S711 Euresys Coaxlink QSFP+",
       pipeline::ImportSource::AMETEK_S711_EURESYS_COAXLINK_QSFP},
      {"Ametek S991 Euresys Coaxlink QSFP+",
       pipeline::ImportSource::AMETEK_S991_EURESYS_COAXLINK_QSFP},
  };

  double dx = kDefaultPixelPitchUm, dy = kDefaultPixelPitchUm;
  if (!is_camera_mode()) {
    if (is_source_valid()) {
      auto load_path = get_file_path().toStdString();
      try {
        if (const auto footer = holofile::Reader(load_path).footer()) {
          if (auto pitch = pipeline::read_pixel_pitch(footer->pipeline_settings.at("info"))) {
            dx = pitch->first;
            dy = pitch->second;
          }
        }
      } catch (const std::exception &error) {
        logger()->warn("[ImportWidget::update_source] could not read pixel pitch from {}: {}; "
                       "using default={}",
                       load_path, error.what(), kDefaultPixelPitchUm);
      }
    }
  } else {
    QString source      = get_camera_type();
    auto    name        = pipeline::to_string(source_from_str.at(source.toStdString()));
    auto    pixel_pitch = holocam::name_to_info.at(name).pixel_size;

    dx = dy = pixel_pitch;
  }

  set_pixel_pitch_um(dx, dy);
}
} // namespace holovibes::ui
