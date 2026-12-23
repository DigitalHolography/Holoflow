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
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QGroupBox>
#include <QLineEdit>
#include <QPushButton>
#include <QSpinBox>

namespace holovibes::ui {

class ExportWidget : public QGroupBox {
  Q_OBJECT

public:
  explicit ExportWidget(QWidget *parent = nullptr);

  // Getters
  QString get_image_type() const;
  QString get_format() const;
  QString get_codec() const;
  QString get_resize_algorithm() const;
  QString get_file_path() const;
  QString get_file_name_template() const;
  QString get_tag() const;
  bool    is_motion_compensation_enabled() const;
  double  get_motion_compensation_radius() const;
  bool    is_frame_count_enabled() const;
  int     get_frame_count() const;
  int     get_queue_count() const;
  bool    supports_multiple_queues() const;
  bool    isChecked() const;

  // Setters
  void set_file_path(const QString &path);
  void set_file_name_template(const QString &name);
  void set_frame_count(int count);
  void set_frame_batch_size(int batch_size);
  void set_image_type(const QString &type);
  void set_motion_compensation_enabled(bool enabled);
  void set_motion_compensation_radius(double radius);
  void set_resize_algorithm(const QString &algorithm);
  void setChecked(bool checked);

  void set_camera_recording_enabled(bool enabled);

  // Control button state
  void set_record_enabled(bool enabled);
  void set_stop_enabled(bool enabled);

  // Validation
  void clear_validation_styles();
  void mark_file_invalid();
  void mark_frames_invalid();

  // Access to widgets for connection setup
  QComboBox   *image_type_combo();
  QComboBox   *format_combo();
  QComboBox   *codec_combo();
  QCheckBox   *motion_compensation_check();
  QDoubleSpinBox *motion_compensation_radius_spin();
  QComboBox   *resize_algorithm_combo();
  QLineEdit   *file_line_edit();
  QLineEdit   *file_name_template_edit();
  QPushButton *browse_button();
  QComboBox   *tag_combo();
  QCheckBox   *frames_check();
  QSpinBox    *frames_spin();
  QSpinBox    *queues_spin();
  QPushButton *record_button();
  QPushButton *stop_button();
  QPushButton *stop_fan_button();

signals:
  void record_clicked();
  void stop_clicked();
  void stop_fan_clicked();
  void browse_clicked();
  void settings_changed();
  void file_path_changed();

private:
  void setup_ui();
  void connect_signals();
  void update_codec_choices();
  void update_motion_compensation_control();
  void set_export_controls_enabled(bool enabled);
  void update_record_queue_count_spin();

  QCheckBox   *enable_check_;
  QWidget     *content_container_;
  QComboBox   *image_type_combo_;
  QComboBox   *format_combo_;
  QCheckBox   *motion_compensation_check_;
  QDoubleSpinBox *motion_compensation_radius_spin_;
  QComboBox   *codec_combo_;
  QComboBox   *resize_algorithm_combo_;
  QLineEdit   *file_line_edit_;
  QLineEdit   *file_name_template_edit_;
  QPushButton *browse_button_;
  QComboBox   *tag_combo_;
  QCheckBox   *frames_check_;
  QSpinBox    *frames_spin_;
  QPushButton *frames_lower_button_;
  QPushButton *frames_higher_button_;
  int          frame_batch_size_ = 1;
  QSpinBox    *queues_spin_;
  QPushButton *record_button_;
  QPushButton *stop_button_;
  QPushButton *stop_fan_button_;

  bool camera_recording_enabled_ = false;
};

} // namespace holovibes::ui
