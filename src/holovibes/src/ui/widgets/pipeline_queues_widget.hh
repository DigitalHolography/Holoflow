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

#include <QGroupBox>
#include <QLabel>
#include <QSpinBox>
#include <array>

#include "pipeline/settings.hh"

namespace holovibes::ui {

class PipelineQueuesWidget : public QGroupBox {
  Q_OBJECT
public:
  explicit PipelineQueuesWidget(QWidget *parent = nullptr);
  int       input_batch_size() const;
  void      set_input_batch_size(int value);
  void      set_input_batch_available(bool available);
  void      set_camera_buffer_part_count(int count);
  void      update_input_batch_label();
  QSpinBox *input_batch_size_spin();
  void      mark_input_batch_invalid(const QString &tooltip);
  void      clear_input_batch_validation();
  void      mark_manual_queue_invalid(std::size_t index, const QString &tooltip);
  void      clear_manual_queue_validation();
  std::array<int, pipeline::kManualQueueDepthCount> manual_queue_depths() const;
  void set_manual_queue_depths(const std::array<int, pipeline::kManualQueueDepthCount> &depths);
  void set_memory_estimates(const std::array<qulonglong, pipeline::kManualQueueDepthCount> &bytes,
                            const std::array<bool, pipeline::kManualQueueDepthCount>       &active,
                            qulonglong total_ram, qulonglong total_vram);
signals:
  void settings_changed();

private:
  QLabel                                                  *input_batch_label_;
  QSpinBox                                                *input_batch_spin_;
  std::array<QLabel *, pipeline::kManualQueueDepthCount>   manual_queue_labels_{};
  std::array<QSpinBox *, pipeline::kManualQueueDepthCount> manual_queue_spins_{};
  std::array<QString, pipeline::kManualQueueDepthCount>    manual_queue_names_{};
  QLabel                                                  *total_ram_label_;
  QLabel                                                  *total_vram_label_;
  bool                                                     input_batch_available_    = true;
  int                                                      camera_buffer_part_count_ = 1;
  std::array<int, pipeline::kManualQueueDepthCount>        stored_manual_depths_{};
};

} // namespace holovibes::ui
