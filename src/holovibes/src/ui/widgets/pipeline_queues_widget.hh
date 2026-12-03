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
#include <QGroupBox>
#include <QLabel>
#include <QPushButton>
#include <QSpinBox>
#include <QStringList>
#include <array>

#include "pipeline/settings.hh"

namespace holovibes::ui {

class PipelineQueuesWidget : public QGroupBox {
  Q_OBJECT
public:
  explicit PipelineQueuesWidget(QWidget *parent = nullptr);
  bool      is_queue_sizing_auto() const;
  void      set_queue_sizing_auto(bool enabled);
  int       max_vram_percent() const;
  int       max_ram_percent() const;
  int       target_frames_per_batch() const;
  int       input_batch_size() const;
  void      set_input_batch_size(int value);
  void      set_input_batch_available(bool available);
  QSpinBox *input_batch_size_spin();
  void      mark_input_batch_invalid();
  void      clear_input_batch_validation();
  void      set_planner_settings(int max_vram, int max_ram, int target_frames);
  void      set_auto_plan(const QStringList &queues, int planner_target, int source_batch);
  int       apply_auto_values();
  std::array<int, pipeline::kManualQueueDepthCount> manual_queue_depths() const;
  void set_manual_queue_depths(const std::array<int, pipeline::kManualQueueDepthCount> &depths);

signals:
  void settings_changed();
  void copy_auto_values_requested();

private:
  void                                                     update_queue_size_visibility();
  QCheckBox                                               *queue_sizing_auto_check_;
  QLabel                                                  *input_batch_label_;
  QSpinBox                                                *max_vram_spin_;
  QSpinBox                                                *max_ram_spin_;
  QSpinBox                                                *input_batch_spin_;
  QPushButton                                             *use_auto_values_button_;
  std::array<QLabel *, pipeline::kManualQueueDepthCount>   manual_queue_labels_{};
  std::array<QSpinBox *, pipeline::kManualQueueDepthCount> manual_queue_spins_{};
  QStringList                                              auto_queue_values_;
  int                                                      auto_target_frames_    = 0;
  int                                                      auto_source_batch_     = 0;
  bool                                                     input_batch_available_ = true;
  std::array<int, pipeline::kManualQueueDepthCount>        stored_manual_depths_{};
};

} // namespace holovibes::ui
