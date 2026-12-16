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

#include "ui/widgets/pipeline_queues_widget.hh"

#include "ui/widgets/validation_style.hh"

#include <QGridLayout>
#include <QSignalBlocker>
#include <QWidget>

#include <algorithm>
#include <cmath>

namespace holovibes::ui {
namespace {
QSpinBox *create_spin_box(QWidget *parent, int value) {
  auto *spin = new QSpinBox(parent);
  spin->setRange(1, 4096);
  spin->setValue(value);
  return spin;
}
} // namespace

PipelineQueuesWidget::PipelineQueuesWidget(QWidget *parent)
    : QGroupBox(tr("PIPELINE QUEUES"), parent) {
  auto *layout = new QGridLayout(this);
  layout->setContentsMargins(6, 6, 6, 6);
  layout->setHorizontalSpacing(6);
  layout->setVerticalSpacing(4);
  layout->setColumnStretch(1, 1);
  int row            = 0;
  input_batch_label_ = new QLabel(this);
  input_batch_label_->setToolTip(tr("Number of source frames in each input batch."));
  layout->addWidget(input_batch_label_, row, 0);
  input_batch_spin_ = new QSpinBox(this);
  input_batch_spin_->setRange(1, 4096);
  input_batch_spin_->setValue(32);
  input_batch_spin_->setToolTip(tr("Number of source frames in each input batch."));
  update_input_batch_label();
  layout->addWidget(input_batch_spin_, row++, 1);
  connect(input_batch_spin_, qOverload<int>(&QSpinBox::valueChanged), this,
          &PipelineQueuesWidget::settings_changed);
  const std::array<QString, pipeline::kManualQueueDepthCount> queue_names{
      tr("Raw display queue (frames):"),
      tr("GPU input queue (frames):"),
      tr("Time-frequency input queue (frames):"),
      tr("Timing dual-reader queue (frames):"),
      tr("Aberration correction queue (frames):"),
      tr("Shack-Hartmann display queue (frames):"),
      tr("Shack-Hartmann xcorr display queue (frames):"),
      tr("Zernike coefficients display queue (frames):"),
      tr("Zernike phase display queue (frames):"),
      tr("Spatial contrast GPU input queue (frames):"),
      tr("Processed recording queue (frames):"),
      tr("Processed display queue (frames):"),
      tr("Sliding average queue (frames):")};
  const std::array<int, pipeline::kManualQueueDepthCount> queue_defaults{8, 64, 2,  8, 2, 8, 8,
                                                                         8, 8,  64, 8, 4, 8};
  stored_manual_depths_ = queue_defaults;
  for (std::size_t i = 0; i < manual_queue_spins_.size(); ++i) {
    manual_queue_names_[i]  = queue_names[i];
    manual_queue_labels_[i] = new QLabel(manual_queue_names_[i], this);
    layout->addWidget(manual_queue_labels_[i], row, 0);
    manual_queue_spins_[i] = create_spin_box(this, queue_defaults[i]);
    manual_queue_spins_[i]->setToolTip(tr("Queue target capacity, in frames."));
    layout->addWidget(manual_queue_spins_[i], row++, 1);
    connect(manual_queue_spins_[i], qOverload<int>(&QSpinBox::valueChanged), this,
            [this, i](int value) {
              stored_manual_depths_[i] = value;
              emit settings_changed();
            });
  }
  total_ram_label_  = new QLabel(this);
  total_vram_label_ = new QLabel(this);
  layout->addWidget(total_ram_label_, row, 0, 1, 2);
  layout->addWidget(total_vram_label_, row + 1, 0, 1, 2);
  set_memory_estimates({}, {}, 0, 0);
}

void PipelineQueuesWidget::set_memory_estimates(
    const std::array<qulonglong, pipeline::kManualQueueDepthCount> &bytes,
    const std::array<bool, pipeline::kManualQueueDepthCount> &active, qulonglong total_ram,
    qulonglong total_vram) {
  constexpr double                                                mb = 1'000'000.0;
  constexpr double                                                gb = 1'000'000'000.0;
  static const std::array<bool, pipeline::kManualQueueDepthCount> device{
      false, true, true, true, true, false, false, true, true, true, false, false, true};
  qulonglong ram = 0, vram = 0;
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    manual_queue_labels_[i]->setEnabled(active[i]);
    manual_queue_spins_[i]->setEnabled(active[i]);
    manual_queue_labels_[i]->setText(manual_queue_names_[i]);
    if (!active[i])
      continue;
    const QString memory = device[i] ? tr("VRAM") : tr("RAM");
    const auto    amount = static_cast<double>(bytes[i]) / mb;
    manual_queue_labels_[i]->setText(QStringLiteral("%1 (%2: %3 MB)")
                                         .arg(manual_queue_names_[i].section(" (", 0, 0), memory)
                                         .arg(amount, 0, 'f', 2));
    (device[i] ? vram : ram) += bytes[i];
  }
  const auto set_total = [gb](QLabel *label, const QString &title, qulonglong used,
                              qulonglong total) {
    label->setText(QStringLiteral("%1: %2 / %3 GB")
                       .arg(title)
                       .arg(static_cast<double>(used) / gb, 0, 'f', 2)
                       .arg(static_cast<double>(total) / gb, 0, 'f', 2));
    label->setStyleSheet(total && used > total ? QStringLiteral("color: red;") : QString());
  };
  set_total(total_ram_label_, tr("Total RAM"), ram, total_ram);
  set_total(total_vram_label_, tr("Total VRAM"), vram, total_vram);
}

int  PipelineQueuesWidget::input_batch_size() const { return input_batch_spin_->value(); }
void PipelineQueuesWidget::set_input_batch_size(int value) { input_batch_spin_->setValue(value); }
void PipelineQueuesWidget::set_input_batch_available(bool available) {
  input_batch_available_ = available;
  input_batch_spin_->setEnabled(available);
  update_input_batch_label();
}
void PipelineQueuesWidget::set_camera_buffer_part_count(int count) {
  camera_buffer_part_count_ = (std::max)(1, count);
  if (!input_batch_available_) {
    const QSignalBlocker blocker(input_batch_spin_);
    input_batch_spin_->setValue(camera_buffer_part_count_);
  }
  update_input_batch_label();
}

void PipelineQueuesWidget::update_input_batch_label() {
  input_batch_label_->setText(
      input_batch_available_
          ? tr("Source batch size (frames):")
          : tr("Source batch size (buffers of %1 frames):").arg(camera_buffer_part_count_));
}
QSpinBox *PipelineQueuesWidget::input_batch_size_spin() { return input_batch_spin_; }
void      PipelineQueuesWidget::mark_input_batch_invalid(const QString &tooltip) {
  mark_validation_error(input_batch_spin_);
  input_batch_spin_->setToolTip(tooltip);
}
void PipelineQueuesWidget::clear_input_batch_validation() {
  clear_validation_error(input_batch_spin_);
  input_batch_spin_->setToolTip(tr("Number of source frames in each input batch."));
}
void PipelineQueuesWidget::mark_manual_queue_invalid(std::size_t index, const QString &tooltip) {
  if (index < manual_queue_spins_.size()) {
    mark_validation_error(manual_queue_spins_[index]);
    manual_queue_spins_[index]->setToolTip(tooltip);
  }
}
void PipelineQueuesWidget::clear_manual_queue_validation() {
  for (auto *spin : manual_queue_spins_) {
    clear_validation_error(spin);
    spin->setToolTip(tr("Queue target capacity, in frames."));
  }
}
std::array<int, pipeline::kManualQueueDepthCount>
PipelineQueuesWidget::manual_queue_depths() const {
  return stored_manual_depths_;
}

void PipelineQueuesWidget::set_manual_queue_depths(
    const std::array<int, pipeline::kManualQueueDepthCount> &depths) {
  for (std::size_t i = 0; i < depths.size(); ++i) {
    if (depths[i] > 0)
      stored_manual_depths_[i] = std::clamp(depths[i], 1, 4096);
  }
  for (std::size_t i = 0; i < depths.size(); ++i) {
    const QSignalBlocker blocker(manual_queue_spins_[i]);
    manual_queue_spins_[i]->setValue(stored_manual_depths_[i]);
  }
}

} // namespace holovibes::ui
