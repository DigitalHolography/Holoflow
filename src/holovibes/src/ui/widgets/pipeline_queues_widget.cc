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
#include <QHBoxLayout>
#include <QPushButton>
#include <QSignalBlocker>
#include <QWidget>

#include <algorithm>
#include <limits>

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
  int row                  = 0;
  queue_sizing_auto_check_ = new QCheckBox(tr("Use Auto Values"), this);
  queue_sizing_auto_check_->setToolTip(
      tr("Auto chooses Holofile source batch and pipeline queue capacities from frame dimensions, "
         "expected FPS, available memory, and task window/stride alignment. Unlimited playback "
         "uses a bounded planning rate only; it is not throttled. Manual mode leaves Input batch "
         "size user-controlled."));
  layout->addWidget(queue_sizing_auto_check_, row++, 0, 1, 2);
  auto add_queue_spin = [&](const QString &name, QLabel *&label, QSpinBox *&spin, int value) {
    label = new QLabel(name, this);
    layout->addWidget(label, row, 0);
    spin = create_spin_box(this, value);
    layout->addWidget(spin, row++, 1);
  };
  auto add_setting = [&](const QString &name, QSpinBox *&spin, int lo, int hi, int val,
                         const QString &tip) {
    auto *label = new QLabel(name, this);
    layout->addWidget(label, row, 0);
    spin = new QSpinBox(this);
    spin->setRange(lo, hi);
    spin->setValue(val);
    spin->setToolTip(tip);
    label->setToolTip(tip);
    layout->addWidget(spin, row++, 1);
    connect(spin, qOverload<int>(&QSpinBox::valueChanged), this,
            &PipelineQueuesWidget::settings_changed);
  };
  add_setting(tr("Maximum VRAM:"), max_vram_spin_, 0, 100, 90,
              tr("Percent of total VRAM available to queues after subtracting current use."));
  add_setting(tr("Maximum RAM:"), max_ram_spin_, 0, 100, 75,
              tr("Percent of total host RAM available to queues after current use and 256 MiB "
                 "minimum headroom."));
  max_vram_spin_->setSuffix(" %");
  max_ram_spin_->setSuffix(" %");

  const QString batch_tip = tr("Manual target frames per batch. In auto mode pipeline queue sizes "
                               "and Holofile source batch are planned automatically.");
  target_batch_label_     = new QLabel(tr("Target frames per batch:"), this);
  layout->addWidget(target_batch_label_, row, 0);
  target_batch_spin_ = new QSpinBox(this);
  target_batch_spin_->setRange(0, 4096);
  target_batch_spin_->setValue(0);
  target_batch_spin_->setSpecialValueText(tr("Auto"));
  target_batch_spin_->setToolTip(batch_tip);
  target_batch_label_->setToolTip(batch_tip);
  auto *batch_controls = new QWidget(this);
  auto *batch_layout   = new QHBoxLayout(batch_controls);
  batch_layout->setContentsMargins(0, 0, 0, 0);
  batch_layout->addWidget(target_batch_spin_, 1);
  use_auto_values_button_ = new QPushButton(tr("Apply Auto Values"), batch_controls);
  use_auto_values_button_->setToolTip(
      tr("Copy the latest finalized Auto planner target, Holofile read batch, and active queue "
         "capacities into Manual controls."));
  batch_layout->addWidget(use_auto_values_button_);
  layout->addWidget(batch_controls, row++, 1);
  connect(use_auto_values_button_, &QPushButton::clicked, this,
          &PipelineQueuesWidget::copy_auto_values_requested);
  input_batch_label_ = new QLabel(tr("Input batch size:"), this);
  input_batch_label_->setToolTip(tr("Number of Holofile frames read per input batch."));
  layout->addWidget(input_batch_label_, row, 0);
  input_batch_spin_ = new QSpinBox(this);
  input_batch_spin_->setRange(1, std::numeric_limits<int>::max());
  input_batch_spin_->setValue(32);
  input_batch_spin_->setToolTip(
      tr("Manual number of Holofile frames per input read. Auto mode deduces this value from frame "
         "size, effective input rate, and temporal processing constraints."));
  layout->addWidget(input_batch_spin_, row++, 1);
  connect(input_batch_spin_, qOverload<int>(&QSpinBox::valueChanged), this,
          &PipelineQueuesWidget::settings_changed);
  const std::array<QString, pipeline::kManualQueueDepthCount> queue_names{
      tr("Raw display depth:"),
      tr("GPU input depth:"),
      tr("Time-frequency input depth:"),
      tr("Timing dual-reader depth:"),
      tr("Aberration correction depth:"),
      tr("Shack-Hartmann display depth:"),
      tr("Shack-Hartmann xcorr display depth:"),
      tr("Zernike coefficients display depth:"),
      tr("Zernike phase display depth:"),
      tr("Spatial contrast GPU input depth:"),
      tr("Processed recording depth:"),
      tr("Processed display depth:"),
      tr("Sliding average depth:")};
  const std::array<int, pipeline::kManualQueueDepthCount> queue_defaults{8, 64, 2,  8, 2, 8, 8,
                                                                         8, 8,  64, 8, 4, 8};
  stored_manual_depths_ = queue_defaults;
  for (std::size_t i = 0; i < manual_queue_spins_.size(); ++i) {
    manual_queue_labels_[i] = new QLabel(queue_names[i], this);
    layout->addWidget(manual_queue_labels_[i], row, 0);
    manual_queue_spins_[i] = create_spin_box(this, queue_defaults[i]);
    manual_queue_spins_[i]->setToolTip(tr("Manual queue target capacity, in events/batches."));
    layout->addWidget(manual_queue_spins_[i], row++, 1);
    connect(manual_queue_spins_[i], qOverload<int>(&QSpinBox::valueChanged), this,
            [this, i](int value) {
              if (!is_queue_sizing_auto())
                stored_manual_depths_[i] = value;
              emit settings_changed();
            });
  }
  connect(target_batch_spin_, qOverload<int>(&QSpinBox::valueChanged), this,
          &PipelineQueuesWidget::settings_changed);
  update_queue_size_visibility();
  connect(queue_sizing_auto_check_, &QCheckBox::toggled, this, [this]() {
    update_queue_size_visibility();
    emit settings_changed();
  });
}

bool PipelineQueuesWidget::is_queue_sizing_auto() const {
  return queue_sizing_auto_check_->isChecked();
}
void PipelineQueuesWidget::set_queue_sizing_auto(bool enabled) {
  const QSignalBlocker blocker(queue_sizing_auto_check_);
  queue_sizing_auto_check_->setChecked(enabled);
  update_queue_size_visibility();
}

int  PipelineQueuesWidget::max_vram_percent() const { return max_vram_spin_->value(); }
int  PipelineQueuesWidget::max_ram_percent() const { return max_ram_spin_->value(); }
int  PipelineQueuesWidget::target_frames_per_batch() const { return target_batch_spin_->value(); }
int  PipelineQueuesWidget::input_batch_size() const { return input_batch_spin_->value(); }
void PipelineQueuesWidget::set_input_batch_size(int value) { input_batch_spin_->setValue(value); }
void PipelineQueuesWidget::set_input_batch_available(bool available) {
  input_batch_available_ = available;
  update_queue_size_visibility();
}
QSpinBox *PipelineQueuesWidget::input_batch_size_spin() { return input_batch_spin_; }
void PipelineQueuesWidget::mark_input_batch_invalid() { mark_validation_error(input_batch_spin_); }
void PipelineQueuesWidget::clear_input_batch_validation() {
  clear_validation_error(input_batch_spin_);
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
  if (!is_queue_sizing_auto()) {
    for (std::size_t i = 0; i < depths.size(); ++i) {
      const QSignalBlocker blocker(manual_queue_spins_[i]);
      manual_queue_spins_[i]->setRange(1, 4096);
      manual_queue_spins_[i]->setSpecialValueText(QString());
      manual_queue_spins_[i]->setValue(stored_manual_depths_[i]);
      manual_queue_spins_[i]->setEnabled(true);
    }
  }
}

void PipelineQueuesWidget::set_auto_plan(const QStringList &queues, int planner_target,
                                         int source_batch) {
  auto_queue_values_  = queues;
  auto_target_frames_ = planner_target;
  auto_source_batch_  = source_batch;
  use_auto_values_button_->setEnabled(planner_target > 0);
  if (is_queue_sizing_auto())
    update_queue_size_visibility();
}

int PipelineQueuesWidget::apply_auto_values() {
  if (auto_target_frames_ <= 0)
    return 0;
  set_queue_sizing_auto(false);
  {
    const QSignalBlocker blocker(input_batch_spin_);
    input_batch_spin_->setValue(auto_source_batch_);
  }
  {
    const QSignalBlocker blocker(target_batch_spin_);
    target_batch_spin_->setValue(auto_target_frames_);
  }
  const std::array<QString, pipeline::kManualQueueDepthCount> names{
      QStringLiteral("raw display"),
      QStringLiteral("GPU input"),
      QStringLiteral("time-frequency input"),
      QStringLiteral("timing dual-reader"),
      QStringLiteral("aberration correction"),
      QStringLiteral("Shack-Hartmann display"),
      QStringLiteral("Shack-Hartmann xcorr display"),
      QStringLiteral("Zernike coefficients display"),
      QStringLiteral("Zernike phase display"),
      QStringLiteral("spatial contrast GPU input"),
      QStringLiteral("processed recording"),
      QStringLiteral("processed display"),
      QStringLiteral("sliding average")};
  for (const auto &item : auto_queue_values_) {
    const int separator = item.lastIndexOf('=');
    if (separator <= 0)
      continue;
    bool      ok    = false;
    const int depth = item.mid(separator + 1).toInt(&ok);
    if (!ok || depth <= 0)
      continue;
    const QString name = item.left(separator);
    for (std::size_t i = 0; i < names.size(); ++i)
      if (names[i] == name) {
        stored_manual_depths_[i] = std::clamp(depth, 1, 4096);
        const QSignalBlocker blocker(manual_queue_spins_[i]);
        manual_queue_spins_[i]->setRange(1, 4096);
        manual_queue_spins_[i]->setSpecialValueText(QString());
        manual_queue_spins_[i]->setValue(stored_manual_depths_[i]);
      }
  }
  return auto_source_batch_;
}
void PipelineQueuesWidget::set_planner_settings(int vram, int ram, int target) {
  const QSignalBlocker vram_blocker(max_vram_spin_);
  const QSignalBlocker ram_blocker(max_ram_spin_);
  const QSignalBlocker target_blocker(target_batch_spin_);
  max_vram_spin_->setValue(vram);
  max_ram_spin_->setValue(ram);
  target_batch_spin_->setValue(is_queue_sizing_auto() ? 0 : target);
  update_queue_size_visibility();
}

void PipelineQueuesWidget::update_queue_size_visibility() {
  const bool automatic           = queue_sizing_auto_check_->isChecked();
  const bool input_batch_visible = !automatic && input_batch_available_;
  input_batch_label_->setVisible(input_batch_visible);
  input_batch_spin_->setVisible(input_batch_visible);
  input_batch_spin_->setEnabled(input_batch_visible);
  target_batch_label_->setVisible(!automatic);
  target_batch_spin_->setVisible(!automatic);
  use_auto_values_button_->setVisible(!automatic);
  for (auto *label : manual_queue_labels_)
    label->setVisible(true);
  for (std::size_t i = 0; i < manual_queue_spins_.size(); ++i) {
    auto *spin = manual_queue_spins_[i];
    spin->setVisible(true);
    if (automatic) {
      const QString key =
          QString::fromLatin1((std::array<const char *, pipeline::kManualQueueDepthCount>{
              "raw display", "GPU input", "time-frequency input", "timing dual-reader",
              "aberration correction", "Shack-Hartmann display", "Shack-Hartmann xcorr display",
              "Zernike coefficients display", "Zernike phase display", "spatial contrast GPU input",
              "processed recording", "processed display", "sliding average"})[i]);
      int depth = -1;
      for (const auto &item : auto_queue_values_) {
        const int separator = item.lastIndexOf('=');
        if (separator > 0 && item.left(separator) == key) {
          bool      ok     = false;
          const int parsed = item.mid(separator + 1).toInt(&ok);
          if (ok && parsed > 0)
            depth = parsed;
          break;
        }
      }
      const QSignalBlocker blocker(spin);
      spin->setRange(0, 4096);
      spin->setSpecialValueText(auto_target_frames_ <= 0 ? tr("Pending") : tr("Inactive"));
      spin->setValue(depth > 0 ? std::clamp(depth, 1, 4096) : 0);
      spin->setEnabled(false);
    } else {
      const QSignalBlocker blocker(spin);
      spin->setRange(1, 4096);
      spin->setSpecialValueText(QString());
      spin->setValue(stored_manual_depths_[i]);
      spin->setEnabled(true);
    }
  }
  if (!automatic && target_batch_spin_->value() != 0) {
    const QSignalBlocker blocker(target_batch_spin_);
    target_batch_spin_->setValue(0);
  }
}

} // namespace holovibes::ui
