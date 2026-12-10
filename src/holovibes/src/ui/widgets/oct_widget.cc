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

#include "ui/widgets/oct_widget.hh"

#include <QGridLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QSignalBlocker>
#include <limits>

#include "ui/widgets/validation_style.hh"

namespace holovibes::ui {

namespace {

constexpr double kMetresPerMillimetre = 1e-3;
constexpr double kMetresPerMicrometre = 1e-6;
constexpr int    kLengthDecimals      = 3;
constexpr double kMaxFocusMm          = 1000.0;
constexpr double kMaxPitchUm          = 1000.0;
constexpr int    kLargeSpinMax        = std::numeric_limits<int>::max();

} // namespace

OctWidget::OctWidget(QWidget *parent) : QWidget(parent) {
  auto *layout = new QGridLayout(this);
  layout->setContentsMargins(0, 0, 0, 0);
  layout->setHorizontalSpacing(6);
  layout->setVerticalSpacing(4);
  layout->setColumnStretch(1, 1);
  int row = 0;

  window_spin_ = new QSpinBox(this);
  window_spin_->setRange(pipeline::kOctMinWindow, kLargeSpinMax);
  window_spin_->setToolTip(tr("Frames reconstructed into one volume; one depth plane per frame."));
  layout->addWidget(new QLabel(tr("Window (frames):"), this), row, 0);
  layout->addWidget(window_spin_, row++, 1);

  focus_mm_spin_ = new QDoubleSpinBox(this);
  focus_mm_spin_->setRange(-kMaxFocusMm, kMaxFocusMm);
  focus_mm_spin_->setDecimals(kLengthDecimals);
  focus_mm_spin_->setToolTip(tr("Angular Spectrum propagation distance before the FFT over time."));
  layout->addWidget(new QLabel(tr("Temporal focus (mm):"), this), row, 0);
  layout->addWidget(focus_mm_spin_, row++, 1);

  pitch_um_spin_ = new QDoubleSpinBox(this);
  pitch_um_spin_->setRange(0.0, kMaxPitchUm);
  pitch_um_spin_->setDecimals(kLengthDecimals);
  layout->addWidget(new QLabel(tr("Pitch (µm):"), this), row, 0);
  layout->addWidget(pitch_um_spin_, row++, 1);

  filter_check_         = new QCheckBox(tr("Ring filter"), this);
  auto *filter_controls = new QWidget(this);
  auto *filter_layout   = new QHBoxLayout(filter_controls);
  filter_layout->setContentsMargins(0, 0, 0, 0);
  filter_layout->setSpacing(6);
  filter_inner_spin_ = new QSpinBox(filter_controls);
  filter_inner_spin_->setRange(0, kLargeSpinMax);
  filter_outer_spin_ = new QSpinBox(filter_controls);
  filter_outer_spin_->setRange(0, kLargeSpinMax);
  filter_layout->addWidget(filter_inner_spin_);
  filter_layout->addWidget(filter_outer_spin_);
  layout->addWidget(filter_check_, row, 0);
  layout->addWidget(filter_controls, row++, 1);

  playback_check_    = new QCheckBox(tr("Playback (windows/s)"), this);
  playback_fps_spin_ = new QSpinBox(this);
  playback_fps_spin_->setRange(1, pipeline::kMaxOctPlaybackFps);
  layout->addWidget(playback_check_, row, 0);
  layout->addWidget(playback_fps_spin_, row++, 1);

  set_settings({});

  connect(filter_check_, &QCheckBox::toggled, filter_controls, &QWidget::setEnabled);
  connect(playback_check_, &QCheckBox::toggled, playback_fps_spin_, &QWidget::setEnabled);
  for (auto *spin : {window_spin_, filter_inner_spin_, filter_outer_spin_, playback_fps_spin_}) {
    connect(spin, qOverload<int>(&QSpinBox::valueChanged), this, &OctWidget::settings_changed);
  }
  for (auto *spin : {focus_mm_spin_, pitch_um_spin_}) {
    connect(spin, qOverload<double>(&QDoubleSpinBox::valueChanged), this,
            &OctWidget::settings_changed);
  }
  for (auto *check : {filter_check_, playback_check_}) {
    connect(check, &QCheckBox::toggled, this, &OctWidget::settings_changed);
  }
}

pipeline::OctSettings OctWidget::settings() const {
  pipeline::OctSettings settings{.window           = window_spin_->value(),
                                 .temporal_focus_m = focus_mm_spin_->value() * kMetresPerMillimetre,
                                 .temporal_pitch_m = pitch_um_spin_->value() * kMetresPerMicrometre,
                                 .filter           = std::nullopt,
                                 .playback         = playback_check_->isChecked(),
                                 .playback_fps     = playback_fps_spin_->value()};
  if (filter_check_->isChecked()) {
    settings.filter = pipeline::OctFilter{.inner = filter_inner_spin_->value(),
                                          .outer = filter_outer_spin_->value()};
  }
  return settings;
}

void OctWidget::set_settings(const pipeline::OctSettings &settings) {
  const QSignalBlocker block_window(window_spin_);
  const QSignalBlocker block_focus(focus_mm_spin_);
  const QSignalBlocker block_pitch(pitch_um_spin_);
  const QSignalBlocker block_filter(filter_check_);
  const QSignalBlocker block_inner(filter_inner_spin_);
  const QSignalBlocker block_outer(filter_outer_spin_);
  const QSignalBlocker block_playback(playback_check_);
  const QSignalBlocker block_fps(playback_fps_spin_);

  const pipeline::OctFilter filter = settings.filter.value_or(pipeline::OctFilter{});
  window_spin_->setValue(settings.window);
  focus_mm_spin_->setValue(settings.temporal_focus_m / kMetresPerMillimetre);
  pitch_um_spin_->setValue(settings.temporal_pitch_m / kMetresPerMicrometre);
  filter_check_->setChecked(settings.filter.has_value());
  filter_inner_spin_->setValue(filter.inner);
  filter_outer_spin_->setValue(filter.outer);
  filter_inner_spin_->parentWidget()->setEnabled(settings.filter.has_value());
  playback_check_->setChecked(settings.playback);
  playback_fps_spin_->setValue(settings.playback_fps);
  playback_fps_spin_->setEnabled(settings.playback);
}

std::array<QWidget *, 4> OctWidget::validated_widgets() const {
  return {window_spin_, pitch_um_spin_, filter_check_, playback_fps_spin_};
}

void OctWidget::mark_invalid() {
  for (QWidget *widget : validated_widgets()) {
    mark_validation_error(widget);
  }
}

void OctWidget::clear_validation_styles() {
  for (QWidget *widget : validated_widgets()) {
    clear_validation_error(widget);
  }
}

} // namespace holovibes::ui
