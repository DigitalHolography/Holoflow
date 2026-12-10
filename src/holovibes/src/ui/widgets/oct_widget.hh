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

#include <array>

#include <QCheckBox>
#include <QDoubleSpinBox>
#include <QSpinBox>
#include <QWidget>

#include "pipeline/oct_pipeline.hh"

namespace holovibes::ui {

/// Reconstruction and playback settings of the OCT image mode.
class OctWidget : public QWidget {
  Q_OBJECT

public:
  explicit OctWidget(QWidget *parent = nullptr);

  [[nodiscard]] pipeline::OctSettings settings() const;
  void                                set_settings(const pipeline::OctSettings &settings);

  void mark_invalid();
  void clear_validation_styles();

signals:
  void settings_changed();

private:
  /// Controls highlighted when validation rejects the OCT settings.
  [[nodiscard]] std::array<QWidget *, 4> validated_widgets() const;

  QSpinBox       *window_spin_;
  QDoubleSpinBox *focus_mm_spin_;
  QDoubleSpinBox *pitch_um_spin_;
  QCheckBox      *filter_check_;
  QSpinBox       *filter_inner_spin_;
  QSpinBox       *filter_outer_spin_;
  QCheckBox      *playback_check_;
  QSpinBox       *playback_fps_spin_;
};

} // namespace holovibes::ui
