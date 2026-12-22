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

#include "ui/validation_presenter.hh"

#include "pipeline/field_help.hh"
#include "ui/widgets/export_widget.hh"
#include "ui/widgets/image_rendering_widget.hh"
#include "ui/widgets/import_widget.hh"
#include "ui/widgets/pipeline_queues_widget.hh"
#include "ui/widgets/validation_style.hh"
#include "ui/widgets/view_widget.hh"

#include <QStringList>
#include <array>
#include <span>

namespace holovibes::ui {
namespace {

struct FieldBinding {
  pipeline::SettingsField field;
  QWidget                *widget;
};

QString severity_name(pipeline::ValidationSeverity severity) {
  switch (severity) {
  case pipeline::ValidationSeverity::Warning:
    return QStringLiteral("Warning");
  case pipeline::ValidationSeverity::Error:
    return QStringLiteral("Error");
  }
  return {};
}

QString field_tooltip(const pipeline::FieldHelp                        &help,
                      std::span<const pipeline::ValidationIssue *const> issues) {
  QStringList lines;
  lines << QString::fromStdString(help.title);
  lines << QString();
  lines << QString::fromStdString(help.description);
  if (!help.constraints.empty()) {
    lines << QString();
    lines << QStringLiteral("Constraints:");
    for (const auto *constraint : help.constraints)
      lines << QStringLiteral("- %1").arg(constraint);
  }
  if (!issues.empty()) {
    lines << QString();
    lines << QStringLiteral("Current issues:");
    for (const auto *issue : issues) {
      lines << QStringLiteral("- %1: %2")
                   .arg(severity_name(issue->severity), QString::fromStdString(issue->message));
    }
  }
  return lines.join('\n');
}

} // namespace

void present_validation(const pipeline::ValidationResult &result,
                        const ValidationWidgets          &widgets) {
  using pipeline::SettingsField;
  const std::array bindings = {
      FieldBinding{SettingsField::LoadPath, widgets.import->file_line_edit()},
      FieldBinding{SettingsField::CameraConfigPath, widgets.import->camera_config_combo()},
      FieldBinding{SettingsField::InputSamplingFrequency,
                   widgets.import->sampling_frequency_spin()},
      FieldBinding{SettingsField::LoadBegin, widgets.import->start_index_spin()},
      FieldBinding{SettingsField::LoadEnd, widgets.import->end_index_spin()},
      FieldBinding{SettingsField::LoadBatch, widgets.queues->input_batch_size_spin()},
      FieldBinding{SettingsField::Filter2D, widgets.rendering->filter_2d_check()},
      FieldBinding{SettingsField::Filter2DInnerRadius, widgets.rendering->filter_2d_inner_spin()},
      FieldBinding{SettingsField::Filter2DOuterRadius, widgets.rendering->filter_2d_outer_spin()},
      FieldBinding{SettingsField::SpacialMethod, widgets.rendering->space_transform_combo()},
      FieldBinding{SettingsField::AspPadding, widgets.rendering->asp_padding_check()},
      FieldBinding{SettingsField::AspPadding, widgets.rendering->asp_padded_width_spin()},
      FieldBinding{SettingsField::AspPadding, widgets.rendering->asp_padded_height_spin()},
      FieldBinding{SettingsField::TimeMethod, widgets.rendering->time_transform_combo()},
      FieldBinding{SettingsField::TimeWindow, widgets.rendering->time_window_spin()},
      FieldBinding{SettingsField::TimeStride, widgets.rendering->time_stride_spin()},
      FieldBinding{SettingsField::LocalPcaKernelWidth,
                   widgets.rendering->local_pca_kernel_width_spin()},
      FieldBinding{SettingsField::LocalPcaKernelHeight,
                   widgets.rendering->local_pca_kernel_height_spin()},
      FieldBinding{SettingsField::LocalPcaStepWidth,
                   widgets.rendering->local_pca_step_width_spin()},
      FieldBinding{SettingsField::LocalPcaStepHeight,
                   widgets.rendering->local_pca_step_height_spin()},
      FieldBinding{SettingsField::LocalPcaRankFactor,
                   widgets.rendering->local_pca_rank_factor_spin()},
      FieldBinding{SettingsField::TimeZBegin, widgets.view->z_spin()},
      FieldBinding{SettingsField::TimeZEnd, widgets.view->z_width_spin()},
      FieldBinding{SettingsField::PpAccumulation, widgets.view->accumulation_spin()},
      FieldBinding{SettingsField::PpFlatfieldCutoffPeriod,
                   widgets.view->flatfield_cutoff_period_um()},
      FieldBinding{SettingsField::PpSpatialContrastWindowSize,
                   widgets.rendering->spatial_contrast_window_size()},
      FieldBinding{SettingsField::PpSpatialContrastDimensions,
                   widgets.rendering->get_spatial_contrast_dimensions() == 3
                       ? static_cast<QWidget *>(widgets.rendering->time_transform_combo())
                       : static_cast<QWidget *>(widgets.rendering->space_transform_combo())},
      FieldBinding{SettingsField::PpSpatialContrastMethod,
                   widgets.rendering->spatial_contrast_method()},
      FieldBinding{SettingsField::PpConvolution, widgets.rendering->convolution_combo()},
      FieldBinding{SettingsField::PpRegistration, widgets.view->registration_check()},
      FieldBinding{SettingsField::RecordingPath, widgets.export_widget->file_line_edit()},
      FieldBinding{SettingsField::RecordingCount, widgets.export_widget->frames_spin()},
      FieldBinding{SettingsField::RecordingFormat, widgets.export_widget->format_combo()},
      FieldBinding{SettingsField::RecordingCodec, widgets.export_widget->codec_combo()},
      FieldBinding{SettingsField::RecordingMotionCompensation,
                   widgets.export_widget->motion_compensation_check()},
      FieldBinding{SettingsField::AutofocusNbSubaps,
                   widgets.rendering->autofocus_widget()->nb_subaps_spin()},
      FieldBinding{SettingsField::AutofocusNbIter,
                   widgets.rendering->autofocus_widget()->nb_iter_spin()},
  };

  for (const auto &binding : bindings) {
    if (binding.widget == nullptr)
      continue;
    const auto  issues = result.issues_for(binding.field);
    const auto &help   = pipeline::get_field_help(binding.field);
    binding.widget->setToolTip(field_tooltip(help, std::span{issues}));
    if (!issues.empty())
      mark_validation_error(binding.widget);
  }
}

} // namespace holovibes::ui
