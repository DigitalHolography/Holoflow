// Copyright 2026 Digital Holography Foundation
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

#include "ui/mode_policy.hh"

#include <QObject>

namespace holovibes::ui {
namespace {

QString processing_name(const pipeline::Settings &settings) {
  if (settings.pp_spatial_contrast)
    return QObject::tr("LSCI %1D").arg(settings.pp_spatial_contrast_dimensions);
  if (settings.spacial_method == pipeline::SpacialMethod::FRESNEL_DIFFRACTION &&
      settings.time_method == pipeline::TimeMethod::PRINCIPAL_COMPONENT_ANALYSIS)
    return QObject::tr("Doppler");
  return QObject::tr("another processing setup");
}

bool matches_ui_choice(const SettingsFileUiState *settings, const QString &key,
                       const QString &expected) {
  return !settings || !settings->contains(key) || settings->value(key).toString() == expected;
}

} // namespace

std::optional<QString> settings_import_error(ApplicationMode            mode,
                                             const pipeline::Settings  &processing,
                                             const SettingsFileUiState *ui_settings) {
  if (mode == ApplicationMode::General)
    return std::nullopt;

  if (profile_id(mode) == ProfileId::Doppler) {
    const bool compatible =
        processing.spacial_method == pipeline::SpacialMethod::FRESNEL_DIFFRACTION &&
        processing.time_method == pipeline::TimeMethod::PRINCIPAL_COMPONENT_ANALYSIS &&
        !processing.pp_spatial_contrast && !processing.pp_local_pca &&
        matches_ui_choice(ui_settings, QStringLiteral("rendering/space_transform"),
                          QStringLiteral("Fresnel Diffraction")) &&
        matches_ui_choice(ui_settings, QStringLiteral("rendering/time_transform"),
                          QStringLiteral("Global PCA"));
    if (!compatible)
      return QObject::tr("This settings file uses %1 processing. Doppler requires Fresnel "
                         "Diffraction with Global PCA; no settings were loaded.")
          .arg(processing_name(processing));
    return std::nullopt;
  }

  const int  lsci_dimensions = processing.pp_spatial_contrast_dimensions;
  const bool compatible =
      processing.pp_spatial_contrast && (lsci_dimensions == 2 || lsci_dimensions == 3) &&
      processing.spacial_method == pipeline::SpacialMethod::NONE &&
      processing.time_method == pipeline::TimeMethod::NONE && !processing.pp_local_pca &&
      matches_ui_choice(ui_settings, QStringLiteral("rendering/space_transform"),
                        lsci_dimensions == 2 ? QStringLiteral("LSCI (2D)")
                                             : QStringLiteral("None")) &&
      matches_ui_choice(ui_settings, QStringLiteral("rendering/time_transform"),
                        lsci_dimensions == 3 ? QStringLiteral("LSCI (3D)")
                                             : QStringLiteral("None"));
  if (!compatible)
    return QObject::tr("This settings file uses %1 processing. The LSCI page requires "
                       "LSCI 2D or 3D settings; no settings were loaded.")
        .arg(processing_name(processing));
  return std::nullopt;
}

} // namespace holovibes::ui
