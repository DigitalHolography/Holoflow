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

#include "ui/mode_profile_defaults.hh"

#include <QMap>
#include <QSettings>
#include <QVariant>

namespace holovibes::ui {

namespace {

// -------------------------------------------------------------------------------------------------
// Doppler and LSCI factory presets
// -------------------------------------------------------------------------------------------------

// Edit these values to change what a new profile and the Reset button use. Other controls retain
// their widget defaults from modes/__defaults. Doppler Clinical shares the Doppler profile.
QMap<QString, QVariant> mode_preset(ProfileId profile) {
  switch (profile) {
  case ProfileId::Doppler:
    return {
        {QStringLiteral("pipeline_queues/automatic"), true},
        {QStringLiteral("pipeline_queues/max_vram_percent"), 90},
        {QStringLiteral("pipeline_queues/max_ram_percent"), 75},
        {QStringLiteral("rendering/image_mode"), QStringLiteral("Processed")},
        {QStringLiteral("rendering/time_stride"), 32},
        {QStringLiteral("rendering/time_window"), 32},
        {QStringLiteral("rendering/space_transform"), QStringLiteral("Fresnel Diffraction")},
        {QStringLiteral("rendering/time_transform"), QStringLiteral("Global PCA")},
        {QStringLiteral("rendering/lambda_nm"), 852},
        {QStringLiteral("rendering/focus_mm"), 380},
        {QStringLiteral("view/image_type"), QStringLiteral("M0")},
        {QStringLiteral("view/accumulation"), 1},
        {QStringLiteral("view/flatfield"), true},
        {QStringLiteral("export/enabled"), false},
        {QStringLiteral("export/image_type"), QStringLiteral("Processed Image")},
    };
  case ProfileId::Lsci:
    return {
        {QStringLiteral("pipeline_queues/automatic"), true},
        {QStringLiteral("pipeline_queues/max_vram_percent"), 90},
        {QStringLiteral("pipeline_queues/max_ram_percent"), 75},
        {QStringLiteral("rendering/image_mode"), QStringLiteral("Processed")},
        // LSCI 2D ignores time stride/window; these values are ready if the user switches to 3D.
        {QStringLiteral("rendering/time_stride"), 32},
        {QStringLiteral("rendering/time_window"), 32},
        {QStringLiteral("rendering/space_transform"), QStringLiteral("LSCI (2D)")},
        {QStringLiteral("rendering/time_transform"), QStringLiteral("None")},
        {QStringLiteral("view/spatial_contrast_window_size"), 7},
        {QStringLiteral("view/spatial_contrast_method"), QStringLiteral("Kernel")},
        {QStringLiteral("view/spatial_contrast_display_max"), 0.75},
        {QStringLiteral("view/spatial_contrast_invert_display"), false},
        {QStringLiteral("export/enabled"), false},
        {QStringLiteral("export/image_type"), QStringLiteral("Processed Image")},
    };
  case ProfileId::General:
    return {};
  }
  return {};
}

QMap<QString, QVariant> read_group_values(QSettings &settings, const QString &group) {
  settings.beginGroup(group);
  QMap<QString, QVariant> values;
  for (const QString &key : settings.allKeys())
    values.insert(key, settings.value(key));
  settings.endGroup();
  return values;
}

bool write_mode_defaults(QSettings &settings, ProfileId profile, bool preserve_user_fields) {
  const auto defaults = read_group_values(settings, QStringLiteral("modes/__defaults"));
  if (defaults.isEmpty())
    return false;

  const QString profile_group = QStringLiteral("modes/%1").arg(profile_storage_key(profile));
  const auto    current =
      preserve_user_fields ? read_group_values(settings, profile_group) : QMap<QString, QVariant>{};
  settings.remove(profile_group);
  settings.beginGroup(profile_group);
  for (auto it = defaults.cbegin(); it != defaults.cend(); ++it)
    settings.setValue(it.key(), it.value());
  const auto preset = mode_preset(profile);
  for (auto it = preset.cbegin(); it != preset.cend(); ++it)
    settings.setValue(it.key(), it.value());

  // Source/destination paths and session identity belong to the user, not the factory preset.
  for (const QString &key :
       {QStringLiteral("import/file_path"), QStringLiteral("export/file_path"),
        QStringLiteral("session/patient"), QStringLiteral("session/eye_side")}) {
    if (const auto it = current.constFind(key); it != current.cend())
      settings.setValue(key, it.value());
  }
  settings.endGroup();
  settings.sync();
  return settings.status() == QSettings::NoError;
}

} // namespace

bool initialize_mode_profile(QSettings &settings, ProfileId profile) {
  return write_mode_defaults(settings, profile, false);
}

bool reset_mode_profile(QSettings &settings, ProfileId profile) {
  if (profile != ProfileId::Doppler && profile != ProfileId::Lsci)
    return false;
  return write_mode_defaults(settings, profile, true);
}

} // namespace holovibes::ui
