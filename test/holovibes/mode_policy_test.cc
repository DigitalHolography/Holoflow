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
#include "ui/settings_file_service.hh"

#include <gtest/gtest.h>

using holovibes::pipeline::Settings;
using holovibes::pipeline::SpacialMethod;
using holovibes::pipeline::TimeMethod;
using holovibes::ui::ApplicationMode;
using holovibes::ui::settings_import_error;
using holovibes::ui::SettingsFileUiState;

TEST(ModePolicy, RejectsLsciProcessingOnDopplerAndClinicalPages) {
  Settings candidate{};
  candidate.pp_spatial_contrast            = true;
  candidate.pp_spatial_contrast_dimensions = 3;
  candidate.spacial_method                 = SpacialMethod::NONE;
  candidate.time_method                    = TimeMethod::NONE;

  for (const auto mode : {ApplicationMode::Doppler, ApplicationMode::DopplerClinical}) {
    const auto error = settings_import_error(mode, candidate, nullptr);
    ASSERT_TRUE(error);
    EXPECT_TRUE(error->contains(QStringLiteral("LSCI 3D")));
  }
  EXPECT_FALSE(settings_import_error(ApplicationMode::Lsci, candidate, nullptr));
  EXPECT_FALSE(settings_import_error(ApplicationMode::General, candidate, nullptr));
}

TEST(ModePolicy, AcceptsEitherLsciDimensionOnLsciPage) {
  Settings candidate{};
  candidate.pp_spatial_contrast            = true;
  candidate.spacial_method                 = SpacialMethod::NONE;
  candidate.time_method                    = TimeMethod::NONE;
  candidate.pp_spatial_contrast_dimensions = 2;
  EXPECT_FALSE(settings_import_error(ApplicationMode::Lsci, candidate, nullptr));
  candidate.pp_spatial_contrast_dimensions = 3;
  EXPECT_FALSE(settings_import_error(ApplicationMode::Lsci, candidate, nullptr));
}

TEST(ModePolicy, RejectsConflictingLsciUiTransformBeforeApplication) {
  Settings candidate{};
  candidate.pp_spatial_contrast            = true;
  candidate.pp_spatial_contrast_dimensions = 3;
  candidate.spacial_method                 = SpacialMethod::NONE;
  candidate.time_method                    = TimeMethod::NONE;
  SettingsFileUiState ui;
  ui.insert(QStringLiteral("rendering/space_transform"), QStringLiteral("LSCI (2D)"));
  ui.insert(QStringLiteral("rendering/time_transform"), QStringLiteral("None"));

  EXPECT_TRUE(settings_import_error(ApplicationMode::Lsci, candidate, &ui));
}

TEST(ModePolicy, SavedPageLabelDoesNotPreventCompatibleImport) {
  holovibes::ui::SettingsFileData file;
  file.mode                                      = ApplicationMode::General;
  file.processing.pp_spatial_contrast            = true;
  file.processing.pp_spatial_contrast_dimensions = 3;
  file.processing.spacial_method                 = SpacialMethod::NONE;
  file.processing.time_method                    = TimeMethod::NONE;
  file.ui_settings.emplace();
  file.ui_settings->insert(QStringLiteral("rendering/space_transform"), QStringLiteral("None"));
  file.ui_settings->insert(QStringLiteral("rendering/time_transform"), QStringLiteral("LSCI (3D)"));

  EXPECT_FALSE(settings_import_error(ApplicationMode::Lsci, file.processing, &*file.ui_settings));
}

TEST(ModePolicy, AcceptsCompatibleAdvancedSettingsOnDopplerPage) {
  Settings candidate{};
  candidate.spacial_method = SpacialMethod::FRESNEL_DIFFRACTION;
  candidate.time_method    = TimeMethod::PRINCIPAL_COMPONENT_ANALYSIS;
  SettingsFileUiState ui;
  ui.insert(QStringLiteral("rendering/space_transform"), QStringLiteral("Fresnel Diffraction"));
  ui.insert(QStringLiteral("rendering/time_transform"), QStringLiteral("Global PCA"));
  EXPECT_FALSE(settings_import_error(ApplicationMode::Doppler, candidate, &ui));

  ui.insert(QStringLiteral("rendering/time_transform"), QStringLiteral("LSCI (3D)"));
  EXPECT_TRUE(settings_import_error(ApplicationMode::Doppler, candidate, &ui));
}
