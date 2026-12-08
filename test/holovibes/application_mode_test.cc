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

#include "ui/application_mode.hh"

#include <gtest/gtest.h>

using holovibes::ui::ApplicationMode;
using holovibes::ui::mode_file_id;
using holovibes::ui::mode_from_file_id;
using holovibes::ui::profile_id;
using holovibes::ui::profile_storage_key;
using holovibes::ui::ProfileId;

TEST(ApplicationMode, ClinicalSharesDopplerProfile) {
  EXPECT_EQ(profile_id(ApplicationMode::Doppler), ProfileId::Doppler);
  EXPECT_EQ(profile_id(ApplicationMode::DopplerClinical), ProfileId::Doppler);
  EXPECT_EQ(profile_id(ApplicationMode::Lsci), ProfileId::Lsci);
  EXPECT_EQ(profile_id(ApplicationMode::General), ProfileId::General);
}

TEST(ApplicationMode, FileIdsRoundTrip) {
  for (const auto mode : {ApplicationMode::Doppler, ApplicationMode::DopplerClinical,
                          ApplicationMode::Lsci, ApplicationMode::General}) {
    EXPECT_EQ(mode_from_file_id(mode_file_id(mode)), mode);
  }
  EXPECT_FALSE(mode_from_file_id(QStringLiteral("unknown")));
}

TEST(ApplicationMode, ProfileStorageDoesNotDependOnDisplayName) {
  EXPECT_EQ(profile_storage_key(ProfileId::Doppler), QStringLiteral("doppler"));
  EXPECT_EQ(profile_storage_key(ProfileId::Lsci), QStringLiteral("lsci"));
  EXPECT_EQ(profile_storage_key(ProfileId::General), QStringLiteral("general"));
}

TEST(ApplicationMode, GeneralModeIsDisplayedAsPowerUser) {
  EXPECT_EQ(holovibes::ui::mode_display_name(ApplicationMode::General),
            QStringLiteral("Power User"));
  EXPECT_EQ(mode_file_id(ApplicationMode::General), QStringLiteral("general"));
}
