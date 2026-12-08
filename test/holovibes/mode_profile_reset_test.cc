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

#include <QSettings>
#include <QTemporaryDir>
#include <gtest/gtest.h>

using holovibes::ui::initialize_mode_profile;
using holovibes::ui::ProfileId;
using holovibes::ui::reset_mode_profile;

TEST(ModeProfileReset, NewProfilesUseDistinctExplicitPresets) {
  QTemporaryDir directory;
  ASSERT_TRUE(directory.isValid());
  QSettings settings(directory.filePath(QStringLiteral("profiles.ini")), QSettings::IniFormat);
  settings.setValue(QStringLiteral("modes/__defaults/rendering/time_window"), 8);
  settings.setValue(QStringLiteral("modes/__defaults/rendering/space_transform"),
                    QStringLiteral("None"));
  settings.setValue(QStringLiteral("modes/__defaults/view/spatial_contrast_window_size"), 3);

  ASSERT_TRUE(initialize_mode_profile(settings, ProfileId::Doppler));
  EXPECT_EQ(settings.value(QStringLiteral("modes/doppler/rendering/time_window")).toInt(), 32);
  EXPECT_EQ(settings.value(QStringLiteral("modes/doppler/rendering/space_transform")).toString(),
            QStringLiteral("Fresnel Diffraction"));
  EXPECT_EQ(settings.value(QStringLiteral("modes/doppler/rendering/time_transform")).toString(),
            QStringLiteral("Global PCA"));

  ASSERT_TRUE(initialize_mode_profile(settings, ProfileId::Lsci));
  EXPECT_EQ(settings.value(QStringLiteral("modes/lsci/rendering/space_transform")).toString(),
            QStringLiteral("LSCI (2D)"));
  EXPECT_EQ(settings.value(QStringLiteral("modes/lsci/rendering/time_transform")).toString(),
            QStringLiteral("None"));
  EXPECT_EQ(settings.value(QStringLiteral("modes/lsci/view/spatial_contrast_window_size")).toInt(),
            7);

  ASSERT_TRUE(initialize_mode_profile(settings, ProfileId::General));
  EXPECT_EQ(settings.value(QStringLiteral("modes/general/rendering/time_window")).toInt(), 8);
  EXPECT_EQ(settings.value(QStringLiteral("modes/general/rendering/space_transform")).toString(),
            QStringLiteral("None"));
}

TEST(ModeProfileReset, RestoresOnlyTargetProfileAndKeepsPathsAndSession) {
  QTemporaryDir directory;
  ASSERT_TRUE(directory.isValid());
  QSettings settings(directory.filePath(QStringLiteral("profiles.ini")), QSettings::IniFormat);
  settings.setValue(QStringLiteral("modes/__defaults/rendering/time_window"), 32);
  settings.setValue(QStringLiteral("modes/__defaults/import/file_path"),
                    QStringLiteral("factory.holo"));
  settings.setValue(QStringLiteral("modes/__defaults/export/file_path"),
                    QStringLiteral("factory-output.holo"));
  settings.setValue(QStringLiteral("modes/__defaults/session/patient"), QString{});
  settings.setValue(QStringLiteral("modes/doppler/rendering/time_window"), 64);
  settings.setValue(QStringLiteral("modes/doppler/rendering/obsolete"), 1);
  settings.setValue(QStringLiteral("modes/doppler/import/file_path"), QStringLiteral("input.holo"));
  settings.setValue(QStringLiteral("modes/doppler/export/file_path"),
                    QStringLiteral("output.holo"));
  settings.setValue(QStringLiteral("modes/doppler/session/patient"), QStringLiteral("patient-a"));
  settings.setValue(QStringLiteral("modes/doppler/session/eye_side"), QStringLiteral("Right"));
  settings.setValue(QStringLiteral("modes/lsci/rendering/time_window"), 48);

  ASSERT_TRUE(reset_mode_profile(settings, ProfileId::Doppler));
  EXPECT_EQ(settings.value(QStringLiteral("modes/doppler/rendering/time_window")).toInt(), 32);
  EXPECT_FALSE(settings.contains(QStringLiteral("modes/doppler/rendering/obsolete")));
  EXPECT_EQ(settings.value(QStringLiteral("modes/doppler/import/file_path")).toString(),
            QStringLiteral("input.holo"));
  EXPECT_EQ(settings.value(QStringLiteral("modes/doppler/export/file_path")).toString(),
            QStringLiteral("output.holo"));
  EXPECT_EQ(settings.value(QStringLiteral("modes/doppler/session/patient")).toString(),
            QStringLiteral("patient-a"));
  EXPECT_EQ(settings.value(QStringLiteral("modes/doppler/session/eye_side")).toString(),
            QStringLiteral("Right"));
  EXPECT_EQ(settings.value(QStringLiteral("modes/lsci/rendering/time_window")).toInt(), 48);

  ASSERT_TRUE(reset_mode_profile(settings, ProfileId::Lsci));
  EXPECT_EQ(settings.value(QStringLiteral("modes/lsci/rendering/time_window")).toInt(), 32);
  EXPECT_EQ(settings.value(QStringLiteral("modes/doppler/import/file_path")).toString(),
            QStringLiteral("input.holo"));
}

TEST(ModeProfileReset, MissingDefaultsAndPowerUserLeaveProfilesUnchanged) {
  QTemporaryDir directory;
  ASSERT_TRUE(directory.isValid());
  QSettings settings(directory.filePath(QStringLiteral("profiles.ini")), QSettings::IniFormat);
  settings.setValue(QStringLiteral("modes/doppler/rendering/time_window"), 64);
  settings.setValue(QStringLiteral("modes/general/rendering/time_window"), 48);

  EXPECT_FALSE(reset_mode_profile(settings, ProfileId::Doppler));
  EXPECT_FALSE(reset_mode_profile(settings, ProfileId::General));
  EXPECT_EQ(settings.value(QStringLiteral("modes/doppler/rendering/time_window")).toInt(), 64);
  EXPECT_EQ(settings.value(QStringLiteral("modes/general/rendering/time_window")).toInt(), 48);
}
