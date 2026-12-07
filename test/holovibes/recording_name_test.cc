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

#include "ui/recording_name.hh"

#include <gtest/gtest.h>

TEST(RecordingName, ExpandsTokensAndKeepsOnlyFileName) {
  const QString name = holovibes::ui::recording_file_name(
      QStringLiteral("../{PATIENT}_{eye}_{date}"), QStringLiteral("A B"), QStringLiteral("OD"),
      QStringLiteral("20261207"), QStringLiteral("holo"), 2);
  EXPECT_EQ(name, QStringLiteral("A_B_OD_20261207_AQ002.holo"));
}

TEST(RecordingName, ClampsAcquisitionNumberToOne) {
  EXPECT_EQ(holovibes::ui::acquisition_label(0), QStringLiteral("AQ001"));
}
