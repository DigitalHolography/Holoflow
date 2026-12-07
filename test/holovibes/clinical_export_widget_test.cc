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

#include "ui/widgets/export_widget.hh"

#include <QApplication>
#include <QComboBox>
#include <gtest/gtest.h>

TEST(ClinicalExportWidget, PresentationPreservesDopplerValues) {
  qputenv("QT_QPA_PLATFORM", "offscreen");
  int          argc   = 1;
  char         name[] = "holovibes_test";
  char        *argv[] = {name, nullptr};
  QApplication app(argc, argv);

  holovibes::ui::ExportWidget widget;
  const int                   mp4_index = widget.format_combo()->findData(QStringLiteral("mp4"));
  ASSERT_GE(mp4_index, 0);
  widget.format_combo()->setCurrentIndex(mp4_index);
  widget.setChecked(false);

  widget.set_clinical_mode(true);
  EXPECT_FALSE(widget.isChecked());
  EXPECT_EQ(widget.get_format(), QStringLiteral("mp4"));

  widget.set_clinical_mode(false);
  EXPECT_FALSE(widget.isChecked());
  EXPECT_EQ(widget.get_format(), QStringLiteral("mp4"));
}
