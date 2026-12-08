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

#include "ui/advanced_settings_dialog.hh"

#include <QApplication>
#include <QCheckBox>
#include <QDialogButtonBox>
#include <QPushButton>
#include <QSettings>
#include <QTemporaryDir>
#include <gtest/gtest.h>

TEST(AdvancedSettingsDialog, ApplyingOneFieldDoesNotClampOtherNumbers) {
  qputenv("QT_QPA_PLATFORM", "offscreen");
  int          argc   = 1;
  char         name[] = "holovibes_test";
  char        *argv[] = {name, nullptr};
  QApplication app(argc, argv);

  QTemporaryDir directory;
  ASSERT_TRUE(directory.isValid());
  QSettings::setDefaultFormat(QSettings::IniFormat);
  QSettings::setPath(QSettings::IniFormat, QSettings::UserScope, directory.path());
  QCoreApplication::setOrganizationName(QStringLiteral("AdvancedSettingsDialogTest"));
  QCoreApplication::setApplicationName(QStringLiteral("NumericValues"));
  QSettings settings;
  for (const QString &profile : {QStringLiteral("__defaults"), QStringLiteral("general")}) {
    settings.setValue(QStringLiteral("modes/%1/import/camera_mode").arg(profile), false);
    settings.setValue(QStringLiteral("modes/%1/import/sampling_frequency_hz").arg(profile),
                      1234567890.123456);
    settings.setValue(QStringLiteral("modes/%1/rendering/batch_size").arg(profile), 1500000000);
  }
  settings.sync();

  holovibes::ui::AdvancedSettingsDialog::Values applied;
  holovibes::ui::AdvancedSettingsDialog         dialog(
      holovibes::ui::ApplicationMode::General, {},
      [&applied](const auto &values) { applied = values; });
  const auto checks = dialog.findChildren<QCheckBox *>();
  ASSERT_EQ(checks.size(), 1);
  checks.front()->setChecked(true);
  dialog.findChild<QDialogButtonBox *>()->button(QDialogButtonBox::Apply)->click();

  EXPECT_EQ(applied.size(), 1);
  EXPECT_TRUE(applied.value(QStringLiteral("import/camera_mode")).toBool());
}

TEST(AdvancedSettingsDialog, ResetActionIsAvailableOnlyForResettableModes) {
  qputenv("QT_QPA_PLATFORM", "offscreen");
  int          argc   = 1;
  char         name[] = "holovibes_test";
  char        *argv[] = {name, nullptr};
  QApplication app(argc, argv);

  QTemporaryDir directory;
  ASSERT_TRUE(directory.isValid());
  QSettings::setDefaultFormat(QSettings::IniFormat);
  QSettings::setPath(QSettings::IniFormat, QSettings::UserScope, directory.path());
  QCoreApplication::setOrganizationName(QStringLiteral("AdvancedSettingsDialogTest"));
  QCoreApplication::setApplicationName(QStringLiteral("ResetModes"));

  for (const auto mode :
       {holovibes::ui::ApplicationMode::Doppler, holovibes::ui::ApplicationMode::DopplerClinical,
        holovibes::ui::ApplicationMode::Lsci, holovibes::ui::ApplicationMode::General}) {
    holovibes::ui::AdvancedSettingsDialog dialog(mode, {}, [](const auto &) {});
    const auto *button = dialog.findChild<QPushButton *>(QStringLiteral("resetModeDefaultsButton"));
    EXPECT_EQ(button != nullptr, mode != holovibes::ui::ApplicationMode::General);
  }
}
