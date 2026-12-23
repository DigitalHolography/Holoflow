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

#include "ui/settings_constraints.hh"
#include "ui/settings_file_service.hh"

#include "settings_loader.hh"

#include <QSettings>
#include <QTemporaryDir>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

using holovibes::ui::parse_settings_file;
using holovibes::ui::serialize_settings_file;
using holovibes::ui::SettingsFileData;

TEST(SettingsFileService, FocusEditPreservesImportedArrayOptions) {
  const holovibes::pipeline::Settings defaults{};
  for (bool enabled : {false, true}) {
    SettingsFileData source{};
    source.processing.enable_f16               = !enabled;
    source.processing.algebraic_simplification = !enabled;
    source.processing.cooperative_fusion       = enabled;
    auto imported = parse_settings_file(serialize_settings_file(source), defaults);
    holovibes::ui::ArrayProcessingOptions choices(imported.processing);
    SettingsFileData edited{};
    choices.apply(edited.processing);
    edited.processing.spacial_z = 0.125f;
    auto saved = parse_settings_file(serialize_settings_file(edited), defaults);
    EXPECT_EQ(saved.processing.enable_f16, !enabled);
    EXPECT_EQ(saved.processing.algebraic_simplification, !enabled);
    EXPECT_EQ(saved.processing.cooperative_fusion, enabled);
    EXPECT_FLOAT_EQ(saved.processing.spacial_z, 0.125f);
  }
}

TEST(SettingsFileService, PendingArrayChoiceClearsOnceSubmitted) {
  using holovibes::ui::ArrayProcessingOptions;
  for (auto field : {&ArrayProcessingOptions::fusion, &ArrayProcessingOptions::algebra,
                     &ArrayProcessingOptions::f16}) {
    holovibes::pipeline::Settings submitted{};
    ArrayProcessingOptions edited(submitted);
    EXPECT_EQ(edited, ArrayProcessingOptions(submitted));
    edited.*field = !(edited.*field);
    EXPECT_NE(edited, ArrayProcessingOptions(submitted));
    edited.apply(submitted);
    EXPECT_EQ(edited, ArrayProcessingOptions(submitted));
  }
}

TEST(SettingsFileService, ArrayOptionsSurviveRestartAndPreserveUnspecifiedDefaults) {
  using holovibes::ui::ArrayProcessingOptions;
  QTemporaryDir directory;
  ASSERT_TRUE(directory.isValid());
  const auto file = directory.filePath("options.ini");
  holovibes::pipeline::Settings defaults{};
  defaults.algebraic_simplification = false;
  defaults.cooperative_fusion       = true;
  {
    QSettings settings(file, QSettings::IniFormat);
    settings.beginGroup("preferences");
    ArrayProcessingOptions options(defaults);
    options.restore(settings);
    EXPECT_TRUE(options.f16);
    EXPECT_FALSE(options.algebra);
    EXPECT_TRUE(options.fusion);
    options.f16     = false;
    options.algebra = true;
    options.fusion  = false;
    options.save(settings);
    settings.sync();
    ASSERT_EQ(settings.status(), QSettings::NoError);
  }
  QSettings settings(file, QSettings::IniFormat);
  settings.beginGroup("preferences");
  ArrayProcessingOptions loaded(defaults);
  loaded.restore(settings);
  loaded.apply(defaults);
  EXPECT_FALSE(defaults.enable_f16);
  EXPECT_TRUE(defaults.algebraic_simplification);
  EXPECT_FALSE(defaults.cooperative_fusion);
}

TEST(SettingsFileService, RestoresUiValuesWithoutMode) {
  SettingsFileData source;
  source.image_mode = QStringLiteral("Complex");
  source.ui_settings.emplace();
  source.ui_settings->insert(QStringLiteral("pipeline_queues/automatic"), false);
  source.ui_settings->insert(QStringLiteral("import/camera_mode"), true);
  source.ui_settings->insert(QStringLiteral("import/camera_config"),
                             QStringLiteral("ametek_s710_euresys_coaxlink_octo"));

  const auto restored = parse_settings_file(serialize_settings_file(source), source.processing);
  EXPECT_EQ(restored.image_mode, source.image_mode);
  ASSERT_TRUE(restored.ui_settings);
  EXPECT_FALSE(restored.ui_settings->value(QStringLiteral("pipeline_queues/automatic")).toBool());
  EXPECT_TRUE(restored.ui_settings->value(QStringLiteral("import/camera_mode")).toBool());
  EXPECT_EQ(restored.ui_settings->value(QStringLiteral("import/camera_config")).toString(),
            QStringLiteral("ametek_s710_euresys_coaxlink_octo"));
}

TEST(SettingsFileService, DoesNotSaveOrRestoreImportIndices) {
  SettingsFileData source;
  source.ui_settings.emplace();
  source.ui_settings->insert(QStringLiteral("import/start_index"), 4);
  source.ui_settings->insert(QStringLiteral("import/end_index"), 40);
  source.ui_settings->insert(QStringLiteral("import/fps_limit"), 30);

  const auto  saved       = nlohmann::json::parse(serialize_settings_file(source).toStdString());
  const auto &ui_settings = saved.at("holoflow_settings_file").at("ui_settings");
  EXPECT_FALSE(ui_settings.contains("import/start_index"));
  EXPECT_FALSE(ui_settings.contains("import/end_index"));
  EXPECT_EQ(ui_settings.at("import/fps_limit"), 30);

  auto legacy                                                           = saved;
  legacy["holoflow_settings_file"]["ui_settings"]["import/start_index"] = 4;
  legacy["holoflow_settings_file"]["ui_settings"]["import/end_index"]   = 40;
  const auto restored =
      parse_settings_file(QByteArray::fromStdString(legacy.dump()), source.processing);
  ASSERT_TRUE(restored.ui_settings);
  EXPECT_FALSE(restored.ui_settings->contains(QStringLiteral("import/start_index")));
  EXPECT_FALSE(restored.ui_settings->contains(QStringLiteral("import/end_index")));
  EXPECT_EQ(restored.ui_settings->value(QStringLiteral("import/fps_limit")).toInt(), 30);
}

TEST(SettingsFileService, LoadsUnmarkedLegacyFile) {
  const holovibes::pipeline::Settings defaults{};
  const auto                          json = holovibes::pipeline::settings_to_old_json(defaults);
  const auto restored = parse_settings_file(QByteArray::fromStdString(json.dump()), defaults);
  EXPECT_TRUE(restored.image_mode.isEmpty());
}

TEST(SettingsFileService, RejectsModeMarkedFile) {
  const holovibes::pipeline::Settings defaults{};
  auto                                json = holovibes::pipeline::settings_to_old_json(defaults);
  json["holoflow_settings_file"]           = {{"version", 1}, {"mode", "general"}};
  EXPECT_THROW(parse_settings_file(QByteArray::fromStdString(json.dump()), defaults),
               std::runtime_error);
}

TEST(SettingsFileService, RejectsInvalidUiValueBeforeApplication) {
  const holovibes::pipeline::Settings defaults{};
  auto                                json = holovibes::pipeline::settings_to_old_json(defaults);
  json["holoflow_settings_file"]           = {
      {"version", 1}, {"ui_settings", {{"pipeline_queues/manual_depths", {"invalid"}}}}};
  EXPECT_THROW(parse_settings_file(QByteArray::fromStdString(json.dump()), defaults),
               std::runtime_error);
}

TEST(SettingsFileService, RejectsOutOfRangeIntegerBeforeApplication) {
  const holovibes::pipeline::Settings defaults{};
  auto                                json = holovibes::pipeline::settings_to_old_json(defaults);
  json["holoflow_settings_file"] = {{"version", 1},
                                    {"ui_settings", {{"rendering/batch_size", 5000000000LL}}}};
  EXPECT_THROW(parse_settings_file(QByteArray::fromStdString(json.dump()), defaults),
               std::runtime_error);
}

TEST(SettingsFileService, RejectsTypeMismatchAgainstKnownSettings) {
  holovibes::ui::SettingsFileUiState known;
  known.insert(QStringLiteral("rendering/batch_size"), 32);
  holovibes::ui::SettingsFileUiState candidate;
  candidate.insert(QStringLiteral("rendering/batch_size"), QStringLiteral("invalid"));

  EXPECT_THROW(holovibes::ui::validate_settings_file_ui_state(candidate, known),
               std::runtime_error);
}

TEST(SettingsFileService, LoadingKeepsCurrentSourceAndDestination) {
  SettingsFileData imported;
  imported.processing.load_path      = "old.holo";
  imported.processing.recording_path = "old-output.holo";
  imported.ui_settings.emplace();
  imported.ui_settings->insert(QStringLiteral("import/camera_mode"), true);
  imported.ui_settings->insert(QStringLiteral("import/camera_type"),
                               QStringLiteral("Ametek S711 Euresys Coaxlink QSFP+"));
  imported.ui_settings->insert(QStringLiteral("rendering/batch_size"), 64);

  holovibes::pipeline::Settings current;
  current.load_path      = "current.holo";
  current.recording_path = "current-output.holo";
  holovibes::ui::retain_session_paths(imported, current);

  EXPECT_EQ(imported.processing.load_path, current.load_path);
  EXPECT_EQ(imported.processing.recording_path, current.recording_path);
  ASSERT_TRUE(imported.ui_settings);
  EXPECT_TRUE(imported.ui_settings->value(QStringLiteral("import/camera_mode")).toBool());
  EXPECT_EQ(imported.ui_settings->value(QStringLiteral("import/camera_type")).toString(),
            QStringLiteral("Ametek S711 Euresys Coaxlink QSFP+"));
  EXPECT_TRUE(imported.ui_settings->contains(QStringLiteral("rendering/batch_size")));
}

TEST(SettingsFileService, RejectsManualQueueDepthsThatWouldBeClamped) {
  holovibes::ui::SettingsFileUiState known;
  QVariantList                       defaults;
  for (std::size_t index = 0; index < holovibes::pipeline::kManualQueueDepthCount; ++index)
    defaults.append(2);
  known.insert(QStringLiteral("pipeline_queues/manual_depths"), defaults);

  auto candidate = known;
  auto depths    = defaults;
  depths[0]      = holovibes::ui::kManualQueueDepthMax + 1;
  candidate.insert(QStringLiteral("pipeline_queues/manual_depths"), depths);
  EXPECT_THROW(holovibes::ui::validate_settings_file_ui_state(candidate, known),
               std::runtime_error);

  depths.removeLast();
  candidate.insert(QStringLiteral("pipeline_queues/manual_depths"), depths);
  EXPECT_THROW(holovibes::ui::validate_settings_file_ui_state(candidate, known),
               std::runtime_error);
}

TEST(SettingsFileService, IgnoresRemovedAutomaticQueueSettings) {
  const holovibes::pipeline::Settings defaults{};
  auto                                json = holovibes::pipeline::settings_to_old_json(defaults);
  json["holoflow_settings_file"]           = {{"version", 1},
                                              {"ui_settings",
                                               {{"pipeline_queues/automatic", true},
                                                {"pipeline_queues/max_vram_percent", 90},
                                                {"rendering/batch_size", 32}}}};
  const auto restored = parse_settings_file(QByteArray::fromStdString(json.dump()), defaults);
  ASSERT_TRUE(restored.ui_settings);
  EXPECT_FALSE(restored.ui_settings->contains(QStringLiteral("pipeline_queues/automatic")));
  EXPECT_FALSE(restored.ui_settings->contains(QStringLiteral("pipeline_queues/max_vram_percent")));
  EXPECT_EQ(restored.ui_settings->value(QStringLiteral("rendering/batch_size")).toInt(), 32);
}

TEST(SettingsFileService, ManualDepthsSurviveQSettingsAndJsonRoundTrip) {
  QTemporaryDir directory;
  ASSERT_TRUE(directory.isValid());
  const QString path = directory.filePath(QStringLiteral("profile.ini"));
  QVariantList  depths;
  for (std::size_t index = 0; index < holovibes::pipeline::kManualQueueDepthCount; ++index)
    depths.append(static_cast<int>(index + 1));
  {
    QSettings settings(path, QSettings::IniFormat);
    settings.setValue(QStringLiteral("pipeline_queues/manual_depths"), depths);
    settings.sync();
    ASSERT_EQ(settings.status(), QSettings::NoError);
  }

  QSettings                          settings(path, QSettings::IniFormat);
  holovibes::ui::SettingsFileUiState known;
  known.insert(QStringLiteral("pipeline_queues/manual_depths"),
               settings.value(QStringLiteral("pipeline_queues/manual_depths")));
  const auto json      = holovibes::ui::serialize_settings_file_ui_state(known);
  const auto candidate = holovibes::ui::parse_settings_file_ui_state(json);
  EXPECT_NO_THROW(holovibes::ui::validate_settings_file_ui_state(candidate, known));
}

TEST(SettingsFileService, ManualDepthsAcceptQtStringListStorage) {
  QStringList stored;
  for (std::size_t index = 0; index < holovibes::pipeline::kManualQueueDepthCount; ++index) {
    stored.append(QString::number(index + 1));
  }
  holovibes::ui::SettingsFileUiState known;
  known.insert(QStringLiteral("pipeline_queues/manual_depths"), stored);
  const auto json = holovibes::ui::serialize_settings_file_ui_state(known);
  EXPECT_TRUE(json.at("pipeline_queues/manual_depths").is_array());
  EXPECT_EQ(json.at("pipeline_queues/manual_depths").size(),
            holovibes::pipeline::kManualQueueDepthCount);
  EXPECT_EQ(json.at("pipeline_queues/manual_depths").at(0), 1);

  const auto candidate = holovibes::ui::parse_settings_file_ui_state(json);
  EXPECT_NO_THROW(holovibes::ui::validate_settings_file_ui_state(candidate, known));
}

TEST(SettingsFileService, SkipsLegacyStringifiedManualDepths) {
  const nlohmann::json json   = {{"pipeline_queues/manual_depths", "Qt list representation"},
                                 {"rendering/batch_size", 32}};
  const auto           parsed = holovibes::ui::parse_settings_file_ui_state(json);
  EXPECT_FALSE(parsed.contains(QStringLiteral("pipeline_queues/manual_depths")));
  EXPECT_EQ(parsed.value(QStringLiteral("rendering/batch_size")).toInt(), 32);
}
