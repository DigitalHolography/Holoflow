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

#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <string_view>

#include "pipeline/validation.hh"
#include "settings_loader.hh"

namespace holovibes::pipeline {

namespace {

bool has_issue(const ValidationResult &result, std::string_view code) {
  return std::any_of(result.issues.begin(), result.issues.end(),
                     [code](const ValidationIssue &issue) { return issue.code == code; });
}

} // namespace

TEST(SignalPlotSettingsTest, DefaultsArePositive) {
  const Settings settings{};
  EXPECT_DOUBLE_EQ(settings.signal_plot_time_window_seconds, 8.0);
  EXPECT_DOUBLE_EQ(settings.input_sampling_frequency_hz, 1.0e6 / 27.0);
  EXPECT_TRUE(settings.autofocus_skip_subapertures_outside_pupil);
  EXPECT_FALSE(settings.autofocus_use_graph_laplacian);
}

TEST(SignalPlotSettingsTest, LegacyJsonRoundTripPreservesValues) {
  Settings settings{};
  settings.signal_plot_time_window_seconds           = 12.5;
  settings.input_sampling_frequency_hz               = 25'000.0;
  settings.autofocus_skip_subapertures_outside_pupil = false;
  settings.autofocus_use_graph_laplacian             = true;

  const auto json     = settings_to_old_json(settings);
  const auto restored = old_json_to_settings(json, Settings{});

  EXPECT_EQ(json.at("compute_settings").at("image_rendering").at("autofocus").at("slope_mode"),
            "full_pairwise");
  EXPECT_DOUBLE_EQ(restored.signal_plot_time_window_seconds, 12.5);
  EXPECT_DOUBLE_EQ(restored.input_sampling_frequency_hz, 25'000.0);
  EXPECT_FALSE(restored.autofocus_skip_subapertures_outside_pupil);
  EXPECT_TRUE(restored.autofocus_use_graph_laplacian);
}

TEST(AngularSpectrumPaddingSettingsTest, LegacyJsonRoundTripPreservesValues) {
  Settings settings{};
  settings.asp_padding_enabled = true;
  settings.asp_padded_width    = 1280;
  settings.asp_padded_height   = 1024;

  const auto json     = settings_to_old_json(settings);
  const auto restored = old_json_to_settings(json, Settings{});

  const auto &padding =
      json.at("compute_settings").at("image_rendering").at("angular_spectrum").at("padding");
  EXPECT_TRUE(padding.at("enabled").get<bool>());
  EXPECT_EQ(padding.at("width"), 1280);
  EXPECT_EQ(padding.at("height"), 1024);
  EXPECT_TRUE(restored.asp_padding_enabled);
  EXPECT_EQ(restored.asp_padded_width, 1280);
  EXPECT_EQ(restored.asp_padded_height, 1024);
}

TEST(AngularSpectrumPaddingSettingsTest, MissingLegacyFieldsKeepDefaults) {
  Settings defaults{};
  defaults.asp_padding_enabled = true;
  defaults.asp_padded_width    = 2048;
  defaults.asp_padded_height   = 1536;

  const auto restored = old_json_to_settings(nlohmann::json::object(), defaults);

  EXPECT_TRUE(restored.asp_padding_enabled);
  EXPECT_EQ(restored.asp_padded_width, 2048);
  EXPECT_EQ(restored.asp_padded_height, 1536);
}

TEST(FresnelImplementationSettingsTest, LegacyJsonRoundTripPreservesImplementationChoice) {
  Settings settings{};
  settings.fresnel_use_numpy = true;

  const auto json     = settings_to_old_json(settings);
  const auto restored = old_json_to_settings(json, Settings{});

  EXPECT_TRUE(json.at("compute_settings").at("image_rendering").at("fresnel_use_numpy"));
  EXPECT_TRUE(restored.fresnel_use_numpy);
}

TEST(AngularSpectrumPaddingSettingsTest, ValidationRejectsInvalidResolution) {
  Settings settings{};
  settings.view_type           = ViewType::PROCESSED;
  settings.spacial_method      = SpacialMethod::ANGULAR_SPECTRUM;
  settings.asp_padding_enabled = true;
  ValidationContext context{
      .source_width  = 640,
      .source_height = 480,
  };

  settings.asp_padded_width  = 638;
  settings.asp_padded_height = 480;
  EXPECT_TRUE(has_issue(validate_settings(settings, context), "asp_padding_smaller_than_source"));

  settings.asp_padded_width  = 641;
  settings.asp_padded_height = 480;
  EXPECT_TRUE(has_issue(validate_settings(settings, context), "asp_padding_not_even"));

  settings.asp_padded_width  = 1024;
  settings.asp_padded_height = 1024;
  const auto valid_padding   = validate_settings(settings, context);
  EXPECT_FALSE(has_issue(valid_padding, "asp_padding_smaller_than_source"));
  EXPECT_FALSE(has_issue(valid_padding, "asp_padding_not_even"));
}

TEST(View3DCutsSettingsTest, ValidationRejectsRangesOutsideTheProcessedImage) {
  Settings settings{};
  settings.view_type    = ViewType::PROCESSED;
  settings.view_3d_cuts = true;
  settings.time_method  = TimeMethod::FFT;
  settings.time_window  = 8;
  settings.time_z_end   = 1;
  settings.time_x_begin = 500;
  settings.time_x_end   = 600;
  settings.time_y_begin = 0;
  settings.time_y_end   = 512;
  ValidationContext context{.source_width = 512, .source_height = 512};

  EXPECT_TRUE(has_issue(validate_settings(settings, context), "view_3d_cuts_range_out_of_bounds"));

  // Angular Spectrum padding enlarges the processed image the cuts are taken from.
  settings.spacial_method      = SpacialMethod::ANGULAR_SPECTRUM;
  settings.asp_padding_enabled = true;
  settings.asp_padded_width    = 1024;
  settings.asp_padded_height   = 1024;
  EXPECT_FALSE(has_issue(validate_settings(settings, context), "view_3d_cuts_range_out_of_bounds"));

  // Without a known source size the graph builder remains the only check.
  settings.asp_padding_enabled = false;
  EXPECT_FALSE(has_issue(validate_settings(settings, {}), "view_3d_cuts_range_out_of_bounds"));
}

TEST(SignalPlotSettingsTest, DerivesSampleTimeFromFrequencyStride) {
  Settings settings{};
  settings.input_sampling_frequency_hz = 40'000.0;
  settings.time_stride                 = 32;
  settings.pp_accumulation             = 8;

  EXPECT_DOUBLE_EQ(settings.signal_plot_sample_time_seconds(), 32.0 / 40'000.0);

  settings.time_stride     = 64;
  settings.pp_accumulation = 4;
  EXPECT_DOUBLE_EQ(settings.signal_plot_sample_time_seconds(), 64.0 / 40'000.0);
}

TEST(LocalPcaSettingsTest, AllowsOverlappingTimeWindows) {
  Settings settings{};
  settings.view_type    = ViewType::PROCESSED;
  settings.pp_local_pca = true;
  settings.time_window  = 32;
  settings.time_stride  = 8;
  settings.time_z_begin = 0;
  settings.time_z_end   = 32;

  EXPECT_FALSE(has_issue(validate_settings(settings, {}), "time_stride_not_multiple"));

  settings.time_window = 1;
  settings.time_z_end  = 1;
  EXPECT_TRUE(has_issue(validate_settings(settings, {}), "local_pca_invalid"));
  settings.time_window = 32;
  settings.time_z_end  = 32;
}

TEST(RecordingSettingsTest, ProcessedCountDoesNotNeedToMatchQueueCapacity) {
  Settings settings{};
  settings.recording_method = RecordingMethod::PROCESSED;
  settings.recording_path   = "recording.holo";
  settings.recording_count  = 7;
  settings.manual_queue_depths[static_cast<std::size_t>(ManualQueueIndex::ProcessedRecording)] = 32;

  EXPECT_FALSE(has_issue(validate_settings(settings, {}), "recording_count_batch_mismatch"));

  settings.recording_method = RecordingMethod::RAW;
  settings.load_batch       = 8;
  EXPECT_TRUE(has_issue(validate_settings(settings, {}), "recording_count_batch_mismatch"));
}

TEST(SlidingAverageSettingsTest, RejectsMultipleAutofocusIterationsForNonUnitWindow) {
  Settings settings{};
  settings.view_type           = ViewType::PROCESSED;
  settings.time_method         = TimeMethod::RFFT;
  settings.spacial_method      = SpacialMethod::FRESNEL_DIFFRACTION;
  settings.time_window         = 8;
  settings.time_stride         = 8;
  settings.time_z_begin        = 0;
  settings.time_z_end          = 5;
  settings.pp_accumulation     = 4;
  settings.autofocus_enabled   = true;
  settings.autofocus_nb_subaps = 3;
  settings.autofocus_nb_iter   = 2;

  EXPECT_TRUE(
      has_issue(validate_settings(settings, {}), "autofocus_sliding_average_multiple_iterations"));

  settings.pp_accumulation = 1;
  EXPECT_FALSE(
      has_issue(validate_settings(settings, {}), "autofocus_sliding_average_multiple_iterations"));
}

TEST(LocalPcaSettingsTest, ValidatesKernelAndComponentRange) {
  Settings settings{};
  settings.view_type    = ViewType::PROCESSED;
  settings.pp_local_pca = true;
  settings.time_window  = 16;
  settings.time_z_begin = 0;
  settings.time_z_end   = 15;
  EXPECT_FALSE(has_issue(validate_settings(settings, {}), "local_pca_invalid"));

  settings.time_z_end = 17;
  EXPECT_TRUE(has_issue(validate_settings(settings, {}), "local_pca_invalid"));
  settings.time_z_end         = 15;
  settings.local_pca_stride_x = settings.local_pca_width_x + 1;
  EXPECT_TRUE(has_issue(validate_settings(settings, {}), "local_pca_invalid"));
}

TEST(LocalPcaSettingsTest, JsonRoundTripPreservesComplexMode) {
  Settings settings{};
  settings.pp_local_pca          = true;
  settings.local_pca_width_x     = 24;
  settings.local_pca_rank_factor = 0.7f;
  const auto restored            = old_json_to_settings(settings_to_old_json(settings), Settings{});
  EXPECT_TRUE(restored.pp_local_pca);
  EXPECT_EQ(restored.local_pca_width_x, 24);
  EXPECT_FLOAT_EQ(restored.local_pca_rank_factor, 0.7f);
}

TEST(LocalPcaSettingsTest, LegacyJsonSelectsFormerHolovibeMode) {
  auto  json                             = settings_to_old_json(Settings{});
  auto &contrast                         = json["compute_settings"]["view"]["spatial_contrast"];
  contrast["local_pca_enabled"]          = true;
  contrast["holovibe_local_pca_enabled"] = true;
  contrast["holovibe_pca_width_x"]       = 24;
  contrast["holovibe_pca_rank_factor"]   = 0.7f;
  contrast.erase("local_pca_width_x");
  contrast.erase("local_pca_rank_factor");
  auto restored = old_json_to_settings(json, Settings{});
  EXPECT_TRUE(restored.pp_local_pca);
  EXPECT_EQ(restored.local_pca_width_x, 24);
  EXPECT_FLOAT_EQ(restored.local_pca_rank_factor, 0.7f);

  contrast["holovibe_local_pca_enabled"] = false;
  restored                               = old_json_to_settings(json, Settings{});
  EXPECT_FALSE(restored.pp_local_pca);
}

TEST(SignalPlotSettingsTest, UnknownAutofocusSlopeModeKeepsDefault) {
  Settings defaults{};
  defaults.autofocus_use_graph_laplacian = true;
  const nlohmann::json json              = {
      {"compute_settings", {{"image_rendering", {{"autofocus", {{"slope_mode", "unknown"}}}}}}},
  };

  const auto restored = old_json_to_settings(json, defaults);

  EXPECT_TRUE(restored.autofocus_use_graph_laplacian);
}

TEST(SignalPlotSettingsTest, MissingLegacyFieldsKeepDefaults) {
  Settings defaults{};
  defaults.signal_plot_time_window_seconds           = 9.0;
  defaults.input_sampling_frequency_hz               = 12'345.0;
  defaults.autofocus_skip_subapertures_outside_pupil = false;
  defaults.autofocus_use_graph_laplacian             = true;

  const auto restored = old_json_to_settings(nlohmann::json::object(), defaults);

  EXPECT_DOUBLE_EQ(restored.signal_plot_time_window_seconds, 9.0);
  EXPECT_DOUBLE_EQ(restored.input_sampling_frequency_hz, 12'345.0);
  EXPECT_FALSE(restored.autofocus_skip_subapertures_outside_pupil);
  EXPECT_TRUE(restored.autofocus_use_graph_laplacian);
}

TEST(SignalPlotSettingsTest, IgnoresLegacySampleTimeField) {
  Settings defaults{};
  defaults.input_sampling_frequency_hz = 22'000.0;
  const nlohmann::json json            = {
      {"compute_settings",
       {{"image_rendering", {{"autofocus", {{"a4_history", {{"sample_time_seconds", 123.0}}}}}}}}},
  };

  const auto restored = old_json_to_settings(json, defaults);

  EXPECT_DOUBLE_EQ(restored.input_sampling_frequency_hz, 22'000.0);
}

TEST(SignalPlotSettingsTest, ValidationRejectsInvalidValues) {
  for (const double invalid_frequency : {0.0, -1.0, std::numeric_limits<double>::infinity()}) {
    Settings settings{};
    settings.input_sampling_frequency_hz = invalid_frequency;

    const auto result = validate_settings(settings, {});

    EXPECT_TRUE(has_issue(result, "input_sampling_frequency_non_positive"));
  }
}

// ---- OCT mode -----------------------------------------------------------------------------------

namespace {

Settings oct_settings() {
  Settings settings{};
  settings.view_type     = ViewType::OCT;
  settings.import_source = ImportSource::HOLOFILE;
  settings.load_path     = "recording.holo";
  settings.load_end      = 1;
  settings.load_batch    = 1;
  settings.time_window   = 2;
  settings.time_stride   = 1;
  settings.time_z_end    = 1;
  settings.time_x_end    = 1;
  settings.time_y_end    = 1;
  return settings;
}

} // namespace

TEST(OctSettingsTest, ViewChangesDoNotRequireReconstruction) {
  const Settings before = oct_settings();

  Settings moved     = before;
  moved.time_x_begin = 3;
  moved.time_y_end   = 7;
  moved.time_z_begin = 2;
  EXPECT_FALSE(oct_reconstruction_changed(before, moved));

  Settings faster         = before;
  faster.oct.playback_fps = 5;
  faster.oct.playback     = false;
  EXPECT_FALSE(oct_reconstruction_changed(before, faster));

  Settings wider   = before;
  wider.oct.window = 256;
  EXPECT_TRUE(oct_reconstruction_changed(before, wider));

  Settings refocused             = before;
  refocused.oct.temporal_focus_m = 0.003;
  EXPECT_TRUE(oct_reconstruction_changed(before, refocused));

  Settings recoloured       = before;
  recoloured.spacial_lambda = 532e-9f;
  EXPECT_TRUE(oct_reconstruction_changed(before, recoloured));
}

TEST(OctSettingsTest, OctRequiresAHolofile) {
  Settings settings      = oct_settings();
  settings.import_source = ImportSource::AMETEK_S710_EURESYS_COAXLINK_OCTO;
  EXPECT_TRUE(has_issue(validate_settings(settings, {}), "oct_source_unsupported"));
  EXPECT_FALSE(has_issue(validate_settings(oct_settings(), {}), "oct_source_unsupported"));
}

TEST(OctSettingsTest, OctRejectsInvalidOptics) {
  EXPECT_FALSE(has_issue(validate_settings(oct_settings(), {}), "oct_settings_invalid"));

  Settings flat             = oct_settings();
  flat.oct.temporal_pitch_m = 0.0;
  EXPECT_TRUE(has_issue(validate_settings(flat, {}), "oct_settings_invalid"));

  Settings inverted   = oct_settings();
  inverted.oct.filter = OctFilter{.inner = 50, .outer = 50};
  EXPECT_TRUE(has_issue(validate_settings(inverted, {}), "oct_settings_invalid"));
}

TEST(OctSettingsTest, OctSettingsPersist) {
  Settings settings   = oct_settings();
  settings.oct        = OctSettings{.window           = 128,
                                    .temporal_focus_m = 0.004,
                                    .temporal_pitch_m = 8e-6,
                                    .filter           = std::nullopt,
                                    .playback         = false,
                                    .playback_fps     = 7};
  const auto restored = old_json_to_settings(settings_to_old_json(settings), Settings{});
  EXPECT_EQ(restored.oct, settings.oct);
}

} // namespace holovibes::pipeline
