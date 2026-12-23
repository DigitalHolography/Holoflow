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

#include <QApplication>
#include <QFile>
#include <QTemporaryDir>

#include <algorithm>
#include <limits>
#include <string_view>

#include "pipeline/validation.hh"
#include "settings_loader.hh"
#include "ui/recording_updates.hh"
#include "ui/widgets/image_rendering_widget.hh"
#include "ui/widgets/view_widget.hh"

namespace holovibes::pipeline {

namespace {

bool has_issue(const ValidationResult &result, std::string_view code) {
  return std::any_of(result.issues.begin(), result.issues.end(),
                     [code](const ValidationIssue &issue) { return issue.code == code; });
}

} // namespace

TEST(PixelPitchSettingsTest, PreservesBothAxesAndLegacySquarePixels) {
  Settings settings{};
  settings.pixel_pitch_x = 6.75e-6f;
  settings.pixel_pitch_y = 20e-6f;
  auto json              = settings_to_old_json(settings);
  auto restored          = old_json_to_settings(json, Settings{});
  EXPECT_FLOAT_EQ(restored.pixel_pitch_x, settings.pixel_pitch_x);
  EXPECT_FLOAT_EQ(restored.pixel_pitch_y, settings.pixel_pitch_y);
  auto &pitch = json["info"]["pixel_pitch"];
  pitch.erase("y");
  restored = old_json_to_settings(json, Settings{});
  EXPECT_FLOAT_EQ(restored.pixel_pitch_y, settings.pixel_pitch_x);
  pitch    = 8e-6f;
  restored = old_json_to_settings(json, Settings{});
  EXPECT_FLOAT_EQ(restored.pixel_pitch_x, 8e-6f);
  EXPECT_FLOAT_EQ(restored.pixel_pitch_y, 8e-6f);

  // Holofile footer values are already in the units used by the import widget.
  pitch         = {{"x", 6.75f}, {"y", 20.f}};
  const auto um = read_pixel_pitch(json["info"]);
  ASSERT_TRUE(um);
  EXPECT_FLOAT_EQ(um->first, 6.75f);
  EXPECT_FLOAT_EQ(um->second, 20.f);
}

TEST(FocusSettingsTest, DefersAllEditsUntilLastCameraWriterFinishes) {
  ui::RecordingUpdates updates;
  EXPECT_FALSE(updates.defer_if_busy(false));
  EXPECT_TRUE(updates.defer_if_busy(true)); // Start request queued.
  updates.camera_started();
  EXPECT_TRUE(updates.defer_if_busy(false)); // Acquisition finished, still flushing.
  EXPECT_TRUE(updates.defer_if_busy(false)); // Reverting an edit must also avoid a restart.
  updates.camera_started();
  updates.camera_finished();
  EXPECT_TRUE(updates.defer_if_busy(false));
  updates.camera_finished();
  EXPECT_TRUE(updates.pending());
  EXPECT_FALSE(updates.defer_if_busy(false));
  EXPECT_FALSE(updates.pending());
}

TEST(FocusSettingsTest, PausedEditsWaitForRawWritersAndSurvivePauseAcknowledgement) {
  ui::RecordingUpdates updates;
  using Resume = ui::RecordingUpdates::Resume;
  EXPECT_EQ(updates.request_resume(false, false), Resume::reuse);
  updates.camera_started();
  EXPECT_TRUE(updates.defer_if_busy(false));
  updates.camera_finished(); // Before pause acknowledgement.
  EXPECT_EQ(updates.request_resume(false, false), Resume::rebuild);
  EXPECT_FALSE(updates.pending());
  updates.camera_started();
  updates.camera_started();
  EXPECT_EQ(updates.request_resume(true, false), Resume::wait);
  EXPECT_TRUE(updates.resume_pending());
  updates.camera_finished();
  EXPECT_EQ(updates.request_resume(false, false), Resume::wait);
  updates.camera_finished();
  EXPECT_EQ(updates.request_resume(false, false), Resume::rebuild);
  EXPECT_FALSE(updates.resume_pending());
  EXPECT_EQ(updates.request_resume(true, true), Resume::wait);
  updates.cancel_resume();
  EXPECT_FALSE(updates.resume_pending());
}

TEST(FocusSettingsTest, PauseKeepsTheRouterAliveThroughTheLastCameraClose) {
  ui::RecordingUpdates updates;
  EXPECT_FALSE(updates.busy(false));
  EXPECT_TRUE(updates.busy(true)); // Queued start, before the writer reports success.
  updates.camera_started();
  EXPECT_TRUE(updates.busy(false)); // Acquisition ended, writing continues.
  updates.camera_started();
  EXPECT_TRUE(updates.defer_if_busy(true));
  updates.camera_finished();
  EXPECT_TRUE(updates.busy(false));
  updates.camera_finished();
  EXPECT_FALSE(updates.busy(false));
  EXPECT_TRUE(updates.pending());
  EXPECT_EQ(updates.request_resume(false, false), ui::RecordingUpdates::Resume::rebuild);
  EXPECT_FALSE(updates.resume_pending());
}

TEST(FocusSettingsTest, UsesLiveFocusForOpticalPreviewAndRebuildsForRecording) {
  Settings settings{};
  settings.spacial_method = SpacialMethod::FRESNEL_DIFFRACTION;
  EXPECT_FALSE(settings.focus_requires_graph_update());
  settings.autofocus_enabled = true;
  settings.pp_flatfield      = true;
  EXPECT_FALSE(settings.focus_requires_graph_update());
  settings.recording_method = RecordingMethod::PROCESSED;
  EXPECT_TRUE(settings.focus_requires_graph_update());
  settings.recording_method = RecordingMethod::RAW;
  EXPECT_TRUE(settings.focus_requires_graph_update());
}

TEST(Filter2DSettingsTest, DistinguishesLegacyDefaultAndExplicitRadius) {
  Settings settings{};
  settings.filter_r_outer    = 1024;
  settings.filter_outer_auto = false;
  auto json                  = settings_to_old_json(settings);
  EXPECT_FALSE(old_json_to_settings(json, Settings{}).filter_outer_auto);
  auto &filter = json["compute_settings"]["image_rendering"]["filter2d"];
  filter.erase("outer_auto");
  EXPECT_TRUE(old_json_to_settings(json, Settings{}).filter_outer_auto);
  filter["outer_radius"] = 123;
  EXPECT_FALSE(old_json_to_settings(json, Settings{}).filter_outer_auto);
}

TEST(Filter2DSettingsTest, FollowsSourceAndPaddingUntilManuallyEdited) {
  int          argc   = 3;
  char         name[] = "holovibes_test", option[] = "-platform", platform[] = "offscreen";
  char        *argv[] = {name, option, platform, nullptr};
  QApplication application(argc, argv);
  ui::ImageRenderingWidget widget;
  widget.update_filter_outer_default({512, 320});
  EXPECT_EQ(widget.get_filter_outer(), 302);
  widget.update_filter_outer_default({800, 600});
  EXPECT_EQ(widget.get_filter_outer(), 500);
  widget.set_space_transform("Angular Spectrum");
  widget.set_asp_padding_enabled(true);
  widget.set_asp_padded_width(1600);
  widget.set_asp_padded_height(1200);
  widget.update_filter_outer_default({800, 600});
  EXPECT_EQ(widget.get_filter_outer(), 1002);
  widget.filter_2d_outer_spin()->setValue(99);
  widget.set_space_transform("Fresnel Diffraction");
  widget.update_filter_outer_default({1600, 900});
  EXPECT_EQ(widget.get_filter_outer(), 99);
}

TEST(HolofileSettingsTest, OnlyExplicitFooterLimitsOverridePlaybackRate) {
  Settings defaults{};
  defaults.load_fps_limit = 3200;
  auto footer             = settings_to_old_json(Settings{});

  EXPECT_EQ(old_json_to_settings(footer, defaults).load_fps_limit, 3200);

  auto &limit = footer["compute_settings"]["advanced"]["input_fps_limit"];
  limit       = 6400;
  EXPECT_EQ(old_json_to_settings(footer, defaults).load_fps_limit, 6400);

  limit = 0;
  EXPECT_FALSE(old_json_to_settings(footer, defaults).load_fps_limit.has_value());
}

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

TEST(ExportSettingsTest, CheckingTheRecordingPathPreservesExistingFiles) {
  QTemporaryDir directory;
  ASSERT_TRUE(directory.isValid());
  QFile file(directory.filePath("capture.png"));
  ASSERT_TRUE(file.open(QIODevice::WriteOnly));
  ASSERT_EQ(file.write("previous capture"), 16);
  file.close();

  EXPECT_TRUE(validate_recording_path(file.filesystemFileName()).has_value());
  ASSERT_TRUE(file.open(QIODevice::ReadOnly));
  EXPECT_EQ(file.readAll(), "previous capture");

  const auto unused = directory.filePath("available.png").toStdWString();
  EXPECT_FALSE(validate_recording_path(unused).has_value());
  EXPECT_FALSE(std::filesystem::exists(unused));
}

TEST(ExportSettingsTest, MotionCompensationRoundTripPreservesValue) {
  Settings settings{};
  settings.recording_motion_compensation = true;

  const auto restored = old_json_to_settings(settings_to_old_json(settings), Settings{});

  EXPECT_TRUE(restored.recording_motion_compensation);
}

TEST(ExportSettingsTest, MotionCompensationRejectsNonImageFormat) {
  Settings settings{};
  settings.recording_method              = RecordingMethod::RAW;
  settings.recording_path                = "capture.mp4";
  settings.recording_count               = 1;
  settings.recording_format              = "mp4";
  settings.recording_motion_compensation = true;

  const auto result = validate_settings(settings, {});

  EXPECT_TRUE(has_issue(result, "recording_motion_compensation_invalid"));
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

TEST(FresnelImplementationSettingsTest, CompilerPassesDefaultOnIndependentlyOfFresnel) {
  const auto defaults = old_json_to_settings(nlohmann::json::object(), Settings{});
  EXPECT_TRUE(defaults.algebraic_simplification);
  EXPECT_TRUE(defaults.cooperative_fusion);

  Settings off{};
  off.cooperative_fusion       = false;
  off.algebraic_simplification = false;
  const auto restored = old_json_to_settings(settings_to_old_json(off), Settings{});
  EXPECT_FALSE(restored.cooperative_fusion);
  EXPECT_FALSE(restored.algebraic_simplification);
}

TEST(FresnelImplementationSettingsTest, AdvancedPrecisionDefaultsOnAndRetainsUnspecifiedValue) {
  Settings defaults{};
  EXPECT_TRUE(defaults.enable_f16);
  defaults.enable_f16 = false;
  auto json = settings_to_old_json(defaults);
  EXPECT_EQ(json.at("compute_settings").at("advanced").at("enable_f16"), false);
  EXPECT_FALSE(old_json_to_settings(json, Settings{}).enable_f16);
  json["compute_settings"]["advanced"].erase("enable_f16");
  EXPECT_FALSE(old_json_to_settings(json, defaults).enable_f16);
  EXPECT_TRUE(old_json_to_settings(json, Settings{}).enable_f16);
}

TEST(FresnelImplementationSettingsTest, IgnoresLegacyFresnelOverrideAndKeepsPassesIndependent) {
  Settings settings{};
  settings.cooperative_fusion = true;
  settings.algebraic_simplification = false;

  auto json = settings_to_old_json(settings);
  auto &rendering = json.at("compute_settings").at("image_rendering");
  EXPECT_FALSE(rendering.contains("fresnel_use_numpy"));
  rendering["fresnel_use_numpy"] = false;
  const auto restored = old_json_to_settings(json, Settings{});
  EXPECT_TRUE(restored.cooperative_fusion);
  EXPECT_FALSE(restored.algebraic_simplification);
}

TEST(FresnelImplementationSettingsTest, MissingLegacyFieldKeepsDefault) {
  Settings defaults{};
  defaults.cooperative_fusion = false;
  defaults.algebraic_simplification = true;

  const auto restored = old_json_to_settings(nlohmann::json::object(), defaults);

  EXPECT_FALSE(restored.cooperative_fusion);
  EXPECT_TRUE(restored.algebraic_simplification);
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

  // Fresnel diffraction keeps the source size, so the same range is out of bounds.
  settings.spacial_method = SpacialMethod::FRESNEL_DIFFRACTION;
  EXPECT_TRUE(has_issue(validate_settings(settings, context), "view_3d_cuts_range_out_of_bounds"));
  settings.time_x_begin = 0;
  settings.time_x_end   = 512;
  EXPECT_FALSE(has_issue(validate_settings(settings, context), "view_3d_cuts_range_out_of_bounds"));
  settings.time_x_begin = 500;
  settings.time_x_end   = 600;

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

TEST(TimeStrideSettingsTest, RejectsIncompatibleProcessingWindowBeforeCompilation) {
  Settings settings{};
  settings.view_type   = ViewType::PROCESSED;
  settings.time_window = 32;
  settings.time_stride = 3;

  const auto invalid_stride = validate_settings(settings, {});
  EXPECT_TRUE(has_issue(invalid_stride, "time_stride_not_multiple"));
  EXPECT_FALSE(invalid_stride.ok());
  EXPECT_FALSE(invalid_stride.issues_for(SettingsField::TimeWindow).empty());
  EXPECT_FALSE(invalid_stride.issues_for(SettingsField::TimeStride).empty());

  settings.time_stride = 32;
  EXPECT_FALSE(has_issue(validate_settings(settings, {}), "time_stride_not_multiple"));

  settings.time_window = 12;
  EXPECT_TRUE(has_issue(validate_settings(settings, {}), "time_stride_not_multiple"));

  settings.view_type = ViewType::RAW;
  EXPECT_FALSE(has_issue(validate_settings(settings, {}), "time_stride_not_multiple"));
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

TEST(HolofileSettingsTest, RejectsBatchBeyondRangeAndUnsupportedDepth) {
  Settings settings{};
  settings.import_source = ImportSource::HOLOFILE;
  settings.load_begin    = 0;
  settings.load_end      = 16;
  settings.load_batch    = 32;
  ValidationContext context{.source_bits_per_pixel = 12};

  const auto invalid = validate_settings(settings, context);
  EXPECT_TRUE(has_issue(invalid, "load_batch_exceeds_range"));
  EXPECT_FALSE(invalid.issues_for(SettingsField::LoadBatch).empty());
  EXPECT_TRUE(has_issue(invalid, "load_bits_per_pixel_unsupported"));
  EXPECT_FALSE(invalid.issues_for(SettingsField::LoadPath).empty());

  settings.load_batch           = 16;
  context.source_bits_per_pixel = 16;
  const auto valid              = validate_settings(settings, context);
  EXPECT_FALSE(has_issue(valid, "load_batch_exceeds_range"));
  EXPECT_FALSE(has_issue(valid, "load_bits_per_pixel_unsupported"));
}

TEST(LocalPcaSettingsTest, RejectsReplayAndTaskSizeLimits) {
  Settings settings{};
  settings.import_source = ImportSource::HOLOFILE;
  settings.view_type     = ViewType::PROCESSED;
  settings.pp_local_pca  = true;
  settings.time_window   = 32;
  settings.time_z_begin  = 0;
  settings.time_z_end    = 32;
  settings.load_begin    = 0;
  settings.load_end      = 20;
  settings.load_batch    = 8;
  ValidationContext context{.source_width = 640, .source_height = 480};

  const auto short_replay = validate_settings(settings, context);
  EXPECT_TRUE(has_issue(short_replay, "local_pca_time_window_insufficient"));
  EXPECT_FALSE(short_replay.issues_for(SettingsField::TimeWindow).empty());

  settings.load_end          = 64;
  settings.local_pca_width_x = 65536;
  const auto large_kernel    = validate_settings(settings, context);
  EXPECT_TRUE(has_issue(large_kernel, "local_pca_kernel_too_large"));
  EXPECT_FALSE(large_kernel.issues_for(SettingsField::LocalPcaKernelWidth).empty());

  settings.local_pca_width_x  = 32;
  context.source_width        = 50000;
  context.source_height       = 50000;
  settings.local_pca_stride_x = 1;
  settings.local_pca_stride_y = 1;
  const auto excessive_tiles  = validate_settings(settings, context);
  EXPECT_TRUE(has_issue(excessive_tiles, "local_pca_tile_count_too_large"));
  EXPECT_FALSE(excessive_tiles.issues_for(SettingsField::LocalPcaStepWidth).empty());
}

TEST(SpatialContrastSettingsTest, RejectsOversizedFftBeforeCompilation) {
  Settings settings{};
  settings.view_type                       = ViewType::PROCESSED;
  settings.pp_spatial_contrast             = true;
  settings.pp_spatial_contrast_method      = 1;
  settings.pp_spatial_contrast_window_size = 7;
  ValidationContext context{.source_width = 50000, .source_height = 50000};

  const auto invalid = validate_settings(settings, context);
  EXPECT_TRUE(has_issue(invalid, "spatial_contrast_fft_too_large"));
  EXPECT_FALSE(invalid.issues_for(SettingsField::PpSpatialContrastMethod).empty());

  context.source_width  = 640;
  context.source_height = 480;
  EXPECT_FALSE(has_issue(validate_settings(settings, context), "spatial_contrast_fft_too_large"));
}

TEST(RecordingSettingsTest, RejectsSmallMotionCompensationAndInvalidVideoRate) {
  Settings settings{};
  settings.recording_method              = RecordingMethod::RAW;
  settings.recording_path                = "recording.png";
  settings.recording_count               = 1;
  settings.load_batch                    = 1;
  settings.recording_format              = "png";
  settings.recording_motion_compensation = true;
  ValidationContext context{.source_width = 11, .source_height = 11, .source_bits_per_pixel = 8};

  const auto small_image = validate_settings(settings, context);
  EXPECT_TRUE(has_issue(small_image, "recording_motion_compensation_image_too_small"));
  EXPECT_FALSE(small_image.issues_for(SettingsField::RecordingMotionCompensation).empty());

  context.source_width = 12;
  EXPECT_FALSE(has_issue(validate_settings(settings, context),
                         "recording_motion_compensation_image_too_small"));

  settings.recording_format              = "avi";
  settings.recording_path                = "recording.avi";
  settings.recording_motion_compensation = false;
  settings.input_sampling_frequency_hz   = 100000.0;
  const auto invalid_rate                = validate_settings(settings, context);
  EXPECT_TRUE(has_issue(invalid_rate, "recording_video_incompatible"));
  EXPECT_FALSE(invalid_rate.issues_for(SettingsField::InputSamplingFrequency).empty());

  settings.input_sampling_frequency_hz = 30.0;
  EXPECT_FALSE(has_issue(validate_settings(settings, context), "recording_video_incompatible"));
}

TEST(RecordingSettingsTest, RejectsIncompatibleProcessedVideoDimensions) {
  Settings settings{};
  settings.view_type                   = ViewType::PROCESSED;
  settings.spacial_method              = SpacialMethod::ANGULAR_SPECTRUM;
  settings.recording_method            = RecordingMethod::PROCESSED;
  settings.recording_path              = "recording.mp4";
  settings.recording_count             = 1;
  settings.recording_format            = "mp4";
  settings.recording_codec             = "mpeg4";
  settings.input_sampling_frequency_hz = 30.0;
  settings.time_stride                 = 1;
  ValidationContext context{.source_width = 641, .source_height = 480, .source_bits_per_pixel = 8};

  const auto invalid = validate_settings(settings, context);
  EXPECT_TRUE(has_issue(invalid, "recording_video_incompatible"));
  EXPECT_FALSE(invalid.issues_for(SettingsField::RecordingCodec).empty());

  context.source_width = 640;
  EXPECT_FALSE(has_issue(validate_settings(settings, context), "recording_video_incompatible"));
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

TEST(RecordingSettingsTest, SingleRawImageCanUsePartOfASourceBatch) {
  Settings settings{};
  settings.recording_method = RecordingMethod::RAW;
  settings.recording_count  = 1;
  settings.load_batch       = 32;
  for (const auto *format : {"png", "jpg"}) {
    settings.recording_format = format;
    EXPECT_FALSE(has_issue(validate_settings(settings, {}), "recording_count_batch_mismatch"));
  }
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
  EXPECT_FALSE(validate_settings(settings, {}).issues_for(SettingsField::TimeZEnd).empty());
  settings.time_z_end         = 15;
  settings.local_pca_stride_x = settings.local_pca_width_x + 1;
  EXPECT_TRUE(has_issue(validate_settings(settings, {}), "local_pca_invalid"));
  EXPECT_FALSE(
      validate_settings(settings, {}).issues_for(SettingsField::LocalPcaStepWidth).empty());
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

// ---- 3D cuts ------------------------------------------------------------------------------------

TEST(CutSettingsTest, DepthFollowsTheTimeTransformOutput) {
  Settings settings{};
  settings.time_window = 64;

  settings.time_method = TimeMethod::FFT;
  EXPECT_EQ(time_transform_depth(settings), 64);
  settings.time_method = TimeMethod::PRINCIPAL_COMPONENT_ANALYSIS;
  EXPECT_EQ(time_transform_depth(settings), 64);
  settings.time_method = TimeMethod::RFFT;
  EXPECT_EQ(time_transform_depth(settings), 33);
}

TEST(CutSettingsTest, FftUsesTheFirstHalfAndRejectsNegativeStarts) {
  Settings s{};
  s.view_type = ViewType::PROCESSED;
  for (int window : {31, 32, 64}) {
    s.time_window = window;
    for (auto method : {TimeMethod::FFT, TimeMethod::RFFT, TimeMethod::PRINCIPAL_COMPONENT_ANALYSIS}) {
      s.time_method = method;
      const auto limit = method == TimeMethod::FFT ? window / 2
                         : method == TimeMethod::RFFT ? window / 2 + 1 : window;
      s.time_z_begin = limit - 1;
      s.time_z_end = limit;
      EXPECT_FALSE(has_issue(validate_settings(s, {}), "time_z_range_out_of_bounds"));
      ++s.time_z_end;
      EXPECT_TRUE(has_issue(validate_settings(s, {}), "time_z_range_out_of_bounds"));
      s.time_z_begin = -1;
      s.time_z_end = 1;
      EXPECT_TRUE(has_issue(validate_settings(s, {}), "time_z_range_out_of_bounds"));
    }
  }
}

TEST(CutSettingsTest, InvalidFftBandFlagsBothFieldsWithoutChangingTheSelection) {
  int          argc   = 3;
  char         name[] = "holovibes_test", option[] = "-platform", platform[] = "offscreen";
  char        *argv[] = {name, option, platform, nullptr};
  QApplication application(argc, argv);
  ui::ViewWidget view;
  Settings s{};
  s.view_type   = ViewType::PROCESSED;
  s.time_method = TimeMethod::FFT;
  s.time_window = 32;
  const auto validate_band = [&] {
    s.time_z_begin = view.get_z_origin();
    s.time_z_end   = s.time_z_begin + view.get_z_width();
    return validate_settings(s, {});
  };
  int changes = 0;
  QObject::connect(&view, &ui::ViewWidget::settings_changed, [&] { ++changes; });
  view.set_z_band(0, 16);
  EXPECT_EQ(changes, 1);
  view.z_spin()->setValue(15);
  EXPECT_EQ(view.get_z_origin(), 15);
  EXPECT_EQ(view.get_z_width(), 16);
  const auto invalid = validate_band();
  EXPECT_FALSE(invalid.issues_for(SettingsField::TimeZBegin).empty());
  EXPECT_FALSE(invalid.issues_for(SettingsField::TimeZEnd).empty());
  EXPECT_EQ(changes, 2);
  view.set_z_band(2, 14);
  EXPECT_EQ(view.get_z_origin(), 2);
  EXPECT_EQ(view.get_z_width(), 14);
  EXPECT_EQ(changes, 3);
  const auto valid = validate_band();
  EXPECT_TRUE(valid.issues_for(SettingsField::TimeZBegin).empty());
  EXPECT_TRUE(valid.issues_for(SettingsField::TimeZEnd).empty());
  s.time_window = 16;
  EXPECT_TRUE(has_issue(validate_band(), "time_z_range_out_of_bounds"));
  EXPECT_EQ(view.get_z_width(), 14);
  s.time_window = 32;
  view.set_z_band(16, 1);
  EXPECT_EQ(view.get_z_origin(), 16);
  EXPECT_EQ(changes, 4);
  EXPECT_TRUE(has_issue(validate_band(), "time_z_range_out_of_bounds"));
  s.time_method = TimeMethod::RFFT;
  EXPECT_FALSE(has_issue(validate_band(), "time_z_range_out_of_bounds"));
  s.time_window = std::numeric_limits<int>::max();
  const auto last = s.time_window / 2;
  view.set_z_band(last, 1);
  EXPECT_EQ(view.get_z_origin(), last);
  view.set_z_band(0, last + 1);
  EXPECT_EQ(view.get_z_width(), last + 1);
  EXPECT_EQ(view.z_spin()->maximum() + view.z_width_spin()->maximum(), s.time_window);
}

TEST(CutSettingsTest, DetectsUpdatesThatOnlyMoveTheCuts) {
  Settings before{};
  before.time_window = 64;

  EXPECT_FALSE(only_cut_ranges_changed(before, before));

  Settings moved     = before;
  moved.time_x_begin = 3;
  moved.time_y_end   = 7;
  moved.time_z_begin = 2;
  EXPECT_TRUE(only_cut_ranges_changed(before, moved));

  Settings rewindowed    = moved;
  rewindowed.time_window = 128;
  EXPECT_FALSE(only_cut_ranges_changed(before, rewindowed));
}

TEST(CutSettingsTest, ZRangeIsBoundedByTheCutDepth) {
  Settings settings{};
  settings.view_type    = ViewType::PROCESSED;
  settings.time_method  = TimeMethod::RFFT;
  settings.time_window  = 64;
  settings.time_z_begin = 0;
  settings.time_z_end   = 33;
  EXPECT_FALSE(has_issue(validate_settings(settings, {}), "time_z_range_out_of_bounds"));

  settings.time_z_end = 34;
  EXPECT_TRUE(has_issue(validate_settings(settings, {}), "time_z_range_out_of_bounds"));
}

} // namespace holovibes::pipeline
