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

#include "pipeline/validation.hh"

#include "holoflow/core/tensor.hh"
#include "holotask/sinks/ffmpeg.hh"
#include "holotask/sinks/ffmpeg_formats.hh"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <limits>
#include <optional>
#include <system_error>
#include <utility>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace holovibes::pipeline {

namespace {

void add_issue(ValidationResult &result, ValidationSeverity severity, std::string code,
               std::string message, std::vector<SettingsField> fields) {
  result.issues.push_back(ValidationIssue{
      .severity = severity,
      .code     = std::move(code),
      .message  = std::move(message),
      .fields   = std::move(fields),
  });
}

bool requires_processed_pipeline(const Settings &settings) {
  return settings.view_type != ViewType::RAW;
}

constexpr int          kMono8BitsPerPixel    = 8;
constexpr int          kMono16BitsPerPixel   = 16;
constexpr int          kLocalPcaMaxDimension = std::numeric_limits<std::uint16_t>::max();
constexpr int          kMaxMotionCompensatedSmallDimension = 11;
constexpr std::int64_t kMaxLscsiFftExtent                  = std::int64_t{1} << 30;

int recording_batch_size(const Settings &settings) {
  return settings.recording_method == RecordingMethod::RAW ? settings.load_batch : 1;
}

int max_time_z_end(const Settings &settings) {
  return time_band_end(settings.time_method, settings.time_window);
}

// Width and height of the image the 3D cuts are taken from, when the source size is known. Fresnel
// diffraction keeps the source size, like Angular Spectrum without padding.
std::optional<std::pair<int, int>> processed_image_extent(const Settings          &settings,
                                                          const ValidationContext &context) {
  if (!context.source_width || !context.source_height) {
    return std::nullopt;
  }
  if (settings.spacial_method == SpacialMethod::ANGULAR_SPECTRUM && settings.asp_padding_enabled) {
    return std::pair{settings.asp_padded_width, settings.asp_padded_height};
  }
  return std::pair{*context.source_width, *context.source_height};
}

} // namespace

bool ValidationResult::ok() const { return !has_errors(); }

bool ValidationResult::has_errors() const {
  for (const auto &issue : issues) {
    if (issue.severity == ValidationSeverity::Error) {
      return true;
    }
  }

  return false;
}

std::vector<const ValidationIssue *> ValidationResult::issues_for(SettingsField field) const {
  std::vector<const ValidationIssue *> matches;

  for (const auto &issue : issues) {
    for (const auto issue_field : issue.fields) {
      if (issue_field == field) {
        matches.push_back(&issue);
        break;
      }
    }
  }

  return matches;
}

std::optional<std::string> validate_recording_path(const std::filesystem::path &record_path) {
  if (record_path.empty()) {
    return std::string{"Recording path is empty."};
  }

  std::error_code       ec;
  std::filesystem::path directory = record_path.parent_path();
  const std::string     path_str  = record_path.string();

  if (directory.empty()) {
    directory = std::filesystem::current_path(ec);
    if (ec) {
      return std::format("Failed to resolve the current recording directory: {}.", ec.message());
    }
  }

  if (!std::filesystem::exists(directory, ec)) {
    if (ec) {
      return std::format("Failed to inspect recording directory \"{}\": {}.", directory.string(),
                         ec.message());
    }

    return std::format("Recording directory does not exist: {}.", directory.string());
  }

  if (!std::filesystem::is_directory(directory, ec)) {
    if (ec) {
      return std::format("Failed to inspect recording directory \"{}\": {}.", directory.string(),
                         ec.message());
    }

    return std::format("Recording destination is not a directory: {}.", directory.string());
  }

  if (record_path.filename().empty()) {
    return std::string{"Recording path must include a file name."};
  }

  // Probe this exact name without opening an existing capture or unlinking a replacement.
  const HANDLE probe =
      CreateFileW(record_path.c_str(), GENERIC_WRITE | DELETE, 0, nullptr, CREATE_NEW,
                  FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
  if (probe == INVALID_HANDLE_VALUE) {
    const std::error_code error(static_cast<int>(GetLastError()), std::system_category());
    return std::format("Cannot create recording file \"{}\": {}.", path_str, error.message());
  }
  CloseHandle(probe);
  return std::nullopt;
}

ValidationResult validate_settings(const Settings &settings, const ValidationContext &context) {
  ValidationResult result;

  if (settings.import_source == ImportSource::HOLOFILE) {
    if (settings.load_path.empty()) {
      add_issue(result, ValidationSeverity::Error, "load_path_empty",
                "An input holofile must be selected.", {SettingsField::LoadPath});
    } else if (!context.load_path_exists) {
      add_issue(result, ValidationSeverity::Error, "load_path_missing",
                std::format("Input holofile does not exist: {}", settings.load_path.string()),
                {SettingsField::LoadPath});
    }

    if (settings.load_end <= settings.load_begin) {
      add_issue(result, ValidationSeverity::Error, "load_range_invalid",
                "End frame must be strictly greater than start frame.",
                {SettingsField::LoadBegin, SettingsField::LoadEnd});
    } else if (settings.load_batch > settings.load_end - settings.load_begin) {
      add_issue(result, ValidationSeverity::Error, "load_batch_exceeds_range",
                "Input batch size must not exceed the selected holofile range.",
                {SettingsField::LoadBegin, SettingsField::LoadEnd, SettingsField::LoadBatch});
    }

    if (context.source_bits_per_pixel.has_value() &&
        *context.source_bits_per_pixel != kMono8BitsPerPixel &&
        *context.source_bits_per_pixel != kMono16BitsPerPixel) {
      add_issue(result, ValidationSeverity::Error, "load_bits_per_pixel_unsupported",
                "Holofile input must use 8-bit or 16-bit monochrome frames.",
                {SettingsField::LoadPath});
    }

    if (context.source_frame_count.has_value() && settings.load_end > *context.source_frame_count) {
      add_issue(result, ValidationSeverity::Error, "load_end_out_of_bounds",
                std::format("End frame ({}) exceeds the number of frames in the holofile ({}).",
                            settings.load_end, *context.source_frame_count),
                {SettingsField::LoadEnd});
    }
  } else {
    if (settings.camera_config_path.empty()) {
      add_issue(result, ValidationSeverity::Error, "camera_config_empty",
                "A camera configuration file must be selected.", {SettingsField::CameraConfigPath});
    } else if (!context.camera_config_exists) {
      add_issue(result, ValidationSeverity::Error, "camera_config_missing",
                std::format("Camera configuration file does not exist: {}",
                            settings.camera_config_path.string()),
                {SettingsField::CameraConfigPath});
    } else if (!context.camera_config_valid) {
      add_issue(result, ValidationSeverity::Error, "camera_config_invalid",
                "The selected camera configuration file is invalid or missing required fields.",
                {SettingsField::CameraConfigPath});
    }
  }

  if (settings.load_batch <= 0) {
    add_issue(result, ValidationSeverity::Error, "load_batch_non_positive",
              "Input batch size must be strictly positive.", {SettingsField::LoadBatch});
  }

  if (!std::isfinite(settings.input_sampling_frequency_hz) ||
      settings.input_sampling_frequency_hz <= 0.0) {
    add_issue(result, ValidationSeverity::Error, "input_sampling_frequency_non_positive",
              "Input sampling frequency must be strictly positive and finite.",
              {SettingsField::InputSamplingFrequency});
  }

  if (settings.time_window < 2) {
    add_issue(result, ValidationSeverity::Error, "time_window_too_small",
              "Time window must be at least 2 frames.", {SettingsField::TimeWindow});
  }

  if (settings.time_stride <= 0) {
    add_issue(result, ValidationSeverity::Error, "time_stride_non_positive",
              "Time stride must be strictly positive.", {SettingsField::TimeStride});
  }

  if (requires_processed_pipeline(settings) && !settings.pp_local_pca &&
      !settings.pp_spatial_contrast && settings.time_window >= 2 && settings.time_stride > 0 &&
      settings.time_stride % settings.time_window != 0) {
    add_issue(result, ValidationSeverity::Error, "time_stride_not_multiple",
              "Time stride must be a multiple of time window for this processing mode.",
              {SettingsField::TimeWindow, SettingsField::TimeStride});
  }

  if (!std::isfinite(settings.signal_plot_time_window_seconds) ||
      settings.signal_plot_time_window_seconds <= 0.0) {
    add_issue(result, ValidationSeverity::Error, "signal_plot_time_window_non_positive",
              "Signal plot time window must be strictly positive and finite.",
              {SettingsField::SignalPlotTimeWindow});
  }

  if (settings.filter_2d && !settings.pp_spatial_contrast) {
    if (settings.filter_r_inner < 0) {
      add_issue(result, ValidationSeverity::Error, "filter_2d_inner_negative",
                "Filter 2D inner radius must be non-negative.",
                {SettingsField::Filter2DInnerRadius});
    }

    if (settings.filter_r_outer < 0) {
      add_issue(result, ValidationSeverity::Error, "filter_2d_outer_negative",
                "Filter 2D outer radius must be non-negative.",
                {SettingsField::Filter2DOuterRadius});
    }

    if (settings.filter_r_inner >= 0 && settings.filter_r_outer >= 0 &&
        settings.filter_r_outer < settings.filter_r_inner) {
      add_issue(result, ValidationSeverity::Error, "filter_2d_radius_order",
                "Filter 2D outer radius must be greater than or equal to the inner radius.",
                {SettingsField::Filter2DInnerRadius, SettingsField::Filter2DOuterRadius});
    }
  }

  if (requires_processed_pipeline(settings)) {
    if (settings.pp_accumulation <= 0) {
      add_issue(result, ValidationSeverity::Error, "pp_accumulation_non_positive",
                "Accumulation must be strictly positive.", {SettingsField::PpAccumulation});
    }

    if (!settings.pp_spatial_contrast) {
      if (!settings.pp_local_pca && settings.time_method == TimeMethod::NONE) {
        add_issue(result, ValidationSeverity::Error, "time_method_unsupported",
                  "A time transform must be selected for processed view mode.",
                  {SettingsField::TimeMethod});
      }

      const bool supported_spacial_method =
          settings.spacial_method == SpacialMethod::FRESNEL_DIFFRACTION ||
          settings.spacial_method == SpacialMethod::ANGULAR_SPECTRUM;
      if (!supported_spacial_method && !settings.pp_local_pca) {
        add_issue(
            result, ValidationSeverity::Error, "spacial_method_unsupported",
            "Fresnel Diffraction or Angular Spectrum must be selected for processed view mode.",
            {SettingsField::SpacialMethod});
      }

      if (settings.autofocus_enabled &&
          settings.spacial_method == SpacialMethod::ANGULAR_SPECTRUM) {
        add_issue(result, ValidationSeverity::Error, "spacial_method_autofocus_unsupported",
                  "Angular Spectrum is not supported when Auto Focus is enabled.",
                  {SettingsField::SpacialMethod});
      }

      if (settings.spacial_method == SpacialMethod::ANGULAR_SPECTRUM &&
          settings.asp_padding_enabled) {
        if (settings.asp_padded_width <= 0 || settings.asp_padded_height <= 0) {
          add_issue(result, ValidationSeverity::Error, "asp_padding_non_positive",
                    "Angular Spectrum padded width and height must be strictly positive.",
                    {SettingsField::AspPadding});
        }

        if (context.source_width.has_value() && context.source_height.has_value()) {
          const int width_padding  = settings.asp_padded_width - *context.source_width;
          const int height_padding = settings.asp_padded_height - *context.source_height;
          if (width_padding < 0 || height_padding < 0) {
            add_issue(result, ValidationSeverity::Error, "asp_padding_smaller_than_source",
                      "Angular Spectrum padded resolution must be at least the source resolution.",
                      {SettingsField::AspPadding});
          } else if (width_padding % 2 != 0 || height_padding % 2 != 0) {
            add_issue(result, ValidationSeverity::Error, "asp_padding_not_even",
                      "Angular Spectrum must add an even number of pixels on each axis.",
                      {SettingsField::AspPadding});
          }
        }
      }
    }

    if (settings.pp_local_pca) {
      if (settings.time_window < 2) {
        add_issue(result, ValidationSeverity::Error, "local_pca_invalid",
                  "Local PCA needs at least two frames per window.", {SettingsField::TimeWindow});
      }
      if (settings.local_pca_width_x < 1 || settings.local_pca_width_y < 1) {
        add_issue(result, ValidationSeverity::Error, "local_pca_invalid",
                  "Local PCA kernel dimensions must be positive.",
                  {SettingsField::LocalPcaKernelWidth, SettingsField::LocalPcaKernelHeight});
      }
      if (settings.local_pca_stride_x < 1 ||
          settings.local_pca_stride_x > settings.local_pca_width_x ||
          settings.local_pca_stride_y < 1 ||
          settings.local_pca_stride_y > settings.local_pca_width_y) {
        add_issue(result, ValidationSeverity::Error, "local_pca_invalid",
                  "Local PCA steps must be positive and no larger than their kernel sides.",
                  {SettingsField::LocalPcaStepWidth, SettingsField::LocalPcaStepHeight});
      }
      if (!std::isfinite(settings.local_pca_rank_factor) || settings.local_pca_rank_factor < 0.f) {
        add_issue(result, ValidationSeverity::Error, "local_pca_invalid",
                  "Local PCA rank factor must be finite and non-negative.",
                  {SettingsField::LocalPcaRankFactor});
      }
      if (settings.time_z_begin < 0 || settings.time_z_begin >= settings.time_z_end ||
          settings.time_z_end > settings.time_window) {
        add_issue(result, ValidationSeverity::Error, "local_pca_invalid",
                  "Local PCA Z range must lie within the time window.",
                  {SettingsField::TimeZBegin, SettingsField::TimeZEnd, SettingsField::TimeWindow});
      }
      if (settings.time_window > kLocalPcaMaxDimension) {
        add_issue(
            result, ValidationSeverity::Error, "local_pca_time_window_too_large",
            std::format("Local PCA supports at most {} frames per window.", kLocalPcaMaxDimension),
            {SettingsField::TimeWindow});
      }

      const auto kernel_width  = static_cast<std::int64_t>(settings.local_pca_width_x);
      const auto kernel_height = static_cast<std::int64_t>(settings.local_pca_width_y);
      if (kernel_width > kLocalPcaMaxDimension || kernel_height > kLocalPcaMaxDimension ||
          (kernel_width > 0 && kernel_height > 0 &&
           kernel_width * kernel_height > std::numeric_limits<int>::max())) {
        add_issue(result, ValidationSeverity::Error, "local_pca_kernel_too_large",
                  "Local PCA kernel sides must be at most 65535 pixels, and their area must fit "
                  "in a signed integer.",
                  {SettingsField::LocalPcaKernelWidth, SettingsField::LocalPcaKernelHeight});
      }

      if (settings.import_source == ImportSource::HOLOFILE && settings.load_batch > 0 &&
          settings.load_end > settings.load_begin) {
        const int selected_frames = settings.load_end - settings.load_begin;
        const int cycle_frames    = selected_frames / settings.load_batch * settings.load_batch;
        if (cycle_frames > 0 && settings.time_window > cycle_frames) {
          add_issue(result, ValidationSeverity::Error, "local_pca_time_window_insufficient",
                    std::format("The selected holofile range provides {} frames per replay; "
                                "Local PCA needs at least {}.",
                                cycle_frames, settings.time_window),
                    {SettingsField::TimeWindow, SettingsField::LoadBegin, SettingsField::LoadEnd,
                     SettingsField::LoadBatch});
        }
      }

      const int pca_width =
          settings.spacial_method == SpacialMethod::ANGULAR_SPECTRUM && settings.asp_padding_enabled
              ? settings.asp_padded_width
              : context.source_width.value_or(0);
      const int pca_height =
          settings.spacial_method == SpacialMethod::ANGULAR_SPECTRUM && settings.asp_padding_enabled
              ? settings.asp_padded_height
              : context.source_height.value_or(0);
      if (pca_width > 0 && pca_height > 0 && settings.local_pca_stride_x > 0 &&
          settings.local_pca_stride_y > 0) {
        const auto tile_columns =
            (static_cast<std::int64_t>(pca_width) + settings.local_pca_stride_x - 1) /
            settings.local_pca_stride_x;
        const auto tile_rows =
            (static_cast<std::int64_t>(pca_height) + settings.local_pca_stride_y - 1) /
            settings.local_pca_stride_y;
        if (tile_columns * tile_rows > std::numeric_limits<int>::max()) {
          add_issue(result, ValidationSeverity::Error, "local_pca_tile_count_too_large",
                    "Local PCA tile count exceeds the cuBLAS batch limit.",
                    {SettingsField::LocalPcaStepWidth, SettingsField::LocalPcaStepHeight});
        }
      }
    }

    if (settings.pp_flatfield && settings.pp_flatfield_cutoff_period_m <= 0.0f) {
      add_issue(result, ValidationSeverity::Error, "pp_flatfield_cutoff_period_non_positive",
                "Flatfield cutoff period must be strictly positive.",
                {SettingsField::PpFlatfieldCutoffPeriod});
    }

    if (settings.pp_spatial_contrast && (settings.pp_spatial_contrast_window_size < 3 ||
                                         settings.pp_spatial_contrast_window_size > 255 ||
                                         settings.pp_spatial_contrast_window_size % 2 == 0)) {
      add_issue(result, ValidationSeverity::Error, "pp_spatial_contrast_window_size_invalid",
                "Spatial contrast window size must be odd and within the selected method's range.",
                {SettingsField::PpSpatialContrastWindowSize});
    }

    if (settings.pp_spatial_contrast && settings.pp_spatial_contrast_dimensions != 2 &&
        settings.pp_spatial_contrast_dimensions != 3) {
      add_issue(result, ValidationSeverity::Error, "pp_spatial_contrast_dimensions_invalid",
                "Spatial contrast dimensions must be 2D or 3D.",
                {SettingsField::PpSpatialContrastDimensions});
    }

    if (settings.pp_spatial_contrast && settings.pp_spatial_contrast_dimensions == 3 &&
        settings.time_window < 3) {
      add_issue(result, ValidationSeverity::Error, "spatial_contrast_time_window_invalid",
                "Temporal contrast needs at least 3 frames.", {SettingsField::TimeWindow});
    }

    if (settings.pp_spatial_contrast && settings.pp_spatial_contrast_dimensions == 3 &&
        context.source_frame_count.has_value() &&
        settings.import_source == ImportSource::HOLOFILE) {
      const int selected_end    = std::min(settings.load_end, *context.source_frame_count);
      const int selected_frames = std::max(selected_end - settings.load_begin, 0);
      const int cycle_frames    = settings.load_batch > 0
                                      ? selected_frames / settings.load_batch * settings.load_batch
                                      : selected_frames;
      if (cycle_frames < settings.time_window) {
        add_issue(result, ValidationSeverity::Error, "spatial_contrast_time_window_insufficient",
                  std::format("The selected holofile range provides {} frames per replay; "
                              "temporal LSCI needs at least {}.",
                              cycle_frames, settings.time_window),
                  {SettingsField::TimeWindow});
      }
    }

    if (settings.pp_spatial_contrast && settings.pp_spatial_contrast_method != 0 &&
        settings.pp_spatial_contrast_method != 1) {
      add_issue(result, ValidationSeverity::Error, "pp_spatial_contrast_method_invalid",
                "Spatial contrast method must be Kernel or FFT.",
                {SettingsField::PpSpatialContrastMethod});
    }

    if (settings.pp_spatial_contrast && settings.pp_spatial_contrast_method == 1 &&
        context.source_width.has_value() && context.source_height.has_value() &&
        *context.source_width > 0 && *context.source_height > 0 &&
        settings.pp_spatial_contrast_window_size >= 3 &&
        settings.pp_spatial_contrast_window_size <= 255) {
      const auto fft_width     = static_cast<std::int64_t>(*context.source_width) +
                                 2LL * settings.pp_spatial_contrast_window_size - 2;
      const auto fft_height    = static_cast<std::int64_t>(*context.source_height) +
                                 2LL * settings.pp_spatial_contrast_window_size - 2;
      const auto input_planes  = settings.pp_spatial_contrast_dimensions == 3
                                     ? static_cast<std::int64_t>(settings.time_window)
                                     : std::int64_t{1};
      bool       fft_too_large = fft_width > kMaxLscsiFftExtent || fft_height > kMaxLscsiFftExtent;
      if (!fft_too_large && input_planes > 0) {
        const auto plane_size = std::bit_ceil(static_cast<std::uint64_t>(fft_width)) *
                                std::bit_ceil(static_cast<std::uint64_t>(fft_height));
        fft_too_large         = plane_size > std::numeric_limits<int>::max() ||
                                input_planes > std::numeric_limits<int>::max() / 2 ||
                                static_cast<std::uint64_t>(input_planes) >
                                    std::numeric_limits<std::uint64_t>::max() / 2 / plane_size;
      }
      if (fft_too_large) {
        add_issue(result, ValidationSeverity::Error, "spatial_contrast_fft_too_large",
                  "The source dimensions, time window, and LSCI window exceed FFT limits.",
                  {SettingsField::PpSpatialContrastMethod,
                   SettingsField::PpSpatialContrastWindowSize, SettingsField::TimeWindow});
      }
    }

    if (settings.pp_convolution) {
      add_issue(result, ValidationSeverity::Error, "pp_convolution_unsupported",
                "Convolution is not currently supported by the pipeline.",
                {SettingsField::PpConvolution});
    }
  }

  if (requires_processed_pipeline(settings) && !settings.pp_spatial_contrast &&
      settings.time_method != TimeMethod::NONE) {
    if (settings.time_z_begin < 0) {
      add_issue(result, ValidationSeverity::Error, "time_z_range_out_of_bounds",
                "Z start must be non-negative.", {SettingsField::TimeZBegin});
    } else if (settings.time_z_end <= settings.time_z_begin) {
      add_issue(result, ValidationSeverity::Error, "time_z_range_invalid",
                "Z range width must be strictly positive.",
                {SettingsField::TimeZBegin, SettingsField::TimeZEnd});
    } else if (settings.time_z_end > max_time_z_end(settings)) {
      add_issue(result, ValidationSeverity::Error, "time_z_range_out_of_bounds",
                std::format("Z range end ({}) exceeds the maximum supported value ({}).",
                            settings.time_z_end, max_time_z_end(settings)),
                {SettingsField::TimeWindow, SettingsField::TimeZBegin, SettingsField::TimeZEnd});
    }

    const bool invalid_cut_range =
        settings.time_x_begin < 0 || settings.time_x_end <= settings.time_x_begin ||
        settings.time_y_begin < 0 || settings.time_y_end <= settings.time_y_begin;
    if (settings.view_3d_cuts && invalid_cut_range) {
      add_issue(result, ValidationSeverity::Error, "view_3d_cuts_range_invalid",
                "3D cut X and Y ranges must start at zero or above and have a strictly positive "
                "width.",
                {SettingsField::View3DCuts});
    }

    const auto extent = processed_image_extent(settings, context);
    if (settings.view_3d_cuts && !invalid_cut_range && extent &&
        (settings.time_x_end > extent->first || settings.time_y_end > extent->second)) {
      add_issue(result, ValidationSeverity::Error, "view_3d_cuts_range_out_of_bounds",
                std::format("3D cut X and Y range ends ({}, {}) must not exceed the processed "
                            "image size ({} x {}).",
                            settings.time_x_end, settings.time_y_end, extent->first,
                            extent->second),
                {SettingsField::View3DCuts});
    }
  }

  if (settings.recording_method != RecordingMethod::NONE) {
    const bool processed_recording  = settings.recording_method == RecordingMethod::PROCESSED;
    const bool recording_path_built = !processed_recording || requires_processed_pipeline(settings);
    int        recording_width      = context.source_width.value_or(0);
    int        recording_height     = context.source_height.value_or(0);
    if (processed_recording && !settings.pp_spatial_contrast &&
        settings.spacial_method == SpacialMethod::ANGULAR_SPECTRUM &&
        settings.asp_padding_enabled) {
      recording_width  = settings.asp_padded_width;
      recording_height = settings.asp_padded_height;
    }

    if (recording_path_built && settings.recording_motion_compensation &&
        (settings.recording_format == "png" || settings.recording_format == "jpg") &&
        recording_width > 0 && recording_height > 0 &&
        recording_width <= kMaxMotionCompensatedSmallDimension &&
        recording_height <= kMaxMotionCompensatedSmallDimension) {
      add_issue(result, ValidationSeverity::Error, "recording_motion_compensation_image_too_small",
                "Motion compensation needs at least one image dimension greater than 11 pixels.",
                {SettingsField::RecordingMotionCompensation});
    }

    const auto *format = holotask::sinks::ffmpeg_format(settings.recording_format);
    if (recording_path_built && format == nullptr) {
      add_issue(result, ValidationSeverity::Error, "recording_format_unsupported",
                "The selected recording format is not supported.",
                {SettingsField::RecordingFormat});
    }
    const bool video_format     = format != nullptr && !format->codecs.empty();
    const int  video_batch_size = processed_recording ? 1 : settings.load_batch;
    const int  video_bits_per_pixel =
        processed_recording ? kMono8BitsPerPixel : context.source_bits_per_pixel.value_or(0);
    if (recording_path_built && video_format && recording_width > 0 && recording_height > 0 &&
        (video_bits_per_pixel == kMono8BitsPerPixel ||
         video_bits_per_pixel == kMono16BitsPerPixel) &&
        video_batch_size > 0 && settings.recording_count > 0 &&
        settings.recording_count % video_batch_size == 0 &&
        std::isfinite(settings.input_sampling_frequency_hz) &&
        settings.input_sampling_frequency_hz > 0.0 &&
        (!processed_recording || settings.time_stride > 0)) {
      const auto dtype = video_bits_per_pixel == kMono8BitsPerPixel ? holoflow::core::DType::U8
                                                                    : holoflow::core::DType::U16;
      const holotask::sinks::FfmpegSettings video_settings{
          .path  = settings.recording_path.string(),
          .count = settings.recording_count,
          .fps   = processed_recording ? settings.input_sampling_frequency_hz / settings.time_stride
                                       : settings.input_sampling_frequency_hz,
          .format = settings.recording_format,
          .codec  = settings.recording_codec,
          .resize_to_square =
              !processed_recording || settings.spacial_method == SpacialMethod::FRESNEL_DIFFRACTION,
          .resize_algorithm = settings.recording_resize_algorithm};
      try {
        const holoflow::core::TDesc input({static_cast<size_t>(video_batch_size),
                                           static_cast<size_t>(recording_height),
                                           static_cast<size_t>(recording_width)},
                                          dtype, holoflow::core::MemLoc::Host);
        holotask::sinks::FfmpegFactory{}.infer(std::span{&input, 1},
                                               nlohmann::json(video_settings));
      } catch (const std::exception &error) {
        const std::string message = error.what();
        std::vector       fields{SettingsField::RecordingFormat, SettingsField::RecordingCodec};
        if (message.find("fps") != std::string::npos ||
            message.find("frame rate") != std::string::npos) {
          fields.push_back(SettingsField::InputSamplingFrequency);
          if (processed_recording)
            fields.push_back(SettingsField::TimeStride);
        }
        add_issue(result, ValidationSeverity::Error, "recording_video_incompatible", message,
                  std::move(fields));
      }
    }

    if (settings.recording_motion_compensation && settings.recording_format != "png" &&
        settings.recording_format != "jpg") {
      add_issue(result, ValidationSeverity::Error, "recording_motion_compensation_invalid",
                "Motion compensation is only available for PNG and JPG image exports.",
                {SettingsField::RecordingMotionCompensation});
    }
    if (settings.recording_path.empty()) {
      add_issue(result, ValidationSeverity::Error, "recording_path_empty",
                "A recording output path must be selected.", {SettingsField::RecordingPath});
    } else if (context.recording_path_error.has_value()) {
      add_issue(result, ValidationSeverity::Error, "recording_path_invalid",
                *context.recording_path_error, {SettingsField::RecordingPath});
    }

    if (settings.recording_count <= 0) {
      add_issue(result, ValidationSeverity::Error, "recording_count_non_positive",
                "Recording frame count must be strictly positive.",
                {SettingsField::RecordingCount});
    } else {
      const int batch_size = recording_batch_size(settings);
      if (settings.recording_format != "png" && settings.recording_format != "jpg" &&
          batch_size > 0 && (settings.recording_count % batch_size != 0)) {
        add_issue(
            result, ValidationSeverity::Error, "recording_count_batch_mismatch",
            std::format(
                "Recording frame count ({}) must be divisible by the pipeline batch size ({}).",
                settings.recording_count, batch_size),
            {SettingsField::RecordingCount});
      }
    }
  }

  if (settings.autofocus_enabled && !settings.pp_spatial_contrast) {
    if (settings.autofocus_nb_subaps <= 0) {
      add_issue(result, ValidationSeverity::Error, "autofocus_nb_subaps_non_positive",
                "Auto-focus sub-aperture count must be strictly positive.",
                {SettingsField::AutofocusNbSubaps});
    } else if ((settings.autofocus_nb_subaps % 2) == 0) {
      add_issue(result, ValidationSeverity::Error, "autofocus_nb_subaps_even",
                "Auto-focus sub-aperture count must be odd.", {SettingsField::AutofocusNbSubaps});
    }

    if (context.source_width.has_value() && context.source_height.has_value() &&
        (settings.autofocus_nb_subaps > *context.source_width ||
         settings.autofocus_nb_subaps > *context.source_height)) {
      add_issue(
          result, ValidationSeverity::Error, "autofocus_nb_subaps_too_large",
          std::format("Auto-focus sub-aperture count ({}) exceeds the source dimensions ({}x{}).",
                      settings.autofocus_nb_subaps, *context.source_width, *context.source_height),
          {SettingsField::AutofocusNbSubaps});
    }

    if (settings.autofocus_nb_iter <= 0) {
      add_issue(result, ValidationSeverity::Error, "autofocus_nb_iter_non_positive",
                "Auto-focus iteration count must be strictly positive.",
                {SettingsField::AutofocusNbIter});
    } else if (settings.pp_accumulation > 1 && settings.autofocus_nb_iter > 1) {
      add_issue(result, ValidationSeverity::Error, "autofocus_sliding_average_multiple_iterations",
                "Sliding Shack-Hartmann correction supports one auto-focus iteration.",
                {SettingsField::PpAccumulation, SettingsField::AutofocusNbIter});
    }
  }

  return result;
}

} // namespace holovibes::pipeline
