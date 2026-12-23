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

#pragma once

#include <array>
#include <filesystem>
#include <numeric>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace holovibes::pipeline {

inline constexpr int kLegacyFilterOuterRadius = 1024;

inline constexpr char kPropagationDistance[] = "propagation_distance_m";

enum class ImportSource {
  AMETEK_S710_EURESYS_COAXLINK_OCTO,
  AMETEK_S711_EURESYS_COAXLINK_QSFP,
  AMETEK_S991_EURESYS_COAXLINK_QSFP,
  HOLOFILE,
};

const char *to_string(ImportSource src);

enum class LoadMethod {
  READ_LIVE,
  LOAD_IN_CPU,
  LOAD_IN_GPU,
};

enum class SpacialMethod {
  NONE,
  FRESNEL_DIFFRACTION,
  ANGULAR_SPECTRUM,
};

enum class TimeMethod {
  NONE,
  PRINCIPAL_COMPONENT_ANALYSIS,
  RFFT,
  FFT,
};

enum class RecordingMethod {
  NONE,
  RAW,
  PROCESSED,
};

enum class ViewType {
  PROCESSED,
  RAW,
};

enum class MomentType {
  M0,
  M1,
  M2,
};

enum class ManualQueueIndex : std::size_t {
  RawDisplay,
  GpuInput,
  TimeFrequencyInput,
  TimingDualReader,
  AberrationCorrection,
  ShackHartmannDisplay,
  ShackHartmannXcorrDisplay,
  ZernikeCoefficientsDisplay,
  ZernikePhaseDisplay,
  SpatialContrastGpuInput,
  ProcessedRecording,
  ProcessedDisplay,
  SlidingAverage,
  Count,
};
inline constexpr std::size_t kManualQueueDepthCount =
    static_cast<std::size_t>(ManualQueueIndex::Count);

struct Settings {
  // Advanced
  std::array<int, kManualQueueDepthCount> manual_queue_depths{};
  int                                     time_accumulation;
  bool                                    enable_f16 = true;

  // Import
  ImportSource          import_source;
  std::filesystem::path load_path;
  LoadMethod            load_method;
  int                   load_begin;
  int                   load_end;
  int                   load_batch;
  std::optional<int>    load_fps_limit;
  double                input_sampling_frequency_hz = 1.0e6 / 27.0;
  std::filesystem::path camera_config_path;

  // Spacial Propagation
  SpacialMethod spacial_method;
  float         spacial_lambda;
  float         spacial_z;
  float         pixel_pitch_x       = 20e-6f; ///< Column spacing in metres.
  float         pixel_pitch_y       = 20e-6f; ///< Row spacing in metres.
  bool          algebraic_simplification = true;
  bool          cooperative_fusion       = true;
  bool          asp_padding_enabled = false;
  int           asp_padded_width    = 1024;
  int           asp_padded_height   = 1024;

  // Spatial Filter
  bool filter_2d;
  int  filter_r_inner;
  int  filter_r_outer;
  bool filter_outer_auto = false;
  int  filter_smooth_inner;
  int  filter_smooth_outer;

  // Temporal Filter
  TimeMethod time_method;
  int        time_window;
  int        time_stride;

  // Cuts views
  int time_x_begin;
  int time_x_end;
  int time_y_begin;
  int time_y_end;
  int time_z_begin;
  int time_z_end;

  // View
  bool       view_3d_cuts;
  bool       raw_view;
  ViewType   view_type;
  MomentType moment_type;
  bool       view_raw_spectrum;
  bool       view_processed_spectrum;
  bool       view_zernike_metrics;
  bool       view_zernike_phase;
  bool       view_shack_hartmann;
  bool       view_shack_hartmann_xcorr;

  // Post-processing
  int         pp_fps;
  bool        pp_fft_shift = false;
  bool        pp_flatfield;
  float       pp_flatfield_cutoff_period_m;
  bool        pp_spatial_contrast;
  bool        pp_local_pca          = false;
  int         local_pca_width_x     = 32;
  int         local_pca_width_y     = 32;
  int         local_pca_stride_x    = 16;
  int         local_pca_stride_y    = 16;
  float       local_pca_rank_factor = 1.f;
  int         pp_spatial_contrast_window_size;
  int         pp_spatial_contrast_dimensions     = 2;
  int         pp_spatial_contrast_method         = 0;
  float       pp_spatial_contrast_display_max    = 0.75f;
  bool        pp_spatial_contrast_invert_display = false;
  int         pp_accumulation;
  bool        pp_convolution;
  std::string pp_convolution_path;
  bool        pp_convolution_divide;
  bool        pp_pctclip;
  float       pp_pctclip_lower;
  float       pp_pctclip_upper;
  float       pp_pctclip_radius;
  bool        pp_registration;
  float       pp_registration_radius;

  // Recording
  RecordingMethod       recording_method;
  std::filesystem::path recording_path;
  int                   recording_count;
  std::string           recording_format                     = "holo";
  std::string           recording_codec                      = "mpeg4";
  bool                  recording_motion_compensation        = false;
  float                 recording_motion_compensation_radius = 0.9f;
  std::string           recording_resize_algorithm           = "CpuBilinear";
  int                   recording_queue_count                = 3;

  // Auto-focus
  bool             autofocus_enabled;
  int              autofocus_nb_subaps;
  int              autofocus_nb_iter;
  std::vector<int> autofocus_zernike_orders;
  bool             autofocus_skip_subapertures_outside_pupil = true;
  bool             autofocus_use_graph_laplacian             = false;

  // Zernike coefficient history.
  double signal_plot_time_window_seconds = 8.0;

  [[nodiscard]] double signal_plot_sample_time_seconds() const {
    return static_cast<double>(time_stride) / input_sampling_frequency_hz;
  }

  // TemporalWindow skips windows crossing a file wrap. Its reachable start offsets
  // are multiples of gcd(cycle, stride). A fixed-stride latency probe is accurate
  // only if even the last reachable offset leaves room for a complete window.
  [[nodiscard]] bool has_regular_preview_stride() const {
    if (view_type == ViewType::RAW || import_source != ImportSource::HOLOFILE ||
        !(pp_local_pca || (pp_spatial_contrast && pp_spatial_contrast_dimensions != 2)) ||
        load_batch <= 0 || load_end <= load_begin)
      return true;
    const auto cycle = (load_end - load_begin) / load_batch * load_batch;
    return !cycle || std::gcd(cycle, time_stride) >= time_window;
  }

  [[nodiscard]] bool records_fresnel_pitch() const {
    return recording_method == RecordingMethod::PROCESSED && recording_format == "holo" &&
           spacial_method == SpacialMethod::FRESNEL_DIFFRACTION &&
           (!pp_spatial_contrast || pp_local_pca);
  }

  // Writers freeze metadata at construction. Keep their existing deferred reconfiguration
  // until they can bind a separate optical snapshot for each file.
  [[nodiscard]] bool live_fresnel() const {
    return spacial_method == SpacialMethod::FRESNEL_DIFFRACTION &&
           view_type == ViewType::PROCESSED && recording_method == RecordingMethod::NONE &&
           !pp_spatial_contrast && !pp_local_pca && !view_3d_cuts;
  }

  [[nodiscard]] bool focus_requires_graph_update() const {
    if (spacial_method == SpacialMethod::FRESNEL_DIFFRACTION)
      return !live_fresnel();
    return autofocus_enabled;
  }

  [[nodiscard]] bool can_use_camera_record() const {
    return recording_format == "holo" && recording_method == RecordingMethod::RAW &&
           (import_source != ImportSource::HOLOFILE);
  }

  bool operator==(const Settings &) const = default;
};

/// True when `before` and `after` differ only in the X, Y and Z ranges of the cuts.
bool only_cut_ranges_changed(const Settings &before, const Settings &after);

/// Number of planes along the time transform output axis, which is the depth axis of the 3D cuts:
/// the frequency bins of an FFT or RFFT, or the components of a Global PCA.
int time_transform_depth(const Settings &settings);

/// Exclusive end of a user-selected band. FFT adds its mirrored interval
/// separately, while RFFT includes the last one-sided coefficient.
inline int time_band_end(TimeMethod method, int window) {
  if (method == TimeMethod::FFT)
    return window / 2;
  return method == TimeMethod::RFFT ? window / 2 + 1 : window;
}

} // namespace holovibes::pipeline
