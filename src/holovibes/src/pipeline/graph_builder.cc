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

#include "graph_builder.hh"
#include "precision_options.hh"
#include "processing/filter2d.hh"
#include "processing/fresnel.hh"
#include "processing/moments.hh"
#include "processing/temporal.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <functional>
#include <map>
#include <memory>
#include <numbers>
#include <numeric>
#include <optional>
#include <spdlog/fmt/ranges.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <cuda_runtime.h>
#include <windows.h>

#include "bug.hh"
#include "curaii/cuda.hh"
#include "graph_builder_tasks.hh"
#include "holofile/holofile.hh"
#include "logger.hh"
#include "pipeline/settings.hh"
#include "settings_loader.hh"

namespace holovibes::pipeline {

using PhaseReference = holotask::syncs::STFDPhaseReference;

// -------------------------------------------------------------------------------------------------
// Implementation
// -------------------------------------------------------------------------------------------------

class GraphBuilder::Impl : public GraphBuilderTasks {
public:
  Impl(const Settings &settings, holoflow::core::Registry &registry, MomentsImplementation moments);

  holoflow::core::GraphSpec build();
  const auto &stage_labels() const { return stages_; }

  [[nodiscard]] std::string
  failure_graph_dot(const holoflow::core::GraphSpecDumpPreferences &prefs) const {
    return GraphBuilderTracer::failure_graph_dot(prefs);
  }
  [[nodiscard]] size_t frame_bytes() const noexcept { return frame_bytes_; }
  [[nodiscard]] size_t effective_source_batch() const noexcept { return effective_source_batch_; }

private:
  void finish_stage(std::string_view label) {
    for (size_t v = stages_.size(); v < num_vertices(g_); ++v)
      stages_.emplace(v, label);
  }
  std::map<size_t, std::string> stages_;

  struct ShackHartmannGeometry {
    size_t frame_width;
    size_t frame_height;
    size_t nb_subapertures;
    size_t subaperture_width;
    size_t subaperture_height;

    float wavelength;
    float pixel_pitch_x;
    float pixel_pitch_y;
    float propagation_distance;
    float pupil_radius_m;
  };

  struct ShackHartmannSlopeOutput {
    TDesc                slopes;
    std::optional<TDesc> xcorr;
  };

  struct AberrationCorrectionState {
    std::optional<TDesc> cumulative_coeffs_gpu;
    std::optional<TDesc> cumulative_phase_gpu;
  };

  // clang-format off
  TDesc build_acquisition();
  TDesc short_time_fresnel_diffraction(const TDesc &field, size_t win_w, size_t win_h, size_t stride_x, size_t stride_y, float lam, float dx, float dy, float z_prop, PhaseReference phase_ref, bool skip_phase_shift = true);
  void build_raw_record(const TDesc &H);
  void build_average_image_record(const TDesc &frames, tasks::sinks::AverageImageSettings settings);
  std::vector<TDesc> motion_compensated_export(const TDesc &frames);
  bool build_raw_view(const TDesc &H);
  void build_local_pca_view(const TDesc &H);
  TDesc build_preprocessing(TDesc H);
  bool fused_spatial_mean_ = false;
  std::vector<int> signed_planes_;
  TDesc build_batched_pca(TDesc H);
  TDesc build_pca_products(const TDesc &gram_frames, const TDesc &projection_frames,
                           const BatchedPcaQueues *queues);
  TDesc build_time_frequency_analysis(TDesc H);
  TDesc select_frequency_band(const TDesc &FH);
  TDesc build_aberration_correction(const TDesc &FH_current, const TDesc &FH_delayed);
  TDesc build_aberration_correction_pass(const TDesc &FH_current, const TDesc &FH_delayed, bool is_last_pass, AberrationCorrectionState &state);
  ShackHartmannGeometry shack_hartmann_geometry(const TDesc &FH) const;
  TDesc build_shack_hartmann_sensor(const TDesc &FH, const ShackHartmannGeometry &geometry);
  ShackHartmannSlopeOutput build_shack_hartmann_slopes(const TDesc &sensor_images, const ShackHartmannGeometry &geometry, bool output_xcorr);
  void build_shack_hartmann_view(const TDesc &sensor_images, const ShackHartmannGeometry &geometry);
  void build_shack_hartmann_xcorr_view(const TDesc &xcorr, const ShackHartmannGeometry &geometry);
  TDesc build_zernike_correction(const TDesc &FH, const TDesc &slopes, const ShackHartmannGeometry &geometry, bool is_last_pass, AberrationCorrectionState &state);
  void build_zernike_outputs(const AberrationCorrectionState &state, const ShackHartmannGeometry &geometry);
  TDesc build_spatial_propagation(const TDesc &FH);
  auto arrays(std::string_view prefix);
  TDesc fresnel_diffraction_numpy(const TDesc &FH);
  TDesc build_spatial_filter(const TDesc &FH_z);
  TDesc build_spatial_contrast_input(TDesc H);
  void build_spatial_contrast_view(const TDesc &frames);
  void build_xy_view(const TDesc &FH_z);
  void build_xy_post_processing(TDesc moment, const TDesc &FH_z);
  void build_xy_output(TDesc result, size_t discard_first, bool fixed_contrast_range = false, const TDesc *unregistered = nullptr);
  void build_3d_cuts(const TDesc &FH_z);
  TDesc build_freq_weights();
  // clang-format on

  TDesc manual_batch_queue(const char *name, const TDesc &desc, size_t requested_depth,
                           int output_size, int output_stride);
  TDesc correction_queue(const char *name, const TDesc &input, int depth);
  TDesc processed_display_queue(const TDesc &frame);

  // The compiler localizes shared parameter expressions on either side of queues.
  TDesc              focus_tensor(holoflow::core::MemLoc location = holoflow::core::MemLoc::Host);
  std::vector<TDesc> optical_node(std::string_view name, std::string_view kind, const TDesc &input,
                                  const nlohmann::json &settings);
  TDesc              optical_flatfield(const TDesc &image, size_t height, size_t width,
                                       holotask::syncs::FlatfieldSettings settings);
  TDesc propagate(const TDesc &field, holotask::syncs::FresnelDiffractionSettings settings);
  std::optional<TDesc> host_focus_;

  Settings s_;
  MomentsImplementation moments_;
  size_t   frame_bytes_            = 0;
  size_t   effective_source_batch_ = 0;

  std::map<LoadMethod, holotask::sources::HolofileSettings::LoadKind> load_method_map_{
      {LoadMethod::READ_LIVE, holotask::sources::HolofileSettings::LoadKind::Live},
      {LoadMethod::LOAD_IN_CPU, holotask::sources::HolofileSettings::LoadKind::CPUCached},
      {LoadMethod::LOAD_IN_GPU, holotask::sources::HolofileSettings::LoadKind::GPUCached},
  };
};

// -----------------------------------------------------------------------------
// Helpers declarations
// -----------------------------------------------------------------------------

namespace {

constexpr float kFlatfieldCutoffConstant = 0.187f;

// Axes of the [N, Nz, Hy, Hx] tensors produced by the time transform.
constexpr int kBatchAxis     = 0;
constexpr int kFrequencyAxis = 1;
constexpr int kRowAxis       = 2;
constexpr int kColumnAxis    = 3;

// Normalized circle through the frame corners: percentile clipping then uses every cut pixel.
constexpr float kFrameCenter       = 0.5f;
constexpr float kFrameCircumradius = std::numbers::sqrt2_v<float> / 2.0f;
constexpr holotask::syncs::PctClipSettings::Ellipse kFullFrameRoi{.cx    = kFrameCenter,
                                                                  .cy    = kFrameCenter,
                                                                  .rx    = kFrameCircumradius,
                                                                  .ry    = kFrameCircumradius,
                                                                  .angle = 0.0f};

// 3D cut contrast when PCT is off: clips the DC rows without hiding the structure.
constexpr float kCutContrastLowerPercentile = 0.5f;
constexpr float kCutContrastUpperPercentile = 99.5f;

// Display queues hand over one frame per read and keep a single spare frame.
constexpr size_t kProcessedDisplayQueueDepth = 2;
constexpr int    kDisplayFramesPerRead       = 1;

// Queue targets are expressed in frames; BatchQueue converts targets into allocated slots.
size_t manual_queue_depth(const Settings &settings, const std::string &name, size_t fallback) {
  static const std::array<const char *, kManualQueueDepthCount> names{
      "raw display",
      "GPU input",
      "time-frequency input",
      "timing dual-reader",
      "aberration correction",
      "Shack-Hartmann display",
      "Shack-Hartmann xcorr display",
      "Zernike coefficients display",
      "Zernike phase display",
      "spatial contrast GPU input",
      "processed recording",
      "processed display",
      "sliding average"};
  for (size_t i = 0; i < names.size(); ++i) {
    if (name == names[i] && settings.manual_queue_depths[i] > 0)
      return static_cast<size_t>(settings.manual_queue_depths[i]);
  }
  return fallback;
}

holotask::syncs::FlatfieldSettings flatfield_settings_from_cutoff_period(float cutoff_period_m,
                                                                         float dy_m, float dx_m);

std::pair<float, float> fresnel_1fft_output_pitch(float wavelength_m, float z_m, float dy_in_m,
                                                  float dx_in_m, size_t ny, size_t nx);

std::pair<float, float> post_propagation_pitch(const Settings              &settings,
                                               const holoflow::core::TDesc &desc);

} // namespace

// -------------------------------------------------------------------------------------------------
// Initialization
// -------------------------------------------------------------------------------------------------

size_t GraphBuilder::frame_bytes() const noexcept { return impl_->frame_bytes(); }

size_t GraphBuilder::effective_source_batch() const noexcept {
  return impl_->effective_source_batch();
}
GraphBuilder::GraphBuilder(const Settings &settings, holoflow::core::Registry &registry)
    : GraphBuilder(settings, registry, MomentsImplementation::automatic) {}

GraphBuilder::GraphBuilder(const Settings &settings, holoflow::core::Registry &registry,
                           MomentsImplementation moments)
    : impl_(std::make_unique<Impl>(settings, registry, moments)) {}

GraphBuilder::~GraphBuilder() = default;

GraphBuilder::GraphBuilder(GraphBuilder &&) noexcept            = default;
GraphBuilder &GraphBuilder::operator=(GraphBuilder &&) noexcept = default;

holoflow::core::GraphSpec GraphBuilder::build() { return impl_->build(); }

const std::map<size_t, std::string> &GraphBuilder::stage_labels() const {
  return impl_->stage_labels();
}

std::string
GraphBuilder::failure_graph_dot(const holoflow::core::GraphSpecDumpPreferences &prefs) const {
  return impl_->failure_graph_dot(prefs);
}

GraphBuilder::Impl::Impl(const Settings &settings, holoflow::core::Registry &registry,
                         MomentsImplementation moments)
    : GraphBuilderTasks(registry), s_(settings), moments_(moments) {}

GraphBuilder::Impl::TDesc GraphBuilder::Impl::focus_tensor(holoflow::core::MemLoc location) {
  using holoflow::core::MemLoc;
  if (location == MemLoc::Host && host_focus_)
    return *host_focus_;
  const nlohmann::json spec{
      {"key", kPropagationDistance}, {"initial", s_.spacial_z}, {"units", "m"},
      {"mem_loc", location},         {"nonzero", true},         {"positive", s_.autofocus_enabled}};
  auto z = make_source_sync_node("focus", "semi_constant", "semi_constant", spec).at(0);
  if (location == MemLoc::Host)
    host_focus_ = z;
  return z;
}

std::vector<GraphBuilder::Impl::TDesc>
GraphBuilder::Impl::optical_node(std::string_view name, std::string_view kind, const TDesc &input,
                                 const nlohmann::json &settings) {
  if (!s_.live_fresnel())
    return make_unary_sync_node(name, kind, kind, input, settings);
  const std::array inputs{input, focus_tensor()};
  return make_nary_sync_node(name, kind, kind, inputs, settings);
}

GraphBuilder::Impl::TDesc
GraphBuilder::Impl::propagate(const TDesc                                &field,
                              holotask::syncs::FresnelDiffractionSettings settings) {
  return optical_node("fresnel_diffraction", "FresnelDiffraction", field, settings).at(0);
}

GraphBuilder::Impl::TDesc
GraphBuilder::Impl::optical_flatfield(const TDesc &image, size_t height, size_t width,
                                      holotask::syncs::FlatfieldSettings settings) {
  if (!s_.live_fresnel())
    return flatfield(image, settings);
  nlohmann::json config    = settings;
  config["focus_geometry"] = {
      {"wavelength", s_.spacial_lambda},
      {"extent_y", static_cast<float>(height) * s_.pixel_pitch_y},
      {"extent_x", static_cast<float>(width) * s_.pixel_pitch_x},
      {"sigma_m", kFlatfieldCutoffConstant * s_.pp_flatfield_cutoff_period_m}};
  return optical_node("flatfield", "Flatfield", image, config).at(0);
}

GraphBuilder::Impl::TDesc
GraphBuilder::Impl::manual_batch_queue(const char *name, const TDesc &desc, size_t requested_depth,
                                       int output_size, int output_stride) {
  const size_t target_frames = manual_queue_depth(s_, name, requested_depth);
  return batched_queue(desc, {static_cast<int>(target_frames), output_size, output_stride});
}

// -------------------------------------------------------------------------------------------------
// Top-level pipeline
// -------------------------------------------------------------------------------------------------

holoflow::core::GraphSpec GraphBuilder::Impl::build() {
  if (!std::isfinite(s_.signal_plot_time_window_seconds) ||
      s_.signal_plot_time_window_seconds <= 0.0) {
    throw std::invalid_argument("signal_plot_time_window_seconds must be positive and finite");
  }
  const double signal_plot_sample_time_seconds = s_.signal_plot_sample_time_seconds();
  if (!std::isfinite(signal_plot_sample_time_seconds) || signal_plot_sample_time_seconds <= 0.0) {
    throw std::invalid_argument("derived signal plot sample time must be positive and finite");
  }

  TDesc H      = measure_input(build_acquisition());
  frame_bytes_ = H.num_bytes() / std::max<size_t>(1, H.shape.at(0));
  finish_stage("Acquisition");

  if (s_.recording_method == RecordingMethod::RAW) {
    build_raw_record(H);
    finish_stage("Raw recording");
  }

  if (s_.raw_view || s_.view_type == ViewType::RAW) {
    bool should_exit = build_raw_view(H);
    finish_stage("Raw preview");
    if (should_exit) {
      return g_;
    }
  }

  if (s_.pp_local_pca) {
    build_local_pca_view(H);
    finish_stage("Local PCA");
    return g_;
  }

  if (s_.pp_spatial_contrast) {
    auto frames = build_spatial_contrast_input(H);
    if (s_.pp_spatial_contrast_dimensions != 2) {
      size_t source_cycle_frames = 0;
      if (s_.import_source == ImportSource::HOLOFILE && s_.load_batch > 0 &&
          s_.load_end > s_.load_begin) {
        const int selected_frames = s_.load_end - s_.load_begin;
        source_cycle_frames = static_cast<size_t>(selected_frames / s_.load_batch * s_.load_batch);
      }
      frames = temporal_window(frames, {.window_size         = static_cast<size_t>(s_.time_window),
                                        .stride_size         = static_cast<size_t>(s_.time_stride),
                                        .source_cycle_frames = source_cycle_frames});
    }
    build_spatial_contrast_view(frames);
    finish_stage("Spatial contrast");
    return g_;
  }

  TDesc FH = use_batched_pca(s_) ? build_batched_pca(H)
                                 : build_time_frequency_analysis(build_preprocessing(H));
  finish_stage(s_.time_method == TimeMethod::PRINCIPAL_COMPONENT_ANALYSIS ? "PCA"
               : s_.time_method == TimeMethod::FFT ? "Temporal FFT" : "Temporal RFFT");

  bool filter_2d_standalone = s_.spacial_method != SpacialMethod::ANGULAR_SPECTRUM;
  if (s_.filter_2d && filter_2d_standalone) {
    FH = build_spatial_filter(FH);
    finish_stage("Spatial filter");
  }

  if (s_.pp_accumulation <= 0) {
    throw std::invalid_argument("pp_accumulation must be positive");
  }

  const auto target_capacity =
      manual_queue_depth(s_, "timing dual-reader", std::max<size_t>(2, 2 * FH.shape.at(0)));
  const bool fresnel = s_.spacial_method == SpacialMethod::FRESNEL_DIFFRACTION;
  const auto FH_z = [&] {
    // Independent windows can propagate before splitting the batch. Keep the
    // projection and transform together while publishing one magnitude packet at a time.
    if (propagate_before_split(s_, H.dtype == holoflow::core::DType::U8, H.shape.at(1),
                               H.shape.at(2))) {
      auto magnitudes = build_spatial_propagation(FH);
      finish_stage("Fresnel");
      auto packet = batched_queue(magnitudes, {static_cast<int>(target_capacity), 1, 1});
      finish_stage("Current packet");
      return packet;
    }
    const auto window = static_cast<size_t>(s_.pp_accumulation);
    auto packets = dual_reader_batch_queue(FH, {target_capacity, window});
    finish_stage("Current and delayed packets");
    auto current = packets.at(0);
    if (s_.autofocus_enabled) {
      current = build_aberration_correction(current, packets.at(1));
      finish_stage("Aberration correction");
    }
    auto propagated = build_spatial_propagation(current);
    finish_stage(fresnel ? "Fresnel" : "Angular spectrum");
    return propagated;
  }();

  if (s_.view_3d_cuts) {
    // The cuts node also integrates the Z band of the XY view, so every band can move live.
    build_3d_cuts(FH_z);
    finish_stage("3D cuts");
  } else {
    build_xy_view(FH_z);
    finish_stage("XY output");
  }

  return g_;
}

// -------------------------------------------------------------------------------------------------
// Pipeline stages
// -------------------------------------------------------------------------------------------------

GraphBuilder::Impl::TDesc GraphBuilder::Impl::build_acquisition() {
  auto cam_path = s_.camera_config_path.string();

  if (s_.import_source == ImportSource::HOLOFILE) {
    const int source_batch  = s_.load_batch;
    effective_source_batch_ = static_cast<size_t>(source_batch);
    return holofile_read({.path        = s_.load_path.string(),
                          .load_kind   = load_method_map_.at(s_.load_method),
                          .start_frame = s_.load_begin,
                          .end_frame   = s_.load_end,
                          .batch_size  = source_batch,
                          .max_fps     = s_.load_fps_limit,
                          .keep_cursor = false});
  }

  std::optional<holocam::RecordSettings> record_settings = std::nullopt;
  if (s_.can_use_camera_record()) {
    record_settings = holocam::RecordSettings{.file_path       = s_.recording_path.string(),
                                              .recording_count = s_.recording_count,
                                              .pipeline_config = settings_to_old_json(s_),
                                              .record_queue_count =
                                                  static_cast<size_t>(s_.recording_queue_count)};
  }

  holotask::sources::CameraSettings settings{.cfg_path        = cam_path,
                                             .name            = to_string(s_.import_source),
                                             .record_settings = record_settings};
  auto                              source = camera(settings);
  effective_source_batch_                  = source.shape.at(0);
  return source;
}

std::vector<GraphBuilder::Impl::TDesc>
GraphBuilder::Impl::motion_compensated_export(const TDesc &X) {
  const auto input_batch    = static_cast<int>(X.shape[0]);
  const auto queue_capacity = std::max(2, input_batch);
  auto       single_frames  = input_batch == 1 ? X : batched_queue(X, {queue_capacity, 1, 1});
  using Target              = holotask::syncs::ConversionSettings::Target;
  using Strategy            = holotask::syncs::ConversionSettings::Strategy;
  auto float_frames         = [&] {
    if (X.dtype == holoflow::core::DType::F32)
      return single_frames;
    if (X.dtype == holoflow::core::DType::U16) {
      auto complex_frames = convert(single_frames, {Target::CF32, Strategy::Real});
      return convert(complex_frames, {Target::F32, Strategy::Modulus});
    }
    return convert(single_frames, {Target::F32, Strategy::Real});
  }();
  constexpr float kExportMaxShiftFraction = 0.45f;
  return registration_for_export(float_frames, {.radius = s_.recording_motion_compensation_radius,
                                                .max_shift_fraction = kExportMaxShiftFraction});
}

void GraphBuilder::Impl::build_average_image_record(const TDesc                       &frames,
                                                    tasks::sinks::AverageImageSettings settings) {
  using MemLoc = holoflow::core::MemLoc;
  using Target = holotask::syncs::MemcpySettings::Target;
  if (s_.recording_motion_compensation) {
    const auto device_frames = memcpy(frames, {Target::Device});
    auto       registered    = motion_compensated_export(device_frames);
    if (s_.recording_method == RecordingMethod::PROCESSED && s_.pp_pctclip) {
      using Clip = holotask::syncs::PctClipSettings;
      registered[0] =
          pct_clip(registered[0],
                   {s_.pp_pctclip_lower, s_.pp_pctclip_upper,
                    Clip::Ellipse{0.5f, 0.5f, s_.pp_pctclip_radius, s_.pp_pctclip_radius, 0.0f}});
    }
    const std::array inputs{memcpy(registered.at(0), {Target::Host}),
                            memcpy(registered.at(1), {Target::Host})};
    average_image_write(inputs, settings);
  } else {
    const auto image = frames.mem_loc == MemLoc::Host ? frames : memcpy(frames, {Target::Host});
    average_image_write(std::span{&image, 1}, settings);
  }
}

void GraphBuilder::Impl::build_raw_record(const TDesc &H) {
  if (s_.can_use_camera_record())
    return;

  auto path  = s_.recording_path.string();
  auto count = s_.recording_count;
  if (s_.recording_format == "npy") {
    npyfile_write(H, {path, count, true});
  } else if (s_.recording_format == "holo") {
    holofile_write(H, {path, count, settings_to_old_json(s_), true});
  } else if (s_.recording_format == "png" || s_.recording_format == "jpg") {
    using ImageSettings = tasks::sinks::AverageImageSettings;
    build_average_image_record(H, {.path              = path,
                                   .count             = count,
                                   .format            = s_.recording_format,
                                   .output_16bit      = H.dtype == holoflow::core::DType::U16,
                                   .intensity_mapping = ImageSettings::IntensityMapping::Raw});
  } else {
    auto video = memcpy(H, {holotask::syncs::MemcpySettings::Target::Host});
    ffmpeg_write(video, {path, count, s_.input_sampling_frequency_hz, s_.recording_format,
                         s_.recording_codec, true, s_.recording_resize_algorithm});
  }
}

bool GraphBuilder::Impl::build_raw_view(const TDesc &H) {
  auto Host = holotask::syncs::MemcpySettings::Target::Host;

  auto H_disp = memcpy(H, {Host});
  auto H_view = manual_batch_queue("raw display", H_disp, 8, 1, 1);
  if (s_.view_type == ViewType::RAW)
    H_view = measure_preview(H_view, 1, 1, 0, false);

  if (s_.raw_view) {
    xy_raw_display(H_view, {});
  }

  if (s_.view_type == ViewType::RAW) {
    xy_processed_display(H_view, {});
    return true;
  }

  return false;
}

void GraphBuilder::Impl::build_local_pca_view(const TDesc &H) {
  using Target               = holotask::syncs::ConversionSettings::Target;
  using Strat                = holotask::syncs::ConversionSettings::Strategy;
  auto   frames              = build_spatial_contrast_input(H);
  size_t source_cycle_frames = 0;
  if (s_.import_source == ImportSource::HOLOFILE && s_.load_batch > 0 &&
      s_.load_end > s_.load_begin) {
    const int selected_frames = s_.load_end - s_.load_begin;
    source_cycle_frames = static_cast<size_t>(selected_frames / s_.load_batch * s_.load_batch);
  }
  frames = temporal_window(frames, {.window_size         = static_cast<size_t>(s_.time_window),
                                    .stride_size         = static_cast<size_t>(s_.time_stride),
                                    .source_cycle_frames = source_cycle_frames});
  frames = convert(frames, {Target::CF32, Strat::Real});
  // Holovibes filters the complex field before Fresnel reconstruction.
  if (s_.filter_2d && s_.spacial_method != SpacialMethod::ANGULAR_SPECTRUM)
    frames = build_spatial_filter(frames);
  if (s_.spacial_method != SpacialMethod::NONE) {
    if (s_.spacial_method == SpacialMethod::FRESNEL_DIFFRACTION)
      frames = fresnel_diffraction(frames, {.lambda           = s_.spacial_lambda,
                                            .dx               = s_.pixel_pitch_x,
                                            .dy               = s_.pixel_pitch_y,
                                            .z                = s_.spacial_z,
                                            .axes             = {-2, -1},
                                            .output_magnitude = false});
    else
      frames = build_spatial_propagation(frames);
  }
  frames      = ascontiguousarray(frames, {});
  frames      = local_pca(frames, {.width_x     = s_.local_pca_width_x,
                                   .width_y     = s_.local_pca_width_y,
                                   .stride_x    = s_.local_pca_stride_x,
                                   .stride_y    = s_.local_pca_stride_y,
                                   .rank_factor = s_.local_pca_rank_factor});
  frames      = slice(frames, {{holonp::SliceRange{s_.time_z_begin, s_.time_z_end}, {}, {}}});
  auto result = mean_abs(frames, {{0}, true});
  // Match the main XY path: center Fresnel output after temporal reduction.
  if (s_.pp_fft_shift)
    result = fftshift(result, {{-2, -1}});
  build_xy_output(result, 0);
}

auto GraphBuilder::Impl::arrays(std::string_view prefix) {
  const auto append = [this, name_prefix = std::string(prefix)](
                          std::string_view suffix, std::initializer_list<TDesc> inputs,
                          const nlohmann::json &settings = nlohmann::json::object()) {
    const std::string kind = "numpy." + std::string(suffix);
    const std::string name = name_prefix + std::string(suffix);
    if (!inputs.size())
      return make_source_sync_node(name, kind, kind, settings).at(0);
    return make_nary_sync_node(name, kind, kind, std::span(inputs.begin(), inputs.size()), settings)
        .at(0);
  };
  return processing::Arrays<TDesc, decltype(append)>{append};
}

GraphBuilder::Impl::TDesc GraphBuilder::Impl::build_preprocessing(TDesc H) {
  using MemLoc = holoflow::core::MemLoc;
  using Target = holotask::syncs::ConversionSettings::Target;
  using Strat  = holotask::syncs::ConversionSettings::Strategy;
  if (H.mem_loc != MemLoc::Device) {
    H = memcpy(H, {holotask::syncs::MemcpySettings::Target::Device});
  } else if (s_.import_source == ImportSource::HOLOFILE &&
             s_.load_method == LoadMethod::LOAD_IN_GPU) {
    // The cached source owns its output. The queue needs a separate writable slot.
    H = copy(H, {});
  }
  // Always queue this stage, including GPU-cached sources, so input batching and
  // temporal stride scheduling stay identical for every load method.
  H = manual_batch_queue("GPU input", H, 16, s_.time_window, s_.time_stride);

  // FFT and RFFT can read U8 and U16 samples from the GPU input queue
  // through a cuFFT load callback, saving a conversion pass.
  const bool fft_reads_samples =
      (s_.time_method == TimeMethod::RFFT || s_.time_method == TimeMethod::FFT) &&
      (H.dtype == holoflow::core::DType::U8 || H.dtype == holoflow::core::DType::U16);
  if (fft_reads_samples || (H.dtype == holoflow::core::DType::U8 &&
                            use_byte_products(s_, H.shape.at(1), H.shape.at(2)))) {
    return H;
  }
  return convert(H, {Target::F32, Strat::Real});
}

GraphBuilder::Impl::TDesc GraphBuilder::Impl::build_batched_pca(TDesc H) {
  using namespace holoflow::core;
  const bool host_input = H.mem_loc == MemLoc::Host;
  const auto queues =
      batched_pca_queues(s_, H.dtype == DType::U8, H.shape.at(1), H.shape.at(2));
  const bool bytes = H.dtype == DType::U8 && use_byte_products(s_, H.shape.at(1), H.shape.at(2));
  if (host_input || queues.fused || bytes)
    H = memcpy(H, {holotask::syncs::MemcpySettings::Target::Device});
  if (!queues.fused && !bytes)
    H = convert(H, {holotask::syncs::ConversionSettings::Target::F32,
                    holotask::syncs::ConversionSettings::Strategy::Real});

  auto readers = make_unary_async_node(
      "pca_input", "MultiReaderBatchQueue", "MultiReaderBatchQueue", H,
      holotask::asyncs::BatchQueueSettings{queues.input_capacity, queues.stride, queues.stride,
                                          "drop", 2});
  return build_pca_products(readers[0], readers[1], &queues);
}

GraphBuilder::Impl::TDesc GraphBuilder::Impl::build_pca_products(
    const TDesc &gram_frames, const TDesc &projection_frames, const BatchedPcaQueues *queues) {
  const int     N_pre = queues ? BatchedPcaQueues::packets : 1;
  const int64_t T     = s_.time_window;
  const int64_t Hy    = static_cast<int64_t>(gram_frames.shape.at(gram_frames.rank() - 2));
  const int64_t Hx    = static_cast<int64_t>(gram_frames.shape.back());
  const bool    fused = queues && queues->fused;
  const bool    bytes = !fused && gram_frames.dtype == holoflow::core::DType::U8;
  const auto np = arrays("pca_");
  // Keep the two casts local to their products. No F32 sample buffer
  // crosses a queue, and both matrix operations can absorb the cast.
  const auto gram_input = reshape(gram_frames, {{N_pre, T, Hy * Hx}, false});
  const holonp::MatmulSettings math{s_.enable_f16 ? "fast_f16" : "default"};
  auto covariance = [&] {
    if (fused)
      return make_unary_sync_node("pca_gram", "FusedMatmul", "FusedMatmul", gram_input,
                                  nlohmann::json{{"gram", true}}).at(0);
    if (bytes) {
      auto x = np.to_float(gram_input);
      return np.matmul(x, np.transpose_batch(x), true);
    }
    return matmul(gram_input, transpose(gram_input, {{0, 2, 1}}), math);
  }();
  if (queues)
    covariance = batched_queue(covariance, {queues->matrix_capacity, N_pre, N_pre});
  auto vectors = make_nary_sync_node("pca_eigensolver", "Eigh", "Eigh", std::span(&covariance, 1),
                                     nlohmann::json{{"uplo", "U"}})
                     .at(1);
  if (queues)
    vectors = batched_queue(vectors, {queues->matrix_capacity, N_pre, N_pre});
  const int z0 = s_.view_3d_cuts ? 0 : s_.time_z_begin;
  const int z1 = s_.view_3d_cuts ? s_.time_window : s_.time_z_end;
  const auto samples = queues ? reshape(projection_frames, {{N_pre, T, Hy * Hx}, false})
                              : gram_input;
  const auto coefficients =
      slice(transpose(vectors, {{0, 2, 1}}),
            {{holonp::SliceRange{}, holonp::SliceRange{z0, z1}, holonp::SliceRange{}}});
  const std::array operands{coefficients, samples};
  auto projected = [&] {
    if (fused)
      return make_nary_sync_node("pca_projection", "FusedMatmul", "FusedMatmul", operands,
                                 nlohmann::json{{"gram", false}}).at(0);
    if (bytes)
      return np.matmul(coefficients, np.to_float(samples), true);
    return matmul(coefficients, samples, math);
  }();
  if (bytes)
    return np.reshape(projected, {size_t(N_pre), size_t(z1 - z0), size_t(Hy), size_t(Hx)});
  return reshape(projected, {{N_pre, z1 - z0, Hy, Hx}, false});
}

GraphBuilder::Impl::TDesc GraphBuilder::Impl::build_time_frequency_analysis(TDesc H) {
  const int64_t T  = static_cast<int64_t>(H.shape.at(0));
  const int64_t Hy = static_cast<int64_t>(H.shape.at(1));
  const int64_t Hx = static_cast<int64_t>(H.shape.at(2));

  if (s_.time_method == TimeMethod::RFFT || s_.time_method == TimeMethod::FFT) {
    // The GPU input queue already supplies one complete window. The FFT
    // reads it in place as [1,T,Hy,Hx] and produces a separate output.
    H = reshape(H, {{1, T, Hy, Hx}, false});
    const auto np = arrays("temporal_");
    const bool real = s_.time_method == TimeMethod::RFFT;
    auto band = processing::compact_band(s_, size_t(Hy) * Hx);
    auto FH = [&] {
      if (H.num_elements() > INT_MAX)
        return real ? rfft(H, {kFrequencyAxis}) : fft(H, {kFrequencyAxis});
      const auto samples = H.dtype == holoflow::core::DType::F32 ? H : np.to_float(H);
      return np.temporal_fft(samples, real || !band.lookup.empty());
    }();
    if (!band.lookup.empty()) {
      signed_planes_ = std::move(band.lookup);
      return np.planes(FH, band.representatives, false);
    }

    // 3D cuts need the whole spectrum; the band is then selected after propagation.
    if (s_.view_3d_cuts) {
      return FH;
    }

    // Optimization: slice relevant components early. The rest is not used therefore this saves
    // further computations.
    return select_frequency_band(FH);
  }

  if (s_.time_method == TimeMethod::PRINCIPAL_COMPONENT_ANALYSIS) {
    // This PCA path retains its own queue. Copy camera samples so the two
    // queues never own the same input buffer.
    const bool from_queue = H.dtype != holoflow::core::DType::F32;
    H = reshape(H, {{1, T, Hy, Hx}, from_queue});
    H = manual_batch_queue("time-frequency input", H, 2, 1, 1);

    // The native PCA task uses fast F16 products even for F32 inputs.
    // Keep this window's stride and compute both products in F32.
    if (!s_.enable_f16)
      return build_pca_products(H, H, nullptr);
    const int z0 = s_.view_3d_cuts ? 0 : s_.time_z_begin;
    const int z1 = s_.view_3d_cuts ? static_cast<int>(T) : s_.time_z_end;
    return pca(H, {z0, z1});
  }

  HOLOVIBES_UNREACHABLE();
}

GraphBuilder::Impl::TDesc GraphBuilder::Impl::select_frequency_band(const TDesc &FH) {
  // FH is [N, Nz, Hy, Hx] and holds the whole time transform output along the frequency axis.
  const auto np = arrays("temporal_");
  const auto band_slice = [&](int64_t start, int64_t stop) {
    auto ranges = nlohmann::json::array({nlohmann::json::object(), {{"start", start}, {"stop", stop}}});
    return np.append("slice", {FH}, {{"slices", ranges}});
  };
  const auto positive = band_slice(s_.time_z_begin, s_.time_z_end);

  if (s_.time_method == TimeMethod::FFT) {
    // Keep the symmetric negative band as well.
    const auto spectrum_size = static_cast<int64_t>(FH.shape.at(kFrequencyAxis));
    const auto negative = band_slice(spectrum_size - s_.time_z_end, spectrum_size - s_.time_z_begin);
    return np.append("concatenate", {positive, negative}, {{"axis", kFrequencyAxis}});
  }

  return np.append("copy", {positive});
}

// -------------------------------------------------------------------------------------------------
// Aberration correction
// -------------------------------------------------------------------------------------------------

GraphBuilder::Impl::TDesc GraphBuilder::Impl::build_aberration_correction(const TDesc &FH_current,
                                                                          const TDesc &FH_delayed) {
  if (s_.autofocus_nb_iter <= 0) {
    throw std::invalid_argument("autofocus_nb_iter must be positive");
  }
  if (s_.pp_accumulation > 1 && s_.autofocus_nb_iter > 1) {
    throw std::invalid_argument(
        "sliding Shack-Hartmann correction only supports one autofocus iteration");
  }

  auto                      corrected = FH_current;
  AberrationCorrectionState state;

  for (int pass = 0; pass < s_.autofocus_nb_iter; ++pass) {
    const bool   is_last_pass = pass == s_.autofocus_nb_iter - 1;
    const TDesc &delayed      = pass == 0 ? FH_delayed : corrected;
    corrected = build_aberration_correction_pass(corrected, delayed, is_last_pass, state);
  }

  // Decouple the final propagation so it can overlap the next Shack-Hartmann iteration.
  return correction_queue("aberration correction", corrected, 2);
}

GraphBuilder::Impl::TDesc GraphBuilder::Impl::correction_queue(const char *name, const TDesc &input,
                                                               int depth) {
  const auto capacity = manual_queue_depth(s_, name, depth);
  const auto skip     = s_.live_fresnel() ? static_cast<size_t>(s_.pp_accumulation - 1) : 0;
  return batched_queue(input, {.target_capacity   = static_cast<int>(capacity),
                               .output_size       = 1,
                               .output_stride     = 1,
                               .discard_on_change = skip});
}

GraphBuilder::Impl::TDesc
GraphBuilder::Impl::build_aberration_correction_pass(const TDesc &FH_current,
                                                     const TDesc &FH_delayed, bool is_last_pass,
                                                     AberrationCorrectionState &state) {
  auto geometry      = shack_hartmann_geometry(FH_current);
  auto sensor_images = build_shack_hartmann_sensor(FH_current, geometry);

  bool output_xcorr = is_last_pass && s_.view_shack_hartmann_xcorr;
  auto slope_output = build_shack_hartmann_slopes(sensor_images, geometry, output_xcorr);

  if (is_last_pass && s_.view_shack_hartmann) {
    build_shack_hartmann_view(sensor_images, geometry);
  }

  if (slope_output.xcorr.has_value()) {
    build_shack_hartmann_xcorr_view(*slope_output.xcorr, geometry);
  }

  return build_zernike_correction(FH_delayed, slope_output.slopes, geometry, is_last_pass, state);
}

GraphBuilder::Impl::ShackHartmannGeometry
GraphBuilder::Impl::shack_hartmann_geometry(const TDesc &FH) const {
  if (s_.autofocus_nb_subaps <= 0) {
    throw std::invalid_argument("autofocus_nb_subaps must be positive");
  }
  if ((s_.autofocus_nb_subaps % 2) == 0) {
    throw std::invalid_argument("autofocus_nb_subaps must be odd");
  }

  const auto frame_width        = FH.shape.at(3);
  const auto frame_height       = FH.shape.at(2);
  const auto nb_subapertures    = static_cast<size_t>(s_.autofocus_nb_subaps);
  const auto subaperture_width  = frame_width / nb_subapertures;
  const auto subaperture_height = frame_height / nb_subapertures;

  if (subaperture_width == 0 || subaperture_height == 0) {
    throw std::invalid_argument("autofocus_nb_subaps is too large for the current frame size");
  }

  const auto  wavelength           = s_.spacial_lambda;
  const auto  pixel_pitch_x        = s_.pixel_pitch_x;
  const auto  pixel_pitch_y        = s_.pixel_pitch_y;
  const auto  propagation_distance = s_.spacial_z;
  const auto  width_m  = static_cast<float>(subaperture_width * nb_subapertures) * pixel_pitch_x;
  const auto  height_m = static_cast<float>(subaperture_height * nb_subapertures) * pixel_pitch_y;
  const float pupil_radius_m = 0.5f * std::min(width_m, height_m);

  return {.frame_width          = frame_width,
          .frame_height         = frame_height,
          .nb_subapertures      = nb_subapertures,
          .subaperture_width    = subaperture_width,
          .subaperture_height   = subaperture_height,
          .wavelength           = wavelength,
          .pixel_pitch_x        = pixel_pitch_x,
          .pixel_pitch_y        = pixel_pitch_y,
          .propagation_distance = propagation_distance,
          .pupil_radius_m       = pupil_radius_m};
}

GraphBuilder::Impl::TDesc
GraphBuilder::Impl::build_shack_hartmann_sensor(const TDesc                 &FH,
                                                const ShackHartmannGeometry &geometry) {
  auto propagated = short_time_fresnel_diffraction(
      FH, geometry.subaperture_width, geometry.subaperture_height, geometry.subaperture_width,
      geometry.subaperture_height, geometry.wavelength, geometry.pixel_pitch_x,
      geometry.pixel_pitch_y, geometry.propagation_distance, PhaseReference::GLOBAL);

  auto sensor_images = mean(propagated, {{1}, false});
  sensor_images      = optical_node("causal_slide_avg", "CausalSlidingAverage", sensor_images,
                                    holotask::syncs::CausalSlidingAverageSettings{
                                        static_cast<size_t>(s_.pp_accumulation)})
                           .at(0);
  sensor_images      = fftshift(sensor_images, {{-2, -1}});

  if (!s_.pp_flatfield) {
    return sensor_images;
  }

  const auto [dy, dx] = fresnel_1fft_output_pitch(
      geometry.wavelength, geometry.propagation_distance, geometry.pixel_pitch_y,
      geometry.pixel_pitch_x, geometry.subaperture_height, geometry.subaperture_width);

  const auto cutoff   = s_.pp_flatfield_cutoff_period_m;
  const auto settings = flatfield_settings_from_cutoff_period(cutoff, dy, dx);
  sensor_images       = optical_flatfield(sensor_images, geometry.subaperture_height,
                                          geometry.subaperture_width, settings);
  return sensor_images;
}

GraphBuilder::Impl::ShackHartmannSlopeOutput GraphBuilder::Impl::build_shack_hartmann_slopes(
    const TDesc &sensor_images, const ShackHartmannGeometry &geometry, bool output_xcorr) {
  using SlopeMode      = holotask::syncs::ShackHartmannSlopeMode;
  auto FullPairwise    = SlopeMode::FullPairwise;
  auto SingleReference = SlopeMode::SingleReference;

  const auto mode       = s_.autofocus_use_graph_laplacian ? FullPairwise : SingleReference;
  const bool emit_xcorr = output_xcorr && mode == SingleReference;

  auto outputs = shack_hartmann_slopes(
      sensor_images,
      {.mode               = mode,
       .lambda             = geometry.wavelength,
       .dx                 = geometry.pixel_pitch_x,
       .dy                 = geometry.pixel_pitch_y,
       .z                  = geometry.propagation_distance,
       .subaperture_height = geometry.subaperture_height,
       .subaperture_width  = geometry.subaperture_width,
       .stride_y           = geometry.subaperture_height,
       .stride_x           = geometry.subaperture_width,
       .correlation_roi    = {0.5f, 0.5f, s_.pp_pctclip_radius, s_.pp_pctclip_radius, 0.0f},
       .skip_subapertures_outside_pupil = s_.autofocus_skip_subapertures_outside_pupil,
       .output_xcorr_maps               = emit_xcorr});

  ShackHartmannSlopeOutput result{.slopes = outputs.at(0)};
  if (emit_xcorr) {
    result.xcorr = outputs.at(1);
  }

  return result;
}

void GraphBuilder::Impl::build_shack_hartmann_view(const TDesc                 &sensor_images,
                                                   const ShackHartmannGeometry &geometry) {
  using Target = holotask::syncs::ConversionSettings::Target;
  using Strat  = holotask::syncs::ConversionSettings::Strategy;

  const auto height = static_cast<int64_t>(geometry.subaperture_height * geometry.nb_subapertures);
  const auto width  = static_cast<int64_t>(geometry.subaperture_width * geometry.nb_subapertures);

  auto display = normalize(sensor_images, {{-2, -1}, 0.0f, 255.0f});
  display      = transpose(display, {{0, 1, 3, 2, 4}});
  display      = reshape(display, {{1, height, width}});
  display      = convert(display, {Target::U8, Strat::Scaled});
  display      = correction_queue("Shack-Hartmann display", display, 4);
  shack_hartmann_display(display, {});
}

void GraphBuilder::Impl::build_shack_hartmann_xcorr_view(const TDesc                 &xcorr,
                                                         const ShackHartmannGeometry &geometry) {
  using Target = holotask::syncs::ConversionSettings::Target;
  using Strat  = holotask::syncs::ConversionSettings::Strategy;

  auto display = fftshift(xcorr, {{-2, -1}});
  display      = normalize(display, {{-2, -1}, 0.0f, 255.0f});

  const auto height = static_cast<int64_t>(display.shape.at(3) * geometry.nb_subapertures);
  const auto width  = static_cast<int64_t>(display.shape.at(4) * geometry.nb_subapertures);

  display = convert(display, {Target::U8, Strat::Scaled});
  display = transpose(display, {{0, 1, 3, 2, 4}});
  display = reshape(display, {{1, height, width}});
  display = correction_queue("Shack-Hartmann xcorr display", display, 4);
  shack_hartmann_xcorr_display(display, {});
}

GraphBuilder::Impl::TDesc
GraphBuilder::Impl::build_zernike_correction(const TDesc &FH, const TDesc &slopes,
                                             const ShackHartmannGeometry &geometry,
                                             bool is_last_pass, AberrationCorrectionState &state) {
  auto F32    = holoflow::core::DType::F32;
  auto Device = holoflow::core::MemLoc::Device;

  bool output_cf16 = false;
  if (s_.enable_f16 && enable_cf16_correction && enable_f16_fresnel && is_last_pass &&
      s_.autofocus_nb_iter == 1 &&
      FH.dtype == holoflow::core::DType::F16) {
    int device = 0, major = 0, minor = 0;
    output_cf16 =
        cudaGetDevice(&device) == cudaSuccess &&
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess &&
        major == 12 && minor == 0;
  }
  const holotask::syncs::CorrectPhaseSettings correction{.output_cf16 = output_cf16};

  if (s_.autofocus_zernike_orders.empty()) {
    auto phase     = zeros({{1, geometry.frame_height, geometry.frame_width}, F32});
    auto corrected = correct_phase(FH, phase, correction);

    if (is_last_pass && s_.view_zernike_phase) {
      zernike_phase_display(phase, {});
    }

    return corrected;
  }

  holotask::syncs::ZernikeFromSlopesSettings settings{
      .indexes                         = s_.autofocus_zernike_orders,
      .lambda                          = geometry.wavelength,
      .dx                              = geometry.pixel_pitch_x,
      .dy                              = geometry.pixel_pitch_y,
      .subaperture_height              = geometry.subaperture_height,
      .subaperture_width               = geometry.subaperture_width,
      .stride_y                        = geometry.subaperture_height,
      .stride_x                        = geometry.subaperture_width,
      .ny                              = 1,
      .nx                              = 1,
      .skip_subapertures_outside_pupil = s_.autofocus_skip_subapertures_outside_pupil};

  auto coeffs    = zernike_from_slopes(slopes, settings);
  coeffs         = slice(coeffs, {{0, 0, {}}});
  auto height    = static_cast<int>(geometry.frame_height);
  auto width     = static_cast<int>(geometry.frame_width);
  auto phase     = zernike_phase(coeffs, {.indexes = s_.autofocus_zernike_orders,
                                          .ny      = height,
                                          .nx      = width,
                                          .dx      = geometry.pixel_pitch_x,
                                          .dy      = geometry.pixel_pitch_y,
                                          .output  = Device});
  auto corrected = correct_phase(FH, phase, correction);

  const auto accumulate = [this](auto &cumulative, const auto &value) {
    cumulative = cumulative ? add(*cumulative, value, {}) : value;
  };

  accumulate(state.cumulative_coeffs_gpu, coeffs);
  accumulate(state.cumulative_phase_gpu, phase);

  if (is_last_pass) {
    build_zernike_outputs(state, geometry);
  }

  return corrected;
}

void GraphBuilder::Impl::build_zernike_outputs(const AberrationCorrectionState &state,
                                               const ShackHartmannGeometry     &geometry) {
  HOLOVIBES_CHECK(state.cumulative_coeffs_gpu.has_value());
  HOLOVIBES_CHECK(state.cumulative_phase_gpu.has_value());

  const auto &coeffs = *state.cumulative_coeffs_gpu;
  const auto &phase  = *state.cumulative_phase_gpu;

  auto coeffs_reshaped = reshape(coeffs, {{1, static_cast<int64_t>(coeffs.shape.at(0))}});
  auto queue           = correction_queue("Zernike coefficients display", coeffs_reshaped, 4);
  coeffs_reshaped      = reshape(queue, {{static_cast<int64_t>(coeffs.shape.at(0))}});
  zernike_coefficients_display(coeffs_reshaped, {s_.autofocus_zernike_orders});

  if (s_.view_zernike_metrics) {
    const tasks::sinks::DisplaySignalHistorySettings history{
        s_.autofocus_zernike_orders, s_.signal_plot_time_window_seconds,
        s_.signal_plot_sample_time_seconds(),
        s_.live_fresnel() ? 0 : static_cast<size_t>(s_.pp_accumulation - 1)};
    // Let the history sink synchronize its download before it reads the coefficients.
    optical_node("zernike_history_display", "DisplaySignalHistory", coeffs_reshaped, history);
  }

  const bool defocus_included =
      std::ranges::find(s_.autofocus_zernike_orders, 4) != s_.autofocus_zernike_orders.end();

  if (defocus_included) {
    const holotask::syncs::ZernikeDefocusZPropSettings settings{
        s_.autofocus_zernike_orders, geometry.wavelength, geometry.propagation_distance,
        geometry.pupil_radius_m};
    if (s_.live_fresnel()) {
      nlohmann::json config       = settings;
      config["discard_on_change"] = s_.pp_accumulation - 1;
      const std::array inputs{coeffs, focus_tensor()};
      make_nary_async_node("zernike_defocus_z_prop", "ZernikeDefocusZProp", "ZernikeDefocusZProp",
                           inputs, config);
    } else {
      zernike_defocus_z_prop(coeffs, settings);
    }
  }

  if (s_.view_zernike_phase) {
    auto height  = static_cast<int64_t>(geometry.frame_height);
    auto width   = static_cast<int64_t>(geometry.frame_width);
    auto display = copy(phase, {});
    display      = wrap2pi(display, {});
    display      = reshape(display, {{1, height, width}});
    display      = correction_queue("Zernike phase display", display, 4);
    zernike_phase_display(display, {});
  }
}

GraphBuilder::Impl::TDesc GraphBuilder::Impl::short_time_fresnel_diffraction(
    const TDesc &field, size_t win_w, size_t win_h, size_t stride_x, size_t stride_y, float lam,
    float dx, float dy, float z_prop, PhaseReference phase_ref, bool skip_phase_shift) {
  const holotask::syncs::ShortTimeFresnelDiffractionSettings settings{.lambda    = lam,
                                                                      .dx        = dx,
                                                                      .dy        = dy,
                                                                      .z         = z_prop,
                                                                      .win_h     = win_h,
                                                                      .win_w     = win_w,
                                                                      .stride_y  = stride_y,
                                                                      .stride_x  = stride_x,
                                                                      .phase_ref = phase_ref,
                                                                      .skip_phase_shift =
                                                                          skip_phase_shift,
                                                                      .output_magnitude = true};
  return optical_node("short_time_fresnel_diffraction", "ShortTimeFresnelDiffraction", field,
                      settings)
      .at(0);
}

GraphBuilder::Impl::TDesc GraphBuilder::Impl::build_spatial_propagation(const TDesc &FH) {
  using Padding = holotask::syncs::AngularSpectrumSettings::Padding;
  using Filter  = holotask::syncs::AngularSpectrumSettings::Filter;

  if (s_.spacial_method == SpacialMethod::FRESNEL_DIFFRACTION) {
    const bool use_half =
        s_.enable_f16 && enable_f16_fresnel &&
        s_.time_method == TimeMethod::PRINCIPAL_COMPONENT_ANALYSIS &&
        (!s_.autofocus_enabled || FH.dtype == holoflow::core::DType::CF16) && !s_.view_3d_cuts &&
        (!s_.filter_2d || enable_f16_filter2d) && s_.moment_type == MomentType::M0 &&
        FH.shape[FH.rank() - 2] == 320 && FH.shape.back() == 512;
    if (s_.cooperative_fusion && !use_half &&
        (FH.dtype == holoflow::core::DType::F32 || FH.dtype == holoflow::core::DType::CF32))
      return fresnel_diffraction_numpy(FH);
    fused_spatial_mean_ = use_half && fuse_fresnel_mean;
    return propagate(FH, {.lambda           = s_.spacial_lambda,
                          .dx               = s_.pixel_pitch_x,
                          .dy               = s_.pixel_pitch_y,
                          .z                = s_.spacial_z,
                          .axes             = {-2, -1},
                          .output_magnitude = true,
                          .use_fused_f16    = use_half,
                          .reduce_magnitude = fused_spatial_mean_});
  }

  if (s_.spacial_method == SpacialMethod::ANGULAR_SPECTRUM) {
    if (s_.autofocus_enabled) {
      throw std::logic_error{"Angular Spectrum is not supported with Shack-Hartmann autofocus"};
    }

    std::optional<Padding> padding;
    if (s_.asp_padding_enabled) {
      padding = Padding{.width = s_.asp_padded_width, .height = s_.asp_padded_height};
    }

    std::optional<Filter> filter;
    if (s_.filter_2d) {
      filter = Filter{.r_inner = s_.filter_r_inner,
                      .r_outer = s_.filter_r_outer,
                      .s_inner = s_.filter_smooth_inner,
                      .s_outer = s_.filter_smooth_outer};
    }

    const holotask::syncs::AngularSpectrumSettings settings{
        .lambda = s_.spacial_lambda, .dx = s_.pixel_pitch_x, .dy = s_.pixel_pitch_y,
        .z = s_.spacial_z, .filter = filter, .padding = padding};
    if (signed_planes_.empty())
      return angular_spectrum(FH, settings);
    nlohmann::json config = settings;
    config["signed_planes"] = signed_planes_;
    return make_unary_sync_node("angular_spectrum", "AngularSpectrum", "AngularSpectrum", FH,
                                config).at(0);
  }

  HOLOVIBES_UNREACHABLE();
}

GraphBuilder::Impl::TDesc GraphBuilder::Impl::fresnel_diffraction_numpy(const TDesc &FH) {
  std::optional<TDesc> distance;
  if (s_.live_fresnel())
    distance = focus_tensor(holoflow::core::MemLoc::Device);
  const auto np = arrays("fresnel_");
  auto field = signed_planes_.empty() ? FH : np.planes(FH, signed_planes_, true);
  return processing::fresnel(np, field, s_, distance);
}

GraphBuilder::Impl::TDesc GraphBuilder::Impl::build_spatial_filter(const TDesc &FH_z) {
  using DType = holoflow::core::DType;
  using Target = holotask::syncs::ConversionSettings::Target;
  using Strategy = holotask::syncs::ConversionSettings::Strategy;
  const bool half_storage = FH_z.dtype == DType::F16;
  bool       native       = false;
  if (s_.enable_f16 && enable_f16_filter2d && half_storage) {
    int device = 0, major = 0, minor = 0;
    // The native FFTs met the FP32 performance gate on SM120.
    native =
        cudaGetDevice(&device) == cudaSuccess &&
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess &&
        major == 12 && minor == 0;
  }
  if (s_.cooperative_fusion && !native &&
      (half_storage || FH_z.dtype == DType::F32 || FH_z.dtype == DType::CF32)) {
    auto input = half_storage ? convert(FH_z, {Target::F32, Strategy::Real}) : FH_z;
    auto output = processing::filter2d(arrays("filter_"), input, s_, input.dtype == DType::F32,
                                       half_storage);
    return half_storage ? convert(output, {Target::F16, Strategy::Real}) : output;
  }
  return filter_2d(FH_z, {.r_inner       = s_.filter_r_inner,
                          .r_outer       = s_.filter_r_outer,
                          .s_inner       = s_.filter_smooth_inner,
                          .s_outer       = s_.filter_smooth_outer,
                          .use_fused_f16 = native,
                          .normalize     = half_storage});
}

GraphBuilder::Impl::TDesc GraphBuilder::Impl::build_freq_weights() {
  auto N  = static_cast<double>(s_.time_window);
  auto fs = s_.input_sampling_frequency_hz;
  auto df = fs / N;
  auto f0 = s_.time_z_begin * df;
  // A rounded endpoint difference may be just above an integer multiple
  // of df. Put the exclusive limit half a bin past the last wanted sample.
  auto stop = [&](double start) {
    return start + (double(s_.time_z_end) - s_.time_z_begin - 0.5) * df;
  };

  if (s_.time_method == TimeMethod::FFT) {
    auto freqs_pos = arange({f0, stop(f0), df, holoflow::core::DType::F32});
    auto freqs_neg = arange({f0 - fs, stop(f0 - fs), df, holoflow::core::DType::F32});
    auto freqs     = concatenate(std::array<TDesc, 2>{freqs_pos, freqs_neg}, {0});
    return freqs;
  }

  if (s_.time_method == TimeMethod::RFFT ||
      s_.time_method == TimeMethod::PRINCIPAL_COMPONENT_ANALYSIS) {
    auto freqs = arange({f0, stop(f0), df, holoflow::core::DType::F32});
    return freqs;
  }

  HOLOVIBES_UNREACHABLE();
}

GraphBuilder::Impl::TDesc GraphBuilder::Impl::build_spatial_contrast_input(TDesc H) {
  using MemLoc = holoflow::core::MemLoc;
  auto Device  = holotask::syncs::MemcpySettings::Target::Device;

  if (H.mem_loc != MemLoc::Device) {
    H = memcpy(H, {Device});
  }

  H = manual_batch_queue("spatial contrast GPU input", H, 64, 1, 1);
  return ascontiguousarray(H, {});
}

void GraphBuilder::Impl::build_spatial_contrast_view(const TDesc &frames) {
  const size_t temporal_window_size =
      s_.pp_spatial_contrast_dimensions != 2 ? static_cast<size_t>(s_.time_window) : size_t{1};
  if (frames.rank() != 3 || frames.shape.at(0) != temporal_window_size) {
    throw std::logic_error{"Spatial LSCI input has an unexpected temporal window shape"};
  }

  auto result = spatial_contrast(
      frames, {.window_size =
                   s_.pp_spatial_contrast_dimensions == 1 ? 1 : s_.pp_spatial_contrast_window_size,
               .temporal_window_size = static_cast<int>(temporal_window_size),
               .method               = s_.pp_spatial_contrast_method == 1
                                           ? holotask::syncs::SpatialContrastMethod::FFT
                                           : holotask::syncs::SpatialContrastMethod::Kernel});
  if (s_.pp_fft_shift)
    result = fftshift(result, {{-2, -1}});
  if (s_.pp_flatfield) {
    // Spatial contrast uses the camera grid for flatfield filtering.
    result =
        flatfield(result, flatfield_settings_from_cutoff_period(
                              s_.pp_flatfield_cutoff_period_m, s_.pixel_pitch_y, s_.pixel_pitch_x));
  }
  build_xy_output(result, 0, true);
}

void GraphBuilder::Impl::build_xy_view(const TDesc &FH_z) {
  TDesc      result;
  const bool is_magnitude = FH_z.dtype == holoflow::core::DType::F32;
  // Promote the measured complex XY path independently of field dimensions.
  // Shifted views, other propagation methods and individual compiler opt-outs
  // retain the task implementation.
  const bool use_arrays =
      moments_ == MomentsImplementation::numpy ||
      (moments_ == MomentsImplementation::automatic && s_.algebraic_simplification &&
       s_.cooperative_fusion && s_.time_method == TimeMethod::FFT &&
       s_.spacial_method == SpacialMethod::ANGULAR_SPECTRUM && s_.moment_type == MomentType::M2 &&
       FH_z.dtype == holoflow::core::DType::CF32 && !s_.pp_fft_shift &&
       !s_.pp_registration && !s_.recording_motion_compensation);

  if (s_.moment_type == MomentType::M0) {
    result = fused_spatial_mean_
                 ? FH_z
                 : (is_magnitude ? mean(FH_z, {{-3}, true}) : mean_abs(FH_z, {{-3}, true}));
  }

  else if (use_arrays && FH_z.rank() == 4 &&
           (is_magnitude || FH_z.dtype == holoflow::core::DType::CF32)) {
    result = processing::moment(arrays("moment_"), FH_z, build_freq_weights(), s_.moment_type);
  }

  else if (s_.moment_type == MomentType::M1) {
    auto n_freq   = static_cast<int64_t>(FH_z.shape.at(1));
    auto abs_S    = is_magnitude ? FH_z : abs(FH_z, {});
    auto freqs    = reshape(build_freq_weights(), {{1, n_freq, 1, 1}});
    auto weighted = multiply(freqs, abs_S, {});
    result        = mean(weighted, {{-3}, true});
  }

  else if (s_.moment_type == MomentType::M2) {
    auto n_freq   = static_cast<int64_t>(FH_z.shape.at(1));
    auto abs_S    = is_magnitude ? FH_z : abs(FH_z, {});
    auto freqs    = reshape(build_freq_weights(), {{1, n_freq, 1, 1}});
    freqs         = multiply(freqs, freqs, {});
    auto weighted = multiply(freqs, abs_S, {});
    result        = mean(weighted, {{-3}, true});
  }

  else {
    HOLOVIBES_UNREACHABLE();
  }

  if (s_.pp_fft_shift) {
    result = fftshift(result, {{-2, -1}});
  }

  build_xy_post_processing(result, FH_z);
}

void GraphBuilder::Impl::build_xy_post_processing(TDesc result, const TDesc &FH_z) {
  // result is the [N, 1, H, W] moment, already shifted when pp_fft_shift is set.
  if (s_.pp_flatfield) {
    auto cutoff         = s_.pp_flatfield_cutoff_period_m;
    const auto [dy, dx] = post_propagation_pitch(s_, FH_z);
    result = optical_flatfield(result, FH_z.shape.at(FH_z.rank() - 2), FH_z.shape.back(),
                               flatfield_settings_from_cutoff_period(cutoff, dy, dx));
  }

  // Average the small temporal batch before registration and preview accumulation.
  result = mean(result, {{0}, false}); // [1, H, W]

  const auto unregistered = result;
  if (s_.pp_registration) {
    using Target = holotask::syncs::ConversionSettings::Target;
    using Strat  = holotask::syncs::ConversionSettings::Strategy;
    const auto outputs =
        optical_node("registration", "Registration", result,
                     holotask::syncs::RegistrationSettings{.radius = s_.pp_registration_radius});
    result                      = outputs.at(0);
    auto output_display         = fftshift(outputs.at(1), {{-2, -1}});
    output_display              = normalize(output_display, {{-2, -1}, 0.0f, 255.0f});
    const auto output_converted = convert(output_display, {Target::U8, Strat::Scaled});
    registration_xcorr_display(output_converted, {});
  }

  auto discard_first = s_.autofocus_enabled ? static_cast<size_t>(s_.pp_accumulation - 1) : 0;
  build_xy_output(result, discard_first, false, &unregistered);
}

void GraphBuilder::Impl::build_xy_output(TDesc result, size_t discard_first,
                                         bool fixed_contrast_range, const TDesc *unregistered) {
  using Target                 = holotask::syncs::ConversionSettings::Target;
  using Strat                  = holotask::syncs::ConversionSettings::Strategy;
  using SlidingAverageSettings = holotask::asyncs::SlidingAverageSettings;
  using PctClipSettings        = holotask::syncs::PctClipSettings;
  using Ellipse                = PctClipSettings::Ellipse;
  using holotask::sinks::HolofileSettings;
  auto Host = holotask::syncs::MemcpySettings::Target::Host;

  if (s_.pp_accumulation <= 0) {
    throw std::invalid_argument{"pp_accumulation must be positive"};
  }

  // Export registration owns its reference and operates on individual processed frames.
  const auto   export_input           = unregistered ? *unregistered : result;
  auto         window_size            = static_cast<size_t>(s_.pp_accumulation);
  const size_t target_capacity_frames = manual_queue_depth(s_, "sliding average", 8);

  auto slide_settings = SlidingAverageSettings{target_capacity_frames, window_size, discard_first};
  if (s_.live_fresnel()) {
    // Each revision starts with empty private history. Older committed results remain readable.
    if (window_size > 1)
      result = optical_node("output_average", "CausalSlidingAverage", result,
                            holotask::syncs::CausalSlidingAverageSettings{window_size, true})
                   .at(0);
    result = batched_queue(result, {.target_capacity   = static_cast<int>(target_capacity_frames),
                                    .output_size       = 1,
                                    .output_stride     = 1,
                                    .discard_on_change = window_size - 1});
  } else {
    result = slide_avg(result, slide_settings);
  }

  if (s_.pp_convolution) {
    throw std::logic_error{"Convolution is currently not supported"};
  }

  // Clip the shared float result before it branches to display and processed recording.
  if (s_.pp_pctclip) {
    Ellipse         roi{0.5f, 0.5f, s_.pp_pctclip_radius, s_.pp_pctclip_radius, 0.0f};
    PctClipSettings pct_clip_settings{s_.pp_pctclip_lower, s_.pp_pctclip_upper, roi};
    result = pct_clip(result, pct_clip_settings);
  }

  // Display and recording use independent queues so neither consumer drains the other.
  auto convert_for_output = [&](const TDesc &input) {
    if (fixed_contrast_range) {
      return convert(input, {Target::U8, Strat::FixedRange, s_.pp_spatial_contrast_display_max,
                             s_.pp_spatial_contrast_invert_display});
    }
    return convert(input, {Target::U8, Strat::Scaled});
  };

  // Recording needs its own branch so its reader cannot consume preview frames.
  if (s_.recording_method == RecordingMethod::PROCESSED) {
    auto path  = s_.recording_path.string();
    auto count = s_.recording_count;
    if (s_.recording_format == "png" || s_.recording_format == "jpg") {
      using ImageSettings = tasks::sinks::AverageImageSettings;
      ImageSettings image_settings{.path = path, .count = count, .format = s_.recording_format};
      if (fixed_contrast_range) {
        image_settings.intensity_mapping = ImageSettings::IntensityMapping::FixedRange;
        image_settings.range_max         = s_.pp_spatial_contrast_display_max;
        image_settings.invert            = s_.pp_spatial_contrast_invert_display;
      }
      build_average_image_record(s_.recording_motion_compensation ? export_input : result,
                                 image_settings);
    } else {
      auto result_rec = convert_for_output(result);
      result_rec      = memcpy(result_rec, {Host});
      result_rec      = manual_batch_queue("processed recording", result_rec, 4, 1, 1);

      if (s_.recording_format == "npy") {
        npyfile_write(result_rec, {path, count, true});
      } else if (s_.recording_format == "holo") {
        auto metadata = settings_to_old_json(s_);
        if (s_.records_fresnel_pitch()) {
          // Store the reconstructed image spacing. The writer converts metres to micrometres.
          const auto [dy, dx]             = post_propagation_pitch(s_, result_rec);
          metadata["info"]["pixel_pitch"] = {{"x", dx}, {"y", dy}};
        }
        holofile_write(result_rec, {path, count, std::move(metadata), true});
      } else {
        const bool resize_to_square = s_.spacial_method == SpacialMethod::FRESNEL_DIFFRACTION;
        ffmpeg_write(result_rec, {path, count, s_.input_sampling_frequency_hz / s_.time_stride,
                                  s_.recording_format, s_.recording_codec, resize_to_square,
                                  s_.recording_resize_algorithm});
      }
    }
  }

  auto preview = convert_for_output(result);
  // Processed writers can share floating-point ancestors even when the writer
  // consumes its own conversion or a floating-point image directly.
  if (!fixed_contrast_range && s_.recording_method != RecordingMethod::PROCESSED)
    g_[preview.producer->vertex].settings["_preview_only"] = true;
  preview = processed_display_queue(preview);
  const bool single_frame =
      s_.pp_spatial_contrast && s_.pp_spatial_contrast_dimensions == 2 && !s_.pp_local_pca;
  preview = measure_preview(preview, single_frame ? 1 : s_.time_window, window_size, discard_first,
                            s_.autofocus_enabled && !s_.autofocus_zernike_orders.empty(),
                            single_frame ? 1 : s_.time_stride);
  if (s_.live_fresnel()) {
    host_focus_.reset();
    auto presented                                         = focus_tensor();
    g_[presented.producer->vertex].settings["acknowledge"] = window_size > 1;
    const std::array inputs{preview, presented};
    make_nary_sync_node("xy_processed_display", "DisplayTensorXY", "DisplayTensorXY", inputs,
                        tasks::sinks::DisplayTensorSettings{});
  } else {
    xy_processed_display(preview, {});
  }
}

GraphBuilder::Impl::TDesc GraphBuilder::Impl::processed_display_queue(const TDesc &frame) {
  return manual_batch_queue("processed display", frame, kProcessedDisplayQueueDepth,
                            kDisplayFramesPerRead, kDisplayFramesPerRead);
}

void GraphBuilder::Impl::build_3d_cuts(const TDesc &FH_z) {
  // FH_z is [N, Nz, Hy, Hx] and holds the whole time transform output. One node computes the XY
  // moment of the Z band and the XZ and YZ cuts of the Y and X bands; it takes "set_cut_ranges"
  // events, so moving a band does not rebuild the graph.
  using Target = holotask::syncs::ConversionSettings::Target;
  using Strat  = holotask::syncs::ConversionSettings::Strategy;

  const auto check_range = [](int begin, int end, size_t extent, const char *axis) {
    if (begin < 0 || begin >= end || static_cast<size_t>(end) > extent) {
      throw std::invalid_argument{
          std::format("3D cut {} range [{}, {}) must be non-empty and within [0, {})", axis, begin,
                      end, extent)};
    }
  };
  check_range(s_.time_y_begin, s_.time_y_end, FH_z.shape.at(kRowAxis), "Y");
  check_range(s_.time_x_begin, s_.time_x_end, FH_z.shape.at(kColumnAxis), "X");

  // The cuts node reads a complex FH_z as its magnitude and applies the Y/X fftshift itself, so
  // no full-volume abs or fftshift copy is made. The shift keeps the cut ranges in the
  // coordinates of the displayed XY image.
  //
  // Same weights as build_freq_weights: bin k is at k * df, and the mirrored FFT band is shifted
  // down by the sampling frequency.
  const double fs = s_.input_sampling_frequency_hz;
  const auto   cuts =
      spectral_cuts(FH_z, kCutsNodeName,
                    {.ranges = {s_.time_x_begin, s_.time_x_end, s_.time_y_begin, s_.time_y_end,
                                s_.time_z_begin, s_.time_z_end},
                     .mirror_z_band  = s_.time_method == TimeMethod::FFT,
                     .weight_power   = s_.moment_type == MomentType::M0   ? 0
                                       : s_.moment_type == MomentType::M1 ? 1
                                                                          : 2,
                     .fft_shift_xy   = s_.pp_fft_shift,
                     .frequency_step = static_cast<float>(fs / static_cast<double>(s_.time_window)),
                     .mirror_shift   = static_cast<float>(fs)});

  // Depth spans the whole transform output so the views map clicks to Z bins. The few DC rows
  // would saturate a min/max scaling, so the cuts are always clipped to percentiles.
  const auto to_display = [this](TDesc cut) {
    const float lower = s_.pp_pctclip ? s_.pp_pctclip_lower : kCutContrastLowerPercentile;
    const float upper = s_.pp_pctclip ? s_.pp_pctclip_upper : kCutContrastUpperPercentile;
    cut               = pct_clip(cut, {lower, upper, kFullFrameRoi});
    return processed_display_queue(convert(cut, {Target::U8, Strat::Scaled}));
  };

  // XZ: [1, Nz, Hx], depth along the rows. YZ: [1, Hy, Nz], depth along the columns so the view
  // shares its Y axis with XY.
  xz_processed_display(to_display(cuts.at(1)), {});
  yz_processed_display(to_display(cuts.at(2)), {});

  build_xy_post_processing(cuts.at(0), FH_z);
}

// -----------------------------------------------------------------------------
// Helpers definitions
// -----------------------------------------------------------------------------

namespace {

holotask::syncs::FlatfieldSettings flatfield_settings_from_cutoff_period(float cutoff_period_m,
                                                                         float dy_m, float dx_m) {
  if (cutoff_period_m <= 0.0f || dy_m <= 0.0f || dx_m <= 0.0f) {
    throw std::invalid_argument("flatfield cutoff period and image pitches must be positive");
  }

  // The UI exposes a physical cutoff period, not the Gaussian sigma. The 0.187 factor follows
  // the 50% amplitude transition convention for the Gaussian high-pass
  // H_hp(f) = 1 - exp(-2*pi^2*sigma^2*f^2), so f50 = 0.187 / sigma_px and
  // sigma_px = 0.187 * period_px. This is a convention, not a hard cutoff.
  // Axis order follows image layout: y uses dy on axis -2, x uses dx on axis -1.
  return {
      .sigma_y = kFlatfieldCutoffConstant * cutoff_period_m / dy_m,
      .sigma_x = kFlatfieldCutoffConstant * cutoff_period_m / dx_m,
  };
}

std::pair<float, float> fresnel_1fft_output_pitch(float wavelength_m, float z_m, float dy_in_m,
                                                  float dx_in_m, size_t ny, size_t nx) {
  if (wavelength_m <= 0.0f || dy_in_m <= 0.0f || dx_in_m <= 0.0f || ny == 0 || nx == 0) {
    throw std::invalid_argument(
        "Fresnel output pitch requires positive wavelength, pitch, and shape");
  }

  const float z_abs = std::abs(z_m);
  if (z_abs <= 0.0f) {
    throw std::invalid_argument("Fresnel output pitch requires non-zero propagation distance");
  }
  return {
      wavelength_m * z_abs / (static_cast<float>(ny) * dy_in_m),
      wavelength_m * z_abs / (static_cast<float>(nx) * dx_in_m),
  };
}

std::pair<float, float> post_propagation_pitch(const Settings              &settings,
                                               const holoflow::core::TDesc &desc) {
  if (settings.spacial_method == SpacialMethod::FRESNEL_DIFFRACTION) {
    const auto rank = desc.shape.size();
    return fresnel_1fft_output_pitch(settings.spacial_lambda, settings.spacial_z,
                                     settings.pixel_pitch_y, settings.pixel_pitch_x,
                                     desc.shape.at(rank - 2), desc.shape.at(rank - 1));
  }

  return {settings.pixel_pitch_y, settings.pixel_pitch_x};
}

} // namespace

} // namespace holovibes::pipeline
