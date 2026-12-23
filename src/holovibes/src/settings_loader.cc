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

#include "settings_loader.hh"

namespace holovibes::pipeline {
namespace {

using json = nlohmann::json;

[[nodiscard]] const json &child_or_empty(const json &j, const char *key) {
  static const json kEmpty = json::object();
  if (!j.is_object() || !j.contains(key) || !j.at(key).is_object()) {
    return kEmpty;
  }
  return j.at(key);
}

[[nodiscard]] int read_range_end(const json &node, int begin, int default_end) {
  constexpr int kMissingWidth = -1;
  const int     width         = val(node, "width", kMissingWidth);
  return width == kMissingWidth ? default_end : begin + width;
}

[[nodiscard]] std::string to_legacy_space_transform(SpacialMethod method) {
  switch (method) {
  case SpacialMethod::FRESNEL_DIFFRACTION:
    return "FRESNELTR";
  case SpacialMethod::ANGULAR_SPECTRUM:
    return "ANGULAR";
  case SpacialMethod::NONE:
  default:
    return "NONE";
  }
}

[[nodiscard]] SpacialMethod from_legacy_space_transform(const std::string &value) {
  if (value == "FRESNELTR") {
    return SpacialMethod::FRESNEL_DIFFRACTION;
  }
  if (value == "ANGULAR") {
    return SpacialMethod::ANGULAR_SPECTRUM;
  }
  return SpacialMethod::NONE;
}

[[nodiscard]] std::string to_legacy_time_transform(TimeMethod method) {
  switch (method) {
  case TimeMethod::PRINCIPAL_COMPONENT_ANALYSIS:
    return "PCA";
  case TimeMethod::RFFT:
    return "RFFT";
  case TimeMethod::FFT:
    return "FFT";
  case TimeMethod::NONE:
  default:
    return "NONE";
  }
}

[[nodiscard]] TimeMethod from_legacy_time_transform(const std::string &value) {
  if (value == "PCA") {
    return TimeMethod::PRINCIPAL_COMPONENT_ANALYSIS;
  }
  if (value == "RFFT" || value == "STFT") { // "STFT" kept for backward compatibility
    return TimeMethod::RFFT;
  }
  if (value == "FFT") {
    return TimeMethod::FFT;
  }
  return TimeMethod::NONE;
}

[[nodiscard]] std::string autofocus_slope_mode_name(bool use_graph_laplacian) {
  return use_graph_laplacian ? "full_pairwise" : "single_reference";
}

[[nodiscard]] bool use_graph_laplacian(const std::string &value, bool default_value) {
  if (value == "full_pairwise") {
    return true;
  }
  if (value == "single_reference") {
    return false;
  }
  return default_value;
}

void write_advanced(json &j, const Settings &s) {
  auto &advanced = j["compute_settings"]["advanced"];

  advanced["buffer_size"]["manual_queue_depths"] = s.manual_queue_depths;
  advanced["enable_f16"]                         = s.enable_f16;

  advanced["filter2d_smooth"]["low"]  = s.filter_smooth_inner;
  advanced["filter2d_smooth"]["high"] = s.filter_smooth_outer;

  advanced["nb_frames_to_record"] = s.recording_count;

  if (s.load_fps_limit.has_value()) {
    advanced["input_fps_limit"] = *s.load_fps_limit;
  }
  advanced["input_sampling_frequency_hz"] = s.input_sampling_frequency_hz;
}

void write_image_rendering(json &j, const Settings &s) {
  auto &rendering = j["compute_settings"]["image_rendering"];

  rendering["batch_size"] = s.load_batch;

  rendering["convolution"]["divide"] = s.pp_convolution_divide;
  rendering["convolution"]["type"]   = s.pp_convolution ? s.pp_convolution_path : "";

  rendering["filter2d"]["enabled"]      = s.filter_2d;
  rendering["filter2d"]["inner_radius"] = s.filter_r_inner;
  rendering["filter2d"]["outer_radius"] = s.filter_r_outer;
  rendering["filter2d"]["outer_auto"]   = s.filter_outer_auto;

  rendering["autofocus"]["enabled"]   = s.autofocus_enabled;
  rendering["autofocus"]["nb_subaps"] = s.autofocus_nb_subaps;
  rendering["autofocus"]["nb_iter"]   = s.autofocus_nb_iter;
  rendering["autofocus"]["skip_subapertures_outside_pupil"] =
      s.autofocus_skip_subapertures_outside_pupil;
  rendering["autofocus"]["slope_mode"] = autofocus_slope_mode_name(s.autofocus_use_graph_laplacian);
  rendering["autofocus"]["a4_history"]["time_window_seconds"] = s.signal_plot_time_window_seconds;

  // Legacy format expects this field even if space transformation is NONE.
  rendering["image_mode"] = "HOLOGRAM";

  rendering["lambda"]               = s.spacial_lambda;
  rendering["propagation_distance"] = s.spacial_z;

  rendering["space_transformation"]                   = to_legacy_space_transform(s.spacial_method);
  rendering["algebraic_simplification"]               = s.algebraic_simplification;
  rendering["cooperative_fusion"]                     = s.cooperative_fusion;
  rendering["angular_spectrum"]["padding"]["enabled"] = s.asp_padding_enabled;
  rendering["angular_spectrum"]["padding"]["width"]   = s.asp_padded_width;
  rendering["angular_spectrum"]["padding"]["height"]  = s.asp_padded_height;
  rendering["time_transformation"]                    = to_legacy_time_transform(s.time_method);
  rendering["time_transformation_size"]               = s.time_window;
  rendering["time_transformation_stride"]             = s.time_stride;
}

void write_view(json &j, const Settings &s) {
  auto &view = j["compute_settings"]["view"];

  view["fft_shift"]                         = s.pp_fft_shift;
  view["flatfield"]["enabled"]              = s.pp_flatfield;
  view["flatfield"]["cutoff_period_m"]      = s.pp_flatfield_cutoff_period_m;
  auto &spatial_contrast                    = view["spatial_contrast"];
  spatial_contrast["enabled"]               = s.pp_spatial_contrast;
  spatial_contrast["local_pca_enabled"]     = s.pp_local_pca;
  spatial_contrast["local_pca_width_x"]     = s.local_pca_width_x;
  spatial_contrast["local_pca_width_y"]     = s.local_pca_width_y;
  spatial_contrast["local_pca_stride_x"]    = s.local_pca_stride_x;
  spatial_contrast["local_pca_stride_y"]    = s.local_pca_stride_y;
  spatial_contrast["local_pca_rank_factor"] = s.local_pca_rank_factor;
  spatial_contrast["window_size"]           = s.pp_spatial_contrast_window_size;
  spatial_contrast["dimensions"]            = s.pp_spatial_contrast_dimensions;
  spatial_contrast["method"]                = s.pp_spatial_contrast_method == 1 ? "fft" : "kernel";
  spatial_contrast["display_max"]           = s.pp_spatial_contrast_display_max;
  spatial_contrast["invert_display"]        = s.pp_spatial_contrast_invert_display;
  spatial_contrast.erase("temporal_frames");

  view["registration"]["registration_enabled"] = s.pp_registration;
  view["registration"]["registration_zone"]    = s.pp_registration_radius;

  view["window"]["filter2d"]["contrast"]["enabled"] = s.pp_pctclip;

  view["window"]["xy"]["contrast"]["enabled"]       = s.pp_pctclip;
  view["window"]["xy"]["contrast"]["min"]           = s.pp_pctclip_lower;
  view["window"]["xy"]["contrast"]["max"]           = s.pp_pctclip_upper;
  view["window"]["xy"]["output_image_accumulation"] = s.pp_accumulation;

  view["window"]["xz"]["enabled"] = s.view_3d_cuts;
  view["window"]["yz"]["enabled"] = s.view_3d_cuts;

  view["x"]["start"] = s.time_x_begin;
  view["x"]["width"] = s.time_x_end - s.time_x_begin;

  view["y"]["start"] = s.time_y_begin;
  view["y"]["width"] = s.time_y_end - s.time_y_begin;

  view["z"]["start"] = s.time_z_begin;
  view["z"]["width"] = s.time_z_end - s.time_z_begin;
}

void write_info(json &j, const Settings &s) {
  auto &info = j["info"];

  info["pixel_pitch"]["x"] = s.pixel_pitch_x;
  info["pixel_pitch"]["y"] = s.pixel_pitch_y;
}

void write_export(json &j, const Settings &s) {
  auto &export_settings                         = j["compute_settings"]["export"];
  export_settings["motion_compensation"]        = s.recording_motion_compensation;
  export_settings["motion_compensation_radius"] = s.recording_motion_compensation_radius;
}

void read_advanced(Settings &s, const json &advanced) {
  const auto &buffer_size = child_or_empty(advanced, "buffer_size");
  const auto &smooth      = child_or_empty(advanced, "filter2d_smooth");

  if (buffer_size.contains("manual_queue_depths") &&
      buffer_size.at("manual_queue_depths").is_array() &&
      buffer_size.at("manual_queue_depths").size() == s.manual_queue_depths.size())
    s.manual_queue_depths =
        buffer_size.at("manual_queue_depths").get<std::array<int, kManualQueueDepthCount>>();

  s.filter_smooth_inner = val(smooth, "low", s.filter_smooth_inner);
  s.filter_smooth_outer = val(smooth, "high", s.filter_smooth_outer);

  s.enable_f16      = val(advanced, "enable_f16", s.enable_f16);
  s.recording_count = val(advanced, "nb_frames_to_record", s.recording_count);

  const int input_fps_limit = val(advanced, "input_fps_limit", s.load_fps_limit.value_or(0));
  s.load_fps_limit = input_fps_limit > 0 ? std::optional<int>{input_fps_limit} : std::nullopt;
  s.input_sampling_frequency_hz =
      val(advanced, "input_sampling_frequency_hz", s.input_sampling_frequency_hz);
}

void read_image_rendering(Settings &s, const json &rendering) {
  s.load_batch = val(rendering, "batch_size", s.load_batch);

  s.spacial_method    = from_legacy_space_transform(val(rendering, "space_transformation", "NONE"));
  s.spacial_lambda    = val(rendering, "lambda", s.spacial_lambda);
  s.spacial_z         = val(rendering, "propagation_distance", s.spacial_z);
  s.algebraic_simplification =
      val(rendering, "algebraic_simplification", s.algebraic_simplification);
  s.cooperative_fusion = val(rendering, "cooperative_fusion", s.cooperative_fusion);

  const auto &angular_spectrum = child_or_empty(rendering, "angular_spectrum");
  const auto &padding          = child_or_empty(angular_spectrum, "padding");
  s.asp_padding_enabled        = val(padding, "enabled", s.asp_padding_enabled);
  s.asp_padded_width           = val(padding, "width", s.asp_padded_width);
  s.asp_padded_height          = val(padding, "height", s.asp_padded_height);

  s.time_method = from_legacy_time_transform(val(rendering, "time_transformation", "NONE"));
  s.time_window = val(rendering, "time_transformation_size", s.time_window);
  s.time_stride = val(rendering, "time_transformation_stride", s.time_stride);

  const auto &filter2d = child_or_empty(rendering, "filter2d");
  s.filter_2d          = val(filter2d, "enabled", s.filter_2d);
  s.filter_r_inner     = val(filter2d, "inner_radius", s.filter_r_inner);
  if (filter2d.contains("outer_radius")) {
    s.filter_r_outer    = val(filter2d, "outer_radius", s.filter_r_outer);
    s.filter_outer_auto = val(filter2d, "outer_auto", s.filter_r_outer == kLegacyFilterOuterRadius);
  }

  const auto &autofocus                       = child_or_empty(rendering, "autofocus");
  s.autofocus_enabled                         = val(autofocus, "enabled", s.autofocus_enabled);
  s.autofocus_nb_subaps                       = val(autofocus, "nb_subaps", s.autofocus_nb_subaps);
  s.autofocus_nb_iter                         = val(autofocus, "nb_iter", s.autofocus_nb_iter);
  s.autofocus_skip_subapertures_outside_pupil = val(autofocus, "skip_subapertures_outside_pupil",
                                                    s.autofocus_skip_subapertures_outside_pupil);
  s.autofocus_use_graph_laplacian             = use_graph_laplacian(
      val(autofocus, "slope_mode", autofocus_slope_mode_name(s.autofocus_use_graph_laplacian)),
      s.autofocus_use_graph_laplacian);
  const auto &a4_history = child_or_empty(autofocus, "a4_history");
  s.signal_plot_time_window_seconds =
      val(a4_history, "time_window_seconds", s.signal_plot_time_window_seconds);

  const auto &convolution = child_or_empty(rendering, "convolution");
  s.pp_convolution_path   = val(convolution, "type", s.pp_convolution_path);
  s.pp_convolution        = !s.pp_convolution_path.empty();
  s.pp_convolution_divide = val(convolution, "divide", s.pp_convolution_divide);
}

void read_view_ranges(Settings &s, const json &view) {
  const auto &x = child_or_empty(view, "x");
  const auto &y = child_or_empty(view, "y");
  const auto &z = child_or_empty(view, "z");

  s.time_x_begin = val(x, "start", s.time_x_begin);
  s.time_y_begin = val(y, "start", s.time_y_begin);
  s.time_z_begin = val(z, "start", s.time_z_begin);

  s.time_x_end = read_range_end(x, s.time_x_begin, s.time_x_end);
  s.time_y_end = read_range_end(y, s.time_y_begin, s.time_y_end);
  s.time_z_end = read_range_end(z, s.time_z_begin, s.time_z_end);
}

void read_view(Settings &s, const json &view) {
  s.pp_fft_shift        = val(view, "fft_shift", s.pp_fft_shift);
  const auto &flatfield = child_or_empty(view, "flatfield");
  s.pp_flatfield        = val(flatfield, "enabled", s.pp_flatfield);
  s.pp_flatfield_cutoff_period_m =
      val(flatfield, "cutoff_period_m", s.pp_flatfield_cutoff_period_m);
  const auto &spatial_contrast = child_or_empty(view, "spatial_contrast");
  s.pp_spatial_contrast        = val(spatial_contrast, "enabled", s.pp_spatial_contrast);
  // Old configurations may contain both modes; only the former Holovibe mode survives.
  s.pp_local_pca       = spatial_contrast.contains("holovibe_local_pca_enabled")
                             ? val(spatial_contrast, "holovibe_local_pca_enabled", false)
                             : val(spatial_contrast, "local_pca_enabled", s.pp_local_pca);
  s.local_pca_width_x  = val(spatial_contrast, "local_pca_width_x",
                             val(spatial_contrast, "holovibe_pca_width_x", s.local_pca_width_x));
  s.local_pca_width_y  = val(spatial_contrast, "local_pca_width_y",
                             val(spatial_contrast, "holovibe_pca_width_y", s.local_pca_width_y));
  s.local_pca_stride_x = val(spatial_contrast, "local_pca_stride_x",
                             val(spatial_contrast, "holovibe_pca_stride_x", s.local_pca_stride_x));
  s.local_pca_stride_y = val(spatial_contrast, "local_pca_stride_y",
                             val(spatial_contrast, "holovibe_pca_stride_y", s.local_pca_stride_y));
  s.local_pca_rank_factor =
      val(spatial_contrast, "local_pca_rank_factor",
          val(spatial_contrast, "holovibe_pca_rank_factor", s.local_pca_rank_factor));
  s.pp_spatial_contrast_window_size =
      val(spatial_contrast, "window_size", s.pp_spatial_contrast_window_size);
  s.pp_spatial_contrast_dimensions =
      val(spatial_contrast, "dimensions", s.pp_spatial_contrast_dimensions);
  const auto method            = val(spatial_contrast, "method", std::string{"kernel"});
  s.pp_spatial_contrast_method = method == "fft" ? 1 : method == "kernel" ? 0 : -1;
  s.pp_spatial_contrast_display_max =
      val(spatial_contrast, "display_max", s.pp_spatial_contrast_display_max);
  s.pp_spatial_contrast_invert_display =
      val(spatial_contrast, "invert_display", s.pp_spatial_contrast_invert_display);

  const auto &window = child_or_empty(view, "window");
  const auto &xy     = child_or_empty(window, "xy");
  const auto &xz     = child_or_empty(window, "xz");
  const auto &yz     = child_or_empty(window, "yz");

  s.view_3d_cuts = val(xz, "enabled", s.view_3d_cuts) || val(yz, "enabled", s.view_3d_cuts);

  s.pp_accumulation = val(xy, "output_image_accumulation", s.pp_accumulation);

  const auto &contrast = child_or_empty(xy, "contrast");
  s.pp_pctclip         = val(contrast, "enabled", s.pp_pctclip);
  s.pp_pctclip_lower   = val(contrast, "min", s.pp_pctclip_lower);
  s.pp_pctclip_upper   = val(contrast, "max", s.pp_pctclip_upper);

  const auto &registration = child_or_empty(view, "registration");
  s.pp_registration        = val(registration, "registration_enabled", s.pp_registration);
  s.pp_registration_radius = val(registration, "registration_zone", s.pp_registration_radius);

  const auto &reticle = child_or_empty(view, "reticle");
  s.pp_pctclip_radius = val(reticle, "scale", s.pp_pctclip_radius);

  read_view_ranges(s, view);
}

void read_info(Settings &s, const json &info) {
  if (auto pitch = read_pixel_pitch(info)) {
    s.pixel_pitch_x = pitch->first;
    s.pixel_pitch_y = pitch->second;
  }
}

void read_export(Settings &s, const json &export_settings) {
  s.recording_motion_compensation =
      val(export_settings, "motion_compensation", s.recording_motion_compensation);
  s.recording_motion_compensation_radius =
      val(export_settings, "motion_compensation_radius", s.recording_motion_compensation_radius);
}

} // namespace

std::optional<std::pair<float, float>> read_pixel_pitch(const nlohmann::json &info) {
  const auto it = info.find("pixel_pitch");
  if (it == info.end())
    return std::nullopt;
  const auto &pitch = *it;
  const float x = pitch.is_number() ? pitch.get<float>() : val(pitch, "x", val(pitch, "y", 0.f));
  const float y = val(pitch, "y", x);
  if (!(x > 0.f && y > 0.f))
    return std::nullopt;
  return std::pair{x, y};
}

nlohmann::json settings_to_old_json(const Settings &settings) {
  json j = json::object();

  write_advanced(j, settings);
  write_image_rendering(j, settings);
  write_view(j, settings);
  write_info(j, settings);
  write_export(j, settings);

  return j;
}

Settings old_json_to_settings(const nlohmann::json &j, const Settings &default_settings) {
  Settings settings = default_settings;

  const auto &compute         = child_or_empty(j, "compute_settings");
  const auto &advanced        = child_or_empty(compute, "advanced");
  const auto &rendering       = child_or_empty(compute, "image_rendering");
  const auto &view            = child_or_empty(compute, "view");
  const auto &info            = child_or_empty(j, "info");
  const auto &export_settings = child_or_empty(compute, "export");

  read_advanced(settings, advanced);
  read_image_rendering(settings, rendering);
  read_view(settings, view);
  read_info(settings, info);
  read_export(settings, export_settings);

  return settings;
}

} // namespace holovibes::pipeline
