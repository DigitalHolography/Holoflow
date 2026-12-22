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

#include "graph_builder_tasks.hh"

#include "bug.hh"

namespace holovibes::pipeline {

#define DEFINE_SOURCE_SYNC_NODE(fn_name, node_name_str, kind_str, SettingsType)                    \
  GraphBuilderTasks::TDesc GraphBuilderTasks::fn_name(SettingsType s) {                            \
    return std::move(make_source_sync_node(node_name_str, kind_str, kind_str, s).at(0));           \
  }

#define DEFINE_UNARY_SYNC_NODE(fn_name, node_name_str, kind_str, SettingsType)                     \
  GraphBuilderTasks::TDesc GraphBuilderTasks::fn_name(const TDesc &X, SettingsType s) {            \
    return std::move(make_unary_sync_node(node_name_str, kind_str, kind_str, X, s).at(0));         \
  }

#define DEFINE_SINK_SYNC_NODE(fn_name, node_name_str, kind_str, SettingsType)                      \
  void GraphBuilderTasks::fn_name(const TDesc &X, SettingsType s) {                                \
    make_unary_sync_node(node_name_str, kind_str, kind_str, X, s);                                 \
  }

#define DEFINE_NARY_SYNC_NODE(fn_name, node_name_str, kind_str, SettingsType)                      \
  GraphBuilderTasks::TDesc GraphBuilderTasks::fn_name(std::span<const TDesc> Xs, SettingsType s) { \
    return std::move(make_nary_sync_node(node_name_str, kind_str, kind_str, Xs, s).at(0));         \
  }

#define DEFINE_UNARY_ASYNC_NODE(fn_name, node_name_str, kind_str, SettingsType)                    \
  GraphBuilderTasks::TDesc GraphBuilderTasks::fn_name(const TDesc &X, SettingsType s) {            \
    return std::move(make_unary_async_node(node_name_str, kind_str, kind_str, X, s).at(0));        \
  }

#define DEFINE_SINK_ASYNC_NODE(fn_name, node_name_str, kind_str, SettingsType)                     \
  void GraphBuilderTasks::fn_name(const TDesc &X, SettingsType s) {                                \
    make_unary_async_node(node_name_str, kind_str, kind_str, X, s);                                \
  }

// clang-format off
DEFINE_SOURCE_SYNC_NODE(holofile_read,                          "source",                              "Holofile",                        holotask::sources::HolofileSettings)
DEFINE_SOURCE_SYNC_NODE(empty,                                  "empty",                               "Empty",                           holonp::EmptySettings)
DEFINE_SOURCE_SYNC_NODE(zeros,                                  "zeros",                               "Zeros",                           holonp::ZerosSettings)
DEFINE_SOURCE_SYNC_NODE(asarray,                                "asarray",                             "AsArray",                         holonp::AsArraySettings)
DEFINE_SOURCE_SYNC_NODE(arange,                                 "arange",                              "Arange",                          holonp::ArangeSettings)
DEFINE_UNARY_SYNC_NODE (ascontiguousarray,                      "ascontiguousarray",                   "AsContiguousArray",               holonp::AsContiguousArraySettings)
DEFINE_UNARY_SYNC_NODE (copy,                                   "copy",                                "Copy",                            holonp::CopySettings)
DEFINE_SOURCE_SYNC_NODE(camera,                                 "source",                              "Camera",                          holotask::sources::CameraSettings)
DEFINE_UNARY_SYNC_NODE (fresnel_qin,                            "fresnel_qin",                         "FresnelQin",                      holotask::sources::FresnelQinSettings)
DEFINE_UNARY_SYNC_NODE (fresnel_qout,                           "fresnel_qout",                        "FresnelQout",                     holotask::sources::FresnelQoutSettings)
DEFINE_UNARY_SYNC_NODE (short_time_fresnel_diffraction,         "short_time_fresnel_diffraction",      "ShortTimeFresnelDiffraction",      holotask::syncs::ShortTimeFresnelDiffractionSettings)
DEFINE_UNARY_SYNC_NODE (unfold2d,                               "unfold2d",                            "Unfold2D",                         holotask::syncs::Unfold2DSettings)
DEFINE_UNARY_SYNC_NODE (memcpy,                                 "memcpy",                              "Memcpy",                          holotask::syncs::MemcpySettings)
DEFINE_UNARY_SYNC_NODE (convert,                                "conversion",                          "Conversion",                      holotask::syncs::ConversionSettings)
DEFINE_UNARY_SYNC_NODE (pca,                                    "pca",                                 "Pca",                             holotask::syncs::PcaSettings)
DEFINE_UNARY_SYNC_NODE (flatfield,                              "flatfield",                           "Flatfield",                       holotask::syncs::FlatfieldSettings)
DEFINE_UNARY_SYNC_NODE (filter_2d,                              "filter_2d",                           "Filter2D",                        holotask::syncs::Filter2DSettings)
DEFINE_UNARY_SYNC_NODE (spatial_contrast,                       "spatial_contrast",                    "SpatialContrast",                 holotask::syncs::SpatialContrastSettings)
DEFINE_UNARY_SYNC_NODE (local_pca,                     "local_pca",                  "LocalPca",                holotask::syncs::LocalPcaSettings)
DEFINE_UNARY_SYNC_NODE (fresnel_diffraction,                    "fresnel_diffraction",                 "FresnelDiffraction",              holotask::syncs::FresnelDiffractionSettings)
DEFINE_UNARY_SYNC_NODE (angular_spectrum,                       "angular_spectrum",                    "AngularSpectrum",                 holotask::syncs::AngularSpectrumSettings)
DEFINE_UNARY_SYNC_NODE (cuda_stream_synchronize,                "cuda_stream_synchronize",             "CudaStreamSynchronize",           holotask::syncs::CudaStreamSynchronizeSettings)
DEFINE_UNARY_SYNC_NODE (causal_slide_avg,                       "causal_slide_avg",                     "CausalSlidingAverage",             holotask::syncs::CausalSlidingAverageSettings)
DEFINE_UNARY_SYNC_NODE (reshape,                                "reshape",                             "Reshape",                         holonp::ReshapeSettings)
DEFINE_UNARY_SYNC_NODE (convolution,                            "convolution",                         "Convolution",                     holotask::syncs::ConvolutionSettings)
DEFINE_UNARY_SYNC_NODE (pct_clip,                               "pct_clip",                            "PctClip",                         holotask::syncs::PctClipSettings)
DEFINE_UNARY_SYNC_NODE (registration,                           "registration",                        "Registration",                    holotask::syncs::RegistrationSettings)
DEFINE_UNARY_SYNC_NODE (resize,                                  "resize",                              "Resize",                           holotask::syncs::ResizeSettings)
DEFINE_UNARY_SYNC_NODE (wrap2pi,                                "wrap2pi",                             "Wrap2Pi",                         holotask::syncs::Wrap2PiSettings)
DEFINE_UNARY_SYNC_NODE (zernike_from_slopes,                    "zernike_from_slopes",                 "ZernikeFromSlopes",               holotask::syncs::ZernikeFromSlopesSettings)
DEFINE_UNARY_SYNC_NODE (zernike_phase,                          "zernike_phase",                       "ZernikePhase",                    holotask::syncs::ZernikePhaseSettings)
DEFINE_SINK_ASYNC_NODE (zernike_defocus_z_prop,                 "zernike_defocus_z_prop",              "ZernikeDefocusZProp",             holotask::syncs::ZernikeDefocusZPropSettings)
DEFINE_UNARY_SYNC_NODE(square, "square", "Square", holonp::SquareSettings)
DEFINE_UNARY_SYNC_NODE(sum, "sum", "Sum", holonp::SumSettings)
DEFINE_UNARY_SYNC_NODE(std, "std", "Std", holonp::StdSettings)
DEFINE_UNARY_SYNC_NODE(var, "var", "Var", holonp::VarSettings)
DEFINE_UNARY_SYNC_NODE(argmin, "argmin", "Argmin", holonp::ArgminSettings)
DEFINE_UNARY_SYNC_NODE(argmax, "argmax", "Argmax", holonp::ArgmaxSettings)
DEFINE_UNARY_SYNC_NODE(sqrt, "sqrt", "Sqrt", holonp::SqrtSettings)
DEFINE_UNARY_SYNC_NODE(real, "real", "Real", holonp::RealSettings)
DEFINE_UNARY_SYNC_NODE(imag, "imag", "Imag", holonp::ImagSettings)
DEFINE_UNARY_SYNC_NODE(angle, "angle", "Angle", holonp::AngleSettings)
DEFINE_UNARY_SYNC_NODE(log, "log", "Log", holonp::LogSettings)
DEFINE_UNARY_SYNC_NODE(isfinite, "isfinite", "Isfinite", holonp::IsfiniteSettings)
DEFINE_UNARY_SYNC_NODE(clip, "clip", "Clip", holonp::ClipSettings)
DEFINE_SINK_SYNC_NODE(xy_raw_display, "xy_raw_display", "DisplayTensorXYRaw",
                      tasks::sinks::DisplayTensorSettings)
DEFINE_SINK_SYNC_NODE(xy_processed_display, "xy_processed_display", "DisplayTensorXY",
                      tasks::sinks::DisplayTensorSettings)
DEFINE_SINK_SYNC_NODE(xz_processed_display, "xz_processed_display", "DisplayTensorXZ",
                      tasks::sinks::DisplayTensorSettings)
DEFINE_SINK_SYNC_NODE(yz_processed_display, "yz_processed_display", "DisplayTensorYZ",
                      tasks::sinks::DisplayTensorSettings)
DEFINE_SINK_SYNC_NODE(shack_hartmann_display, "shack_hartmann_display",
                      "DisplayTensorShackHartmann", tasks::sinks::DisplayTensorSettings)
DEFINE_SINK_SYNC_NODE(shack_hartmann_xcorr_display, "shack_hartmann_xcorr_display",
                      "DisplayTensorShackHartmannXcorr", tasks::sinks::DisplayTensorSettings)
DEFINE_SINK_SYNC_NODE(registration_xcorr_display, "registration_xcorr_display",
                      "DisplayTensorRegistrationXcorr", tasks::sinks::DisplayTensorSettings)
DEFINE_SINK_SYNC_NODE(zernike_phase_display, "zernike_phase_display", "DisplayTensorZernikePhase",
                      tasks::sinks::DisplayTensorSettings)
DEFINE_SINK_SYNC_NODE(zernike_coefficients_display, "zernike_coefficients_display",
                      "DisplayZernikeCoefficients",
                      tasks::sinks::DisplayZernikeCoefficientsSettings)
DEFINE_SINK_SYNC_NODE(zernike_history_display, "zernike_history_display", "DisplaySignalHistory",
                      tasks::sinks::DisplaySignalHistorySettings)

DEFINE_NARY_SYNC_NODE(concatenate, "concatenate", "Concatenate", holonp::ConcatenateSettings)
DEFINE_NARY_SYNC_NODE(maximum, "maximum", "Maximum", holonp::MaximumSettings)
DEFINE_NARY_SYNC_NODE(minimum, "minimum", "Minimum", holonp::MinimumSettings)
DEFINE_UNARY_SYNC_NODE(transpose, "transpose", "Transpose", holonp::TransposeSettings)
DEFINE_UNARY_SYNC_NODE(conj, "conj", "Conj", holonp::ConjSettings)
DEFINE_UNARY_SYNC_NODE(rfft, "rfft", "RFFT", holonp::RFFTSettings)
DEFINE_UNARY_SYNC_NODE(irfft, "irfft", "IRFFT", holonp::IRFFTSettings)
DEFINE_UNARY_SYNC_NODE(rfft2, "rfft2", "RFFT2", holonp::RFFT2Settings)
DEFINE_UNARY_SYNC_NODE(irfft2, "irfft2", "IRFFT2", holonp::IRFFT2Settings)
DEFINE_UNARY_SYNC_NODE(slice, "slice", "Slice", holonp::SliceSettings)
DEFINE_UNARY_SYNC_NODE(fft, "fft", "FFT", holonp::FFTSettings)
DEFINE_UNARY_SYNC_NODE(ifft, "ifft", "IFFT", holonp::FFTSettings)
DEFINE_UNARY_SYNC_NODE(fft2, "fft2", "FFT2", holonp::FFT2Settings)
DEFINE_UNARY_SYNC_NODE(ifft2, "ifft2", "IFFT2", holonp::FFT2Settings)
DEFINE_UNARY_SYNC_NODE(fftshift, "fftshift", "FFTShiftNp", holonp::FFTShiftSettings)
DEFINE_UNARY_SYNC_NODE(ifftshift, "ifftshift", "IFFTShiftNp", holonp::FFTShiftSettings)
DEFINE_UNARY_SYNC_NODE(abs, "abs", "Abs", holonp::AbsSettings)
DEFINE_UNARY_SYNC_NODE(exp, "exp", "Exp", holonp::ExpSettings)
DEFINE_UNARY_SYNC_NODE(mean, "mean", "Mean", holonp::MeanSettings)
DEFINE_UNARY_SYNC_NODE(mean_abs, "mean_abs", "MeanAbs", holotask::syncs::MeanAbsSettings)
DEFINE_UNARY_SYNC_NODE(min, "min", "Min", holonp::MinSettings)
DEFINE_UNARY_SYNC_NODE(max, "max", "Max", holonp::MaxSettings)
DEFINE_UNARY_SYNC_NODE(median, "median", "Median", holonp::MedianSettings)
DEFINE_UNARY_SYNC_NODE(quantile, "quantile", "Quantile", holonp::QuantileSettings)
DEFINE_UNARY_SYNC_NODE(percentile, "percentile", "Percentile", holonp::PercentileSettings)
DEFINE_UNARY_SYNC_NODE(normalize, "normalize", "Normalize", holotask::syncs::NormalizeSettings)
DEFINE_UNARY_ASYNC_NODE(batched_queue, "batch_queue", "BatchQueue",
                        holotask::asyncs::BatchQueueSettings)
DEFINE_UNARY_ASYNC_NODE(temporal_window, "temporal_window", "TemporalWindow",
                        holotask::asyncs::TemporalWindowSettings)
DEFINE_UNARY_ASYNC_NODE(slide_avg, "slide_avg", "SlidingAverage",
                        holotask::asyncs::SlidingAverageSettings)
std::vector<GraphBuilderTasks::TDesc> GraphBuilderTasks::histogram(const TDesc              &X,
                                                                   holonp::HistogramSettings s) {
  return make_unary_sync_node("histogram", "Histogram", "Histogram", X, s);
}

std::vector<GraphBuilderTasks::TDesc>
GraphBuilderTasks::pca_decomposition_queue(const TDesc                                    &X,
                                           holotask::asyncs::PcaDecompositionQueueSettings s) {
  return make_unary_async_node("pca_decomposition_queue", "PcaDecompositionQueue",
                               "PcaDecompositionQueue", X, s);
}

GraphBuilderTasks::TDesc GraphBuilderTasks::pca_projection(const TDesc &X,
                                                           const TDesc &Eigenvectors,
                                                           holotask::syncs::PcaSettings s) {
  const std::array<TDesc, 2> inputs{X, Eigenvectors};
  return std::move(make_nary_sync_node("pca_projection", "PcaProjection", "PcaProjection",
                                       std::span<const TDesc>{inputs}, s)
                       .at(0));
}

std::vector<GraphBuilderTasks::TDesc>
GraphBuilderTasks::dual_reader_batch_queue(const TDesc                                   &X,
                                           holotask::asyncs::DualReaderBatchQueueSettings s) {
  return make_unary_async_node("dual_reader_batch_queue", "DualReaderBatchQueue",
                               "DualReaderBatchQueue", X, s);
}

GraphBuilderTasks::TDesc GraphBuilderTasks::slide_avg(const TDesc &X, const TDesc &Valid,
                                                      holotask::asyncs::SlidingAverageSettings s) {
  const std::array<TDesc, 2> inputs{X, Valid};
  return std::move(make_nary_async_node("slide_avg", "SlidingAverage", "SlidingAverage",
                                        std::span<const TDesc>{inputs}, s)
                       .at(0));
}

std::vector<GraphBuilderTasks::TDesc>
GraphBuilderTasks::registration_for_export(const TDesc &X,
                                           holotask::syncs::RegistrationSettings s) {
  // Registration receives recording lifecycle events from Manager using this stable node id.
  // The generic tracer appends a unique suffix to node names, which would make those events
  // address a non-existent node (and leave the registration task permanently inactive).
  HOLOVIBES_CHECK(X.producer.has_value());
  HOLOVIBES_CHECK(reg_.is_sync_registered("ExportRegistration"));

  constexpr std::string_view node_name = "registration";
  holoflow::core::NodeSpec node_spec{
      .name = std::string{node_name}, .kind = "ExportRegistration", .settings = nlohmann::json(s),
      .debug = true};
  auto v = boost::add_vertex(node_spec, g_);
  boost::add_edge(X.producer->vertex, v, {X.producer->out_idx, 0}, g_);

  const auto &factory = reg_.get_sync("ExportRegistration");
  const auto core_inputs = to_core_descs(std::span{&X, 1});
  const auto infer = factory.infer(core_inputs, nlohmann::json(s));
  return wrap_infer_outputs(node_name, v, infer);
}

std::vector<GraphBuilderTasks::TDesc>
GraphBuilderTasks::registration_outputs(const TDesc &X,
                                       holotask::syncs::RegistrationSettings s) {
  return make_unary_sync_node("registration", "Registration", "Registration", X, s);
}

std::vector<GraphBuilderTasks::TDesc>
GraphBuilderTasks::shack_hartmann_slopes(const TDesc                                &X,
                                         holotask::syncs::ShackHartmannSlopeSettings s) {
  return make_unary_sync_node("shack_hartmann_slopes", "ShackHartmannSlopes", "ShackHartmannSlopes",
                              X, s);
}

GraphBuilderTasks::TDesc GraphBuilderTasks::multiply(const TDesc &A, const TDesc &B,
                                                     holonp::MultiplySettings s) {
  std::array<TDesc, 2> inputs{A, B};
  return std::move(
      make_nary_sync_node("multiply", "Multiply", "Multiply", std::span<const TDesc>{inputs}, s)
          .at(0));
}

GraphBuilderTasks::TDesc GraphBuilderTasks::diff(const TDesc &X, holonp::DiffSettings s) {
  return std::move(make_unary_sync_node("diff", "Diff", "Diff", X, s).at(0));
}

std::vector<GraphBuilderTasks::TDesc> GraphBuilderTasks::gradient(const TDesc             &X,
                                                                  holonp::GradientSettings s) {
  return make_unary_sync_node("gradient", "Gradient", "Gradient", X, s);
}

std::vector<GraphBuilderTasks::TDesc> GraphBuilderTasks::svd(const TDesc        &X,
                                                             holonp::SVDSettings s) {
  return make_unary_sync_node("svd", "SVD", "SVD", X, s);
}

GraphBuilderTasks::TDesc GraphBuilderTasks::pinv(const TDesc &X, holonp::PinvSettings s) {
  return std::move(make_unary_sync_node("pinv", "Pinv", "Pinv", X, s).at(0));
}

std::vector<GraphBuilderTasks::TDesc> GraphBuilderTasks::lstsq(const TDesc &A, const TDesc &B,
                                                               holonp::LstsqSettings s) {
  std::array<TDesc, 2> inputs{A, B};
  return make_nary_sync_node("lstsq", "Lstsq", "Lstsq", std::span<const TDesc>{inputs}, s);
}

GraphBuilderTasks::TDesc GraphBuilderTasks::convolve(const TDesc &A, const TDesc &B,
                                                     holonp::ConvolveSettings s) {
  std::array<TDesc, 2> inputs{A, B};
  return std::move(
      make_nary_sync_node("convolve", "Convolve", "Convolve", std::span<const TDesc>{inputs}, s)
          .at(0));
}

GraphBuilderTasks::TDesc GraphBuilderTasks::correlate(const TDesc &A, const TDesc &B,
                                                      holonp::CorrelateSettings s) {
  std::array<TDesc, 2> inputs{A, B};
  return std::move(
      make_nary_sync_node("correlate", "Correlate", "Correlate", std::span<const TDesc>{inputs}, s)
          .at(0));
}

GraphBuilderTasks::TDesc GraphBuilderTasks::matmul(const TDesc &A, const TDesc &B,
                                                   holonp::MatmulSettings s) {
  std::array<TDesc, 2> inputs{A, B};
  return std::move(
      make_nary_sync_node("matmul", "Matmul", "Matmul", std::span<const TDesc>{inputs}, s).at(0));
}

GraphBuilderTasks::TDesc GraphBuilderTasks::norm(const TDesc &X, holonp::NormSettings s) {
  return std::move(make_unary_sync_node("norm", "Norm", "Norm", X, s).at(0));
}

std::vector<GraphBuilderTasks::TDesc> GraphBuilderTasks::meshgrid(std::span<const TDesc>   Xs,
                                                                  holonp::MeshgridSettings s) {
  return make_nary_sync_node("meshgrid", "Meshgrid", "Meshgrid", Xs, s);
}

std::vector<GraphBuilderTasks::TDesc>
GraphBuilderTasks::spectral_cuts(const TDesc &X, std::string_view node_name,
                                 holotask::syncs::SpectralCutsSettings s) {
  // Fixed node name, without the unique suffix, so the Manager can send it events.
  constexpr auto kind = "SpectralCuts";
  HOLOVIBES_CHECK(X.producer.has_value());
  HOLOVIBES_CHECK(reg_.is_sync_registered(kind));

  holoflow::core::NodeSpec node_spec{
      .name     = std::string{node_name},
      .kind     = kind,
      .settings = nlohmann::json(s),
      .debug    = false,
  };
  auto v = boost::add_vertex(node_spec, g_);
  boost::add_edge(X.producer->vertex, v, {X.producer->out_idx, 0}, g_);

  auto      &factory     = reg_.get_sync(kind);
  const auto core_inputs = to_core_descs(std::span{&X, 1});
  const auto infer       = infer_node(v, std::span{&X, 1},
                                      [&] { return factory.infer(core_inputs, nlohmann::json(s)); });
  return wrap_infer_outputs(node_name, v, infer);
}

GraphBuilderTasks::TDesc
GraphBuilderTasks::cross_correlation2(const TDesc &Moving, const TDesc &Reference,
                                      holotask::syncs::CrossCorrelation2Settings s) {
  std::array<TDesc, 2> inputs{Moving, Reference};
  return std::move(make_nary_sync_node("cross_correlation2", "CrossCorrelation2",
                                       "CrossCorrelation2", std::span<const TDesc>{inputs}, s)
                       .at(0));
}

GraphBuilderTasks::TDesc GraphBuilderTasks::add(const TDesc &A, const TDesc &B,
                                                holonp::AddSettings s) {
  std::array<TDesc, 2> inputs{A, B};
  return std::move(
      make_nary_sync_node("add", "Add", "Add", std::span<const TDesc>{inputs}, s).at(0));
}

GraphBuilderTasks::TDesc GraphBuilderTasks::divide(const TDesc &A, const TDesc &B,
                                                   holonp::DivideSettings s) {
  std::array<TDesc, 2> inputs{A, B};
  return std::move(
      make_nary_sync_node("divide", "Divide", "Divide", std::span<const TDesc>{inputs}, s).at(0));
}

GraphBuilderTasks::TDesc GraphBuilderTasks::subtract(const TDesc &A, const TDesc &B,
                                                     holonp::SubtractSettings s) {
  std::array<TDesc, 2> inputs{A, B};
  return std::move(
      make_nary_sync_node("subtract", "Subtract", "Subtract", std::span<const TDesc>{inputs}, s)
          .at(0));
}

GraphBuilderTasks::TDesc GraphBuilderTasks::correct_phase(const TDesc &X, const TDesc &PhaseMask,
                                                          holotask::syncs::CorrectPhaseSettings s) {
  std::array<TDesc, 2> inputs{X, PhaseMask};
  return std::move(make_nary_sync_node("correct_phase", "CorrectPhase", "CorrectPhase",
                                       std::span<const TDesc>{inputs}, s)
                       .at(0));
}

GraphBuilderTasks::TDesc GraphBuilderTasks::equal(const TDesc &A, const TDesc &B,
                                                  holonp::EqualSettings s) {
  std::array<TDesc, 2> inputs{A, B};
  return std::move(
      make_nary_sync_node("equal", "Equal", "Equal", std::span<const TDesc>{inputs}, s).at(0));
}

GraphBuilderTasks::TDesc GraphBuilderTasks::where(const TDesc &Cond, const TDesc &X, const TDesc &Y,
                                                  holonp::WhereSettings s) {
  std::array<TDesc, 3> inputs{Cond, X, Y};
  return std::move(
      make_nary_sync_node("where", "Where", "Where", std::span<const TDesc>{inputs}, s).at(0));
}

void GraphBuilderTasks::holofile_write(const TDesc &X, holotask::sinks::HolofileSettings s) {
  auto node_name = "record";
  auto kind      = "HolofileWriter";
  auto reg_key   = "HolofileWriter";
  auto debug     = false;

  HOLOVIBES_CHECK(X.producer.has_value());
  HOLOVIBES_CHECK(reg_.is_sync_registered(std::string{reg_key}));

  holoflow::core::NodeSpec node_spec{
      .name     = std::string{node_name},
      .kind     = std::string{kind},
      .settings = nlohmann::json(s),
      .debug    = debug,
  };

  auto v = boost::add_vertex(node_spec, g_);
  boost::add_edge(X.producer->vertex, v, {X.producer->out_idx, 0}, g_);

  auto      &factory     = reg_.get_sync(std::string{reg_key});
  const auto core_inputs = to_core_descs(std::span{&X, 1});
  (void)infer_node(v, std::span{&X, 1},
                   [&] { return factory.checked_infer(reg_key, core_inputs, nlohmann::json(s)); });
}

void GraphBuilderTasks::npyfile_write(const TDesc &X, holotask::sinks::NpyfileSettings s) {
  constexpr auto node_name = "record";
  constexpr auto node_kind = "NpyfileWriter";
  HOLOVIBES_CHECK(X.producer.has_value());
  HOLOVIBES_CHECK(reg_.is_sync_registered(node_kind));

  holoflow::core::NodeSpec node_spec{
      .name     = node_name,
      .kind     = node_kind,
      .settings = nlohmann::json(s),
      .debug    = false,
  };
  auto v = boost::add_vertex(node_spec, g_);
  boost::add_edge(X.producer->vertex, v, {X.producer->out_idx, 0}, g_);

  const auto &factory = reg_.get_sync(node_kind);
  const auto  inputs  = to_core_descs(std::span{&X, 1});
  (void)factory.checked_infer(node_kind, inputs, nlohmann::json(s));
}

void GraphBuilderTasks::ffmpeg_write(const TDesc &X, holotask::sinks::FfmpegSettings s) {
  constexpr auto node_name = "record";
  constexpr auto node_kind = "FfmpegWriter";
  HOLOVIBES_CHECK(X.producer.has_value());
  HOLOVIBES_CHECK(reg_.is_sync_registered(node_kind));

  holoflow::core::NodeSpec node_spec{
      .name     = node_name,
      .kind     = node_kind,
      .settings = nlohmann::json(s),
      .debug    = false,
  };
  auto v = boost::add_vertex(node_spec, g_);
  boost::add_edge(X.producer->vertex, v, {X.producer->out_idx, 0}, g_);

  const auto &factory = reg_.get_sync(node_kind);
  const auto  inputs  = to_core_descs(std::span{&X, 1});
  (void)factory.checked_infer(node_kind, inputs, nlohmann::json(s));
}

void GraphBuilderTasks::average_image_write(std::span<const TDesc> inputs,
                                            tasks::sinks::AverageImageSettings settings) {
  constexpr auto node_kind = "AverageImageWriter";
  HOLOVIBES_CHECK(reg_.is_sync_registered(node_kind));
  const holoflow::core::NodeSpec spec{
      .name = "record", .kind = node_kind, .settings = nlohmann::json(settings), .debug = false};
  const auto v = boost::add_vertex(spec, g_);
  for (size_t port = 0; port < inputs.size(); ++port) {
    const auto &producer = inputs[port].producer.value();
    boost::add_edge(producer.vertex, v, {producer.out_idx, static_cast<int>(port)}, g_);
  }
  const auto core_inputs = to_core_descs(inputs);
  (void)infer_node(v, inputs, [&] { return reg_.get_sync(node_kind).infer(core_inputs, spec.settings); });
}

} // namespace holovibes::pipeline
