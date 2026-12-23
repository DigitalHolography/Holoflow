// Copyright 2026 Digital Holography Foundation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

#include <QApplication>
#include <QImage>
#include <QStandardPaths>
#include <QTemporaryDir>
#include <QToolButton>
#include <chrono>
#include <complex>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <thread>

#include "holofile/holofile.hh"
#include "holoflow/core/tensor_transport.hh"
#include "holoflow/runtime/compiler.hh"
#include "holoflow/runtime/diagnostics.hh"
#include "holoflow/runtime/graph_exec.hh"
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>

#include <stdexcept>
#include <vector>

#include "graph_builder_fakes.hh"
#include "holoflow/runtime/probes.hh"
#include "numpy/detail/decision.hh"
#include "pipeline/array_compiler.hh"
#include "pipeline/camera_frame.hh"
#include "pipeline/graph_builder.hh"
#include "pipeline/graph_builder_tasks.hh"
#include "pipeline/processing/filter2d.hh"
#include "pipeline/processing/fresnel.hh"
#include "numpy/detail/u8_product.hh"
#include "pipeline/settings.hh"

#include "pipeline/manager.hh"
#include "pipeline/preview_latency.hh"
#include "ui/graph_visualizer_widget.hh"
#include "ui/pipeline_queue_estimator.hh"
#include "ui/widgets/auto_focus_widget.hh"
#include "ui/widgets/tensor_display_widget.hh"
#include "ui/widgets/zernike_history_widget.hh"

namespace holovibes::pipeline {
namespace {

using test_support::DisplayFactory;
using test_support::kFrameSize;
using test_support::register_processing_tasks;
using test_support::SourceFactory;

using Graph  = holoflow::core::GraphSpec;
using Vertex = Graph::vertex_descriptor;

holoflow::core::Registry
graph_registry(std::unique_ptr<holoflow::core::ISyncTaskFactory> source =
                   std::make_unique<SourceFactory>(holoflow::core::DType::U8),
               test_support::PreviewFrames *presented = nullptr) {
  holoflow::core::Registry registry;
  registry.register_sync("Holofile", std::move(source));
  struct PreviewDisplay final : DisplayFactory, numpy::detail::PreviewSink {
    using DisplayFactory::DisplayFactory;
  };
  registry.register_sync("DisplayTensorXY", std::make_unique<PreviewDisplay>(nullptr, presented));
  holoflow::runtime::register_probes(registry);
  registry.register_sync("Memcpy", std::make_unique<holotask::syncs::MemcpyFactory>());
  registry.register_sync("Conversion", std::make_unique<PreviewConversion>());
  registry.register_sync("Reshape", std::make_unique<holonp::ReshapeFactory>());
  registry.register_sync("FFT", std::make_unique<holonp::FFTFactory>());
  registry.register_sync("Slice", std::make_unique<holonp::SliceFactory>());
  registry.register_sync("Copy", std::make_unique<holonp::CopyFactory>());
  registry.register_sync("Concatenate", std::make_unique<holonp::ConcatenateFactory>());
  registry.register_sync("FresnelDiffraction",
                         std::make_unique<holotask::syncs::FresnelDiffractionFactory>());
  registry.register_sync("Mean", std::make_unique<holonp::MeanFactory>());
  registry.register_sync("FfmpegWriter", std::make_unique<holotask::sinks::FfmpegFactory>());
  registry.register_async("BatchQueue",
                          holoflow::core::detail::transport_factory<holotask::asyncs::BatchQueueFactory>());
  registry.register_async("DualReaderBatchQueue",
      holoflow::core::detail::transport_factory<holotask::asyncs::DualReaderBatchQueueFactory>());
  registry.register_async("SlidingAverage",
                          std::make_unique<holotask::asyncs::SlidingAverageFactory>());
  registry.register_sync("DisplayTensorRegistrationXcorr", std::make_unique<DisplayFactory>());
  registry.register_sync("Registration", std::make_unique<holotask::syncs::RegistrationFactory>());
  registry.register_sync("ExportRegistration",
                         std::make_unique<holotask::syncs::ExportRegistrationFactory>());
  registry.register_sync("AverageImageWriter",
                         std::make_unique<tasks::sinks::AverageImageFactory>());
  registry.register_sync("SpatialContrast",
                         std::make_unique<holotask::syncs::SpatialContrastFactory>());
  registry.register_sync("PctClip", std::make_unique<holotask::syncs::PctClipFactory>());
  registry.register_sync("Normalize", std::make_unique<holotask::syncs::NormalizeFactory>());
  registry.register_sync("AsContiguousArray", std::make_unique<holonp::AsContiguousArrayFactory>());
  registry.register_sync("Arange", std::make_unique<holonp::ArangeFactory>());
  registry.register_sync("AsArray", std::make_unique<holonp::AsArrayFactory>());
  registry.register_sync("Meshgrid", std::make_unique<holonp::MeshgridFactory>());
  registry.register_sync("Square", std::make_unique<holonp::SquareFactory>());
  registry.register_sync("Add", std::make_unique<holonp::AddFactory>());
  registry.register_sync("Multiply", std::make_unique<holonp::MultiplyFactory>());
  registry.register_sync("Exp", std::make_unique<holonp::ExpFactory>());
  registry.register_sync("FFT2", std::make_unique<holonp::FFT2Factory>());
  registry.register_sync("Abs", std::make_unique<holonp::AbsFactory>());
  registry.register_sync("FFTShiftNp", std::make_unique<holonp::FFTShiftFactory>());
  return registry;
}

Settings processed_settings() {
  Settings settings{};
  settings.import_source    = ImportSource::HOLOFILE;
  settings.load_method      = LoadMethod::READ_LIVE;
  settings.load_batch       = 16;
  settings.time_window      = 32;
  settings.time_stride      = 32;
  settings.time_method      = TimeMethod::FFT;
  settings.time_z_begin     = 1;
  settings.time_z_end       = 2;
  settings.spacial_method   = SpacialMethod::FRESNEL_DIFFRACTION;
  settings.spacial_lambda   = 850e-9f;
  settings.pixel_pitch_x    = 20e-6f;
  settings.pixel_pitch_y    = 20e-6f;
  settings.spacial_z        = 0.1f;
  settings.pp_accumulation  = 1;
  settings.recording_method = RecordingMethod::PROCESSED;
  settings.recording_format = "png";
  settings.recording_path   = "average.png";
  settings.recording_count  = 32;
  return settings;
}

std::optional<Vertex> node_of_kind(const Graph &graph, std::string_view kind) {
  for (auto [node, end] = boost::vertices(graph); node != end; ++node) {
    if (graph[*node].kind == kind)
      return *node;
  }
  return std::nullopt;
}

std::pair<Vertex, int> producer(const Graph &graph, Vertex node, int input = 0) {
  for (auto [edge, end] = boost::in_edges(node, graph); edge != end; ++edge) {
    if (graph[*edge].in_idx == input)
      return {boost::source(*edge, graph), graph[*edge].out_idx};
  }
  throw std::logic_error("Missing input " + std::to_string(input) + " on " + graph[node].name);
}

// Trace a writer or display input through the intervening transfers and processing nodes.
std::pair<Vertex, int> upstream_port(const Graph &graph, Vertex node, std::string_view kind,
                                     int input = 0) {
  auto port = producer(graph, node, input);
  while (graph[port.first].kind != kind)
    port = producer(graph, port.first);
  return port;
}

TEST(GraphBuilderTest, WeightedMomentsRetainTheExactNumberOfFractionalBins) {
  auto registry = graph_registry();
  registry.register_sync("RFFT", std::make_unique<holonp::RFFTFactory>());
  register_array_compiler(registry);
  auto settings                        = processed_settings();
  settings.input_sampling_frequency_hz = 1.;
  settings.load_batch                  = 10;
  settings.time_window                 = 10;
  settings.time_stride                 = 10;
  settings.time_z_end                  = 4;
  for (auto method : {TimeMethod::FFT, TimeMethod::RFFT}) {
    settings.time_method = method;
    for (auto order : {MomentType::M1, MomentType::M2}) {
      settings.moment_type = order;
      for (auto path : {MomentsImplementation::task, MomentsImplementation::numpy}) {
        const auto graph = GraphBuilder(settings, registry, path).build();
        std::vector<double> starts;
        for (auto [v, end] = boost::vertices(graph); v != end; ++v) {
          if (graph[*v].kind != "Arange")
            continue;
          auto &weights = graph[*v].settings;
          auto  start   = weights.at("start").get<double>();
          starts.push_back(start);
          EXPECT_DOUBLE_EQ(weights.at("step").get<double>(), .1);
          EXPECT_NEAR(weights.at("stop").get<double>() - start, .25, 1e-14);
        }
        ASSERT_EQ(starts.size(), method == TimeMethod::FFT ? 2 : 1);
        EXPECT_DOUBLE_EQ(starts.front(), .1);
        if (method == TimeMethod::FFT)
          EXPECT_DOUBLE_EQ(starts.back(), -.9);
      }
    }
  }
}

TEST(ManagerFocusTest, LivePhaseLimitUsesTheAssembledCameraHeight) {
  auto settings               = processed_settings();
  settings.cooperative_fusion  = true;
  settings.spacial_lambda     = 1e-6f;
  settings.pixel_pitch_x      = 1e-6f;
  settings.pixel_pitch_y      = 3e13f;
  nlohmann::json camera{{"Height", 160}, {"Width", 512}};
  EXPECT_EQ(camera_frame_height(camera), 160);
  EXPECT_NO_THROW(processing::validate_live_focus(settings, .1f, camera_frame_height(camera), 512));
  camera["FinalHeight"] = 320;
  EXPECT_EQ(camera_frame_height(camera), 320);
  EXPECT_NO_THROW(processing::validate_live_focus(settings, 1.f, camera_frame_height(camera), 512));
  EXPECT_THROW(processing::validate_live_focus(settings, .1f, camera_frame_height(camera), 512),
               std::invalid_argument);
}

TEST(GraphBuilderTest, SelectsWeightedMomentsIndependentlyOfPropagation) {
  // The motion-compensated export control needs a registration window.
  auto registry =
      graph_registry(std::make_unique<SourceFactory>(holoflow::core::DType::U8, 24, 16));
  registry.register_sync("AngularSpectrum", std::make_unique<holotask::syncs::AngularSpectrumFactory>());
  register_array_compiler(registry);
  auto settings                        = processed_settings();
  settings.input_sampling_frequency_hz = 32000;
  settings.time_z_end                  = 8;
  for (auto method : {SpacialMethod::FRESNEL_DIFFRACTION, SpacialMethod::ANGULAR_SPECTRUM}) {
    settings.spacial_method = method;
    for (auto order : {MomentType::M1, MomentType::M2}) {
      settings.moment_type = order;
      const auto native    = GraphBuilder(settings, registry, MomentsImplementation::task).build();
      EXPECT_FALSE(node_of_kind(native, "numpy.sum"));
      auto automatic = [&](const Settings &configuration) {
        return node_of_kind(GraphBuilder(configuration, registry).build(), "numpy.sum").has_value();
      };
      EXPECT_EQ(automatic(settings), method == SpacialMethod::ANGULAR_SPECTRUM &&
                                     order == MomentType::M2);
      if (method == SpacialMethod::ANGULAR_SPECTRUM && order == MomentType::M2) {
        for (auto toggle : {&Settings::cooperative_fusion, &Settings::algebraic_simplification,
                            &Settings::pp_fft_shift, &Settings::pp_registration,
                            &Settings::recording_motion_compensation}) {
          auto changed = settings;
          changed.*toggle = !(changed.*toggle);
          changed.pp_registration_radius = .7f;
          EXPECT_FALSE(automatic(changed));
          auto forced = GraphBuilder(changed, registry, MomentsImplementation::numpy).build();
          EXPECT_TRUE(node_of_kind(forced, "numpy.sum"));
        }
      }
      GraphBuilder builder(settings, registry, MomentsImplementation::numpy);
      const auto   graph    = builder.build();
      const auto   writer   = node_of_kind(graph, "AverageImageWriter").value();
      const auto   quotient = upstream_port(graph, writer, "numpy.divide").first;
      const auto   total    = producer(graph, quotient).first;
      const auto   count    = producer(graph, quotient, 1).first;
      ASSERT_EQ(graph[count].kind, "numpy.scalar");
      EXPECT_DOUBLE_EQ(graph[count].settings.at("value").get<double>(), 14);
      ASSERT_EQ(graph[total].kind, "numpy.sum");
      EXPECT_EQ(graph[total].settings.at("axis"), nlohmann::json::array({-3}));
      EXPECT_TRUE(graph[total].settings.at("keepdims").get<bool>());
      const auto product = producer(graph, total).first;
      ASSERT_EQ(graph[product].kind, "numpy.multiply");
      auto weights = producer(graph, product).first;
      if (order == MomentType::M2) {
        ASSERT_EQ(graph[weights].kind, "numpy.square");
        weights = producer(graph, weights).first;
      }
      ASSERT_EQ(graph[weights].kind, "numpy.reshape");
      EXPECT_EQ(graph[producer(graph, weights).first].kind, "Concatenate");
      const auto source = producer(graph, product, 1).first;
      EXPECT_EQ(graph[source].kind, "numpy.abs");
      EXPECT_EQ(builder.stage_labels().size(), num_vertices(graph));
    }
  }
}

TEST(GraphBuilderTest, SelectsFresnelAutomaticallyForProcessedImages) {
  auto registry = graph_registry();
  register_array_compiler(registry);
  auto settings = processed_settings();
  for (bool fusion : {false, true}) {
    SCOPED_TRACE(fusion);
    settings.cooperative_fusion = fusion;
    GraphBuilder builder(settings, registry);
    const auto graph           = builder.build();
    const auto writer          = node_of_kind(graph, "AverageImageWriter").value();
    const auto display         = node_of_kind(graph, "DisplayTensorXY").value();
    const auto conversion      = upstream_port(graph, display, "Conversion").first;
    EXPECT_FALSE(graph[conversion].settings.contains("_preview_only"));
    EXPECT_EQ(node_of_kind(graph, "FresnelDiffraction").has_value(), !fusion);
    EXPECT_FALSE(node_of_kind(graph, "Meshgrid").has_value());
    EXPECT_EQ(node_of_kind(graph, "numpy.add").has_value(), fusion);
    EXPECT_EQ(builder.stage_labels().size(), num_vertices(graph));
    auto summary = holoflow::runtime::detail::stages_dot(graph, builder.stage_labels());
    EXPECT_NE(summary.find("Fresnel"), std::string::npos);
    EXPECT_NE(summary.find("Temporal FFT"), std::string::npos);
    EXPECT_EQ(summary.find("numpy.add"), std::string::npos);
    EXPECT_EQ(upstream_port(graph, writer, fusion ? "numpy.fft.fft2" : "FresnelDiffraction").second, 0);
  }
}

TEST(GraphBuilderTest, ValidatesNumpyLensAtBuildAndFocusChange) {
  auto registry = graph_registry();
  register_array_compiler(registry);
  auto settings              = processed_settings();
  settings.cooperative_fusion = true;
  settings.spacial_z         = -0.125f;
  EXPECT_NO_THROW(processing::validate_live_focus(settings, settings.spacial_z));
  EXPECT_LT(processing::phase_coefficient(settings, settings.spacial_z, false), 0.f);
  for (auto invalid : {std::numeric_limits<float>::quiet_NaN(),
                       std::numeric_limits<float>::infinity(), 0.f}) {
    for (auto member : {&Settings::spacial_lambda, &Settings::pixel_pitch_x,
                        &Settings::pixel_pitch_y, &Settings::spacial_z}) {
      auto changed    = settings;
      changed.*member = invalid;
      EXPECT_THROW(GraphBuilder(changed, registry).build(), std::invalid_argument);
    }
    EXPECT_THROW(processing::validate_live_focus(settings, invalid), std::invalid_argument);
  }
  for (float pitch : {1e16f, 1e20f}) {
    auto overflow          = settings;
    overflow.pixel_pitch_x = pitch;
    EXPECT_THROW(GraphBuilder(overflow, registry).build(), std::invalid_argument);
    EXPECT_THROW(processing::validate_live_focus(overflow, -0.125f, 7, 9), std::invalid_argument);
  }
  auto tiny = std::numeric_limits<float>::min();
  EXPECT_THROW(processing::validate_live_focus(settings, tiny), std::invalid_argument);
  settings.spacial_z = tiny;
  EXPECT_THROW(GraphBuilder(settings, registry).build(), std::invalid_argument);
}

TEST(GraphBuilderTest, PreservesIndependentFresnelPitchesForBothImplementations) {
  auto registry          = graph_registry();
  register_array_compiler(registry);
  auto settings          = processed_settings();
  settings.pixel_pitch_x = 6.75e-6f;
  settings.pixel_pitch_y = 20e-6f;
  settings.cooperative_fusion = false;
  const auto  native     = GraphBuilder(settings, registry).build();
  const auto &fresnel    = native[node_of_kind(native, "FresnelDiffraction").value()].settings;
  EXPECT_FLOAT_EQ(fresnel.at("dx").get<float>(), settings.pixel_pitch_x);
  EXPECT_FLOAT_EQ(fresnel.at("dy").get<float>(), settings.pixel_pitch_y);
  settings.cooperative_fusion = true;
  const auto numpy           = GraphBuilder(settings, registry).build();
  const auto radius          = node_of_kind(numpy, "numpy.add").value();
  const auto x               = upstream_port(numpy, radius, "numpy.arange", 0).first;
  const auto y               = upstream_port(numpy, radius, "numpy.arange", 1).first;
  EXPECT_FLOAT_EQ(numpy[x].settings.at("step").get<float>(),
                  settings.pixel_pitch_x);
  EXPECT_FLOAT_EQ(numpy[y].settings.at("step").get<float>(),
                  settings.pixel_pitch_y);
}

void register_cao(holoflow::core::Registry &registry) {
  using namespace holotask::syncs;
  registry.register_sync("ShortTimeFresnelDiffraction",
                         std::make_unique<ShortTimeFresnelDiffractionFactory>());
  registry.register_sync("CausalSlidingAverage", std::make_unique<CausalSlidingAverageFactory>());
  registry.register_sync("ShackHartmannSlopes", numpy::detail::decision_factory<ShackHartmannSlopesFactory>());
  registry.register_sync("ZernikeFromSlopes", std::make_unique<ZernikeFromSlopesFactory>());
  registry.register_sync("ZernikePhase", std::make_unique<ZernikePhaseFactory>());
  registry.register_sync("CorrectPhase", std::make_unique<CorrectPhaseFactory>());
  registry.register_sync("DisplayZernikeCoefficients", std::make_unique<DisplayFactory>());
  registry.register_async("ZernikeDefocusZProp", std::make_unique<ZernikeDefocusZPropFactory>());
  registry.register_sync("DisplaySignalHistory", std::make_unique<DisplayFactory>());
  registry.register_sync("Flatfield", std::make_unique<FlatfieldFactory>());
  registry.register_sync("Divide", numpy::detail::decision_input<holonp::DivideFactory, 1>());
}

Settings focus_fixture(const QTemporaryDir &directory) {
  const auto             path  = directory.filePath("focus.holo").toStdString();
  constexpr unsigned     width = 48, frames = 64;
  const holofile::Header header{.magic_number       = holofile::Header::MAGIC_NUMBER_LE,
                                .version            = holofile::Header::CURRENT_VERSION,
                                .bits_per_pixel     = 8,
                                .frame_width        = width,
                                .frame_height       = width,
                                .frame_count        = frames,
                                .data_size_in_bytes = frames * width * width,
                                .endianness         = holofile::Header::LITTLE_ENDIAN};
  {
    holofile::Writer          writer(path, header, holofile::Footer{});
    std::vector<std::uint8_t> pixels(width * width);
    for (unsigned i = 0; i < frames; ++i) {
      for (size_t j = 0; j < pixels.size(); ++j)
        pixels[j] = static_cast<std::uint8_t>(((i % 32) * 13 + j * 7 + (i % 32) * j) % 251);
      writer.write_frames(pixels.data(), 1);
    }
    writer.write_footer();
  }
  auto settings                     = processed_settings();
  settings.load_path                = path;
  settings.load_end                 = frames;
  settings.load_method              = LoadMethod::LOAD_IN_GPU;
  settings.recording_method         = RecordingMethod::NONE;
  settings.autofocus_enabled        = true;
  settings.autofocus_nb_iter        = 1;
  settings.autofocus_nb_subaps      = 3;
  settings.autofocus_zernike_orders = {4};
  settings.pixel_pitch_x            = 12e-6f;
  settings.pixel_pitch_y            = 10e-6f;
  settings.view_zernike_metrics     = true;
  settings.pp_flatfield             = true;
  // For this 48x48 image the 16x16 sensor windows switch near 135 mm and the
  // final flatfield switches near 405 mm. Both start on the FFT path.
  settings.pp_flatfield_cutoff_period_m = 0.033f;
  settings.pp_pctclip_radius            = 0.9f;
  settings.pp_accumulation              = 3;
  return settings;
}

TEST(GraphBuilderTest, Filter2DImpulseMatchesDoublePrecisionResponse) {
  using namespace holoflow::core;
  auto registry = graph_registry();
  register_array_compiler(registry);
  // Evaluate the same array expression without graph optimization. Keep views
  // and their source allocations alive until the inverse has completed.
  struct Value : TDesc { Storage *storage; };
  std::vector<std::unique_ptr<Tensor>> tensors;
  auto append = [&](std::string_view suffix, std::initializer_list<Value> values,
                    const nlohmann::json &params = nlohmann::json::object()) {
    std::vector<TDesc> descs;
    std::vector<TView> inputs;
    for (auto &v : values) {
      descs.push_back(v);
      inputs.push_back({v, v.storage});
    }
    const auto kind = "numpy." + std::string(suffix);
    const auto &factory = registry.get_sync(kind);
    auto info = factory.checked_infer(kind, descs, params);
    auto out = info.output_descs.at(0);
    if (!info.in_place.empty())
      return Value{out, inputs.at(info.in_place.front().in_idx).storage};
    auto &tensor = tensors.emplace_back(std::make_unique<Tensor>(out));
    std::array outputs{tensor->view()};
    std::atomic<bool> cancelled{false};
    SyncCtx ctx{inputs, outputs, &cancelled, nullptr, nullptr};
    auto task = factory.create(descs, params, {});
    EXPECT_EQ(task->execute(ctx), OpResult::Ok);
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    return Value{out, outputs.front().storage};
  };
  const processing::Arrays<Value, decltype(append)> np{append};
  for (auto [h, w] : {std::pair{5, 7}, std::pair{6, 8}}) {
    for (bool packed : {true, false}) {
      for (bool smooth : {false, true}) {
        SCOPED_TRACE(::testing::Message() << h << "x" << w << " packed=" << packed
                                         << " smooth=" << smooth);
        auto s = processed_settings();
        s.filter_r_inner = smooth ? 1 : 3;
        s.filter_r_outer = smooth ? 3 : 1024;
        s.filter_smooth_inner = smooth ? 2 : 0;
        s.filter_smooth_outer = smooth ? 2 : 1;
        const bool normalize = packed && smooth;
        auto impulse = std::vector<float>(h * w);
        impulse[0] = 1.f;
        auto x = np.append("array", {}, {{"shape", {h, w}}, {"dtype", "F32"}, {"values", impulse}});
        if (!packed)
          x = np.append("astype", {x}, {{"target", "CF32"}});
        auto out = processing::filter2d(np, x, s, packed, normalize);
        ASSERT_EQ(out.shape, (std::vector<size_t>{size_t(h), size_t(w)}));
        ASSERT_EQ(out.dtype, x.dtype);
        std::vector<float> observed(h * w * (packed ? 1 : 2));
        CUDA_CHECK(cudaMemcpy(observed.data(), out.storage->ptr, out.logical_bytes(),
                              cudaMemcpyDeviceToHost));
        // The impulse has a unit spectrum. Sum the full inverse DFT, including
        // the untouched odd edge and both components of the legacy mask.
        for (int p = 0; p < h * w; ++p) {
          std::complex<double> expected{};
          for (int v = 0; v < h; ++v) {
            for (int u = 0; u < w; ++u) {
              const bool swap = u < 2 * (w / 2) && v < 2 * (h / 2);
              auto coord = [&](int i, int n) {
                if (packed)
                  return double(i <= n / 2 ? i : i - n);
                return (swap ? i + (i < n / 2 ? n / 2 : -(n / 2)) : i) - n / 2.;
              };
              auto r = std::hypot(coord(u, w), coord(v, h));
              auto disc = [&](int radius, int transition) {
                if (r < radius)
                  return 1.;
                if (r >= radius + transition)
                  return 0.;
                return std::cos((r - radius) * std::numbers::pi / (2 * transition));
              };
              auto gain = disc(s.filter_r_outer, s.filter_smooth_outer) *
                          (1. - disc(s.filter_r_inner, s.filter_smooth_inner));
              double turns = double(u * (p % w)) / w + double(v * (p / w)) / h;
              expected += std::polar(gain, 2 * std::numbers::pi * turns);
            }
          }
          if (!packed)
            expected *= std::complex<double>{1., 1.};
          if (normalize)
            expected /= h * w;
          EXPECT_NEAR(observed[packed ? p : 2 * p], expected.real(), 2e-5);
          if (!packed)
            EXPECT_NEAR(observed[2 * p + 1], expected.imag(), 2e-5);
        }
        tensors.clear();
      }
    }
  }
}

TEST(GraphBuilderTest, Filter2DPrecedesBothCaoReaders) {
  using namespace holotask::syncs;
  auto registry = graph_registry(std::make_unique<SourceFactory>(holoflow::core::DType::U8, 48, 48));
  register_array_compiler(registry);
  register_cao(registry);
  registry.register_sync("Transpose", std::make_unique<holonp::TransposeFactory>());
  registry.register_sync("Matmul", std::make_unique<holonp::MatmulFactory>());
  registry.register_sync("Eigh", std::make_unique<EighFactory>());
  registry.register_sync("Filter2D", std::make_unique<Filter2DFactory>());
  registry.register_async("MultiReaderBatchQueue",
                          std::make_unique<holotask::asyncs::MultiReaderBatchQueueFactory>());
  auto s = processed_settings();
  s.enable_f16 = false;
  s.filter_2d = true;
  s.filter_r_inner = 3;
  s.filter_r_outer = 1024;
  s.filter_smooth_outer = 1;
  s.autofocus_enabled = true;
  s.autofocus_nb_iter = 1;
  s.autofocus_nb_subaps = 3;
  s.autofocus_zernike_orders = {4};
  s.pp_pctclip_radius = 0.9f;
  for (auto method : {TimeMethod::FFT, TimeMethod::PRINCIPAL_COMPONENT_ANALYSIS}) {
    s.time_method = method;
    for (bool enabled : {false, true}) {
      s.cooperative_fusion = enabled;
      auto graph = GraphBuilder(s, registry).build();
      auto queue = node_of_kind(graph, "DualReaderBatchQueue").value();
      auto filter = producer(graph, queue).first;
      EXPECT_EQ(out_degree(queue, graph), 2U);
      EXPECT_TRUE(node_of_kind(graph, "ShackHartmannSlopes"));
      EXPECT_EQ(node_of_kind(graph, "Filter2D").has_value(), !enabled);
      if (!enabled)
        continue;
      const bool packed = method == TimeMethod::PRINCIPAL_COMPONENT_ANALYSIS;
      EXPECT_EQ(graph[filter].kind, packed ? "numpy.fft.irfft2" : "numpy.fft.fft2");
      EXPECT_EQ(graph[filter].settings.at("norm"), "forward");
      EXPECT_EQ(node_of_kind(graph, "numpy.fft.rfft2").has_value(), packed);
      if (!packed)
        EXPECT_EQ(graph[filter].settings.at("inverse"), true);
    }
  }
}

TEST(GraphBuilderTest, Filter2DPreservesHalfNormalizationAndAngularTransfer) {
  using namespace holotask::syncs;
  auto registry = graph_registry(std::make_unique<SourceFactory>(holoflow::core::DType::U8, 512, 320));
  register_array_compiler(registry);
  registry.register_sync("Transpose", std::make_unique<holonp::TransposeFactory>());
  registry.register_sync("MeanAbs", std::make_unique<holotask::syncs::MeanAbsFactory>());
  registry.register_sync("Eigh", std::make_unique<EighFactory>());
  registry.register_sync("FusedMatmul", std::make_unique<FusedMatmulFactory>());
  registry.register_sync("Filter2D", std::make_unique<Filter2DFactory>());
  registry.register_sync("AngularSpectrum", std::make_unique<AngularSpectrumFactory>());
  registry.register_async("MultiReaderBatchQueue",
                          std::make_unique<holotask::asyncs::MultiReaderBatchQueueFactory>());
  auto s = processed_settings();
  s.time_method = TimeMethod::PRINCIPAL_COMPONENT_ANALYSIS;
  s.time_z_end = 17;
  s.filter_2d = s.enable_f16 = s.cooperative_fusion = true;
  s.filter_r_inner = 3;
  s.filter_r_outer = 1024;
  s.filter_smooth_outer = 1;
  auto graph = GraphBuilder(s, registry).build();
  auto queue = node_of_kind(graph, "DualReaderBatchQueue").value();
  auto last = producer(graph, queue).first;
  int device{};
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  if (prop.major == 12 && prop.minor == 0) {
    ASSERT_EQ(graph[last].kind, "Filter2D");
    EXPECT_EQ(graph[last].settings.at("normalize"), true);
    EXPECT_EQ(graph[last].settings.at("use_fused_f16"), true);
  } else {
    ASSERT_EQ(graph[last].kind, "Conversion");
    EXPECT_EQ(graph[last].settings.at("target"), "F16");
    auto inverse = producer(graph, last).first;
    ASSERT_EQ(graph[inverse].kind, "numpy.fft.irfft2");
    EXPECT_EQ(graph[inverse].settings.at("norm"), "backward");
    auto forward = node_of_kind(graph, "numpy.fft.rfft2").value();
    EXPECT_EQ(graph[producer(graph, forward).first].settings.at("target"), "F32");
  }
  s.time_method = TimeMethod::FFT;
  s.time_z_end = 2;
  s.spacial_method = SpacialMethod::ANGULAR_SPECTRUM;
  auto angular = GraphBuilder(s, registry).build();
  EXPECT_FALSE(node_of_kind(angular, "Filter2D"));
  EXPECT_FALSE(node_of_kind(angular, "numpy.fft.rfft2"));
  EXPECT_FALSE(node_of_kind(angular, "numpy.fft.fft2"));
  auto transfer = node_of_kind(angular, "AngularSpectrum").value();
  EXPECT_EQ(angular[transfer].settings.at("filter").at("r_inner"), 3);
}

TEST(GraphBuilderTest, SignedPlaneInferenceChecksOnePacketBeforeExpanding) {
  using namespace holoflow::core;
  auto registry = graph_registry();
  register_array_compiler(registry);
  const auto &factory = registry.get_sync("numpy._expand");
  const std::vector<TDesc> input{TDesc({1ULL << 30, 1, 1, 1}, DType::CF32, MemLoc::Device)};
  nlohmann::json settings{{"spatial", false}, {"lookup", {-1}}};
  EXPECT_EQ(factory.infer(input, settings).output_descs.front().shape, input.front().shape);
  settings["lookup"] = {1, -1};
  EXPECT_THROW((void)factory.infer(input, settings), std::invalid_argument);
  settings["lookup"] = {0x100000001ULL};
  EXPECT_THROW((void)factory.infer(input, settings), std::invalid_argument);
}

TEST(GraphBuilderTest, CompactTemporalPacketsRetainSignedBandOrder) {
  QTemporaryDir directory;
  ASSERT_TRUE(directory.isValid());
  auto settings                 = focus_fixture(directory);
  settings.autofocus_enabled    = false;
  settings.view_zernike_metrics = false;
  settings.pp_flatfield         = false;
  settings.pp_accumulation      = 1;
  settings.time_z_begin         = 0;
  settings.time_z_end           = 4;
  auto registry = graph_registry(std::make_unique<holotask::sources::HolofileFactory>());
  register_array_compiler(registry);
  registry.register_sync("AngularSpectrum", std::make_unique<holotask::syncs::AngularSpectrumFactory>());
  registry.register_sync("MeanAbs", std::make_unique<holotask::syncs::MeanAbsFactory>());
  for (auto method : {SpacialMethod::FRESNEL_DIFFRACTION, SpacialMethod::ANGULAR_SPECTRUM}) {
    settings.spacial_method = method;
    const bool angular = method == SpacialMethod::ANGULAR_SPECTRUM;
    SCOPED_TRACE(angular);
    auto graph = GraphBuilder(settings, registry).build();
    const auto selection = node_of_kind(graph, "numpy._representatives").value();
    const auto spatial = node_of_kind(graph, angular ? "AngularSpectrum" : "numpy._expand").value();
    EXPECT_EQ(graph[selection].settings.at("lookup"), (std::vector<int>{1, 2, 3, 4, 5}));
    EXPECT_EQ(graph[spatial].settings.at(angular ? "signed_planes" : "lookup"),
              (std::vector<int>{1, 2, 3, 4, -5, -4, -3, -2}));

    holoflow::runtime::Compiler::Config config{.dump_dot_on_failure = false};
    numpy::configure_passes(config, true, true);
    holoflow::runtime::Compiler compiler(registry, config);
    auto compiled = compiler.compile(graph);
    int compact = 0, products = 0;
    for (auto v : boost::make_iterator_range(vertices(compiled->graph))) {
      const auto &node = compiled->graph[v];
      EXPECT_NE(node.spec.kind, "numpy.astype");
      if (node.spec.kind == "AngularSpectrum") {
        EXPECT_EQ(node.infer.input_descs.front().shape.at(1), 5);
        EXPECT_EQ(node.infer.output_descs.front().shape.at(1), 8);
      }
      if (node.spec.kind != "CooperativeFusion" ||
          node.spec.settings.value("schedule", "") != "hermitian")
        continue;
      const auto &plan = node.spec.settings.at("plan");
      compact += plan.value("compact_output", false);
      products += plan.contains("product_norm");
    }
    EXPECT_EQ(compact, 1);
    EXPECT_EQ(products, angular ? 0 : 1);
  }
  settings.algebraic_simplification = false;
  const auto ordinary = GraphBuilder(settings, registry).build();
  EXPECT_TRUE(node_of_kind(ordinary, "numpy.fft.fft"));
  EXPECT_FALSE(node_of_kind(ordinary, "numpy._representatives"));
  settings.algebraic_simplification = true;
  for (bool recording : {false, true}) {
    settings.recording_method = recording ? RecordingMethod::PROCESSED : RecordingMethod::NONE;
    settings.pp_registration = !recording;
    settings.pp_registration_radius = 0.3f;
    const auto sensitive = GraphBuilder(settings, registry).build();
    const auto fft = node_of_kind(sensitive, "numpy.fft.fft").value();
    EXPECT_EQ(sensitive[fft].settings.at("allow_hermitian"), false);
    EXPECT_FALSE(node_of_kind(sensitive, "numpy._r2c"));
    EXPECT_FALSE(node_of_kind(sensitive, "numpy._representatives"));
  }
}

TEST(GraphBuilderTest, LiveFresnelOnOddRectanglesMatchesDoublePrecision) {
  // An impulse at time zero makes every selected temporal bin equal to
  // the raw image. Evaluate a direct spatial DFT independently in double.
  constexpr unsigned width = 8, height = 5, pixels = width * height, frames = 64;
  QTemporaryDir directory;
  ASSERT_TRUE(directory.isValid());
  auto settings               = processed_settings();
  settings.load_path          = directory.filePath("odd.holo").toStdString();
  settings.load_end           = frames;
  settings.load_method        = LoadMethod::LOAD_IN_GPU;
  settings.recording_method   = RecordingMethod::NONE;
  settings.cooperative_fusion  = true;
  settings.pixel_pitch_x      = 111e-6f;
  settings.pixel_pitch_y      = 148e-6f;
  settings.spacial_z          = -0.125f;
  settings.pp_fft_shift       = false;
  ASSERT_TRUE(settings.live_fresnel());
  std::vector<uint8_t> image(pixels);
  for (size_t i = 0; i < pixels; ++i)
    image[i] = static_cast<uint8_t>((73 * i + 19) % 251);
  {
    holofile::Header header{.magic_number       = holofile::Header::MAGIC_NUMBER_LE,
                            .version            = holofile::Header::CURRENT_VERSION,
                            .bits_per_pixel     = 8,
                            .frame_width        = width,
                            .frame_height       = height,
                            .frame_count        = frames,
                            .data_size_in_bytes = frames * pixels,
                            .endianness         = holofile::Header::LITTLE_ENDIAN};
    holofile::Writer writer(settings.load_path.string(), header, holofile::Footer{});
    std::vector<uint8_t> black(pixels);
    for (unsigned i = 0; i < frames; ++i)
      writer.write_frames((i % 32 ? black : image).data(), 1);
    writer.write_footer();
  }
  auto reference = [&](double z, unsigned u, unsigned v) {
    constexpr double pi = std::numbers::pi;
    std::complex<double> sum{};
    for (unsigned y = 0; y < height; ++y)
      for (unsigned x = 0; x < width; ++x) {
        double dx = (x - width / 2.) * settings.pixel_pitch_x;
        // A 5-row image has one row above and two below on the 8x8 grid.
        double dy = (y + 1 - width / 2.) * settings.pixel_pitch_y;
        double phase = pi * (dx*dx + dy*dy) / (settings.spacial_lambda * z);
        double turns = double(x*u) / width + double(y*v) / height;
        sum += std::polar(double(image[y * width + x]), phase - 2*pi*turns);
      }
    return std::abs(sum);
  };
  test_support::PreviewFrames presented;
  auto registry = graph_registry(std::make_unique<holotask::sources::HolofileFactory>(), &presented);
  register_array_compiler(registry);
  {
    // Keep the real byte conversion and both timing probes. Only the private
    // preview may allow the upstream transform to change rounding.
    auto graph = GraphBuilder(settings, registry).build();
    const auto display = node_of_kind(graph, "DisplayTensorXY").value();
    const auto quantizer = upstream_port(graph, display, "Conversion").first;
    ASSERT_EQ(graph[quantizer].settings.at("_preview_only"), true);
    auto fused_fft = [&] {
      holoflow::runtime::Compiler::Config config{.dump_dot_on_failure = false};
      numpy::configure_passes(config, true, true);
      holoflow::runtime::Compiler compiler(registry, config);
      auto compiled = compiler.compile(graph);
      for (auto v : boost::make_iterator_range(vertices(compiled->graph))) {
        const auto &spec = compiled->graph[v].spec;
        if (spec.kind == "CooperativeFusion" &&
            (spec.settings.value("host", "") == "numpy.fft.fft2" ||
             (spec.settings.value("schedule", "") == "hermitian" &&
              spec.settings.at("plan").contains("product_norm"))))
          return true;
      }
      return false;
    };
    EXPECT_TRUE(fused_fft());
    graph[quantizer].settings.erase("_preview_only");
    EXPECT_FALSE(fused_fft());
    graph[quantizer].settings["_preview_only"] = true;
    // An ordinary sink also consumes the bytes beyond the queue.
    auto tap = add_vertex(holoflow::core::NodeSpec{"tap", "DisplayTensorRegistrationXcorr", {}},
                          graph);
    add_edge(producer(graph, display, 0).first, tap, holoflow::core::EdgeSpec{0, 0}, graph);
    EXPECT_FALSE(fused_fft());
  }
  const std::array distances{settings.spacial_z, 0.25f, settings.spacial_z};
  for (bool enabled : {false, true}) {
    SCOPED_TRACE(enabled);
    presented.frames.clear();
    presented.focus.store(0.f);
    settings.algebraic_simplification = enabled;
    settings.cooperative_fusion = enabled;
    auto graph = GraphBuilder(settings, registry).build();
    ASSERT_EQ(node_of_kind(graph, "numpy._r2c").has_value(), enabled);
    ASSERT_EQ(node_of_kind(graph, "numpy.fft.fft").has_value(), !enabled);
    ASSERT_EQ(node_of_kind(graph, "FresnelDiffraction").has_value(), !enabled);
    // The test display accepts floats. Drop only the final U8 quantization.
    auto display = node_of_kind(graph, "DisplayTensorXY").value();
    auto quantizer = upstream_port(graph, display, "Conversion").first;
    graph[quantizer].kind = "numpy.copy";
    graph[quantizer].settings = nlohmann::json::object();
    holoflow::runtime::Compiler::Config config{.dump_dot_on_failure = false};
    ::numpy::configure_passes(config, enabled, enabled);
    holoflow::runtime::Compiler compiler(registry, config);
    auto compiled = compiler.compile(graph);
    holoflow::runtime::Scheduler pipeline(compiled->graph, compiled->sections, compiled->resources);
    ASSERT_TRUE(pipeline.has_parameter(kPropagationDistance));
    pipeline.start();
    for (auto z : distances) {
      pipeline.set_parameter(kPropagationDistance, z);
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (presented.focus.load() != z && pipeline.is_running() &&
             std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      EXPECT_EQ(presented.focus.load(), z);
      if (presented.focus.load() != z)
        break;
    }
    pipeline.request_stop();
    pipeline.wait();
    ASSERT_EQ(presented.frames.size(), distances.size());
    EXPECT_EQ(presented.frames.front(), presented.frames.back());
    EXPECT_NE(presented.frames[0], presented.frames[1]);
    for (size_t i = 0; i < distances.size(); ++i) {
      std::array<float, pixels> values{};
      ASSERT_EQ(presented.frames[i].size(), sizeof(values));
      std::memcpy(values.data(), presented.frames[i].data(), sizeof(values));
      double error = 0, power = 0;
      for (unsigned j = 0; j < pixels; ++j) {
        double expected = reference(distances[i], j % width, j / width);
        double delta = values[j] - expected;
        error += delta * delta;
        power += expected * expected;
      }
      EXPECT_LT(std::sqrt(error / power), 5e-6) << distances[i];
    }
  }
}

TEST(GraphBuilderTest, LiveFocusReachesPreviewAcrossCaoAndBothFlatfields) {
  QTemporaryDir directory;
  ASSERT_TRUE(directory.isValid());
  test_support::PreviewFrames presented;
  auto                        registry =
      graph_registry(std::make_unique<holotask::sources::HolofileFactory>(), &presented);
  register_cao(registry);
  register_array_compiler(registry);
  auto settings = focus_fixture(directory);
  ASSERT_FALSE(settings.focus_requires_graph_update());
  for (bool numpy : {false, true}) {
    SCOPED_TRACE(numpy);
    presented.frames.clear();
    presented.focus.store(0.f);
    settings.cooperative_fusion         = numpy;
    settings.pp_accumulation           = numpy ? 1 : 3;
    auto graph = GraphBuilder(settings, registry).build();
    holoflow::runtime::Compiler::Config config{.dump_dot_on_failure = false};
    ::numpy::configure_passes(config, numpy, numpy);
    holoflow::runtime::Compiler  compiler(registry, config);
    auto                         compiled = compiler.compile(graph);
    holoflow::runtime::Scheduler pipeline(compiled->graph, compiled->sections, compiled->resources);
    ASSERT_TRUE(pipeline.has_parameter(kPropagationDistance));
    EXPECT_THROW(pipeline.set_parameter(kPropagationDistance, -0.1f), std::invalid_argument);
    // Advance a synthetic clock by 1 ms per preview at the real end probe.
    // Keep 16 extra inputs ready for the four CAO + preview warm-ups.
    auto latency =
        std::make_shared<holoflow::runtime::LatencyMeasurement>("test", 1, 32, 0, 1, 1, 1000);
    using namespace std::chrono_literals;
    const auto origin = std::chrono::steady_clock::now();
    for (int i = 0; i < 16; ++i)
      latency->input(origin + std::chrono::milliseconds(i));
    const auto markers = holoflow::runtime::LatencyMarkers::find(compiled->graph);
    ASSERT_TRUE(markers);
    pipeline.observe_sync_node(markers->end, false, [latency, now = origin](auto) mutable {
      latency->input(now + 16ms);
      latency->output(now + 100ms);
      now += 1ms;
    });
    observe_preview_warmup(settings, compiled->graph, pipeline, latency);
    pipeline.set_parameter(kPropagationDistance, 0.2f);
    pipeline.set_parameter(kPropagationDistance, 0.1f);
    int expected_latency = 100;
    pipeline.start();
    for (float z : {0.1f, 0.2f, 0.5f, 0.2f, 0.1f}) {
      pipeline.set_parameter(kPropagationDistance, z);
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (presented.focus.load() != z && pipeline.is_running() &&
             std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      EXPECT_EQ(presented.focus.load(), z);
      if (presented.focus.load() != z)
        break;
      EXPECT_EQ(latency->snapshot().at("oldest_ms").at("latest"), expected_latency);
      if (!numpy)
        expected_latency -= 4; // Two stages each discard two windows with accumulation 3.
    }
    pipeline.request_stop();
    pipeline.wait();
    EXPECT_EQ(latency->snapshot().at("unmatched_outputs"), 0);
    size_t filters = 0;
    for (const auto &section : pipeline.section_graph_diagnostics()) {
      if (section.at("modes_per_address") == 1)
        continue;
      ++filters;
      ASSERT_EQ(section.at("enabled"), true) << section.dump();
      const auto &counts = section.at("mode_launches");
      ASSERT_EQ(counts.size(), 2U);
      EXPECT_GT(counts.at(0).get<size_t>(), 0U);
      EXPECT_GT(counts.at(1).get<size_t>(), 0U);
    }
    EXPECT_EQ(filters, 2U);
    ASSERT_EQ(presented.frames.size(), 5U);
    EXPECT_NE(presented.frames[0], presented.frames[1]);
    EXPECT_NE(presented.frames[1], presented.frames[2]);
    EXPECT_EQ(presented.frames[1], presented.frames[3]);
    EXPECT_EQ(presented.frames[0], presented.frames[4]);

    // A repeating input window makes the first complete result directly comparable.
    for (size_t index : {1U, 2U}) {
      settings.spacial_z = index == 1 ? 0.2f : 0.5f;
      presented.focus.store(0.f);
      auto fresh = compiler.compile(GraphBuilder(settings, registry).build());
      holoflow::runtime::Scheduler reference(fresh->graph, fresh->sections, fresh->resources);
      reference.start();
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (!presented.focus.load() && reference.is_running() &&
             std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      reference.request_stop();
      reference.wait();
      ASSERT_EQ(presented.frames.size(), 5U + index);
      EXPECT_EQ(presented.frames[index], presented.frames.back());
    }
    settings.spacial_z = 0.1f;
  }
}

TEST(ManagerFocusTest, F32PcaCompilesBothProductsWithoutSampleScratch) {
  QTemporaryDir directory;
  ASSERT_TRUE(directory.isValid());
  auto settings                 = focus_fixture(directory);
  settings.time_method          = TimeMethod::PRINCIPAL_COMPONENT_ANALYSIS;
  settings.time_z_end           = 11;
  settings.enable_f16           = false;
  settings.autofocus_enabled    = false;
  settings.view_zernike_metrics = false;
  settings.pp_flatfield         = false;
  settings.pp_accumulation      = 1;
  auto registry = graph_registry(std::make_unique<holotask::sources::HolofileFactory>());
  register_array_compiler(registry);
  registry.register_sync("Transpose", std::make_unique<holonp::TransposeFactory>());
  registry.register_sync("Eigh", numpy::detail::decision_factory<holotask::syncs::EighFactory>());
  registry.register_async("MultiReaderBatchQueue",
      holoflow::core::detail::transport_factory<holotask::asyncs::MultiReaderBatchQueueFactory>());
  for (int stride : {32, 64}) {
    settings.time_stride = stride;
    for (bool algebra : {false, true}) {
      SCOPED_TRACE(stride);
      SCOPED_TRACE(algebra);
      settings.algebraic_simplification = algebra;
      holoflow::runtime::Compiler::Config config{.dump_dot_on_failure = false};
      numpy::configure_passes(config, algebra, true);
      holoflow::runtime::Compiler compiler(registry, config);
      const auto graph = GraphBuilder(settings, registry).build();
      auto compiled = compiler.compile(graph);
      int gram = 0, projection = 0;
      for (auto v : boost::make_iterator_range(vertices(compiled->graph))) {
        const auto &spec = compiled->graph[v].spec;
        EXPECT_NE(spec.kind, "numpy.astype");
        EXPECT_NE(spec.kind, "numpy.matmul");
        if (spec.kind != "CooperativeFusion" || !spec.settings.value("u8_product", false))
          continue;
        EXPECT_FALSE(spec.settings.value("source_rounding", false));
        EXPECT_FALSE(spec.settings.contains("scratch_bytes"));
        gram += spec.settings.at("algorithm") == "wide integer";
        projection += spec.settings.at("algorithm") == "FP32 FMA";
      }
      EXPECT_EQ(gram, 1);
      EXPECT_EQ(projection, 1);
    }
  }
}

TEST(ManagerFocusTest, ReloadRetriesAfterColdStartWithStridedF32Pca) {
  int          argc   = 3;
  char         name[] = "holovibes_test", option[] = "-platform", platform[] = "offscreen";
  char        *argv[] = {name, option, platform, nullptr};
  QApplication application(argc, argv);
  QTemporaryDir directory;
  ASSERT_TRUE(directory.isValid());
  QStandardPaths::setTestModeEnabled(true);
  ui::AutoFocusWidget       autofocus;
  ui::TensorDisplayWidget   xy, other;
  ui::ZernikeHistoryWidget  history;
  ui::GraphVisualizerWidget view;
  Manager manager(&autofocus, &xy, &other, &other, &other, &other, &other, &other, &other, &other,
                  &other, &history);
  auto *reload = view.findChild<QToolButton *>(QStringLiteral("reloadPipelineGraph"));
  ASSERT_NE(reload, nullptr);
  QString dot;
  QObject::connect(&view, &ui::GraphVisualizerWidget::reload_requested, &manager,
                   &Manager::request_compiled_graph_visualization, Qt::QueuedConnection);
  QObject::connect(&manager, &Manager::graph_visualization_failed, &view,
                   &ui::GraphVisualizerWidget::show_error);
  QObject::connect(&manager, &Manager::graph_visualization_ready,
                   [&](const QString &graph) { dot = graph; });
  ASSERT_TRUE(reload->isEnabled());
  reload->click();
  EXPECT_FALSE(reload->isEnabled());
  QCoreApplication::processEvents();
  EXPECT_TRUE(dot.isEmpty());
  ASSERT_TRUE(reload->isEnabled());

  auto settings                 = focus_fixture(directory);
  settings.time_method          = TimeMethod::PRINCIPAL_COMPONENT_ANALYSIS;
  settings.time_stride          = 64;
  settings.enable_f16           = false;
  settings.autofocus_enabled    = false;
  settings.view_zernike_metrics = false;
  settings.pp_flatfield         = false;
  settings.pp_accumulation      = 1;
  settings.load_fps_limit       = 3200;
  QObject::connect(&manager, &Manager::start_pipeline_failure,
                   [](const QString &error) { ADD_FAILURE() << error.toStdString(); });
  manager.update_pipeline(settings);
  manager.start_pipeline();
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (xy.property("presentedFocus").toFloat() != settings.spacial_z &&
         std::chrono::steady_clock::now() < deadline) {
    QCoreApplication::processEvents(QEventLoop::AllEvents, 10);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  EXPECT_EQ(xy.property("presentedFocus").toFloat(), settings.spacial_z);
  reload->click();
  QCoreApplication::processEvents();
  EXPECT_TRUE(dot.contains("digraph"));
  manager.stop_pipeline();
  QCoreApplication::processEvents();
  view.set_reload_enabled(false);
  view.show_error("Failed to render a saved DOT file");
  EXPECT_FALSE(reload->isEnabled());
  QStandardPaths::setTestModeEnabled(false);
}

TEST(ManagerFocusTest, CrossesBothThresholdsWithoutRebuildingAndKeepsLatency) {
  int          argc   = 3;
  char         name[] = "holovibes_test", option[] = "-platform", platform[] = "offscreen";
  char        *argv[] = {name, option, platform, nullptr};
  QApplication application(argc, argv);
  QStandardPaths::setTestModeEnabled(true);
  QTemporaryDir directory;
  ASSERT_TRUE(directory.isValid());
  auto settings           = focus_fixture(directory);
  settings.load_fps_limit = 3200;
  ui::AutoFocusWidget      autofocus;
  ui::TensorDisplayWidget  xy, other;
  ui::ZernikeHistoryWidget history;
  int                      updates = 0, starts = 0, resumes = 0, samples = 0;
  Manager manager(&autofocus, &xy, &other, &other, &other, &other, &other, &other, &other, &other,
                  &other, &history);
  const auto fail = [](const QString &message) { ADD_FAILURE() << message.toStdString(); };
  QObject::connect(&manager, &Manager::start_pipeline_failure, fail);
  QObject::connect(&manager, &Manager::update_pipeline_failure, fail);
  QObject::connect(&manager, &Manager::resume_pipeline_failure, fail);
  QObject::connect(&manager, &Manager::stop_pipeline_failure, fail);
  QObject::connect(&manager, &Manager::resume_requires_rebuild, [] { ADD_FAILURE(); });
  QObject::connect(&manager, &Manager::focus_rejected, [](float, float) { ADD_FAILURE(); });
  QObject::connect(&manager, &Manager::update_pipeline_success, [&] { ++updates; });
  QObject::connect(&manager, &Manager::start_pipeline_success, [&] { ++starts; });
  QObject::connect(&manager, &Manager::resume_pipeline_success, [&] { ++resumes; });
  QObject::connect(&manager, &Manager::metrics_updated,
                   [&](double, double fps, double oldest, double newest) {
                     if (fps > 0 && newest >= 0 && oldest >= newest)
                       ++samples;
                   });
  const auto wait_for = [](auto ready) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!ready() && std::chrono::steady_clock::now() < deadline) {
      QCoreApplication::processEvents(QEventLoop::AllEvents, 10);
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return ready();
  };
  auto displayed = [&](float z) {
    return wait_for([&] { return xy.property("presentedFocus").toFloat() == z; });
  };
  for (bool cao : {false, true}) {
    SCOPED_TRACE(cao);
    settings.autofocus_enabled    = cao;
    settings.view_zernike_metrics = cao;
    ASSERT_TRUE(settings.has_regular_preview_stride());
    manager.update_pipeline(settings);
    const int initial_updates = updates;
    const int previous_starts = starts;
    manager.start_pipeline();
    ASSERT_EQ(starts, previous_starts + 1);
    ASSERT_TRUE(displayed(0.1f));
    samples = 0;
    EXPECT_TRUE(wait_for([&] { return samples > 0; }));
    for (float z : {0.2f, 0.5f, 0.2f, 0.1f}) {
      manager.update_focus(z);
      ASSERT_TRUE(displayed(z)) << z;
      ASSERT_EQ(updates, initial_updates);
    }
    manager.pause_pipeline();
    const float resumed          = cao ? 0.2f : 0.5f;
    const int   previous_resumes = resumes;
    manager.resume_pipeline(resumed);
    ASSERT_EQ(resumes, previous_resumes + 1);
    ASSERT_TRUE(displayed(resumed));
    samples = 0;
    EXPECT_TRUE(wait_for([&] { return samples > 0; }));
    EXPECT_EQ(updates, initial_updates);
    EXPECT_EQ(starts, previous_starts + 1);
    manager.stop_pipeline();
    QCoreApplication::processEvents();
  }
  QStandardPaths::setTestModeEnabled(false);
}

TEST(GraphBuilderTest, FocusRefreshesCaoAndPropagationWithSensorPitches) {
  using namespace holotask::syncs;
  auto registry =
      graph_registry(std::make_unique<SourceFactory>(holoflow::core::DType::U8, 48, 48));
  register_array_compiler(registry);
  register_cao(registry);
  auto settings                     = processed_settings();
  settings.cooperative_fusion       = false;
  settings.autofocus_enabled        = true;
  settings.autofocus_nb_iter        = 1;
  settings.autofocus_nb_subaps      = 3;
  settings.autofocus_zernike_orders = {4};
  settings.pp_pctclip_radius        = 0.9f;
  settings.pixel_pitch_x            = 12e-6f;
  settings.pixel_pitch_y            = 10e-6f;
  ASSERT_TRUE(settings.focus_requires_graph_update());
  for (const float distance : {0.1f, 0.2f}) {
    settings.spacial_z = distance;
    const auto graph   = GraphBuilder(settings, registry).build();
    const auto params  = [&](std::string_view kind) -> const nlohmann::json  &{
      return graph[node_of_kind(graph, kind).value()].settings;
    };
    for (const auto *kind : {"ShortTimeFresnelDiffraction", "ShackHartmannSlopes",
                             "ZernikeFromSlopes", "ZernikePhase", "FresnelDiffraction"}) {
      EXPECT_FLOAT_EQ(params(kind).at("dx").get<float>(), settings.pixel_pitch_x) << kind;
      EXPECT_FLOAT_EQ(params(kind).at("dy").get<float>(), settings.pixel_pitch_y) << kind;
    }
    for (const auto *kind :
         {"ShortTimeFresnelDiffraction", "ShackHartmannSlopes", "FresnelDiffraction"})
      EXPECT_FLOAT_EQ(params(kind).at("z").get<float>(), distance) << kind;
    EXPECT_FLOAT_EQ(params("ZernikeDefocusZProp").at("z_curr").get<float>(), distance);
  }
}

TEST(GraphBuilderTest, ProcessedHolofileUsesReconstructedPitchAndRefreshesWithFocus) {
  auto registry = graph_registry(std::make_unique<SourceFactory>(holoflow::core::DType::U8, 16, 8));
  register_array_compiler(registry);
  registry.register_sync("HolofileWriter", std::make_unique<holotask::sinks::HolofileFactory>());
  auto settings             = processed_settings();
  settings.pixel_pitch_x    = 6.75e-6f;
  settings.pixel_pitch_y    = 20e-6f;
  settings.recording_format = "holo";
  settings.recording_path   = "processed.holo";
  EXPECT_TRUE(settings.focus_requires_graph_update());
  for (const float distance : {0.1f, -0.2f}) {
    settings.spacial_z = distance;
    const auto  graph  = GraphBuilder(settings, registry).build();
    const auto &writer = graph[node_of_kind(graph, "HolofileWriter").value()].settings;
    const auto &pitch  = writer.at("pipeline_settings").at("info").at("pixel_pitch");
    const auto  scale  = settings.spacial_lambda * std::abs(distance);
    EXPECT_FLOAT_EQ(pitch.at("x").get<float>(), scale / (16 * settings.pixel_pitch_x));
    EXPECT_FLOAT_EQ(pitch.at("y").get<float>(), scale / (8 * settings.pixel_pitch_y));
  }
  settings.pp_spatial_contrast = true;
  EXPECT_FALSE(settings.records_fresnel_pitch());
  settings.pp_spatial_contrast = false;
  settings.recording_method    = RecordingMethod::RAW;
  EXPECT_FALSE(settings.records_fresnel_pitch());
}

TEST(GraphBuilderTest, LiveRegistrationDisplaysCorrelationDuringCompensatedExport) {
  auto registry =
      graph_registry(std::make_unique<SourceFactory>(holoflow::core::DType::U8, 16, 16));
  register_array_compiler(registry);
  auto settings                          = processed_settings();
  settings.pp_registration               = true;
  settings.pp_registration_radius        = 0.7f;
  settings.recording_motion_compensation = true;
  const auto graph                       = GraphBuilder(settings, registry).build();
  const auto live                        = node_of_kind(graph, "Registration").value();
  const auto capture                     = node_of_kind(graph, "ExportRegistration").value();
  const auto preview                     = node_of_kind(graph, "DisplayTensorXY").value();
  const auto xcorr  = node_of_kind(graph, "DisplayTensorRegistrationXcorr").value();
  const auto writer = node_of_kind(graph, "AverageImageWriter").value();
  EXPECT_EQ(graph[capture].name, "registration");
  EXPECT_NE(graph[live].name, graph[capture].name);
  EXPECT_EQ(producer(graph, live), producer(graph, producer(graph, capture).first));
  EXPECT_EQ(upstream_port(graph, preview, "Registration"), std::make_pair(live, 0));
  EXPECT_EQ(upstream_port(graph, xcorr, "Registration"), std::make_pair(live, 1));
  EXPECT_EQ(upstream_port(graph, writer, "ExportRegistration", 0), std::make_pair(capture, 0));
  EXPECT_EQ(upstream_port(graph, writer, "ExportRegistration", 1), std::make_pair(capture, 1));
}

TEST(GraphBuilderTest, CompensatedProcessedRecordingUsesPreviewPercentiles) {
  auto registry =
      graph_registry(std::make_unique<SourceFactory>(holoflow::core::DType::U8, 16, 16));
  register_array_compiler(registry);
  auto settings                          = processed_settings();
  settings.pp_pctclip                    = true;
  settings.pp_pctclip_radius             = 0.9f;
  settings.pp_pctclip_lower              = 1.0f;
  settings.pp_pctclip_upper              = 99.0f;
  settings.recording_motion_compensation = true;
  const auto graph                       = GraphBuilder(settings, registry).build();
  const auto preview                     = node_of_kind(graph, "DisplayTensorXY").value();
  const auto writer                      = node_of_kind(graph, "AverageImageWriter").value();
  const auto capture                     = node_of_kind(graph, "ExportRegistration").value();
  const auto preview_clip                = upstream_port(graph, preview, "PctClip").first;
  const auto export_clip                 = upstream_port(graph, writer, "PctClip").first;
  EXPECT_EQ(graph[export_clip].settings, graph[preview_clip].settings);
  EXPECT_EQ(producer(graph, export_clip), std::make_pair(capture, 0));
  EXPECT_EQ(upstream_port(graph, writer, "ExportRegistration", 1), std::make_pair(capture, 1));
}

TEST(GraphBuilderTest, RawImagesUseSensorRangeWithAndWithoutMotionCompensation) {
  auto registry =
      graph_registry(std::make_unique<SourceFactory>(holoflow::core::DType::U16, 16, 16));
  register_array_compiler(registry);
  auto settings             = processed_settings();
  settings.recording_method = RecordingMethod::RAW;
  settings.view_type        = ViewType::RAW;
  for (bool compensate : {false, true}) {
    SCOPED_TRACE(compensate);
    settings.recording_motion_compensation = compensate;
    const auto graph                       = GraphBuilder(settings, registry).build();
    const auto writer                      = node_of_kind(graph, "AverageImageWriter").value();
    EXPECT_EQ(graph[writer].settings.at("intensity_mapping"), "raw");
    EXPECT_EQ(graph[writer].settings.at("output_16bit"), true);
    EXPECT_EQ(node_of_kind(graph, "ExportRegistration").has_value(), compensate);
    EXPECT_EQ(boost::in_degree(writer, graph), compensate ? 2u : 1u);
    if (compensate) {
      EXPECT_EQ(upstream_port(graph, writer, "ExportRegistration", 1).second, 1);
    } else {
      EXPECT_EQ(upstream_port(graph, writer, "Holofile").second, 0);
    }
  }
}

TEST(GraphBuilderTest, AveragedSpatialContrastUsesPreviewRangeAfterAveraging) {
  auto registry =
      graph_registry(std::make_unique<SourceFactory>(holoflow::core::DType::U8, 16, 16));
  register_array_compiler(registry);
  auto settings                               = processed_settings();
  settings.pp_spatial_contrast                = true;
  settings.pp_spatial_contrast_window_size    = 3;
  settings.pp_spatial_contrast_display_max    = 0.625f;
  settings.pp_spatial_contrast_invert_display = true;
  for (bool compensate : {false, true}) {
    SCOPED_TRACE(compensate);
    settings.recording_motion_compensation = compensate;
    const auto  graph                      = GraphBuilder(settings, registry).build();
    const auto  writer                     = node_of_kind(graph, "AverageImageWriter").value();
    const auto  preview                    = node_of_kind(graph, "DisplayTensorXY").value();
    const auto  conversion                 = upstream_port(graph, preview, "Conversion").first;
    const auto &writer_settings            = graph[writer].settings;
    EXPECT_EQ(writer_settings.at("intensity_mapping"), "fixed_range");
    EXPECT_EQ(writer_settings.at("range_max"), 0.625);
    EXPECT_EQ(writer_settings.at("invert"), true);
    EXPECT_EQ(graph[conversion].settings.at("strategy"), "FixedRange");
    EXPECT_EQ(graph[conversion].settings.at("max_value"), 0.625);
    EXPECT_EQ(graph[conversion].settings.at("invert"), true);
    EXPECT_EQ(boost::in_degree(writer, graph), compensate ? 2u : 1u);
  }
}

TEST(ImageRecordingPipelineTest, RecordsGpuCachedHolofileWithMotionCompensation) {
  QTemporaryDir directory;
  ASSERT_TRUE(directory.isValid());
  const auto                input_path  = directory.filePath("source.holo").toStdString();
  const auto                output_path = directory.filePath("average.png");
  constexpr unsigned        width       = 64;
  constexpr unsigned        frames      = 2;
  const holofile::Header    header{.magic_number       = holofile::Header::MAGIC_NUMBER_LE,
                                   .version            = holofile::Header::CURRENT_VERSION,
                                   .bits_per_pixel     = 8,
                                   .frame_width        = width,
                                   .frame_height       = width,
                                   .frame_count        = frames,
                                   .data_size_in_bytes = frames * width * width,
                                   .endianness         = holofile::Header::LITTLE_ENDIAN};
  std::vector<std::uint8_t> pixels(width * width);
  for (unsigned y = 0; y < width; ++y)
    for (unsigned x = 0; x < width; ++x)
      pixels[y * width + x] = static_cast<std::uint8_t>(80 + (37 * x + 101 * y + 13 * x * y) % 41);
  {
    holofile::Writer writer(input_path, header, holofile::Footer{});
    for (unsigned i = 0; i < frames; ++i)
      writer.write_frames(pixels.data(), 1);
    writer.write_footer();
  }

  auto registry        = graph_registry(std::make_unique<holotask::sources::HolofileFactory>());
  register_array_compiler(registry);
  auto settings        = processed_settings();
  settings.view_type   = ViewType::RAW;
  settings.load_method = LoadMethod::LOAD_IN_GPU;
  settings.load_batch  = frames;
  settings.load_end    = frames;
  settings.load_path   = input_path;
  settings.recording_method              = RecordingMethod::RAW;
  settings.recording_motion_compensation = true;
  settings.recording_path                = output_path.toStdString();
  settings.recording_count               = frames;
  auto                         graph     = GraphBuilder(settings, registry).build();
  holoflow::runtime::Compiler  compiler(registry, {.dump_dot_on_failure = false});
  auto                         compiled = compiler.compile(graph);
  holoflow::runtime::Scheduler pipeline(compiled->graph, compiled->sections, compiled->resources);
  pipeline.start();
  ASSERT_TRUE(pipeline.ui_try_send("registration", {{"type", "start_recording"}}));
  ASSERT_TRUE(pipeline.ui_try_send("record", {{"type", "start_recording"}}));
  std::string terminal_event;
  const auto  deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
  while (std::chrono::steady_clock::now() < deadline && terminal_event.empty()) {
    if (auto event = pipeline.ui_try_receive()) {
      const auto type = event->data.value("type", std::string{});
      if (type == "recording_finished" || type == "recording_failed")
        terminal_event = type;
    } else {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  pipeline.request_stop();
  pipeline.wait();
  ASSERT_EQ(terminal_event, "recording_finished");
  const QImage saved(output_path);
  ASSERT_EQ(saved.size(), QSize(width, width));
  for (unsigned y = 0; y < width; ++y)
    for (unsigned x = 0; x < width; ++x)
      ASSERT_NEAR(qGray(saved.pixel(x, y)), pixels[y * width + x], 1) << x << "," << y;
}

TEST(GraphBuilderTimingTest, BatchedBytePcaDeclaresBothProductsAndIndependentReaders) {
  auto registry = graph_registry(
      std::make_unique<SourceFactory>(holoflow::core::DType::U8, 512, 320));
  register_array_compiler(registry);
  registry.register_sync("Transpose", std::make_unique<holonp::TransposeFactory>());
  registry.register_sync("FusedMatmul", std::make_unique<holotask::syncs::FusedMatmulFactory>());
  registry.register_sync("Eigh", std::make_unique<holotask::syncs::EighFactory>());
  registry.register_async("MultiReaderBatchQueue",
                          std::make_unique<holotask::asyncs::MultiReaderBatchQueueFactory>());
  auto settings        = processed_settings();
  settings.time_method = TimeMethod::PRINCIPAL_COMPONENT_ANALYSIS;
  settings.time_z_end  = 17;
  const auto graph     = GraphBuilder(settings, registry).build();
  const auto input     = node_of_kind(graph, "MultiReaderBatchQueue").value();
  const auto eig       = node_of_kind(graph, "Eigh").value();
  const auto output    = node_of_kind(graph, "DualReaderBatchQueue").value();
  const auto gram      = upstream_port(graph, eig, "FusedMatmul").first;
  const auto project   = upstream_port(graph, output, "FusedMatmul").first;
  EXPECT_TRUE(graph[gram].settings.at("gram").get<bool>());
  EXPECT_FALSE(graph[project].settings.at("gram").get<bool>());
  EXPECT_EQ(upstream_port(graph, gram, "MultiReaderBatchQueue"), std::make_pair(input, 0));
  EXPECT_EQ(upstream_port(graph, project, "MultiReaderBatchQueue", 1), std::make_pair(input, 1));
  EXPECT_EQ(upstream_port(graph, project, "Eigh"), std::make_pair(eig, 1));
  EXPECT_FALSE(node_of_kind(graph, "Matmul").has_value());
}

TEST(GraphBuilderTimingTest, DisabledF16UsesF32ProductsAndPropagationForBothPcaSchedules) {
  auto registry = graph_registry(
      std::make_unique<SourceFactory>(holoflow::core::DType::U8, 512, 320));
  register_array_compiler(registry);
  registry.register_sync("Transpose", std::make_unique<holonp::TransposeFactory>());
  registry.register_sync("Matmul", std::make_unique<holonp::MatmulFactory>());
  registry.register_sync("Eigh", std::make_unique<holotask::syncs::EighFactory>());
  registry.register_async("MultiReaderBatchQueue",
                          std::make_unique<holotask::asyncs::MultiReaderBatchQueueFactory>());
  auto settings        = processed_settings();
  settings.time_method = TimeMethod::PRINCIPAL_COMPONENT_ANALYSIS;
  settings.time_z_end  = 17;
  settings.enable_f16  = false;
  settings.recording_method = RecordingMethod::NONE;
  const auto timing = static_cast<size_t>(ManualQueueIndex::TimingDualReader);
  settings.manual_queue_depths[timing] = 8;
  constexpr size_t packet = 16 * 320 * 512 * sizeof(float);
  for (bool fusion : {false, true}) {
    SCOPED_TRACE(fusion);
    settings.cooperative_fusion = fusion;
    for (int stride : {32, 64}) {
      SCOPED_TRACE(stride);
      settings.time_stride = stride;
      const auto graph     = GraphBuilder(settings, registry).build();
      const auto batch = stride == 32 ? 4 : 1;
      const bool split = fusion && numpy::detail::supports_weighted_fft2_product(
                                       batch, 32, 16, 320, 512);
      EXPECT_EQ(node_of_kind(graph, "DualReaderBatchQueue").has_value(), !split);
      const auto slot_count = batch == 4 ? (split ? 12 : 17) : (split ? 9 : 11);
      EXPECT_EQ(ui::PipelineQueueEstimator::estimate(settings, 512, 320, 1).bytes[timing],
                slot_count * packet);
      EXPECT_EQ(node_of_kind(graph, "MultiReaderBatchQueue").has_value(), stride == 32);
      EXPECT_FALSE(node_of_kind(graph, "Pca").has_value());
      EXPECT_FALSE(node_of_kind(graph, "FusedMatmul").has_value());
      EXPECT_EQ(node_of_kind(graph, "numpy.fft.fft2").has_value(), fusion);
      EXPECT_EQ(node_of_kind(graph, "FresnelDiffraction").has_value(), !fusion);
      if (!fusion) {
        auto fresnel = node_of_kind(graph, "FresnelDiffraction").value();
        EXPECT_FALSE(graph[fresnel].settings.at("use_fused_f16").get<bool>());
      }
      int products = 0;
      int casts = 0;
      for (auto v : boost::make_iterator_range(vertices(graph))) {
        if (graph[v].kind == "numpy.astype")
          ++casts;
        if (graph[v].kind == "Matmul" || graph[v].kind == "numpy.matmul") {
          ++products;
          EXPECT_EQ(graph[v].settings.value("math_mode", "default"), "default");
          EXPECT_EQ(graph[v].settings.value("allow_u8_rounding", false), fusion);
        }
      }
      EXPECT_EQ(products, 2);
      EXPECT_EQ(casts, fusion ? 2 : 0);
    }
  }
  settings.recording_method = RecordingMethod::PROCESSED;
  settings.time_stride = 32;
  EXPECT_TRUE(node_of_kind(GraphBuilder(settings, registry).build(), "DualReaderBatchQueue"));
  EXPECT_EQ(ui::PipelineQueueEstimator::estimate(settings, 512, 320, 1).bytes[timing], 17 * packet);
  settings.recording_method = RecordingMethod::NONE;
  settings.pp_registration = true;
  settings.pp_registration_radius = 0.3f;
  EXPECT_TRUE(node_of_kind(GraphBuilder(settings, registry).build(), "DualReaderBatchQueue"));
  EXPECT_EQ(ui::PipelineQueueEstimator::estimate(settings, 512, 320, 1).bytes[timing], 17 * packet);
  settings.pp_registration = false;
  settings.time_window = settings.time_stride = 16;
  settings.time_z_end = 16;
  EXPECT_TRUE(node_of_kind(GraphBuilder(settings, registry).build(), "DualReaderBatchQueue"));
  EXPECT_EQ(ui::PipelineQueueEstimator::estimate(settings, 512, 320, 1).bytes[timing],
            17 * 15 * 320 * 512 * sizeof(float));
}

TEST(GraphBuilderTimingTest, BatchedPcaHonorsQueueDepthsAndFallsBackForStridedWindows) {
  auto registry = graph_registry();
  register_array_compiler(registry);
  registry.register_sync("Transpose", std::make_unique<holonp::TransposeFactory>());
  registry.register_sync("Matmul", std::make_unique<holonp::MatmulFactory>());
  registry.register_sync("Eigh", std::make_unique<holotask::syncs::EighFactory>());
  registry.register_sync("Pca", std::make_unique<holotask::syncs::PcaFactory>());
  registry.register_async("MultiReaderBatchQueue",
                          std::make_unique<holotask::asyncs::MultiReaderBatchQueueFactory>());
  auto settings        = processed_settings();
  settings.time_method = TimeMethod::PRINCIPAL_COMPONENT_ANALYSIS;
  constexpr auto pca_queue = static_cast<size_t>(ManualQueueIndex::TimeFrequencyInput);
  settings.manual_queue_depths[pca_queue] = 2;
  for (int target : {64, 768}) {
    settings.manual_queue_depths[static_cast<size_t>(ManualQueueIndex::GpuInput)] = target;
    const auto  graph = GraphBuilder(settings, registry).build();
    const auto &queue = graph[node_of_kind(graph, "MultiReaderBatchQueue").value()].settings;
    EXPECT_EQ(queue.at("output_stride"), 128);
    EXPECT_EQ(queue.at("target_capacity"), (std::max)(512, target));
    EXPECT_TRUE(node_of_kind(graph, "Eigh").has_value());
    EXPECT_TRUE(ui::PipelineQueueEstimator::estimate(settings, kFrameSize, kFrameSize, 1)
                    .active[pca_queue]);
  }
  settings.time_stride = 64;
  const auto graph     = GraphBuilder(settings, registry).build();
  EXPECT_FALSE(node_of_kind(graph, "MultiReaderBatchQueue").has_value());
  const auto input = producer(graph, node_of_kind(graph, "Pca").value()).first;
  EXPECT_EQ(graph[input].kind, "BatchQueue");
  EXPECT_EQ(graph[input].settings.at("target_capacity"), settings.manual_queue_depths[pca_queue]);
  EXPECT_TRUE(ui::PipelineQueueEstimator::estimate(settings, kFrameSize, kFrameSize, 1)
                  .active[pca_queue]);
}

TEST(GraphBuilderTimingTest, SuppressesFixedStrideLatencyWhenPlaybackSkipsWindows) {
  auto settings         = processed_settings();
  settings.pp_local_pca = true;
  settings.time_window = settings.time_stride = 4;
  settings.load_batch                         = 1;
  settings.load_end                           = 10;
  EXPECT_FALSE(settings.has_regular_preview_stride());
  settings.pp_local_pca                   = false;
  settings.pp_spatial_contrast            = true;
  settings.pp_spatial_contrast_dimensions = 3;
  EXPECT_FALSE(settings.has_regular_preview_stride());
  settings.load_end = 12;
  EXPECT_TRUE(settings.has_regular_preview_stride());
  settings.time_stride = 2;
  EXPECT_FALSE(settings.has_regular_preview_stride());
  settings.pp_spatial_contrast_dimensions = 2;
  EXPECT_TRUE(settings.has_regular_preview_stride());
}

TEST(GraphBuilderTimingTest, MatchesProcessingStrideAndExportRateForEveryLoadMethod) {
  for (auto method : {LoadMethod::READ_LIVE, LoadMethod::LOAD_IN_CPU, LoadMethod::LOAD_IN_GPU}) {
    for (int stride : {32, 64, 256}) {
      SCOPED_TRACE(static_cast<int>(method));
      SCOPED_TRACE(stride);
      auto registry        = graph_registry();
      register_array_compiler(registry);
      auto settings        = processed_settings();
      settings.load_method = method;
      settings.time_stride = stride;
      settings.manual_queue_depths[static_cast<std::size_t>(ManualQueueIndex::GpuInput)] =
          8; // Smaller than the stride: must still permit progress.
      settings.input_sampling_frequency_hz = 32000.0;
      settings.recording_method            = RecordingMethod::PROCESSED;
      settings.recording_format            = "matroska";
      settings.recording_codec             = "ffv1";
      settings.recording_path              = "timing.mkv";
      settings.recording_count             = 8;

      const auto  graph   = GraphBuilder(settings, registry).build();
      const auto &latency = graph[node_of_kind(graph, "LatencyEnd").value()].settings;
      EXPECT_EQ(latency.at("stride_frames"), stride);
      EXPECT_EQ(latency.at("window_frames"), settings.time_window);
      bool found_window    = false;
      bool found_recording = false;
      for (auto [vertex, end] = boost::vertices(graph); vertex != end; ++vertex) {
        const auto &node = graph[*vertex];
        if (node.kind == "BatchQueue" && !found_window) {
          found_window = true;
          EXPECT_EQ(node.settings.at("output_size"), 32);
          EXPECT_EQ(node.settings.at("output_stride"), stride);
          EXPECT_EQ(node.settings.at("target_capacity"), 8);
        }
        if (node.kind == "FfmpegWriter") {
          found_recording = true;
          EXPECT_DOUBLE_EQ(node.settings.at("fps").get<double>(), 32000.0 / stride);
        }
      }
      EXPECT_TRUE(found_window);
      EXPECT_TRUE(found_recording);
    }
  }
}

// ---- 3D cuts ------------------------------------------------------------------------------------

constexpr int kCutsTimeWindow = 32;

Settings cuts_settings() {
  Settings settings{};
  settings.import_source  = ImportSource::HOLOFILE;
  settings.load_method    = LoadMethod::READ_LIVE;
  settings.load_batch     = kCutsTimeWindow;
  settings.time_window    = kCutsTimeWindow;
  settings.time_stride    = kCutsTimeWindow;
  settings.time_method    = TimeMethod::FFT;
  settings.time_z_begin   = 1;
  settings.time_z_end     = 2;
  settings.time_x_begin   = 0;
  settings.time_x_end     = static_cast<int>(kFrameSize);
  settings.time_y_begin   = 1;
  settings.time_y_end     = 2;
  settings.view_3d_cuts   = true;
  settings.spacial_method = SpacialMethod::FRESNEL_DIFFRACTION;
  settings.spacial_lambda = 850e-9f;
  settings.pixel_pitch_x = settings.pixel_pitch_y = 20e-6f;
  settings.spacial_z                              = 0.1f;
  settings.pp_accumulation                        = 1;
  settings.pp_pctclip                             = true;
  settings.pp_pctclip_lower                       = 0.5f;
  settings.pp_pctclip_upper                       = 99.5f;
  settings.pp_pctclip_radius                      = 0.9f;
  settings.input_sampling_frequency_hz            = 32000.0;
  return settings;
}

TEST(GraphBuilder3DCutsTest, ShowsTheWholeSpectrumAsDepthInBothCuts) {
  std::vector<size_t>      xy_shape;
  std::vector<size_t>      xz_shape;
  std::vector<size_t>      yz_shape;
  holoflow::core::Registry registry;
  registry.register_sync("Holofile", std::make_unique<SourceFactory>());
  registry.register_sync("DisplayTensorXY", std::make_unique<DisplayFactory>(&xy_shape));
  registry.register_sync("DisplayTensorXZ", std::make_unique<DisplayFactory>(&xz_shape));
  registry.register_sync("DisplayTensorYZ", std::make_unique<DisplayFactory>(&yz_shape));
  register_processing_tasks(registry);
  register_array_compiler(registry);

  const auto settings = cuts_settings();
  GraphBuilder(settings, registry).build();

  const auto depth = static_cast<size_t>(time_transform_depth(settings));
  EXPECT_EQ(depth, static_cast<size_t>(kCutsTimeWindow));
  EXPECT_EQ(xy_shape, (std::vector<size_t>{1, kFrameSize, kFrameSize}));
  EXPECT_EQ(xz_shape, (std::vector<size_t>{1, depth, kFrameSize}));
  EXPECT_EQ(yz_shape, (std::vector<size_t>{1, kFrameSize, depth}));
}

TEST(GraphBuilder3DCutsTest, ComputesEveryBandInOneLiveCutsNode) {
  holoflow::core::Registry registry;
  registry.register_sync("Holofile", std::make_unique<SourceFactory>());
  registry.register_sync("DisplayTensorXY", std::make_unique<DisplayFactory>());
  registry.register_sync("DisplayTensorXZ", std::make_unique<DisplayFactory>());
  registry.register_sync("DisplayTensorYZ", std::make_unique<DisplayFactory>());
  register_processing_tasks(registry);
  register_array_compiler(registry);

  const auto settings   = cuts_settings();
  const auto graph      = GraphBuilder(settings, registry).build();
  int        cuts_nodes = 0;
  for (auto [vertex, end] = boost::vertices(graph); vertex != end; ++vertex) {
    const auto &node = graph[*vertex];
    if (node.kind != "SpectralCuts") {
      continue;
    }
    ++cuts_nodes;
    // The Manager sends the live bands to this exact name.
    EXPECT_EQ(node.name, kCutsNodeName);
    const auto &ranges = node.settings.at("ranges");
    EXPECT_EQ(ranges.at("z_begin"), settings.time_z_begin);
    EXPECT_EQ(ranges.at("z_end"), settings.time_z_end);
    EXPECT_EQ(ranges.at("y_begin"), settings.time_y_begin);
    EXPECT_EQ(ranges.at("x_end"), settings.time_x_end);
    EXPECT_TRUE(node.settings.at("mirror_z_band").get<bool>());
  }
  EXPECT_EQ(cuts_nodes, 1);
}

TEST(GraphBuilderTimingTest, TemporalFftReadsTheGpuWindowWithoutASecondQueue) {
  using holoflow::core::DType;
  constexpr auto pca_queue = static_cast<size_t>(ManualQueueIndex::TimeFrequencyInput);
  for (auto dtype : {DType::U8, DType::U16}) {
    holoflow::core::Registry registry;
    registry.register_sync("Holofile", std::make_unique<SourceFactory>(dtype));
    registry.register_sync("DisplayTensorXY", std::make_unique<DisplayFactory>());
    registry.register_sync("DisplayTensorXZ", std::make_unique<DisplayFactory>());
    registry.register_sync("DisplayTensorYZ", std::make_unique<DisplayFactory>());
    register_processing_tasks(registry);
    register_array_compiler(registry);
    for (auto method : {TimeMethod::FFT, TimeMethod::RFFT}) {
      auto settings = cuts_settings();
      settings.time_method = method;
      settings.manual_queue_depths[pca_queue] = 23;
      const auto graph = GraphBuilder(settings, registry).build();
      const auto fft = node_of_kind(graph, method == TimeMethod::FFT ? "numpy.fft.fft"
                                                                     : "numpy._r2c").value();
      const auto cast = producer(graph, fft).first;
      ASSERT_EQ(graph[cast].kind, "numpy.astype");
      const auto view = producer(graph, cast).first;
      ASSERT_EQ(graph[view].kind, "Reshape");
      EXPECT_FALSE(graph[view].settings.at("copy").get<bool>());
      EXPECT_EQ(graph[view].settings.at("shape"),
                (nlohmann::json{1, kCutsTimeWindow, kFrameSize, kFrameSize}));
      const auto input = producer(graph, view).first;
      ASSERT_EQ(graph[input].kind, "BatchQueue");
      EXPECT_EQ(graph[input].settings.at("output_size"), kCutsTimeWindow);
      const auto estimate = ui::PipelineQueueEstimator::estimate(
          settings, kFrameSize, kFrameSize, dtype == DType::U8 ? 1 : 2);
      EXPECT_TRUE(estimate.active[static_cast<size_t>(ManualQueueIndex::GpuInput)]);
      EXPECT_FALSE(estimate.active[pca_queue]);
      EXPECT_EQ(estimate.bytes[pca_queue], 0);
    }
  }
}

TEST(GraphBuilder3DCutsTest, RejectsCutRangesOutsideTheImage) {
  holoflow::core::Registry registry;
  registry.register_sync("Holofile", std::make_unique<SourceFactory>());
  registry.register_sync("DisplayTensorXY", std::make_unique<DisplayFactory>());
  registry.register_sync("DisplayTensorXZ", std::make_unique<DisplayFactory>());
  registry.register_sync("DisplayTensorYZ", std::make_unique<DisplayFactory>());
  register_processing_tasks(registry);
  register_array_compiler(registry);

  auto settings       = cuts_settings();
  settings.time_x_end = static_cast<int>(kFrameSize) + 1;

  EXPECT_THROW(GraphBuilder(settings, registry).build(), std::invalid_argument);
}

} // namespace
} // namespace holovibes::pipeline
