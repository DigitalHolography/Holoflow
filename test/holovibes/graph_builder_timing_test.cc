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
#include <chrono>
#include <gtest/gtest.h>
#include <thread>

#include "holofile/holofile.hh"
#include "holoflow/runtime/compiler.hh"
#include "holoflow/runtime/graph_exec.hh"
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>

#include <stdexcept>
#include <vector>

#include "graph_builder_fakes.hh"
#include "holoflow/runtime/probes.hh"
#include "pipeline/graph_builder.hh"
#include "pipeline/graph_builder_tasks.hh"
#include "pipeline/settings.hh"

#include "pipeline/manager.hh"
#include "pipeline/preview_latency.hh"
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
  registry.register_sync("DisplayTensorXY", std::make_unique<DisplayFactory>(nullptr, presented));
  holoflow::runtime::register_probes(registry);
  registry.register_sync("Memcpy", std::make_unique<holotask::syncs::MemcpyFactory>());
  registry.register_sync("Conversion", std::make_unique<holotask::syncs::ConversionFactory>());
  registry.register_sync("Reshape", std::make_unique<holonp::ReshapeFactory>());
  registry.register_sync("FFT", std::make_unique<holonp::FFTFactory>());
  registry.register_sync("Slice", std::make_unique<holonp::SliceFactory>());
  registry.register_sync("Copy", std::make_unique<holonp::CopyFactory>());
  registry.register_sync("Concatenate", std::make_unique<holonp::ConcatenateFactory>());
  registry.register_sync("FresnelDiffraction",
                         std::make_unique<holotask::syncs::FresnelDiffractionFactory>());
  registry.register_sync("Mean", std::make_unique<holonp::MeanFactory>());
  registry.register_sync("FfmpegWriter", std::make_unique<holotask::sinks::FfmpegFactory>());
  registry.register_async("BatchQueue", std::make_unique<holotask::asyncs::BatchQueueFactory>());
  registry.register_async("DualReaderBatchQueue",
                          std::make_unique<holotask::asyncs::DualReaderBatchQueueFactory>());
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

TEST(GraphBuilderTest, SelectsNativeOrNumpyFresnelForProcessedImages) {
  auto registry = graph_registry();
  auto settings = processed_settings();
  for (bool use_numpy : {false, true}) {
    SCOPED_TRACE(use_numpy);
    settings.fresnel_use_numpy = use_numpy;
    const auto graph           = GraphBuilder(settings, registry).build();
    const auto writer          = node_of_kind(graph, "AverageImageWriter").value();
    EXPECT_EQ(node_of_kind(graph, "FresnelDiffraction").has_value(), !use_numpy);
    EXPECT_EQ(node_of_kind(graph, "Meshgrid").has_value(), use_numpy);
    EXPECT_EQ(upstream_port(graph, writer, use_numpy ? "FFT2" : "FresnelDiffraction").second, 0);
  }
}

TEST(GraphBuilderTest, PreservesIndependentFresnelPitchesForBothImplementations) {
  auto registry          = graph_registry();
  auto settings          = processed_settings();
  settings.pixel_pitch_x = 6.75e-6f;
  settings.pixel_pitch_y = 20e-6f;
  const auto  native     = GraphBuilder(settings, registry).build();
  const auto &fresnel    = native[node_of_kind(native, "FresnelDiffraction").value()].settings;
  EXPECT_FLOAT_EQ(fresnel.at("dx").get<float>(), settings.pixel_pitch_x);
  EXPECT_FLOAT_EQ(fresnel.at("dy").get<float>(), settings.pixel_pitch_y);
  settings.fresnel_use_numpy = true;
  const auto numpy           = GraphBuilder(settings, registry).build();
  const auto grid            = node_of_kind(numpy, "Meshgrid").value();
  EXPECT_FLOAT_EQ(numpy[producer(numpy, grid, 0).first].settings.at("step").get<float>(),
                  settings.pixel_pitch_x);
  EXPECT_FLOAT_EQ(numpy[producer(numpy, grid, 1).first].settings.at("step").get<float>(),
                  settings.pixel_pitch_y);
}

void register_cao(holoflow::core::Registry &registry) {
  using namespace holotask::syncs;
  registry.register_sync("ShortTimeFresnelDiffraction",
                         std::make_unique<ShortTimeFresnelDiffractionFactory>());
  registry.register_sync("CausalSlidingAverage", std::make_unique<CausalSlidingAverageFactory>());
  registry.register_sync("ShackHartmannSlopes", std::make_unique<ShackHartmannSlopesFactory>());
  registry.register_sync("ZernikeFromSlopes", std::make_unique<ZernikeFromSlopesFactory>());
  registry.register_sync("ZernikePhase", std::make_unique<ZernikePhaseFactory>());
  registry.register_sync("CorrectPhase", std::make_unique<CorrectPhaseFactory>());
  registry.register_sync("DisplayZernikeCoefficients", std::make_unique<DisplayFactory>());
  registry.register_async("ZernikeDefocusZProp", std::make_unique<ZernikeDefocusZPropFactory>());
  registry.register_sync("DisplaySignalHistory", std::make_unique<DisplayFactory>());
  registry.register_sync("Flatfield", std::make_unique<FlatfieldFactory>());
  registry.register_sync("Divide", std::make_unique<holonp::DivideFactory>());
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

TEST(GraphBuilderTest, LiveFocusReachesPreviewAcrossCaoAndBothFlatfields) {
  QTemporaryDir directory;
  ASSERT_TRUE(directory.isValid());
  test_support::PreviewFrames presented;
  auto                        registry =
      graph_registry(std::make_unique<holotask::sources::HolofileFactory>(), &presented);
  register_cao(registry);
  auto settings = focus_fixture(directory);
  ASSERT_FALSE(settings.focus_requires_graph_update());
  for (bool numpy : {false, true}) {
    SCOPED_TRACE(numpy);
    presented.frames.clear();
    presented.focus.store(0.f);
    settings.fresnel_use_numpy         = numpy;
    settings.pp_accumulation           = numpy ? 1 : 3;
    auto                         graph = GraphBuilder(settings, registry).build();
    holoflow::runtime::Compiler  compiler(registry, {.dump_dot_on_failure = false});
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
  register_cao(registry);
  auto settings                     = processed_settings();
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

TEST(GraphBuilderTimingTest, BatchedPcaHonorsQueueDepthsAndFallsBackForStridedWindows) {
  auto registry = graph_registry();
  registry.register_sync("Transpose", std::make_unique<holonp::TransposeFactory>());
  registry.register_sync("Matmul", std::make_unique<holonp::MatmulFactory>());
  registry.register_sync("Eigh", std::make_unique<holotask::syncs::EighFactory>());
  registry.register_sync("Pca", std::make_unique<holotask::syncs::PcaFactory>());
  registry.register_async("MultiReaderBatchQueue",
                          std::make_unique<holotask::asyncs::MultiReaderBatchQueueFactory>());
  auto settings        = processed_settings();
  settings.time_method = TimeMethod::PRINCIPAL_COMPONENT_ANALYSIS;
  settings.manual_queue_depths[static_cast<size_t>(ManualQueueIndex::TimeFrequencyInput)] = 2;
  for (int target : {64, 768}) {
    settings.manual_queue_depths[static_cast<size_t>(ManualQueueIndex::GpuInput)] = target;
    const auto  graph = GraphBuilder(settings, registry).build();
    const auto &queue = graph[node_of_kind(graph, "MultiReaderBatchQueue").value()].settings;
    EXPECT_EQ(queue.at("output_stride"), 128);
    EXPECT_EQ(queue.at("target_capacity"), (std::max)(512, target));
    EXPECT_TRUE(node_of_kind(graph, "Eigh").has_value());
  }
  settings.time_stride = 64;
  const auto graph     = GraphBuilder(settings, registry).build();
  EXPECT_FALSE(node_of_kind(graph, "MultiReaderBatchQueue").has_value());
  EXPECT_TRUE(node_of_kind(graph, "Pca").has_value());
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

TEST(GraphBuilderTimingTest, CopiesCameraSamplesBetweenTheInputAndTimeFrequencyQueues) {
  // The FFT reads the U8 samples, so no conversion separates the two queues. A view reshape would
  // make both queues own the same buffer and the graph would not compile.
  holoflow::core::Registry registry;
  registry.register_sync("Holofile", std::make_unique<SourceFactory>());
  registry.register_sync("DisplayTensorXY", std::make_unique<DisplayFactory>());
  registry.register_sync("DisplayTensorXZ", std::make_unique<DisplayFactory>());
  registry.register_sync("DisplayTensorYZ", std::make_unique<DisplayFactory>());
  register_processing_tasks(registry);

  const auto graph       = GraphBuilder(cuts_settings(), registry).build();
  int        conversions = 0;
  int        reshapes    = 0;
  for (auto [vertex, end] = boost::vertices(graph); vertex != end; ++vertex) {
    const auto &node = graph[*vertex];
    if (node.kind == "Conversion" && node.settings.at("target") == "F32" &&
        node.settings.at("strategy") == "Real") {
      ++conversions;
    }
    // The [1, T, Hy, Hx] reshape in front of the time-frequency queue.
    if (node.kind == "Reshape" && node.settings.at("shape").size() == 4 &&
        node.settings.at("shape").at(1) == kCutsTimeWindow) {
      ++reshapes;
      EXPECT_TRUE(node.settings.at("copy").get<bool>());
    }
  }
  EXPECT_EQ(conversions, 0);
  EXPECT_EQ(reshapes, 1);
}

TEST(GraphBuilder3DCutsTest, RejectsCutRangesOutsideTheImage) {
  holoflow::core::Registry registry;
  registry.register_sync("Holofile", std::make_unique<SourceFactory>());
  registry.register_sync("DisplayTensorXY", std::make_unique<DisplayFactory>());
  registry.register_sync("DisplayTensorXZ", std::make_unique<DisplayFactory>());
  registry.register_sync("DisplayTensorYZ", std::make_unique<DisplayFactory>());
  register_processing_tasks(registry);

  auto settings       = cuts_settings();
  settings.time_x_end = static_cast<int>(kFrameSize) + 1;

  EXPECT_THROW(GraphBuilder(settings, registry).build(), std::invalid_argument);
}

} // namespace
} // namespace holovibes::pipeline
