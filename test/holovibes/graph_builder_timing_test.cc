// Copyright 2026 Digital Holography Foundation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

#include <QImage>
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

#include "pipeline/graph_builder.hh"
#include "pipeline/graph_builder_tasks.hh"
#include "pipeline/settings.hh"

// Graph construction serializes UI sinks too. Keep this inference test independent
// of widget implementations; their settings do not affect the processing cadence.
namespace holovibes::tasks::sinks {
void to_json(nlohmann::json &j, const DisplayTensorSettings &) { j = nlohmann::json::object(); }
void to_json(nlohmann::json &j, const DisplaySignalHistorySettings &) {
  j = nlohmann::json::object();
}
void to_json(nlohmann::json &j, const DisplayZernikeCoefficientsSettings &) {
  j = nlohmann::json::object();
}
} // namespace holovibes::tasks::sinks

namespace holovibes::pipeline {
namespace {

// Only the file reader and UI display are replaced; all processing inference is real.
class SourceFactory final : public holoflow::core::ISyncTaskFactory {
public:
  explicit SourceFactory(holoflow::core::DType dtype, std::size_t width = 4, std::size_t height = 4)
      : dtype_(dtype), width_(width), height_(height) {}

  holoflow::core::InferResult infer(std::span<const holoflow::core::TDesc>,
                                    const nlohmann::json &settings) const override {
    using namespace holoflow::core;
    const auto source = settings.get<holotask::sources::HolofileSettings>();
    const auto location =
        source.load_kind == holotask::sources::HolofileSettings::LoadKind::GPUCached
            ? MemLoc::Device
            : MemLoc::Host;
    return {.input_descs   = {},
            .output_descs  = {TDesc({static_cast<size_t>(source.batch_size), height_, width_},
                                    dtype_, location)},
            .in_place      = {},
            .owned_inputs  = {},
            .owned_outputs = {false},
            .kind          = TaskKind::Sync};
  }
  std::unique_ptr<holoflow::core::ISyncTask>
  create(std::span<const holoflow::core::TDesc>, const nlohmann::json &,
         const holoflow::core::SyncCreateCtx &) const override {
    return nullptr;
  }

private:
  holoflow::core::DType dtype_;
  std::size_t           width_;
  std::size_t           height_;
};

class DiscardDisplay final : public holoflow::core::ISyncTask {
public:
  holoflow::core::OpResult execute(holoflow::core::SyncCtx &) override {
    return holoflow::core::OpResult::Ok;
  }
};

class DisplayFactory final : public holoflow::core::ISyncTaskFactory {
public:
  holoflow::core::InferResult infer(std::span<const holoflow::core::TDesc> inputs,
                                    const nlohmann::json &) const override {
    return {.input_descs   = {inputs.begin(), inputs.end()},
            .output_descs  = {},
            .in_place      = {},
            .owned_inputs  = {false},
            .owned_outputs = {},
            .kind          = holoflow::core::TaskKind::Sync};
  }
  std::unique_ptr<holoflow::core::ISyncTask>
  create(std::span<const holoflow::core::TDesc>, const nlohmann::json &,
         const holoflow::core::SyncCreateCtx &) const override {
    return std::make_unique<DiscardDisplay>();
  }
};

using Graph  = holoflow::core::GraphSpec;
using Vertex = Graph::vertex_descriptor;

holoflow::core::Registry
graph_registry(std::unique_ptr<holoflow::core::ISyncTaskFactory> source =
                   std::make_unique<SourceFactory>(holoflow::core::DType::U8)) {
  holoflow::core::Registry registry;
  registry.register_sync("Holofile", std::move(source));
  registry.register_sync("DisplayTensorXY", std::make_unique<DisplayFactory>());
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
  settings.import_source      = ImportSource::HOLOFILE;
  settings.load_method        = LoadMethod::READ_LIVE;
  settings.load_batch         = 16;
  settings.time_window        = 32;
  settings.time_stride        = 32;
  settings.time_method        = TimeMethod::FFT;
  settings.time_z_begin       = 1;
  settings.time_z_end         = 2;
  settings.spacial_method     = SpacialMethod::FRESNEL_DIFFRACTION;
  settings.spacial_lambda     = 850e-9f;
  settings.spacial_pixel_size = 20e-6f;
  settings.spacial_z          = 0.1f;
  settings.pp_accumulation    = 1;
  settings.recording_method   = RecordingMethod::PROCESSED;
  settings.recording_format   = "png";
  settings.recording_path     = "average.png";
  settings.recording_count    = 32;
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
  auto settings = processed_settings();
  settings.pp_pctclip = true;
  settings.pp_pctclip_radius = 0.9f;
  settings.pp_pctclip_lower = 1.0f;
  settings.pp_pctclip_upper = 99.0f;
  settings.recording_motion_compensation = true;
  const auto graph = GraphBuilder(settings, registry).build();
  const auto preview = node_of_kind(graph, "DisplayTensorXY").value();
  const auto writer = node_of_kind(graph, "AverageImageWriter").value();
  const auto capture = node_of_kind(graph, "ExportRegistration").value();
  const auto preview_clip = upstream_port(graph, preview, "PctClip").first;
  const auto export_clip = upstream_port(graph, writer, "PctClip").first;
  EXPECT_EQ(graph[export_clip].settings, graph[preview_clip].settings);
  EXPECT_EQ(producer(graph, export_clip), std::make_pair(capture, 0));
  EXPECT_EQ(upstream_port(graph, writer, "ExportRegistration", 1), std::make_pair(capture, 1));
}

TEST(GraphBuilderTest, RawImagesUseSensorRangeWithAndWithoutMotionCompensation) {
  auto registry =
      graph_registry(std::make_unique<SourceFactory>(holoflow::core::DType::U16, 16, 16));
  auto settings = processed_settings();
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

      const auto graph           = GraphBuilder(settings, registry).build();
      bool       found_window    = false;
      bool       found_recording = false;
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

} // namespace
} // namespace holovibes::pipeline
