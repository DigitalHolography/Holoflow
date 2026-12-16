// Copyright 2026 Digital Holography Foundation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "graph_builder_fakes.hh"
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

using test_support::DisplayFactory;
using test_support::kFrameSize;
using test_support::register_processing_tasks;
using test_support::SourceFactory;

TEST(GraphBuilderTimingTest, MatchesProcessingStrideAndExportRateForEveryLoadMethod) {
  for (auto method : {LoadMethod::READ_LIVE, LoadMethod::LOAD_IN_CPU, LoadMethod::LOAD_IN_GPU}) {
    for (int stride : {32, 64, 256}) {
      SCOPED_TRACE(static_cast<int>(method));
      SCOPED_TRACE(stride);
      holoflow::core::Registry registry;
      registry.register_sync("Holofile", std::make_unique<SourceFactory>());
      registry.register_sync("DisplayTensorXY", std::make_unique<DisplayFactory>());
      register_processing_tasks(registry);

      Settings settings{};
      settings.import_source      = ImportSource::HOLOFILE;
      settings.load_method        = method;
      settings.load_batch         = 16; // Deliberately different from the analysis window.
      settings.time_window        = 32;
      settings.time_stride        = stride;
      settings.time_method        = TimeMethod::FFT;
      settings.time_z_begin       = 1;
      settings.time_z_end         = 2;
      settings.spacial_method     = SpacialMethod::FRESNEL_DIFFRACTION;
      settings.spacial_lambda     = 850e-9f;
      settings.spacial_pixel_size = 20e-6f;
      settings.spacial_z          = 0.1f;
      settings.pp_accumulation    = 1;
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

// ---- 3D cuts ------------------------------------------------------------------------------------

constexpr int kCutsTimeWindow = 32;

Settings cuts_settings() {
  Settings settings{};
  settings.import_source               = ImportSource::HOLOFILE;
  settings.load_method                 = LoadMethod::READ_LIVE;
  settings.load_batch                  = kCutsTimeWindow;
  settings.time_window                 = kCutsTimeWindow;
  settings.time_stride                 = kCutsTimeWindow;
  settings.time_method                 = TimeMethod::FFT;
  settings.time_z_begin                = 1;
  settings.time_z_end                  = 2;
  settings.time_x_begin                = 0;
  settings.time_x_end                  = static_cast<int>(kFrameSize);
  settings.time_y_begin                = 1;
  settings.time_y_end                  = 2;
  settings.view_3d_cuts                = true;
  settings.spacial_method              = SpacialMethod::FRESNEL_DIFFRACTION;
  settings.spacial_lambda              = 850e-9f;
  settings.spacial_pixel_size          = 20e-6f;
  settings.spacial_z                   = 0.1f;
  settings.pp_accumulation             = 1;
  settings.pp_pctclip                  = true;
  settings.pp_pctclip_lower            = 0.5f;
  settings.pp_pctclip_upper            = 99.5f;
  settings.pp_pctclip_radius           = 0.9f;
  settings.input_sampling_frequency_hz = 32000.0;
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
