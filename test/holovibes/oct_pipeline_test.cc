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

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "graph_builder_fakes.hh"
#include "pipeline/oct_pipeline.hh"

namespace holovibes::pipeline {
namespace {

using test_support::DisplayFactory;
using test_support::kFrameSize;
using test_support::register_processing_tasks;
using test_support::SourceFactory;

constexpr int   kRecordingFrames = 8;
constexpr int   kWindow          = 4;
constexpr float kWavelength      = 851e-9f;

const OctSource kSource{.width  = static_cast<int>(kFrameSize),
                        .height = static_cast<int>(kFrameSize),
                        .frames = kRecordingFrames};

std::vector<holoflow::core::NodeSpec> nodes_of(const holoflow::core::GraphSpec &graph) {
  std::vector<holoflow::core::NodeSpec> nodes;
  for (const auto vertex : boost::make_iterator_range(boost::vertices(graph))) {
    nodes.push_back(graph[vertex]);
  }
  return nodes;
}

} // namespace

TEST(OctPipelineTest, BuildsTheTemporalFftChain) {
  std::vector<size_t>      volume_shape;
  holoflow::core::Registry registry;
  registry.register_sync("Holofile", std::make_unique<SourceFactory>());
  registry.register_sync(std::string(kOctVolumeKind),
                         std::make_unique<DisplayFactory>(&volume_shape));
  register_processing_tasks(registry);

  const OctSettings settings{.window = kWindow};
  const auto        nodes =
      nodes_of(build_oct_graph(registry, "recording.holo", kSource, settings, kWavelength));

  std::vector<std::string> kinds;
  for (const auto &node : nodes) {
    kinds.push_back(node.kind);
  }
  EXPECT_EQ(kinds, (std::vector<std::string>{"Holofile", "Memcpy", "Conversion", "AngularSpectrum",
                                             "FFT", "Abs", std::string(kOctVolumeKind)}));

  const auto source = nodes[0].settings.get<holotask::sources::HolofileSettings>();
  // One window per batch over the whole recording, paced to the playback rate in windows/s.
  EXPECT_EQ(source.start_frame, 0);
  EXPECT_EQ(source.end_frame, kRecordingFrames);
  EXPECT_EQ(source.batch_size, kWindow);
  EXPECT_EQ(source.max_fps, settings.playback_fps * kWindow);
  EXPECT_FALSE(source.keep_cursor);

  const auto propagation = nodes[3].settings.get<holotask::syncs::AngularSpectrumSettings>();
  EXPECT_FLOAT_EQ(propagation.lambda, kWavelength);
  EXPECT_FLOAT_EQ(propagation.z, 0.002f);
  EXPECT_FLOAT_EQ(propagation.dx, 12e-6f);
  EXPECT_FLOAT_EQ(propagation.dy, 12e-6f);
  ASSERT_TRUE(propagation.filter.has_value());
  EXPECT_EQ(propagation.filter->r_inner, 20);
  EXPECT_EQ(propagation.filter->r_outer, 362);

  EXPECT_EQ(nodes[4].settings.get<holonp::FFTSettings>().axis, 0);
  EXPECT_EQ(volume_shape,
            (std::vector<size_t>{static_cast<size_t>(kWindow), kFrameSize, kFrameSize}));
}

TEST(OctPipelineTest, RejectsWindowLongerThanRecording) {
  EXPECT_THROW(validate_oct_settings({.window = 2 * kRecordingFrames}, kSource),
               std::invalid_argument);
}

TEST(OctPipelineTest, RejectsOddDimensions) {
  OctSource odd = kSource;
  odd.width     = 5;
  EXPECT_THROW(validate_oct_settings({.window = kWindow}, odd), std::invalid_argument);
}

TEST(OctPipelineTest, RejectsWorkingSetAboveCap) {
  constexpr int kLargeSide = 1024;
  EXPECT_THROW(
      validate_oct_settings({.window = kLargeSide},
                            {.width = kLargeSide, .height = kLargeSide, .frames = kLargeSide}),
      std::invalid_argument);
}

TEST(OctPipelineTest, CountsEveryStageOfTheWorkingSet) {
  // The Angular Spectrum output alone is exactly at the cap; the FFT output, the F32 input and the
  // volumes come on top of it.
  constexpr int kSide       = 1024;
  constexpr int kLongWindow = 512;
  EXPECT_THROW(validate_oct_settings({.window = kLongWindow},
                                     {.width = kSide, .height = kSide, .frames = kLongWindow}),
               std::invalid_argument);
}

TEST(OctPipelineTest, SettingsRoundTripThroughJson) {
  const OctSettings settings{.window           = 256,
                             .temporal_focus_m = 0.003,
                             .temporal_pitch_m = 10e-6,
                             .filter           = std::nullopt,
                             .playback         = false,
                             .playback_fps     = 5};
  EXPECT_EQ(nlohmann::json(settings).get<OctSettings>(), settings);
}

} // namespace holovibes::pipeline
