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

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <vector>

#include "holofile/holofile.hh"
#include "pipeline/oct_session.hh"

namespace holovibes::pipeline {

namespace {

constexpr uint32_t kSide        = 4;
constexpr uint32_t kFrames      = 8;
constexpr int      kWindow      = 4;
constexpr uint16_t kBitsPerByte = 8;
constexpr float    kWavelength  = 851e-9f;

/// Writes an 8-bit recording whose pixels vary over space and time.
std::filesystem::path write_recording(const std::string &name) {
  const auto path = std::filesystem::temp_directory_path() / name;

  holofile::Header header{};
  header.magic_number       = holofile::Header::MAGIC_NUMBER_LE;
  header.version            = holofile::Header::CURRENT_VERSION;
  header.bits_per_pixel     = kBitsPerByte;
  header.frame_width        = kSide;
  header.frame_height       = kSide;
  header.frame_count        = kFrames;
  header.data_size_in_bytes = kSide * kSide * kFrames;
  header.endianness         = holofile::Header::LITTLE_ENDIAN;

  std::vector<uint8_t> pixels(header.data_size_in_bytes);
  for (size_t i = 0; i < pixels.size(); ++i) {
    pixels[i] = static_cast<uint8_t>((i * 37) % 251);
  }
  holofile::Writer writer(path.string(), header,
                          holofile::Footer{.pipeline_settings = nlohmann::json::object()});
  writer.write_frames(pixels.data(), kFrames);
  writer.write_footer();
  return path;
}

OctSettings small_window() {
  OctSettings settings;
  settings.window = kWindow;
  settings.filter = std::nullopt;
  return settings;
}

} // namespace

TEST(OctSessionTest, ReconstructsOneWindowIntoAVolume) {
  const auto path = write_recording("oct_session_reconstruct.holo");
  OctSession session;

  session.reconstruct(path, small_window(), kWavelength);

  EXPECT_EQ(session.first_frame(), 0);
  EXPECT_EQ(session.geometry().depth(), kWindow);
  EXPECT_EQ(session.geometry().height(), static_cast<int>(kSide));
  EXPECT_EQ(session.geometry().width(), static_cast<int>(kSide));

  const OctCut     cut   = session.geometry().xy({.begin = 1, .end = 2});
  const QByteArray plane = session.slice(cut);
  ASSERT_EQ(plane.size(), static_cast<qsizetype>(cut.width * cut.height * sizeof(float)));
  std::vector<float> values(cut.width * cut.height);
  std::memcpy(values.data(), plane.constData(), plane.size());
  for (float value : values) {
    EXPECT_TRUE(std::isfinite(value));
  }
}

TEST(OctSessionTest, AdvanceWrapsWhenNoFullWindowRemains) {
  const auto path = write_recording("oct_session_advance.holo");
  OctSession session;
  session.reconstruct(path, small_window(), kWavelength);

  session.advance();
  EXPECT_EQ(session.first_frame(), kWindow);
  session.advance();
  EXPECT_EQ(session.first_frame(), 0);
}

} // namespace holovibes::pipeline
