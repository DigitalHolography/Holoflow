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

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <thread>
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
// Generous bound for a few 4 x 4 windows; only reached when playback is broken.
constexpr std::chrono::seconds kPlaybackTimeout{10};
// Several window periods at the test playback rate.
constexpr std::chrono::milliseconds kQuietPeriod{300};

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

/// Counts the volumes a session reports, and waits for a given count.
class VolumeCounter {
public:
  OctSession::VolumeCallback callback() {
    return [this]() {
      {
        const std::lock_guard lock(mutex_);
        ++count_;
      }
      changed_.notify_all();
    };
  }

  int count() {
    const std::lock_guard lock(mutex_);
    return count_;
  }

  bool wait_for(int count) {
    std::unique_lock lock(mutex_);
    return changed_.wait_for(lock, kPlaybackTimeout, [&] { return count_ >= count; });
  }

private:
  std::mutex              mutex_;
  std::condition_variable changed_;
  int                     count_ = 0;
};

} // namespace

TEST(OctSessionTest, ReconstructsTheFirstWindowIntoAVolume) {
  const auto path = write_recording("oct_session_reconstruct.holo");
  OctSession session;

  session.start(path, small_window(), kWavelength, [] {});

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

TEST(OctSessionTest, PlaybackKeepsReconstructingWindows) {
  const auto    path = write_recording("oct_session_playback.holo");
  VolumeCounter volumes;
  OctSession    session;

  session.start(path, small_window(), kWavelength, volumes.callback());

  // More volumes than the recording holds windows: playback wrapped to the start.
  EXPECT_TRUE(volumes.wait_for(static_cast<int>(kFrames) / kWindow + 2));
}

TEST(OctSessionTest, PauseHoldsTheVolumeUntilResume) {
  const auto    path = write_recording("oct_session_pause.holo");
  VolumeCounter volumes;
  OctSession    session;
  session.start(path, small_window(), kWavelength, volumes.callback());

  session.pause();
  const int paused_at = volumes.count();
  std::this_thread::sleep_for(kQuietPeriod);
  EXPECT_EQ(volumes.count(), paused_at);

  session.resume();
  EXPECT_TRUE(volumes.wait_for(paused_at + 1));
}

} // namespace holovibes::pipeline
