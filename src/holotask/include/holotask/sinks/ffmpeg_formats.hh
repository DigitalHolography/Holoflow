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
#pragma once

#include <array>
#include <span>
#include <string_view>

namespace holotask::sinks {

struct FfmpegCodecInfo {
  std::string_view label;
  std::string_view name;
};

struct FfmpegFormatInfo {
  std::string_view                 label;
  std::string_view                 name;
  std::string_view                 extension;
  std::span<const FfmpegCodecInfo> codecs;
};

inline constexpr std::array<FfmpegCodecInfo, 3> kMp4Codecs{
    {{"MPEG-4", "mpeg4"}, {"H.264", "libopenh264"}, {"MJPEG", "mjpeg"}}};
inline constexpr std::array<FfmpegCodecInfo, 3> kAviCodecs{
    {{"MPEG-4", "mpeg4"}, {"MJPEG", "mjpeg"}, {"FFV1", "ffv1"}}};
inline constexpr std::array<FfmpegCodecInfo, 4> kMatroskaCodecs{
    {{"MPEG-4", "mpeg4"}, {"H.264", "libopenh264"}, {"FFV1", "ffv1"}, {"VP9", "libvpx-vp9"}}};
inline constexpr std::array<FfmpegCodecInfo, 1> kWebmCodecs{{{"VP9", "libvpx-vp9"}}};

inline constexpr std::array<FfmpegFormatInfo, 8> kFfmpegFormats{{
    {"Holo", "holo", "holo", {}},
    {"NumPy", "npy", "npy", {}},
    {"PNG", "png", "png", {}},
    {"JPG", "jpg", "jpg", {}},
    {"MP4", "mp4", "mp4", kMp4Codecs},
    {"AVI", "avi", "avi", kAviCodecs},
    {"Matroska", "matroska", "mkv", kMatroskaCodecs},
    {"WebM", "webm", "webm", kWebmCodecs},
}};

inline const FfmpegFormatInfo *ffmpeg_format(std::string_view name) {
  for (const auto &format : kFfmpegFormats)
    if (format.name == name)
      return &format;
  return nullptr;
}

inline bool ffmpeg_codec_is_compatible(std::string_view format, std::string_view codec) {
  const auto *info = ffmpeg_format(format);
  if (info == nullptr)
    return false;
  for (const auto &candidate : info->codecs)
    if (candidate.name == codec)
      return true;
  return false;
}

} // namespace holotask::sinks
