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

#include "ui/source_info_reader.hh"

#include <QTemporaryFile>
#include <gtest/gtest.h>

TEST(SourceInfoReader, ReadsSelectedCameraSection) {
  QTemporaryFile file;
  ASSERT_TRUE(file.open());
  ASSERT_GT(
      file.write(R"({"s710":{"Width":1024,"Height":512,"BufferPartCount":7,"PixelFormat":"Mono8"},
                       "s711":{"Width":2048,"Height":512,"FinalHeight":1024},
                       "s991":{"Width":512,"Height":512,"PixelFormat":"Mono16"}})"),
      0);
  file.flush();

  const auto s710 = holovibes::ui::read_camera_source_info(
      file.fileName().toStdString(), QStringLiteral("Ametek S710 Euresys Coaxlink Octo"));
  EXPECT_EQ(s710.width, 1024);
  EXPECT_EQ(s710.height, 512);
  EXPECT_EQ(s710.camera_batch_size, 7);
  EXPECT_EQ(s710.bits_per_pixel, 8);

  const auto s711 = holovibes::ui::read_camera_source_info(
      file.fileName().toStdString(), QStringLiteral("Ametek S711 Euresys Coaxlink QSFP+"));
  EXPECT_EQ(s711.camera_batch_size, 1);
  EXPECT_EQ(s711.height, 1024);
  EXPECT_EQ(s711.bits_per_pixel, 8);

  const auto s991 = holovibes::ui::read_camera_source_info(
      file.fileName().toStdString(), QStringLiteral("Ametek S991 Euresys Coaxlink QSFP+"));
  EXPECT_EQ(s991.bits_per_pixel, 16);

  holovibes::ui::SourceInfoCache cache;
  EXPECT_EQ(cache
                .camera(file.fileName().toStdString(),
                        QStringLiteral("Ametek S710 Euresys Coaxlink Octo"))
                .width,
            1024);
  EXPECT_EQ(cache
                .camera(file.fileName().toStdString(),
                        QStringLiteral("Ametek S711 Euresys Coaxlink QSFP+"))
                .width,
            2048);
}

TEST(SourceInfoReader, RejectsInvalidCameraDimensions) {
  QTemporaryFile file;
  ASSERT_TRUE(file.open());
  ASSERT_GT(file.write(R"({"s710":{"Width":0,"Height":512}})"), 0);
  file.flush();

  EXPECT_THROW(
      holovibes::ui::read_camera_source_info(file.fileName().toStdString(),
                                             QStringLiteral("Ametek S710 Euresys Coaxlink Octo")),
      std::runtime_error);
}
