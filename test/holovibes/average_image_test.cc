// Copyright 2026 Digital Holography Foundation
//
// Licensed under the Apache License, Version 2.0.

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <QFile>
#include <QImage>
#include <QTemporaryDir>

#include "curaii/cuda.hh"
#include "holoflow/core/tasks.hh"
#include "holoflow/core/tensor.hh"
#include "holoflow_event/router.hh"
#include "tasks/sinks/average_image.hh"

namespace {

using holoflow::core::DType;
using holoflow::core::MemLoc;
using holoflow::core::OpResult;
using holoflow::core::Storage;
using holoflow::core::TDesc;
using holoflow::core::TView;

class AverageImageHarness {
public:
  AverageImageHarness(const std::string &path, int count, bool start = true)
      : image_desc_({1, 2, 3}, DType::U8, MemLoc::Host), valid_desc_({1}, DType::U8, MemLoc::Host),
        image_storage_{MemLoc::Host, image_.size(), reinterpret_cast<std::byte *>(image_.data())},
        valid_storage_{MemLoc::Host, sizeof(valid_), reinterpret_cast<std::byte *>(&valid_)},
        handles_(router_.bind_node("record")) {
    const holovibes::tasks::sinks::AverageImageSettings settings{
        .path = path, .count = count, .format = "png", .output_16bit = false};
    const std::array input_descs{image_desc_, valid_desc_};
    task_ = factory_.create(input_descs, settings, {});
    if (start)
      send({{"type", "start_recording"}, {"record_path", path}});
  }

  void send(nlohmann::json event) {
    if (!router_.ui_try_send("record", std::move(event)))
      throw std::runtime_error("failed to enqueue recording event");
    router_.tick();
  }

  OpResult execute(std::uint8_t value, bool valid) {
    image_.fill(value);
    valid_ = valid ? std::uint8_t{1} : std::uint8_t{0};
    std::array inputs{TView{image_desc_, &image_storage_}, TView{valid_desc_, &valid_storage_}};
    std::array<TView, 0>    outputs{};
    std::atomic<bool>       cancelled{false};
    holoflow::core::SyncCtx ctx{inputs, outputs, &cancelled, &handles_.out, &handles_.in};
    const auto              result = task_->execute(ctx);
    router_.tick();
    return result;
  }

  std::optional<holoflow_event::Event> terminal_event() {
    while (auto event = router_.ui_try_receive()) {
      const auto type = event->data.value("type", std::string{});
      if (type == "recording_finished" || type == "recording_failed")
        return event;
    }
    return std::nullopt;
  }

private:
  TDesc                                        image_desc_;
  TDesc                                        valid_desc_;
  std::array<std::uint8_t, 6>                  image_{};
  std::uint8_t                                 valid_ = 0;
  Storage                                      image_storage_;
  Storage                                      valid_storage_;
  holoflow_event::Router                       router_;
  holoflow_event::Router::NodeHandles          handles_;
  holovibes::tasks::sinks::AverageImageFactory factory_;
  std::unique_ptr<holoflow::core::ISyncTask>   task_;
};

void record_batch(const nlohmann::json &settings, std::span<TView> inputs,
                  cudaStream_t stream = nullptr, const std::function<void()> &prepare = {}) {
  holovibes::tasks::sinks::AverageImageFactory factory;
  std::vector<TDesc>                           input_descs;
  for (const auto &input : inputs)
    input_descs.push_back(input.desc);
  auto                   task = factory.create(input_descs, settings, {.stream = stream});
  std::array<TView, 0>   outputs{};
  std::atomic<bool>      cancelled{false};
  holoflow_event::Router router;
  auto                   handles = router.bind_node("record");
  if (!router.ui_try_send("record", {{"type", "start_recording"}}))
    throw std::runtime_error("failed to enqueue start_recording event");
  router.tick();
  holoflow::core::SyncCtx ctx{inputs, outputs, &cancelled, &handles.out, &handles.in};
  if (prepare)
    prepare();
  ASSERT_EQ(task->execute(ctx), OpResult::Ok);
}

void write_single_image(const std::string &path, const std::string &format, bool output_16bit,
                        const TDesc &desc, void *data) {
  Storage    storage{MemLoc::Host, desc.num_bytes(), reinterpret_cast<std::byte *>(data)};
  std::array inputs{TView{desc, &storage}};
  record_batch({{"path", path}, {"count", 1}, {"format", format}, {"output_16bit", output_16bit}},
               inputs);
}

TEST(AverageImageTest, ReplacesRejectedFramesUntilRequestedCountIsAccepted) {
  QTemporaryDir directory;
  ASSERT_TRUE(directory.isValid());
  const auto          path = directory.filePath("average.png");
  AverageImageHarness writer(path.toStdString(), 2);

  EXPECT_EQ(writer.execute(10, true), OpResult::Ok);
  EXPECT_EQ(writer.execute(200, false), OpResult::Ok);
  EXPECT_EQ(writer.execute(220, false), OpResult::Ok);
  EXPECT_EQ(writer.execute(30, true), OpResult::Ok);

  const auto event = writer.terminal_event();
  ASSERT_TRUE(event.has_value());
  EXPECT_EQ(event->data.at("type"), "recording_finished");
  const QImage image(path);
  ASSERT_FALSE(image.isNull());
  EXPECT_EQ(image.constScanLine(0)[0], std::uint8_t{20});
}

TEST(AverageImageTest, FailsAfterThreeTimesTheRequestedAttempts) {
  QTemporaryDir directory;
  ASSERT_TRUE(directory.isValid());
  const auto          path = directory.filePath("rejected.png");
  AverageImageHarness writer(path.toStdString(), 2);

  for (int attempt = 0; attempt < 6; ++attempt)
    EXPECT_EQ(writer.execute(100, false), OpResult::Ok);

  const auto event = writer.terminal_event();
  ASSERT_TRUE(event.has_value());
  EXPECT_EQ(event->data.at("type"), "recording_failed");
  EXPECT_TRUE(QImage(path).isNull());
}

TEST(AverageImageTest, RejectingFramesPreservesAnotherWritersCompletedImage) {
  QTemporaryDir directory;
  ASSERT_TRUE(directory.isValid());
  const auto          path = directory.filePath("average.png");
  AverageImageHarness rejected(path.toStdString(), 1);
  AverageImageHarness accepted(path.toStdString(), 1);
  ASSERT_EQ(rejected.execute(100, false), OpResult::Ok);
  ASSERT_EQ(accepted.execute(60, true), OpResult::Ok);
  ASSERT_EQ(rejected.execute(100, false), OpResult::Ok);
  ASSERT_EQ(rejected.execute(100, false), OpResult::Ok);
  const auto event = rejected.terminal_event();
  ASSERT_TRUE(event);
  EXPECT_EQ(event->data.at("type"), "recording_failed");
  const QImage image(path);
  ASSERT_FALSE(image.isNull());
  EXPECT_EQ(image.constScanLine(0)[0], 60);
}

TEST(AverageImageTest, LargeRequestedCountDoesNotPrematurelyExhaustAttempts) {
  QTemporaryDir directory;
  // Three times this count would wrap to two in 32 bits.
  AverageImageHarness writer(directory.filePath("average.png").toStdString(), 1'431'655'766);
  ASSERT_EQ(writer.execute(0, false), OpResult::Ok);
  ASSERT_EQ(writer.execute(0, false), OpResult::Ok);
  EXPECT_FALSE(writer.terminal_event());
}

TEST(AverageImageTest, ReadsPixelAndValidityStridesAndOffsets) {
  QTemporaryDir                directory;
  const auto                   path = directory.filePath("strided.png");
  std::array<std::uint8_t, 17> pixels{};
  // The validity byte at offset 3 accepts the second frame.
  std::array<std::uint8_t, 5> valid{0, 1, 0, 1, 0};
  const TDesc                 image_desc({2, 2, 2}, DType::U8, MemLoc::Host, {8, 4, 2}, 1);
  const TDesc                 valid_desc({2}, DType::U8, MemLoc::Host, {2}, 1);
  for (int i = 0; i < 8; ++i)
    pixels[1 + i * 2] = static_cast<std::uint8_t>(10 + i);
  Storage image_storage{MemLoc::Host, pixels.size(), reinterpret_cast<std::byte *>(pixels.data())};
  Storage valid_storage{MemLoc::Host, valid.size(), reinterpret_cast<std::byte *>(valid.data())};
  std::array inputs{TView{image_desc, &image_storage}, TView{valid_desc, &valid_storage}};
  record_batch({{"path", path.toStdString()}, {"count", 2}, {"format", "png"}}, inputs);
  const QImage image(path);
  ASSERT_FALSE(image.isNull());
  EXPECT_EQ(image.constScanLine(0)[0], 12);
  EXPECT_EQ(image.constScanLine(0)[1], 13);
  EXPECT_EQ(image.constScanLine(1)[0], 14);
  EXPECT_EQ(image.constScanLine(1)[1], 15);
}

TEST(AverageImageTest, RejectsInvalidImageAndValidityStrides) {
  holovibes::tasks::sinks::AverageImageFactory factory;
  const nlohmann::json settings{{"path", "out.png"}, {"count", 2}, {"format", "png"}};
  const TDesc          image({2, 2, 2}, DType::F32, MemLoc::Host);
  const TDesc          valid({2}, DType::U8, MemLoc::Host);
  auto                 bad_image = image;
  bad_image.strides[2]           = 2;
  EXPECT_THROW((void)factory.infer(std::array{bad_image, valid}, settings), std::invalid_argument);
  auto bad_valid = valid;
  bad_valid.strides.clear();
  EXPECT_THROW((void)factory.infer(std::array{image, bad_valid}, settings), std::invalid_argument);
}

TEST(AverageImageTest, WaitsForQueuedImageAndValidityCopiesOnTheRecordingStream) {
  QTemporaryDir      directory;
  const auto         path = directory.filePath("copied.png");
  curaii::CudaStream stream(cudaStreamNonBlocking);
  auto               host   = curaii::make_unique_host_ptr<std::uint8_t>(2);
  auto               device = curaii::make_unique_device_ptr<std::uint8_t>(2, stream.get());
  host.get()[0]             = 11;
  host.get()[1]             = 0;
  const TDesc image_desc({1, 1, 1}, DType::U8, MemLoc::Host);
  const TDesc valid_desc({1}, DType::U8, MemLoc::Host, 1);
  Storage     storage{MemLoc::Host, 2, reinterpret_cast<std::byte *>(host.get())};
  std::array  inputs{TView{image_desc, &storage}, TView{valid_desc, &storage}};
  record_batch(
      {{"path", path.toStdString()}, {"count", 1}, {"format", "png"}}, inputs, stream.get(), [&] {
        CUDA_CHECK(cudaMemsetAsync(device.get(), 93, 2, stream.get()));
        CUDA_CHECK(cudaLaunchHostFunc(
            stream.get(),
            [](void *) { std::this_thread::sleep_for(std::chrono::milliseconds(100)); }, nullptr));
        CUDA_CHECK(
            cudaMemcpyAsync(host.get(), device.get(), 2, cudaMemcpyDeviceToHost, stream.get()));
      });
  CUDA_CHECK(cudaStreamSynchronize(stream.get()));
  const QImage image(path);
  ASSERT_FALSE(image.isNull());
  EXPECT_EQ(image.constScanLine(0)[0], 93);
}

TEST(AverageImageTest, PreservesRegisteredRawEightBitIntensity) {
  QTemporaryDir directory;
  const auto    path = directory.filePath("raw.png");
  float         raw  = 80.0f;
  const TDesc   desc({1, 1, 1}, DType::F32, MemLoc::Host);
  Storage       storage{MemLoc::Host, sizeof(raw), reinterpret_cast<std::byte *>(&raw)};
  std::array    inputs{TView{desc, &storage}};
  record_batch(
      {{"path", path.toStdString()}, {"count", 1}, {"format", "png"}, {"intensity_mapping", "raw"}},
      inputs);
  const QImage image(path);
  ASSERT_FALSE(image.isNull());
  EXPECT_EQ(image.constScanLine(0)[0], 80);
}

TEST(AverageImageTest, MapsAndInvertsFixedRangeAfterAveraging) {
  QTemporaryDir        directory;
  const auto           path = directory.filePath("contrast.png");
  std::array<float, 8> values{-10, 0, 5, 6, 14, 5, 20, -8};
  const TDesc          desc({2, 2, 2}, DType::F32, MemLoc::Host);
  Storage    storage{MemLoc::Host, sizeof(values), reinterpret_cast<std::byte *>(values.data())};
  std::array inputs{TView{desc, &storage}};
  record_batch({{"path", path.toStdString()},
                {"count", 2},
                {"format", "png"},
                {"intensity_mapping", "fixed_range"},
                {"range_max", 10},
                {"invert", true}},
               inputs);
  const QImage image(path);
  ASSERT_FALSE(image.isNull());
  EXPECT_EQ(image.constScanLine(0)[0], 204);
  EXPECT_EQ(image.constScanLine(0)[1], 191);
  EXPECT_EQ(image.constScanLine(1)[0], 0);
  EXPECT_EQ(image.constScanLine(1)[1], 255);
}

TEST(AverageImageTest, EndsInTheMiddleOfAnInputBatch) {
  QTemporaryDir directory;
  const auto path = directory.filePath("average.png");
  std::array<std::uint8_t, 4> pixels{10, 30, 50, 250};
  const TDesc desc({4, 1, 1}, DType::U8, MemLoc::Host);
  Storage storage{MemLoc::Host, pixels.size(), reinterpret_cast<std::byte *>(pixels.data())};
  std::array inputs{TView{desc, &storage}};
  record_batch({{"path", path.toStdString()}, {"count", 3}, {"format", "png"}}, inputs);
  const QImage saved(path);
  ASSERT_FALSE(saved.isNull());
  EXPECT_EQ(qGray(saved.pixel(0, 0)), 30);
}

TEST(AverageImageTest, UpdatesPathWhileIdle) {
  QTemporaryDir directory;
  ASSERT_TRUE(directory.isValid());
  const auto          original_path = directory.filePath("original.png");
  const auto          updated_path  = directory.filePath("updated.png");
  AverageImageHarness writer(original_path.toStdString(), 1, false);

  writer.send({{"type", "update_recording_path"}, {"record_path", updated_path.toStdString()}});
  EXPECT_EQ(writer.execute(10, true), OpResult::Ok);
  writer.send({{"type", "start_recording"}});
  EXPECT_EQ(writer.execute(20, true), OpResult::Ok);

  EXPECT_TRUE(QImage(original_path).isNull());
  EXPECT_FALSE(QImage(updated_path).isNull());
}

TEST(AverageImageTest, PreservesRawU16PngAndWritesProcessedEightBitFormats) {
  QTemporaryDir directory;
  ASSERT_TRUE(directory.isValid());

  std::array<std::uint16_t, 6> raw{1000, 2000, 3000, 4000, 5000, 6000};
  const TDesc                  raw_desc({1, 2, 3}, DType::U16, MemLoc::Host);
  const auto                   raw_path = directory.filePath("raw.png");
  write_single_image(raw_path.toStdString(), "png", true, raw_desc, raw.data());
  QFile raw_file(raw_path);
  ASSERT_TRUE(raw_file.open(QIODevice::ReadOnly));
  const auto raw_png = raw_file.readAll();
  ASSERT_GT(raw_png.size(), 24);
  EXPECT_EQ(static_cast<unsigned char>(raw_png[24]), 16);

  std::array<float, 6> processed{-2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f};
  const TDesc          processed_desc({1, 2, 3}, DType::F32, MemLoc::Host);
  const auto           png_path = directory.filePath("processed.png");
  const auto           jpg_path = directory.filePath("processed.jpg");
  write_single_image(png_path.toStdString(), "png", false, processed_desc, processed.data());
  write_single_image(jpg_path.toStdString(), "jpg", false, processed_desc, processed.data());
  QFile png_file(png_path);
  ASSERT_TRUE(png_file.open(QIODevice::ReadOnly));
  const auto png = png_file.readAll();
  ASSERT_GT(png.size(), 24);
  EXPECT_EQ(static_cast<unsigned char>(png[24]), 8);
  EXPECT_FALSE(QImage(jpg_path).isNull());
}

} // namespace
