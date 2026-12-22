// Copyright 2026 Digital Holography Foundation
//
// Licensed under the Apache License, Version 2.0.

#include "average_image.hh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include <QImage>
#include <QSaveFile>

#include "curaii/cuda.hh"
#include "holoflow_event/router.hh"

namespace holovibes::tasks::sinks {
namespace {

using IntensityMapping = AverageImageSettings::IntensityMapping;

constexpr std::int64_t kMaxAttemptsPerFrame = 3;

void check(bool condition, const std::string &message) {
  if (!condition)
    throw std::invalid_argument("AverageImageFactory error: " + message);
}

// Tensor pitches are in bytes. Check the last element's extent before multiplying by its stride.
void validate_image_strides(const holoflow::core::TDesc &desc) {
  check(desc.strides.size() == desc.rank(), "invalid tensor stride count");
  auto extent = holoflow::core::size_of(desc.dtype);
  for (std::size_t axis = desc.rank(); axis-- > 0;) {
    check(desc.strides[axis] >= 0, "negative tensor stride");
    const auto stride = static_cast<std::size_t>(desc.strides[axis]);
    check(stride >= extent, "tensor stride is too small");
    const auto last_index = desc.shape[axis] - 1;
    check(last_index <= (std::numeric_limits<std::size_t>::max() - extent) / stride,
          "tensor stride exceeds addressable size");
    extent += last_index * stride;
  }
  check(desc.offset <= std::numeric_limits<std::size_t>::max() - extent,
        "tensor offset exceeds addressable size");
}

bool same_desc(const holoflow::core::TDesc &a, const holoflow::core::TDesc &b) {
  return a.shape == b.shape && a.strides == b.strides && a.dtype == b.dtype &&
         a.mem_loc == b.mem_loc && a.offset == b.offset;
}

void validate(const AverageImageSettings &settings, const holoflow::core::TDesc &input) {
  check(settings.count > 0, "count must be positive");
  check(settings.format == "png" || settings.format == "jpg", "format must be png or jpg");
  check(!settings.path.empty(), "path must not be empty");
  check(input.mem_loc == holoflow::core::MemLoc::Host, "input tensor must be in Host memory");
  check(input.shape.size() == 3, "input tensor must have rank 3 (batch, height, width)");
  check(input.dtype == holoflow::core::DType::U8 || input.dtype == holoflow::core::DType::U16 ||
            input.dtype == holoflow::core::DType::F32,
        "unsupported input dtype");
  check(input.shape[0] > 0 && input.shape[1] > 0 && input.shape[2] > 0,
        "input dimensions must be positive");
  check(input.shape[1] <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
            input.shape[2] <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
        "input dimensions are too large for Qt");
  validate_image_strides(input);
  if (settings.intensity_mapping == IntensityMapping::FixedRange) {
    check(std::isfinite(settings.range_max) && settings.range_max >= 0,
          "fixed range maximum must be finite and nonnegative");
    check(!settings.output_16bit, "fixed range mapping requires 8-bit output");
  }
}

template <typename T> double read_pixel(const std::byte *ptr) {
  T value;
  std::memcpy(&value, ptr, sizeof(value));
  return value;
}

std::uint8_t map_fixed_range(double value, double maximum, bool invert) {
  long mapped = 0;
  if (value > 0)
    mapped = value >= maximum ? 255 : std::lround(value / maximum * 255.0);
  return static_cast<std::uint8_t>(invert ? 255 - mapped : mapped);
}

class AverageImageTask final : public holoflow::core::ISyncTask {
public:
  AverageImageTask(AverageImageSettings settings,
                   std::span<const holoflow::core::TDesc> inputs, cudaStream_t stream)
      : settings_(std::move(settings)), input_descs_(inputs.begin(), inputs.end()), stream_(stream),
        sum_(input_descs_[0].shape[1] * input_descs_[0].shape[2], 0.0) {}

  const AverageImageSettings &settings() const { return settings_; }
  const std::vector<holoflow::core::TDesc> &input_descs() const { return input_descs_; }
  void update_stream(cudaStream_t stream) { stream_ = stream; }

  holoflow::core::OpResult execute(holoflow::core::SyncCtx &ctx) override {
    handle_events(ctx);
    if (!recording_)
      return holoflow::core::OpResult::Ok;

    auto &input = ctx.inputs[0];
    // Both host views may still be receiving asynchronous copies on the section stream.
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    const auto  batch    = input.desc.shape[0];
    const auto  height   = input.desc.shape[1];
    const auto  width    = input.desc.shape[2];
    const auto *base     = static_cast<const std::byte *>(input.data());
    const auto *validity = ctx.inputs.size() == 2
                               ? reinterpret_cast<const std::uint8_t *>(ctx.inputs[1].data())
                               : nullptr;

    const auto max_attempts = kMaxAttemptsPerFrame * settings_.count;
    for (std::size_t frame = 0;
         frame < batch && frames_seen_ < settings_.count && attempts_seen_ < max_attempts;
         ++frame) {
      ++attempts_seen_;
      if (validity != nullptr && validity[frame * ctx.inputs[1].desc.strides[0]] == 0)
        continue;

      const auto *image = base + frame * input.desc.strides[0];
      for (std::size_t y = 0; y < height; ++y) {
        const auto *row = image + y * input.desc.strides[1];
        for (std::size_t x = 0; x < width; ++x) {
          const auto *pixel = row + x * input.desc.strides[2];
          sum_[y * width + x] +=
              input.desc.dtype == holoflow::core::DType::U8    ? read_pixel<std::uint8_t>(pixel)
              : input.desc.dtype == holoflow::core::DType::U16 ? read_pixel<std::uint16_t>(pixel)
                                                               : read_pixel<float>(pixel);
        }
      }
      ++frames_seen_;
    }

    emit_monitor_update(ctx);

    if (frames_seen_ == settings_.count) {
      try {
        write_image();
        emit_monitor_update(ctx, true);
        emit_flush_finished(ctx);
        emit_event(ctx, "recording_finished", {});
      } catch (const std::exception &error) {
        emit_monitor_update(ctx, true);
        emit_flush_finished(ctx);
        emit_event(ctx, "recording_failed", {{"message", error.what()}});
      }
      reset();
      recording_ = false;
    } else if (attempts_seen_ == max_attempts) {
      emit_monitor_update(ctx, true);
      emit_flush_finished(ctx);
      emit_event(
          ctx, "recording_failed",
          {{"message", "motion compensation accepted only " + std::to_string(frames_seen_) +
                           " of " + std::to_string(settings_.count) + " requested frames after " +
                           std::to_string(attempts_seen_) + " attempts"}});
      reset();
      recording_ = false;
    }
    return holoflow::core::OpResult::Ok;
  }

private:
  void handle_events(holoflow::core::SyncCtx &ctx) {
    if (!ctx.event_reader)
      return;
    while (auto event = ctx.event_reader->try_pop()) {
      const auto type = event->data.at("type").get<std::string>();
      if (type == "start_recording") {
        settings_.path = event->data.value("record_path", settings_.path);
        check(!settings_.path.empty(), "recording path must not be empty");
        reset();
        monitor_started_ = monitor_last_update_ = std::chrono::steady_clock::now();
        recording_                              = true;
      } else if (type == "stop_recording") {
        emit_flush_finished(ctx);
        recording_ = false;
        reset();
      } else if (type == "update_recording_path") {
        if (!recording_)
          settings_.path = event->data.at("record_path").get<std::string>();
      } else {
        throw std::invalid_argument("Unknown recording event: " + type);
      }
    }
  }

  void write_image() const {
    const auto width  = static_cast<int>(input_descs_[0].shape[2]);
    const auto height = static_cast<int>(input_descs_[0].shape[1]);
    const bool jpg    = settings_.format == "jpg";
    QImage     image(
        width, height,
        jpg ? QImage::Format_Grayscale8
            : (settings_.output_16bit ? QImage::Format_Grayscale16 : QImage::Format_Grayscale8));
    if (image.isNull())
      throw std::runtime_error("failed to allocate image");
    const double divisor    = static_cast<double>(settings_.count);
    const bool   auto_scale = settings_.intensity_mapping == IntensityMapping::Legacy &&
                              input_descs_[0].dtype == holoflow::core::DType::F32 &&
                              !settings_.output_16bit;
    double       min_value  = 0.0;
    double       max_value  = 255.0;
    if (auto_scale) {
      min_value = std::numeric_limits<double>::max();
      max_value = std::numeric_limits<double>::lowest();
      for (const auto value : sum_) {
        const auto average = value / divisor;
        min_value          = std::min(min_value, average);
        max_value          = std::max(max_value, average);
      }
    }
    const double scale = max_value > min_value ? 255.0 / (max_value - min_value) : 0.0;
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        auto average = sum_[static_cast<std::size_t>(y) * width + x] / divisor;
        if (auto_scale)
          average = (average - min_value) * scale;
        if (settings_.intensity_mapping == IntensityMapping::FixedRange) {
          image.scanLine(y)[x] = map_fixed_range(average, settings_.range_max, settings_.invert);
          continue;
        }
        if (settings_.intensity_mapping == IntensityMapping::Raw)
          average = std::clamp(std::isnan(average) ? 0.0 : average, 0.0,
                               settings_.output_16bit ? 65535.0 : 255.0);
        if (image.format() == QImage::Format_Grayscale8) {
          const auto value     = jpg && settings_.output_16bit ? average / 257.0 : average;
          image.scanLine(y)[x] = static_cast<std::uint8_t>(std::lround(value));
        } else {
          reinterpret_cast<std::uint16_t *>(image.scanLine(y))[x] =
              static_cast<std::uint16_t>(std::lround(average));
        }
      }
    }
    const auto square_size = std::max(width, height);
    image = image.scaled(square_size, square_size, Qt::IgnoreAspectRatio, Qt::SmoothTransformation);
    QSaveFile file(QString::fromStdString(settings_.path));
    if (!file.open(QIODevice::WriteOnly) || !image.save(&file, jpg ? "JPG" : "PNG") ||
        !file.commit())
      throw std::runtime_error("failed to save image: " + settings_.path);
  }

  void emit_event(holoflow::core::SyncCtx &ctx, const char *type, nlohmann::json data) {
    if (!ctx.event_writer)
      return;
    data["type"] = type;
    data["path"] = settings_.path;
    (void)ctx.event_writer->try_push({.direction = holoflow_event::EventDirection::ToUi,
                                      .node_id   = "",
                                      .data      = std::move(data),
                                      .ts        = std::chrono::steady_clock::now()});
  }

  void emit_monitor_update(holoflow::core::SyncCtx &ctx, bool force = false) {
    if (!ctx.event_writer)
      return;
    const auto now = std::chrono::steady_clock::now();
    if (!force && now - monitor_last_update_ < std::chrono::milliseconds{200})
      return;
    monitor_last_update_   = now;
    const auto     elapsed = std::chrono::duration<double>(now - monitor_started_).count();
    nlohmann::json acquired{
        {"type", "acquisition_update"}, {"id", 0}, {"frame_acquired", attempts_seen_}};
    nlohmann::json recorded{
        {"type", "recording_update"},
        {"id", 0},
        {"frame_recorded", frames_seen_},
        {"writing_speed", elapsed > 0 ? static_cast<std::size_t>(frames_seen_ / elapsed) : 0},
        {"elapsed_time", static_cast<std::size_t>(elapsed)}};
    for (auto *data : {&acquired, &recorded})
      (void)ctx.event_writer->try_push({.direction = holoflow_event::EventDirection::ToUi,
                                        .node_id   = "",
                                        .data      = std::move(*data),
                                        .ts        = now});
  }

  void emit_flush_finished(holoflow::core::SyncCtx &ctx) {
    if (ctx.event_writer)
      (void)ctx.event_writer->try_push({.direction = holoflow_event::EventDirection::ToUi,
                                        .node_id   = "",
                                        .data = {{"type", "record_flushing_finished"}, {"id", 0}},
                                        .ts   = std::chrono::steady_clock::now()});
  }

  void reset() {
    std::fill(sum_.begin(), sum_.end(), 0.0);
    frames_seen_   = 0;
    attempts_seen_ = 0;
  }

  AverageImageSettings                  settings_;
  std::vector<holoflow::core::TDesc>    input_descs_;
  cudaStream_t                          stream_;
  std::vector<double>                   sum_;
  int                                   frames_seen_   = 0;
  std::int64_t                          attempts_seen_ = 0;
  bool                                  recording_     = false;
  std::chrono::steady_clock::time_point monitor_started_{};
  std::chrono::steady_clock::time_point monitor_last_update_{};
};

} // namespace

void to_json(nlohmann::json &j, const AverageImageSettings &settings) {
  j = {{"path", settings.path},
       {"count", settings.count},
       {"format", settings.format},
       {"output_16bit", settings.output_16bit}};
  if (settings.intensity_mapping == IntensityMapping::Raw)
    j["intensity_mapping"] = "raw";
  if (settings.intensity_mapping == IntensityMapping::FixedRange) {
    j["intensity_mapping"] = "fixed_range";
    j["range_max"]         = settings.range_max;
    j["invert"]            = settings.invert;
  }
}

void from_json(const nlohmann::json &j, AverageImageSettings &settings) {
  j.at("path").get_to(settings.path);
  j.at("count").get_to(settings.count);
  j.at("format").get_to(settings.format);
  settings.output_16bit = j.value("output_16bit", false);
  const auto mapping    = j.value("intensity_mapping", std::string{"legacy"});
  if (mapping == "legacy")
    settings.intensity_mapping = IntensityMapping::Legacy;
  else if (mapping == "raw")
    settings.intensity_mapping = IntensityMapping::Raw;
  else if (mapping == "fixed_range")
    settings.intensity_mapping = IntensityMapping::FixedRange;
  else
    throw std::invalid_argument("unsupported average image intensity mapping: " + mapping);
  settings.range_max = j.value("range_max", 1.0);
  settings.invert    = j.value("invert", false);
}

holoflow::core::InferResult
AverageImageFactory::infer(std::span<const holoflow::core::TDesc> inputs,
                           const nlohmann::json                  &jsettings) const {
  check(inputs.size() == 1 || inputs.size() == 2, "expected an image and optional validity tensor");
  const auto settings = jsettings.get<AverageImageSettings>();
  validate(settings, inputs[0]);
  check(!settings.output_16bit || inputs[0].dtype == holoflow::core::DType::F32 ||
            inputs[0].dtype == holoflow::core::DType::U16,
        "16-bit output requires U16 or F32 input");
  if (inputs.size() == 2) {
    check(inputs[1].mem_loc == holoflow::core::MemLoc::Host,
          "validity tensor must be in Host memory");
    check(inputs[1].dtype == holoflow::core::DType::U8, "validity tensor must be U8");
    check(inputs[1].rank() == 1 && inputs[1].shape[0] == inputs[0].shape[0],
          "validity tensor must contain one value per input frame");
    validate_image_strides(inputs[1]);
  }
  return {.input_descs   = std::vector<holoflow::core::TDesc>(inputs.begin(), inputs.end()),
          .output_descs  = {},
          .in_place      = {},
          .owned_inputs  = std::vector<bool>(inputs.size(), false),
          .owned_outputs = {},
          .kind          = holoflow::core::TaskKind::Sync};
}

std::unique_ptr<holoflow::core::ISyncTask>
AverageImageFactory::create(std::span<const holoflow::core::TDesc> inputs,
                            const nlohmann::json                  &jsettings,
                            const holoflow::core::SyncCreateCtx   &ctx) const {
  infer(inputs, jsettings);
  return std::make_unique<AverageImageTask>(jsettings.get<AverageImageSettings>(), inputs,
                                            ctx.stream);
}

std::unique_ptr<holoflow::core::ISyncTask>
AverageImageFactory::update(std::unique_ptr<holoflow::core::ISyncTask> old_task,
                            std::span<const holoflow::core::TDesc>     inputs,
                            const nlohmann::json                      &jsettings,
                            const holoflow::core::SyncCreateCtx       &ctx) const {
  auto *old = dynamic_cast<AverageImageTask *>(old_task.get());
  if (old == nullptr)
    return create(inputs, jsettings, ctx);

  infer(inputs, jsettings);
  const auto settings = jsettings.get<AverageImageSettings>();
  const auto &old_inputs = old->input_descs();
  const bool same_inputs = inputs.size() == old_inputs.size() &&
                           std::equal(inputs.begin(), inputs.end(), old_inputs.begin(), same_desc);
  if (settings == old->settings() && same_inputs) {
    old->update_stream(ctx.stream);
    return old_task;
  }

  return create(inputs, jsettings, ctx);
}

} // namespace holovibes::tasks::sinks
