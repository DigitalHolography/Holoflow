// Copyright 2026 Digital Holography Foundation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

#include "holotask/sinks/ffmpeg.hh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/error.h>
#include <libavutil/frame.h>
#include <libavutil/imgutils.h>
#include <libavutil/mathematics.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}

#include "../syncs/resize_cuda.cuh"
#include "holoflow/core/tensor.hh"
#include "holotask/sinks/ffmpeg_formats.hh"
#include "recording_geometry.hh"
#include "recording_sink.hh"

namespace holotask::sinks {
namespace {

constexpr int kMpeg4MaxFps             = 65535;
constexpr int kMaxFrameRateDenominator = 100000;
constexpr int kAviMaxFps               = 1000;
constexpr int kVp9ThreadCount          = 8;
constexpr int kVp9TileColumns          = 2;
constexpr int kVp9CpuUsed              = 8;

const std::map<std::string, int> kMaxFpsByFormat = {
    {"avi", kAviMaxFps},
};

std::string ffmpeg_error(const char *operation, int error) {
  char message[AV_ERROR_MAX_STRING_SIZE]{};
  av_strerror(error, message, sizeof(message));
  return std::string(operation) + " failed: " + message;
}

void check_ffmpeg(int result, const char *operation) {
  if (result < 0)
    throw std::runtime_error(ffmpeg_error(operation, result));
}

void check(bool condition, const std::string &message) {
  if (!condition)
    throw std::invalid_argument("FfmpegFactory error: " + message);
}

void check_cuda(cudaError_t result, const char *operation) {
  if (result != cudaSuccess)
    throw std::runtime_error(std::string(operation) + " failed: " + cudaGetErrorString(result));
}

AVPixelFormat input_pixel_format(const detail::RecordingGeometry &geometry) {
  return geometry.bits_per_pixel == 8 ? AV_PIX_FMT_GRAY8 : AV_PIX_FMT_GRAY16LE;
}

// ---- H.264 helpers ----
bool is_h264_codec(const AVCodec *codec) {
  return codec != nullptr && codec->id == AV_CODEC_ID_H264;
}

bool is_requested_h264(const FfmpegSettings &settings) {
  return settings.codec == "libopenh264" ||
         is_h264_codec(avcodec_find_encoder_by_name(settings.codec.c_str()));
}

constexpr const char *kH264FallbackNames[] = {"h264_nvenc", "h264_qsv", "h264_amf",
                                              "libx264",    "h264_mf",  "libopenh264"};

struct H264Limits {
  std::uint64_t max_macroblocks;
  const char   *level;
};

H264Limits h264_limits(const AVCodec *codec) {
  // Max frame size in 16x16 macroblocks (ceil(w/16) * ceil(h/16)).
  // libopenh264: library cap, Level 5.2 MaxFS (36864 MB, e.g. 4096x2304).
  // Others: H.264 spec MaxFS for Levels 6-6.2 (139264 MB, e.g. 8192x4352).
  constexpr H264Limits kLibOpenH264Limits{36864, "5.2"};
  constexpr H264Limits kDefaultLimits{139264, "6.2"};
  return std::strcmp(codec->name, "libopenh264") == 0 ? kLibOpenH264Limits : kDefaultLimits;
}

std::uint64_t h264_macroblocks(int width, int height) {
  const auto mb_width  = (static_cast<std::uint64_t>(width) + 15) / 16;
  const auto mb_height = (static_cast<std::uint64_t>(height) + 15) / 16;
  return mb_width * mb_height;
}

std::uint64_t h264_max_macroblocks_per_side(const AVCodec *codec) {
  const auto max_fs = h264_limits(codec).max_macroblocks;
  return static_cast<std::uint64_t>(std::sqrt(8.0L * max_fs));
}

bool h264_dimensions_supported(const AVCodec *codec, int width, int height) {
  if (!is_h264_codec(codec))
    return true;
  const auto max_side = h264_max_macroblocks_per_side(codec);
  return h264_macroblocks(width, height) <= h264_limits(codec).max_macroblocks &&
         (static_cast<std::uint64_t>(width) + 15) / 16 <= max_side &&
         (static_cast<std::uint64_t>(height) + 15) / 16 <= max_side;
}

bool h264_exceeds_level_5_2(int width, int height) {
  constexpr std::uint64_t max_fs   = 36864;
  const auto              max_side = static_cast<std::uint64_t>(std::sqrt(8.0L * max_fs));
  return h264_macroblocks(width, height) > max_fs ||
         (static_cast<std::uint64_t>(width) + 15) / 16 > max_side ||
         (static_cast<std::uint64_t>(height) + 15) / 16 > max_side;
}

std::string h264_size_error(const AVCodec *codec, int width, int height) {
  const auto limits = h264_limits(codec);
  return "H.264 encoder " + std::string(codec->name) + " supports at most " +
         std::to_string(limits.max_macroblocks) + " macroblocks per frame (Level " + limits.level +
         "); " + std::to_string(width) + "x" + std::to_string(height) + " = " +
         std::to_string(h264_macroblocks(width, height)) + " macroblocks; per-side limit " +
         std::to_string(h264_max_macroblocks_per_side(codec)) + " macroblocks";
}

const AVCodec *find_h264_fallback_encoder() {
  for (const auto *name : kH264FallbackNames) {
    const auto *codec = avcodec_find_encoder_by_name(name);
    if (is_h264_codec(codec))
      return codec;
  }
  return nullptr;
}

int output_dimension(const FfmpegSettings &settings, const detail::RecordingGeometry &geometry,
                     bool width) {
  const auto dimension = settings.resize_to_square
                             ? std::max(geometry.frame_width, geometry.frame_height)
                             : (width ? geometry.frame_width : geometry.frame_height);
  auto       result    = dimension;
  if (is_requested_h264(settings) && (result & 1U) != 0) {
    check(result < static_cast<std::size_t>(std::numeric_limits<int>::max()),
          "H.264 output dimension is too large to round up to an even value");
    ++result;
  }
  return static_cast<int>(result);
}

AVPixelFormat choose_pixel_format(const AVCodec *codec, const detail::RecordingGeometry &geometry) {
  const void *configurations      = nullptr;
  int         configuration_count = 0;
  check_ffmpeg(avcodec_get_supported_config(nullptr, codec, AV_CODEC_CONFIG_PIX_FORMAT, 0,
                                            &configurations, &configuration_count),
               "avcodec_get_supported_config");
  const auto *pixel_formats = static_cast<const AVPixelFormat *>(configurations);

  const auto supports = [&](AVPixelFormat format) {
    if (pixel_formats == nullptr)
      return true;
    return std::find(pixel_formats, pixel_formats + configuration_count, format) !=
           pixel_formats + configuration_count;
  };

  if (geometry.bits_per_pixel == 16) {
    if (pixel_formats == nullptr)
      throw std::invalid_argument("FfmpegFactory error: codec pixel formats are unspecified for "
                                  "16-bit grayscale input");
    if (supports(AV_PIX_FMT_GRAY16LE))
      return AV_PIX_FMT_GRAY16LE;
    throw std::invalid_argument("FfmpegFactory error: codec does not support 16-bit grayscale");
  }

  if (codec->id == AV_CODEC_ID_MPEG4) {
    if (pixel_formats == nullptr || supports(AV_PIX_FMT_YUV420P))
      return AV_PIX_FMT_YUV420P;
    throw std::invalid_argument("FfmpegFactory error: MPEG-4 encoder does not support YUV 4:2:0");
  }

  if (codec->id == AV_CODEC_ID_MJPEG) {
    if (pixel_formats == nullptr)
      throw std::invalid_argument("FfmpegFactory error: MJPEG pixel formats are unspecified");

    constexpr AVPixelFormat full_range_formats[] = {
        AV_PIX_FMT_YUVJ420P,
        AV_PIX_FMT_YUVJ422P,
        AV_PIX_FMT_YUVJ444P,
    };
    for (const auto format : full_range_formats) {
      if (supports(format))
        return format;
    }
    throw std::invalid_argument(
        "FfmpegFactory error: MJPEG has no supported full-range YUV format");
  }

  if (pixel_formats == nullptr)
    return AV_PIX_FMT_YUV420P;

  if (is_h264_codec(codec)) {
    constexpr AVPixelFormat h264_formats[] = {
        AV_PIX_FMT_YUV420P, AV_PIX_FMT_NV12,  AV_PIX_FMT_YUV422P,
        AV_PIX_FMT_YUV444P, AV_PIX_FMT_GRAY8,
    };
    for (const auto format : h264_formats) {
      if (supports(format))
        return format;
    }
    throw std::invalid_argument("FfmpegFactory error: H.264 encoder has no supported pixel format");
  }

  constexpr AVPixelFormat preferred_formats[] = {
      AV_PIX_FMT_GRAY8,   AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV422P,
      AV_PIX_FMT_YUV444P, AV_PIX_FMT_NV12,    AV_PIX_FMT_NONE,
  };
  for (const auto preferred : preferred_formats) {
    if (supports(preferred))
      return preferred;
  }
  throw std::invalid_argument("FfmpegFactory error: codec has no supported 8-bit pixel format");
}

AVRational encoder_frame_rate(const AVCodec *codec, double fps) {
  if (codec->id == AV_CODEC_ID_MPEG4) {
    // The inverse frame rate becomes the time base. MPEG-4 limits its denominator
    // (the frame-rate numerator) to 16 bits, including for fractional frame rates.
    check(fps <= kMpeg4MaxFps,
          "MPEG-4 export supports at most " + std::to_string(kMpeg4MaxFps) +
              " fps; choose another codec (current export fps: " + std::to_string(fps) + ")");
    const auto rate = av_d2q(fps, kMpeg4MaxFps);
    check(rate.num > 0 && rate.den > 0, "frame rate is too small for MPEG-4 export");
    check(rate.num <= kMpeg4MaxFps, "MPEG-4 export time-base denominator must not exceed " +
                                        std::to_string(kMpeg4MaxFps) +
                                        " (current frame rate: " + std::to_string(fps) + ")");
    return rate;
  }
  return av_d2q(fps, kMaxFrameRateDenominator);
}

void validate_ffmpeg_settings(const FfmpegSettings            &settings,
                              const detail::RecordingGeometry &geometry) {
  check(settings.count > 0, "count must be positive");
  check(std::isfinite(settings.fps) && settings.fps > 0.0, "fps must be finite and positive");
  // FFmpeg's AVI muxer replaces rates above its limit with 600 fps, which collapses
  // consecutive packet timestamps. Reject this before opening the recording file.
  if (const auto max_fps = kMaxFpsByFormat.find(settings.format);
      max_fps != kMaxFpsByFormat.end()) {
    check(settings.fps <= max_fps->second,
          settings.format + " export supports at most " + std::to_string(max_fps->second) +
              " fps; increase the time stride or choose another output format (current export "
              "fps: " +
              std::to_string(settings.fps) + ")");
  }
  check(!settings.format.empty(), "format must not be empty");
  check(!settings.codec.empty(), "codec must not be empty");
  check(!settings.resize_to_square || settings.resize_algorithm == "CpuBilinear" ||
            settings.resize_algorithm == "CudaBilinear",
        "unsupported resize algorithm: " + settings.resize_algorithm);

  check(ffmpeg_codec_is_compatible(settings.format, settings.codec),
        "codec '" + settings.codec + "' is not supported for format '" + settings.format + "'");

  const auto *output_format = av_guess_format(settings.format.c_str(), nullptr, nullptr);
  check(output_format != nullptr, "unknown output format: " + settings.format);

  check(settings.format != "webm" || settings.codec == "libvpx-vp9",
        "WebM only supports the VP9 codec exposed by this sink");

  const auto *codec = avcodec_find_encoder_by_name(settings.codec.c_str());
  if (codec == nullptr && is_requested_h264(settings))
    codec = find_h264_fallback_encoder();
  check(codec != nullptr, "video encoder is unavailable in this FFmpeg build: " + settings.codec);
  check(codec->type == AVMEDIA_TYPE_VIDEO, "codec is not a video encoder: " + settings.codec);
  // ---- H.264 level limits ----
  if (is_h264_codec(codec)) {
    const auto width  = output_dimension(settings, geometry, true);
    const auto height = output_dimension(settings, geometry, false);
    if (!h264_dimensions_supported(codec, width, height)) {
      const auto *primary = codec;
      for (const auto *name : kH264FallbackNames) {
        const auto *fallback = avcodec_find_encoder_by_name(name);
        if (is_h264_codec(fallback) && h264_dimensions_supported(fallback, width, height)) {
          codec = fallback;
          break;
        }
      }
      check(h264_dimensions_supported(codec, width, height),
            h264_size_error(primary, width, height));
    }
  }
  if (codec->id == AV_CODEC_ID_MPEG4) {
    const auto width  = output_dimension(settings, geometry, true);
    const auto height = output_dimension(settings, geometry, false);
    check(width <= 8191 && height <= 8191,
          "MPEG-4 output dimensions must not exceed 8191 pixels: " + std::to_string(width) + "x" +
              std::to_string(height));
    check((width & 1) == 0 && (height & 1) == 0,
          "MPEG-4 output dimensions must be even for YUV 4:2:0: " + std::to_string(width) + "x" +
              std::to_string(height));
  }
  (void)encoder_frame_rate(codec, settings.fps);
  check(avformat_query_codec(output_format, codec->id, FF_COMPLIANCE_NORMAL) > 0,
        "codec '" + settings.codec + "' is incompatible with format '" + settings.format + "'");
  (void)choose_pixel_format(codec, geometry);
}

class FfmpegSinkWriter {
public:
  using FrameFn   = std::function<void(const std::uint8_t *, std::size_t)>;
  using FooterFn  = std::function<void()>;
  using CleanupFn = std::function<void()>;
  FfmpegSinkWriter(FrameFn frames, FooterFn footer, CleanupFn cleanup)
      : frames_(std::move(frames)), footer_(std::move(footer)), cleanup_(std::move(cleanup)) {}
  ~FfmpegSinkWriter() { cleanup_(); }
  void write_frames(const std::uint8_t *data, std::size_t count) { frames_(data, count); }
  void write_footer() { footer_(); }
  // Trailer writing and AVIO teardown are performed by the footer callback.
  void flush() noexcept {}

private:
  FrameFn   frames_;
  FooterFn  footer_;
  CleanupFn cleanup_;
};

class FfmpegWriter final : public detail::Sink<FfmpegSinkWriter> {
public:
  FfmpegWriter(FfmpegSettings settings, detail::RecordingGeometry geometry,
               holoflow::core::TDesc input_desc, cudaStream_t stream)
      : settings_(std::move(settings)), geometry_(geometry), input_desc_(std::move(input_desc)),
        cuda_stream_(stream), output_width_(output_dimension(settings_, geometry_, true)),
        output_height_(output_dimension(settings_, geometry_, false)),
        buffer_row_stride_(
            settings_.resize_to_square && settings_.resize_algorithm == "CudaBilinear"
                ? static_cast<std::size_t>(output_width_) * (geometry_.bits_per_pixel / 8)
                : static_cast<std::size_t>(geometry_.frame_width) * (geometry_.bits_per_pixel / 8)),
        buffer_frame_stride_(
            buffer_row_stride_ *
            (settings_.resize_to_square && settings_.resize_algorithm == "CudaBilinear"
                 ? static_cast<std::size_t>(output_height_)
                 : static_cast<std::size_t>(geometry_.frame_height))),
        frame_buffer_(static_cast<std::size_t>(settings_.count) * buffer_frame_stride_) {
    set_recording_count(settings_.count);
  }

  ~FfmpegWriter() override {
    shutdown_async_writer();
    release();
  }

  bool can_reuse(const FfmpegSettings &settings, detail::RecordingGeometry geometry,
                 const holoflow::core::TDesc &input_desc) const {
    return settings.count == settings_.count && settings.fps == settings_.fps &&
           settings.format == settings_.format && settings.codec == settings_.codec &&
           settings.resize_to_square == settings_.resize_to_square &&
           settings.resize_algorithm == settings_.resize_algorithm &&
           input_desc.shape == input_desc_.shape && input_desc.strides == input_desc_.strides &&
           input_desc.dtype == input_desc_.dtype && input_desc.mem_loc == input_desc_.mem_loc &&
           detail::same_geometry(geometry, geometry_);
  }

  void update_settings(FfmpegSettings settings) {
    // The worker reads settings during encoder construction and footer writing.
    // Reconfigure only while idle to avoid races with worker access.
    if (recording_)
      return;
    settings_ = std::move(settings);
    set_recording_count(settings_.count);
    update_recording_path(settings_.path);
  }

  void update_stream(cudaStream_t stream) { cuda_stream_ = stream; }

protected:
  void on_sink_reset() override { release(); }
  void recording_path_update_callback() override { settings_.path = recording_path(); }

private:
  void ensure_cuda_resize_buffers() {
    if (device_input_ && device_output_)
      return;
    auto input_device_desc    = input_desc_;
    input_device_desc.mem_loc = holoflow::core::MemLoc::Device;
    device_input_             = std::make_unique<holoflow::core::Tensor>(input_device_desc);
    device_output_            = std::make_unique<holoflow::core::Tensor>(
        holoflow::core::TDesc({input_desc_.shape[0], static_cast<std::size_t>(output_height_),
                               static_cast<std::size_t>(output_width_)},
                              input_desc_.dtype, holoflow::core::MemLoc::Device));
  }

  int buffer_input(holoflow::core::SyncCtx &ctx, int max_frames) override {
    auto       &input        = ctx.inputs[0];
    const auto  batch_size   = static_cast<int>(input.desc.shape[0]);
    const auto  frame_count  = std::min(max_frames, batch_size);
    const auto *data         = reinterpret_cast<const std::uint8_t *>(input.data());
    std::size_t frame_stride = input.desc.strides[0];
    std::size_t row_stride   = input.desc.strides[1];
    const bool  cuda_resized =
        settings_.resize_to_square && settings_.resize_algorithm == "CudaBilinear";
    if (frame_count > 0 && cuda_resized) {
      ensure_cuda_resize_buffers();
      const auto bpp          = geometry_.bits_per_pixel / 8;
      const auto output_bytes = static_cast<std::size_t>(output_width_) * output_height_ * bpp;
      if (!device_input_ || !device_output_)
        throw std::runtime_error("CUDA resize buffers are not initialized");
      check_cuda(cudaMemcpyAsync(device_input_->data(), input.data(), input.desc.num_bytes(),
                                 cudaMemcpyHostToDevice, cuda_stream_),
                 "cudaMemcpyAsync (resize input)");
      holotask::syncs::detail::launch_resize_bilinear_cuda(
          device_input_->data(), device_output_->data(), static_cast<std::size_t>(frame_count),
          geometry_.frame_height, geometry_.frame_width, input.desc.strides[0],
          input.desc.strides[1], output_height_, output_width_, bpp, cuda_stream_);
      auto *destination =
          frame_buffer_.data() + static_cast<std::size_t>(frames_buffered_) * buffer_frame_stride_;
      check_cuda(cudaMemcpyAsync(destination, device_output_->data(),
                                 static_cast<std::size_t>(frame_count) * output_bytes,
                                 cudaMemcpyDeviceToHost, cuda_stream_),
                 "cudaMemcpyAsync (resize output)");
      check_cuda(cudaStreamSynchronize(cuda_stream_), "cudaStreamSynchronize (resize output)");
      return frame_count;
    }
    const auto source_height = cuda_resized ? static_cast<std::size_t>(output_height_)
                                            : static_cast<std::size_t>(geometry_.frame_height);
    for (int index = 0; index < frame_count; ++index) {
      auto *destination = frame_buffer_.data() +
                          static_cast<std::size_t>(frames_buffered_ + index) * buffer_frame_stride_;
      const auto *source = data + static_cast<std::size_t>(index) * frame_stride;
      for (std::size_t row = 0; row < source_height; ++row)
        std::memcpy(destination + row * buffer_row_stride_, source + row * row_stride,
                    buffer_row_stride_);
    }
    return frame_count;
  }
  std::size_t         buffered_frame_size() const override { return buffer_frame_stride_; }
  const std::uint8_t *buffered_data(std::size_t index) const override {
    return frame_buffer_.data() + index * buffer_frame_stride_;
  }
  void make_writer() override {
    encoded_frames_ = 0;
    emplace_writer(
        [this](const std::uint8_t *data, std::size_t count) { encode_frames(data, count); },
        [this]() { finish_encoding(); }, [this]() { release(); });
  }
  void writer_start() override { initialize(); }
  void on_execute_error(holoflow::core::SyncCtx &ctx, const std::exception &error) override {
    reset(); // Stop/join the writer before releasing FFmpeg state.
    remove_recording_file();
    emit_failed_event(ctx, error.what());
  }

  void initialize() {
    if (format_context_ != nullptr)
      return;

    footer_completed_ = false;
    validate_ffmpeg_settings(settings_, geometry_);
    const auto *codec = avcodec_find_encoder_by_name(settings_.codec.c_str());
    if (codec == nullptr && is_requested_h264(settings_))
      codec = find_h264_fallback_encoder();

    check_ffmpeg(avformat_alloc_output_context2(&format_context_, nullptr, settings_.format.c_str(),
                                                recording_path().c_str()),
                 "avformat_alloc_output_context2");
    stream_ = avformat_new_stream(format_context_, nullptr);
    if (stream_ == nullptr)
      throw std::runtime_error("avformat_new_stream failed");

    std::vector<const AVCodec *> encoders{codec};
    if (is_h264_codec(codec)) {
      for (const auto *name : kH264FallbackNames) {
        const auto *fallback = avcodec_find_encoder_by_name(name);
        if (fallback != nullptr && fallback->id == AV_CODEC_ID_H264 &&
            std::find(encoders.begin(), encoders.end(), fallback) == encoders.end() &&
            avformat_query_codec(format_context_->oformat, fallback->id, FF_COMPLIANCE_NORMAL) > 0)
          encoders.push_back(fallback);
      }
    }

    std::string open_errors;
    bool        encoder_opened = false;
    for (const auto *candidate : encoders) {
      if (is_h264_codec(candidate) &&
          !h264_dimensions_supported(candidate, output_width_, output_height_)) {
        open_errors += h264_size_error(candidate, output_width_, output_height_) + "; ";
        continue;
      }
      AVPixelFormat candidate_pixel_format = AV_PIX_FMT_NONE;
      try {
        candidate_pixel_format = choose_pixel_format(candidate, geometry_);
      } catch (const std::exception &error) {
        open_errors += std::string(candidate->name) + ": " + error.what() + "; ";
        continue;
      }
      codec_context_ = avcodec_alloc_context3(candidate);
      if (codec_context_ == nullptr)
        throw std::runtime_error("avcodec_alloc_context3 failed");

      codec_context_->codec_id     = candidate->id;
      codec_context_->codec_type   = AVMEDIA_TYPE_VIDEO;
      codec_context_->width        = output_width_;
      codec_context_->height       = output_height_;
      codec_context_->pix_fmt      = candidate_pixel_format;
      codec_context_->framerate    = encoder_frame_rate(candidate, settings_.fps);
      codec_context_->time_base    = av_inv_q(codec_context_->framerate);
      codec_context_->gop_size     = 12;
      codec_context_->max_b_frames = 0;
      if (is_h264_codec(candidate) || candidate->id == AV_CODEC_ID_VP9) {
        const long double target_bitrate =
            static_cast<long double>(output_width_) * output_height_ * settings_.fps * 0.1L;
        codec_context_->bit_rate = static_cast<std::int64_t>(
            std::clamp(target_bitrate, 1.0L,
                       static_cast<long double>(std::numeric_limits<std::int64_t>::max() / 2)));
      }
      if (candidate->id == AV_CODEC_ID_MJPEG) {
        codec_context_->color_range = AVCOL_RANGE_JPEG;
        codec_context_->flags |= AV_CODEC_FLAG_QSCALE;
        codec_context_->global_quality = FF_QP2LAMBDA;
        codec_context_->qmin           = 1;
        codec_context_->qmax           = 1;
      }
      if (candidate->id == AV_CODEC_ID_MPEG4) {
        // MPEG-4's defaults are tuned for small bandwidth, which is too destructive for
        // scientific images. Use a bounded quality range instead of an arbitrary bitrate.
        codec_context_->flags |= AV_CODEC_FLAG_QSCALE;
        codec_context_->global_quality = 3 * FF_QP2LAMBDA;
        codec_context_->qmin           = 2;
        codec_context_->qmax           = 5;
      }
      if (candidate->id == AV_CODEC_ID_VP9 && std::strcmp(candidate->name, "libvpx-vp9") == 0) {
        // Large hologram frames make libvpx's default quality preset look like a stalled flush.
        codec_context_->thread_count = kVp9ThreadCount;
        check_ffmpeg(av_opt_set(codec_context_->priv_data, "deadline", "realtime", 0),
                     "av_opt_set (libvpx-vp9 deadline)");
        check_ffmpeg(av_opt_set_int(codec_context_->priv_data, "cpu-used", kVp9CpuUsed, 0),
                     "av_opt_set (libvpx-vp9 cpu-used)");
        check_ffmpeg(av_opt_set_int(codec_context_->priv_data, "row-mt", 1, 0),
                     "av_opt_set (libvpx-vp9 row-mt)");
        check_ffmpeg(av_opt_set_int(codec_context_->priv_data, "tile-columns", kVp9TileColumns, 0),
                     "av_opt_set (libvpx-vp9 tile-columns)");
      }
      if ((format_context_->oformat->flags & AVFMT_GLOBALHEADER) != 0)
        codec_context_->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
      if (is_h264_codec(candidate) && h264_exceeds_level_5_2(output_width_, output_height_) &&
          codec_context_->priv_data != nullptr &&
          (std::strcmp(candidate->name, "libx264") == 0 ||
           std::strcmp(candidate->name, "h264_nvenc") == 0))
        (void)av_opt_set(codec_context_->priv_data, "level", "6.2", 0);

      const int open_result = avcodec_open2(codec_context_, candidate, nullptr);
      if (open_result >= 0) {
        codec                = candidate;
        output_pixel_format_ = candidate_pixel_format;
        encoder_opened       = true;
        break;
      }
      char error_message[AV_ERROR_MAX_STRING_SIZE]{};
      av_strerror(open_result, error_message, sizeof(error_message));
      const char *pixel_name = av_get_pix_fmt_name(candidate_pixel_format);
      open_errors += std::string(candidate->name) + " (" + std::to_string(output_width_) + "x" +
                     std::to_string(output_height_) + ", " +
                     (pixel_name != nullptr ? pixel_name : "unknown pixel format") +
                     "): " + error_message + "; ";
      avcodec_free_context(&codec_context_);
    }
    if (!encoder_opened) {
      throw std::runtime_error("avcodec_open2 failed for encoder candidates: " + open_errors);
    }
    check_ffmpeg(avcodec_parameters_from_context(stream_->codecpar, codec_context_),
                 "avcodec_parameters_from_context");
    stream_->time_base      = codec_context_->time_base;
    stream_->avg_frame_rate = codec_context_->framerate;

    if ((format_context_->oformat->flags & AVFMT_NOFILE) == 0)
      check_ffmpeg(avio_open(&format_context_->pb, recording_path().c_str(), AVIO_FLAG_WRITE),
                   "avio_open");
    check_ffmpeg(avformat_write_header(format_context_, nullptr), "avformat_write_header");

    frame_  = av_frame_alloc();
    packet_ = av_packet_alloc();
    if (frame_ == nullptr || packet_ == nullptr)
      throw std::runtime_error("Failed to allocate FFmpeg frame or packet");
    frame_->format      = output_pixel_format_;
    frame_->width       = codec_context_->width;
    frame_->height      = codec_context_->height;
    frame_->color_range = codec_context_->color_range;
    // Frame properties survive av_frame_make_writable(), so set quality only once.
    frame_->quality  = codec_context_->global_quality;
    frame_->duration = 1; // Each frame spans one encoder time-base tick.
    check_ffmpeg(av_frame_get_buffer(frame_, 32), "av_frame_get_buffer");

    const bool cuda_resized =
        settings_.resize_to_square && settings_.resize_algorithm == "CudaBilinear";
    const int sws_input_width =
        cuda_resized ? output_width_ : static_cast<int>(geometry_.frame_width);
    const int sws_input_height =
        cuda_resized ? output_height_ : static_cast<int>(geometry_.frame_height);
    sws_context_ = sws_getContext(sws_input_width, sws_input_height, input_pixel_format(geometry_),
                                  codec_context_->width, codec_context_->height,
                                  output_pixel_format_, SWS_BILINEAR, nullptr, nullptr, nullptr);
    if (sws_context_ == nullptr)
      throw std::runtime_error("sws_getContext failed");
  }

  void encode_frame(const std::uint8_t *data, std::size_t row_stride) {
    check_ffmpeg(av_frame_make_writable(frame_), "av_frame_make_writable");
    const std::uint8_t *source[]        = {data, nullptr, nullptr, nullptr};
    const int           source_stride[] = {static_cast<int>(row_stride), 0, 0, 0};
    const bool          cuda_resized =
        settings_.resize_to_square && settings_.resize_algorithm == "CudaBilinear";
    const int source_height =
        cuda_resized ? output_height_ : static_cast<int>(geometry_.frame_height);
    if (sws_scale(sws_context_, source, source_stride, 0, source_height, frame_->data,
                  frame_->linesize) <= 0)
      throw std::runtime_error("sws_scale failed");

    frame_->pts = encoded_frames_++;
    check_ffmpeg(avcodec_send_frame(codec_context_, frame_), "avcodec_send_frame");
    write_packets();
  }

  void write_packets() {
    while (true) {
      const auto result = avcodec_receive_packet(codec_context_, packet_);
      if (result == AVERROR(EAGAIN) || result == AVERROR_EOF)
        return;
      check_ffmpeg(result, "avcodec_receive_packet");
      av_packet_rescale_ts(packet_, codec_context_->time_base, stream_->time_base);
      packet_->stream_index = stream_->index;
      check_ffmpeg(av_interleaved_write_frame(format_context_, packet_),
                   "av_interleaved_write_frame");
      av_packet_unref(packet_);
    }
  }

  void encode_frames(const std::uint8_t *data, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
      encode_frame(data + i * buffer_frame_stride_, buffer_row_stride_);
    }
  }

  void finish_encoding() {
    if (footer_completed_)
      return;
    if (codec_context_ == nullptr || format_context_ == nullptr) {
      // No encoder/output was opened (e.g. an empty or partially initialized writer).
      // release() is still safe and repeated calls remain harmless.
      release();
      footer_completed_ = true;
      return;
    }

    check_ffmpeg(avcodec_send_frame(codec_context_, nullptr), "avcodec_send_frame (flush)");
    while (true) {
      const auto result = avcodec_receive_packet(codec_context_, packet_);
      if (result == AVERROR_EOF)
        break;
      if (result == AVERROR(EAGAIN))
        throw std::runtime_error("FFmpeg encoder requested input while draining");
      check_ffmpeg(result, "avcodec_receive_packet (flush)");
      av_packet_rescale_ts(packet_, codec_context_->time_base, stream_->time_base);
      packet_->stream_index = stream_->index;
      check_ffmpeg(av_interleaved_write_frame(format_context_, packet_),
                   "av_interleaved_write_frame (flush)");
      av_packet_unref(packet_);
    }

    check_ffmpeg(av_write_trailer(format_context_), "av_write_trailer");
    release();
    footer_completed_ = true;
  }

  void release() noexcept {
    if (sws_context_ != nullptr)
      sws_freeContext(sws_context_);
    sws_context_ = nullptr;
    av_packet_free(&packet_);
    av_frame_free(&frame_);
    avcodec_free_context(&codec_context_);
    if (format_context_ != nullptr) {
      if (format_context_->pb != nullptr && (format_context_->oformat->flags & AVFMT_NOFILE) == 0)
        avio_closep(&format_context_->pb);
      avformat_free_context(format_context_);
    }
    format_context_ = nullptr;
    stream_         = nullptr;
    device_output_.reset();
    device_input_.reset();
  }

  FfmpegSettings                          settings_;
  detail::RecordingGeometry               geometry_;
  holoflow::core::TDesc                   input_desc_;
  cudaStream_t                            cuda_stream_ = static_cast<cudaStream_t>(0);
  int                                     output_width_;
  int                                     output_height_;
  std::size_t                             buffer_row_stride_;
  std::size_t                             buffer_frame_stride_;
  std::vector<std::uint8_t>               frame_buffer_;
  bool                                    footer_completed_ = false;
  int                                     encoded_frames_   = 0;
  std::unique_ptr<holoflow::core::Tensor> device_input_;
  std::unique_ptr<holoflow::core::Tensor> device_output_;
  AVFormatContext                        *format_context_      = nullptr;
  AVCodecContext                         *codec_context_       = nullptr;
  AVStream                               *stream_              = nullptr;
  AVFrame                                *frame_               = nullptr;
  AVPacket                               *packet_              = nullptr;
  SwsContext                             *sws_context_         = nullptr;
  AVPixelFormat                           output_pixel_format_ = AV_PIX_FMT_NONE;
};

} // namespace

void to_json(nlohmann::json &j, const FfmpegSettings &settings) {
  j = {{"path", settings.path},
       {"count", settings.count},
       {"fps", settings.fps},
       {"format", settings.format},
       {"codec", settings.codec},
       {"resize_to_square", settings.resize_to_square},
       {"resize_algorithm", settings.resize_algorithm}};
}

void from_json(const nlohmann::json &j, FfmpegSettings &settings) {
  j.at("path").get_to(settings.path);
  j.at("count").get_to(settings.count);
  j.at("fps").get_to(settings.fps);
  j.at("format").get_to(settings.format);
  j.at("codec").get_to(settings.codec);
  if (j.contains("resize_to_square"))
    j.at("resize_to_square").get_to(settings.resize_to_square);
  if (j.contains("resize_algorithm"))
    j.at("resize_algorithm").get_to(settings.resize_algorithm);
}

holoflow::core::InferResult FfmpegFactory::infer(std::span<const holoflow::core::TDesc> input_descs,
                                                 const nlohmann::json &jsettings) const {
  const auto settings = jsettings.get<FfmpegSettings>();
  check(input_descs.size() == 1, "expected exactly one input tensor");
  const auto &input = input_descs[0];
  check(input.mem_loc == holoflow::core::MemLoc::Host, "input tensor must be in Host memory");
  check(input.shape.size() == 3, "input tensor must have rank 3 (batch, height, width)");
  check(input.dtype == holoflow::core::DType::U8 || input.dtype == holoflow::core::DType::U16,
        "unsupported input dtype");
  check(input.shape[0] > 0 && input.shape[1] > 0 && input.shape[2] > 0,
        "input dimensions must be positive");
  check(input.shape[1] <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
            input.shape[2] <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
        "input dimensions are too large for FFmpeg");
  check(input.strides.size() == 3, "input tensor must provide rank-3 strides");
  check(input.strides[1] >= 0 &&
            size_t(input.strides[1]) >= input.shape[2] * holoflow::core::size_of(input.dtype),
        "input row stride is too small");
  const auto batch = static_cast<int>(input.shape[0]);
  check(settings.count > 0 && settings.count % batch == 0,
        "frame count must be positive and divisible by batch size");
  const auto geometry = detail::recording_geometry_from_desc(input);
  validate_ffmpeg_settings(settings, geometry);

  return {.input_descs   = {input},
          .output_descs  = {},
          .in_place      = {},
          .owned_inputs  = {false},
          .owned_outputs = {},
          .kind          = holoflow::core::TaskKind::Sync};
}

std::unique_ptr<holoflow::core::ISyncTask>
FfmpegFactory::create(std::span<const holoflow::core::TDesc> input_descs,
                      const nlohmann::json                  &jsettings,
                      const holoflow::core::SyncCreateCtx   &ctx) const {
  infer(input_descs, jsettings);
  return std::make_unique<FfmpegWriter>(jsettings.get<FfmpegSettings>(),
                                        detail::recording_geometry_from_desc(input_descs[0]),
                                        input_descs[0], ctx.stream);
}

std::unique_ptr<holoflow::core::ISyncTask>
FfmpegFactory::update(std::unique_ptr<holoflow::core::ISyncTask> old_task,
                      std::span<const holoflow::core::TDesc>     input_descs,
                      const nlohmann::json                      &jsettings,
                      const holoflow::core::SyncCreateCtx       &ctx) const {
  auto *writer = dynamic_cast<FfmpegWriter *>(old_task.get());
  if (writer == nullptr)
    return create(input_descs, jsettings, ctx);

  infer(input_descs, jsettings);
  const auto settings = jsettings.get<FfmpegSettings>();
  const auto geometry = detail::recording_geometry_from_desc(input_descs[0]);
  if (!writer->can_reuse(settings, geometry, input_descs[0]))
    return create(input_descs, jsettings, ctx);

  writer->update_settings(settings);
  writer->update_stream(ctx.stream);
  return old_task;
}

} // namespace holotask::sinks
