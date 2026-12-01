// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0

#include "native_logging.hh"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <spdlog/sinks/base_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>

namespace holoflow::logging {
namespace {

constexpr auto pattern = "[%Y-%m-%d %H:%M:%S.%e] [%n] [thread %t] [%^%l%$] %v";

class NativeFileSink final : public spdlog::sinks::base_sink<std::mutex> {
public:
  explicit NativeFileSink(const std::filesystem::path &path) {
    if (path.has_parent_path())
      std::filesystem::create_directories(path.parent_path());
    stream_.open(path, std::ios::binary | std::ios::app);
    if (!stream_)
      throw spdlog::spdlog_ex("could not open destination for append");
    set_pattern(pattern);
  }

private:
  void sink_it_(const spdlog::details::log_msg &message) override {
    spdlog::memory_buf_t text;
    formatter_->format(message, text);
    stream_.write(text.data(), static_cast<std::streamsize>(text.size()));
    flush_();
  }

  void flush_() override {
    if (!stream_.flush())
      throw spdlog::spdlog_ex("could not write to HOLOFLOW_LOG_FILE");
  }

  std::ofstream stream_;
};

} // namespace

spdlog::sink_ptr file_sink() {
  static const auto sink = []() -> spdlog::sink_ptr {
#ifdef _WIN32
    const auto *path = _wgetenv(L"HOLOFLOW_LOG_FILE");
#else
    const auto *path = std::getenv("HOLOFLOW_LOG_FILE");
#endif
    if (path == nullptr || *path == 0)
      return {};
    try {
      return std::make_shared<NativeFileSink>(path);
    } catch (const std::exception &error) {
      std::fprintf(stderr, "HOLOFLOW_LOG_FILE: %s. Using console logging.\n", error.what());
      return {};
    }
  }();
  return sink;
}

spdlog::sink_ptr native_sink() {
  if (auto sink = file_sink())
    return sink;
  auto sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
  sink->set_pattern(pattern);
  return sink;
}

spdlog::logger *file_diagnostics() {
  static auto logger = []() -> std::unique_ptr<spdlog::logger> {
    auto sink = file_sink();
    if (!sink)
      return {};
    return std::make_unique<spdlog::logger>("holoflow-diagnostics", sink);
  }();
  if (logger)
    logger->set_level(spdlog::default_logger_raw()->level());
  return logger.get();
}

} // namespace holoflow::logging
