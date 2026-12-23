// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0

#include "native_logging.hh"
#include "console_sink.hh"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <spdlog/sinks/base_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#ifdef _WIN32
#include <spdlog/details/windows_include.h>
#endif

namespace holoflow::logging {
namespace {

constexpr auto pattern = "[%Y-%m-%d %H:%M:%S.%e] [%n] [thread %t] [%^%l%$] %v";

#ifdef _WIN32
// The stock Windows sink retains the process's stdout HANDLE indefinitely.
// A test runner or embedding application may redirect stdout and close
// that handle, and Windows can reuse its number for an unrelated data file.
class ConsoleSink final : public spdlog::sinks::base_sink<std::mutex> {
  // Keep the formatter (including elapsed-time flags) between writes.
  // The outer sink lock serializes handle changes and formatter updates.
  class Writer final : public spdlog::sinks::wincolor_sink<spdlog::details::console_mutex> {
  public:
    Writer() : wincolor_sink(nullptr, spdlog::color_mode::never) {}

    void emit(HANDLE handle, const spdlog::details::log_msg &message) {
      out_handle_ = handle;
      set_color_mode_impl(spdlog::color_mode::automatic);
      log(message);
      out_handle_ = nullptr;
    }
  } writer_;

  void set_formatter_(std::unique_ptr<spdlog::formatter> formatter) override {
    writer_.set_formatter(std::move(formatter));
  }
  void set_pattern_(const std::string &value) override { writer_.set_pattern(value); }

  void sink_it_(const spdlog::details::log_msg &message) override {
    const auto process = GetCurrentProcess();
    const auto output  = GetStdHandle(STD_OUTPUT_HANDLE);
    HANDLE     copy{};
    if (!output || output == INVALID_HANDLE_VALUE ||
        !DuplicateHandle(process, output, process, &copy, 0, FALSE, DUPLICATE_SAME_ACCESS))
      return;
    std::unique_ptr<void, decltype(&CloseHandle)> owned(copy, &CloseHandle);
    // Discard a message if the target changed while acquiring the reference.
    // Only the private duplicate is used during formatting and output.
    if (output != GetStdHandle(STD_OUTPUT_HANDLE))
      return;
    writer_.emit(copy, message);
  }
  void flush_() override {}
};

#else
using ConsoleSink = spdlog::sinks::stdout_color_sink_mt;
#endif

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

spdlog::sink_ptr console_sink() {
  auto sink = std::make_shared<ConsoleSink>();
  sink->set_pattern(pattern);
  return sink;
}

spdlog::sink_ptr native_sink() {
  if (auto sink = file_sink())
    return sink;
  return console_sink();
}

std::shared_ptr<spdlog::logger> sink_diagnostics() {
  auto host = spdlog::default_logger();
  if (host && !file_sink()) {
#ifdef _WIN32
    // Keep an embedding application's logger alive through the write. Only
    // the unnamed stock stdout configuration needs an owned alternative.
    if (!host->name().empty() || host->sinks().size() != 1 ||
        !dynamic_cast<spdlog::sinks::stdout_color_sink_mt *>(host->sinks().front().get()))
      return host;
#else
    return host;
#endif
  }
  static auto owned = std::make_shared<spdlog::logger>("holoflow-diagnostics", native_sink());
  if (host)
    owned->set_level(host->level());
  return owned;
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
