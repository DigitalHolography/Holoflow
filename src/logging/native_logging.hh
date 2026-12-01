// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <spdlog/spdlog.h>

namespace holoflow::logging {

spdlog::sink_ptr file_sink();
spdlog::sink_ptr native_sink();
spdlog::logger  *file_diagnostics();

inline spdlog::logger *diagnostics() {
  if (auto *file = file_diagnostics())
    return file;
  return spdlog::default_logger_raw();
}

} // namespace holoflow::logging
