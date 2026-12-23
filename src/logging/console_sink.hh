// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <spdlog/logger.h>

namespace holoflow::logging {
spdlog::sink_ptr console_sink();
std::shared_ptr<spdlog::logger> sink_diagnostics();
} // namespace holoflow::logging
