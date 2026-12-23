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

#include "logger.hh"

#include "../../logging/console_sink.hh"
#include <spdlog/spdlog.h>

namespace holocam {

std::shared_ptr<spdlog::logger> logger() {
  static std::shared_ptr<spdlog::logger> logger = [] {
    auto sink = holoflow::logging::console_sink();

    auto log = std::make_shared<spdlog::logger>("holocam", sink);
    log->set_level(spdlog::default_logger()->level());
    log->flush_on(spdlog::level::warn);

    spdlog::register_logger(log);

    return log;
  }();
  return logger;
}

} // namespace holocam
