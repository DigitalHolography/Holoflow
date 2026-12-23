// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <filesystem>

namespace holoflow::runtime::detail {
std::filesystem::path containing_module_directory();
const std::filesystem::path &cuda_include_directory();
} // namespace holoflow::runtime::detail
