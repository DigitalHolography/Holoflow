// Copyright 2025 Digital Holography Foundation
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

#pragma once

#include <QString>
#include <optional>

namespace holovibes::ui {

// Doppler and Clinical have the same processing state. Clinical changes presentation only.
enum class ApplicationMode { Doppler, DopplerClinical, Lsci, General };
enum class ProfileId { Doppler, Lsci, General };

constexpr ProfileId profile_id(ApplicationMode mode) {
  switch (mode) {
  case ApplicationMode::Doppler:
  case ApplicationMode::DopplerClinical:
    return ProfileId::Doppler;
  case ApplicationMode::Lsci:
    return ProfileId::Lsci;
  case ApplicationMode::General:
    return ProfileId::General;
  }
  return ProfileId::General;
}

// Storage IDs are stable and independent of translated display names.
QString                        profile_storage_key(ProfileId profile);
QString                        mode_display_name(ApplicationMode mode);
QString                        mode_file_id(ApplicationMode mode);
std::optional<ApplicationMode> mode_from_file_id(const QString &id);

} // namespace holovibes::ui
