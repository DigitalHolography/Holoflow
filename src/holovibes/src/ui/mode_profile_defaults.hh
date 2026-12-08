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

#pragma once

#include "ui/application_mode.hh"

class QSettings;

namespace holovibes::ui {

// Creates a new profile from widget defaults plus the explicit mode preset.
bool initialize_mode_profile(QSettings &settings, ProfileId profile);

// Replaces Doppler or LSCI with its explicit mode preset and widget defaults.
// Returns false if the defaults snapshot is unavailable or the profile is unsupported.
bool reset_mode_profile(QSettings &settings, ProfileId profile);

} // namespace holovibes::ui
