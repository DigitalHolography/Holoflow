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

#include "ui/startup_preferences.hh"

#include <QSettings>

namespace holovibes::ui {

namespace {
constexpr auto kStartupModeKey    = "preferences/startup_mode";
constexpr auto kShowSuggestionKey = "preferences/show_startup_suggestion";
} // namespace

StartupPreferences load_startup_preferences(const QSettings &settings) {
  return {
      .automatic_mode  = mode_from_file_id(settings.value(kStartupModeKey).toString()),
      .show_suggestion = settings.value(kShowSuggestionKey, true).toBool(),
  };
}

void save_startup_preferences(QSettings &settings, const StartupPreferences &preferences) {
  if (preferences.automatic_mode)
    settings.setValue(kStartupModeKey, mode_file_id(*preferences.automatic_mode));
  else
    settings.remove(kStartupModeKey);
  settings.setValue(kShowSuggestionKey, preferences.show_suggestion);
}

} // namespace holovibes::ui
