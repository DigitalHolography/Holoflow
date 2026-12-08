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

#include <QApplication>
#include <QCheckBox>
#include <QMessageBox>
#include <QPushButton>
#include <QSettings>
#include <cstdlib>
#include <optional>
#include <string_view>

#include "app_utils.hh"
#include "bug.hh"
#include "holoflow/core/graph_spec.hh"
#include "holoflow/core/registry.hh"
#include "holoflow/runtime/compiler.hh"
#include "holoflow/runtime/graph_exec.hh"
#include "logger.hh"
#include "spdlog/common.h"
#include "ui/main_window.hh"
#include "ui/mode_selector_dialog.hh"
#include "ui/startup_preferences.hh"
#include "ui/theme.hh"
#include "ui/widgets/quiver_widget.hh"

#include "holonp/arange.hh"

int main(int argc, char **argv) {
#if defined(HOLOFLOW_COVERAGE_PROBE)
  if (argc == 2 && std::string_view(argv[1]) == "--coverage-probe") {
    return EXIT_SUCCESS;
  }
#endif

  spdlog::set_level(spdlog::level::debug);

  holonp::ArangeSettings s{
      .start  = 0.0,
      .stop   = 10.0,
      .step   = 0.5,
      .dtype  = holoflow::core::DType::F32,
      .device = holoflow::core::MemLoc::Device,
  };

  nlohmann::json j = s;

  spdlog::info("ArangeSettings as JSON: {}", j.dump(2));

  QCoreApplication::setOrganizationName("Digital Holography Foundation");
  QCoreApplication::setApplicationName("Holovibes");
  QCoreApplication::setApplicationVersion(HOLOVIBES_VERSION_SEMVER2);
  holovibes::utils::setupAppData();
  QApplication app(argc, argv);
  QSettings    theme_settings;
  holovibes::ui::migrate_legacy_themes(theme_settings);
  holovibes::ui::apply_saved_theme(app, theme_settings);

  app.setWindowIcon(QIcon(":/resources/holovibes/assets/holovibes_logo.png"));
  auto choose_mode = []() -> std::optional<holovibes::ui::ApplicationMode> {
    holovibes::ui::ModeSelectorDialog mode_dialog;
    mode_dialog.showMaximized();
    if (mode_dialog.exec() != QDialog::Accepted)
      return std::nullopt;
    return mode_dialog.selected_mode();
  };
  const auto startup_preferences = holovibes::ui::load_startup_preferences(QSettings{});
  const auto initial_mode =
      startup_preferences.automatic_mode ? startup_preferences.automatic_mode : choose_mode();
  if (!initial_mode) {
    return EXIT_SUCCESS;
  }
  holovibes::ui::MainWindow main_window;
  main_window.set_mode(*initial_mode);
  main_window.show();
  QObject::connect(&main_window, &holovibes::ui::MainWindow::change_mode_requested, &main_window,
                   [&] {
                     if (const auto mode = choose_mode())
                       main_window.set_mode(*mode);
                   });
  if (!startup_preferences.automatic_mode && startup_preferences.show_suggestion) {
    QMessageBox prompt(&main_window);
    prompt.setWindowTitle(QObject::tr("Fast startup"));
    prompt.setIcon(QMessageBox::Question);
    prompt.setText(QObject::tr("Always start Holovibes in %1?")
                       .arg(holovibes::ui::mode_display_name(*initial_mode)));
    // Keep the menu path together if the informative text wraps.
    prompt.setInformativeText(QObject::tr(
        "You can change this later in File\u00A0>\u00A0Preferences\u00A0>\u00A0Startup."));
    auto *always_button =
        prompt.addButton(QObject::tr("Always start in this mode"), QMessageBox::AcceptRole);
    auto *choose_button =
        prompt.addButton(QObject::tr("Keep choosing on startup"), QMessageBox::RejectRole);
    prompt.setDefaultButton(choose_button);
    auto *hide_checkbox = new QCheckBox(QObject::tr("Hide this popup on launch"), &prompt);
    prompt.setCheckBox(hide_checkbox);
    prompt.exec();

    auto updated_preferences = startup_preferences;
    if (prompt.clickedButton() == always_button)
      updated_preferences.automatic_mode = *initial_mode;
    if (hide_checkbox->isChecked())
      updated_preferences.show_suggestion = false;
    if (updated_preferences.automatic_mode || !updated_preferences.show_suggestion) {
      QSettings settings;
      holovibes::ui::save_startup_preferences(settings, updated_preferences);
      settings.sync();
    }
  }
  return QApplication::exec();
}
