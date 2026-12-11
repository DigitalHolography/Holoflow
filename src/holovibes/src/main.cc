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
#include <QSettings>
#include <cstdlib>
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
  holovibes::ui::MainWindow main_window;
  main_window.show();
  return QApplication::exec();
}
