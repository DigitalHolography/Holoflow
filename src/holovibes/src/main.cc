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
#include <QTimer>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string_view>
#include <utility>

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
  holovibes::ui::apply_dark_clinical_theme(app);

  app.setWindowIcon(QIcon(":/resources/holovibes/assets/holovibes_logo.png"));
  auto choose_mode = [](std::function<void(const QString &)> on_selected) -> bool {
    holovibes::ui::ModeSelectorDialog mode_dialog;
    mode_dialog.set_mode_selected_handler(std::move(on_selected));
    mode_dialog.showMaximized();
    QTimer::singleShot(0, &mode_dialog, &QWidget::showMaximized);
    return mode_dialog.exec() == QDialog::Accepted;
  };
  std::unique_ptr<holovibes::ui::MainWindow> main_window;
  if (!choose_mode([&](const QString &mode) {
        main_window = std::make_unique<holovibes::ui::MainWindow>();
        main_window->set_mode(mode);
        main_window->show();
      })) {
    return EXIT_SUCCESS;
  }
  QObject::connect(main_window.get(), &holovibes::ui::MainWindow::change_mode_requested,
                   main_window.get(),
                   [&] { choose_mode([&](const QString &mode) { main_window->set_mode(mode); }); });
  return QApplication::exec();
}
