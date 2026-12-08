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

#include "ui/mode_selector_dialog.hh"

#include <QGridLayout>
#include <QPushButton>
#include <QSizePolicy>
#include <array>

namespace holovibes::ui {

ModeSelectorDialog::ModeSelectorDialog(QWidget *parent) : QDialog(parent) {
  setWindowFlags(Qt::Window | Qt::WindowTitleHint | Qt::WindowSystemMenuHint |
                 Qt::WindowMinMaxButtonsHint | Qt::WindowCloseButtonHint);
  setWindowTitle("Holoflow");
  auto *grid = new QGridLayout(this);
  grid->setRowStretch(0, 1);
  grid->setRowStretch(1, 1);
  grid->setColumnStretch(0, 1);
  grid->setColumnStretch(1, 1);
  constexpr std::array modes = {ApplicationMode::General, ApplicationMode::Doppler,
                                ApplicationMode::DopplerClinical, ApplicationMode::Lsci};
  for (int i = 0; i < static_cast<int>(modes.size()); ++i) {
    auto *button = new QPushButton(mode_display_name(modes[i]), this);
    button->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
    grid->addWidget(button, i / 2, i % 2);
    connect(button, &QPushButton::clicked, this, [this, mode = modes[i]] {
      selected_mode_ = mode;
      accept();
    });
  }
}

} // namespace holovibes::ui
