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

#include <QGraphicsBlurEffect>
#include <QGridLayout>
#include <QLabel>
#include <QPushButton>
#include <QSizePolicy>
#include <QStackedLayout>
#include <QTimer>
#include <QVBoxLayout>
#include <utility>

namespace holovibes::ui {

ModeSelectorDialog::ModeSelectorDialog(QWidget *parent) : QDialog(parent) {
  setWindowFlags(Qt::Window | Qt::WindowTitleHint | Qt::WindowSystemMenuHint |
                 Qt::WindowMinMaxButtonsHint | Qt::WindowCloseButtonHint);
  setWindowTitle("Holoflow");
  auto *stack = new QStackedLayout(this);
  stack->setStackingMode(QStackedLayout::StackAll);
  auto *tiles = new QWidget(this);
  auto *grid  = new QGridLayout(tiles);
  stack->addWidget(tiles);
  grid->setRowStretch(0, 1);
  grid->setRowStretch(1, 1);
  grid->setColumnStretch(0, 1);
  grid->setColumnStretch(1, 1);
  const QString modes[] = {"Doppler", "Doppler Clinical", "LSCI", "Advanced Settings"};
  for (int i = 0; i < 4; ++i) {
    auto *tile   = new QWidget(tiles);
    auto *layout = new QVBoxLayout(tile);
    auto *button = new QPushButton(modes[i], tile);
    button->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
    layout->addWidget(button);
    auto *caption = new QLabel(modes[i], tile);
    caption->setAlignment(Qt::AlignCenter);
    layout->addWidget(caption);
    grid->addWidget(tile, i / 2, i % 2);
    connect(button, &QPushButton::clicked, this, [this, tiles, mode = modes[i]] {
      if (loading_overlay_->isVisible()) {
        return;
      }
      tiles->setGraphicsEffect(new QGraphicsBlurEffect(tiles));
      tiles->setEnabled(false);
      loading_overlay_->show();
      loading_overlay_->raise();
      QTimer::singleShot(50, this, [this, mode] {
        if (mode_selected_handler_) {
          mode_selected_handler_(mode);
        }
        accept();
      });
    });
  }

  loading_overlay_ = new QWidget(this);
  loading_overlay_->setStyleSheet("background-color: rgba(0, 0, 0, 120);");
  auto *loading_layout = new QVBoxLayout(loading_overlay_);
  loading_layout->addStretch();
  auto *loading_label = new QLabel(tr("Opening mode..."), loading_overlay_);
  loading_label->setAlignment(Qt::AlignCenter);
  loading_label->setStyleSheet("font-size: 24px; background: transparent;");
  loading_layout->addWidget(loading_label);
  loading_layout->addStretch();
  stack->addWidget(loading_overlay_);
  loading_overlay_->hide();
}

void ModeSelectorDialog::set_mode_selected_handler(std::function<void(const QString &)> handler) {
  mode_selected_handler_ = std::move(handler);
}

} // namespace holovibes::ui
