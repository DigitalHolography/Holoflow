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
#include <QWidget>

class QListWidget;
class QLineEdit;
class QStackedWidget;

namespace holovibes::ui {

// Pages own their setting rows. A searchable row exposes a lowercase searchText property.
class SettingsBrowserWidget final : public QWidget {
public:
  explicit SettingsBrowserWidget(const QString &search_placeholder, QWidget *parent = nullptr);
  void add_page(const QString &title, QWidget *page);

private:
  void filter(const QString &query);

  QLineEdit      *search_     = nullptr;
  QListWidget    *categories_ = nullptr;
  QStackedWidget *pages_      = nullptr;
};

} // namespace holovibes::ui
