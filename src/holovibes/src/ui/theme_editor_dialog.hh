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

#include "ui/theme.hh"
#include <QDialog>

class QPushButton;
class QSettings;

namespace holovibes::ui {

class ThemeEditorDialog : public QDialog {
public:
  ThemeEditorDialog(QWidget *parent, QSettings &settings, const QString &id);
  QString selected_id() const { return selected_id_; }

private:
  void update_color_buttons();
  void save(bool as_new);
  void import_theme();
  void export_theme();
  void delete_theme();

  QSettings                   &settings_;
  QString                      selected_id_;
  ThemePalette                 palette_;
  QMap<QString, QPushButton *> color_buttons_;
};

} // namespace holovibes::ui
