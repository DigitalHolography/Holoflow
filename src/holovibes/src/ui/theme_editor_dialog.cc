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

#include "ui/theme_editor_dialog.hh"

#include <QApplication>
#include <QColorDialog>
#include <QDialogButtonBox>
#include <QFile>
#include <QFileDialog>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QIcon>
#include <QInputDialog>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPixmap>
#include <QPushButton>
#include <QSaveFile>
#include <QScrollArea>
#include <QSettings>
#include <QVBoxLayout>

namespace holovibes::ui {

ThemeEditorDialog::ThemeEditorDialog(QWidget *parent, QSettings &settings, const QString &id)
    : QDialog(parent), settings_(settings), selected_id_(id), palette_(theme_palette(id)) {
  setWindowTitle(tr("Customize theme"));
  resize(540, 650);
  auto *layout = new QVBoxLayout(this);
  auto *hint = new QLabel(tr("Choose a color to edit it. Save As creates a named theme; Light and "
                             "Dark stay unchanged."),
                          this);
  hint->setWordWrap(true);
  layout->addWidget(hint);
  auto *scroll = new QScrollArea(this);
  scroll->setWidgetResizable(true);
  auto *content = new QWidget(scroll);
  auto *form    = new QFormLayout(content);
  for (const auto &key : theme_color_keys()) {
    auto *button = new QPushButton(content);
    color_buttons_.insert(key, button);
    QString label = key;
    label.replace(QLatin1Char('_'), QLatin1Char(' '));
    form->addRow(label, button);
    connect(button, &QPushButton::clicked, this, [this, key]() {
      const QColor color =
          QColorDialog::getColor(QColor(palette_.value(key)), this, tr("Choose %1 color").arg(key));
      if (color.isValid()) {
        palette_.insert(key, color.name(QColor::HexRgb).toUpper());
        update_color_buttons();
      }
    });
  }
  scroll->setWidget(content);
  layout->addWidget(scroll);
  auto *actions    = new QHBoxLayout();
  auto  add_action = [this, actions](const QString &label, auto action) {
    auto *button = new QPushButton(label, this);
    actions->addWidget(button);
    connect(button, &QPushButton::clicked, this, action);
  };
  add_action(tr("Save"), [this]() { save(false); });
  add_action(tr("Save As…"), [this]() { save(true); });
  add_action(tr("Import…"), [this]() { import_theme(); });
  add_action(tr("Export…"), [this]() { export_theme(); });
  if (id.startsWith(QLatin1String("custom_")))
    add_action(tr("Delete"), [this]() { delete_theme(); });
  layout->addLayout(actions);
  auto *buttons = new QDialogButtonBox(QDialogButtonBox::Close, this);
  connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
  layout->addWidget(buttons);
  update_color_buttons();
}

void ThemeEditorDialog::update_color_buttons() {
  for (auto it = color_buttons_.cbegin(); it != color_buttons_.cend(); ++it) {
    const QColor color(palette_.value(it.key()));
    QPixmap      swatch(24, 16);
    swatch.fill(color);
    it.value()->setIcon(QIcon(swatch));
    it.value()->setText(color.name(QColor::HexRgb).toUpper());
  }
}

void ThemeEditorDialog::save(bool as_new) {
  const bool    update_existing = !as_new && selected_id_.startsWith(QLatin1String("custom_"));
  bool          ok              = true;
  const QString current_name    = selected_id_.startsWith(QLatin1String("custom_"))
                                      ? custom_theme_name(selected_id_)
                                  : selected_id_ == QLatin1String("dark") ? tr("Dark")
                                                                          : tr("Light");
  const QString suggested_name  = selected_id_.startsWith(QLatin1String("custom_"))
                                      ? tr("%1 copy").arg(current_name)
                                      : tr("%1 custom").arg(current_name);
  const QString name = update_existing
                           ? current_name
                           : QInputDialog::getText(this, tr("Save custom theme"), tr("Theme name:"),
                                                   QLineEdit::Normal, suggested_name, &ok)
                                 .trimmed();
  if (!ok)
    return;
  QString       error;
  const QString id =
      save_custom_theme(update_existing ? selected_id_ : QString{}, name, palette_, &error);
  if (id.isEmpty()) {
    QMessageBox::warning(this, tr("Cannot save theme"), error);
    return;
  }
  if (saved_theme_id(settings_) == id)
    apply_saved_theme(*qApp, settings_);
  selected_id_ = id;
  accept();
}

void ThemeEditorDialog::import_theme() {
  const QString path =
      QFileDialog::getOpenFileName(this, tr("Import theme"), {}, tr("Theme JSON (*.json)"));
  if (path.isEmpty())
    return;
  QFile file(path);
  if (!file.open(QIODevice::ReadOnly)) {
    QMessageBox::warning(this, tr("Cannot import theme"), file.errorString());
    return;
  }
  QString      name, error;
  ThemePalette palette;
  if (!import_theme_json(file.readAll(), name, palette, &error)) {
    QMessageBox::warning(this, tr("Cannot import theme"), error);
    return;
  }
  bool name_in_use = name.compare(QLatin1String("light"), Qt::CaseInsensitive) == 0 ||
                     name.compare(QLatin1String("dark"), Qt::CaseInsensitive) == 0;
  for (const auto &existing_id : custom_theme_ids())
    name_in_use |= custom_theme_name(existing_id).compare(name, Qt::CaseInsensitive) == 0;
  if (name_in_use)
    name = tr("%1 copy").arg(name);
  bool confirmed = false;
  name           = QInputDialog::getText(this, tr("Import theme"), tr("Name for imported theme:"),
                                         QLineEdit::Normal, name, &confirmed)
                       .trimmed();
  if (!confirmed)
    return;
  const QString id = save_custom_theme({}, name, palette, &error);
  if (id.isEmpty()) {
    QMessageBox::warning(this, tr("Cannot import theme"), error);
    return;
  }
  selected_id_ = id;
  accept();
}

void ThemeEditorDialog::export_theme() {
  const QString name = selected_id_.startsWith(QLatin1String("custom_"))
                           ? custom_theme_name(selected_id_)
                       : selected_id_ == QLatin1String("dark") ? QStringLiteral("Dark")
                                                               : QStringLiteral("Light");
  const QString path = QFileDialog::getSaveFileName(
      this, tr("Export theme"), name + QStringLiteral(".json"), tr("Theme JSON (*.json)"));
  if (path.isEmpty())
    return;
  QSaveFile        file(path);
  const QByteArray json = export_theme_json(name, palette_);
  if (!file.open(QIODevice::WriteOnly) || file.write(json) != json.size() || !file.commit())
    QMessageBox::warning(this, tr("Cannot export theme"), file.errorString());
}

void ThemeEditorDialog::delete_theme() {
  if (QMessageBox::question(
          this, tr("Delete theme"),
          tr("Delete the custom theme “%1”?").arg(custom_theme_name(selected_id_))) !=
      QMessageBox::Yes)
    return;
  const bool was_active = saved_theme_id(settings_) == selected_id_;
  QString    error;
  if (!delete_custom_theme(settings_, selected_id_, &error)) {
    QMessageBox::warning(this, tr("Cannot delete theme"), error);
    return;
  }
  if (was_active)
    apply_saved_theme(*qApp, settings_);
  selected_id_ = QStringLiteral("light");
  accept();
}

} // namespace holovibes::ui
