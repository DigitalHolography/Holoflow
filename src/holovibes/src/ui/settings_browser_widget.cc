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

#include "ui/settings_browser_widget.hh"

#include <QHBoxLayout>
#include <QLineEdit>
#include <QListWidget>
#include <QStackedWidget>
#include <QVBoxLayout>
#include <QVariant>

namespace holovibes::ui {
namespace {
constexpr int kCategoryListWidth = 190;
}

SettingsBrowserWidget::SettingsBrowserWidget(const QString &search_placeholder, QWidget *parent)
    : QWidget(parent) {
  auto *layout = new QVBoxLayout(this);
  layout->setContentsMargins(0, 0, 0, 0);
  search_ = new QLineEdit(this);
  search_->setPlaceholderText(search_placeholder);
  layout->addWidget(search_);

  auto *body = new QHBoxLayout();
  layout->addLayout(body, 1);
  categories_ = new QListWidget(this);
  categories_->setFixedWidth(kCategoryListWidth);
  body->addWidget(categories_);
  pages_ = new QStackedWidget(this);
  body->addWidget(pages_, 1);

  connect(categories_, &QListWidget::currentRowChanged, pages_, &QStackedWidget::setCurrentIndex);
  connect(search_, &QLineEdit::textChanged, this, [this](const QString &query) { filter(query); });
}

void SettingsBrowserWidget::add_page(const QString &title, QWidget *page) {
  pages_->addWidget(page);
  categories_->addItem(title);
  if (categories_->count() == 1)
    categories_->setCurrentRow(0);
}

void SettingsBrowserWidget::filter(const QString &query) {
  const QString needle      = query.trimmed().toLower();
  int           first_match = -1;
  for (int i = 0; i < pages_->count(); ++i) {
    bool has_match = needle.isEmpty();
    for (QWidget *row : pages_->widget(i)->findChildren<QWidget *>()) {
      const QVariant search_text = row->property("searchText");
      if (!search_text.isValid())
        continue;
      const bool matches = needle.isEmpty() || search_text.toString().contains(needle);
      row->setVisible(matches);
      has_match |= matches;
    }
    categories_->item(i)->setHidden(!has_match);
    if (has_match && first_match < 0)
      first_match = i;
  }
  const int current = categories_->currentRow();
  if (first_match >= 0 && (current < 0 || categories_->item(current)->isHidden()))
    categories_->setCurrentRow(first_match);
}

} // namespace holovibes::ui
