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

#include "ui/widgets/collapsible_section.hh"

#include <QFormLayout>
#include <QMouseEvent>
#include <QSizePolicy>
#include <QVBoxLayout>

namespace holovibes::ui {

CollapsibleSection::CollapsibleSection(const QString &title, QWidget *parent, bool expanded)
    : QGroupBox(parent), title_(title), expanded_(expanded) {
  setSizePolicy(QSizePolicy::Preferred, QSizePolicy::Maximum);
  updateTitle();
}

void CollapsibleSection::setContentWidget(QWidget *widget) {
  content_widget_ = widget;
  if (auto *group = qobject_cast<QGroupBox *>(widget)) {
    group->setTitle(QString());
    group->setObjectName(QStringLiteral("collapsibleContentGroup"));
    group->setStyleSheet(
        QStringLiteral("QGroupBox#collapsibleContentGroup { border: none; margin-top: 0; }"));
  }
  auto *layout = new QVBoxLayout(this);
  layout->setContentsMargins(6, 6, 6, 6);
  layout->addWidget(widget);
  widget->setVisible(expanded_);
}

void CollapsibleSection::setContentForm(QFormLayout *form) {
  content_form_ = form;
  setLayout(form);
  for (int row = 0; row < form->rowCount(); ++row) {
    form->setRowVisible(row, expanded_);
  }
}

void CollapsibleSection::setExpanded(bool expanded) {
  if (expanded_ == expanded) {
    return;
  }
  expanded_ = expanded;
  if (content_widget_) {
    content_widget_->setVisible(expanded_);
  }
  if (content_form_) {
    for (int row = 0; row < content_form_->rowCount(); ++row) {
      content_form_->setRowVisible(row, expanded_);
    }
  }
  updateTitle();
  emit expandedChanged(expanded_);
}

void CollapsibleSection::mousePressEvent(QMouseEvent *event) {
  if (event->position().y() <= 30) {
    setExpanded(!expanded_);
    return;
  }
  QGroupBox::mousePressEvent(event);
}

void CollapsibleSection::updateTitle() {
  setTitle((expanded_ ? QStringLiteral("▴ ") : QStringLiteral("▾ ")) + title_);
}

} // namespace holovibes::ui
