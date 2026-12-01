#include "ui/widgets/collapsible_section.hh"

#include <QFormLayout>
#include <QKeyEvent>
#include <QMouseEvent>
#include <QSizePolicy>
#include <QVBoxLayout>

namespace holovibes::ui {

CollapsibleSection::CollapsibleSection(const QString &title, QWidget *parent, bool expanded)
    : QGroupBox(parent), title_(title), expanded_(expanded) {
  setFocusPolicy(Qt::StrongFocus);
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

void CollapsibleSection::keyPressEvent(QKeyEvent *event) {
  if (event->key() == Qt::Key_Space || event->key() == Qt::Key_Return) {
    setExpanded(!expanded_);
    return;
  }
  QGroupBox::keyPressEvent(event);
}

void CollapsibleSection::updateTitle() {
  setTitle((expanded_ ? QStringLiteral("▴ ") : QStringLiteral("▾ ")) + title_);
}

} // namespace holovibes::ui
