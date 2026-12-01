#pragma once

#include <QGroupBox>

class QFormLayout;
class QKeyEvent;
class QMouseEvent;

namespace holovibes::ui {

class CollapsibleSection : public QGroupBox {
  Q_OBJECT

public:
  explicit CollapsibleSection(const QString &title, QWidget *parent = nullptr,
                              bool expanded = true);

  void setContentWidget(QWidget *widget);
  void setContentForm(QFormLayout *form);
  bool isExpanded() const { return expanded_; }
  void setExpanded(bool expanded);

signals:
  void expandedChanged(bool expanded);

protected:
  void mousePressEvent(QMouseEvent *event) override;
  void keyPressEvent(QKeyEvent *event) override;

private:
  void updateTitle();

  QString title_;
  QWidget *content_widget_ = nullptr;
  QFormLayout *content_form_ = nullptr;
  bool expanded_ = true;
};

} // namespace holovibes::ui
