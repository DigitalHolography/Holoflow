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

#include <QGroupBox>

class QFormLayout;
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

private:
  void updateTitle();

  QString      title_;
  QWidget     *content_widget_ = nullptr;
  QFormLayout *content_form_   = nullptr;
  bool         expanded_       = true;
};

} // namespace holovibes::ui
