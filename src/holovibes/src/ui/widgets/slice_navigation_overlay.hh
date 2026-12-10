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

#include <QRect>
#include <QRectF>
#include <QString>
#include <QWidget>
#include <vector>

namespace holovibes::ui {

/// Transparent layer drawing the slice guide bands over a TensorDisplayWidget image.
class SliceNavigationOverlay : public QWidget {
  Q_OBJECT

public:
  explicit SliceNavigationOverlay(QWidget *parent);

  /// `image` is the displayed image in widget pixels; `bands` are in [0, 1] image coordinates
  /// measured from its top-left corner; `hint` is drawn in the image's bottom-left corner.
  void set_state(const QRect &image, const std::vector<QRectF> &bands, const QString &hint);

protected:
  void paintEvent(QPaintEvent *event) override;

private:
  QRect               image_;
  std::vector<QRectF> bands_;
  QString             hint_;
};

} // namespace holovibes::ui
