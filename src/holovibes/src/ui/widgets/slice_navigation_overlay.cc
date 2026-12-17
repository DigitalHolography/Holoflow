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

#include "ui/widgets/slice_navigation_overlay.hh"

#include <QPainter>
#include <algorithm>

namespace holovibes::ui {

namespace {

const QColor kBandOutline(255, 65, 65, 225);
const QColor kBandFill(240, 40, 40, 45);
// Bands stay visible when they are thinner than a screen pixel.
constexpr double kMinBandPixels = 1.0;

const QColor   kHintBackground(0, 0, 0, 185);
const QColor   kHintText(Qt::white);
constexpr int  kHintPointSize = 9;
constexpr int  kHintMargin    = 6; ///< Between the hint and the image edges.
constexpr int  kHintPaddingX  = 4; ///< Around the hint text, inside its background.
constexpr int  kHintPaddingY  = 2;
constexpr auto kHintAlignment = Qt::AlignLeft | Qt::AlignBottom | Qt::TextWordWrap;

} // namespace

SliceNavigationOverlay::SliceNavigationOverlay(QWidget *parent) : QWidget(parent) {
  setAttribute(Qt::WA_TransparentForMouseEvents);
  setAttribute(Qt::WA_NoSystemBackground);
  setFocusPolicy(Qt::NoFocus);
}

void SliceNavigationOverlay::set_state(const QRect &image, const std::vector<QRectF> &bands,
                                       const QString &hint) {
  if (image_ == image && bands_ == bands && hint_ == hint) {
    return;
  }
  image_ = image;
  bands_ = bands;
  hint_  = hint;
  update();
}

void SliceNavigationOverlay::paintEvent(QPaintEvent *) {
  QPainter painter(this);
  painter.setClipRect(image_);
  painter.setPen(kBandOutline);
  painter.setBrush(kBandFill);
  for (const auto &band : bands_) {
    painter.drawRect(QRectF(image_.x() + band.x() * image_.width(),
                            image_.y() + band.y() * image_.height(),
                            std::max(kMinBandPixels, band.width() * image_.width()),
                            std::max(kMinBandPixels, band.height() * image_.height())));
  }

  QFont font = painter.font();
  font.setPointSize(kHintPointSize);
  painter.setFont(font);
  const QRect area = image_.adjusted(kHintMargin, kHintMargin, -kHintMargin, -kHintMargin);
  const QRect text = painter.boundingRect(area, kHintAlignment, hint_);
  painter.fillRect(text.adjusted(-kHintPaddingX, -kHintPaddingY, kHintPaddingX, kHintPaddingY),
                   kHintBackground);
  painter.setPen(kHintText);
  painter.drawText(area, kHintAlignment, hint_);
}

} // namespace holovibes::ui
