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

} // namespace

SliceNavigationOverlay::SliceNavigationOverlay(QWidget *parent) : QWidget(parent) {
  setAttribute(Qt::WA_TransparentForMouseEvents);
  setAttribute(Qt::WA_NoSystemBackground);
}

void SliceNavigationOverlay::set_state(const QRect &image, const std::vector<QRectF> &bands) {
  if (image_ == image && bands_ == bands) {
    return;
  }
  image_ = image;
  bands_ = bands;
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
}

} // namespace holovibes::ui
