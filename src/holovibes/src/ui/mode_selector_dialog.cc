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

#include "ui/mode_selector_dialog.hh"

#include <QFocusEvent>
#include <QGridLayout>
#include <QLinearGradient>
#include <QPainter>
#include <QPainterPath>
#include <QPushButton>
#include <QSizePolicy>
#include <array>

namespace holovibes::ui {

namespace {

constexpr qreal kTileCornerRadius     = 12.0;
constexpr qreal kImageOpacity         = 0.75;
constexpr int   kOverlayAlpha         = 95;
constexpr int   kPressedOverlayAlpha  = 130;
constexpr int   kLabelPointSize       = 24;
constexpr int   kPlaceholderPointSize = 10;
constexpr int   kTileInset            = 2;
constexpr int   kCaptionInset         = 24;
constexpr qreal kHoverBorderWidth     = 3.0;
constexpr qreal kFocusBorderWidth     = 2.0;
constexpr qreal kIdleBorderWidth      = 1.0;

class ModeImageButton final : public QPushButton {
public:
  explicit ModeImageButton(ApplicationMode mode, QWidget *parent)
      : QPushButton(mode_display_name(mode), parent),
        image_(
            QStringLiteral(":/resources/holovibes/assets/modes/%1.png").arg(mode_file_id(mode))) {
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
    setCursor(Qt::PointingHandCursor);
  }

protected:
  void focusInEvent(QFocusEvent *event) override {
    QPushButton::focusInEvent(event);
    keyboard_focus_visible_ = event->reason() == Qt::TabFocusReason ||
                              event->reason() == Qt::BacktabFocusReason ||
                              event->reason() == Qt::ShortcutFocusReason;
    update();
  }

  void focusOutEvent(QFocusEvent *event) override {
    QPushButton::focusOutEvent(event);
    keyboard_focus_visible_ = false;
    update();
  }

  void paintEvent(QPaintEvent *) override {
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing);
    painter.setRenderHint(QPainter::SmoothPixmapTransform);

    const QRectF bounds = rect().adjusted(kTileInset, kTileInset, -kTileInset, -kTileInset);
    if (bounds.isEmpty())
      return;
    QPainterPath clip;
    clip.addRoundedRect(bounds, kTileCornerRadius, kTileCornerRadius);
    painter.setClipPath(clip);
    painter.fillRect(bounds, QColor(QStringLiteral("#17252E")));

    painter.setOpacity(kImageOpacity);
    if (image_.isNull()) {
      QLinearGradient gradient(bounds.topLeft(), bounds.bottomRight());
      gradient.setColorAt(0.0, QColor(QStringLiteral("#245267")));
      gradient.setColorAt(1.0, QColor(QStringLiteral("#3A7069")));
      painter.fillRect(bounds, gradient);
    } else {
      QRectF      source(image_.rect());
      const qreal target_aspect = bounds.width() / bounds.height();
      if (source.width() / source.height() > target_aspect)
        source.setWidth(source.height() * target_aspect);
      else
        source.setHeight(source.width() / target_aspect);
      source.moveCenter(QPointF(image_.width() / 2.0, image_.height() / 2.0));
      painter.drawPixmap(bounds, image_, source);
    }
    painter.setOpacity(1.0);
    painter.fillRect(bounds, QColor(0, 0, 0, isDown() ? kPressedOverlayAlpha : kOverlayAlpha));

    QFont label_font = font();
    label_font.setBold(true);
    label_font.setPointSize(kLabelPointSize);
    painter.setFont(label_font);
    painter.setPen(Qt::white);
    painter.drawText(bounds, Qt::AlignCenter, text());

    if (image_.isNull()) {
      QFont caption_font = font();
      caption_font.setPointSize(kPlaceholderPointSize);
      painter.setFont(caption_font);
      painter.setPen(QColor(255, 255, 255, 190));
      painter.drawText(bounds.adjusted(kCaptionInset, 0, -kCaptionInset, -kCaptionInset),
                       Qt::AlignBottom | Qt::AlignLeft, tr("IMAGE PLACEHOLDER"));
    }

    painter.setClipping(false);
    const QColor border_color = underMouse()              ? QColor(Qt::white)
                                : keyboard_focus_visible_ ? palette().color(QPalette::Highlight)
                                                          : QColor(255, 255, 255, 100);
    const qreal  border_width = underMouse()              ? kHoverBorderWidth
                                : keyboard_focus_visible_ ? kFocusBorderWidth
                                                          : kIdleBorderWidth;
    painter.setPen(QPen(border_color, border_width));
    painter.setBrush(Qt::NoBrush);
    painter.drawRoundedRect(bounds, kTileCornerRadius, kTileCornerRadius);
  }

private:
  QPixmap image_;
  bool    keyboard_focus_visible_ = false;
};

} // namespace

ModeSelectorDialog::ModeSelectorDialog(QWidget *parent) : QDialog(parent) {
  setWindowFlags(Qt::Window | Qt::WindowTitleHint | Qt::WindowSystemMenuHint |
                 Qt::WindowMinMaxButtonsHint | Qt::WindowCloseButtonHint);
  setWindowTitle("Holoflow");
  auto *grid = new QGridLayout(this);
  grid->setRowStretch(0, 1);
  grid->setRowStretch(1, 1);
  grid->setColumnStretch(0, 1);
  grid->setColumnStretch(1, 1);
  constexpr std::array modes = {ApplicationMode::General, ApplicationMode::Doppler,
                                ApplicationMode::DopplerClinical, ApplicationMode::Lsci};
  for (int i = 0; i < static_cast<int>(modes.size()); ++i) {
    auto *button = new ModeImageButton(modes[i], this);
    grid->addWidget(button, i / 2, i % 2);
    connect(button, &QPushButton::clicked, this, [this, mode = modes[i]] {
      selected_mode_ = mode;
      accept();
    });
  }
}

} // namespace holovibes::ui
