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

#include "ui/controls_panel.hh"

#include "ui/widgets/collapsible_section.hh"

#include <QBoxLayout>
#include <QFrame>
#include <QResizeEvent>
#include <QScrollBar>
#include <QSettings>
#include <QVBoxLayout>
#include <algorithm>
#include <utility>

namespace holovibes::ui {
namespace {

constexpr int kStackBelowWidth     = 680;
constexpr int kUnstackAboveWidth   = 700;
constexpr int kMinimumPanelWidth   = 280;
constexpr int kPreferredPanelWidth = 700;
constexpr int kColumnSpacing       = 12;

constexpr std::array section_ids{"import",          "export",          "view",
                                 "post_processing", "image_rendering", "pipeline_queues",
                                 "auto_focus"};

class ControlsColumnResizer final : public QObject {
public:
  ControlsColumnResizer(QBoxLayout *layout, QWidget *divider, QWidget *processing_column,
                        QObject *parent)
      : QObject(parent), layout_(layout), divider_(divider), processing_column_(processing_column) {
  }

protected:
  bool eventFilter(QObject *watched, QEvent *event) override {
    if (event->type() == QEvent::Resize) {
      const int width = static_cast<QResizeEvent *>(event)->size().width();
      const int threshold =
          layout_->direction() == QBoxLayout::TopToBottom ? kUnstackAboveWidth : kStackBelowWidth;
      const bool stacked = width < threshold;
      layout_->setDirection(stacked ? QBoxLayout::TopToBottom : QBoxLayout::LeftToRight);
      divider_->setVisible(!stacked && !processing_column_->isHidden());
    }
    return QObject::eventFilter(watched, event);
  }

private:
  QBoxLayout *layout_;
  QWidget    *divider_;
  QWidget    *processing_column_;
};

} // namespace

ControlsPanel::ControlsPanel(const ControlsPanelWidgets &widgets, QWidget *parent)
    : QScrollArea(parent) {
  setObjectName("controlsScrollArea");
  viewport()->setObjectName("controlsScrollViewport");
  setWidgetResizable(true);
  setFrameShape(QFrame::NoFrame);
  setHorizontalScrollBarPolicy(Qt::ScrollBarAsNeeded);
  setMinimumWidth(kMinimumPanelWidth);
  setSizePolicy(QSizePolicy::Preferred, QSizePolicy::Expanding);

  content_ = new QWidget();
  content_->setObjectName("controlsContent");
  content_->setSizePolicy(QSizePolicy::Preferred, QSizePolicy::Preferred);
  auto *columns   = new QHBoxLayout(content_);
  columns_layout_ = columns;
  columns->setContentsMargins(0, 0, 0, 0);
  columns->setSpacing(kColumnSpacing);
  columns->setSizeConstraint(QLayout::SetNoConstraint);

  auto make_column = [this](QWidget *parent) {
    auto *column = new QWidget(parent);
    column->setObjectName("controlsColumn");
    auto *layout = new QVBoxLayout(column);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(kColumnSpacing);
    return std::pair{column, layout};
  };
  auto [acquisition_column, acquisition_layout] = make_column(content_);
  auto [processing_column, processing_layout]   = make_column(content_);
  processing_column_                            = processing_column;

  auto add_section = [this](ControlsSection id, const QString &title, QWidget *widget,
                            QVBoxLayout *layout, QWidget *parent) {
    auto *section = new CollapsibleSection(title, parent);
    section->setObjectName(QString::fromLatin1(section_ids[static_cast<size_t>(id)]));
    section->setContentWidget(widget);
    layout->addWidget(section);
    sections_[static_cast<size_t>(id)] = section;
    connect(section, &CollapsibleSection::expandedChanged, content_,
            [this]() { content_->updateGeometry(); });
  };

  add_section(ControlsSection::Import, tr("Import"), widgets.import_widget, acquisition_layout,
              acquisition_column);
  add_section(ControlsSection::Export, tr("Export"), widgets.export_widget, acquisition_layout,
              acquisition_column);
  add_section(ControlsSection::View, tr("View"), widgets.view_widget, acquisition_layout,
              acquisition_column);
  add_section(ControlsSection::PostProcessing, tr("Post Processing"),
              widgets.post_processing_widget, acquisition_layout, acquisition_column);
  acquisition_layout->addStretch(1);

  add_section(ControlsSection::Rendering, tr("Image Rendering"), widgets.render_widget,
              processing_layout, processing_column);
  add_section(ControlsSection::Queues, tr("Pipeline Queues"), widgets.queues_widget,
              processing_layout, processing_column);
  add_section(ControlsSection::Autofocus, tr("Auto Focus"), widgets.autofocus_widget,
              processing_layout, processing_column);
  processing_layout->addStretch(1);

  auto *divider = new QFrame(content_);
  divider_      = divider;
  divider->setObjectName("controlsColumnDivider");
  divider->setFixedWidth(1);
  divider->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Expanding);
  columns->addWidget(acquisition_column);
  columns->addWidget(divider);
  columns->addWidget(processing_column);

  setWidget(content_);
  viewport()->installEventFilter(
      new ControlsColumnResizer(columns, divider, processing_column, this));
}

int ControlsPanel::preferred_width() const {
  return std::max(content_->sizeHint().width() + verticalScrollBar()->sizeHint().width() +
                      kColumnSpacing,
                  kPreferredPanelWidth);
}

void ControlsPanel::set_section_visible(ControlsSection section, bool visible) {
  sections_[static_cast<size_t>(section)]->setVisible(visible);
  const bool processing_visible =
      !sections_[static_cast<size_t>(ControlsSection::Rendering)]->isHidden() ||
      !sections_[static_cast<size_t>(ControlsSection::Queues)]->isHidden() ||
      !sections_[static_cast<size_t>(ControlsSection::Autofocus)]->isHidden();
  processing_column_->setVisible(processing_visible);
  divider_->setVisible(processing_visible &&
                       columns_layout_->direction() == QBoxLayout::LeftToRight);
}

void ControlsPanel::save_expanded_state(QSettings &settings) const {
  for (size_t i = 0; i < sections_.size(); ++i) {
    settings.setValue(QStringLiteral("expanded/%1").arg(QLatin1String(section_ids[i])),
                      sections_[i]->isExpanded());
  }
}

void ControlsPanel::restore_expanded_state(QSettings &settings) {
  for (size_t i = 0; i < sections_.size(); ++i) {
    const bool expanded =
        settings.value(QStringLiteral("expanded/%1").arg(QLatin1String(section_ids[i])), true)
            .toBool();
    sections_[i]->setExpanded(expanded);
  }
}

} // namespace holovibes::ui
