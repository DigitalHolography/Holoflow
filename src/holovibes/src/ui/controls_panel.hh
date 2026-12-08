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

#include <QScrollArea>
#include <array>
#include <cstddef>

class QSettings;
class QBoxLayout;

namespace holovibes::ui {

class CollapsibleSection;

enum class ControlsSection { Import, Export, View, PostProcessing, Rendering, Queues, Autofocus };

struct ControlsPanelWidgets {
  QWidget *import_widget;
  QWidget *export_widget;
  QWidget *view_widget;
  QWidget *post_processing_widget;
  QWidget *render_widget;
  QWidget *queues_widget;
  QWidget *autofocus_widget;
};

class ControlsPanel final : public QScrollArea {
public:
  explicit ControlsPanel(const ControlsPanelWidgets &widgets, QWidget *parent = nullptr);

  int  preferred_width() const;
  void set_section_visible(ControlsSection section, bool visible);
  void save_expanded_state(QSettings &settings) const;
  void restore_expanded_state(QSettings &settings);

private:
  static constexpr size_t                          section_count_ = 7;
  std::array<CollapsibleSection *, section_count_> sections_{};
  QWidget                                         *content_           = nullptr;
  QWidget                                         *processing_column_ = nullptr;
  QWidget                                         *divider_           = nullptr;
  QBoxLayout                                      *columns_layout_    = nullptr;
};

} // namespace holovibes::ui
