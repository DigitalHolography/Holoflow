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

#include <QDialog>
#include <QMap>
#include <QStringList>
#include <QVariant>
#include <functional>

#include "ui/application_mode.hh"

namespace holovibes::ui {

class AdvancedSettingsDialog : public QDialog {
public:
  using Values                        = QMap<QString, QVariant>;
  static constexpr int ResetRequested = QDialog::Accepted + 1;
  AdvancedSettingsDialog(ApplicationMode mode, const QMap<QString, QStringList> &choices,
                         std::function<void(const Values &)> apply, QWidget *parent = nullptr);
};

} // namespace holovibes::ui
