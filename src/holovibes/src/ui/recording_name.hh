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

#include <QString>

namespace holovibes::ui {

QString acquisition_label(int acquisition_id);
QString recording_file_name(const QString &name_template, const QString &patient,
                            const QString &eye, const QString &session_date, const QString &format,
                            int acquisition_id);

} // namespace holovibes::ui
