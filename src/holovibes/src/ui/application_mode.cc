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

#include "ui/application_mode.hh"

#include <QObject>

namespace holovibes::ui {

QString profile_storage_key(ProfileId profile) {
  switch (profile) {
  case ProfileId::Doppler:
    return QStringLiteral("doppler");
  case ProfileId::Lsci:
    return QStringLiteral("lsci");
  case ProfileId::General:
    return QStringLiteral("general");
  }
  return {};
}

QString mode_display_name(ApplicationMode mode) {
  switch (mode) {
  case ApplicationMode::Doppler:
    return QObject::tr("Doppler");
  case ApplicationMode::DopplerClinical:
    return QObject::tr("Doppler Clinical");
  case ApplicationMode::Lsci:
    return QObject::tr("LSCI");
  case ApplicationMode::General:
    return QObject::tr("Advanced Settings");
  }
  return {};
}

QString mode_file_id(ApplicationMode mode) {
  switch (mode) {
  case ApplicationMode::Doppler:
    return QStringLiteral("doppler");
  case ApplicationMode::DopplerClinical:
    return QStringLiteral("doppler_clinical");
  case ApplicationMode::Lsci:
    return QStringLiteral("lsci");
  case ApplicationMode::General:
    return QStringLiteral("general");
  }
  return {};
}

std::optional<ApplicationMode> mode_from_file_id(const QString &id) {
  if (id == QStringLiteral("doppler"))
    return ApplicationMode::Doppler;
  if (id == QStringLiteral("doppler_clinical"))
    return ApplicationMode::DopplerClinical;
  if (id == QStringLiteral("lsci"))
    return ApplicationMode::Lsci;
  if (id == QStringLiteral("general"))
    return ApplicationMode::General;
  return std::nullopt;
}

} // namespace holovibes::ui
