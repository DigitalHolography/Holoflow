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

#include "ui/recording_name.hh"

#include "holotask/sinks/ffmpeg_formats.hh"

#include <QFileInfo>
#include <algorithm>

namespace holovibes::ui {
namespace {

constexpr int kAcquisitionDigits = 3;

} // namespace

QString acquisition_label(int acquisition_id) {
  return QStringLiteral("AQ%1").arg(std::max(acquisition_id, 1), kAcquisitionDigits, 10,
                                    QChar('0'));
}

QString recording_file_name(const QString &name_template, const QString &session_date,
                            const QString &format, int acquisition_id) {
  QString name = name_template;
  name.replace(QStringLiteral("{date}"), session_date, Qt::CaseInsensitive);
  name = QFileInfo(name).fileName();
  if (name.isEmpty())
    name = QStringLiteral("recording");

  const auto   *format_info = holotask::sinks::ffmpeg_format(format.toStdString());
  const QString extension =
      format_info == nullptr
          ? QStringLiteral("holo")
          : QString::fromUtf8(format_info->extension.data(), format_info->extension.size());
  return QStringLiteral("%1_%2.%3").arg(name, acquisition_label(acquisition_id), extension);
}

} // namespace holovibes::ui
