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

#include "ui/advanced_settings_dialog.hh"
#include "ui/settings_browser_widget.hh"
#include "ui/settings_constraints.hh"

#include "holotask/sinks/ffmpeg_formats.hh"

#include <QCheckBox>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QFont>
#include <QFrame>
#include <QHBoxLayout>
#include <QHash>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPalette>
#include <QPushButton>
#include <QScrollArea>
#include <QSet>
#include <QSettings>
#include <QSignalBlocker>
#include <QVBoxLayout>
#include <QVector>
#include <algorithm>
#include <cmath>
#include <limits>

namespace holovibes::ui {

namespace {

bool is_post_processing_key(const QString &key) {
  for (const QString &prefix :
       {QStringLiteral("flatfield"), QStringLiteral("spatial_contrast"),
        QStringLiteral("local_pca"), QStringLiteral("pct"), QStringLiteral("registration"),
        QStringLiteral("accumulation"), QStringLiteral("range_"), QStringLiteral("reticle")}) {
    if (key.startsWith(prefix)) {
      return true;
    }
  }
  return false;
}

QString display_name(QString key) {
  key.replace('_', ' ');
  key.replace('/', " / ");
  if (!key.isEmpty()) {
    key[0] = key[0].toUpper();
  }
  return key;
}

QString description_for(const QString &key) {
  static const QHash<QString, QString> descriptions{
      {"import/camera_mode", "Use a live camera instead of reading a .holo file."},
      {"import/file_path", "Input .holo file to read for this mode."},
      {"import/load_method", "Choose where input frames are buffered while reading."},
      {"import/camera_type", "Camera model used for live acquisition."},
      {"import/camera_config", "Configuration selected for the camera."},
      {"import/fps_limit", "Maximum playback rate for a .holo file; zero removes the limit."},
      {"import/sampling_frequency_hz", "Input sampling rate used for time-based calculations."},
      {"import/start_index", "First input frame to process."},
      {"import/end_index", "Frame after the last input frame to process."},
      {"export/enabled", "Enable recording from the current pipeline."},
      {"export/image_type", "Choose raw or processed frames for recording."},
      {"export/format", "File format used for new recordings."},
      {"export/codec", "Video codec used by formats that support codecs."},
      {"export/resize_algorithm", "Method used to resize exported video frames."},
      {"export/file_name_template", "File name pattern for new recordings."},
      {"export/file_path", "Destination for the next recording."},
      {"export/tag", "Tag stored with the recording."},
      {"export/frame_count_enabled", "Limit recording to a chosen number of frames."},
      {"export/frame_count", "Number of frames to record when the limit is enabled."},
      {"rendering/image_mode", "Image calculation displayed by the processing pipeline."},
      {"rendering/batch_size", "Number of input frames processed together."},
      {"rendering/time_stride", "Frames skipped between successive time windows."},
      {"rendering/filter_2d", "Enable the two-dimensional spatial frequency filter."},
      {"rendering/filter_inner", "Inner radius of the spatial frequency filter."},
      {"rendering/filter_outer", "Outer radius of the spatial frequency filter."},
      {"rendering/space_transform", "Method used to propagate each frame in space."},
      {"rendering/time_transform", "Method used to combine frames over time."},
      {"rendering/time_window", "Number of frames in each temporal calculation."},
      {"rendering/lambda_nm", "Illumination wavelength in nanometres."},
      {"rendering/focus_mm", "Propagation distance used for focus, in millimetres."},
      {"rendering/asp_padding_enabled", "Pad frames before angular spectrum propagation."},
      {"rendering/asp_padded_width", "Width of the padded frame."},
      {"rendering/asp_padded_height", "Height of the padded frame."},
      {"rendering/convolution", "Convolution kernel applied to the image."},
      {"rendering/convolution_divide", "Divide by the selected convolution kernel."},
      {"pipeline_queues/automatic", "Let the planner choose queue depths automatically."},
      {"pipeline_queues/max_vram_percent", "Maximum share of video memory used by queues."},
      {"pipeline_queues/max_ram_percent", "Maximum share of system memory used by queues."},
      {"pipeline_queues/target_frames_per_batch", "Preferred frames per processing batch."},
      {"pipeline_queues/manual_depths", "Queue depths used when automatic sizing is off."},
      {"view/image_type", "Image type shown in the view."},
      {"view/z_origin", "First depth index shown in the view."},
      {"view/z_width", "Number of depth indices shown in the view."},
      {"view/range_start", "Lower display range bound."},
      {"view/range_end", "Upper display range bound."},
      {"view/reticle", "Show the reticle over the image."},
      {"view/reticle_radius", "Radius of the reticle."},
      {"view/xy_processed_flip_x", "Flip the processed image horizontally."},
      {"view/xy_processed_flip_y", "Flip the processed image vertically."},
      {"view/flatfield", "Apply flat-field correction."},
      {"view/flatfield_cutoff_period_um", "Cutoff period for flat-field correction."},
      {"view/spatial_contrast_window_size", "Window size for spatial contrast calculation."},
      {"view/spatial_contrast_method", "Method used to calculate spatial contrast."},
      {"view/spatial_contrast_display_max", "Upper display bound for spatial contrast."},
      {"view/spatial_contrast_invert_display", "Invert spatial contrast display values."},
      {"view/local_pca_kernel", "Kernel size used by local PCA."},
      {"view/local_pca_stride", "Step between local PCA kernels."},
      {"view/local_pca_rank_factor", "Rank factor used by local PCA."},
      {"view/local_pca_rectangular", "Allow separate horizontal and vertical local PCA sizes."},
      {"view/accumulation", "Number of images combined for display."},
      {"view/registration", "Align processed images before display."},
      {"view/registration_radius", "Radius used for image registration."},
      {"view/pct", "Clip display contrast by percentile."},
      {"view/pct_radius", "Radius used for percentile contrast clipping."},
      {"autofocus/enabled", "Enable automatic focus correction."},
      {"autofocus/nb_subaps", "Number of subapertures used for focus estimation."},
      {"autofocus/nb_iter", "Number of focus optimisation iterations."},
      {"autofocus/skip_subapertures_outside_pupil", "Ignore subapertures outside the pupil."},
      {"autofocus/use_graph_laplacian", "Use graph Laplacian slope recovery."},
  };
  if (key.startsWith(QStringLiteral("autofocus/z")) && key.endsWith(QStringLiteral("_enabled")))
    return QObject::tr("Include this Zernike term in autofocus correction.");
  return descriptions.value(key, QObject::tr("Description to be added."));
}

struct Editor {
  QString                   key;
  QWidget                  *row;
  std::function<QVariant()> value;
  QVariant                  initial;
};

bool same_value(const QVariant &left, const QVariant &right) {
  if (right.metaType().id() == QMetaType::Double)
    return std::abs(left.toDouble() - right.toDouble()) < 1e-9;
  return left == right;
}

enum class SettingType { Text, Boolean, Integer, Decimal, List };

SettingType setting_type(const QString &key) {
  static const QSet<QString> booleans{"import/camera_mode",
                                      "export/enabled",
                                      "export/frame_count_enabled",
                                      "rendering/filter_2d",
                                      "rendering/asp_padding_enabled",
                                      "rendering/convolution_divide",
                                      "pipeline_queues/automatic",
                                      "view/flatfield",
                                      "view/local_pca_rectangular",
                                      "view/spatial_contrast_invert_display",
                                      "view/registration",
                                      "view/registration_ellipse",
                                      "view/reticle",
                                      "view/xy_processed_flip_x",
                                      "view/xy_processed_flip_y",
                                      "view/pct",
                                      "autofocus/enabled",
                                      "autofocus/skip_subapertures_outside_pupil",
                                      "autofocus/use_graph_laplacian"};
  static const QSet<QString> integers{"import/fps_limit",
                                      "import/start_index",
                                      "import/end_index",
                                      "export/frame_count",
                                      "rendering/batch_size",
                                      "rendering/time_stride",
                                      "rendering/filter_inner",
                                      "rendering/filter_outer",
                                      "rendering/time_window",
                                      "rendering/lambda_nm",
                                      "rendering/focus_mm",
                                      "rendering/asp_padded_width",
                                      "rendering/asp_padded_height",
                                      "pipeline_queues/max_vram_percent",
                                      "pipeline_queues/max_ram_percent",
                                      "pipeline_queues/target_frames_per_batch",
                                      "view/z_origin",
                                      "view/z_width",
                                      "view/range_start",
                                      "view/range_end",
                                      "view/accumulation",
                                      "view/spatial_contrast_window_size",
                                      "view/local_pca_kernel",
                                      "view/local_pca_stride",
                                      "view/local_pca_width_x",
                                      "view/local_pca_width_y",
                                      "view/local_pca_stride_x",
                                      "view/local_pca_stride_y",
                                      "autofocus/nb_subaps",
                                      "autofocus/nb_iter"};
  static const QSet<QString> decimals{"import/sampling_frequency_hz",
                                      "view/flatfield_cutoff_period_um",
                                      "view/local_pca_rank_factor",
                                      "view/spatial_contrast_display_max",
                                      "view/registration_radius",
                                      "view/reticle_radius",
                                      "view/pct_radius"};
  if (booleans.contains(key) ||
      (key.startsWith(QStringLiteral("autofocus/z")) && key.endsWith(QStringLiteral("_enabled"))))
    return SettingType::Boolean;
  if (integers.contains(key))
    return SettingType::Integer;
  if (decimals.contains(key))
    return SettingType::Decimal;
  if (key == QStringLiteral("pipeline_queues/manual_depths"))
    return SettingType::List;
  return SettingType::Text;
}

QVariant typed_value(const QVariant &value, SettingType type) {
  switch (type) {
  case SettingType::Boolean:
    return value.toBool();
  case SettingType::Integer:
    return value.toInt();
  case SettingType::Decimal:
    return value.toDouble();
  case SettingType::List:
    return value.toList();
  case SettingType::Text:
    return value.toString();
  }
  return value;
}

} // namespace

AdvancedSettingsDialog::AdvancedSettingsDialog(ApplicationMode                     mode,
                                               const QMap<QString, QStringList>   &choices,
                                               std::function<void(const Values &)> apply,
                                               QWidget                            *parent)
    : QDialog(parent) {
  setWindowTitle(mode == ApplicationMode::General
                     ? tr("Advanced Settings")
                     : tr("Advanced Settings — %1").arg(mode_display_name(mode)));
  resize(900, 620);
  setMinimumSize(640, 420);

  auto *root    = new QVBoxLayout(this);
  auto *browser = new SettingsBrowserWidget(tr("Search settings"), this);
  root->addWidget(browser, 1);

  QVector<Editor>                           editors;
  QHash<QString, QWidget *>                 controls;
  QHash<QString, std::function<QVariant()>> readers;
  QSettings                                 settings;
  const QString prefix = QStringLiteral("modes/%1/").arg(profile_storage_key(profile_id(mode)));
  settings.beginGroup(QStringLiteral("modes/__defaults"));
  const QStringList   default_keys = settings.allKeys();
  const QSet<QString> current_keys(default_keys.cbegin(), default_keys.cend());
  settings.endGroup();
  QComboBox *format_combo = nullptr;
  QComboBox *codec_combo  = nullptr;
  QString    initial_format;
  QString    initial_codec;
  const auto add_category = [&](const QString &title, const QString &group,
                                const std::function<bool(const QString &)> &include,
                                const QStringList                          &preferred_order) {
    auto *page = new QScrollArea(browser);
    page->setWidgetResizable(true);
    page->setFrameShape(QFrame::NoFrame);
    auto *content = new QWidget(page);
    auto *column  = new QVBoxLayout(content);
    column->setSpacing(10);
    auto *heading = new QLabel(title, content);
    QFont font    = heading->font();
    font.setPointSize(font.pointSize() + 3);
    font.setBold(true);
    heading->setFont(font);
    column->addWidget(heading);

    settings.beginGroup(prefix + group);
    QStringList keys = preferred_order;
    for (const QString &key : settings.childKeys()) {
      if (!keys.contains(key))
        keys.append(key);
    }
    for (const QString &key : keys) {
      if (!include(key) || !current_keys.contains(group + '/' + key))
        continue;
      const QString     full_key = group + '/' + key;
      const SettingType type     = setting_type(full_key);
      const QVariant    stored   = settings.value(key);
      if (stored.metaType().id() == QMetaType::QByteArray)
        continue;
      const QVariant initial     = typed_value(stored, type);
      const QString  description = description_for(full_key);
      auto          *row         = new QWidget(content);
      row->setProperty(
          "searchText",
          (title + ' ' + display_name(key) + ' ' + description + ' ' + full_key).toLower());
      auto *row_layout = new QHBoxLayout(row);
      row_layout->setContentsMargins(0, 4, 0, 4);
      auto *details        = new QWidget(row);
      auto *details_layout = new QVBoxLayout(details);
      details_layout->setContentsMargins(0, 0, 0, 0);
      auto *label = new QLabel(display_name(key), details);
      label->setWordWrap(true);
      details_layout->addWidget(label);
      auto *explanation = new QLabel(description, details);
      explanation->setWordWrap(true);
      QFont small_font = explanation->font();
      small_font.setPointSize(std::max(7, small_font.pointSize() - 1));
      explanation->setFont(small_font);
      explanation->setForegroundRole(QPalette::PlaceholderText);
      details_layout->addWidget(explanation);
      details->setMinimumWidth(220);
      row_layout->addWidget(details, 1);
      QWidget                  *control = nullptr;
      std::function<QVariant()> read;
      if (full_key == QStringLiteral("export/format")) {
        auto *combo = new QComboBox(row);
        for (const auto &format : holotask::sinks::kFfmpegFormats) {
          combo->addItem(QString::fromUtf8(format.label.data(), format.label.size()),
                         QString::fromUtf8(format.name.data(), format.name.size()));
        }
        int selected = combo->findData(initial.toString());
        if (selected < 0 && !initial.toString().isEmpty()) {
          combo->addItem(initial.toString(), initial.toString());
          selected = combo->count() - 1;
        }
        combo->setCurrentIndex(selected < 0 ? 0 : selected);
        format_combo   = combo;
        initial_format = initial.toString();
        control        = combo;
        read           = [combo]() { return combo->currentData(); };
      } else if (full_key == QStringLiteral("export/codec")) {
        auto *combo   = new QComboBox(row);
        codec_combo   = combo;
        initial_codec = initial.toString();
        control       = combo;
        read          = [combo]() { return combo->currentData(); };
      } else if (choices.contains(full_key)) {
        auto *combo = new QComboBox(row);
        combo->addItems(choices.value(full_key));
        if (!initial.toString().isEmpty() && combo->findText(initial.toString()) < 0)
          combo->addItem(initial.toString());
        combo->setCurrentText(initial.toString());
        control = combo;
        read    = [combo]() { return combo->currentText(); };
      } else if (type == SettingType::Boolean) {
        auto *check = new QCheckBox(row);
        check->setChecked(initial.toBool());
        control = check;
        read    = [check]() { return check->isChecked(); };
      } else if (type == SettingType::Integer) {
        // An editor without a field-specific range must not clamp a saved value on Apply.
        auto *edit = new QLineEdit(initial.toString(), row);
        control    = edit;
        read       = [edit, full_key]() -> QVariant {
          bool      ok    = false;
          const int value = edit->text().toInt(&ok);
          if (const auto range = integer_setting_range(full_key))
            ok = ok && value >= range->first && value <= range->second;
          return ok ? QVariant(value) : QVariant{};
        };
      } else if (type == SettingType::Decimal) {
        auto *edit = new QLineEdit(
            QString::number(initial.toDouble(), 'g', std::numeric_limits<double>::max_digits10),
            row);
        control = edit;
        read    = [edit]() -> QVariant {
          bool         ok    = false;
          const double value = edit->text().toDouble(&ok);
          return ok && std::isfinite(value) ? QVariant(value) : QVariant{};
        };
      } else if (type == SettingType::List) {
        QStringList numbers;
        for (const QVariant &entry : initial.toList())
          numbers.append(entry.toString());
        auto *edit               = new QLineEdit(numbers.join(QStringLiteral(", ")), row);
        control                  = edit;
        const int expected_count = initial.toList().size();
        edit->setToolTip(tr("Enter %1 comma-separated queue depths.").arg(expected_count));
        read = [edit, expected_count]() -> QVariant {
          QVariantList result;
          for (const QString &part : edit->text().split(',', Qt::SkipEmptyParts)) {
            bool      ok    = false;
            const int depth = part.trimmed().toInt(&ok);
            if (!ok || depth < kManualQueueDepthMin || depth > kManualQueueDepthMax)
              return {};
            result.append(depth);
          }
          return result.size() == expected_count ? QVariant(result) : QVariant{};
        };
      } else {
        auto *edit = new QLineEdit(initial.toString(), row);
        control    = edit;
        read       = [edit]() { return edit->text(); };
      }
      control->setMinimumWidth(180);
      row_layout->addWidget(control);
      column->addWidget(row);
      controls.insert(full_key, control);
      readers.insert(full_key, read);
      editors.append({full_key, row, std::move(read), initial});
    }
    settings.endGroup();
    column->addStretch();
    page->setWidget(content);
    browser->add_page(title, page);
  };

  const auto all = [](const QString &) { return true; };
  add_category(tr("Import"), QStringLiteral("import"), all,
               {"camera_mode", "file_path", "fps_limit", "start_index", "end_index", "load_method",
                "camera_type", "camera_config", "sampling_frequency_hz"});
  add_category(tr("Export"), QStringLiteral("export"), all,
               {"enabled", "image_type", "format", "codec", "resize_algorithm",
                "file_name_template", "file_path", "tag", "frame_count_enabled", "frame_count"});
  add_category(tr("View"), QStringLiteral("view"),
               [](const QString &key) { return !is_post_processing_key(key); },
               {"image_type", "z_origin", "z_width", "xy_processed_flip_x", "xy_processed_flip_y"});
  add_category(tr("Post Processing"), QStringLiteral("view"), is_post_processing_key,
               {"accumulation",
                "flatfield",
                "flatfield_cutoff_period_um",
                "range_start",
                "range_end",
                "reticle",
                "reticle_radius",
                "pct",
                "pct_radius",
                "registration",
                "registration_radius",
                "registration_ellipse",
                "spatial_contrast_window_size",
                "spatial_contrast_method",
                "spatial_contrast_display_max",
                "spatial_contrast_invert_display",
                "local_pca_kernel",
                "local_pca_stride",
                "local_pca_rank_factor",
                "local_pca_rectangular",
                "local_pca_width_x",
                "local_pca_width_y",
                "local_pca_stride_x",
                "local_pca_stride_y"});
  add_category(tr("Image Rendering"), QStringLiteral("rendering"), all,
               {"image_mode", "batch_size", "time_stride", "filter_2d", "filter_inner",
                "filter_outer", "space_transform", "time_transform", "time_window", "lambda_nm",
                "focus_mm", "asp_padding_enabled", "asp_padded_width", "asp_padded_height",
                "convolution", "convolution_divide"});
  add_category(tr("Pipeline Queues"), QStringLiteral("pipeline_queues"), all,
               {"automatic", "max_vram_percent", "max_ram_percent", "target_frames_per_batch",
                "manual_depths"});
  add_category(tr("Auto Focus"), QStringLiteral("autofocus"), all,
               {"enabled", "nb_subaps", "nb_iter", "skip_subapertures_outside_pupil",
                "use_graph_laplacian", "z2_enabled", "z3_enabled", "z4_enabled", "z5_enabled",
                "z6_enabled", "z7_enabled", "z8_enabled", "z9_enabled", "z10_enabled"});

  if (format_combo && codec_combo) {
    const auto refresh_codecs = [format_combo, codec_combo, initial_format, initial_codec]() {
      const QString previous = codec_combo->currentData().toString();
      codec_combo->clear();
      const auto *format =
          holotask::sinks::ffmpeg_format(format_combo->currentData().toString().toStdString());
      if (format) {
        for (const auto &codec : format->codecs) {
          codec_combo->addItem(QString::fromUtf8(codec.label.data(), codec.label.size()),
                               QString::fromUtf8(codec.name.data(), codec.name.size()));
        }
      }
      if (codec_combo->count() == 0) {
        codec_combo->addItem(QObject::tr("Not used for this format"), QString());
        codec_combo->setEnabled(false);
      } else {
        codec_combo->setEnabled(true);
      }
      const QString wanted = previous.isEmpty() ? initial_codec : previous;
      int           index  = codec_combo->findData(wanted);
      if (index < 0 && format_combo->currentData().toString() == initial_format &&
          !wanted.isEmpty()) {
        codec_combo->addItem(wanted, wanted);
        index = codec_combo->count() - 1;
      }
      codec_combo->setCurrentIndex(index < 0 ? 0 : index);
    };
    refresh_codecs();
    connect(format_combo, qOverload<int>(&QComboBox::currentIndexChanged), this,
            [refresh_codecs](int) { refresh_codecs(); });
  }

  const auto refresh_dependencies = [controls, readers]() {
    const auto checked = [&readers](const QString &key) {
      return readers.contains(key) && readers.value(key)().toBool();
    };
    const auto enabled = [&controls](const QString &key, bool value) {
      if (QWidget *control = controls.value(key, nullptr))
        control->setEnabled(value);
    };
    const bool camera = checked(QStringLiteral("import/camera_mode"));
    for (const QString &key : {"file_path", "fps_limit", "start_index", "end_index", "load_method"})
      enabled(QStringLiteral("import/") + key, !camera);
    for (const QString &key : {"camera_type", "camera_config"})
      enabled(QStringLiteral("import/") + key, camera);

    const bool recording = checked(QStringLiteral("export/enabled"));
    for (auto it = controls.cbegin(); it != controls.cend(); ++it) {
      if (it.key().startsWith(QStringLiteral("export/")) &&
          it.key() != QStringLiteral("export/enabled"))
        it.value()->setEnabled(recording);
      if (it.key().startsWith(QStringLiteral("autofocus/")) &&
          it.key() != QStringLiteral("autofocus/enabled"))
        it.value()->setEnabled(checked(QStringLiteral("autofocus/enabled")));
    }
    enabled(QStringLiteral("export/frame_count"),
            recording && checked(QStringLiteral("export/frame_count_enabled")));
    if (QWidget *codec = controls.value(QStringLiteral("export/codec"), nullptr))
      codec->setEnabled(recording && qobject_cast<QComboBox *>(codec)->count() > 0 &&
                        !qobject_cast<QComboBox *>(codec)->currentData().toString().isEmpty());

    const bool filter = checked(QStringLiteral("rendering/filter_2d"));
    enabled(QStringLiteral("rendering/filter_inner"), filter);
    enabled(QStringLiteral("rendering/filter_outer"), filter);
    const bool angular = readers.contains(QStringLiteral("rendering/space_transform")) &&
                         readers.value(QStringLiteral("rendering/space_transform"))().toString() ==
                             QStringLiteral("Angular Spectrum");
    const bool padding = angular && checked(QStringLiteral("rendering/asp_padding_enabled"));
    enabled(QStringLiteral("rendering/asp_padding_enabled"), angular);
    enabled(QStringLiteral("rendering/asp_padded_width"), padding);
    enabled(QStringLiteral("rendering/asp_padded_height"), padding);
    const bool automatic = checked(QStringLiteral("pipeline_queues/automatic"));
    enabled(QStringLiteral("pipeline_queues/manual_depths"), !automatic);
    enabled(QStringLiteral("rendering/batch_size"), !automatic);
    for (const QString &key : {"max_vram_percent", "max_ram_percent", "target_frames_per_batch"})
      enabled(QStringLiteral("pipeline_queues/") + key, automatic);

    enabled(QStringLiteral("view/flatfield_cutoff_period_um"),
            checked(QStringLiteral("view/flatfield")));
    enabled(QStringLiteral("view/reticle_radius"), checked(QStringLiteral("view/reticle")));
    enabled(QStringLiteral("view/pct_radius"), checked(QStringLiteral("view/pct")));
    const bool registration = checked(QStringLiteral("view/registration"));
    enabled(QStringLiteral("view/registration_radius"), registration);
    enabled(QStringLiteral("view/registration_ellipse"), registration);
    const bool rectangular = checked(QStringLiteral("view/local_pca_rectangular"));
    for (const QString &key : {"local_pca_kernel", "local_pca_stride"})
      enabled(QStringLiteral("view/") + key, !rectangular);
    for (const QString &key :
         {"local_pca_width_x", "local_pca_width_y", "local_pca_stride_x", "local_pca_stride_y"})
      enabled(QStringLiteral("view/") + key, rectangular);
  };
  for (const QString &key :
       {"import/camera_mode", "export/enabled", "export/frame_count_enabled", "rendering/filter_2d",
        "rendering/asp_padding_enabled", "pipeline_queues/automatic", "view/flatfield",
        "view/reticle", "view/pct", "view/registration", "view/local_pca_rectangular",
        "autofocus/enabled"}) {
    if (auto *check = qobject_cast<QCheckBox *>(controls.value(key, nullptr)))
      connect(check, &QCheckBox::toggled, this, refresh_dependencies);
  }
  if (format_combo)
    connect(format_combo, qOverload<int>(&QComboBox::currentIndexChanged), this,
            [refresh_dependencies](int) { refresh_dependencies(); });
  auto *space_transform = qobject_cast<QComboBox *>(
      controls.value(QStringLiteral("rendering/space_transform"), nullptr));
  auto *time_transform = qobject_cast<QComboBox *>(
      controls.value(QStringLiteral("rendering/time_transform"), nullptr));
  if (space_transform && time_transform) {
    connect(space_transform, qOverload<int>(&QComboBox::currentIndexChanged), this,
            [space_transform, time_transform, refresh_dependencies](int) {
              if (space_transform->currentText() == QStringLiteral("LSCI (2D)")) {
                const QSignalBlocker blocker(time_transform);
                time_transform->setCurrentText(QStringLiteral("None"));
              }
              refresh_dependencies();
            });
    connect(time_transform, qOverload<int>(&QComboBox::currentIndexChanged), this,
            [space_transform, time_transform, refresh_dependencies](int) {
              if (time_transform->currentText() == QStringLiteral("LSCI (3D)")) {
                const QSignalBlocker blocker(space_transform);
                space_transform->setCurrentText(QStringLiteral("None"));
              }
              refresh_dependencies();
            });
  }
  refresh_dependencies();

  auto *buttons = new QDialogButtonBox(QDialogButtonBox::Apply | QDialogButtonBox::Close, this);
  if (mode != ApplicationMode::General) {
    auto *reset_button = buttons->addButton(tr("Reset to defaults"), QDialogButtonBox::ResetRole);
    reset_button->setObjectName(QStringLiteral("resetModeDefaultsButton"));
    reset_button->setToolTip(tr("Restore the current mode's factory settings. Input and recording "
                                "paths and session details are kept."));
    connect(reset_button, &QPushButton::clicked, this, [this, mode]() {
      const QString name   = profile_id(mode) == ProfileId::Doppler
                                 ? tr("Doppler and Doppler Clinical")
                                 : mode_display_name(mode);
      const auto    answer = QMessageBox::question(
          this, tr("Reset %1").arg(name),
          tr("Reset %1 to factory settings? Input and recording paths and session details will be "
             "kept. Unapplied changes in this dialog will be discarded.")
              .arg(name),
          QMessageBox::Yes | QMessageBox::Cancel, QMessageBox::Cancel);
      if (answer == QMessageBox::Yes)
        done(ResetRequested);
    });
  }
  root->addWidget(buttons);
  connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
  connect(buttons->button(QDialogButtonBox::Apply), &QPushButton::clicked, this,
          [this, editors, apply = std::move(apply)]() mutable {
            Values values;
            for (Editor &editor : editors) {
              const QVariant value = editor.value();
              if (!value.isValid()) {
                QMessageBox::warning(this, tr("Advanced Settings"),
                                     tr("Invalid value for %1.").arg(editor.key));
                return;
              }
              if (!same_value(value, editor.initial)) {
                values.insert(editor.key, value);
                editor.initial = value;
              }
            }
            if (values.isEmpty())
              return;
            apply(values);
          });
}

} // namespace holovibes::ui
