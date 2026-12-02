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

#include "ui/widgets/image_rendering_widget.hh"
#include "ui/widgets/validation_style.hh"

#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QListView>
#include <QSet>
#include <QSignalBlocker>
#include <QSpacerItem>
#include <QStandardItemModel>
#include <QStandardPaths>
#include <algorithm>
#include <limits>

namespace holovibes::ui {

namespace {

// constexpr int kLargeSpinMax = 1024 * 1024;
constexpr int  kLargeSpinMax = std::numeric_limits<int>::max();
constexpr auto kLscsi2D      = "LSCI (2D)";
constexpr auto kLscsi3D      = "LSCI (3D)";
constexpr auto kLocalPca     = "Local PCA";
constexpr auto kPca          = "PCA";
constexpr auto kPrincipalPca = "Global PCA";

QSpinBox *create_spin_box(QWidget *parent, int minimum, int maximum, int value) {
  auto *spin_box = new QSpinBox(parent);
  spin_box->setRange(minimum, maximum);
  spin_box->setValue(value);
  return spin_box;
}

QComboBox *create_combo_box(QWidget *parent, const QStringList &items) {
  auto *combo_box = new QComboBox(parent);
  combo_box->addItems(items);
  return combo_box;
}

} // namespace

ImageRenderingWidget::ImageRenderingWidget(QWidget *parent) : QGroupBox("IMAGE RENDERING", parent) {
  setup_ui();
  connect_signals();
}

QString ImageRenderingWidget::get_image_mode() const { return image_combo_->currentText(); }
int     ImageRenderingWidget::get_lscsi_mode_dimensions() const {
  return lscsi_mode_combo_->currentIndex() == 0 ? 2 : 3;
}
int     ImageRenderingWidget::get_batch_size() const { return batch_size_spin_->value(); }
int     ImageRenderingWidget::get_time_stride() const { return time_stride_spin_->value(); }
bool    ImageRenderingWidget::is_filter_2d_enabled() const { return filter_2d_check_->isChecked(); }
int     ImageRenderingWidget::get_filter_inner() const { return filter_2d_inner_spin_->value(); }
int     ImageRenderingWidget::get_filter_outer() const { return filter_2d_outer_spin_->value(); }
QString ImageRenderingWidget::get_space_transform() const {
  return space_transform_combo_->currentText();
}
QString ImageRenderingWidget::get_time_transform() const {
  return time_transform_combo_->currentText() == kPca ? pca_type_combo_->currentText()
                                                      : time_transform_combo_->currentText();
}
int  ImageRenderingWidget::get_time_window() const { return time_window_spin_->value(); }
int  ImageRenderingWidget::get_lambda() const { return lambda_spin_->value(); }
int  ImageRenderingWidget::get_focus() const { return focus_spin_->value(); }
bool ImageRenderingWidget::is_asp_padding_enabled() const {
  return asp_padding_check_->isChecked();
}
int ImageRenderingWidget::get_asp_padded_width() const { return asp_padded_width_spin_->value(); }
int ImageRenderingWidget::get_asp_padded_height() const { return asp_padded_height_spin_->value(); }
QString ImageRenderingWidget::get_convolution() const { return convolution_combo_->currentText(); }
bool    ImageRenderingWidget::is_convolution_divide() const {
  return convolution_divide_check_->isChecked();
}
bool ImageRenderingWidget::is_spatial_contrast_enabled() const {
  return space_transform_combo_->currentText() == kLscsi2D ||
         time_transform_combo_->currentText() == kLscsi3D;
}
bool ImageRenderingWidget::is_local_pca_enabled() const {
  return get_time_transform() == kLocalPca;
}
int ImageRenderingWidget::get_local_pca_kernel() const { return local_pca_square_kernel_->value(); }
int ImageRenderingWidget::get_local_pca_stride() const { return local_pca_square_stride_->value(); }
double ImageRenderingWidget::get_local_pca_rank_factor() const { return local_pca_rank_->value(); }
void   ImageRenderingWidget::set_local_pca_parameters(int kernel, int stride, double rank_factor) {
  local_pca_square_kernel_->setValue(kernel);
  local_pca_square_stride_->setValue(stride);
  local_pca_rank_->setValue(rank_factor);
}
bool ImageRenderingWidget::is_local_pca_rectangular() const {
  return local_pca_rectangular_->isChecked();
}
int ImageRenderingWidget::get_local_pca_kernel_width() const {
  return local_pca_kernel_width_->value();
}
int ImageRenderingWidget::get_local_pca_kernel_height() const {
  return local_pca_kernel_height_->value();
}
int ImageRenderingWidget::get_local_pca_step_width() const {
  return local_pca_step_width_->value();
}
int ImageRenderingWidget::get_local_pca_step_height() const {
  return local_pca_step_height_->value();
}
int ImageRenderingWidget::get_spatial_contrast_window_size() const {
  return spatial_contrast_window_size_->value();
}
int ImageRenderingWidget::get_spatial_contrast_dimensions() const {
  return time_transform_combo_->currentText() == kLscsi3D ? 3 : 2;
}
QString ImageRenderingWidget::get_spatial_contrast_method() const {
  return spatial_contrast_method_->currentText();
}
double ImageRenderingWidget::get_spatial_contrast_display_max() const {
  return spatial_contrast_display_max_->value();
}
bool ImageRenderingWidget::is_spatial_contrast_display_inverted() const {
  return spatial_contrast_invert_display_->isChecked();
}

void ImageRenderingWidget::set_batch_size(int value) { batch_size_spin_->setValue(value); }
void ImageRenderingWidget::set_time_stride(int value) { time_stride_spin_->setValue(value); }
void ImageRenderingWidget::set_filter_2d_enabled(bool enabled) {
  filter_2d_check_->setChecked(enabled);
}
void ImageRenderingWidget::set_filter_inner(int value) { filter_2d_inner_spin_->setValue(value); }
void ImageRenderingWidget::set_filter_outer(int value) { filter_2d_outer_spin_->setValue(value); }
void ImageRenderingWidget::set_space_transform(const QString &method) {
  space_transform_combo_->setCurrentText(method);
}
void ImageRenderingWidget::set_time_transform(const QString &method) {
  if (method == kLocalPca || method == kPrincipalPca) {
    update_pca_type_options();
    if (pca_type_combo_->findText(method) < 0) {
      time_transform_combo_->setCurrentText("None");
      return;
    }
    time_transform_combo_->setCurrentText(kPca);
    pca_type_combo_->setCurrentText(method);
  } else {
    time_transform_combo_->setCurrentText(method);
  }
}
void ImageRenderingWidget::set_time_window(int value) { time_window_spin_->setValue(value); }
void ImageRenderingWidget::set_lambda(int value) { lambda_spin_->setValue(value); }
void ImageRenderingWidget::set_focus(int value) { focus_spin_->setValue(value); }
void ImageRenderingWidget::set_asp_padding_enabled(bool enabled) {
  asp_padding_check_->setChecked(enabled);
}
void ImageRenderingWidget::set_asp_padded_width(int value) {
  asp_padded_width_spin_->setValue(value);
}
void ImageRenderingWidget::set_asp_padded_height(int value) {
  asp_padded_height_spin_->setValue(value);
}
void ImageRenderingWidget::set_convolution(const QString &kernel) {
  convolution_combo_->setCurrentText(kernel);
}
void ImageRenderingWidget::set_convolution_divide(bool enabled) {
  convolution_divide_check_->setChecked(enabled);
}
void ImageRenderingWidget::set_spatial_contrast_mode(bool enabled, int dimensions) {
  const QSignalBlocker space_blocker(space_transform_combo_);
  const QSignalBlocker time_blocker(time_transform_combo_);
  if (!enabled) {
    if (space_transform_combo_->currentText() == kLscsi2D)
      space_transform_combo_->setCurrentText("None");
    if (time_transform_combo_->currentText() == kLscsi3D)
      time_transform_combo_->setCurrentText("None");
  } else if (dimensions == 3) {
    space_transform_combo_->setCurrentText("None");
    time_transform_combo_->setCurrentText(kLscsi3D);
  } else {
    space_transform_combo_->setCurrentText(kLscsi2D);
    time_transform_combo_->setCurrentText("None");
  }
  update_asp_padding_visibility();
  update_spatial_contrast_controls();
}
void ImageRenderingWidget::set_local_pca_mode(bool enabled) {
  if (enabled)
    set_time_transform(kLocalPca);
  update_spatial_contrast_controls();
}
void ImageRenderingWidget::set_local_pca_rectangular(bool value) {
  local_pca_rectangular_->setChecked(value);
  update_spatial_contrast_controls();
}
void ImageRenderingWidget::set_local_pca_kernel_width(int value) {
  local_pca_kernel_width_->setValue(value);
}
void ImageRenderingWidget::set_local_pca_kernel_height(int value) {
  local_pca_kernel_height_->setValue(value);
}
void ImageRenderingWidget::set_local_pca_step_width(int value) {
  local_pca_step_width_->setValue(value);
}
void ImageRenderingWidget::set_local_pca_step_height(int value) {
  local_pca_step_height_->setValue(value);
}
void ImageRenderingWidget::set_spatial_contrast_window_size(int value) {
  spatial_contrast_window_size_->setValue(value);
}
void ImageRenderingWidget::set_time_window_max_for_temporal_lscsi(int value) {
  max_temporal_lscsi_frames_ = std::max(value, 3);
  update_time_window_limits();
}
void ImageRenderingWidget::update_time_window_limits() {
  const bool           temporal_lscsi = time_transform_combo_->currentText() == kLscsi3D;
  const QSignalBlocker blocker(time_window_spin_);
  time_window_spin_->setRange(temporal_lscsi           ? 3
                              : is_local_pca_enabled() ? 2
                                                       : 1,
                              temporal_lscsi ? max_temporal_lscsi_frames_ : kLargeSpinMax);
}
void ImageRenderingWidget::update_spatial_contrast_controls() {
  const bool pca_selected = time_transform_combo_->currentText() == kPca;
  pca_type_label_->setVisible(pca_selected);
  pca_type_combo_->setVisible(pca_selected);
  const bool enabled     = is_spatial_contrast_enabled();
  const bool local_pca   = is_local_pca_enabled();
  const bool rectangular = local_pca && is_local_pca_rectangular();
  local_pca_square_kernel_label_->setVisible(local_pca && !rectangular);
  local_pca_square_kernel_->setVisible(local_pca && !rectangular);
  local_pca_square_stride_label_->setVisible(local_pca && !rectangular);
  local_pca_square_stride_->setVisible(local_pca && !rectangular);
  local_pca_rank_label_->setVisible(local_pca);
  local_pca_rank_->setVisible(local_pca);
  local_pca_rectangular_->setVisible(local_pca);
  local_pca_kernel_width_label_->setVisible(rectangular);
  local_pca_kernel_width_->setVisible(rectangular);
  local_pca_kernel_height_label_->setVisible(rectangular);
  local_pca_kernel_height_->setVisible(rectangular);
  local_pca_step_width_label_->setVisible(rectangular);
  local_pca_step_width_->setVisible(rectangular);
  local_pca_step_height_label_->setVisible(rectangular);
  local_pca_step_height_->setVisible(rectangular);
  spatial_contrast_window_label_->setVisible(enabled);
  spatial_contrast_window_size_->setVisible(enabled);
  spatial_contrast_window_size_->setEnabled(enabled);
  spatial_contrast_method_label_->setVisible(enabled);
  spatial_contrast_method_->setVisible(enabled);
  spatial_contrast_method_->setEnabled(enabled);
  spatial_contrast_display_max_label_->setVisible(enabled);
  spatial_contrast_display_max_->setVisible(enabled);
  spatial_contrast_display_max_->setEnabled(enabled && !spatial_contrast_appearance_locked_);
  spatial_contrast_invert_display_->setVisible(enabled);
  spatial_contrast_invert_display_->setEnabled(enabled && !spatial_contrast_appearance_locked_);
  update_time_window_limits();
  emit spatial_contrast_enabled_changed(enabled);
  update_spatial_contrast_display_range();
}
void ImageRenderingWidget::update_spatial_contrast_display_range() {
  // LSCI uses a fixed-range U8 conversion before display; Raw and other views are U8/U16 too.
  emit spatial_contrast_display_range_changed(0.0f, 1.0f);
}
void ImageRenderingWidget::update_pca_type_options() {
  const bool has_propagation = space_transform_combo_->currentText() != "None" &&
                               space_transform_combo_->currentText() != kLscsi2D;
  const int  principal_index = pca_type_combo_->findText(kPrincipalPca);
  if (has_propagation && principal_index < 0) {
    pca_type_combo_->addItem(kPrincipalPca);
  } else if (!has_propagation && principal_index >= 0) {
    const bool           principal_selected = get_time_transform() == kPrincipalPca;
    const QSignalBlocker blocker(pca_type_combo_);
    pca_type_combo_->removeItem(principal_index);
    if (principal_selected) {
      const QSignalBlocker time_blocker(time_transform_combo_);
      time_transform_combo_->setCurrentText("None");
    }
  }
}
void ImageRenderingWidget::set_spatial_contrast_method(const QString &method) {
  spatial_contrast_method_->setCurrentText(method);
}
void ImageRenderingWidget::set_spatial_contrast_display_max(double value) {
  spatial_contrast_display_max_->setValue(value);
}
void ImageRenderingWidget::set_spatial_contrast_display_inverted(bool inverted) {
  spatial_contrast_invert_display_->setChecked(inverted);
}
void ImageRenderingWidget::set_spatial_contrast_appearance_locked(bool locked) {
  if (spatial_contrast_appearance_locked_ == locked)
    return;
  spatial_contrast_appearance_locked_ = locked;
  const bool enabled                  = is_spatial_contrast_enabled() && !locked;
  spatial_contrast_display_max_->setEnabled(enabled);
  spatial_contrast_invert_display_->setEnabled(enabled);
}

void ImageRenderingWidget::mark_batch_size_invalid() { mark_validation_error(batch_size_spin_); }
void ImageRenderingWidget::mark_time_stride_invalid() { mark_validation_error(time_stride_spin_); }
void ImageRenderingWidget::mark_filter_2d_invalid() { mark_validation_error(filter_2d_check_); }
void ImageRenderingWidget::mark_filter_inner_invalid() {
  mark_validation_error(filter_2d_inner_spin_);
}
void ImageRenderingWidget::mark_filter_outer_invalid() {
  mark_validation_error(filter_2d_outer_spin_);
}
void ImageRenderingWidget::mark_time_window_invalid() { mark_validation_error(time_window_spin_); }
void ImageRenderingWidget::mark_space_transform_invalid() {
  mark_validation_error(space_transform_combo_);
}
void ImageRenderingWidget::mark_asp_padding_invalid() {
  mark_validation_error(asp_padding_check_);
  mark_validation_error(asp_padded_width_spin_);
  mark_validation_error(asp_padded_height_spin_);
}
void ImageRenderingWidget::mark_time_transform_invalid() {
  mark_validation_error(time_transform_combo_);
}
void ImageRenderingWidget::mark_convolution_invalid() { mark_validation_error(convolution_combo_); }
void ImageRenderingWidget::mark_spatial_contrast_window_invalid() {
  mark_validation_error(spatial_contrast_window_size_);
}
void ImageRenderingWidget::mark_spatial_contrast_dimensions_invalid() {
  if (get_spatial_contrast_dimensions() == 3)
    mark_validation_error(time_transform_combo_);
  else
    mark_validation_error(space_transform_combo_);
}
void ImageRenderingWidget::mark_spatial_contrast_method_invalid() {
  mark_validation_error(spatial_contrast_method_);
}

QComboBox *ImageRenderingWidget::image_combo() { return image_combo_; }
QComboBox *ImageRenderingWidget::lscsi_mode_combo() { return lscsi_mode_combo_; }
QSpinBox  *ImageRenderingWidget::batch_size_spin() { return batch_size_spin_; }
QSpinBox  *ImageRenderingWidget::time_stride_spin() { return time_stride_spin_; }
QCheckBox *ImageRenderingWidget::filter_2d_check() { return filter_2d_check_; }
QSpinBox  *ImageRenderingWidget::filter_2d_inner_spin() { return filter_2d_inner_spin_; }
QSpinBox  *ImageRenderingWidget::filter_2d_outer_spin() { return filter_2d_outer_spin_; }
QComboBox *ImageRenderingWidget::space_transform_combo() { return space_transform_combo_; }
QComboBox *ImageRenderingWidget::time_transform_combo() { return time_transform_combo_; }
QComboBox *ImageRenderingWidget::pca_type_combo() { return pca_type_combo_; }
QSpinBox  *ImageRenderingWidget::time_window_spin() { return time_window_spin_; }
QSpinBox  *ImageRenderingWidget::lambda_spin() { return lambda_spin_; }
QSpinBox  *ImageRenderingWidget::focus_spin() { return focus_spin_; }
QSpinBox  *ImageRenderingWidget::doppler_z_spin() { return doppler_z_spin_; }
QSpinBox  *ImageRenderingWidget::doppler_z_width_spin() { return doppler_z_width_spin_; }
QSlider   *ImageRenderingWidget::focus_slider() { return focus_slider_; }

void ImageRenderingWidget::set_doppler_mode(bool enabled, bool clinical) {
  doppler_mode_                = enabled;
  auto           *layout       = qobject_cast<QGridLayout *>(this->layout());
  const QSet<int> visible_rows = {layout->indexOf(image_combo_),
                                  layout->indexOf(batch_size_spin_),
                                  layout->indexOf(time_stride_spin_),
                                  layout->indexOf(filter_2d_check_),
                                  layout->indexOf(space_transform_combo_),
                                  layout->indexOf(time_transform_combo_),
                                  layout->indexOf(pca_type_combo_),
                                  layout->indexOf(time_window_spin_),
                                  layout->indexOf(focus_spin_),
                                  layout->indexOf(focus_slider_),
                                  layout->indexOf(doppler_z_controls_)};
  QSet<int>       rows;
  for (int index : visible_rows) {
    if (clinical && (index == layout->indexOf(batch_size_spin_) ||
                     index == layout->indexOf(time_stride_spin_) ||
                     index == layout->indexOf(time_window_spin_))) {
      continue;
    }
    int row, column, row_span, column_span;
    layout->getItemPosition(index, &row, &column, &row_span, &column_span);
    rows.insert(row);
  }
  for (int i = 0; i < layout->count(); ++i) {
    int row, column, row_span, column_span;
    layout->getItemPosition(i, &row, &column, &row_span, &column_span);
    if (auto *widget = layout->itemAt(i)->widget()) {
      widget->setVisible(!enabled || rows.contains(row));
    }
  }
  doppler_z_label_->setVisible(enabled);
  doppler_z_controls_->setVisible(enabled);
  if (!enabled) {
    update_asp_padding_visibility();
    update_spatial_contrast_controls();
  }
  space_transform_combo_->setEnabled(!enabled);
  time_transform_combo_->setEnabled(!enabled);
  pca_type_combo_->setEnabled(!enabled);
  for (auto *combo : {space_transform_combo_, time_transform_combo_, pca_type_combo_}) {
    int row, column, row_span, column_span;
    layout->getItemPosition(layout->indexOf(combo), &row, &column, &row_span, &column_span);
    if (auto *label = layout->itemAtPosition(row, 0)->widget()) {
      label->setEnabled(!enabled);
    }
  }
}

void ImageRenderingWidget::set_lscsi_mode(bool enabled, int dimensions) {
  if (enabled) {
    const QSignalBlocker blocker(lscsi_mode_combo_);
    lscsi_mode_combo_->setCurrentIndex(dimensions == 3 ? 1 : 0);
    set_spatial_contrast_mode(true, dimensions);
  }
  auto           *layout        = qobject_cast<QGridLayout *>(this->layout());
  const QSet<int> visible_items = {layout->indexOf(image_combo_),
                                   layout->indexOf(batch_size_spin_),
                                   layout->indexOf(lscsi_mode_combo_),
                                   layout->indexOf(time_stride_spin_),
                                   layout->indexOf(time_window_spin_),
                                   layout->indexOf(spatial_contrast_window_size_),
                                   layout->indexOf(spatial_contrast_method_),
                                   layout->indexOf(spatial_contrast_display_max_),
                                   layout->indexOf(spatial_contrast_invert_display_)};
  QSet<int>       rows;
  for (int index : visible_items) {
    if (dimensions == 2 && (index == layout->indexOf(time_stride_spin_) ||
                            index == layout->indexOf(time_window_spin_))) {
      continue;
    }
    int row, column, row_span, column_span;
    layout->getItemPosition(index, &row, &column, &row_span, &column_span);
    rows.insert(row);
  }
  for (int i = 0; i < layout->count(); ++i) {
    int row, column, row_span, column_span;
    layout->getItemPosition(i, &row, &column, &row_span, &column_span);
    if (auto *widget = layout->itemAt(i)->widget()) {
      widget->setVisible(!enabled || rows.contains(row));
    }
  }
  if (!enabled) {
    lscsi_mode_label_->hide();
    lscsi_mode_combo_->hide();
    doppler_z_label_->hide();
    doppler_z_controls_->hide();
    update_asp_padding_visibility();
    update_spatial_contrast_controls();
  }
}
QCheckBox *ImageRenderingWidget::asp_padding_check() { return asp_padding_check_; }
QSpinBox  *ImageRenderingWidget::asp_padded_width_spin() { return asp_padded_width_spin_; }
QSpinBox  *ImageRenderingWidget::asp_padded_height_spin() { return asp_padded_height_spin_; }
QComboBox *ImageRenderingWidget::convolution_combo() { return convolution_combo_; }
QCheckBox *ImageRenderingWidget::convolution_divide_check() { return convolution_divide_check_; }
QSpinBox  *ImageRenderingWidget::spatial_contrast_window_size() {
  return spatial_contrast_window_size_;
}
QComboBox      *ImageRenderingWidget::spatial_contrast_method() { return spatial_contrast_method_; }
QDoubleSpinBox *ImageRenderingWidget::spatial_contrast_display_max() {
  return spatial_contrast_display_max_;
}
AutoFocusWidget *ImageRenderingWidget::autofocus_widget() { return autofocus_widget_; }

void ImageRenderingWidget::setup_ui() {
  auto *layout = new QGridLayout(this);
  layout->setContentsMargins(0, 0, 0, 0);
  layout->setHorizontalSpacing(6);
  layout->setVerticalSpacing(4);
  layout->setColumnStretch(1, 1);
  int row = 0;

  auto add_combo_row = [&](const QString &label, QComboBox *&combo, const QStringList &items) {
    layout->addWidget(new QLabel(label, this), row, 0);
    combo = create_combo_box(this, items);
    layout->addWidget(combo, row, 1);
    ++row;
  };

  auto add_spin_row = [&](const QString &label, QSpinBox *&spin, int minimum, int maximum,
                          int value) {
    layout->addWidget(new QLabel(label, this), row, 0);
    spin = create_spin_box(this, minimum, maximum, value);
    layout->addWidget(spin, row, 1);
    ++row;
  };

  add_combo_row("Image:", image_combo_, QStringList{"Raw", "Processed"});
  add_spin_row("Batch Size:", batch_size_spin_, 1, kLargeSpinMax, 32);
  add_spin_row("Time Stride:", time_stride_spin_, 1, kLargeSpinMax, 32);
  lscsi_mode_label_ = new QLabel("LSCI Mode:", this);
  layout->addWidget(lscsi_mode_label_, row, 0);
  lscsi_mode_combo_ = create_combo_box(this, QStringList{"2D", "3D"});
  layout->addWidget(lscsi_mode_combo_, row++, 1);
  lscsi_mode_label_->hide();
  lscsi_mode_combo_->hide();
  image_combo_->setCurrentText("Processed");

  filter_2d_check_ = new QCheckBox("Filter 2D", this);
  layout->addWidget(filter_2d_check_, row, 0);

  auto *filter_controls = new QWidget(this);
  auto *filter_layout   = new QHBoxLayout(filter_controls);
  filter_layout->setContentsMargins(0, 0, 0, 0);
  filter_layout->setSpacing(6);
  filter_2d_inner_spin_ = create_spin_box(filter_controls, 0, kLargeSpinMax, 0);
  filter_layout->addWidget(filter_2d_inner_spin_);
  filter_2d_outer_spin_ = create_spin_box(filter_controls, 0, kLargeSpinMax, 1024);
  filter_layout->addWidget(filter_2d_outer_spin_);
  layout->addWidget(filter_controls, row, 1);
  ++row;

  auto space_transforms = QStringList{"None", "Fresnel Diffraction", "Angular Spectrum", kLscsi2D};
  add_combo_row("Space Transform:", space_transform_combo_, space_transforms);
  space_transform_combo_->setToolTip(
      tr("Select a propagation method, or LSCI (2D) to calculate local contrast in each frame."));

  asp_padding_check_ = new QCheckBox("ASP Padding", this);
  layout->addWidget(asp_padding_check_, row, 0);
  asp_padding_controls_    = new QWidget(this);
  auto *asp_padding_layout = new QHBoxLayout(asp_padding_controls_);
  asp_padding_layout->setContentsMargins(0, 0, 0, 0);
  asp_padding_layout->setSpacing(6);
  asp_padded_width_spin_ = create_spin_box(asp_padding_controls_, 1, kLargeSpinMax, 1024);
  asp_padded_width_spin_->setPrefix("W ");
  asp_padding_layout->addWidget(asp_padded_width_spin_);
  asp_padded_height_spin_ = create_spin_box(asp_padding_controls_, 1, kLargeSpinMax, 1024);
  asp_padded_height_spin_->setPrefix("H ");
  asp_padding_layout->addWidget(asp_padded_height_spin_);
  layout->addWidget(asp_padding_controls_, row, 1);
  ++row;

  auto time_transforms = QStringList{"None", "RFFT", "FFT", kLscsi3D, kPca};
  add_combo_row("Time Transform:", time_transform_combo_, time_transforms);
  time_transform_combo_->setToolTip(
      tr("Select a temporal transform, or LSCI (3D) to calculate local contrast across a sliding "
         "time window and spatial neighborhood."));

  pca_type_label_ = new QLabel("PCA type:", this);
  layout->addWidget(pca_type_label_, row, 0);
  pca_type_combo_ = create_combo_box(this, QStringList{kLocalPca});
  layout->addWidget(pca_type_combo_, row, 1);
  pca_type_label_->hide();
  pca_type_combo_->hide();
  ++row;

  spatial_contrast_window_label_ = new QLabel("LSCI Window (px):", this);
  layout->addWidget(spatial_contrast_window_label_, row, 0);
  spatial_contrast_window_size_ = create_spin_box(this, 3, 255, 7);
  spatial_contrast_window_size_->setSingleStep(2);
  spatial_contrast_window_size_->setToolTip(tr("Odd spatial window size; LSCI clips at borders."));
  layout->addWidget(spatial_contrast_window_size_, row, 1);
  spatial_contrast_window_label_->hide();
  spatial_contrast_window_size_->hide();
  ++row;

  local_pca_rectangular_ = new QCheckBox("Rectangular kernel", this);
  local_pca_rectangular_->setToolTip(tr("Set kernel width and height independently. Each step must "
                                        "be positive and no larger than its kernel dimension."));
  layout->addWidget(local_pca_rectangular_, row, 0, 1, 2);
  local_pca_rectangular_->hide();
  ++row;
  local_pca_square_kernel_label_ = new QLabel("Kernel size (px):", this);
  local_pca_square_kernel_       = create_spin_box(this, 1, kLargeSpinMax, 32);
  layout->addWidget(local_pca_square_kernel_label_, row, 0);
  layout->addWidget(local_pca_square_kernel_, row++, 1);
  local_pca_square_stride_label_ = new QLabel("Step (px):", this);
  local_pca_square_stride_       = create_spin_box(this, 1, kLargeSpinMax, 16);
  local_pca_square_stride_->setMaximum(local_pca_square_kernel_->value());
  layout->addWidget(local_pca_square_stride_label_, row, 0);
  layout->addWidget(local_pca_square_stride_, row++, 1);
  local_pca_rank_label_ = new QLabel("Rank factor:", this);
  local_pca_rank_       = new QDoubleSpinBox(this);
  local_pca_rank_->setRange(0.0, static_cast<double>(std::numeric_limits<float>::max()));
  local_pca_rank_->setDecimals(3);
  local_pca_rank_->setValue(1.0);
  layout->addWidget(local_pca_rank_label_, row, 0);
  layout->addWidget(local_pca_rank_, row++, 1);
  local_pca_square_kernel_label_->hide();
  local_pca_square_kernel_->hide();
  local_pca_square_stride_label_->hide();
  local_pca_square_stride_->hide();
  local_pca_rank_label_->hide();
  local_pca_rank_->hide();
  auto add_rectangular_row = [&](const QString &label, QLabel *&caption, QSpinBox *&spin,
                                 int value) {
    caption = new QLabel(label, this);
    layout->addWidget(caption, row, 0);
    spin = create_spin_box(this, 1, kLargeSpinMax, value);
    layout->addWidget(spin, row, 1);
    caption->hide();
    spin->hide();
    ++row;
  };
  add_rectangular_row("Kernel width (px):", local_pca_kernel_width_label_, local_pca_kernel_width_,
                      5);
  add_rectangular_row("Kernel height (px):", local_pca_kernel_height_label_,
                      local_pca_kernel_height_, 5);
  add_rectangular_row("Step width (px):", local_pca_step_width_label_, local_pca_step_width_, 1);
  add_rectangular_row("Step height (px):", local_pca_step_height_label_, local_pca_step_height_, 1);

  spatial_contrast_method_label_ = new QLabel("LSCI method:", this);
  layout->addWidget(spatial_contrast_method_label_, row, 0);
  spatial_contrast_method_ = create_combo_box(this, QStringList{"Kernel", "FFT"});
  layout->addWidget(spatial_contrast_method_, row, 1);
  spatial_contrast_method_label_->hide();
  spatial_contrast_method_->hide();
  ++row;

  spatial_contrast_display_max_label_ = new QLabel("Display max K:", this);
  layout->addWidget(spatial_contrast_display_max_label_, row, 0);
  spatial_contrast_display_max_ = new QDoubleSpinBox(this);
  spatial_contrast_display_max_->setRange(0.0,
                                          static_cast<double>(std::numeric_limits<float>::max()));
  spatial_contrast_display_max_->setSingleStep(0.05);
  spatial_contrast_display_max_->setDecimals(2);
  spatial_contrast_display_max_->setKeyboardTracking(false);
  spatial_contrast_display_max_->setValue(0.75);
  spatial_contrast_display_max_->setToolTip(
      tr("Map K=0 to black and this K value to white in the processed LSCI preview and "
         "recording. Larger K values appear white. The calculated K map itself is not "
         "upper-clipped."));
  spatial_contrast_display_max_->setEnabled(false);
  layout->addWidget(spatial_contrast_display_max_, row, 1);
  spatial_contrast_display_max_label_->hide();
  spatial_contrast_display_max_->hide();
  ++row;

  spatial_contrast_invert_display_ = new QCheckBox("Invert LSCI", this);
  spatial_contrast_invert_display_->setToolTip(
      tr("Reverse black and white in the processed LSCI preview and recording without changing "
         "the input or calculated contrast values."));
  spatial_contrast_invert_display_->setEnabled(false);
  layout->addWidget(spatial_contrast_invert_display_, row, 0, 1, 2);
  ++row;

  add_spin_row("Time Window:", time_window_spin_, 1, kLargeSpinMax, 32);
  time_window_spin_->setToolTip(
      tr("Number of consecutive frames in each temporal-transform window. LSCI (3D) uses this "
         "as its temporal window; LSCI (2D) ignores it."));
  add_spin_row("Lambda (nm):", lambda_spin_, 1, kLargeSpinMax, 852);
  add_spin_row("Focus (mm):", focus_spin_, 1, kLargeSpinMax, 380);

  focus_slider_ = new QSlider(Qt::Horizontal, this);
  focus_slider_->setRange(0, 1000);
  focus_slider_->setValue(focus_spin_->value());
  layout->addWidget(focus_slider_, row, 0, 1, 2);
  ++row;

  doppler_z_label_ = new QLabel("Z:", this);
  layout->addWidget(doppler_z_label_, row, 0);
  doppler_z_controls_ = new QWidget(this);
  auto *z_layout      = new QHBoxLayout(doppler_z_controls_);
  z_layout->setContentsMargins(0, 0, 0, 0);
  doppler_z_spin_ = create_spin_box(doppler_z_controls_, 0, kLargeSpinMax, 0);
  z_layout->addWidget(doppler_z_spin_);
  z_layout->addWidget(new QLabel("Width:", doppler_z_controls_));
  doppler_z_width_spin_ = create_spin_box(doppler_z_controls_, 1, kLargeSpinMax, 1);
  z_layout->addWidget(doppler_z_width_spin_);
  layout->addWidget(doppler_z_controls_, row++, 1);
  doppler_z_label_->hide();
  doppler_z_controls_->hide();

  autofocus_widget_ = new AutoFocusWidget(this);

  layout->addWidget(new QLabel("Convolution:", this), row, 0, 1, 2);
  ++row;

  convolution_combo_ = create_combo_box(this, load_available_kernels());
  layout->addWidget(convolution_combo_, row, 0);
  convolution_divide_check_ = new QCheckBox("Divide", this);
  layout->addWidget(convolution_divide_check_, row, 1, 1, 1, Qt::AlignRight);
  ++row;

  layout->addItem(new QSpacerItem(20, 40, QSizePolicy::Minimum, QSizePolicy::Expanding), row, 0, 1,
                  2);
  update_asp_padding_visibility();
}

void ImageRenderingWidget::connect_signals() {
  connect(lscsi_mode_combo_, qOverload<int>(&QComboBox::currentIndexChanged), this,
          [this](int index) {
            set_lscsi_mode(true, index == 0 ? 2 : 3);
            emit settings_changed();
          });
  // Synchronize focus spin and slider
  connect(focus_spin_, &QSpinBox::valueChanged, this, [this](int value) {
    if (focus_slider_->value() != value) {
      focus_slider_->blockSignals(true);
      focus_slider_->setValue(value);
      focus_slider_->blockSignals(false);
    }
    emit settings_changed();
  });

  connect(focus_slider_, &QSlider::valueChanged, this, [this](int value) {
    if (focus_spin_->value() != value) {
      focus_spin_->blockSignals(true);
      focus_spin_->setValue(value);
      focus_spin_->blockSignals(false);
    }
    emit settings_changed();
  });

  // Emit settings_changed for all control changes
  connect(image_combo_, qOverload<int>(&QComboBox::currentIndexChanged), this,
          [this]() { emit settings_changed(); });
  connect(batch_size_spin_, qOverload<int>(&QSpinBox::valueChanged), this,
          &ImageRenderingWidget::settings_changed);
  connect(time_stride_spin_, qOverload<int>(&QSpinBox::valueChanged), this,
          &ImageRenderingWidget::settings_changed);
  connect(filter_2d_check_, &QCheckBox::toggled, this, &ImageRenderingWidget::settings_changed);
  connect(filter_2d_inner_spin_, qOverload<int>(&QSpinBox::valueChanged), this,
          &ImageRenderingWidget::settings_changed);
  connect(filter_2d_outer_spin_, qOverload<int>(&QSpinBox::valueChanged), this,
          &ImageRenderingWidget::settings_changed);
  connect(space_transform_combo_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this]() {
    update_pca_type_options();
    if (space_transform_combo_->currentText() == kLscsi2D ||
        time_transform_combo_->currentText() == kLscsi3D) {
      const QSignalBlocker blocker(time_transform_combo_);
      time_transform_combo_->setCurrentText("None");
    }
    update_asp_padding_visibility();
    update_spatial_contrast_controls();
    emit settings_changed();
  });
  connect(asp_padding_check_, &QCheckBox::toggled, this, [this](bool enabled) {
    asp_padding_controls_->setEnabled(enabled);
    emit settings_changed();
  });
  connect(asp_padded_width_spin_, qOverload<int>(&QSpinBox::valueChanged), this,
          &ImageRenderingWidget::settings_changed);
  connect(asp_padded_height_spin_, qOverload<int>(&QSpinBox::valueChanged), this,
          &ImageRenderingWidget::settings_changed);
  connect(time_transform_combo_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this]() {
    if (time_transform_combo_->currentText() == kPca &&
        pca_type_combo_->findText(kPrincipalPca) >= 0) {
      const QSignalBlocker blocker(pca_type_combo_);
      pca_type_combo_->setCurrentText(kPrincipalPca);
    }
    if (time_transform_combo_->currentText() == kLscsi3D ||
        space_transform_combo_->currentText() == kLscsi2D) {
      const QSignalBlocker blocker(space_transform_combo_);
      space_transform_combo_->setCurrentText("None");
      update_asp_padding_visibility();
    }
    update_spatial_contrast_controls();
    emit settings_changed();
  });
  connect(pca_type_combo_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this]() {
    if (time_transform_combo_->currentText() != kPca)
      return;
    update_spatial_contrast_controls();
    emit settings_changed();
  });
  connect(time_window_spin_, qOverload<int>(&QSpinBox::valueChanged), this,
          &ImageRenderingWidget::settings_changed);
  connect(lambda_spin_, qOverload<int>(&QSpinBox::valueChanged), this,
          &ImageRenderingWidget::settings_changed);
  connect(convolution_combo_, qOverload<int>(&QComboBox::currentIndexChanged), this,
          &ImageRenderingWidget::settings_changed);
  connect(convolution_divide_check_, &QCheckBox::toggled, this,
          &ImageRenderingWidget::settings_changed);
  connect(local_pca_square_kernel_, qOverload<int>(&QSpinBox::valueChanged), this,
          &ImageRenderingWidget::settings_changed);
  connect(local_pca_square_kernel_, qOverload<int>(&QSpinBox::valueChanged),
          local_pca_square_stride_, &QSpinBox::setMaximum);
  connect(local_pca_square_stride_, qOverload<int>(&QSpinBox::valueChanged), this,
          &ImageRenderingWidget::settings_changed);
  connect(local_pca_rank_, qOverload<double>(&QDoubleSpinBox::valueChanged), this,
          &ImageRenderingWidget::settings_changed);
  connect(spatial_contrast_window_size_, qOverload<int>(&QSpinBox::valueChanged), this,
          &ImageRenderingWidget::settings_changed);
  connect(local_pca_rectangular_, &QCheckBox::toggled, this, [this]() {
    update_spatial_contrast_controls();
    emit settings_changed();
  });
  for (auto *spin : {local_pca_kernel_width_, local_pca_kernel_height_, local_pca_step_width_,
                     local_pca_step_height_})
    connect(spin, qOverload<int>(&QSpinBox::valueChanged), this,
            &ImageRenderingWidget::settings_changed);
  connect(local_pca_kernel_width_, qOverload<int>(&QSpinBox::valueChanged), this,
          [this](int width) { local_pca_step_width_->setMaximum(width); });
  connect(local_pca_kernel_height_, qOverload<int>(&QSpinBox::valueChanged), this,
          [this](int height) { local_pca_step_height_->setMaximum(height); });
  connect(spatial_contrast_method_, qOverload<int>(&QComboBox::currentIndexChanged), this,
          &ImageRenderingWidget::settings_changed);
  connect(spatial_contrast_display_max_, qOverload<double>(&QDoubleSpinBox::valueChanged), this,
          [this](double) { emit settings_changed(); });
  connect(spatial_contrast_invert_display_, &QCheckBox::toggled, this,
          &ImageRenderingWidget::settings_changed);
  connect(autofocus_widget_, &AutoFocusWidget::settings_changed, this, [this]() {
    set_angular_spectrum_enabled(!autofocus_widget_->is_enabled());
    emit settings_changed();
  });
}

void ImageRenderingWidget::update_asp_padding_visibility() {
  const bool visible = space_transform_combo_->currentText() == "Angular Spectrum";
  asp_padding_check_->setVisible(visible);
  asp_padding_controls_->setVisible(visible);
  asp_padding_controls_->setEnabled(asp_padding_check_->isChecked());
}

void ImageRenderingWidget::set_angular_spectrum_enabled(bool enabled) {
  constexpr auto kAngularSpectrum = "Angular Spectrum";
  constexpr auto kFresnel         = "Fresnel Diffraction";

  const int index = space_transform_combo_->findText(kAngularSpectrum);
  auto     *model = qobject_cast<QStandardItemModel *>(space_transform_combo_->model());
  if (index >= 0 && model != nullptr) {
    if (auto *item = model->item(index); item != nullptr) {
      item->setEnabled(enabled);
    }
  }

  if (!enabled && space_transform_combo_->currentText() == kAngularSpectrum) {
    space_transform_combo_->setCurrentText(kFresnel);
  }
}

QStringList ImageRenderingWidget::load_available_kernels() {
  QString appDataBase = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation);
  QString appDataPath = appDataBase + "/" + QCoreApplication::applicationVersion();
  QString convolutionsKernelsPath = appDataPath + "/" + "convolution_kernels";
  QDir    dir(convolutionsKernelsPath);

  QStringList filters;
  filters << QStringLiteral("*.json");
  QFileInfoList files = dir.entryInfoList(filters, QDir::Files | QDir::Readable, QDir::Name);

  QStringList names;
  names << QStringLiteral("None");
  for (const QFileInfo &fi : files) {
    names << fi.completeBaseName();
  }

  return names;
}

void ImageRenderingWidget::clear_validation_styles() {
  clear_validation_error(batch_size_spin_);
  clear_validation_error(time_stride_spin_);
  clear_validation_error(filter_2d_check_);
  clear_validation_error(filter_2d_inner_spin_);
  clear_validation_error(filter_2d_outer_spin_);
  clear_validation_error(time_window_spin_);
  clear_validation_error(space_transform_combo_);
  clear_validation_error(asp_padding_check_);
  clear_validation_error(asp_padded_width_spin_);
  clear_validation_error(asp_padded_height_spin_);
  clear_validation_error(time_transform_combo_);
  clear_validation_error(convolution_combo_);
  clear_validation_error(spatial_contrast_window_size_);
  clear_validation_error(spatial_contrast_method_);
}

} // namespace holovibes::ui
