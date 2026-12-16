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

#include <QByteArray>
#include <QCloseEvent>
#include <QImage>
#include <QOpenGLExtraFunctions>
#include <QOpenGLFunctions>
#include <QOpenGLWidget>
#include <QPixmap>
#include <QRectF>
#include <QString>
#include <QWidget>
#include <optional>
#include <vector>

#include "holoflow/core/tensor.hh"

class QLabel;
class QFocusEvent;
class QKeyEvent;
class QMouseEvent;
class QTimer;

namespace holovibes::ui {

class SliceNavigationOverlay;

/// Available colormaps for tensor visualization
enum class Colormap { Grayscale, Twilight };

/// Widget that renders a 2D tensor as an image (with optional colormaps and float support).
class TensorDisplayWidget : public QOpenGLWidget, protected QOpenGLExtraFunctions {
  Q_OBJECT

public:
  explicit TensorDisplayWidget(QWidget *parent = nullptr);

  void set_fixed_aspect(std::optional<QSize> size);
  void set_reticle_enabled(bool enabled);
  void set_reticle_radius(double radius);
  void set_registration_ellipse_enabled(bool enabled);
  void set_registration_ellipse_radius(double radius);
  /// Keep the last frame briefly while waiting for replacement data; nonpositive delays clear now.
  void show_waiting_placeholder(const QString &message = {}, int delay_ms = 300);

  /// Set the active colormap
  void set_colormap(Colormap cmap);

  /// Set the display range for mapping float data (or adjusting contrast on integers)
  void set_value_range(float vmin, float vmax);
  /// Invert the normalized grayscale or colormap lookup value without changing tensor data.
  void set_display_inverted(bool inverted);
  void set_axis_flips(bool flip_x, bool flip_y);
  bool flip_x_enabled() const { return flip_x_; }
  bool flip_y_enabled() const { return flip_y_; }

  /// Show the guide bands; once the focused view is unlocked with Space, the mouse moves slices.
  void set_slice_navigation_enabled(bool enabled);
  /// Guide bands in [0, 1] tensor coordinates: x along columns, y along rows from row 0.
  void set_slice_guides(const std::vector<QRectF> &bands);

public slots:
  void presentTensor(const QByteArray &bytes, int width, int height, holoflow::core::DType dtype);

signals:
  void tensorDisplayed();
  /// Pointed position in [0, 1] tensor coordinates: x along columns, y along rows from row 0.
  void slice_position_requested(double x, double y);
  /// Wheel over unlocked slices: grow (positive) or shrink (negative) them by `steps` planes.
  void slice_width_requested(int steps);

protected:
  void closeEvent(QCloseEvent *event) override;
  void initializeGL() override;
  void resizeGL(int w, int h) override;
  void paintGL() override;

  bool event(QEvent *event) override;
  void keyPressEvent(QKeyEvent *event) override;
  void mousePressEvent(QMouseEvent *event) override;
  void mouseMoveEvent(QMouseEvent *event) override;
  void wheelEvent(QWheelEvent *event) override;
  void focusInEvent(QFocusEvent *event) override;
  void focusOutEvent(QFocusEvent *event) override;

  bool hasHeightForWidth() const override;
  int  heightForWidth(int w) const override;

private:
  void  ensureTexture(int w, int h, holoflow::core::DType dtype);
  void  updateTexture(const void *data, int w, int h, holoflow::core::DType dtype);
  void  updateLetterboxViewport();
  QRect getLetterboxRect() const;
  void  initializeReticle();
  void  initializeColormaps();
  void  drawReticle();
  void  drawRegistrationEllipse();
  void  apply_waiting_placeholder();
  /// Map a [0, 1] tensor rectangle to [0, 1] display coordinates from the top-left, honouring
  /// the axis flips. For a point the mapping is its own inverse.
  [[nodiscard]] QRectF to_display(const QRectF &tensor_rect) const;
  void                 request_slice_position(const QPointF &position);
  void                 refresh_slice_overlay();

  GLuint tex_  = 0;
  GLuint vao_  = 0;
  GLuint vbo_  = 0;
  GLuint prog_ = 0;

  GLuint reticle_vao_       = 0;
  GLuint reticle_vbo_       = 0;
  GLuint reticle_prog_      = 0;
  GLint  reticle_color_loc_ = -1;

  GLuint colormap_tex_       = 0;
  GLint  tex_loc_            = -1;
  GLint  cmap_tex_loc_       = -1;
  GLint  use_cmap_loc_       = -1;
  GLint  vmin_loc_           = -1;
  GLint  vmax_loc_           = -1;
  GLint  invert_display_loc_ = -1;
  GLint  flip_x_loc_         = -1;
  GLint  flip_y_loc_         = -1;

  int  img_w_ = 0, img_h_ = 0;
  bool texture_storage_allocated_ = false;

  bool   reticle_enabled_              = false;
  double reticle_radius_               = 1.0;
  bool   registration_ellipse_enabled_ = false;
  double registration_ellipse_radius_  = 1.0;

  Colormap cmap_             = Colormap::Grayscale;
  float    vmin_             = 0.0f;
  float    vmax_             = 1.0f;
  bool     display_inverted_ = false;
  bool     flip_x_           = false;
  bool     flip_y_           = false;

  // Track current dtype to reallocate texture format if it changes
  holoflow::core::DType current_dtype_ = holoflow::core::DType::U8;

  std::optional<QSize> fixed_aspect_size_{std::nullopt};
  QLabel              *waiting_label_ = nullptr;
  QTimer              *waiting_timer_ = nullptr;
  QString              pending_waiting_message_;

  SliceNavigationOverlay *slice_overlay_    = nullptr;
  bool                    slice_navigation_ = false;
  bool                    slices_unlocked_  = false;
  int                     wheel_remainder_  = 0;
  std::vector<QRectF>     slice_bands_;
};

} // namespace holovibes::ui
