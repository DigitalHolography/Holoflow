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

#include "ui/widgets/tensor_display_widget.hh"

#include <QDebug>
#include <QFocusEvent>
#include <QKeyEvent>
#include <QLabel>
#include <QMetaType>
#include <QMouseEvent>
#include <QOpenGLExtraFunctions>
#include <QOpenGLShaderProgram>
#include <QPaintEvent>
#include <QPainter>
#include <QStyleOption>
#include <QTimer>
#include <QVBoxLayout>
#include <QWheelEvent>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "bug.hh"
#include "logger.hh"
#include "ui/widgets/slice_navigation_overlay.hh"

namespace holovibes::ui {

static const char *kVS = R"(#version 330 core
layout(location=0) in vec2 inPos;
layout(location=1) in vec2 inUV;
out vec2 uv;
void main(){ uv=inUV; gl_Position=vec4(inPos,0.0,1.0); })";

static const char *kFS = R"(#version 330 core
in vec2 uv; 
out vec4 frag;
uniform sampler2D tex;
uniform sampler2D colormap_tex;
uniform int use_colormap;
uniform float vmin;
uniform float vmax;
uniform int invert_display;
uniform int flip_x;
uniform int flip_y;

void main(){
  vec2 display_uv = vec2(flip_x == 1 ? 1.0 - uv.x : uv.x,
                         flip_y == 1 ? 1.0 - uv.y : uv.y);
  float raw_val = texture(tex, display_uv).r;
  
  // Normalize the value to 0.0 - 1.0 based on bounds
  float range = vmax - vmin;
  float g = range > 0.0 ? clamp((raw_val - vmin) / range, 0.0, 1.0)
                        : (raw_val > vmax ? 1.0 : 0.0);
  if (invert_display == 1) {
    g = 1.0 - g;
  }

  if (use_colormap == 1) {
    // Sample the colormap lookup texture
    frag = texture(colormap_tex, vec2(g, 0.5));
  } else {
    // Standard Grayscale
    frag = vec4(g, g, g, 1.0);
  }
})";

static const char *kReticleVS = R"(#version 330 core
layout(location=0) in vec2 inPos;
void main(){ gl_Position=vec4(inPos,0.0,1.0); })";

static const char *kReticleFS = R"(#version 330 core
out vec4 frag;
uniform vec4 color;
void main(){ frag = color; })";

TensorDisplayWidget::TensorDisplayWidget(QWidget *p) : QOpenGLWidget(p) {
  setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
  setMinimumSize(0, 0);

  auto *layout = new QVBoxLayout(this);
  layout->setContentsMargins(24, 24, 24, 24);
  waiting_label_ = new QLabel(tr("Waiting for data..."), this);
  waiting_label_->setObjectName("visualizationWorkspacePlaceholder");
  waiting_label_->setAlignment(Qt::AlignCenter);
  waiting_label_->setWordWrap(true);
  waiting_label_->setAttribute(Qt::WA_TransparentForMouseEvents);
  layout->addWidget(waiting_label_, 1);

  waiting_timer_ = new QTimer(this);
  waiting_timer_->setSingleShot(true);
  waiting_timer_->setTimerType(Qt::PreciseTimer);
  connect(waiting_timer_, &QTimer::timeout, this, &TensorDisplayWidget::apply_waiting_placeholder);

  slice_overlay_ = new SliceNavigationOverlay(this);
  slice_overlay_->hide();
}

void TensorDisplayWidget::set_fixed_aspect(std::optional<QSize> size) {
  HOLOVIBES_CHECK(!size || size->width() > 0);
  HOLOVIBES_CHECK(!size || size->height() > 0);
  fixed_aspect_size_ = size;
  updateGeometry();
}

bool TensorDisplayWidget::hasHeightForWidth() const { return fixed_aspect_size_.has_value(); }

int TensorDisplayWidget::heightForWidth(int w) const {
  if (!fixed_aspect_size_)
    return QOpenGLWidget::heightForWidth(w);

  auto ar = float(fixed_aspect_size_->width()) / float(fixed_aspect_size_->height());
  HOLOVIBES_CHECK(ar > 0.f);
  return int(std::round(float(w) / ar));
}

void TensorDisplayWidget::closeEvent(QCloseEvent *event) {
  event->ignore();
  this->hide();
}

void TensorDisplayWidget::set_colormap(Colormap cmap) {
  if (cmap_ != cmap) {
    cmap_ = cmap;
    update();
  }
}

void TensorDisplayWidget::set_value_range(float vmin, float vmax) {
  vmin_ = vmin;
  vmax_ = vmax;
  update();
}

void TensorDisplayWidget::set_display_inverted(bool inverted) {
  if (display_inverted_ == inverted)
    return;
  display_inverted_ = inverted;
  update();
}

void TensorDisplayWidget::set_axis_flips(bool flip_x, bool flip_y) {
  if (flip_x_ == flip_x && flip_y_ == flip_y)
    return;
  flip_x_ = flip_x;
  flip_y_ = flip_y;
  refresh_slice_overlay();
  update();
}

void TensorDisplayWidget::initializeGL() {
  initializeOpenGLFunctions();
  const QColor background = palette().color(QPalette::Window);
  glClearColor(background.redF(), background.greenF(), background.blueF(), 1.0f);

  // QOpenGLWidget receives a new context when ADS reparents it between docked and floating
  // top-level windows. Image dimensions survive that transition, but texture storage does not.
  texture_storage_allocated_ = false;

  // Quad: pos(x,y), uv
  const float quad[] = {
      -1.f, -1.f, 0.f, 0.f, 1.f, -1.f, 1.f, 0.f, -1.f, 1.f, 0.f, 1.f, 1.f, 1.f, 1.f, 1.f,
  };

  glGenVertexArrays(1, &vao_);
  glBindVertexArray(vao_);
  glGenBuffers(1, &vbo_);
  glBindBuffer(GL_ARRAY_BUFFER, vbo_);
  glBufferData(GL_ARRAY_BUFFER, sizeof(quad), quad, GL_STATIC_DRAW);
  glEnableVertexAttribArray(0);
  glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void *)0);
  glEnableVertexAttribArray(1);
  glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void *)(2 * sizeof(float)));

  auto *sp = new QOpenGLShaderProgram(this);
  sp->addShaderFromSourceCode(QOpenGLShader::Vertex, kVS);
  sp->addShaderFromSourceCode(QOpenGLShader::Fragment, kFS);
  sp->link();
  prog_ = sp->programId();

  tex_loc_            = glGetUniformLocation(prog_, "tex");
  cmap_tex_loc_       = glGetUniformLocation(prog_, "colormap_tex");
  use_cmap_loc_       = glGetUniformLocation(prog_, "use_colormap");
  vmin_loc_           = glGetUniformLocation(prog_, "vmin");
  vmax_loc_           = glGetUniformLocation(prog_, "vmax");
  invert_display_loc_ = glGetUniformLocation(prog_, "invert_display");
  flip_x_loc_         = glGetUniformLocation(prog_, "flip_x");
  flip_y_loc_         = glGetUniformLocation(prog_, "flip_y");

  glGenTextures(1, &tex_);
  glBindTexture(GL_TEXTURE_2D, tex_);
  // glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  // glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

  // Swizzle RED to RGB for single-channel base mapping
  GLint swz[4] = {GL_RED, GL_RED, GL_RED, GL_ONE};
  glTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_RGBA, swz);

  initializeColormaps();
  initializeReticle();
}

void TensorDisplayWidget::initializeColormaps() {
  // Generate a 1D mapping texture for the Twilight Colormap (size 256x1)
  struct ColorStop {
    float pos, r, g, b;
  };
  const ColorStop stops[]   = {{0.00f, 0.886f, 0.851f, 0.886f}, {0.15f, 0.584f, 0.682f, 0.843f},
                               {0.30f, 0.341f, 0.443f, 0.690f}, {0.50f, 0.118f, 0.125f, 0.216f},
                               {0.70f, 0.549f, 0.251f, 0.349f}, {0.85f, 0.784f, 0.522f, 0.584f},
                               {1.00f, 0.886f, 0.851f, 0.886f}};
  const int       num_stops = sizeof(stops) / sizeof(ColorStop);

  unsigned char cmap_data[256 * 3];
  for (int i = 0; i < 256; ++i) {
    float t   = i / 255.0f;
    int   idx = 0;
    while (idx < num_stops - 2 && t > stops[idx + 1].pos)
      idx++;

    float t0 = stops[idx].pos;
    float t1 = stops[idx + 1].pos;
    float f  = (t - t0) / (t1 - t0);

    cmap_data[i * 3 + 0] =
        static_cast<unsigned char>(255.0f * (stops[idx].r + f * (stops[idx + 1].r - stops[idx].r)));
    cmap_data[i * 3 + 1] =
        static_cast<unsigned char>(255.0f * (stops[idx].g + f * (stops[idx + 1].g - stops[idx].g)));
    cmap_data[i * 3 + 2] =
        static_cast<unsigned char>(255.0f * (stops[idx].b + f * (stops[idx + 1].b - stops[idx].b)));
  }

  glGenTextures(1, &colormap_tex_);
  glBindTexture(GL_TEXTURE_2D, colormap_tex_);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, 256, 1, 0, GL_RGB, GL_UNSIGNED_BYTE, cmap_data);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
}

void TensorDisplayWidget::initializeReticle() {
  reticle_prog_ = glCreateProgram();

  GLuint      vs        = glCreateShader(GL_VERTEX_SHADER);
  const char *vs_source = kReticleVS;
  glShaderSource(vs, 1, &vs_source, nullptr);
  glCompileShader(vs);
  glAttachShader(reticle_prog_, vs);

  GLuint      fs        = glCreateShader(GL_FRAGMENT_SHADER);
  const char *fs_source = kReticleFS;
  glShaderSource(fs, 1, &fs_source, nullptr);
  glCompileShader(fs);
  glAttachShader(reticle_prog_, fs);

  glLinkProgram(reticle_prog_);
  glDeleteShader(vs);
  glDeleteShader(fs);

  reticle_color_loc_ = glGetUniformLocation(reticle_prog_, "color");

  glGenVertexArrays(1, &reticle_vao_);
  glGenBuffers(1, &reticle_vbo_);
}

void TensorDisplayWidget::ensureTexture(int w, int h, holoflow::core::DType dtype) {
  if (texture_storage_allocated_ && w == img_w_ && h == img_h_ && dtype == current_dtype_)
    return;

  img_w_         = w;
  img_h_         = h;
  current_dtype_ = dtype;

  GLint  internal_format = GL_R8;
  GLenum type            = GL_UNSIGNED_BYTE;

  if (dtype == holoflow::core::DType::U16) {
    internal_format = GL_R16;
    type            = GL_UNSIGNED_SHORT;
  } else if (dtype == holoflow::core::DType::F32) { // Assuming F32 exists
    internal_format = GL_R32F;
    type            = GL_FLOAT;
  }

  glBindTexture(GL_TEXTURE_2D, tex_);
  glTexImage2D(GL_TEXTURE_2D, 0, internal_format, w, h, 0, GL_RED, type, nullptr);
  texture_storage_allocated_ = true;

  updateLetterboxViewport();
}

void TensorDisplayWidget::updateTexture(const void *pixels, int w, int h,
                                        holoflow::core::DType dtype) {
  ensureTexture(w, h, dtype);
  glBindTexture(GL_TEXTURE_2D, tex_);
  glPixelStorei(GL_UNPACK_ALIGNMENT, 1);

  if (dtype == holoflow::core::DType::U8) {
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RED, GL_UNSIGNED_BYTE, pixels);
  } else if (dtype == holoflow::core::DType::U16) {
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RED, GL_UNSIGNED_SHORT, pixels);
  } else if (dtype == holoflow::core::DType::F32) {
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RED, GL_FLOAT, pixels);
  }
}

void TensorDisplayWidget::presentTensor(const QByteArray &bytes, int w, int h,
                                        holoflow::core::DType dtype) {
  if (!isVisible() || !isValid())
    return;

  qsizetype need = qsizetype(w) * qsizetype(h);

  if (dtype == holoflow::core::DType::U16) {
    need *= 2;
  } else if (dtype == holoflow::core::DType::F32) {
    need *= 4;
  }

  if (w <= 0 || h <= 0 || bytes.size() < need)
    return;

  makeCurrent();
  updateTexture(reinterpret_cast<const void *>(bytes.constData()), w, h, dtype);
  doneCurrent();

  waiting_timer_->stop();
  waiting_label_->hide();
  update();
  emit tensorDisplayed();
}

void TensorDisplayWidget::resizeGL(int, int) { updateLetterboxViewport(); }

void TensorDisplayWidget::updateLetterboxViewport() {
  const QRect image = getLetterboxRect();
  // OpenGL counts viewport rows from the bottom of the widget.
  glViewport(image.x(), height() - image.y() - image.height(), image.width(), image.height());
  refresh_slice_overlay();
}

QRect TensorDisplayWidget::getLetterboxRect() const {
  const int widget_w = std::max(0, width());
  const int widget_h = std::max(0, height());
  if (img_w_ <= 0 || img_h_ <= 0 || widget_w <= 0 || widget_h <= 0) {
    return QRect(0, 0, widget_w, widget_h);
  }

  const int aspect_w = fixed_aspect_size_ ? fixed_aspect_size_->width() : img_w_;
  const int aspect_h = fixed_aspect_size_ ? fixed_aspect_size_->height() : img_h_;

  const float wnd = float(widget_w) / float(widget_h);
  const float img = float(aspect_w) / float(aspect_h);
  if (wnd > img) {
    const int w = int(img * widget_h);
    return QRect((widget_w - w) / 2, 0, w, widget_h);
  }
  const int h = int(widget_w / img);
  return QRect(0, (widget_h - h) / 2, widget_w, h);
}

// ---- Slice navigation ---------------------------------------------------------------------------

void TensorDisplayWidget::set_slice_navigation_enabled(bool enabled) {
  if (slice_navigation_ == enabled) {
    return;
  }
  slice_navigation_ = enabled;
  slices_unlocked_  = false;
  // The view takes keyboard focus on click for Space, and follows the mouse once unlocked.
  setFocusPolicy(enabled ? Qt::StrongFocus : Qt::NoFocus);
  setMouseTracking(enabled);
  setCursor(enabled ? Qt::CrossCursor : Qt::ArrowCursor);
  refresh_slice_overlay();
}

void TensorDisplayWidget::set_slice_guides(const std::vector<QRectF> &bands) {
  slice_bands_ = bands;
  refresh_slice_overlay();
}

QRectF TensorDisplayWidget::to_display(const QRectF &tensor_rect) const {
  // Texture row 0 is drawn at the bottom of the image unless the Y axis is flipped.
  const double x = flip_x_ ? 1.0 - tensor_rect.right() : tensor_rect.left();
  const double y = flip_y_ ? tensor_rect.top() : 1.0 - tensor_rect.bottom();
  return QRectF(x, y, tensor_rect.width(), tensor_rect.height());
}

void TensorDisplayWidget::refresh_slice_overlay() {
  const bool visible = slice_navigation_ && img_w_ > 0 && img_h_ > 0;
  slice_overlay_->setVisible(visible);
  if (!visible) {
    return;
  }
  std::vector<QRectF> bands;
  bands.reserve(slice_bands_.size());
  for (const auto &band : slice_bands_) {
    bands.push_back(to_display(band));
  }
  const QString hint = !hasFocus()        ? tr("Click view | Space: unlock slices")
                       : slices_unlocked_ ? tr("Slices unlocked | Move mouse | Wheel: width | Space: lock")
                                          : tr("Slices locked | Space: unlock");
  slice_overlay_->setGeometry(rect());
  slice_overlay_->set_state(getLetterboxRect(), bands, hint);
  slice_overlay_->raise();
}

void TensorDisplayWidget::request_slice_position(const QPointF &position) {
  const QRect image = getLetterboxRect();
  if (!slice_navigation_ || !slices_unlocked_ || !hasFocus() || image.isEmpty() ||
      !image.contains(position.toPoint())) {
    return;
  }
  const double  x      = std::clamp((position.x() - image.x()) / image.width(), 0.0, 1.0);
  const double  y      = std::clamp((position.y() - image.y()) / image.height(), 0.0, 1.0);
  const QPointF tensor = to_display(QRectF(x, y, 0.0, 0.0)).topLeft();
  emit          slice_position_requested(tensor.x(), tensor.y());
}

bool TensorDisplayWidget::event(QEvent *event) {
  // Space toggles the lock here instead of triggering a shortcut or a focused button.
  if (slice_navigation_ && event->type() == QEvent::ShortcutOverride &&
      static_cast<QKeyEvent *>(event)->key() == Qt::Key_Space) {
    event->accept();
    return true;
  }
  return QOpenGLWidget::event(event);
}

void TensorDisplayWidget::keyPressEvent(QKeyEvent *event) {
  if (slice_navigation_ && event->key() == Qt::Key_Space) {
    if (!event->isAutoRepeat()) {
      slices_unlocked_ = !slices_unlocked_;
      refresh_slice_overlay();
    }
    event->accept();
    return;
  }
  QOpenGLWidget::keyPressEvent(event);
}

void TensorDisplayWidget::mousePressEvent(QMouseEvent *event) {
  if (slice_navigation_ && event->button() == Qt::LeftButton) {
    setFocus(Qt::MouseFocusReason);
    request_slice_position(event->position());
    event->accept();
    return;
  }
  QOpenGLWidget::mousePressEvent(event);
}

void TensorDisplayWidget::mouseMoveEvent(QMouseEvent *event) {
  request_slice_position(event->position());
  QOpenGLWidget::mouseMoveEvent(event);
}

void TensorDisplayWidget::wheelEvent(QWheelEvent *event) {
  if (!slice_navigation_ || !slices_unlocked_ || !hasFocus()) {
    QOpenGLWidget::wheelEvent(event);
    return;
  }
  // One notch is 120 units; touchpads send smaller deltas, which add up to whole steps.
  constexpr int kNotch = 120;
  wheel_remainder_ += event->angleDelta().y();
  const int steps   = wheel_remainder_ / kNotch;
  wheel_remainder_ -= steps * kNotch;
  if (steps != 0) {
    emit slice_width_requested(steps);
  }
  event->accept();
}

void TensorDisplayWidget::focusInEvent(QFocusEvent *event) {
  QOpenGLWidget::focusInEvent(event);
  refresh_slice_overlay();
}

void TensorDisplayWidget::focusOutEvent(QFocusEvent *event) {
  // Focusing another view locks this one.
  slices_unlocked_ = false;
  QOpenGLWidget::focusOutEvent(event);
  refresh_slice_overlay();
}

void TensorDisplayWidget::set_reticle_enabled(bool enabled) {
  reticle_enabled_ = enabled;
  update();
}

void TensorDisplayWidget::set_reticle_radius(double radius) {
  reticle_radius_ = qBound(0.05, radius, 1.0);
  update();
}

void TensorDisplayWidget::set_registration_ellipse_enabled(bool enabled) {
  registration_ellipse_enabled_ = enabled;
  update();
}

void TensorDisplayWidget::set_registration_ellipse_radius(double radius) {
  registration_ellipse_radius_ = qBound(0.05, radius, 1.0);
  update();
}

void TensorDisplayWidget::show_waiting_placeholder(const QString &message, int delay_ms) {
  pending_waiting_message_ = message.isEmpty() ? tr("Waiting for data...") : message;
  if (delay_ms > 0 && texture_storage_allocated_ && img_w_ > 0 && img_h_ > 0) {
    // Workspace refreshes can repeat this request. Preserve the original deadline so a missing
    // replacement frame eventually clears the display even while the workspace keeps updating.
    if (!waiting_timer_->isActive())
      waiting_timer_->start(delay_ms);
    return;
  }

  waiting_timer_->stop();
  apply_waiting_placeholder();
}

void TensorDisplayWidget::apply_waiting_placeholder() {
  waiting_label_->setText(pending_waiting_message_);
  waiting_label_->show();
  img_w_ = 0;
  img_h_ = 0;
  update();
}

void TensorDisplayWidget::drawReticle() {
  if (!reticle_enabled_ || img_w_ <= 0 || img_h_ <= 0)
    return;

  const int          segments = 64;
  std::vector<float> vertices;

  for (int i = 0; i <= segments; ++i) {
    float angle = 2.0f * 3.14159265359f * float(i) / float(segments);
    vertices.push_back(std::cos(angle) * reticle_radius_);
    vertices.push_back(std::sin(angle) * reticle_radius_);
  }

  glBindVertexArray(reticle_vao_);
  glBindBuffer(GL_ARRAY_BUFFER, reticle_vbo_);
  glBufferData(GL_ARRAY_BUFFER, vertices.size() * sizeof(float), vertices.data(), GL_DYNAMIC_DRAW);
  glEnableVertexAttribArray(0);
  glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), (void *)0);

  glUseProgram(reticle_prog_);
  glUniform4f(reticle_color_loc_, 1.0f, 0.0f, 0.0f, 1.0f); // Red color

  glLineWidth(2.0f);
  glDrawArrays(GL_LINE_STRIP, 0, segments + 1);
  glLineWidth(1.0f);
}

void TensorDisplayWidget::drawRegistrationEllipse() {
  if (!registration_ellipse_enabled_ || img_w_ <= 0 || img_h_ <= 0)
    return;

  const int segments = 64;
  // The registration mask is defined in image coordinates with semi-axes proportional to the
  // image width and height. In normalized OpenGL coordinates this is a circle; the image viewport
  // then renders it as a horizontal ellipse for a 512x320 image and as a circle for 512x512.
  const double       radius_x = registration_ellipse_radius_;
  const double       radius_y = registration_ellipse_radius_;
  std::vector<float> vertices;
  vertices.reserve(static_cast<size_t>(segments + 1) * 2);

  for (int i = 0; i <= segments; ++i) {
    const float angle = 2.0f * 3.14159265359f * float(i) / float(segments);
    vertices.push_back(static_cast<float>(std::cos(angle) * radius_x));
    vertices.push_back(static_cast<float>(std::sin(angle) * radius_y));
  }

  glBindVertexArray(reticle_vao_);
  glBindBuffer(GL_ARRAY_BUFFER, reticle_vbo_);
  glBufferData(GL_ARRAY_BUFFER, vertices.size() * sizeof(float), vertices.data(), GL_DYNAMIC_DRAW);
  glEnableVertexAttribArray(0);
  glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), (void *)0);
  glUseProgram(reticle_prog_);
  glUniform4f(reticle_color_loc_, 0.0f, 1.0f, 1.0f, 1.0f);
  glLineWidth(2.0f);
  glDrawArrays(GL_LINE_STRIP, 0, segments + 1);
  glLineWidth(1.0f);
}

void TensorDisplayWidget::paintGL() {
  if (img_w_ <= 0 || img_h_ <= 0) {
    const QColor background = palette().color(QPalette::Window);
    glClearColor(background.redF(), background.greenF(), background.blueF(), 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    return;
  }

  glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
  glClear(GL_COLOR_BUFFER_BIT);

  updateLetterboxViewport();

  glUseProgram(prog_);

  // Pass bounds
  glUniform1f(vmin_loc_, vmin_);
  glUniform1f(vmax_loc_, vmax_);
  glUniform1i(invert_display_loc_, display_inverted_ ? 1 : 0);
  glUniform1i(flip_x_loc_, flip_x_ ? 1 : 0);
  glUniform1i(flip_y_loc_, flip_y_ ? 1 : 0);

  // Bind Main Image Texture
  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, tex_);
  glUniform1i(tex_loc_, 0);

  // Bind Colormap Texture
  glActiveTexture(GL_TEXTURE1);
  glBindTexture(GL_TEXTURE_2D, colormap_tex_);
  glUniform1i(cmap_tex_loc_, 1);

  // Tell the shader which map we are using
  glUniform1i(use_cmap_loc_, (cmap_ == Colormap::Twilight) ? 1 : 0);

  glBindVertexArray(vao_);
  glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

  drawReticle();
  drawRegistrationEllipse();
}

} // namespace holovibes::ui
