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

#include "ui/widgets/image_rendering_widget.hh"

#include <QApplication>
#include <gtest/gtest.h>

TEST(LsciRenderingVisibility, RestoringValuesKeepsOtherRowsHidden) {
  qputenv("QT_QPA_PLATFORM", "offscreen");
  int          argc   = 1;
  char         name[] = "holovibes_test";
  char        *argv[] = {name, nullptr};
  QApplication app(argc, argv);

  holovibes::ui::ImageRenderingWidget widget;
  widget.show();
  widget.set_lscsi_mode(true, 3);
  EXPECT_FALSE(widget.filter_2d_check()->isVisible());
  EXPECT_FALSE(widget.convolution_combo()->isVisible());
  EXPECT_TRUE(widget.time_window_spin()->isVisible());

  // Profile restoration changes dependent controls after mode selection.
  widget.set_local_pca_mode(true);
  widget.set_spatial_contrast_mode(true, 3);
  widget.space_transform_combo()->setCurrentText(QStringLiteral("Angular Spectrum"));
  EXPECT_FALSE(widget.filter_2d_check()->isVisible());
  EXPECT_FALSE(widget.convolution_combo()->isVisible());
  EXPECT_FALSE(widget.asp_padding_check()->isVisible());

  widget.set_lscsi_mode(false);
  widget.set_doppler_mode(false);
  EXPECT_FALSE(widget.lscsi_mode_combo()->isVisible());
}

TEST(ImageRenderingWidget, PcaMethodsAreTimeTransforms) {
  qputenv("QT_QPA_PLATFORM", "offscreen");
  int          argc   = 1;
  char         name[] = "holovibes_test";
  char        *argv[] = {name, nullptr};
  QApplication app(argc, argv);

  holovibes::ui::ImageRenderingWidget widget;
  auto                               *time_transform = widget.time_transform_combo();
  EXPECT_GE(time_transform->findText(QStringLiteral("Local PCA")), 0);
  EXPECT_LT(time_transform->findText(QStringLiteral("Global PCA")), 0);

  widget.set_space_transform(QStringLiteral("Fresnel Diffraction"));
  EXPECT_GE(time_transform->findText(QStringLiteral("Global PCA")), 0);
  widget.set_time_transform(QStringLiteral("Global PCA"));
  EXPECT_EQ(widget.get_time_transform(), QStringLiteral("Global PCA"));

  widget.set_space_transform(QStringLiteral("None"));
  EXPECT_LT(time_transform->findText(QStringLiteral("Global PCA")), 0);
  EXPECT_EQ(widget.get_time_transform(), QStringLiteral("None"));
  widget.set_time_transform(QStringLiteral("Local PCA"));
  EXPECT_TRUE(widget.is_local_pca_enabled());
  EXPECT_EQ(widget.time_window_spin()->minimum(), 2);
}
