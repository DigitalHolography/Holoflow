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

#include "ui/widgets/system_monitor_widget.hh"

#include <QFrame>
#include <QGridLayout>
#include <QLabel>
#include <QScrollArea>
#include <QVBoxLayout>
#include <QWidget>
#include <algorithm>

namespace holovibes::ui {

SystemMonitorWidget::SystemMonitorWidget(QWidget *parent) : QGroupBox("SYSTEM MONITOR", parent) {
  setup_ui();
}

void SystemMonitorWidget::set_gpu_load(const QString &text) { gpu_load_value_->setText(text); }
void SystemMonitorWidget::set_cpu_load(const QString &text) { cpu_load_value_->setText(text); }
void SystemMonitorWidget::set_input_throughput_bytes(const QString &text) {
  input_throughput_bytes_value_->setText(text);
}
void SystemMonitorWidget::set_cpu_throughput(const QString &text) {
  cpu_throughput_value_->setText(text);
}
void SystemMonitorWidget::set_gpu_throughput(const QString &text) {
  gpu_throughput_value_->setText(text);
}
void SystemMonitorWidget::set_ram_usage(const QString &text) { ram_usage_value_->setText(text); }
void SystemMonitorWidget::set_vram_usage(const QString &text) { vram_usage_value_->setText(text); }
void SystemMonitorWidget::set_vram_warning(qulonglong used_vram, qulonglong total_vram) {
  constexpr double warning_threshold = 0.90;
  constexpr double clear_threshold   = 0.85;
  constexpr double full_threshold    = 0.98;

  if (total_vram == 0) {
    vram_warning_->hide();
    return;
  }

  const double usage = static_cast<double>(used_vram) / static_cast<double>(total_vram);
  if (usage < clear_threshold) {
    vram_warning_->hide();
  } else if (usage >= warning_threshold || !vram_warning_->isHidden()) {
    vram_warning_->setText(
        usage >= full_threshold
            ? tr("WARNING: GPU VRAM is full, RAM will be used as fallback GPU memory.")
            : tr("WARNING: GPU VRAM is close to full. RAM may be used as fallback GPU memory."));
    vram_warning_->show();
  }
}
void SystemMonitorWidget::set_batch_info(double batch_bytes, qulonglong frames_per_batch) {
  if (batch_bytes <= 0.0 || frames_per_batch == 0) {
    batch_info_value_->setText("N/A");
    return;
  }

  constexpr const char *units[]    = {"B", "KiB", "MiB", "GiB"};
  int                   unit_index = 0;
  while (batch_bytes >= 1024.0 && unit_index < 3) {
    batch_bytes /= 1024.0;
    ++unit_index;
  }
  batch_info_value_->setText(QStringLiteral("%1 frames / %2 %3")
                                 .arg(frames_per_batch)
                                 .arg(batch_bytes, 0, 'f', 2)
                                 .arg(QString::fromLatin1(units[unit_index])));
  batch_info_value_->setMinimumWidth(batch_info_value_->sizeHint().width());
}
void SystemMonitorWidget::set_dropped_frames(const QString &text) {
  dropped_frames_value_->setText(text);
}

void SystemMonitorWidget::setup_ui() {
  auto *outer_layout = new QVBoxLayout(this);
  outer_layout->setContentsMargins(4, 4, 4, 4);
  vram_warning_ = new QLabel(this);
  vram_warning_->setObjectName("gpuMemoryFallbackWarning");
  vram_warning_->setWordWrap(true);
  vram_warning_->setToolTip(tr("To disable RAM fallback, open NVIDIA Control Panel and set "
                               "CUDA - Sysmem Fallback Policy to Prefer No Sysmem Fallback."));
  outer_layout->addWidget(vram_warning_);
  vram_warning_->hide();

  auto *scroll_area = new QScrollArea(this);
  scroll_area->setWidgetResizable(true);
  scroll_area->setFrameShape(QFrame::NoFrame);
  scroll_area->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
  auto *content = new QWidget(scroll_area);
  auto *layout  = new QVBoxLayout(content);
  layout->setContentsMargins(2, 2, 2, 2);
  layout->setSpacing(8);

  // Line metrics
  auto *metrics_layout = new QGridLayout();
  metrics_layout->setContentsMargins(0, 0, 0, 0);
  metrics_layout->setHorizontalSpacing(8);
  metrics_layout->setVerticalSpacing(4);
  metrics_layout->setColumnStretch(1, 1);

  auto add_metric_row = [&](int row, const QString &label, QLabel **value_label,
                            const QString &tooltip = {}) {
    auto *name_label = new QLabel(label, this);
    name_label->setMinimumWidth(116);
    name_label->setMinimumHeight(24);
    name_label->setWordWrap(false);
    metrics_layout->addWidget(name_label, row, 0);
    *value_label = new QLabel("N/A", this);
    name_label->setToolTip(tooltip);
    (*value_label)->setToolTip(tooltip);
    (*value_label)->setMinimumWidth(110);
    (*value_label)->setMinimumHeight(24);
    (*value_label)->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    metrics_layout->addWidget(*value_label, row, 1);
  };

  add_metric_row(0, "Input FPS:", &input_fps_value_, "Frames entering the pipeline per second.");
  add_metric_row(
      1, "Output FPS:", &output_fps_value_,
      "Images received from the main preview queue per second, before display throttling.");
  add_metric_row(2, "Oldest latency:", &oldest_latency_value_,
                 "Mean time from the first contributing frame entering the pipeline to receipt "
                 "at the main preview queue, before display.");
  add_metric_row(3, "Newest latency:", &newest_latency_value_,
                 "Mean time from the last contributing frame entering the pipeline to receipt "
                 "at the main preview queue, before display.");
  add_metric_row(4, "GPU Load:", &gpu_load_value_);
  add_metric_row(5, "CPU Load:", &cpu_load_value_);
  add_metric_row(6, "Input Throughput (Bytes):", &input_throughput_bytes_value_);
  add_metric_row(7, "CPU Throughput:", &cpu_throughput_value_);
  add_metric_row(8, "GPU Throughput:", &gpu_throughput_value_);
  add_metric_row(9, "RAM Usage:", &ram_usage_value_);
  add_metric_row(10, "VRAM Usage:", &vram_usage_value_);
  add_metric_row(11, "Dropped Frames:", &dropped_frames_value_);
  add_metric_row(12, "Batch Size:", &batch_info_value_);
  metrics_layout->itemAtPosition(12, 0)->widget()->hide();
  batch_info_value_->hide();

  layout->addLayout(metrics_layout);

  auto *queue_group  = new QGroupBox("Pipeline Status", this);
  auto *queue_layout = new QVBoxLayout(queue_group);
  queue_layout->setContentsMargins(0, 0, 0, 0);
  queue_layout->setSpacing(6);
  auto configure_bar = [&](QProgressBar **bar, const QString &title, int value, int maximum,
                           const QString &format) {
    queue_layout->addWidget(new QLabel(title, queue_group));
    *bar = new QProgressBar(queue_group);
    (*bar)->setRange(0, maximum);
    (*bar)->setValue(value);
    (*bar)->setFormat(format);
    (*bar)->setTextVisible(true);
    queue_layout->addWidget(*bar);
  };

  configure_bar(&pipeline_start_bar_, "Pipeline Start Progress", 0, 1,
                "Click start to start the pipeline");

  pipeline_start_timer_ = new QTimer(this);
  pipeline_start_timer_->setInterval(1000);

  connect(pipeline_start_timer_, &QTimer::timeout, this, [this]() {
    int value = pipeline_start_bar_->value();

    auto max = pipeline_start_bar_->maximum();
    if (value < max - 1) {
      pipeline_start_bar_->setValue(value + 1);
      pipeline_start_bar_->setFormat(QString("%1 s").arg(max - value));
    } else {
      pipeline_start_timer_->stop();
      pipeline_start_bar_->setFormat("Pipeline Starting...");
    }
  });

  layout->addWidget(queue_group);
  content->setMinimumWidth(245);
  scroll_area->setWidget(content);
  outer_layout->addWidget(scroll_area);
}

void SystemMonitorWidget::start_pipeline_progress_bar(int estimated_time) {
  stop_pipeline_progress_bar();
  pipeline_start_timer_->start();

  pipeline_start_bar_->setMaximum(estimated_time);
  pipeline_start_bar_->setValue(0);
  pipeline_start_bar_->setFormat(QString("%1 s").arg(estimated_time));
}

void SystemMonitorWidget::stop_pipeline_progress_bar() {
  pipeline_start_timer_->stop();
  pipeline_start_bar_->setMaximum(1);
  pipeline_start_bar_->setValue(0);
  pipeline_start_bar_->setFormat("Pipeline failed to start");
}

void SystemMonitorWidget::pipeline_progress_bar_finished() {
  pipeline_start_timer_->stop();
  pipeline_start_bar_->setMaximum(1);
  pipeline_start_bar_->setValue(1);
  pipeline_start_bar_->setFormat("Pipeline started!");
}

void SystemMonitorWidget::reset_pipeline_progress_bar() {
  pipeline_start_timer_->stop();
  pipeline_start_bar_->setMaximum(1);
  pipeline_start_bar_->setValue(0);
  pipeline_start_bar_->setFormat("Click start to start the pipeline");
}

void SystemMonitorWidget::update_metrics(double input_fps, double output_fps, double oldest_ms,
                                         double newest_ms) {
  const auto latency = [](double ms) {
    return ms < 0.0 ? QStringLiteral("N/A") : QStringLiteral("%1 ms").arg(ms, 0, 'f', 2);
  };
  input_fps_value_->setText(QString::number(input_fps, 'f', 1));
  output_fps_value_->setText(QString::number(output_fps, 'f', 1));
  oldest_latency_value_->setText(latency(oldest_ms));
  newest_latency_value_->setText(latency(newest_ms));
}

} // namespace holovibes::ui
