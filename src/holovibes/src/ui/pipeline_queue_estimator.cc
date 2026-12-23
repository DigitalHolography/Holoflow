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

#include "ui/pipeline_queue_estimator.hh"
#include "pipeline/precision_options.hh"
#include "pipeline/processing/temporal.hh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>

// --- Pipeline queue memory estimation ------------------------------------------------------------
namespace holovibes::ui {
namespace {
using U64 = std::uint64_t;

constexpr U64 lcm_above(U64 x, U64 y, U64 minimum) {
  const U64 base = std::lcm(x, y);
  return ((minimum + base - U64{1}) / base) * base;
}

constexpr U64 batch_slots(U64 input, U64 output_stride, U64 capacity) {
  return lcm_above(input, output_stride, (std::max)(capacity, output_stride) + input);
}

U64 queue_target(const pipeline::Settings &s, pipeline::ManualQueueIndex index, U64 fallback) {
  const auto n = static_cast<std::size_t>(index);
  return s.manual_queue_depths[n] > 0 ? static_cast<U64>(s.manual_queue_depths[n]) : fallback;
}
} // namespace

PipelineQueueEstimate PipelineQueueEstimator::estimate(const pipeline::Settings &s, U64 width,
                                                       U64 height, U64 bytes_per_pixel) {
  using pipeline::ManualQueueIndex;
  using pipeline::RecordingMethod;
  using pipeline::TimeMethod;
  using pipeline::ViewType;
  PipelineQueueEstimate result;
  const U64             pixels      = width * height;
  const U64             input_frame = pixels * bytes_per_pixel;
  const U64             f32_frame   = pixels * static_cast<U64>(sizeof(float));
  const U64             batch       = static_cast<U64>((std::max)(1, s.load_batch));
  const U64             window      = static_cast<U64>((std::max)(1, s.pp_accumulation));
  const U64             stride      = static_cast<U64>((std::max)(1, s.time_stride));
  const auto            set         = [&result](ManualQueueIndex i, U64 slots, U64 element_bytes) {
    const auto n     = static_cast<std::size_t>(i);
    result.active[n] = true;
    result.bytes[n]  = slots * element_bytes;
  };

  const bool raw_entry        = s.raw_view || s.view_type == ViewType::RAW;
  const bool raw_early_return = s.view_type == ViewType::RAW;
  if (raw_entry)
    set(ManualQueueIndex::RawDisplay,
        batch_slots(batch, U64{1}, queue_target(s, ManualQueueIndex::RawDisplay, U64{8})),
        input_frame);
  if (!raw_early_return && !s.pp_local_pca && !s.pp_spatial_contrast) {
    U64 packets = 1;
    const bool bytes = bytes_per_pixel == 1 && pipeline::use_byte_products(s, height, width);
    if (pipeline::use_batched_pca(s)) {
      // Editing can temporarily exceed the graph's queue capacity. Clear the
      // estimate until the settings are valid again.
      if (s.time_window > pipeline::BatchedPcaQueues::max_window)
        return {};
      const auto q = pipeline::batched_pca_queues(s, bytes_per_pixel == 1, height, width);
      packets = q.packets;
      set(ManualQueueIndex::GpuInput, batch_slots(batch, q.stride, q.input_capacity),
          (q.fused || bytes) ? input_frame : f32_frame);
      // The covariance and eigenvector queues both contain square float32 matrices.
      const U64 t = static_cast<U64>(s.time_window);
      set(ManualQueueIndex::TimeFrequencyInput, batch_slots(packets, packets, q.matrix_capacity),
          2 * t * t * sizeof(float));
    } else {
      set(ManualQueueIndex::GpuInput,
          batch_slots(batch, stride, queue_target(s, ManualQueueIndex::GpuInput, U64{16})),
          input_frame);
      if (s.time_method == TimeMethod::PRINCIPAL_COMPONENT_ANALYSIS) {
        const auto capacity = queue_target(s, ManualQueueIndex::TimeFrequencyInput, U64{2});
        set(ManualQueueIndex::TimeFrequencyInput, batch_slots(U64{1}, U64{1}, capacity),
            (bytes ? input_frame : f32_frame) * static_cast<U64>((std::max)(1, s.time_window)));
      }
    }
    // ---- Time-frequency output shape ----
    const U64 selected_bins = static_cast<U64>((std::max)(1, s.time_z_end - s.time_z_begin));
    const auto band = pipeline::processing::compact_band(s, pixels);
    const U64 length = static_cast<U64>((std::max)(1, s.time_window));
    const U64 timing_bins = !band.lookup.empty() ? band.representatives.size()
        : s.view_3d_cuts ? (s.time_method == TimeMethod::RFFT ? length / 2 + 1 : length)
                         : selected_bins * (s.time_method == TimeMethod::FFT ? 2 : 1);
    const U64 timing_frame = s.time_method == TimeMethod::PRINCIPAL_COMPONENT_ANALYSIS
                                 ? f32_frame : 2 * f32_frame;
    const auto timing = ManualQueueIndex::TimingDualReader;
    const U64 capacity = queue_target(s, timing, 2 * packets);
    if (pipeline::propagate_before_split(s, bytes_per_pixel == 1, height, width)) {
      set(timing, batch_slots(packets, U64{1}, capacity), timing_frame * timing_bins);
    } else {
      const U64 delay = (window - U64{1}) / U64{2};
      const U64 slots = lcm_above(packets, U64{1}, capacity + packets + delay + U64{1});
      // DualReaderBatchQueue allocates one scratch element in addition to its ring buffer.
      set(timing, slots + U64{1}, timing_frame * timing_bins);
    }
    if (s.autofocus_enabled) {
      set(ManualQueueIndex::AberrationCorrection,
          batch_slots(U64{1}, U64{1},
                      queue_target(s, ManualQueueIndex::AberrationCorrection, U64{2})),
          f32_frame);
      if (s.view_shack_hartmann)
        set(ManualQueueIndex::ShackHartmannDisplay,
            batch_slots(U64{1}, U64{1},
                        queue_target(s, ManualQueueIndex::ShackHartmannDisplay, U64{4})),
            pixels);
      if (s.view_shack_hartmann_xcorr && !s.autofocus_use_graph_laplacian)
        set(ManualQueueIndex::ShackHartmannXcorrDisplay,
            batch_slots(U64{1}, U64{1},
                        queue_target(s, ManualQueueIndex::ShackHartmannXcorrDisplay, U64{4})),
            pixels);
      if (!s.autofocus_zernike_orders.empty()) {
        set(ManualQueueIndex::ZernikeCoefficientsDisplay,
            batch_slots(U64{1}, U64{1},
                        queue_target(s, ManualQueueIndex::ZernikeCoefficientsDisplay, U64{4})),
            static_cast<U64>(sizeof(float)));
        if (s.view_zernike_phase)
          set(ManualQueueIndex::ZernikePhaseDisplay,
              batch_slots(U64{1}, U64{1},
                          queue_target(s, ManualQueueIndex::ZernikePhaseDisplay, U64{4})),
              pixels);
      }
    }
  }
  if (!raw_early_return && s.pp_spatial_contrast) {
    set(ManualQueueIndex::SpatialContrastGpuInput,
        batch_slots(U64{1}, U64{1},
                    queue_target(s, ManualQueueIndex::SpatialContrastGpuInput, U64{64})),
        input_frame);
  }
  if (!raw_early_return && !s.pp_local_pca && !s.pp_spatial_contrast) {
    const U64 avg_slots = queue_target(s, ManualQueueIndex::SlidingAverage, U64{8}) + window;
    // SlidingAverage also owns a one-element running-average buffer.
    set(ManualQueueIndex::SlidingAverage, avg_slots + U64{1}, f32_frame);
    set(ManualQueueIndex::ProcessedDisplay,
        batch_slots(U64{1}, U64{1}, queue_target(s, ManualQueueIndex::ProcessedDisplay, U64{2})),
        pixels);
    if (s.recording_method == RecordingMethod::PROCESSED && s.recording_format != "png" &&
        s.recording_format != "jpg")
      set(ManualQueueIndex::ProcessedRecording,
          batch_slots(U64{1}, U64{1},
                      queue_target(s, ManualQueueIndex::ProcessedRecording, U64{4})),
          pixels);
  } else if (!raw_early_return && (s.pp_local_pca || s.pp_spatial_contrast)) {
    set(ManualQueueIndex::SlidingAverage,
        queue_target(s, ManualQueueIndex::SlidingAverage, U64{8}) + window + U64{1}, f32_frame);
    set(ManualQueueIndex::ProcessedDisplay,
        batch_slots(U64{1}, U64{1}, queue_target(s, ManualQueueIndex::ProcessedDisplay, U64{2})),
        pixels);
    if (s.recording_method == RecordingMethod::PROCESSED && s.recording_format != "png" &&
        s.recording_format != "jpg")
      set(ManualQueueIndex::ProcessedRecording,
          batch_slots(U64{1}, U64{1},
                      queue_target(s, ManualQueueIndex::ProcessedRecording, U64{4})),
          pixels);
  }
  return result;
}

} // namespace holovibes::ui
