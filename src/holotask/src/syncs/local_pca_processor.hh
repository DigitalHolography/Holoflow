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
/*! \file
 * \brief Spatially local PCA clutter filtering of one complex temporal block.
 */
#pragma once

#include <atomic>
#include <cuComplex.h>
#include <cuda_runtime_api.h>
#include <memory>

namespace holotask::syncs {
/*! \brief Remove the strongest effective-rank components independently in each spatial tile.
 *
 * Input and output are column-major (width * height) x frames complex matrices,
 * exactly like the existing PCA time transform. Tile origins are (i * stride_x,
 * j * stride_y), strictly inside the image; samples beyond either edge wrap to
 * the opposite edge. The output averages residual complex samples at each
 * original pixel/time coordinate, before the usual magnitude/phase conversion.
 * Temporal block scheduling belongs to the compute pipe, not this processor.
 */
class LocalPcaProcessor {
public:
  LocalPcaProcessor(unsigned width, unsigned height, unsigned frames, unsigned width_x,
                    unsigned width_y, unsigned stride_x, unsigned stride_y, cudaStream_t stream);
  ~LocalPcaProcessor();
  LocalPcaProcessor(const LocalPcaProcessor &)            = delete;
  LocalPcaProcessor &operator=(const LocalPcaProcessor &) = delete;

  /*! \brief Filter a complete block using ceil(rank_factor * effective_rank) removed components.
   * Input and output must be distinct device buffers. A zero factor copies the
   * input unchanged; the removal count is capped at the temporal dimension.
   */
  bool process(const cuComplex *input, cuComplex *output, float rank_factor = 1.f,
               const std::atomic<bool> *cancelled = nullptr);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace holotask::syncs
