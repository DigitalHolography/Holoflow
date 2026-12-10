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

#include "curaii/cuda.hh"
#include "numpy/nodes.hh"
#include <array>
#include <chrono>
#include <iostream>

namespace hc = holoflow::core;

void check_sum(hc::Registry &registry, std::vector<size_t> shape, int axis, bool measure) {
  const hc::TDesc      desc(shape, hc::DType::F32, hc::MemLoc::Device);
  const std::array     inputs{desc};
  const nlohmann::json settings = {{"axis", {axis}}, {"keepdims", true}};
  const auto          &factory  = registry.get_sync("numpy.sum");
  auto                 output   = factory.infer(inputs, settings).output_descs.at(0);
  auto                 task     = factory.create(inputs, settings, {});
  hc::Tensor           source(desc), destination(output);
  std::vector<float>   data(desc.num_elements(), 1);
  CUDA_CHECK(cudaMemcpy(source.data(), data.data(), desc.num_bytes(), cudaMemcpyHostToDevice));
  std::array        in{source.view()}, out{destination.view()};
  std::atomic<bool> cancelled{false};
  hc::SyncCtx       ctx{in, out, &cancelled, nullptr, nullptr};
  (void)task->execute(ctx);
  CUDA_CHECK(cudaDeviceSynchronize());
  if (measure) {
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 100; ++i)
      (void)task->execute(ctx);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto elapsed =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    std::cout << nlohmann::json(shape) << " axis " << axis << " mean " << elapsed / 100 << " us\n";
  }
  std::vector<float> sums(output.num_elements());
  CUDA_CHECK(
      cudaMemcpy(sums.data(), destination.data(), output.num_bytes(), cudaMemcpyDeviceToHost));
  if (!std::ranges::all_of(sums, [&](float v) { return v == static_cast<float>(shape[axis]); }))
    throw std::runtime_error("incorrect standalone sum");
}
int main(int argc, char **) {
  hc::Registry registry;
  numpy::register_nodes(registry);
  check_sum(registry, {17, 63, 65}, 0, false);
  check_sum(registry, {65, 127}, 1, false);
  if (argc > 1) {
    check_sum(registry, {32, 320, 512}, 0, true);
    check_sum(registry, {64, 320, 512}, 0, true);
    check_sum(registry, {163840, 16}, 1, true);
    check_sum(registry, {2048, 1024}, 1, true);
  }
}
