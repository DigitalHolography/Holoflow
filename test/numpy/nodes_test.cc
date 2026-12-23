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
#include "numpy/optimizer.hh"
#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>

namespace hc = holoflow::core;

// Each reference entry is the byte address of an element in the common source buffer.
void check_transfer(hc::Registry &registry, const std::string &kind,
                    const std::vector<hc::TDesc> &descs, const nlohmann::json &settings,
                    const std::vector<size_t> &addresses, size_t copies, size_t kernels) {
  const auto &factory = registry.get_sync(kind);
  const auto  result  = factory.infer(descs, settings);
  const auto &output  = result.output_descs.at(0);
  const bool  alias   = addresses.empty();
  if (output.dtype != descs[0].dtype ||
      (alias ? result.in_place.size() != 1 || !result.in_place[0].read_only_alias
             : !result.in_place.empty() || output.num_elements() != addresses.size()))
    throw std::runtime_error(kind + " incorrect materialization");

  curaii::CudaStream     stream(cudaStreamNonBlocking);
  auto                   s        = stream.get();
  auto                   task     = factory.create(descs, settings, {s});
  constexpr size_t       capacity = 128, guard = 16;
  hc::TDesc              backing({capacity}, hc::DType::U8, hc::MemLoc::Device);
  hc::Tensor             source(backing), destination(backing);
  std::vector<hc::TView> in;
  for (const auto &desc : descs)
    in.push_back({desc, source.view().storage});
  auto storage = *destination.view().storage;
  storage.ptr += guard;
  storage.bytes -= 2 * guard;
  std::array out{hc::TView{output, alias ? in[0].storage : &storage}};

  cudaGraph_t graph{};
  CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
  hc::CudaGraphCtx recording{in, out, s, nullptr};
  task->record_cuda_graph(recording);
  CUDA_CHECK(cudaStreamEndCapture(s, &graph));
  std::unique_ptr<CUgraph_st, decltype(&cudaGraphDestroy)> owner(graph, cudaGraphDestroy);
  size_t                                                   count{};
  CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &count));
  std::vector<cudaGraphNode_t> nodes(count);
  CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &count));
  size_t found = 0;
  for (auto node : nodes) {
    cudaGraphNodeType type;
    CUDA_CHECK(cudaGraphNodeGetType(node, &type));
    if (type == cudaGraphNodeTypeMemcpy)
      ++found;
    else if (type != cudaGraphNodeTypeKernel)
      throw std::runtime_error(kind + " unexpected CUDA Graph node");
  }
  if (found != copies || count - found != kernels)
    throw std::runtime_error(kind + " incorrect transfer path");
  if (alias)
    return;

  cudaGraphExec_t exec{};
  CUDA_CHECK(cudaGraphInstantiateWithFlags(&exec, graph, 0));
  std::unique_ptr<CUgraphExec_st, decltype(&cudaGraphExecDestroy)> executable(exec,
                                                                              cudaGraphExecDestroy);
  for (int pass = 0; pass < 3; ++pass) {
    std::array<uint8_t, capacity> input, expected, actual;
    for (size_t i = 0; i < capacity; ++i)
      input[i] = static_cast<uint8_t>(i * 37 + pass * 53);
    expected.fill(0xa5);
    const auto bytes = hc::size_of(output.dtype);
    for (size_t i = 0; i < addresses.size(); ++i)
      std::copy_n(input.data() + addresses[i], bytes, expected.data() + guard + i * bytes);
    CUDA_CHECK(cudaMemcpyAsync(source.data(), input.data(), capacity, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemsetAsync(destination.data(), 0xa5, capacity, s));
    if (pass == 0) {
      hc::SyncCtx ctx{in, out};
      if (task->execute(ctx) != hc::OpResult::Ok)
        throw std::runtime_error(kind + " failed");
    } else {
      CUDA_CHECK(cudaGraphLaunch(exec, s));
    }
    CUDA_CHECK(
        cudaMemcpyAsync(actual.data(), destination.data(), capacity, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    if (actual != expected)
      throw std::runtime_error(kind + " incorrect bytes or overwritten guards");
  }
}

void check_transfers(hc::Registry &registry) {
  using D               = hc::DType;
  constexpr auto device = hc::MemLoc::Device;
  hc::TDesc      scalar({}, D::F32, device, hc::TDesc::Strides{4}, 4);
  check_transfer(registry, "numpy.copy", {scalar}, {}, {4}, 1, 0);
  for (const auto &invalid : {
           hc::TDesc({2}, D::F32, device, hc::TDesc::Strides{-6}, 8),
           hc::TDesc({2}, D::F32, device, hc::TDesc::Strides{-4}, 6),
           hc::TDesc({2}, D::F32, device, hc::TDesc::Strides{-4}, 0),
           hc::TDesc({2, 2}, D::F32, device, hc::TDesc::Strides{-4}, 8)}) {
    try {
      (void)registry.get_sync("numpy.copy").infer({&invalid, 1}, {});
      throw std::runtime_error("invalid reversed view accepted");
    } catch (const std::invalid_argument &) {
    }
  }
  const hc::TDesc      base({3, 4}, D::F32, device, 4);
  const nlohmann::json reverse = {{"slices", {{{"step", -1}}, {{"step", -2}}}}};
  check_transfer(registry, "numpy.slice", {base}, reverse, {}, 0, 0);
  const hc::TDesc reversed({3, 2}, D::F32, device, {-16, -8}, 48);
  check_transfer(registry, "numpy.copy", {reversed}, {}, {48, 40, 32, 24, 16, 8}, 0, 1);
  check_transfer(registry, "numpy.reshape", {reversed}, {{"shape", {6}}, {"copy", false}}, {}, 0,
                 0);
  const hc::TDesc forward({1, 2}, D::F32, device, 64);
  check_transfer(registry, "numpy.concatenate", {reversed, forward}, {{"axis", 0}},
                 {48, 40, 32, 24, 16, 8, 64, 68}, 1, 1);
  // Singleton strides need not be multiples of the element size.
  hc::TDesc                 packed({1, 2, 1, 3}, D::CF32, device, {121, 24, 1, 8}, 8);
  const std::vector<size_t> complex{8, 16, 24, 32, 40, 48};
  check_transfer(registry, "numpy.copy", {packed}, {}, complex, 1, 0);
  check_transfer(registry, "numpy.reshape", {packed}, {{"shape", {3, 2}}, {"copy", true}}, complex,
                 1, 0);
  check_transfer(registry, "numpy.reshape", {packed}, {{"shape", {3, 2}}, {"copy", false}}, {}, 0,
                 0);
  hc::TDesc transposed({3, 2}, D::F32, device, {4, 12}, 4);
  check_transfer(registry, "numpy.reshape", {transposed}, {{"shape", {6}}}, {4, 16, 8, 20, 12, 24},
                 0, 1);
  hc::TDesc a({1, 2, 2}, D::U16, device, {0, 4, 2}, 2);
  hc::TDesc b({1, 1, 2}, D::U16, device, {0, 0, 4}, 24);
  hc::TDesc c({1, 1, 2}, D::U16, device, {0, 0, 2}, 48);
  check_transfer(registry, "numpy.concatenate", {a, b, c}, {{"axis", -2}},
                 {2, 4, 6, 8, 24, 28, 48, 50}, 2, 1);
  // Both sources are contiguous, but the two output subviews interleave rows.
  hc::TDesc left({2, 2}, D::U8, device, 1), right({2, 1}, D::U8, device, 10);
  check_transfer(registry, "numpy.concatenate", {left, right}, {{"axis", 1}}, {1, 2, 10, 3, 4, 11},
                 0, 2);
}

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
void check_unsunk_outputs(const hc::Registry &registry) {
  namespace hr = holoflow::runtime;
  for (size_t n : {15, 16}) {
    hc::TDesc input({n, 3, 5}, hc::DType::F32, hc::MemLoc::Device);
    hr::GraphPlan graph;
    auto source = add_vertex(graph);
    graph[source].spec = {"input", "Frame", {}};
    graph[source].infer.output_descs = {input};
    auto emit = [&](auto from, hc::NodeSpec spec) {
      auto v = add_vertex(graph);
      auto &d = graph[from].infer.output_descs.front();
      graph[v].spec = spec;
      graph[v].infer = registry.get_sync(spec.kind).infer({&d, 1}, spec.settings);
      add_edge(from, v, hr::EdgePlan{{0, 0}, d}, graph);
      return v;
    };
    auto f = emit(source, {"fft", "numpy.fft.fft", {{"axis", 0}, {"norm", "ortho"}}});
    emit(f, {"amplitude", "numpy.abs", nlohmann::json::object()});
    emit(f, {"reflected", "numpy.conj", nlohmann::json::object()});
    for (bool fusion : {false, true}) {
      auto rewritten = numpy::simplify(graph, registry, fusion);
      if (!rewritten)
        continue;
      const auto &plan = *rewritten;
      std::vector<hc::TDesc> descriptors;
      size_t leaves = 0;
      for (auto v : boost::make_iterator_range(vertices(plan))) {
        const auto &spec = plan[v];
        if (spec.name == "input") {
          descriptors.push_back(input);
          continue;
        }
        auto u = boost::source(*in_edges(v, plan).first, plan);
        auto infer = registry.get_sync(spec.kind).infer({&descriptors.at(u), 1}, spec.settings);
        descriptors.push_back(infer.output_descs.at(0));
        if (out_degree(v, plan))
          continue;
        auto dtype = spec.name == "amplitude" ? hc::DType::F32 : hc::DType::CF32;
        if (descriptors.back().shape != input.shape || descriptors.back().dtype != dtype ||
            (spec.name != "amplitude" && spec.name != "reflected"))
          throw std::runtime_error("Terminal FFT export changed during simplification");
        ++leaves;
      }
      if (leaves != 2)
        throw std::runtime_error("Terminal FFT exports disappeared");
    }
  }
}

int main(int argc, char **) {
  hc::Registry registry;
  numpy::register_nodes(registry);
  check_unsunk_outputs(registry);
  check_transfers(registry);
  check_sum(registry, {17, 63, 65}, 0, false);
  check_sum(registry, {65, 127}, 1, false);
  if (argc > 1) {
    check_sum(registry, {32, 320, 512}, 0, true);
    check_sum(registry, {64, 320, 512}, 0, true);
    check_sum(registry, {163840, 16}, 1, true);
    check_sum(registry, {2048, 1024}, 1, true);
  }
}
