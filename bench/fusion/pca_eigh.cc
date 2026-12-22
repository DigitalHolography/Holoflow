// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0

#include "../../src/numpy/eigh.hh"
#include "curaii/cuda.hh"
#include "holoflow/core/registry.hh"
#include <algorithm>
#include <array>
#include <cuda.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace eigh_study {
namespace hc    = holoflow::core;
namespace py    = pybind11;
constexpr int n = 32;

void register_tasks(hc::Registry &registry) {
  registry.register_sync("study.Xsyev", numpy::linalg::make_padded_eigh_factory());
}

// Run the very same task factories as HoloDoppler. The two output ports are both
// readable for validation, outside the CUDA event timing interval.
struct Program {
  curaii::CudaStream stream{cudaStreamNonBlocking};
  hc::TDesc          desc{{n, n}, hc::DType::F32, hc::MemLoc::Device};
  hc::Tensor         input{desc}, values{{{n}, hc::DType::F32, hc::MemLoc::Device}}, vectors{desc};
  std::array<hc::TView, 1>                                 in{input.view()};
  std::array<hc::TView, 2>                                 out{values.view(), vectors.view()};
  std::unique_ptr<hc::ISyncTask>                           task;
  std::unique_ptr<CUgraph_st, decltype(&cudaGraphDestroy)> graph{nullptr, cudaGraphDestroy};
  std::unique_ptr<CUgraphExec_st, decltype(&cudaGraphExecDestroy)> exec{nullptr,
                                                                        cudaGraphExecDestroy};
  std::string                                                      capture_error;
  std::vector<std::string>                                         kernels;

  Program(const hc::Registry &registry, const std::string &kind) {
    if (kind != "numpy.linalg.eigh" && kind != "Eigh" && kind != "study.Xsyev")
      throw std::invalid_argument("Unknown eigensolver");
    auto s = stream.get();
    task   = registry.get_sync(kind).create({&desc, 1}, {{"uplo", "L"}}, {s});
    if (kind == "numpy.linalg.eigh" && !dynamic_cast<numpy::linalg::Jacobi *>(task.get()))
      throw std::runtime_error("Expected the production Jacobi task");
    cudaGraph_t g{};
    CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    try {
      hc::CudaGraphCtx ctx{in, out, s, nullptr};
      task->record_cuda_graph(ctx);
    } catch (const std::exception &error) {
      capture_error = error.what();
    }
    const auto status = cudaStreamEndCapture(s, &g);
    graph.reset(g);
    if (status != cudaSuccess && capture_error.empty())
      capture_error = cudaGetErrorString(status);
    if (!capture_error.empty() && kind == "numpy.linalg.eigh") {
      (void)cudaGetLastError();
      return;
    }
    if (!capture_error.empty())
      throw std::runtime_error(capture_error);
    size_t count{};
    CUDA_CHECK(cudaGraphGetNodes(g, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    CUDA_CHECK(cudaGraphGetNodes(g, nodes.data(), &count));
    for (auto node : nodes) {
      cudaGraphNodeType type;
      CUDA_CHECK(cudaGraphNodeGetType(node, &type));
      if (type != cudaGraphNodeTypeKernel)
        continue;
      CUDA_KERNEL_NODE_PARAMS params{};
      const char             *name{};
      if (cuGraphKernelNodeGetParams(node, &params) == CUDA_SUCCESS &&
          cuFuncGetName(&name, params.func) == CUDA_SUCCESS)
        kernels.emplace_back(name);
    }
    if (kind == "Eigh" && std::none_of(kernels.begin(), kernels.end(), [](const auto &name) {
          return name.starts_with("pca_heev_");
        }))
      throw std::runtime_error("cuSolverDx kernel missing from captured graph");
    cudaGraphExec_t executable{};
    const auto      instantiated = cudaGraphInstantiate(&executable, g, 0);
    if (instantiated != cudaSuccess && kind == "numpy.linalg.eigh") {
      capture_error = cudaGetErrorString(instantiated);
      (void)cudaGetLastError();
      return;
    }
    CUDA_CHECK(instantiated);
    exec.reset(executable);
  }

  void launch() {
    if (exec) {
      CUDA_CHECK(cudaGraphLaunch(exec.get(), stream.get()));
    } else {
      hc::SyncCtx ctx{in, out};
      if (task->execute(ctx) != hc::OpResult::Ok)
        throw std::runtime_error("Uncaptured Jacobi failed");
    }
  }

  py::tuple solve(const py::bytes &bytes) {
    const std::string x = bytes;
    if (x.size() != desc.num_bytes())
      throw std::invalid_argument("Wrong Gram matrix size");
    auto s = stream.get();
    CUDA_CHECK(cudaMemcpyAsync(input.data(), x.data(), x.size(), cudaMemcpyHostToDevice, s));
    launch();
    launch();
    std::array<float, n>     w;
    std::array<float, n * n> v;
    CUDA_CHECK(cudaMemcpyAsync(w.data(), values.data(), sizeof(w), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(v.data(), vectors.data(), sizeof(v), cudaMemcpyDeviceToHost, s));
    int info{};
    if (auto *jacobi = dynamic_cast<numpy::linalg::Jacobi *>(task.get()))
      CUDA_CHECK(
          cudaMemcpyAsync(&info, jacobi->device_info(), sizeof(info), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    if (info != 0)
      throw std::runtime_error("Jacobi info = " + std::to_string(info));
    return py::make_tuple(py::bytes(reinterpret_cast<char *>(w.data()), sizeof(w)),
                          py::bytes(reinterpret_cast<char *>(v.data()), sizeof(v)));
  }

  std::pair<float, float> sample_mode(int count, bool rotating, py::object sweep) {
    if (rotating || !sweep.is_none() || count < 1)
      throw std::invalid_argument("Expected resident eigensolver replay");
    auto event = [] {
      cudaEvent_t e{};
      CUDA_CHECK(cudaEventCreate(&e));
      return std::unique_ptr<CUevent_st, decltype(&cudaEventDestroy)>(e, cudaEventDestroy);
    };
    auto start = event(), stop = event();
    CUDA_CHECK(cudaEventRecord(start.get(), stream.get()));
    for (int i = 0; i < count; ++i)
      launch();
    CUDA_CHECK(cudaEventRecord(stop.get(), stream.get()));
    CUDA_CHECK(cudaEventSynchronize(stop.get()));
    float ms{};
    CUDA_CHECK(cudaEventElapsedTime(&ms, start.get(), stop.get()));
    return {ms, 0.f};
  }
};

void bind(py::module_ &m, std::unique_ptr<hc::Registry> (*make_registry)(bool)) {
  py::class_<Program>(m, "_EighStudy")
      .def(py::init([make_registry](const std::string &kind) {
        static const auto registry = make_registry(false);
        return std::make_unique<Program>(*registry, kind);
      }))
      .def_readonly("kernels", &Program::kernels)
      .def_readonly("capture_error", &Program::capture_error)
      .def("solve", &Program::solve)
      .def("sample_mode", &Program::sample_mode);
}
} // namespace eigh_study
