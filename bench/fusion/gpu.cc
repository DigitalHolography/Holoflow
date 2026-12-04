// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#include "curaii/cufft.hh"
#include "curaii/nvrtc.hh"
#include "fresnel_cuda_graph.cuh"
#include "fresnel_diffraction/fused_f16.hh"
#include "holonp/abs.hh"
#include "holonp/concatenate.hh"
#include "holonp/fft.hh"
#include "holonp/fft2.hh"
#include "holonp/multiply.hh"
#include "holonp/real.hh"
#include "holonp/square.hh"
#include <cuda.h>
#include <cufft.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <spdlog/sinks/ostream_sink.h>
#include <spdlog/spdlog.h>
#include <sstream>

namespace py   = pybind11;
namespace core = holoflow::core;
namespace ht   = holotask::syncs;
using Buffer   = std::shared_ptr<core::Tensor>;
using Buffers  = std::vector<Buffer>;
using Json     = nlohmann::json;

static void driver(CUresult status) {
  if (status != CUDA_SUCCESS) {
    const char *message = nullptr;
    cuGetErrorString(status, &message);
    throw std::runtime_error(message ? message : "CUDA driver failure");
  }
}

struct Module {
  CUmodule   handle{};
  CUfunction kernel{};
  ~Module() {
    if (handle)
      cuModuleUnload(handle);
  }
};

static std::shared_ptr<Module> compile_map(const std::string &source) {
  int            device{};
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  static std::map<std::pair<int, std::string>, std::weak_ptr<Module>> cache;
  std::erase_if(cache, [](const auto &entry) { return entry.second.expired(); });
  auto &slot = cache[{device, source}];
  if (auto module = slot.lock())
    return module;
  curaii::NvrtcProgram program(source.c_str(), "fusion_map.cu", 0, nullptr, nullptr);
  const char          *root = std::getenv("CUDA_PATH");
  if (!root)
    throw std::runtime_error("Set CUDA_PATH to the CUDA toolkit directory");
  std::string include = std::string("-I") + root + "/include";
  std::string arch    = "-arch=compute_" + std::to_string(prop.major) + std::to_string(prop.minor);
  const char *options[] = {include.c_str(), arch.c_str(), "--fmad=false"};
  if (nvrtcCompileProgram(program.get(), 3, options) != NVRTC_SUCCESS) {
    size_t size{};
    NVRTC_CHECK(nvrtcGetProgramLogSize(program.get(), &size));
    std::string log(size, '\0');
    NVRTC_CHECK(nvrtcGetProgramLog(program.get(), log.data()));
    throw std::runtime_error(log);
  }
  size_t size{};
  NVRTC_CHECK(nvrtcGetPTXSize(program.get(), &size));
  std::vector<char> code(size);
  NVRTC_CHECK(nvrtcGetPTX(program.get(), code.data()));
  auto compiled = std::make_shared<Module>();
  driver(cuModuleLoadData(&compiled->handle, code.data()));
  driver(cuModuleGetFunction(&compiled->kernel, compiled->handle, "map_kernel"));
  slot = compiled;
  return compiled;
}

static Buffer allocate(const std::vector<size_t> &shape, const std::string &type) {
  return std::make_shared<core::Tensor>(
      core::TDesc(shape, Json(type).get<core::DType>(), core::MemLoc::Device));
}

static py::bytes download_bytes(const void *source, size_t size) {
  auto bytes = py::reinterpret_steal<py::bytes>(PyBytes_FromStringAndSize(nullptr, size));
  if (!bytes)
    throw py::error_already_set();
  CUDA_CHECK(cudaMemcpy(PyBytes_AS_STRING(bytes.ptr()), source, size, cudaMemcpyDeviceToHost));
  return bytes;
}

#include "cache_study.hh"

using Graph = ht::detail::FresnelCudaGraph;
using Rings = std::vector<std::shared_ptr<Ring>>;

// Device timestamps and workload nodes travel in one graph submission.
// External CUDA event nodes can include host scheduling gaps on WDDM.
struct TimedGraph {
  bool  evicted;
  Graph graph;
  TimedGraph(cudaStream_t stream, GraphTimer &timer, size_t index, CacheSweep *sweep,
             const std::function<void()> &enqueue)
      : evicted(sweep != nullptr), graph(stream, Graph::Addresses{}, [&] {
          if (sweep) {
            timer.record(stream, index % GraphTimer::batch, 0);
            sweep->launch(stream);
          }
          timer.record(stream, index % GraphTimer::batch, 1);
          enqueue();
          timer.record(stream, index % GraphTimer::batch, 2);
        }) {}
};
using Replays                 = std::vector<std::unique_ptr<TimedGraph>>;
constexpr size_t replay_batch = GraphTimer::batch;

static std::pair<double, double> measure(cudaStream_t stream, int count, const Replays &graphs,
                                         size_t &cursor, GraphTimer &timer) {
  if (count < 1 || graphs.empty())
    throw std::invalid_argument("Positive sample count and prepared graphs required");
  double work = 0, eviction = 0;
  while (count > 0) {
    auto n = std::min({size_t(count), graphs.size() - cursor, replay_batch});
    for (size_t i = 0; i < n; ++i)
      graphs[(cursor + i) % graphs.size()]->graph.launch(stream);
    timer.collect(stream);
    for (size_t i = 0; i < n; ++i) {
      auto &timed = *graphs[cursor];
      auto  ticks = timer.host[cursor % replay_batch];
      work += (ticks[2] - ticks[1]) * 1e-6;
      if (timed.evicted)
        eviction += (ticks[1] - ticks[0]) * 1e-6;
      cursor = (cursor + 1) % graphs.size();
    }
    count -= static_cast<int>(n);
  }
  return {work, eviction};
}

class Program {
  curaii::CudaStream                            stream_{cudaStreamNonBlocking};
  std::vector<std::function<void()>>            steps_;
  std::unique_ptr<ht::detail::FresnelCudaGraph> graph_;
  std::atomic<bool>                             cancelled_{false};
  Rings                                         rings_;
  GraphTimer                                    timer_;
  std::map<const core::Tensor *, core::Storage> bindings_;
  Replays                                       ring_graphs_, same_graphs_, evicted_graphs_;
  std::shared_ptr<CacheSweep>                   sweep_;
  size_t                                        cursor_ = 0;

  core::TView view(const Buffer &buffer) {
    auto v = buffer->view();
    if (auto it = bindings_.find(buffer.get()); it != bindings_.end())
      v.storage = &it->second;
    return v;
  }

  std::unique_ptr<Graph> capture() {
    return std::make_unique<Graph>(stream_.get(), Graph::Addresses{}, [&] {
      for (auto &enqueue : steps_)
        enqueue();
    });
  }

public:
  std::string fallback;
  Buffer map(const std::string &source, const Buffers &inputs, const std::vector<size_t> &shape,
             const std::string &type) {
    auto output = allocate(shape, type);
    auto module = compile_map(source);
    auto stream = stream_.get();
    steps_.push_back([this, inputs, output, module, stream]() {
      std::vector<void *> values;
      for (const auto &buffer : inputs)
        values.push_back(view(buffer).data());
      values.push_back(view(output).data());
      std::vector<void *> args;
      for (auto &value : values)
        args.push_back(&value);
      auto blocks = (output->desc().num_elements() + 255) / 256;
      driver(cuLaunchKernel(module->kernel, static_cast<unsigned>(blocks), 1, 1, 256, 1, 1, 0,
                            stream, args.data(), nullptr));
    });
    return output;
  }

  Buffer task(const std::string &kind, const std::string &settings, const Buffers &inputs) {
    std::vector<core::TDesc> desc;
    for (const auto &input : inputs)
      desc.push_back(input->desc());
    auto                             params = Json::parse(settings);
    core::SyncCreateCtx              ctx{.stream = stream_.get()};
    Buffer                           output;
    std::shared_ptr<core::ISyncTask> task;
    // The production FFT factories report callback fallback during plan creation.
    std::ostringstream diagnostics;
    auto               logger = spdlog::default_logger();
    auto               sink   = std::make_shared<spdlog::sinks::ostream_sink_mt>(diagnostics);
    logger->sinks().push_back(sink);
    try {
      if (kind == "FresnelCallback" || kind == "FresnelDx") {
        ht::FresnelDiffractionSettings config{.lambda           = 1,
                                              .dx               = 1,
                                              .dy               = 1,
                                              .z                = 1,
                                              .output_magnitude = true,
                                              .use_fused_f16    = kind == "FresnelDx"};
        if (config.use_fused_f16 && !ht::supports_fused_f16_fresnel(desc.at(0), config))
          throw std::invalid_argument("cuFFTDx descriptor or GPU architecture unsupported");
        auto load  = holonp::MultiplyFactory{}.fft_fusion().device_source;
        auto store = holonp::AbsFactory{}.fft_fusion().device_source;
        task   = ht::FresnelDiffractionFactory{}.create_with_lens(desc, config, ctx, load, store);
        output = allocate(desc.at(0).shape, "F32");
      } else {
        const auto build = [&](const core::ISyncTaskFactory &factory) {
          output = std::make_shared<core::Tensor>(factory.infer(desc, params).output_descs.at(0));
          task   = factory.create(desc, params, ctx);
        };
        if (kind == "FFT")
          build(holonp::FFTFactory{});
        else if (kind == "FFT2")
          build(holonp::FFT2Factory{});
        else if (kind == "Multiply")
          build(holonp::MultiplyFactory{});
        else if (kind == "Abs")
          build(holonp::AbsFactory{});
        else if (kind == "Square")
          build(holonp::SquareFactory{});
        else if (kind == "Real")
          build(holonp::RealFactory{});
        else
          throw std::invalid_argument("Unknown task: " + kind);
      }
    } catch (...) {
      logger->sinks().pop_back();
      throw;
    }
    logger->sinks().pop_back();
    auto log = diagnostics.str();
    if (log.find("using power kernel") != std::string::npos ||
        log.find("using separate kernels") != std::string::npos)
      fallback = log;
    steps_.push_back([this, inputs, output, task]() {
      std::vector<core::TView> in;
      for (auto &input : inputs)
        in.push_back(view(input));
      std::array    out{view(output)};
      core::SyncCtx call{in, out, &cancelled_, nullptr, nullptr};
      if (task->execute(call) != core::OpResult::Ok)
        throw std::runtime_error("Task execution failed");
    });
    return output;
  }

  Buffer pack(Buffer source, const std::vector<std::pair<size_t, size_t>> &ranges) {
    std::vector<core::TView> views;
    std::vector<core::TDesc> descriptors;
    for (auto [first, last] : ranges) {
      auto view = source->view();
      if (first >= last || last > view.desc.shape.at(0))
        throw std::invalid_argument("Invalid band");
      view.desc.offset += first * view.desc.strides.at(0);
      view.desc.shape[0] = last - first;
      views.push_back(view);
      descriptors.push_back(view.desc);
    }
    holonp::ConcatenateFactory factory;
    Json                       settings = {{"axis", 0}};
    auto                       output =
        std::make_shared<core::Tensor>(factory.infer(descriptors, settings).output_descs.at(0));
    std::shared_ptr<core::ISyncTask> task =
        factory.create(descriptors, settings, {.stream = stream_.get()});
    steps_.push_back([this, source, output, task, views]() mutable {
      for (auto &slice : views)
        slice.storage = view(source).storage;
      std::array    out{view(output)};
      core::SyncCtx call{views, out, &cancelled_, nullptr, nullptr};
      if (task->execute(call) != core::OpResult::Ok)
        throw std::runtime_error("Band packing failed");
    });
    return output;
  }

  void prepare() {
    CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
    graph_ = capture();
    graph_->launch(stream_.get());
    CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
  }

  void prepare_ring(const Rings &rings) {
    if (!graph_ || rings.empty() || !ring_graphs_.empty())
      throw std::invalid_argument("Expected prepared program and fresh ring bindings");
    rings_     = rings;
    auto count = rings.front()->count;
    for (auto &ring : rings)
      if (ring->count != count)
        throw std::invalid_argument("Inconsistent ring lengths");
    // Keep the event-reading batch size identical even for a two-slot ring.
    const size_t captures = count * ((replay_batch + count - 1) / count);
    for (size_t i = 0; i < captures; ++i) {
      for (auto &ring : rings) {
        auto buffer             = ring->first();
        bindings_[buffer.get()] = {core::MemLoc::Device, buffer->desc().num_bytes(),
                                   ring->address(i % count)};
      }
      ring_graphs_.push_back(timed(i, nullptr));
      ring_graphs_.back()->graph.launch(stream_.get());
    }
    ring_graphs_.front()->graph.launch(stream_.get());
    bindings_.clear();
    cursor_ = 1;
    CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
  }

  std::unique_ptr<TimedGraph> timed(size_t index, CacheSweep *sweep) {
    return std::make_unique<TimedGraph>(stream_.get(), timer_, index, sweep, [&] {
      for (auto &enqueue : steps_)
        enqueue();
    });
  }

  std::pair<double, double> sample_mode(int count, bool rotate, std::shared_ptr<CacheSweep> sweep) {
    if (!graph_ || (rotate && ring_graphs_.empty()))
      throw std::invalid_argument("Requested mode has not been prepared");
    if (rotate)
      return measure(stream_.get(), count, ring_graphs_, cursor_, timer_);
    if (sweep && sweep != sweep_) {
      evicted_graphs_.clear();
      sweep_ = sweep;
    }
    bindings_.clear();
    auto &graphs = sweep ? evicted_graphs_ : same_graphs_;
    if (graphs.empty())
      for (size_t i = 0; i < replay_batch; ++i)
        graphs.push_back(timed(i, sweep.get()));
    if (!sweep)
      graph_->launch(stream_.get());
    size_t cursor = 0;
    return measure(stream_.get(), count, graphs, cursor, timer_);
  }

  float sample(int repetitions) {
    if (!graph_ || repetitions <= 0)
      throw std::invalid_argument("Expected prepared graph and positive replay count");
    struct Event {
      cudaEvent_t value{};
      Event() { CUDA_CHECK(cudaEventCreate(&value)); }
      ~Event() { cudaEventDestroy(value); }
    } begin, end;
    CUDA_CHECK(cudaEventRecord(begin.value, stream_.get()));
    for (int i = 0; i < repetitions; ++i)
      graph_->launch(stream_.get());
    CUDA_CHECK(cudaEventRecord(end.value, stream_.get()));
    CUDA_CHECK(cudaEventSynchronize(end.value));
    float ms{};
    CUDA_CHECK(cudaEventElapsedTime(&ms, begin.value, end.value));
    return ms;
  }
};

PYBIND11_MODULE(_fusion_gpu, m) {
  py::class_<core::Tensor, Buffer>(m, "Buffer")
      .def_property_readonly("shape", [](const core::Tensor &t) { return t.desc().shape; })
      .def_property_readonly(
          "dtype", [](const core::Tensor &t) { return Json(t.desc().dtype).get<std::string>(); })
      .def("download",
           [](core::Tensor &t) { return download_bytes(t.data(), t.desc().num_bytes()); });
  m.def("upload",
        [](const std::vector<size_t> &shape, const std::string &type, const py::bytes &bytes) {
          auto buffer = allocate(shape, type);
          if (static_cast<size_t>(PyBytes_GET_SIZE(bytes.ptr())) != buffer->desc().num_bytes())
            throw std::invalid_argument("Input byte count mismatch");
          CUDA_CHECK(cudaMemcpy(buffer->data(), PyBytes_AS_STRING(bytes.ptr()),
                                buffer->desc().num_bytes(), cudaMemcpyHostToDevice));
          CUDA_CHECK(cudaDeviceSynchronize());
          return buffer;
        });
  m.def("target", []() {
    int            device{}, runtime{}, driver_version{}, fft{}, major{}, minor{};
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
    CUDA_CHECK(cudaDriverGetVersion(&driver_version));
    CUFFT_CHECK(cufftGetVersion(&fft));
    NVRTC_CHECK(nvrtcVersion(&major, &minor));
    py::dict d;
    d["gpu"]             = prop.name;
    d["l2_bytes"]        = prop.l2CacheSize;
    d["sm"]              = 10 * prop.major + prop.minor;
    d["cuda_runtime"]    = runtime;
    d["cuda_driver_api"] = driver_version;
    d["cufft"]           = fft;
    d["nvrtc"]           = py::make_tuple(major, minor);
    d["cufftdx"]         = FUSION_CUFFTDX_VERSION;
    return d;
  });
  py::class_<Ring, std::shared_ptr<Ring>>(m, "Ring")
      .def(py::init<Buffer, size_t, Buffer>(), py::arg("first"), py::arg("slots"),
           py::arg("alternate") = nullptr)
      .def("download", &Ring::download);
  py::class_<CacheSweep, std::shared_ptr<CacheSweep>>(m, "CacheSweep").def(py::init<size_t>());
  m.def("probe", [](CacheSweep &probe, CacheSweep *evict, int count) {
    curaii::CudaStream stream{cudaStreamNonBlocking};
    Replays            graphs;
    GraphTimer         timer;
    for (size_t i = 0; i < replay_batch; ++i)
      graphs.push_back(std::make_unique<TimedGraph>(stream.get(), timer, i, evict,
                                                    [&] { probe.launch(stream.get()); }));
    graphs.front()->graph.launch(stream.get());
    size_t cursor = 0;
    return measure(stream.get(), count, graphs, cursor, timer);
  });
  py::class_<Program>(m, "Program")
      .def(py::init<>())
      .def("task", &Program::task)
      .def("map", &Program::map)
      .def("pack", &Program::pack)
      .def("prepare", &Program::prepare)
      .def("prepare_ring", &Program::prepare_ring)
      .def("sample_mode", &Program::sample_mode)
      .def("sample", &Program::sample)
      .def_readonly("fallback", &Program::fallback);
}
