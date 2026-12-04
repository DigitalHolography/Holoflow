// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#include "curaii/cufft.hh"
#include "fresnel_cuda_graph.cuh"
#include "fresnel_diffraction/fused_f16.hh"
#include "holoflow/runtime/cooperative_fusion.hh"
#include "holoflow/runtime/detail/ptx_kernel.hh"
#include "holonp/abs.hh"
#include "holonp/concatenate.hh"
#include "holonp/conj.hh"
#include "holonp/cooperative.hh"
#include "holonp/fft.hh"
#include "holonp/fft2.hh"
#include "holonp/math_unary.hh"
#include "holonp/matmul.hh"
#include "holonp/max.hh"
#include "holonp/mean.hh"
#include "holonp/min.hh"
#include "holonp/multiply.hh"
#include "holonp/real.hh"
#include "holonp/slice.hh"
#include "holonp/square.hh"
#include "holonp/subtract.hh"
#include "holonp/sum.hh"
#include "holonp/transpose.hh"
#include "holotask/syncs/angular_spectrum.hh"
#include "holotask/syncs/conversion.hh"
#include "holotask/syncs/mean_abs.hh"
#include "holotask/syncs/pca.hh"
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

using holoflow::runtime::detail::compile_map;
using Module = holoflow::runtime::detail::PtxKernel;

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

// The host fixtures run the same discovery, selection and factories as the compiler.
static const core::Registry &host_registry() {
  static const auto registry = [] {
    auto r = std::make_unique<core::Registry>();
    r->register_sync("FFT2", std::make_unique<holonp::FFT2Factory>());
    r->register_sync("Conversion", std::make_unique<ht::ConversionFactory>());
    r->register_sync("Multiply", std::make_unique<holonp::MultiplyFactory>());
    r->register_sync("FFT", std::make_unique<holonp::FFTFactory>());
    r->register_sync("Sum", std::make_unique<holonp::SumFactory>());
    r->register_sync("Mean", std::make_unique<holonp::MeanFactory>());
    r->register_sync("Real", std::make_unique<holonp::RealFactory>());
    r->register_sync("Conj", std::make_unique<holonp::ConjFactory>());
    r->register_sync("Subtract", std::make_unique<holonp::SubtractFactory>());
    r->register_sync("Slice", std::make_unique<holonp::SliceFactory>());
    r->register_sync("Concatenate", std::make_unique<holonp::ConcatenateFactory>());
    r->register_sync("Transpose", std::make_unique<holonp::TransposeFactory>());
    r->register_sync("Matmul", std::make_unique<holonp::MatmulFactory>());
    r->register_sync("Abs", std::make_unique<holonp::AbsFactory>());
    r->register_sync("Sqrt", std::make_unique<holonp::SqrtFactory>());
    r->register_sync("Square", std::make_unique<holonp::SquareFactory>());
    r->register_sync("CooperativeFusion", std::make_unique<holonp::fusion::Factory>(*r));
    return r;
  }();
  return *registry;
}

static std::string host_offers(const std::string &fixture, const std::vector<std::string> &order) {
  namespace planner                        = holoflow::runtime::cooperative;
  auto                                   x = Json::parse(fixture);
  planner::Graph                         graph;
  std::map<std::string, planner::Vertex> ids;
  for (const auto &[name, d] : x.at("inputs").items()) {
    auto v = ids[name]          = add_vertex(graph);
    graph[v].spec.name          = name;
    graph[v].infer.output_descs = {d.get<core::TDesc>()};
  }
  for (const auto &name : order) {
    auto        v = ids[name] = add_vertex(graph);
    const auto &node          = x.at("graph").at("nodes").at(name);
    graph[v].spec             = {name, node.at("type"), node.at("params")};
    std::vector<core::TDesc> inputs;
    for (const auto &e : x.at("graph").at("edges")) {
      if (e.at("to") != name)
        continue;
      auto from = ids.at(e.at("from"));
      int  port = e.at("in"), out = e.at("out");
      if (inputs.size() <= port)
        inputs.resize(port + 1);
      inputs[port] = graph[from].infer.output_descs.at(out);
      add_edge(from, v, {.spec = {out, port}}, graph);
    }
    graph[v].infer =
        host_registry().get_sync(graph[v].spec.kind).infer(inputs, graph[v].spec.settings);
  }
  for (const auto &name : x.at("outputs")) {
    auto sink = add_vertex(graph);
    add_edge(ids.at(name), sink, {.spec = {0, 0}}, graph);
  }
  auto offers = planner::discover(graph, host_registry());
  auto chosen = planner::select(graph, offers);
  Json result = Json::array();
  for (auto &offer : offers) {
    std::vector<std::string> inputs;
    for (auto [source, port] : offer.inputs)
      inputs.push_back(graph[source].spec.name);
    result.push_back({{"recipe", offer.replacement.settings},
                      {"inputs", inputs},
                      {"rejection", offer.rejection},
                      {"selected", std::ranges::find(chosen, &offer) != chosen.end()}});
  }
  return result.dump();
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
    return map_outputs(source, inputs, shape, {type}).front();
  }

  Buffers map_outputs(const std::string &source, const Buffers &inputs,
                      const std::vector<size_t> &shape, const std::vector<std::string> &types) {
    if (types.empty())
      throw std::invalid_argument("A generated kernel needs at least one output");
    Buffers outputs;
    for (const auto &type : types)
      outputs.push_back(allocate(shape, type));
    auto module = compile_map(source);
    auto stream = stream_.get();
    steps_.push_back([this, inputs, outputs, module, stream]() {
      std::vector<void *> values;
      for (const auto &buffer : inputs)
        values.push_back(view(buffer).data());
      for (const auto &output : outputs)
        values.push_back(view(output).data());
      std::vector<void *> args;
      for (auto &value : values)
        args.push_back(&value);
      auto blocks = (outputs.front()->desc().num_elements() + 255) / 256;
      driver(cuLaunchKernel(module->kernel, static_cast<unsigned>(blocks), 1, 1, 256, 1, 1, 0,
                            stream, args.data(), nullptr));
    });
    return outputs;
  }

  std::string observed_host;
  Buffers     host(const std::string &settings, const Buffers &inputs) {
    holonp::fusion::Factory  factory(host_registry());
    auto                     recipe = Json::parse(settings);
    std::vector<core::TDesc> desc;
    for (auto &b : inputs)
      desc.push_back(b->desc());
    Buffers outputs;
    for (const auto &d : factory.infer(desc, recipe).output_descs)
      outputs.push_back(std::make_shared<core::Tensor>(d));
    std::shared_ptr<core::ISyncTask> task = factory.create(desc, recipe, {.stream = stream_.get()});
    observed_host = dynamic_cast<const holonp::fusion::ExecutionPath &>(*task).execution_path();
    if (observed_host == "fft-separate-map" || observed_host == "fft2-separate-map")
      fallback = "FFT scalar operations executed as separate maps";
    steps_.push_back([this, inputs, outputs, task]() {
      std::vector<core::TView> in;
      for (const auto &b : inputs)
        in.push_back(view(b));
      std::vector<core::TView> out;
      for (const auto &output : outputs)
        out.push_back(view(output));
      core::SyncCtx call{in, out, &cancelled_, nullptr, nullptr};
      if (task->execute(call) != core::OpResult::Ok)
        throw std::runtime_error("Host execution failed");
    });
    return outputs;
  }

  Buffer task(const std::string &kind, const std::string &settings, const Buffers &inputs) {
    std::vector<core::TDesc> desc;
    for (const auto &input : inputs)
      desc.push_back(input->desc());
    auto params = Json::parse(settings);
    // Transpose is a view in the primitive Gram graph. Preserve the actual matrix strides.
    if (kind == "MatmulTransposedRight")
      desc.at(1) = holonp::TransposeFactory{}
                       .infer(std::span(&desc.at(1), 1), {{"axes", {0, 2, 1}}})
                       .output_descs.at(0);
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
        if (kind == "FresnelDiffraction")
          build(ht::FresnelDiffractionFactory{});
        else if (kind == "AngularSpectrum")
          build(ht::AngularSpectrumFactory{});
        else if (kind == "MeanAbs")
          build(ht::MeanAbsFactory{});
        else if (kind == "MatmulTransposedRight")
          build(holonp::MatmulFactory{});
        else if (kind == "FusedMatmul")
          build(ht::FusedMatmulFactory{});
        else if (kind == "Conj")
          build(holonp::ConjFactory{});
        else if (kind == "Subtract")
          build(holonp::SubtractFactory{});
        else if (kind == "Conversion")
          build(host_registry().get_sync(kind));
        else if (kind == "FFT")
          build(holonp::FFTFactory{});
        else if (kind == "FFT2")
          build(holonp::FFT2Factory{});
        else if (kind == "Multiply")
          build(holonp::MultiplyFactory{});
        else if (kind == "Min")
          build(holonp::MinFactory{});
        else if (kind == "Max")
          build(holonp::MaxFactory{});
        else if (kind == "Sum" || kind == "Sqrt")
          build(host_registry().get_sync(kind));
        else if (kind == "Mean")
          build(holonp::MeanFactory{});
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
    steps_.push_back([this, inputs, output, task, desc]() {
      std::vector<core::TView> in;
      for (auto &input : inputs) {
        in.push_back(view(input));
        in.back().desc = desc[in.size() - 1];
      }
      std::array    out{view(output)};
      core::SyncCtx call{in, out, &cancelled_, nullptr, nullptr};
      if (task->execute(call) != core::OpResult::Ok)
        throw std::runtime_error("Task execution failed");
    });
    return output;
  }

  Buffer pack(Buffer source, const std::vector<std::pair<size_t, size_t>> &ranges, size_t axis) {
    std::vector<core::TView> views;
    std::vector<core::TDesc> descriptors;
    for (auto [first, last] : ranges) {
      auto view = source->view();
      if (first >= last || last > view.desc.shape.at(axis))
        throw std::invalid_argument("Invalid band");
      view.desc.offset += first * view.desc.strides.at(axis);
      view.desc.shape[axis] = last - first;
      views.push_back(view);
      descriptors.push_back(view.desc);
    }
    holonp::ConcatenateFactory factory;
    Json                       settings = {{"axis", axis}};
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
  m.def("host_offers", &host_offers);
  py::class_<Program>(m, "Program")
      .def(py::init<>())
      .def("task", &Program::task)
      .def("host", &Program::host)
      .def_readonly("observed_host", &Program::observed_host)
      .def("map", &Program::map)
      .def("map_outputs", &Program::map_outputs)
      .def("pack", &Program::pack, py::arg("source"), py::arg("ranges"), py::arg("axis") = 0)
      .def("prepare", &Program::prepare)
      .def("prepare_ring", &Program::prepare_ring)
      .def("sample_mode", &Program::sample_mode)
      .def("sample", &Program::sample)
      .def_readonly("fallback", &Program::fallback);
}
