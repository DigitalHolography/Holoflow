// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#include "curaii/cufft.hh"
#include "fresnel_cuda_graph.cuh"
#include "fresnel_diffraction/fused_f16.hh"
#include "holoflow/runtime/cooperative_fusion.hh"
#include "holoflow/runtime/detail/ptx_kernel.hh"
#include "holonp/abs.hh"
#include "holonp/add.hh"
#include "holonp/argmax.hh"
#include "holonp/argmin.hh"
#include "holonp/concatenate.hh"
#include "holonp/conj.hh"
#include "holonp/cooperative.hh"
#include "holonp/divide.hh"
#include "holonp/elementwise_minmax.hh"
#include "holonp/fft.hh"
#include "holonp/fft2.hh"
#include "holonp/math_unary.hh"
#include "holonp/matmul.hh"
#include "holonp/max.hh"
#include "holonp/mean.hh"
#include "holonp/min.hh"
#include "holonp/multiply.hh"
#include "holonp/norm.hh"
#include "holonp/real.hh"
#include "holonp/slice.hh"
#include "holonp/square.hh"
#include "holonp/std.hh"
#include "holonp/subtract.hh"
#include "holonp/sum.hh"
#include "holonp/transpose.hh"
#include "holonp/var.hh"
#include "holonp/window_ops.hh"
#include "holotask/syncs/angular_spectrum.hh"
#include "holotask/syncs/conversion.hh"
#include "holotask/syncs/mean_abs.hh"
#include "holotask/syncs/pca.hh"
#include "holotask/syncs/pct_clip.hh"
#include <cuda.h>
#include <cufft.h>
#include <optional>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <spdlog/sinks/ostream_sink.h>
#include <spdlog/spdlog.h>
#include <sstream>

void   launch_direct_contrast(const void *, void *, void *, int, int, int, int, cudaStream_t);
size_t sort_pctclip_samples(void *, size_t, const float *, float *, int, cudaStream_t);
size_t reduce_abs_max(void *, size_t, const float *, float *, size_t, bool, bool, cudaStream_t);
size_t reduce_min_max_mean(void *, size_t, const float *, float *, float *, float *, size_t,
                           cudaStream_t);
int    pctclip_tail_count(int, int, int);
void   launch_pctclip_tails(const float *, const unsigned *, float *, int, int, int, int, int,
                            cudaStream_t);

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
  auto desc = core::TDesc(shape, Json(type).get<core::DType>(), core::MemLoc::Device);
  if (shape.empty())
    desc.strides = {std::ptrdiff_t(core::size_of(desc.dtype))};
  return std::make_shared<core::Tensor>(desc);
}

static py::bytes download_bytes(const void *source, size_t size) {
  auto bytes = py::reinterpret_steal<py::bytes>(PyBytes_FromStringAndSize(nullptr, size));
  if (!bytes)
    throw py::error_already_set();
  CUDA_CHECK(cudaMemcpy(PyBytes_AS_STRING(bytes.ptr()), source, size, cudaMemcpyDeviceToHost));
  return bytes;
}

#include "bidirectional_plans.hh"
#include "compiled_region.hh"
#include "flatfield_fft.hh"
#include "fresnel_atomic.hh"
#include "fresnel_dx.hh"
#include "oct_plans.hh"
#include "cache_study.hh"
#include "min_schedules.hh"
#include "pca_chirp_dx.hh"

namespace fusion_study {
void projection_reference(const void *, const void *, void *, int, cudaStream_t);
}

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

// Fault injection for the tile fallback test. Inference and primitive execution
// stay identical to Square. Only the optional generated scalar is unavailable.
class UncompilableSquare final : public holonp::SquareFactory {
public:
  Pointwise pointwise(std::span<const core::TDesc> inputs, const Json &settings) const override {
    auto scalar = holonp::SquareFactory::pointwise(inputs, settings);
    if (scalar)
      scalar->device_source = "\n#error intentional tile setup failure\n";
    return scalar;
  }
};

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
    r->register_sync("Min", std::make_unique<holonp::MinFactory>());
    r->register_sync("Argmin", std::make_unique<holonp::ArgminFactory>());
    r->register_sync("Argmax", std::make_unique<holonp::ArgmaxFactory>());
    r->register_sync("Norm", std::make_unique<holonp::NormFactory>());
    r->register_sync("Std", std::make_unique<holonp::StdFactory>());
    r->register_sync("Var", std::make_unique<holonp::VarFactory>());
    r->register_sync("Max", std::make_unique<holonp::MaxFactory>());
    r->register_sync("PctClip", std::make_unique<ht::PctClipFactory>());
    r->register_sync("Real", std::make_unique<holonp::RealFactory>());
    r->register_sync("Conj", std::make_unique<holonp::ConjFactory>());
    r->register_sync("Subtract", std::make_unique<holonp::SubtractFactory>());
    r->register_sync("Correlate1d", std::make_unique<holonp::Correlate1dFactory>());
    r->register_sync("Add", std::make_unique<holonp::AddFactory>());
    r->register_sync("Divide", numpy::detail::decision_input<holonp::DivideFactory, 1>());
    r->register_sync("Maximum", std::make_unique<holonp::MaximumFactory>());
    r->register_sync("Slice", std::make_unique<holonp::SliceFactory>());
    r->register_sync("Concatenate", std::make_unique<holonp::ConcatenateFactory>());
    r->register_sync("Transpose", std::make_unique<holonp::TransposeFactory>());
    r->register_sync("Matmul", std::make_unique<holonp::MatmulFactory>());
    r->register_sync("Abs", std::make_unique<holonp::AbsFactory>());
    r->register_sync("Sqrt", std::make_unique<holonp::SqrtFactory>());
    r->register_sync("Square", std::make_unique<holonp::SquareFactory>());
    r->register_sync("UncompilableSquare", std::make_unique<UncompilableSquare>());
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
  size_t kernel_count() {
    size_t count = 0;
    Graph  probe(stream_.get(), Graph::Addresses{}, [&] {
      for (auto &step : steps_)
        step();
      cudaStreamCaptureStatus status;
      cudaGraph_t             graph{};
      CUDA_CHECK(cudaStreamGetCaptureInfo(stream_.get(), &status, nullptr, &graph));
      size_t n{};
      CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &n));
      std::vector<cudaGraphNode_t> nodes(n);
      CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &n));
      for (auto node : nodes) {
        cudaGraphNodeType type;
        CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        count += type == cudaGraphNodeTypeKernel;
      }
    });
    return count;
  }

  std::pair<Buffer, std::string> bidirectional(const Buffer &input, const Buffer &lens,
                                               const std::string &front, int method, int maps) {
    using namespace fusion_study::doppler;
    const bool   raw = !front.empty(), full = method == 0;
    const size_t depth = full ? 32 : 17;
    if (!input || !lens || lens->desc().dtype != core::DType::CF32 ||
        lens->desc().shape != std::vector<size_t>{H, W} ||
        input->desc().dtype != (raw ? core::DType::U8 : core::DType::CF32) ||
        input->desc().shape != std::vector<size_t>{raw ? 32 : depth, H, W} ||
        (raw && full != (front == "c2c")) || (maps != 3 && maps != 4 && !(raw && maps == 0)))
      throw std::invalid_argument("Invalid Doppler input, method or map count");
    Json   info;
    Buffer spectrum = input;
    if (raw) {
      auto launch = temporal(front, stream_.get(), info);
      spectrum    = allocate({depth, H, W}, "CF32");
      steps_.push_back(
          [this, launch, input, spectrum] { launch(view(input).data(), view(spectrum).data()); });
    }
    if (!maps)
      return {spectrum, info.dump()};
    auto output = allocate({size_t(maps), H, W}, "F32");
    auto launch = method < 6 ? spatial(lens, method, maps, stream_.get(), info)
                             : specialized(lens, method - 6, maps, stream_.get(), info);
    steps_.push_back(
        [this, launch, spectrum, output] { launch(view(spectrum).data(), view(output).data()); });
    return {output, info.dump()};
  }

  std::pair<Buffer, std::string> oct_r2c(const Buffer &input, const Buffer &lens,
                                         const std::string &scope, bool paired,
                                         const std::string &cuts) {
    using namespace fusion_study::oct;
    const bool raw = scope != "spatial", temporal_only = scope == "temporal";
    if (!steps_.empty() || graph_ || !input || !lens ||
        (!temporal_only && raw && scope != "complete") || (temporal_only && !cuts.empty()) ||
        lens->desc().dtype != core::DType::CF32 ||
        lens->desc().shape != std::vector<size_t>{N, N} ||
        input->desc().dtype != (raw ? core::DType::U8 : core::DType::CF32) ||
        input->desc().shape != std::vector<size_t>{size_t(raw ? N : K), N, N})
      throw std::invalid_argument("Invalid OCT program, scope or input");
    auto volume = temporal_only ? allocate({K, N, N}, "CF32") : allocate({N, N, N}, "F32");
    auto output = volume;
    Json info;
    // Compile the same cut graph as the baseline first, so all plans bind
    // to the compiler's stream before the reconstruction step is inserted.
    if (!cuts.empty()) {
      auto [packed, evidence] = compiled_region(volume, cuts, true);
      output                  = packed;
      info["cuts"]            = Json::parse(evidence);
    }
    auto launch = fusion_study::oct::prepare(lens, raw, temporal_only, paired, stream_.get(), info);
    steps_.insert(steps_.begin(), [this, input, lens, volume, launch] {
      if (view(lens).data() != lens->data())
        throw std::logic_error("The OCT transfer is fixed at plan creation");
      launch(view(input).data(), view(volume).data());
    });
    return {output, info.dump()};
  }

  Buffer pca_chirp(const Buffer &x, const Buffer &basis, const Buffer &qx, const Buffer &qy,
                   int strategy, int retained = 16, int start = 0, bool magnitude = false) {
    const bool project = strategy != 2;
    if (!x || !qx || !qy || x->desc().rank() != 4 || project != bool(basis))
      throw std::invalid_argument("PCA chirp requires rank-four input and chirps, plus basis for U8");
    const auto &s = x->desc().shape;
    if (!s[0] || !s[2] || !s[3] || s[0] > INT_MAX / 32 / s[2] / s[3] ||
        s[1] != (project ? 32u : size_t(retained)) ||
        x->desc().dtype != (project ? core::DType::U8 : core::DType::F32) ||
        (project && (basis->desc().dtype != core::DType::F32 ||
                     basis->desc().shape != std::vector<size_t>{s[0], 32, 32})) ||
        qx->desc().dtype != core::DType::CF32 || qx->desc().shape != std::vector<size_t>{s[3]} ||
        qy->desc().dtype != core::DType::CF32 || qy->desc().shape != std::vector<size_t>{s[2]})
      throw std::invalid_argument("Expected U8 X and F32 basis or F32 planes, CF32 Qx[W], Qy[H]");
    auto launch = fusion_study::make_pca_chirp(int(s[0]), int(s[2]), int(s[3]), strategy,
                                              stream_.get(), retained, start, magnitude);
    auto tmp = allocate({s[0], size_t(retained), s[2], s[3]}, "CF32");
    auto out = allocate({s[0], size_t(retained), s[2], s[3]}, magnitude ? "F32" : "CF32");
    steps_.push_back([this, x, basis, qx, qy, tmp, out, launch] {
      launch(view(x).data(), basis ? reinterpret_cast<const float *>(view(basis).data()) : nullptr,
             reinterpret_cast<const float2 *>(view(qx).data()),
             reinterpret_cast<const float2 *>(view(qy).data()),
             reinterpret_cast<float2 *>(view(tmp).data()), view(out).data());
    });
    return out;
  }

  Buffer projection_reference(const Buffer &field, const Buffer &basis) {
    const auto &a = field->desc(), &b = basis->desc();
    if (a.rank() != 2 || a.shape[0] != 32 || !a.shape[1] || a.shape[1] > INT_MAX / 32 ||
        b.shape != std::vector<size_t>{32, 32} || a.dtype != core::DType::CF32 ||
        b.dtype != a.dtype)
      throw std::invalid_argument("Expected complex64 projection inputs (32, rows) and (32, 32)");
    auto output = allocate({a.shape[1]}, "F32");
    steps_.push_back([this, field, basis, output, rows = int(a.shape[1])] {
      fusion_study::projection_reference(view(field).data(), view(basis).data(),
                                         view(output).data(), rows, stream_.get());
    });
    return output;
  }

  std::pair<Buffer, std::string> compiled_region(const Buffer &input, const std::string &stages,
                                                 bool cooperative) {
    return compiled_graph({{"input", input}}, stages, cooperative, {});
  }
  std::pair<Buffer, std::string> compiled_graph(const std::map<std::string, Buffer> &inputs,
                                                const std::string &stages, bool cooperative,
                                                const std::set<std::string> &constants) {
    auto [outputs, details] =
        compiled_outputs(inputs, stages, std::nullopt, cooperative, cooperative, constants, false);
    return {outputs.at(0), std::move(details)};
  }
  std::pair<Buffers, std::string> compiled_outputs(
      const std::map<std::string, Buffer> &inputs, const std::string &stages,
      std::optional<fusion_study::Exports> exports, bool algebra, bool cooperative,
      const std::set<std::string> &constants, bool joint) {
    if (!steps_.empty() || graph_)
      throw std::logic_error("Compiled region requires a fresh program");
    std::map<std::string, core::TDesc> descs;
    std::map<const core::Tensor *, bool> bindings;
    for (const auto &[name, buffer] : inputs) {
      // The single-output API permits one read-only argument under two names.
      // A mutable replay must never overwrite a compiled constant, though.
      auto [same, fresh] = bindings.emplace(buffer.get(), constants.contains(name));
      if (!buffer || (!fresh && (exports || same->second != constants.contains(name))))
        throw std::invalid_argument("Expected distinct resident buffers. Reuse an input name instead");
      descs.emplace(name, buffer->desc());
    }
    auto region = std::make_shared<fusion_study::CompiledRegion>(
        descs, Json::parse(stages), std::move(exports), algebra, cooperative, constants, joint);
    stream_ = region->take_stream();
    Buffers outputs;
    for (auto tid : region->outputs())
      outputs.push_back(std::make_shared<core::Tensor>(region->desc(tid)));
    steps_.push_back([this, region, inputs, outputs] {
      std::map<std::string, core::TView> views;
      for (const auto &[name, buffer] : inputs)
        views.emplace(name, view(buffer));
      std::vector<core::TView> slots;
      for (const auto &output : outputs)
        slots.push_back(view(output));
      region->enqueue(views, slots, cancelled_);
    });
    return {std::move(outputs), region->evidence.dump()};
  }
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
    map_into(source, inputs, outputs, outputs.front()->desc().num_elements());
    return outputs;
  }

  void map_into(const std::string &source, const Buffers &inputs, const Buffers &outputs,
                size_t count) {
    if (outputs.empty() || !count)
      throw std::invalid_argument("A generated kernel needs work and output storage");
    auto module = compile_map(source);
    auto stream = stream_.get();
    steps_.push_back([this, inputs, outputs, module, stream, count]() {
      std::vector<void *> values;
      for (const auto &buffer : inputs)
        values.push_back(view(buffer).data());
      for (const auto &output : outputs)
        values.push_back(view(output).data());
      std::vector<void *> args;
      for (auto &value : values)
        args.push_back(&value);
      auto blocks = (count + 255) / 256;
      driver(cuLaunchKernel(module->kernel, static_cast<unsigned>(blocks), 1, 1, 256, 1, 1, 0,
                            stream, args.data(), nullptr));
    });
  }

  Buffer flatfield_fft(const Buffer &image, const Buffer &padded, const Buffer &response) {
    const auto &s = image->desc().shape, &p = padded->desc().shape;
    if (s.size() != 2 || p.size() != 2 || !s[0] || !s[1] || p[0] < s[0] || p[1] < s[1] ||
        padded->desc().num_elements() > INT_MAX || image->desc().dtype != core::DType::F32 ||
        padded->desc().dtype != core::DType::F32 || response->desc().dtype != core::DType::F32 ||
        response->desc().shape != std::vector<size_t>{p[0], p[1] / 2 + 1})
      throw std::invalid_argument("Expected FP32 image, padded plane and matching R2C response");
    auto output   = allocate(s, "F32");
    auto spectrum = allocate(response->desc().shape, "CF32");
    auto nominal  = allocate(p, "F32");
    // Bind the rotating graph's actual addresses on device before each replay.
    auto io = map(R"(extern "C" __global__ void map_kernel(float *in, float *out, float **io) {
      if (threadIdx.x == 0) { io[0] = in; io[1] = out; }
    })",
                  {image, output}, {2}, "CF32");
    auto forward = std::make_shared<curaii::CufftHandle>();
    CUFFT_CHECK(cufftSetStream(forward->get(), stream_.get()));
    size_t work{};
    CUFFT_CHECK(cufftMakePlan2d(forward->get(), int(p[0]), int(p[1]), CUFFT_R2C, &work));
    auto inverse = fusion_study::flatfield_inverse_plan(
        int(s[0]), int(s[1]), int(p[0]), int(p[1]), response->data(), io->data(), stream_.get());
    steps_.push_back([this, padded, response, io, forward, inverse, spectrum, nominal] {
      if (view(response).data() != response->data())
        throw std::invalid_argument("The Gaussian spectrum must stay resident");
      auto *freq = reinterpret_cast<cufftComplex *>(spectrum->data());
      CUFFT_CHECK(
          cufftExecR2C(forward->get(), reinterpret_cast<float *>(view(padded).data()), freq));
      CUFFT_CHECK(cufftExecC2R(inverse->get(), freq, reinterpret_cast<float *>(nominal->data())));
    });
    return output;
  }

  Buffer fresnel_mean(const Buffer &field, const Buffer &lens, int strategy) {
    const auto &d = field->desc();
    const auto &l = lens->desc();
    if (d.rank() != 3 || (d.dtype != core::DType::CF32 && d.dtype != core::DType::F32) ||
        l.dtype != core::DType::CF32 || l.shape != std::vector<size_t>{d.shape[1], d.shape[2]} ||
        !d.num_elements() || d.num_elements() > INT_MAX)
      throw std::invalid_argument(
          "Expected a float32 or complex64 volume and matching complex64 spatial lens");
    const bool real_field = d.dtype == core::DType::F32;
    if (strategy < 2 || strategy > 5)
      throw std::invalid_argument("Expected a Fresnel study strategy S2 through S5");
    const auto &s      = d.shape;
    auto        output = allocate({1, s[1], s[2]}, "F32");
    if (strategy == 2) {
      auto sums    = allocate(output->desc().shape, "F32");
      auto nominal = allocate(s, "CF32");
      int  pixels = int(s[1] * s[2]), depth = int(s[0]);
      auto plan = fusion_study::atomic_fresnel_plan(depth, int(s[1]), int(s[2]), real_field,
                                                    lens->data(), sums->data(), stream_.get());
      steps_.push_back([this, field, lens, plan, sums, nominal, output, pixels, depth] {
        if (view(lens).data() != lens->data())
          throw std::invalid_argument("The atomic callback requires a resident lens");
        CUDA_CHECK(cudaMemsetAsync(sums->data(), 0, pixels * sizeof(float), stream_.get()));
        CUFFT_CHECK(cufftExecC2C(plan->get(), reinterpret_cast<cufftComplex *>(view(field).data()),
                                 reinterpret_cast<cufftComplex *>(nominal->data()), CUFFT_FORWARD));
        fusion_study::normalize_fresnel_sum(reinterpret_cast<const float *>(sums->data()),
                                            reinterpret_cast<float *>(view(output).data()), pixels,
                                            depth, stream_.get());
      });
      return output;
    }
    auto launch = fusion_study::make_fresnel_mean_launch(int(s[0]), int(s[1]), int(s[2]), strategy,
                                                         real_field, stream_.get());
    auto rows   = allocate(s, "CF32");
    auto groups = 1 + (s[0] - 1) / fusion_study::fresnel_group_size(int(s[0]), strategy);
    auto partials = groups == 1 ? output : allocate({groups, s[1], s[2]}, "F32");
    steps_.push_back([this, field, lens, rows, partials, output, launch] {
      launch(view(field).data(), view(lens).data(), rows->data(), partials->data(),
             view(output).data());
    });
    return output;
  }
  Buffer direct_contrast(const Buffer &input, int window) {
    auto &d = input->desc();
    if (d.rank() != 3 || d.dtype != core::DType::U8 || window < 1 || window % 2 == 0)
      throw std::invalid_argument("Direct contrast needs a U8 frame group and an odd window");
    auto sums   = allocate(d.shape, "CF32");
    auto output = allocate({d.shape[1], d.shape[2]}, "F32");
    steps_.push_back([this, input, sums, output, window] {
      const auto &s = input->desc().shape;
      launch_direct_contrast(view(input).data(), view(sums).data(), view(output).data(),
                             static_cast<int>(s[2]), static_cast<int>(s[1]), static_cast<int>(s[0]),
                             window, stream_.get());
      CUDA_CHECK(cudaGetLastError());
    });
    return output;
  }

  std::string observed_host;
  std::pair<Buffer, std::optional<size_t>>
  min_schedule(const Buffer &backing, std::vector<size_t> shape, std::vector<size_t> strides,
               size_t offset, std::vector<int> axes, bool keep, const std::string &name,
               const std::string &operation, const std::string &settings) {
    using namespace min_study;
    auto dtype    = backing->desc().dtype;
    auto item     = core::size_of(dtype);
    auto capacity = backing->desc().num_bytes();
    if (shape.empty() || shape.size() > 3 || strides.size() != shape.size() || offset % item ||
        offset >= capacity || capacity / item > INT_MAX / 2)
      throw std::invalid_argument("Invalid Min study view");
    core::TDesc desc(shape, dtype, core::MemLoc::Device, {strides.begin(), strides.end()}, offset);
    std::vector<bool> reduced(shape.size(), axes.empty());
    for (auto axis : axes) {
      if (axis < 0)
        axis += static_cast<int>(shape.size());
      if (axis < 0 || size_t(axis) >= shape.size() || reduced[axis])
        throw std::invalid_argument("Invalid Min study axes");
      reduced[axis] = true;
    }
    Geometry g;
    size_t   available = capacity - offset - item;
    for (int d = static_cast<int>(shape.size()) - 1; d >= 0; --d) {
      if (!shape[d] || !strides[d] || strides[d] % item || shape[d] - 1 > available / strides[d] ||
          shape[d] > INT_MAX / 2 / g.outputs / g.length || strides[d] / item > INT_MAX / 2)
        throw std::invalid_argument("Min study view exceeds backing or index range");
      available -= (shape[d] - 1) * strides[d];
      auto &map    = reduced[d] ? g.reduced : g.output;
      auto &count  = reduced[d] ? g.length : g.outputs;
      int   stride = static_cast<int>(strides[d] / item);
      if (shape[d] == 1)
        continue;
      count *= static_cast<int>(shape[d]);
      if (map.rank && int64_t(map.extent[map.rank - 1]) * map.stride[map.rank - 1] == stride)
        map.extent[map.rank - 1] *= static_cast<int>(shape[d]);
      else {
        map.stride[map.rank]   = stride;
        map.extent[map.rank++] = static_cast<int>(shape[d]);
      }
    }
    Json params        = Json::parse(settings);
    params["axis"]     = axes;
    params["keepdims"] = keep;
    auto &factory      = host_registry().get_sync(operation);
    auto  descriptors  = std::array{desc};
    auto  inferred     = factory.infer(descriptors, params).output_descs.at(0);
    auto  output       = allocate(inferred.shape, Json(inferred.dtype).get<std::string>());
    if (name == "factory") {
      std::shared_ptr<core::ISyncTask> task =
          factory.create(descriptors, params, {.stream = stream_.get()});
      steps_.push_back([this, backing, output, task, desc] {
        std::array in{view(backing)}, out{view(output)};
        in[0].desc = desc;
        core::SyncCtx call{in, out, &cancelled_, nullptr, nullptr};
        if (task->execute(call) != core::OpResult::Ok)
          throw std::runtime_error("Reduction factory failed");
      });
      return {output, std::nullopt}; // Internal factory workspace is opaque to this harness.
    }
    if (operation != "Min")
      throw std::invalid_argument("Min-specific candidate requested for another operation");
    static const std::map<std::string, Schedule> schedules{
        {"device", Schedule::device},     {"segmented", Schedule::segmented},
        {"offsets", Schedule::offsets},   {"iterator", Schedule::iterator},
        {"adjacent", Schedule::adjacent}, {"split", Schedule::split}};
    static const std::map<core::DType, Type> types{{core::DType::U8, Type::u8},
                                                   {core::DType::U16, Type::u16},
                                                   {core::DType::F32, Type::f32},
                                                   {core::DType::CF32, Type::cf32}};
    auto                                     schedule = schedules.at(name);
    bool contiguous = g.length == 1 || (g.reduced.rank == 1 && g.reduced.stride[0] == 1);
    // A dense permutation is also valid for an order-independent global minimum.
    auto dims = std::vector<std::pair<size_t, size_t>>{};
    for (size_t d = 0; d < shape.size(); ++d)
      if (shape[d] > 1)
        dims.emplace_back(strides[d], shape[d]);
    std::ranges::sort(dims);
    size_t expected = item;
    bool   dense    = true;
    for (auto [stride, extent] : dims) {
      dense &= stride == expected;
      expected *= extent;
    }
    if ((schedule == Schedule::device && (g.outputs != 1 || !dense)) ||
        (schedule == Schedule::offsets && !contiguous) ||
        (schedule == Schedule::segmented &&
         (!contiguous ||
          (g.outputs > 1 && (g.output.rank != 1 || g.output.stride[0] != g.length)))))
      throw std::invalid_argument("Incompatible Min schedule geometry");
    auto   type    = types.at(dtype);
    size_t bytes   = run(schedule, type, g, nullptr, nullptr, nullptr, 0, stream_.get());
    auto   scratch = allocate({std::max<size_t>(bytes, 1)}, "U8");
    steps_.push_back([=, this] {
      run(schedule, type, g, view(backing).data() + offset, view(output).data(), scratch->data(),
          bytes, stream_.get());
      CUDA_CHECK(cudaGetLastError());
    });
    return {output, bytes};
  }
  Buffer pctclip_tails(const Buffer &image, const Buffer &indices, int low, int high) {
    const auto &d   = image->desc();
    const auto &idx = indices->desc();
    if (d.rank() != 3 || d.dtype != core::DType::F32 || idx.rank() != 1 ||
        idx.dtype != core::DType::U32 || !idx.shape[0] || idx.shape[0] > d.shape[1] * d.shape[2] ||
        d.num_elements() > INT_MAX / 2)
      throw std::invalid_argument("Invalid ellipse sample geometry");
    int roi = static_cast<int>(idx.shape[0]), count = static_cast<int>(d.shape[0]) * roi;
    if (low < 0 || high < low || high >= count)
      throw std::invalid_argument("Invalid display percentile ranks");
    int  lower = low + 1, upper = count - high, plane = static_cast<int>(d.shape[1] * d.shape[2]);
    auto kept = allocate({static_cast<size_t>(pctclip_tail_count(count, lower, upper))}, "F32");
    steps_.push_back([this, image, indices, kept, plane, roi, count, lower, upper] {
      launch_pctclip_tails(reinterpret_cast<const float *>(view(image).data()),
                           reinterpret_cast<const unsigned *>(view(indices).data()),
                           reinterpret_cast<float *>(view(kept).data()), plane, roi, count, lower,
                           upper, stream_.get());
    });
    return kept;
  }
  Buffer sort_samples(const Buffer &input) {
    const auto &d = input->desc();
    if (d.dtype != core::DType::F32 || d.rank() != 1 || d.shape[0] == 0 || d.shape[0] > INT_MAX)
      throw std::invalid_argument("Expected a nonempty F32 sample vector");
    const auto count   = static_cast<int>(d.shape[0]);
    auto       output  = allocate(d.shape, "F32");
    auto       bytes   = sort_pctclip_samples(nullptr, 0, nullptr, nullptr, count, stream_.get());
    auto       scratch = allocate({bytes}, "U8");
    steps_.push_back([this, input, output, scratch, bytes, count] {
      sort_pctclip_samples(scratch->data(), bytes,
                           reinterpret_cast<const float *>(view(input).data()),
                           reinterpret_cast<float *>(view(output).data()), count, stream_.get());
    });
    return output;
  }
  Buffer cub_abs_max(const Buffer &input, bool use_iterator, bool use_fmax) {
    const auto &d     = input->desc();
    const auto  count = d.num_elements();
    if (d.dtype != core::DType::F32 || !count || d.num_bytes() != count * sizeof(float))
      throw std::invalid_argument("Expected nonempty compact F32 input for abs-max");
    auto output = allocate({}, "F32");
    auto bytes =
        reduce_abs_max(nullptr, 0, nullptr, nullptr, count, use_iterator, use_fmax, stream_.get());
    auto scratch = allocate({bytes}, "U8");
    steps_.push_back([this, input, output, scratch, bytes, count, use_iterator, use_fmax] {
      reduce_abs_max(scratch->data(), bytes, reinterpret_cast<const float *>(view(input).data()),
                     reinterpret_cast<float *>(view(output).data()), count, use_iterator, use_fmax,
                     stream_.get());
    });
    return output;
  }
  Buffers cub_min_max_mean(const Buffer &input) {
    const auto &d     = input->desc();
    const auto  count = d.num_elements();
    if (d.dtype != core::DType::F32 || !count || d.num_bytes() != count * sizeof(float))
      throw std::invalid_argument("Expected nonempty compact F32 input for min-max-mean");
    Buffers outputs{allocate({}, "F32"), allocate({}, "F32"), allocate({}, "F32")};
    auto    bytes =
        reduce_min_max_mean(nullptr, 0, nullptr, nullptr, nullptr, nullptr, count, stream_.get());
    auto scratch = allocate({bytes}, "U8");
    steps_.push_back([this, input, outputs, scratch, bytes, count] {
      reduce_min_max_mean(scratch->data(), bytes,
                          reinterpret_cast<const float *>(view(input).data()),
                          reinterpret_cast<float *>(view(outputs[0]).data()),
                          reinterpret_cast<float *>(view(outputs[1]).data()),
                          reinterpret_cast<float *>(view(outputs[2]).data()), count, stream_.get());
    });
    return outputs;
  }
  Buffers host(const std::string &settings, const Buffers &inputs, int window = -1) {
    holonp::fusion::Factory  factory(host_registry());
    auto                     recipe = Json::parse(settings);
    std::vector<core::TDesc> desc;
    for (auto &b : inputs) {
      if (!b)
        throw std::invalid_argument("Missing host input");
      desc.push_back(b->desc());
    }
    if (window < -1 || (window >= 0 && desc.empty()))
      throw std::invalid_argument("Invalid host window");
    size_t window_bytes = 0;
    if (window >= 0) {
      auto &d = desc.front();
      if (d.rank() != 4 || size_t(window) >= d.shape[0] || d.mem_loc != core::MemLoc::Device ||
          d.offset || d.strides != core::TDesc(d.shape, d.dtype, d.mem_loc).strides ||
          !d.logical_bytes())
        throw std::invalid_argument("Expected a valid window in compact device input [B,K,H,W]");
      d.shape[0]   = 1;
      window_bytes = d.logical_bytes();
    }
    Buffers outputs;
    for (const auto &d : factory.infer(desc, recipe).output_descs)
      outputs.push_back(std::make_shared<core::Tensor>(d));
    std::shared_ptr<core::ISyncTask> task = factory.create(desc, recipe, {.stream = stream_.get()});
    observed_host = dynamic_cast<const holonp::fusion::ExecutionPath &>(*task).execution_path();
    if (observed_host == "tile-primitive-fallback")
      fallback = "Tile setup fell back to the original primitive tasks";
    if (observed_host == "fft-separate-map" || observed_host == "fft2-separate-map")
      fallback = "FFT scalar operations executed as separate maps";
    steps_.push_back([this, inputs, outputs, task, window, window_bytes]() {
      std::vector<core::TView> in;
      for (const auto &b : inputs)
        in.push_back(view(b));
      // Queue slots present a fresh base address after ring rebinding, with zero view offset.
      core::Storage slot{};
      if (window >= 0) {
        auto &v = in.front();
        if (!v.storage || !v.storage->ptr || size_t(window) >= v.storage->bytes / window_bytes)
          throw std::out_of_range("Host window exceeds rebound storage");
        slot = {core::MemLoc::Device, window_bytes, v.data() + size_t(window) * window_bytes};
        v.desc.shape[0] = 1;
        v.storage       = &slot;
      }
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
        if (kind == "PctClipImage") {
          // The shipping graph views one F32 plane as [1,H,W] for PctClip.
          auto s = desc.at(0).shape;
          if (s.size() != 2)
            throw std::invalid_argument("Expected a single image");
          desc[0] = core::TDesc({1, s[0], s[1]}, core::DType::F32, core::MemLoc::Device);
          build(ht::PctClipFactory{});
        } else if (kind == "FresnelDiffraction")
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
        else if (kind == "PctClip" || kind == "Conversion" || kind == "Correlate1d" ||
                 kind == "Maximum" || kind == "Divide" || kind == "Add")
          build(host_registry().get_sync(kind));
        else if (kind == "SortFlattened" || kind == "Take")
          build(holonp::ArrayOperationFactory{kind == "Take"
                                                  ? holonp::ArrayOperation::Take
                                                  : holonp::ArrayOperation::SortFlattened});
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

  // Legacy Norm allocates in execute and cannot be captured. Time eager calls for both builds.
  double eager_us(const std::shared_ptr<CacheSweep> &sweep) {
    if (sweep)
      sweep->launch(stream_.get());
    timer_.record(stream_.get(), 0, 1);
    for (auto &step : steps_)
      step();
    timer_.record(stream_.get(), 0, 2);
    timer_.collect(stream_.get());
    return (timer_.host[0][2] - timer_.host[0][1]) * 0.001;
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
  m.attr("playground_abi") = 1;
  m.attr("joint_selection_abi") = 2;
  py::class_<core::Tensor, Buffer>(m, "Buffer")
      .def("overwrite",
           [](core::Tensor &t, py::buffer source) {
             auto b = source.request();
             if (b.ndim != 1 || b.strides[0] != b.itemsize ||
                 static_cast<size_t>(b.size * b.itemsize) != t.desc().num_bytes())
               throw std::invalid_argument(
                   "Expected contiguous backing allocation of matching size");
             CUDA_CHECK(cudaMemcpy(t.data(), b.ptr, t.desc().num_bytes(), cudaMemcpyHostToDevice));
             // Pageable uploads may return after staging. Replays use nonblocking streams.
             CUDA_CHECK(cudaStreamSynchronize(nullptr));
           })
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
      .def("projection_reference", &Program::projection_reference)
      .def("pca_chirp", &Program::pca_chirp, py::arg("x"), py::arg("basis"), py::arg("qx"),
           py::arg("qy"), py::arg("strategy"), py::arg("retained") = 16, py::arg("start") = 0,
           py::arg("magnitude") = false)
      .def("compiled_region", &Program::compiled_region)
      .def("compiled_graph", &Program::compiled_graph)
      .def("compiled_outputs", &Program::compiled_outputs, py::arg("inputs"), py::arg("stages"),
           py::arg("exports"), py::arg("algebra"), py::arg("fusion"), py::arg("constants"),
           py::arg("joint") = false)
      .def("bidirectional", &Program::bidirectional)
      .def("oct_r2c", &Program::oct_r2c)
      .def("kernel_count", &Program::kernel_count)
      .def("fresnel_mean", &Program::fresnel_mean)
      .def("flatfield_fft", &Program::flatfield_fft)
      .def("direct_contrast", &Program::direct_contrast)
      .def("sort_samples", &Program::sort_samples)
      .def("cub_abs_max", &Program::cub_abs_max, py::arg("input"), py::arg("use_iterator"),
           py::arg("use_fmax") = false)
      .def("min_schedule", &Program::min_schedule, py::arg("backing"), py::arg("shape"),
           py::arg("strides"), py::arg("offset"), py::arg("axes"), py::arg("keepdims"),
           py::arg("schedule"), py::arg("operation") = "Min", py::arg("settings") = "{}")
      .def("eager_us", &Program::eager_us)
      .def("cub_min_max_mean", &Program::cub_min_max_mean)
      .def("pctclip_tails", &Program::pctclip_tails)
      .def("host", &Program::host, py::arg("settings"), py::arg("inputs"), py::arg("window") = -1)
      .def_readonly("observed_host", &Program::observed_host)
      .def("map", &Program::map)
      .def("map_outputs", &Program::map_outputs)
      .def("map_into", &Program::map_into)
      .def("pack", &Program::pack, py::arg("source"), py::arg("ranges"), py::arg("axis") = 0)
      .def("prepare", &Program::prepare)
      .def("prepare_ring", &Program::prepare_ring)
      .def("sample_mode", &Program::sample_mode)
      .def("sample", &Program::sample)
      .def_readonly("fallback", &Program::fallback);
}
