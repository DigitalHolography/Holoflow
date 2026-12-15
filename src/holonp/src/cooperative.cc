// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#include "holonp/cooperative.hh"
#include "cooperative_tiles.hh"
#include "holoflow/runtime/detail/ptx_kernel.hh"
#include "holonp/mean.hh"
#include "holonp/sum.hh"
#include <bit>
#include <numeric>

namespace holonp::fusion {
using namespace holoflow::runtime::detail;
bool compact_device(const core::TDesc &d) {
  if (d.mem_loc != core::MemLoc::Device || d.offset || !d.num_elements())
    return false;
  // Rank-zero reduction outputs carry their allocation size in the single stride slot.
  if (d.shape.empty())
    return d.strides == core::TDesc::Strides{std::ptrdiff_t(core::size_of(d.dtype))};
  return d.strides == core::TDesc(d.shape, d.dtype, d.mem_loc).strides;
}

std::string cuda_type(core::DType type) {
  switch (type) {
  case core::DType::U8:
    return "unsigned char";
  case core::DType::U16:
    return "unsigned short";
  case core::DType::CF32:
    return "cuFloatComplex";
  case core::DType::F32:
    return "float";
  case core::DType::F16:
    return "__half";
  default:
    throw std::invalid_argument("Unsupported cooperative scalar type");
  }
}

namespace {
struct Recipe {
  ScalarChain              chain;
  const Host              *host{};
  core::TDesc              anchor_input;
  nlohmann::json           settings;
  std::vector<int>         exports;
  std::vector<core::TDesc> outputs;
};

Recipe resolve(const core::Registry &registry, std::span<const core::TDesc> inputs,
               const nlohmann::json &recipe) {
  if (inputs.empty() || inputs.size() > 2)
    throw std::invalid_argument("Expected a field and at most one side operand");
  Recipe      r{.chain = {inputs.front()}, .exports = recipe.at("exports").get<std::vector<int>>()};
  const auto &stages = recipe.at("stages");
  const int   anchor = recipe.at("anchor");
  if (!stages.is_array() || stages.size() < 2 || anchor < -1 ||
      anchor >= static_cast<int>(stages.size()))
    throw std::invalid_argument("Invalid cooperative recipe");
  auto value = inputs.front();
  const Host *anchor_host =
      anchor < 0 ? nullptr
                 : dynamic_cast<const Host *>(&registry.get_sync(stages.at(anchor).at("kind")));
  if (anchor >= 0 && !anchor_host)
    throw std::invalid_argument("Anchor has no host contract");
  const auto *reduction = anchor_host && anchor_host->supports_reduction_epilogue()
                              ? dynamic_cast<const core::fusion::Reduction *>(
                                    &registry.get_sync(stages.back().at("kind")))
                              : nullptr;
  if (reduction && anchor_host->position() == Host::Position::Last
          ? value.mem_loc != core::MemLoc::Device
          : !compact_device(value))
    throw std::invalid_argument("Unsupported cooperative input layout");
  const bool two_sided = anchor_host && anchor_host->position() == Host::Position::Both;
  if (reduction ||
      (two_sided && (anchor > 0 || dynamic_cast<const core::fusion::Reduction *>(anchor_host))))
    r.chain.field = value;
  for (int i = 0; i < static_cast<int>(stages.size()); ++i) {
    const auto              &stage    = stages[i];
    const auto              &factory  = registry.get_sync(stage.at("kind"));
    const auto              &settings = stage.at("settings");
    const bool               side     = stage.contains("side_port");
    std::vector<core::TDesc> args{value};
    if (side) {
      if (inputs.size() != 2 || stage.at("side_port") != 1 || r.chain.side)
        throw std::invalid_argument("Unsupported side operand binding");
      const auto &operand = inputs[1];
      (void)cuda_type(operand.dtype);
      // A binary host validates its own second port, including view strides.
      // Only scalar load operands use the compact trailing-dimension indexing rule.
      if (i == anchor && anchor_host->position() == Host::Position::Last) {
        if (operand.mem_loc != core::MemLoc::Device)
          throw std::invalid_argument("Host operand must be on the device");
      } else if (!two_sided || i >= anchor || !compact_device(operand) ||
                 operand.rank() > value.rank() ||
                 !std::equal(operand.shape.rbegin(), operand.shape.rend(), value.shape.rbegin())) {
        throw std::invalid_argument("Expected a compact trailing field operand before the host");
      }
      args.push_back(operand);
      r.chain.side = operand;
    }
    auto inferred = factory.infer(args, settings);
    if (inferred.output_descs.size() != 1 || !compact_device(inferred.output_descs[0]))
      throw std::invalid_argument("Requires one contiguous output per primitive");
    const auto &output = inferred.output_descs[0];
    if (i == anchor) {
      r.host = anchor_host;
      if ((r.host->position() == Host::Position::First && i != 0) ||
          (r.host->position() == Host::Position::Last && i + 1 != stages.size() && !reduction))
        throw std::invalid_argument("Invalid cooperative anchor");
      r.settings     = settings;
      r.anchor_input = value;
      if (i == 0 || two_sided)
        r.chain.input = output;
    } else if (reduction && i + 1 == stages.size()) {
      if (side)
        throw std::invalid_argument("Expected a unary reduction");
      r.chain.reduction = reduction->reduction(settings);
    } else {
      auto scalar = factory.pointwise(args, settings);
      if (!scalar || output.shape != value.shape || scalar->output != output.dtype)
        throw std::invalid_argument("Missing shape-preserving scalar contribution");
      (void)cuda_type(value.dtype);
      (void)cuda_type(output.dtype);
      if (two_sided && i < anchor)
        r.chain.load.push_back({*scalar, side});
      else
        r.chain.stages.push_back(*scalar);
    }
    value = output;
    if (std::ranges::find(r.exports, i) != r.exports.end())
      r.outputs.push_back(value);
  }
  if (inputs.size() != 1 + size_t(r.chain.side.has_value()))
    throw std::invalid_argument("Unbound cooperative input");
  if ((r.chain.stages.empty() && r.chain.load.empty() && !r.chain.reduction) || r.exports.empty() ||
      r.outputs.size() != r.exports.size() || !std::ranges::is_sorted(r.exports) ||
      r.exports.back() != static_cast<int>(stages.size()) - 1)
    throw std::invalid_argument("Incomplete cooperative port mapping");
  if (r.host) {
    auto reason = r.host->decline(r.chain, r.anchor_input, r.settings, r.exports);
    if (!reason.empty())
      throw std::invalid_argument(reason);
  }
  return r;
}

class KernelTask final : public core::ISyncTask, public ExecutionPath {
public:
  KernelTask(std::string source, size_t count, cudaStream_t stream, std::string path,
             const char *entry = "map_kernel")
      : kernel_(compile_map(source, entry)), count_(count), stream_(stream),
        path_(std::move(path)) {}
  std::string_view execution_path() const override { return path_; }
  core::OpResult   execute(core::SyncCtx &ctx) override {
    launch(ctx.inputs, ctx.outputs, stream_);
    return core::OpResult::Ok;
  }
  bool supports_cuda_graph() const noexcept override { return true; }
  void record_cuda_graph(core::CudaGraphCtx &ctx) override {
    launch(ctx.inputs, ctx.outputs, ctx.stream);
  }

private:
  void launch(std::span<core::TView> inputs, std::span<core::TView> outputs, cudaStream_t stream) {
    std::vector<void *> values;
    for (auto &input : inputs)
      values.push_back(input.data());
    for (auto &out : outputs)
      values.push_back(out.data());
    std::vector<void *> args;
    for (auto &value : values)
      args.push_back(&value);
    check_driver(cuLaunchKernel(kernel_->kernel, static_cast<unsigned>((count_ + 255) / 256), 1, 1,
                                256, 1, 1, 0, stream, args.data(), nullptr));
  }
  std::shared_ptr<PtxKernel> kernel_;
  size_t                     count_;
  cudaStream_t               stream_;
  std::string                path_;
};
} // namespace

std::string scalar_definitions(const ScalarChain &chain) {
  std::string source = "#include <cuComplex.h>\n#include <cuda_fp16.h>\n";
  for (size_t i = 0; i < chain.stages.size(); ++i)
    source += std::format("namespace op{} {{ {} }}\n", i, chain.stages[i].device_source);
  return source;
}
std::string scalar_expression(const ScalarChain &chain, std::string value) {
  for (size_t i = 0; i < chain.stages.size(); ++i)
    value = std::format("op{}::{}({})", i, chain.stages[i].entry, value);
  return value;
}

// ---- Matrix product with a generated row reduction ----------------------------------------------

namespace {
class MatmulReductionHost final : public Host {
public:
  Position position() const override { return Position::Last; }
  bool     supports_reduction_epilogue() const override { return true; }

  std::string decline(const ScalarChain &chain, const core::TDesc &a,
                      const nlohmann::json &settings, std::span<const int> exports) const override {
    using core::DType;
    if (!chain.reduction || !chain.side || !chain.field || !chain.load.empty() ||
        exports.size() != 1 || exports.front() != int(chain.stages.size()) + 1)
      return "Matrix reduction requires a single final export";
    const auto &axes   = chain.reduction->axes;
    auto        sample = chain.stages.empty() ? chain.input.dtype : chain.stages.back().output;
    if (axes.size() != 1 || (axes.front() != 1 && axes.front() != -1) || sample != DType::F32)
      return "Expected a float32 row reduction";
    const auto &b = *chain.side;
    if (settings.value("math_mode", "default") != "default" || a.rank() != 2 || b.rank() != 2 ||
        (a.dtype != DType::CF32 && a.dtype != DType::F32) || b.dtype != a.dtype)
      return "Expected default precision real or complex matrices";
    const size_t size = core::size_of(a.dtype);
    if (a.has_negative_strides() || b.has_negative_strides() ||
        size_t(a.strides[0]) != size || size_t(b.strides[1]) != size || a.strides[1] % size ||
        b.strides[0] % size || a.offset % size || b.offset % size)
      return "Expected a column-major left and row-major right matrix";
    const size_t k = a.shape[1], n = b.shape[1];
    // One register accumulator per column and one shared coefficient tile per block.
    if (!k || !n || k > 64 || n > 32 || a.strides[1] / size > INT_MAX / k ||
        b.strides[0] / size > INT_MAX / k)
      return "Matrix tile exceeds register, shared memory or indexing limits";
    return {};
  }

  std::unique_ptr<core::ISyncTask> build(const ScalarChain &chain, const nlohmann::json &,
                                         std::span<const int>,
                                         const core::SyncCreateCtx &ctx) const override {
    const auto &a = *chain.field, &b = *chain.side;
    const auto  size = core::size_of(a.dtype);
    // Keep explicit FMAs even though the scalar program disables implicit contraction.
    const char *product = a.dtype == core::DType::CF32 ? R"(
      acc[j].x = fmaf(x.x, v.x, acc[j].x);
      acc[j].y = fmaf(x.y, v.x, acc[j].y);
      acc[j].x = fmaf(-x.y, v.y, acc[j].x);
      acc[j].y = fmaf(x.x, v.y, acc[j].y);)"
                                                       : "acc[j] = fmaf(x, v, acc[j]);";
    auto        source =
        scalar_definitions(chain) +
        std::format(R"(
using Element = {};
extern "C" __global__ void matmul_transform_reduce(const Element *__restrict__ a,
                                                   const Element *__restrict__ b, float *out) {{
  constexpr int rows = {}, K = {}, N = {}, lda = {}, ldb = {};
  __shared__ Element basis[K][N];
  int t = threadIdx.x, row = blockIdx.x * blockDim.x + t;
  for (int i = t; i < K * N; i += 256)
    basis[i / N][i % N] = b[(i / N) * ldb + i % N];
  __syncthreads();
  if (row >= rows) return;
  Element acc[N] = {{}};
  #pragma unroll 4
  for (int k = 0; k < K; ++k) {{
    Element x = a[k * lda + row];
    #pragma unroll
    for (int j = 0; j < N; ++j) {{
      Element v = basis[k][j];
      {}
    }}
  }}
  float sum = 0;
  #pragma unroll
  for (int j = 0; j < N; ++j)
    sum += {};
  out[row] = {};
}})",
                    cuda_type(a.dtype), a.shape[0], a.shape[1], b.shape[1], a.strides[1] / size,
                    b.strides[0] / size, product, scalar_expression(chain, "acc[j]"),
                    chain.reduction->mean ? "sum / float(N)" : "sum");
    return std::make_unique<KernelTask>(source, a.shape[0], ctx.stream,
                                        "cuda-matmul-transform-reduce", "matmul_transform_reduce");
  }
};
} // namespace

std::unique_ptr<Host> make_matmul_reduction_host() {
  return std::make_unique<MatmulReductionHost>();
}

std::unique_ptr<core::ISyncTask> make_map(const ScalarChain &chain, std::span<const int> exports,
                                          const core::SyncCreateCtx &ctx) {
  auto source = scalar_definitions(chain) + "extern \"C\" __global__ void map_kernel(const " +
                cuda_type(chain.input.dtype) + "* input";
  for (int index : exports)
    source += std::format(", {}* out{}", cuda_type(chain.stages.at(index).output), index);
  source += std::format(
      ") {{ size_t i = size_t(blockIdx.x)*blockDim.x+threadIdx.x; if(i>={}ULL) return;\n",
      chain.input.num_elements());
  std::string value = "input[i]";
  for (size_t i = 0; i < chain.stages.size(); ++i) {
    source += std::format("const auto v{} = op{}::{}({});\n", i, i, chain.stages[i].entry, value);
    value = std::format("v{}", i);
    if (std::ranges::find(exports, static_cast<int>(i)) != exports.end())
      source += std::format("out{}[i] = {};\n", i, value);
  }
  return std::make_unique<KernelTask>(source + "}", chain.input.num_elements(), ctx.stream,
                                      "cuda-map");
}

// Both the callback and its separate-map fallback use this exact element program.
std::string fft_load_function(const ScalarChain &chain) {
  std::string source = "#include <cuComplex.h>\n#include <cuda_fp16.h>\n";
  for (size_t i = 0; i < chain.load.size(); ++i)
    source += std::format("namespace pre{} {{ {} }}\n", i, chain.load[i].scalar.device_source);
  source +=
      "__device__ cuFloatComplex load_value(const void *field, const void *side, size_t i) {\n";
  std::string value =
      std::format("static_cast<const {}*>(field)[i]", cuda_type(chain.field->dtype));
  for (size_t i = 0; i < chain.load.size(); ++i) {
    auto &stage = chain.load[i];
    if (stage.side_operand)
      value += std::format(", static_cast<const {}*>(side)[i % {}ULL]",
                           cuda_type(chain.side->dtype), chain.side->num_elements());
    value = std::format("pre{}::{}({})", i, stage.scalar.entry, value);
  }
  return source + "return " + value + ";}\n";
}

std::unique_ptr<core::ISyncTask> make_fft_pre(const ScalarChain         &chain,
                                              const core::SyncCreateCtx &ctx) {
  auto source =
      fft_load_function(chain) + "extern \"C\" __global__ void map_kernel(const void* field, ";
  if (chain.side)
    source += "const void* side, ";
  source +=
      std::format("cuFloatComplex* out) {{ size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x; "
                  "if(i<{}ULL) out[i]=load_value(field, {}, i); }}",
                  chain.field->num_elements(), chain.side ? "side" : "nullptr");
  return std::make_unique<KernelTask>(source, chain.field->num_elements(), ctx.stream,
                                      "fft2-separate-load");
}

std::unique_ptr<core::ISyncTask> make_fft_post(const ScalarChain &chain, float scale, bool spectrum,
                                               const core::SyncCreateCtx &ctx) {
  auto source = scalar_definitions(chain) +
                "extern \"C\" __global__ void map_kernel(const cuFloatComplex* input, ";
  if (chain.reduction) {
    // When the cuFFT callbacks are unavailable, reduce the full complex result by pixel.
    const auto depth = chain.input.shape.front(), pixels = chain.input.num_elements() / depth;
    source += std::format(R"(
float* out) {{
  size_t p=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if (p>={}ULL) return;
  const float scale=__uint_as_float({}u);
  float sum=0;
  for (size_t z=0;z<{}ULL;++z) {{
    auto x=input[z*{}ULL+p];
    auto v=make_cuFloatComplex(x.x*scale,x.y*scale);
    sum+={};
  }}
  out[p]=sum;
}})",
                          pixels, std::bit_cast<unsigned>(scale), depth, pixels,
                          scalar_expression(chain, "v"));
    return std::make_unique<KernelTask>(source, pixels, ctx.stream, "fft2-separate-sum");
  }
  if (spectrum)
    source += "cuFloatComplex* spectrum, ";
  source += std::format(
      "float* out) {{ size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x; if(i>={}ULL) return; "
      "const float scale=__uint_as_float({}u); cuFloatComplex "
      "v=make_cuFloatComplex(input[i].x*scale,input[i].y*scale);",
      chain.input.num_elements(), std::bit_cast<unsigned>(scale));
  if (spectrum)
    source += "spectrum[i]=v;";
  source += "out[i]=" + scalar_expression(chain, "v") + ";}";
  return std::make_unique<KernelTask>(source, chain.input.num_elements(), ctx.stream,
                                      "fft-separate-map");
}

static std::unique_ptr<core::ISyncTask> make_reduction(const ScalarChain &chain, int axis,
                                                       bool mean, const core::SyncCreateCtx &ctx) {
  // Direct callers can still supply the original prologue-only ScalarChain.
  if (!chain.field) {
    ScalarChain two_sided{.input = chain.input, .field = chain.input};
    for (auto op : chain.stages)
      two_sided.load.push_back({op, false});
    return make_reduction(two_sided, axis, mean, ctx);
  }
  const auto &field = *chain.field;
  const auto &shape = field.shape;
  if (axis < 0)
    axis += static_cast<int>(shape.size());
  const auto extent = shape.at(axis);
  const auto stride =
      std::accumulate(shape.begin() + axis + 1, shape.end(), size_t{1}, std::multiplies<>{});
  const auto  count    = field.num_elements() / extent;
  std::string prologue = scalar_definitions(chain);
  std::string sample   = "input[base+j*stride]";
  for (size_t i = 0; i < chain.load.size(); ++i) {
    auto &op = chain.load[i].scalar;
    prologue += std::format("namespace pre{} {{ {} }}\n", i, op.device_source);
    sample = std::format("pre{}::{}({})", i, op.entry, sample);
  }
  // The v2 NumPy row study favors eight contiguous loads per group. Keep
  // inactive tail groups in the shuffle so every lane in the mask participates.
  if (!mean && field.dtype == core::DType::CF32 && stride == 1 && extent >= 8 && extent <= 32) {
    auto source =
        prologue +
        std::format(R"(
extern "C" __global__ void map_kernel(const cuFloatComplex* input, {}* output) {{
  constexpr size_t stride=1, extent={}ULL, rows={}ULL;
  size_t thread=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  size_t row=thread/8, lane=thread%8, base=row*extent;
  float sum=0;
  if(row<rows)
    for(size_t j=lane;j<extent;j+=8) sum += {};
  for(int d=4;d;d/=2) sum += __shfl_down_sync(0xffffffff, sum, d, 8);
  if(row<rows && !lane) output[row]={};
}})",
                    cuda_type(chain.stages.empty() ? core::DType::F32 : chain.stages.back().output),
                    extent, count, sample, scalar_expression(chain, "sum"));
    return std::make_unique<KernelTask>(source, count * 8, ctx.stream, "cuda-transform-sum-row8");
  }
  auto source =
      prologue +
      std::format(R"(
extern "C" __global__ void map_kernel(const {}* input, {}* output) {{
  size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i>={}ULL) return;
  const size_t stride={}ULL, extent={}ULL;
  size_t base=(i/stride)*extent*stride+i%stride;
  float sum=0;
  for(size_t j=0;j<extent;++j) sum += {};
  output[i]={};
}})",
                  cuda_type(field.dtype),
                  cuda_type(chain.stages.empty() ? core::DType::F32 : chain.stages.back().output),
                  count, stride, extent, sample,
                  scalar_expression(chain, mean ? "(sum / float(extent))" : "sum"));
  return std::make_unique<KernelTask>(source, count, ctx.stream,
                                      mean ? "cuda-transform-mean" : "cuda-transform-sum");
}

std::unique_ptr<core::ISyncTask> make_sum(const ScalarChain &chain, int axis,
                                          const core::SyncCreateCtx &ctx) {
  return make_reduction(chain, axis, false, ctx);
}

core::InferResult Factory::infer(std::span<const core::TDesc> inputs,
                                 const nlohmann::json        &settings) const {
  if (settings.value("host", "") == "tile")
    return infer_tile(registry_, inputs, settings);
  auto r = resolve(registry_, inputs, settings);
  return {{inputs.begin(), inputs.end()},
          r.outputs,
          {},
          std::vector<bool>(inputs.size(), false),
          std::vector<bool>(r.outputs.size(), false),
          core::TaskKind::Sync};
}
std::unique_ptr<core::ISyncTask> Factory::create(std::span<const core::TDesc> inputs,
                                                 const nlohmann::json        &settings,
                                                 const core::SyncCreateCtx   &ctx) const {
  if (settings.value("host", "") == "tile")
    return build_tile(registry_, inputs, settings, ctx);
  auto r = resolve(registry_, inputs, settings);
  if (r.host)
    return r.host->build(r.chain, r.settings, r.exports, ctx);
  return make_map(r.chain, r.exports, ctx);
}
} // namespace holonp::fusion

namespace holonp {
std::string SumFactory::decline(const fusion::ScalarChain &chain, const fusion::core::TDesc &input,
                                const nlohmann::json &json, std::span<const int> exports) const {
  auto settings = json.get<SumSettings>();
  if (settings.axis.size() != 1 || input.dtype != fusion::core::DType::F32 || chain.side)
    return "Sum requires one reduction axis and unary F32 contributions";
  if (exports.size() != 1)
    return "Sum cannot export a traversed intermediate";
  return {};
}
std::unique_ptr<fusion::core::ISyncTask>
SumFactory::build(const fusion::ScalarChain &chain, const nlohmann::json  &json,
                  std::span<const int>, const fusion::core::SyncCreateCtx &ctx) const {
  return fusion::make_sum(chain, json.get<SumSettings>().axis.front(), ctx);
}

std::string MeanFactory::decline(const fusion::ScalarChain &chain, const fusion::core::TDesc &input,
                                 const nlohmann::json &json, std::span<const int> exports) const {
  if (json.get<MeanSettings>().axis.size() != 1 || input.dtype != fusion::core::DType::F32 ||
      chain.side)
    return "Mean requires one reduction axis and F32 transformed samples";
  if (exports.size() != 1)
    return "Mean cannot export a traversed intermediate";
  return {};
}

std::unique_ptr<fusion::core::ISyncTask>
MeanFactory::build(const fusion::ScalarChain &chain, const nlohmann::json  &json,
                   std::span<const int>, const fusion::core::SyncCreateCtx &ctx) const {
  return fusion::make_reduction(chain, json.get<MeanSettings>().axis.front(), true, ctx);
}
} // namespace holonp
