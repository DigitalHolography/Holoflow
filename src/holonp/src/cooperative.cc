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
    try {
      auto reason = r.host->decline(r.chain, r.anchor_input, r.settings, r.exports);
      if (!reason.empty())
        throw std::invalid_argument(reason);
    } catch (const nlohmann::json::exception &error) {
      // Primitive inference already succeeded. An optional host may require
      // stricter representations of its own execution hints.
      throw std::invalid_argument(error.what());
    }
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
// Match reduce/task.hh for one compact F32 axis. Non-packed short planes
// use adjacent outputs. Packed rows use CUB's increasing shuffle offsets,
// including the first warp of a block reduction.
enum class AddOrder { adjacent, warp, block, split };
AddOrder additive_order(size_t rows, size_t extent, size_t stride) {
  if (stride == 1 && rows >= 256 && extent > 8 && extent <= 32)
    return AddOrder::warp;
  if (rows > 1 && (extent <= 8 ||
                   ((rows >= 256 || extent <= 32) && stride > 1 && extent <= 1024)))
    return AddOrder::adjacent;
  if (extent > 4096 && rows < 4096)
    return AddOrder::split;
  return AddOrder::block;
}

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
    if (!settings.is_object() || (settings.contains("math_mode") && settings.at("math_mode") != "default") ||
        a.rank() != 2 || b.rank() != 2 ||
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
    const bool complex = a.dtype == core::DType::CF32;
    const char *product = complex ? R"(
      acc[j].x = fmaf(x.x, v.x, acc[j].x);
      acc[j].y = fmaf(x.y, v.x, acc[j].y);
      bound[j] = __fadd_ru(bound[j], __fadd_ru(fabsf(acc[j].x), fabsf(acc[j].y)));
      acc[j].x = fmaf(-x.y, v.y, acc[j].x);
      acc[j].y = fmaf(x.x, v.y, acc[j].y);
      bound[j] = __fadd_ru(bound[j], __fadd_ru(fabsf(acc[j].x), fabsf(acc[j].y)));)"
                                  : R"(
      acc[j] = fmaf(x, v, acc[j]);
      bound[j] = __fmaf_ru(fabsf(x), fabsf(v), bound[j]);)";
    // The BLAS implementation may split the inner dimension. Its addition
    // order is opaque. Re-evaluate only ill-conditioned or overflowing
    // projections in double, keeping ordinary values on the fast path.
    // Float products fit in double. For a signed sum accumulate across
    // columns without rounding the intervening dot products. Otherwise
    // invoke the same scalar program on its double-precision overloads.
    const bool linear = chain.stages.empty();
    const auto wide = linear ? "total.add(double(x)*y);" : complex ? R"(
      re.add(double(x.x)*y.x);
      re.add(-double(x.y)*y.y);
      im.add(double(x.x)*y.y);
      im.add(double(x.y)*y.x);)" : "re.add(double(x)*y);";
    const auto dot = complex ? "make_double2(re.value(), im.value())" : "re.value()";
    const auto transform = linear ? "" : "total.add(" + scalar_expression(chain, dot) + ");";
    // Product epilogues are restricted to magnitude, conjugation and square.
    // A complex row needs at least one magnitude to produce F32. Bound the
    // error of the exported norm, so a single nearly-zero column cannot
    // force a whole warp through a high-precision replay of the row.
    std::string guard;
    if (complex) {
      guard = R"(
    // Each rounded FMA contributes at most u/(1-u) times its result plus
    // half a subnormal. Sum the actual partial magnitudes, not 2*K copies
    // of the largest possible partial. This bounds the L1 perturbation of
    // the row norm. Reserve 3e-6 for the epilogue and up to 32 additions.
    constexpr float target = 1.7e-5f;
    constexpr float u = 0x1p-24f;
    constexpr float gamma = u / (1.f - u);
    float total_bound = 0.f;
    #pragma unroll
    for (int j = 0; j < N; ++j) total_bound = __fadd_ru(total_bound, bound[j]);
    bool unstable = !isfinite(sum) || !isfinite(total_bound);)";
      if (chain.stages.size() == 1) {
        guard += R"(
    unstable |= total_bound && gamma * total_bound >= target * sum;)";
      } else {
        guard += R"(
    // A second operation may square the magnitude. If ||error|| <= r ||z||
    // the squared norm changes by at most (2r + r*r) ||z||^2. Check both
    // norms, using max(|real|,|imag|) as a cheap lower bound on |z|.
    float energy = 0.f, bound_energy = 0.f, strength = 0.f;
    #pragma unroll
    for (int j = 0; j < N; ++j) {
      auto x = acc[j];
      strength += fmaxf(fabsf(x.x), fabsf(x.y));
      energy = fmaf(x.x, x.x, fmaf(x.y, x.y, energy));
      bound_energy = fmaf(bound[j], bound[j], bound_energy);
    }
    constexpr float limit = target / (2.f + target);
    unstable |= !isfinite(bound_energy) || !isfinite(energy)
                || (total_bound && (gamma * total_bound >= target * strength
                    || gamma * gamma * bound_energy >= limit * limit * energy));)";
      }
    } else {
      // Signed real columns can cancel during the final sum. Longer
      // epilogues keep the conservative per-column test as well.
      guard = std::format(R"(
    // Include the row reduction in the signed error budget. The scalar
    // epilogue may square a dot, so reserve half its budget for that step.
    constexpr bool linear = {};
    constexpr float target = linear ? 2e-5f : 1e-5f;
    constexpr float u = (K + N) * 0x1p-24f;
    constexpr float tolerance = u / ((1.f - u) * target);
    float total_bound = 0.f;
    bool unstable = !isfinite(sum);
    #pragma unroll
    for (int j = 0; j < N; ++j) {{
      float strength = fabsf(acc[j]);
      total_bound += bound[j];
      unstable |= bound[j] && strength <= tolerance * bound[j];
    }}
    unstable |= !isfinite(total_bound) || (linear && total_bound && fabsf(sum) <= tolerance * total_bound);)",
                          linear);
    }
    const auto order = additive_order(a.shape[0], b.shape[1], 1);
    auto        source =
        scalar_definitions(chain) +
        std::format(R"(
using Element = {};
constexpr int rows = {}, K = {}, N = {}, lda = {}, ldb = {};
__device__ __forceinline__ float reduce_row(const Element *acc) {{
  // The host accepts at most one warp of columns. Keep the primitive
  // addition order for a sum without materializing the entire product.
  constexpr bool mean = {}, serial = mean && {}, warp = mean && {};
  constexpr int width = {};
  float terms[width] = {{}};
  float sum = 0;
  #pragma unroll
  for (int j = 0; j < N; ++j) {{
    float value = {};
    if (serial) sum = j ? sum + value : value;
    else terms[j] = warp ? value : __fadd_rn(0.f, value);
  }}
  if (mean && !serial) {{
    #pragma unroll
    for (int d = 1; d < width; d *= 2) {{
      #pragma unroll
      for (int j = 0; j < width; j += 2*d)
        terms[j] += terms[j + d];
    }}
    sum = warp && N < 32 ? __fadd_rn(0.f, terms[0]) : terms[0];
  }} else if (!mean) {{
    #pragma unroll
    for (int stride = width / 2; stride; stride /= 2) {{
      #pragma unroll
      for (int j = 0; j < stride; ++j)
        terms[j] += terms[j + stride];
    }}
    sum = terms[0];
  }}
  return sum;
}}
// Retain the low part of each addition, including the residuals of the
// correction stream. Avoid inf-inf in the error term for nonfinite input.
struct Accurate {{
  double sum=0., correction=0., tail=0.;
  __device__ static double accumulate(double &s, double term) {{
    double next = __dadd_rn(s, term);
    double low = fabs(s) >= fabs(term) ? (s-next)+term : (term-next)+s;
    s = next;
    return isfinite(next) ? low : 0.;
  }}
  __device__ void add(double term) {{
    tail += accumulate(correction, accumulate(sum, term));
  }}
  __device__ double value() const {{ return sum + (correction + tail); }}
}};
__device__ __noinline__ float precise_row(const Element *a, const Element *b) {{
  Accurate total;
  #pragma unroll 1
  for (int j = 0; j < N; ++j) {{
    Accurate re, im;
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {{
      auto x = a[k*lda], y = b[k*ldb+j];
      {}
    }}
    {}
  }}
  return float(total.value() / double({}));
}}
extern "C" __global__ void matmul_transform_reduce(const Element *__restrict__ a,
                                                   const Element *__restrict__ b, float *out) {{
  __shared__ Element basis[K][N];
  int t = threadIdx.x, row = blockIdx.x * blockDim.x + t;
  for (int i = t; i < K * N; i += 256)
    basis[i / N][i % N] = b[(i / N) * ldb + i % N];
  __syncthreads();
  if (row >= rows) return;
  Element acc[N] = {{}};
  float bound[N] = {{}};
  #pragma unroll 4
  for (int k = 0; k < K; ++k) {{
    Element x = a[k * lda + row];
    #pragma unroll
    for (int j = 0; j < N; ++j) {{
      Element v = basis[k][j];
      {}
    }}
  }}
  float sum = reduce_row(acc);
  if ({}) {{
    {}
    // A small relative error can still cross a representable endpoint.
    // Check before mean division. A complex FMA can round a tiny product
    // all the way to zero before its contribution to the bound is observed.
    constexpr float overflow_margin = 0x1.ffp127f;
    constexpr float underflow_margin = 0x1p-104f;
    unstable |= fabsf(sum) >= overflow_margin ||
                (({} || total_bound) && fabsf(sum) < underflow_margin);
    if (unstable) {{
      float corrected = precise_row(a+row, b);
      out[row] = corrected == 0.f && sum == 0.f ? sum : corrected;
      return;
    }}
  }}
  out[row] = {};
}})",
                    cuda_type(a.dtype), a.shape[0], a.shape[1], b.shape[1], a.strides[1] / size,
                    b.strides[0] / size, chain.reduction->mean, order == AddOrder::adjacent,
                    order == AddOrder::warp, std::bit_ceil(b.shape[1]),
                    scalar_expression(chain, "acc[j]"), wide, transform, chain.reduction->mean ? b.shape[1] : 1,
                    product, !linear || a.shape[1] > 1,
                    guard, complex, chain.reduction->mean ? "sum / float(N)" : "sum");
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
    if (stage.side_operand) {
      auto elements = chain.side->num_elements();
      auto index = elements == chain.field->num_elements() ? "i" :
                   chain.field->num_elements() <= UINT_MAX
                       ? std::format("static_cast<unsigned>(i) % {}u", elements)
                       : std::format("i % {}ULL", elements);
      value += std::format(", static_cast<const {}*>(side)[{}]", cuda_type(chain.side->dtype), index);
    }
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

enum class SumOrder { legacy, planes_and_warps };
static std::unique_ptr<core::ISyncTask>
make_reduction(const ScalarChain &chain, int axis, bool mean, const core::SyncCreateCtx &ctx,
               SumOrder order = SumOrder::legacy) {
  // Direct callers can still supply the original prologue-only ScalarChain.
  if (!chain.field) {
    ScalarChain two_sided{.input = chain.input, .field = chain.input};
    for (auto op : chain.stages)
      two_sided.load.push_back({op, false});
    return make_reduction(two_sided, axis, mean, ctx, order);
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
  // Match the source compact partial sum. A leading reduction combines
  // eight plane accumulators in order, even when the last plane is partial.
  const bool array_sum = order == SumOrder::planes_and_warps;
  if (array_sum && stride == count) {
    auto source =
        prologue +
        std::format(R"(
extern "C" __global__ void map_kernel(const {}* input, {}* output) {{
  constexpr size_t stride={}ULL, extent={}ULL;
  size_t base=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(base>=stride) return;
  float sum=0;
  for(int w=0;w<8;++w) {{
    float partial=0;
    for(size_t j=w;j<extent;j+=8) partial += {};
    sum += partial;
  }}
  output[base]={};
}})",
                    cuda_type(field.dtype),
                    cuda_type(chain.stages.empty() ? core::DType::F32 : chain.stages.back().output),
                    stride, extent, sample, scalar_expression(chain, "sum"));
    return std::make_unique<KernelTask>(source, count, ctx.stream, "cuda-transform-sum");
  }
  const bool row8 = array_sum && field.dtype == core::DType::CF32 && stride == 1 &&
                    extent >= 8 && extent <= 16;
  if (array_sum) {
    // At most sixteen columns need only the last three warp exchanges
    // after combining columns j and j+8. A seventeenth changes that tree.
    auto width = row8 ? 8 : 32;
    auto source =
        prologue +
        std::format(R"(
extern "C" __global__ void map_kernel(const {}* input, {}* output) {{
  constexpr size_t stride={}ULL, extent={}ULL, rows={}ULL;
  constexpr int width={};
  size_t thread=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  size_t row=thread/width, lane=thread%width;
  size_t base=(row/stride)*extent*stride+row%stride;
  float sum=0;
  if(row<rows)
    for(size_t j=lane;j<extent;j+=width) sum += {};
  for(int d=width/2;d;d/=2) sum += __shfl_down_sync(0xffffffff, sum, d, width);
  if(row<rows && !lane) output[row]={};
}})",
                    cuda_type(field.dtype),
                    cuda_type(chain.stages.empty() ? core::DType::F32 : chain.stages.back().output),
                    stride, extent, count, width, sample, scalar_expression(chain, "sum"));
    return std::make_unique<KernelTask>(source, count * width, ctx.stream,
                                        row8 ? "cuda-transform-sum-row8" : "cuda-transform-sum");
  }
  auto schedule = additive_order(count, extent, stride);
  if (schedule == AddOrder::warp || schedule == AddOrder::block) {
    // The primitive's block reduction accumulates each thread's strided
    // samples, reduces each warp, and adds the eight warp results in order.
    bool warp = schedule == AddOrder::warp;
    auto source =
        prologue +
        std::format(R"(
extern "C" __global__ void map_kernel(const {}* input, {}* output) {{
  constexpr size_t stride={}ULL, extent={}ULL, rows={}ULL;
  constexpr bool warp = {};
  constexpr int width = warp ? 32 : 256;
  size_t row=(size_t(blockIdx.x)*blockDim.x+threadIdx.x)/width;
  if(row>=rows) return;
  int lane=threadIdx.x%32;
  size_t base=(row/stride)*extent*stride+row%stride;
  float sum=0;
  for(size_t j=threadIdx.x%width;j<extent;j+=width) {{
    float value={};
    sum=warp ? value : sum+value;
  }}
  #pragma unroll
  for(int d=1;d<32;d*=2) sum+=__shfl_down_sync(0xffffffff, sum, d);
  if (!warp) {{
    __shared__ float partial[8];
    if (!lane) partial[threadIdx.x/32]=sum;
    __syncthreads();
    if (threadIdx.x) return;
    #pragma unroll
    for(int w=1;w<8;w++) sum+=partial[w];
  }}
  if(!lane) output[row]={};
}})",
                    cuda_type(field.dtype),
                    cuda_type(chain.stages.empty() ? core::DType::F32 : chain.stages.back().output),
                    stride, extent, count, warp, sample,
                    scalar_expression(chain, mean ? "(sum / float(extent))" : "sum"));
    return std::make_unique<KernelTask>(source, count * (warp ? 32 : 256), ctx.stream,
                                        mean ? "cuda-transform-mean" : "cuda-transform-sum");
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
  for(size_t j=0;j<extent;++j) {{
    float value={};
    sum=j ? sum+value : value;
  }}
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

static std::string check_reduction(const ScalarChain &chain, const core::TDesc &input,
                                   const std::vector<int> &axes, std::span<const int> exports,
                                   SumOrder order = SumOrder::legacy) {
  if (axes.size() != 1 || input.dtype != core::DType::F32 || chain.side)
    return "Expected one reduction axis and unary F32 contributions";
  if (exports.size() != 1)
    return "Reduction cannot export a traversed intermediate";
  auto axis = axes.front();
  if (axis < 0)
    axis += static_cast<int>(input.rank());
  auto extent = input.shape.at(axis);
  if (!extent)
    return "An empty axis requires the primitive's identity policy";
  auto rows = input.num_elements() / extent;
  if (order == SumOrder::planes_and_warps && rows == 1)
    return "A single result requires the source global sum tree";
  if (order == SumOrder::legacy && additive_order(rows, extent, 1) == AddOrder::split)
    return "Long rows require the source split reduction";
  return {};
}

std::unique_ptr<Host> make_array_sum_host() {
  struct ArraySum final : SumFactory {
    std::string decline(const ScalarChain &chain, const core::TDesc &input,
                        const nlohmann::json &json, std::span<const int> exports) const override {
      return check_reduction(chain, input, json.get<SumSettings>().axis, exports,
                             SumOrder::planes_and_warps);
    }

    std::unique_ptr<core::ISyncTask>
    build(const ScalarChain &chain, const nlohmann::json &json, std::span<const int>,
          const core::SyncCreateCtx &ctx) const override {
      return make_reduction(chain, json.get<SumSettings>().axis.front(), false, ctx,
                            SumOrder::planes_and_warps);
    }
  };
  return std::make_unique<ArraySum>();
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
  return fusion::check_reduction(chain, input, json.get<SumSettings>().axis, exports);
}
std::unique_ptr<fusion::core::ISyncTask>
SumFactory::build(const fusion::ScalarChain &chain, const nlohmann::json  &json,
                  std::span<const int>, const fusion::core::SyncCreateCtx &ctx) const {
  return fusion::make_sum(chain, json.get<SumSettings>().axis.front(), ctx);
}

std::string MeanFactory::decline(const fusion::ScalarChain &chain, const fusion::core::TDesc &input,
                                 const nlohmann::json &json, std::span<const int> exports) const {
  return fusion::check_reduction(chain, input, json.get<MeanSettings>().axis, exports);
}

std::unique_ptr<fusion::core::ISyncTask>
MeanFactory::build(const fusion::ScalarChain &chain, const nlohmann::json  &json,
                   std::span<const int>, const fusion::core::SyncCreateCtx &ctx) const {
  return fusion::make_reduction(chain, json.get<MeanSettings>().axis.front(), true, ctx);
}
} // namespace holonp
