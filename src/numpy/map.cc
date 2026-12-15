// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#include "holoflow/runtime/detail/ptx_kernel.hh"
#include "range.cuh"
#include "region.hh"
#include <bit>
#include <format>
#include <set>
#include <sstream>

namespace numpy::opt {
namespace {
namespace jit = holoflow::runtime::detail;
using std::to_string;
using Coordinates = std::vector<std::string>;

std::string type(hc::DType dtype) {
  switch (dtype) {
  case hc::DType::CF32:
    return "cuFloatComplex";
  case hc::DType::F32:
    return "float";
  case hc::DType::U8:
    return "unsigned char";
  case hc::DType::U16:
    return "unsigned short";
  default:
    throw std::invalid_argument("Unsupported scalar type");
  }
}

// Preserve the exact float32 bits, including signed zero and nonfinite values.
std::string literal(float value) {
  return std::format("__uint_as_float({}u)", std::bit_cast<unsigned>(value));
}

struct Value {
  std::string code;
  bool        pending = false;
  std::string materialize() const { return pending ? "cuConjf(" + code + ")" : code; }
};

// Carry coordinates back through broadcasts and permutations, and algebraic
// properties forward. The extrema pass consumes the very same scalar expression.
struct Generator {
  const Region                                &region;
  std::span<const std::optional<float>>        scalars;
  std::span<const size_t>                      ports;
  std::ostringstream                           definitions, locals;
  std::set<int>                                defined;
  std::map<std::pair<int, Coordinates>, Value> computed;

  // A shared stage can be reused only at the same logical coordinates.
  Value expression(int ref, Coordinates coords, bool linear = true) {
    auto key = std::pair{ref, coords};
    if (auto it = computed.find(key); it != computed.end())
      return it->second;
    auto result = emit(ref, std::move(coords), linear);
    auto id     = "v" + to_string(computed.size());
    locals << "const auto " << id << "=" << result.code << ";\n";
    result.code = id;
    computed.emplace(std::move(key), result);
    return result;
  }

  Value emit(int ref, Coordinates coords, bool linear) {
    const auto &desc = region.desc(ref);
    linear           = linear && desc.shape == region.stages.back().output.shape;
    coords.erase(coords.begin(), coords.end() - desc.rank());
    for (size_t d = 0; d < desc.rank(); ++d)
      if (desc.shape[d] == 1)
        coords[d] = "0";
    if (ref < 0) {
      auto port = static_cast<size_t>(-1 - ref);
      if (!scalars.empty() && scalars[port])
        return {literal(*scalars[port])};
      if (linear && desc.strides == hc::TDesc(desc.shape, desc.dtype, desc.mem_loc).strides)
        return {"in" + to_string(-1 - ref) + "[i]"};
      std::string offset = "0";
      for (size_t d = 0; d < desc.rank(); ++d) {
        if (desc.shape[d] == 1)
          continue;
        const auto stride = desc.strides[d] / std::ptrdiff_t(hc::size_of(desc.dtype));
        offset += "+(long long)(" + coords[d] + ")*(" + to_string(stride) + "LL)";
      }
      return {"in" + to_string(-1 - ref) + "[" + offset + "]"};
    }
    const auto &stage = region.stages[ref];
    if (is_extremum(stage.law)) {
      std::string value = "range";
      if (stage.settings.contains("initial")) {
        auto id = literal(stage.settings.at("initial").get<float>());
        value   = "merge(range,{" + id + "," + id + "})";
      }
      return {value + (stage.law == Law::minimum ? ".x" : ".y")};
    }
    if (stage.law == Law::permutation) {
      auto        axes = stage.settings.at("axes").get<std::vector<int>>();
      Coordinates prior(axes.size());
      for (size_t i = 0; i < axes.size(); ++i)
        prior[axes[i] < 0 ? axes[i] + static_cast<int>(axes.size()) : axes[i]] = coords[i];
      return expression(stage.args.front(), prior, false);
    }
    std::vector<Value> args;
    unsigned           complex = 0, pending = 0;
    for (int arg : stage.args) {
      unsigned bit = 1u << args.size();
      if (region.desc(arg).dtype == hc::DType::CF32)
        complex |= bit;
      args.push_back(expression(arg, coords, linear));
      if (args.back().pending)
        pending |= bit;
    }
    auto transform = propagate(stage.law, complex, pending);
    if (stage.law == Law::conjugate)
      return {args.front().code, transform.pending};
    auto name = "op" + to_string(ref);
    if (defined.insert(ref).second)
      definitions << "namespace " << name << " { " << stage.scalar->device_source << " }\n";
    std::string call = name + "::" + std::string(stage.scalar->entry) + "(";
    for (size_t i = 0; i < args.size(); ++i) {
      if (i)
        call += ",";
      call += (transform.apply & (1u << i)) ? args[i].materialize() : args[i].code;
    }
    return {call + ")", transform.pending};
  }

  std::string source(bool grid) {
    const auto        &out = region.stages.back().output;
    std::ostringstream parameters;
    for (auto i : ports)
      parameters << "const " << type(region.inputs[i].dtype) << " *in" << i << ",";
    parameters << type(out.dtype) << " *out,size_t n";
    Coordinates coords;
    size_t      stride = out.num_elements();
    for (auto dim : out.shape) {
      stride /= dim;
      coords.push_back("((i/" + to_string(stride) + ")%" + to_string(dim) + ")");
    }
    std::string prologue;
    if (region.reduction >= 0) {
      auto       &args   = region.stages[region.reduction].args;
      std::string sample = expression(args.front(), coords).code;
      auto        valid  = args.size() == 2 ? expression(args[1], coords).code : "true";
      prologue = locals.str() + "float x=" + sample + "; if(" + valid + ") acc=merge(acc,{x,x});\n";
      locals.str("");
      computed.clear();
      if (grid)
        computed.emplace(std::pair{args.front(), coords}, Value{"saved[k]"});
    }
    auto               result = expression(static_cast<int>(region.stages.size()) - 1, coords);
    auto               store  = locals.str() + "out[i]=" + result.materialize() + ";\n";
    std::ostringstream code;
    code << "#include <cuComplex.h>\n#include <math_constants.h>\n";
    // Grid synchronization needs no CUDA STL. Avoid pulling CCCL into NVRTC.
    if (grid) {
      code << "#define _CG_LIMIT_INCLUDED_DEPENDENCIES\n#include <cooperative_groups.h>\n";
      // Specialize by samples per lane, not by shape. Only the last round
      // can be partial, and unused registers reduce cooperative occupancy.
      code << "constexpr int rounds=" << 1 + (out.num_elements() - 1) / extrema::grid_threads
           << ";\n";
    }
    constexpr auto loop = "#pragma unroll\nfor(int k=0;k<rounds;++k){ size_t i=start+k*step; "
                          "if(k+1<rounds || i<n){";
    if (region.reduction >= 0)
      code << "constexpr unsigned tiles=" << extrema::tiles << ";\n"
           << extrema::range_source << "\n";
    code << definitions.str();
    if (region.reduction >= 0)
      parameters << ",float2 *partial";
    auto kernel = [&](const char *entry) {
      code << "extern \"C\" __global__ void " << entry << "(" << parameters.str() << ") {\n"
           << "const size_t start=blockIdx.x*blockDim.x+threadIdx.x, step=gridDim.x*blockDim.x;\n";
    };
    if (region.reduction >= 0) {
      kernel(grid ? "map_kernel" : "extrema");
      code << "float2 acc={CUDART_INF_F,-CUDART_INF_F};\n";
      if (grid)
        code << "float saved[rounds];\n" << loop;
      else
        code << "for(size_t i=start;i<n;i+=step){";
      code << prologue;
      if (grid)
        code << "saved[k]=x;}";
      code << "}\npublish(acc,partial);\n";
      if (grid)
        code << "cooperative_groups::this_grid().sync();\n";
      else {
        code << "}\n";
        kernel("map_kernel");
      }
      code << "float2 range=finish(partial);\n";
    } else
      kernel("map_kernel");
    if (grid)
      code << loop << store << "}}";
    else {
      code << "for(size_t i=start;i<n;i+=step){";
      code << store << "}";
    }
    return code.str() + "}\n";
  }
};

struct Map final : hc::ISyncTask, hc::fusion::ExecutionPath {
  cudaStream_t                      stream;
  std::shared_ptr<jit::PtxKernel>   kernel;
  CUfunction                        first_pass{};
  curaii::unique_device_ptr<float2> partial;
  size_t                            count;
  unsigned                          blocks;
  bool                              grid      = false;
  bool                              broadcast = false;
  std::vector<size_t>               ports;

  // A thread owns one column of a compact stack. Keep the original bytes until
  // the reduction is complete, then replay the cast when consuming the result.
  // Up to 64 bytes sum exactly in float32. Both supported divisors are powers
  // of two, so serial accumulation gives the same statistic as the tree reduction.
  Map(const Region &r, bool mean, const hc::SyncCreateCtx &ctx)
      : stream(ctx.stream), count(r.stages[1].output.num_elements()),
        blocks(static_cast<unsigned>(std::min<size_t>(65535, (count + 255) / 256))),
        broadcast(true), ports{0} {
    const auto &cast = *r.stages[0].scalar;
    const auto &op   = *r.stages[2].scalar;
    auto        source =
        std::format(R"(
namespace cast {{ {} }}
namespace combine {{ {} }}
extern "C" __global__ void map_kernel(const unsigned char* input, float* output, size_t columns) {{
  constexpr int extent = {};
  for (size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x; i < columns;
       i += size_t(gridDim.x)*blockDim.x) {{
    unsigned char samples[extent];
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < extent; ++j) {{
      samples[j] = input[i + j*columns];
      sum += cast::{}(samples[j]);
    }}
    const float reduced = {};
    #pragma unroll
    for (int j = 0; j < extent; ++j) {{
      const float value = cast::{}(samples[j]);
      output[i + j*columns] = combine::{}({});
    }}
  }}
}})",
                    cast.device_source, op.device_source, r.inputs.front().shape.front(),
                    cast.entry, mean ? "sum / float(extent)" : "sum", cast.entry, op.entry,
                    r.stages[2].args.front() == 0 ? "value, reduced" : "reduced, value");
    kernel = jit::compile_map(source);
  }

  Map(const Region &r, const hc::SyncCreateCtx &ctx)
      : stream(ctx.stream), count(r.stages.back().output.num_elements()) {
    // Keep graph port IDs in the source and use the same compact ABI for every entry point.
    for (size_t i = 0; i < r.inputs.size(); ++i)
      if (ctx.constant_scalars.empty() || !ctx.constant_scalars[i])
        ports.push_back(i);
    blocks = static_cast<unsigned>(std::min<size_t>(65535, (count + 255) / 256));
    if (r.reduction >= 0) {
      partial = curaii::make_unique_device_ptr<float2>(extrema::tiles, stream);
      int device{}, supported{}, sms{};
      CUDA_CHECK(cudaGetDevice(&device));
      CUDA_CHECK(cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch, device));
      CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
      if (supported && count <= extrema::max_samples) {
        try {
          Generator gen{r, ctx.constant_scalars, ports};
          auto      candidate = jit::compile_map(gen.source(true));
          int       resident{};
          jit::check_driver(
              cuOccupancyMaxActiveBlocksPerMultiprocessor(&resident, candidate->kernel, 256, 0));
          if (resident * sms >= static_cast<int>(extrema::tiles)) {
            kernel = std::move(candidate);
            grid   = true;
            return;
          }
        } catch (const std::runtime_error &) {
          // Some toolkit installations lack the cooperative groups headers.
          // The two-pass program below has no grid synchronization dependency.
        }
      }
    }
    Generator gen{r, ctx.constant_scalars, ports};
    kernel = jit::compile_map(gen.source(false));
    if (partial) {
      blocks = std::min(blocks, extrema::tiles);
      jit::check_driver(cuModuleGetFunction(&first_pass, kernel->handle, "extrema"));
    }
  }
  std::string_view execution_path() const override {
    if (broadcast)
      return "cuda-reduce-broadcast";
    if (!partial)
      return "cuda-map";
    return grid ? "extrema-grid" : "extrema-two-pass";
  }

  void launch(std::span<hc::TView> in, hc::TView &out, cudaStream_t queue) {
    std::vector<void *> ptrs, args;
    ptrs.reserve(ports.size() + 1);
    args.reserve(ports.size() + 3);
    for (auto port : ports)
      ptrs.push_back(in[port].data());
    ptrs.push_back(out.data());
    for (auto &p : ptrs)
      args.push_back(&p);
    args.push_back(&count);
    auto table = partial.get();
    if (table)
      args.push_back(&table);
    auto run = [&](CUfunction f, unsigned grid_size) {
      jit::check_driver(
          cuLaunchKernel(f, grid_size, 1, 1, 256, 1, 1, 0, queue, args.data(), nullptr));
    };
    if (first_pass)
      run(first_pass, extrema::tiles);
    if (grid)
      jit::check_driver(cuLaunchCooperativeKernel(kernel->kernel, extrema::tiles, 1, 1, 256, 1, 1,
                                                  0, queue, args.data()));
    else
      run(kernel->kernel, blocks);
  }
  hc::OpResult execute(hc::SyncCtx &ctx) override {
    launch(ctx.inputs, ctx.outputs.front(), stream);
    return hc::OpResult::Ok;
  }
  bool supports_cuda_graph() const noexcept override { return true; }
  void record_cuda_graph(hc::CudaGraphCtx &ctx) override {
    launch(ctx.inputs, ctx.outputs.front(), ctx.stream);
  }
};
} // namespace
TaskPtr make_map(const Region &r, const hc::SyncCreateCtx &ctx) {
  return std::make_unique<Map>(r, ctx);
}
TaskPtr make_broadcast(const Region &r, bool mean, const hc::SyncCreateCtx &ctx) {
  return std::make_unique<Map>(r, mean, ctx);
}
} // namespace numpy::opt
