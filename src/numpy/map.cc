// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#include "holoflow/runtime/detail/ptx_kernel.hh"
#include "global_sum.hh"
#include "range.cuh"
#include "map.hh"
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
  case hc::DType::U32:
    return "unsigned int";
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
};

// Carry coordinates back through broadcasts and permutations, and emit the
// operations selected by the algebraic pass. The extrema pass consumes the very same scalar
// expression.
struct Generator {
  const Region                                &region;
  std::span<const std::optional<float>>        scalars;
  std::span<const size_t>                      ports;
  std::span<const int>                         exports;
  const hc::TDesc                             *domain = nullptr;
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
    if (ref >= 0 && ref == region.plane_sum)
      return {"total"};
    const auto &desc = region.desc(ref);
    linear           = linear && desc.shape == domain->shape;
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
    for (int arg : stage.args)
      args.push_back(expression(arg, coords, linear));
    if (stage.law == Law::conjugate)
      return {"cuConjf(" + args.front().code + ")"};
    auto name = "op" + to_string(ref);
    if (defined.insert(ref).second)
      definitions << "namespace " << name << " { " << stage.scalar->device_source << " }\n";
    std::string call = name + "::" + std::string(stage.scalar->entry) + "(";
    for (size_t i = 0; i < args.size(); ++i) {
      if (i)
        call += ",";
      call += args[i].code;
    }
    return {call + ")"};
  }

  // Match partial_reduce<FloatSum> in reduction.cu. Each lane maintains an
  // independent tree and only the mapped field loads and barriers are shared.
  std::string sum_source(const std::string &parameters, const Coordinates &coords,
                         std::span<const int> sums) {
    std::ostringstream accumulate, finish;
    for (size_t i = 0; i < exports.size(); ++i) {
      int  ref = exports[i];
      auto sum = std::ranges::find(sums, ref);
      auto out = exports.size() == 1 ? "out" : "out" + to_string(i);
      if (sum == sums.end()) {
        accumulate << out << "[i]=" << expression(ref, coords).code << ";\n";
      } else {
        auto lane = sum - sums.begin();
        int  arg  = region.stages[ref].args.front();
        accumulate << "acc[" << lane << "]+=" << expression(arg, coords).code << ";\n";
        finish << out << "[0]=acc[" << lane << "];\n";
      }
    }
    std::ostringstream code;
    code << "#include <cuComplex.h>\n#include <math_constants.h>\n" << definitions.str()
         << "constexpr int lanes=" << sums.size() << ", width=" << GlobalSum::threads << ";\n"
         << R"(
__device__ void combine(float *acc) {
  __shared__ float values[lanes][width];
  unsigned t = threadIdx.x;
  #pragma unroll
  for (int j=0; j<lanes; ++j) values[j][t] = acc[j];
  __syncthreads();
  for (unsigned k=width/2; k; k/=2) {
    if (t<k) {
      #pragma unroll
      for (int j=0; j<lanes; ++j) values[j][t] += values[j][t+k];
    }
    __syncthreads();
  }
  if (!t) {
    #pragma unroll
    for (int j=0; j<lanes; ++j) acc[j] = values[j][0];
  }
}
extern "C" __global__ void sum_tiles()" << parameters << R"(, float *partial) {
  float acc[lanes] = {};
  for (size_t i=size_t(blockIdx.x)*width+threadIdx.x; i<n; i+=size_t(gridDim.x)*width) {
)" << locals.str() << accumulate.str() << R"(
  }
  combine(acc);
  if (!threadIdx.x) {
    #pragma unroll
    for (int j=0; j<lanes; ++j) partial[j*gridDim.x+blockIdx.x] = acc[j];
  }
}
extern "C" __global__ void map_kernel()" << parameters << R"(, float *partial) {
  float acc[lanes] = {};
  for (size_t i=threadIdx.x; i<n; i+=width) {
    #pragma unroll
    for (int j=0; j<lanes; ++j) acc[j] += partial[j*n+i];
  }
  combine(acc);
  if (!threadIdx.x) {
)" << finish.str() << "  }\n}\n";
    return code.str();
  }

  static Coordinates coordinates(const hc::TDesc &out) {
    Coordinates coords;
    size_t      stride = out.num_elements();
    for (auto dim : out.shape) {
      stride /= dim;
      coords.push_back("((i/" + to_string(stride) + ")%" + to_string(dim) + ")");
    }
    return coords;
  }

  // Keep the plane tree, including zero-initialized inactive warps and
  // partial-pixel tails. The scalar DAG uses two disjoint coordinate caches.
  std::string plane_source(const std::string &parameters) {
    const auto &sum = region.stages[region.plane_sum];
    domain          = &region.desc(sum.args.front());
    const auto planes = domain->num_elements() / sum.output.num_elements();
    auto axis = sum.settings.at("axis").at(0).get<int>();
    auto coords = coordinates(*domain);
    coords[axis < 0 ? axis + int(domain->rank()) : axis] = "z";
    auto stores = [&](bool before) {
      std::ostringstream stream;
      for (size_t i = 0; i < exports.size(); ++i) {
        int ref = exports[i];
        if ((ref < region.plane_sum) == before) {
          auto output = exports.size() == 1 ? "out" : "out" + to_string(i);
          stream << output << "[i]=" << expression(ref, coords).code << ";\n";
        }
      }
      return stream.str();
    };
    auto value = expression(sum.args.front(), coords).code;
    auto taps  = stores(true);
    auto input = locals.str() + taps;
    locals.str("");
    computed.clear();
    domain     = &sum.output;
    coords     = coordinates(*domain);
    auto final = stores(false);
    std::ostringstream code;
    code << "#include <cuComplex.h>\n#include <math_constants.h>\n" << definitions.str()
         << "extern \"C\" __global__ void map_kernel(" << parameters << ") {\n"
         << "constexpr size_t planes=" << planes << ";\n" << R"(
  __shared__ float part[8][32];
  unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  for (size_t base=size_t(blockIdx.x)*32; base<n; base+=size_t(gridDim.x)*32) {
    const size_t pixel=base+lane;
    float total=0.f;
    if (pixel<n) {
      for (size_t z=warp; z<planes; z+=8) {
        const size_t i=z*n+pixel;
)" << input << "        total=__fadd_rn(total," << value << ");\n" << R"(
      }
    }
    part[warp][lane]=total;
    __syncthreads();
    if (!warp && pixel<n) {
      const size_t i=pixel;
      #pragma unroll
      for (unsigned w=1; w<8; ++w) total=__fadd_rn(total,part[w][lane]);
)" << locals.str() << final << "    }\n    __syncthreads();\n  }\n}\n";
    return code.str();
  }

  std::string source(bool grid, std::span<const int> sums = {}) {
    std::ostringstream parameters;
    for (auto i : ports)
      parameters << "const " << type(region.inputs[i].dtype) << " *in" << i << ",";
    auto output = [&](size_t i) { return exports.size() == 1 ? "out" : "out" + to_string(i); };
    for (size_t i = 0; i < exports.size(); ++i)
      parameters << type(region.desc(exports[i]).dtype) << " *" << output(i) << ",";
    parameters << "size_t n";
    if (region.plane_sum >= 0)
      return plane_source(parameters.str());
    domain = sums.empty() ? &region.stages.back().output
                          : &region.desc(region.stages[sums.front()].args.front());
    const auto &out   = *domain;
    auto       coords = coordinates(out);
    if (!sums.empty())
      return sum_source(parameters.str(), coords, sums);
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
    // Generate all roots against a common expression cache before storing.
    // Repeated ports and diamond branches share one value at each coordinate.
    std::ostringstream stores;
    for (size_t i = 0; i < exports.size(); ++i)
      stores << output(i) << "[i]=" << expression(exports[i], coords).code << ";\n";
    auto store = locals.str() + stores.str();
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
  curaii::unique_device_ptr<float>  sum_partials;
  size_t                            count;
  unsigned                          blocks;
  bool                              grid      = false;
  bool                              broadcast = false;
  bool                              plane     = false;
  std::vector<size_t>               ports;
  size_t                            output_count = 1;

  // A thread owns one column of a compact stack. Keep the original bytes until
  // the reduction is complete, then replay the cast when consuming the result.
  // Up to 64 bytes sum exactly in float32. All supported divisors are powers
  // of two, so serial accumulation gives the same statistic as the tree reduction.
  Map(const Region &r, int reduction, bool mean, const hc::SyncCreateCtx &ctx)
      : stream(ctx.stream), count(r.stages[reduction].output.num_elements()),
        blocks(static_cast<unsigned>(std::min<size_t>(65535, (count + 255) / 256))),
        broadcast(true), ports{0} {
    const auto &cast = *r.stages[r.stages[reduction].args.front()].scalar;
    const auto &op   = *r.stages.back().scalar;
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
                    r.stages.back().args.front() == reduction ? "reduced, value" : "value, reduced");
    kernel = jit::compile_map(source);
  }

  Map(const Region &r, std::span<const int> exports, const hc::SyncCreateCtx &ctx,
      std::span<const int> sums = {})
      : stream(ctx.stream), count(r.stages.back().output.num_elements()),
        output_count(exports.size()) {
    // Keep graph port IDs in the source and use the same compact ABI for every entry point.
    for (size_t i = 0; i < r.inputs.size(); ++i)
      if (ctx.constant_scalars.empty() || !ctx.constant_scalars[i])
        ports.push_back(i);
    if (!sums.empty()) {
      count        = r.desc(r.stages[sums.front()].args.front()).num_elements();
      blocks       = GlobalSum::blocks(count);
      sum_partials = curaii::make_unique_device_ptr<float>(sums.size() * blocks, stream);
      Generator gen{r, ctx.constant_scalars, ports, exports};
      kernel = jit::compile_map(gen.source(false, sums));
      jit::check_driver(cuModuleGetFunction(&first_pass, kernel->handle, "sum_tiles"));
      return;
    }
    plane = r.plane_sum >= 0;
    size_t pixels = plane ? 32 : 256;
    blocks = static_cast<unsigned>(std::min<size_t>(65535, (count + pixels - 1) / pixels));
    if (r.reduction >= 0) {
      partial = curaii::make_unique_device_ptr<float2>(extrema::tiles, stream);
      int device{}, supported{}, sms{};
      CUDA_CHECK(cudaGetDevice(&device));
      CUDA_CHECK(cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch, device));
      CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
      if (supported && count <= extrema::max_samples) {
        try {
          Generator gen{r, ctx.constant_scalars, ports, exports};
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
    Generator gen{r, ctx.constant_scalars, ports, exports};
    kernel = jit::compile_map(gen.source(false));
    if (partial) {
      blocks = std::min(blocks, extrema::tiles);
      jit::check_driver(cuModuleGetFunction(&first_pass, kernel->handle, "extrema"));
    }
  }
  std::string_view execution_path() const override {
    if (plane)
      return "cuda-map-plane-sum";
    if (sum_partials)
      return "cuda-map-sums";
    if (broadcast)
      return "cuda-reduce-broadcast";
    if (!partial)
      return "cuda-map";
    return grid ? "extrema-grid" : "extrema-two-pass";
  }

  void launch(std::span<hc::TView> in, std::span<hc::TView> out, cudaStream_t queue) {
    if (out.size() != output_count)
      throw std::invalid_argument("Unexpected NumPy map output count");
    std::vector<void *> ptrs, args;
    ptrs.reserve(ports.size() + out.size());
    args.reserve(ports.size() + out.size() + 2);
    for (auto port : ports)
      ptrs.push_back(in[port].data());
    for (auto &slot : out)
      ptrs.push_back(slot.data());
    for (auto &p : ptrs)
      args.push_back(&p);
    auto n = count;
    args.push_back(&n);
    void *table = sum_partials ? static_cast<void *>(sum_partials.get()) : partial.get();
    if (table)
      args.push_back(&table);
    auto run = [&](CUfunction f, unsigned grid_size) {
      jit::check_driver(
          cuLaunchKernel(f, grid_size, 1, 1, 256, 1, 1, 0, queue, args.data(), nullptr));
    };
    if (sum_partials) {
      static_assert(GlobalSum::threads == 256);
      run(first_pass, blocks);
      n = blocks;
      run(kernel->kernel, 1);
      return;
    }
    if (first_pass)
      run(first_pass, extrema::tiles);
    if (grid)
      jit::check_driver(cuLaunchCooperativeKernel(kernel->kernel, extrema::tiles, 1, 1, 256, 1, 1,
                                                  0, queue, args.data()));
    else
      run(kernel->kernel, blocks);
  }
  hc::OpResult execute(hc::SyncCtx &ctx) override {
    launch(ctx.inputs, ctx.outputs, stream);
    return hc::OpResult::Ok;
  }
  bool supports_cuda_graph() const noexcept override { return true; }
  void record_cuda_graph(hc::CudaGraphCtx &ctx) override {
    launch(ctx.inputs, ctx.outputs, ctx.stream);
  }
};
} // namespace
TaskPtr make_map(const Region &r, const hc::SyncCreateCtx &ctx) {
  const int last = static_cast<int>(r.stages.size()) - 1;
  return make_map(r, std::span{&last, 1}, ctx);
}
TaskPtr make_map(const Region &r, std::span<const int> exports, const hc::SyncCreateCtx &ctx) {
  return std::make_unique<Map>(r, exports, ctx);
}
TaskPtr make_sums(const Region &r, std::span<const int> exports, std::span<const int> reductions,
                  const hc::SyncCreateCtx &ctx) {
  return std::make_unique<Map>(r, exports, ctx, reductions);
}
TaskPtr make_broadcast(const Region &r, int reduction, bool mean, const hc::SyncCreateCtx &ctx) {
  return std::make_unique<Map>(r, reduction, mean, ctx);
}
} // namespace numpy::opt
