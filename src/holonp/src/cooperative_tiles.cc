// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#include "cooperative_tiles.hh"
#include "holoflow/runtime/detail/ptx_kernel.hh"
#include <bit>
#include <set>
#include "../../logging/console_sink.hh"

namespace holonp::fusion {
namespace {
using namespace holoflow::runtime::detail;
using core::DType;
using core::TDesc;
enum class Phase { Input, Load, Temporal, Vertical, Horizontal, Pixel, Global, Finish };

struct Stage {
  Phase                                     phase;
  std::vector<int>                          args;
  TDesc                                     desc;
  core::ITaskFactory::Pointwise             scalar;
  std::optional<core::fusion::BoxFootprint> box;
  bool                                      mean{};
};
struct Tile {
  std::vector<TDesc> inputs, outputs;
  std::vector<Stage> stages;
  std::vector<int>   exports;
  size_t             depth = 1, height = 0, width = 0;
  int                rx = 0, ry = 0;
  bool               symmetric = false, global = false, temporal = false;
};

void require(bool ok, const char *why) {
  if (!ok)
    throw std::invalid_argument(why);
}

Tile resolve(const core::Registry &registry, std::span<const TDesc> inputs,
             const nlohmann::json &recipe) {
  static const std::map<std::string, Phase> phases{
      {"load", Phase::Load},         {"temporal", Phase::Temporal},
      {"vertical", Phase::Vertical}, {"horizontal", Phase::Horizontal},
      {"pixel", Phase::Pixel},       {"global", Phase::Global},
      {"finish", Phase::Finish}};
  Tile tile;
  tile.inputs.assign(inputs.begin(), inputs.end());
  require(std::ranges::all_of(inputs, compact_device), "Tile requires contiguous device inputs");
  for (const auto &d : inputs)
    (void)cuda_type(d.dtype);
  auto geometry = [&](const TDesc &d) {
    auto h = d.shape[d.rank() - 2], w = d.shape.back();
    require(h <= INT_MAX / 4 && w <= INT_MAX / 4 && h * w <= UINT_MAX,
            "Tile image exceeds indexing range");
    require(!tile.height || (tile.height == h && tile.width == w),
            "Tile geometry differs between stages");
    tile.height = h;
    tile.width  = w;
  };
  int moments = 0, verticals = 0, horizontals = 0;
  for (const auto &item : recipe.at("stages")) {
    Stage              s{.phase = phases.at(item.at("phase").get<std::string>()),
                         .args  = item.at("args").get<std::vector<int>>()};
    std::vector<TDesc> args;
    std::vector<Phase> upstream;
    for (int id : s.args) {
      require(id >= -static_cast<int>(inputs.size()) && id < static_cast<int>(tile.stages.size()),
              "Invalid tile input binding");
      args.push_back(id < 0 ? inputs[-1 - id] : tile.stages[id].desc);
      upstream.push_back(id < 0 ? Phase::Input : tile.stages[id].phase);
    }
    const auto &factory  = registry.get_sync(item.at("kind"));
    const auto &settings = item.at("settings");
    auto        inferred = factory.infer(args, settings);
    require(inferred.output_descs.size() == 1 && compact_device(inferred.output_descs[0]),
            "Tile requires compact single-output stages");
    s.desc = inferred.output_descs[0];
    auto p = s.phase;
    if (p == Phase::Temporal || p == Phase::Global) {
      auto r = dynamic_cast<const core::fusion::Reduction *>(&factory);
      require(r && args.size() == 1 && args[0].dtype == DType::F32 && s.desc.dtype == DType::F32,
              "Tile requires F32 additive reduction");
      auto          algebra = r->reduction(settings);
      std::set<int> axes;
      for (int a : algebra.axes)
        axes.insert(a < 0 ? a + static_cast<int>(args[0].rank()) : a);
      s.mean = algebra.mean;
      if (p == Phase::Temporal) {
        require(++moments <= 2 && args[0].rank() == 3 && axes == std::set<int>{0} &&
                    !algebra.keepdims &&
                    (upstream[0] == Phase::Input || upstream[0] == Phase::Load),
                "Unsupported temporal group");
        require(!tile.temporal || tile.depth == args[0].shape.front(),
                "Temporal group sizes differ");
        geometry(args[0]);
        tile.depth    = args[0].shape.front();
        tile.temporal = true;
      } else {
        require(!tile.global && args[0].rank() == 2 &&
                    (axes.empty() || axes == std::set<int>{0, 1}) &&
                    (upstream[0] == Phase::Pixel || upstream[0] == Phase::Horizontal),
                "Unsupported global group");
        tile.global = true;
      }
    } else if (p == Phase::Vertical || p == Phase::Horizontal) {
      auto stencil = dynamic_cast<const core::fusion::Stencil *>(&factory);
      if (stencil)
        s.box = stencil->footprint(args, settings);
      require(s.box && args.size() == 1 && args[0].rank() == 2 && args[0].dtype == DType::F32 &&
                  s.desc.dtype == DType::F32 && s.box->radius >= 1 && s.box->radius <= 2,
              "Unsupported spatial footprint");
      geometry(args[0]);
      require((!verticals && !horizontals) || tile.symmetric == s.box->symmetric,
              "Tile boundary modes differ");
      tile.symmetric = s.box->symmetric;
      if (p == Phase::Vertical) {
        require(++verticals <= 2 && s.box->axis == 0 &&
                    (upstream[0] == Phase::Input || upstream[0] == Phase::Temporal),
                "Unsupported first box pass");
        tile.ry = std::max(tile.ry, s.box->radius);
      } else {
        require(++horizontals <= 2 && s.box->axis == 1 && upstream[0] == Phase::Vertical,
                "Unsupported second box pass");
        tile.rx = std::max(tile.rx, s.box->radius);
      }
    } else {
      s.scalar = factory.pointwise(args, settings);
      require(s.scalar && s.scalar->output == s.desc.dtype && !args.empty(),
              "Tile stage needs a scalar contribution");
      if (p == Phase::Pixel && s.desc.rank() == 2)
        geometry(s.desc);
      for (size_t j = 0; j < args.size(); ++j) {
        auto up = upstream[j];
        if (p == Phase::Finish)
          require(up == Phase::Global || up == Phase::Finish,
                  "Global finalizer needs completed state");
        else if (p == Phase::Load)
          require((up == Phase::Input || up == Phase::Load) && s.desc.rank() == 3 &&
                      (args[j].shape == s.desc.shape || args[j].num_elements() == 1),
                  "Unsupported temporal load or broadcast");
        else
          require((up == Phase::Input || up == Phase::Horizontal || up == Phase::Pixel) &&
                      s.desc.shape == std::vector<size_t>{tile.height, tile.width} &&
                      (args[j].num_elements() == 1 || args[j].shape == s.desc.shape),
                  "Unsupported pixel epilogue or broadcast");
      }
    }
    tile.stages.push_back(std::move(s));
  }
  require(tile.height && verticals == horizontals && (verticals || moments == 2 || tile.global),
          "Incomplete tile region");
  tile.exports = recipe.at("exports").get<std::vector<int>>();
  for (int id : tile.exports) {
    auto &s = tile.stages.at(id);
    require(s.phase != Phase::Load && s.phase != Phase::Vertical &&
                !(verticals && s.phase == Phase::Temporal),
            "Observable intermediate requires materialization");
    tile.outputs.push_back(s.desc);
  }
  require(!tile.outputs.empty(), "Tile needs an observable result");
  return tile;
}

std::string value(int id) { return std::format("v{}", id); }
std::string arg(const Tile &t, int id, std::string_view index) {
  if (id >= 0)
    return value(id);
  int port = -1 - id;
  return std::format("in{}[{}]", port, t.inputs[port].num_elements() == 1 ? "0" : index);
}
std::string expression(const Tile &t, int i, std::string_view index) {
  const auto &s = t.stages[i];
  std::string arguments;
  for (auto id : s.args) {
    if (!arguments.empty())
      arguments += ", ";
    arguments += arg(t, id, index);
  }
  return std::format("op{}::{}({})", i, s.scalar->entry, arguments);
}
std::string weight(const Stage &s) {
  return std::format("__uint_as_float({}u)", std::bit_cast<unsigned>(s.box->weight));
}

// The first spatial pass uses the primitive's explicit FMA and rounds to F32 before the second
// pass.
std::string kernel(const Tile &t, bool finish) {
  std::string code = "#include <cuComplex.h>\n#include <cuda_fp16.h>\n";
  for (int i = 0; i < t.stages.size(); ++i)
    if (auto op = t.stages[i].scalar)
      code += std::format("namespace op{} {{ {} }}\n", i, op->device_source);
  code += R"(
struct Partial {
  float sum;
  unsigned count;
};

__device__ int reflect(int x, int length) {
  int period = 2 * length;
  x %= period;
  if (x < 0) x += period;
  return x < length ? x : period - 1 - x;
}

__device__ Partial block_sum(float sum, unsigned count) {
  __shared__ Partial states[256];
  const int lane = threadIdx.x;
  states[lane] = {sum, count};
  __syncthreads();
  for (int stride = 128; stride; stride /= 2) {
    if (lane < stride) {
      states[lane].sum += states[lane + stride].sum;
      states[lane].count += states[lane + stride].count;
    }
    __syncthreads();
  }
  return states[0];
}
extern "C" __global__ void map_kernel()";
  std::vector<std::string> params;
  for (int i = 0; i < t.inputs.size(); ++i)
    params.push_back(std::format("const {}* in{}", cuda_type(t.inputs[i].dtype), i));
  for (int i = 0; i < t.outputs.size(); ++i)
    params.push_back(std::format("{}* out{}", cuda_type(t.outputs[i].dtype), i));
  if (t.global)
    params.push_back("Partial* partial");
  for (int i = 0; i < params.size(); ++i)
    code += (i ? ", " : "") + params[i];
  code += std::format(R"() {{
    constexpr int W={}, H={}, BX=32, BY=16, RX={}, RY={}, SW=BX+2*RX, SH=BY+2*RY;
    constexpr int NX=(W+BX-1)/BX, NY=(H+BY-1)/BY;
    const int lane=threadIdx.x;
)",
                      t.width, t.height, t.rx, t.ry);
  auto stores = [&](int i, std::string_view coord) {
    auto it = std::ranges::find(t.exports, i);
    if (it != t.exports.end())
      code += std::format("out{}[{}]={};\n", it - t.exports.begin(), coord, value(i));
  };
  if (finish) {
    code += R"(
      float sum = 0;
      unsigned count = 0;
      for (int block = lane; block < NX * NY; block += 256) {
        sum += partial[block].sum;
        count += partial[block].count;
      }
      auto total = block_sum(sum, count);
      if (lane != 0) return;
)";
    for (int i = 0; i < t.stages.size(); ++i) {
      const auto &s = t.stages[i];
      if (s.phase == Phase::Global)
        code += std::format("float v{}=total.sum{};\n", i, s.mean ? "/float(total.count)" : "");
      else if (s.phase == Phase::Finish)
        code += std::format("auto v{}={};\n", i, expression(t, i, "0"));
      else
        continue;
      stores(i, "0");
    }
    return code + "}";
  }
  code += "const int bx=(blockIdx.x%NX)*BX, by=(blockIdx.x/NX)*BY;\n";
  for (int i = 0; i < t.stages.size(); ++i) {
    if (t.stages[i].phase == Phase::Vertical)
      code += std::format("__shared__ float raw{0}[SW*SH], pass{0}[SW*BY];\n", i);
  }
  code += R"(
    for(int k=lane;k<SW*SH;k+=256) {
      int x=bx+k%SW-RX, y=by+k/SW-RY;
)";
  if (t.symmetric)
    code += "x=reflect(x,W); y=reflect(y,H);\n";
  code += "bool valid=x>=0 && y>=0 && x<W && y<H; size_t p=size_t(y)*W+x;\n";
  for (int i = 0; i < t.stages.size(); ++i)
    if (t.stages[i].phase == Phase::Temporal)
      code += std::format("float v{}=0;\n", i);
  if (t.temporal) {
    code += std::format("if(valid) for(size_t j=0;j<{}ULL;++j) {{size_t sample=j*size_t(W)*H+p;\n",
                        t.depth);
    for (int i = 0; i < t.stages.size(); ++i) {
      const auto &s = t.stages[i];
      if (s.phase == Phase::Load)
        code += std::format("auto v{}={};\n", i, expression(t, i, "sample"));
      if (s.phase == Phase::Temporal)
        code += std::format("v{0}=j?v{0}+{1}:{1};\n", i, arg(t, s.args[0], "sample"));
    }
    code += "}\n";
    for (int i = 0; i < t.stages.size(); ++i) {
      const auto &s = t.stages[i];
      if (s.phase != Phase::Temporal)
        continue;
      if (s.mean)
        code += std::format("v{}/=float({}ULL);\n", i, t.depth);
      if (!t.ry) {
        code += "if(valid) {\n";
        stores(i, "p");
        code += "}\n";
      }
    }
  }
  for (int i = 0; i < t.stages.size(); ++i)
    if (t.stages[i].phase == Phase::Vertical)
      code += std::format("raw{}[k]=valid?{}:0;\n", i, arg(t, t.stages[i].args.front(), "p"));
  code += "}\n";
  if (!t.ry && !t.global)
    return code + "}";
  if (t.ry)
    code += "__syncthreads();\nfor(int k=lane;k<SW*BY;k+=256){\n";
  for (int i = 0; i < t.stages.size(); ++i) {
    const auto &s = t.stages[i];
    if (s.phase == Phase::Vertical)
      code += std::format("float v{0}=0;\n#pragma unroll\nfor(int a=-{1};a<={1};++a) "
                          "v{0}=fmaf({2},raw{0}[k+(RY+a)*SW],v{0}); pass{0}[k]=v{0};\n",
                          i, s.box->radius, weight(s));
  }
  if (t.ry)
    code += "}\n__syncthreads();\n";
  code += R"(
    float sum=0;
    unsigned count=0;
    for(int k=lane;k<BX*BY;k+=256) {
      int x=k%BX, y=k/BX;
      if(bx+x>=W || by+y>=H) continue;
      size_t p=size_t(by+y)*W+bx+x;
)";
  for (int i = 0; i < t.stages.size(); ++i) {
    const auto &s = t.stages[i];
    if (s.phase == Phase::Horizontal)
      code += std::format("float v{0}=0;\n#pragma unroll\nfor(int a=-{1};a<={1};++a) "
                          "v{0}=fmaf({2},pass{3}[y*SW+x+RX+a],v{0});\n",
                          i, s.box->radius, weight(s), s.args[0]);
    else if (s.phase == Phase::Pixel)
      code += std::format("auto v{}={};\n", i, expression(t, i, "p"));
    else if (s.phase == Phase::Global) {
      code += std::format("sum+={};++count;\n", value(s.args[0]));
      continue;
    } else
      continue;
    stores(i, "p");
  }
  code += "}\n";
  if (t.global)
    code += "auto total=block_sum(sum,count); if(!lane) partial[blockIdx.x]=total;\n";
  return code + "}";
}

class TileTask final : public core::ISyncTask, public ExecutionPath {
public:
  TileTask(const Tile &t, cudaStream_t stream)
      : stream_(stream),
        blocks_(static_cast<unsigned>(((t.width + 31) / 32) * ((t.height + 15) / 16))),
        first_(compile_map(kernel(t, false))),
        path_(t.global ? (t.ry ? "cuda-box-partials" : "cuda-image-partials")
              : t.ry   ? (t.temporal ? "cuda-temporal-box" : "cuda-box")
                       : "cuda-paired-reduction") {
    if (t.global) {
      finish_  = compile_map(kernel(t, true));
      partial_ = curaii::make_unique_device_ptr<uint64_t>(blocks_);
    }
  }
  std::string_view execution_path() const override { return path_; }
  bool             supports_cuda_graph() const noexcept override { return true; }
  void             record_cuda_graph(core::CudaGraphCtx &ctx) override {
    launch(ctx.inputs, ctx.outputs, ctx.stream);
  }
  core::OpResult execute(core::SyncCtx &ctx) override {
    launch(ctx.inputs, ctx.outputs, stream_);
    return core::OpResult::Ok;
  }

private:
  void launch(std::span<core::TView> in, std::span<core::TView> out, cudaStream_t stream) {
    std::vector<void *> values, args;
    for (auto &v : in)
      values.push_back(v.data());
    for (auto &v : out)
      values.push_back(v.data());
    if (finish_)
      values.push_back(partial_.get());
    for (auto &v : values)
      args.push_back(&v);
    check_driver(
        cuLaunchKernel(first_->kernel, blocks_, 1, 1, 256, 1, 1, 0, stream, args.data(), nullptr));
    if (finish_)
      check_driver(
          cuLaunchKernel(finish_->kernel, 1, 1, 1, 256, 1, 1, 0, stream, args.data(), nullptr));
  }
  cudaStream_t                        stream_;
  unsigned                            blocks_;
  std::shared_ptr<PtxKernel>          first_, finish_;
  std::string                         path_;
  curaii::unique_device_ptr<uint64_t> partial_;
};

// All contributions in a tile are pure, single-output tasks. Keep the original program
// executable if the driver cannot instantiate the generated kernel on this device.
class MaterializedTile final : public core::ISyncTask, public ExecutionPath {
public:
  MaterializedTile(const Tile &tile, const core::Registry &registry, const nlohmann::json &recipe,
                   const core::SyncCreateCtx &ctx) {
    for (size_t i = 0; i < tile.stages.size(); ++i) {
      auto              &stage = tile.stages[i];
      auto              &item  = recipe.at("stages")[i];
      std::vector<TDesc> args;
      for (auto id : stage.args)
        args.push_back(id < 0 ? tile.inputs[-1 - id] : tile.stages[id].desc);
      auto task   = registry.get_sync(item.at("kind")).create(args, item.at("settings"), ctx);
      auto port   = std::ranges::find(tile.exports, static_cast<int>(i));
      int  output = port == tile.exports.end() ? -1 : static_cast<int>(port - tile.exports.begin());
      steps_.push_back({stage.args, output,
                        output < 0 ? std::make_unique<core::Tensor>(stage.desc) : nullptr,
                        std::move(task)});
    }
  }
  std::string_view execution_path() const override { return "tile-primitive-fallback"; }
  core::OpResult   execute(core::SyncCtx &ctx) override {
    std::vector<core::TView> values;
    for (auto &s : steps_) {
      std::vector<core::TView> in;
      for (auto id : s.args)
        in.push_back(id < 0 ? ctx.inputs[-1 - id] : values[id]);
      values.push_back(s.temp ? s.temp->view() : ctx.outputs[s.output]);
      auto call    = ctx;
      call.inputs  = in;
      call.outputs = std::span(&values.back(), 1);
      auto result  = s.task->execute(call);
      if (result != core::OpResult::Ok)
        return result;
    }
    return core::OpResult::Ok;
  }

private:
  struct Step {
    std::vector<int>                 args;
    int                              output;
    std::unique_ptr<core::Tensor>    temp;
    std::unique_ptr<core::ISyncTask> task;
  };
  std::vector<Step> steps_;
};
} // namespace

core::InferResult infer_tile(const core::Registry &registry, std::span<const TDesc> inputs,
                             const nlohmann::json &recipe) {
  auto tile = resolve(registry, inputs, recipe);
  return {tile.inputs,
          tile.outputs,
          {},
          std::vector<bool>(inputs.size(), false),
          std::vector<bool>(tile.outputs.size(), false),
          core::TaskKind::Sync};
}
std::unique_ptr<core::ISyncTask> build_tile(const core::Registry      &registry,
                                            std::span<const TDesc>     inputs,
                                            const nlohmann::json      &recipe,
                                            const core::SyncCreateCtx &ctx) {
  auto tile = resolve(registry, inputs, recipe);
  try {
    return std::make_unique<TileTask>(tile, ctx.stream);
  } catch (const std::runtime_error &error) {
    holoflow::logging::sink_diagnostics()->warn("Cooperative tile setup failed, using primitive tasks: {}", error.what());
    return std::make_unique<MaterializedTile>(tile, registry, recipe, ctx);
  }
}
} // namespace holonp::fusion
