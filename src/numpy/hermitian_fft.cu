// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#include "detail.cuh"
#include "hermitian.hh"
#include "holoflow/runtime/detail/cached_lto.hh"
#include "region.hh"
#include <cmath>

namespace numpy::opt::spectral {
namespace {
using holoflow::runtime::detail::CachedLto;
using holoflow::runtime::detail::configure_callback_plan;
using Complex = cuFloatComplex;

float scale(const Json &j, const char *key, int n, bool inverse = false) {
  auto norm = j.value(key, "backward");
  require(norm == "backward" || norm == "forward" || norm == "ortho", "Invalid FFT normalization");
  if (norm == "ortho")
    return 1.f / std::sqrt(float(n));
  return inverse == (norm == "backward") ? 1.f / float(n) : 1.f;
}

// Slots may be rebound between captures. The cuFFT callerInfo address stays
// fixed while this kernel installs the current addresses on the plan stream.
struct Slots {
  void                 *sensor, *transfer, *factor, *output;
  const int            *lookup;
  const Complex        *spectrum;
  const Representative *entries;
  Complex              *products;
  float                 input_scale, output_scale, forward_scale;
};
__global__ void bind_slots(Slots *dst, Slots value) { *dst = value; }

// A plan consumes either the compact transform directly or its virtual
// expansion. For product FFTs, expand in image coordinates. For the inverse,
// S(-k,q) = conj(S(k,-q)) irrespective of symmetry of the transfer function.
CachedLto callbacks(int n, int h, int w, D sensor, bool selected, bool product, bool real,
                    bool magnitude, bool squared, bool conjugate, bool scatter) {
  int            device{};
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  std::string source = "using Sample = ";
  source += sensor == D::U8 ? "unsigned char;" : sensor == D::U16 ? "unsigned short;" : "float;";
  source += "constexpr int N=" + std::to_string(n) + ",H=" + std::to_string(h) +
            ",W=" + std::to_string(w) + ",P=H*W;";
  source += "constexpr bool selected=" + std::to_string(selected) +
            ",product=" + std::to_string(product) + ",real=" + std::to_string(real) +
            ",magnitude=" + std::to_string(magnitude) + ",squared=" + std::to_string(squared) +
            ",conjugate=" + std::to_string(conjugate) + ",scatter=" + std::to_string(scatter) + ";";
  source += R"(
struct Representative { int bin, positive, negative; };
struct Slots {
  void *sensor, *transfer, *factor, *output;
  const int *lookup;
  const float2 *spectrum;
  const Representative *entries;
  float2 *products;
  float input_scale, output_scale, forward_scale;
};
__device__ float sample(void *, unsigned long long i, void *info, void *) {
  return static_cast<Sample *>(static_cast<Slots *>(info)->sensor)[i];
}
__device__ float2 weight(void *input, unsigned long long i, void *info, void *) {
  auto &b = *static_cast<Slots *>(info);
  auto v = static_cast<float2 *>(input)[i];
  float a = static_cast<float *>(b.transfer)[i%P];
  return make_float2(v.x*b.forward_scale*a, v.y*b.forward_scale*a);
}
// Fan out directly from the preceding transform. DC, Nyquist and
// one-sided requests have at most one destination.
__device__ void products(void *, unsigned long long i, float2 v, void *info, void *) {
  auto &b = *static_cast<Slots *>(info);
  auto pair = b.entries[i/P];
  if (pair.positive < 0 && pair.negative < 0) return;
  int p = i % P;
  v.x *= b.input_scale;
  v.y *= b.input_scale;
  auto q = real ? make_float2(static_cast<float *>(b.factor)[p],0.f)
                : static_cast<float2 *>(b.factor)[p];
  float ac = v.x*q.x, bc = v.y*q.x, ad = v.x*q.y, bd = v.y*q.y;
  if (pair.positive >= 0)
    b.products[pair.positive*P+p] = real ? make_float2(ac,bc) : make_float2(ac-bd,ad+bc);
  if (pair.negative >= 0)
    b.products[pair.negative*P+p] = real ? make_float2(ac,-bc) : make_float2(ac+bd,ad-bc);
}
__device__ float2 expand(void *input, unsigned long long i, void *info, void *) {
  auto &b = *static_cast<Slots *>(info);
  int z = i / P, p = i % P;
  int index = selected ? b.lookup[z] : (z <= N/2 ? z+1 : -(N-z+1));
  bool negative = index < 0;
  int k = (negative ? -index : index) - 1;
  int x = p % W, y = p / W;
  int mirror = (y ? H-y : 0)*W + (x ? W-x : 0);
  auto data = product ? b.spectrum : static_cast<float2 *>(input);
  auto v = data[k*P + (negative && !product ? mirror : p)];
  v.x *= b.input_scale;
  v.y *= negative ? -b.input_scale : b.input_scale;
  auto side = product ? b.factor : b.transfer;
  if (real) {
    auto t = static_cast<float *>(side)[p];
    return make_float2(v.x*t,v.y*t);
  }
  auto t = static_cast<float2 *>(side)[p];
  return make_float2(v.x*t.x-v.y*t.y, v.x*t.y+v.y*t.x);
}
__device__ void save(Slots &b, int i, float2 v) {
  if (magnitude) {
    float a = hypotf(v.x, v.y);
    static_cast<float *>(b.output)[i] = squared ? a*a : a;
  } else {
    if (conjugate) v.y = -v.y;
    static_cast<float2 *>(b.output)[i] = v;
  }
}
__device__ void project(void *, unsigned long long i, float2 v, void *info, void *) {
  auto &b = *static_cast<Slots *>(info);
  v.x *= b.output_scale;
  v.y *= b.output_scale;
  if (scatter) {
    auto pair = b.entries[i/P];
    if (pair.positive >= 0) save(b, pair.positive*P+i%P, v);
    if (pair.negative >= 0) save(b, pair.negative*P+i%P, make_float2(v.x,-v.y));
  } else {
    save(b,i,v);
  }
}
)";
  return {std::move(source),
          "numpy_hermitian.cu",
          {"--std=c++17", "--relocatable-device-code=true", "-dlto",
           "-arch=compute_" + std::to_string(10 * prop.major + prop.minor)},
          true};
}

// ---- Explicit expansion and callback fallbacks --------------------------------------------------

struct Samples {
  void           *input;
  D               type;
  float          *output;
  __device__ void operator()(size_t i) const {
    output[i] = type == D::U8    ? float(static_cast<uint8_t *>(input)[i])
                : type == D::U16 ? float(static_cast<uint16_t *>(input)[i])
                                 : static_cast<float *>(input)[i];
  }
};
struct Gather {
  const Complex        *input;
  Complex              *output;
  const Representative *entries;
  int                   pixels;
  float                 factor;
  __device__ void       operator()(size_t i) const {
    auto v    = input[entries[i / pixels].bin * pixels + i % pixels];
    output[i] = {v.x * factor, v.y * factor};
  }
};
struct Plane {
  int        h, w, pixels;
  const int *lookup;

  __device__ Complex get(const Complex *input, size_t i, bool spatial) const {
    int index = lookup[i / pixels], p = int(i % pixels);
    if (index > 0)
      return input[(index - 1) * pixels + p];
    if (spatial) {
      int x = p % w, y = p / w;
      p = (y ? h - y : 0) * w + (x ? w - x : 0);
    }
    return cuConjf(input[(-index - 1) * pixels + p]);
  }
};
struct Weight {
  const Complex  *input;
  Complex        *output;
  Plane           plane;
  void           *transfer;
  bool            real, compact;
  float           factor;
  __device__ void operator()(size_t i) const {
    Complex v = compact ? input[i] : plane.get(input, i, true);
    v         = {v.x * factor, v.y * factor};
    auto p    = i % plane.pixels;
    if (real) {
      auto a    = static_cast<float *>(transfer)[p];
      output[i] = {v.x * a, v.y * a};
    } else {
      output[i] = cuCmulf(v, static_cast<Complex *>(transfer)[p]);
    }
  }
};
struct PairProducts {
  const Complex        *input;
  Complex              *output;
  const Representative *entries;
  void                 *factor;
  int                   pixels;
  bool                  real, compact;
  float                 normalization;
  __device__ void       operator()(size_t i) const {
    auto entry = entries[i / pixels];
    int  p     = int(i % pixels);
    auto v     = input[compact ? i : entry.bin * pixels + p];
    v          = {v.x * normalization, v.y * normalization};
    auto  q    = real ? make_cuFloatComplex(static_cast<float *>(factor)[p], 0.f)
                      : static_cast<Complex *>(factor)[p];
    float ac = v.x * q.x, bc = v.y * q.x, ad = v.x * q.y, bd = v.y * q.y;
    if (entry.positive >= 0)
      output[entry.positive * pixels + p] =
          real ? make_cuFloatComplex(ac, bc) : make_cuFloatComplex(ac - bd, ad + bc);
    if (entry.negative >= 0)
      output[entry.negative * pixels + p] =
          real ? make_cuFloatComplex(ac, -bc) : make_cuFloatComplex(ac + bd, ad - bc);
  }
};
struct Project {
  const Complex  *input;
  void           *output;
  Plane           plane;
  float           factor;
  bool            expand, spatial, conjugate, magnitude, square, transpose;
  __device__ void operator()(size_t i) const {
    auto v = expand ? plane.get(input, i, spatial) : input[i];
    v      = {v.x * factor, v.y * factor};
    if (transpose) {
      auto p = i % plane.pixels;
      i      = i - p + (p % plane.w) * plane.h + p / plane.w;
    }
    if (magnitude) {
      float a                         = hypotf(v.x, v.y);
      static_cast<float *>(output)[i] = square ? a * a : a;
    } else {
      static_cast<Complex *>(output)[i] = conjugate ? cuConjf(v) : v;
    }
  }
};

// ---- Independently executable representation changes --------------------------------------------

struct TemporalR2C {
  static Result infer(Inputs in, const Json &) {
    require(in.size() == 1 && in[0].rank() == 3 && in[0].dtype == D::F32 && compact(in[0]) &&
                in[0].offset % sizeof(float) == 0 && in[0].num_elements() <= INT_MAX,
            "Expected contiguous float32 temporal stack");
    auto shape = in[0].shape;
    shape[0]   = shape[0] / 2 + 1;
    return result(in, {dense(shape, D::CF32)});
  }
  static Launch prepare(const Result &r, const Json &j, cudaStream_t stream) {
    auto   handle = std::make_shared<curaii::CufftHandle>();
    int    n      = narrow(r.input_descs.front().shape[0]),
           p      = narrow(r.input_descs.front().num_elements() / n);
    int    k      = n / 2 + 1;
    size_t workspace{};
    CUFFT_CHECK(
        cufftMakePlanMany(handle->get(), 1, &n, &n, p, 1, &k, p, 1, CUFFT_R2C, p, &workspace));
    CUFFT_CHECK(cufftSetStream(handle->get(), stream));
    float  factor  = scale(j, "norm", n);
    size_t count   = r.input_descs.front().num_elements();
    auto   scratch = std::make_shared<curaii::unique_device_ptr<float>>(
        curaii::make_unique_device_ptr<float>(count, stream));
    return [=](Context &c) {
      auto *out   = ptr<Complex>(c.outputs.front());
      auto *input = ptr<float>(c.inputs.front());
      // An odd packet stride can alternate alignment across captured slots.
      if (reinterpret_cast<uintptr_t>(input) % alignof(Complex)) {
        CUDA_CHECK(cudaMemcpyAsync(scratch->get(), input, count * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
        input = scratch->get();
      }
      CUFFT_CHECK(cufftExecR2C(handle->get(), input, out));
      if (factor != 1.f)
        map(k * p, stream,
            Project{
                out, out, {0, 0, p, nullptr}, factor, false, false, false, false, false, false});
    };
  }
};

struct Reindex {
  void           *input, *output;
  Plane           plane;
  bool            spatial, real;
  __device__ void operator()(size_t i) const {
    if (!real) {
      static_cast<Complex *>(output)[i] = plane.get(static_cast<Complex *>(input), i, spatial);
      return;
    }
    int index = plane.lookup[i / plane.pixels], p = int(i % plane.pixels);
    if (index < 0 && spatial) {
      int x = p % plane.w, y = p / plane.w;
      p = (y ? plane.h - y : 0) * plane.w + (x ? plane.w - x : 0);
    }
    static_cast<float *>(output)[i] =
        static_cast<const float *>(input)[(abs(index) - 1) * plane.pixels + p];
  }
};

struct PlaneMap {
  static Result infer(Inputs in, const Json &j) {
    require(in.size() == 1 && in[0].rank() == 3 && compact(in[0]) &&
                (in[0].dtype == D::F32 || in[0].dtype == D::CF32) &&
                in[0].num_elements() <= INT_MAX,
            "Expected compact spectral planes");
    auto shape   = in[0].shape;
    auto indices = j.at("lookup").get<std::vector<int>>();
    for (auto k : indices)
      require(k != 0 && k >= -narrow(shape[0]) && k <= narrow(shape[0]), "Invalid spectral index");
    require(!indices.empty() && indices.size() <= INT_MAX / (shape[1] * shape[2]),
            "Invalid plane count");
    shape[0] = indices.size();
    return result(in, {dense(shape, in[0].dtype)});
  }
  static Launch prepare(const Result &r, const Json &j, cudaStream_t stream) {
    auto indices = j.at("lookup").get<std::vector<int>>();
    auto table   = std::make_shared<curaii::unique_device_ptr<int>>(
        curaii::make_unique_device_ptr<int>(indices.size(), stream));
    CUDA_CHECK(cudaMemcpyAsync(table->get(), indices.data(), indices.size() * sizeof(int),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto  &out = r.output_descs.front();
    int    h = narrow(out.shape[1]), w = narrow(out.shape[2]);
    size_t count   = out.num_elements();
    bool   spatial = j.at("spatial"), real = out.dtype == D::F32;
    return [=](Context &c) {
      map(count, stream,
          Reindex{c.inputs.front().data(),
                  c.outputs.front().data(),
                  {h, w, h * w, table->get()},
                  spatial,
                  real});
    };
  }
};

// ---- Planning and replay -----------------------------------------------------------------------

struct Hermitian final : hc::ISyncTask, hc::fusion::ExecutionPath {
  cudaStream_t stream;
  D            sensor;
  int          n, h, w, p, k, count, unique;
  bool  spatial, inverse, compact_inverse, product, paired, selected, transfer_real, factor_real;
  bool  magnitude, square, conjugate, transpose, compact_output, use_callbacks = false;
  float temporal_scale, forward_scale, inverse_scale, product_scale;
  curaii::unique_device_ptr<Complex>        temporal, scratch, fields;
  curaii::unique_device_ptr<int>            lookup;
  curaii::unique_device_ptr<Representative> entries;
  curaii::unique_device_ptr<Slots>          slots;
  curaii::CufftHandle                       time_plan, space_plan, inverse_plan, product_plan;

  Hermitian(Inputs in, const Json &j, bool allow_callbacks, cudaStream_t s)
      : stream(s), sensor(in[0].dtype), n(narrow(in[0].shape[0])), h(narrow(in[0].shape[1])),
        w(narrow(in[0].shape[2])), p(h * w), k(n / 2 + 1), spatial(j.contains("forward_norm")),
        inverse(j.contains("inverse_norm")),
        compact_inverse(inverse && j.at("preserved").get<bool>()),
        product(j.contains("product_norm")), paired(j.at("paired").get<bool>()),
        selected(!j.at("bins").empty()), transfer_real(inverse && in[1].dtype == D::F32),
        factor_real(product && in.back().dtype == D::F32), magnitude(j.value("abs", false)),
        square(j.value("square", false)), conjugate(j.value("conj", false)),
        transpose(j.value("transpose", false)), compact_output(j.value("compact_output", false)),
        temporal_scale(scale(j, "temporal_norm", n)), forward_scale(scale(j, "forward_norm", p)),
        inverse_scale(scale(j, "inverse_norm", p, true)),
        product_scale(scale(j, "product_norm", p)) {
    auto e = expansion(n, j.at("bins").get<std::vector<int>>());
    count  = narrow(e.lookup.size());
    unique = narrow(e.unique.size());
    // Gather compacts the plane numbers before a spatial FFT. Without it
    // the table indexes the original R2C result, even for sparse selections.
    if (!spatial) {
      for (int &index : e.lookup)
        index = index > 0 ? e.unique[index - 1].bin + 1 : -e.unique[-index - 1].bin - 1;
    }
    if (paired && !spatial) {
      // Unlike the compact inverse, the temporal transform emits every bin.
      std::vector<Representative> all(k);
      for (auto entry : e.unique)
        all[entry.bin] = entry;
      e.unique = std::move(all);
    }
    lookup  = curaii::make_unique_device_ptr<int>(count, s);
    entries = curaii::make_unique_device_ptr<Representative>(e.unique.size(), s);
    CUDA_CHECK(cudaMemcpyAsync(lookup.get(), e.lookup.data(), count * sizeof(int),
                               cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(entries.get(), e.unique.data(),
                               e.unique.size() * sizeof(Representative), cudaMemcpyHostToDevice,
                               s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    slots = curaii::make_unique_device_ptr<Slots>(1, s);
    if (!compact_output)
      temporal = curaii::make_unique_device_ptr<Complex>(k * p, s);
    // Keep the entire nominal cuFFT input/output range valid even for callbacks
    // that only read representatives or redirect stores to a real output.
    scratch = curaii::make_unique_device_ptr<Complex>(std::max(k, count) * p, s);
    if (spatial || product)
      fields = curaii::make_unique_device_ptr<Complex>(count * p, s);
    if (allow_callbacks) {
      try {
        auto lto =
            callbacks(n, h, w, sensor, selected, product, product ? factor_real : transfer_real,
                      magnitude, square, conjugate, compact_inverse && !product);
        configure(&lto);
        use_callbacks = true;
        return;
      } catch (const std::exception &error) {
        spdlog::warn("Hermitian FFT callbacks unavailable: {}", error.what());
        time_plan    = curaii::CufftHandle{};
        space_plan   = curaii::CufftHandle{};
        inverse_plan = curaii::CufftHandle{};
        product_plan = curaii::CufftHandle{};
      }
    }
    configure(nullptr);
  }

  void configure(CachedLto *lto) {
    auto make = [&](curaii::CufftHandle &plan, int planes, const char *load, const char *store) {
      bool sensor_load = &plan == &time_plan;
      auto setup       = [&] {
        void *info = slots.get();
        if (lto && load)
          CUFFT_CHECK(cufftXtSetJITCallback(plan.get(), load, lto->data(), lto->size(),
                                            sensor_load ? CUFFT_CB_LD_REAL : CUFFT_CB_LD_COMPLEX,
                                            &info));
        if (lto && store)
          CUFFT_CHECK(cufftXtSetJITCallback(plan.get(), store, lto->data(), lto->size(),
                                            CUFFT_CB_ST_COMPLEX, &info));
        size_t workspace{};
        int    dims[] = {h, w};
        if (sensor_load)
          CUFFT_CHECK(
              cufftMakePlanMany(plan.get(), 1, &n, &n, p, 1, &k, p, 1, CUFFT_R2C, p, &workspace));
        else
          CUFFT_CHECK(cufftMakePlanMany(plan.get(), 2, dims, nullptr, 1, p, nullptr, 1, p,
                                        CUFFT_C2C, planes, &workspace));
      };
      if (lto && (load || store))
        configure_callback_plan(plan, stream, {lto}, setup);
      else {
        CUFFT_CHECK(cufftSetStream(plan.get(), stream));
        setup();
      }
    };
    make(time_plan, 0, "sample", paired && !spatial ? "products" : nullptr);
    if (spatial)
      make(space_plan, unique, nullptr, nullptr);
    if (inverse)
      make(inverse_plan, compact_inverse ? unique : count, compact_inverse ? "weight" : "expand",
           paired                   ? "products"
           : !product && !transpose ? "project"
                                    : nullptr);
    if (product)
      make(product_plan, count, paired ? nullptr : "expand", "project");
  }

  template <class Ctx> void enqueue(Ctx &c) {
    void *raw      = c.inputs[0].data();
    void *output   = c.outputs[0].data();
    void *transfer = inverse ? c.inputs[1].data() : nullptr;
    void *factor   = product ? c.inputs[c.inputs.size() - 1].data() : nullptr;
    auto *a = compact_output ? static_cast<Complex *>(output) : temporal.get(), *b = fields.get(),
         *tmp = scratch.get();
    Plane plane{h, w, p, lookup.get()};
    if (use_callbacks) {
      Slots addresses{raw,
                      transfer,
                      factor,
                      output,
                      lookup.get(),
                      a,
                      entries.get(),
                      spatial ? tmp : b,
                      product ? (inverse ? inverse_scale : temporal_scale) : forward_scale,
                      product ? product_scale : inverse_scale,
                      forward_scale};
      bind_slots<<<1, 1, 0, stream>>>(slots.get(), addresses);
      CUDA_CHECK(cudaGetLastError());
    } else {
      map(n * p, stream, Samples{raw, sensor, reinterpret_cast<float *>(tmp)});
    }
    CUFFT_CHECK(cufftXtExec(time_plan.get(), tmp, a, CUFFT_FORWARD));
    if (compact_output)
      return;
    const Complex *result        = a;
    float          normalization = temporal_scale;
    bool           expand        = true;
    if (spatial) {
      Complex *input = a;
      if (selected || temporal_scale != 1.f) {
        // Gather always uses the original temporal index.
        map(unique * p, stream, Gather{a, tmp, entries.get(), p, temporal_scale});
        input = tmp;
      }
      CUFFT_CHECK(cufftXtExec(space_plan.get(), input, b, CUFFT_FORWARD));
      result        = b;
      normalization = forward_scale;
    }
    if (inverse) {
      if (!use_callbacks)
        map((compact_inverse ? unique : count) * p, stream,
            Weight{b, tmp, plane, transfer, transfer_real, compact_inverse, forward_scale});
      auto *dst = compact_inverse ? a : use_callbacks ? tmp : b;
      CUFFT_CHECK(cufftXtExec(inverse_plan.get(), use_callbacks ? b : tmp, dst, CUFFT_INVERSE));
      if (use_callbacks && !product && !transpose)
        return;
      result        = dst;
      normalization = inverse_scale;
      expand        = compact_inverse;
    }
    if (product) {
      if (!use_callbacks)
        map((paired && !spatial ? k : unique) * p, stream,
            PairProducts{result, tmp, entries.get(), factor, p, factor_real, spatial,
                         normalization});
      // The upstream store callback must never scatter into either of its
      // nominal cuFFT buffers. Temporal uses tmp -> a, inverse uses b -> a.
      bool swapped = use_callbacks && paired && !spatial;
      CUFFT_CHECK(
          cufftXtExec(product_plan.get(), swapped ? b : tmp, swapped ? tmp : b, CUFFT_FORWARD));
      if (use_callbacks)
        return;
      result        = b;
      normalization = product_scale;
      expand        = false;
    }
    map(count * p, stream,
        Project{result, output, plane, normalization, expand, spatial && !inverse, conjugate,
                magnitude, square, transpose});
  }

  hc::OpResult execute(Context &c) override {
    enqueue(c);
    return hc::OpResult::Ok;
  }
  bool             supports_cuda_graph() const noexcept override { return true; }
  void             record_cuda_graph(hc::CudaGraphCtx &c) override { enqueue(c); }
  std::string_view execution_path() const override {
    if (compact_output)
      return use_callbacks ? "cufft-r2c-load" : "fft-r2c-separate";
    return hermitian_path(use_callbacks, product, paired, inverse && !compact_inverse);
  }
};
} // namespace

void register_compact(hc::Registry &r) {
  bind<TemporalR2C>(r, "numpy._r2c");
  bind<PlaneMap>(r, "numpy._representatives");
  bind<PlaneMap>(r, "numpy._expand");
}

hc::InferResult infer_hermitian(Inputs in, const Json &j) {
  const auto &x     = in.front();
  auto        shape = x.shape;
  require((x.dtype == D::U8 || x.dtype == D::U16 || x.dtype == D::F32) && shape[0] >= 3 &&
              shape[0] <= 65536,
          "Expected real input");
  bool spatial = j.contains("forward_norm"), inverse = j.contains("inverse_norm"),
       product = j.contains("product_norm");
  require(in.size() == size_t(1 + inverse + product) && (!inverse || spatial) &&
              (!j.at("paired").get<bool>() || product) &&
              (!product || !spatial || (inverse && j.at("preserved").get<bool>())),
          "Invalid Hermitian transforms");
  for (auto &side : in.subspan(1))
    require((side.dtype == D::F32 || side.dtype == D::CF32) &&
                side.shape == Shape{shape[1], shape[2]},
            "Expected a shared spatial operand");
  if (inverse && j.at("preserved").get<bool>())
    require(in[1].dtype == D::F32, "Compact inverse requires a real even transfer");
  auto e = expansion(narrow(shape[0]), j.at("bins").get<std::vector<int>>());
  if (j.value("compact_output", false)) {
    require(!spatial && !product && j.at("temporal_norm") == "backward" && j.at("bins").empty() &&
                !j.value("abs", false) && !j.value("transpose", false),
            "Invalid compact sensor plan");
    shape[0] = e.unique.size();
  } else
    shape[0] = e.lookup.size();
  if (j.value("transpose", false)) {
    require(!product && (!inverse || j.at("preserved").get<bool>()), "Unsupported transpose");
    std::swap(shape[1], shape[2]);
  }
  return result(in, {dense(shape, j.value("abs", false) ? D::F32 : D::CF32)});
}

TaskPtr make_hermitian(Inputs in, const Json &j, bool callbacks_enabled, cudaStream_t stream) {
  return std::make_unique<Hermitian>(in, j, callbacks_enabled, stream);
}
} // namespace numpy::opt::spectral
