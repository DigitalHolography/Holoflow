// Copyright 2026 Digital Holography Foundation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "curaii/cublas.hh"
#include "curaii/cusolver.hh"
#include "detail.cuh"
#include "eigh.hh"
#include "metadata.hh"
namespace numpy::linalg {
struct Matrix {
  cublasOperation_t op;
  int               ld;
};
Matrix matrix(const hc::TDesc &a) {
  require(a.rank() == 2 || (a.rank() == 3 && a.dtype == D::F32),
          "matmul expects matrices or batches of F32 matrices");
  require(!a.has_negative_strides(), "unsupported matrix strides");
  auto size = hc::size_of(a.dtype);
  auto row  = a.rank() - 2;
  auto col  = row + 1;
  for (auto stride : a.strides)
    require(stride % size == 0, "unaligned matrix stride");
  if (size_t(a.strides[col]) == size && size_t(a.strides[row]) >= a.shape[col] * size)
    return {CUBLAS_OP_N, narrow(a.strides[row] / size)};
  require(size_t(a.strides[row]) == size && size_t(a.strides[col]) >= a.shape[row] * size,
          "unsupported matrix strides");
  return {CUBLAS_OP_T, narrow(a.strides[col] / size)};
}
struct Matmul {
  static constexpr auto primitive = opt::Primitive::matrix_product;
  static Result infer(Inputs in, const Json &) {
    require(in.size() == 2, "matmul operands");
    auto &a = in[0], &b = in[1];
    matrix(a);
    matrix(b);
    require(a.dtype == b.dtype && (a.dtype == D::F32 || a.dtype == D::CF32) &&
                a.rank() == b.rank() && a.shape.back() == b.shape[b.rank() - 2] &&
                (a.rank() == 2 || a.shape.front() == b.shape.front()),
            "incompatible matrices");
    auto shape   = a.shape;
    shape.back() = b.shape.back();
    return result(in, {dense(shape, a.dtype)});
  }
  static Launch prepare(const Result &r, const Json &, cudaStream_t s, unsigned conjugations = 0) {
    auto a = r.input_descs[0], b = r.input_descs[1];
    auto x = matrix(a), y = matrix(b);
    int  m = narrow(a.shape[a.rank() - 2]), n = narrow(b.shape.back()), k = narrow(a.shape.back());
    auto batches = a.rank() == 2 ? size_t{1} : a.shape.front();
    auto da = a.strides[0] / sizeof(float), db = b.strides[0] / sizeof(float);
    if (conjugations & 1)
      x.op = CUBLAS_OP_C;
    if (conjugations & 2)
      y.op = CUBLAS_OP_C;
    auto h = std::make_shared<curaii::CublasHandle>();
    CUBLAS_CHECK(cublasSetStream(h->get(), s));
    return [=](Context &c) {
      if (a.dtype == D::CF32) {
        cuFloatComplex one{1, 0}, zero{};
        CUBLAS_CHECK(cublasCgemm(
            h->get(), y.op, x.op, n, m, k, &one, ptr<cuFloatComplex>(c.inputs[1]), y.ld,
            ptr<cuFloatComplex>(c.inputs[0]), x.ld, &zero, ptr<cuFloatComplex>(c.outputs[0]), n));
      } else {
        float one = 1, zero = 0;
        for (size_t i = 0; i < batches; ++i)
          CUBLAS_CHECK(cublasSgemm(h->get(), y.op, x.op, n, m, k, &one,
                                   ptr<float>(c.inputs[1]) + i * db, y.ld,
                                   ptr<float>(c.inputs[0]) + i * da, x.ld, &zero,
                                   ptr<float>(c.outputs[0]) + i * m * n, n));
      }
    };
  }
};
struct TransformedMatmul : Matmul {
  static constexpr auto primitive = opt::Primitive::opaque;
  static Result infer(Inputs in, const Json &j) {
    auto     r    = Matmul::infer(in, j);
    unsigned mask = j.at("conjugations");
    require(mask < 4 && in.front().dtype == D::CF32, "Invalid transformed GEMM");
    for (unsigned i = 0; i < 2; ++i)
      require(!(mask & (1u << i)) || matrix(in[i]).op == CUBLAS_OP_T,
              "GEMM conjugation needs a transposed operand");
    return r;
  }
  static Launch prepare(const Result &r, const Json &j, cudaStream_t s) {
    return Matmul::prepare(r, j, s, j.at("conjugations").get<unsigned>());
  }
};

struct MatmulHost final : Factory<Matmul>, hc::fusion::Host, opt::ProductBackend {
  bool absorbs(const hc::TDesc &a) const override {
    return a.dtype == D::CF32 && matrix(a).op == CUBLAS_OP_T;
  }
  std::unique_ptr<hc::ISyncTask> product(Inputs in, unsigned transforms,
                                         const hc::SyncCreateCtx &ctx) const override {
    for (unsigned i = 0; i < 2; ++i)
      require(!(transforms & (1u << i)) || absorbs(in[i]), "unsupported matrix transform");
    return std::make_unique<Task>(Matmul::prepare(infer(in, {}), {}, ctx.stream, transforms));
  }
  explicit MatmulHost(HostPtr host) : epilogue(std::move(host)) {}
  HostPtr epilogue;

  Position    position() const override { return Position::Last; }
  bool        supports_reduction_epilogue() const override { return bool(epilogue); }
  std::string decline(const hc::fusion::ScalarChain &chain, const hc::TDesc &a, const Json &j,
                      std::span<const int> exports) const override {
    if (!chain.reduction || !epilogue)
      return "Expected a matrix reduction";
    return epilogue->decline(chain, a, j, exports);
  }
  std::unique_ptr<hc::ISyncTask> build(const hc::fusion::ScalarChain &chain, const Json &j,
                                       std::span<const int>     exports,
                                       const hc::SyncCreateCtx &ctx) const override {
    return epilogue->build(chain, j, exports, ctx);
  }
};
template <class T> struct Transpose {
  const T        *x;
  T              *y;
  size_t          n;
  Layout          l;
  __device__ void operator()(size_t i) const { y[i] = x[l.offset((i % n) * n + i / n)]; }
};
struct Eigh {
  static constexpr auto primitive = opt::Primitive::eigenbasis;
  static Result infer(Inputs in, const Json &j) {
    require(in.size() == 1 && (in[0].dtype == D::CF32 || in[0].dtype == D::F32),
            "eigh requires float32 or complex64");
    auto &a = in[0];
    require(a.shape.size() == 2 && a.shape[0] == a.shape[1], "expected square matrix");
    require(j.at("uplo") == "L" || j.at("uplo") == "U", "invalid triangle");
    return result(in, {dense({a.shape[0]}, D::F32), dense(a.shape, a.dtype)});
  }
  static Launch prepare(const Result &r, const Json &j, cudaStream_t s) {
    return r.input_descs[0].dtype == D::F32 ? solver<float>(r, j, s)
                                            : solver<cuFloatComplex>(r, j, s);
  }
  template <class T> static Launch solver(const Result &r, const Json &j, cudaStream_t s) {
    constexpr auto type = std::is_same_v<T, float> ? CUDA_R_32F : CUDA_C_32F;
    auto           a    = r.input_descs[0];
    auto           h    = std::make_shared<curaii::CusolverDnHandle>();
    CUSOLVER_CHECK(cusolverDnSetStream(h->get(), s));
    const int  n    = narrow(a.shape[0]);
    const auto mode = j.at("uplo") == "U" ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER;
    // Keep the batched solver path for one matrix, as in HoloVibes PCA.
    constexpr int batches = 2;
    auto          params  = std::make_shared<curaii::CusolverDnParams>();
    auto          tmp     = std::make_shared<curaii::unique_device_ptr<T>>(
        curaii::make_unique_device_ptr<T>(a.num_elements() * batches, s));
    auto values = std::make_shared<curaii::unique_device_ptr<float>>(
        curaii::make_unique_device_ptr<float>(size_t(n) * batches, s));
    auto info = std::make_shared<curaii::unique_device_ptr<int>>(
        curaii::make_unique_device_ptr<int>(batches, s));
    size_t device_bytes{}, host_bytes{};
    CUSOLVER_CHECK(cusolverDnXsyevBatched_bufferSize(
        h->get(), params->get(), CUSOLVER_EIG_MODE_VECTOR, mode, n, type, tmp->get(), n, CUDA_R_32F,
        values->get(), type, &device_bytes, &host_bytes, batches));
    auto scratch = std::make_shared<curaii::unique_device_ptr<std::byte>>();
    if (device_bytes)
      *scratch = curaii::make_unique_device_ptr<std::byte>(device_bytes, s);
    auto host = std::make_shared<std::vector<std::byte>>(host_bytes);
    return [=](Context &c) {
      map(a.num_elements(), s, Transpose<T>{ptr<T>(c.inputs[0]), tmp->get(), size_t(n), layout(a)});
      CUDA_CHECK(
          cudaMemsetAsync(tmp->get() + a.num_elements(), 0, a.num_elements() * sizeof(T), s));
      CUSOLVER_CHECK(cusolverDnXsyevBatched(h->get(), params->get(), CUSOLVER_EIG_MODE_VECTOR, mode,
                                            n, type, tmp->get(), n, CUDA_R_32F, values->get(), type,
                                            scratch->get(), device_bytes, host->data(), host_bytes,
                                            info->get(), batches));
      CUDA_CHECK(cudaMemcpyAsync(c.outputs[0].data(), values->get(), size_t(n) * sizeof(float),
                                 cudaMemcpyDeviceToDevice, s));
      map(a.num_elements(), s,
          Transpose<T>{tmp->get(), ptr<T>(c.outputs[1]), size_t(n), layout(r.output_descs[1])});
    };
  }
};
struct EighFactory final : Factory<Eigh> {
  std::unique_ptr<hc::ISyncTask> create(Inputs in, const Json &j,
                                        const hc::SyncCreateCtx &ctx) const override {
    auto        r = infer(in, j);
    const auto &a = r.input_descs[0];
    if (a.dtype == D::F32 && a.shape[0] == Jacobi::n && a.strides == r.output_descs[1].strides)
      return std::make_unique<Jacobi>(ctx.stream, j.at("uplo") == "U" ? CUBLAS_FILL_MODE_UPPER
                                                                      : CUBLAS_FILL_MODE_LOWER);
    return std::make_unique<Task>(Eigh::prepare(r, j, ctx.stream));
  }
};

std::unique_ptr<hc::ISyncTaskFactory> make_padded_eigh_factory() {
  return std::make_unique<Factory<Eigh>>();
}

void register_nodes(hc::Registry &r, HostPtr epilogue) {
  bind<TransformedMatmul>(r, "numpy._matmul");
  r.register_sync("numpy.matmul", std::make_unique<MatmulHost>(std::move(epilogue)));
  r.register_sync("numpy.linalg.eigh", std::make_unique<EighFactory>());
}
} // namespace numpy::linalg
