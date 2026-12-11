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
namespace numpy::linalg {
struct Matrix {
  cublasOperation_t op;
  int               ld;
};
Matrix matrix(const hc::TDesc &a) {
  require(a.shape.size() == 2, "matmul expects matrices");
  auto size = hc::size_of(a.dtype);
  if (a.strides[1] == size && a.strides[0] >= a.shape[1] * size)
    return {CUBLAS_OP_N, narrow(a.strides[0] / size)};
  require(a.strides[0] == size && a.strides[1] >= a.shape[0] * size, "unsupported matrix strides");
  return {CUBLAS_OP_T, narrow(a.strides[1] / size)};
}
struct Matmul {
  static Result infer(Inputs in, const Json &) {
    require(in.size() == 2, "matmul operands");
    auto &a = in[0], &b = in[1];
    matrix(a);
    matrix(b);
    require(a.dtype == b.dtype && (a.dtype == D::F32 || a.dtype == D::CF32) &&
                a.shape[1] == b.shape[0],
            "incompatible matrices");
    return result(in, {dense({a.shape[0], b.shape[1]}, a.dtype)});
  }
  static Launch prepare(const Result &r, const Json &, cudaStream_t s) {
    auto a = r.input_descs[0], b = r.input_descs[1];
    auto x = matrix(a), y = matrix(b);
    int  m = narrow(a.shape[0]), n = narrow(b.shape[1]), k = narrow(a.shape[1]);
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
        CUBLAS_CHECK(cublasSgemm(h->get(), y.op, x.op, n, m, k, &one, ptr<float>(c.inputs[1]), y.ld,
                                 ptr<float>(c.inputs[0]), x.ld, &zero, ptr<float>(c.outputs[0]),
                                 n));
      }
    };
  }
};
struct Transpose {
  const cuFloatComplex *x;
  cuFloatComplex       *y;
  size_t                n;
  Layout                l;
  __device__ void       operator()(size_t i) const { y[i] = x[l.offset((i % n) * n + i / n)]; }
};
struct Eigh {
  static Result infer(Inputs in, const Json &j) {
    require(in.size() == 1 && in[0].dtype == D::CF32, "eigh requires complex64");
    auto &a = in[0];
    require(a.shape.size() == 2 && a.shape[0] == a.shape[1], "expected square matrix");
    require(j.at("uplo") == "L" || j.at("uplo") == "U", "invalid triangle");
    return result(in, {dense({a.shape[0]}, D::F32), dense(a.shape, D::CF32)});
  }
  static Launch prepare(const Result &r, const Json &j, cudaStream_t s) {
    auto a = r.input_descs[0];
    auto h = std::make_shared<curaii::CusolverDnHandle>();
    CUSOLVER_CHECK(cusolverDnSetStream(h->get(), s));
    const int  n    = narrow(a.shape[0]);
    const auto mode = j.at("uplo") == "U" ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER;
    // Keep the batched solver path for one matrix, as in HoloVibes PCA.
    constexpr int batches = 2;
    auto          params  = std::make_shared<curaii::CusolverDnParams>();
    auto          tmp     = std::make_shared<curaii::unique_device_ptr<cuFloatComplex>>(
        curaii::make_unique_device_ptr<cuFloatComplex>(a.num_elements() * batches, s));
    auto values = std::make_shared<curaii::unique_device_ptr<float>>(
        curaii::make_unique_device_ptr<float>(size_t(n) * batches, s));
    auto info = std::make_shared<curaii::unique_device_ptr<int>>(
        curaii::make_unique_device_ptr<int>(batches, s));
    size_t device_bytes{}, host_bytes{};
    CUSOLVER_CHECK(cusolverDnXsyevBatched_bufferSize(
        h->get(), params->get(), CUSOLVER_EIG_MODE_VECTOR, mode, n, CUDA_C_32F, tmp->get(), n,
        CUDA_R_32F, values->get(), CUDA_C_32F, &device_bytes, &host_bytes, batches));
    auto scratch = std::make_shared<curaii::unique_device_ptr<std::byte>>();
    if (device_bytes)
      *scratch = curaii::make_unique_device_ptr<std::byte>(device_bytes, s);
    auto host = std::make_shared<std::vector<std::byte>>(host_bytes);
    return [=](Context &c) {
      map(a.num_elements(), s,
          Transpose{ptr<cuFloatComplex>(c.inputs[0]), tmp->get(), size_t(n), layout(a)});
      CUDA_CHECK(cudaMemsetAsync(tmp->get() + a.num_elements(), 0,
                                 a.num_elements() * sizeof(cuFloatComplex), s));
      CUSOLVER_CHECK(cusolverDnXsyevBatched(h->get(), params->get(), CUSOLVER_EIG_MODE_VECTOR, mode,
                                            n, CUDA_C_32F, tmp->get(), n, CUDA_R_32F, values->get(),
                                            CUDA_C_32F, scratch->get(), device_bytes, host->data(),
                                            host_bytes, info->get(), batches));
      CUDA_CHECK(cudaMemcpyAsync(c.outputs[0].data(), values->get(), size_t(n) * sizeof(float),
                                 cudaMemcpyDeviceToDevice, s));
      map(a.num_elements(), s,
          Transpose{tmp->get(), ptr<cuFloatComplex>(c.outputs[1]), size_t(n),
                    layout(r.output_descs[1])});
    };
  }
};
void register_nodes(hc::Registry &r) {
  bind<Matmul>(r, "numpy.matmul");
  bind<Eigh>(r, "numpy.linalg.eigh");
}
} // namespace numpy::linalg
