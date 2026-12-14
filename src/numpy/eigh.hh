// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "curaii/cublas.hh"
#include "curaii/cuda.hh"
#include "curaii/cusolver.hh"
#include "holoflow/core/tasks.hh"
#include <memory>
#include <type_traits>

namespace numpy::linalg {
namespace hc = holoflow::core;

// The 32x32 real Jacobi solver captures a single matrix without the spare
// matrix needed by XsyevBatched. Both transposes preserve the selected triangle
// and return column eigenvectors in the row-major NumPy layout.
class Jacobi final : public hc::ISyncTask {
  cublasFillMode_t         mode_;
  curaii::CublasHandle     blas_;
  curaii::CusolverDnHandle solver_;
  std::unique_ptr<std::remove_pointer_t<syevjInfo_t>, decltype(&cusolverDnDestroySyevjInfo)>
                                   params_{nullptr, cusolverDnDestroySyevjInfo};
  curaii::unique_device_ptr<float> matrix_, workspace_;
  curaii::unique_device_ptr<int>   info_;
  int                              size_{};

  void transpose(const float *a, float *b) {
    constexpr float one = 1, zero = 0;
    CUBLAS_CHECK(
        cublasSgeam(blas_.get(), CUBLAS_OP_T, CUBLAS_OP_N, n, n, &one, a, n, &zero, a, n, b, n));
  }

  template <typename C> void enqueue(C &ctx) {
    transpose(reinterpret_cast<float *>(ctx.inputs[0].data()), matrix_.get());
    CUSOLVER_CHECK(cusolverDnSsyevjBatched(solver_.get(), CUSOLVER_EIG_MODE_VECTOR, mode_, n,
                                           matrix_.get(), n,
                                           reinterpret_cast<float *>(ctx.outputs[0].data()),
                                           workspace_.get(), size_, info_.get(), params_.get(), 1));
    transpose(matrix_.get(), reinterpret_cast<float *>(ctx.outputs[1].data()));
  }

public:
  static constexpr int n = 32;
  Jacobi(cudaStream_t s, cublasFillMode_t mode) : mode_(mode) {
    CUBLAS_CHECK(cublasSetStream(blas_.get(), s));
    CUSOLVER_CHECK(cusolverDnSetStream(solver_.get(), s));
    syevjInfo_t p{};
    CUSOLVER_CHECK(cusolverDnCreateSyevjInfo(&p));
    params_.reset(p);
    CUSOLVER_CHECK(cusolverDnXsyevjSetSortEig(p, 1));
    CUSOLVER_CHECK(cusolverDnXsyevjSetMaxSweeps(p, 100));
    matrix_     = curaii::make_unique_device_ptr<float>(n * n, s);
    info_       = curaii::make_unique_device_ptr<int>(1, s);
    auto values = curaii::make_unique_device_ptr<float>(n, s);
    CUSOLVER_CHECK(cusolverDnSsyevjBatched_bufferSize(solver_.get(), CUSOLVER_EIG_MODE_VECTOR,
                                                      mode_, n, matrix_.get(), n, values.get(),
                                                      &size_, p, 1));
    workspace_ = curaii::make_unique_device_ptr<float>(size_, s);
  }

  const int *device_info() const noexcept { return info_.get(); }

  bool         supports_cuda_graph() const noexcept override { return true; }
  void         record_cuda_graph(hc::CudaGraphCtx &ctx) override { enqueue(ctx); }
  hc::OpResult execute(hc::SyncCtx &ctx) override {
    enqueue(ctx);
    return hc::OpResult::Ok;
  }
};

// Keep the original solver available to the paired v2 study.
std::unique_ptr<hc::ISyncTaskFactory> make_padded_eigh_factory();
} // namespace numpy::linalg
