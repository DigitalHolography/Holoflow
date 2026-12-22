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

#include "holonp/rfft.hh"
#include "utils/fft_common.hh"
#include "utils/tensor_common.hh"

#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuComplex.h>

#include "curaii/cuda.hh"
#include "curaii/cufft.hh"

namespace holonp {

void to_json(nlohmann::json &j, const RFFTSettings &s) {
  j = nlohmann::json{
      {"axis", s.axis},
      {"norm", s.norm},
  };
}

void from_json(const nlohmann::json &j, RFFTSettings &s) {
  if (j.contains("axis")) {
    j.at("axis").get_to(s.axis);
  } else {
    s.axis = -1;
  }

  if (j.contains("norm")) {
    j.at("norm").get_to(s.norm);
  } else {
    s.norm = FftNorm::Backward;
  }
}

namespace {

constexpr int kMaxNDim = 16;

inline void check(bool cond, const std::string &msg) {
  if (!cond) {
    throw std::invalid_argument("RFFT: " + msg);
  }
}

inline float norm_scale(FftNorm norm, size_t n_fft) {
  if (norm == FftNorm::Backward) {
    return 1.0f;
  }
  const double n = static_cast<double>(n_fft);
  if (norm == FftNorm::Forward) {
    return static_cast<float>(1.0 / n);
  }
  return static_cast<float>(1.0 / std::sqrt(n));
}

/// Load callback reading a U8 or U16 sample as a float, so camera integers go into the RFFT
/// without a separate conversion pass.
std::vector<char> load_integer_as_real_lto(holoflow::core::DType dtype) {
  const std::string src = R"(
__device__ float load_integer_as_real_callback(
    void *data, unsigned long long offset, void *callerInfo, void *sharedPtr) {
  return static_cast<float>(((const )" +
                          std::string{real_sample_type(dtype)} + R"( *)data)[offset]);
}
)";

  return compile_fft_callback_lto(src, "load_integer_as_real_callback.cu");
}

__global__ void scale_cf32_kernel(cuFloatComplex *__restrict__ data, std::int64_t n, float scale) {
  const std::int64_t idx =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<std::int64_t>(threadIdx.x);
  if (idx < n) {
    data[idx].x *= scale;
    data[idx].y *= scale;
  }
}

class RFFT : public holoflow::core::ISyncTask {
public:
  RFFT(RFFTSettings settings, holoflow::core::TDesc idesc, curaii::CufftHandle &&plan,
       size_t total_out, size_t n_fft, size_t exec_count, size_t exec_in_stride,
       size_t exec_out_stride, cudaStream_t stream, std::vector<char> load_lto)
      : settings_(std::move(settings)), idesc_(std::move(idesc)), plan_(std::move(plan)),
        total_out_(total_out), n_fft_(n_fft), exec_count_(exec_count),
        exec_in_stride_(exec_in_stride), exec_out_stride_(exec_out_stride), stream_(stream),
        load_lto_(std::move(load_lto)) {}

  holoflow::core::OpResult execute(holoflow::core::SyncCtx &ctx) override;

  const RFFTSettings          &settings() const { return settings_; }
  const holoflow::core::TDesc &idesc() const { return idesc_; }
  void                         update_stream(cudaStream_t stream) {
    if (stream_ != stream) {
      stream_ = stream;
      CUFFT_CHECK(cufftSetStream(plan_.get(), stream_));
    }
  }

private:
  RFFTSettings          settings_;
  holoflow::core::TDesc idesc_;
  curaii::CufftHandle   plan_;
  size_t                total_out_;
  size_t                n_fft_;
  size_t                exec_count_;
  size_t                exec_in_stride_;
  size_t                exec_out_stride_;
  cudaStream_t          stream_;
  std::vector<char>     load_lto_;
};

} // namespace

holoflow::core::OpResult RFFT::execute(holoflow::core::SyncCtx &ctx) {
  auto *idata = ctx.inputs[0].data();
  auto *odata = ctx.outputs[0].data();

  // U8 and U16 inputs are read by the load callback, which casts the pointer back to its type.
  auto      *in   = static_cast<std::byte *>(idata);
  auto      *out  = reinterpret_cast<cuFloatComplex *>(odata);
  const auto item = holoflow::core::size_of(idesc_.dtype);

  for (size_t i = 0; i < exec_count_; ++i) {
    auto *in_ptr  = reinterpret_cast<cufftReal *>(in + i * exec_in_stride_ * item);
    auto *out_ptr = out + i * exec_out_stride_;
    CUFFT_CHECK(cufftExecR2C(plan_.get(), in_ptr, out_ptr));
  }

  const float scale = norm_scale(settings_.norm, n_fft_);
  if (scale != 1.0f) {
    const auto    total_i64 = static_cast<std::int64_t>(total_out_);
    constexpr int block     = 256;
    const int     grid      = static_cast<int>((total_i64 + block - 1) / block);
    scale_cf32_kernel<<<grid, block, 0, stream_>>>(out, total_i64, scale);
  }

  CUDA_CHECK(cudaGetLastError());
  return holoflow::core::OpResult::Ok;
}

holoflow::core::InferResult RFFTFactory::infer(std::span<const holoflow::core::TDesc> input_descs,
                                               const nlohmann::json &jsettings) const {
  const auto settings = jsettings.get<RFFTSettings>();

  check(input_descs.size() == 1, "expected exactly 1 input");
  const auto &idesc = input_descs[0];

  check(idesc.mem_loc == holoflow::core::MemLoc::Device, "only Device tensors are supported");
  check(utils::is_c_contiguous(idesc), "input must be C-contiguous");
  check(is_real_fft_input(idesc.dtype), "input dtype must be U8, U16 or F32");

  const int ndim = static_cast<int>(idesc.shape.size());
  check(ndim > 0, "input ndim must be > 0");
  check(ndim <= kMaxNDim, "input ndim too large");

  const int axis = utils::normalize_axis(settings.axis, ndim);
  check(axis >= 0 && axis < ndim, "axis out of range");

  const auto total = utils::product_shape(idesc.shape);
  check(total > 0, "input tensor has zero elements");

  // cuFFT needs aligned input pointers, so integer samples are transformed in one call from the
  // start of the buffer: every axis before the transform axis must have size 1.
  if (idesc.dtype == holoflow::core::DType::U8 || idesc.dtype == holoflow::core::DType::U16) {
    for (int i = 0; i < axis; ++i) {
      check(idesc.shape[static_cast<size_t>(i)] == 1,
            "U8/U16 input needs size 1 on every axis before the transform axis");
    }
  }

  const auto n_fft = idesc.shape[static_cast<size_t>(axis)];
  check(n_fft > 0, "invalid FFT length");

  // holoflow::core::TDesc odesc            = idesc;
  // odesc.dtype                            = holoflow::core::DType::CF32;
  // odesc.shape[static_cast<size_t>(axis)] = n_fft / 2 + 1;
  //

  auto odesc_shape                       = idesc.shape;
  odesc_shape[static_cast<size_t>(axis)] = n_fft / 2 + 1;
  holoflow::core::TDesc odesc(odesc_shape, holoflow::core::DType::CF32,
                              holoflow::core::MemLoc::Device);

  return holoflow::core::InferResult{
      .input_descs   = {idesc},
      .output_descs  = {odesc},
      .in_place      = {},
      .owned_inputs  = {false},
      .owned_outputs = {false},
      .kind          = holoflow::core::TaskKind::Sync,
  };
}

std::unique_ptr<holoflow::core::ISyncTask>
RFFTFactory::create(std::span<const holoflow::core::TDesc> input_descs,
                    const nlohmann::json                  &jsettings,
                    const holoflow::core::SyncCreateCtx   &ctx) const {
  (void)infer(input_descs, jsettings);
  const auto settings = jsettings.get<RFFTSettings>();

  const auto &idesc    = input_descs[0];
  const auto  total_in = utils::product_shape(idesc.shape);
  const int   ndim     = static_cast<int>(idesc.shape.size());

  const int axis = utils::normalize_axis(settings.axis, ndim);
  check(axis >= 0 && axis < ndim, "axis out of range");

  const auto n_fft = idesc.shape[static_cast<size_t>(axis)];
  const auto n_out = n_fft / 2 + 1;
  check(n_fft > 0, "invalid FFT length");
  check(n_fft <= static_cast<size_t>(std::numeric_limits<int>::max()),
        "FFT length exceeds cuFFT limits");

  size_t outer = 1;
  for (int i = 0; i < axis; ++i) {
    outer *= idesc.shape[static_cast<size_t>(i)];
  }
  size_t inner = 1;
  for (int i = axis + 1; i < ndim; ++i) {
    inner *= idesc.shape[static_cast<size_t>(i)];
  }

  const auto kIntMax = static_cast<size_t>(std::numeric_limits<int>::max());
  check(inner > 0, "invalid inner size");
  check(inner <= kIntMax, "FFT stride exceeds cuFFT limits");
  check(n_out <= kIntMax, "RFFT output length exceeds cuFFT limits");

  const bool can_loop_inner =
      (outer <= kIntMax) && (n_fft <= kIntMax / inner) && (n_out <= kIntMax / inner);
  const bool prefer_loop_inner = inner <= outer;

  int    batch_i         = 0;
  int    istride         = static_cast<int>(inner);
  int    idist           = 0;
  int    ostride         = static_cast<int>(inner);
  int    odist           = 0;
  size_t exec_count      = 0;
  size_t exec_in_stride  = 0;
  size_t exec_out_stride = 0;

  if (can_loop_inner && prefer_loop_inner) {
    batch_i         = static_cast<int>(outer);
    idist           = static_cast<int>(n_fft * inner);
    odist           = static_cast<int>(n_out * inner);
    exec_count      = inner;
    exec_in_stride  = 1;
    exec_out_stride = 1;
  } else {
    check(inner <= kIntMax, "FFT batch exceeds cuFFT limits");
    batch_i         = static_cast<int>(inner);
    idist           = 1;
    odist           = 1;
    exec_count      = outer;
    exec_in_stride  = n_fft * inner;
    exec_out_stride = n_out * inner;
  }

  int    rank       = 1;
  int    n[1]       = {static_cast<int>(n_fft)};
  int    inembed[1] = {static_cast<int>(n_fft)};
  int    onembed[1] = {static_cast<int>(n_out)};
  size_t work_size  = 0;

  curaii::CufftHandle plan;
  CUFFT_CHECK(cufftSetStream(plan.get(), ctx.stream));
  std::vector<char> load_lto;
  if (idesc.dtype != holoflow::core::DType::F32) {
    load_lto = load_integer_as_real_lto(idesc.dtype);
    CUFFT_CHECK(cufftXtSetJITCallback(plan.get(), "load_integer_as_real_callback", load_lto.data(),
                                      load_lto.size(), CUFFT_CB_LD_REAL, nullptr));
  }
  CUFFT_CHECK(cufftMakePlanMany(plan.get(), rank, n, inembed, istride, idist, onembed, ostride,
                                odist, CUFFT_R2C, batch_i, &work_size));

  const size_t total_out = (total_in / n_fft) * n_out;

  return std::unique_ptr<holoflow::core::ISyncTask>(
      new RFFT(settings, idesc, std::move(plan), total_out, n_fft, exec_count, exec_in_stride,
               exec_out_stride, ctx.stream, std::move(load_lto)));
}

std::unique_ptr<holoflow::core::ISyncTask>
RFFTFactory::update(std::unique_ptr<holoflow::core::ISyncTask> old_task,
                    std::span<const holoflow::core::TDesc>     input_descs,
                    const nlohmann::json                      &jsettings,
                    const holoflow::core::SyncCreateCtx       &ctx) const {
  (void)infer(input_descs, jsettings);

  auto *old_rfft = dynamic_cast<RFFT *>(old_task.get());
  if (old_rfft != nullptr && input_descs.size() == 1) {
    const auto settings = jsettings.get<RFFTSettings>();
    if (settings == old_rfft->settings() && utils::same_desc(input_descs[0], old_rfft->idesc())) {
      old_rfft->update_stream(ctx.stream);
      return old_task;
    }
  }

  return create(input_descs, jsettings, ctx);
}

} // namespace holonp
