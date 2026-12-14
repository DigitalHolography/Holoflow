// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0

#include "detail.cuh"
#include "scipy/nodes.hh"

namespace scipy {
namespace {
using namespace numpy;
enum class Boundary { symmetric, reflect, edge, wrap, constant };

Boundary boundary_mode(const std::string &name) {
  if (name == "symmetric")
    return Boundary::symmetric;
  if (name == "reflect")
    return Boundary::reflect;
  if (name == "edge")
    return Boundary::edge;
  if (name == "wrap")
    return Boundary::wrap;
  if (name == "constant")
    return Boundary::constant;
  throw std::invalid_argument("unsupported correlation boundary");
}

__device__ int64_t boundary_index(int64_t index, int64_t length, Boundary mode) {
  if (index >= 0 && index < length)
    return index;
  if (mode == Boundary::constant)
    return -1;
  if (length == 1)
    return 0;
  if (mode == Boundary::edge)
    return index < 0 ? 0 : length - 1;
  const auto period = mode == Boundary::wrap
                          ? length
                          : (mode == Boundary::symmetric ? 2 * length : 2 * (length - 1));
  index %= period;
  if (index < 0)
    index += period;
  if (index < length)
    return index;
  return period - index - (mode == Boundary::symmetric ? 1 : 0);
}

struct CorrelationKernel {
  const float *image, *weights;
  float       *output;
  size_t       stride, weight_stride;
  int          length, taps, left;
  Boundary     boundary;
  float        fill;

  __device__ void operator()(size_t i) const {
    const int64_t center = (i / stride) % length;
    const auto    base   = i - center * stride;
    float         sum    = 0;
    for (int k = 0; k < taps; ++k) {
      auto j = boundary_index(center - left + k, length, boundary);
      sum    = fmaf(j < 0 ? fill : image[base + j * stride], weights[k * weight_stride], sum);
    }
    output[i] = sum;
  }
};

struct Correlate1d {
  static Result infer(Inputs in, const Json &j) {
    require(in.size() == 2 && in[0].dtype == D::F32 && compact(in[0]) && in[1].dtype == D::F32 &&
                in[1].shape.size() == 1,
            "correlate1d requires a contiguous float32 image and a float32 weight vector");
    const int d = axis(j.at("axis"), in[0].rank());
    narrow(in[0].shape[d]);
    const int taps   = narrow(in[1].shape[0]);
    const int origin = j.value("origin", 0);
    require(origin >= -(taps / 2) && origin < taps - taps / 2, "invalid correlation origin");
    boundary_mode(j.at("mode"));
    return result(in, {dense(in[0].shape, D::F32)});
  }

  static Launch prepare(const Result &r, const Json &j, cudaStream_t stream) {
    const auto &image = r.input_descs[0], &weights = r.input_descs[1];
    const int   d = axis(j.at("axis"), image.rank()), length = narrow(image.shape[d]);
    const int   taps = narrow(weights.shape[0]), left = taps / 2 + j.value("origin", 0);
    const auto  stride        = image.strides[d] / sizeof(float);
    const auto  weight_stride = weights.strides[0] / sizeof(float);
    const auto  mode          = boundary_mode(j.at("mode"));
    const float fill          = j.value("cval", 0.f);
    const auto  count         = image.num_elements();
    return [=](Context &c) {
      map(count, stream,
          CorrelationKernel{ptr<float>(c.inputs[0]), ptr<float>(c.inputs[1]),
                            ptr<float>(c.outputs[0]), stride, weight_stride, length, taps, left,
                            mode, fill});
    };
  }
};
} // namespace

void register_nodes(holoflow::core::Registry &r) {
  numpy::bind<Correlate1d>(r, "scipy.ndimage.correlate1d");
}
} // namespace scipy
