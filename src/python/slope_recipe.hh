// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "holoflow/runtime/compiler.hh"
#include "holotask/syncs/filter2d.hh"
#include "holotask/syncs/slope_model.hh"

#include <cmath>
#include <limits>
#include <numbers>

namespace holoflow::python {
namespace slope {

using Json                = nlohmann::json;
using Shape               = std::vector<size_t>;
using Index               = uint32_t;
using Vertex              = runtime::GraphPlan::vertex_descriptor;
using Port                = std::pair<Vertex, int>;
constexpr auto recipe_key = "_slope_recipe";

struct Step {
  std::string         kind;
  std::vector<size_t> inputs;
  Json                settings;
};

struct Recipe {
  // Slot zero is the external input. Every emitted operation has one output.
  std::vector<Step>   steps;
  std::vector<size_t> outputs;

  size_t op(std::string kind, std::vector<size_t> inputs, Json settings = Json::object()) {
    steps.push_back({std::move(kind), std::move(inputs), std::move(settings)});
    return steps.size();
  }

  size_t reshape(size_t x, Shape shape, bool copy = false) {
    return op("Reshape", {x}, {{"shape", std::move(shape)}, {"copy", copy}});
  }

  template <typename T>
  size_t array(Shape shape, std::vector<T> values, const char *dtype = "F32") {
    return op("ArrayLiteral", {},
              {{"shape", std::move(shape)}, {"dtype", dtype}, {"values", std::move(values)}});
  }

  size_t indices(const std::vector<size_t> &values) {
    std::vector<Index> indexes;
    indexes.reserve(values.size());
    for (auto value : values)
      indexes.push_back(static_cast<Index>(value));
    return array({values.size()}, std::move(indexes), "U32");
  }

  size_t scalar(float value) {
    return op("AsArray", {}, {{"value", value}, {"dtype", "F32"}, {"device", "Device"}});
  }

  size_t sum(size_t x, std::vector<int> axes, bool keepdims = false) {
    return op("Sum", {x}, {{"axis", std::move(axes)}, {"keepdims", keepdims}});
  }

  size_t mean(size_t x, std::vector<int> axes, bool keepdims = false) {
    return op("Mean", {x}, {{"axis", std::move(axes)}, {"keepdims", keepdims}});
  }

  size_t fft(size_t x, bool inverse) {
    return op("FFT2", {x}, {{"axes", {-2, -1}}, {"norm", "backward"}, {"inverse", inverse}});
  }
};

inline bool same_desc(const core::TDesc &a, const core::TDesc &b) {
  return a.shape == b.shape && a.dtype == b.dtype && a.mem_loc == b.mem_loc &&
         a.strides == b.strides && a.offset == b.offset;
}

inline bool packed(const core::TDesc &desc) {
  return same_desc(desc, core::TDesc(desc.shape, desc.dtype, desc.mem_loc, desc.offset));
}

inline void check_index_range(size_t count) {
  if (count > 0 && count - 1 > std::numeric_limits<Index>::max())
    throw std::invalid_argument("Slope decomposition exceeds the U32 index range");
}

struct CorrelationWindow {
  std::vector<uint8_t> mask;
  std::vector<float>   taper;
  size_t               count = 0;
};

inline CorrelationWindow
correlation_window(size_t height, size_t width,
                   const holotask::syncs::CrossCorrelation2Settings::Ellipse &roi) {
  const float       angle = roi.angle * (std::numbers::pi_v<float> / 180.0f);
  const float       c = std::cos(angle), s = std::sin(angle);
  CorrelationWindow window{std::vector<uint8_t>(height * width),
                           std::vector<float>(height * width)};
  for (size_t y = 0; y < height; ++y) {
    for (size_t x = 0; x < width; ++x) {
      const auto  i        = y * width + x;
      const float dx       = (static_cast<float>(x) + 0.5f) / static_cast<float>(width) - roi.cx;
      const float dy       = (static_cast<float>(y) + 0.5f) / static_cast<float>(height) - roi.cy;
      const float xr       = c * dx + s * dy;
      const float yr       = -s * dx + c * dy;
      const float distance = (xr * xr) / (roi.rx * roi.rx) + (yr * yr) / (roi.ry * roi.ry);
      if (distance <= 1.0f) {
        window.mask[i]  = 1;
        window.taper[i] = 0.5f * (1.0f + std::cos(std::numbers::pi_v<float> * std::sqrt(distance)));
        ++window.count;
      }
    }
  }
  return window;
}

inline size_t preprocess(Recipe &r, size_t images, size_t height, size_t width,
                         const holotask::syncs::CrossCorrelation2Settings::Ellipse &roi) {
  auto       window = correlation_window(height, width, roi);
  const auto mask   = r.array({height, width}, std::move(window.mask), "U8");
  const auto zero   = r.scalar(0.0f);
  const auto masked = r.op("Where", {mask, images, zero});
  const auto average =
      r.op("Divide", {r.sum(masked, {-2, -1}, true),
                      r.scalar(static_cast<float>(std::max(window.count, size_t{1})))});
  const auto centered = r.op("Subtract", {images, average});
  const auto tapered =
      r.op("Multiply", {centered, r.array({height, width}, std::move(window.taper))});
  const auto spatial = r.op("Where", {mask, tapered, zero});
  return r.fft(r.op("Conversion", {spatial}, {{"target", "CF32"}, {"strategy", "Real"}}), false);
}

inline size_t correlation(Recipe &r, size_t moving, size_t reference) {
  const auto power       = r.op("Multiply", {moving, r.op("Conj", {reference})});
  const auto magnitude   = r.op("Abs", {power});
  const auto valid       = r.op("Greater", {magnitude}, {{"value", 1e-12f}});
  const auto denominator = r.op("Where", {valid, magnitude, r.scalar(1.0f)});
  const auto normalized  = r.op("Divide", {power, denominator});
  // Where has matching branch dtypes. A real zero converted to CF32 is (0, 0).
  const auto zero =
      r.op("Conversion", {r.scalar(0.0f)}, {{"target", "CF32"}, {"strategy", "Real"}});
  return r.op("Real", {r.fft(r.op("Where", {valid, normalized, zero}), true)});
}

inline std::pair<size_t, size_t> coordinates(Recipe &r, size_t height, size_t width) {
  std::vector<float> x(height * width), y(height * width);
  const auto         signed_coordinate = [](size_t i, size_t size) {
    return static_cast<float>(static_cast<int64_t>(i) -
                              (i < (size + 1) / 2 ? 0 : static_cast<int64_t>(size)));
  };
  for (size_t row = 0; row < height; ++row)
    for (size_t col = 0; col < width; ++col) {
      x[row * width + col] = signed_coordinate(col, width);
      y[row * width + col] = signed_coordinate(row, height);
    }
  return {r.array({height * width}, std::move(x)), r.array({height * width}, std::move(y))};
}

inline size_t peak_shifts(Recipe &r, size_t maps, size_t count, size_t height, size_t width,
                          std::pair<size_t, size_t> coords) {
  const Shape flat{count, height * width};
  const auto  flattened = r.reshape(maps, flat);
  const auto  peak =
      r.op("Argmax", {flattened}, {{"axis", -1}, {"keepdims", true}, {"wide_indices", true}});
  const auto center       = r.op("TakeAlongAxis", {flattened, peak});
  const auto twice_center = r.op("Multiply", {center, r.scalar(2.0f)});
  const auto refine       = [&](size_t coordinate, int dy, int dx) {
    const auto neighbor = [&](int sign) {
      const auto shifted = r.op("Roll", {maps}, {{"shift_y", sign * dy}, {"shift_x", sign * dx}});
      return r.op("TakeAlongAxis", {r.reshape(shifted, flat), peak});
    };
    const auto minus       = neighbor(1);
    const auto plus        = neighbor(-1);
    const auto denominator = r.op("Add", {r.op("Subtract", {minus, twice_center}), plus});
    const auto valid       = r.op("Greater", {r.op("Abs", {denominator})}, {{"value", 1e-9f}});
    const auto safe        = r.op("Where", {valid, denominator, r.scalar(1.0f)});
    const auto numerator   = r.op("Multiply", {r.op("Subtract", {minus, plus}), r.scalar(0.5f)});
    const auto delta = r.op("Where", {valid, r.op("Divide", {numerator, safe}), r.scalar(0.0f)});
    return r.op("Add", {r.op("Take", {coordinate, peak}), delta});
  };
  return r.op("Concatenate", {refine(coords.first, 0, 1), refine(coords.second, 1, 0)},
              {{"axis", 1}});
}

inline Recipe measurement(const core::TDesc &input, const Json &params) {
  using namespace holotask::syncs;
  (void)ShackHartmannSlopesFactory{}.infer(std::span(&input, 1), params);
  const auto settings = params.get<ShackHartmannSlopeSettings>();
  const auto sy = input.shape[1], sx = input.shape[2];
  const auto height = input.shape[3], width = input.shape[4], count = sy * sx;
  check_index_range(count);
  check_index_range(height * width);
  const auto active   = active_shack_hartmann_samples(input, settings);
  const auto n        = active.size();
  const bool pairwise = settings.mode == ShackHartmannSlopeMode::FullPairwise;

  Recipe     r;
  const auto images         = r.reshape(0, {count, height, width}, !packed(input));
  const auto active_indices = r.indices(active);
  const auto spectra = preprocess(r, pairwise ? r.op("Take", {images, active_indices}) : images,
                                  height, width, settings.correlation_roi);
  const auto coords  = coordinates(r, height, width);
  const auto scale =
      r.array<float>({2}, {settings.lambda / (static_cast<float>(width) * settings.dx),
                           settings.lambda / (static_cast<float>(height) * settings.dy)});
  size_t              slopes;
  size_t              maps = 0;
  std::vector<size_t> shift_batches;
  if (!pairwise) {
    const auto center_index     = r.indices({(sy / 2) * sx + sx / 2});
    maps                        = correlation(r, spectra, r.op("Take", {spectra, center_index}));
    const auto           shifts = peak_shifts(r, maps, count, height, width, coords);
    const auto           bias   = r.op("Take", {shifts, center_index});
    const auto           scaled = r.op("Multiply", {r.op("Subtract", {shifts, bias}), scale});
    const auto           mean   = r.mean(r.op("Take", {scaled, active_indices}), {0}, true);
    std::vector<uint8_t> mask(count);
    for (auto i : active)
      mask[i] = 1;
    slopes = r.op("Where", {r.array({count, 1}, std::move(mask), "U8"),
                            r.op("Subtract", {scaled, mean}), r.scalar(0.0f)});
  } else {
    auto                accum    = r.array<float>({n, 2}, std::vector<float>(2 * n));
    const auto          negative = r.scalar(-1.0f);
    const auto          capacity = std::min(settings.pair_batch_size, n * (n - 1) / 2);
    std::vector<size_t> sources, destinations;
    sources.reserve(capacity);
    destinations.reserve(capacity);
    const auto flush = [&] {
      const auto i = r.indices(sources), j = r.indices(destinations);
      const auto cross = correlation(r, r.op("Take", {spectra, i}), r.op("Take", {spectra, j}));
      const auto shifts =
          r.op("Multiply", {peak_shifts(r, cross, sources.size(), height, width, coords), scale});
      accum = r.op("AddAt", {accum, i, shifts});
      accum = r.op("AddAt", {accum, j, r.op("Multiply", {shifts, negative})});
      if (settings.output_pair_shifts)
        shift_batches.push_back(shifts);
      sources.clear();
      destinations.clear();
    };
    for (size_t i = 0; i < n; ++i)
      for (size_t j = i + 1; j < n; ++j) {
        sources.push_back(i);
        destinations.push_back(j);
        if (sources.size() == capacity)
          flush();
      }
    if (!sources.empty())
      flush();

    const auto recovered = r.op("Divide", {accum, r.scalar(static_cast<float>(n))});
    const auto gauged    = r.op("Subtract", {recovered, r.mean(recovered, {0}, true)});
    slopes               = r.op("AddAt", {r.array<float>({count, 2}, std::vector<float>(2 * count)),
                                          active_indices, gauged});
  }
  size_t shifts = 0;
  if (settings.output_pair_shifts)
    shifts = shift_batches.size() == 1
                 ? shift_batches.front()
                 : r.op("Concatenate", std::move(shift_batches), {{"axis", 0}});
  r.outputs.push_back(r.reshape(slopes, {1, sy, sx, 2}));
  if (settings.output_pair_shifts)
    r.outputs.push_back(r.reshape(shifts, {1, n * (n - 1) / 2, 2}));
  if (settings.output_xcorr_maps)
    r.outputs.push_back(r.reshape(maps, input.shape));
  return r;
}

inline Recipe fit(const core::TDesc &input, const Json &params) {
  using namespace holotask::syncs;
  (void)ZernikeFromSlopesFactory{}.infer(std::span(&input, 1), params);
  const auto settings = params.get<ZernikeFromSlopesSettings>();
  const auto count    = input.shape[1] * input.shape[2];
  check_index_range(count);
  auto       model = make_zernike_fit_model(input, settings);
  const auto n = model.observable_positions.size(), m = 2 * model.active_samples.size();
  const auto k    = settings.indexes.size();
  const bool host = input.mem_loc == core::MemLoc::Host;

  Recipe r;
  auto   slopes = r.reshape(0, {count, 2}, !packed(input));
  if (host)
    slopes = r.op("Memcpy", {slopes}, {{"target", "Device"}});
  const auto samples = r.op("Take", {slopes, r.indices(model.active_samples)});
  size_t     coefficients;
  if (n == 0) {
    // Keep an input dependency so a zero-only mode selection still emits once per input.
    const auto value = r.reshape(r.op("Take", {r.reshape(samples, {m}), r.indices({0})}), {1});
    coefficients     = r.op("Where", {r.array<uint8_t>({1}, {0}, "U8"), value,
                                      r.array<float>({k}, std::vector<float>(k))});
  } else {
    const auto derivatives = r.array({n, m}, std::move(model.derivatives_transposed));
    const auto rhs =
        r.op("Matmul", {derivatives, r.reshape(samples, {m, 1})}, {{"math_mode", "default"}});
    const auto          gram     = r.array({n, n}, std::move(model.regularized_gram));
    const auto          solution = r.op("Solve", {gram, r.reshape(rhs, {n})},
                                        {{"pivot_tolerance", 1e-12f}, {"zero_on_singular", true}});
    const auto          radians  = r.op("Multiply", {solution, r.scalar(model.radians_per_meter)});
    std::vector<size_t> order(k, n);
    for (size_t i = 0; i < n; ++i)
      order[model.observable_positions[i]] = i;
    coefficients = r.op(
        "Take", {r.op("Concatenate", {radians, r.scalar(0.0f)}, {{"axis", 0}}), r.indices(order)});
  }
  if (host)
    coefficients = r.op("Memcpy", {coefficients}, {{"target", "Host"}});
  r.outputs.push_back(r.reshape(coefficients, {1, 1, k}));
  return r;
}

inline Json filter_response(const core::TDesc &input, const Json &params) {
  using namespace holotask::syncs;
  (void)Filter2DFactory{}.infer(std::span(&input, 1), params);
  const auto config = params.get<Filter2DSettings>();
  const auto h = input.shape[input.rank() - 2], w = input.shape.back();
  if (!h || !w)
    throw std::invalid_argument("Filter2D needs nonempty spatial axes");
  const bool         complex = input.dtype == core::DType::CF32;
  const auto         columns = complex ? w : w / 2 + 1;
  std::vector<float> values(h * columns);
  const auto         lowpass = [](float radius, int cutoff, int transition) {
    const auto start = static_cast<float>(cutoff);
    const auto width = static_cast<float>(transition);
    if (radius < start)
      return 1.0f;
    if (transition && radius < start + width)
      return std::cos((radius - start) / width * std::numbers::pi_v<float> / 2.0f);
    return 0.0f;
  };
  for (size_t y = 0; y < h; ++y) {
    for (size_t x = 0; x < columns; ++x) {
      float fx = static_cast<float>(x);
      float fy = static_cast<float>(y);
      if (complex) {
        // The native quadrant swap leaves the final row and column of odd grids intact.
        if (x < 2 * (w / 2) && y < 2 * (h / 2)) {
          fx = static_cast<float>((x + w / 2) % (2 * (w / 2)));
          fy = static_cast<float>((y + h / 2) % (2 * (h / 2)));
        }
        fx -= static_cast<float>(w) / 2.0f;
        fy -= static_cast<float>(h) / 2.0f;
      } else if (y > h / 2) {
        fy -= static_cast<float>(h);
      }
      const auto radius       = std::hypot(fx, fy);
      values[y * columns + x] = lowpass(radius, config.r_outer, config.s_outer) *
                                (1.0f - lowpass(radius, config.r_inner, config.s_inner));
    }
  }
  return {{"input_desc", input}, {"shape", {h, columns}}, {"values", std::move(values)}};
}

inline std::string filter_response_json(const core::TDesc &input, const std::string &settings) {
  return filter_response(input, Json::parse(settings)).dump();
}

inline Recipe filter_recipe(const core::TDesc &input, const Json &params) {
  auto       response = filter_response(input, params);
  const bool complex  = input.dtype == core::DType::CF32;
  const bool half     = input.dtype == core::DType::F16;
  const auto h = input.shape[input.rank() - 2], w = input.shape.back();
  const auto inverse_norm = params.value("normalize", false) ? "backward" : "forward";
  Recipe     r;
  const auto x    = half ? r.op("Conversion", {0}, {{"target", "F32"}, {"strategy", "Real"}}) : 0;
  const auto axes = Json::array({-2, -1});
  const auto spectrum =
      complex ? r.fft(x, false) : r.op("RFFT2", {x}, {{"axes", axes}, {"norm", "backward"}});
  auto mask = r.op("ArrayLiteral", {},
                   {{"shape", response.at("shape")},
                    {"dtype", "F32"},
                    {"values", std::move(response.at("values"))}});
  if (complex) {
    const auto scale = r.op(
        "AsArray", {}, {{"value", 1.0}, {"imag", 1.0}, {"dtype", "CF32"}, {"device", "Device"}});
    mask = r.op("Multiply", {mask, scale});
  }
  const auto weighted = r.op("Multiply", {spectrum, mask});
  auto       filtered =
      complex
          ? r.op("FFT2", {weighted}, {{"axes", axes}, {"norm", inverse_norm}, {"inverse", true}})
          : r.op("IRFFT2", {weighted}, {{"axes", axes}, {"norm", inverse_norm}, {"s", {h, w}}});
  if (half)
    filtered = r.op("Conversion", {filtered}, {{"target", "F16"}, {"strategy", "Real"}});
  r.outputs.push_back(r.reshape(filtered, input.shape));
  return r;
}

inline Recipe make_recipe(const std::string &kind, const core::TDesc &input, const Json &settings) {
  Recipe result;
  if (kind == "ShackHartmannSlopes")
    result = measurement(input, settings);
  else if (kind == "ZernikeFromSlopes")
    result = fit(input, settings);
  else if (kind == "Filter2D")
    result = filter_recipe(input, settings);
  else
    throw std::invalid_argument("Unknown slope recipe");
  for (size_t i = 0; i < result.outputs.size(); ++i)
    result.steps.at(result.outputs[i] - 1).settings[recipe_key] = {
        {"kind", kind}, {"input_desc", input}, {"params", settings}, {"output", i}};
  return result;
}

inline std::string recipe_json(const std::string &kind, const core::TDesc &input,
                               const std::string &settings) {
  const auto recipe = make_recipe(kind, input, Json::parse(settings));
  Json       steps  = Json::array();
  for (const auto &step : recipe.steps)
    steps.push_back({step.kind, step.inputs, step.settings});
  return Json{{"steps", std::move(steps)}, {"outputs", recipe.outputs}}.dump();
}

inline std::string constants_json(const std::string &kind, const core::TDesc &input,
                                  const std::string &settings) {
  using namespace holotask::syncs;
  const auto params = Json::parse(settings);
  Json       result{{"input_desc", input}, {"packed", packed(input)}};
  if (kind == "ShackHartmannSlopes") {
    (void)ShackHartmannSlopesFactory{}.infer(std::span(&input, 1), params);
    const auto config = params.get<ShackHartmannSlopeSettings>();
    const auto h = input.shape[3], w = input.shape[4];
    check_index_range(input.shape[1] * input.shape[2]);
    check_index_range(h * w);
    auto window         = correlation_window(h, w, config.correlation_roi);
    result["active"]    = active_shack_hartmann_samples(input, config);
    result["mask"]      = std::move(window.mask);
    result["taper"]     = std::move(window.taper);
    result["roi_count"] = window.count;
    result["scale"]     = {config.lambda / (static_cast<float>(w) * config.dx),
                           config.lambda / (static_cast<float>(h) * config.dy)};
  } else if (kind == "ZernikeFromSlopes") {
    (void)ZernikeFromSlopesFactory{}.infer(std::span(&input, 1), params);
    check_index_range(input.shape[1] * input.shape[2]);
    auto model            = make_zernike_fit_model(input, params.get<ZernikeFromSlopesSettings>());
    result["active"]      = std::move(model.active_samples);
    result["derivatives"] = std::move(model.derivatives_transposed);
    result["gram"]        = std::move(model.regularized_gram);
    result["positions"]   = std::move(model.observable_positions);
    result["radians_per_meter"] = model.radians_per_meter;
  } else {
    throw std::invalid_argument("Unknown slope recipe");
  }
  return result.dump();
}

} // namespace slope
} // namespace holoflow::python
