// Copyright 2026 Digital Holography Foundation
// Licensed under the Apache License, Version 2.0.

#pragma once

#include "array_collector.hh"
#include "holoflow/core/graph_spec.hh"
#include "holoflow/core/registry.hh"
#include <algorithm>
#include <boost/graph/topological_sort.hpp>
#include <optional>
#include <ranges>
#include <set>

namespace holoflow::python {

// Validate the finite subset before allocating native tasks. Counts describe tensor emissions,
// not frames: reshape and reductions change tensor shape, not the emission count.
inline core::GraphSpec prepare_finite_graph(core::GraphSpec spec, core::Registry &registry) {
  bool finite = false, collecting = false;
  for (auto v : boost::make_iterator_range(vertices(spec))) {
    finite |= spec[v].kind == "Holofile" && !spec[v].settings.value("loop", true);
    collecting |= spec[v].kind == "ArrayCollector" || spec[v].kind == "ArrayStream" ||
                  spec[v].kind == "NpyStream";
  }
  if (!finite && !collecting)
    return spec;
  if (!finite)
    throw std::invalid_argument("NumPy collection requires finite changing sources (loop=False)");
  const std::set<std::string> supported = {"semi_constant",
                                           "Holofile",
                                           "ShortTimeFresnelDiffraction",
                                           "CausalSlidingAverage",
                                           "ShackHartmannSlopes",
                                           "ZernikeFromSlopes",
                                           "ZernikePhase",
                                           "CorrectPhase",
                                           "Normalize",
                                           "Wrap2Pi",
                                           "Copy",
                                           "Transpose",
                                           "Slice",
                                           "ArrayCollector",
                                           "ArrayStream",
                                           "NpyStream",
                                           "Void",
                                           "Throughput",
                                           "LatencyStart",
                                           "LatencyEnd",
                                           "Memcpy",
                                           "Conversion",
                                           "Reshape",
                                           "Mean",
                                           "Min",
                                           "Max",
                                           "Subtract",
                                           "Divide",
                                           "numpy.scalar",
                                           "numpy.array",
                                           "numpy.arange",
                                           "numpy.exp",
                                           "numpy.astype",
                                           "numpy.copy",
                                           "numpy.reshape",
                                           "numpy.slice",
                                           "numpy.transpose",
                                           "numpy.concatenate",
                                           "numpy.pad",
                                           "numpy.min",
                                           "numpy.max",
                                           "numpy.isfinite",
                                           "numpy.greater",
                                           "numpy.argmax",
                                           "numpy.take",
                                           "numpy.take_along_axis",
                                           "numpy.where",
                                           "numpy.clip",
                                           "numpy.floor",
                                           "numpy.subtract",
                                           "numpy.add",
                                           "numpy.multiply",
                                           "numpy.divide",
                                           "scipy.ndimage.correlate1d",
                                           "numpy.square",
                                           "numpy.abs",
                                           "numpy.sum",
                                           "numpy.conj",
                                           "numpy.matmul",
                                           "numpy.linalg.eigh",
                                           "numpy.fft.fft",
                                           "numpy.fft.fft2",
                                           "numpy.fft.rfft2",
                                           "numpy.fft.irfft2",
                                           "numpy.fft.fftshift",
                                           "Matmul",
                                           "Eigh",
#ifdef HOLOFLOW_PCA_STUDIES
                                           "study.Xsyev",
                                           "study.SmDownload",
#endif
                                           "Pca",
                                           "PcaDecompositionQueue",
                                           "PcaProjection",
                                           "PcaCovariance",
                                           "SymmetricEigendecomposition",
                                           "MultiReaderBatchQueue",
                                           "PctClip",
                                           "FresnelDiffraction",
                                           "Filter2D",
                                           "Pad",
                                           "SlidingWindowView",
                                           "Correlate1d",
                                           "HoldFirst",
                                           "CorrelationPeak",
                                           "RegistrationPhaseRamp",
                                           "Sum",
                                           "RFFT2",
                                           "IRFFT2",
                                           "Flatfield",
                                           "BatchQueue",
                                           "SlidingAverage",
                                           "DualReaderBatchQueue",
                                           "Arange",
                                           "AsArray",
                                           "ArrayLiteral",
                                           "Argmax",
                                           "Concatenate",
                                           "Conj",
                                           "Real",
                                           "Where",
                                           "Take",
                                           "TakeAlongAxis",
                                           "Roll",
                                           "AddAt",
                                           "Greater",
                                           "Solve",
                                           "Meshgrid",
                                           "Square",
                                           "Add",
                                           "Multiply",
                                           "Remainder",
                                           "Exp",
                                           "FFT2",
                                           "FFT",
                                           "Sqrt",
                                           "Log",
                                           "Angle",
                                           "Isfinite",
                                           "Maximum",
                                           "Minimum",
                                           "Std",
                                           "Quantile",
                                           "Abs",
                                           "FFTShiftNp"};
  struct Metadata {
    std::vector<core::TDesc> outputs;
    std::optional<size_t>    emissions;
    bool                     constant = false;
  };
  std::vector<Metadata>                           metadata(num_vertices(spec));
  std::vector<core::GraphSpec::vertex_descriptor> topo;
  boost::topological_sort(spec, std::back_inserter(topo));
  for (auto v : std::views::reverse(topo)) {
    auto &node = spec[v];
    if (!supported.contains(node.kind))
      throw std::invalid_argument("No finite-stream contract for operator " + node.kind);
    const auto                                      degree = in_degree(v, spec);
    std::vector<core::TDesc>                        inputs(degree);
    std::vector<core::GraphSpec::vertex_descriptor> upstream(degree);
    for (auto e : boost::make_iterator_range(in_edges(v, spec))) {
      const auto port   = spec[e].in_idx;
      upstream.at(port) = source(e, spec);
      inputs.at(port)   = metadata.at(source(e, spec)).outputs.at(spec[e].out_idx);
    }
    auto &m    = metadata[v];
    // A parameter has no independent EOF or packet count.
    m.constant = node.kind == "semi_constant" || node.kind == "numpy.arange" ||
                 node.kind == "numpy.array" || node.kind == "numpy.scalar" ||
                 node.kind == "Arange" || node.kind == "AsArray" || node.kind == "ArrayLiteral";
    if (degree && node.kind != "ArrayCollector" && node.kind != "ArrayStream" &&
        node.kind != "NpyStream" && node.kind != "Void") {
      m.constant = true;
      for (auto u : upstream)
        m.constant &= metadata[u].constant;
    }
    const bool joins_independent_readers = std::ranges::any_of(
        upstream, [&](auto u) { return spec[u].kind == "MultiReaderBatchQueue"; });
    for (auto u : upstream) {
      if (metadata[u].constant)
        continue;
      if (!joins_independent_readers) {
        m.emissions = metadata[u].emissions;
        break;
      }
      if (!metadata[u].emissions)
        continue;
      if (m.emissions && m.emissions != metadata[u].emissions)
        throw std::invalid_argument("Changing input streams have unequal lengths on " + node.name);
      m.emissions = metadata[u].emissions;
    }
    if (node.kind == "Holofile") {
      if (node.settings.value("loop", true))
        throw std::invalid_argument(
            "Finite execution requires every changing source to use loop=False");
      const auto n     = node.settings.at("end_frame").get<size_t>() -
                         node.settings.at("start_frame").get<size_t>();
      const auto batch = node.settings.at("batch_size").get<size_t>();
      const auto stride =
          node.settings.contains("window_stride") && !node.settings["window_stride"].is_null()
              ? node.settings["window_stride"].get<size_t>()
              : batch;
      if (!stride || !batch)
        throw std::invalid_argument("Holofile batch size and window stride must be positive");
      m.emissions = n < batch ? 0 : 1 + (n - batch) / stride;
    } else if ((node.kind == "BatchQueue" || node.kind == "MultiReaderBatchQueue") && m.emissions) {
      m.emissions = checked_product(*m.emissions, inputs[0].shape[0]) /
                    node.settings.at("output_stride").get<size_t>();
    } else if (node.kind == "DualReaderBatchQueue" && m.emissions) {
      m.emissions = checked_product(*m.emissions, inputs[0].shape[0]);
    } else if (node.kind == "SlidingAverage") {
      if (inputs.size() > 1)
        m.emissions.reset();
      else if (m.emissions) {
        const auto discarded = node.settings.value("discard_first", size_t{0});
        const auto n         = *m.emissions > discarded ? *m.emissions - discarded : 0;
        const auto window    = node.settings.at("window_size").get<size_t>();
        m.emissions          = n >= window ? n - window + 1 : 0;
      }
    } else if (node.kind == "ArrayCollector") {
      if (metadata[upstream[0]].constant)
        throw std::invalid_argument("NumPy collector requires a changing stream");
      if (node.settings["length"].is_null()) {
        if (!m.emissions)
          throw std::invalid_argument("Cannot infer NumPy collection length; supply length=");
        node.settings["length"] = checked_product(
            *m.emissions, inputs[0].shape.at(node.settings.at("axis").get<size_t>()));
      }
      const auto       &producer = spec[upstream[0]];
      const core::TDesc packed(inputs[0].shape, inputs[0].dtype, inputs[0].mem_loc);
      node.settings["direct"] =
          node.settings.at("axis") == 0 && inputs[0].mem_loc == core::MemLoc::Host &&
          inputs[0].offset == 0 && inputs[0].strides == packed.strides &&
          out_degree(upstream[0], spec) == 1 &&
          (producer.kind == "Memcpy" ||
           (producer.kind == "Holofile" && producer.settings.at("load_kind") == "Live"));
    }
#ifdef HOLOFLOW_PCA_STUDIES
    // A CPU collector in the same section could read mapped storage before the SM stores finish.
    if (node.kind != "BatchQueue" && node.kind != "Void" &&
        std::ranges::any_of(upstream, [&](auto u) { return spec[u].kind == "study.SmDownload"; }))
      throw std::invalid_argument(
          "Insert a host BatchQueue before reading study.SmDownload output");
#endif
    const auto inferred = registry.get(node.kind).checked_infer(node.kind, inputs, node.settings);
    m.outputs           = inferred.output_descs;
    if (node.kind == "PcaDecompositionQueue" && m.emissions)
      m.emissions = *m.emissions / m.outputs[0].shape[0];
  }
  return spec;
}

} // namespace holoflow::python
