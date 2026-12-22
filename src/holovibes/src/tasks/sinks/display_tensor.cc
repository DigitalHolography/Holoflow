// Copyright 2025 Digital Holography Foundation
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

#include "display_tensor.hh"

#include <QMetaObject>
#include <QPointer>
#include <QtGlobal>

#include <chrono>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

#include "bug.hh"
#include "cuda_runtime_api.h"
#include "curaii/cuda.hh"
#include "driver_types.h"
#include "holoflow/core/tensor.hh"
#include "logger.hh"
#include "ui/widgets/tensor_display_widget.hh"

#include <cuda_runtime.h>

namespace holovibes::tasks::sinks {

namespace {

// -------------------------------------------------------------------------------------------------
// Helpers
// -------------------------------------------------------------------------------------------------

void check(bool condition, const std::string &msg) {
  if (!condition) {
    logger()->error("[DisplayTensorFactory] {}", msg);
    throw std::invalid_argument("DisplayTensorFactory: " + msg);
  }
}

bool is_c_contiguous(const holoflow::core::TDesc &desc) {
  size_t expected = size_of(desc.dtype);
  for (size_t i = desc.rank(); i-- > 0;) {
    if (!std::cmp_equal(desc.strides[i], expected))
      return false;
    expected *= desc.shape[i];
  }
  return true;
}

bool same_desc(const holoflow::core::TDesc &a, const holoflow::core::TDesc &b) {
  return a.shape == b.shape && a.strides == b.strides && a.dtype == b.dtype &&
         a.mem_loc == b.mem_loc;
}

// -------------------------------------------------------------------------------------------------
// DisplayTensorTask
// -------------------------------------------------------------------------------------------------

class DisplayTensorTask : public holoflow::core::ISyncTask {
public:
  DisplayTensorTask(DisplayTensorSettings settings, holoflow::core::TDesc idesc,
                    QPointer<holovibes::ui::TensorDisplayWidget> widget, cudaStream_t stream);

  holoflow::core::OpResult execute(holoflow::core::SyncCtx &ctx) override;

  const holoflow::core::TDesc &idesc() const;
  const DisplayTensorSettings &settings() const;
  void                         update_stream(cudaStream_t stream);

private:
  void dispatch_to_ui(QByteArray payload, int width, int height, holoflow::core::DType dtype,
                      float z);

  DisplayTensorSettings                        settings_;
  holoflow::core::TDesc                        idesc_;
  std::chrono::steady_clock::time_point        next_refresh_;
  QPointer<holovibes::ui::TensorDisplayWidget> widget_;
  cudaStream_t                                 stream_;
};

} // namespace

void to_json(nlohmann::json &j, const DisplayTensorSettings &ds) {
  j = nlohmann::json{
      {"refresh_rate_hz", ds.refresh_rate_hz},
  };
}

void from_json(const nlohmann::json &j, DisplayTensorSettings &ds) {
  j.at("refresh_rate_hz").get_to(ds.refresh_rate_hz);
}

DisplayTensorTask::DisplayTensorTask(DisplayTensorSettings settings, holoflow::core::TDesc idesc,
                                     QPointer<holovibes::ui::TensorDisplayWidget> widget,
                                     cudaStream_t                                 stream)
    : settings_(std::move(settings)), idesc_(std::move(idesc)),
      next_refresh_(std::chrono::steady_clock::now()), widget_(std::move(widget)), stream_(stream) {
}

const holoflow::core::TDesc &DisplayTensorTask::idesc() const { return idesc_; }
const DisplayTensorSettings &DisplayTensorTask::settings() const { return settings_; }
void DisplayTensorTask::update_stream(cudaStream_t stream) { stream_ = stream; }

holoflow::core::OpResult DisplayTensorTask::execute(holoflow::core::SyncCtx &ctx) {
  if (widget_.isNull()) {
    logger()->warn("[DisplayTensorTask::execute] target widget is not available");
    return holoflow::core::OpResult::Ok;
  }

  auto now = std::chrono::steady_clock::now();
  if (now < next_refresh_) {
    return holoflow::core::OpResult::Ok;
  }
  auto delta_ms = static_cast<int>(1000 / settings_.refresh_rate_hz);
  next_refresh_ = now + std::chrono::milliseconds(delta_ms);

  auto        &input     = ctx.inputs[0];
  const auto  &desc      = input.desc;
  const size_t height    = desc.rank() == 2 ? desc.shape[0] : desc.shape[1];
  const size_t width     = desc.rank() == 2 ? desc.shape[1] : desc.shape[2];
  const size_t elt_count = width * height;
  size_t       byte_count;

  switch (desc.dtype) {
  case holoflow::core::DType::U16: {
    byte_count = 2;
  } break;

  case holoflow::core::DType::U8: {
    byte_count = 1;
  } break;

  case holoflow::core::DType::F32: {
    byte_count = 4;
  } break;

  default:
    byte_count = 1;
  }

  QByteArray payload;
  payload.resize(static_cast<qsizetype>(byte_count * elt_count));
  void *dst = payload.data();

  switch (desc.mem_loc) {
  case holoflow::core::MemLoc::Host: {
    void *src = static_cast<void *>(input.data());
    CUDA_CHECK(cudaMemcpyAsync(dst, src, byte_count * elt_count, cudaMemcpyHostToHost, stream_));
  } break;

  case holoflow::core::MemLoc::Device: {
    void *src = static_cast<void *>(input.data());
    CUDA_CHECK(cudaMemcpyAsync(dst, src, byte_count * elt_count, cudaMemcpyDeviceToHost, stream_));
  } break;
  }

  CUDA_CHECK(cudaStreamSynchronize(stream_));
  const float z =
      ctx.inputs.size() == 2 ? *reinterpret_cast<const float *>(ctx.inputs[1].data()) : 0.f;
  dispatch_to_ui(std::move(payload), static_cast<int>(width), static_cast<int>(height), desc.dtype,
                 z);
  return holoflow::core::OpResult::Ok;
}

void DisplayTensorTask::dispatch_to_ui(QByteArray payload, int width, int height,
                                       holoflow::core::DType dtype, float z) {
  if (widget_.isNull()) {
    logger()->warn("[DisplayTensorTask::dispatchToUi] target widget is not available");
    return;
  }

  QPointer<holovibes::ui::TensorDisplayWidget> safe_widget = widget_;
  QMetaObject::invokeMethod(
      widget_.data(),
      [safe_widget, payload = std::move(payload), width, height, dtype, z]() mutable {
        if (safe_widget.isNull()) {
          return;
        }
        // Bind the label to the same queued Qt payload as the image.
        if (safe_widget->property("presentedFocus").toFloat() != z) {
          safe_widget->setProperty("presentedFocus", z);
          safe_widget->setToolTip(z ? QString("Focus %1 mm").arg(z * 1000.f) : QString{});
        }
        safe_widget->presentTensor(payload, width, height, dtype);
      },
      Qt::QueuedConnection);
}

DisplayTensorFactory::DisplayTensorFactory(holovibes::ui::TensorDisplayWidget *widget)
    : widget_(widget) {
  HOLOVIBES_CHECK(widget_ != nullptr, "DisplayTensorFactory requires a valid widget pointer");
}

holoflow::core::InferResult
DisplayTensorFactory::infer(std::span<const holoflow::core::TDesc> input_descs,
                            const nlohmann::json                  &jsettings) const {
  if (input_descs.size() == 2) {
    auto        result = infer(input_descs.first(1), jsettings);
    const auto &z      = input_descs[1];
    check(z.dtype == holoflow::core::DType::F32 && z.mem_loc == holoflow::core::MemLoc::Host &&
              z.shape == std::vector<size_t>{1},
          "Focus must be a host F32 scalar");
    result.input_descs.push_back(z);
    result.owned_inputs.push_back(false);
    result.requires_semi_constant_inputs = {1};
    return result;
  }
  auto settings = jsettings.get<DisplayTensorSettings>();
  check(settings.refresh_rate_hz > 0.0f, "refresh_rate_hz must be positive");
  check(input_descs.size() == 1, "expected exactly one input descriptor");
  const auto &desc         = input_descs[0];
  const bool  is_2d_tensor = desc.rank() == 2 || (desc.rank() == 3 && desc.shape[0] == 1);
  check(is_2d_tensor, "supports only rank-2 tensors or rank-3 tensors with batch size 1");
  check(desc.dtype == holoflow::core::DType::U8 || desc.dtype == holoflow::core::DType::U16 ||
            desc.dtype == holoflow::core::DType::F32,
        "supports only U8, U16, or F32 tensors");
  check(is_c_contiguous(desc), "input must be C-contiguous");

  return holoflow::core::InferResult{
      .input_descs   = {desc},
      .output_descs  = {},
      .in_place      = {},
      .owned_inputs  = {false},
      .owned_outputs = {},
      .kind          = holoflow::core::TaskKind::Sync,
  };
}

std::unique_ptr<holoflow::core::ISyncTask>
DisplayTensorFactory::create(std::span<const holoflow::core::TDesc> input_descs,
                             const nlohmann::json                  &jsettings,
                             const holoflow::core::SyncCreateCtx   &ctx) const {
  auto settings = jsettings.get<DisplayTensorSettings>();
  infer(input_descs, jsettings);
  return std::make_unique<DisplayTensorTask>(std::move(settings), input_descs[0], widget_,
                                             ctx.stream);
}

std::unique_ptr<holoflow::core::ISyncTask>
DisplayTensorFactory::update(std::unique_ptr<holoflow::core::ISyncTask> old_task,
                             std::span<const holoflow::core::TDesc>     input_descs,
                             const nlohmann::json                      &jsettings,
                             const holoflow::core::SyncCreateCtx       &ctx) const {
  auto *old = dynamic_cast<DisplayTensorTask *>(old_task.get());
  if (old == nullptr)
    return create(input_descs, jsettings, ctx);

  infer(input_descs, jsettings);
  auto settings = jsettings.get<DisplayTensorSettings>();
  if (settings == old->settings() && same_desc(input_descs[0], old->idesc())) {
    old->update_stream(ctx.stream);
    return old_task;
  }

  return create(input_descs, jsettings, ctx);
}

} // namespace holovibes::tasks::sinks
