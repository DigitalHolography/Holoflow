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

#include "holoflow/core/tasks.hh"

#include <optional>
#include <stdexcept>

#include "bug.hh"
#include "holoflow/core/tensor.hh"

namespace holoflow::core {

void ITaskFactory::validate_strides(std::string_view kind, std::span<const TDesc> inputs) const {
  if (supports_negative_strides())
    return;
  for (size_t port = 0; port < inputs.size(); ++port)
    if (inputs[port].has_negative_strides())
      throw std::invalid_argument(std::string(kind) +
                                  " does not support negative strides on input " +
                                  std::to_string(port) +
                                  ". Use hnp.copy(x) to materialize a contiguous tensor.");
}

void CudaGraphCtx::dependencies(std::vector<cudaGraphNode_t>   &nodes,
                                std::vector<cudaGraphEdgeData> &edges) const {
  cudaStreamCaptureStatus  status;
  const cudaGraphNode_t   *deps  = nullptr;
  const cudaGraphEdgeData *data  = nullptr;
  size_t                   count = 0;
  CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &deps, &data, &count));
  nodes.clear();
  edges.clear();
  if (count) {
    nodes.assign(deps, deps + count);
    edges.assign(data, data + count);
  }
}

void CudaGraphCtx::set_dependencies(std::span<const cudaGraphNode_t> nodes) const {
  std::vector<cudaGraphNode_t> dependencies(nodes.begin(), nodes.end());
  CUDA_CHECK(cudaStreamUpdateCaptureDependencies(
      stream, dependencies.data(), nullptr, dependencies.size(), cudaStreamSetCaptureDependencies));
}

std::optional<std::vector<std::byte *>> ITask::owned_input_pointers(size_t) const {
  return std::nullopt;
}

std::optional<std::vector<std::byte *>> ITask::owned_output_pointers(size_t) const {
  return std::nullopt;
}

void ISyncTask::record_cuda_graph(CudaGraphCtx &) {
  throw std::logic_error("Task does not support CUDA graph recording");
}

OpResult IAsyncTask::reserve_push(AsyncPushCtx &, AsyncTicket &) {
  throw std::logic_error("Task does not support prequeued pushes");
}
void IAsyncTask::enqueue_push(AsyncTicket) {
  throw std::logic_error("Task does not support prequeued pushes");
}
void IAsyncTask::commit_push(AsyncTicket) {
  throw std::logic_error("Task does not support prequeued pushes");
}
void IAsyncTask::cancel_push(AsyncTicket) {
  throw std::logic_error("Task does not support prequeued pushes");
}
OpResult IAsyncTask::reserve_pop(AsyncPopCtx &, AsyncTicket &) {
  throw std::logic_error("Task does not support prequeued pops");
}
void IAsyncTask::release_pop(AsyncTicket) {
  throw std::logic_error("Task does not support prequeued pops");
}
OpResult IAsyncTask::reserve_output_group(size_t group, AsyncPopCtx &ctx, AsyncTicket &ticket) {
  if (group != 0)
    throw std::out_of_range("Unknown async output group");
  return reserve_pop(ctx, ticket);
}

void IAsyncTask::release_output_group(size_t group, AsyncTicket ticket) {
  if (group != 0)
    throw std::out_of_range("Unknown async output group");
  release_pop(ticket);
}

void IAsyncTask::cancel_output_group(size_t group, AsyncTicket ticket) {
  if (group != 0)
    throw std::out_of_range("Unknown async output group");
  cancel_pop(ticket);
}

void IAsyncTask::cancel_pop(AsyncTicket) {
  throw std::logic_error("Task does not support prequeued pops");
}

std::optional<TView> ITask::acquire_input(int) {
  throw std::out_of_range("Input index out of range");
}

void ITask::release_output(int) { throw std::out_of_range("Output index out of range"); }

void ITask::bind_logger(std::shared_ptr<spdlog::logger> logger) {
  HOLOFLOW_CHECK(logger != nullptr, "Cannot bind null logger to task");
  logger_ = std::move(logger);
}

void ITask::bind_storage_access(IOStorageAccess *storage_access) {
  HOLOFLOW_CHECK(storage_access != nullptr, "Cannot bind null storage access to task");
  storage_access_ = storage_access;
}

spdlog::logger *ITask::logger() {
  HOLOFLOW_CHECK(logger_, "Logger not bound to task");
  return logger_.get();
}

[[nodiscard]] IOStorageAccess &ITask::storage_access() {
  HOLOFLOW_CHECK(storage_access_ != nullptr, "Storage access not bound to task");
  return *storage_access_;
}

std::unique_ptr<ISyncTask> ISyncTaskFactory::update(std::unique_ptr<ISyncTask>,
                                                    std::span<const TDesc> input_descs,
                                                    const nlohmann::json  &jsettings,
                                                    const SyncCreateCtx   &ctx) const {
  ctx.invalidate_execution();
  return create(input_descs, jsettings, ctx);
}

std::unique_ptr<IAsyncTask> IAsyncTaskFactory::update(std::unique_ptr<IAsyncTask>,
                                                      std::span<const TDesc> input_descs,
                                                      const nlohmann::json  &jsettings,
                                                      const AsyncCreateCtx  &ctx) const {
  ctx.invalidate_execution();
  return create(input_descs, jsettings, ctx);
}

} // namespace holoflow::core
