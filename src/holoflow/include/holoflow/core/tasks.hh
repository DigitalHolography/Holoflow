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

/// @file tasks.hh
/// @brief Interfaces and runtime contexts for Holoflow tasks.
///
/// A task consumes zero or more input tensors and produces zero or more output
/// tensors. Tasks are either synchronous (blocking) or asynchronous
/// (decoupled push/pop).
///
/// @section overview Overview
/// - Contexts: @ref holoflow::core::SyncCtx, @ref holoflow::core::AsyncPushCtx,
///   @ref holoflow::core::AsyncPopCtx
/// - Control flow: @ref holoflow::core::OpResult
/// - Task interfaces: @ref holoflow::core::ITask, @ref
///   holoflow::core::ISyncTask, @ref holoflow::core::IAsyncTask
/// - Factories: @ref holoflow::core::ITaskFactory,
///   @ref holoflow::core::ISyncTaskFactory, @ref holoflow::core::IAsyncTaskFactory
/// - Inference result: @ref holoflow::core::InferResult
///
/// @section lifecycle Lifecycle (single source of truth)
/// - **Inputs**: Scheduler provides views. For owned inputs, it must call
///   @ref holoflow::core::ITask::acquire_input() and place the returned view in
///   the context.
/// - **Execution**:
///   - Sync: scheduler calls @ref holoflow::core::ISyncTask::execute().
///   - Async push: scheduler calls @ref holoflow::core::IAsyncTask::try_push().
///   - Async pop: scheduler calls @ref holoflow::core::IAsyncTask::try_pop().
/// - **Outputs**: Task writes views to the context. For owned outputs the task
///   overwrites slots with owned views. After downstream use, the scheduler
///   must call @ref holoflow::core::ITask::release_output() per owned slot.
/// - **Cancellation**: cooperative via `cancelled`.
///
/// @section ownership Ownership
/// - Acquire/release apply only to indices marked owned by factory inference.
/// - Calling acquire/release on non-owned indices is undefined.
/// - The legacy lifecycle allows one acquired input group and one unreleased output group.
///   Opt-in async reservation operations allow up to two groups on each SPSC side.
/// - @todo Define policy for discarding an acquired input on cancellation
///   before use (abort API vs implicit discard vs push-then-drop vs aggregation
///   commit).
///
/// @section errors Errors vs control flow
/// - Exceptions report validation/runtime errors (indices, shapes, allocation,
///   internal failures).
/// - @ref holoflow::core::OpResult is only for control flow: NotReady,
///   Cancelled, Eof.
///
/// @section concurrency Concurrency
/// - Assumed SPSC for async tasks. MPMC is undefined behavior.
/// - @todo Document/extend semantics if MPMC is added later.

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "driver_types.h"
#include "holoflow/core/tensor.hh"
#include "holoflow_event/router.hh"

namespace holoflow::core {

/// Encoded in the declared tensor dtype. The largest supported scalar is CF32.
using ParameterValue = std::array<std::byte, 2 * sizeof(float)>;
struct ParameterEntry {
  ParameterValue bytes;
  // A downstream history can miss an entire revision when a warm-up queue drops its packets.
  uint64_t changed_at                               = 1;
  bool     operator==(const ParameterEntry &) const = default;
};
using ParameterValues = std::map<std::string, ParameterEntry, std::less<>>;

/// A packet owns its immutable values until the last downstream reader releases it.
struct ParameterSnapshot {
  uint64_t                               revision = 0;
  std::shared_ptr<const ParameterValues> values;
};

/// Runtime execution context for a synchronous task.
struct SyncCtx {
  std::span<TView>             inputs;    ///< Scheduler-provided input views; some may be owned.
  std::span<TView>             outputs;   ///< Output slots; owned outputs are written by the task.
  std::atomic<bool>           *cancelled; ///< Non-null cancellation flag.
  holoflow_event::EventWriter *event_writer;           ///< Event writer for emitting events.
  holoflow_event::EventReader *event_reader;           ///< Event reader for receiving events.
  std::atomic<uint64_t>       *stream_epoch = nullptr; ///< Incremented when a source loops.
  ParameterSnapshot            parameter{};            ///< Available during on-change preparation.
};

/// Recording-only context. The stream is already capturing into graph. Bindings are private
/// copies: recording must not publish storage, retain these views, or advance host-side state.
struct CudaGraphCtx {
  /// Input views for this task's ports, in port order; not all inputs in the section graph.
  std::span<TView> inputs;
  /// Output views for this task's ports, in port order, bound to private recording storage.
  std::span<TView> outputs;
  /// Section stream with capture already active; enqueue this task's CUDA work here.
  cudaStream_t stream;
  /// Shared section graph receiving the capture, including work recorded by other tasks.
  /// Borrowed handle for appending explicit nodes; the runtime owns its lifetime.
  cudaGraph_t graph;
  /// Local algorithm to record. Recording must not change the prepared execution mode.
  size_t mode = 0;

  /// Copy the current capture frontier into nodes and edges, replacing their contents.
  /// These are the dependencies for the next captured operation, not every graph node.
  /// edges[i] describes the dependency from nodes[i]; preserve both when adding explicit nodes.
  /// @code
  /// std::vector<cudaGraphNode_t> nodes;
  /// std::vector<cudaGraphEdgeData> edges;
  /// ctx.dependencies(nodes, edges);
  /// cudaGraphNodeParams params{};
  /// params.type = cudaGraphNodeTypeEmpty;
  /// cudaGraphNode_t node;
  /// CUDA_CHECK(cudaGraphAddNode(&node, ctx.graph, nodes.data(), edges.data(),
  ///                             nodes.size(), &params));
  /// @endcode
  void dependencies(std::vector<cudaGraphNode_t>   &nodes,
                    std::vector<cudaGraphEdgeData> &edges) const;
  /// Replace the capture frontier after appending explicit nodes (e.g. a conditional node).
  /// Subsequent work captured on stream depends on these nodes using default edge data.
  /// Appending a node to graph alone does not update the stream's capture frontier.
  /// @code
  /// // After adding node to ctx.graph with the dependencies shown above:
  /// ctx.set_dependencies(std::span{&node, size_t{1}});
  /// // Kernels or copies subsequently enqueued on ctx.stream now depend on node.
  /// @endcode
  void set_dependencies(std::span<const cudaGraphNode_t> nodes) const;
};

/// Runtime execution context for an asynchronous task push operation.
struct AsyncPushCtx {
  std::span<TView>   inputs;      ///< Scheduler-provided input views; some may be owned.
  std::atomic<bool> *cancelled;   ///< Non-null cancellation flag.
  ParameterSnapshot  parameter{}; ///< Bound before try_push, after reservation for queued work.
  uint64_t input_revision = 0;    ///< Changes only when a parameter affecting this input changes.
};

/// Runtime execution context for an asynchronous task pop operation.
struct AsyncPopCtx {
  std::span<TView>   outputs;     ///< Output slots; owned outputs are written by the task.
  std::atomic<bool> *cancelled;   ///< Non-null cancellation flag.
  ParameterSnapshot  parameter{}; ///< Filled on successful pop or reservation.
};

/// Possible expected outcomes of a task operation.
enum class OpResult : uint8_t {
  Ok,        ///< Completed successfully.
  NotReady,  ///< Nothing to do now; caller may retry.
  Cancelled, ///< Aborted due to cancellation.
  Eof,       ///< End of stream.
};

class IOStorageAccess {
public:
  virtual ~IOStorageAccess() = default;

  [[nodiscard]] virtual Storage &owned_input_storage(size_t index)  = 0;
  [[nodiscard]] virtual Storage &owned_output_storage(size_t index) = 0;
};

/// Exact future binding order, relative to the next successful use while the task is paused.
/// Values are zero-based indices into the vector returned by owned_input_pointers(port) or
/// owned_output_pointers(port) for the same port, not pointer addresses or port indices.
/// Retries do not advance; prefix is followed by cycle forever.
/// For example, prefix {2} and cycle {0, 1} select pointers[2], pointers[0], pointers[1],
/// pointers[0], pointers[1], ... from that port's pointer vector.
struct PointerSequence {
  std::vector<size_t> prefix; ///< Finite startup sequence of pointer indices; may be empty.
  std::vector<size_t> cycle;  ///< Non-empty sequence of pointer indices repeated after prefix.
};

/// @brief Abstract base interface for tasks with optional tensor ownership.
///
/// Provides ownership hooks for inputs and outputs. Only indices declared as
/// owned by the task (via factory inference) may be acquired or released.
///
/// @warning Calling acquire/release on non-owned indices is undefined behavior.
/// @warning Not calling acquire/release on owned indices is undefined behavior.
///
/// @par Ownership lifecycle
/// - Inputs (owned):
///   - Acquire with @ref acquire_input(int) before execution or push.
///   - Publish the acquired pointer through @ref IOStorageAccess::owned_input_storage.
///   - The acquired view must not be used after the operation returns.
/// - Outputs (owned):
///   - Publish the output pointer through @ref IOStorageAccess::owned_output_storage.
///   - Context TViews share that stable Storage and observe pointer updates directly.
///   - After downstream consumption, scheduler calls @ref release_output(int).
///   - The task controls pointer cleanup and the lifetime of its owned memory.
/// A cooperative pause retains acquired inputs and popped outputs until resume completes use.
/// An operation returning Cancelled must be retryable with the same views: it must not commit
/// consumption, publication, or CUDA work that would be duplicated on retry. Return Ok once
/// work has been submitted, even if cancellation was requested during that successful operation.
class ITask {
public:
  virtual ~ITask() = default;

  /// Acquire a writable view for an **owned** input index.
  /// Valid only for indices marked owned by inference.
  /// The view must reference the compiler-provided Storage for that index.
  /// It signals readiness; scheduler contexts already share the same Storage.
  /// @returns view or std::nullopt if not currently acquirable.
  /// @throws std::out_of_range on bad index.
  [[nodiscard]] virtual std::optional<TView> acquire_input(int index);

  /// Release a produced **owned** output at @p index after downstream use.
  /// @throws std::out_of_range on bad index.
  virtual void release_output(int index);

  /// Complete, stable set of storage-base addresses (before TDesc::offset), available after
  /// construction. nullopt means unknown; only owned ports may be queried. Never acquires data.
  virtual std::optional<std::vector<std::byte *>> owned_input_pointers(size_t index) const;
  virtual std::optional<std::vector<std::byte *>> owned_output_pointers(size_t index) const;
  virtual std::optional<PointerSequence>          owned_input_pointer_sequence(size_t) const {
    return std::nullopt;
  }
  virtual std::optional<PointerSequence> owned_output_pointer_sequence(size_t) const {
    return std::nullopt;
  }

  void bind_logger(std::shared_ptr<spdlog::logger> logger);

  void bind_storage_access(IOStorageAccess *storage_access);

protected:
  spdlog::logger *logger();

  [[nodiscard]] IOStorageAccess &storage_access();

private:
  std::shared_ptr<spdlog::logger> logger_         = nullptr;
  IOStorageAccess                *storage_access_ = nullptr;
};

/// @brief Interface for synchronous (blocking) tasks.
///
/// A synchronous task consumes inputs and produces outputs within a single
/// blocking call to @ref execute().
///
/// @par Synchronous lifecycle
/// 1. Scheduler optionally acquires owned inputs via
///    @ref ITask::acquire_input(int).
/// 2. Scheduler calls @ref execute().
/// 3. Task may write owned output views into @ref SyncCtx::outputs,
///    overwriting the corresponding slots.
/// 4. Scheduler consumes outputs and calls @ref ITask::release_output(int)
///    for each owned output slot.
///
/// @note Inputs acquired via @ref ITask::acquire_input(int) must not be used
///       after @ref execute() returns.
class ISyncTask : public ITask {
public:
  virtual ~ISyncTask() = default;

  /// Execute in a blocking manner.
  /// Overwrites owned output slots in ctx.outputs.
  /// @returns control-flow result; errors via exceptions.
  [[nodiscard]] virtual OpResult execute(SyncCtx &ctx) = 0;

  /// Called once after every changing input closes, before publishing output EOF.
  virtual void end_of_stream(SyncCtx &) {}

  /// Before the first body using a revision, outside capture. Read host inputs synchronously.
  /// Order all device work on the section stream. Packet inputs are not ready yet.
  virtual void prepare_parameters(SyncCtx &) {}

  /// Opt-in promise: fixed bindings/configuration replay correctly without host-side execution,
  /// events, control results, or ownership publication. GPU-side state/conditionals are allowed.
  [[nodiscard]] virtual bool supports_cuda_graph() const noexcept { return false; }
  /// Finite capture alternatives. Count is positive and immutable for this task instance.
  /// A multi-mode task selects its local mode during prepare_parameters on the section thread.
  [[nodiscard]] virtual size_t cuda_graph_mode_count() const noexcept { return 1; }
  [[nodiscard]] virtual size_t cuda_graph_mode() const noexcept { return 0; }
  /// execute() can submit a bounded iteration without host waits or control results other than
  /// Ok. Work must be ordered on the section stream. Owned outputs must support two outstanding
  /// views and FIFO release with the retired view rebound by the scheduler. Once submission
  /// starts, cancellation is suppressed until the complete iteration has been enqueued.
  /// Graph-recordable tasks satisfy this by default; tasks may explicitly decline.
  [[nodiscard]] virtual bool supports_prequeued_execution() const noexcept {
    return supports_cuda_graph();
  }
  /// Called on the owning section thread before each section graph launch. Use this hook to
  /// enqueue prerequisite updates; do not execute the task's ordinary per-frame computation here.
  virtual void prepare_cuda_graph_launch(SyncCtx &ctx) { (void)ctx; }
  /// Append work to the current top-level graph, never launch or embed a task-local graph.
  virtual void record_cuda_graph(CudaGraphCtx &ctx);

  /// Called on the owning section thread when the scheduler pauses.
  virtual void pause(SyncCtx &ctx) { (void)ctx; }

  // handle cancel properly
  // It is called for each task after a cancel request
  virtual void cancel(SyncCtx &ctx) { (void)ctx; }
};

/// Opaque reservation identifier, local to one task and one producer/consumer side.
using AsyncTicket = uint64_t;

/// @brief Interface for asynchronous (decoupled) tasks.
///
/// Asynchronous tasks split their interaction into a producer-side push and a
/// consumer-side pop. Push submits inputs. Pop retrieves available outputs.
///
/// @par Push lifecycle (producer)
/// 1. Scheduler optionally acquires owned inputs via
///    @ref ITask::acquire_input(int).
/// 2. Scheduler calls @ref try_push().
/// 3. Task consumes submitted inputs.
///
/// @par Pop lifecycle (consumer)
/// 1. Scheduler calls @ref try_pop().
/// 2. On success, task writes outputs, overwriting slots for owned outputs.
/// 3. Scheduler consumes outputs and calls @ref ITask::release_output(int) for
///    each owned output slot.
class IAsyncTask : public ITask {
public:
  virtual ~IAsyncTask() = default;

  /// Producer-side submission.
  /// @returns control-flow result; errors via exceptions.
  [[nodiscard]] virtual OpResult try_push(AsyncPushCtx &ctx) = 0;

  /// Consumer-side retrieval.
  /// Overwrites owned output slots in ctx.outputs.
  /// @returns control-flow result; errors via exceptions.
  [[nodiscard]] virtual OpResult try_pop(AsyncPopCtx &ctx) = 0;

  /// Producer-side closure. Publication must follow all successful pushes.
  virtual void close_input() { throw std::runtime_error("Task does not support stream closure"); }
  /// Called on the owning section thread when the scheduler pauses.
  virtual void pause() {}

  // handle cancel properly
  // It is called for each task after a cancel request
  virtual void cancel() {}
  /// Optional double-buffered ownership protocol, independent of the legacy methods above.
  /// One producer thread and one consumer thread may each hold up to two tickets. Reservations
  /// bind the compiler-provided Storage, but never publish writes or release reads. NotReady and
  /// Cancelled leave no reservation. The caller snapshots bindings before reserving again.
  /// Never mix legacy and reserved operations on the same side while tickets are outstanding.
  [[nodiscard]] virtual OpResult reserve_push(AsyncPushCtx &, AsyncTicket &);
  /// Append producer CUDA work after upstream work on producer_stream; never synchronize or
  /// cancel after submission. Called exactly once for a successfully reserved ticket.
  virtual void enqueue_push(AsyncTicket);
  virtual void bind_parameter(AsyncTicket, ParameterSnapshot) {
    throw std::logic_error("Queue cannot carry parameter snapshots");
  }
  /// After GPU completion, publish the oldest submitted ticket. Must not change Storage bindings.
  virtual void commit_push(AsyncTicket);
  /// Cancel the newest, not-yet-submitted producer reservation.
  virtual void                   cancel_push(AsyncTicket);
  [[nodiscard]] virtual OpResult reserve_pop(AsyncPopCtx &, AsyncTicket &);
  /// After GPU consumption, return the oldest output reservation without changing bindings.
  virtual void release_pop(AsyncTicket);
  /// Cancel the newest output reservation before submitting its downstream work.
  virtual void cancel_pop(AsyncTicket);

  // One consumer worker per group. Views are ordered by the group's declared ports.
  virtual OpResult reserve_output_group(size_t group, AsyncPopCtx &, AsyncTicket &);
  virtual void     release_output_group(size_t group, AsyncTicket);
  virtual void     cancel_output_group(size_t group, AsyncTicket);
};

/// Describes an in-place link between an input and output tensor.
struct InPlace {
  int  in_idx;                  ///< Input index reused/aliased.
  int  out_idx;                 ///< Output index reusing input storage.
  bool read_only_alias = false; ///< The operation creates a view without writing the input.
};

/// Kind of task: synchronous or asynchronous.
enum class TaskKind {
  Sync,  /// Synchronous
  Async, /// Asynchronous
};

/// Whether a synchronous task may be initialized once and have its output reused.
/// Factories marking a task Constant promise that its output is stable for the
/// scheduler's lifetime and that it has no per-iteration side effects.
enum class ConstInferenceState : uint8_t {
  Undefined,
  Constant,
  Mutable,
};

/// Runtime state of a task classified as constant by the compiler.
enum class ConstTaskState : uint8_t {
  NotConstant,
  ConstantNotComputed,
  ConstantComputed,
};

/// Result of task inference from a factory infer function. This provides
/// information about the task's input and output tensor shapes and other
/// properties to the scheduling system / compiler.
struct InferResult {
  std::vector<TDesc>   input_descs;   ///< Inferred input tensor descriptions
  std::vector<TDesc>   output_descs;  ///< Inferred output tensor descriptions
  std::vector<InPlace> in_place;      ///< In-place input-output tensor pairs
  std::vector<bool>    owned_inputs;  ///< Ownership status of input tensors
  std::vector<bool>    owned_outputs; ///< Ownership status of output tensors
  TaskKind             kind;          ///< Kind of task (sync or async)
  /// Async producer capability. When true, try_push synchronizes its producer stream before any
  /// result that lets the scheduler advance. NotReady retries need not synchronize.
  bool synchronizes_producer_stream = false;
  /// Constness inferred by the compiler. Undefined requests graph-based deduction.
  ConstInferenceState constness = ConstInferenceState::Undefined;
  /// A finite source enables ordered EOF propagation and draining in the scheduler.
  bool finite_source = false;
  /// Optional per-port counts. An empty vector or nullopt entry means unknown.
  std::vector<std::optional<size_t>> owned_input_pointer_counts;
  std::vector<std::optional<size_t>> owned_output_pointer_counts;
  bool supports_prequeued_push = false;           ///< Implements the reserved producer protocol.
  bool supports_prequeued_pop  = false;           ///< Implements the reserved consumer protocol.
  std::vector<std::vector<size_t>> output_groups; ///< Empty means one coupled group.
  bool read_only_outputs = false; ///< Owned outputs may share immutable backing data.
  bool reserved_pop_eof  = false; ///< Reserved pops report finite closure.
  /// Pure device operation safe to run on the section stream during compilation, before
  /// scheduler/event setup. Outputs depend only on settings and inputs. Must return Ok.
  bool supports_constant_evaluation = false;
  /// Request known float32 singleton inputs during creation and update.
  bool specialize_scalar_inputs = false;
  /// Pure, repeatable execute with plain views and work ordered on the section stream.
  bool supports_on_change = false;
  /// Ports requiring on-change tensors. Host values must be consumed synchronously.
  std::vector<size_t> requires_semi_constant_inputs;
  /// Validate a directly bound F32 scalar before admission. Throw out_of_range for reconfiguration.
  std::function<void(float)> validate_parameter;
  bool retains_history   = false; ///< Affected history requires a revision-aware implementation.
  bool carries_parameter = false; ///< Preserves packet boundaries and stamps on both protocols.
};

/// Controls how dependent executables are invalidated during a task update.
enum class ExecutionUpdatePolicy {
  /// The compiler invalidates before calling update(), even if the task is reused unchanged.
  AlwaysInvalidate,
  /// The factory may preserve compatible executables. It must call ctx.invalidate_execution()
  /// before changing captured operations or resources, and guard exception paths with
  /// ExecutionUpdateGuard so invalidation occurs before captured resources are destroyed.
  ExplicitInvalidation
};

/// Compiler-owned, update-scoped invalidation of all executables depending on one task.
///
/// The compiler supplies one instance while creating or updating that task. Calling
/// invalidate() marks the update as having changed execution-relevant state and invokes the
/// callback once. The callback must not throw. A factory called outside the compiler may leave
/// the callback empty and use the object only as a local, idempotent flag.
struct ExecutionInvalidation {
  std::function<void()> callback;
  bool                  invalidated = false;

  /// Invalidate dependent executables, if this has not already been done for the update.
  void invalidate() noexcept {
    if (!invalidated) {
      invalidated = true;
      if (callback)
        callback();
    }
  }
};

/// RAII guard for exception paths in a task update.
///
/// Construct it in the update function after obtaining the invalidation handle. If an exception
/// leaves the guarded scope, it invalidates dependent executables; normal return does nothing.
/// The pointer is non-owning and may be null. Because function parameters are destroyed after the
/// function body, this guard runs while the update's old_task parameter is still alive. Keep any
/// execution resources captured by old_task there until fallible update work has completed; local
/// replacement owners declared after this guard are destroyed before the guard runs.
class ExecutionUpdateGuard {
public:
  explicit ExecutionUpdateGuard(ExecutionInvalidation *invalidation) noexcept
      : invalidation_(invalidation), exceptions_(std::uncaught_exceptions()) {}
  ~ExecutionUpdateGuard() noexcept {
    if (invalidation_ && std::uncaught_exceptions() > exceptions_)
      invalidation_->invalidate();
  }

private:
  ExecutionInvalidation *invalidation_;
  int                    exceptions_;
};

/// Context for sync task creation and updates.
struct SyncCreateCtx {
  cudaStream_t stream = static_cast<cudaStream_t>(0); ///< CUDA stream for task execution
  /// Borrowed invalidation handle supplied by the compiler during updates. Null during initial
  /// creation or when omitted by standalone callers; invalidate_execution() then does nothing.
  ExecutionInvalidation *execution_invalidation = nullptr;
  /// Borrowed for this call only. Empty or indexed by graph input port, with nullopt for buffers.
  std::span<const std::optional<float>> constant_scalars{};
  void                                  invalidate_execution() const noexcept {
    if (execution_invalidation)
      execution_invalidation->invalidate();
  }
};

/// Context for async task creation.
struct AsyncCreateCtx {
  /// CUDA streams for producer side.
  cudaStream_t producer_stream = static_cast<cudaStream_t>(0);
  /// CUDA streams for consumer side.
  cudaStream_t consumer_stream = static_cast<cudaStream_t>(0);
  /// Borrowed invalidation handle supplied by the compiler during updates. Null during initial
  /// creation or when omitted by standalone callers; invalidate_execution() then does nothing.
  ExecutionInvalidation        *execution_invalidation = nullptr;
  std::span<const cudaStream_t> consumer_streams; ///< Indexed by output group.
  void                          invalidate_execution() const noexcept {
    if (execution_invalidation)
      execution_invalidation->invalidate();
  }
};

/// Base factory interface. Provides common inference API.
class ITaskFactory {
public:
  virtual ~ITaskFactory() = default;

  /// Factories must opt in before consuming a reversed device view.
  virtual bool supports_negative_strides() const noexcept { return false; }
  void         validate_strides(std::string_view kind, std::span<const TDesc> inputs) const;
  [[nodiscard]] InferResult checked_infer(std::string_view kind, std::span<const TDesc> inputs,
                                          const nlohmann::json &settings) const {
    validate_strides(kind, inputs);
    return infer(inputs, settings);
  }

  /// An opt-in pure scalar implementation. The caller supplies one input value per
  /// port at each output coordinate and may reuse or materialize the result.
  struct ScalarFunction {
    DType            output;
    std::string_view entry;
    std::string_view device_source;
  };
  using Pointwise = std::optional<ScalarFunction>;
  virtual Pointwise pointwise(std::span<const TDesc>, const nlohmann::json &) const {
    return std::nullopt;
  }

  enum class FftFusionRole { None, Load, Transform, Magnitude, Mean };
  struct FftFusion {
    FftFusionRole    role = FftFusionRole::None;
    std::string_view device_source;
  };
  [[nodiscard]] virtual FftFusion fft_fusion() const noexcept { return {}; }

  /// Explicit factories must invalidate before altering captured operations/resources, and guard
  /// exception paths. Device data and ownership transfers may preserve execution compatibility.
  virtual ExecutionUpdatePolicy execution_update_policy() const noexcept {
    return ExecutionUpdatePolicy::AlwaysInvalidate;
  }

  /// Infer metadata for a task without constructing it.
  ///
  /// @param input_descs  Upstream input tensor descriptors.
  /// @param jsettings    Task configuration (read-only view).
  /// @return             Inference result (I/O descs, ownership, in-place).
  /// @throws std::invalid_argument on inference failure.
  [[nodiscard]]
  virtual InferResult infer(std::span<const TDesc> input_descs,
                            const nlohmann::json  &jsettings) const = 0;
};

/// Factory for synchronous tasks.
class ISyncTaskFactory : public ITaskFactory {
public:
  virtual ~ISyncTaskFactory() = default;

  /// Create a new synchronous task instance.
  ///
  /// @param input_descs  Upstream input tensor descriptors.
  /// @param jsettings    Task configuration.
  /// @param ctx          Runtime handles (sync stream).
  /// @return             New task ready for `ISyncTask::execute()`.
  virtual std::unique_ptr<ISyncTask> create(std::span<const TDesc> input_descs,
                                            const nlohmann::json  &jsettings,
                                            const SyncCreateCtx   &ctx) const = 0;

  /// Update or replace an existing synchronous task.
  ///
  /// Use when inputs/settings change. Reuse internal allocations if possible.
  /// Otherwise, construct a replacement and return it.
  ///
  /// @param old_task     Existing task to reuse or replace.
  /// @param input_descs  New input descriptors.
  /// @param jsettings    New configuration.
  /// @param ctx          Runtime handles (sync stream).
  /// @return             Updated task. `old_task` must not be used afterwards.
  virtual std::unique_ptr<ISyncTask> update(std::unique_ptr<ISyncTask> old_task,
                                            std::span<const TDesc>     input_descs,
                                            const nlohmann::json      &jsettings,
                                            const SyncCreateCtx       &ctx) const;
};

/// Factory for asynchronous tasks.
class IAsyncTaskFactory : public ITaskFactory {
public:
  virtual ~IAsyncTaskFactory() = default;

  /// Create a new asynchronous task instance.
  ///
  /// @param input_descs  Upstream input tensor descriptors.
  /// @param jsettings    Task configuration.
  /// @param ctx          Runtime handles (producer and consumer streams).
  /// @return             New task ready for `try_push()/try_pop()`
  virtual std::unique_ptr<IAsyncTask> create(std::span<const TDesc> input_descs,
                                             const nlohmann::json  &jsettings,
                                             const AsyncCreateCtx  &ctx) const = 0;

  /// Update or replace an existing asynchronous task.
  ///
  /// @param old_task     Existing task to reuse or replace.
  /// @param input_descs  New input descriptors.
  /// @param jsettings    New configuration.
  /// @param ctx          Runtime handles (producer and consumer streams).
  /// @return             Updated task. `old_task` must not be used afterwards.
  virtual std::unique_ptr<IAsyncTask> update(std::unique_ptr<IAsyncTask> old_task,
                                             std::span<const TDesc>      input_descs,
                                             const nlohmann::json       &jsettings,
                                             const AsyncCreateCtx       &ctx) const;
};

} // namespace holoflow::core
