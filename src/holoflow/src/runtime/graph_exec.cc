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

#define NOMINMAX

#include "holoflow/runtime/graph_exec.hh"
#include "../core/parameter.hh"
#include "holoflow/runtime/diagnostics.hh"
#include "holoflow/runtime/tracing.hh"

#include <algorithm>
#include <array>
#include <atomic>
#include <boost/graph/adjacency_list.hpp>
#include <boost/graph/graph_traits.hpp>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <format>
#include <map>
#include <mutex>
#include <nvtx3/nvtx3.hpp>
#include <ranges>
#include <set>
#include <span>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>
#include <variant>
#include <vector>
#include <windows.h>

#include "boost/graph/properties.hpp"
#include "boost/range/iterator_range_core.hpp"
#include "bug.hh"
#include "cuda_runtime_api.h"
#include "curaii/cuda.hh"
#include "holoflow/core/tasks.hh"
#include "holoflow/core/tensor.hh"
#include "logger.hh"
#include "native_logging.hh"
#include "prequeue_nvtx.hh"
#include "section_cuda_graph.hh"
#include "section_thread_name.hh"

namespace holoflow::runtime {
namespace {

bool inputs_changed(const NodePlan &node, const core::ParameterSnapshot &prev,
                    const core::ParameterSnapshot &next) {
  if (!prev.values)
    return true;
  return prev.revision != next.revision &&
         std::ranges::any_of(node.parameter_keys, [&](const auto &key) {
           return prev.values->at(key) != next.values->at(key);
         });
}

inline std::string node_context_msg(const holoflow::runtime::GraphPlan             &g,
                                    holoflow::runtime::GraphPlan::vertex_descriptor v,
                                    std::string_view phase, int section_id,
                                    std::string_view section_name) {
  const auto &np       = g[v];
  const auto  vertex_i = static_cast<std::size_t>(boost::get(boost::vertex_index, g, v));
  const auto  tid      = ::GetCurrentThreadId();

  return std::format("Exception in node '{}'\n"
                     "  phase: {}\n"
                     "  section: {} (id={})\n"
                     "  vertex_idx: {}\n"
                     "  thread_id: {}\n",
                     np.spec.name, phase, section_name, section_id, vertex_i, tid);
}

[[noreturn]] inline void
rethrow_with_node_context(const holoflow::runtime::GraphPlan             &g,
                          holoflow::runtime::GraphPlan::vertex_descriptor v, std::string_view phase,
                          int section_id, std::string_view section_name) {
  try {
    throw; // rethrow current exception
  } catch (const std::exception &e) {
    throw std::runtime_error(node_context_msg(g, v, phase, section_id, section_name) +
                             std::string{"  what: "} + e.what());
  } catch (...) {
    throw std::runtime_error(node_context_msg(g, v, phase, section_id, section_name) +
                             "  what: <non-std exception>");
  }
}

size_t count_distinct_tids(const GraphPlan &graph) {
  std::set<int> tids;
  for (const auto &v : boost::make_iterator_range(boost::vertices(graph))) {
    const auto &np   = graph[v];
    const auto tids_ = std::array{std::span{np.in_tids}, std::span{np.out_tids}} | std::views::join;

    for (const auto tid : tids_) {
      tids.insert(tid);
    }
  }
  return tids.size();
}

std::string task_range_name(std::string_view operation, const core::NodeSpec &spec) {
  return std::format("{}: {} ({})", operation, spec.name, spec.kind);
}

const nvtx3::registered_string &graph_launch_name() {
  static const nvtx3::registered_string name{"CUDA graph launch"};
  return name;
}

// Dispatch steps do not correspond to section iterations. Keep these thread-bound scopes alive
// across dispatches, but never across a pause: resumed checkpoints run on a new worker thread.
class SectionNvtxRanges {
public:
  enum class Phase { Acquire, Pop, Compute, Wait, Push, Release };

  void begin_iteration(const nvtx3::registered_string &name) {
    if (!iteration_)
      iteration_.emplace(name);
  }

  void phase(Phase phase) {
    if (phase_ && phase_id_ == phase)
      return;
    end_phase();
    static const std::array<nvtx3::registered_string, 6> names{
        nvtx3::registered_string{"Acquire inputs"}, nvtx3::registered_string{"Async pop"},
        nvtx3::registered_string{"Compute"},        nvtx3::registered_string{"Wait"},
        nvtx3::registered_string{"Async push"},     nvtx3::registered_string{"Release outputs"}};
    phase_.emplace(names.at(static_cast<size_t>(phase)));
    phase_id_ = phase;
  }

  void end_phase() { phase_.reset(); }

  void end_iteration() {
    end_phase();
    iteration_.reset();
  }

private:
  // Reverse destruction order closes the phase before its parent, including during unwinding.
  std::optional<nvtx3::scoped_range> iteration_;
  std::optional<nvtx3::scoped_range> phase_;
  Phase                              phase_id_ = Phase::Acquire;
};

[[noreturn]] inline void
log_and_abort_current_exception(std::string_view thread_name, std::string_view node_name,
                                const Scheduler::FailureCallback &failure_callback,
                                std::atomic_flag                 &failure_dumped) {
  auto *fatal_logger = logging::file_diagnostics();
  if (!fatal_logger)
    fatal_logger = logger().get();
  std::string error_message;
  try {
    throw;
  } catch (const std::exception &e) {
    error_message = e.what();
    fatal_logger->critical("[{}] Fatal runtime exception:\n{}", thread_name, e.what());
  } catch (...) {
    error_message = "<non-std exception>";
    fatal_logger->critical("[{}] Fatal runtime exception: <non-std exception>", thread_name);
  }

  if (failure_callback && !failure_dumped.test_and_set(std::memory_order_relaxed)) {
    try {
      failure_callback(thread_name, node_name, error_message);
    } catch (const std::exception &e) {
      fatal_logger->error("Failed to write runtime failure graph: {}", e.what());
    } catch (...) {
      fatal_logger->error("Failed to write runtime failure graph: unknown error");
    }
  }

  fatal_logger->flush();
  std::abort();
}

} // namespace

void *MemoryBlock::get() {
  void *ptr = nullptr;

  switch (mem_loc) {
  case core::MemLoc::Host:
    ptr = h_data.get();
    break;
  case core::MemLoc::Device:
    ptr = d_data.get();
    break;
  }

  HOLOFLOW_CHECK(ptr != nullptr, "MemoryBlock pointer is null");
  return ptr;
}

class Scheduler::Impl {
public:
  struct SyncObserver {
    bool                                                       after_barrier;
    std::function<void(std::chrono::steady_clock::time_point)> notify;
  };
  std::map<GraphPlan::vertex_descriptor, SyncObserver> sync_observers;

  Impl(const GraphPlan &graph, const std::vector<Section> &sections, ExecResouces &res,
       std::chrono::milliseconds metrics_interval, Scheduler::FailureCallback failure_callback,
       Scheduler::FailurePolicy failure_policy);

  ~Impl();

  void rethrow_failure() const;
  void handle_failure(std::string_view thread_name, std::string_view node_name);

  void set_metrics_interval(std::chrono::milliseconds interval);
  [[nodiscard]] std::map<std::string, NodeMetrics> metrics() const;
  [[nodiscard]] nlohmann::json                     progress() const;
  /// Host submission timing/counts for section graph launches, not GPU execution duration.
  [[nodiscard]] std::map<std::string, NodeMetrics> section_graph_metrics() const;
  [[nodiscard]] nlohmann::json                     section_graph_diagnostics() const;

  void start();
  /// Suspend with acquired buffers and completed operations retained for start().
  void request_pause();
  void request_stop();
  void wait();

  bool                           completed() const { return completed_.load(); }
  bool                           is_running() const;
  bool                           stop_requested() const;
  [[nodiscard]] std::string_view current_node_name() const noexcept;

  [[nodiscard]] bool ui_try_send(const std::string &node_id, nlohmann::json &&data) noexcept;

  [[nodiscard]] std::optional<holoflow_event::Event> ui_try_receive() noexcept;

  void prepare_cuda_graph_launch(const Section &section);
  void               prepare_parameters(const Section &section, core::ParameterSnapshot &snapshot);
  size_t             prepared_mode(const Section &section, const SectionCudaGraphs &graphs);
  [[nodiscard]] bool has_parameter(std::string_view key) const noexcept {
    return parameter_sources_.contains(key);
  }
  void set_parameters(const nlohmann::json &values);

  /// Run every node pause callback for a section on that section's worker thread.
  void pause_section(const Section &section);

  /// Run a sync node pause callback.
  void pause_sync(GraphPlan::vertex_descriptor v);

  /// Run an async node pause callback.
  void pause_async(GraphPlan::vertex_descriptor v);

  /// run cancel callback of a sync node
  /// @warning This function must be called after having cancelled the node
  void cancel_sync(GraphPlan::vertex_descriptor v);

  /// run cancel callback of a async producer | consumer
  /// @warning This function must be called after having cancelled the node
  void cancel_async(GraphPlan::vertex_descriptor v);

private:
  struct SyncRt {
    explicit SyncRt(const core::NodeSpec &spec)
        : execute_trace(task_range_name("sync execute", spec)),
          cancel_trace(task_range_name("sync cancel", spec)) {}
    core::ISyncTask         *task = nullptr;
    nvtx3::registered_string execute_trace, cancel_trace;
    std::vector<core::TView> in_views;
    std::vector<core::TView> out_views;
    core::SyncCtx            ctx{};
  };

  struct AsyncRt {
    explicit AsyncRt(const core::NodeSpec &spec)
        : wait_input(std::format("Wait for input: {}", spec.name)),
          wait_output(std::format("Wait for output slot: {}", spec.name)),
          pop_trace(task_range_name("async pop", spec)),
          push_trace(task_range_name("async push", spec)),
          cancel_trace(task_range_name("async cancel", spec)),
          commit_trace(task_range_name("commit outputs", spec)),
          release_trace(task_range_name("release outputs", spec)) {}

    core::IAsyncTask                     *task = nullptr;
    std::vector<core::TView>              in_views;
    std::vector<core::TView>              out_views;
    std::vector<std::vector<core::TView>> group_views;
    core::AsyncPushCtx                    pctx{};
    core::AsyncPopCtx                     xctx{};
    nvtx3::registered_string wait_input, wait_output, pop_trace, push_trace, cancel_trace,
        commit_trace, release_trace;
  };

  using NodeRt = std::variant<SyncRt, AsyncRt>;

  void init_tviews();
  void build_event_handles();
  void build_nodes_rts();
  void init_const_task_states();
  void reset_metrics_state();
  void start_metrics_thread();
  void stop_metrics_thread();
  void metrics_loop();
  void aggregate_metrics(double interval_seconds);
  void record_node_sample(std::size_t idx, uint64_t duration_ns, uint64_t host_bytes,
                          uint64_t device_bytes);
  static std::pair<uint64_t, uint64_t> sum_bytes(std::span<const core::TView> views);

  void run_router();

  void run_section(int section_id);
  bool inputs_closed(GraphPlan::vertex_descriptor v) const;
  void finish_section(int section_id);
  bool run_prequeued_section(int section_id);
  void retire_prequeued(int section_id, bool cleanup = false);

  /// This function acquires all owned inputs for the given node.
  /// Owning tasks publish memory by updating their compiler-provided Storage;
  /// all scheduler TViews retain pointers to that stable Storage object.
  /// Waits for each owned input to become available, unless interrupted by a stop request.
  /// @param[in,out] port Next input port to process; starts at 0 and skips non-owned ports.
  /// Preserved on interruption to avoid duplicate acquisition. Equals owned_inputs.size() on
  /// completion; reset to 0 for the next node.
  /// @warning This function must be called on a synchronous or asynchronous
  /// producer node only.
  void acquire_owned_inputs(GraphPlan::vertex_descriptor v, size_t &port);

  /// This function releases all owned outputs for the given node.
  /// Pointer cleanup remains the owning task's responsibility.
  /// This function does not block; a pause request may interrupt it between releases.
  /// @param[in,out] port Next output port to process; starts at 0 and skips non-owned ports.
  /// Preserved on pause to avoid duplicate release. Equals owned_outputs.size() on completion;
  /// reset to 0 for the next node.
  void release_owned_outputs(GraphPlan::vertex_descriptor v, size_t &port);

  /// Executes a synchronous node.
  /// @warning This function must be called on a synchronous node only.
  [[nodiscard]] core::OpResult run_sync(GraphPlan::vertex_descriptor v, bool prequeued = false);
  std::string                  ordinary_prequeue_reason(const Section &section) const;

  /// Executes an asynchronous consumer node.
  /// @warning This function must be called on an asynchronous consumer node only.
  [[nodiscard]] core::OpResult run_async_cons(GraphPlan::vertex_descriptor v);

  /// Executes an asynchronous producer node.
  /// @warning This function must be called on an asynchronous producer node only.
  [[nodiscard]] core::OpResult run_async_prod(GraphPlan::vertex_descriptor v);

private:
  bool                  finite_mode_ = false;
  std::vector<uint8_t>  node_eof_, producer_closed_, node_ran_;
  std::atomic<size_t>   finished_sections_{0};
  std::atomic<bool>     completed_{false};
  std::atomic<bool>     running_{false};  ///< True if the scheduler is running.
  std::atomic<uint64_t> stream_epoch_{0}; ///< Current source-stream epoch.
  std::atomic<bool>     stop_{false};     ///< True if a stop has been requested.
  std::atomic<bool>     paused_{false};
  std::atomic<bool>     aborted_{false};
  bool                  tasks_cancelled_ = false;
  std::map<std::string, std::vector<GraphPlan::vertex_descriptor>, std::less<>> parameter_sources_;
  std::mutex                                                                    parameter_mutex_;
  std::shared_ptr<const core::ParameterValues>                                  requested_;
  std::atomic<bool>                                                             pending_edit_{true};
  std::optional<GraphPlan::vertex_descriptor>                                   acknowledgement_;
  std::atomic<uint64_t>                                                         acknowledged_{0};
  core::ParameterSnapshot admitted_; ///< Only touched by the single admission section.
  struct PreparedRevision {
    uint64_t              revision = 0;
    std::optional<size_t> mode;
  };
  std::vector<PreparedRevision> prepared_revisions_;
  struct SectionCheckpoint {
    enum class Stage { AcquireSync, AcquireProducer, Pop, Compute, Barrier, Push, Release };
    Stage                                     stage               = Stage::AcquireSync;
    size_t                                    node                = 0;
    size_t                                    port                = 0;
    size_t                                    const_node          = 0;
    size_t                                    const_input_port    = 0;
    size_t                                    const_release_node  = 0;
    size_t                                    const_output_port   = 0;
    bool                                      computation_started = false;
    bool                                      graph_submitted     = false;
    size_t                                    mode                = 0;
    core::ParameterSnapshot                   parameter;
    std::vector<GraphPlan::vertex_descriptor> produced;
    std::vector<GraphPlan::vertex_descriptor> completed_const_nodes;
  };
  std::vector<SectionCheckpoint> checkpoints_;
  std::vector<uint8_t>           section_finished_;
  struct Reservation {
    GraphPlan::vertex_descriptor node;
    core::AsyncTicket            ticket;
    uint64_t                     duration_ns = 0;
    size_t                       group       = 0;
  };
  struct InFlight {
    InFlight() { CUDA_CHECK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming)); }
    ~InFlight() { CUDA_CHECK_NT(cudaEventDestroy(done)); }
    InFlight(const InFlight &)                           = delete;
    InFlight                &operator=(const InFlight &) = delete;
    cudaEvent_t              done                        = nullptr;
    std::vector<Reservation> pushes, pops;
    bool                     acquired  = false;
    bool                     prepared  = false;
    core::ParameterSnapshot  parameter;
    size_t                   next_sync = 0;
    size_t                   mode      = 0;
    // Storage is shared by task contexts. Save addresses, rather than copying mutable TViews.
    std::vector<std::pair<core::Storage *, std::byte *>> bindings;
    struct OwnedOutput {
      GraphPlan::vertex_descriptor node;
      size_t                       port;
      core::Storage               *storage;
      std::byte                   *pointer;
    };
    std::vector<OwnedOutput>                owned_outputs;
    std::optional<detail::PrequeueNvtxSlot> trace;
  };
  void release_prequeued_outputs(int section_id, InFlight &slot);
  struct PrequeueState {
    PrequeueState(const std::string &name, const nvtx3::registered_string &registered)
        : section_name(registered),
          full_name(std::format("{} / Window full: 2/2 in flight", name)) {
      for (size_t i = 0; i < slots.size(); ++i)
        slots[i].trace.emplace(name, i);
    }
    void update_window() {
      if (size == slots.size())
        window_full.set(full_name, size, nvtx3::rgb{89, 161, 79});
      else
        window_full.clear();
    }
    nvtx3::registered_string section_name;
    nvtx3::registered_string full_name;
    std::map<std::pair<GraphPlan::vertex_descriptor, size_t>, nvtx3::registered_string> wait_input;
    std::map<GraphPlan::vertex_descriptor, nvtx3::registered_string>                    wait_output;
    std::vector<uint8_t>                                                                group_eof;
    std::array<InFlight, 2>                                                             slots;
    size_t                        head = 0, size = 0;
    uint64_t                      next_iteration = 0;
    detail::PrequeueNvtxCondition window_full;
  };
  std::vector<std::unique_ptr<PrequeueState>> prequeues_;
  std::vector<nvtx3::registered_string>       section_traces_;
  const GraphPlan                            &graph_;    ///< The computational graph to execute.
  const std::vector<Section>                 &sections_; ///< Execution sections.
  ExecResouces &res_; ///< Execution resources (streams, tasks, tensors).

  /// Stable TViews for all tensors by their IDs. Copies across node contexts
  /// observe ownership changes through their shared Storage pointers.
  std::vector<core::TView> tviews_;

  std::vector<NodeRt>               node_rts_; ///< Runtime data for each node.
  std::vector<std::string>          node_names_;
  std::vector<core::ConstTaskState> const_task_states_;

  std::mutex              const_init_mutex_;
  std::condition_variable const_init_cv_;
  std::size_t             const_init_sections_ready_ = 0;
  bool                    const_init_complete_       = false;

  struct NodeMetricAccumulator {
    std::atomic<uint64_t> duration_ns{0};
    std::atomic<uint64_t> run_count{0};
    std::atomic<uint64_t> total_successes{0};
    std::atomic<uint64_t> host_bytes{0};
    std::atomic<uint64_t> device_bytes{0};

    NodeMetricAccumulator() = default;

    NodeMetricAccumulator(const NodeMetricAccumulator &other) {
      total_successes.store(other.total_successes.load(std::memory_order_relaxed));
      duration_ns.store(other.duration_ns.load(std::memory_order_relaxed),
                        std::memory_order_relaxed);
      run_count.store(other.run_count.load(std::memory_order_relaxed), std::memory_order_relaxed);
      host_bytes.store(other.host_bytes.load(std::memory_order_relaxed), std::memory_order_relaxed);
      device_bytes.store(other.device_bytes.load(std::memory_order_relaxed),
                         std::memory_order_relaxed);
    }

    NodeMetricAccumulator &operator=(const NodeMetricAccumulator &other) {
      if (this == &other) {
        return *this;
      }
      total_successes.store(other.total_successes.load(std::memory_order_relaxed));
      duration_ns.store(other.duration_ns.load(std::memory_order_relaxed),
                        std::memory_order_relaxed);
      run_count.store(other.run_count.load(std::memory_order_relaxed), std::memory_order_relaxed);
      host_bytes.store(other.host_bytes.load(std::memory_order_relaxed), std::memory_order_relaxed);
      device_bytes.store(other.device_bytes.load(std::memory_order_relaxed),
                         std::memory_order_relaxed);
      return *this;
    }

    NodeMetricAccumulator(NodeMetricAccumulator &&other) noexcept : NodeMetricAccumulator(other) {}

    NodeMetricAccumulator &operator=(NodeMetricAccumulator &&other) noexcept {
      return (*this = other);
    }
  };

  std::vector<NodeMetricAccumulator> metric_accumulators_;
  std::vector<NodeMetricAccumulator> graph_metric_accumulators_;

  mutable std::mutex                 metrics_mutex_;
  std::map<std::string, NodeMetrics> latest_metrics_;
  std::map<std::string, NodeMetrics> latest_section_graph_metrics_;
  std::chrono::milliseconds          metrics_interval_;
  std::atomic<bool>                  metrics_running_{false};
  std::thread                        metrics_thread_;
  std::condition_variable            metrics_cv_;
  mutable std::mutex                 metrics_thread_mutex_;

  std::vector<std::thread> threads_; ///< Threads for each section.

  holoflow_event::Router                                     router_;
  std::map<std::string, holoflow_event::Router::NodeHandles> event_handles_;
  std::atomic_flag                                           failure_dumped_ = ATOMIC_FLAG_INIT;
  Scheduler::FailureCallback                                 failure_callback_;
  Scheduler::FailurePolicy                                   failure_policy_;
  mutable std::mutex                                         failure_mutex_;
  std::exception_ptr                                         failure_;

  std::size_t              terminal_nodes_ = 0;          ///< Number of graph terminal nodes.
  std::atomic<std::size_t> completed_terminal_nodes_{0}; ///< Terminal nodes that reached EOF.
};

Scheduler::Impl::Impl(const GraphPlan &graph, const std::vector<Section> &sections,
                      ExecResouces &resources, std::chrono::milliseconds metrics_interval,
                      Scheduler::FailureCallback failure_callback,
                      Scheduler::FailurePolicy   failure_policy)
    : graph_(graph), sections_(sections), res_(resources), metrics_interval_(metrics_interval),
      failure_callback_(std::move(failure_callback)), failure_policy_(failure_policy) {
  tracing::ScopedTrace trace("Initialize Scheduler", "scheduler");

  if (failure_policy_ == Scheduler::FailurePolicy::Abort && failure_callback_) {
    detail::set_bug_callback([this](std::string_view file, std::size_t line) {
      if (!failure_dumped_.test_and_set(std::memory_order_relaxed)) {
        failure_callback_("HOLOFLOW_BUG", detail::current_node_name(),
                          std::format("Fatal bug at {}:{}", file, line));
      }
    });
  } else if (failure_policy_ == Scheduler::FailurePolicy::Abort) {
    detail::set_bug_callback({});
  }

  if (metrics_interval_.count() <= 0) {
    metrics_interval_ = std::chrono::milliseconds{1};
  }

  for (const auto vertex : boost::make_iterator_range(boost::vertices(graph_))) {
    if (boost::out_degree(vertex, graph_) == 0) {
      ++terminal_nodes_;
    }
  }

  // init_tensor_tables();
  // bind_resource_tensors();
  {
    tracing::ScopedTrace scope("Initialize Tensor Views", "scheduler");
    init_tviews();
  }
  {
    tracing::ScopedTrace scope("Build Event Handles", "scheduler");
    build_event_handles();
  }
  {
    tracing::ScopedTrace scope("Build Node Runtime State", "scheduler");
    build_nodes_rts();
  }
  init_const_task_states();
  node_eof_.assign(num_vertices(graph_), 0);
  node_ran_.assign(num_vertices(graph_), 0);
  producer_closed_.assign(num_vertices(graph_), 0);
  auto initial = std::make_shared<core::ParameterValues>();
  for (const auto v : boost::make_iterator_range(vertices(graph_))) {
    finite_mode_ |= graph_[v].infer.finite_source;
    if (graph_[v].spec.kind == "semi_constant") {
      const auto &settings = graph_[v].spec.settings;
      if (settings.value("acknowledge", false)) {
        if (acknowledgement_)
          throw std::invalid_argument("Multiple parameter acknowledgement points");
        acknowledgement_ = v;
      }
      const auto key = settings.at("key").get<std::string>();
      parameter_sources_[key].push_back(v);
      initial->emplace(
          key, core::ParameterEntry{core::encode_parameter(settings, settings.at("initial"))});
    }
  }
  requested_ = std::move(initial);
  prepared_revisions_.resize(sections_.size());
  prequeues_.resize(sections_.size());
  section_traces_.reserve(sections_.size());
  for (const auto &section : sections_)
    section_traces_.emplace_back(section.name);
}

Scheduler::Impl::~Impl() {
  try {
    if (is_running() || paused_.load()) {
      request_stop();
      wait();
    }
  } catch (const std::exception &e) {
    logger()->error("Scheduler cleanup failed: {}", e.what());
  } catch (...) {
    logger()->error("Scheduler cleanup failed");
  }
  stop_metrics_thread();
  if (failure_policy_ == Scheduler::FailurePolicy::Abort)
    detail::set_bug_callback({});
}

void Scheduler::Impl::rethrow_failure() const {
  std::lock_guard lock(failure_mutex_);
  if (failure_)
    std::rethrow_exception(failure_);
}

void Scheduler::Impl::handle_failure(std::string_view thread_name, std::string_view node_name) {
  if (failure_policy_ == Scheduler::FailurePolicy::Abort)
    log_and_abort_current_exception(thread_name, node_name, failure_callback_, failure_dumped_);

  std::string message;
  try {
    throw;
  } catch (const std::exception &e) {
    message = e.what();
  } catch (...) {
    message = "<non-std exception>";
  }
  {
    std::lock_guard lock(failure_mutex_);
    if (!failure_)
      failure_ = std::make_exception_ptr(
          std::runtime_error(std::format("{}: node '{}': {}", thread_name, node_name, message)));
  }
  aborted_.store(true);
  paused_.store(false);
  stop_.store(true);
  const_init_cv_.notify_all();
}

void Scheduler::Impl::set_metrics_interval(std::chrono::milliseconds interval) {
  if (interval.count() <= 0) {
    interval = std::chrono::milliseconds{1};
  }
  {
    std::lock_guard<std::mutex> lock(metrics_thread_mutex_);
    metrics_interval_ = interval;
  }
  metrics_cv_.notify_all();
}

std::map<std::string, NodeMetrics> Scheduler::Impl::metrics() const {
  std::lock_guard<std::mutex> lock(metrics_mutex_);
  return latest_metrics_;
}

std::map<std::string, NodeMetrics> Scheduler::Impl::section_graph_metrics() const {
  std::lock_guard<std::mutex> lock(metrics_mutex_);
  return latest_section_graph_metrics_;
}

nlohmann::json Scheduler::Impl::section_graph_diagnostics() const {
  auto result = nlohmann::json::array();
  for (const auto &[id, graphs] : res_.section_cuda_graphs)
    result.push_back(graphs->snapshot());
  return result;
}

void Scheduler::Impl::start() {
  rethrow_failure();
  // An enclosing NVTX range would project across all replays of the graphs built here.
  tracing::ScopedTrace trace("Scheduler Start", "scheduler", tracing::TraceTarget::PerfettoOnly);
  logger()->info("[Scheduler::start] Starting scheduler");
  stream_epoch_.store(0, std::memory_order_release);
  {
    // A finite run freezes its parameters before any worker can admit a packet.
    std::lock_guard lock(parameter_mutex_);
    if (running_.exchange(true)) {
      logger()->warn("[Scheduler::start] Scheduler is already running");
      return;
    }
  }

  const bool resume = paused_.exchange(false) && !aborted_.load();
  aborted_.store(false);
  stop_.store(false);
  {
    std::lock_guard lock(const_init_mutex_);
    const_init_sections_ready_ = 0;
    const_init_complete_       = sections_.empty();
  }
  if (!resume) {
    completed_.store(false);
    finished_sections_.store(0);
    std::ranges::fill(node_eof_, 0);
    std::ranges::fill(node_ran_, 0);
    std::ranges::fill(producer_closed_, 0);
    checkpoints_.assign(sections_.size(), SectionCheckpoint{});
    section_finished_.assign(sections_.size(), 0);
    tasks_cancelled_ = false;
  }
  if (sections_.empty()) {
    stop_.store(true);
    running_.store(false);
    return;
  }
  try {
    {
      tracing::ScopedTrace drain("Drain Startup CUDA Streams", "scheduler");
      for (const auto &[id, stream] : res_.streams) {
        tracing::ScopedTrace stream_trace(std::format("Synchronize Startup Stream {}", id),
                                          "detail");
        CUDA_CHECK(cudaStreamSynchronize(stream.get()));
      }
    }
    if (!resume) {
      tracing::ScopedTrace graphs("Prepare Startup CUDA Graphs", "scheduler",
                                  tracing::TraceTarget::PerfettoOnly);
      refresh_section_cuda_graphs(graph_, sections_, res_, true);
    }
    for (const auto &section : sections_) {
      auto it = res_.section_cuda_graphs.find(section.id);
      if (it == res_.section_cuda_graphs.end())
        continue;
      auto      &graphs          = *it->second;
      const auto ordinary_reason = ordinary_prequeue_reason(section);
      const bool eligible =
          !finite_mode_ && section.supports_prequeue && (graphs.enabled || ordinary_reason.empty());
      graphs.prequeue_depth.store(eligible ? 2 : 1, std::memory_order_relaxed);
      std::lock_guard lock(graphs.diagnostic_mutex);
      graphs.diagnostics["prequeue_fallback_reason"] =
          eligible                    ? ""
          : finite_mode_              ? "finite source requires serial draining"
          : section.supports_prequeue ? ordinary_reason
                                      : section.prequeue_fallback_reason;
      graphs.diagnostics["prequeue_execution_mode"] =
          eligible ? (graphs.enabled ? "cuda_graph" : "ordinary") : "serial";
    }
    // Graph preparation writes before eligibility is selected. Publish the actual scheduling
    // decision as well, including on resume, before any worker can update runtime counters.
    write_section_cuda_graph_diagnostics(res_);
    detail::refresh_compilation_success_dot(graph_, sections_, res_);
  } catch (...) {
    running_.store(false);
    throw;
  }
  {
    tracing::ScopedTrace scope("Reset Scheduler Metrics", "scheduler");
    completed_terminal_nodes_.store(0);
    reset_metrics_state();
  }
  {
    tracing::ScopedTrace scope("Start Metrics Thread", "scheduler");
    start_metrics_thread();
  }
  tracing::ScopedTrace workers("Create Scheduler Workers", "scheduler");
  threads_.reserve(sections_.size());
  for (size_t i = 0; i < sections_.size(); i++) {
    threads_.emplace_back(&Scheduler::Impl::run_section, this, static_cast<int>(i));
  }

  threads_.emplace_back(&Scheduler::Impl::run_router, this);
}

void Scheduler::Impl::request_pause() {
  if (!running_.load() || stop_.load())
    return;

  paused_.store(true);
  stop_.store(true);
  const_init_cv_.notify_all();
}

void Scheduler::Impl::request_stop() {
  tracing::ScopedTrace trace("Scheduler Request Stop", "scheduler");
  logger()->info("[Scheduler::request_stop] Requesting scheduler to stop");
  if (completed_.load())
    return;
  aborted_.store(true);
  const bool was_paused = paused_.exchange(false);
  if (!running_.load()) {
    if (!was_paused)
      logger()->warn("[Scheduler::request_stop] Scheduler is not running");
    return;
  }
  if (stop_.exchange(true)) {
    logger()->warn("[Scheduler::request_stop] Stop already requested");
    const_init_cv_.notify_all();
    return;
  }
  const_init_cv_.notify_all();
}

void Scheduler::Impl::wait() {
  tracing::ScopedTrace trace("Scheduler Wait", "scheduler");
  logger()->info("[Scheduler::wait] Waiting for scheduler to stop");
  for (auto &t : threads_) {
    auto tid = GetThreadId(static_cast<HANDLE>(t.native_handle()));
    logger()->debug("[Scheduler::wait] Joining thread {}...", tid);
    {
      tracing::ScopedTrace join(std::format("Join Worker {}", tid), "detail");
      t.join();
    }
    logger()->debug("[Scheduler::wait] Thread {} joined", tid);
  }

  threads_.clear();
  {
    tracing::ScopedTrace drain("Drain Stopped CUDA Streams", "scheduler");
    for (const auto &[id, stream] : res_.streams)
      CUDA_CHECK(cudaStreamSynchronize(stream.get()));
  }
  // A pause may already have joined its workers. Abort/destruction must still return held
  // outputs (including camera DMA buffers) before compatible tasks migrate to a new compilation.
  if (aborted_.load()) {
    for (size_t i = 0; i < prequeues_.size(); ++i) {
      if (!prequeues_[i])
        continue;
      auto &state = *prequeues_[i];
      while (state.size)
        retire_prequeued(static_cast<int>(i), true);
      auto &slot = state.slots[state.head];
      if (slot.acquired) {
        for (auto it = slot.pops.rbegin(); it != slot.pops.rend(); ++it)
          std::get<AsyncRt>(node_rts_.at(it->node))
              .task->cancel_output_group(it->group, it->ticket);
        for (auto it = slot.pushes.rbegin(); it != slot.pushes.rend(); ++it)
          std::get<AsyncRt>(node_rts_.at(it->node)).task->cancel_push(it->ticket);
        release_prequeued_outputs(static_cast<int>(i), slot);
        slot.pops.clear();
        slot.pushes.clear();
        slot.bindings.clear();
        slot.acquired  = false;
        slot.next_sync = 0;
      }
    }
    for (auto &checkpoint : checkpoints_) {
      const bool   releasing = checkpoint.stage == SectionCheckpoint::Stage::Release;
      const size_t first     = releasing ? checkpoint.node : 0;
      for (size_t i = first; i < checkpoint.produced.size(); ++i) {
        size_t port = releasing && i == first ? checkpoint.port : 0;
        release_owned_outputs(checkpoint.produced[i], port);
      }
      for (size_t i = checkpoint.const_release_node; i < checkpoint.completed_const_nodes.size();
           ++i) {
        size_t port = i == checkpoint.const_release_node ? checkpoint.const_output_port : 0;
        release_owned_outputs(checkpoint.completed_const_nodes[i], port);
      }
      checkpoint = SectionCheckpoint{};
    }
  }
  // Pause retains task state and held buffers. Cancel only after all workers have joined,
  // including when a previously paused scheduler is stopped or destroyed.
  if (!completed() && !paused_.load() && !tasks_cancelled_) {
    for (const auto &section : sections_) {
      for (auto v : section.sync_topo)
        cancel_sync(v);
    }
    for (auto v : boost::make_iterator_range(vertices(graph_)))
      if (graph_[v].infer.kind == core::TaskKind::Async)
        cancel_async(v);
    tasks_cancelled_ = true;
  }
  logger()->info("[Scheduler::wait] Scheduler stopped");
  running_.store(false);
  {
    tracing::ScopedTrace metrics("Stop Metrics Thread", "scheduler");
    stop_metrics_thread();
  }
  tracing::ScopedTrace diagnostics("Submit Shutdown CUDA Graph Diagnostics", "scheduler");
  write_section_cuda_graph_diagnostics(res_);
  for (const auto &[id, graphs] : res_.section_cuda_graphs) {
    const auto report = graphs->snapshot();
    logger()->info("[CUDA graphs] {} shutdown: {} launches, {} ordinary iterations, {} pointer "
                   "misses, {} tuple misses",
                   report["section"].get<std::string>(), report["launches"].dump(),
                   report["ordinary_iterations"].dump(), report["pointer_misses"].dump(),
                   report["tuple_misses"].dump());
  }
  // TODO: Is this really the best place to reset running_?
}

bool Scheduler::Impl::is_running() const { return running_.load(); }

bool Scheduler::Impl::stop_requested() const { return stop_.load(); }

std::string_view Scheduler::Impl::current_node_name() const noexcept {
  return detail::current_node_name();
}

bool Scheduler::Impl::ui_try_send(const std::string &node_id, nlohmann::json &&data) noexcept {
  return router_.ui_try_send(node_id, std::move(data));
}

std::optional<holoflow_event::Event> Scheduler::Impl::ui_try_receive() noexcept {
  return router_.ui_try_receive();
}

void Scheduler::Impl::init_tviews() {
  auto nb_tids = count_distinct_tids(graph_);
  tviews_.assign(nb_tids, core::TView{});

  for (auto &[tid, tdesc] : res_.tensor_descs) {
    auto sid        = res_.tid_to_sid.at(tid);
    auto storage    = res_.storages.at(sid).get();
    tviews_.at(tid) = core::TView{tdesc, storage};
  }
}

// void Scheduler::init_tensor_tables() {
//   auto nb_tids = count_distinct_tids(graph_);
//   storages_.assign(nb_tids, core::Storage{});
//   tviews_.assign(nb_tids, core::TView{});
// }

// void Scheduler::bind_resource_tensors() {
// for (auto &[tid, tensor] : res_.tensors) {
//   auto v = tensor.view();

//   storages_.at(tid) = *v.storage;
//   tviews_.at(tid)   = core::TView{v.desc, &storages_.at(tid)};
// }
// }

void Scheduler::Impl::build_event_handles() {
  event_handles_.clear();
  for (auto v : boost::make_iterator_range(boost::vertices(graph_))) {
    const auto &np = graph_[v];
    event_handles_.emplace(np.spec.name, router_.bind_node(np.spec.name));
  }
}

void Scheduler::Impl::build_nodes_rts() {
  const auto num_vertices = boost::num_vertices(graph_);
  node_rts_.reserve(num_vertices);
  node_names_.resize(num_vertices);
  metric_accumulators_.resize(num_vertices);

  for (auto v : boost::make_iterator_range(boost::vertices(graph_))) {
    const auto idx      = boost::get(boost::vertex_index, graph_, v);
    const auto &np       = graph_[v];
    // GraphPlan uses vecS, so vertices are visited in runtime index order.
    HOLOFLOW_CHECK(idx == node_rts_.size());
    node_names_.at(idx) = np.spec.name;
    auto *task          = res_.tasks.at(np.spec.name).get();
    HOLOFLOW_CHECK(task != nullptr, "Task for node {} is null", np.spec.name);

    // Build in_views and out_views
    std::vector<core::TView> in_views(np.in_tids.size());
    std::vector<core::TView> out_views(np.out_tids.size());

    for (size_t i = 0; i < np.in_tids.size(); ++i) {
      int tid     = np.in_tids[i];
      in_views[i] = tviews_.at(tid);
    }

    for (size_t i = 0; i < np.out_tids.size(); ++i) {
      int tid      = np.out_tids[i];
      out_views[i] = tviews_.at(tid);
    }

    if (auto *st = dynamic_cast<core::ISyncTask *>(task)) {
      SyncRt srt{np.spec};
      srt.task             = st;
      srt.in_views         = in_views;
      srt.out_views        = out_views;
      srt.ctx.inputs       = srt.in_views;
      srt.ctx.outputs      = srt.out_views;
      srt.ctx.cancelled    = &stop_;
      srt.ctx.event_writer = &event_handles_.at(np.spec.name).out;
      srt.ctx.event_reader = &event_handles_.at(np.spec.name).in;
      srt.ctx.stream_epoch = &stream_epoch_;
      node_rts_.emplace_back(std::move(srt));
    } else if (auto *at = dynamic_cast<core::IAsyncTask *>(task)) {
      AsyncRt art{np.spec};
      art.task            = at;
      art.in_views        = in_views;
      art.out_views       = out_views;
      art.pctx.inputs     = art.in_views;
      art.pctx.cancelled  = &stop_;
      for (const auto &group : np.infer.output_groups) {
        auto &views = art.group_views.emplace_back();
        for (const auto port : group)
          views.push_back(out_views[port]);
      }
      art.xctx.outputs   = art.out_views;
      art.xctx.cancelled = &stop_;
      node_rts_.emplace_back(std::move(art));
    } else {
      HOLOFLOW_BUG("Task for node {} is neither sync nor async", np.spec.name);
    }
  }
}

void Scheduler::Impl::init_const_task_states() {
  const auto num_vertices = boost::num_vertices(graph_);
  const_task_states_.assign(num_vertices, core::ConstTaskState::NotConstant);

  for (auto v : boost::make_iterator_range(boost::vertices(graph_))) {
    if (graph_[v].infer.constness == core::ConstInferenceState::Constant) {
      const auto idx             = boost::get(boost::vertex_index, graph_, v);
      const_task_states_.at(idx) = graph_[v].evaluated ? core::ConstTaskState::ConstantComputed
                                                       : core::ConstTaskState::ConstantNotComputed;
    }
  }
}

void Scheduler::Impl::run_router() {
  tracing::set_thread_name("Scheduler Router");
  try {
    logger()->info("[Scheduler::run_router] Starting event router");
    while (!stop_.load()) {
      router_.tick();
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    logger()->info("[Scheduler::run_router] Event router stopped");
  } catch (...) {
    stop_.store(true);
    const_init_cv_.notify_all();
    handle_failure("Scheduler::run_router", {});
  }
}

bool Scheduler::Impl::inputs_closed(GraphPlan::vertex_descriptor v) const {
  size_t open = 0, closed = 0;
  for (auto e : boost::make_iterator_range(in_edges(v, graph_))) {
    const auto upstream = source(e, graph_);
    if (graph_[upstream].on_change ||
        graph_[upstream].infer.constness == core::ConstInferenceState::Constant)
      continue;
    if (node_eof_[upstream])
      ++closed;
    else
      ++open;
  }
  if (closed && open)
    throw std::runtime_error("Changing input streams have unequal lengths");
  return closed != 0 || (open == 0 && in_degree(v, graph_) != 0 && node_ran_[v] != 0);
}

void Scheduler::Impl::finish_section(int section_id) {
  section_finished_.at(section_id) = 1;
  if (finished_sections_.fetch_add(1) + 1 == sections_.size()) {
    completed_.store(true);
    stop_.store(true);
  }
}

// -------------------------------------------------------------------------------------------------
// Double-buffered section execution
// -------------------------------------------------------------------------------------------------

std::string Scheduler::Impl::ordinary_prequeue_reason(const Section &section) const {
  for (auto v : section.sync_topo) {
    const auto *task =
        static_cast<const core::ISyncTask *>(res_.tasks.at(graph_[v].spec.name).get());
    if (!task->supports_prequeued_execution())
      return graph_[v].spec.name + " does not support prequeued execution";
  }
  return {};
}

void Scheduler::Impl::release_prequeued_outputs(int section_id, InFlight &slot) {
  auto &state = *prequeues_.at(section_id);
  for (auto &output : slot.owned_outputs) {
    if (!output.storage)
      continue;
    auto *storage               = output.storage;
    storage->ptr                = output.pointer;
    auto &runtime               = std::get<SyncRt>(node_rts_.at(output.node));
    detail::current_node_name() = graph_[output.node].spec.name;
    runtime.task->release_output(static_cast<int>(output.port));
    output.storage = nullptr; // A later cleanup must not release this loan twice.
    storage->ptr   = nullptr;
    // Retiring an older view must not clear a newer iteration's published binding.
    for (size_t i = state.size; i > 0; --i) {
      const auto &other = state.slots[(state.head + i - 1) % state.slots.size()];
      if (&other == &slot)
        continue;
      const auto found = std::find_if(other.owned_outputs.begin(), other.owned_outputs.end(),
                                      [&](const auto &view) { return view.storage == storage; });
      if (found != other.owned_outputs.end()) {
        storage->ptr = found->pointer;
        break;
      }
    }
  }
  slot.owned_outputs.clear();
}

void Scheduler::Impl::retire_prequeued(int section_id, bool cleanup) {
  auto                          &state = *prequeues_.at(section_id);
  auto                          &slot  = state.slots[state.head];
  detail::FinishPrequeueNvtxSlot finish{*slot.trace};
  detail::PrequeueNvtxRanges     ranges{cleanup ? &state.section_name : nullptr};
  ranges.operation(*slot.trace, true);
  using Phase = detail::PrequeueNvtxPhase;
  ranges.phase(Phase::Wait);
  {
    const auto status = cudaEventQuery(slot.done);
    if (status == cudaErrorNotReady)
      CUDA_CHECK(cudaEventSynchronize(slot.done));
    else
      CUDA_CHECK(status);
  }
  if (!sync_observers.empty()) {
    const auto now = std::chrono::steady_clock::now();
    for (auto v : sections_.at(section_id).sync_topo) {
      const auto observer = sync_observers.find(v);
      if (observer != sync_observers.end() && observer->second.after_barrier)
        observer->second.notify(now);
    }
  }
  ranges.phase(Phase::Commit);
  for (const auto &reservation : slot.pushes) {
    detail::current_node_name() = graph_[reservation.node].spec.name;
    auto               &runtime = std::get<AsyncRt>(node_rts_.at(reservation.node));
    nvtx3::scoped_range task_range{runtime.commit_trace};
    runtime.task->commit_push(reservation.ticket);
  }
  ranges.phase(Phase::Release);
  for (const auto &reservation : slot.pops) {
    detail::current_node_name() = graph_[reservation.node].spec.name;
    auto               &runtime = std::get<AsyncRt>(node_rts_.at(reservation.node));
    nvtx3::scoped_range task_range{runtime.release_trace};
    runtime.task->release_output_group(reservation.group, reservation.ticket);
  }
  release_prequeued_outputs(section_id, slot);
  slot.pushes.clear();
  slot.pops.clear();
  slot.bindings.clear();
  slot.acquired  = false;
  slot.prepared  = false;
  slot.parameter = {};
  slot.next_sync = 0;
  state.head     = (state.head + 1) % state.slots.size();
  --state.size;
  state.update_window();
  res_.section_cuda_graphs.at(section_id)
      ->prequeue_retirements.fetch_add(1, std::memory_order_relaxed);
  detail::current_node_name() = {};
}

bool Scheduler::Impl::run_prequeued_section(int section_id) {
  const auto &section          = sections_.at(section_id);
  auto        graph_it         = res_.section_cuda_graphs.find(section.id);
  const auto  ordinary_reason  = ordinary_prequeue_reason(section);
  const bool  ordinary_allowed = ordinary_reason.empty();
  const bool  transactional =
      section.requires_reservations ||
      (finite_mode_ && section.supports_prequeue && section.async_cons.size() > 1 &&
       std::ranges::all_of(section.async_cons,
                           [&](auto v) { return graph_[v].infer.reserved_pop_eof; }) &&
       ordinary_allowed);
  const bool   serial_body = section.requires_reservations && !ordinary_allowed;
  const size_t depth       = finite_mode_ || serial_body || !section.supports_prequeue ? 1 : 2;
  if (section.requires_reservations && finite_mode_ &&
      !std::ranges::all_of(section.async_cons,
                           [&](auto v) { return graph_[v].infer.reserved_pop_eof; }))
    throw std::runtime_error("Section requires finite reserved pops");
  if ((finite_mode_ && !transactional) ||
      (!section.supports_prequeue && !section.requires_reservations) ||
      graph_it == res_.section_cuda_graphs.end() ||
      (!graph_it->second->enabled && !ordinary_allowed && !serial_body))
    return false;
  auto &graphs = *graph_it->second;
  graphs.prequeue_depth.store(depth, std::memory_order_relaxed);
  auto &owner = prequeues_.at(section_id);
  if (!owner) {
    owner = std::make_unique<PrequeueState>(section.name, section_traces_.at(section_id));
    owner->group_eof.resize(section.async_cons.size());
    for (size_t i = 0; i < section.async_cons.size(); ++i) {
      const auto v     = section.async_cons[i];
      const auto group = section.async_cons_groups.empty() ? 0 : section.async_cons_groups[i];
      owner->wait_input.try_emplace(
          std::pair{v, group},
          std::format("{} / Waiting for input: {} [{}]", section.name, graph_[v].spec.name, group));
    }
    for (auto v : section.async_prod)
      owner->wait_output.try_emplace(
          v, std::format("{} / Waiting for output slot: {}", section.name, graph_[v].spec.name));
    for (auto &slot : owner->slots) {
      slot.pushes.reserve(section.async_prod.size());
      slot.pops.reserve(section.async_cons.size());
      slot.bindings.reserve(section.async_prod.size() + section.async_cons.size());
      size_t owned_outputs = 0;
      for (auto v : section.sync_topo)
        owned_outputs +=
            static_cast<size_t>(std::ranges::count(graph_[v].infer.owned_outputs, true));
      slot.owned_outputs.reserve(owned_outputs);
    }
  }
  auto                         &state = *owner;
  detail::PrequeueNvtxRanges    ranges{&state.section_name};
  detail::PrequeueNvtxCondition pressure;
  using Phase         = detail::PrequeueNvtxPhase;
  const auto rollback = [&](InFlight &slot) {
    slot.parameter         = {};
    const auto cancel_pops = [&] {
      for (auto it = slot.pops.rbegin(); it != slot.pops.rend(); ++it)
        std::get<AsyncRt>(node_rts_.at(it->node)).task->cancel_output_group(it->group, it->ticket);
    };
    if (!finite_mode_)
      cancel_pops();
    for (auto it = slot.pushes.rbegin(); it != slot.pushes.rend(); ++it)
      std::get<AsyncRt>(node_rts_.at(it->node)).task->cancel_push(it->ticket);
    if (finite_mode_)
      cancel_pops();
    slot.pushes.clear();
    slot.pops.clear();
    slot.bindings.clear();
  };
  const auto control = [&](core::OpResult result) {
    if (result == core::OpResult::Eof) {
      aborted_.store(true);
      paused_.store(false);
      stop_.store(true);
    } else if (result == core::OpResult::Cancelled) {
      if (!paused_.load())
        aborted_.store(true);
      stop_.store(true);
    }
    return result == core::OpResult::Ok;
  };
  // Under CUDA tracing each unsuccessful query can generate multiple records.
  // Limit only idle retries. Queue acquisition and mandatory retirement stay immediate.
  const bool limit_queries = GetEnvironmentVariableA("HOLOFLOW_NSYS_LIMIT_QUERIES", nullptr, 0) > 0;
  using Clock = std::chrono::steady_clock;
  Clock::time_point next_query{};
  try {
    while (!stop_.load()) {
      if (state.size == depth) {
        ranges.end_operation();
        retire_prequeued(section_id);
        continue;
      }
      auto &slot = state.slots[(state.head + state.size) % state.slots.size()];
      if (!slot.trace->active())
        slot.trace->begin(state.next_iteration++);
      ranges.operation(*slot.trace);
      ranges.phase(Phase::Acquire);
      bool ready = true;
      if (!slot.acquired) {
        const auto reserve_outputs = [&] {
          for (auto v : section.async_prod) {
            detail::current_node_name() = graph_[v].spec.name;
            auto             &runtime   = std::get<AsyncRt>(node_rts_.at(v));
            core::AsyncTicket ticket;
            const auto        result = runtime.task->reserve_push(runtime.pctx, ticket);
            if (!control(result)) {
              if (result == core::OpResult::NotReady) {
                ranges.wait(runtime.wait_output);
                pressure.set(state.wait_output.at(v), state.size, nvtx3::rgb{225, 87, 89});
              }
              ready = false;
              break;
            }
            slot.pushes.push_back({v, ticket});
            for (size_t port = 0; port < runtime.in_views.size(); ++port)
              if (graph_[v].infer.owned_inputs[port]) {
                auto *storage = runtime.in_views[port].storage;
                slot.bindings.emplace_back(storage, storage->ptr);
              }
          }
        };
        if (!finite_mode_)
          reserve_outputs();
        size_t eof = 0;
        for (size_t i = 0; (ready || finite_mode_) && i < section.async_cons.size(); ++i) {
          if (finite_mode_ && state.group_eof[i]) {
            ++eof;
            ready = false;
            continue;
          }
          const auto v     = section.async_cons[i];
          const auto group = section.async_cons_groups.empty() ? 0 : section.async_cons_groups[i];
          detail::current_node_name() = graph_[v].spec.name;
          auto             &runtime   = std::get<AsyncRt>(node_rts_.at(v));
          const auto       &groups    = graph_[v].infer.output_groups;
          auto             &views = groups.empty() ? runtime.out_views : runtime.group_views[group];
          core::AsyncPopCtx ctx{views, &stop_};
          core::AsyncTicket ticket;
          const auto        started = std::chrono::steady_clock::now();
          const auto        result  = runtime.task->reserve_output_group(group, ctx, ticket);
          if (finite_mode_ && result == core::OpResult::Eof) {
            state.group_eof[i] = 1;
            ++eof;
            ready = false;
            continue;
          }
          if (!control(result)) {
            ready = false;
            if (result == core::OpResult::NotReady) {
              ranges.wait(runtime.wait_input);
              pressure.set(state.wait_input.at({v, group}), state.size, nvtx3::rgb{225, 87, 89});
              if (finite_mode_)
                continue;
            }
            break;
          }
          slot.pops.push_back(
              {v, ticket,
               static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now() - started)
                                         .count()),
               group});
          if (section.parameter_input == v)
            slot.parameter = ctx.parameter;
          for (size_t i = 0; i < views.size(); ++i) {
            const auto port = groups.empty() ? i : groups[group][i];
            if (graph_[v].infer.owned_outputs[port]) {
              auto *storage = views[i].storage;
              slot.bindings.emplace_back(storage, storage->ptr);
            }
          }
        }
        if (eof && !stop_.load()) {
          if (!slot.pops.empty())
            throw std::runtime_error("Changing input streams have unequal lengths");
          if (eof == section.async_cons.size()) {
            for (auto v : section.sync_topo) {
              auto &runtime = std::get<SyncRt>(node_rts_.at(v));
              runtime.task->end_of_stream(runtime.ctx);
              node_eof_[v] = 1;
            }
            CUDA_CHECK(cudaStreamSynchronize(section.stream));
            for (auto v : section.async_prod) {
              std::get<AsyncRt>(node_rts_.at(v)).task->close_input();
              producer_closed_[v] = 1;
            }
            finish_section(section_id);
            break;
          }
        }
        if (finite_mode_ && ready)
          reserve_outputs();
      }
      if (!ready || (stop_.load() && !slot.acquired)) {
        rollback(slot);
        if (!stop_.load() && state.size) {
          // A queue becoming ready can let us replace the retired slot while the other
          // iteration still runs. Only retire that remaining iteration once it is complete.
          if (limit_queries && Clock::now() < next_query) {
            std::this_thread::yield();
            continue;
          }
          const auto status = cudaEventQuery(state.slots[state.head].done);
          if (status == cudaSuccess) {
            ranges.end_operation();
            retire_prequeued(section_id);
            pressure.in_flight(state.size);
          } else {
            if (status != cudaErrorNotReady)
              CUDA_CHECK(status);
            if (limit_queries)
              next_query = Clock::now() + std::chrono::microseconds(10);
            std::this_thread::yield();
          }
        } else if (!stop_.load())
          std::this_thread::yield();
        continue;
      }
      slot.acquired = true;
      pressure.clear();
      ranges.phase(Phase::Compute);
      detail::current_node_name() = {};
      for (const auto &[storage, pointer] : slot.bindings)
        storage->ptr = pointer;
      const auto variant = graphs.enabled ? graphs.variant(res_.storages) : std::nullopt;
      if (graphs.enabled && !variant) {
        graphs.report_miss(res_.storages);
        rollback(slot);
        ranges.end_operation();
        slot.trace->finish();
        while (state.size)
          retire_prequeued(section_id);
        graphs.prequeue_depth.store(ordinary_allowed ? 2 : 1, std::memory_order_relaxed);
        {
          std::lock_guard lock(graphs.diagnostic_mutex);
          graphs.diagnostics["prequeue_fallback_reason"] = ordinary_allowed ? "" : ordinary_reason;
          graphs.diagnostics["prequeue_execution_mode"]  = ordinary_allowed ? "ordinary" : "serial";
        }
        slot.acquired = false;
        if (ordinary_allowed || serial_body)
          continue;
        return false;
      }
      if (!slot.prepared && (section.parameter_input || !section.prepare_topo.empty())) {
        prepare_parameters(section, slot.parameter);
        slot.prepared = true;
      }
      if (variant) {
        slot.mode = prepared_mode(section, graphs);
        prepare_cuda_graph_launch(section);
        const auto started = std::chrono::steady_clock::now();
        {
          nvtx3::scoped_range launch_range{graph_launch_name()};
          CUDA_CHECK(cudaGraphLaunch(graphs.executables.at(*variant + slot.mode), section.stream));
        }
        auto &acc = graph_metric_accumulators_.at(section_id);
        acc.duration_ns.fetch_add(
            static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                      std::chrono::steady_clock::now() - started)
                                      .count()),
            std::memory_order_relaxed);
        acc.run_count.fetch_add(1, std::memory_order_relaxed);
        graphs.launches.fetch_add(1, std::memory_order_relaxed);
        if (!graphs.mode_launches.empty())
          graphs.mode_launches[slot.mode].fetch_add(1, std::memory_order_relaxed);
        const auto now = std::chrono::steady_clock::now();
        for (auto v : section.sync_topo) {
          metric_accumulators_.at(v).total_successes.fetch_add(1, std::memory_order_relaxed);
          const auto observer = sync_observers.find(v);
          if (observer != sync_observers.end() && !observer->second.after_barrier)
            observer->second.notify(now);
        }
      } else {
        // Once host execution advances a source cursor, submit the complete bounded iteration
        // before observing pause/stop. Retrying a partially executed source would skip data.
        for (; slot.next_sync < section.sync_topo.size(); ++slot.next_sync) {
          const auto v                = section.sync_topo[slot.next_sync];
          detail::current_node_name() = graph_[v].spec.name;
          const auto result           = run_sync(v, !serial_body);
          if (serial_body && result == core::OpResult::Cancelled)
            break;
          if (result != core::OpResult::Ok)
            throw std::runtime_error("Unexpected control result during a reserved iteration");
          const auto observer = sync_observers.find(v);
          if (observer != sync_observers.end() && !observer->second.after_barrier)
            observer->second.notify(std::chrono::steady_clock::now());
          auto &runtime = std::get<SyncRt>(node_rts_.at(v));
          for (size_t port = 0; port < runtime.out_views.size(); ++port)
            if (graph_[v].infer.owned_outputs[port]) {
              auto *storage = runtime.out_views[port].storage;
              slot.owned_outputs.push_back({v, port, storage, storage->ptr});
            }
        }
        if (slot.next_sync != section.sync_topo.size())
          break;
        graphs.ordinary_iterations.fetch_add(1, std::memory_order_relaxed);
      }
      ranges.phase(Phase::Push);
      for (const auto &reservation : slot.pushes) {
        detail::current_node_name()      = graph_[reservation.node].spec.name;
        auto               &runtime      = std::get<AsyncRt>(node_rts_.at(reservation.node));
        const auto          push_started = std::chrono::steady_clock::now();
        nvtx3::scoped_range task_range{runtime.push_trace};
        if (std::ranges::find(section.parameter_outputs, reservation.node) !=
            section.parameter_outputs.end())
          runtime.task->bind_parameter(reservation.ticket, slot.parameter);
        runtime.task->enqueue_push(reservation.ticket);
        const auto duration = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  std::chrono::steady_clock::now() - push_started)
                                  .count();
        auto [host, device] = sum_bytes(runtime.in_views);
        record_node_sample(reservation.node, static_cast<uint64_t>(duration), host, device);
      }
      CUDA_CHECK(cudaEventRecord(slot.done, section.stream));
      slot.trace->mark_submitted();
      ranges.end_operation();
      for (const auto &reservation : slot.pops) {
        auto       &runtime = std::get<AsyncRt>(node_rts_.at(reservation.node));
        const auto &groups  = graph_[reservation.node].infer.output_groups;
        auto [host, device] =
            sum_bytes(groups.empty() ? std::span<const core::TView>(runtime.out_views)
                                     : std::span<const core::TView>{});
        if (!groups.empty())
          for (auto port : groups[reservation.group]) {
            const auto [port_host, port_device] = sum_bytes(std::span(&runtime.out_views[port], 1));
            host += port_host;
            device += port_device;
          }
        record_node_sample(reservation.node, reservation.duration_ns, host, device);
      }
      ++state.size;
      state.update_window();
      if (state.size > graphs.prequeue_peak.load(std::memory_order_relaxed))
        graphs.prequeue_peak.store(state.size, std::memory_order_relaxed);
      graphs.prequeue_submissions.fetch_add(1, std::memory_order_relaxed);
      detail::current_node_name() = {};
    }
  } catch (...) {
    // The current slot may contain ordinary CUDA work even though it has no completion event
    // yet. Drain it before returning its reservations and source views; preserve the exception.
    const auto failed_node = detail::current_node_name();
    auto      &slot        = state.slots[(state.head + state.size) % state.slots.size()];
    if (state.size < state.slots.size()) {
      try {
        CUDA_CHECK(cudaStreamSynchronize(section.stream));
        // Failed async enqueue operations may already own submitted tickets. Such tasks are
        // abandoned on this fatal path; cancellation is best effort after GPU access ends.
        for (auto it = slot.pops.rbegin(); it != slot.pops.rend(); ++it)
          std::get<AsyncRt>(node_rts_.at(it->node))
              .task->cancel_output_group(it->group, it->ticket);
        for (auto it = slot.pushes.rbegin(); it != slot.pushes.rend(); ++it) {
          try {
            std::get<AsyncRt>(node_rts_.at(it->node)).task->cancel_push(it->ticket);
          } catch (...) {
          }
        }
        // Older submitted loans must retire first, even when this iteration failed midway.
        while (state.size)
          retire_prequeued(section_id, true);
        release_prequeued_outputs(section_id, slot);
        slot.pushes.clear();
        slot.pops.clear();
        slot.bindings.clear();
        slot.acquired  = false;
        slot.next_sync = 0;
      } catch (...) {
        // Scheduler::wait still drains every section stream before task destruction.
      }
    }
    ranges.end_operation();
    for (auto &slot : state.slots)
      slot.trace->finish();
    state.window_full.clear();
    detail::current_node_name() = failed_node;
    throw;
  }
  ranges.end_operation();
  for (auto &slot : state.slots)
    if (!slot.trace->submitted())
      slot.trace->finish();
  // Pause retains both tickets and events. Abort/EOF cleanup runs in wait(), after all workers
  // have joined and all streams are drained, including when stopping an already paused scheduler.
  return true;
}

void Scheduler::Impl::run_section(int section_id) {
  const auto &sec = sections_.at(section_id);
  tracing::set_thread_name(detail::section_thread_name(sec, graph_));
  using Phase      = SectionNvtxRanges::Phase;
  auto &checkpoint = checkpoints_.at(section_id);
  using Stage      = SectionCheckpoint::Stage;
  std::string_view current_node_name;
  detail::current_node_name() = {};
  try {
    SectionNvtxRanges ranges;
    const auto        advance = [&](Stage next) {
      if (!(checkpoint.stage == Stage::AcquireSync && next == Stage::AcquireProducer))
        ranges.end_phase();
      checkpoint.stage = next;
      checkpoint.node  = 0;
      checkpoint.port  = 0;
    };

    // Initialize constant outputs once per scheduler lifetime. Checkpointed ports and completed
    // nodes let a paused scheduler resume without reacquiring or recomputing finished work.
    while (checkpoint.const_node < sec.const_sync_topo.size() && !stop_.load()) {
      const auto v                = sec.const_sync_topo[checkpoint.const_node];
      const auto idx              = boost::get(boost::vertex_index, graph_, v);
      current_node_name           = graph_[v].spec.name;
      detail::current_node_name() = current_node_name;

      if (const_task_states_.at(idx) != core::ConstTaskState::ConstantNotComputed) {
        ++checkpoint.const_node;
        checkpoint.const_input_port = 0;
        continue;
      }

      try {
        acquire_owned_inputs(v, checkpoint.const_input_port);
        if (stop_.load() || checkpoint.const_input_port != graph_[v].infer.owned_inputs.size())
          break;

        if (run_sync(v) != core::OpResult::Ok)
          break;

        const_task_states_.at(idx) = core::ConstTaskState::ConstantComputed;
        checkpoint.completed_const_nodes.push_back(v);
        ++checkpoint.const_node;
        checkpoint.const_input_port = 0;
      } catch (...) {
        rethrow_with_node_context(graph_, v, "execute_constant", section_id, sec.name);
      }
    }

    if (stop_.load()) {
      if (paused_.load())
        pause_section(sec);
      return;
    }

    while (checkpoint.const_release_node < checkpoint.completed_const_nodes.size()) {
      const auto v                = checkpoint.completed_const_nodes[checkpoint.const_release_node];
      current_node_name           = graph_[v].spec.name;
      detail::current_node_name() = current_node_name;
      try {
        release_owned_outputs(v, checkpoint.const_output_port);
      } catch (...) {
        rethrow_with_node_context(graph_, v, "release_constant_outputs", section_id, sec.name);
      }

      if (checkpoint.const_output_port != graph_[v].infer.owned_outputs.size() || stop_.load())
        break;

      ++checkpoint.const_release_node;
      checkpoint.const_output_port = 0;
    }

    if (stop_.load()) {
      if (paused_.load())
        pause_section(sec);
      return;
    }

    checkpoint.completed_const_nodes.clear();
    checkpoint.const_release_node = 0;
    checkpoint.const_output_port  = 0;
    current_node_name             = {};
    detail::current_node_name()   = {};
    // A pure graph has no iteration on which to admit its initial parameter.
    if (!stop_.load() && !sec.prepare_topo.empty() && sec.sync_topo.empty() &&
        sec.async_cons.empty() && sec.async_prod.empty() && !checkpoint.parameter.revision)
      prepare_parameters(sec, checkpoint.parameter);
    CUDA_CHECK(cudaStreamSynchronize(sec.stream));

    const bool any_recurring_work =
        std::any_of(sections_.begin(), sections_.end(), [](const Section &section) {
          return !section.sync_topo.empty() || !section.async_cons.empty() ||
                 !section.async_prod.empty();
        });

    // All sections must finish initializing constants before any of them can
    // enter the recurring loop or stop the scheduler for a constant-only graph.
    {
      std::unique_lock lock(const_init_mutex_);
      ++const_init_sections_ready_;
      if (const_init_sections_ready_ == sections_.size()) {
        const_init_complete_ = true;
        if (!any_recurring_work && !stop_.load()) {
          completed_.store(true);
          stop_.store(true);
        }
        const_init_cv_.notify_all();
      } else {
        const_init_cv_.wait(lock, [this] { return const_init_complete_ || stop_.load(); });
      }
    }

    if (stop_.load()) {
      if (paused_.load()) {
        pause_section(sec);
      }
      return;
    }
    if (section_finished_.at(section_id))
      return;
    const bool section_has_recurring_work =
        !sec.sync_topo.empty() || !sec.async_cons.empty() || !sec.async_prod.empty();
    if (!section_has_recurring_work) {
      if (finite_mode_) {
        finish_section(section_id);
      } else {
        while (!stop_.load())
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (paused_.load()) {
          pause_section(sec);
        }
      }
      return;
    }

    if (run_prequeued_section(section_id)) {
      if (paused_.load())
        pause_section(sec);
      return;
    }

    while (!stop_.load()) {
      current_node_name           = {};
      detail::current_node_name() = {};
      ranges.begin_iteration(section_traces_.at(section_id));
      switch (checkpoint.stage) {
      case Stage::AcquireSync:
      case Stage::AcquireProducer: {
        const auto &nodes = checkpoint.stage == Stage::AcquireSync ? sec.sync_topo : sec.async_prod;
        if (checkpoint.node == nodes.size()) {
          advance(checkpoint.stage == Stage::AcquireSync ? Stage::AcquireProducer : Stage::Pop);
          break;
        }
        const auto v                = nodes[checkpoint.node];
        current_node_name           = graph_[v].spec.name;
        detail::current_node_name() = current_node_name;
        try {
          if (std::ranges::any_of(graph_[v].infer.owned_inputs, [](bool owned) { return owned; }))
            ranges.phase(Phase::Acquire);
          acquire_owned_inputs(v, checkpoint.port);
        } catch (...) {
          rethrow_with_node_context(graph_, v, "acquire_owned_inputs", section_id, sec.name);
        }
        if (checkpoint.port == graph_[v].infer.owned_inputs.size()) {
          ++checkpoint.node;
          checkpoint.port = 0;
        }
        break;
      }
      case Stage::Pop:
        if (checkpoint.node == sec.async_cons.size()) {
          advance(Stage::Compute);
          break;
        }
        {
          const auto v                = sec.async_cons[checkpoint.node];
          current_node_name           = graph_[v].spec.name;
          detail::current_node_name() = current_node_name;
          try {
            ranges.phase(Phase::Pop);
            const auto result = run_async_cons(v);
            if (result == core::OpResult::Ok && sec.parameter_input == v)
              checkpoint.parameter = std::get<AsyncRt>(node_rts_.at(v)).xctx.parameter;
            if (result == core::OpResult::Ok)
              checkpoint.produced.push_back(v);
            if (result == core::OpResult::Ok || (finite_mode_ && result == core::OpResult::Eof))
              ++checkpoint.node;
          } catch (...) {
            rethrow_with_node_context(graph_, v, "execute_async_consumer", section_id, sec.name);
          }
        }
        break;
      case Stage::Compute: {
        if (!checkpoint.graph_submitted && checkpoint.node < sec.sync_topo.size())
          ranges.phase(Phase::Compute);
        auto graph_it               = res_.section_cuda_graphs.find(sec.id);
        current_node_name           = {};
        detail::current_node_name() = {};
        if (!checkpoint.computation_started) {
          checkpoint.computation_started = true;
          const bool closed_input =
              finite_mode_ &&
              (std::ranges::any_of(sec.async_cons, [this](auto v) { return node_eof_[v] != 0; }) ||
               std::ranges::any_of(sec.sync_topo, [this](auto v) { return node_eof_[v] != 0; }));
          std::optional<size_t> variant;
          if (!closed_input && graph_it != res_.section_cuda_graphs.end() &&
              graph_it->second->enabled) {
            variant = graph_it->second->variant(res_.storages);
            if (!variant)
              graph_it->second->report_miss(res_.storages);
          }
          if (!closed_input && (sec.parameter_input || !sec.prepare_topo.empty())) {
            prepare_parameters(sec, checkpoint.parameter);
            for (auto v : sec.async_prod) {
              auto &ctx = std::get<AsyncRt>(node_rts_.at(v)).pctx;
              if (inputs_changed(graph_[v], ctx.parameter, checkpoint.parameter))
                ctx.input_revision = checkpoint.parameter.revision;
              ctx.parameter = checkpoint.parameter;
            }
          }
          if (variant) {
            auto &graphs    = *graph_it->second;
            checkpoint.mode = prepared_mode(sec, graphs);
            prepare_cuda_graph_launch(sec);
            const auto started = std::chrono::steady_clock::now();
            {
              nvtx3::scoped_range launch_range{graph_launch_name()};
              CUDA_CHECK(
                  cudaGraphLaunch(graphs.executables.at(*variant + checkpoint.mode), sec.stream));
            }
            checkpoint.graph_submitted = true;
            graphs.launches.fetch_add(1, std::memory_order_relaxed);
            if (!graphs.mode_launches.empty())
              graphs.mode_launches[checkpoint.mode].fetch_add(1, std::memory_order_relaxed);
            auto &acc = graph_metric_accumulators_.at(section_id);
            acc.duration_ns.fetch_add(
                static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          std::chrono::steady_clock::now() - started)
                                          .count()),
                std::memory_order_relaxed);
            acc.run_count.fetch_add(1, std::memory_order_relaxed);
            for (auto v : sec.sync_topo)
              metric_accumulators_.at(v).total_successes.fetch_add(1, std::memory_order_relaxed);
            if (!sync_observers.empty()) {
              const auto now = std::chrono::steady_clock::now();
              for (auto v : sec.sync_topo) {
                const auto observer = sync_observers.find(v);
                if (observer != sync_observers.end() && !observer->second.after_barrier)
                  observer->second.notify(now);
              }
            }
          }
          if (!checkpoint.graph_submitted && graph_it != res_.section_cuda_graphs.end())
            graph_it->second->ordinary_iterations.fetch_add(1, std::memory_order_relaxed);
        }
        if (checkpoint.graph_submitted || checkpoint.node == sec.sync_topo.size()) {
          advance(Stage::Barrier);
          break;
        }
        const auto v                = sec.sync_topo[checkpoint.node];
        current_node_name           = graph_[v].spec.name;
        detail::current_node_name() = current_node_name;
        try {
          const auto result = run_sync(v);
          if (result == core::OpResult::Ok) {
            checkpoint.produced.push_back(v);
            const auto observer = sync_observers.find(v);
            if (observer != sync_observers.end() && !observer->second.after_barrier)
              observer->second.notify(std::chrono::steady_clock::now());
          }
          if (result == core::OpResult::Ok || (finite_mode_ && result == core::OpResult::Eof))
            ++checkpoint.node;
        } catch (...) {
          rethrow_with_node_context(graph_, v, "execute_sync", section_id, sec.name);
        }
        break;
      }
      case Stage::Barrier:
        current_node_name           = {};
        detail::current_node_name() = {};
        if (finite_mode_ || !sec.has_synchronizing_async_producer) {
          ranges.phase(Phase::Wait);
          CUDA_CHECK(cudaStreamSynchronize(sec.stream));
          if (!sync_observers.empty()) {
            const auto  now   = std::chrono::steady_clock::now();
            const auto &nodes = checkpoint.graph_submitted ? sec.sync_topo : checkpoint.produced;
            for (auto v : nodes) {
              const auto observer = sync_observers.find(v);
              if (observer != sync_observers.end() && observer->second.after_barrier)
                observer->second.notify(now);
            }
          }
        }
        advance(Stage::Push);
        break;
      case Stage::Push:
        if (checkpoint.node == sec.async_prod.size()) {
          advance(Stage::Release);
          break;
        }
        {
          const auto v                = sec.async_prod[checkpoint.node];
          current_node_name           = graph_[v].spec.name;
          detail::current_node_name() = current_node_name;
          try {
            ranges.phase(Phase::Push);
            const auto result = run_async_prod(v);
            if (result == core::OpResult::Ok || (finite_mode_ && result == core::OpResult::Eof))
              ++checkpoint.node;
          } catch (...) {
            rethrow_with_node_context(graph_, v, "execute_async_producer", section_id, sec.name);
          }
        }
        break;
      case Stage::Release:
        if (checkpoint.node == checkpoint.produced.size()) {
          ranges.end_iteration();
          checkpoint = SectionCheckpoint{};
          if (finite_mode_ &&
              std::ranges::all_of(sec.sync_topo, [this](auto v) { return node_eof_[v] != 0; }) &&
              std::ranges::all_of(sec.async_cons, [this](auto v) { return node_eof_[v] != 0; }) &&
              std::ranges::all_of(sec.async_prod,
                                  [this](auto v) { return producer_closed_[v] != 0; })) {
            finish_section(section_id);
            return;
          }
          break;
        }
        {
          const auto v                = checkpoint.produced[checkpoint.node];
          current_node_name           = graph_[v].spec.name;
          detail::current_node_name() = current_node_name;
          try {
            if (std::ranges::any_of(graph_[v].infer.owned_outputs,
                                    [](bool owned) { return owned; }))
              ranges.phase(Phase::Release);
            release_owned_outputs(v, checkpoint.port);
          } catch (...) {
            rethrow_with_node_context(graph_, v, "release_owned_outputs", section_id, sec.name);
          }
          if (checkpoint.port == graph_[v].infer.owned_outputs.size()) {
            ++checkpoint.node;
            checkpoint.port = 0;
          }
        }
        break;
      }
    }
    ranges.end_iteration();
    // Abort/EOF retain the old cleanup semantics. Pause keeps every pending port and operation.
    if (!paused_.load() || aborted_.load()) {
      static const nvtx3::registered_string cleanup_name{"Section cleanup"};
      nvtx3::scoped_range                   cleanup_range{cleanup_name};
      current_node_name           = {};
      detail::current_node_name() = {};
      CUDA_CHECK(cudaStreamSynchronize(sec.stream));
      const size_t first = checkpoint.stage == Stage::Release ? checkpoint.node : 0;
      for (size_t i = first; i < checkpoint.produced.size(); ++i) {
        current_node_name           = graph_[checkpoint.produced[i]].spec.name;
        detail::current_node_name() = current_node_name;
        size_t port = checkpoint.stage == Stage::Release && i == first ? checkpoint.port : 0;
        release_owned_outputs(checkpoint.produced[i], port);
      }
      checkpoint = SectionCheckpoint{};
    }
    if (paused_.load()) {
      pause_section(sec);
    }
  } catch (...) {
    if (current_node_name.empty())
      current_node_name = detail::current_node_name();
    aborted_.store(true);
    paused_.store(false);
    stop_.store(true);
    const_init_cv_.notify_all();
    handle_failure(std::format("Scheduler::run_section section={} id={}", sec.name, section_id),
                   current_node_name);
  }
}

void Scheduler::Impl::acquire_owned_inputs(GraphPlan::vertex_descriptor v, size_t &port) {
  const auto  idx        = boost::get(boost::vertex_index, graph_, v);
  const auto &np         = graph_[v];
  auto       &nrt        = node_rts_.at(idx);
  const auto &owned_mask = np.infer.owned_inputs;
  if (finite_mode_ &&
      (np.infer.kind == core::TaskKind::Sync ? node_eof_[idx] : producer_closed_[idx])) {
    port = owned_mask.size();
    return;
  }
  auto *task = std::holds_alternative<SyncRt>(nrt)
                   ? static_cast<core::ITask *>(std::get<SyncRt>(nrt).task)
                   : static_cast<core::ITask *>(std::get<AsyncRt>(nrt).task);

  for (; port < owned_mask.size(); ++port) {
    const auto i = port;
    if (!owned_mask.at(i))
      continue;

    if (stop_.load())
      return;
    std::optional<core::TView> tview = task->acquire_input(static_cast<int>(i));
    while (!tview.has_value()) {
      if (stop_.load())
        return;
      tview = task->acquire_input(static_cast<int>(i));
    }
  }
}

void Scheduler::Impl::release_owned_outputs(GraphPlan::vertex_descriptor v, size_t &port) {
  const auto  idx        = boost::get(boost::vertex_index, graph_, v);
  const auto &np         = graph_[v];
  auto       &nrt        = node_rts_.at(idx);
  const auto &owned_mask = np.infer.owned_outputs;
  auto       *task       = std::holds_alternative<SyncRt>(nrt)
                               ? static_cast<core::ITask *>(std::get<SyncRt>(nrt).task)
                               : static_cast<core::ITask *>(std::get<AsyncRt>(nrt).task);

  for (; port < owned_mask.size(); ++port) {
    const auto i = port;
    if (!owned_mask.at(i))
      continue;

    if (stop_.load() && paused_.load() && !aborted_.load())
      return;
    task->release_output(static_cast<int>(i));
  }
}

void Scheduler::Impl::set_parameters(const nlohmann::json &values) {
  if (!values.is_object() || values.empty())
    throw std::invalid_argument("Expected a nonempty object of named parameters");
  std::lock_guard lock(parameter_mutex_);
  if (finite_mode_ && (running_.load() || paused_.load()))
    throw std::logic_error("Set parameters before starting a finite run");
  auto next = std::make_shared<core::ParameterValues>(*requested_);
  for (const auto &[key, value] : values.items()) {
    if (!has_parameter(key))
      throw std::invalid_argument("Unknown semi-constant parameter: " + key);
    auto &entry = next->at(key);
    for (auto v : parameter_sources_.at(key))
      entry.bytes = core::encode_parameter(graph_[v].spec.settings, value);
    // Compare with admission, so edits coalesced before the next packet have no effect.
    if (admitted_.values) {
      const auto &previous = admitted_.values->at(key);
      entry.changed_at =
          entry.bytes == previous.bytes ? previous.changed_at : admitted_.revision + 1;
    }
  }
  for (auto v : boost::make_iterator_range(vertices(graph_))) {
    const auto &node = graph_[v];
    if (node.infer.validate_parameter && values.contains(node.validation_key))
      node.infer.validate_parameter(core::parameter_f32(next->at(node.validation_key).bytes));
  }
  requested_ = std::move(next);
  pending_edit_.store(true, std::memory_order_release);
}

void Scheduler::Impl::prepare_parameters(const Section           &section,
                                         core::ParameterSnapshot &snapshot) {
  if (!section.parameter_input) {
    // Writers copy the pending values under this lock. Admission shares the immutable
    // result with every queue. Unchanged packets only check the flag.
    if (pending_edit_.load(std::memory_order_acquire) &&
        (!acknowledgement_ ||
         acknowledged_.load(std::memory_order_acquire) == admitted_.revision)) {
      std::lock_guard lock(parameter_mutex_);
      if (!admitted_.values || *admitted_.values != *requested_)
        admitted_ = {admitted_.revision + 1, requested_};
      pending_edit_.store(false, std::memory_order_release);
    }
    snapshot = admitted_;
  }
  if (!snapshot.values)
    throw std::runtime_error("Missing queued parameter snapshot in " + section.name);
  auto &prepared = prepared_revisions_.at(section.id);
  if (prepared.revision == snapshot.revision)
    return;

  prepared = {};
  for (auto v : section.prepare_topo) {
    detail::current_node_name() = graph_[v].spec.name;
    auto &runtime               = std::get<SyncRt>(node_rts_.at(v));
    if (acknowledgement_ == v)
      acknowledged_.store(snapshot.revision, std::memory_order_release);
    const bool changed    = inputs_changed(graph_[v], runtime.ctx.parameter, snapshot);
    runtime.ctx.parameter = snapshot;
    if (!changed)
      continue;
    if (graph_[v].on_change) {
      // Preparation cannot be interrupted after admission.
      (void)run_sync(v, true);
      const auto observer = sync_observers.find(v);
      if (observer != sync_observers.end() && !observer->second.after_barrier)
        observer->second.notify(std::chrono::steady_clock::now());
    } else
      runtime.task->prepare_parameters(runtime.ctx);
  }
  detail::current_node_name() = {};
  prepared.revision =
      snapshot.revision; // Enqueued on the ordered stream, not necessarily complete.
}

// Resolve the address group before admission, then select within it only after the
// packet's parameters have been prepared. Ordinary fallback needs no graph selection.
size_t Scheduler::Impl::prepared_mode(const Section &section, const SectionCudaGraphs &graphs) {
  if (graphs.modes_per_address == 1)
    return 0;
  auto &mode = prepared_revisions_.at(section.id).mode;
  if (!mode)
    mode = graphs.mode_index();
  return *mode;
}

void Scheduler::Impl::prepare_cuda_graph_launch(const Section &section) {
  for (const auto v : section.sync_topo) {
    auto &runtime = std::get<SyncRt>(node_rts_.at(v));
    runtime.task->prepare_cuda_graph_launch(runtime.ctx);
  }
}

void Scheduler::Impl::pause_section(const Section &section) {
  std::vector<GraphPlan::vertex_descriptor> nodes;
  const auto                                append_unique = [&nodes](const auto &section_nodes) {
    for (const auto v : section_nodes) {
      if (std::ranges::find(nodes, v) == nodes.end())
        nodes.push_back(v);
    }
  };

  append_unique(section.const_sync_topo);
  append_unique(section.prepare_topo);
  append_unique(section.sync_topo);
  append_unique(section.async_cons);
  append_unique(section.async_prod);

  logger()->debug("[Scheduler::pause_section] Pausing {} nodes in section '{}'", nodes.size(),
                  section.name);
  for (const auto v : nodes) {
    const auto idx = boost::get(boost::vertex_index, graph_, v);
    if (std::holds_alternative<SyncRt>(node_rts_.at(idx)))
      pause_sync(v);
    else
      pause_async(v);
  }
}

void Scheduler::Impl::pause_sync(GraphPlan::vertex_descriptor v) {
  using clock     = std::chrono::high_resolution_clock;
  const auto  idx = boost::get(boost::vertex_index, graph_, v);
  const auto &np  = graph_[v];
  auto       &srt = std::get<SyncRt>(node_rts_.at(idx));

  logger()->trace("[Scheduler::pause_sync] Pausing node '{}'", np.spec.name);
  const auto range_name = task_range_name("sync pause", np.spec);
  auto       t0         = clock::now();
  {
    nvtx3::scoped_range task_range{range_name.c_str()};
    srt.task->pause(srt.ctx);
  }
  auto       t1          = clock::now();
  const auto duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();

  logger()->debug("[Scheduler::pause_sync] Node '{}' pause callback took {} ms", np.spec.name,
                  duration_ms);
}

void Scheduler::Impl::pause_async(GraphPlan::vertex_descriptor v) {
  using clock     = std::chrono::high_resolution_clock;
  const auto  idx = boost::get(boost::vertex_index, graph_, v);
  const auto &np  = graph_[v];
  auto       &art = std::get<AsyncRt>(node_rts_.at(idx));

  logger()->trace("[Scheduler::pause_async] Pausing node '{}'", np.spec.name);
  const auto range_name = task_range_name("async pause", np.spec);
  auto       t0         = clock::now();
  {
    nvtx3::scoped_range task_range{range_name.c_str()};
    art.task->pause();
  }
  auto       t1          = clock::now();
  const auto duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();

  logger()->debug("[Scheduler::pause_async] Node '{}' pause callback took {} ms", np.spec.name,
                  duration_ms);
}

void Scheduler::Impl::cancel_sync(GraphPlan::vertex_descriptor v) {
  using clock     = std::chrono::high_resolution_clock;
  const auto  idx = boost::get(boost::vertex_index, graph_, v);
  const auto &np  = graph_[v];
  auto       &nrt = node_rts_.at(idx);
  HOLOFLOW_CHECK(std::holds_alternative<SyncRt>(nrt));
  auto &srt = std::get<SyncRt>(nrt);

  logger()->trace("[Scheduler::cancel_sync] Cancelling node '{}'", np.spec.name);
  auto       t0         = clock::now();
  {
    nvtx3::scoped_range task_range{srt.cancel_trace};
    srt.task->cancel(srt.ctx);
  }
  auto       t1          = clock::now();
  const auto duration_ns = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();

  logger()->debug("[Scheduler::cancel_sync] Node '{}' cancel callback took {} ms", np.spec.name,
                  duration_ns);
}

void Scheduler::Impl::cancel_async(GraphPlan::vertex_descriptor v) {
  using clock     = std::chrono::high_resolution_clock;
  const auto  idx = boost::get(boost::vertex_index, graph_, v);
  const auto &np  = graph_[v];
  auto       &nrt = node_rts_.at(idx);
  HOLOFLOW_CHECK(std::holds_alternative<AsyncRt>(nrt));
  auto &art = std::get<AsyncRt>(nrt);

  logger()->trace("[Scheduler::cancel_async] Cancelling node '{}'", np.spec.name);
  auto       t0         = clock::now();
  {
    nvtx3::scoped_range task_range{art.cancel_trace};
    art.task->cancel();
  }
  auto       t1          = clock::now();
  const auto duration_ns = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();

  logger()->debug("[Scheduler::cancel_async] Node '{}' cancel callback took {} ms", np.spec.name,
                  duration_ns);
}

core::OpResult Scheduler::Impl::run_sync(GraphPlan::vertex_descriptor v, bool prequeued) {
  using clock     = std::chrono::high_resolution_clock;
  const auto  idx = boost::get(boost::vertex_index, graph_, v);
  const auto &np  = graph_[v];
  auto       &nrt = node_rts_.at(idx);
  HOLOFLOW_CHECK(std::holds_alternative<SyncRt>(nrt));
  auto &srt = std::get<SyncRt>(nrt);

  if (finite_mode_ && !np.on_change) {
    if (node_eof_[idx])
      return core::OpResult::Eof;
    if (inputs_closed(v)) {
      srt.task->end_of_stream(srt.ctx);
      node_eof_[idx] = 1;
      return core::OpResult::Eof;
    }
  }

  logger()->trace("[Scheduler::run_sync] Executing node '{}'", np.spec.name);
  auto t0 = clock::now();
  auto r  = core::OpResult::Cancelled;
  {
    nvtx3::scoped_range task_range{srt.execute_trace};
    if (prequeued) {
      std::atomic<bool> submitting_cancelled{false};
      auto              execution = srt.ctx;
      execution.cancelled         = &submitting_cancelled;
      r                           = srt.task->execute(execution);
    } else {
      // Camera and recording callbacks retain this context between executions.
      r = srt.task->execute(srt.ctx);
    }
  }
  auto t1 = clock::now();

  if (prequeued && r != core::OpResult::Ok)
    throw std::logic_error("Prequeued synchronous task '" + np.spec.name + "' did not return Ok");
  switch (r) {
  case core::OpResult::Cancelled:
    if (!paused_.load())
      aborted_.store(true);
    logger()->debug("[Scheduler::run_sync] Node '{}' execution cancelled", np.spec.name);
    stop_.store(true);
    break;
  case core::OpResult::Eof:
    if (finite_mode_) {
      node_eof_[idx] = 1;
      break;
    }
    aborted_.store(true);
    paused_.store(false);
    logger()->debug("[Scheduler::run_sync] Node '{}' reached end of stream", np.spec.name);
    stop_.store(true);
    break;
  case core::OpResult::NotReady:
    aborted_.store(true);
    paused_.store(false);
    logger()->error(
        "[Scheduler::run_sync] The synchronous task '{}' returned NotReady, which is not allowed",
        np.spec.name);
    stop_.store(true);
    break;
  case core::OpResult::Ok:
    // All good.
    break;
  }

  if (r == core::OpResult::Ok) {
    node_ran_[idx]         = 1;
    const auto duration_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
    auto [host_in, device_in] =
        sum_bytes(std::span<const core::TView>(srt.in_views.data(), srt.in_views.size()));
    auto [host_out, device_out] =
        sum_bytes(std::span<const core::TView>(srt.out_views.data(), srt.out_views.size()));
    record_node_sample(idx, static_cast<uint64_t>(duration_ns), host_in + host_out,
                       device_in + device_out);
  }
  return r;
}

core::OpResult Scheduler::Impl::run_async_cons(GraphPlan::vertex_descriptor v) {
  using clock     = std::chrono::high_resolution_clock;
  const auto  idx = boost::get(boost::vertex_index, graph_, v);
  const auto &np  = graph_[v];
  auto       &nrt = node_rts_.at(idx);
  HOLOFLOW_CHECK(std::holds_alternative<AsyncRt>(nrt));
  auto &art = std::get<AsyncRt>(nrt);
  if (finite_mode_ && node_eof_[idx])
    return core::OpResult::Eof;

  logger()->trace("[Scheduler::run_async_cons] Executing node '{}'", np.spec.name);
  auto t0 = clock::now();
  auto r  = core::OpResult::Cancelled;
  {
    nvtx3::scoped_range task_range{art.pop_trace};
    r = art.task->try_pop(art.xctx);
    while (r == core::OpResult::NotReady) {
      if (stop_.load())
        return core::OpResult::Cancelled;
      r = art.task->try_pop(art.xctx);
    }
  }
  auto t1 = clock::now();

  switch (r) {
  case core::OpResult::Cancelled:
    if (!paused_.load())
      aborted_.store(true);
    logger()->debug("[Scheduler::run_async_cons] Node '{}' execution cancelled", np.spec.name);
    stop_.store(true);
    break;
  case core::OpResult::Eof:
    if (finite_mode_) {
      node_eof_[idx] = 1;
      break;
    }
    aborted_.store(true);
    paused_.store(false);
    logger()->debug("[Scheduler::run_async_cons] Node '{}' reached end of stream", np.spec.name);
    stop_.store(true);
    break;
  case core::OpResult::NotReady:
    HOLOFLOW_UNREACHABLE();
    break;
  case core::OpResult::Ok:
    // All good.
    break;
  }

  if (r == core::OpResult::Ok) {
    const auto duration_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
    auto [host_out, device_out] =
        sum_bytes(std::span<const core::TView>(art.out_views.data(), art.out_views.size()));
    record_node_sample(idx, static_cast<uint64_t>(duration_ns), host_out, device_out);
  }
  return r;
}

core::OpResult Scheduler::Impl::run_async_prod(GraphPlan::vertex_descriptor v) {
  using clock     = std::chrono::high_resolution_clock;
  const auto  idx = boost::get(boost::vertex_index, graph_, v);
  const auto &np  = graph_[v];
  auto       &nrt = node_rts_.at(idx);
  HOLOFLOW_CHECK(std::holds_alternative<AsyncRt>(nrt));
  auto &art = std::get<AsyncRt>(nrt);
  if (finite_mode_) {
    if (producer_closed_[idx])
      return core::OpResult::Eof;
    if (inputs_closed(v)) {
      art.task->close_input();
      producer_closed_[idx] = 1;
      return core::OpResult::Eof;
    }
  }

  logger()->trace("[Scheduler::run_async_prod] Executing node '{}'", np.spec.name);
  auto t0 = clock::now();
  auto r  = core::OpResult::Cancelled;
  {
    nvtx3::scoped_range task_range{art.push_trace};
    r = art.task->try_push(art.pctx);
    while (r == core::OpResult::NotReady) {
      if (stop_.load())
        return core::OpResult::Cancelled;
      r = art.task->try_push(art.pctx);
    }
  }
  auto t1 = clock::now();

  switch (r) {
  case core::OpResult::Cancelled:
    if (!paused_.load())
      aborted_.store(true);
    logger()->debug("[Scheduler::run_async_prod] Node '{}' execution cancelled", np.spec.name);
    stop_.store(true);
    break;
  case core::OpResult::Eof:
    aborted_.store(true);
    paused_.store(false);
    logger()->debug("[Scheduler::run_async_prod] Node '{}' reached end of stream", np.spec.name);
    stop_.store(true);
    break;
  case core::OpResult::NotReady:
    HOLOFLOW_UNREACHABLE();
    break;
  case core::OpResult::Ok:
    // All good.
    break;
  }

  if (r == core::OpResult::Ok) {
    const auto duration_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
    auto [host_in, device_in] =
        sum_bytes(std::span<const core::TView>(art.in_views.data(), art.in_views.size()));
    record_node_sample(idx, static_cast<uint64_t>(duration_ns), host_in, device_in);
  }
  return r;
}

void Scheduler::Impl::reset_metrics_state() {
  auto num_vertices = boost::num_vertices(graph_);
  metric_accumulators_.clear();
  metric_accumulators_.resize(num_vertices);
  graph_metric_accumulators_.clear();
  graph_metric_accumulators_.resize(sections_.size());

  std::lock_guard<std::mutex> lock(metrics_mutex_);
  latest_metrics_.clear();
  latest_section_graph_metrics_.clear();
  for (const auto &name : node_names_) {
    latest_metrics_.emplace(name, NodeMetrics{});
  }
}

void Scheduler::Impl::start_metrics_thread() {
  if (metrics_interval_.count() <= 0) {
    return;
  }
  bool expected = false;
  if (!metrics_running_.compare_exchange_strong(expected, true)) {
    return;
  }
  metrics_thread_ = std::thread([this] {
    try {
      metrics_loop();
    } catch (...) {
      handle_failure("Scheduler::metrics_loop", {});
    }
  });
}

void Scheduler::Impl::stop_metrics_thread() {
  bool expected = true;
  if (!metrics_running_.compare_exchange_strong(expected, false)) {
    return;
  }
  metrics_cv_.notify_all();
  if (metrics_thread_.joinable()) {
    metrics_thread_.join();
  }
  metrics_thread_ = std::thread();
}

void Scheduler::Impl::metrics_loop() {
  tracing::set_thread_name("Scheduler Metrics");
  auto                         last = std::chrono::steady_clock::now();
  std::unique_lock<std::mutex> lock(metrics_thread_mutex_);
  while (metrics_running_.load()) {
    auto interval = metrics_interval_;
    if (metrics_cv_.wait_for(lock, interval, [this] { return !metrics_running_.load(); })) {
      break;
    }
    auto now     = std::chrono::steady_clock::now();
    auto elapsed = std::chrono::duration<double>(now - last).count();
    last         = now;
    aggregate_metrics(elapsed);
  }
  auto now     = std::chrono::steady_clock::now();
  auto elapsed = std::chrono::duration<double>(now - last).count();
  aggregate_metrics(elapsed);
}

void Scheduler::Impl::aggregate_metrics(double interval_seconds) {
  if (interval_seconds <= 0.0) {
    interval_seconds = static_cast<double>(metrics_interval_.count()) / 1000.0;
  }

  std::map<std::string, NodeMetrics> snapshot;

  for (std::size_t idx = 0; idx < metric_accumulators_.size(); ++idx) {
    auto      &acc          = metric_accumulators_.at(idx);
    const auto duration_ns  = acc.duration_ns.exchange(0, std::memory_order_relaxed);
    const auto runs         = acc.run_count.exchange(0, std::memory_order_relaxed);
    const auto host_bytes   = acc.host_bytes.exchange(0, std::memory_order_relaxed);
    const auto device_bytes = acc.device_bytes.exchange(0, std::memory_order_relaxed);

    NodeMetrics metrics;
    metrics.sample_count = runs;
    if (runs > 0) {
      metrics.average_duration_ms =
          static_cast<double>(duration_ns) / static_cast<double>(runs) / 1'000'000.0;
    }
    if (interval_seconds > 0.0) {
      metrics.runs_per_second                  = static_cast<double>(runs) / interval_seconds;
      metrics.host_throughput_bytes_per_second = static_cast<double>(host_bytes) / interval_seconds;
      metrics.device_throughput_bytes_per_second =
          static_cast<double>(device_bytes) / interval_seconds;
    }
    snapshot.emplace(node_names_.at(idx), metrics);
  }

  std::map<std::string, NodeMetrics> section_snapshot;
  for (size_t i = 0; i < sections_.size(); ++i) {
    auto       &acc      = graph_metric_accumulators_[i];
    const auto  runs     = acc.run_count.exchange(0, std::memory_order_relaxed);
    const auto  duration = acc.duration_ns.exchange(0, std::memory_order_relaxed);
    NodeMetrics section_metric;
    section_metric.sample_count    = runs;
    section_metric.runs_per_second = runs / interval_seconds;
    if (runs)
      section_metric.average_duration_ms = double(duration) / runs / 1e6;
    section_snapshot.emplace(sections_[i].name, section_metric);
    if (!runs)
      continue;
    for (auto v : sections_[i].sync_topo) {
      const auto &np = graph_[v];
      auto       &m  = snapshot.at(np.spec.name);
      m.sample_count += runs;
      m.runs_per_second += runs / interval_seconds;
      m.individual_timing_available = false;
      m.average_duration_ms         = 0;
      auto bytes                    = [&](const auto &descs) {
        for (const auto &desc : descs) {
          auto &rate = desc.mem_loc == core::MemLoc::Device ? m.device_throughput_bytes_per_second
                                                            : m.host_throughput_bytes_per_second;
          rate += double(desc.logical_bytes()) * runs / interval_seconds;
        }
      };
      bytes(np.infer.input_descs);
      bytes(np.infer.output_descs);
    }
  }
  std::lock_guard<std::mutex> lock(metrics_mutex_);
  latest_metrics_               = std::move(snapshot);
  latest_section_graph_metrics_ = std::move(section_snapshot);
}

void Scheduler::Impl::record_node_sample(std::size_t idx, uint64_t duration_ns, uint64_t host_bytes,
                                         uint64_t device_bytes) {
  auto &acc = metric_accumulators_.at(idx);
  acc.duration_ns.fetch_add(duration_ns, std::memory_order_relaxed);
  acc.run_count.fetch_add(1, std::memory_order_relaxed);
  acc.total_successes.fetch_add(1, std::memory_order_relaxed);
  acc.host_bytes.fetch_add(host_bytes, std::memory_order_relaxed);
  acc.device_bytes.fetch_add(device_bytes, std::memory_order_relaxed);
}

std::pair<uint64_t, uint64_t> Scheduler::Impl::sum_bytes(std::span<const core::TView> views) {
  uint64_t host_total   = 0;
  uint64_t device_total = 0;
  for (const auto &view : views) {
    const auto bytes = static_cast<uint64_t>(view.desc.logical_bytes());
    if (view.desc.mem_loc == core::MemLoc::Device) {
      device_total += bytes;
    } else {
      host_total += bytes;
    }
  }
  return {host_total, device_total};
}

// -------------------------------------------------------------------------------------------------
// Public API PIMPL forwarding
// -------------------------------------------------------------------------------------------------

Scheduler::Scheduler(const GraphPlan &graph, const std::vector<Section> &sections,
                     ExecResouces &resources, std::chrono::milliseconds metrics_interval)
    : Scheduler(graph, sections, resources, metrics_interval, {}) {}

Scheduler::Scheduler(const GraphPlan &graph, const std::vector<Section> &sections,
                     ExecResouces &resources, std::chrono::milliseconds metrics_interval,
                     FailureCallback failure_callback, FailurePolicy failure_policy)
    : impl_(std::make_unique<Impl>(graph, sections, resources, metrics_interval,
                                   std::move(failure_callback), failure_policy)) {}

Scheduler::~Scheduler() = default;

void Scheduler::rethrow_failure() const { impl_->rethrow_failure(); }

bool Scheduler::has_parameter(std::string_view key) const noexcept {
  return impl_->has_parameter(key);
}

void Scheduler::set_parameter(std::string_view key, const nlohmann::json &value) {
  impl_->set_parameters({{std::string(key), value}});
}

void Scheduler::set_parameters(const nlohmann::json &values) { impl_->set_parameters(values); }

void Scheduler::set_metrics_interval(std::chrono::milliseconds interval) {
  impl_->set_metrics_interval(interval);
}

std::map<std::string, NodeMetrics> Scheduler::metrics() const { return impl_->metrics(); }

nlohmann::json Scheduler::Impl::progress() const {
  nlohmann::json counts = nlohmann::json::object();
  for (size_t i = 0; i < metric_accumulators_.size(); ++i)
    counts[node_names_.at(i)] =
        metric_accumulators_[i].total_successes.load(std::memory_order_relaxed);
  return {
      {"timestamp_seconds",
       std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count()},
      {"successful_emissions", std::move(counts)}};
}

nlohmann::json Scheduler::progress() const { return impl_->progress(); }

void Scheduler::observe_sync_node(
    GraphPlan::vertex_descriptor node, bool after_barrier,
    std::function<void(std::chrono::steady_clock::time_point)> observer) {
  impl_->sync_observers.insert_or_assign(node,
                                         Impl::SyncObserver{after_barrier, std::move(observer)});
}

std::map<std::string, NodeMetrics> Scheduler::section_graph_metrics() const {
  return impl_->section_graph_metrics();
}

nlohmann::json Scheduler::section_graph_diagnostics() const {
  return impl_->section_graph_diagnostics();
}

void Scheduler::start() { impl_->start(); }

void Scheduler::request_pause() { impl_->request_pause(); }

void Scheduler::request_stop() { impl_->request_stop(); }

void Scheduler::wait() { impl_->wait(); }

bool Scheduler::completed() const { return impl_->completed(); }

bool Scheduler::is_running() const { return impl_->is_running(); }

bool Scheduler::stop_requested() const { return impl_->stop_requested(); }

std::string_view Scheduler::current_node_name() const noexcept {
  return impl_->current_node_name();
}

bool Scheduler::ui_try_send(const std::string &node_id, nlohmann::json &&data) noexcept {
  return impl_->ui_try_send(node_id, std::move(data));
}

std::optional<holoflow_event::Event> Scheduler::ui_try_receive() noexcept {
  return impl_->ui_try_receive();
}

void Scheduler::cancel_sync(GraphPlan::vertex_descriptor v) { impl_->cancel_sync(v); }

void Scheduler::cancel_async(GraphPlan::vertex_descriptor v) { impl_->cancel_async(v); }
} // namespace holoflow::runtime
