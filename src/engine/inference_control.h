#pragma once

#include "engine/native_engine.h"
#include <chrono>
#include <mutex>

struct ggml_tensor;

namespace lighton::detail {
using Clock = std::chrono::steady_clock;
struct Control {
  Clock::time_point deadline;
  std::function<bool()> cancelled;
  mutable std::mutex poll_mutex{};
  mutable Clock::time_point next_poll{};
  mutable bool cancellation_seen = false;
  enum class StopReason { running, client_cancelled, deadline };
  StopReason stop_reason() const {
    std::lock_guard lock(poll_mutex);
    const auto now = Clock::now();
    if (now >= deadline || cancellation_seen)
      return cancellation_seen ? StopReason::client_cancelled : StopReason::deadline;
    // A synchronous gRPC cancellation query polls its completion queue.
    // Calling it for every graph node can dominate the model's arithmetic.
    if (now >= next_poll) {
      cancellation_seen = cancelled();
      next_poll = Clock::now() + std::chrono::milliseconds(10);
    }
    return cancellation_seen ? StopReason::client_cancelled : StopReason::running;
  }
  bool stop() const { return stop_reason() != StopReason::running; }
  void check() const {
    switch (stop_reason()) {
      case StopReason::client_cancelled:
        throw EngineError(EngineError::cancelled, "client cancelled inference");
      case StopReason::deadline:
        throw EngineError(EngineError::deadline, "native inference deadline exceeded");
      case StopReason::running: return;
    }
  }
};
// Stop callbacks remain installed even when placement counters are disabled.
struct EvaluationControl {
  Control* active = nullptr;
  bool vision_active = false;
  static bool vision(ggml_tensor*, bool ask, void* opaque) {
    auto& state = *static_cast<EvaluationControl*>(opaque);
    state.vision_active = true;
    return ask ? (state.active && state.active->stop()) : false;
  }
  static bool decoder(ggml_tensor*, bool ask, void* opaque) {
    auto& state = *static_cast<EvaluationControl*>(opaque);
    state.vision_active = false;
    return ask ? (state.active && state.active->stop()) : false;
  }
  template<class Params> void configure_vision(Params& params) {
    params.cb_eval = vision;
    params.cb_eval_user_data = this;
  }
  template<class Params> void configure_decoder(Params& params) {
    params.cb_eval = decoder;
    params.cb_eval_user_data = this;
  }
};

// Native libraries may return success after their last cancellation poll.
// Check before interpreting status, placement or a terminal token boundary.
template<class Call> auto checked_native_call(Control& control, Call&& call) {
  auto status = call();
  control.check();
  return status;
}
// A failed graph can leave only the earlier splits in the counters. Keep
// partial tokens and the typed failure, but do not certify that prefix or
// let it replace the last complete service observation.
template<class Verify>
void finalize_placement(NativeResult& result, NativePlacementPair& last, std::mutex& mutex, Verify verify) {
  if (result.finish == NativeFinish::deadline || result.finish == NativeFinish::engine_error) {
    result.placement = {};
    return;
  }
  result.placement = verify();
  std::lock_guard lock(mutex);
  last = result.placement;
}

inline NativeFinish terminal_finish(Control& control, bool complete) {
  control.check();
  return complete ? NativeFinish::end_token : NativeFinish::token_limit;
}
}  // namespace lighton::detail
