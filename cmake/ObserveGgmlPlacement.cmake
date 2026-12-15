# Observe actual scheduler assignments after successful graph submission. Keep
# the pinned upstream checkout untouched; compile one generated source instead.
set(_source "${llama_SOURCE_DIR}/ggml/src/ggml-backend.cpp")
file(SHA256 "${_source}" _hash)
if(NOT _hash STREQUAL "7ea26359e7eda6957227d6e4c2a24a96aed622cbbca300b066580f7f3d95df5e")
  message(FATAL_ERROR "GGML placement observer needs review for changed scheduler source")
endif()
file(READ "${_source}" _text)
string(REPLACE "// backend buffer type" [=[
using lighton_observer = void (*)(ggml_backend_t, ggml_tensor *, void *);
static thread_local lighton_observer lighton_observe = nullptr;
static thread_local void * lighton_observe_data = nullptr;
// Sticky for one inference, even if a native helper retries a failed graph.
static thread_local bool lighton_failed = false;
extern "C" {
GGML_API bool lighton_ggml_submission_failed();
GGML_API void lighton_ggml_set_observer(lighton_observer observer, void * data);
GGML_API bool lighton_ggml_submission_failed() { return lighton_failed; }
GGML_API void lighton_ggml_set_observer(lighton_observer observer, void * data) {
    lighton_failed = false;
    lighton_observe = observer;
    lighton_observe_data = data;
}
}
// backend buffer type]=] _text "${_text}")
# Observe only the submitted range, including when cancellation stops a split.
string(REPLACE [=[            if (ec != GGML_STATUS_SUCCESS) {
                return ec;
            }
        } else {]=] [=[            if (ec != GGML_STATUS_SUCCESS) {
                return ec;
            }
            if (lighton_observe) {
                for (int n = 0; n < split->graph.n_nodes; ++n)
                    lighton_observe(split_backend, split->graph.nodes[n], lighton_observe_data);
            }
        } else {]=] _text "${_text}")
string(REPLACE "                // TODO: pass backend to the callback, then the user can decide if they want to synchronize" [=[
                if (lighton_observe) {
                    for (int n = j0; n <= j1; ++n)
                        lighton_observe(split_backend, split->graph.nodes[n], lighton_observe_data);
                }
                // TODO: pass backend to the callback, then the user can decide if they want to synchronize]=] _text "${_text}")
# A full split must retain its UID, otherwise CUDA's graph reuse fast path
# is bypassed merely by installing a callback. Partial views retain UID zero.
string(REPLACE "                struct ggml_cgraph gv = ggml_graph_view(&split->graph, j0, j1 + 1);"
  "                struct ggml_cgraph gv = ggml_graph_view(&split->graph, j0, j1 + 1);\n                if (j0 == 0 && j1 + 1 == split->graph.n_nodes) gv.uid = split->graph.uid;"
  _text "${_text}")
# No tensor data is requested, so no synchronization is needed. Preserve
# upstream cancellation/data callbacks when they do request a result.
string(REPLACE "                ggml_backend_synchronize(split_backend);"
  "                if (need) ggml_backend_synchronize(split_backend);" _text "${_text}")
# A false completion callback cancels the entire submission, not only a split.
string(REPLACE [=[                if (need && !sched->callback_eval(t, false, sched->callback_eval_user_data)) {
                    break;
                }]=] [=[                if (need && !sched->callback_eval(t, false, sched->callback_eval_user_data)) {
                    return GGML_STATUS_ABORTED;
                }]=] _text "${_text}")

# Drain on the common exit, including direct backend errors with and without
# an eval callback. The caller may immediately roll back or free graph data.
set(_submit [=[    if (!sched->is_alloc) {
        if (!ggml_backend_sched_alloc_graph(sched, graph)) {
            return GGML_STATUS_ALLOC_FAILED;
        }
    }

    return ggml_backend_sched_compute_splits(sched);]=])
string(FIND "${_text}" "${_submit}" _submit_pos)
if(_submit_pos EQUAL -1)
  message(FATAL_ERROR "GGML scheduler submission changed; review failure cleanup")
endif()
string(REPLACE "${_submit}" [=[    const auto status = !sched->is_alloc && !ggml_backend_sched_alloc_graph(sched, graph)
        ? GGML_STATUS_ALLOC_FAILED : ggml_backend_sched_compute_splits(sched);
    if (status != GGML_STATUS_SUCCESS) {
        lighton_failed = true;
        ggml_backend_sched_synchronize(sched);
    }
    return status;]=] _text "${_text}")
set(_generated "${CMAKE_CURRENT_BINARY_DIR}/observed-ggml-backend.cpp")
file(WRITE "${_generated}" "${_text}")
get_target_property(_sources ggml-base SOURCES)
list(FILTER _sources EXCLUDE REGEX "(^|/)ggml-backend\\.cpp$")
set_property(TARGET ggml-base PROPERTY SOURCES "${_sources};${_generated}")
