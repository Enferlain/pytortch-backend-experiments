#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <utility>

#include "torch_interop.h"

namespace cubecl_fast {

static constexpr size_t MAX_BUFS = 17;
static constexpr size_t MAX_DIMS = 8;
static constexpr size_t MAX_SCALARS = 16;
static constexpr size_t MAX_FAST_ENTRIES = 256;
static constexpr int32_t STALE_HANDLE_ERROR = 2;

// Exact 5-class pointer alignment lookup table indexed by (ptr & 15):
// identical to `16 if not ptr else min(16, ptr & -ptr)` for all ptr >= 0.
static constexpr uint8_t ALIGN_CLASS[16] = {
    16, 1, 2, 1, 4, 1, 2, 1, 8, 1, 2, 1, 4, 1, 2, 1};

using cuda_ptx_launch_fn = int (*)(void* handle, const uint64_t* pointers,
                                   size_t count, uint64_t grid,
                                   const unsigned* block, unsigned shared,
                                   unsigned repeat, void* stream, char* error,
                                   size_t cap);

using bridge_launch_prepared_fn = int (*)(
    uint32_t device_index, uint64_t stream, uint64_t handle_id,
    const uint64_t* pointers, const uint64_t* bytes, uint32_t count,
    const int64_t* scalars, uint32_t scalar_count, uint64_t ws_p_ptr,
    uint64_t ws_p_bytes, uint64_t ws_i_ptr, uint64_t ws_i_bytes,
    uint64_t ws_a_ptr, uint64_t ws_a_bytes);

using bridge_launch_prepared_scan_fn = int (*)(
    uint32_t device_index, uint64_t stream, uint64_t handle_id,
    const uint64_t* pointers, const uint64_t* bytes, uint32_t count,
    const int64_t* scalars, uint32_t scalar_count, uint64_t outer_numel,
    uint64_t scan_extent, uint64_t ws_ptr, uint64_t ws_bytes);

using bridge_launch_prepared_sort_fn = int (*)(
    uint32_t device_index, uint64_t stream, uint64_t handle_id,
    const uint64_t* pointers, const uint64_t* bytes, uint32_t count,
    const int64_t* scalars, uint32_t scalar_count, uint64_t outer_numel,
    uint64_t sort_extent);

using bridge_launch_prepared_matmul_fn = int (*)(
    uint32_t device_index, uint64_t stream, uint64_t handle_id,
    uint64_t lhs_ptr, uint64_t lhs_bytes, uint64_t rhs_ptr, uint64_t rhs_bytes,
    uint64_t out_ptr, uint64_t out_bytes, const uint64_t* epilogue_ptrs,
    const uint64_t* epilogue_bytes, uint32_t epilogue_count,
    uint64_t ws_partials_ptr, uint64_t ws_partials_bytes,
    uint64_t ws_arrivals_ptr, uint64_t ws_arrivals_bytes);

using bridge_launch_prepared_conv_fn = int (*)(
    uint32_t device_index, uint64_t stream, uint64_t handle_id,
    uint64_t lhs_ptr, uint64_t lhs_bytes, uint64_t rhs_ptr, uint64_t rhs_bytes,
    uint64_t bias_ptr, uint64_t bias_bytes, uint64_t out_ptr,
    uint64_t out_bytes, const uint64_t* epilogue_ptrs,
    const uint64_t* epilogue_bytes, uint32_t n_epilogue);

using bridge_last_error_fn = const char* (*)();

// Global process-wide tracing scope counter. Zero when no thread has tracing
// enabled; non-zero forces pre-submission fallback so Python records exact
// ContextVar-scoped trace events.
static std::atomic<int32_t> g_tracing_active{0};

// Process-wide count of successful fast-dispatched CubeK bridge launches so
// bridge.launch_count() stays exact across Python and native paths.
static std::atomic<uint64_t> g_bridge_launch_count{0};

// Process-wide cache invalidation epochs for matmul_runtime and conv_runtime
// (bumped by clear_matmul_caches() / clear_conv_caches()).
static std::atomic<uint64_t> g_matmul_cache_epoch{1};
static std::atomic<uint64_t> g_conv_cache_epoch{1};

// Interned "_call_slow" method name for zero-cycle fallback dispatch.
static PyObject* g_str_call_slow = nullptr;

// Forward declaration for exact PyObject_TypeCheck validation.
extern PyTypeObject FastDispatcherType;

enum class ContractKind : uint8_t {
    NativePtx = 0,
    BridgedReduce = 1,
    BridgedScan = 2,
    BridgedSort = 3,
};

struct TensorContract {
    int8_t scalar_type = 0;  // c10::ScalarType
    uint8_t elem_size = 0;
    uint8_t required_alignment = 1;
    uint8_t ndim = 0;
    bool is_output = false;
    bool has_confined_view = false;
    int64_t expected_size[MAX_DIMS] = {};
    int64_t expected_stride[MAX_DIMS] = {};
    uint64_t span_bytes = 0;
    int64_t expected_numel = -1;
    int64_t min_avail_elems = -1;
};

// Immutable resolved execution contract (native PTX or prepared bridged).
// Holds ZERO references to caller-owned tensors, AutotunedKernel,
// CompiledKernel, LoadedKernel, or BridgedKernel — only a leaf uint64 internal
// metadata tensor (for NativePtx) or module-level BridgeError class (for
// bridged kinds), both acyclic, plus optional shared atomic counters.
struct ResolvedContract {
    ContractKind kind = ContractKind::NativePtx;
    uint64_t version = 0;
    uint64_t winner_id = 0;
    int32_t device_index = 0;
    uint32_t num_tensors = 0;
    uint32_t num_scalars = 0;
    uint64_t logical_n = 0;
    bool record_stream_default = false;
    bool count_selection_hit = false;
    bool return_last_tensor = true;

    TensorContract tensors[MAX_BUFS];
    uint32_t output_indices[MAX_BUFS] = {};
    uint32_t num_outputs = 0;

    // Native PTX fields (kind == NativePtx)
    void* native_handle = nullptr;
    cuda_ptx_launch_fn cuda_ptx_launch = nullptr;
    uint64_t grid = 0;
    unsigned block[3] = {1, 1, 1};
    unsigned shared = 0;
    PyObject* meta_tensor_obj = nullptr;
    const at::Tensor* meta_tensor = nullptr;
    uint64_t meta_data_ptr = 0;

    // Bridged prepared fields (kind != NativePtx)
    uint64_t prepared_handle_id = 0;
    bool pass_scalars = false;
    uint32_t launch_buf_count = 0;
    uint32_t launch_buf_indices[MAX_BUFS] = {};
    uint64_t launch_spans[MAX_BUFS] = {};
    uint64_t outer_numel = 0;
    uint64_t axis_extent = 0;
    bridge_launch_prepared_fn bridge_launch_prepared = nullptr;
    bridge_launch_prepared_scan_fn bridge_launch_prepared_scan = nullptr;
    bridge_launch_prepared_sort_fn bridge_launch_prepared_sort = nullptr;
    bridge_last_error_fn bridge_last_error = nullptr;
    PyObject* bridge_error_cls = nullptr;  // Owned ref to module-level class

    // Optional target inner-kernel atomic counters so direct AutotunedKernel
    // fast launches keep inner launch_count exact and immediately observe
    // external launch_check or prepared() bypasses on the inner kernel.
    std::shared_ptr<std::atomic<uint64_t>> target_launch_counter;
    std::shared_ptr<std::atomic<int32_t>> target_bypass_counter;

    ~ResolvedContract() {
        Py_XDECREF(meta_tensor_obj);
        Py_XDECREF(bridge_error_cls);
    }
};

// Canonical key covering the full dependency set of layout, extent, span,
// write-confinement, info-scalar, and legality proofs (F01): every scalar is
// compared by exact canonical packed int64_t bit pattern (distinguishing +0.0
// vs -0.0 and NaN payloads). `is_bridged` separates bridged geometry-only keys
// from native PTX full-info keys when a kernel has ordinary operand scalars.
struct DispatchKey {
    uint32_t n_key_scalars = 0;
    uint32_t n_bufs = 0;
    uint8_t is_bridged = 0;
    int64_t key_scalars[MAX_SCALARS] = {};
    uint8_t align[MAX_BUFS] = {};

    bool operator==(const DispatchKey& o) const noexcept {
        if (n_key_scalars != o.n_key_scalars || n_bufs != o.n_bufs ||
            is_bridged != o.is_bridged) {
            return false;
        }
        for (uint32_t i = 0; i < n_key_scalars; ++i) {
            if (key_scalars[i] != o.key_scalars[i]) return false;
        }
        for (uint32_t i = 0; i < n_bufs; ++i) {
            if (align[i] != o.align[i]) return false;
        }
        return true;
    }
};

struct DispatchKeyHash {
    size_t operator()(const DispatchKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ULL;
        };
        mix((static_cast<uint64_t>(k.is_bridged) << 32) | k.n_key_scalars);
        for (uint32_t i = 0; i < k.n_key_scalars; ++i) {
            mix(static_cast<uint64_t>(k.key_scalars[i]));
        }
        uint64_t a0 = 0;
        for (uint32_t i = 0; i < k.n_bufs && i < 8; ++i) {
            a0 |= static_cast<uint64_t>(k.align[i]) << (i * 8);
        }
        mix(a0);
        if (k.n_bufs > 8) {
            uint64_t a1 = 0;
            for (uint32_t i = 8; i < k.n_bufs && i < 16; ++i) {
                a1 |= static_cast<uint64_t>(k.align[i]) << ((i - 8) * 8);
            }
            mix(a1);
        }
        return static_cast<size_t>(h);
    }
};

// Exact layout_matches parity with cubecl_torch.runtime.validation.layout_matches:
// shapes must match, negative strides are always rejected (even on size <= 1),
// and strides must match on all dims with size > 1.
static inline bool layout_matches(const at::Tensor& t,
                                  const TensorContract& tc) {
    if (t.dim() != static_cast<int64_t>(tc.ndim)) return false;
    auto sizes = t.sizes();
    auto strides = t.strides();
    for (uint8_t d = 0; d < tc.ndim; ++d) {
        if (sizes[d] != tc.expected_size[d]) return false;
        if (strides[d] < 0) return false;
        if (sizes[d] > 1 && strides[d] != tc.expected_stride[d]) return false;
    }
    return true;
}

// Exact scalar packing parity with validation.pack_scalars (F01):
// rejects bools, packs float64 as IEEE-754 int64_t bits via memcpy (+0/-0
// distinct), validates -I64_LIMIT <= iv <= I64_LIMIT (rejecting INT64_MIN for
// int64 slots) and positive > 0. Any exotic object (numpy scalar, SymInt,
// custom __index__, bool_) returns false to bail pre-submission to Python.
static inline bool pack_scalar(PyObject* obj, bool is_float, bool is_positive,
                               int64_t* out) noexcept {
    if (PyBool_Check(obj)) {
        return false;
    }
    if (is_float) {
        double val = 0.0;
        if (PyFloat_CheckExact(obj)) {
            val = PyFloat_AS_DOUBLE(obj);
        } else if (PyLong_CheckExact(obj)) {
            val = PyLong_AsDouble(obj);
            if (val == -1.0 && PyErr_Occurred()) {
                PyErr_Clear();
                return false;
            }
        } else {
            return false;
        }
        int64_t bits = 0;
        static_assert(sizeof(double) == sizeof(int64_t));
        std::memcpy(&bits, &val, sizeof(bits));
        *out = bits;
        return true;
    }
    if (!PyLong_CheckExact(obj)) {
        return false;
    }
    int overflow = 0;
    long long v = PyLong_AsLongLongAndOverflow(obj, &overflow);
    if (overflow != 0 || (v == -1 && PyErr_Occurred())) {
        PyErr_Clear();
        return false;
    }
    if (v == std::numeric_limits<long long>::min()) {
        return false;
    }
    if (is_positive && v <= 0) {
        return false;
    }
    *out = static_cast<int64_t>(v);
    return true;
}

// RAII CPython thread-state detachment around native/bridge FFI launches.
// Detaching prevents a 3-way free-threaded CPython Stop-The-World (STW)
// deadlock when a concurrent compiler thread holds CubeCL's per-device write
// lock and invokes Python callbacks (CallerAllocator / CallerObserver) while
// another thread triggers an STW pause (gc.collect(), type mutation, etc.) and
// this runner thread waits on CubeCL's read lock. Zero Python C API calls or
// PyObject* touches are permitted while ScopedAllowThreads is live.
struct ScopedAllowThreads {
    PyThreadState* saved = nullptr;

    ScopedAllowThreads() noexcept : saved(PyEval_SaveThread()) {}
    ~ScopedAllowThreads() noexcept {
        if (saved != nullptr) {
            PyEval_RestoreThread(saved);
        }
    }

    ScopedAllowThreads(const ScopedAllowThreads&) = delete;
    ScopedAllowThreads& operator=(const ScopedAllowThreads&) = delete;
};

struct DispatchImpl {
    int32_t device_index = 0;
    uint32_t num_tensors = 0;
    uint32_t num_scalars = 0;
    uint32_t num_key_slots = 0;
    uint32_t key_slots[MAX_SCALARS] = {};
    uint32_t num_bridged_key_slots = 0;
    uint32_t bridged_key_slots[MAX_SCALARS] = {};
    bool is_float[MAX_SCALARS] = {};
    bool is_positive[MAX_SCALARS] = {};
    std::atomic<bool> configured{false};

    std::atomic<uint64_t> version{0};
    std::shared_ptr<std::atomic<int32_t>> bypass_counter =
        std::make_shared<std::atomic<int32_t>>(0);
    std::atomic<bool> has_entries{false};
    std::atomic<bool> has_native_entries{false};
    std::atomic<bool> has_bridged_entries{false};
    std::atomic<uint64_t> last_winner_id{0};
    std::atomic<uint64_t> selection_hits{0};
    std::atomic<uint64_t> fallback_count{0};
    std::shared_ptr<std::atomic<uint64_t>> launch_counter =
        std::make_shared<std::atomic<uint64_t>>(0);

    mutable std::shared_mutex mu;
    std::unordered_map<DispatchKey, std::shared_ptr<ResolvedContract>,
                       DispatchKeyHash>
        entries;
    std::deque<DispatchKey> order;
    std::shared_ptr<ResolvedContract> single_entry;
    DispatchKey single_key;
    bool has_single = false;
};

// Strictly standard-layout C PyObject so offsetof(..., vectorcall) is valid
// and subclasses (LoadedKernel, AutotunedKernel, BridgedKernel,
// BridgedScanKernel, BridgedSortKernel) inherit PEP 590 vectorcall directly
// without any fallback_callable reference cycle.
struct FastDispatcherObject {
    PyObject_HEAD
    vectorcallfunc vectorcall;
    DispatchImpl* impl;
};

static PyObject* call_slow(PyObject* self_obj, DispatchImpl* impl,
                           PyObject* const* args, size_t nargsf,
                           PyObject* kwnames) {
    if (impl) {
        impl->fallback_count.fetch_add(1, std::memory_order_relaxed);
    }
    const Py_ssize_t npos = PyVectorcall_NARGS(nargsf);
    const Py_ssize_t nkw = kwnames ? PyTuple_GET_SIZE(kwnames) : 0;
    const Py_ssize_t total = npos + nkw;

    PyObject* stack_buf[MAX_BUFS + 8];
    PyObject** call_args = stack_buf;
    std::unique_ptr<PyObject*[]> heap_buf;
    if (static_cast<size_t>(total + 1) > (MAX_BUFS + 8)) {
        heap_buf.reset(new (std::nothrow) PyObject*[total + 1]);
        if (!heap_buf) {
            return PyErr_NoMemory();
        }
        call_args = heap_buf.get();
    }
    call_args[0] = self_obj;
    for (Py_ssize_t i = 0; i < total; ++i) {
        call_args[1 + i] = args[i];
    }
    return PyObject_VectorcallMethod(
        g_str_call_slow, call_args,
        static_cast<size_t>(npos + 1) | PY_VECTORCALL_ARGUMENTS_OFFSET,
        kwnames);
}

static PyObject* FastDispatcher_vectorcall(PyObject* callable,
                                           PyObject* const* args,
                                           size_t nargsf,
                                           PyObject* kwnames) {
    auto* self = reinterpret_cast<FastDispatcherObject*>(callable);
    DispatchImpl* impl = self->impl;

    const Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
    if (!impl || !impl->configured.load(std::memory_order_acquire) ||
        kwnames != nullptr ||
        !impl->has_entries.load(std::memory_order_acquire) ||
        g_tracing_active.load(std::memory_order_acquire) != 0 ||
        impl->bypass_counter->load(std::memory_order_acquire) != 0 ||
        nargs != static_cast<Py_ssize_t>(1 + impl->num_tensors)) {
        return call_slow(callable, impl, args, nargsf, kwnames);
    }

    // 1. Validate & pack all runtime scalars into canonical int64_t bits (F01).
    PyObject* scalars_obj = args[0];
    int64_t packed[MAX_SCALARS];
    if (!PyTuple_CheckExact(scalars_obj) ||
        PyTuple_GET_SIZE(scalars_obj) !=
            static_cast<Py_ssize_t>(impl->num_scalars)) {
        return call_slow(callable, impl, args, nargsf, kwnames);
    }
    for (uint32_t i = 0; i < impl->num_scalars; ++i) {
        if (!pack_scalar(PyTuple_GET_ITEM(scalars_obj, i), impl->is_float[i],
                         impl->is_positive[i], &packed[i])) {
            return call_slow(callable, impl, args, nargsf, kwnames);
        }
    }

    // 2-5. Pre-submission ATen tensor inspection, generation-checked lookup,
    //      full metadata/layout/span/alignment validation, and aliasing check.
    //      Strictly guarded by try/catch so unsupported representations (e.g.
    //      sparse, nested, quantized, meta) never escape C++ exceptions into
    //      CPython and conservatively delegate pre-submission to Python.
    const at::Tensor* tensors[MAX_BUFS];
    uint64_t ptrs[MAX_BUFS];
    uint64_t storage_ptrs[MAX_BUFS];
    uint64_t spans[MAX_BUFS];
    uint64_t avail_arr[MAX_BUFS];
    uint8_t aligns[MAX_BUFS];

    DispatchKey matched_key;
    std::shared_ptr<ResolvedContract> contract;
    const c10::impl::DeviceGuardImplInterface* guard_impl = nullptr;
    bool pre_submit_ok = true;

    try {
        for (uint32_t i = 0; i < impl->num_tensors; ++i) {
            const at::Tensor* t = unpack_exact_tensor(args[1 + i]);
            if (!t || !is_plain_strided_cuda_tensor(*t)) {
                pre_submit_ok = false;
                break;
            }
            tensors[i] = t;
            const uint64_t ptr = reinterpret_cast<uint64_t>(t->data_ptr());
            ptrs[i] = ptr;
            aligns[i] = ALIGN_CLASS[ptr & 15ULL];
        }

        if (pre_submit_ok) {
            const bool try_bridged =
                impl->has_bridged_entries.load(std::memory_order_acquire);
            const bool try_native =
                impl->has_native_entries.load(std::memory_order_acquire);
            const uint64_t cur_ver =
                impl->version.load(std::memory_order_acquire);

            auto build_key = [&](bool is_bridged) -> DispatchKey {
                DispatchKey k;
                k.is_bridged = is_bridged ? 1 : 0;
                k.n_bufs = impl->num_tensors;
                for (uint32_t i = 0; i < impl->num_tensors; ++i) {
                    k.align[i] = aligns[i];
                }
                if (is_bridged) {
                    k.n_key_scalars = impl->num_bridged_key_slots;
                    for (uint32_t i = 0; i < impl->num_bridged_key_slots; ++i) {
                        k.key_scalars[i] = packed[impl->bridged_key_slots[i]];
                    }
                } else {
                    k.n_key_scalars = impl->num_key_slots;
                    for (uint32_t i = 0; i < impl->num_key_slots; ++i) {
                        k.key_scalars[i] = packed[impl->key_slots[i]];
                    }
                }
                return k;
            };

            {
                std::shared_lock<std::shared_mutex> lock(impl->mu);
                if (try_bridged) {
                    DispatchKey bkey = build_key(true);
                    if (impl->has_single && impl->single_key == bkey &&
                        impl->single_entry->version == cur_ver) {
                        contract = impl->single_entry;
                        matched_key = bkey;
                    } else {
                        auto it = impl->entries.find(bkey);
                        if (it != impl->entries.end() &&
                            it->second->version == cur_ver) {
                            contract = it->second;
                            matched_key = bkey;
                        }
                    }
                }
                if (!contract && try_native) {
                    DispatchKey nkey = build_key(false);
                    if (impl->has_single && impl->single_key == nkey &&
                        impl->single_entry->version == cur_ver) {
                        contract = impl->single_entry;
                        matched_key = nkey;
                    } else {
                        auto it = impl->entries.find(nkey);
                        if (it != impl->entries.end() &&
                            it->second->version == cur_ver) {
                            contract = it->second;
                            matched_key = nkey;
                        }
                    }
                }
            }
            if (!contract ||
                (contract->target_bypass_counter &&
                 contract->target_bypass_counter->load(
                     std::memory_order_acquire) != 0)) {
                pre_submit_ok = false;
            }
        }

        if (pre_submit_ok) {
            for (uint32_t i = 0; i < impl->num_tensors; ++i) {
                const at::Tensor& t = *tensors[i];
                const TensorContract& tc = contract->tensors[i];

                if (t.device().index() !=
                    static_cast<c10::DeviceIndex>(contract->device_index)) {
                    pre_submit_ok = false;
                    break;
                }
                if (static_cast<int8_t>(t.scalar_type()) != tc.scalar_type) {
                    pre_submit_ok = false;
                    break;
                }
                if (!layout_matches(t, tc)) {
                    pre_submit_ok = false;
                    break;
                }
                if (tc.expected_numel >= 0 && t.numel() != tc.expected_numel) {
                    pre_submit_ok = false;
                    break;
                }
                const int64_t storage_off = t.storage_offset();
                if (storage_off < 0) {
                    pre_submit_ok = false;
                    break;
                }
                const auto& storage = t.storage();
                const uint64_t nbytes_u =
                    static_cast<uint64_t>(storage.nbytes());
                const uint64_t off_u = static_cast<uint64_t>(storage_off);
                const uint64_t elem_u = static_cast<uint64_t>(tc.elem_size);
                if (off_u > nbytes_u / elem_u) {
                    pre_submit_ok = false;
                    break;
                }
                const uint64_t avail_bytes = nbytes_u - off_u * elem_u;
                if (avail_bytes < tc.span_bytes) {
                    pre_submit_ok = false;
                    break;
                }
                if (tc.min_avail_elems >= 0 &&
                    (avail_bytes / elem_u) <
                        static_cast<uint64_t>(tc.min_avail_elems)) {
                    pre_submit_ok = false;
                    break;
                }
                if (tc.required_alignment > 1 &&
                    (ptrs[i] % static_cast<uint64_t>(tc.required_alignment)) !=
                        0) {
                    pre_submit_ok = false;
                    break;
                }
                storage_ptrs[i] =
                    reinterpret_cast<uint64_t>(storage.data_ptr().get());
                spans[i] = tc.span_bytes;
                avail_arr[i] = avail_bytes;
            }
        }

        if (pre_submit_ok && contract->logical_n > 0 &&
            contract->num_outputs > 0) {
            for (uint32_t oi = 0; oi < contract->num_outputs && pre_submit_ok;
                 ++oi) {
                const uint32_t out_idx = contract->output_indices[oi];
                const uint64_t out_sptr = storage_ptrs[out_idx];
                const uint64_t out_ptr = ptrs[out_idx];
                const uint64_t out_span = spans[out_idx];
                for (uint32_t j = 0; j < impl->num_tensors; ++j) {
                    if (j == out_idx) continue;
                    if (storage_ptrs[j] != out_sptr) continue;
                    if (!contract->tensors[j].is_output) {
                        pre_submit_ok = false;
                        break;
                    }
                    if (j > out_idx && out_span > 0 && spans[j] > 0) {
                        const uint64_t out_end = out_ptr + out_span;
                        const uint64_t j_end = ptrs[j] + spans[j];
                        if (out_ptr < j_end && ptrs[j] < out_end) {
                            pre_submit_ok = false;
                            break;
                        }
                    }
                }
            }
        }

        if (pre_submit_ok) {
            guard_impl = cuda_guard_impl();
            if (!guard_impl) {
                pre_submit_ok = false;
            }
        }
    } catch (...) {
        pre_submit_ok = false;
    }

    if (!pre_submit_ok) {
        return call_slow(callable, impl, args, nargsf, kwnames);
    }

    // 6. Device selection (unconditionally restored on success, error, and
    //    fallback via ScopedDeviceGuard, F04), stream lookup, and capture guard.

    bool fallback_capturing = false;
    bool stale_handle = false;
    bool native_failed = false;
    bool bridge_failed = false;
    bool cpp_exception = false;
    std::string err_msg;
    char err_buf[512];
    err_buf[0] = '\0';

    try {
        ScopedDeviceGuard dev_guard(guard_impl, contract->device_index);
        const c10::Device target_dev(
            c10::DeviceType::CUDA,
            static_cast<c10::DeviceIndex>(contract->device_index));
        const c10::Stream stream = guard_impl->getStream(target_dev);
        void* raw_stream = guard_impl->getStreamNativeHandle(stream);

        if (is_cuda_stream_capturing(raw_stream)) {
            fallback_capturing = true;
        } else if (contract->kind == ContractKind::NativePtx) {
            guard_impl->recordDataPtrOnStream(
                contract->meta_tensor->storage().data_ptr(), stream);
            if (contract->record_stream_default) {
                for (uint32_t i = 0; i < impl->num_tensors; ++i) {
                    guard_impl->recordDataPtrOnStream(
                        tensors[i]->storage().data_ptr(), stream);
                }
            }
            ptrs[impl->num_tensors] = contract->meta_data_ptr;
            int rc = 0;
            {
                ScopedAllowThreads allow_threads;
                rc = contract->cuda_ptx_launch(
                    contract->native_handle, ptrs, impl->num_tensors + 1,
                    contract->grid, contract->block, contract->shared, 1,
                    raw_stream, err_buf, sizeof(err_buf));
            }
            if (rc != 0) {
                native_failed = true;
            }
        } else {
            const int64_t* sc_ptr =
                (contract->pass_scalars && impl->num_scalars > 0) ? packed
                                                                  : nullptr;
            const uint32_t sc_cnt =
                contract->pass_scalars ? impl->num_scalars : 0;
            uint64_t l_ptrs[MAX_BUFS];
            const uint32_t l_cnt = contract->launch_buf_count;
            if (contract->kind == ContractKind::BridgedReduce) {
                for (uint32_t i = 0; i < l_cnt; ++i) {
                    l_ptrs[i] = ptrs[contract->launch_buf_indices[i]];
                }
            }
            int rc = 0;
            {
                ScopedAllowThreads allow_threads;
                if (contract->kind == ContractKind::BridgedReduce) {
                    rc = contract->bridge_launch_prepared(
                        static_cast<uint32_t>(contract->device_index),
                        reinterpret_cast<uint64_t>(raw_stream),
                        contract->prepared_handle_id, l_ptrs,
                        contract->launch_spans, l_cnt, sc_ptr, sc_cnt, 0, 0, 0,
                        0, 0, 0);
                } else if (contract->kind == ContractKind::BridgedScan) {
                    rc = contract->bridge_launch_prepared_scan(
                        static_cast<uint32_t>(contract->device_index),
                        reinterpret_cast<uint64_t>(raw_stream),
                        contract->prepared_handle_id, ptrs, avail_arr,
                        impl->num_tensors, sc_ptr, sc_cnt,
                        contract->outer_numel, contract->axis_extent, 0, 0);
                } else {
                    rc = contract->bridge_launch_prepared_sort(
                        static_cast<uint32_t>(contract->device_index),
                        reinterpret_cast<uint64_t>(raw_stream),
                        contract->prepared_handle_id, ptrs, avail_arr,
                        impl->num_tensors, sc_ptr, sc_cnt,
                        contract->outer_numel, contract->axis_extent);
                }
                if (rc != 0 && rc != STALE_HANDLE_ERROR) {
                    const char* msg = contract->bridge_last_error
                                          ? contract->bridge_last_error()
                                          : nullptr;
                    err_msg = msg ? msg : "prepared bridge launch failed";
                }
            }
            if (rc == STALE_HANDLE_ERROR) {
                // Guaranteed pre-enqueue by Rust prepared table lookup: zero
                // user-operation kernel submitted.
                stale_handle = true;
            } else if (rc != 0) {
                bridge_failed = true;
            } else if (contract->record_stream_default) {
                for (uint32_t i = 0; i < impl->num_tensors; ++i) {
                    guard_impl->recordDataPtrOnStream(
                        tensors[i]->storage().data_ptr(), stream);
                }
            }
        }
    } catch (const std::exception& exc) {
        cpp_exception = true;
        err_msg = exc.what();
    } catch (...) {
        cpp_exception = true;
        err_msg = "unknown C++ exception in fast dispatch";
    }

    if (fallback_capturing) {
        return call_slow(callable, impl, args, nargsf, kwnames);
    }
    if (stale_handle) {
        // Evict stale handle entry outside lock destruction; fall back once.
        std::shared_ptr<ResolvedContract> evicted;
        std::shared_ptr<ResolvedContract> old_single;
        {
            std::unique_lock<std::shared_mutex> lock(impl->mu);
            auto it = impl->entries.find(matched_key);
            if (it != impl->entries.end() && it->second == contract) {
                evicted = std::move(it->second);
                impl->entries.erase(it);
                std::erase(impl->order, matched_key);
            }
            if (impl->has_single && impl->single_entry == contract) {
                impl->has_single = false;
                old_single = std::move(impl->single_entry);
            }
            if (impl->entries.empty()) {
                impl->has_entries.store(false, std::memory_order_release);
                impl->has_native_entries.store(false,
                                               std::memory_order_release);
                impl->has_bridged_entries.store(false,
                                                std::memory_order_release);
            } else {
                bool any_native = false;
                bool any_bridged = false;
                for (const auto& kv : impl->entries) {
                    if (kv.second->kind == ContractKind::NativePtx) {
                        any_native = true;
                    } else {
                        any_bridged = true;
                    }
                    if (any_native && any_bridged) break;
                }
                impl->has_native_entries.store(any_native,
                                               std::memory_order_release);
                impl->has_bridged_entries.store(any_bridged,
                                                std::memory_order_release);
                if (impl->entries.size() == 1) {
                    auto only = impl->entries.begin();
                    impl->single_key = only->first;
                    impl->single_entry = only->second;
                    impl->has_single = true;
                }
            }
        }
        return call_slow(callable, impl, args, nargsf, kwnames);
    }
    if (cpp_exception) {
        PyErr_SetString(PyExc_RuntimeError, err_msg.c_str());
        return nullptr;
    }
    if (native_failed) {
        PyErr_SetString(PyExc_RuntimeError,
                        err_buf[0] ? err_buf : "cuda_ptx_launch failed");
        return nullptr;
    }
    if (bridge_failed) {
        PyObject* exc_cls = contract->bridge_error_cls
                                ? contract->bridge_error_cls
                                : PyExc_RuntimeError;
        PyErr_SetString(exc_cls, err_msg.c_str());
        return nullptr;
    }

    if (contract->kind != ContractKind::NativePtx) {
        g_bridge_launch_count.fetch_add(1, std::memory_order_relaxed);
    }
    if (contract->count_selection_hit) {
        impl->selection_hits.fetch_add(1, std::memory_order_relaxed);
    }
    if (contract->winner_id != 0 &&
        impl->version.load(std::memory_order_acquire) == contract->version) {
        impl->last_winner_id.store(contract->winner_id,
                                   std::memory_order_release);
    }
    if (contract->logical_n > 0) {
        if (contract->target_launch_counter) {
            contract->target_launch_counter->fetch_add(
                1, std::memory_order_relaxed);
        } else {
            impl->launch_counter->fetch_add(1, std::memory_order_relaxed);
        }
    }

    if (contract->return_last_tensor) {
        return Py_NewRef(args[impl->num_tensors]);
    }
    Py_RETURN_NONE;
}

static PyObject* FastDispatcher_new(PyTypeObject* type, PyObject* args,
                                    PyObject* kwds) {
    auto* self =
        reinterpret_cast<FastDispatcherObject*>(type->tp_alloc(type, 0));
    if (!self) return nullptr;
    self->vectorcall = FastDispatcher_vectorcall;
    self->impl = new (std::nothrow) DispatchImpl();
    if (!self->impl) {
        Py_DECREF(self);
        return PyErr_NoMemory();
    }
    return reinterpret_cast<PyObject*>(self);
}

static void FastDispatcher_dealloc(PyObject* self_obj) {
    auto* self = reinterpret_cast<FastDispatcherObject*>(self_obj);
    delete self->impl;
    self->impl = nullptr;
    Py_TYPE(self_obj)->tp_free(self_obj);
}

static bool parse_slot_seq(PyObject* obj, unsigned int num_scalars,
                           uint32_t out[MAX_SCALARS], uint32_t* out_count) {
    PyObject* seq = PySequence_Fast(obj, "key_slots");
    if (!seq) return false;
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    if (n > static_cast<Py_ssize_t>(MAX_SCALARS)) {
        Py_DECREF(seq);
        *out_count = MAX_SCALARS + 1;  // Signal unsupported (not Python error)
        return true;
    }
    for (Py_ssize_t i = 0; i < n; ++i) {
        unsigned long slot =
            PyLong_AsUnsignedLong(PySequence_Fast_GET_ITEM(seq, i));
        if (PyErr_Occurred() || slot >= num_scalars) {
            PyErr_Clear();
            Py_DECREF(seq);
            *out_count = MAX_SCALARS + 1;
            return true;
        }
        out[i] = static_cast<uint32_t>(slot);
    }
    Py_DECREF(seq);
    *out_count = static_cast<uint32_t>(n);
    return true;
}

static PyObject* FastDispatcher_fast_init(PyObject* self_obj, PyObject* args) {
    auto* self = reinterpret_cast<FastDispatcherObject*>(self_obj);
    if (!self->impl) {
        PyErr_SetString(PyExc_RuntimeError, "FastDispatcher not allocated");
        return nullptr;
    }
    int device_index = 0;
    unsigned int num_tensors = 0;
    unsigned int num_scalars = 0;
    PyObject* key_slots_obj = nullptr;
    PyObject* is_float_obj = nullptr;
    PyObject* is_positive_obj = nullptr;
    PyObject* bridged_slots_obj = nullptr;
    if (!PyArg_ParseTuple(args, "iIIOOO|O", &device_index, &num_tensors,
                          &num_scalars, &key_slots_obj, &is_float_obj,
                          &is_positive_obj, &bridged_slots_obj)) {
        return nullptr;
    }
    if (num_tensors == 0 || num_tensors > MAX_BUFS - 1 ||
        num_scalars > MAX_SCALARS) {
        Py_RETURN_FALSE;
    }
    uint32_t parsed_slots[MAX_SCALARS] = {};
    uint32_t nk = 0;
    if (!parse_slot_seq(key_slots_obj, num_scalars, parsed_slots, &nk)) {
        return nullptr;
    }
    if (nk > MAX_SCALARS) {
        Py_RETURN_FALSE;
    }
    uint32_t parsed_bslots[MAX_SCALARS] = {};
    uint32_t nbk = nk;
    if (bridged_slots_obj != nullptr && bridged_slots_obj != Py_None) {
        if (!parse_slot_seq(bridged_slots_obj, num_scalars, parsed_bslots,
                            &nbk)) {
            return nullptr;
        }
        if (nbk > MAX_SCALARS) {
            Py_RETURN_FALSE;
        }
    } else {
        for (uint32_t i = 0; i < nk; ++i) {
            parsed_bslots[i] = parsed_slots[i];
        }
    }

    PyObject* fl_seq = PySequence_Fast(is_float_obj, "is_float");
    PyObject* pos_seq = PySequence_Fast(is_positive_obj, "is_positive");
    if (!fl_seq || !pos_seq) {
        Py_XDECREF(fl_seq);
        Py_XDECREF(pos_seq);
        return nullptr;
    }
    if (PySequence_Fast_GET_SIZE(fl_seq) !=
            static_cast<Py_ssize_t>(num_scalars) ||
        PySequence_Fast_GET_SIZE(pos_seq) !=
            static_cast<Py_ssize_t>(num_scalars)) {
        Py_DECREF(fl_seq);
        Py_DECREF(pos_seq);
        Py_RETURN_FALSE;
    }
    bool parsed_float[MAX_SCALARS] = {};
    bool parsed_pos[MAX_SCALARS] = {};
    for (uint32_t i = 0; i < num_scalars; ++i) {
        int fl = PyObject_IsTrue(PySequence_Fast_GET_ITEM(fl_seq, i));
        int ps = PyObject_IsTrue(PySequence_Fast_GET_ITEM(pos_seq, i));
        if (fl < 0 || ps < 0) {
            Py_DECREF(fl_seq);
            Py_DECREF(pos_seq);
            return nullptr;
        }
        parsed_float[i] = (fl == 1);
        parsed_pos[i] = (ps == 1);
    }
    Py_DECREF(fl_seq);
    Py_DECREF(pos_seq);

    DispatchImpl* impl = self->impl;
    std::unique_lock<std::shared_mutex> lock(impl->mu);
    if (impl->configured.load(std::memory_order_relaxed)) {
        Py_RETURN_FALSE;
    }
    impl->device_index = device_index;
    impl->num_tensors = num_tensors;
    impl->num_scalars = num_scalars;
    impl->num_key_slots = nk;
    for (uint32_t i = 0; i < nk; ++i) {
        impl->key_slots[i] = parsed_slots[i];
    }
    impl->num_bridged_key_slots = nbk;
    for (uint32_t i = 0; i < nbk; ++i) {
        impl->bridged_key_slots[i] = parsed_bslots[i];
    }
    for (uint32_t i = 0; i < num_scalars; ++i) {
        impl->is_float[i] = parsed_float[i];
        impl->is_positive[i] = parsed_pos[i];
    }
    impl->configured.store(true, std::memory_order_release);
    Py_RETURN_TRUE;
}

// Shared helper parsing key_vals, align_key, tensor_specs, and target_kernel.
// Returns 1 on success, 0 on unsupported/rejected (no Python error set),
// -1 on Python exception set.
static int parse_common_contract(DispatchImpl* impl, bool is_bridged,
                                 PyObject* key_vals_obj,
                                 PyObject* align_key_obj,
                                 PyObject* tensor_specs_obj,
                                 PyObject* target_kernel_obj, DispatchKey& key,
                                 ResolvedContract& contract) {
    const uint32_t exp_ks =
        is_bridged ? impl->num_bridged_key_slots : impl->num_key_slots;
    PyObject* kv = PySequence_Fast(key_vals_obj, "key_vals");
    PyObject* ak = PySequence_Fast(align_key_obj, "align_key");
    PyObject* ts = PySequence_Fast(tensor_specs_obj, "tensor_specs");
    if (!kv || !ak || !ts) {
        Py_XDECREF(kv);
        Py_XDECREF(ak);
        Py_XDECREF(ts);
        return -1;
    }
    if (PySequence_Fast_GET_SIZE(kv) != static_cast<Py_ssize_t>(exp_ks) ||
        PySequence_Fast_GET_SIZE(ak) !=
            static_cast<Py_ssize_t>(impl->num_tensors) ||
        PySequence_Fast_GET_SIZE(ts) !=
            static_cast<Py_ssize_t>(impl->num_tensors)) {
        Py_DECREF(kv);
        Py_DECREF(ak);
        Py_DECREF(ts);
        return 0;
    }

    key.is_bridged = is_bridged ? 1 : 0;
    key.n_key_scalars = exp_ks;
    key.n_bufs = impl->num_tensors;
    for (uint32_t i = 0; i < exp_ks; ++i) {
        key.key_scalars[i] =
            PyLong_AsLongLong(PySequence_Fast_GET_ITEM(kv, i));
        if (PyErr_Occurred()) {
            Py_DECREF(kv);
            Py_DECREF(ak);
            Py_DECREF(ts);
            return -1;
        }
    }
    for (uint32_t i = 0; i < impl->num_tensors; ++i) {
        unsigned long a =
            PyLong_AsUnsignedLong(PySequence_Fast_GET_ITEM(ak, i));
        if (PyErr_Occurred()) {
            Py_DECREF(kv);
            Py_DECREF(ak);
            Py_DECREF(ts);
            return -1;
        }
        if (a > 255) {
            Py_DECREF(kv);
            Py_DECREF(ak);
            Py_DECREF(ts);
            return 0;
        }
        key.align[i] = static_cast<uint8_t>(a);
    }

    if (target_kernel_obj != Py_None) {
        if (!PyObject_TypeCheck(target_kernel_obj, &FastDispatcherType)) {
            Py_DECREF(kv);
            Py_DECREF(ak);
            Py_DECREF(ts);
            return 0;
        }
        auto* tgt =
            reinterpret_cast<FastDispatcherObject*>(target_kernel_obj);
        if (tgt->impl) {
            contract.target_launch_counter = tgt->impl->launch_counter;
            contract.target_bypass_counter = tgt->impl->bypass_counter;
        }
    }

    contract.device_index = impl->device_index;
    contract.num_tensors = impl->num_tensors;
    contract.num_scalars = impl->num_scalars;
    contract.num_outputs = 0;

    int status = 1;
    for (uint32_t i = 0; i < impl->num_tensors; ++i) {
        PyObject* item = PySequence_Fast_GET_ITEM(ts, i);
        int st_int = 0, elem_sz = 0, req_al = 1, is_out = 0, confined = 0;
        PyObject* sz_obj = nullptr;
        PyObject* str_obj = nullptr;
        unsigned long long span_b = 0;
        long long exp_numel = -1, min_avail = -1;
        if (!PyArg_ParseTuple(item, "iiiiiOOKLL", &st_int, &elem_sz, &req_al,
                              &is_out, &confined, &sz_obj, &str_obj, &span_b,
                              &exp_numel, &min_avail)) {
            status = -1;
            break;
        }
        if (elem_sz <= 0 || elem_sz > 255 || req_al < 0 || req_al > 255) {
            status = 0;
            break;
        }
        PyObject* sz_seq = PySequence_Fast(sz_obj, "sizes");
        PyObject* str_seq = PySequence_Fast(str_obj, "strides");
        if (!sz_seq || !str_seq) {
            Py_XDECREF(sz_seq);
            Py_XDECREF(str_seq);
            status = -1;
            break;
        }
        const Py_ssize_t nd = PySequence_Fast_GET_SIZE(sz_seq);
        if (nd > static_cast<Py_ssize_t>(MAX_DIMS) ||
            PySequence_Fast_GET_SIZE(str_seq) != nd) {
            Py_DECREF(sz_seq);
            Py_DECREF(str_seq);
            status = 0;
            break;
        }
        TensorContract& tc = contract.tensors[i];
        tc.scalar_type = static_cast<int8_t>(st_int);
        tc.elem_size = static_cast<uint8_t>(elem_sz);
        tc.required_alignment = static_cast<uint8_t>(req_al);
        tc.ndim = static_cast<uint8_t>(nd);
        tc.is_output = (is_out != 0);
        tc.has_confined_view = (confined != 0);
        tc.span_bytes = span_b;
        tc.expected_numel = exp_numel;
        tc.min_avail_elems = min_avail;
        for (Py_ssize_t d = 0; d < nd; ++d) {
            tc.expected_size[d] =
                PyLong_AsLongLong(PySequence_Fast_GET_ITEM(sz_seq, d));
            if (PyErr_Occurred()) {
                status = -1;
                break;
            }
            tc.expected_stride[d] =
                PyLong_AsLongLong(PySequence_Fast_GET_ITEM(str_seq, d));
            if (PyErr_Occurred()) {
                status = -1;
                break;
            }
        }
        Py_DECREF(sz_seq);
        Py_DECREF(str_seq);
        if (status != 1) break;
        if (tc.is_output) {
            contract.output_indices[contract.num_outputs++] = i;
        }
    }
    Py_DECREF(kv);
    Py_DECREF(ak);
    Py_DECREF(ts);
    return status;
}

// Generation-checked publication strictly under unique lock (F02), deferring
// destruction of evicted/replaced contracts until after unlock.
static PyObject* publish_contract(DispatchImpl* impl, uint64_t expected_version,
                                  const DispatchKey& key,
                                  std::shared_ptr<ResolvedContract> contract) {
    const bool is_bridged = (contract->kind != ContractKind::NativePtx);
    std::shared_ptr<ResolvedContract> evicted_a;
    std::shared_ptr<ResolvedContract> evicted_b;
    std::shared_ptr<ResolvedContract> old_single;
    {
        std::unique_lock<std::shared_mutex> lock(impl->mu);
        if (expected_version != impl->version.load(std::memory_order_acquire)) {
            Py_RETURN_FALSE;
        }
        auto existing = impl->entries.find(key);
        if (existing == impl->entries.end()) {
            if (impl->entries.size() >= MAX_FAST_ENTRIES) {
                while (!impl->order.empty()) {
                    DispatchKey oldest = impl->order.front();
                    impl->order.pop_front();
                    auto oit = impl->entries.find(oldest);
                    if (oit != impl->entries.end()) {
                        evicted_a = std::move(oit->second);
                        impl->entries.erase(oit);
                        break;
                    }
                }
            }
            impl->order.push_back(key);
            impl->entries.emplace(key, std::move(contract));
        } else {
            evicted_b = std::move(existing->second);
            existing->second = std::move(contract);
        }
        impl->has_entries.store(true, std::memory_order_release);
        if (is_bridged) {
            impl->has_bridged_entries.store(true, std::memory_order_release);
        } else {
            impl->has_native_entries.store(true, std::memory_order_release);
        }
        if (impl->entries.size() == 1) {
            impl->single_key = key;
            impl->single_entry = impl->entries.find(key)->second;
            impl->has_single = true;
        } else {
            impl->has_single = false;
            old_single = std::move(impl->single_entry);
        }
    }
    Py_RETURN_TRUE;
}

static PyObject* FastDispatcher_register_native(PyObject* self_obj,
                                                PyObject* args) {
    auto* self = reinterpret_cast<FastDispatcherObject*>(self_obj);
    DispatchImpl* impl = self->impl;
    if (!impl || !impl->configured.load(std::memory_order_acquire)) {
        Py_RETURN_FALSE;
    }
    unsigned long long expected_version = 0, winner_id = 0, logical_n = 0;
    PyObject* key_vals_obj = nullptr;
    PyObject* align_key_obj = nullptr;
    PyObject* tensor_specs_obj = nullptr;
    unsigned long long native_handle = 0, launch_fn_ptr = 0, grid = 0;
    unsigned int bx = 1, by = 1, bz = 1, shared = 0;
    PyObject* meta_tensor_obj = nullptr;
    int record_stream_default = 0;
    int count_selection_hit = 0;
    PyObject* target_kernel_obj = nullptr;

    if (!PyArg_ParseTuple(args, "KKKOOOKKK(III)IOiiO", &expected_version,
                          &winner_id, &logical_n, &key_vals_obj, &align_key_obj,
                          &tensor_specs_obj, &native_handle, &launch_fn_ptr,
                          &grid, &bx, &by, &bz, &shared, &meta_tensor_obj,
                          &record_stream_default, &count_selection_hit,
                          &target_kernel_obj)) {
        return nullptr;
    }
    if (launch_fn_ptr == 0) {
        Py_RETURN_FALSE;
    }
    const at::Tensor* meta_t = unpack_exact_tensor(meta_tensor_obj);
    uint64_t meta_data_ptr = 0;
    bool meta_ok = false;
    try {
        if (meta_t && is_plain_strided_cuda_tensor(*meta_t) &&
            meta_t->device().index() ==
                static_cast<c10::DeviceIndex>(impl->device_index)) {
            meta_data_ptr = reinterpret_cast<uint64_t>(meta_t->data_ptr());
            meta_ok = true;
        }
    } catch (...) {
        meta_ok = false;
    }
    if (!meta_ok) {
        Py_RETURN_FALSE;
    }

    auto contract = std::make_shared<ResolvedContract>();
    DispatchKey key;
    int st = parse_common_contract(impl, false, key_vals_obj, align_key_obj,
                                   tensor_specs_obj, target_kernel_obj, key,
                                   *contract);
    if (st < 0) return nullptr;
    if (st == 0) Py_RETURN_FALSE;

    contract->kind = ContractKind::NativePtx;
    contract->version = expected_version;
    contract->winner_id = winner_id;
    contract->logical_n = logical_n;
    contract->record_stream_default = (record_stream_default != 0);
    contract->count_selection_hit = (count_selection_hit != 0);
    contract->return_last_tensor = true;
    contract->native_handle = reinterpret_cast<void*>(native_handle);
    contract->cuda_ptx_launch = reinterpret_cast<cuda_ptx_launch_fn>(launch_fn_ptr);
    contract->grid = grid;
    contract->block[0] = bx;
    contract->block[1] = by;
    contract->block[2] = bz;
    contract->shared = shared;
    contract->meta_tensor_obj = Py_NewRef(meta_tensor_obj);
    contract->meta_tensor = meta_t;
    contract->meta_data_ptr = meta_data_ptr;

    return publish_contract(impl, expected_version, key, std::move(contract));
}

static PyObject* FastDispatcher_register_bridged(PyObject* self_obj,
                                                 PyObject* args) {
    auto* self = reinterpret_cast<FastDispatcherObject*>(self_obj);
    DispatchImpl* impl = self->impl;
    if (!impl || !impl->configured.load(std::memory_order_acquire)) {
        Py_RETURN_FALSE;
    }
    unsigned long long expected_version = 0, winner_id = 0, logical_n = 0;
    PyObject* key_vals_obj = nullptr;
    PyObject* align_key_obj = nullptr;
    PyObject* tensor_specs_obj = nullptr;
    unsigned long long handle_id = 0, launch_fn_ptr = 0, err_fn_ptr = 0;
    PyObject* bridge_err_cls = nullptr;
    PyObject* launch_indices_obj = nullptr;
    PyObject* launch_spans_obj = nullptr;
    int pass_scalars = 0, record_stream_default = 0, count_selection_hit = 0;
    PyObject* target_kernel_obj = nullptr;

    if (!PyArg_ParseTuple(args, "KKKOOOKKKOOOiiiO", &expected_version,
                          &winner_id, &logical_n, &key_vals_obj, &align_key_obj,
                          &tensor_specs_obj, &handle_id, &launch_fn_ptr,
                          &err_fn_ptr, &bridge_err_cls, &launch_indices_obj,
                          &launch_spans_obj, &pass_scalars,
                          &record_stream_default, &count_selection_hit,
                          &target_kernel_obj)) {
        return nullptr;
    }
    if (handle_id == 0 || launch_fn_ptr == 0 ||
        !PyExceptionClass_Check(bridge_err_cls)) {
        Py_RETURN_FALSE;
    }

    auto contract = std::make_shared<ResolvedContract>();
    DispatchKey key;
    int st = parse_common_contract(impl, true, key_vals_obj, align_key_obj,
                                   tensor_specs_obj, target_kernel_obj, key,
                                   *contract);
    if (st < 0) return nullptr;
    if (st == 0) Py_RETURN_FALSE;

    PyObject* li_seq = PySequence_Fast(launch_indices_obj, "launch_indices");
    PyObject* ls_seq = PySequence_Fast(launch_spans_obj, "launch_spans");
    if (!li_seq || !ls_seq) {
        Py_XDECREF(li_seq);
        Py_XDECREF(ls_seq);
        return nullptr;
    }
    const Py_ssize_t lcnt = PySequence_Fast_GET_SIZE(li_seq);
    if (lcnt <= 0 || lcnt > static_cast<Py_ssize_t>(MAX_BUFS) ||
        PySequence_Fast_GET_SIZE(ls_seq) != lcnt) {
        Py_DECREF(li_seq);
        Py_DECREF(ls_seq);
        Py_RETURN_FALSE;
    }
    contract->launch_buf_count = static_cast<uint32_t>(lcnt);
    for (Py_ssize_t i = 0; i < lcnt; ++i) {
        unsigned long idx =
            PyLong_AsUnsignedLong(PySequence_Fast_GET_ITEM(li_seq, i));
        if (PyErr_Occurred()) {
            Py_DECREF(li_seq);
            Py_DECREF(ls_seq);
            return nullptr;
        }
        unsigned long long sp =
            PyLong_AsUnsignedLongLong(PySequence_Fast_GET_ITEM(ls_seq, i));
        if (PyErr_Occurred()) {
            Py_DECREF(li_seq);
            Py_DECREF(ls_seq);
            return nullptr;
        }
        if (idx >= impl->num_tensors) {
            Py_DECREF(li_seq);
            Py_DECREF(ls_seq);
            Py_RETURN_FALSE;
        }
        contract->launch_buf_indices[i] = static_cast<uint32_t>(idx);
        contract->launch_spans[i] = static_cast<uint64_t>(sp);
    }
    Py_DECREF(li_seq);
    Py_DECREF(ls_seq);

    contract->kind = ContractKind::BridgedReduce;
    contract->version = expected_version;
    contract->winner_id = winner_id;
    contract->logical_n = logical_n;
    contract->record_stream_default = (record_stream_default != 0);
    contract->count_selection_hit = (count_selection_hit != 0);
    contract->return_last_tensor = true;
    contract->prepared_handle_id = handle_id;
    contract->pass_scalars = (pass_scalars != 0);
    contract->bridge_launch_prepared =
        reinterpret_cast<bridge_launch_prepared_fn>(launch_fn_ptr);
    contract->bridge_last_error =
        reinterpret_cast<bridge_last_error_fn>(err_fn_ptr);
    contract->bridge_error_cls = Py_NewRef(bridge_err_cls);

    return publish_contract(impl, expected_version, key, std::move(contract));
}

static PyObject* FastDispatcher_register_scan_or_sort(PyObject* self_obj,
                                                      PyObject* args,
                                                      ContractKind kind) {
    auto* self = reinterpret_cast<FastDispatcherObject*>(self_obj);
    DispatchImpl* impl = self->impl;
    if (!impl || !impl->configured.load(std::memory_order_acquire)) {
        Py_RETURN_FALSE;
    }
    unsigned long long expected_version = 0, logical_n = 0;
    PyObject* key_vals_obj = nullptr;
    PyObject* align_key_obj = nullptr;
    PyObject* tensor_specs_obj = nullptr;
    unsigned long long handle_id = 0, launch_fn_ptr = 0, err_fn_ptr = 0;
    PyObject* bridge_err_cls = nullptr;
    unsigned long long outer_numel = 0, axis_extent = 0;
    int record_stream_default = 0;

    if (!PyArg_ParseTuple(args, "KKOOOKKKOKKi", &expected_version, &logical_n,
                          &key_vals_obj, &align_key_obj, &tensor_specs_obj,
                          &handle_id, &launch_fn_ptr, &err_fn_ptr,
                          &bridge_err_cls, &outer_numel, &axis_extent,
                          &record_stream_default)) {
        return nullptr;
    }
    if (handle_id == 0 || launch_fn_ptr == 0 || outer_numel == 0 ||
        axis_extent == 0 || !PyExceptionClass_Check(bridge_err_cls)) {
        Py_RETURN_FALSE;
    }

    auto contract = std::make_shared<ResolvedContract>();
    DispatchKey key;
    int st = parse_common_contract(impl, true, key_vals_obj, align_key_obj,
                                   tensor_specs_obj, Py_None, key, *contract);
    if (st < 0) return nullptr;
    if (st == 0) Py_RETURN_FALSE;

    contract->kind = kind;
    contract->version = expected_version;
    contract->winner_id = 0;
    contract->logical_n = logical_n;
    contract->record_stream_default = (record_stream_default != 0);
    contract->count_selection_hit = false;
    contract->return_last_tensor = false;
    contract->prepared_handle_id = handle_id;
    contract->pass_scalars = true;
    contract->outer_numel = outer_numel;
    contract->axis_extent = axis_extent;
    if (kind == ContractKind::BridgedScan) {
        contract->bridge_launch_prepared_scan =
            reinterpret_cast<bridge_launch_prepared_scan_fn>(launch_fn_ptr);
    } else {
        contract->bridge_launch_prepared_sort =
            reinterpret_cast<bridge_launch_prepared_sort_fn>(launch_fn_ptr);
    }
    contract->bridge_last_error =
        reinterpret_cast<bridge_last_error_fn>(err_fn_ptr);
    contract->bridge_error_cls = Py_NewRef(bridge_err_cls);

    return publish_contract(impl, expected_version, key, std::move(contract));
}

static PyObject* FastDispatcher_register_scan(PyObject* self_obj,
                                              PyObject* args) {
    return FastDispatcher_register_scan_or_sort(self_obj, args,
                                                ContractKind::BridgedScan);
}

static PyObject* FastDispatcher_register_sort(PyObject* self_obj,
                                              PyObject* args) {
    return FastDispatcher_register_scan_or_sort(self_obj, args,
                                                ContractKind::BridgedSort);
}

static PyObject* FastDispatcher_invalidate(PyObject* self_obj, PyObject* args) {
    auto* self = reinterpret_cast<FastDispatcherObject*>(self_obj);
    unsigned long long new_version = 0;
    if (!PyArg_ParseTuple(args, "K", &new_version)) return nullptr;
    DispatchImpl* impl = self->impl;
    if (impl) {
        std::unordered_map<DispatchKey, std::shared_ptr<ResolvedContract>,
                           DispatchKeyHash>
            old_entries;
        std::shared_ptr<ResolvedContract> old_single;
        {
            std::unique_lock<std::shared_mutex> lock(impl->mu);
            impl->version.store(new_version, std::memory_order_release);
            old_entries.swap(impl->entries);
            impl->order.clear();
            impl->has_entries.store(false, std::memory_order_release);
            impl->has_native_entries.store(false, std::memory_order_release);
            impl->has_bridged_entries.store(false, std::memory_order_release);
            impl->has_single = false;
            old_single = std::move(impl->single_entry);
            impl->last_winner_id.store(0, std::memory_order_release);
        }
    }
    Py_RETURN_NONE;
}

static PyObject* FastDispatcher_bypass_enter(PyObject* self_obj,
                                             PyObject* Py_UNUSED(ignored)) {
    auto* self = reinterpret_cast<FastDispatcherObject*>(self_obj);
    if (self->impl) {
        self->impl->bypass_counter->fetch_add(1, std::memory_order_release);
    }
    Py_RETURN_NONE;
}

static PyObject* FastDispatcher_bypass_exit(PyObject* self_obj,
                                            PyObject* Py_UNUSED(ignored)) {
    auto* self = reinterpret_cast<FastDispatcherObject*>(self_obj);
    if (self->impl) {
        self->impl->bypass_counter->fetch_sub(1, std::memory_order_release);
    }
    Py_RETURN_NONE;
}

static PyObject* FastDispatcher_set_last_winner(PyObject* self_obj,
                                                PyObject* arg) {
    auto* self = reinterpret_cast<FastDispatcherObject*>(self_obj);
    unsigned long long wid = PyLong_AsUnsignedLongLong(arg);
    if (PyErr_Occurred()) return nullptr;
    if (self->impl) {
        self->impl->last_winner_id.store(wid, std::memory_order_release);
    }
    Py_RETURN_NONE;
}

static PyObject* FastDispatcher_last_winner_id(PyObject* self_obj,
                                               PyObject* Py_UNUSED(ignored)) {
    auto* self = reinterpret_cast<FastDispatcherObject*>(self_obj);
    uint64_t wid =
        self->impl ? self->impl->last_winner_id.load(std::memory_order_acquire)
                   : 0;
    return PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(wid));
}

static PyObject* FastDispatcher_stats(PyObject* self_obj,
                                      PyObject* Py_UNUSED(ignored)) {
    auto* self = reinterpret_cast<FastDispatcherObject*>(self_obj);
    if (!self->impl) {
        return Py_BuildValue("(KKKK)", 0ULL, 0ULL, 0ULL, 0ULL);
    }
    DispatchImpl* impl = self->impl;
    size_t table_size = 0;
    {
        std::shared_lock<std::shared_mutex> lock(impl->mu);
        table_size = impl->entries.size();
    }
    return Py_BuildValue(
        "(KKKK)",
        static_cast<unsigned long long>(
            impl->selection_hits.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(
            impl->launch_counter->load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(
            impl->fallback_count.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(table_size));
}

static PyObject* FastDispatcher_reset_selection_hits(
    PyObject* self_obj, PyObject* Py_UNUSED(ignored)) {
    auto* self = reinterpret_cast<FastDispatcherObject*>(self_obj);
    if (self->impl) {
        self->impl->selection_hits.store(0, std::memory_order_relaxed);
    }
    Py_RETURN_NONE;
}

static PyObject* FastDispatcher_fast_selection_hits(
    PyObject* self_obj, PyObject* Py_UNUSED(ignored)) {
    auto* self = reinterpret_cast<FastDispatcherObject*>(self_obj);
    uint64_t v =
        self->impl ? self->impl->selection_hits.load(std::memory_order_relaxed)
                   : 0;
    return PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(v));
}

static PyObject* FastDispatcher_fast_launch_count(
    PyObject* self_obj, PyObject* Py_UNUSED(ignored)) {
    auto* self = reinterpret_cast<FastDispatcherObject*>(self_obj);
    uint64_t v =
        self->impl
            ? self->impl->launch_counter->load(std::memory_order_relaxed)
            : 0;
    return PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(v));
}

static PyObject* tracing_enter(PyObject* Py_UNUSED(self),
                               PyObject* Py_UNUSED(ignored)) {
    g_tracing_active.fetch_add(1, std::memory_order_release);
    Py_RETURN_NONE;
}

static PyObject* tracing_exit(PyObject* Py_UNUSED(self),
                              PyObject* Py_UNUSED(ignored)) {
    g_tracing_active.fetch_sub(1, std::memory_order_release);
    Py_RETURN_NONE;
}

static PyObject* tracing_active(PyObject* Py_UNUSED(self),
                                PyObject* Py_UNUSED(ignored)) {
    return PyLong_FromLong(g_tracing_active.load(std::memory_order_acquire));
}

static PyObject* bridge_launch_count(PyObject* Py_UNUSED(self),
                                     PyObject* Py_UNUSED(ignored)) {
    return PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(
        g_bridge_launch_count.load(std::memory_order_relaxed)));
}

static PyObject* scalar_type_code(PyObject* Py_UNUSED(self), PyObject* arg) {
    const at::Tensor* t = unpack_exact_tensor(arg);
    if (!t) {
        PyErr_SetString(PyExc_TypeError, "expected exact Tensor");
        return nullptr;
    }
    try {
        return PyLong_FromLong(static_cast<long>(t->scalar_type()));
    } catch (const std::exception& exc) {
        PyErr_SetString(PyExc_RuntimeError, exc.what());
        return nullptr;
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "failed to read tensor scalar_type");
        return nullptr;
    }
}

static PyMethodDef FastDispatcher_methods[] = {
    {"_fast_init", FastDispatcher_fast_init, METH_VARARGS,
     "Configure fast-dispatch tensor/scalar schema (single-init)."},
    {"_fast_register_native", FastDispatcher_register_native, METH_VARARGS,
     "Publish an immutable native PTX contract (generation-checked)."},
    {"_fast_register_bridged", FastDispatcher_register_bridged, METH_VARARGS,
     "Publish an immutable prepared bridged-reduce contract."},
    {"_fast_register_scan", FastDispatcher_register_scan, METH_VARARGS,
     "Publish an immutable prepared bridged-scan contract."},
    {"_fast_register_sort", FastDispatcher_register_sort, METH_VARARGS,
     "Publish an immutable prepared bridged-sort contract."},
    {"_fast_invalidate", FastDispatcher_invalidate, METH_VARARGS,
     "Advance generation version and clear cached contracts."},
    {"_fast_bypass_enter", FastDispatcher_bypass_enter, METH_NOARGS,
     "Increment per-instance pre-submission bypass counter."},
    {"_fast_bypass_exit", FastDispatcher_bypass_exit, METH_NOARGS,
     "Decrement per-instance pre-submission bypass counter."},
    {"_fast_set_last_winner", FastDispatcher_set_last_winner, METH_O,
     "Update atomic last_winner_id."},
    {"_fast_last_winner_id", FastDispatcher_last_winner_id, METH_NOARGS,
     "Read atomic last_winner_id."},
    {"_fast_stats", FastDispatcher_stats, METH_NOARGS,
     "Return (selection_hits, launch_count, fallback_count, table_size)."},
    {"_fast_reset_selection_hits", FastDispatcher_reset_selection_hits,
     METH_NOARGS, "Reset fast selection_hits counter to 0."},
    {"_fast_selection_hits", FastDispatcher_fast_selection_hits, METH_NOARGS,
     "Return fast selection_hits counter."},
    {"_fast_launch_count", FastDispatcher_fast_launch_count, METH_NOARGS,
     "Return fast launch_count counter."},
    {nullptr, nullptr, 0, nullptr},
};

PyTypeObject FastDispatcherType = []() {
    PyTypeObject t{};
    t.ob_base = PyVarObject_HEAD_INIT(nullptr, 0)
    t.tp_name = "cubecl_torch.runtime._fast_dispatch.FastDispatcher";
    t.tp_basicsize = sizeof(FastDispatcherObject);
    t.tp_dealloc = FastDispatcher_dealloc;
    t.tp_vectorcall_offset = offsetof(FastDispatcherObject, vectorcall);
    t.tp_call = PyVectorcall_Call;
    t.tp_flags =
        Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE | Py_TPFLAGS_HAVE_VECTORCALL;
    t.tp_doc =
        "PEP 590 vectorcall base class for warm immutable-contract dispatch.";
    t.tp_methods = FastDispatcher_methods;
    t.tp_new = FastDispatcher_new;
    return t;
}();

// ---------------------------------------------------------------------------
// Checkpoint 3: TemplateDispatcher for Matmul and Conv2d prepared templates
// ---------------------------------------------------------------------------

enum class TemplateKind : uint8_t {
    MatmulStandalone = 0,
    MatmulFused = 1,
    ConvStandalone = 2,
    ConvFused = 3,
};

static inline std::atomic<uint64_t>& template_epoch_atomic(
    TemplateKind kind) noexcept {
    return (kind == TemplateKind::MatmulStandalone ||
            kind == TemplateKind::MatmulFused)
               ? g_matmul_cache_epoch
               : g_conv_cache_epoch;
}

static inline bool compute_tensor_span_bytes(const at::Tensor& t,
                                             uint64_t* out_span) {
    const int64_t numel = t.numel();
    if (numel < 0) return false;
    if (numel == 0) {
        *out_span = 0;
        return true;
    }
    const int64_t es_i = t.element_size();
    if (es_i <= 0) return false;
    const uint64_t es = static_cast<uint64_t>(es_i);
    if (t.is_contiguous()) {
        const uint64_t n = static_cast<uint64_t>(numel);
        if (n > std::numeric_limits<uint64_t>::max() / es) return false;
        *out_span = n * es;
        return true;
    }
    const auto sizes = t.sizes();
    const auto strides = t.strides();
    const int64_t ndim = t.dim();
    uint64_t max_off = 0;
    for (int64_t d = 0; d < ndim; ++d) {
        if (sizes[d] < 0 || strides[d] < 0) return false;
        if (sizes[d] > 1) {
            const uint64_t span_d = static_cast<uint64_t>(sizes[d] - 1);
            const uint64_t str_d = static_cast<uint64_t>(strides[d]);
            if (str_d != 0 &&
                span_d > std::numeric_limits<uint64_t>::max() / str_d) {
                return false;
            }
            const uint64_t term = span_d * str_d;
            if (term > std::numeric_limits<uint64_t>::max() - max_off) {
                return false;
            }
            max_off += term;
        }
    }
    if (max_off == std::numeric_limits<uint64_t>::max()) return false;
    const uint64_t elems = max_off + 1ULL;
    if (elems > std::numeric_limits<uint64_t>::max() / es) return false;
    *out_span = elems * es;
    return true;
}

static inline uint64_t hash_tensor_layouts(const at::Tensor* const* tensors,
                                           uint32_t count) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    for (uint32_t i = 0; i < count; ++i) {
        const at::Tensor& t = *tensors[i];
        const int64_t nd = t.dim();
        mix((static_cast<uint64_t>(static_cast<uint8_t>(t.scalar_type()))
             << 16) |
            static_cast<uint64_t>(nd));
        const auto sz = t.sizes();
        const auto st = t.strides();
        for (int64_t d = 0; d < nd; ++d) {
            mix(static_cast<uint64_t>(sz[d]));
            mix(static_cast<uint64_t>(st[d]));
        }
    }
    return h;
}

struct TemplateTensorSpec {
    int8_t scalar_type = 0;
    uint8_t elem_size = 0;
    uint8_t ndim = 0;
    uint8_t align_bucket = 1;
    int64_t expected_size[MAX_DIMS] = {};
    int64_t expected_stride[MAX_DIMS] = {};
    uint64_t span_bytes = 0;
};

struct TemplateKey {
    uint32_t n_tensors = 0;
    uint32_t n_scalars = 0;
    uint32_t n_epilogue = 0;
    uint64_t layout_hash = 0;
    int64_t scalars[MAX_SCALARS] = {};
    uint8_t align[MAX_BUFS] = {};
    int8_t alias[MAX_BUFS] = {};

    bool operator==(const TemplateKey& o) const noexcept {
        if (n_tensors != o.n_tensors || n_scalars != o.n_scalars ||
            n_epilogue != o.n_epilogue || layout_hash != o.layout_hash) {
            return false;
        }
        for (uint32_t i = 0; i < n_scalars; ++i) {
            if (scalars[i] != o.scalars[i]) return false;
        }
        for (uint32_t i = 0; i < n_tensors; ++i) {
            if (align[i] != o.align[i]) return false;
        }
        for (uint32_t i = 0; i < n_epilogue; ++i) {
            if (alias[i] != o.alias[i]) return false;
        }
        return true;
    }
};

struct TemplateKeyHash {
    size_t operator()(const TemplateKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ULL;
        };
        mix(k.layout_hash);
        mix((static_cast<uint64_t>(k.n_tensors) << 32) |
            (static_cast<uint64_t>(k.n_scalars) << 16) | k.n_epilogue);
        for (uint32_t i = 0; i < k.n_scalars; ++i) {
            mix(static_cast<uint64_t>(k.scalars[i]));
        }
        uint64_t a0 = 0, a1 = 0;
        for (uint32_t i = 0; i < k.n_tensors && i < 8; ++i) {
            a0 |= static_cast<uint64_t>(k.align[i]) << (i * 8);
        }
        mix(a0);
        if (k.n_tensors > 8) {
            for (uint32_t i = 8; i < k.n_tensors && i < 16; ++i) {
                a1 |= static_cast<uint64_t>(k.align[i]) << ((i - 8) * 8);
            }
            mix(a1);
        }
        uint64_t al0 = 0, al1 = 0;
        for (uint32_t i = 0; i < k.n_epilogue && i < 8; ++i) {
            al0 |= static_cast<uint64_t>(static_cast<uint8_t>(k.alias[i]))
                   << (i * 8);
        }
        mix(al0);
        if (k.n_epilogue > 8) {
            for (uint32_t i = 8; i < k.n_epilogue && i < 16; ++i) {
                al1 |= static_cast<uint64_t>(static_cast<uint8_t>(k.alias[i]))
                       << ((i - 8) * 8);
            }
            mix(al1);
        }
        return static_cast<size_t>(h);
    }
};

struct TemplateContract {
    TemplateKind kind = TemplateKind::MatmulStandalone;
    uint64_t cache_epoch = 0;
    int32_t device_index = 0;
    uint32_t num_tensors = 0;
    uint32_t num_scalars = 0;
    uint32_t num_epilogue = 0;
    uint64_t prepared_handle_id = 0;
    bool record_stream_default = false;

    int64_t expected_scalars[MAX_SCALARS] = {};
    int8_t expected_alias[MAX_BUFS] = {};
    TemplateTensorSpec tensors[MAX_BUFS];

    bridge_launch_prepared_matmul_fn bridge_launch_matmul = nullptr;
    bridge_launch_prepared_conv_fn bridge_launch_conv = nullptr;
    bridge_last_error_fn bridge_last_error = nullptr;
    PyObject* bridge_error_cls = nullptr;

    ~TemplateContract() { Py_XDECREF(bridge_error_cls); }
};

struct TemplateDispatchImpl {
    TemplateKind kind = TemplateKind::MatmulStandalone;
    int32_t device_index = 0;
    uint32_t num_tensors = 0;
    uint32_t num_scalars = 0;  // Includes 4 out_nchw_shape ints for ConvFused
    uint32_t num_epilogue = 0;
    std::atomic<bool> configured{false};

    std::atomic<uint64_t> cached_epoch{0};
    std::atomic<bool> has_entries{false};
    std::atomic<uint64_t> launch_counter{0};
    std::atomic<uint64_t> fallback_count{0};

    mutable std::shared_mutex mu;
    std::unordered_map<TemplateKey, std::shared_ptr<TemplateContract>,
                       TemplateKeyHash>
        entries;
    std::deque<TemplateKey> order;
    std::shared_ptr<TemplateContract> single_entry;
    TemplateKey single_key;
    bool has_single = false;
};

struct TemplateDispatcherObject {
    PyObject_HEAD
    vectorcallfunc vectorcall;
    TemplateDispatchImpl* impl;
};

static PyObject* call_template_slow(PyObject* self_obj,
                                    TemplateDispatchImpl* impl,
                                    PyObject* const* args, size_t nargsf,
                                    PyObject* kwnames) {
    if (impl) {
        impl->fallback_count.fetch_add(1, std::memory_order_relaxed);
    }
    const Py_ssize_t npos = PyVectorcall_NARGS(nargsf);
    const Py_ssize_t nkw = kwnames ? PyTuple_GET_SIZE(kwnames) : 0;
    const Py_ssize_t total = npos + nkw;

    PyObject* stack_buf[MAX_BUFS + 8];
    PyObject** call_args = stack_buf;
    std::unique_ptr<PyObject*[]> heap_buf;
    if (static_cast<size_t>(total + 1) > (MAX_BUFS + 8)) {
        heap_buf.reset(new (std::nothrow) PyObject*[total + 1]);
        if (!heap_buf) {
            return PyErr_NoMemory();
        }
        call_args = heap_buf.get();
    }
    call_args[0] = self_obj;
    for (Py_ssize_t i = 0; i < total; ++i) {
        call_args[1 + i] = args[i];
    }
    return PyObject_VectorcallMethod(
        g_str_call_slow, call_args,
        static_cast<size_t>(npos + 1) | PY_VECTORCALL_ARGUMENTS_OFFSET,
        kwnames);
}

static inline bool unpack_exact_int64(PyObject* obj, int64_t* out) noexcept {
    if (PyBool_Check(obj) || !PyLong_CheckExact(obj)) return false;
    int overflow = 0;
    long long v = PyLong_AsLongLongAndOverflow(obj, &overflow);
    if (overflow != 0 || (v == -1 && PyErr_Occurred())) {
        PyErr_Clear();
        return false;
    }
    *out = static_cast<int64_t>(v);
    return true;
}

static inline bool template_contract_matches(
    const TemplateContract& c, const at::Tensor* const* tensors,
    const uint64_t* ptrs, const uint8_t* aligns, const int64_t* scalars,
    const int8_t* alias, uint64_t* storage_ptrs) {
    for (uint32_t i = 0; i < c.num_scalars; ++i) {
        if (scalars[i] != c.expected_scalars[i]) return false;
    }
    for (uint32_t i = 0; i < c.num_epilogue; ++i) {
        if (alias[i] != c.expected_alias[i]) return false;
    }
    for (uint32_t i = 0; i < c.num_tensors; ++i) {
        const at::Tensor& t = *tensors[i];
        const TemplateTensorSpec& ts = c.tensors[i];
        if (!t.device().is_cuda() ||
            t.device().index() != static_cast<c10::DeviceIndex>(c.device_index)) {
            return false;
        }
        if (static_cast<int8_t>(t.scalar_type()) != ts.scalar_type) {
            return false;
        }
        if (aligns[i] != ts.align_bucket) return false;
        if (t.dim() != static_cast<int64_t>(ts.ndim)) return false;
        const auto sz = t.sizes();
        const auto st = t.strides();
        for (uint8_t d = 0; d < ts.ndim; ++d) {
            if (sz[d] != ts.expected_size[d] || st[d] != ts.expected_stride[d]) {
                return false;
            }
        }
        const int64_t storage_off = t.storage_offset();
        if (storage_off < 0) return false;
        const auto& storage = t.storage();
        const uint64_t nbytes_u = static_cast<uint64_t>(storage.nbytes());
        const uint64_t off_u = static_cast<uint64_t>(storage_off);
        const uint64_t elem_u = static_cast<uint64_t>(ts.elem_size);
        if (off_u > nbytes_u / elem_u) return false;
        const uint64_t avail_bytes = nbytes_u - off_u * elem_u;
        if (avail_bytes < ts.span_bytes) return false;
        storage_ptrs[i] =
            reinterpret_cast<uint64_t>(storage.data_ptr().get());
    }
    // Standalone matmul/conv: conservatively bail if output overlaps lhs or rhs.
    if (c.kind == TemplateKind::MatmulStandalone ||
        c.kind == TemplateKind::ConvStandalone) {
        const uint64_t out_sp = storage_ptrs[2];
        const uint64_t out_p = ptrs[2];
        const uint64_t out_end = out_p + c.tensors[2].span_bytes;
        for (uint32_t j = 0; j < 2; ++j) {
            if (storage_ptrs[j] == out_sp) {
                const uint64_t jp = ptrs[j];
                const uint64_t j_end = jp + c.tensors[j].span_bytes;
                if (out_p < j_end && jp < out_end) {
                    return false;
                }
            }
        }
    }
    return true;
}

static PyObject* TemplateDispatcher_vectorcall(PyObject* callable,
                                               PyObject* const* args,
                                               size_t nargsf,
                                               PyObject* kwnames) {
    auto* self = reinterpret_cast<TemplateDispatcherObject*>(callable);
    TemplateDispatchImpl* impl = self->impl;

    const Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
    if (!impl || !impl->configured.load(std::memory_order_acquire) ||
        kwnames != nullptr ||
        !impl->has_entries.load(std::memory_order_acquire) ||
        g_tracing_active.load(std::memory_order_acquire) != 0) {
        return call_template_slow(callable, impl, args, nargsf, kwnames);
    }

    const uint64_t cur_epoch =
        template_epoch_atomic(impl->kind).load(std::memory_order_acquire);
    if (impl->cached_epoch.load(std::memory_order_acquire) != cur_epoch) {
        return call_template_slow(callable, impl, args, nargsf, kwnames);
    }

    // 1-3. Pre-submission ATen tensor inspection, epilogue alias signature,
    //      contract lookup, and exact metadata/layout/span/aliasing checks.
    //      Strictly wrapped in try/catch so unsupported tensor representations
    //      (sparse, nested, quantized, meta, etc.) never escape C++ exceptions
    //      into CPython and conservatively delegate pre-submission to Python.
    const at::Tensor* tensors[MAX_BUFS];
    uint64_t ptrs[MAX_BUFS];
    uint64_t spans[MAX_BUFS];
    uint64_t storage_ptrs[MAX_BUFS];
    uint8_t aligns[MAX_BUFS];
    int64_t scalars[MAX_SCALARS];
    int8_t alias[MAX_BUFS];

    const TemplateKind kind = impl->kind;
    std::shared_ptr<TemplateContract> contract;
    TemplateKey matched_key;
    const c10::impl::DeviceGuardImplInterface* guard_impl = nullptr;
    bool pre_submit_ok = true;

    try {
        if (kind == TemplateKind::MatmulStandalone ||
            kind == TemplateKind::ConvStandalone) {
            if (nargs != 3) {
                pre_submit_ok = false;
            } else {
                for (uint32_t i = 0; i < 3; ++i) {
                    const at::Tensor* t = unpack_exact_tensor(args[i]);
                    if (!t || !is_plain_strided_cuda_tensor(*t) ||
                        t->numel() <= 0) {
                        pre_submit_ok = false;
                        break;
                    }
                    tensors[i] = t;
                    const uint64_t p =
                        reinterpret_cast<uint64_t>(t->data_ptr());
                    ptrs[i] = p;
                    aligns[i] = ALIGN_CLASS[p & 15ULL];
                }
            }
        } else if (kind == TemplateKind::MatmulFused) {
            // (lhs, rhs, scalar_values, *epilogue_tensors)
            if (nargs != static_cast<Py_ssize_t>(3 + impl->num_epilogue)) {
                pre_submit_ok = false;
            } else {
                const at::Tensor* lhs = unpack_exact_tensor(args[0]);
                const at::Tensor* rhs = unpack_exact_tensor(args[1]);
                PyObject* sc_obj = args[2];
                if (!lhs || !rhs || !is_plain_strided_cuda_tensor(*lhs) ||
                    !is_plain_strided_cuda_tensor(*rhs) || lhs->numel() <= 0 ||
                    rhs->numel() <= 0 || !PyTuple_CheckExact(sc_obj) ||
                    PyTuple_GET_SIZE(sc_obj) !=
                        static_cast<Py_ssize_t>(impl->num_scalars)) {
                    pre_submit_ok = false;
                } else {
                    tensors[0] = lhs;
                    tensors[1] = rhs;
                    for (uint32_t i = 0; i < impl->num_scalars; ++i) {
                        if (!unpack_exact_int64(PyTuple_GET_ITEM(sc_obj, i),
                                                &scalars[i])) {
                            pre_submit_ok = false;
                            break;
                        }
                    }
                    for (uint32_t ei = 0;
                         ei < impl->num_epilogue && pre_submit_ok; ++ei) {
                        const at::Tensor* et =
                            unpack_exact_tensor(args[3 + ei]);
                        if (!et || !is_plain_strided_cuda_tensor(*et)) {
                            pre_submit_ok = false;
                            break;
                        }
                        tensors[2 + ei] = et;
                    }
                    if (pre_submit_ok) {
                        for (uint32_t i = 0; i < impl->num_tensors; ++i) {
                            const uint64_t p = reinterpret_cast<uint64_t>(
                                tensors[i]->data_ptr());
                            ptrs[i] = p;
                            aligns[i] = ALIGN_CLASS[p & 15ULL];
                        }
                    }
                }
            }
        } else {
            // ConvFused: (lhs, rhs, out_nchw_shape, scalars, *epilogue_tensors)
            if (nargs != static_cast<Py_ssize_t>(4 + impl->num_epilogue)) {
                pre_submit_ok = false;
            } else {
                const at::Tensor* lhs = unpack_exact_tensor(args[0]);
                const at::Tensor* rhs = unpack_exact_tensor(args[1]);
                PyObject* shape_obj = args[2];
                PyObject* sc_obj = args[3];
                const uint32_t user_sc = impl->num_scalars - 4;
                if (!lhs || !rhs || !is_plain_strided_cuda_tensor(*lhs) ||
                    !is_plain_strided_cuda_tensor(*rhs) || lhs->numel() <= 0 ||
                    rhs->numel() <= 0 || !PyTuple_CheckExact(shape_obj) ||
                    PyTuple_GET_SIZE(shape_obj) != 4 ||
                    !PyTuple_CheckExact(sc_obj) ||
                    PyTuple_GET_SIZE(sc_obj) !=
                        static_cast<Py_ssize_t>(user_sc)) {
                    pre_submit_ok = false;
                } else {
                    tensors[0] = lhs;
                    tensors[1] = rhs;
                    for (uint32_t i = 0; i < 4; ++i) {
                        if (!unpack_exact_int64(PyTuple_GET_ITEM(shape_obj, i),
                                                &scalars[i]) ||
                            scalars[i] <= 0) {
                            pre_submit_ok = false;
                            break;
                        }
                    }
                    for (uint32_t i = 0; i < user_sc && pre_submit_ok; ++i) {
                        if (!unpack_exact_int64(PyTuple_GET_ITEM(sc_obj, i),
                                                &scalars[4 + i])) {
                            pre_submit_ok = false;
                            break;
                        }
                    }
                    for (uint32_t ei = 0;
                         ei < impl->num_epilogue && pre_submit_ok; ++ei) {
                        const at::Tensor* et =
                            unpack_exact_tensor(args[4 + ei]);
                        if (!et || !is_plain_strided_cuda_tensor(*et)) {
                            pre_submit_ok = false;
                            break;
                        }
                        tensors[2 + ei] = et;
                    }
                    if (pre_submit_ok) {
                        for (uint32_t i = 0; i < impl->num_tensors; ++i) {
                            const uint64_t p = reinterpret_cast<uint64_t>(
                                tensors[i]->data_ptr());
                            ptrs[i] = p;
                            aligns[i] = ALIGN_CLASS[p & 15ULL];
                        }
                    }
                }
            }
        }

        // 2. Compute exact epilogue alias signature (mirrors _alias_and_align_signature).
        if (pre_submit_ok && impl->num_epilogue > 0) {
            uint64_t ep_spans[MAX_BUFS];
            int8_t ep_dtypes[MAX_BUFS];
            for (uint32_t ei = 0; ei < impl->num_epilogue; ++ei) {
                const at::Tensor& et = *tensors[2 + ei];
                if (!compute_tensor_span_bytes(et, &ep_spans[ei])) {
                    pre_submit_ok = false;
                    break;
                }
                ep_dtypes[ei] = static_cast<int8_t>(et.scalar_type());
                int8_t found = -1;
                for (uint32_t ej = 0; ej < ei; ++ej) {
                    if (ptrs[2 + ej] == ptrs[2 + ei] &&
                        ep_spans[ej] == ep_spans[ei] &&
                        ep_dtypes[ej] == ep_dtypes[ei]) {
                        found = static_cast<int8_t>(ej);
                        break;
                    }
                }
                alias[ei] = found;
            }
        }

        // 3. Single-entry fast lookup or multi-entry TemplateKey lookup.
        if (pre_submit_ok) {
            bool used_single = false;
            {
                std::shared_lock<std::shared_mutex> lock(impl->mu);
                if (impl->has_single && impl->single_entry &&
                    impl->single_entry->cache_epoch == cur_epoch) {
                    contract = impl->single_entry;
                    matched_key = impl->single_key;
                    used_single = true;
                }
            }
            if (used_single) {
                if (!template_contract_matches(*contract, tensors, ptrs, aligns,
                                               scalars, alias, storage_ptrs)) {
                    pre_submit_ok = false;
                }
            } else {
                TemplateKey tkey;
                tkey.n_tensors = impl->num_tensors;
                tkey.n_scalars = impl->num_scalars;
                tkey.n_epilogue = impl->num_epilogue;
                tkey.layout_hash =
                    hash_tensor_layouts(tensors, impl->num_tensors);
                for (uint32_t i = 0; i < impl->num_scalars; ++i) {
                    tkey.scalars[i] = scalars[i];
                }
                for (uint32_t i = 0; i < impl->num_tensors; ++i) {
                    tkey.align[i] = aligns[i];
                }
                for (uint32_t i = 0; i < impl->num_epilogue; ++i) {
                    tkey.alias[i] = alias[i];
                }
                {
                    std::shared_lock<std::shared_mutex> lock(impl->mu);
                    auto it = impl->entries.find(tkey);
                    if (it != impl->entries.end() &&
                        it->second->cache_epoch == cur_epoch) {
                        contract = it->second;
                        matched_key = tkey;
                    }
                }
                if (!contract ||
                    !template_contract_matches(*contract, tensors, ptrs, aligns,
                                               scalars, alias, storage_ptrs)) {
                    pre_submit_ok = false;
                }
            }
        }

        if (pre_submit_ok) {
            for (uint32_t i = 0; i < impl->num_tensors; ++i) {
                spans[i] = contract->tensors[i].span_bytes;
            }
            guard_impl = cuda_guard_impl();
            if (!guard_impl) {
                pre_submit_ok = false;
            }
        }
    } catch (...) {
        pre_submit_ok = false;
    }

    if (!pre_submit_ok) {
        return call_template_slow(callable, impl, args, nargsf, kwnames);
    }

    // 4. Device guard (unconditional restoration, F04), stream, capture check,
    //    and direct Rust prepared matmul/conv launch.

    bool fallback_capturing = false;
    bool stale_handle = false;
    bool bridge_failed = false;
    bool cpp_exception = false;
    std::string err_msg;

    try {
        ScopedDeviceGuard dev_guard(guard_impl, contract->device_index);
        const c10::Device target_dev(
            c10::DeviceType::CUDA,
            static_cast<c10::DeviceIndex>(contract->device_index));
        const c10::Stream stream = guard_impl->getStream(target_dev);
        void* raw_stream = guard_impl->getStreamNativeHandle(stream);

        if (is_cuda_stream_capturing(raw_stream)) {
            fallback_capturing = true;
        } else {
            int rc = 0;
            {
                ScopedAllowThreads allow_threads;
                if (kind == TemplateKind::MatmulStandalone) {
                    rc = contract->bridge_launch_matmul(
                        static_cast<uint32_t>(contract->device_index),
                        reinterpret_cast<uint64_t>(raw_stream),
                        contract->prepared_handle_id, ptrs[0], spans[0],
                        ptrs[1], spans[1], ptrs[2], spans[2], nullptr, nullptr,
                        0, 0, 0, 0, 0);
                } else if (kind == TemplateKind::MatmulFused) {
                    const uint32_t ec = contract->num_epilogue;
                    rc = contract->bridge_launch_matmul(
                        static_cast<uint32_t>(contract->device_index),
                        reinterpret_cast<uint64_t>(raw_stream),
                        contract->prepared_handle_id, ptrs[0], spans[0],
                        ptrs[1], spans[1], 0, 0, ec ? &ptrs[2] : nullptr,
                        ec ? &spans[2] : nullptr, ec, 0, 0, 0, 0);
                } else if (kind == TemplateKind::ConvStandalone) {
                    rc = contract->bridge_launch_conv(
                        static_cast<uint32_t>(contract->device_index),
                        reinterpret_cast<uint64_t>(raw_stream),
                        contract->prepared_handle_id, ptrs[0], spans[0],
                        ptrs[1], spans[1], 0, 0, ptrs[2], spans[2], nullptr,
                        nullptr, 0);
                } else {
                    const uint32_t ec = contract->num_epilogue;
                    rc = contract->bridge_launch_conv(
                        static_cast<uint32_t>(contract->device_index),
                        reinterpret_cast<uint64_t>(raw_stream),
                        contract->prepared_handle_id, ptrs[0], spans[0],
                        ptrs[1], spans[1], 0, 0, 0, 0, ec ? &ptrs[2] : nullptr,
                        ec ? &spans[2] : nullptr, ec);
                }
                if (rc != 0 && rc != STALE_HANDLE_ERROR) {
                    const char* msg = contract->bridge_last_error
                                          ? contract->bridge_last_error()
                                          : nullptr;
                    err_msg =
                        msg ? msg : "prepared template bridge launch failed";
                }
            }

            if (rc == STALE_HANDLE_ERROR) {
                stale_handle = true;
            } else if (rc != 0) {
                bridge_failed = true;
            } else if (contract->record_stream_default) {
                for (uint32_t i = 0; i < impl->num_tensors; ++i) {
                    guard_impl->recordDataPtrOnStream(
                        tensors[i]->storage().data_ptr(), stream);
                }
            }
        }
    } catch (const std::exception& exc) {
        cpp_exception = true;
        err_msg = exc.what();
    } catch (...) {
        cpp_exception = true;
        err_msg = "unknown C++ exception in template fast dispatch";
    }

    if (fallback_capturing) {
        return call_template_slow(callable, impl, args, nargsf, kwnames);
    }
    if (stale_handle) {
        std::shared_ptr<TemplateContract> evicted;
        std::shared_ptr<TemplateContract> old_single;
        {
            std::unique_lock<std::shared_mutex> lock(impl->mu);
            auto it = impl->entries.find(matched_key);
            if (it != impl->entries.end() && it->second == contract) {
                evicted = std::move(it->second);
                impl->entries.erase(it);
                std::erase(impl->order, matched_key);
            }
            if (impl->has_single && impl->single_entry == contract) {
                impl->has_single = false;
                old_single = std::move(impl->single_entry);
            }
            if (impl->entries.empty()) {
                impl->has_entries.store(false, std::memory_order_release);
            } else if (impl->entries.size() == 1) {
                auto only = impl->entries.begin();
                impl->single_key = only->first;
                impl->single_entry = only->second;
                impl->has_single = true;
            }
        }
        return call_template_slow(callable, impl, args, nargsf, kwnames);
    }
    if (cpp_exception) {
        PyErr_SetString(PyExc_RuntimeError, err_msg.c_str());
        return nullptr;
    }
    if (bridge_failed) {
        PyObject* exc_cls = contract->bridge_error_cls
                                ? contract->bridge_error_cls
                                : PyExc_RuntimeError;
        PyErr_SetString(exc_cls, err_msg.c_str());
        return nullptr;
    }

    g_bridge_launch_count.fetch_add(1, std::memory_order_relaxed);
    impl->launch_counter.fetch_add(1, std::memory_order_relaxed);
    Py_RETURN_NONE;
}

static PyObject* TemplateDispatcher_new(PyTypeObject* type, PyObject* args,
                                        PyObject* kwds) {
    auto* self =
        reinterpret_cast<TemplateDispatcherObject*>(type->tp_alloc(type, 0));
    if (!self) return nullptr;
    self->vectorcall = TemplateDispatcher_vectorcall;
    self->impl = new (std::nothrow) TemplateDispatchImpl();
    if (!self->impl) {
        Py_DECREF(self);
        return PyErr_NoMemory();
    }
    return reinterpret_cast<PyObject*>(self);
}

static void TemplateDispatcher_dealloc(PyObject* self_obj) {
    auto* self = reinterpret_cast<TemplateDispatcherObject*>(self_obj);
    delete self->impl;
    self->impl = nullptr;
    Py_TYPE(self_obj)->tp_free(self_obj);
}

static PyObject* TemplateDispatcher_init(PyObject* self_obj, PyObject* args) {
    auto* self = reinterpret_cast<TemplateDispatcherObject*>(self_obj);
    if (!self->impl) {
        PyErr_SetString(PyExc_RuntimeError,
                        "TemplateDispatcher not allocated");
        return nullptr;
    }
    unsigned int kind_u = 0, num_tensors = 0, num_scalars = 0,
                 num_epilogue = 0;
    int device_index = 0;
    if (!PyArg_ParseTuple(args, "IiIII", &kind_u, &device_index, &num_tensors,
                          &num_scalars, &num_epilogue)) {
        return nullptr;
    }
    if (kind_u > 3 || num_tensors < 2 || num_tensors > MAX_BUFS - 1 ||
        num_scalars > MAX_SCALARS || num_epilogue > MAX_BUFS - 1) {
        Py_RETURN_FALSE;
    }
    TemplateKind kind = static_cast<TemplateKind>(kind_u);
    if ((kind == TemplateKind::MatmulStandalone ||
         kind == TemplateKind::ConvStandalone) &&
        (num_tensors != 3 || num_scalars != 0 || num_epilogue != 0)) {
        Py_RETURN_FALSE;
    }
    if ((kind == TemplateKind::MatmulFused ||
         kind == TemplateKind::ConvFused) &&
        num_tensors != 2 + num_epilogue) {
        Py_RETURN_FALSE;
    }
    if (kind == TemplateKind::ConvFused && num_scalars < 4) {
        Py_RETURN_FALSE;
    }

    TemplateDispatchImpl* impl = self->impl;
    std::unique_lock<std::shared_mutex> lock(impl->mu);
    if (impl->configured.load(std::memory_order_relaxed)) {
        Py_RETURN_FALSE;
    }
    impl->kind = kind;
    impl->device_index = device_index;
    impl->num_tensors = num_tensors;
    impl->num_scalars = num_scalars;
    impl->num_epilogue = num_epilogue;
    impl->configured.store(true, std::memory_order_release);
    Py_RETURN_TRUE;
}

static PyObject* TemplateDispatcher_register(PyObject* self_obj,
                                             PyObject* args) {
    auto* self = reinterpret_cast<TemplateDispatcherObject*>(self_obj);
    TemplateDispatchImpl* impl = self->impl;
    if (!impl || !impl->configured.load(std::memory_order_acquire)) {
        Py_RETURN_FALSE;
    }
    unsigned long long expected_epoch = 0, handle_id = 0, launch_fn_ptr = 0,
                       err_fn_ptr = 0;
    PyObject* bridge_err_cls = nullptr;
    PyObject* scalars_obj = nullptr;
    PyObject* tensors_obj = nullptr;
    PyObject* alias_obj = nullptr;
    int record_stream_default = 0;

    if (!PyArg_ParseTuple(args, "KKKKOOOOi", &expected_epoch, &handle_id,
                          &launch_fn_ptr, &err_fn_ptr, &bridge_err_cls,
                          &scalars_obj, &tensors_obj, &alias_obj,
                          &record_stream_default)) {
        return nullptr;
    }
    if (handle_id == 0 || launch_fn_ptr == 0 ||
        !PyExceptionClass_Check(bridge_err_cls)) {
        Py_RETURN_FALSE;
    }

    PyObject* sc_seq = PySequence_Fast(scalars_obj, "scalars");
    PyObject* t_seq = PySequence_Fast(tensors_obj, "tensors");
    PyObject* al_seq = PySequence_Fast(alias_obj, "alias");
    if (!sc_seq || !t_seq || !al_seq) {
        Py_XDECREF(sc_seq);
        Py_XDECREF(t_seq);
        Py_XDECREF(al_seq);
        return nullptr;
    }
    if (PySequence_Fast_GET_SIZE(sc_seq) !=
            static_cast<Py_ssize_t>(impl->num_scalars) ||
        PySequence_Fast_GET_SIZE(t_seq) !=
            static_cast<Py_ssize_t>(impl->num_tensors) ||
        PySequence_Fast_GET_SIZE(al_seq) !=
            static_cast<Py_ssize_t>(impl->num_epilogue)) {
        Py_DECREF(sc_seq);
        Py_DECREF(t_seq);
        Py_DECREF(al_seq);
        Py_RETURN_FALSE;
    }

    auto contract = std::make_shared<TemplateContract>();
    contract->kind = impl->kind;
    contract->cache_epoch = expected_epoch;
    contract->device_index = impl->device_index;
    contract->num_tensors = impl->num_tensors;
    contract->num_scalars = impl->num_scalars;
    contract->num_epilogue = impl->num_epilogue;
    contract->prepared_handle_id = handle_id;
    contract->record_stream_default = (record_stream_default != 0);
    if (impl->kind == TemplateKind::MatmulStandalone ||
        impl->kind == TemplateKind::MatmulFused) {
        contract->bridge_launch_matmul =
            reinterpret_cast<bridge_launch_prepared_matmul_fn>(launch_fn_ptr);
    } else {
        contract->bridge_launch_conv =
            reinterpret_cast<bridge_launch_prepared_conv_fn>(launch_fn_ptr);
    }
    contract->bridge_last_error =
        reinterpret_cast<bridge_last_error_fn>(err_fn_ptr);

    TemplateKey key;
    key.n_tensors = impl->num_tensors;
    key.n_scalars = impl->num_scalars;
    key.n_epilogue = impl->num_epilogue;

    bool ok = true;
    for (uint32_t i = 0; i < impl->num_scalars; ++i) {
        int64_t sv = 0;
        if (!unpack_exact_int64(PySequence_Fast_GET_ITEM(sc_seq, i), &sv)) {
            ok = false;
            break;
        }
        key.scalars[i] = sv;
        contract->expected_scalars[i] = sv;
    }

    const at::Tensor* unpacked[MAX_BUFS];
    if (ok) {
        try {
            for (uint32_t i = 0; i < impl->num_tensors; ++i) {
                const at::Tensor* t =
                    unpack_exact_tensor(PySequence_Fast_GET_ITEM(t_seq, i));
                if (!t || !is_plain_strided_cuda_tensor(*t) ||
                    t->device().index() !=
                        static_cast<c10::DeviceIndex>(impl->device_index) ||
                    t->dim() > static_cast<int64_t>(MAX_DIMS)) {
                    ok = false;
                    break;
                }
                if ((i < 2 || impl->kind == TemplateKind::MatmulStandalone ||
                     impl->kind == TemplateKind::ConvStandalone) &&
                    t->numel() <= 0) {
                    ok = false;
                    break;
                }
                uint64_t sp = 0;
                if (!compute_tensor_span_bytes(*t, &sp)) {
                    ok = false;
                    break;
                }
                const int64_t es = t->element_size();
                if (es <= 0 || es > 255) {
                    ok = false;
                    break;
                }
                unpacked[i] = t;
                const uint64_t ptr = reinterpret_cast<uint64_t>(t->data_ptr());
                const uint8_t ab = ALIGN_CLASS[ptr & 15ULL];
                key.align[i] = ab;
                TemplateTensorSpec& ts = contract->tensors[i];
                ts.scalar_type = static_cast<int8_t>(t->scalar_type());
                ts.elem_size = static_cast<uint8_t>(es);
                ts.ndim = static_cast<uint8_t>(t->dim());
                ts.align_bucket = ab;
                ts.span_bytes = sp;
                const auto sz = t->sizes();
                const auto st = t->strides();
                for (uint8_t d = 0; d < ts.ndim; ++d) {
                    ts.expected_size[d] = sz[d];
                    ts.expected_stride[d] = st[d];
                }
            }
            if (ok) {
                key.layout_hash =
                    hash_tensor_layouts(unpacked, impl->num_tensors);
            }
        } catch (...) {
            ok = false;
        }
    }

    if (ok) {
        for (uint32_t i = 0; i < impl->num_epilogue; ++i) {
            PyObject* item = PySequence_Fast_GET_ITEM(al_seq, i);
            int8_t av = -1;
            if (item != Py_None) {
                long v = PyLong_AsLong(item);
                if (PyErr_Occurred() || v < -1 || v >= static_cast<long>(i)) {
                    PyErr_Clear();
                    ok = false;
                    break;
                }
                av = static_cast<int8_t>(v);
            }
            key.alias[i] = av;
            contract->expected_alias[i] = av;
        }
    }

    Py_DECREF(sc_seq);
    Py_DECREF(t_seq);
    Py_DECREF(al_seq);
    if (!ok) {
        Py_RETURN_FALSE;
    }

    contract->bridge_error_cls = Py_NewRef(bridge_err_cls);

    // Generation-checked publication against process-wide matmul/conv epoch.
    std::unordered_map<TemplateKey, std::shared_ptr<TemplateContract>,
                       TemplateKeyHash>
        cleared_old;
    std::shared_ptr<TemplateContract> evicted_a;
    std::shared_ptr<TemplateContract> evicted_b;
    std::shared_ptr<TemplateContract> old_single;
    bool published = false;
    {
        std::unique_lock<std::shared_mutex> lock(impl->mu);
        const uint64_t live_epoch =
            template_epoch_atomic(impl->kind).load(std::memory_order_acquire);
        if (expected_epoch == live_epoch) {
            if (impl->cached_epoch.load(std::memory_order_relaxed) !=
                expected_epoch) {
                cleared_old.swap(impl->entries);
                impl->order.clear();
                impl->has_single = false;
                old_single = std::move(impl->single_entry);
                impl->cached_epoch.store(expected_epoch,
                                         std::memory_order_release);
            }
            auto existing = impl->entries.find(key);
            if (existing == impl->entries.end()) {
                if (impl->entries.size() >= MAX_FAST_ENTRIES) {
                    while (!impl->order.empty()) {
                        TemplateKey oldest = impl->order.front();
                        impl->order.pop_front();
                        auto oit = impl->entries.find(oldest);
                        if (oit != impl->entries.end()) {
                            evicted_a = std::move(oit->second);
                            impl->entries.erase(oit);
                            break;
                        }
                    }
                }
                impl->order.push_back(key);
                impl->entries.emplace(key, std::move(contract));
            } else {
                evicted_b = std::move(existing->second);
                existing->second = std::move(contract);
            }
            impl->has_entries.store(true, std::memory_order_release);
            if (impl->entries.size() == 1) {
                impl->single_key = key;
                impl->single_entry = impl->entries.find(key)->second;
                impl->has_single = true;
            } else {
                impl->has_single = false;
                if (!old_single) {
                    old_single = std::move(impl->single_entry);
                } else {
                    impl->single_entry.reset();
                }
            }
            published = true;
        }
    }
    if (published) {
        Py_RETURN_TRUE;
    }
    Py_RETURN_FALSE;
}

static PyObject* TemplateDispatcher_stats(PyObject* self_obj,
                                          PyObject* Py_UNUSED(ignored)) {
    auto* self = reinterpret_cast<TemplateDispatcherObject*>(self_obj);
    if (!self->impl) {
        return Py_BuildValue("(KKK)", 0ULL, 0ULL, 0ULL);
    }
    TemplateDispatchImpl* impl = self->impl;
    size_t table_size = 0;
    {
        std::shared_lock<std::shared_mutex> lock(impl->mu);
        const uint64_t live_epoch =
            template_epoch_atomic(impl->kind).load(std::memory_order_acquire);
        if (impl->cached_epoch.load(std::memory_order_acquire) == live_epoch) {
            table_size = impl->entries.size();
        }
    }
    return Py_BuildValue(
        "(KKK)",
        static_cast<unsigned long long>(
            impl->launch_counter.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(
            impl->fallback_count.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(table_size));
}

static PyMethodDef TemplateDispatcher_methods[] = {
    {"_template_init", TemplateDispatcher_init, METH_VARARGS,
     "Configure template fast-dispatch schema (single-init)."},
    {"_template_register", TemplateDispatcher_register, METH_VARARGS,
     "Publish an immutable prepared matmul/conv contract (epoch-checked)."},
    {"_fast_stats", TemplateDispatcher_stats, METH_NOARGS,
     "Return (launch_count, fallback_count, active_table_size)."},
    {nullptr, nullptr, 0, nullptr},
};

PyTypeObject TemplateDispatcherType = []() {
    PyTypeObject t{};
    t.ob_base = PyVarObject_HEAD_INIT(nullptr, 0)
    t.tp_name = "cubecl_torch.runtime._fast_dispatch.TemplateDispatcher";
    t.tp_basicsize = sizeof(TemplateDispatcherObject);
    t.tp_dealloc = TemplateDispatcher_dealloc;
    t.tp_vectorcall_offset = offsetof(TemplateDispatcherObject, vectorcall);
    t.tp_call = PyVectorcall_Call;
    t.tp_flags =
        Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE | Py_TPFLAGS_HAVE_VECTORCALL;
    t.tp_doc =
        "PEP 590 vectorcall base class for warm matmul/conv template dispatch.";
    t.tp_methods = TemplateDispatcher_methods;
    t.tp_new = TemplateDispatcher_new;
    return t;
}();

static PyObject* invalidate_matmul_caches(PyObject* Py_UNUSED(self),
                                          PyObject* Py_UNUSED(ignored)) {
    uint64_t next =
        g_matmul_cache_epoch.fetch_add(1, std::memory_order_acq_rel) + 1;
    return PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(next));
}

static PyObject* invalidate_conv_caches(PyObject* Py_UNUSED(self),
                                        PyObject* Py_UNUSED(ignored)) {
    uint64_t next =
        g_conv_cache_epoch.fetch_add(1, std::memory_order_acq_rel) + 1;
    return PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(next));
}

static PyObject* matmul_cache_epoch(PyObject* Py_UNUSED(self),
                                    PyObject* Py_UNUSED(ignored)) {
    return PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(
        g_matmul_cache_epoch.load(std::memory_order_acquire)));
}

static PyObject* conv_cache_epoch(PyObject* Py_UNUSED(self),
                                  PyObject* Py_UNUSED(ignored)) {
    return PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(
        g_conv_cache_epoch.load(std::memory_order_acquire)));
}

static PyMethodDef module_methods[] = {
    {"scalar_type_code", scalar_type_code, METH_O,
     "Return c10::ScalarType code for an exact torch.Tensor."},
    {"tracing_enter", tracing_enter, METH_NOARGS,
     "Increment global active-tracing counter."},
    {"tracing_exit", tracing_exit, METH_NOARGS,
     "Decrement global active-tracing counter."},
    {"tracing_active", tracing_active, METH_NOARGS,
     "Read global active-tracing counter."},
    {"bridge_launch_count", bridge_launch_count, METH_NOARGS,
     "Read process-wide fast-dispatched bridge launch counter."},
    {"invalidate_matmul_caches", invalidate_matmul_caches, METH_NOARGS,
     "Advance global matmul template cache epoch."},
    {"invalidate_conv_caches", invalidate_conv_caches, METH_NOARGS,
     "Advance global conv template cache epoch."},
    {"matmul_cache_epoch", matmul_cache_epoch, METH_NOARGS,
     "Read global matmul template cache epoch."},
    {"conv_cache_epoch", conv_cache_epoch, METH_NOARGS,
     "Read global conv template cache epoch."},
    {nullptr, nullptr, 0, nullptr},
};

static int fast_dispatch_exec(PyObject* m) {
    if (!g_str_call_slow) {
        g_str_call_slow = PyUnicode_InternFromString("_call_slow");
        if (!g_str_call_slow) return -1;
    }
    if (PyType_Ready(&FastDispatcherType) < 0) return -1;
    if (PyType_Ready(&TemplateDispatcherType) < 0) return -1;
    Py_INCREF(&FastDispatcherType);
    if (PyModule_AddObject(m, "FastDispatcher",
                           reinterpret_cast<PyObject*>(&FastDispatcherType)) <
        0) {
        Py_DECREF(&FastDispatcherType);
        return -1;
    }
    Py_INCREF(&TemplateDispatcherType);
    if (PyModule_AddObject(
            m, "TemplateDispatcher",
            reinterpret_cast<PyObject*>(&TemplateDispatcherType)) < 0) {
        Py_DECREF(&TemplateDispatcherType);
        return -1;
    }
    return 0;
}

static PyModuleDef_Slot fast_dispatch_slots[] = {
    {Py_mod_exec, reinterpret_cast<void*>(fast_dispatch_exec)},
#ifdef Py_MOD_GIL_NOT_USED
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, nullptr},
};

static struct PyModuleDef fast_dispatch_module = {
    PyModuleDef_HEAD_INIT,
    "_fast_dispatch",
    "Free-threaded PEP 590 vectorcall fast-dispatch extension for cubecl_torch.",
    0,
    module_methods,
    fast_dispatch_slots,
    nullptr,
    nullptr,
    nullptr,
};

}  // namespace cubecl_fast

PyMODINIT_FUNC PyInit__fast_dispatch(void) {
    return PyModuleDef_Init(&cubecl_fast::fast_dispatch_module);
}
