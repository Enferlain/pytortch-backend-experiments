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

using stage5_launch_fn = int (*)(void* handle, const uint64_t* pointers,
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

using bridge_last_error_fn = const char* (*)();

// Global process-wide tracing scope counter. Zero when no thread has tracing
// enabled; non-zero forces pre-submission fallback so Python records exact
// ContextVar-scoped trace events.
static std::atomic<int32_t> g_tracing_active{0};

// Process-wide count of successful fast-dispatched CubeK bridge launches so
// bridge.launch_count() stays exact across Python and native paths.
static std::atomic<uint64_t> g_bridge_launch_count{0};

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
    stage5_launch_fn stage5_launch = nullptr;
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
                                  const TensorContract& tc) noexcept {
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

    // 2. Unpack exact torch.Tensor / Parameter arguments and extract alignment.
    const at::Tensor* tensors[MAX_BUFS];
    uint64_t ptrs[MAX_BUFS];
    uint64_t storage_ptrs[MAX_BUFS];
    uint64_t spans[MAX_BUFS];
    uint64_t avail_arr[MAX_BUFS];
    uint8_t aligns[MAX_BUFS];

    for (uint32_t i = 0; i < impl->num_tensors; ++i) {
        const at::Tensor* t = unpack_exact_tensor(args[1 + i]);
        if (!t) {
            return call_slow(callable, impl, args, nargsf, kwnames);
        }
        tensors[i] = t;
        const uint64_t ptr = reinterpret_cast<uint64_t>(t->data_ptr());
        ptrs[i] = ptr;
        aligns[i] = ALIGN_CLASS[ptr & 15ULL];
    }

    // 3. Generation-checked lookup of immutable resolved contract (F02).
    const bool try_bridged =
        impl->has_bridged_entries.load(std::memory_order_acquire);
    const bool try_native =
        impl->has_native_entries.load(std::memory_order_acquire);

    DispatchKey matched_key;
    const uint64_t cur_ver = impl->version.load(std::memory_order_acquire);
    std::shared_ptr<ResolvedContract> contract;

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
    if (!contract) {
        return call_slow(callable, impl, args, nargsf, kwnames);
    }
    if (contract->target_bypass_counter &&
        contract->target_bypass_counter->load(std::memory_order_acquire) != 0) {
        return call_slow(callable, impl, args, nargsf, kwnames);
    }

    // 4. Full per-invocation tensor metadata, layout, overflow-safe byte-span,
    //    numel, and alignment validation. Any mismatch bails pre-submission so
    //    Python raises the exact formatted LaunchContractError / ValueError.
    for (uint32_t i = 0; i < impl->num_tensors; ++i) {
        const at::Tensor& t = *tensors[i];
        const TensorContract& tc = contract->tensors[i];

        if (!t.device().is_cuda() ||
            t.device().index() !=
                static_cast<c10::DeviceIndex>(contract->device_index)) {
            return call_slow(callable, impl, args, nargsf, kwnames);
        }
        if (static_cast<int8_t>(t.scalar_type()) != tc.scalar_type) {
            return call_slow(callable, impl, args, nargsf, kwnames);
        }
        if (!layout_matches(t, tc)) {
            return call_slow(callable, impl, args, nargsf, kwnames);
        }
        if (tc.expected_numel >= 0 && t.numel() != tc.expected_numel) {
            return call_slow(callable, impl, args, nargsf, kwnames);
        }
        const int64_t storage_off = t.storage_offset();
        if (storage_off < 0) {
            return call_slow(callable, impl, args, nargsf, kwnames);
        }
        const auto& storage = t.storage();
        const uint64_t nbytes_u = static_cast<uint64_t>(storage.nbytes());
        const uint64_t off_u = static_cast<uint64_t>(storage_off);
        const uint64_t elem_u = static_cast<uint64_t>(tc.elem_size);
        if (off_u > nbytes_u / elem_u) {
            return call_slow(callable, impl, args, nargsf, kwnames);
        }
        const uint64_t avail_bytes = nbytes_u - off_u * elem_u;
        if (avail_bytes < tc.span_bytes) {
            return call_slow(callable, impl, args, nargsf, kwnames);
        }
        if (tc.min_avail_elems >= 0 &&
            (avail_bytes / elem_u) <
                static_cast<uint64_t>(tc.min_avail_elems)) {
            return call_slow(callable, impl, args, nargsf, kwnames);
        }
        if (tc.required_alignment > 1 &&
            (ptrs[i] % static_cast<uint64_t>(tc.required_alignment)) != 0) {
            return call_slow(callable, impl, args, nargsf, kwnames);
        }
        storage_ptrs[i] =
            reinterpret_cast<uint64_t>(storage.data_ptr().get());
        spans[i] = tc.span_bytes;
        avail_arr[i] = avail_bytes;
    }

    // 5. Unified aliasing check (when logical_n > 0).
    if (contract->logical_n > 0 && contract->num_outputs > 0) {
        for (uint32_t oi = 0; oi < contract->num_outputs; ++oi) {
            const uint32_t out_idx = contract->output_indices[oi];
            const uint64_t out_sptr = storage_ptrs[out_idx];
            const uint64_t out_ptr = ptrs[out_idx];
            const uint64_t out_span = spans[out_idx];
            for (uint32_t j = 0; j < impl->num_tensors; ++j) {
                if (j == out_idx) continue;
                if (storage_ptrs[j] != out_sptr) continue;
                if (!contract->tensors[j].is_output) {
                    return call_slow(callable, impl, args, nargsf, kwnames);
                }
                if (j > out_idx && out_span > 0 && spans[j] > 0) {
                    const uint64_t out_end = out_ptr + out_span;
                    const uint64_t j_end = ptrs[j] + spans[j];
                    if (out_ptr < j_end && ptrs[j] < out_end) {
                        return call_slow(callable, impl, args, nargsf, kwnames);
                    }
                }
            }
        }
    }

    // 6. Device selection (unconditionally restored on success, error, and
    //    fallback via ScopedDeviceGuard, F04), stream lookup, and capture guard.
    const auto* guard_impl = cuda_guard_impl();
    if (!guard_impl) {
        return call_slow(callable, impl, args, nargsf, kwnames);
    }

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
            int rc = contract->stage5_launch(
                contract->native_handle, ptrs, impl->num_tensors + 1,
                contract->grid, contract->block, contract->shared, 1,
                raw_stream, err_buf, sizeof(err_buf));
            if (rc != 0) {
                native_failed = true;
            }
        } else {
            const int64_t* sc_ptr =
                (contract->pass_scalars && impl->num_scalars > 0) ? packed
                                                                  : nullptr;
            const uint32_t sc_cnt =
                contract->pass_scalars ? impl->num_scalars : 0;
            int rc = 0;
            if (contract->kind == ContractKind::BridgedReduce) {
                uint64_t l_ptrs[MAX_BUFS];
                const uint32_t l_cnt = contract->launch_buf_count;
                for (uint32_t i = 0; i < l_cnt; ++i) {
                    l_ptrs[i] = ptrs[contract->launch_buf_indices[i]];
                }
                rc = contract->bridge_launch_prepared(
                    static_cast<uint32_t>(contract->device_index),
                    reinterpret_cast<uint64_t>(raw_stream),
                    contract->prepared_handle_id, l_ptrs,
                    contract->launch_spans, l_cnt, sc_ptr, sc_cnt, 0, 0, 0, 0,
                    0, 0);
            } else if (contract->kind == ContractKind::BridgedScan) {
                rc = contract->bridge_launch_prepared_scan(
                    static_cast<uint32_t>(contract->device_index),
                    reinterpret_cast<uint64_t>(raw_stream),
                    contract->prepared_handle_id, ptrs, avail_arr,
                    impl->num_tensors, sc_ptr, sc_cnt, contract->outer_numel,
                    contract->axis_extent, 0, 0);
            } else {
                rc = contract->bridge_launch_prepared_sort(
                    static_cast<uint32_t>(contract->device_index),
                    reinterpret_cast<uint64_t>(raw_stream),
                    contract->prepared_handle_id, ptrs, avail_arr,
                    impl->num_tensors, sc_ptr, sc_cnt, contract->outer_numel,
                    contract->axis_extent);
            }
            if (rc == STALE_HANDLE_ERROR) {
                // Guaranteed pre-enqueue by Rust prepared table lookup: zero
                // user-operation kernel submitted.
                stale_handle = true;
            } else if (rc != 0) {
                bridge_failed = true;
                const char* msg = contract->bridge_last_error
                                      ? contract->bridge_last_error()
                                      : nullptr;
                err_msg = msg ? msg : "prepared bridge launch failed";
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
                        err_buf[0] ? err_buf : "stage5_launch failed");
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
    unsigned long long native_handle = 0, stage5_fn_ptr = 0, grid = 0;
    unsigned int bx = 1, by = 1, bz = 1, shared = 0;
    PyObject* meta_tensor_obj = nullptr;
    int record_stream_default = 0;
    int count_selection_hit = 0;
    PyObject* target_kernel_obj = nullptr;

    if (!PyArg_ParseTuple(args, "KKKOOOKKK(III)IOiiO", &expected_version,
                          &winner_id, &logical_n, &key_vals_obj, &align_key_obj,
                          &tensor_specs_obj, &native_handle, &stage5_fn_ptr,
                          &grid, &bx, &by, &bz, &shared, &meta_tensor_obj,
                          &record_stream_default, &count_selection_hit,
                          &target_kernel_obj)) {
        return nullptr;
    }
    if (stage5_fn_ptr == 0) {
        Py_RETURN_FALSE;
    }
    const at::Tensor* meta_t = unpack_exact_tensor(meta_tensor_obj);
    if (!meta_t || !meta_t->device().is_cuda() ||
        meta_t->device().index() !=
            static_cast<c10::DeviceIndex>(impl->device_index)) {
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
    contract->stage5_launch = reinterpret_cast<stage5_launch_fn>(stage5_fn_ptr);
    contract->grid = grid;
    contract->block[0] = bx;
    contract->block[1] = by;
    contract->block[2] = bz;
    contract->shared = shared;
    contract->meta_tensor_obj = Py_NewRef(meta_tensor_obj);
    contract->meta_tensor = meta_t;
    contract->meta_data_ptr = reinterpret_cast<uint64_t>(meta_t->data_ptr());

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
    return PyLong_FromLong(static_cast<long>(t->scalar_type()));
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
    {nullptr, nullptr, 0, nullptr},
};

static int fast_dispatch_exec(PyObject* m) {
    if (!g_str_call_slow) {
        g_str_call_slow = PyUnicode_InternFromString("_call_slow");
        if (!g_str_call_slow) return -1;
    }
    if (PyType_Ready(&FastDispatcherType) < 0) return -1;
    Py_INCREF(&FastDispatcherType);
    if (PyModule_AddObject(m, "FastDispatcher",
                           reinterpret_cast<PyObject*>(&FastDispatcherType)) <
        0) {
        Py_DECREF(&FastDispatcherType);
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
