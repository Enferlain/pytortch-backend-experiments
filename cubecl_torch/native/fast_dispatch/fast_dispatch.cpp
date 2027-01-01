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

// Exact 5-class pointer alignment lookup table indexed by (ptr & 15):
// identical to `16 if not ptr else min(16, ptr & -ptr)` for all ptr >= 0.
static constexpr uint8_t ALIGN_CLASS[16] = {
    16, 1, 2, 1, 4, 1, 2, 1, 8, 1, 2, 1, 4, 1, 2, 1};

using stage5_launch_fn = int (*)(void* handle, const uint64_t* pointers,
                                 size_t count, uint64_t grid,
                                 const unsigned* block, unsigned shared,
                                 unsigned repeat, void* stream, char* error,
                                 size_t cap);

// Global process-wide tracing scope counter. Zero when no thread has tracing
// enabled; non-zero forces pre-submission fallback so Python records exact
// ContextVar-scoped trace events.
static std::atomic<int32_t> g_tracing_active{0};

// Interned "_call_slow" method name for zero-cycle fallback dispatch.
static PyObject* g_str_call_slow = nullptr;

// Forward declaration for exact PyObject_TypeCheck validation.
extern PyTypeObject FastDispatcherType;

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

// Immutable resolved native PTX execution contract.
// Holds ZERO references to caller-owned tensors, AutotunedKernel,
// CompiledKernel, or LoadedKernel — only a leaf uint64 internal metadata
// tensor (acyclic) and optional shared atomic counters.
struct ResolvedNativeContract {
    uint64_t version = 0;
    uint64_t winner_id = 0;
    int32_t device_index = 0;
    uint32_t num_tensors = 0;
    uint32_t num_scalars = 0;
    uint64_t logical_n = 0;
    bool record_stream_default = false;
    bool count_selection_hit = false;

    TensorContract tensors[MAX_BUFS];
    uint32_t output_indices[MAX_BUFS] = {};
    uint32_t num_outputs = 0;

    void* native_handle = nullptr;
    stage5_launch_fn stage5_launch = nullptr;
    uint64_t grid = 0;
    unsigned block[3] = {1, 1, 1};
    unsigned shared = 0;

    // Owned ref strictly to internally owned immutable metadata tensor (leaf
    // 1D uint64 tensor, cannot form a Python reference cycle).
    PyObject* meta_tensor_obj = nullptr;
    const at::Tensor* meta_tensor = nullptr;
    uint64_t meta_data_ptr = 0;

    // Optional target LoadedKernel atomic counters so direct AutotunedKernel
    // fast launches keep LoadedKernel.launch_count exact and immediately
    // observe external launch_check or prepared() bypasses on the inner kernel.
    std::shared_ptr<std::atomic<uint64_t>> target_launch_counter;
    std::shared_ptr<std::atomic<int32_t>> target_bypass_counter;

    ~ResolvedNativeContract() { Py_XDECREF(meta_tensor_obj); }
};

// Canonical key covering the full dependency set of layout, extent, span,
// write-confinement, info-scalar, and legality proofs (F01): every scalar is
// compared by exact canonical packed int64_t bit pattern (distinguishing +0.0
// vs -0.0 and NaN payloads).
struct DispatchKey {
    uint32_t n_key_scalars = 0;
    uint32_t n_bufs = 0;
    int64_t key_scalars[MAX_SCALARS] = {};
    uint8_t align[MAX_BUFS] = {};

    bool operator==(const DispatchKey& o) const noexcept {
        if (n_key_scalars != o.n_key_scalars || n_bufs != o.n_bufs) {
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
        mix(k.n_key_scalars);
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
    // validation.pack_scalars enforces -I64_LIMIT <= iv <= I64_LIMIT where
    // I64_LIMIT = (1 << 63) - 1, rejecting INT64_MIN (-2^63).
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
    bool is_float[MAX_SCALARS] = {};
    bool is_positive[MAX_SCALARS] = {};
    std::atomic<bool> configured{false};

    std::atomic<uint64_t> version{0};
    std::shared_ptr<std::atomic<int32_t>> bypass_counter =
        std::make_shared<std::atomic<int32_t>>(0);
    std::atomic<bool> has_entries{false};
    std::atomic<uint64_t> last_winner_id{0};
    std::atomic<uint64_t> selection_hits{0};
    std::atomic<uint64_t> fallback_count{0};
    std::shared_ptr<std::atomic<uint64_t>> launch_counter =
        std::make_shared<std::atomic<uint64_t>>(0);

    mutable std::shared_mutex mu;
    std::unordered_map<DispatchKey, std::shared_ptr<ResolvedNativeContract>,
                       DispatchKeyHash>
        entries;
    std::deque<DispatchKey> order;
    std::shared_ptr<ResolvedNativeContract> single_entry;
    DispatchKey single_key;
    bool has_single = false;
};

// Strictly standard-layout C PyObject so offsetof(..., vectorcall) is valid
// and subclasses (LoadedKernel, AutotunedKernel) inherit PEP 590 vectorcall
// directly without any fallback_callable reference cycle.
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

    // Fast stack allocation for common call arities; heap fallback if huge.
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

    // Fast pre-submission gates: unconfigured, kwargs present, empty table,
    // tracing active, per-instance bypass active (prepared()/batch(), custom
    // launch_check, or diagnostic policy), or wrong positional arg count.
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

    // 2. Unpack exact torch.Tensor / Parameter arguments and assemble key.
    const at::Tensor* tensors[MAX_BUFS];
    uint64_t ptrs[MAX_BUFS];
    uint64_t storage_ptrs[MAX_BUFS];
    uint64_t spans[MAX_BUFS];

    DispatchKey key;
    key.n_key_scalars = impl->num_key_slots;
    key.n_bufs = impl->num_tensors;
    for (uint32_t i = 0; i < impl->num_key_slots; ++i) {
        key.key_scalars[i] = packed[impl->key_slots[i]];
    }
    for (uint32_t i = 0; i < impl->num_tensors; ++i) {
        const at::Tensor* t = unpack_exact_tensor(args[1 + i]);
        if (!t) {
            return call_slow(callable, impl, args, nargsf, kwnames);
        }
        tensors[i] = t;
        const uint64_t ptr = reinterpret_cast<uint64_t>(t->data_ptr());
        ptrs[i] = ptr;
        key.align[i] = ALIGN_CLASS[ptr & 15ULL];
    }

    // 3. Generation-checked lookup of immutable resolved contract (F02).
    const uint64_t cur_ver = impl->version.load(std::memory_order_acquire);
    std::shared_ptr<ResolvedNativeContract> contract;
    {
        std::shared_lock<std::shared_mutex> lock(impl->mu);
        if (impl->has_single && impl->single_key == key &&
            impl->single_entry->version == cur_ver) {
            contract = impl->single_entry;
        } else {
            auto it = impl->entries.find(key);
            if (it != impl->entries.end() && it->second->version == cur_ver) {
                contract = it->second;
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
    //    Python raises the exact formatted LaunchContractError.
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
                    // Output shares storage with an input -> bail pre-submit.
                    return call_slow(callable, impl, args, nargsf, kwnames);
                }
                if (j > out_idx && out_span > 0 && spans[j] > 0) {
                    const uint64_t out_end = out_ptr + out_span;
                    const uint64_t j_end = ptrs[j] + spans[j];
                    if (out_ptr < j_end && ptrs[j] < out_end) {
                        // Overlapping 1D bbox: bail pre-submission so Python
                        // runs the periodic strided-view proof or rejects.
                        return call_slow(callable, impl, args, nargsf, kwnames);
                    }
                }
            }
        }
    }

    // 6. Device selection (unconditionally restored on success, error, and
    //    capture fallback via ScopedDeviceGuard, F04), stream lookup, and
    //    capture guard. Wrapped in try/catch so c10::Error never terminates.
    const auto* guard_impl = cuda_guard_impl();
    if (!guard_impl) {
        return call_slow(callable, impl, args, nargsf, kwnames);
    }

    bool fallback_capturing = false;
    bool launch_failed = false;
    bool cpp_exception = false;
    std::string cpp_err_msg;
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
        } else {
            // 7. Submit kernel (point of no return: never retry through Python
            //    if stage5_launch returns an execution error).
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
                launch_failed = true;
            }
        }
    } catch (const std::exception& exc) {
        cpp_exception = true;
        cpp_err_msg = exc.what();
    } catch (...) {
        cpp_exception = true;
        cpp_err_msg = "unknown C++ exception in fast dispatch";
    }

    if (fallback_capturing) {
        return call_slow(callable, impl, args, nargsf, kwnames);
    }
    if (cpp_exception) {
        PyErr_SetString(PyExc_RuntimeError, cpp_err_msg.c_str());
        return nullptr;
    }
    if (launch_failed) {
        PyErr_SetString(PyExc_RuntimeError,
                        err_buf[0] ? err_buf : "stage5_launch failed");
        return nullptr;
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

    return Py_NewRef(args[impl->num_tensors]);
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
    if (!PyArg_ParseTuple(args, "iIIOOO", &device_index, &num_tensors,
                          &num_scalars, &key_slots_obj, &is_float_obj,
                          &is_positive_obj)) {
        return nullptr;
    }
    if (num_tensors == 0 || num_tensors > MAX_BUFS - 1 ||
        num_scalars > MAX_SCALARS) {
        Py_RETURN_FALSE;  // Conservatively stay on Python path (F01).
    }
    PyObject* ks_seq = PySequence_Fast(key_slots_obj, "key_slots");
    PyObject* fl_seq = PySequence_Fast(is_float_obj, "is_float");
    PyObject* pos_seq = PySequence_Fast(is_positive_obj, "is_positive");
    if (!ks_seq || !fl_seq || !pos_seq) {
        Py_XDECREF(ks_seq);
        Py_XDECREF(fl_seq);
        Py_XDECREF(pos_seq);
        return nullptr;
    }
    const Py_ssize_t nk = PySequence_Fast_GET_SIZE(ks_seq);
    if (nk > static_cast<Py_ssize_t>(MAX_SCALARS) ||
        PySequence_Fast_GET_SIZE(fl_seq) !=
            static_cast<Py_ssize_t>(num_scalars) ||
        PySequence_Fast_GET_SIZE(pos_seq) !=
            static_cast<Py_ssize_t>(num_scalars)) {
        Py_DECREF(ks_seq);
        Py_DECREF(fl_seq);
        Py_DECREF(pos_seq);
        Py_RETURN_FALSE;
    }

    uint32_t parsed_slots[MAX_SCALARS] = {};
    bool parsed_float[MAX_SCALARS] = {};
    bool parsed_pos[MAX_SCALARS] = {};
    for (Py_ssize_t i = 0; i < nk; ++i) {
        unsigned long slot =
            PyLong_AsUnsignedLong(PySequence_Fast_GET_ITEM(ks_seq, i));
        if (PyErr_Occurred() || slot >= num_scalars) {
            PyErr_Clear();
            Py_DECREF(ks_seq);
            Py_DECREF(fl_seq);
            Py_DECREF(pos_seq);
            Py_RETURN_FALSE;
        }
        parsed_slots[i] = static_cast<uint32_t>(slot);
    }
    for (uint32_t i = 0; i < num_scalars; ++i) {
        int fl = PyObject_IsTrue(PySequence_Fast_GET_ITEM(fl_seq, i));
        int ps = PyObject_IsTrue(PySequence_Fast_GET_ITEM(pos_seq, i));
        if (fl < 0 || ps < 0) {
            Py_DECREF(ks_seq);
            Py_DECREF(fl_seq);
            Py_DECREF(pos_seq);
            return nullptr;
        }
        parsed_float[i] = (fl == 1);
        parsed_pos[i] = (ps == 1);
    }
    Py_DECREF(ks_seq);
    Py_DECREF(fl_seq);
    Py_DECREF(pos_seq);

    DispatchImpl* impl = self->impl;
    std::unique_lock<std::shared_mutex> lock(impl->mu);
    if (impl->configured.load(std::memory_order_relaxed)) {
        Py_RETURN_FALSE;  // Single-init invariant; never race with readers.
    }
    impl->device_index = device_index;
    impl->num_tensors = num_tensors;
    impl->num_scalars = num_scalars;
    impl->num_key_slots = static_cast<uint32_t>(nk);
    for (Py_ssize_t i = 0; i < nk; ++i) {
        impl->key_slots[i] = parsed_slots[i];
    }
    for (uint32_t i = 0; i < num_scalars; ++i) {
        impl->is_float[i] = parsed_float[i];
        impl->is_positive[i] = parsed_pos[i];
    }
    impl->configured.store(true, std::memory_order_release);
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

    PyObject* kv = PySequence_Fast(key_vals_obj, "key_vals");
    PyObject* ak = PySequence_Fast(align_key_obj, "align_key");
    PyObject* ts = PySequence_Fast(tensor_specs_obj, "tensor_specs");
    if (!kv || !ak || !ts) {
        Py_XDECREF(kv);
        Py_XDECREF(ak);
        Py_XDECREF(ts);
        return nullptr;
    }
    if (PySequence_Fast_GET_SIZE(kv) !=
            static_cast<Py_ssize_t>(impl->num_key_slots) ||
        PySequence_Fast_GET_SIZE(ak) !=
            static_cast<Py_ssize_t>(impl->num_tensors) ||
        PySequence_Fast_GET_SIZE(ts) !=
            static_cast<Py_ssize_t>(impl->num_tensors)) {
        Py_DECREF(kv);
        Py_DECREF(ak);
        Py_DECREF(ts);
        Py_RETURN_FALSE;
    }

    auto contract = std::make_shared<ResolvedNativeContract>();
    DispatchKey key;
    key.n_key_scalars = impl->num_key_slots;
    key.n_bufs = impl->num_tensors;
    for (uint32_t i = 0; i < impl->num_key_slots; ++i) {
        key.key_scalars[i] =
            PyLong_AsLongLong(PySequence_Fast_GET_ITEM(kv, i));
        if (PyErr_Occurred()) {
            Py_DECREF(kv);
            Py_DECREF(ak);
            Py_DECREF(ts);
            return nullptr;
        }
    }
    for (uint32_t i = 0; i < impl->num_tensors; ++i) {
        unsigned long a =
            PyLong_AsUnsignedLong(PySequence_Fast_GET_ITEM(ak, i));
        if (PyErr_Occurred()) {
            Py_DECREF(kv);
            Py_DECREF(ak);
            Py_DECREF(ts);
            return nullptr;
        }
        if (a > 255) {
            Py_DECREF(kv);
            Py_DECREF(ak);
            Py_DECREF(ts);
            Py_RETURN_FALSE;
        }
        key.align[i] = static_cast<uint8_t>(a);
    }

    contract->version = expected_version;
    contract->winner_id = winner_id;
    contract->device_index = impl->device_index;
    contract->num_tensors = impl->num_tensors;
    contract->num_scalars = impl->num_scalars;
    contract->logical_n = logical_n;
    contract->record_stream_default = (record_stream_default != 0);
    contract->count_selection_hit = (count_selection_hit != 0);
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

    if (target_kernel_obj != Py_None) {
        if (!PyObject_TypeCheck(target_kernel_obj, &FastDispatcherType)) {
            Py_DECREF(kv);
            Py_DECREF(ak);
            Py_DECREF(ts);
            Py_RETURN_FALSE;
        }
        auto* tgt =
            reinterpret_cast<FastDispatcherObject*>(target_kernel_obj);
        if (tgt->impl) {
            contract->target_launch_counter = tgt->impl->launch_counter;
            contract->target_bypass_counter = tgt->impl->bypass_counter;
        }
    }

    bool ok = true;
    contract->num_outputs = 0;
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
            ok = false;
            break;
        }
        if (elem_sz <= 0 || elem_sz > 255 || req_al < 0 || req_al > 255) {
            ok = false;
            break;
        }
        PyObject* sz_seq = PySequence_Fast(sz_obj, "sizes");
        PyObject* str_seq = PySequence_Fast(str_obj, "strides");
        if (!sz_seq || !str_seq) {
            Py_XDECREF(sz_seq);
            Py_XDECREF(str_seq);
            ok = false;
            break;
        }
        const Py_ssize_t nd = PySequence_Fast_GET_SIZE(sz_seq);
        if (nd > static_cast<Py_ssize_t>(MAX_DIMS) ||
            PySequence_Fast_GET_SIZE(str_seq) != nd) {
            Py_DECREF(sz_seq);
            Py_DECREF(str_seq);
            ok = false;
            break;
        }
        TensorContract& tc = contract->tensors[i];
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
                ok = false;
                break;
            }
            tc.expected_stride[d] =
                PyLong_AsLongLong(PySequence_Fast_GET_ITEM(str_seq, d));
            if (PyErr_Occurred()) {
                ok = false;
                break;
            }
        }
        Py_DECREF(sz_seq);
        Py_DECREF(str_seq);
        if (!ok) break;
        if (tc.is_output) {
            contract->output_indices[contract->num_outputs++] = i;
        }
    }
    Py_DECREF(kv);
    Py_DECREF(ak);
    Py_DECREF(ts);
    if (!ok) {
        if (PyErr_Occurred()) return nullptr;
        Py_RETURN_FALSE;
    }

    // Generation-checked publication strictly under unique lock (F02).
    // Defer destruction of any evicted/replaced contract until after unlock so
    // Py_XDECREF(meta_tensor_obj) never executes while holding impl->mu.
    std::shared_ptr<ResolvedNativeContract> evicted_a;
    std::shared_ptr<ResolvedNativeContract> evicted_b;
    std::shared_ptr<ResolvedNativeContract> old_single;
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

static PyObject* FastDispatcher_invalidate(PyObject* self_obj, PyObject* args) {
    auto* self = reinterpret_cast<FastDispatcherObject*>(self_obj);
    unsigned long long new_version = 0;
    if (!PyArg_ParseTuple(args, "K", &new_version)) return nullptr;
    DispatchImpl* impl = self->impl;
    if (impl) {
        std::unordered_map<DispatchKey, std::shared_ptr<ResolvedNativeContract>,
                           DispatchKeyHash>
            old_entries;
        std::shared_ptr<ResolvedNativeContract> old_single;
        {
            std::unique_lock<std::shared_mutex> lock(impl->mu);
            impl->version.store(new_version, std::memory_order_release);
            old_entries.swap(impl->entries);
            impl->order.clear();
            impl->has_entries.store(false, std::memory_order_release);
            impl->has_single = false;
            old_single = std::move(impl->single_entry);
            impl->last_winner_id.store(0, std::memory_order_release);
        }
        // old_entries and old_single destruct (calling Py_XDECREF) outside lock.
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
