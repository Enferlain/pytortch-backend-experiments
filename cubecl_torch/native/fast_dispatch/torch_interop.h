#pragma once

// Isolated PyTorch C++ and CUDA runtime interop for cubecl_torch fast dispatch.
//
// All private PyTorch headers (THPVariable, DeviceGuardImplInterface) and
// dynamic libcuda capture queries live strictly inside this header so future
// PyTorch upgrades or HIP/Metal/XPU backends only touch one adapter.

#include <Python.h>
#include <dlfcn.h>

#include <cstdint>
#include <mutex>

#include <ATen/core/Tensor.h>
#include <c10/core/Device.h>
#include <c10/core/DeviceType.h>
#include <c10/core/Layout.h>
#include <c10/core/ScalarType.h>
#include <c10/core/Stream.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/stable/version.h>

// Pinned PyTorch ABI guard: fail loudly at compile time if PyTorch minor ABI
// moves so THPVariable / DeviceGuardImplInterface assumptions are re-audited.
#if !defined(TORCH_VERSION_MAJOR) || !defined(TORCH_VERSION_MINOR)
#error "Expected PyTorch version macros from torch headers"
#endif
#if TORCH_VERSION_MAJOR != 2 || TORCH_VERSION_MINOR != 14
#error \
    "torch_interop.h is pinned to PyTorch 2.14.x; audit THPVariable and DeviceGuardImplInterface before updating"
#endif

namespace cubecl_fast {

// Unpacks exact torch.Tensor / torch.nn.Parameter objects only. Returns
// nullptr for non-tensors and custom Tensor subclasses so Python handles them.
inline const at::Tensor* unpack_exact_tensor(PyObject* obj) noexcept {
    if (!THPVariable_CheckExact(obj)) {
        return nullptr;
    }
    return &THPVariable_Unpack(obj);
}

// Conservative pre-submission predicate for ordinary dense strided CUDA
// tensors with backing storage. Rejects sparse, nested, quantized, meta/CPU,
// undefined, and lazy conj/neg views before touching data_ptr() or storage().
// Intentionally non-noexcept: callers must invoke inside a try/catch boundary.
inline bool is_plain_strided_cuda_tensor(const at::Tensor& t) {
    return t.defined() && t.device().is_cuda() &&
           t.layout() == c10::kStrided && t.has_storage() && !t.is_nested() &&
           !t.is_quantized() && !t.is_conj() && !t.is_neg();
}

inline const c10::impl::DeviceGuardImplInterface* cuda_guard_impl() {
    return c10::impl::getDeviceGuardImpl(c10::DeviceType::CUDA);
}

// Dynamic cuStreamIsCapturing lookup (zero CUDA toolkit headers required).
using cuStreamIsCapturing_fn = int (*)(void*, int*);

inline cuStreamIsCapturing_fn resolve_stream_is_capturing() noexcept {
    static std::once_flag once;
    static cuStreamIsCapturing_fn fn = nullptr;
    std::call_once(once, []() {
        void* handle = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (handle) {
            fn = reinterpret_cast<cuStreamIsCapturing_fn>(
                dlsym(handle, "cuStreamIsCapturing"));
        }
    });
    return fn;
}

inline bool is_cuda_stream_capturing(void* raw_stream) noexcept {
    auto fn = resolve_stream_is_capturing();
    if (!fn) {
        return true;  // Conservative: bail pre-submission if unavailable.
    }
    int status = 0;
    int rc = fn(raw_stream, &status);
    // CU_STREAM_CAPTURE_STATUS_NONE == 0
    return rc != 0 || status != 0;
}

// Per-thread mask of CUDA device indices whose context has already been bound
// on this thread (mirrors runtime/launch.py _tls_bound_devices()).
inline uint64_t& tls_bound_device_mask() noexcept {
    thread_local uint64_t mask = 0;
    return mask;
}

// RAII device selector that binds the target device context on first use per
// thread and unconditionally restores the calling thread's previous CUDA device
// on success, execution failure, and pre-submission fallback.
struct ScopedDeviceGuard {
    const c10::impl::DeviceGuardImplInterface* impl;
    c10::Device prev;
    bool switched;

    ScopedDeviceGuard(const c10::impl::DeviceGuardImplInterface* guard_impl,
                      int32_t target_dev)
        : impl(guard_impl), prev(guard_impl->getDevice()), switched(false) {
        const auto target_idx = static_cast<c10::DeviceIndex>(target_dev);
        uint64_t& mask = tls_bound_device_mask();
        const bool already_bound =
            (target_dev >= 0 && target_dev < 64) &&
            ((mask & (1ULL << static_cast<unsigned>(target_dev))) != 0);
        if (prev.index() != target_idx || !already_bound) {
            impl->setDevice(c10::Device(c10::DeviceType::CUDA, target_idx));
            if (target_dev >= 0 && target_dev < 64) {
                mask |= (1ULL << static_cast<unsigned>(target_dev));
            }
            switched = (prev.index() != target_idx);
        }
    }

    ~ScopedDeviceGuard() noexcept {
        if (switched) {
            impl->uncheckedSetDevice(prev);
        }
    }

    ScopedDeviceGuard(const ScopedDeviceGuard&) = delete;
    ScopedDeviceGuard& operator=(const ScopedDeviceGuard&) = delete;
};

}  // namespace cubecl_fast
