/* Reusable CUDA Driver launcher. This file contains no device kernel. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdatomic.h>

static _Atomic uint64_t launcher_calls = 0, kernel_launches = 0;
static _Atomic uint64_t reduction_launches = 0, reduction_shared_bytes = 0;
static _Atomic uint64_t stage4_launches = 0, stage4_five_read_launches = 0;
uint64_t stage4_kernel_launches(void) { return atomic_load(&stage4_launches); }
uint64_t stage4_five_input_launches(void) { return atomic_load(&stage4_five_read_launches); }
uint64_t stage0_launcher_calls(void) { return atomic_load(&launcher_calls); }
uint64_t stage0_kernel_launches(void) { return atomic_load(&kernel_launches); }
uint64_t stage3_kernel_launches(void) { return atomic_load(&reduction_launches); }
uint64_t stage3_total_shared_bytes(void) { return atomic_load(&reduction_shared_bytes); }

typedef struct {
    void *library, *module, *function, *context;
    int device;
    int (*get_context)(void **);
    int (*get_device)(int *);
    int (*launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                  unsigned, void *, void **, void **);
    int (*error_string)(int, const char **);
} Kernel;

static int fail(Kernel *k, int code, const char *where, char *error, size_t cap) {
    const char *detail = "CUDA driver failure";
    if (k && k->error_string) k->error_string(code, &detail);
    if (!detail) detail = "unrecognized CUDA error";
    snprintf(error, cap, "%s: %d (%s)", where, code, detail);
    return code ? code : -1;
}

/* Caller must have initialized PyTorch CUDA and selected the intended device. */
int stage0_load(const char *ptx, const char *entry, void **result, char *error, size_t cap) {
    Kernel *k = calloc(1, sizeof(*k));
    if (!k) { snprintf(error, cap, "allocation failed"); return -1; }
    k->library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!k->library) { snprintf(error, cap, "%s", dlerror()); free(k); return -1; }
#define RESOLVE(dst, name) do { *(void **)(&(dst)) = dlsym(k->library, name); \
    if (!(dst)) { snprintf(error, cap, "missing %s", name); dlclose(k->library); free(k); return -1; } } while (0)
    int (*load)(void **, const void *);
    int (*get_function)(void **, void *, const char *);
    int (*unload)(void *);
    RESOLVE(k->get_context, "cuCtxGetCurrent");
    RESOLVE(k->get_device, "cuCtxGetDevice");
    RESOLVE(k->launch, "cuLaunchKernel");
    RESOLVE(k->error_string, "cuGetErrorString");
    RESOLVE(load, "cuModuleLoadData");
    RESOLVE(get_function, "cuModuleGetFunction");
    RESOLVE(unload, "cuModuleUnload");
    int rc = k->get_context(&k->context);
    if (!rc && !k->context) { snprintf(error, cap, "no current CUDA context"); rc = -1; }
    else if (rc) fail(k, rc, "cuCtxGetCurrent", error, cap);
    if (!rc && (rc = k->get_device(&k->device))) fail(k, rc, "cuCtxGetDevice", error, cap);
    if (!rc && (rc = load(&k->module, ptx))) fail(k, rc, "cuModuleLoadData", error, cap);
    if (!rc && (rc = get_function(&k->function, k->module, entry))) fail(k, rc, "cuModuleGetFunction", error, cap);
    if (rc) {
        if (k->module) unload(k->module);
        dlclose(k->library); free(k); return rc;
    }
    /* Deliberately process-lifetime modules: asynchronous launches and graphs can
       outlive Python wrappers. No automatic unload or stream ownership. */
    *result = k;
    return 0;
}

static int launch_grid(void *handle, void **args, uint64_t grid,
                       const unsigned block[3], unsigned shared, void *stream,
                       char *error, size_t cap) {
    atomic_fetch_add(&launcher_calls, 1);
    Kernel *k = handle;
    if (!k) { snprintf(error, cap, "null kernel handle"); return -1; }
    void *context = NULL;
    int rc = k->get_context(&context);
    if (rc) return fail(k, rc, "cuCtxGetCurrent", error, cap);
    if (context != k->context) { snprintf(error, cap, "kernel context differs from current context"); return -1; }
    if (grid == 0) return 0;
    /* CUDA driver kernelParams are HOST addresses of argument values. */
    if (grid > 2147483647) { snprintf(error, cap, "grid exceeds CUDA x limit"); return -1; }
    rc = k->launch(k->function, (unsigned)grid, 1, 1, block[0], block[1], block[2], shared, stream, args, NULL);
    if (!rc) atomic_fetch_add(&kernel_launches, 1);
    return rc ? fail(k, rc, "cuLaunchKernel", error, cap) : 0;
}

static int launch_args(void *handle, void **args, uint64_t n,
                       unsigned shared, void *stream, char *error, size_t cap) {
    const unsigned block[] = {256, 1, 1};
    if (n > (uint64_t)2147483647 * 256) { snprintf(error, cap, "grid exceeds CUDA x limit"); return -1; }
    return launch_grid(handle, args, (n + 255) / 256, block, shared, stream, error, cap);
}

/* Explicit physical geometry, same pointer/current-context/current-stream ABI.
   repeat is an offline prepared-launch timing facility. Python restricts repeats
   to pure kernels and retains all tensors/immutable metadata across the batch.
   Blocks hold at most 256 units, or exactly 512 as 512x1x1 (Triton's 16 warps
   for long rows) or 32x16x1 (tile kernels read their plane from y). Shared
   scratch above 1 KiB is at most 56 bytes per unit and 48 KiB total: the
   worst-case 4-reduction descriptor combines float64 Welford (3 x 8 = 24 B),
   int64 argmax/argmin (2 x 8 = 16 B), float32 Welford (3 x 4 = 12 B), and
   int32 reduction (1 x 4 = 4 B) = 56 bytes/unit (28 KiB at 512 units, well
   under the 48 KiB default static shared-memory ceiling). */
/* Up to 16 buffers (inputs and outputs together, semantic.rs MAX_BUFFERS)
   plus the metadata buffer. */
#define STAGE5_POINTERS 17

int stage5_launch(void *handle, const uint64_t *pointers, size_t count,
                  uint64_t grid, const unsigned *block, unsigned shared,
                  unsigned repeat, void *stream, char *error, size_t cap) {
    uint64_t units = block ? (uint64_t)block[0]*block[1]*block[2] : 0;
    if (!pointers || count < 2 || count > STAGE5_POINTERS || !block || !repeat || repeat > 10000 ||
        !block[0] || !block[1] || !block[2] ||
        (units > 256 && !(block[0] == 512 && block[1] == 1 && block[2] == 1) &&
         !(block[0] == 32 && block[1] == 16 && block[2] == 1)) ||
        (shared > 1024 && shared > 56 * units) || shared > 49152) {
        snprintf(error, cap, "unsupported launch geometry"); return -1;
    }
    void *args[STAGE5_POINTERS];
    for (size_t i = 0; i < count; ++i) args[i] = (void *)&pointers[i];
    for (unsigned i = 0; i < repeat; ++i) {
        int rc = launch_grid(handle, args, grid, block, shared, stream, error, cap);
        if (rc) return rc;
    }
    return 0;
}

/* Parameter-only metadata word writer (mirrors CubeCL's WordWriter in
   cubecl-cuda/src/compute/words.rs): writes up to 256 u64 words per launch
   from by-value kernel parameters so CUDA graph capture never touches host
   memory or cross-stream events. Process-lifetime per-context module cache
   (dynamically grown, mutex-protected for multi-GPU / free-threaded safety). */
#define STAGE5_WORD_CHUNK 256

static const char STAGE5_WRITE_WORDS_PTX[] =
    ".version 7.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .entry cubecl_stage5_write_words(\n"
    "    .param .u64 dst,\n"
    "    .param .align 8 .b8 words[2048],\n"
    "    .param .u32 count\n"
    ")\n"
    "{\n"
    "    .reg .pred %p<2>;\n"
    "    .reg .b32 %r<2>;\n"
    "    .reg .b64 %rd<5>;\n"
    "    mov.u32 %r0, %tid.x;\n"
    "    ld.param.u32 %r1, [count];\n"
    "    setp.ge.u32 %p1, %r0, %r1;\n"
    "    @%p1 bra DONE;\n"
    "    ld.param.u64 %rd0, [dst];\n"
    "    cvt.u64.u32 %rd1, %r0;\n"
    "    shl.b64 %rd2, %rd1, 3;\n"
    "    add.u64 %rd3, %rd0, %rd2;\n"
    "    mov.u64 %rd4, words;\n"
    "    add.u64 %rd4, %rd4, %rd2;\n"
    "    ld.param.u64 %rd1, [%rd4];\n"
    "    st.global.u64 [%rd3], %rd1;\n"
    "DONE:\n"
    "    ret;\n"
    "}\n";

typedef struct {
    void *context;
    void *module;
    void *function;
} WordWriterEntry;

static pthread_mutex_t word_writer_lock = PTHREAD_MUTEX_INITIALIZER;
static void *word_writer_lib = NULL;
static int (*ww_get_context)(void **) = NULL;
static int (*ww_load_data)(void **, const void *) = NULL;
static int (*ww_get_function)(void **, void *, const char *) = NULL;
static int (*ww_unload)(void *) = NULL;
static int (*ww_launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                        unsigned, void *, void **, void **) = NULL;
static int (*ww_error_string)(int, const char **) = NULL;
static WordWriterEntry *word_writers = NULL;
static size_t word_writer_len = 0;
static size_t word_writer_cap = 0;

static int ww_fail(int code, const char *where, char *error, size_t cap) {
    const char *detail = "CUDA driver failure";
    if (ww_error_string) ww_error_string(code, &detail);
    if (!detail) detail = "unrecognized CUDA error";
    snprintf(error, cap, "%s: %d (%s)", where, code, detail);
    return code ? code : -1;
}

static int ww_resolve_driver(char *error, size_t cap) {
    if (word_writer_lib) return 0;
    void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        const char *msg = dlerror();
        snprintf(error, cap, "%s", msg ? msg : "dlopen(libcuda.so.1) failed");
        return -1;
    }
#define WW_RESOLVE(dst, name) do { *(void **)(&(dst)) = dlsym(lib, name); \
    if (!(dst)) { snprintf(error, cap, "missing %s", name); dlclose(lib); return -1; } } while (0)
    WW_RESOLVE(ww_get_context, "cuCtxGetCurrent");
    WW_RESOLVE(ww_load_data, "cuModuleLoadData");
    WW_RESOLVE(ww_get_function, "cuModuleGetFunction");
    WW_RESOLVE(ww_unload, "cuModuleUnload");
    WW_RESOLVE(ww_launch, "cuLaunchKernel");
    WW_RESOLVE(ww_error_string, "cuGetErrorString");
#undef WW_RESOLVE
    word_writer_lib = lib;
    return 0;
}

int stage5_write_words(uint64_t dst, const uint64_t *words, size_t count,
                       void *stream, char *error, size_t cap) {
    if (count == 0) return 0;
    if (!dst || !words) {
        snprintf(error, cap, "null word-writer destination or source");
        return -1;
    }
    if (dst & 7u) {
        snprintf(error, cap, "unaligned word-writer destination");
        return -1;
    }
    void *fn = NULL;
    int (*launch_fn)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                     unsigned, void *, void **, void **) = NULL;

    pthread_mutex_lock(&word_writer_lock);
    int rc = ww_resolve_driver(error, cap);
    if (rc) {
        pthread_mutex_unlock(&word_writer_lock);
        return rc;
    }
    void *ctx = NULL;
    rc = ww_get_context(&ctx);
    if (rc) {
        rc = ww_fail(rc, "cuCtxGetCurrent", error, cap);
        pthread_mutex_unlock(&word_writer_lock);
        return rc;
    }
    if (!ctx) {
        snprintf(error, cap, "no current CUDA context");
        pthread_mutex_unlock(&word_writer_lock);
        return -1;
    }
    for (size_t i = 0; i < word_writer_len; ++i) {
        if (word_writers[i].context == ctx) {
            fn = word_writers[i].function;
            break;
        }
    }
    if (!fn) {
        void *mod = NULL;
        rc = ww_load_data(&mod, STAGE5_WRITE_WORDS_PTX);
        if (rc) {
            rc = ww_fail(rc, "cuModuleLoadData(stage5_write_words)", error, cap);
            pthread_mutex_unlock(&word_writer_lock);
            return rc;
        }
        rc = ww_get_function(&fn, mod, "cubecl_stage5_write_words");
        if (rc) {
            ww_unload(mod);
            rc = ww_fail(rc, "cuModuleGetFunction(stage5_write_words)", error, cap);
            pthread_mutex_unlock(&word_writer_lock);
            return rc;
        }
        if (word_writer_len == word_writer_cap) {
            size_t new_cap = word_writer_cap ? word_writer_cap * 2 : 8;
            WordWriterEntry *grown = realloc(word_writers, new_cap * sizeof(*grown));
            if (!grown) {
                ww_unload(mod);
                snprintf(error, cap, "word-writer context cache allocation failed");
                pthread_mutex_unlock(&word_writer_lock);
                return -1;
            }
            word_writers = grown;
            word_writer_cap = new_cap;
        }
        /* Deliberately process-lifetime modules, matching stage0_load. */
        word_writers[word_writer_len++] = (WordWriterEntry){ctx, mod, fn};
    }
    launch_fn = ww_launch;
    pthread_mutex_unlock(&word_writer_lock);

    for (size_t offset = 0;;) {
        size_t rem = count - offset;
        unsigned chunk_count = (unsigned)(rem > STAGE5_WORD_CHUNK ? STAGE5_WORD_CHUNK : rem);
        uint64_t chunk_dst = dst + (uint64_t)offset * sizeof(uint64_t);
        uint64_t chunk_words[STAGE5_WORD_CHUNK];
        memset(chunk_words, 0, sizeof(chunk_words));
        memcpy(chunk_words, words + offset, (size_t)chunk_count * sizeof(uint64_t));
        void *params[3] = { &chunk_dst, chunk_words, &chunk_count };
        rc = launch_fn(fn, 1, 1, 1, STAGE5_WORD_CHUNK, 1, 1, 0, stream, params, NULL);
        if (rc) return ww_fail(rc, "cuLaunchKernel(stage5_write_words)", error, cap);
        if (rem <= STAGE5_WORD_CHUNK) break;
        offset += STAGE5_WORD_CHUNK;
    }
    return 0;
}

/* Actual production driver JIT resources, not offline ptxas estimates. */
int stage5_resources(void *handle, unsigned units, unsigned shared, int *values,
                     char *error, size_t cap) {
    Kernel *k = handle;
    if (!k || !values || !units) { snprintf(error, cap, "invalid resource query"); return -1; }
    void *context = NULL;
    int rc = k->get_context(&context);
    if (rc) return fail(k, rc, "cuCtxGetCurrent", error, cap);
    if (context != k->context) { snprintf(error, cap, "resource context mismatch"); return -1; }
    int (*attr)(int *, int, int);
    int (*funcattr)(int *, int, void *);
    int (*occupancy)(int *, void *, int, size_t);
    *(void **)(&attr) = dlsym(k->library, "cuDeviceGetAttribute");
    *(void **)(&funcattr) = dlsym(k->library, "cuFuncGetAttribute");
    *(void **)(&occupancy) = dlsym(k->library, "cuOccupancyMaxActiveBlocksPerMultiprocessor");
    if (!attr || !funcattr || !occupancy) { snprintf(error, cap, "missing resource API"); return -1; }
    /* cuda.h: device max threads/block, warp size, SM count, threads/SM. */
    const int attributes[] = {1, 10, 16, 39};
    for (size_t i = 0; i < 4; ++i) {
        rc = attr(&values[i], attributes[i], k->device);
        if (rc) return fail(k, rc, "cuDeviceGetAttribute", error, cap);
    }
    rc = funcattr(&values[4], 0, k->function); /* function max threads/block */
    if (rc) return fail(k, rc, "cuFuncGetAttribute", error, cap);
    rc = occupancy(&values[5], k->function, (int)units, shared);
    return rc ? fail(k, rc, "cuOccupancyMaxActiveBlocksPerMultiprocessor", error, cap) : 0;
}

/* Preserve the known-good Stage 0 entry; same common enqueue code. */
int stage0_launch(void *handle, uint64_t x, uint64_t y, uint64_t info,
                  uint64_t n, void *stream, char *error, size_t cap) {
    void *args[] = { &x, &y, &info };
    return launch_args(handle, args, n, 0, stream, error, cap);
}

/* Stage 1 only needs 2 or 3 tensor buffers plus the InfoBuilder metadata. */
int stage1_launch(void *handle, const uint64_t *pointers, size_t count,
                  uint64_t n, void *stream, char *error, size_t cap) {
    if (!pointers || count < 3 || count > 4) {
        snprintf(error, cap, "unsupported pointer argument count"); return -1;
    }
    void *args[4];
    for (size_t i = 0; i < count; ++i) args[i] = (void *)&pointers[i];
    return launch_args(handle, args, n, 0, stream, error, cap);
}

/* Stage 2 binary backward can also consume a live previous gradient buffer. */
int stage2_launch(void *handle, const uint64_t *pointers, size_t count,
                  uint64_t n, void *stream, char *error, size_t cap) {
    if (!pointers || count < 2 || count > 6) {
        snprintf(error, cap, "unsupported Stage 2 pointer argument count"); return -1;
    }
    void *args[6];
    for (size_t i = 0; i < count; ++i) args[i] = (void *)&pointers[i];
    return launch_args(handle, args, n, 0, stream, error, cap);
}

/* Stage 3 retains the same pointer ABI/context/stream/lifetime contract. The
   checked plan has 256 units and exactly 1024 bytes of shared FP32 scratch. */
int stage3_launch(void *handle, const uint64_t *pointers, size_t count,
                  uint64_t grid, unsigned shared, void *stream, char *error, size_t cap) {
    if (!pointers || count < 3 || count > 6 || shared != 1024 || grid > 2147483647) {
        snprintf(error, cap, "unsupported Stage 3 launch plan"); return -1;
    }
    void *args[6];
    for (size_t i = 0; i < count; ++i) args[i] = (void *)&pointers[i];
    int rc = launch_args(handle, args, grid * 256, shared, stream, error, cap);
    if (!rc && grid) {
        atomic_fetch_add(&reduction_launches, 1);
        atomic_fetch_add(&reduction_shared_bytes, shared);
    }
    return rc;
}

/* Read-only structural evidence from the driver's compiled function. */
int stage0_kernel_attributes(void *handle, int *values, char *error, size_t cap) {
    Kernel *k = handle;
    if (!k || !values) { snprintf(error, cap, "null attribute argument"); return -1; }
    int (*get_attribute)(int *, int, void *);
    *(void **)(&get_attribute) = dlsym(k->library, "cuFuncGetAttribute");
    if (!get_attribute) { snprintf(error, cap, "missing cuFuncGetAttribute"); return -1; }
    const int attributes[] = {4, 1, 3}; /* NUM_REGS, SHARED_SIZE_BYTES, LOCAL_SIZE_BYTES */
    for (size_t i = 0; i < 3; ++i) {
        int rc = get_attribute(&values[i], attributes[i], k->function);
        if (rc) return fail(k, rc, "cuFuncGetAttribute", error, cap);
    }
    return 0;
}

/* Stage4's observed norm/dropout backward requires exactly one more read. */
int stage4_launch(void *handle, const uint64_t *pointers, size_t count,
                  uint64_t n, void *stream, char *error, size_t cap) {
    if (!pointers || count < 2 || count > 7) {
        snprintf(error, cap, "unsupported Stage4 pointer argument count"); return -1;
    }
    void *args[7];
    for (size_t i=0; i<count; ++i) args[i]=(void *)&pointers[i];
    int rc = launch_args(handle,args,n,0,stream,error,cap);
    if (!rc && n) { atomic_fetch_add(&stage4_launches, 1); if (count == 7) atomic_fetch_add(&stage4_five_read_launches, 1); }
    return rc;
}
