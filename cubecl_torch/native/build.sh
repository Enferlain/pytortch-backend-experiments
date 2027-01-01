#!/usr/bin/env bash
# Build the live native pieces: the cubecl-torch-compiler descriptor compiler (release),
# the CUDA driver launcher, the runtime bridge (CubeCL's CUDA client and
# CubeK in the torch process), and the PEP 590 vectorcall fast-dispatch C++
# extension, from sources/cubecl and sources/cubek in this repository. Records
# the sources' state the binaries are built from (target/source-state.json,
# cubecl_torch/compiler/source.py), which provenance carries and the runtime
# holds the sources to. Extra arguments are passed to cargo.
set -euo pipefail
NATIVE="$(cd "$(dirname "$0")" && pwd)"
REPO="$NATIVE/../.."
source_py() { PYTHONPATH="$REPO" python3 -P -m cubecl_torch.compiler.source "$@"; }

source_py record "$NATIVE/target/source-state.json"
# The upstream revision the compiler reports in each kernel manifest.
CUBECL_TORCH_CUBECL_UPSTREAM="$(source_py upstream cubecl)"
export CUBECL_TORCH_CUBECL_UPSTREAM

cargo build --manifest-path "$NATIVE/Cargo.toml" --locked --release "$@"
cargo build --manifest-path "$NATIVE/bridge/Cargo.toml" --locked --release
cc -std=c11 -Wall -Wextra -Werror -pthread -fPIC -shared "$NATIVE/launcher.c" -ldl -o "$NATIVE/libcubecl_torch_launcher.so"

# Build PEP 590 vectorcall fast-dispatch extension against the project venv's
# free-threaded Python and pinned PyTorch C++ headers (zero CUDA toolkit headers).
if [ "${CUBECL_TORCH_SKIP_FAST_DISPATCH:-0}" != "1" ]; then
    PY_BIN="${CUBECL_TORCH_PYTHON:-$REPO/.venv/bin/python}"
    if [ ! -x "$PY_BIN" ]; then
        PY_BIN="python3"
    fi
    PY_INC="$("$PY_BIN" -c "import sysconfig; print(sysconfig.get_path('include'))")"
    EXT_SUFFIX="$("$PY_BIN" -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")"
    TORCH_INC="$("$PY_BIN" -c "import torch, torch.utils.cpp_extension as ce; print(' '.join('-isystem ' + p for p in ce.include_paths()))")"
    TORCH_LIB="$("$PY_BIN" -c "import torch, torch.utils.cpp_extension as ce; print(ce.library_paths()[0])")"
    CXX11_ABI="$("$PY_BIN" -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))")"
    CXX_BIN="${CXX:-g++}"
    # shellcheck disable=SC2086
    "$CXX_BIN" -O3 -std=c++20 -fPIC -shared -Wall -Wextra -Werror -Wno-unused-parameter \
        -D_GLIBCXX_USE_CXX11_ABI="$CXX11_ABI" \
        -isystem "$PY_INC" $TORCH_INC \
        "$NATIVE/fast_dispatch/fast_dispatch.cpp" \
        -L"$TORCH_LIB" -Wl,-rpath,"$TORCH_LIB" \
        -ltorch_python -ltorch_cpu -lc10 -ldl -pthread \
        -o "$REPO/cubecl_torch/runtime/_fast_dispatch${EXT_SUFFIX}"
fi
