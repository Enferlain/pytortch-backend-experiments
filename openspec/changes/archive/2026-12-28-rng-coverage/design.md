# Design

## Context

See [proposal.md](proposal.md) for motivation and scope. Currently (`HEAD = 6c7fb52dd`):
- `cubecl_torch/native/src/effects.rs` implements Random123 Philox4x32-10 using 64-bit `IMulOp`/shift/cast emulation and only consumes word `c[0]` per thread (`algorithm = "philox4x32_10_top24"`).
- `plan.rs`, `legality.py`, and `tuning.py` freeze all RNG kernels to `scalar_pointwise_baseline` (`width = 1`).
- Measured via CUPTI on RTX 3080 (`N = 4M`): Triton `rand4x` = `24.8 µs`, Triton `randn4x` = `25.7 µs`, Triton `randint64` = `48.1 µs`; current CubeCL `rand` = `54.6 µs` (`2.20×` slower than Triton).
- `admission.py`, `ops_codegen.py`, `bridge_legality.py`, `node_fallback.py`, and `coverage_inventory.py` admit only `load_seed` and `rand`, leaving `randn`, `randint64`, and `rand_eager` missing.

**Architecture alignment:** Moves toward `docs/architecture.md` by closing an entire Inductor `OpsHandler` family (`rng`, 4x9.5) with zero first-call tuning cost and using CubeCL's native 32-bit `UMulHiOp` (`__umulhi`) and existing `vector_pointwise` machinery rather than introducing a new physical strategy or empirical tuner path. CubeK (`sources/cubek`) has no Philox/RNG routine (verified by grep across `sources/cubek`), so RNG emission stays in `cubecl_torch/native/src/effects.rs` + `pointwise/physical.rs` using CubeCL IR ops directly.

## Goals / Non-Goals

**Goals:**
- Complete the `rng` coverage family (`load_seed`, `rand`, `randn`, `randint64` implemented; `rand_eager` explicitly classified `n/a` with pinned-PyTorch evidence).
- Match or beat Inductor+Triton GPU kernel speed across `rand`, `randn`, and `randint64` on RTX 3080 and RTX 3090 without adding first-call tuning overhead.
- Guarantee bit-exact invariance between scalar (`width = 1`, tails) and vectorized (`width = 2, 4, 8`) execution for every `(seed, counter)`.
- Preserve legacy `philox4x32_10_top24` descriptor support and `graceful-fallback`'s `align_random_eager` `UnsupportedPolicyContract` contract.

**Non-Goals:**
- Implementing `ops.rand_eager` / enabling `config.align_random_eager = True` (see Decision 4).
- Admitting RNG inside reduction kernels or masked subblocks, or fusing RNG with reductions, masked subblocks, indirect/atomic nodes, or mismatched iteration domains. (Same-domain unmasked pointwise RNG fusion IS admitted so casts like `rand_like(bf16)`/`randn_like(f64)`, `normal`, and `dropout` fuse without materializing intermediate `float32` buffers, matching Triton.)
- Changing `rng_policy="aten_extern"` semantics or adding custom `torch.Generator` support (Inductor routes `generator != None` to ATen fallback upstream).

## Decisions

### Decision 1: Pure 32-bit `UMulHiOp` Philox4x32-10 Core
Replace 64-bit emulation in `effects.rs` with native `U32` arithmetic using CubeCL's `UMulHiOp` (`__umulhi`), `IMulOp`, `IAddOp`, and `BitwiseXorOp`:
- Input `seed: i64` splits once into `k0 = u32(seed)` and `k1 = u32(u64(seed) >> 32)`.
- Input `counter_u32: u32` initializes `c = [counter_u32, 0u32, 0u32, 0u32]`.
- 10 Random123 rounds return `[c0, c1, c2, c3]: [IrValue; 4]` (bit-identical to `philox_words(seed, counter)`).
- **Alternative considered:** Keeping 64-bit multiplies. Rejected because it emits ~2× more ALU instructions and registers per round and is measurably slower.

### Decision 2: Width-Invariant Quad/Pair Indexing and Algorithms
Define each Inductor-generated RNG op by logical counter so scalar and vectorized executions compute identical bitstreams:
- **`rand` (`"philox4x32_10_4x_top24"`)**: `quad = u32(counter) >> 2`, `lane = u32(counter) & 3`, result `f32(philox(seed, quad)[lane] >> 8) * (1.0 / 16777216.0)`.
  - Legacy `"philox4x32_10_top24"` remains supported in `effects.rs` (`philox(seed, u32(counter))[0] >> 8 * 2^-24`) so `captured.json` and hand-authored runtime tests remain valid without breaking schema-4 compatibility.
- **`randn` (`"philox4x32_10_4x_box_muller"`)**: `quad = u32(counter) >> 2`, `lane = u32(counter) & 3`. Pair 0 uses `(c0, c1)` for lanes `0, 1`; Pair 1 uses `(c2, c3)` for lanes `2, 3`.
  - Open-interval uniform mapping (matching cuRAND `curand_normal`): `u = f32(word) * (1.0 / 4294967296.0) + (0.5 / 4294967296.0)`. Under `.no_contraction()`, `u` is strictly in `[2^-33, 1.0f]` for all `word in 0..=u32::MAX` (at `0`: `2^-33`; at `u32::MAX`: `1.0f + 2^-33 == 1.0f`), so `-2.0f * log(u) >= 0.0f` and `r = sqrt(-2.0f * log(u_a))` is always finite (`<= 6.764`), never `NaN`/`Inf`, with zero clamp branch and richer tail resolution than Triton's `1e-7` clamp (`5.68 sigma`).
  - Angle `th = (2*pi) * u_b`; even lane returns `r * cos(th)`, odd lane returns `r * sin(th)`.
  - **Alternative considered:** Triton's `uint_to_uniform_float` + `max(1e-7)`. Rejected because cuRAND's `(0, 1]` formula has 1 fewer branch/clamp, richer normal tail (`6.76` vs `5.68` sigma), and exact statistical parity.
- **`randint64` (`"philox4x32_10_2x_mod_u64"`)**: `pair = u32(counter) >> 1`, `half = u32(counter) & 1`.
  - 64-bit word `bits = u64(lo) | (u64(hi) << 32)` from `(c0, c1)` when `half == 0` or `(c2, c3)` when `half == 1`.
  - Range `range_u64 = u64(high) - u64(low)` (unsigned wrapping subtraction, UB-free across full signed `int64` span).
  - Zero-range guard `safe_range = select(range_u64 == 0, 1u64, range_u64)`.
  - Output `i64(u64(low) + (bits % safe_range))` (unsigned `URemOp` + unsigned `IAddOp` cast to `i64`, UB-free).
  - **Alternative considered:** 1-word-per-element like Triton's `triton_helpers.randint64`. Rejected because consuming both 64-bit halves `(c0|c1<<32)` and `(c2|c3<<32)` halves Philox compute for `width = 2` (`int64x2`) while remaining exact modulo `range_u64`.

### Decision 3: Amortized Vectorized Philox in `pointwise/physical.rs` + Zero-Tuning Selection
- **Mechanism (taken from Triton's `rand4x`/`randn4x`):** In `pointwise/physical.rs` (full-vector branch where `base` is a guaranteed multiple of `width`), check whether an RNG op's `counter` comes from a simple linear `index_expr` (`linear` or `add(linear, constant_k)` with `k % align == 0`) and its `seed` (and `low`/`high` for `randint64`) are lane-invariant:
  - `rand` / `randn` with `width in {4, 8}` (`k % 4 == 0`): emit **1** `philox4x32_10` per 4 lanes (producing 4 uniforms or 2 Box-Muller pairs = 4 normals).
  - `rand` / `randn` with `width == 2` (`k % 2 == 0`, e.g., `float64` outputs): emit **1** `philox4x32_10` per 2 lanes (selecting `(c0, c1)` or `(c2, c3)` via `(u32(counter_0) & 2) != 0`, and only 1 Box-Muller pair for `randn`).
  - `randint64` with `width in {2, 4, 8}` (`k % 2 == 0`): emit **1** `philox4x32_10` per 2 lanes (producing 2×`u64` words and 2 `int64` results).
  - Any non-matching counter expression or scalar tail falls through cleanly to per-lane `effects::emit`, producing the **bit-identical** value.
- **Legality & zero-tuning selection (`plan.rs`, `legality.py`, `tuning.py`):**
  - Admit pure RNG pointwise kernels (`effects.rng == "explicit_seed_counter"`, `effects.mutation == false`, no `indirect`/`masked`/`atomic_add`) on `vector_pointwise` (`width` in `{2, 4, 8}`, respecting the existing `width * elem_bytes <= 16` and pointer-alignment contracts).
  - In `tuning.py`, separate `pure_rng_fast_path` from `effect_bypass` (mutation/indirect stay on `scalar_pointwise_baseline`): under `tuning != "baseline"`, pure RNG kernels select the largest legal `vector_pointwise(256, 1, 1, width)` plan directly from `legality.candidates` (falling back to `scalar_pointwise_baseline` if misaligned or non-linear) with **zero empirical timing/benchmarking** and normal `ALIGN_CLASS`-keyed `_fast_dispatch` caching. Under `tuning == "baseline"`, pure RNG kernels still execute `scalar_pointwise_baseline`.
  - Keep `bridge_legality.py`, `fused.rs`, and `composed/dag.rs` explicitly refusing `randn`/`randint64` alongside `rand`/`load_seed`.

### Decision 4: `rand_eager` (`config.align_random_eager`) Stays Explicitly Refused (`n/a`)
Verified directly against pinned PyTorch 2.14.1 Inductor+Triton (`RTX 3080`):
1. `config.align_random_eager = True` fails to match eager `torch.rand` on every size (`1..500000`) and dtype (`float32`/`float16`/`bfloat16`).
2. `torch._inductor.lowering.inductor_random` (`lowering.py:3172`) omits `and mode == "rand"`, so under `align_random_eager = True`, `torch.randn` silently lowers to uniform `ops.rand_eager` (using the scalar seed as both seed and offset).
3. Canonical `openspec/specs/graceful-fallback/spec.md` explicitly requires `config.align_random_eager = True` to raise `UnsupportedPolicyContract` without falling back.

Therefore, `rand_eager` is classified `n/a` in `coverage_inventory.py` with the documented upstream rationale and `UnsupportedPolicyContract` refusal preserved.

### Decision 5: Graceful Fallback Alignment (`node_fallback.py`)
Remove `_UNSUPPORTED_RNG_BASE_NAMES` and the `float32`-only restriction on `aten::rand`/`aten::rand_like` in `node_fallback.py` (keeping `graceful_decompositions` returning full `fast_random_decomps()` when `rng_policy="generated"`, while only routing RNG nodes to Pass 1 `node_fallback` if their output dtype is outside `STORAGE`, e.g. `uint16`/`complex`).

## Risks / Trade-offs

- **[Risk] Changing `rand` bitstream from per-counter `c[0]` to quad-indexed `c[i & 3]` affects existing `test_contracts_effects.py` reference assertions.** → Mitigation: Keep legacy `"philox4x32_10_top24"` supported in `effects.rs` for `captured.json` and hand-authored descriptor tests, update `philox.py` with `uniform_4x` (and keep `uniform_scalar` for legacy tests), and update `test_contracts_effects.py` to verify the exact new quad-indexed reference.
- **[Risk] `f32(u32_word)` cast or `URemOp` on `u64` in CubeCL CUDA codegen could have subtle signedness/truncation behavior.** → Mitigation: Verify generated CUDA C++ source directly and add Rust unit tests + GPU tests covering `u32::MAX`, `0`, `low = i64::MIN`, `high = i64::MAX`, and bit-exact comparison against Python `philox.py` reference.
- **[Risk] Dynamic/non-contiguous output strides or misaligned pointers on RNG outputs.** → Mitigation: `legality.py` and `plan.rs` enforce `op["index"]["op"] == "linear"` and `16`-byte/`width * elem_size` pointer alignment; misaligned or strided outputs automatically select `scalar_pointwise_baseline`, which produces bit-identical results.
- **[Risk] `aten.exponential` has an upstream `make_fallback(aten.exponential.default)` in Inductor `lowering.py:3723`.** → Mitigation: Verify Inductor's exact lowering for `exponential`, `cauchy`, `geometric`, `log_normal`, `uniform`, `rrelu_with_noise`, and `normal` in tests; do not override Inductor's own `inductor_extern` fallback for `exponential`.
