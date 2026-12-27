# Proposal

## Why

The `rng` coverage family (bead `pytortch-backend-experiments-4x9.5`) is only partially implemented: `load_seed` and scalar `rand` exist, while `randn`, `randint64`, and the `rand_eager` contract remain unaddressed, and current scalar 64-bit Philox `rand` runs 2.2× slower than Inductor+Triton's `rand4x` at 4M elements (`54.6 µs` vs `24.8 µs` on RTX 3080). Completing the `rng` family closes an entire Inductor backend coverage family, unlocks native compilation for normal/integer/distribution RNG ops (`randn`, `randn_like`, `normal`, `randint`, `randint_like`, `cauchy`, `geometric`, `log_normal`, `rrelu_with_noise`, `uniform`) in both strict and graceful modes, and brings generated RNG throughput up to Triton's memory-bandwidth floor.

## What Changes

- **Complete the `rng` `OpsHandler` contract (`4x9.5`)**:
  - Implement native `ops.randn(seed, offset)` using quad-indexed Random123 Philox4x32-10 with cuRAND-style open-interval `(0, 1]` Box-Muller transform (`u = f32(c) * 2^-32 + 2^-33`, `r = sqrt(-2 * log(u1))`, `th = 2*pi * u2`, `(r * cos(th), r * sin(th))`), guaranteeing finite values with zero `NaN`/`Inf` across all `2^32` Philox words and exact invariance across vector widths and tails.
  - Implement native `ops.randint64(seed, offset, low, high)` using pair-indexed Random123 Philox4x32-10 (`(c0 | (c1 << 32))` and `(c2 | (c3 << 32))`) with UB-free unsigned 64-bit range subtraction, zero-range trap guard, unsigned 64-bit modulo, and unsigned wrapping addition onto `low`, supporting static and dynamic `int64` bounds across `[i64::MIN, i64::MAX]`.
  - Upgrade `ops.rand(seed, offset)` lowering to quad-indexed Random123 Philox4x32-10 top-24-bit uniform `[0, 1)` (`philox4x32_10_4x_top24`) while retaining legacy `philox4x32_10_top24` descriptor support in the native compiler for backwards compatibility with existing schema-4 fixtures (`captured.json`, runtime contract tests).
  - Explicitly classify `ops.rand_eager` (`config.align_random_eager = True`) as `n/a` / out of scope under the existing `UnsupportedPolicyContract` refusal (preserving `graceful-fallback`'s explicit policy contract and avoiding pinned PyTorch 2.14.1's broken `align_random_eager` lowering, which fails to match eager `torch.rand` and silently miscompiles `torch.randn` into uniform `ops.rand_eager`).
- **Native 32-bit `UMulHiOp` Philox + Zero-Tuning Vectorized RNG Realization**:
  - Rewrite Philox4x32-10 in `cubecl_torch/native/src/effects.rs` using CubeCL's native 32-bit `UMulHiOp` (`__umulhi`), `IMulOp`, `IAddOp`, and `BitwiseXorOp` instead of 64-bit emulation.
  - Admit pure RNG pointwise kernels (`effects.rng == "explicit_seed_counter"`, `effects.mutation == false`, no `indirect`/`masked`/`atomic_add`, aligned linear/scalar-broadcast memory accesses) on `vector_pointwise` (`width` in `{2, 4, 8}`, up to 16-byte transactions) in `plan.rs`, `pointwise/physical.rs`, `legality.py`, and `tuning.py`, with amortized quad/pair Philox emission in `pointwise/physical.rs` (1 Philox call per 4 `rand`/`randn` lanes or 2 `randint64`/`float64` lanes) and deterministic max-legal width selection without first-call empirical tuning overhead.
- **Graceful Fallback & Admission Alignment**:
  - Admit `randn` and `randint64` alongside `rand` and `load_seed` in `admission.py` (`PATHS["rng"]`, `fusion_allowed`), `ops_codegen.py`, `legality.py`, `bridge_legality.py`, and Rust `effects.rs` / `plan.rs` / `bridge/src/composed/dag.rs` / `bridge/src/fused.rs`.
  - Remove Pass 1 `_UNSUPPORTED_RNG_BASE_NAMES` and non-float32 `rand`/`rand_like` fallback routing in `node_fallback.py` (retaining fallback only for genuinely unsupported output dtypes such as `uint16`/`complex` or `generator != None`), so all supported RNG ops compile natively in both strict and graceful modes with zero fallbacks.
- **Qualification, Tests, and Documentation**:
  - Add comprehensive unit, statistical, bit-exact vector-vs-scalar invariance, dynamic-shape, multi-dtype, autograd, graceful-mode zero-fallback, and Triton differential parity & dual-GPU warm-clock timing tests (`cubecl_torch/testing/test_rng_coverage.py`, updated `philox.py`, `test_contracts_effects.py`, `test_node_fallback.py`, and preserved JSON + harness artifacts in `cubecl_torch/testing/results/rng-coverage/`).
  - Update `coverage_inventory.{py,md}`, `docs/architecture.md`, and canonical specs.

## Capabilities

### New Capabilities
- `rng-operations`: Native CubeCL lowering, deterministic 32-bit Philox4x32-10 semantics, width-invariant quad/pair vectorization, admission boundaries, and Triton accuracy/speed floor contracts for Inductor's `rng` `OpsHandler` family (`load_seed`, `rand`, `randn`, `randint64`, and the explicit `rand_eager` policy boundary).

### Modified Capabilities
<!-- No existing canonical spec requirements are weakened or contradicted: graceful-fallback's align_random_eager UnsupportedPolicyContract requirement is preserved intact. -->

## Impact

- **Rust native compiler**: `cubecl_torch/native/src/effects.rs`, `cubecl_torch/native/src/plan.rs`, `cubecl_torch/native/src/pointwise/physical.rs`, `cubecl_torch/native/bridge/src/fused.rs`, `cubecl_torch/native/bridge/src/composed/dag.rs`.
- **Python Inductor backend**: `cubecl_torch/inductor/admission.py`, `cubecl_torch/inductor/ops_codegen.py`, `cubecl_torch/inductor/legality.py`, `cubecl_torch/inductor/bridge_legality.py`, `cubecl_torch/inductor/tuning.py`, `cubecl_torch/inductor/node_fallback.py`.
- **Tests, inventory & docs**: `cubecl_torch/testing/philox.py`, `cubecl_torch/testing/test_rng_coverage.py`, `cubecl_torch/testing/test_contracts_effects.py`, `cubecl_torch/testing/test_node_fallback.py`, `cubecl_torch/testing/coverage_inventory.{py,md}`, `cubecl_torch/testing/results/rng-coverage/`, `docs/architecture.md`.
- **No CubeCL/CubeK source modifications required**: uses existing CubeCL `UMulHiOp`, `URemOp`, `LogOp`, `SqrtOp`, `CosOp`, `SinOp`, `ShiftLeftOp`, `BitwiseOrOp`.
