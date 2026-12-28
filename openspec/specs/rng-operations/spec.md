# rng-operations Specification

## Purpose

Defines native CubeCL lowering, deterministic Random123 Philox4x32-10 semantics, width-invariant
vectorization, admission boundaries, and Triton accuracy/speed floor contracts for Inductor's
generated `rng` `OpsHandler` family (`load_seed`, `rand`, `randn`, `randint64`). Generated RNG
coverage (`float32` uniform/normal draws cast by Inductor to target float dtypes, and `int64`
modulo-mapped draws) is explicitly distinct from eager sequence compatibility (`rand_eager` /
`align_random_eager`, which remains refused) and from FP64-native 53-bit random precision.

## Requirements

### Requirement: Deterministic Philox4x32-10 uniform float generation (`rand`)

`ops.rand(seed, counter)` SHALL generate deterministic `float32` uniform values in `[0, 1)` from
Random123 Philox4x32-10 using quad-indexed counters (`quad = u32(counter) >> 2`,
`lane = u32(counter) & 3`) and top-24-bit scaling `(word >> 8) * 2^-24`. Legacy descriptors
specifying `"philox4x32_10_top24"` SHALL remain accepted with per-counter word-0 semantics.

#### Scenario: Uniform outputs match Philox4x32-10 reference across dtypes and shapes

- **WHEN** `torch.rand_like` or `torch.rand` is compiled with `rng_policy="generated"` across `float32`, `float16`, `bfloat16`, and `float64` and extents including `0`, `1`, `255`, `256`, `257`, and `65539`
- **THEN** outputs match the quad-indexed Philox4x32-10 reference bit-for-bit after dtype cast, remain within `[0, 1]` (strictly `< 1` in `float32`), advance CUDA RNG state identically to `inductor_seeds`, and reuse the dynamic artifact without recompiling

#### Scenario: Legacy philox4x32_10_top24 descriptors remain valid

- **WHEN** a schema-4 descriptor specifies `op="rand"` with `algorithm="philox4x32_10_top24"`
- **THEN** native compilation and execution succeed and match word 0 of `philox4x32_10(seed, counter)`

### Requirement: Deterministic Philox4x32-10 normal float generation (`randn`)

`ops.randn(seed, counter)` SHALL generate deterministic finite standard-normal `float32` values
using quad-indexed Random123 Philox4x32-10 (`quad = u32(counter) >> 2`, `lane = u32(counter) & 3`)
and open-interval Box-Muller (`u = f32(w) * 2^-32 + 2^-33`, `r = sqrt(-2 * log(u_a))`,
`th = 2*pi * u_b`, `cos`/`sin` per pair). Outputs SHALL never produce `NaN` or `±inf` for any
32-bit Philox word.

#### Scenario: Normal outputs match reference, moments, and finiteness across dtypes and shapes

- **WHEN** `torch.randn`, `torch.randn_like`, and `torch.normal` are compiled with `rng_policy="generated"` across `float32`, `float16`, `bfloat16`, and `float64` and static/dynamic shapes including empty, odd, and large extents
- **THEN** outputs match the quad-indexed Box-Muller Philox reference within float32 transcendental rounding, have sample mean near `0` and variance near `1` on large samples, contain no `NaN` or `±inf`, and advance CUDA RNG state identically to `inductor_seeds`

#### Scenario: Box-Muller extreme 32-bit words remain finite

- **WHEN** Box-Muller evaluates boundary `uint32` words `0` and `0xFFFFFFFF`
- **THEN** `u` stays strictly within `(0, 1]` (`2^-33` and `1.0`), `r` is finite (`<= 6.77`), and both outputs are finite

### Requirement: Deterministic Philox4x32-10 64-bit integer generation (`randint64`)

`ops.randint64(seed, counter, low, high)` SHALL generate deterministic `int64` values in
`[low, high)` using pair-indexed Random123 Philox4x32-10 (`pair = u32(counter) >> 1`,
`half = u32(counter) & 1`, 64-bit word `lo | (hi << 32)`), UB-free unsigned 64-bit range
subtraction, zero-range trap guard, unsigned 64-bit modulo (`word % range`), and unsigned wrapping
addition onto `low`. This matches pinned PyTorch eager CUDA and Inductor+Triton
(`triton_helpers.randint64`) modulo mapping, including the known modulo bias for wide
non-power-of-two ranges (e.g., `[-2^63, 2^62)` assigns 50% probability to the lowest third).

#### Scenario: Integer outputs cover signed, wide, dynamic, and narrowed ranges

- **WHEN** `torch.randint` or `torch.randint_like` is compiled with `rng_policy="generated"` for positive ranges, negative ranges, full-width signed bounds spanning `int64` overflow (`[-2^62, 2^62)` and `[i64::MIN, i64::MAX)`), dynamic `low`/`high` bounds, and output dtypes `int64`, `int32`, `int16`, `int8`, `uint8`, and `bool`
- **THEN** every element matches the pair-indexed Philox4x32-10 `int64` reference bit-for-bit after dtype cast, lies in `[low, high)` (with near-uniform empirical frequencies on power-of-two and narrow `range << 2^64` ranges, and the documented pinned eager/Triton `u64 % range` modulo distribution on wide non-power-of-two ranges), and never traps or triggers signed overflow UB

#### Scenario: Malformed zero-range randint64 descriptor never traps on device

- **WHEN** a descriptor evaluates `randint64` with `low == high`
- **THEN** the guarded divisor prevents hardware integer divide-by-zero traps

### Requirement: Width-invariant vectorized RNG execution and Triton speed floor

Pure RNG pointwise kernels (no mutation, indirect indexing, or masked regions, with aligned
direct-linear or scalar-broadcast accesses) SHALL execute via 16-byte vectorized pointwise plans
under default tuning without empirical first-call tuning, amortizing Philox4x32-10 across vector
lanes. Vectorized execution SHALL produce bit-identical outputs to `tuning="baseline"` scalar
execution across all extents and tails, and SHALL meet Inductor+Triton's GPU kernel speed floor.

#### Scenario: Vectorized and scalar baseline executions are bit-identical

- **WHEN** `rand`, `randn`, and `randint64` kernels run under both default vectorized tuning and `tuning="baseline"` with identical initial CUDA RNG state across empty, unaligned-tail (`1`, `3`, `255`, `257`), and large aligned extents
- **THEN** outputs from vectorized execution are bit-for-bit equal to `tuning="baseline"` outputs

#### Scenario: Vectorized RNG meets Inductor+Triton GPU kernel throughput floor

- **WHEN** `torch.rand_like`, `torch.randn_like`, and `torch.randint_like` are timed on warm RTX 3080 and RTX 3090 GPUs at 4M elements against Inductor+Triton
- **THEN** CubeCL GPU kernel duration matches or beats Inductor+Triton without multi-round first-call tuning

### Requirement: RNG admission, graceful fallback alignment, and explicit `rand_eager` refusal

The backend SHALL admit `load_seed`, `rand`, `randn`, and `randint64` in pointwise RNG kernels
(for extents `<= 2^31 - 1`, outside reductions and masked subblocks) in both `fallback="strict"`
and `fallback="graceful"` modes with zero fallbacks on supported storage dtypes, while continuing
to reject `config.align_random_eager=True` (`ops.rand_eager`) as `UnsupportedPolicyContract` and
preserving `rng_policy="aten_extern"`.

#### Scenario: Supported RNG ops compile natively with zero fallbacks in graceful mode

- **WHEN** `torch.randn_like`, `torch.rand_like` (including `float16`/`bfloat16`/`float64`), `torch.normal`, `torch.randint_like`, `cauchy`, `geometric`, `log_normal`, and `uniform` run under `fallback="graceful"` with `rng_policy="generated"`
- **THEN** compilation succeeds natively on CubeCL with zero `node_fallback`, `inner_graph_fallback`, or `region_fallback` events, `GIL=False`, and `triton` unimported

#### Scenario: Oversized counter extent, RNG inside reductions, and `align_random_eager` remain rejected

- **WHEN** an RNG kernel requests extent `>= 2^31`, embeds RNG inside a reduction/masked subblock, or compiles with `config.align_random_eager=True`
- **THEN** oversized extent and reduction/subblock RNG raise `UnsupportedCubeCL` without compiling, and `config.align_random_eager=True` raises `UnsupportedPolicyContract` (never silently falling back)
