# indirect-reductions Specification

## Purpose

Defines bounds-checked tensor-derived (`indirect`) indexing inside schema-3 reduction kernels and
`masked` subblocks across admission, lowering, native cooperative validation/emission, zero-tuning
scalar reduction selection, and Triton accuracy/speed qualification.

## Requirements

### Requirement: Bounds-checked indirect indexing inside reduction kernels

Reduction kernels SHALL admit tensor-derived (`indirect`) indexing over `int64` and `int32`
(plus widened narrow-integer) index values across all implemented reduction combiners (`sum`,
`prod`, `max`, `min`, `any`, `xor_sum`, `welford_reduce`/`welford_combine`, `arg*`), enforcing
device bounds checks (`require_in_range`) on every active reduction element while guarding padded
or out-of-extent lanes from executing `indirect` checks.

#### Scenario: Gather-then-reduce and real trainer workloads compile strictly and match eager/Triton

- **WHEN** `table[idx].sum(-1)`, `x.gather(-1, gidx).sum(-1)`, `F.cross_entropy(logits, target, ignore_index=-100)` forward+backward, `rms_norm_mod` forward+backward, and `token_mse` forward+backward compile with `fallback="strict"` across `float32`, `float16`, `bfloat16`, and `float64` and `int64`/`int32` (including negative) indices
- **THEN** all kernels compile natively on CubeCL with outputs and gradients matching eager PyTorch and Inductor+Triton within dtype/combiner tolerances

#### Scenario: Split gather-then-reduce and masked indirect subblocks guard out-of-bounds lanes

- **WHEN** a long gather-then-reduce (`D = 65539` triggering guarded split with a `masked` Stage-0 producer), `F.cross_entropy(..., ignore_index=...)`, or a direct `ops.masked` gather-then-reduce descriptor runs with out-of-range sentinel indices in masked-out positions
- **THEN** masked-out and padded lanes never execute `require_in_range` traps and outputs match eager PyTorch

#### Scenario: Active out-of-range index traps in both strict and graceful modes

- **WHEN** an indirect reduction (such as `table[idx].sum(-1)`) executes with an active out-of-range index (for example `999999` on a 32-row table) under `fallback="strict"` or `fallback="graceful"`
- **THEN** the on-device `require_in_range` guard traps cleanly (`RuntimeError` on synchronization), and `fallback="graceful"` neither swallows the execution-time failure nor falls back

### Requirement: Native schema-3 indirect dependency closure and safety validation

Native schema-3 validation SHALL verify that every indirect address leaf references an in-scope
checked `int64` `indirect` SSA value (including inside nested `masked` subblocks), SHALL include
indirect address dependencies in reduction/store closures and outer-store coordinate-invariance
checks, and SHALL reject indirect store addresses (both `outer`-scope and `reduction`-scope,
regardless of outer-coordinate invariance), `atomic_add`, RNG ops, FP8 storage/values, indirect
quotient/modulo, and vectorized (`vector_width > 1`) plans on indirect reductions.

#### Scenario: Malformed indirect reduction descriptors are rejected before IR emission

- **WHEN** a schema-3 descriptor uses an unchecked SSA in an address, stores to a buffer through an indirect SSA address (whether `outer`-scope or `reduction`-scope), places `atomic_add` or RNG in a reduction, or requests `vector_width > 1` on an indirect reduction
- **THEN** validation fails with a specific error before kernel IR construction

### Requirement: Zero-tuning scalar reduction selection and graceful zero-fallback alignment

Indirect reduction kernels SHALL select an in-band scalar (`vector_width == 1`) native reduction
plan deterministically under default tuning without empirical multi-candidate benchmarking (keeping
`tuning="baseline"` on `shared_tree_reduction_baseline`), and SHALL compile natively with zero
fallbacks under `fallback="graceful"` with `GIL=False` and `triton` unimported.

#### Scenario: Indirect reductions compile with zero fallbacks in graceful mode

- **WHEN** dynamic gather-then-reduce (`table[idx].sum(-1)`), `F.cross_entropy` fwd+bwd, `rms_norm_mod` fwd+bwd, and `token_mse` fwd+bwd run under `fallback="graceful"`
- **THEN** compilation succeeds natively on CubeCL with zero `node_fallback`, `inner_graph_fallback`, or `region_fallback` events, `sys._is_gil_enabled() is False`, and `"triton" not in sys.modules`

#### Scenario: Indirect reductions meet Triton qualification on dual GPUs

- **WHEN** representative indirect reduction workloads (`table[idx].sum(-1)`, `token_mse`, `F.cross_entropy`, `rms_norm_mod` backward) are qualified against Inductor+Triton on warm RTX 3080 and RTX 3090 GPUs
- **THEN** numerical results match within policy bounds and kernel durations are measured and recorded against Triton
