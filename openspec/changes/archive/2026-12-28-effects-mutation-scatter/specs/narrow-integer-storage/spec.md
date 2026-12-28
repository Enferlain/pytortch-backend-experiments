# narrow-integer-storage Specification Delta

## MODIFIED Requirements

### Requirement: Public int32 indexing operators and internal narrow-integer address expressions

Public indexing ops (`x[idx]`, `index_select`, `F.embedding`, `gather`) SHALL admit `int32` indices preserving per-op negative-index rules (`x[idx]` wraps; `F.embedding`/`gather` trap OOB), and `uint8` advanced indexing SHALL retain PyTorch mask semantics. Internal `indirect_indexing` SHALL widen narrow ints to `int64` before the `[0, size)` check. Direct stores SHALL admit all storage dtypes; `atomic_add` SHALL admit `float32`, `float64`, `float16`, `int32`, and `int64` (`sm_80+`, plus `bfloat16` on `sm_90+`) and refuse `int8`, `int16`, `uint8`, and `bool`.

#### Scenario: Public int32 indexing preserves per-operator negative-index semantics

- **WHEN** `x[idx]` (including negative indices wrapped to `[0, N)`), `torch.index_select(x, 0, idx)`, `F.embedding(idx, weight)`, and `torch.gather(x, 0, idx)` are compiled with `int32` index tensors over both floating-point and narrow-integer value tables
- **THEN** every valid index matches eager CUDA bit for bit, `x[idx]` preserves negative-index wrapping, non-wrapping operators (`F.embedding`, `gather`) reject negative and upper-OOB indices via device bounds checks without unchecked memory accesses, and compiled `torch.index_select` matches Inductor+Triton's decomposed negative-index wrapping (classified as an upstream eager-versus-compiled discrepancy on pinned PyTorch)

#### Scenario: Public uint8 mask semantics and rejected narrow index dtypes are preserved

- **WHEN** `x[uint8_mask]` runs on the pinned PyTorch build, or `index_select`/`F.embedding`/`gather` are called with `int8`/`int16`/`uint8` indices
- **THEN** `uint8` advanced indexing is never misclassified as integer indexing (preserving PyTorch mask semantics), and no requirement is imposed to accept `int8`/`int16`/`uint8` direct indices on public operators that eager CUDA rejects

#### Scenario: Internal narrow-integer indirect and address expressions

- **WHEN** internal kernel IR or descriptor/codegen paths widen `int8`, `int16`, `int32`, or `uint8` values into indirect or direct address expressions (including `uint8` values `>= 128` and negative signed values)
- **THEN** signed widths sign-extend and `uint8` zero-extends to `int64` before the `[0, size)` `RequireOp` bounds check, matching exact integer address values and catching out-of-range indices on device

#### Scenario: Int32 and int64 atomic_add admitted while narrow integers stay refused

- **WHEN** non-deterministic `atomic_add` targets `int32` (via Inductor `scatter_add` / `index_put`) or `int64` (via direct descriptor compilation or generated Inductor nodes), versus `int8`, `int16`, `uint8`, or `bool`
- **THEN** `int32` and `int64` compile and execute bit-exactly matching eager CUDA (with `AtomicIAddOp`), while `int8`, `int16`, `uint8`, and `bool` remain cleanly refused
