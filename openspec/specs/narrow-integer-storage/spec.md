# narrow-integer-storage Specification

## Purpose

Defines tensor storage, ABI validation, vectorization, indirect indexing, and direct reduction-buffer support for narrow integer dtypes (`int8`, `int16`, `int32`, and `uint8`), along with authoritative dtype-fact synchronization across Python and Rust compiler/runtime boundaries.

## Requirements

### Requirement: Authoritative dtype facts stay synchronized across Python and Rust

Static dtype facts (canonical name, byte width, signedness, and bit width) SHALL have one authoritative definition in Python and one in Rust, while layer capability policies remain independent. Automated tests SHALL assert exact set equality over the complete shared dtype domain, explicitly allowlisting intentionally language-specific entries.

#### Scenario: Complete-domain Python-Rust dtype consistency check

- **WHEN** the test suite compares the Python and Rust static dtype-fact tables
- **THEN** the declared shared dtype sets are identical (with any intentionally language-specific entry explicitly named in a checked allowlist), every shared dtype matches on canonical name, byte size, signedness, and bit width, and any unlisted or mismatched entry fails the test

#### Scenario: Mechanical consolidation preserves existing behavior and identities

- **WHEN** the dtype-fact consolidation runs before admitting new storage dtypes
- **THEN** the 336-case structural corpus manifest reports zero IR, CUDA, and PTX differences and unchanged descriptor digests (actual cache artifact keys incorporate compiler provenance and are expected to change when producer sources or compiled binaries change), and existing admission/rejection decisions, physical plan selection, and runtime validation contracts remain unchanged

### Requirement: Narrow integer tensor storage and boundary semantics

The backend SHALL admit `int8`, `int16`, `int32`, and `uint8` CUDA tensor inputs and outputs in pointwise kernels, including strided views, masked fills, index-generated outputs, and same-size storage bitcasts. Loads SHALL preserve signedness, narrowing stores SHALL wrap modulo `2^width`, and float-to-integer conversions and mixed-width fused computations SHALL follow the documented conversion and compatibility policies.

#### Scenario: Signed and unsigned load/store boundary preservation

- **WHEN** pointwise kernels load `int8`, `int16`, `int32`, and `uint8` tensors containing negative values, dtype minimums, maximums, `0`, `1`, and `128..255` (for `uint8`), widen or combine them across mixed widths, and store narrowed or widened integer results
- **THEN** every output equals eager CUDA bit for bit, preserving sign extension for signed dtypes, zero extension for `uint8`, and two's-complement wrapping on narrowing stores

#### Scenario: Float-to-integer storage conversions and policy classification

- **WHEN** kernels convert `float32`, `float16`, and `bfloat16` tensors directly to `int8`, `int16`, `int32`, and `uint8` storage and back over finite in-range fractions (documented truncation-toward-zero semantics) as well as out-of-range values, `±inf`, and `NaN` (observed target-specific wrapping on eager CUDA vs. saturation on Triton)
- **THEN** finite in-range conversions match documented truncation semantics, exceptional conversions match eager CUDA under this backend's intentional compatibility policy (`integer-arithmetic`), and tests explicitly classify documented semantics, observed target-specific behavior, and intentional compatibility choices

#### Scenario: Exact encoded-bit storage bitcasts

- **WHEN** kernels execute `to_dtype_bitcast` directly between stored tensors (`float32 <-> int32`, `float16 <-> int16`, `bfloat16 <-> int16`, and `int8 <-> uint8`) on inputs covering `+0.0`, `-0.0`, subnormals, `±inf`, and relevant `NaN` bit patterns
- **THEN** `float32 <-> int32` and `int8 <-> uint8` preserve exact encoded bit patterns (including signed zeros and `NaN` payloads), and `float16`/`bfloat16 <-> int16` preserve exact bits for all finite/infinite values and signed zeros while explicitly documenting half-precision `NaN` canonicalization tracked under bead `ddu`

#### Scenario: Masked fills and index-generated narrow integer outputs

- **WHEN** `F.pad(..., mode="constant")`, `torch.where`, `torch.arange(..., dtype=torch.int32)`, and `torch.full(..., dtype=torch.uint8)` compile into narrow integer outputs
- **THEN** every output equals eager CUDA bit for bit

### Requirement: Vectorized narrow integer memory operations and runtime ABI validation

Pointwise kernels over contiguous aligned `int8`, `int16`, `int32`, and `uint8` buffers SHALL support vectorized transactions within the 16-byte transaction limit and cataloged widths, matching scalar execution across aligned, unaligned, and tail extents. The runtime SHALL enforce exact dtype, byte-span, layout, alignment, and aliasing guards for narrow integer tensors.

#### Scenario: Scalar and vectorized equivalence across tails and alignments

- **WHEN** representative `int8`, `int16`, `int32`, and `uint8` pointwise kernels run across extents that are multiples and non-multiples of the vector width, and across aligned and shifted sub-slice pointers
- **THEN** vectorized and scalar plans produce identical bits matching eager CUDA, and misaligned pointers never select an unaligned vector transaction

#### Scenario: Runtime ABI rejects narrow integer dtype and span mismatches

- **WHEN** a compiled narrow-integer kernel is launched with a tensor of a different integer width or signedness (such as `int8` passed for `uint8` or `int32` passed for `int64`), or with an undersized storage span or overlapping output alias
- **THEN** the runtime refuses the launch with a contract error naming the mismatch rather than executing

### Requirement: Public int32 indexing operators and internal narrow-integer address expressions

Public indexing ops (`x[idx]`, `index_select`, `F.embedding`, `gather`) SHALL admit `int32` indices preserving per-op negative-index rules (`x[idx]` wraps; `F.embedding`/`gather` trap OOB) and `uint8` masks. Compiled `index_select` negative wrapping is an upstream PyTorch `torch._decomp` eager-vs-compiled discrepancy matching Triton and SHALL NOT alter backend bounds checks. Internal `indirect_indexing` SHALL widen narrow ints to `int64` before the `[0, size)` check. Direct non-atomic stores SHALL admit all storage dtypes; `atomic_add` stays `float32`.

#### Scenario: Public int32 indexing preserves per-operator negative-index semantics

- **WHEN** `x[idx]` (including negative indices wrapped to `[0, N)`), `torch.index_select(x, 0, idx)`, `F.embedding(idx, weight)`, and `torch.gather(x, 0, idx)` are compiled with `int32` index tensors over both floating-point and narrow-integer value tables
- **THEN** every valid index matches eager CUDA bit for bit, `x[idx]` preserves negative-index wrapping, non-wrapping operators (`F.embedding`, `gather`) reject negative and upper-OOB indices via device bounds checks without unchecked memory accesses, and compiled `torch.index_select` matches Inductor+Triton's decomposed negative-index wrapping (classified as an upstream eager-versus-compiled discrepancy on pinned PyTorch)

#### Scenario: Public uint8 mask semantics and rejected narrow index dtypes are preserved

- **WHEN** `x[uint8_mask]` runs on the pinned PyTorch build, or `index_select`/`F.embedding`/`gather` are called with `int8`/`int16`/`uint8` indices
- **THEN** `uint8` advanced indexing is never misclassified as integer indexing (preserving PyTorch mask semantics), and no requirement is imposed to accept `int8`/`int16`/`uint8` direct indices on public operators that eager CUDA rejects

#### Scenario: Internal narrow-integer indirect and address expressions

- **WHEN** internal kernel IR or descriptor/codegen paths widen `int8`, `int16`, `int32`, or `uint8` values into indirect or direct address expressions (including `uint8` values `>= 128` and negative signed values)
- **THEN** signed widths sign-extend and `uint8` zero-extends to `int64` before the `[0, size)` `RequireOp` bounds check, matching exact integer address values and catching out-of-range indices on device

### Requirement: Direct non-indirect integer buffers in reduction kernels

Float-accumulated reduction kernels SHALL admit direct `int8`, `int16`, `int32`, `uint8`, and `int64` storage buffers across native and CubeK fused/composed paths. Float reduction outputs SHALL satisfy the float32 reduction band; non-reduced integer outputs SHALL match eager bit for bit. Indirect reductions (`4z8.25`) and integer combiners (`4x9.18`) SHALL stay refused by name.

#### Scenario: Integer storage cast to float and reduced

- **WHEN** `x.float().sum(-1)` and `(x.float() * scale).sum(-1)` are compiled for `int8`, `int16`, `int32`, `uint8`, and `int64` tensors (both standalone reductions and composed reductions with per-element consumer outputs)
- **THEN** they compile and run without rejection, matching eager CUDA and Inductor+Triton within the float32 reduction accuracy band

#### Scenario: Non-reduced integer outputs are checked bit for bit

- **WHEN** a reduction kernel produces a non-reduced `int8`, `int16`, `int32`, `uint8`, or `int64` output alongside a floating-point reduction
- **THEN** the integer output matches eager CUDA bit for bit (never evaluated with floating-point tolerances)

#### Scenario: Out-of-scope reduction constructs stay refused

- **WHEN** a reduction kernel uses indirect indexing (`4z8.25`) or requests an integer reduction combiner such as `x_int32.sum(-1)` (`4x9.18`)
- **THEN** compilation refuses it with the unsupported-capability error naming indirect reduction or the unsupported integer reduction

### Requirement: Narrow integer kernels meet the Triton performance floor

On representative narrow-integer pointwise kernels (`int32`, `int16`, `int8`, and `uint8` elementwise arithmetic and casts at 4M elements), CubeCL kernel duration SHALL NOT be measurably slower than Inductor+Triton on the RTX 3080 and confirmed on the RTX 3090 under the repository's timing methodology, or any gap SHALL be fixed in scope or recorded on a bead with its SASS/bandwidth explanation if fixing it requires a broader architectural change.

#### Scenario: Dual-GPU timing against Inductor+Triton

- **WHEN** representative 4M-element `int32`, `int16`, `int8`, and `uint8` kernels are timed under CubeCL and Inductor+Triton on RTX 3080 and confirmed on RTX 3090 with warm clocks
- **THEN** each CubeCL kernel matches Triton within run-to-run spread or beats it, or any remaining gap (such as 8-byte vs 16-byte 1-byte vector width) is documented with profiler/SASS evidence and tracked on a bead
