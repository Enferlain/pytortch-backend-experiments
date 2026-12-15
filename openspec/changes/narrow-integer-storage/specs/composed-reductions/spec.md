# Spec Delta

## ADDED Requirements

### Requirement: Direct non-indirect integer storage buffers in composed reductions

Composed and fused ecosystem reductions with floating-point accumulators SHALL admit direct `int8`, `int16`, `int32`, `uint8`, and `int64` storage buffers, preserving mixed-width alignment, strided storage, and alias/store-footprint guarantees. Non-reduced integer outputs SHALL match eager CUDA bit for bit. Indirect reductions (`4z8.25`) and integer combiners (`4x9.18`) SHALL stay refused.

#### Scenario: Dequantized integer input reduced through the ecosystem path

- **WHEN** `(x_int8.float() * scale).sum(-1)` or a composed row normalization reading an `int8`, `uint8`, `int16`, `int32`, or `int64` input buffer cast to `float32` is compiled on a supported contiguous layout
- **THEN** the ecosystem fused or composed reduction candidate executes directly through the bridge and matches eager CUDA and Inductor+Triton within the float32 reduction accuracy band

#### Scenario: Non-reduced integer outputs with mixed widths, strided storage, and alias guards

- **WHEN** a composed reduction writes a non-reduced per-element or outer-scope integer output (`int8`, `int16`, `int32`, `uint8`, or `int64`) alongside floating-point buffers — including mixed element widths, strided output views, disjoint shared-storage slices, and overlapping alias negative controls
- **THEN** the integer output matches eager CUDA bit for bit (without floating-point tolerances), mixed-width buffer vectorization and alignment checks honor each buffer's element size, disjoint strided views succeed, and overlapping or unconfined output aliases are refused under the existing store-footprint and aliasing contract
