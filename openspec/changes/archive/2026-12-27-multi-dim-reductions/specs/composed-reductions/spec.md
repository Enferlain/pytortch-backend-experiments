# Spec Delta

## ADDED Requirements

### Requirement: Multi-segment physical reduction layouts and inner-segment-proven vectorization

Generic ecosystem composed reductions (`COMPOSED_REDUCE`) SHALL support non-overlapping
multi-segment physical reduction layouts whose innermost reduction segment has unit stride and
whose segment product equals `reduction_extent`. Vector load/store widths SHALL be proven against
inner-segment extents, segment and outer strides, and pointer alignment — never solely total
reduction extent.

#### Scenario: Vectorized CubeK composed reduction on aligned multi-segment layouts

- **WHEN** a multi-segment reduction with an aligned contiguous innermost segment (such as SDXL Conv2d bias gradient `(2, 320, 64, 64)` reducing `(N, H, W)` with physical reduction dims `[2, 4096]` and strides `[1310720, 1]`, or a fused epilogue over `sum(dim=(0, 2, 3))`) runs under `COMPOSED_REDUCE`
- **THEN** CubeK prepares and executes the multi-axis composed problem with vectorization admitted by the true multi-dimensional geometry (`ElemAlignment`) and segmented index proof, matching eager PyTorch and Inductor+Triton

#### Scenario: Vectorization capped at inner-segment boundary and real segment stride

- **WHEN** a multi-segment reduction has total reduction extent divisible by 4 but an inner segment extent or outer/segment stride not divisible by 4 (such as reduction dims `[2, 6]` with strides `[100, 1]`, dims `[2, 4]` with strides `[6, 1]`, or odd inner segment `3x5 = 15`)
- **THEN** vector width is strictly bounded by `gcd` of the inner-segment extent, all outer and segment strides, and pointer alignment (never crossing a segment boundary or emitting a misaligned vector load/store), and outputs satisfy the combiner's numerical contract against eager CUDA and Inductor+Triton

#### Scenario: Dynamic equal-extent segment transitions revalidate prepared launches

- **WHEN** a dynamic-shape composed reduction runs on two shapes with identical total `reduction_extent` but different inner-segment geometries (such as `[3, 4]` followed by `[2, 6]`, both extent `12`)
- **THEN** host-side prepared-launch revalidation detects the incompatible inner-segment vector plan and prepares a safe realization rather than reusing a wider vector kernel across segment boundaries

#### Scenario: Per-chunk address recomputation when buffer vector width is narrower than line lanes

- **WHEN** a composed kernel with multi-segment indexing lowers a load or store whose safe buffer vector width `per` is smaller than the kernel's `lanes`
- **THEN** each `per`-element vector chunk evaluates the segmented index at its own chunk start `r_base + chunk * per` rather than assuming contiguous offsets across chunks, preventing cross-segment reads or writes

#### Scenario: Non-contiguous innermost reduction stride stays off composed path

- **WHEN** a multi-dimensional reduction has an innermost reduction stride greater than 1 (such as strided column `sum(dim=(0, 1))` on `(N, C, H, W)`)
- **THEN** composed-reduction legality refuses it with an explicit non-contiguous layout reason and execution routes cleanly through native reduction plans without miscompiled vector accesses
