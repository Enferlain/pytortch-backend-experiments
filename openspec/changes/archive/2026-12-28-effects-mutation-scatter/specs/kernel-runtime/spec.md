# kernel-runtime Specification Delta

## ADDED Requirements

### Requirement: Read-write, partial-write, and indirect-store launch validation

Launch validation SHALL treat `"read_write"` buffers as writable outputs in the unified `i != j` aliasing check, SHALL enforce injective strided layouts on all non-empty writable buffers, SHALL prove inter-thread coordinate injectivity and address confinement over the active iteration domain for `"read_write"` and `"partial_write"` buffers, and SHALL enforce layout and byte-bounds guards without requiring `tensor.numel() == kernel_numel` on those targets.

#### Scenario: Read-write parameter aliasing with other inputs and distinct writable buffers

- **WHEN** a kernel with a `"read_write"` buffer is launched with an injective tensor disjoint from all other parameters `j != i`, versus sharing storage with a read-only parameter `j != i`, versus sharing storage with another distinct writable parameter `j != i` (`"write"` or `"read_write"`)
- **THEN** the disjoint launch succeeds in place, sharing storage with any read-only parameter `j != i` (regardless of slice offset) is refused with an aliasing error, and sharing storage with another distinct writable parameter `j != i` is permitted only when their accessed byte sets are provably disjoint (and refused otherwise)

#### Scenario: Strided-layout injectivity, coordinate injectivity, and address confinement

- **WHEN** a `"read_write"` or `"partial_write"` kernel is launched on a broadcast view (`stride == 0` on a dim with `size > 1`), an internally overlapping `as_strided` view, a colliding index expression (such as `constant(0)` or `linear % 2`), or a logical extent exceeding the buffer's confined footprint (such as `numel = 8` on a 4-element linear buffer)
- **THEN** launch validation refuses execution with a `LaunchContractError` before GPU submission

#### Scenario: Partial-write, read-write, and indirect-store extent guards

- **WHEN** a kernel writes a `"read_write"`, `"partial_write"`, `atomic_add`, or indirect-store buffer whose full tensor element count exceeds the kernel's logical extent
- **THEN** launch validation does not require `tensor.numel() == kernel_numel`, while still enforcing exact `(size, stride, offset)` layout guards, byte storage bounds from `storage_offset`, injective strided layout checks, and (for `"read_write"` / `"partial_write"`) coordinate injectivity and address confinement

#### Scenario: Warm dispatch re-validates storage aliasing on identical alignment

- **WHEN** a warm compiled `"read_write"` kernel hits its fast-dispatch cache on a subsequent call with identical pointer alignment classes but aliased storage between distinct parameters `i != j`
- **THEN** launch validation still executes on every call and refuses the aliased launch before GPU submission
