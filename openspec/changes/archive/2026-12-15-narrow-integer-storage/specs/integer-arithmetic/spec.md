# Spec Delta

## MODIFIED Requirements

### Requirement: Out-of-scope integer work is rejected by name

Unsigned integer storage beyond `uint8` (`uint16`, `uint32`, `uint64`), integer reductions, and op-level bool `add`/`sub`/`mul`/`neg` SHALL be rejected with the unsupported-capability error, and a reason that names the dtype or op. Storage of `bool`, `int8`, `int16`, `int32`, `int64`, and `uint8` SHALL be admitted. Aten bool `add` and `mul` SHALL compile, as the logical or/and Inductor lowers them to.

#### Scenario: Integer sum

- **WHEN** `x.to(torch.int64).sum(-1)` or `x_int32.sum(-1)` is compiled
- **THEN** the backend raises the unsupported-capability error naming the integer reduction, and no kernel is cached

#### Scenario: Unsupported unsigned storage width

- **WHEN** a graph takes or writes a `uint16`, `uint32`, or `uint64` tensor
- **THEN** the backend raises the unsupported-capability error naming the unsupported storage dtype

#### Scenario: Bool add and mul

- **WHEN** `a + b` and `a * b` are compiled for bool tensors
- **THEN** they equal eager's logical or and and
