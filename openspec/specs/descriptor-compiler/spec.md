# descriptor-compiler Specification

## Purpose
Compiles semantic kernel descriptors and physical plans into runtime kernel artifacts through
CubeCL, deterministically and only from the audited CubeCL source. It binds each descriptor's
symbolic sizes, strides and offsets into the artifact's launch contract.

## Requirements

### Requirement: Deterministic compilation

Compiling the same descriptor and physical plan with the same compiler build and toolchain SHALL
produce byte-identical CubeCL IR, CUDA source and PTX, including when the compilations run in
separate compiler processes and the kernel declares several shared-memory arrays.

#### Scenario: Recompile from an empty cache

- **WHEN** the same descriptor is compiled twice with empty caches
- **THEN** both compilations produce identical IR, CUDA and PTX bytes

#### Scenario: Several shared arrays across compiler processes

- **WHEN** a Welford descriptor whose plan declares three shared arrays is compiled three times, each in a fresh compiler process with an empty cache
- **THEN** all three compilations produce identical IR, CUDA and PTX bytes

### Requirement: Descriptor binding into the launch contract

The compiler SHALL produce, for each artifact, launch parameters and tensor guards derived from the
descriptor's symbolic sizes, strides, offsets and element count. The runtime SHALL need no
descriptor knowledge to launch or validate it.

#### Scenario: Symbolic extents at launch

- **WHEN** a dynamic-shape descriptor's artifact is launched with concrete tensors of a newly seen extent within its guards
- **THEN** the bound launch parameters equal those Stage 5 computed for the same descriptor and tensors

### Requirement: Malformed descriptor rejection

The compiler SHALL reject a descriptor that doesn't conform to its schema with an error, and SHALL
NOT produce an artifact.

#### Scenario: Missing or inconsistent fields

- **WHEN** a descriptor lacks a required field or declares inconsistent buffers
- **THEN** compilation fails with an error naming the problem, and nothing is written to the cache

### Requirement: Audited CubeCL source only

The compiler and the runtime bridge SHALL build only from the audited CubeCL source pin and patch
stack (the floating-point patch and the bridge's runtime changes) and from the audited CubeK source
pin and its own patch stack, SHALL refuse when either source differs from its state, and SHALL record both states in each
artifact's provenance and in each bridged kernel's selection records. Code copied from CubeCL into
this repository SHALL record the upstream revision it was copied from and every local change to it,
and SHALL be covered by the compiler binary digest in each artifact's provenance.

#### Scenario: Unexpected CubeCL modification

- **WHEN** the CubeCL source contains changes outside the audited patch stack (checked against a temporary copy or fake checkout, never the real one)
- **THEN** the build or compilation is refused with an error identifying the mismatch, and no artifact is produced

#### Scenario: Unexpected CubeK state

- **WHEN** the CubeK checkout is at another revision than its pin, or has changes outside its audited patch stack (checked against a temporary copy or fake checkout, never the real one)
- **THEN** the bridge build is refused with an error identifying the mismatch

#### Scenario: Copied code changed

- **WHEN** a file of the copied crate changes
- **THEN** the compiler binary digest changes, so artifacts built before the change are not reused

#### Scenario: Copy traceable to upstream

- **WHEN** the copied crate is compared with the recorded upstream revision
- **THEN** every difference appears in its record of local changes

### Requirement: Layer dependency

The descriptor compiler SHALL depend only on the runtime layer. It SHALL NOT import the Inductor or
custom-op front ends, Inductor, Dynamo or the overlay.

#### Scenario: Compile without Inductor

- **WHEN** a fresh process compiles and launches a hand-authored descriptor
- **THEN** no `torch._inductor`, `torch._dynamo` or front-end module is loaded
