> **Non-normative discussion material:** This file preserves raw background exploration messages on numerical types, quantization, SDNQ, and BluFlow-Trainer. It is **not** a normative specification or architectural commitment; the authoritative baseline audit and dual-track charter live in [`docs/numerical-types-audit.md`](numerical-types-audit.md), tracked in Beads (`4x9.11` / `uaj`) and OpenSpec specs/changes.

# 1

I think dtype is potentially one of the largest remaining areas of the project, particularly if we look at CubeCL as a general PyTorch compute backend rather than exclusively as an Inductor kernel generator.

I'd frame this as **numerical types, representation, precision and execution semantics**, rather than simply adding support for more dtypes.

We've already established a reasonable foundation through the Stage 2 dtype work, floating-point hardening, integer work, reduction accumulation experiments and `4x9.3`. But those primarily established that certain operations and execution paths work correctly. They don't necessarily establish a comprehensive type system that can accommodate future workloads, devices and numerical formats.

## **1. The different meanings of dtype**

The first thing I'd investigate is how different systems distinguish the various types involved in a computation.

Conceptual roles of numerical types. They need not be identical or represented by the same type abstraction.

For example:

| Computation               | Storage                           | Arithmetic / operands | Accumulation | Output       |
| ------------------------- | --------------------------------- | --------------------- | ------------ | ------------ |
| BF16 pointwise            | BF16                              | FP32                  | —            | BF16         |
| FP16 reduction            | FP16                              | FP32                  | FP32         | FP16         |
| TF32 matmul               | FP32                              | TF32 operands         | FP32         | FP32         |
| INT8 matmul               | INT8                              | INT8 operands         | INT32        | Configurable |
| Quantized linear          | Packed INT4                       | Dequantized BF16      | FP32         | BF16         |
| Mixed-precision optimizer | BF16 weights, FP32 master weights | FP32                  | FP32         | Multiple     |

These are illustrative configurations, not universal rules for those operations.

TF32 is an especially good example of why dtype alone isn't enough: FP32 tensors can participate in computation using reduced-precision multiplication without changing their declared tensor dtype.

Similarly, MXFP4 is not merely a four-bit floating-point tensor. It involves packed values, separate scales and a block structure. TorchAO already distinguishes primitive dtypes from these derived formats.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://docs.pytorch.org\&sz=32)

torchao 0.17 documentation+1



I'd want to establish which of these concepts CubeCL, CubeK and our own interfaces already distinguish, where they conflate them, and whether those distinctions survive compilation.

## **2. Numerical formats worth investigating**

I wouldn't restrict the investigation to whatever dtypes PyTorch currently supports in ordinary eager operations.

| Family                     | Formats to investigate                     | Main considerations                           |
| -------------------------- | ------------------------------------------ | --------------------------------------------- |
| Boolean                    | Bool, predicates, packed masks             | Representation versus logical values          |
| Signed integers            | INT8/16/32/64, sub-byte integers           | Overflow, widening, signedness                |
| Unsigned integers          | UINT8/16/32/64, sub-byte integers          | Promotion, bitwise operations, indexing       |
| Standard floating point    | FP16, FP32, FP64                           | IEEE semantics and hardware support           |
| Alternative floating point | BF16, TF32, Flex32                         | Range, precision, arithmetic policies         |
| FP8                        | E4M3, E5M2, FN/FNUZ variants               | Encoding differences, saturation, scaling     |
| Sub-byte floating point    | FP4, FP6                                   | Packing, conversions, specialized computation |
| Microscaling               | MXFP4, MXFP6, MXFP8, MXINT8                | Block scaling and metadata                    |
| Vendor-specific formats    | NVFP4 and similar                          | Specialized layouts and execution constraints |
| Complex numbers            | Complex32/64/128                           | Component arithmetic, conjugation, storage    |
| Quantized representations  | INT2/3/4/8, NF4, codebook formats          | Dequantization, grouping, zero points         |
| Extended precision         | Double-double, compensated arithmetic      | Numerical accuracy and emulation              |
| Experimental               | Posits, logarithmic formats, custom floats | Extensibility of the architecture             |

The last two aren't immediate implementation targets. They're useful for testing whether our abstractions make unnecessary assumptions about numerical representation.

PyTorch already has shell dtypes for formats with restricted operation support, and explicitly leaves promotion undefined for shell dtypes as a general category. That suggests we should avoid treating support for every type as an obligation to support every operation.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://docs.pytorch.org\&sz=32)

PyTorch main documentation+1



## **3. Type semantics and promotion**

This is where I'd investigate PyTorch itself, not just Inductor.

There are several distinct sources of numerical behavior:

| PyTorch component   | What to investigate                                       |
| ------------------- | --------------------------------------------------------- |
| `ScalarType`        | Type identity, classification and promotion tables        |
| `TensorIterator`    | Common dtype selection, conversions and output casting    |
| `OpMathType`        | Internal arithmetic precision                             |
| `AccumulateType`    | Accumulator precision, including device-dependent choices |
| ATen native kernels | Operation-specific exceptions                             |
| Prims / references  | Explicit promotion and reference semantics                |
| Decompositions      | Precision preservation across rewritten operations        |
| Autocast            | Operation-specific mixed-precision policy                 |
| Autograd            | Gradient types and backward precision                     |
| Inductor            | Propagation, fusion and lowering of those decisions       |

These are separate mechanisms in PyTorch's implementation.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+5



Some particularly interesting cases:

- Tensor–tensor versus tensor–Python-scalar promotion.
- Zero-dimensional tensors versus scalar constants.
- Default dtype changes and literal precision.
- Explicit `dtype=`, `out=` and in-place operations.
- Integer true division versus floor division.
- Mixed signed and unsigned arithmetic.
- Intermediate rounding in fused kernels.
- Complex-to-real conversions.
- Autocast interaction with explicitly requested precision.
- Reduction-specific accumulator and result types.

### **Intermediate rounding and fusion**

Consider three operations on BF16 tensors:

```
a = x * yb = a + zc = torch.sigmoid(b)
```

Several possible numerical execution strategies exist:

Materialized BF16 intermediates

Fused computation retaining FP32

Both strategies produce BF16 output, but can produce different numerical results.

The interesting question is not simply which is more accurate. It's **where rounding is semantically required, where its elimination is permitted, and who makes that decision**.

This applies to CubeCL compiler optimizations independently of Inductor.

## **4. Conversion semantics and floating-point behavior**

I'd give conversions their own substantial investigation. Casting isn't just a mechanical operation between two types.

| Concern       | Questions                                                               |
| ------------- | ----------------------------------------------------------------------- |
| Rounding      | Nearest-even, toward zero, directed, stochastic                         |
| Overflow      | Wrap, saturate, infinity, error                                         |
| Underflow     | Subnormal preservation or flush-to-zero                                 |
| NaN           | Canonicalization, propagation, payload preservation                     |
| Infinity      | Supported representation and conversion behavior                        |
| Signed zero   | Preservation through casts and optimizations                            |
| Bitcasting    | Bit reinterpretation versus numerical conversion                        |
| Narrowing     | Precision loss, range loss, double rounding                             |
| FMA           | Contracted versus separately rounded arithmetic                         |
| Approximation | Explicit approximate operations versus compiler-selected approximations |

This should extend the work we did on floating-point hardening and transcendental operations rather than duplicate it.

NVIDIA's PTX ISA exposes different rounding, saturation and flush-to-zero modifiers, while some instructions have format- and architecture-specific behavior.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://docs.nvidia.com\&sz=32)

PTX ISA 9.4 documentation+1



We should investigate whether CubeCL can express those distinctions before determining whether every backend can implement them.

A conversion matrix would be useful here, but it should record semantics, not just whether a cast compiles.

## **5. Physical storage, packing and memory semantics**

This is an area that becomes much more important once we move beyond conventional floating-point tensors.

Examples of physical storage

Schematic representations; the last row illustrates metadata, not a particular standardized block size.

We'd need to investigate:

- Logical element size versus physical storage size.
- Byte-, element- and bit-level offsets.
- Alignment requirements and vectorized access.
- Strided views of packed data.
- Reinterpretation and aliasing between types.
- Sub-byte writes and read-modify-write races.
- Tail handling for incomplete packed words or blocks.
- Layout transformations and prepacked weights.
- Multi-buffer representations containing values, scales, zero points or codebooks.
- Memory interoperability and ownership.

Given the recent `g8b` strided-view alias work, this is particularly relevant. A proof that a conventional strided tensor store stays within its declared layout doesn't automatically establish the same thing for packed values sharing a storage word.

We should also investigate DLPack here. Its specification now explicitly describes sub-byte packing and element bit order, making it a useful interoperability reference.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://dmlc.github.io\&sz=32)

DLPack 0.6.0 documentation



## **6. Quantization as a separate domain**

I'd avoid implementing quantization as a collection of special-case integer dtypes.

A more general investigation would consider:

| Dimension            | Variants                                                             |
| -------------------- | -------------------------------------------------------------------- |
| Value representation | Integer, floating-point, nonuniform codebook                         |
| Scaling              | Per-tensor, channel, row, group, block                               |
| Zero point           | Symmetric, asymmetric                                                |
| Scale representation | FP32, FP16, BF16, FP8, power-of-two                                  |
| Quantization timing  | Static, dynamic, delayed                                             |
| Operand selection    | Weight-only, activation-only, both                                   |
| Execution            | Dequantize-first, fused dequantization, native low-precision compute |
| Training             | Fake quantization, QAT, straight-through estimators                  |
| Layout               | Contiguous, interleaved, tiled, hardware-specific                    |

And then study the operations that actually manipulate these representations: quantization, dequantization, scale estimation, requantization, fused GEMM, reductions and layout conversion.

CubeK is already a relevant source here. It contains quantization kernels and advertises symmetric, per-block, per-tensor, integer and FP4 support. TorchAO provides the corresponding PyTorch-facing tensor representations and integration mechanisms.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+3



I'd investigate reusing these systems before designing another quantization implementation.

## **7. Precision throughout training**

This is another area where going beyond Inductor becomes particularly worthwhile for us, given the eventual trainer integration.

Precision can differ at practically every point in a training step.

| Component                 | Possible precision decisions                     |
| ------------------------- | ------------------------------------------------ |
| Model parameters          | FP32, BF16, FP16, FP8, quantized                 |
| Master parameters         | FP32 or absent                                   |
| Forward activations       | Mixed precision, dynamically scaled              |
| Saved activations         | Original or compressed representation            |
| Backward arithmetic       | Independently selected precision                 |
| Gradients                 | Parameter dtype or higher-precision storage      |
| Gradient accumulation     | FP32 or alternative accumulators                 |
| Optimizer state           | FP32, BF16, blockwise INT8 or lower              |
| Parameter updates         | FP32 arithmetic, potentially stochastic rounding |
| Gradient clipping         | Higher-precision norms and reductions            |
| Distributed communication | Independent communication dtype                  |

This introduces stateful numerical mechanisms that don't fit into a simple operator dtype mapping:

- Dynamic loss scaling and nonfinite detection.
- FP8 `amax` history and scale updates.
- Stochastic rounding and its RNG requirements.
- Quantized optimizer state.
- Error-feedback and residual accumulation.
- Precision differences between forward and backward.
- Reproducibility across recomputation and checkpointing.

For diffusion training specifically, I'd also investigate precision-sensitive timestep and noise schedules, normalization statistics, loss weighting, attention, VAE execution and LoRA parameter updates.

Even when these remain framework-level policies, the backend needs primitives that can execute them correctly and efficiently.

## **8. Hardware capabilities and portability**

We should distinguish **representable**, **computable**, **natively accelerated**, and **efficient**.

Those are four different properties.

A backend might:

- Store FP8 without supporting FP8 arithmetic.
- Convert FP8 to FP32 and compute using ordinary instructions.
- Support FP8 only through matrix instructions.
- Support BF16 scalar arithmetic but lack efficient vector operations.
- Support FP64 with extremely poor throughput.
- Emulate INT64 where native instructions are unavailable.

The capability model should probably be operation-specific rather than a simple `supports_dtype` flag.

An illustrative capability inventory:

| Capability           | Granularity                               |
| -------------------- | ----------------------------------------- |
| Storage              | Format and layout                         |
| Conversion           | Source, destination, rounding policy      |
| Arithmetic           | Operation and operand types               |
| Vectorization        | Element type, width, alignment            |
| Matrix instructions  | Operand, accumulator and tile combination |
| Atomics              | Operation, type and memory scope          |
| Subgroup operations  | Type and execution width                  |
| Shared memory        | Representation and alignment              |
| Numerical guarantees | Rounding, approximation, denormals        |
| Emulation            | Available strategy and expected cost      |

### **Hardware targets**

| Target              | Main questions                                              |
| ------------------- | ----------------------------------------------------------- |
| NVIDIA Ampere       | Existing baseline; BF16, FP16, TF32, software low-bit paths |
| NVIDIA Ada / Hopper | Native FP8 paths and differing instruction capabilities     |
| NVIDIA Blackwell    | FP4 and block-scaled matrix operations                      |
| AMD RDNA / CDNA     | FP8 variants, MFMA/WMMA, wave-level behavior                |
| Intel Xe            | XMX and supported operand combinations                      |
| Apple Silicon       | Metal arithmetic, SIMD groups and matrix capabilities       |
| Vulkan / SPIR-V     | Feature negotiation and optional type capabilities          |
| WebGPU / WGSL       | Restricted native numerical types and emulation             |
| CPU                 | Scalar, SIMD and architecture-specific arithmetic           |

CubeCL already has a backend-specific feature model and distinguishes implementation-dependent `Flex32` from ordinary floating-point types. I'd inspect how far that model can be extended before proposing a new capability abstraction.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub



Our RTX 3090 and RTX 3080 are useful for establishing both native Ampere behavior and software implementation paths for formats without native acceleration. Actual native low-precision execution on newer architectures would need separate hardware qualification.

## **9. CubeCL compiler and IR implications**

This might be the most important part from a long-term architectural perspective.

I'd audit the complete lifetime of a numerical type:

| Layer             | Investigation                                                |
| ----------------- | ------------------------------------------------------------ |
| Frontend          | Type traits, generics, literals, constants                   |
| Expansion         | Type specialization and conversion insertion                 |
| IR                | Element types, vectors, casts, operation constraints         |
| Optimizer         | Constant folding, algebraic simplification, cast elimination |
| Physical planning | Register use, vector width, shared-memory layout             |
| Code generation   | Native types, instructions, intrinsics, emulation            |
| Runtime           | Argument ABI, allocation size, alignment                     |
| CubeK             | Operand types, accumulators, staging, destination types      |
| PyTorch bridge    | Type mapping, storage ownership, views                       |
| Compilation cache | Type identity, numerical policy, target capabilities         |

Important questions include whether:

- Constants retain their original semantics during compiler transformations.
- Signedness survives every lowering.
- Casts are distinguishable from bitcasts.
- Packed formats require native IR types or can be expressed using ordinary storage types.
- Storage type and computation type can be selected independently.
- Fast-math permissions are explicit enough.
- Specialized kernels can select different accumulator types.
- New formats require modifying every compiler component.
- Unsupported operations are rejected before reaching backend code generation.
- Cache keys distinguish all precision-related decisions.

I'd compare CubeCL's approach against MLIR/LLVM, particularly the distinction between primitive numerical types, complex types, vectors, memory representations and quantized types. MLIR already represents a much broader collection of primitive floating-point formats than traditional GPU shading languages.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://mlir.llvm.org\&sz=32)

MLIR



Not because we necessarily want to copy MLIR, but because it can reveal distinctions our current architecture might be missing.

## **10. Numerical accuracy and algorithm selection**

Dtype support shouldn't end once arithmetic produces valid outputs.

Our previous reduction investigations already demonstrated that the old scalar implementation was not automatically a valid numerical ground truth, and that reduction topology can materially affect accuracy.

I'd expand that work into a general numerical qualification methodology.

| Technique                     | Relevant applications                            |
| ----------------------------- | ------------------------------------------------ |
| Pairwise summation            | General reductions                               |
| Kahan / Neumaier              | Cancellation-sensitive accumulation              |
| Welford                       | Variance and normalization                       |
| Online log-sum-exp            | Softmax and attention                            |
| Compensated dot product       | Precision-sensitive matrix operations            |
| Higher-precision accumulation | Mixed-precision training                         |
| Stochastic rounding           | Low-precision parameter updates                  |
| Split accumulation            | Tensor-core operations and long reductions       |
| Software extended precision   | Reference computation and specialized algorithms |

The goal isn't to always select the most accurate algorithm. It is to understand the trade-off between numerical error, throughput, memory use, register pressure and reproducibility.

PyTorch itself acknowledges that backend algorithms, accumulation precision and reduction order can lead to different numerical results.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://docs.pytorch.org\&sz=32)

PyTorch main documentation



This suggests at least three distinct forms of validation:

| Validation                 | What it establishes                                         |
| -------------------------- | ----------------------------------------------------------- |
| Semantic correctness       | The implementation respects the required operation contract |
| Implementation correctness | The generated kernel matches its intended algorithm         |
| Numerical qualification    | The algorithm's error is acceptable for its intended use    |

A Triton result is useful as a compatibility reference, but shouldn't automatically be treated as the numerical oracle.

## **11. Performance implications**

I'd also want a dedicated dtype performance investigation rather than relying solely on whole-model benchmarks.

A narrower dtype doesn't necessarily produce a faster kernel.

For example, BF16 storage can halve memory traffic while still requiring FP32 registers for intermediate arithmetic. Packed FP4 can reduce bandwidth substantially but introduce expensive unpacking, scaling and conversion operations.

We should measure:

- Scalar arithmetic throughput.
- Conversion throughput and latency.
- Packed vector instructions.
- Effective memory bandwidth.
- Register usage and occupancy.
- Shared-memory bank conflicts.
- Unpacking and dequantization overhead.
- Tensor-core utilization.
- Atomic contention.
- Fusion opportunities across different types.
- Compiler specialization and code-size growth.
- Compilation and dispatch overhead from additional type variants.

An especially interesting comparison would be **native low-precision arithmetic versus higher-precision computation with low-precision storage**.

Neither should be assumed to be the default winner.

## **12. Testing infrastructure**

Given how much qualification infrastructure we've already built, I'd make dtype testing reusable across the project rather than adding scattered tests for each new format.

### **Numerical qualification dimensions**

Representation

Bit patterns, encoding, packing, layout

Conversion

Source × destination × rounding policy

Operations

Unary, binary, ternary, reductions, atomics

Execution

Direct, fused, prepared, vectorized

Values

Normal, extreme, subnormal, NaN, Inf, signed zero

Memory

Contiguous, strided, aliased, masked, unaligned

Hardware

Native, emulated, unavailable

Workloads

Inference, forward, backward, optimizer

Useful techniques include exhaustive testing of small numerical formats, property-based testing, differential testing, high-precision reference implementations, compiler optimization on/off comparisons, and hardware-specific qualification.

For FP8, there are only 256 possible bit patterns per primitive encoding. Exhaustively testing primitive conversions is quite feasible, and much more informative than testing a handful of randomly generated values.

We'd also want different acceptance criteria: exact bits for reinterpretation and encoding, exact classifications for nonfinite behavior, ULP bounds for suitable floating-point operations, and numerical error bounds for algorithmically different reductions.

## **How I'd organize the research work**

Rather than making one enormous dtype implementation task, I'd establish a dedicated research area with several independent work packages.

| ID  | Research area                                               | Priority           |
| --- | ----------------------------------------------------------- | ------------------ |
| D01 | Numerical type taxonomy and existing architecture inventory | Foundational       |
| D02 | PyTorch type, promotion and arithmetic semantics            | Foundational       |
| D03 | CubeCL type system and IR audit                             | Foundational       |
| D04 | Conversion, rounding and floating-point contracts           | Foundational       |
| D05 | Physical representations, packing and memory safety         | Foundational       |
| D06 | Hardware capability and portability model                   | Foundational       |
| D07 | CubeK mixed-type kernel architecture                        | High               |
| D08 | FP8 and other low-precision floating-point formats          | High               |
| D09 | Quantization and block-scaled representations               | High               |
| D10 | Numerical algorithms and accumulation strategies            | High               |
| D11 | Mixed-precision training and optimizer execution            | High               |
| D12 | Dtype performance characterization                          | High               |
| D13 | Complex numbers and extended integer coverage               | Workload-dependent |
| D14 | Interoperability and external numerical formats             | Medium             |
| D15 | General numerical qualification infrastructure              | Foundational       |
| D16 | Extensible and experimental numerical types                 | Exploratory        |
| D17 | Architecture recommendations and implementation roadmap     | Synthesis          |

### **Existing projects and references worth studying**

| Project                                                                                                                              | What I'd learn from it                                    |
| ------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------- |
| [PyTorch / ATen](https://github.com/pytorch/pytorch?utm_source=chatgpt.com)                                                          | Framework numerical contracts                             |
| [TorchAO](https://github.com/pytorch/ao?utm_source=chatgpt.com)                                                                      | Low-precision tensors, training, quantization             |
| [CubeCL](https://github.com/tracel-ai/cubecl?utm_source=chatgpt.com)                                                                 | Existing compiler type and capability architecture        |
| [CubeK](https://github.com/tracel-ai/cubek?utm_source=chatgpt.com)                                                                   | Mixed-precision kernel implementations                    |
| [Burn](https://github.com/tracel-ai/burn?utm_source=chatgpt.com)                                                                     | CubeCL integration outside PyTorch                        |
| [Triton](https://github.com/triton-lang/triton?utm_source=chatgpt.com)                                                               | GPU type semantics and lowering                           |
| [CUTLASS](https://github.com/NVIDIA/cutlass?utm_source=chatgpt.com)                                                                  | Operand, accumulator, layout and hardware abstractions    |
| [Composable Kernel](https://github.com/ROCm/composable_kernel?utm_source=chatgpt.com)                                                | AMD mixed-precision implementations                       |
| [MLIR](https://mlir.llvm.org/docs/Dialects/Builtin/?utm_source=chatgpt.com)                                                          | Numerical type representation in IR                       |
| [ml_dtypes](https://github.com/jax-ml/ml_dtypes?utm_source=chatgpt.com)                                                              | Software implementations of alternative numerical formats |
| [Transformer Engine](https://github.com/NVIDIA/TransformerEngine?utm_source=chatgpt.com)                                             | Stateful low-precision training                           |
| [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes?utm_source=chatgpt.com)                                       | Quantized optimizers and blockwise representations        |
| [llama.cpp / GGML](https://github.com/ggml-org/llama.cpp?utm_source=chatgpt.com)                                                     | Packed and nonstandard quantization formats               |
| [DLPack](https://dmlc.github.io/dlpack/latest/c_api.html?utm_source=chatgpt.com)                                                     | Physical representation interoperability                  |
| [OCP MX specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf?utm_source=chatgpt.com) | Standardized block-scaled formats                         |

## **Where I'd actually start**

I wouldn't start by implementing FP8, adding every integer type or filling gaps in the Inductor dtype mapping.

I'd start with a **cross-layer inventory of numerical types and semantics**, using the freshly synchronized CubeCL and CubeK revisions as the pinned baseline.

The resulting inventory should tell us:

- What already exists and can be reused.
- What is implemented but not qualified.
- What is expressible but lacks backend support.
- What cannot currently be represented correctly.
- What belongs to PyTorch, our bridge, CubeCL, CubeK or the hardware backend.
- Which limitations are architectural and which are simply missing implementations.

Then we could use representative difficult cases—BF16 intermediate rounding, mixed signed integers, packed FP4, block-scaled FP8, complex arithmetic and low-precision optimizer state—to test the adequacy of the existing architecture.

**I don't necessarily think we need a new type system.** The investigation might establish that CubeCL already has most of the necessary building blocks, with some missing distinctions or incomplete implementations. We should find that out before designing anything.

The scope above is intentionally broader than an Inductor workload census. I've checked relevant upstream documentation and recovered our earlier project decisions, but I haven't yet audited the exact newly pinned source revisions for dtype functionality. Consequently, these are research areas and architectural questions, not confirmed deficiencies in our repository.

---

# 2

Oh, these are **very relevant**, particularly SDNQ. They provide something that was somewhat missing from our previous research outline: actual community implementations of low-precision diffusion training, rather than primarily LLM-oriented numerical formats and quantization research.

The two projects are also directly related. BluFlow uses SDNQ for quantized training.

## **1. SDNQ — SD.Next Quantization Engine**

[Repository](https://github.com/Disty0/sdnq?utm_source=chatgpt.com)

This is probably worth adding as a primary research reference alongside TorchAO, rather than just another example of a quantization library.

According to its README, SDNQ supports:

- **176 storage types**, spanning 1–16 bits, including signed and unsigned integers and floating-point formats.
- Independent weight storage and matrix multiplication precision.
- Hadamard rotations, SVD quantization and Lloyd-Max codebook quantization.
- Double quantization of scaling metadata.
- Full-parameter training with quantized weights, including updates to quantized model weights.
- Quantized optimizer states and stochastic rounding.
- Quantized attention with forward and backward kernels.
- Cross-platform execution using PyTorch, Inductor, Triton and OpenVINO.

The particularly interesting part is that much of SDNQ is written in PyTorch itself and can be compiled using `torch.compile`, although it also includes explicit Triton kernels.

That makes it relevant to **both our compiler backend and the more general CubeCL/CubeK kernel functionality**.

### **SDNQ's type representation is particularly interesting**

I checked its [`common.py`](https://github.com/Disty0/sdnq/blob/main/src/sdnq/common.py?utm_source=chatgpt.com), [`packed_float.py`](https://github.com/Disty0/sdnq/blob/main/src/sdnq/packed_float.py?utm_source=chatgpt.com) and [`training/tensor.py`](https://github.com/Disty0/sdnq/blob/main/src/sdnq/training/tensor.py?utm_source=chatgpt.com).

Its format definitions explicitly distinguish:

| Property        | Purpose                                |
| --------------- | -------------------------------------- |
| `num_bits`      | Encoded value width                    |
| `sign`          | Sign bits                              |
| `exponent`      | Exponent bits                          |
| `mantissa`      | Mantissa bits                          |
| `min`, `max`    | Representable range                    |
| `target_dtype`  | Target encoding                        |
| `torch_dtype`   | PyTorch representation used internally |
| `storage_dtype` | Physical storage type                  |
| `is_packed`     | Whether packing is required            |

It has formats considerably beyond what we were discussing earlier:

| Width | Example floating-point formats |
| ----- | ------------------------------ |
| 8-bit | E1M6, E2M5, E3M4, E4M3, E5M2   |
| 7-bit | E1M5, E2M4, E3M3, E4M2, E5M1   |
| 6-bit | E1M4, E2M3, E3M2, E4M1, E5M0   |
| 5-bit | E1M3, E2M2, E3M1, E4M0         |
| 4-bit | E1M2, E2M1, E3M0               |
| 3-bit | E1M1, E2M0                     |
| 2-bit | E1M0                           |

There are unsigned floating-point variants too.

Most of these are software-defined storage formats, not native hardware arithmetic types. This is precisely why I wanted to investigate separating physical representation from arithmetic type.

One could potentially implement a generic format conversion and packing mechanism in CubeCL rather than adding 176 individual compiler types.

Another interesting part is `SDNQTensor`, a PyTorch tensor subclass implementing:

- `__torch_dispatch__`
- `__tensor_flatten__` and `__tensor_unflatten__`
- Quantized in-place operations and `copy_`
- FSDP pre/post-all-gather hooks
- Operations that can manipulate quantized representations without necessarily fully materializing them

That also makes it a useful investigation target for tensor subclass interoperability, aliasing, mutation and compilation.

## **2. BluFlow-Trainer**

[Repository](https://github.com/bluvoll/BluFlow-Trainer?utm_source=chatgpt.com)

This is interesting for a different reason. It provides actual training workloads and documents failures that a conventional numerical correctness suite could easily miss.

It currently focuses primarily on MOSS-Image, with:

- LoRA, LyCORIS and full-model training.
- Frozen and trainable SDNQ INT8/UINT8 weights.
- Independently quantized text encoders.
- Quantized optimizer state.
- Stochastic rounding.
- Experimental ConvRot INT8 execution.
- Compiled execution, gradient checkpointing and distributed training.

Considering we already have strict MOSS qualification in our backend, this gives us a natural extension of that work.

### **They found a particularly nasty numerical issue**

Their [INT8/UINT8 update-rounding investigation](https://github.com/bluvoll/BluFlow-Trainer/blob/main/docs/sdnq-integer-update-rounding.md?utm_source=chatgpt.com) is absolutely worth reading.

They found that the SDNQ implementation they tested used Gaussian noise with a standard deviation of 0.1 before rounding integer codes.

This strongly favors the nearest integer, causing small optimizer updates to repeatedly disappear.

They replaced it with:

\\[ q=\lfloor x+U(0,1)\rfloor \\]

For a value between two representable integer codes, this selects the upper code with probability proportional to the fractional component.

### **Unbiased stochastic rounding**

Requested value

# **3.20**

3

3.5

4

Expected rounded value

**3.20**

The expectation is preserved for values within the representable range, even though each individual result is an integer.

Their controlled optimizer experiment produced these results:

**Mean directional update preservation**

Original

Corrected

INT8 weights

0.082%

99.78%

INT8 + UINT8 optimizer

0.081%

100.05%

UINT8 weights

0.258%

99.70%

UINT8 + UINT8 optimizer

0.262%

100.08%

Reported results from 20 AdamW steps on a selected weight tensor with fixed gradients. Not a full-model convergence measurement.

That's a spectacular difference. The original implementation preserved less than 0.3% of the requested directional displacement in their probe.

And this is something that could pass a conventional training smoke test: gradients are finite, kernels execute, loss may even decrease, but the parameter updates are almost entirely suppressed.

**Numerical qualification needs to cover state evolution, not merely individual operation outputs.**

**Update:** I also checked SDNQ's current [`quant_utils.py`](https://github.com/Disty0/sdnq/blob/main/src/sdnq/quant_utils.py?utm_source=chatgpt.com). Upstream now uses `weight.add_(torch.rand_like(weight)).floor_()` for integer stochastic rounding. So the historical issue appears to have been addressed upstream in the implementation itself.

### **Their quantized matmul benchmarks are also relevant**

BluFlow published a [controlled comparison](https://github.com/bluvoll/BluFlow-Trainer/blob/main/docs/quantized-matmul-benchmark.md?utm_source=chatgpt.com) of full-parameter Mage-Flow training on an RTX 4090, with 2.871 billion trainable parameters.

### **Peak allocated VRAM**

BF16

18.23 GiB

UINT8 storage

15.97 GiB

INT8 storage + matmul

15.99 GiB

UINT8 storage + matmul

16.11 GiB

### **Median training step time**

BF16

1.570 s

UINT8 storage

1.563 s

INT8 storage + matmul

1.410 s

UINT8 storage + matmul

1.465 s

100 training steps per configuration, without regional model compilation. All configurations used quantized optimizer states.

However, there were substantial differences in the training trajectories:

| Configuration          | Mean absolute loss deviation from BF16 |
| ---------------------- | -------------------------------------- |
| UINT8 storage only     | 1.545%                                 |
| UINT8 storage + matmul | 3.128%                                 |
| INT8 storage + matmul  | 13.181%                                |

Both quantized matmul configurations also failed regional model compilation in the tested software versions due to branching inside SDNQ's custom autograd implementation.

These are useful results because they distinguish storage compression, arithmetic precision, compilation compatibility and training behavior. They're not all the same problem.

## **3. Where these fit into our research**

| Research area                     | SDNQ      | BluFlow   |
| --------------------------------- | --------- | --------- |
| Custom numerical formats          | Very high | Low       |
| Packed representations            | Very high | Medium    |
| Quantization algorithms           | Very high | Medium    |
| Mixed-precision matmul            | Very high | High      |
| PyTorch tensor subclasses         | Very high | Medium    |
| Stochastic rounding               | Very high | Very high |
| Optimizer precision               | Very high | Very high |
| Distributed numerical consistency | High      | High      |
| Real training qualification       | High      | Very high |
| Compiler compatibility            | Very high | High      |
| Hardware portability              | Very high | Medium    |

## **4. What I'd additionally investigate because of these projects**

| Topic                                  | Question                                                                                       |
| -------------------------------------- | ---------------------------------------------------------------------------------------------- |
| Parameterized floating-point encodings | Can we implement arbitrary exponent/mantissa combinations generically?                         |
| Packed integer operations              | Can we efficiently handle awkward widths such as 3, 5 and 7 bits?                              |
| Quantized tensor mutation              | Can we preserve aliasing and in-place semantics through requantization?                        |
| Direct representation operations       | Can operations modify scales or encoded values without full dequantization?                    |
| Fused dequantization                   | Can CubeK consume packed weights directly during matmul?                                       |
| Stochastic rounding                    | Can we preserve statistical properties across compiler optimization and fusion?                |
| RNG semantics                          | Can checkpoint recomputation and distributed replicas remain consistent?                       |
| Quantized optimizer fusion             | Can we fuse dequantization, optimizer arithmetic and requantization?                           |
| Quantization-aware kernel selection    | Can the backend select native or emulated arithmetic independently of storage?                 |
| Longitudinal numerical testing         | Do repeated updates preserve their intended behavior over hundreds or thousands of iterations? |

### **Particularly useful SDNQ source files**

| Source                                                                                                              | Investigation                           |
| ------------------------------------------------------------------------------------------------------------------- | --------------------------------------- |
| [`common.py`](https://github.com/Disty0/sdnq/blob/main/src/sdnq/common.py?utm_source=chatgpt.com)                   | Format definitions and capabilities     |
| [`packed_float.py`](https://github.com/Disty0/sdnq/blob/main/src/sdnq/packed_float.py?utm_source=chatgpt.com)       | Generic floating-point encodings        |
| [`packed_int/`](https://github.com/Disty0/sdnq/tree/main/src/sdnq/packed_int?utm_source=chatgpt.com)                | Arbitrary-width integer packing         |
| [`quant_utils.py`](https://github.com/Disty0/sdnq/blob/main/src/sdnq/quant_utils.py?utm_source=chatgpt.com)         | Numerical transformations and rounding  |
| [`quantizer.py`](https://github.com/Disty0/sdnq/blob/main/src/sdnq/quantizer.py?utm_source=chatgpt.com)             | Quantization architecture               |
| [`training/tensor.py`](https://github.com/Disty0/sdnq/blob/main/src/sdnq/training/tensor.py?utm_source=chatgpt.com) | Tensor representation and dispatch      |
| [`training/layers/`](https://github.com/Disty0/sdnq/tree/main/src/sdnq/training/layers?utm_source=chatgpt.com)      | Quantized forward and backward          |
| [`optim/`](https://github.com/Disty0/sdnq/tree/main/src/sdnq/optim?utm_source=chatgpt.com)                          | Low-precision optimizer implementations |
| [`kernels/`](https://github.com/Disty0/sdnq/tree/main/src/sdnq/kernels?utm_source=chatgpt.com)                      | Explicit Triton and OpenVINO kernels    |

## **5. Potential for our own project**

I can see three distinct opportunities here.

**Compatibility:** Get SDNQ's existing PyTorch implementations compiling through our backend. This would give us a demanding external test suite without having to invent artificial workloads.

**Native acceleration:** Investigate implementing general-purpose packing, conversion, quantization and mixed-precision matrix operations in CubeCL/CubeK. This could eventually replace some of SDNQ's explicit Triton dependencies.

**Trainer integration:** Use the resulting primitives in our own trainer architecture, while keeping numerical policy separate from the execution implementation.

The third point doesn't necessarily require adopting SDNQ wholesale. It could also mean supporting SDNQ alongside TorchAO and other quantization systems through common underlying primitives.

Given our Ampere GPUs, efficient low-precision storage combined with native INT8, BF16 and FP16 computation is immediately relevant, without requiring Blackwell hardware.

**I'd definitely add both repositories to the research corpus.** SDNQ as a primary implementation reference, and BluFlow as an external workload and numerical qualification reference.

I've inspected selected implementation files and documented experiments, but haven't audited all of their kernels or independently reproduced their measurements. The integration opportunities are therefore research candidates, not established compatibility.

---

# 3

This is useful because it establishes the **actual state of our backend**, whereas our last two discussions were about the broader numerical type research space.

I agree with the local investigation's distinction between narrow integers, FP8 storage and FP64 computation. They have substantially different implementation costs.

However, I'd change the scoping decision slightly now that we've discussed the wider research direction.

**We should separate closing&#x20;**`4x9.11`**&#x20;from establishing the backend's longer-term numerical architecture.** The former is a coverage task; the latter is an investigation into how we want numerical types, representations and precision to work across the system.

We shouldn't make one contingent on completing the other, but we also shouldn't implement the former in a way that makes the latter unnecessarily difficult.

## **1. How I'd slice&#x20;**`4x9.11`

I'd actually use **three implementation changes**, rather than the suggested two.

| Change                         | Scope                                            | Nature of work                               |
| ------------------------------ | ------------------------------------------------ | -------------------------------------------- |
| A — Narrow integer storage     | INT8, INT16, INT32, UINT8                        | Extend existing functionality                |
| B — FP8 storage and conversion | E4M3FN, E5M2                                     | Establish low-precision conversion contracts |
| C — FP64 computation           | Storage, arithmetic, transcendentals, reductions | Extend the numerical execution model         |

I wouldn't combine A and B merely because neither requires a new pointwise compute dtype.

Narrow integers are primarily a coverage extension. FP8 introduces questions about encoding, saturation, rounding, hardware emulation and conversion semantics that will recur throughout the wider dtype work.

**FP8 should become our first proper case study for alternative floating-point representations.**

I'd also keep the FP64 index-expression subcase separately identifiable. It doesn't necessarily need to wait for full FP64 tensor support.

## **2. Things I'd challenge in the local findings**

### **"Zero new compute semantics" for narrow integers**

Probably correct at the IR operation level, but there are still numerical semantics at the storage boundary.

I'd explicitly verify:

- Sign extension and zero extension.
- Narrowing and integer wraparound.
- Float-to-integer conversions.
- Intermediate narrowing when operations are fused.
- Mixed-width operands.
- Signedness during comparisons and bitwise operations.
- Vectorized versus scalar conversion equivalence.
- Integer auxiliary outputs of floating-point operations.

The last one is especially relevant to `frexp`, indexing, argmin/argmax and reduction kernels.

There might not be new arithmetic implementations, but there are still new observable behaviors to qualify.

### **"FP8 is strictly load/store/cast/bitcast"**

This is a reasonable **scope restriction for the current pointwise compiler**, but shouldn't become an architectural assumption.

PyTorch classifies FP8 types as shell dtypes with limited operation support. It also exposes scaled matrix multiplication with FP8 operands, and TorchAO uses FP8 matrix operations in both forward and backward training.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://docs.pytorch.org\&sz=32)

PyTorch main documentation+2



We should distinguish:

| Capability                          | Immediate scope        |
| ----------------------------------- | ---------------------- |
| FP8 tensor storage                  | Yes                    |
| FP8 bit reinterpretation            | Yes                    |
| FP8 conversion                      | Yes                    |
| Arithmetic after conversion to FP32 | Yes                    |
| Direct FP8 pointwise arithmetic     | Not required           |
| FP8 matrix operands                 | Separate investigation |
| Scaled FP8 representations          | Separate investigation |

That distinction will matter when we get to CubeK matmul, SDNQ and TorchAO.

### **FP8 saturation is an architectural signal**

The reported discrepancy between PyTorch's behavior and CubeCL's use of `__NV_SATFINITE` is exactly the kind of issue I would want the broader research to uncover.

NVIDIA's own FP8 API documents saturating conversion behavior for its constructors. That doesn't automatically mean those constructors implement every conversion contract required by PyTorch.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://docs.nvidia.com\&sz=32)

docs.nvidia.com+1



The question is whether CubeCL currently provides enough control over conversion semantics, or whether the choice is implicitly embedded in the code generator.

Consider the following conceptual operations:

```
convert(value, FP8_E5M2)
convert_saturating(value, FP8_E5M2)
convert_stochastic(value, FP8_E5M2)
bitcast(value, FP8_E5M2)
```

These are not necessarily equivalent operations, despite producing values with the same destination type.

I wouldn't prescribe this API yet, but I'd investigate how CubeCL represents these distinctions today and whether any changes belong upstream.

## **3. The repeated dtype tables are worth investigating**

This stood out to me almost as much as the FP64 findings.

The local report identifies dtype gates across roughly a dozen locations:

| Responsibility          | Existing locations             |
| ----------------------- | ------------------------------ |
| Admission               | `admission.py`                 |
| Description             | `descriptor.py`                |
| Artifact representation | `artifact.py`                  |
| Physical legality       | `legality.py`                  |
| Launch                  | `launch.py`                    |
| FFI                     | `bridge.py`                    |
| IR                      | `ir.rs`                        |
| Effects                 | `effects.rs`                   |
| Reduction analysis      | `reduction/analysis.rs`        |
| Planning                | `plan.rs`                      |
| Native bridge           | `bridge/src/{lib,composed}.rs` |

Having multiple validation boundaries isn't inherently bad. Different layers have different responsibilities.

But I'd investigate which properties are being duplicated.

For example, the following properties should generally agree everywhere:

- Type identity.
- Storage width and alignment.
- Signedness.
- Encoding.
- ABI representation.

Meanwhile, these are legitimate layer-specific decisions:

- Supported operations.
- Allowed compute types.
- Available vector widths.
- Reduction eligibility.
- Hardware acceleration.
- Implementation availability.

I'd want to establish this distinction before adding many more formats. Otherwise, each new numerical type could require synchronized edits to a dozen unrelated tables.

This doesn't necessarily mean centralizing everything into one registry. It means understanding which facts are authoritative and which decisions are derived from them.

## **4. FP64 exposes the existing compiler's assumptions**

The local findings suggest that we don't currently have a generic floating-point compute pipeline with incomplete FP64 support.

We effectively have an **FP32-specialized floating-point compute pipeline**.

That's a more interesting distinction.

| Current assumption                  | Broader research question                               |
| ----------------------------------- | ------------------------------------------------------- |
| `FLOAT_BITS` uses FP32              | How is floating-point encoding described?               |
| `compute_bits` assumes FP32         | How is compute precision selected?                      |
| FP32/I32 bit manipulation           | Can operations be parameterized by encoding?            |
| FP32 transcendental implementations | How is implementation selected by precision?            |
| Fixed reduction accumulator support | Can accumulator precision vary independently?           |
| FP32-specific numerical policies    | Are numerical policies attached to types or operations? |

FP64 support would be an opportunity to discover which of these assumptions are incidental and which are fundamental design limitations.

I'd prefer not to introduce a second parallel floating-point implementation consisting largely of duplicated FP32 code adapted to FP64. Some specialization will inevitably be necessary, but it should be justified by the operation or hardware.

## **5. How the community projects extend the local scope**

The local investigation stops at ordinary PyTorch storage types. SDNQ extends the question considerably.

| Local coverage work     | Broader research                                     |
| ----------------------- | ---------------------------------------------------- |
| INT8 storage            | INT1–INT16 and arbitrary-width packing               |
| UINT8 storage           | Unsigned encodings and quantized state               |
| FP8 E4M3/E5M2           | Parameterized floating-point encodings               |
| Storage casts           | Quantization, rounding, encoding and decoding        |
| Tensor element types    | Composite representations with scales and metadata   |
| FP32 arithmetic         | Independently selected arithmetic precision          |
| Reduction accumulators  | General mixed-precision accumulation                 |
| Strided buffer legality | Packed and multi-buffer aliasing                     |
| Numerical parity        | Statistical correctness and repeated state evolution |

This is why I'd avoid treating the local three tiers as the complete dtype roadmap.

They're three currently identified coverage gaps, not the boundaries of the numerical type domain.

## **6. What I'd do next**

**Track A — Coverage**

Existing project commitments

Narrow integer storage

FP8 storage and casts

FP64 support

Existing coverage dependencies

**Track B — Research**

General numerical architecture

Cross-layer type inventory

CubeCL/CubeK capabilities

External implementations

Hardware and numerical contracts

**Informed implementation roadmap**

Shared primitives, upstream contributions, backend support and qualification

I'd send the local agent something along these lines:

The distinction between narrow integer storage, FP8 storage/conversion, and FP64 computation looks reasonable. However, we want to investigate dtype functionality more broadly than closing Inductor coverage gaps.

Keep `4x9.11` as an existing coverage obligation, but establish a separate numerical type and precision research track.

For the immediate work, treat narrow integer storage, FP8 storage/conversion, and FP64 computation as three independently scoped changes. Keep the FP64 index-expression subcase separately identifiable.

Before settling implementation details, investigate:

- Which numerical type properties are duplicated across admission, descriptors, artifacts, IR, planning, runtime and bridge boundaries, versus which are legitimately layer-specific.
- How CubeCL and CubeK distinguish storage, encoding, operand, arithmetic, accumulator and destination types.
- Existing conversion semantics, including rounding, saturation, nonfinite values, signed zero, bitcasts and software emulation.
- Whether existing FP32-specific compiler assumptions can be generalized without introducing unnecessary abstractions or duplicated floating-point pipelines.
- Numerical and representation capabilities already available upstream but not exposed through our backend.
- Hardware capability granularity beyond simple dtype support.

Expand the research beyond Inductor to include PyTorch/ATen, TorchAO, Burn, Triton, CUTLASS, MLIR/LLVM, relevant hardware specifications, and external quantization/training implementations.

In particular, add Disty0/sdnq and bluvoll/BluFlow-Trainer as research references. SDNQ provides parameterized low-bit floating-point and integer formats, packed representations, independently selected storage and matmul precision, quantized tensor subclasses, optimizer states and stochastic rounding. BluFlow provides real diffusion training workloads and documented numerical failure cases.

Do not assume that all these formats need to become first-class compiler arithmetic types. Investigate which functionality belongs to primitive types, physical representations, conversion operations, kernel algorithms, framework integration or numerical policy.

The goal is to establish what already exists, what can be reused, what is missing, what needs qualification, and where architectural limitations actually exist before committing to a broader implementation design.

I think this is a good point in the project to do this research properly. We've stabilized much of the execution infrastructure, and we now have concrete evidence of where numerical assumptions enter the compiler.

There's no need to prematurely design a universal type system, but there's also no reason to constrain ourselves to reproducing Inductor's current dtype coverage.

My assessment of the local implementation is based on the findings you pasted, rather than an independent inspection of those exact source files. The immediate split is therefore a proposed scope, not a confirmed implementation plan.
