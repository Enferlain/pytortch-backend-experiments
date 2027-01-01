"""Inductor backend contract coverage: every item a full backend must handle.

The checklist is derived from the pinned Inductor source, not from workloads:
every ``OpsHandler`` method, every ``ReductionType`` and every ``BackendFeature``
is assigned to a family with its current status, plus the surfaces Inductor does
not enumerate in one place (dtypes, indexing, scheduling, runtime). Families
name their prerequisites; that order is the work order (tracked in beads).

``python -m cubecl_torch.testing.coverage_inventory`` regenerates
``coverage_inventory.md``; ``test_coverage_inventory.py`` fails when the pinned
Inductor has an item this module does not classify, or when a status claims
support the backend's accepted-op sets do not show.
"""

import ast
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
MARKDOWN = HERE / "coverage_inventory.md"
INDUCTOR = REPO / ".venv" / "python-deps" / "torch" / "_inductor"

STATUS_MEANING = {
    "implemented": "works for the declared domain in its note (dtypes, modes, "
    "exclusions); says nothing about the rest of Inductor's contract for the item",
    "complete": "every dtype, mode and argument form Inductor can request for the "
    "item, under the numerical policy (family policy), with tests; none yet",
    "missing": "rejected by the capability checks",
    "n/a": "not applicable to this backend",
}

# family: (title, prerequisite families, beads, scope note)
FAMILIES = {
    "policy": (
        "Numerical policy: Inductor+Triton as a floor, per-family contracts",
        (),
        ("4z8.17",),
        (
            "Never measurably worse than Triton; keep proven improvements. Fused math "
            "rounds once to storage, graph casts round, FMA contraction, div.full "
            "division; Inductor's emulation/division switches restore eager's."
        ),
    ),
    "core": (
        "Memory, control flow and conversions",
        (),
        ("4z8.23", "4z8.24", "4z8.25", "4z8.30"),
        "Loads/stores, masks, where, constants, index values, casts, indirect indexing.",
    ),
    "int": (
        "Integer, bool and bitwise value arithmetic",
        ("policy",),
        ("4x9.1",),
        "Values carry their width and signedness (bool, int8/16/32/64, uint8); storage beyond bool/int64 is the dtypes family.",
    ),
    "basic": (
        "Basic float arithmetic",
        ("policy",),
        ("4x9.2",),
        "The common pointwise float ops.",
    ),
    "extrema": (
        "Extrema, rounding and remainder",
        ("policy",),
        ("x3c", "njp", "ddu"),
        "Contracts in openspec/specs float-extrema, float-remainder, float-rounding and float-sign-exponent; eager where Triton is wrong.",
    ),
    "transcendental": (
        "Transcendental float math",
        ("policy",),
        ("4x9.3",),
        "Each op needs a stated accuracy contract against Triton/libdevice.",
    ),
    "special": (
        "Special functions",
        ("policy", "transcendental"),
        ("4x9.4",),
        "Bessel, gamma-family, error-function variants, orthogonal polynomials.",
    ),
    "rng": (
        "Random number generation",
        ("int",),
        ("4x9.5",),
        (
            "Generated 32-bit UMulHiOp Philox4x32-10 load_seed, rand/randn "
            "(float32 draws cast by Inductor to target float dtypes, not "
            "FP64-native 53-bit precision), and randint64 (pinned eager/Triton "
            "u64 % range modulo mapping) with width-invariant zero-tuning 16B "
            "vectorization; eager sequence compatibility (rand_eager / "
            "align_random_eager) is n/a (explicit UnsupportedPolicyContract)."
        ),
    ),
    "reduce": (
        "Reduction framework",
        ("policy",),
        ("4x9.6", "4z8.21", "4x9.18"),
        (
            "Reduction types as combiners, multi-value accumulators, combine "
            "functions for split plans."
        ),
    ),
    "reduce-welford": (
        "Welford mean/variance reductions",
        ("reduce",),
        ("4z8.15",),
        "var, std, var_mean, every normalization.",
    ),
    "reduce-extrema": (
        "Max/min reductions",
        ("reduce", "extrema"),
        ("4x9.7",),
        "softmax, cross-entropy, amax scaling.",
    ),
    "reduce-arg": (
        "Argmax/argmin reductions",
        ("reduce", "reduce-extrema", "int"),
        ("4x9.8",),
        "Value plus index accumulators.",
    ),
    "reduce-other": (
        "any, prod and xor_sum reductions",
        ("reduce", "int"),
        ("4x9.9",),
        "any covers GradScaler/isfinite checks.",
    ),
    "reduce-softmax": (
        "Online softmax reductions",
        ("reduce", "reduce-extrema", "transcendental"),
        ("4x9.10",),
        "Inductor's fused max+sum softmax lowering.",
    ),
    "index": (
        "Index-expression and reduction-shape completeness",
        (),
        ("4z8.18", "4z8.8", "4z8.7", "4z8.22", "4z8.26"),
        "Max/Min and Abs in layouts and indices, provable divisor positivity, float constants in index math, multi-dim reductions.",
    ),
    "dtypes": (
        "Storage dtypes beyond float32/16/bf16, bool and int64",
        ("int", "policy"),
        ("4x9.11",),
        "float64, fp8, int8/16/32, uint8 storage.",
    ),
    "effects": (
        "Mutation, in-place buffers and scatter",
        (),
        ("4z8.9", "4z8.31", "fm5", "4x9.12"),
        "Unified read_write/partial_write contract, user-visible & functionalized mutations, pointwise INPLACE_BUFFERS reuse, extended PTX atomic_add (f32/f64/f16/i32/i64 on sm_80+, bf16 on sm_90+), partial-index indirect stores, and MASKED_SCATTER_WITH_INDEX; deterministic scatter backward (fm5) remains open.",
    ),
    "scan": (
        "Scan, sort and bucketize kernels",
        ("reduce", "int"),
        ("4x9.13",),
        "New kernel shapes with their own combine semantics.",
    ),
    "templates": (
        "Matmul/convolution templates with fused epilogues",
        ("reduce",),
        ("4x9.14",),
        "The CubeK path; needs the artifact contract extended.",
    ),
    "scheduling": (
        "Scheduling features: foreach/combo kernels, tiling, store loop order",
        (),
        ("4x9.15",),
        "Mostly performance: correct results exist without them.",
    ),
    "runtime": (
        "Runtime: CUDA graphs, fallback, platforms, compile-time behaviour",
        (),
        ("4z8.10", "4z8.3", "s2m", "9zp", "dm4"),
        "Cross-cutting; fallback has no prerequisite and decides how gaps surface.",
    ),
    "n/a": (
        "Not applicable to this backend",
        (),
        (),
        "Backend-specific hooks of other code generators, or FX plumbing.",
    ),
}

# Every OpsHandler method -> (family, status, note). Statuses: STATUS_MEANING;
# implemented items must state their domain in the note.
OPS = {
    # core
    "constant": (
        "core",
        "implemented",
        "float (finite, nan, inf), sign-preserving fp8 (e4m3fn/e5m2 incl. -nan, -0.0, e5m2 ±inf), bool and integer literals (int8/16/32/64, uint8, range-checked per width)",
    ),
    "load": (
        "core",
        "implemented",
        "float64/32/16/bf16, float8_e4m3fn/e5m2 (pointwise/indirect/RNG only), bool, int8/16/32/64, uint8 storage; 0-d CPU float64 inputs as scalar values",
    ),
    "store": (
        "core",
        "implemented",
        "plain and partial-index indirect stores of float64/32/16/bf16, float8_e4m3fn/e5m2 (pointwise/indirect/RNG only), bool, int8/16/32/64, uint8 (including read_write and partial_write buffers with runtime injectivity/confinement checks); nondeterministic atomic_add for float32/float64/float16/int32/int64 (sm_80+) and bfloat16 (sm_90+, gated before cache lookup); no other store modes",
    ),
    "masked": (
        "core",
        "implemented",
        "bool mask, scalar-literal fill (float64/32/16/bf16, sign-preserving fp8, bool or integer, range-checked) only; not around reductions or stores",
    ),
    "where": (
        "core",
        "implemented",
        "bool predicate; float (float64 native, float32/16/bf16 computed in float32), integer or bool operands promoted as torch.promote_types, plus same-dtype float8_e4m3fn/e5m2 select in pointwise kernels",
    ),
    "index_expr": (
        "core",
        "implemented",
        "index values: int64 arithmetic, then cast to the requested integer width or floating dtype",
    ),
    "value_expr": (
        "core",
        "implemented",
        "index values: int64 arithmetic, then cast to the requested integer width or floating dtype",
    ),
    "to_dtype": (
        "core",
        "implemented",
        "between float64/32/16/bf16, float8_e4m3fn/e5m2 (portable software RTNE via FpCastOp: e4m3fn saturate_finite, e5m2 overflow_to_inf; pointwise only; float64 <-> fp8 refused), bool and int8/16/32/64/uint8: float to integer truncates and wraps as eager (through int32, uint8 through int64; NaN and out-of-range included, where Triton saturates), narrowing wraps, to bool is != 0",
    ),
    "identity": (
        "core",
        "implemented",
        "every value dtype, returned as is (Inductor's sign over bool; CSE)",
    ),
    "indirect_indexing": (
        "core",
        "implemented",
        "int64 and int32 public indices (internal int8/16/32/uint8 widened to int64 before bounds check), bounds checked on device across pointwise, schema-3 reductions (all combiners + split masked Stage-0), and masked subblocks (4z8.25); no atomic_add/RNG/FP8 in reductions and no indirect quotient/modulo",
    ),
    "check_bounds": (
        "core",
        "implemented",
        "emits nothing: indirect indexing checks its own bounds, and only check_bounds without requested bounds is admitted (as Triton); requested bounds rejected (4z8.30)",
    ),
    "store_reduction": ("core", "implemented", "results of the implemented reductions"),
    "partial_accumulate": ("core", "missing", ""),
    "device_assert_async": ("core", "missing", ""),
    "load_seed": ("rng", "implemented", "int64 seed buffer"),
    "rand": (
        "rng",
        "implemented",
        (
            "quad-indexed 32-bit UMulHiOp philox4x32-10 top-24-bit float32 in [0, 1) "
            "(legacy philox4x32_10_top24 retained for schema-4 descriptors), "
            "width-invariant zero-tuning 16B vectorization; extent below 2^31; "
            "not in reductions or masked regions (4x9.5)"
        ),
    ),
    "rand_eager": (
        "rng",
        "n/a",
        (
            "out of scope: config.align_random_eager is explicitly refused as "
            "UnsupportedPolicyContract (graceful-fallback spec), and pinned PyTorch "
            "2.14.1's align_random_eager lowering fails to match eager torch.rand "
            "and miscompiles torch.randn into ops.rand_eager (4x9.5)"
        ),
    ),
    "randn": (
        "rng",
        "implemented",
        (
            "quad-indexed 32-bit UMulHiOp philox4x32-10 open-interval (0, 1] "
            "Box-Muller float32 N(0, 1) (finite for all 2^32 words), "
            "width-invariant zero-tuning 16B vectorization; extent below 2^31; "
            "not in reductions or masked regions (4x9.5)"
        ),
    ),
    "randint64": (
        "rng",
        "implemented",
        (
            "pair-indexed 32-bit UMulHiOp philox4x32-10 64-bit UB-free unsigned "
            "range/mod/add int64 in [low, high) matching pinned eager/Triton "
            "u64 % range modulo mapping (including known modulo bias on wide "
            "non-power-of-two ranges) with zero-range trap guard, width-invariant "
            "zero-tuning 16B vectorization; extent below 2^31; not in reductions "
            "or masked regions (4x9.5)"
        ),
    ),
    # conversions to integer
    "trunc_to_int": (
        "extrema",
        "implemented",
        "trunc, then the cast to the requested dtype (Inductor's generic form)",
    ),
    "ceil_to_int": (
        "extrema",
        "implemented",
        "ceil, then the cast to the requested dtype (Inductor's generic form)",
    ),
    "floor_to_int": (
        "extrema",
        "implemented",
        "floor, then the cast to the requested dtype (Inductor's generic form)",
    ),
    "round_to_int": (
        "extrema",
        "implemented",
        "round, then the cast to the requested dtype (Inductor's generic form)",
    ),
    "to_dtype_bitcast": (
        "int",
        "implemented",
        "same-size non-bool reinterpretation (including 8-byte float64 <-> int64 and 1-byte float8_e4m3fn/e5m2 <-> uint8/int8/other fp8 directly without conversion); float16/bfloat16 values rounded to the source dtype first, as Triton",
    ),
    # reductions and kernel classes
    "reduction": (
        "reduce",
        "implemented",
        (
            "sum, prod, max, min, any, xor_sum, argmax/argmin (all 6 variants), "
            "and Welford across float64/32/16/bf16, int8/16/32/64, uint8, and bool "
            "(integer/bool sum/prod wrap modulo 2^width UB-free; float prod uses "
            "independent elementwise relative/exceptional qualification; arg* "
            "guarantees exact int64 indices, finite/inf values, and signed zeros, "
            "with f16/bf16 NaN canonicalization tracked under ddu; empty-reduction "
            "extent == 0 refused at runtime for max/min/Welford/arg*); uniform "
            "accumulator in COMPOSED_REDUCE (including multi-segment physical "
            "reduction layouts with inner-segment-proven OpVecPlan vectorization), "
            "strided columns on FUSED_REDUCE, mixed accumulators on native "
            "cooperative emitter; up to MAX_RANK logical reduction dimensions "
            "(flattened row-major r0_), at most 4 reductions per kernel, unsplit "
            "extent <= 1048576 (split for sum/prod/max/min/any/xor_sum/Welford; "
            "2-tuple/split logical-index arg* refused)"
        ),
    ),
    "scan": (
        "scan",
        "implemented",
        "cooperative single-cube scan (K in 1..=4 heterogeneous pure combine DAGs, 4-level ordered prefix composition, coalesced shared-memory transpose) and forward-progress-safe SplitScan via cubek-scan (dynamic logical tile IDs, packed <=32b and device release/acquire 64b descriptors, fused single-kernel masked_scatter, dynamic shapes, CUDA graph capture) (4x9.13)",
    ),
    "sort": (
        "scan",
        "implemented",
        "persistent cooperative (value, index) bitonic merge-sort via cubek-sort parameterized by hardware plane_dim W and blocked per-thread ownership E (register-local, intra-plane ShuffleXorOp, warp-uniform half-active shared memory; exact NaN-highest, stable tie-breaking, bitwise payload/-0.0 preservation, default max_rblock<=512 and decompose_sort_ops=True up to shared-memory limit, dynamic shapes, CUDA graph capture) (4x9.13)",
    ),
    "bucketize": (
        "scan",
        "implemented",
        "1-D and N-D boundaries with optional integer sorter, right=False/True, int32/int64 outputs, mixed-dtype promotion, NaN-to-end, wrapping signed 64-bit internal index math with logical sorter and host/device INT32 output range guards, dynamic shapes, and CUDA graph capture (4x9.13)",
    ),
    "dot": ("templates", "missing", "native matmul lowering"),
    # basic float arithmetic
    "add": (
        "basic",
        "implemented",
        "float64 native and float32/float16/bfloat16 values computed in float32; may contract with a product (FMA) unless precision emulation; integers (int8/16/32/64, uint8) at their own width, wrapping modulo 2**width; not bool",
    ),
    "sub": (
        "basic",
        "implemented",
        "float64 native and float32/float16/bfloat16 values computed in float32; may contract with a product (FMA) unless precision emulation; integers (int8/16/32/64, uint8) at their own width, wrapping modulo 2**width; not bool",
    ),
    "mul": (
        "basic",
        "implemented",
        "float64 native and float32/float16/bfloat16 values computed in float32; may contract with an add (FMA) unless precision emulation; integers (int8/16/32/64, uint8) at their own width, wrapping modulo 2**width; not bool",
    ),
    "truediv": (
        "basic",
        "implemented",
        "float64 native (IEEE double division) and float32/float16/bfloat16 computed in float32 (div.full up to 2 ulp as Triton; correctly rounded under eager_numerics.division_rounding)",
    ),
    "neg": (
        "basic",
        "implemented",
        "float64 native and float32/float16/bfloat16 computed in float32 per the numerical policy; integers (int8/16/32/64, uint8) at their own width, wrapping modulo 2**width; not bool",
    ),
    "reciprocal": (
        "basic",
        "implemented",
        "float64 native (1.0 / x in double) and float32/float16/bfloat16 computed in float32 (div.full up to 2 ulp as Triton; correctly rounded under eager_numerics.division_rounding)",
    ),
    "sqrt": (
        "basic",
        "implemented",
        "float64 native (CUDA sqrt) and float32/float16/bfloat16 computed in float32; matched Triton bit for bit in the 4z8.17 probe",
    ),
    "rsqrt": (
        "basic",
        "implemented",
        "float64 native (CUDA rsqrt) and float32/float16/bfloat16 computed in float32 per the numerical policy",
    ),
    "exp": (
        "basic",
        "implemented",
        "float64 native (CUDA exp) and float32/float16/bfloat16 computed in float32; matched Triton bit for bit in the 4z8.17 probe",
    ),
    "sin": (
        "basic",
        "implemented",
        "float64 native (CUDA sin) and float32/float16/bfloat16 computed in float32; matched Triton bit for bit in the 4z8.17 probe",
    ),
    "cos": (
        "basic",
        "implemented",
        "float64 native (CUDA cos) and float32/float16/bfloat16 computed in float32; matched Triton bit for bit in the 4z8.17 probe",
    ),
    "abs": (
        "basic",
        "implemented",
        "float64 native and float32/float16/bfloat16 computed in float32: sign bit cleared (NaN stays NaN, payload open); integers (int8/16/32/64) wrap at the minimum as eager, uint8 unchanged; not bool",
    ),
    "square": (
        "basic",
        "implemented",
        "x * x as Triton (contracts with a following add like any multiply); float64 native, float32/float16/bfloat16 computed in float32, integers wrapping modulo 2**width; not bool",
    ),
    "relu": (
        "basic",
        "implemented",
        "maximum(x, 0) with the zero in x's dtype, as Triton: NaN propagates (payload open), -0.0 gives +0.0 (eager gives -0.0); float64/32/16/bf16 and integers; not bool",
    ),
    "fma": (
        "basic",
        "implemented",
        "float64 native and float32/float16/bfloat16 computed in float32, rounded once (CUDA fma) whatever the contraction setting; constant folding rounds once too; not integers",
    ),
    "div_rn": (
        "basic",
        "implemented",
        "float64 native and float32/float16/bfloat16 computed in float32: IEEE division (__ddiv_rn / __fdiv_rn) under every division policy; not integers",
    ),
    "mul_rn": (
        "basic",
        "implemented",
        "float64 native and float32/float16/bfloat16 computed in float32: a product rounded on its own (__dmul_rn / __fmul_rn), never contracted into an add, subnormals kept as eager (Triton flushes float32 ones); not integers",
    ),
    "pow": (
        "transcendental",
        "implemented",
        "float64 native (CUDA pow) and float32/float16/bfloat16 computed in float32 (CUDA powf); no integer ops.pow; IEEE special values and subnormal bases match eager CUDA (where Triton's FTZ corrupts float32 subnormals)",
    ),
    # comparisons and predicates
    "eq": (
        "core",
        "implemented",
        "float64 (native) / float32/16/bf16 (compared in float32), integer (signed or unsigned by dtype) or bool (False < True) operands; bool result",
    ),
    "ne": (
        "core",
        "implemented",
        "float64 (native) / float32/16/bf16 (compared in float32), integer (signed or unsigned by dtype) or bool (False < True) operands; bool result",
    ),
    "lt": (
        "core",
        "implemented",
        "float64 (native) / float32/16/bf16 (compared in float32), integer (signed or unsigned by dtype) or bool (False < True) operands; bool result",
    ),
    "le": (
        "core",
        "implemented",
        "float64 (native) / float32/16/bf16 (compared in float32), integer (signed or unsigned by dtype) or bool (False < True) operands; bool result",
    ),
    "gt": (
        "core",
        "implemented",
        "float64 (native) / float32/16/bf16 (compared in float32), integer (signed or unsigned by dtype) or bool (False < True) operands; bool result",
    ),
    "ge": (
        "core",
        "implemented",
        "float64 (native) / float32/16/bf16 (compared in float32), integer (signed or unsigned by dtype) or bool (False < True) operands; bool result",
    ),
    "isinf": ("extrema", "implemented", "float64/32/16/bf16 operands, bool result"),
    "isnan": ("extrema", "implemented", "float64/32/16/bf16 operands, bool result"),
    "signbit": (
        "extrema",
        "implemented",
        (
            "float sign bit of the float64/float32 compute value (as Triton); signed integers x < 0; float16 NaN signs open (ddu)"
        ),
    ),
    "logical_and": (
        "int",
        "implemented",
        "bool operands (Inductor converts the aten op's inputs); bool result",
    ),
    "logical_or": (
        "int",
        "implemented",
        "bool operands (Inductor converts the aten op's inputs); bool result",
    ),
    "logical_not": (
        "int",
        "implemented",
        "bool operands negate; other values test == 0, as Triton",
    ),
    "logical_xor": (
        "int",
        "implemented",
        "bool operands (Inductor converts the aten op's inputs); bool result",
    ),
    # extrema, rounding, remainder
    "minimum": (
        "extrema",
        "implemented",
        "float64/32/16/bf16 compute: NaN-propagating, -0 < +0; integers signed or unsigned by dtype; bool as or/and",
    ),
    "maximum": (
        "extrema",
        "implemented",
        "float64/32/16/bf16 compute: NaN-propagating, -0 < +0; integers signed or unsigned by dtype; bool as or/and",
    ),
    "fmaximum": (
        "reduce-softmax",
        "implemented",
        "float64/32/16/bf16 non-NaN-propagating max (FMaxOp / IEEE maxNum); integers, bool, and FP8 refused",
    ),
    "floor": (
        "extrema",
        "implemented",
        (
            "float64/32/16/bf16; integer operands returned unchanged, as eager; subnormals kept (Triton flushes float32/bf16 ones); "
            "float floor division follows Inductor's floor(div_rn(a, b)), as Triton"
        ),
    ),
    "ceil": (
        "extrema",
        "implemented",
        (
            "float64/32/16/bf16; integer operands returned unchanged, as eager; subnormals kept (Triton flushes float32/bf16 ones)"
        ),
    ),
    "trunc": (
        "extrema",
        "implemented",
        "float64/32/16/bf16; integer operands returned unchanged, as eager",
    ),
    "round": (
        "extrema",
        "implemented",
        (
            "float64/32/16/bf16 half to even (rint, folded alike), as eager and Triton's "
            "nearbyint; integer operands returned unchanged"
        ),
    ),
    "sign": (
        "extrema",
        "implemented",
        (
            "float64/32/16/bf16 and integers: Triton's int8(x > 0) - int8(x < 0), so NaN and -0.0 give +0; bool through identity"
        ),
    ),
    "copysign": (
        "extrema",
        "implemented",
        (
            "x's magnitude with y's sign bit on float64/float32 compute bits; a float16 negative-NaN sign source and half NaN result signs are open (ddu)"
        ),
    ),
    "fmod": (
        "extrema",
        "implemented",
        (
            "float64/32/16/bf16: exact truncating remainder (CUDA fmod), subnormals kept, as eager; "
            "Triton flushes float32/bf16 subnormal operands"
        ),
    ),
    "remainder": (
        "extrema",
        "implemented",
        (
            "floats as eager: exact fmod plus the divisor when the signs differ (Triton's frem "
            "remainder is inexact for large quotients and loses -0.0); integers: the divisor's "
            "sign, as eager"
        ),
    ),
    "mod": (
        "extrema",
        "implemented",
        "float64/32/16/bf16: exact fmod; integers: C remainder, zero divisor unspecified",
    ),
    "nextafter": (
        "extrema",
        "implemented",
        (
            "as eager: steps in the operands' own format (float64 in 64 bits, float16/bf16 in 16 bits), subnormals kept, where Triton steps in float32 and flushes"
        ),
    ),
    "frexp": (
        "extrema",
        "implemented",
        (
            "float64 (64-bit musl frexp) and float32/16/bf16 (musl frexpf) as eager, subnormals and -0.0 included where Triton is wrong; directly stores (mantissa, exponent_int32) in one multi-output kernel (4x9.11.1, 4x9.11.3)"
        ),
    ),
    "ldexp": (
        "extrema",
        "implemented",
        (
            "float x, integer n wrapped to int32: native CubeCL LdexpOp (CUDA ldexp) for float64 and musl scalbnf for float32/16/bf16, one rounding, subnormals as eager where Triton is wrong; a float n lowers through pow/exp2 (4x9.3, 4x9.11.3)"
        ),
    ),
    # integer and bitwise
    "bitwise_and": (
        "int",
        "implemented",
        "bool and int8/16/32/64/uint8 operands; xor on bool is !=",
    ),
    "bitwise_or": (
        "int",
        "implemented",
        "bool and int8/16/32/64/uint8 operands; xor on bool is !=",
    ),
    "bitwise_xor": (
        "int",
        "implemented",
        "bool and int8/16/32/64/uint8 operands; xor on bool is !=",
    ),
    "bitwise_not": (
        "int",
        "implemented",
        "int8/16/32/64/uint8 complement; on bool, logical negation (never C++ ~)",
    ),
    "bitwise_left_shift": (
        "int",
        "implemented",
        "int8/16/32/64/uint8; amounts below 0 or at least the width give 0, or the sign fill shifting right, as eager",
    ),
    "bitwise_right_shift": (
        "int",
        "implemented",
        "int8/16/32/64/uint8; amounts below 0 or at least the width give 0, or the sign fill shifting right, as eager",
    ),
    "and_": (
        "int",
        "implemented",
        "Inductor's operator spelling of bitwise_and: bool and integer operands",
    ),
    "or_": (
        "int",
        "implemented",
        "Inductor's operator spelling of bitwise_or: bool and integer operands",
    ),
    "xor": (
        "int",
        "implemented",
        "Inductor's operator spelling of bitwise_xor: bool and integer operands",
    ),
    "lshift": (
        "int",
        "implemented",
        "Inductor's operator spelling of bitwise_left_shift",
    ),
    "rshift": (
        "int",
        "implemented",
        "Inductor's operator spelling of bitwise_right_shift",
    ),
    "truncdiv": (
        "int",
        "implemented",
        "int8/16/32/64/uint8 C division; a zero divisor gives an unspecified value, never a trap",
    ),
    "floordiv": (
        "int",
        "implemented",
        "int8/16/32/64/uint8 floor division as c10::div_floor_integer; a zero divisor gives an unspecified value, never a trap",
    ),
    "int_truediv": (
        "int",
        "implemented",
        "integer operands divided as float32 under the float division policy; no aten lowering of the pinned Inductor emits it",
    ),
    # transcendental
    "exp2": (
        "transcendental",
        "implemented",
        "float64 native (CUDA exp2) and float32/float16/bfloat16 computed in float32 via precise Exp2PreciseOp (CUDA exp2f, subnormal-preserving; distinct from approximate Exp2Op); matches eager CUDA and Inductor+Triton",
    ),
    "expm1": (
        "transcendental",
        "implemented",
        "float64 native (CUDA expm1) and float32/float16/bfloat16 computed in float32 (CUDA expm1f); matches eager CUDA including subnormals (where Triton's FTZ flushes float32 to zero)",
    ),
    "log": (
        "transcendental",
        "implemented",
        "float64 native (CUDA log) and float32/float16/bfloat16 computed in float32 (CUDA logf); IEEE special values and finite accuracy match Inductor+Triton and eager",
    ),
    "log2": (
        "transcendental",
        "implemented",
        "float64 native (CUDA log2) and float32/float16/bfloat16 computed in float32 (CUDA log2f); IEEE special values and finite accuracy match eager CUDA and Inductor+Triton",
    ),
    "log10": (
        "transcendental",
        "implemented",
        "float64 native (CUDA log10) and float32/float16/bfloat16 computed in float32 (CUDA log10f); IEEE special values and finite accuracy match eager CUDA and Inductor+Triton",
    ),
    "log1p": (
        "transcendental",
        "implemented",
        "float64 native (CUDA log1p) and float32/float16/bfloat16 computed in float32 (CUDA log1pf); matches eager CUDA including subnormals (where Triton's FTZ flushes float32 to zero)",
    ),
    "tan": (
        "transcendental",
        "implemented",
        "float64 native (CUDA tan) and float32/float16/bfloat16 computed in float32 (CUDA tanf); matches eager CUDA including subnormals (where Triton's FTZ flushes float32 to zero)",
    ),
    "tanh": (
        "transcendental",
        "implemented",
        "float64 native (CUDA tanh) and float32/float16/bfloat16 computed in float32 (CUDA tanhf); matches eager CUDA including subnormals (where Triton's FTZ flushes float32 to zero)",
    ),
    "sigmoid": (
        "transcendental",
        "implemented",
        "float64 native and float32/float16/bfloat16 computed in float32 as div_rn(1, 1 + exp(-x)) (CUDA exp/expf + IEEE div.rn); matches eager CUDA and strictly beats Triton's float32 tl.sigmoid (ex2.approx + div.full)",
    ),
    "sinh": (
        "transcendental",
        "implemented",
        "float64 native (CUDA sinh) and float32/float16/bfloat16 computed in float32 (CUDA sinhf); matches eager CUDA including subnormals (where Triton's FTZ flushes float32 to zero)",
    ),
    "cosh": (
        "transcendental",
        "implemented",
        "float64 native (CUDA cosh) and float32/float16/bfloat16 computed in float32 (CUDA coshf); matches eager CUDA and Inductor+Triton",
    ),
    "asin": (
        "transcendental",
        "implemented",
        "float64 native (CUDA asin) and float32/float16/bfloat16 computed in float32 (CUDA asinf); matches eager CUDA including subnormals (where Triton's FTZ flushes float32 to zero)",
    ),
    "acos": (
        "transcendental",
        "implemented",
        "float64 native (CUDA acos) and float32/float16/bfloat16 computed in float32 (CUDA acosf); matches eager CUDA and matches or beats Inductor+Triton",
    ),
    "atan": (
        "transcendental",
        "implemented",
        "float64 native (CUDA atan) and float32/float16/bfloat16 computed in float32 (CUDA atanf); matches eager CUDA and Inductor's _cuda_atanf",
    ),
    "atan2": (
        "transcendental",
        "implemented",
        "float64 native (CUDA atan2) and float32/float16/bfloat16 computed in float32 (CUDA atan2f); quadrant branch cuts and finite values match eager CUDA and match or beat Inductor+Triton",
    ),
    "asinh": (
        "transcendental",
        "implemented",
        "float64 native (CUDA asinh) and float32/float16/bfloat16 computed in float32 (CUDA asinhf); matches eager CUDA including subnormals (where Triton's FTZ flushes float32 to zero)",
    ),
    "acosh": (
        "transcendental",
        "implemented",
        "float64 native (CUDA acosh) and float32/float16/bfloat16 computed in float32 (CUDA acoshf); matches eager CUDA and matches or beats Inductor+Triton",
    ),
    "atanh": (
        "transcendental",
        "implemented",
        "float64 native (CUDA atanh) and float32/float16/bfloat16 computed in float32 (CUDA atanhf); matches eager CUDA including subnormals (where Triton's FTZ flushes float32 to zero)",
    ),
    "erf": (
        "transcendental",
        "implemented",
        "float64 native (CUDA erf) and float32/float16/bfloat16 computed in float32 (CUDA erff); matches eager CUDA including subnormals (where Triton's FTZ flushes float32 to zero)",
    ),
    "erfc": (
        "transcendental",
        "implemented",
        "float64 native (CUDA erfc) and float32/float16/bfloat16 computed in float32 (CUDA erfcf); preserves large-x tails without 1 - erf(x) cancellation and matches eager CUDA and Inductor+Triton",
    ),
    "erfinv": (
        "transcendental",
        "implemented",
        "float64 native (CUDA erfinv) and float32/float16/bfloat16 computed in float32 (CUDA erfinvf); matches eager CUDA and Inductor+Triton",
    ),
    "lgamma": (
        "transcendental",
        "implemented",
        "float64 native (CUDA lgamma) and float32/float16/bfloat16 computed in float32 (CUDA lgammaf); matches eager CUDA including finite subnormals (where Triton's float32 FTZ returns +inf)",
    ),
    "hypot": (
        "transcendental",
        "implemented",
        "float64 native (CUDA hypot) and float32/float16/bfloat16 computed in float32 (CUDA hypotf); overflow/underflow-safe scaling and hypot(±inf, NaN) = +inf match eager CUDA",
    ),
    # special functions
    **dict.fromkeys(
        [
            "airy_ai",
            "bessel_j0",
            "bessel_j1",
            "bessel_y0",
            "bessel_y1",
            "digamma",
            "erfcx",
            "igamma",
            "igammac",
            "gammainc",
            "gammaincc",
            "i0",
            "i0e",
            "i1",
            "i1e",
            "log_ndtr",
            "modified_bessel_i0",
            "modified_bessel_i1",
            "modified_bessel_k0",
            "modified_bessel_k1",
            "ndtr",
            "ndtri",
            "polygamma",
            "scaled_modified_bessel_k0",
            "scaled_modified_bessel_k1",
            "spherical_bessel_j0",
            "zeta",
            "chebyshev_polynomial_t",
            "chebyshev_polynomial_u",
            "chebyshev_polynomial_v",
            "chebyshev_polynomial_w",
            "legendre_polynomial_p",
            "shifted_chebyshev_polynomial_t",
            "shifted_chebyshev_polynomial_u",
            "shifted_chebyshev_polynomial_v",
            "shifted_chebyshev_polynomial_w",
            "hermite_polynomial_h",
            "hermite_polynomial_he",
            "laguerre_polynomial_l",
        ],
        ("special", "missing", ""),
    ),
    # not applicable
    "halide_clamp": ("n/a", "n/a", "Halide backend only"),
    "inline_asm_elementwise": ("n/a", "n/a", "Triton inline assembly"),
    "output": ("n/a", "n/a", "FX graph plumbing"),
    "placeholder": ("n/a", "n/a", "FX graph plumbing"),
}

REDUCTIONS = {
    "sum": (
        "reduce",
        "implemented",
        (
            "float64/32/16/bf16 (float32/float64 accumulation), int8/16/32/64 and "
            "uint8 (UB-free two's-complement modular wrapping across all stages), "
            "and bool (boolean OR; default torch.sum(bool) promotes to int64); "
            "extents above 1048576 via guarded split; empty extent == 0 returns 0/False"
        ),
    ),
    "prod": (
        "reduce-other",
        "implemented",
        (
            "float64/32/16/bf16 (independent elementwise relative/exceptional "
            "qualification, excluded from FP32 sum's coarse guard), int8/16/32/64 "
            "and uint8 (UB-free modular wrapping), and bool (boolean AND, ragged "
            "padding with 1); split and dynamic; empty extent == 0 returns 1/True"
        ),
    ),
    "any": (
        "reduce-other",
        "implemented",
        (
            "bool inputs and output (covers torch.any, torch.all via ~any(~x), "
            "GradScaler/isfinite); ragged padding with 0; split and dynamic; "
            "empty extent == 0 returns False"
        ),
    ),
    "xor_sum": (
        "reduce-other",
        "implemented",
        (
            "int8/16/32/64, uint8, and bool (bitwise XOR); split and dynamic; "
            "empty extent == 0 returns 0/False"
        ),
    ),
    "max": (
        "reduce-extrema",
        "implemented",
        (
            "float64/32/16/bf16 (NaN-propagating, -0 < +0), int8/16/32/64, uint8, "
            "and bool; every non-sum-only plan, split, dynamic; empty extent == 0 "
            "refused at runtime"
        ),
    ),
    "min": (
        "reduce-extrema",
        "implemented",
        (
            "float64/32/16/bf16 (NaN-propagating, -0 < +0), int8/16/32/64, uint8, "
            "and bool (ragged padding with 1); every non-sum-only plan, split, "
            "dynamic; empty extent == 0 refused at runtime"
        ),
    ),
    "fmax": (
        "reduce-softmax",
        "implemented",
        (
            "float64/32/16/bf16 non-NaN-propagating float max (Monoid::FMax with exact "
            "NaN identity, FMaxOp, plane_max); topology-invariant all-NaN -> NaN and "
            "bit-exact -0.0 preservation; empty extent == 0 refused at runtime"
        ),
    ),
    "argmax": (
        "reduce-arg",
        "implemented",
        (
            "float64/32/16/bf16, int8/16/32/64, uint8, and bool -> int64 index; "
            "validity-aware padding, NaN-first, lowest-index ties, row-major "
            "logical index preservation on multi-dim single-operand reductions; "
            "unsplit extent <= 1048576; empty extent == 0 refused; 2-tuple/split "
            "logical-index refused"
        ),
    ),
    "argmin": (
        "reduce-arg",
        "implemented",
        (
            "float64/32/16/bf16, int8/16/32/64, uint8, and bool -> int64 index; "
            "validity-aware padding, NaN-first, lowest-index ties, row-major "
            "logical index preservation on multi-dim single-operand reductions; "
            "unsplit extent <= 1048576; empty extent == 0 refused; 2-tuple/split "
            "logical-index refused"
        ),
    ),
    "argmax_value": (
        "reduce-arg",
        "implemented",
        (
            "float64/32/16/bf16, int8/16/32/64, uint8, and bool value output; "
            "exact finite/inf/signed-zero bits (f16/bf16 NaN canonicalization under "
            "ddu); unsplit extent <= 1048576; empty extent == 0 refused"
        ),
    ),
    "argmin_value": (
        "reduce-arg",
        "implemented",
        (
            "float64/32/16/bf16, int8/16/32/64, uint8, and bool value output; "
            "exact finite/inf/signed-zero bits (f16/bf16 NaN canonicalization under "
            "ddu); unsplit extent <= 1048576; empty extent == 0 refused"
        ),
    ),
    "argmax_with_value": (
        "reduce-arg",
        "implemented",
        (
            "single-pass (value, int64 index) for non-bool max(dim) across "
            "float64/32/16/bf16, int8/16/32/64, uint8; exact index and finite/inf/"
            "signed-zero bits (f16/bf16 NaN canonicalization under ddu); unsplit "
            "extent <= 1048576; empty extent == 0 refused"
        ),
    ),
    "argmin_with_value": (
        "reduce-arg",
        "implemented",
        (
            "single-pass (value, int64 index) for non-bool min(dim) across "
            "float64/32/16/bf16, int8/16/32/64, uint8; exact index and finite/inf/"
            "signed-zero bits (f16/bf16 NaN canonicalization under ddu); unsplit "
            "extent <= 1048576; empty extent == 0 refused"
        ),
    ),
    "welford_reduce": (
        "reduce-welford",
        "implemented",
        (
            "float64 and float32 (Inductor upcasts half inputs to float32); one "
            "reduction dimension, extent <= 1048576 per kernel; Triton's two-pass "
            "on persistent-size rows; every non-sum-only plan, split, dynamic "
            "(including dynamic GroupNorm launch-invariant positive divisors, 4z8.22)"
        ),
    ),
    "welford_combine": (
        "reduce-welford",
        "implemented",
        (
            "float64 and float32 (mean, m2, weight) partials: split second stages "
            "and masked first stages; every non-sum-only plan, split, dynamic"
        ),
    ),
    "online_softmax_reduce": (
        "reduce-softmax",
        "implemented",
        (
            "float64 and float32 coupled (max, sum) reduction (1-arg streaming/split "
            "and 2-arg split combine, OnlineSoftmaxPair with vector-max accumulation); "
            "persistent 1-arg rows lower via two-pass fmax + sum(exp); enabled via "
            "post_grad prepare_softmax_online overlay (honors config.online_softmax=False); "
            "empty extent == 0 refused at runtime"
        ),
    ),
    "dot": ("templates", "missing", "native ops.dot deferred out of 4x9.14"),
}

FEATURES = {
    "FOREACH": ("scheduling", "missing", "combo kernels are disabled"),
    "BUCKETIZE": (
        "scan",
        "implemented",
        "advertised in CubeCLScheduling; lowers torch.bucketize and torch.searchsorted natively into pointwise lockstep binary-search kernels (4x9.13)",
    ),
    "INPLACE_BUFFERS": (
        "effects",
        "implemented",
        "inplace_buffers enabled (4z8.31): dead pointwise intermediates map onto unified read_write slots (including 3+ chains, RemovedArg, reshape and 5% storage slack reuse); reduction kernels gate self.mutations=None to preserve CubeK COMPOSED_REDUCE plans",
    ),
    "MASKED_SCATTER_WITH_INDEX": (
        "effects",
        "implemented",
        "masked_scatter / masked_scatter_ with bounds-checked indirect indexing across partial, all-True, all-False empty-source, and dynamic masks (4x9.12); prefix-sum scan fusion belongs to scan (4x9.13)",
    ),
    "SCAN": (
        "scan",
        "implemented",
        "advertised in CubeCLScheduling.get_backend_features; lowers ir.Scan and ir.SplitScan (cumsum, cumprod, logcumsumexp, associative_scan, fused masked_scatter) via cubek-scan (4x9.13)",
    ),
    "SORT": (
        "scan",
        "implemented",
        "advertised in CubeCLScheduling.get_backend_features; lowers ir.Sort (torch.sort and decompose_sort_ops=True topk/kthvalue/median/mode) via cubek-sort with shared-memory budget refusal for graceful fallback (4x9.13)",
    ),
    "TUPLE_REDUCTION": (
        "scan",
        "implemented",
        "advertised in CubeCLScheduling.get_backend_features; supports heterogeneous K in 1..=4 tuple scans (cummax, cummin, multi-tensor associative_scan) via cubek-scan (4x9.13)",
    ),
    "PREFER_STORE_LOOP_ORDER": ("scheduling", "missing", ""),
    "TRITON_TEMPLATES": (
        "templates",
        "n/a",
        (
            "Triton-specific template flag; CubeCL provides native matmul and "
            "NHWC Conv2d templates with fused epilogues via cubek-compose / "
            "CubeCLMultiTemplateBuffer (4x9.14)"
        ),
    ),
    "REDUCE_TO_SINGLE_ELEMENT": (
        "reduce",
        "n/a",
        (
            "not advertised; Triton only advertises it under config.triton."
            "cooperative_reductions (default off); Inductor splits instead (4x9.16)"
        ),
    ),
}

# Surfaces Inductor does not enumerate in one interface.
SURFACES = {
    "float32/float16/bfloat16 storage": (
        "core",
        "implemented",
        "direct strided, nonnegative strides",
    ),
    "bool storage": (
        "core",
        "implemented",
        "load/store and predicates; no bool arithmetic",
    ),
    "int64 storage": (
        "core",
        "implemented",
        "load/store (pointwise scalar and 2-lane 16B vector, plus direct and indirect reduction buffers); values feed integer arithmetic and indexing",
    ),
    "float64 storage": (
        "dtypes",
        "implemented",
        "native IEEE binary64 pointwise storage/compute (w<=2 16B vectors with mandatory alignment, bitcast f64<->i64, 64-bit bit-level ops, native LdexpOp, transcendentals, masked, indirect, nondeterministic atomic_add), native cooperative and CubeK reductions (sum/max/min/Welford; uniform accumulator in COMPOSED_REDUCE; mixed f32+f64 native; domain-scoped qualification) (4x9.11.3); float64<->fp8 refused (uaj.3)",
    ),
    "fp8 storage (e4m3fn, e5m2)": (
        "dtypes",
        "implemented",
        "pointwise/indirect-non-atomic/RNG storage, exact 256-code identity/where/masked/1-byte bitcasts, vector widths 2/4/8 (<=16B) with mandatory alignment, portable software RTNE conversions via FpCastOp (e4m3fn saturate_finite, e5m2 overflow_to_inf & saturate_finite) (4x9.11.2); fp8 arithmetic, reductions, atomics, f64<->fp8, and native sm_89+ conversion deferred",
    ),
    "int8/int16/int32/uint8 storage": (
        "dtypes",
        "implemented",
        "pointwise scalar/vector (<=16B, catalog widths 2/4/8), frexp int32 output, public int32 indexing + internal narrow-int widening, direct non-indirect reduction/CubeK buffers (4x9.11.1); uint16/32/64 rejected",
    ),
    "complex dtypes": ("n/a", "n/a", "Inductor falls back to ATen"),
    "complex graph inputs feeding ATen fallbacks": (
        "core",
        "implemented",
        "admitted at backend selection for ATen fallbacks (RoPE tables); generated SchedulerNodes touching complex storage remain rejected at pre-fusion (4z8.24)",
    ),
    "rank 0..25 tensors": ("core", "implemented", "MAX_RANK sanity bound"),
    "dynamic shapes, int64 shape scalars": (
        "core",
        "implemented",
        "sizes/strides as int64 launch scalars, including n-ary signed-int64 max/min (4z8.18) and launch-invariant positive-divisor lifting up to 32 scalars (4z8.22)",
    ),
    "lifted Python floats (0-d CPU float64)": (
        "core",
        "implemented",
        "float64 scalar values feeding a cast to float compute",
    ),
    "Max/Min in layout expressions": (
        "index",
        "implemented",
        "n-ary signed-int64 max/min (arity >= 2) in index and buffer layout expressions across Python compiler/runtime and Rust native compiler/bridge (4z8.18); launch-invariant positive-divisor proving and host-scalar lifting (4z8.22)",
    ),
    "Abs in index expressions (reflect padding)": (
        "index",
        "implemented",
        "unary signed-int64 abs (UB-free) and ternary where over typed boolean predicates (lt/le/gt/ge/eq/ne/and/or/not/bool_constant) across Python compiler/runtime and Rust native compiler/bridge; static and dynamic F.pad(reflect) 1D/2D/3D and STFT reflect indexing compile natively in strict and graceful modes (4z8.26)",
    ),
    "float constants in index arithmetic": (
        "index",
        "implemented",
        "consumer-separated address vs typed value_expr/index_expr lowering onto existing semantic SSA (IntTrueDiv, FloatTrueDiv, Float, Rational, ToFloat, FloorToInt/floor, CeilToInt/ceiling, TruncToInt, RoundToInt, TruncToFloat, FloatPow, PowByNatural) preserving pure-int64 subtrees and strict int64 memory addresses; dynamic F.interpolate fwd/bwd compiles natively (4z8.8)",
    ),
    "multi-dimension reductions": (
        "index",
        "implemented",
        (
            "up to MAX_RANK logical reduction dimensions flattened into schema-3 "
            "r0_ (with row-major logical index preservation for multi-dim "
            "single-operand arg* via ir.py overlay, retaining <= 1048576 extent "
            "and 2-tuple/split refusal); multi-segment physical reduction layouts "
            "(innermost stride == 1) execute via CubeK COMPOSED_REDUCE "
            "(ComposeRoutineProblem::stated_composed_axes + host-proven "
            "OpVecPlan inner-segment vectorization with prepared-launch "
            "revalidation), while strided-innermost multi-segment layouts fall "
            "back cleanly to native plans; zero fallbacks in graceful mode on "
            "Conv2d bias grads, dynamic GroupNorm fwd+bwd, BatchNorm, and "
            "LayerNorm(H, W) (4z8.7)"
        ),
    ),
    "split/cooperative long reductions": (
        "reduce",
        "implemented",
        (
            "guarded split for float sum, max and min, static and dynamic shapes, "
            "including extents the split does not divide"
        ),
    ),
    "indirect indexing inside reductions": (
        "core",
        "implemented",
        (
            "bounds-checked indirect indexing inside schema-3 reduction kernels "
            "(all combiners, dynamic shapes, int64/int32 and negative indices, "
            "multi-dim reductions, and split masked Stage-0) and masked subblocks, "
            "with zero-tuning deterministic scalar reduction selection "
            "(F.cross_entropy fwd+bwd, rms_norm_mod fwd+bwd, token_mse fwd+bwd, "
            "table[idx].sum(-1), x.gather.sum(-1)); vector_width > 1, atomic_add, "
            "RNG, FP8, and indirect quotient/modulo stay refused (4z8.25; "
            "follow-up vectorization/fusion tracked on 1gx)"
        ),
    ),
    "up to 16 buffers per kernel": (
        "core",
        "implemented",
        "inputs and outputs together (4z8.23, was 5-6); more are rejected at fusion",
    ),
    "multi-output kernels": (
        "reduce",
        "implemented",
        (
            "several external outputs per pointwise or reduction kernel, per-row and "
            "per-element stores together, one reduction per value (4z8.21); up to 16 "
            "buffers; RNG and atomic kernels keep one output; no outputs aliasing inputs"
        ),
    ),
    "CPU-only graphs": (
        "runtime",
        "implemented",
        (
            "decoupled cpu_policy ('strict' | 'auto' | 'aten' | 'cpp', 4z8.3): "
            "CPU-only and mixed CPU+CUDA graphs dispatch CPU ops and DeviceCopy "
            "via Inductor's CPU path (subprocess-probed CppScheduling or ATen "
            "FallbackKernel, GIL=off) while CUDA ops stay on CubeCL; 'strict' "
            "preserves legacy CUDA-input rejection"
        ),
    ),
    "user-visible mutation in graphs": (
        "effects",
        "implemented",
        "functionalized intermediates, direct/sliced/partial-write/out=/inplace=True mutations, fused AdamW/SGD (up to 16 read_write buffers, deterministic 16B vector_pointwise with zero VRAM spike), single/multi-buffer in-place reductions (explicit barrier before store), and runtime aliasing/injectivity/confinement enforcement; overlapping self-mutations like x[1:].copy_(x[:-1]) are strictly refused and gracefully recovered (4z8.9)",
    ),
    "deterministic scatter backward": ("effects", "missing", "fm5"),
    "2-D tiling": ("scheduling", "missing", "every kernel is one flattened range"),
    "CUDA graph capture (reduce-overhead)": (
        "runtime",
        "implemented",
        (
            "torch.compile mode='reduce-overhead', options={'triton.cudagraphs': True, ...}, "
            "and config.patch({'triton.cudagraphs': True}) via Inductor cudagraph_trees "
            "with compile_backend.reset() and configure_backend(...) (4z8.10); native "
            "LoadedKernel capture-pool metadata via per-context parameter-only "
            "cuda_ptx_write_words (zero host memory/events, eviction & GC safe), audited "
            "bridged CubeK capture (including HypercubeLastArrival workspace reset), "
            "capture-safe policy-preserving TunedKernel cold-selection bypass, upfront "
            "refusal of cold compile_backend or manual-capture eager fallback, static-input "
            "in-place mutations, and generator-boundary Philox RNG replay (GIL=off, triton-free)"
        ),
    ),
    "graceful fallback for unsupported kernels": (
        "runtime",
        "implemented",
        (
            "opt-in fallback='graceful' (4z8.3, default 'strict' fail-fast for "
            "qualification): Gate A capability-only exception filter + Gate B "
            "device-aware Triton-free replacement verification; Pass 1 targeted "
            "pre-lowering and Pass 2 bounded (max_retries=2) isolated "
            "origin-guided ATen FallbackKernel recovery; independent AOT "
            "fwd/bwd/inference EagerFallbackOutputCode with proactive saved-tensor "
            "layout constraints and AOT cache bypass; Dynamo region fallback "
            "preserving live module state; zero execution-time retry; thread-safe "
            "5-way FallbackRecorder provenance (inductor_extern, cpu_execution, "
            "node_fallback, inner_graph_fallback, region_fallback) and GIL=off"
        ),
    ),
    "matmul templates with fused epilogues (mm/addmm/bmm/baddbmm)": (
        "templates",
        "implemented",
        (
            "deferred CubeCLMultiTemplateBuffer lowering over cubek-matmul + "
            "cubek-compose CompiledComposeLaunch + vectorized RecordedWriteDestination "
            "(FP16, BF16, FP32 IEEE, FP32 TF32; contiguous, transposed, batched, "
            "broadcast; Inductor store_output rounding contract; static/dynamic "
            "zero-extent M/N/B/K semantics including addmm/baddbmm alpha/beta; "
            "default-mode fusion cost gate + GIL-free max-autotune competing "
            "against cuBLAS + compiled CubeCL epilogue; concurrent streams and "
            "interleaved CUDA graph capture including self-resetting split-K "
            "HypercubeLastArrival) (4x9.14); native ops.dot, quantized formats, "
            "prologue fusion, and mm_plus_mm dual-contraction deferred"
        ),
    ),
    "native NHWC Conv2d templates with fused epilogues (fwd/dX/dW)": (
        "templates",
        "implemented",
        (
            "deferred CubeCLMultiTemplateBuffer lowering over cubek-convolution + "
            "cubek-compose CompiledComposeLaunch (vectorized per-channel bias and "
            "generic PreparedSink/RecordedWriteDestination epilogues across "
            "BF16, FP16, FP32 TF32; forward, stride-1/2 phased dX, dW; default-mode "
            "small-channel NHWC stem fusion and clean inductor_extern cuDNN deferral "
            "for large-channel, NCHW, and FP32 IEEE convs; cost-gated NCHW conversion "
            "and competitive max-autotune vs cuDNN + compiled CubeCL epilogue; "
            "dynamic shapes and CUDA graph capture/replay) (4x9.14)"
        ),
    ),
    "native Windows": ("runtime", "missing", "s2m"),
    "compilation during training": ("runtime", "missing", "9zp"),
    "bounded metadata retention": ("runtime", "missing", "dm4"),
}


def _source():
    tree = ast.parse((INDUCTOR / "ops_handler.py").read_text())
    ops, reductions = [], []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "OpsHandler":
            ops = [
                n.name
                for n in node.body
                if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")
            ]
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "ReductionType"
        ):
            reductions = [e.value for e in node.value.slice.elts]
    tree = ast.parse((INDUCTOR / "codegen" / "common.py").read_text())
    features = next(
        [
            t.targets[0].id
            for t in n.body
            if isinstance(t, ast.Assign) and isinstance(t.targets[0], ast.Name)
        ]
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "BackendFeature"
    )
    return ops, reductions, features


def pinned_items():
    """The pinned Inductor's ops, reduction types and backend features."""
    return _source()


def render():
    sections = (
        ("Ops (`OpsHandler`)", OPS),
        ("Reduction types (`ReductionType`)", REDUCTIONS),
        ("Backend features (`BackendFeature`)", FEATURES),
        ("Other surfaces", SURFACES),
    )
    tables = [
        *OPS.values(),
        *REDUCTIONS.values(),
        *FEATURES.values(),
        *SURFACES.values(),
    ]
    lines = [
        "# Inductor backend contract coverage",
        "",
        "Generated by `python -m cubecl_torch.testing.coverage_inventory`; do not edit by hand.",
        "",
        (
            "Every op of Inductor's `OpsHandler`, every `ReductionType` and every "
            "`BackendFeature` in the pinned PyTorch, plus surfaces Inductor does not "
            "enumerate, assigned to a family with its status. Families list their "
            "prerequisites; that order is the work order, tracked in beads."
        ),
        "",
        "Statuses:",
        "",
        *(f"- **{k}**: {v}." for k, v in STATUS_MEANING.items()),
        "",
        "## Families",
        "",
        "| Family | Scope | Prerequisites | Beads | Implemented (declared domain) | Complete | Missing |",
        "|---|---|---|---|---|---|---|",
    ]
    for family, (title, prerequisites, beads, note) in FAMILIES.items():
        counts = {
            s: sum(1 for f, st, _ in tables if f == family and st == s)
            for s in ("implemented", "complete", "missing")
        }
        lines.append(
            f"| `{family}` | {title}. {note} | "
            f"{', '.join(f'`{p}`' for p in prerequisites) or '-'} | "
            f"{', '.join(beads) or '-'} | {counts['implemented']} | "
            f"{counts['complete']} | {counts['missing']} |"
        )
    for heading, table in sections:
        lines += [
            "",
            f"## {heading}",
            "",
            "| Item | Family | Status | Note |",
            "|---|---|---|---|",
        ]
        for name, (family, status, note) in table.items():
            lines.append(f"| `{name}` | `{family}` | {status} | {note} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    MARKDOWN.write_text(render())
    sys.stdout.write(f"wrote {MARKDOWN}\n")
