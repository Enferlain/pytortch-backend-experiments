"""CubeCL Inductor OpsHandler: scalar value tracking and bit-level op decompositions."""

import functools
import math

import torch
from torch._inductor.codegen.common import CSEVariable
from torch._inductor.ops_handler import DefaultHandler
from torch._inductor.virtualized import V
from torch._prims_common import get_computation_dtype

from cubecl_torch.compiler.errors import UnsupportedCubeCL
from cubecl_torch.inductor.admission import (
    ALIASES,
    ARITHMETIC,
    FLOATS,
    FP8,
    INTEGERS,
    OP_RULES,
    VALUES,
)
from cubecl_torch.runtime import dtypes

# Default PyTorch-matching overflow policies for FP8 target conversions.
FP8_OVERFLOW_POLICY = {
    torch.float8_e4m3fn: "saturate_finite",
    torch.float8_e5m2: "overflow_to_inf",
}
DTYPES = {d: dtypes.BY_TORCH[d].name for d in (*FLOATS, *FP8, *INTEGERS)}


class CubeCLValue(CSEVariable):
    """One scalar per CUDA unit, its SSA identity the CSE name. ``dtype`` is the
    compute dtype, ``semantic_dtype`` the dtype the value stands for."""

    def __init__(self, name, bounds, dtype, shape=()):
        super().__init__(name, bounds, dtype=dtype, shape=shape)
        self.ssa = name
        self.semantic_dtype = dtype


def json_float(value, *, preserve_nan_sign=False):
    """A float literal for the descriptor: non-finite values as strings."""
    value = float(value)
    if math.isfinite(value):
        return value
    if math.isnan(value):
        return "-nan" if preserve_nan_sign and math.copysign(1.0, value) < 0 else "nan"
    return "inf" if value > 0 else "-inf"


def fill(other, dtype):
    """A masked region's literal fill in the descriptor form of ``dtype``."""
    if dtype == torch.bool:
        return bool(other)
    if dtype in INTEGERS:
        if isinstance(other, float) and not other.is_integer():
            raise UnsupportedCubeCL(f"masked fill {other} is not a {dtype} value")
        return int(other)
    if dtype in FP8:
        return json_float(other, preserve_nan_sign=True)
    return json_float(other) if isinstance(other, float) else other


# The signed integer of each float format's width: bit-level float ops.
FLOAT_BITS = {
    d: dtypes.BY_NAME[f"int{dtypes.BY_TORCH[d].bits}"].torch_dtype for d in FLOATS
}


def float_bits(x):
    """x's bits in its own format (a float16/bfloat16 value rounded to it first)."""
    return CubeCLOps.to_dtype_bitcast(x, FLOAT_BITS[x.semantic_dtype], x.semantic_dtype)


def compute_bits(x):
    """The bits of x's compute value (float64 -> int64, float32/16-bit -> int32).
    Its sign is x's: rounding to a 16-bit format never changes a sign, but CUDA's
    conversion makes every NaN the positive canonical one, so sign tests skip the
    round trip, as Triton."""
    comp = torch.float64 if x.dtype == torch.float64 else torch.float32
    return CubeCLOps.to_dtype_bitcast(V.kernel.convert(x, comp), FLOAT_BITS[comp], comp)


def from_bits(bits, dtype):
    """The ``dtype`` value with these bits, in its compute dtype."""
    return CubeCLOps.to_dtype_bitcast(bits, dtype, FLOAT_BITS[dtype])


def promoted(*args):
    """The operands in their common dtype, as a binary op sees them."""
    semantic = functools.reduce(torch.promote_types, (x.semantic_dtype for x in args))
    dtype = get_computation_dtype(semantic)
    return [V.kernel.convert(x, dtype, semantic=semantic) for x in args]


def integral(name):
    """A rounding op: integer operands are already integral, as eager."""

    def op(x):
        return x if x.dtype in INTEGERS else V.kernel.operation(name, x)

    return staticmethod(op)


def integral_to_int(name):
    """Inductor's generic ``*_to_int``: the rounding op, then the cast."""

    def op(x, dtype):
        return CubeCLOps.to_dtype(getattr(CubeCLOps, name)(x), dtype)

    return staticmethod(op)


def canonical_region(record):
    """``record`` with the values its body defines renamed by position.

    Each fused node builds its masked regions under a scoped CSE, so identical
    regions differ only in those names; this key lets them share one value
    (and the reductions over them one reduction, as Triton's reduction cache).
    Only names defined inside the body are renamed: operands from outside keep
    theirs."""
    names = {}

    def collect(ops):
        for op in ops:
            if "id" in op:
                names[op["id"]] = f"%{len(names)}"
            if "body" in op:
                collect(op["body"])

    collect(record["body"])

    def rename(value, key=None):
        if isinstance(value, dict):
            return {k: rename(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [rename(v, key) for v in value]
        if key in ("id", "args", "result") and isinstance(value, str):
            return names.get(value, value)
        return value

    return rename(record)


class CubeCLOps(DefaultHandler):
    floor, ceil, trunc, round = map(integral, ("floor", "ceil", "trunc", "round"))
    floor_to_int, ceil_to_int, trunc_to_int, round_to_int = map(
        integral_to_int, ("floor", "ceil", "trunc", "round")
    )

    def _default(self, name, args, kwargs):
        name = ALIASES.get(name, name)
        if name in OP_RULES or name == "where":
            return V.kernel.operation(name, *args)
        raise UnsupportedCubeCL(f"CubeCL semantic operation {name} unsupported")

    @staticmethod
    def int_truediv(a, b):
        # Inductor's default: true division of the operands as float32, under
        # the float division policy (div.full, or division_rounding).
        return V.kernel.operation(
            "truediv",
            V.kernel.convert(a, torch.float32),
            V.kernel.convert(b, torch.float32),
        )

    @staticmethod
    def to_dtype_bitcast(x, dtype, src_dtype):
        # As Triton: round a float16/bfloat16 value held in float32 compute to
        # its source dtype first, reinterpret, then compute in float32 again.
        # FP8 values stay in their 1-byte representation directly (zero casts).
        # Never to or from bool: a reinterpreted byte need not be 0 or 1.
        allowed = (*VALUES, *FP8)
        if (
            dtype.itemsize != src_dtype.itemsize
            or dtype not in allowed
            or src_dtype not in allowed
            or torch.bool in (dtype, src_dtype)
        ):
            raise UnsupportedCubeCL(f"to_dtype_bitcast {src_dtype} to {dtype}")
        x = V.kernel.convert(x, src_dtype)
        bits = V.kernel.emit("bitcast", x, dtype=dtype, semantic=dtype)
        return V.kernel.convert(bits, get_computation_dtype(dtype), semantic=dtype)

    @staticmethod
    def remainder(a, b):
        # Python's remainder (the divisor's sign) over the C remainder, as
        # eager CUDA: for floats the exact fmod plus the divisor when the signs
        # differ. Inductor's generic form tests signbit over Triton's inexact
        # frem; with a nonzero r, < 0 decides the same, and a NaN r stays NaN.
        r = V.kernel.operation("mod", a, b)
        if r.dtype in INTEGERS and not INTEGERS[r.dtype][0]:
            return r  # unsigned: the remainders agree
        zero = CubeCLOps.constant(0 if r.dtype in INTEGERS else 0.0, r.semantic_dtype)
        signs = V.kernel.operation(
            "ne", V.kernel.operation("lt", r, zero), V.kernel.operation("lt", b, zero)
        )
        adjust = V.kernel.operation(
            "bitwise_and", V.kernel.operation("ne", r, zero), signs
        )
        return V.kernel.operation("where", adjust, V.kernel.operation("add", r, b), r)

    @staticmethod
    def identity(x):
        # x as is (Inductor uses it to trigger CSE, and for sign of a bool).
        return x

    @staticmethod
    def sign(x):
        # Triton's form: int8(x > 0) - int8(x < 0) in x's dtype, so NaN and
        # -0.0 give +0; integers -1, 0 or 1.
        zero = 0 if x.semantic_dtype in INTEGERS else 0.0
        above, below = (
            CubeCLOps.to_dtype(V.kernel.operation(op, x, zero), torch.int8)
            for op in ("gt", "lt")
        )
        return CubeCLOps.to_dtype(
            V.kernel.operation("sub", above, below), x.semantic_dtype
        )

    @staticmethod
    def signbit(x):
        # The sign bit: set for -0.0 and a negative NaN. Integers test < 0
        # (Inductor's lowering answers unsigned and bool itself).
        if x.semantic_dtype not in FLOAT_BITS:
            return V.kernel.operation("lt", x, 0)
        return V.kernel.operation("lt", compute_bits(x), 0)

    @staticmethod
    def copysign(x, y):
        # x's magnitude bits with y's sign bit, as libdevice copysign, on the
        # compute values (float64 in 64 bits; float32/16-bit in float32, rounding at store).
        x, y = promoted(x, y)
        dtype = x.semantic_dtype
        comp = x.dtype
        bits_dt = FLOAT_BITS[comp]
        width = torch.iinfo(bits_dt)
        bits = V.kernel.operation(
            "bitwise_or",
            V.kernel.operation("bitwise_and", compute_bits(x), width.max),
            V.kernel.operation("bitwise_and", compute_bits(y), width.min),
        )
        result = CubeCLOps.to_dtype_bitcast(bits, comp, bits_dt)
        return V.kernel.convert(result, get_computation_dtype(dtype), semantic=dtype)

    @staticmethod
    def nextafter(x, y):
        # As eager: one step of the operands' own format (float16/bfloat16 in
        # 16 bits, never float32), subnormals kept; x == y gives y, NaN gives NaN.
        x, y = promoted(x, y)
        dtype = x.semantic_dtype
        bx, by = float_bits(x), float_bits(y)
        x, y = from_bits(bx, dtype), from_bits(by, dtype)
        width = torch.iinfo(bx.semantic_dtype)
        # Bits grow away from zero: up when y lies beyond x on x's side.
        away = V.kernel.operation(
            "eq", V.kernel.operation("gt", y, x), V.kernel.operation("gt", x, 0.0)
        )
        step = V.kernel.operation(
            "where",
            away,
            V.kernel.operation("add", bx, 1),
            V.kernel.operation("sub", bx, 1),
        )
        # From zero: the smallest subnormal with y's sign.
        smallest = V.kernel.operation(
            "bitwise_or", V.kernel.operation("bitwise_and", by, width.min), 1
        )
        bits = V.kernel.operation(
            "where", V.kernel.operation("eq", x, 0.0), smallest, step
        )
        result = V.kernel.operation(
            "where", V.kernel.operation("eq", x, y), y, from_bits(bits, dtype)
        )
        unordered = V.kernel.operation(
            "bitwise_or",
            V.kernel.operation("isnan", x),
            V.kernel.operation("isnan", y),
        )
        return V.kernel.operation(
            "where", unordered, V.kernel.operation("add", x, y), result
        )

    @staticmethod
    def ldexp(x, n):
        # For float64, emit native CubeCL LdexpOp (CUDA libdevice ldexp(double, int))
        # with n wrapped to int32 as eager does. For float32/16-bit, keep musl's
        # scalbnf in float32 unchanged (0-diff on existing non-float64 kernels).
        dtype = x.semantic_dtype
        if dtype == torch.float64:
            y = V.kernel.convert(x, torch.float64)
            n = CubeCLOps.to_dtype(n, torch.int32)
            return V.kernel.emit(
                "ldexp", y, n, dtype=torch.float64, semantic=torch.float64
            )
        y = V.kernel.convert(x, torch.float32)
        n = CubeCLOps.to_dtype(n, torch.int32)
        for factor, bound, op, shift in (
            (2.0**127, 127, "gt", -127),
            (2.0**127, 127, "gt", -127),
            (2.0**-102, -126, "lt", 102),
            (2.0**-102, -126, "lt", 102),
        ):
            far = V.kernel.operation(op, n, bound)
            y = V.kernel.operation(
                "where", far, V.kernel.operation("mul", y, factor), y
            )
            n = V.kernel.operation("where", far, V.kernel.operation("add", n, shift), n)
        n = V.kernel.operation("maximum", V.kernel.operation("minimum", n, 127), -126)
        exponent = V.kernel.operation(
            "bitwise_left_shift", V.kernel.operation("add", n, 127), 23
        )
        scale = CubeCLOps.to_dtype_bitcast(exponent, torch.float32, torch.int32)
        result = V.kernel.operation("mul", y, scale)
        return V.kernel.convert(result, get_computation_dtype(dtype), semantic=dtype)

    @staticmethod
    def frexp(x):
        # musl's frexp on IEEE bits (float64 in 64 bits; float32/16-bit in 32 bits):
        # mantissa in [0.5, 1) with x's sign, int32 exponent; subnormals scaled by
        # 2**64 first; zeros, inf and NaN give (x, 0).
        dtype = x.semantic_dtype
        if dtype == torch.float64:
            work_dt = torch.float64
            bits_dt = torch.int64
            shift = 52
            exp_mask = 0x7FF
            bias_minus_1 = 1022
            mantissa_mask = -0x7FF0_0000_0000_0001
            half_exp_bits = 0x3FE0_0000_0000_0000
        else:
            work_dt = torch.float32
            bits_dt = torch.int32
            shift = 23
            exp_mask = 0xFF
            bias_minus_1 = 126
            mantissa_mask = -0x7F800001
            half_exp_bits = 0x3F000000
        # A float16/bfloat16 value computed in the kernel is rounded to its
        # format first, as eager stores it (a float32 0.99999994 is 1.0 there).
        x = V.kernel.convert(from_bits(float_bits(x), dtype), work_dt)
        subnormal = V.kernel.operation(
            "bitwise_and",
            V.kernel.operation(
                "lt", V.kernel.operation("abs", x), torch.finfo(work_dt).tiny
            ),
            V.kernel.operation("ne", x, 0.0),
        )
        scaled = V.kernel.operation(
            "where", subnormal, V.kernel.operation("mul", x, 2.0**64), x
        )
        bits = CubeCLOps.to_dtype_bitcast(scaled, bits_dt, work_dt)
        biased = V.kernel.operation(
            "bitwise_and",
            V.kernel.operation("bitwise_right_shift", bits, shift),
            exp_mask,
        )
        exponent = V.kernel.operation("sub", biased, bias_minus_1)
        exponent = V.kernel.operation(
            "where", subnormal, V.kernel.operation("sub", exponent, 64), exponent
        )
        if bits_dt != torch.int32:
            exponent = CubeCLOps.to_dtype(exponent, torch.int32)
        # Keep the sign and fraction, set the exponent of 0.5.
        mantissa = CubeCLOps.to_dtype_bitcast(
            V.kernel.operation(
                "bitwise_or",
                V.kernel.operation("bitwise_and", bits, mantissa_mask),
                half_exp_bits,
            ),
            work_dt,
            bits_dt,
        )
        special = V.kernel.operation(
            "bitwise_or",
            V.kernel.operation("eq", x, 0.0),
            V.kernel.operation(
                "bitwise_or",
                V.kernel.operation("isinf", x),
                V.kernel.operation("isnan", x),
            ),
        )
        mantissa = V.kernel.operation("where", special, x, mantissa)
        zero = CubeCLOps.constant(0, torch.int32)
        exponent = V.kernel.operation("where", special, zero, exponent)
        return (
            V.kernel.convert(mantissa, get_computation_dtype(dtype), semantic=dtype),
            exponent,
        )

    @staticmethod
    def square(x):
        # Inductor's generic form, as Triton: one multiply.
        return V.kernel.operation("mul", x, x)

    @staticmethod
    def sigmoid(x):
        # 1 / (1 + exp(-x)) in float32 compute with libm exp and IEEE division
        # (div_rn), matching PyTorch eager CUDA bit for bit and strictly
        # beating pinned Triton's tl.sigmoid (ex2.approx + div.full).
        if x.semantic_dtype not in FLOATS:
            raise UnsupportedCubeCL(f"sigmoid over {x.semantic_dtype}: {ARITHMETIC[2]}")
        one = CubeCLOps.constant(1.0, x.semantic_dtype)
        denom = V.kernel.operation(
            "add", one, V.kernel.operation("exp", V.kernel.operation("neg", x))
        )
        return V.kernel.operation("div_rn", one, denom)

    @staticmethod
    def relu(x):
        # Inductor's maximum(x, 0), as Triton, with the zero in x's dtype rather
        # than int32 (no promotion of int8/int16): NaN propagates, -0.0 gives +0.0.
        zero = 0 if x.semantic_dtype in INTEGERS else 0.0
        return V.kernel.operation(
            "maximum", x, CubeCLOps.constant(zero, x.semantic_dtype)
        )

    @staticmethod
    def logical_not(x):
        # As Triton: a zero test, which on bool is negation.
        if x.dtype == torch.bool:
            return V.kernel.operation("bitwise_not", x)
        zero = CubeCLOps.constant(0 if x.dtype in INTEGERS else 0.0, x.semantic_dtype)
        return V.kernel.operation("eq", x, zero)

    @staticmethod
    def constant(value, dtype):
        if dtype not in (*VALUES, *FP8):
            raise UnsupportedCubeCL(f"constant dtype {dtype}")
        if dtype == torch.bool:
            value = bool(value)
        elif dtype in INTEGERS:
            signed, width = INTEGERS[dtype]
            low, high = (
                (-(1 << (width - 1)), 1 << (width - 1)) if signed else (0, 1 << width)
            )
            if not isinstance(value, int) or not low <= value < high:
                raise UnsupportedCubeCL(f"{dtype} constant out of range")
        else:
            value = json_float(value, preserve_nan_sign=(dtype in FP8))
        # A scalar literal is not a load from low-precision tensor storage.
        # ATen CUDA's opmath scalar functors retain it in compute precision.
        # Explicit materialization/cast/store barriers still round tensor values.
        return V.kernel.emit(
            "constant", dtype=get_computation_dtype(dtype), semantic=dtype, value=value
        )

    @staticmethod
    def to_dtype(x, dtype, src_dtype=None, use_compute_types=True):
        if dtype not in (*VALUES, *FP8):
            raise UnsupportedCubeCL(f"cast dtype {dtype}")
        if (x.dtype == torch.float64 and dtype in FP8) or (
            x.dtype in FP8 and dtype == torch.float64
        ):
            raise UnsupportedCubeCL(
                f"conversion between float64 and {dtype if x.dtype == torch.float64 else x.dtype} is unsupported"
            )
        if dtype == torch.bool:
            if x.dtype == torch.bool:
                return x
            if x.dtype in FP8:
                # Decode FP8 to float32 before nonzero test so ±0.0 -> False and NaN -> True.
                x = V.kernel.convert(x, torch.float32)
            # As Triton: a nonzero test, so NaN is True by definition.
            zero = CubeCLOps.constant(
                0 if x.dtype in INTEGERS else 0.0, x.semantic_dtype
            )
            return V.kernel.operation("ne", x, zero)
        if dtype == torch.uint8 and x.dtype in (*FLOATS, *FP8):
            if x.dtype in FP8:
                x = V.kernel.convert(x, torch.float32)
            # Through int64 as eager's cast (c10 static_cast_with_inter_type):
            # values wrap instead of saturating at 0 or 255. Triton goes
            # through int16, which saturates beyond +-32767.
            x = V.kernel.convert(x, torch.int64)
        target = get_computation_dtype(dtype) if use_compute_types else dtype
        return V.kernel.convert(x, target, semantic=dtype)

    @staticmethod
    def index_expr(expr, dtype):
        # Pure-integer expressions keep the exact single-op int64 index path;
        # floating/rounding SymPy value expressions lower onto typed semantic SSA.
        return V.kernel.lower_value_expr(expr, dtype)

    value_expr = index_expr

    @staticmethod
    def masked(mask, body, other):
        return V.kernel.masked(mask, body, other)

    @staticmethod
    def rand(seed, counter):
        if seed.dtype != torch.int64 or counter.dtype != torch.int32:
            raise UnsupportedCubeCL("unsupported RNG dtype/algorithm contract")
        return V.kernel.emit(
            "rand",
            seed,
            counter,
            dtype=torch.float32,
            semantic=torch.float32,
            algorithm="philox4x32_10_4x_top24",
        )

    @staticmethod
    def randn(seed, counter):
        if seed.dtype != torch.int64 or counter.dtype != torch.int32:
            raise UnsupportedCubeCL("unsupported RNG dtype/algorithm contract")
        return V.kernel.emit(
            "randn",
            seed,
            counter,
            dtype=torch.float32,
            semantic=torch.float32,
            algorithm="philox4x32_10_4x_box_muller",
        )

    @staticmethod
    def randint64(seed, counter, low, high):
        if (
            seed.dtype != torch.int64
            or counter.dtype != torch.int32
            or low.dtype != torch.int64
            or high.dtype != torch.int64
        ):
            raise UnsupportedCubeCL("unsupported RNG dtype/algorithm contract")
        return V.kernel.emit(
            "randint64",
            seed,
            counter,
            low,
            high,
            dtype=torch.int64,
            semantic=torch.int64,
            algorithm="philox4x32_10_2x_mod_u64",
        )

    @staticmethod
    def indirect_indexing(value, size, check=True):
        return V.kernel.indirect_indexing(value, size, check)

    @staticmethod
    def load_seed(name, offset):
        return V.kernel.load(name, offset)
