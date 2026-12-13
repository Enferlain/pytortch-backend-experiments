use cubecl_core::ir::{
    dialect::math::{ErfcOp, ErfinvOp, Exp2PreciseOp, LgammaOp, TanhOp},
    prelude::*,
};

use crate::{
    hip::hip_op_with_out,
    shared::ty::TypedExtCPP,
    shared::unary::{lower_target_unop, tanh_via_f32},
    target::Hip,
};

// HIP's fp16 headers don't provide `htanh`/`h2tanh` like CUDA does, so half precision `tanh` has
// to be computed in f32.
lower_target_unop!(TanhOp, tanh_via_f32, Hip, |op, ctx| op
    .get_result(ctx)
    .is_half(ctx));

hip_op_with_out!(Exp2PreciseOp, |op, ctx| {
    format!("exp2({})", op.input(ctx).name(ctx))
});
hip_op_with_out!(ErfcOp, |op, ctx| {
    format!("erfc({})", op.input(ctx).name(ctx))
});
hip_op_with_out!(ErfinvOp, |op, ctx| {
    format!("erfinv({})", op.input(ctx).name(ctx))
});
hip_op_with_out!(LgammaOp, |op, ctx| {
    format!("lgamma({})", op.input(ctx).name(ctx))
});
