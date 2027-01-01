#![allow(clippy::type_complexity)]

//! [`cubek_sort::SortProgram`] implementation replaying recorded Inductor sort
//! prologue / epilogue SSA DAGs and exact `triton_helpers.sort_with_index` comparators.

use super::spec::SortSpec;
use crate::fusion::{RecordedBuffer, build_array_table, to_int64};
use crate::scan::RecordedScanTuple;
use crate::scan::RecordedScanTupleExpand;
use cubecl::ir::{
    ElemType, ExpandValue, FloatKind, IntKind, Scope, UIntKind,
    dialect::{
        bitwise::{BitwiseAndOp, BitwiseOrOp, ShiftLeftOp, ShiftRightOp},
        cmp::{
            FEqualOp, FGreaterThanOp, FLessThanOp, FNotEqualOp, IEqualOp, INotEqualOp,
            SGreaterThanOp, SLessThanOp, UGreaterThanOp, ULessThanOp,
        },
        general::{BoolNotOp, CastOp, ReinterpretCastOp, SelectOp},
    },
    pliron::{r#type::Typed, value::Value as IrValue},
};
use cubecl::prelude::*;
use cubecl::unexpanded;
use cubecl_torch_compiler::replay;
use cubek_sort::SortProgram;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;

/// Launch argument for [`RecordedSortProgram`].
#[allow(dead_code)]
#[derive(CubeType, CubeLaunch)]
pub struct RecordedSortArg {
    pub buffers: Sequence<RecordedBuffer>,
    pub runtime_scalars: Sequence<i64>,
    #[cube(comptime)]
    pub spec: Arc<SortSpec>,
}

fn zero_scalar(scope: &Scope, elem: ElemType) -> IrValue {
    let name = replay::elem_name(elem).expect("supported sort elem dtype");
    replay::zero(scope, name).expect("zero constant for sort elem")
}

fn u32_const(scope: &Scope, v: u32) -> IrValue {
    v.into_expand(scope).read_value(scope)
}

fn u64_const(scope: &Scope, v: u64) -> IrValue {
    v.into_expand(scope).read_value(scope)
}

fn cast_if_needed(scope: &Scope, val: IrValue, elem: ElemType) -> IrValue {
    let target = elem.to_type(scope.ctx());
    if val.get_type(scope.ctx()) == target {
        return val;
    }
    scope.register_with_result(&CastOp::new(scope.ctx_mut(), target, val))
}

/// Lossless bit-preserving conversion of any supported scalar into `(lo, hi)` `u32` words.
fn scalar_to_u32_pair(scope: &Scope, val: IrValue, elem: ElemType) -> (IrValue, IrValue) {
    let u32_ty = ElemType::UInt(UIntKind::U32).to_type(scope.ctx());
    let u64_ty = ElemType::UInt(UIntKind::U64).to_type(scope.ctx());
    let zero = u32_const(scope, 0);
    match elem {
        ElemType::Bool => {
            let one = u32_const(scope, 1);
            let lo = scope.register_with_result(&SelectOp::new(scope.ctx_mut(), val, one, zero));
            (lo, zero)
        }
        ElemType::UInt(UIntKind::U8 | UIntKind::U16) => {
            let lo = scope.register_with_result(&CastOp::new(scope.ctx_mut(), u32_ty, val));
            (lo, zero)
        }
        ElemType::Int(IntKind::I8) => {
            let u8_ty = ElemType::UInt(UIntKind::U8).to_type(scope.ctx());
            let raw =
                scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), u8_ty, val));
            let lo = scope.register_with_result(&CastOp::new(scope.ctx_mut(), u32_ty, raw));
            (lo, zero)
        }
        ElemType::Int(IntKind::I16) | ElemType::Float(FloatKind::F16 | FloatKind::BF16) => {
            let u16_ty = ElemType::UInt(UIntKind::U16).to_type(scope.ctx());
            let raw =
                scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), u16_ty, val));
            let lo = scope.register_with_result(&CastOp::new(scope.ctx_mut(), u32_ty, raw));
            (lo, zero)
        }
        ElemType::UInt(UIntKind::U32) => (val, zero),
        ElemType::Int(IntKind::I32) | ElemType::Float(FloatKind::F32) => {
            let lo =
                scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), u32_ty, val));
            (lo, zero)
        }
        ElemType::UInt(UIntKind::U64)
        | ElemType::Int(IntKind::I64)
        | ElemType::Float(FloatKind::F64) => {
            let bits = if elem == ElemType::UInt(UIntKind::U64) {
                val
            } else {
                scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), u64_ty, val))
            };
            let lo = scope.register_with_result(&CastOp::new(scope.ctx_mut(), u32_ty, bits));
            let shifted = scope.register_with_result(&ShiftRightOp::new(
                scope.ctx_mut(),
                bits,
                u64_const(scope, 32),
            ));
            let hi = scope.register_with_result(&CastOp::new(scope.ctx_mut(), u32_ty, shifted));
            (lo, hi)
        }
        other => panic!("unsupported sort element type for u32 packing: {other:?}"),
    }
}

/// Lossless bit-preserving reconstruction of any supported scalar from `(lo, hi)` `u32` words.
fn u32_pair_to_scalar(scope: &Scope, lo: IrValue, hi: IrValue, elem: ElemType) -> IrValue {
    let target_ty = elem.to_type(scope.ctx());
    let u64_ty = ElemType::UInt(UIntKind::U64).to_type(scope.ctx());
    match elem {
        ElemType::Bool => {
            let zero = u32_const(scope, 0);
            scope.register_with_result(&INotEqualOp::new(scope.ctx_mut(), lo, zero))
        }
        ElemType::UInt(UIntKind::U8 | UIntKind::U16) => {
            scope.register_with_result(&CastOp::new(scope.ctx_mut(), target_ty, lo))
        }
        ElemType::Int(IntKind::I8) => {
            let u8_ty = ElemType::UInt(UIntKind::U8).to_type(scope.ctx());
            let raw = scope.register_with_result(&CastOp::new(scope.ctx_mut(), u8_ty, lo));
            scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), target_ty, raw))
        }
        ElemType::Int(IntKind::I16) | ElemType::Float(FloatKind::F16 | FloatKind::BF16) => {
            let u16_ty = ElemType::UInt(UIntKind::U16).to_type(scope.ctx());
            let raw = scope.register_with_result(&CastOp::new(scope.ctx_mut(), u16_ty, lo));
            scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), target_ty, raw))
        }
        ElemType::UInt(UIntKind::U32) => lo,
        ElemType::Int(IntKind::I32) | ElemType::Float(FloatKind::F32) => {
            scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), target_ty, lo))
        }
        ElemType::UInt(UIntKind::U64)
        | ElemType::Int(IntKind::I64)
        | ElemType::Float(FloatKind::F64) => {
            let lo64 = scope.register_with_result(&CastOp::new(scope.ctx_mut(), u64_ty, lo));
            let hi64 = scope.register_with_result(&CastOp::new(scope.ctx_mut(), u64_ty, hi));
            let hi_shifted = scope.register_with_result(&ShiftLeftOp::new(
                scope.ctx_mut(),
                hi64,
                u64_const(scope, 32),
            ));
            let bits =
                scope.register_with_result(&BitwiseOrOp::new(scope.ctx_mut(), hi_shifted, lo64));
            if elem == ElemType::UInt(UIntKind::U64) {
                bits
            } else {
                scope.register_with_result(&ReinterpretCastOp::new(
                    scope.ctx_mut(),
                    target_ty,
                    bits,
                ))
            }
        }
        other => panic!("unsupported sort element type for u32 unpacking: {other:?}"),
    }
}

fn build_scalars(
    arg: &RecordedSortArgExpand,
    scope: &Scope,
    col: NativeExpand<usize>,
) -> Vec<IrValue> {
    let mut scalars: Vec<IrValue> = arg
        .runtime_scalars
        .iter_cloned()
        .map(|s| s.read_value(scope))
        .collect();
    scalars.push(to_int64(scope, col.read_value(scope)));
    scalars
}

fn emit_int_gt(scope: &Scope, lhs: IrValue, rhs: IrValue, elem: ElemType) -> IrValue {
    match elem {
        ElemType::Int(_) => {
            scope.register_with_result(&SGreaterThanOp::new(scope.ctx_mut(), lhs, rhs))
        }
        ElemType::UInt(_) => {
            scope.register_with_result(&UGreaterThanOp::new(scope.ctx_mut(), lhs, rhs))
        }
        other => panic!("sort index must be integer, got {other:?}"),
    }
}

/// [`SortProgram`] executing recorded Inductor sort descriptors inside `cubek-sort`.
pub struct RecordedSortProgram;

impl SortProgram for RecordedSortProgram {
    type Arg = RecordedSortArg;
    type Carry = RecordedScanTuple;

    fn zero_carry(_arg: &mut Self::Arg) -> Self::Carry {
        unexpanded!()
    }

    fn load_prologue(
        _arg: &mut Self::Arg,
        _row: usize,
        _col: usize,
    ) -> (u32, u32, u32, u32, Self::Carry) {
        unexpanded!()
    }

    fn store_epilogue(
        _arg: &mut Self::Arg,
        _row: usize,
        _col: usize,
        _val_lo: u32,
        _val_hi: u32,
        _idx_lo: u32,
        _idx_hi: u32,
        _carry: Self::Carry,
    ) {
        unexpanded!()
    }

    fn compare_after(
        _arg: &mut Self::Arg,
        _left_val_lo: u32,
        _left_val_hi: u32,
        _left_idx_lo: u32,
        _left_idx_hi: u32,
        _right_val_lo: u32,
        _right_val_hi: u32,
        _right_idx_lo: u32,
        _right_idx_hi: u32,
        _stable: bool,
        _descending: bool,
    ) -> bool {
        unexpanded!()
    }

    fn __expand_zero_carry(
        scope: &Scope,
        arg: &mut RecordedSortArgExpand,
    ) -> RecordedScanTupleExpand {
        let slots = arg
            .spec
            .carry_elems
            .iter()
            .map(|&e| ExpandValue::from(zero_scalar(scope, e)))
            .collect();
        RecordedScanTupleExpand { slots }
    }

    fn __expand_load_prologue(
        scope: &Scope,
        arg: &mut RecordedSortArgExpand,
        row: NativeExpand<usize>,
        col: NativeExpand<usize>,
    ) -> (
        NativeExpand<u32>,
        NativeExpand<u32>,
        NativeExpand<u32>,
        NativeExpand<u32>,
        RecordedScanTupleExpand,
    ) {
        let ops: Vec<Value> = serde_json::from_str(&arg.spec.prologue_ops_json)
            .expect("valid sort prologue_ops_json");
        let arrays =
            build_array_table(&arg.buffers, &arg.spec.buffer_slots, arg.spec.total_buffers);
        let linear = to_int64(scope, row.read_value(scope));
        let scalars = build_scalars(arg, scope, col);
        let mut values = HashMap::new();
        replay::emit_with_effects(scope, &ops, &arrays, linear, &scalars, &mut values)
            .expect("sort prologue replay");

        let raw_val = *values
            .get(&arg.spec.val_input_id)
            .expect("sort prologue must define value input");
        let val_cast = cast_if_needed(scope, raw_val, arg.spec.val_elem);
        let (v0, v1) = scalar_to_u32_pair(scope, val_cast, arg.spec.val_elem);

        let raw_idx = *values
            .get(&arg.spec.idx_input_id)
            .expect("sort prologue must define index input");
        let idx_cast = cast_if_needed(scope, raw_idx, arg.spec.idx_elem);
        let (i0, i1) = scalar_to_u32_pair(scope, idx_cast, arg.spec.idx_elem);

        let carry_slots = arg
            .spec
            .carry_ids
            .iter()
            .zip(&arg.spec.carry_elems)
            .map(|(id, &elem)| {
                let raw = *values
                    .get(id)
                    .unwrap_or_else(|| panic!("sort prologue did not produce carry {id:?}"));
                ExpandValue::from(cast_if_needed(scope, raw, elem))
            })
            .collect();

        (
            NativeExpand::from(ExpandValue::from(v0)),
            NativeExpand::from(ExpandValue::from(v1)),
            NativeExpand::from(ExpandValue::from(i0)),
            NativeExpand::from(ExpandValue::from(i1)),
            RecordedScanTupleExpand { slots: carry_slots },
        )
    }

    fn __expand_store_epilogue(
        scope: &Scope,
        arg: &mut RecordedSortArgExpand,
        row: NativeExpand<usize>,
        col: NativeExpand<usize>,
        val_lo: NativeExpand<u32>,
        val_hi: NativeExpand<u32>,
        idx_lo: NativeExpand<u32>,
        idx_hi: NativeExpand<u32>,
        carry: RecordedScanTupleExpand,
    ) {
        let ops: Vec<Value> = serde_json::from_str(&arg.spec.epilogue_ops_json)
            .expect("valid sort epilogue_ops_json");
        let arrays =
            build_array_table(&arg.buffers, &arg.spec.buffer_slots, arg.spec.total_buffers);
        let linear = to_int64(scope, row.read_value(scope));
        let scalars = build_scalars(arg, scope, col);

        let val = u32_pair_to_scalar(
            scope,
            val_lo.read_value(scope),
            val_hi.read_value(scope),
            arg.spec.val_elem,
        );
        let idx = u32_pair_to_scalar(
            scope,
            idx_lo.read_value(scope),
            idx_hi.read_value(scope),
            arg.spec.idx_elem,
        );

        let mut values = HashMap::new();
        values.insert(arg.spec.val_output_id.clone(), val);
        values.insert(arg.spec.idx_output_id.clone(), idx);
        for (id, ev) in arg.spec.carry_ids.iter().zip(carry.slots) {
            values.insert(id.clone(), ev.read_value(scope));
        }

        replay::emit_with_effects(scope, &ops, &arrays, linear, &scalars, &mut values)
            .expect("sort epilogue replay");
    }

    fn __expand_compare_after(
        scope: &Scope,
        arg: &mut RecordedSortArgExpand,
        left_val_lo: NativeExpand<u32>,
        left_val_hi: NativeExpand<u32>,
        left_idx_lo: NativeExpand<u32>,
        left_idx_hi: NativeExpand<u32>,
        right_val_lo: NativeExpand<u32>,
        right_val_hi: NativeExpand<u32>,
        right_idx_lo: NativeExpand<u32>,
        right_idx_hi: NativeExpand<u32>,
        stable: bool,
        descending: bool,
    ) -> NativeExpand<bool> {
        let lv0 = left_val_lo.read_value(scope);
        let lv1 = left_val_hi.read_value(scope);
        let rv0 = right_val_lo.read_value(scope);
        let rv1 = right_val_hi.read_value(scope);
        let val_elem = arg.spec.val_elem;
        let idx_elem = arg.spec.idx_elem;

        let cond = match val_elem {
            ElemType::Float(fk) => {
                let mut lv = u32_pair_to_scalar(scope, lv0, lv1, val_elem);
                let mut rv = u32_pair_to_scalar(scope, rv0, rv1, val_elem);
                // Upcast f16/bf16 to f32 for IEEE-754 comparison while keeping raw bits untouched.
                if matches!(fk, FloatKind::F16 | FloatKind::BF16) {
                    let f32_ty = ElemType::Float(FloatKind::F32).to_type(scope.ctx());
                    lv = scope.register_with_result(&CastOp::new(scope.ctx_mut(), f32_ty, lv));
                    rv = scope.register_with_result(&CastOp::new(scope.ctx_mut(), f32_ty, rv));
                }
                let l_nan = scope.register_with_result(&FNotEqualOp::new(scope.ctx_mut(), lv, lv));
                let r_nan = scope.register_with_result(&FNotEqualOp::new(scope.ctx_mut(), rv, rv));
                let mut c = if descending {
                    let lt = scope.register_with_result(&FLessThanOp::new(scope.ctx_mut(), lv, rv));
                    let nan_part = if stable {
                        let not_l =
                            scope.register_with_result(&BoolNotOp::new(scope.ctx_mut(), l_nan));
                        scope.register_with_result(&BitwiseAndOp::new(
                            scope.ctx_mut(),
                            r_nan,
                            not_l,
                        ))
                    } else {
                        r_nan
                    };
                    scope.register_with_result(&BitwiseOrOp::new(scope.ctx_mut(), lt, nan_part))
                } else {
                    let gt =
                        scope.register_with_result(&FGreaterThanOp::new(scope.ctx_mut(), lv, rv));
                    let nan_part = if stable {
                        let not_r =
                            scope.register_with_result(&BoolNotOp::new(scope.ctx_mut(), r_nan));
                        scope.register_with_result(&BitwiseAndOp::new(
                            scope.ctx_mut(),
                            l_nan,
                            not_r,
                        ))
                    } else {
                        l_nan
                    };
                    scope.register_with_result(&BitwiseOrOp::new(scope.ctx_mut(), gt, nan_part))
                };
                if stable {
                    let feq = scope.register_with_result(&FEqualOp::new(scope.ctx_mut(), lv, rv));
                    let both_nan = scope.register_with_result(&BitwiseAndOp::new(
                        scope.ctx_mut(),
                        l_nan,
                        r_nan,
                    ));
                    let eq = scope.register_with_result(&BitwiseOrOp::new(
                        scope.ctx_mut(),
                        feq,
                        both_nan,
                    ));
                    let li = u32_pair_to_scalar(
                        scope,
                        left_idx_lo.read_value(scope),
                        left_idx_hi.read_value(scope),
                        idx_elem,
                    );
                    let ri = u32_pair_to_scalar(
                        scope,
                        right_idx_lo.read_value(scope),
                        right_idx_hi.read_value(scope),
                        idx_elem,
                    );
                    let idx_gt = emit_int_gt(scope, li, ri, idx_elem);
                    let tie =
                        scope.register_with_result(&BitwiseAndOp::new(scope.ctx_mut(), eq, idx_gt));
                    c = scope.register_with_result(&BitwiseOrOp::new(scope.ctx_mut(), c, tie));
                }
                c
            }
            ElemType::Int(_) => {
                let lv = u32_pair_to_scalar(scope, lv0, lv1, val_elem);
                let rv = u32_pair_to_scalar(scope, rv0, rv1, val_elem);
                let mut c = if descending {
                    scope.register_with_result(&SLessThanOp::new(scope.ctx_mut(), lv, rv))
                } else {
                    scope.register_with_result(&SGreaterThanOp::new(scope.ctx_mut(), lv, rv))
                };
                if stable {
                    let eq = scope.register_with_result(&IEqualOp::new(scope.ctx_mut(), lv, rv));
                    let li = u32_pair_to_scalar(
                        scope,
                        left_idx_lo.read_value(scope),
                        left_idx_hi.read_value(scope),
                        idx_elem,
                    );
                    let ri = u32_pair_to_scalar(
                        scope,
                        right_idx_lo.read_value(scope),
                        right_idx_hi.read_value(scope),
                        idx_elem,
                    );
                    let idx_gt = emit_int_gt(scope, li, ri, idx_elem);
                    let tie =
                        scope.register_with_result(&BitwiseAndOp::new(scope.ctx_mut(), eq, idx_gt));
                    c = scope.register_with_result(&BitwiseOrOp::new(scope.ctx_mut(), c, tie));
                }
                c
            }
            ElemType::UInt(_) => {
                let lv = u32_pair_to_scalar(scope, lv0, lv1, val_elem);
                let rv = u32_pair_to_scalar(scope, rv0, rv1, val_elem);
                let mut c = if descending {
                    scope.register_with_result(&ULessThanOp::new(scope.ctx_mut(), lv, rv))
                } else {
                    scope.register_with_result(&UGreaterThanOp::new(scope.ctx_mut(), lv, rv))
                };
                if stable {
                    let eq = scope.register_with_result(&IEqualOp::new(scope.ctx_mut(), lv, rv));
                    let li = u32_pair_to_scalar(
                        scope,
                        left_idx_lo.read_value(scope),
                        left_idx_hi.read_value(scope),
                        idx_elem,
                    );
                    let ri = u32_pair_to_scalar(
                        scope,
                        right_idx_lo.read_value(scope),
                        right_idx_hi.read_value(scope),
                        idx_elem,
                    );
                    let idx_gt = emit_int_gt(scope, li, ri, idx_elem);
                    let tie =
                        scope.register_with_result(&BitwiseAndOp::new(scope.ctx_mut(), eq, idx_gt));
                    c = scope.register_with_result(&BitwiseOrOp::new(scope.ctx_mut(), c, tie));
                }
                c
            }
            ElemType::Bool => {
                let mut c = if descending {
                    scope.register_with_result(&ULessThanOp::new(scope.ctx_mut(), lv0, rv0))
                } else {
                    scope.register_with_result(&UGreaterThanOp::new(scope.ctx_mut(), lv0, rv0))
                };
                if stable {
                    let eq = scope.register_with_result(&IEqualOp::new(scope.ctx_mut(), lv0, rv0));
                    let li = u32_pair_to_scalar(
                        scope,
                        left_idx_lo.read_value(scope),
                        left_idx_hi.read_value(scope),
                        idx_elem,
                    );
                    let ri = u32_pair_to_scalar(
                        scope,
                        right_idx_lo.read_value(scope),
                        right_idx_hi.read_value(scope),
                        idx_elem,
                    );
                    let idx_gt = emit_int_gt(scope, li, ri, idx_elem);
                    let tie =
                        scope.register_with_result(&BitwiseAndOp::new(scope.ctx_mut(), eq, idx_gt));
                    c = scope.register_with_result(&BitwiseOrOp::new(scope.ctx_mut(), c, tie));
                }
                c
            }
            other => panic!("unsupported sort value element type: {other:?}"),
        };

        NativeExpand::from(ExpandValue::from(cond))
    }
}
