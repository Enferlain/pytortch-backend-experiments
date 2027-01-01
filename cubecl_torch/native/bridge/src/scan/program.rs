//! [`cubek_scan::ScanProgram`] implementation replaying recorded Inductor SSA DAGs.

use super::spec::ScanSpec;
use crate::fusion::{RecordedBuffer, build_array_table, int64, to_int64};
use cubecl::frontend::assign;
use cubecl::ir::{
    ElemType, ExpandValue, FloatKind, IntKind, Scope, UIntKind,
    dialect::{
        bitwise::{BitwiseOrOp, ShiftLeftOp, ShiftRightOp},
        cmp::INotEqualOp,
        general::{CastOp, ReinterpretCastOp, SelectOp},
        plane::ShuffleUpOp,
    },
    pliron::{r#type::Typed, value::Value as IrValue},
};
use cubecl::prelude::*;
use cubecl::unexpanded;
use cubecl_torch_compiler::replay;
use cubek_scan::ScanProgram;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;

#[cube]
fn smem_store_u32(smem: &mut Shared<[u32]>, pos: usize, val: u32) {
    smem[pos] = val;
}

#[cube]
fn smem_load_u32(smem: &mut Shared<[u32]>, pos: usize) -> u32 {
    smem[pos]
}

/// Heterogeneous tuple of SSA scalar values (`K in 1..=4` scan items or prologue->epilogue carries).
pub struct RecordedScanTuple;

#[derive(Clone)]
pub struct RecordedScanTupleExpand {
    pub slots: Vec<ExpandValue>,
}

impl CubeType for RecordedScanTuple {
    type ExpandType = RecordedScanTupleExpand;
}

impl IntoExpand for RecordedScanTupleExpand {
    type Expand = Self;
    fn into_expand(self, _: &Scope) -> Self {
        self
    }
}

impl ExpandTypeClone for RecordedScanTupleExpand {
    fn clone_unchecked(&self) -> Self {
        self.clone()
    }
}

impl PlaceExpand for RecordedScanTupleExpand {
    fn create_mut_place(self, scope: &Scope) -> Self {
        let slots = self
            .slots
            .into_iter()
            .map(|ev| {
                let val = ev.read_value(scope);
                let ty = val.get_type(scope.ctx());
                let local = scope.create_local_mut(ty, None);
                let out = ExpandValue::from(local);
                assign::expand_element(scope, ExpandValue::from(val), out);
                out
            })
            .collect();
        Self { slots }
    }

    fn read_place(self, scope: &Scope) -> Self {
        let slots = self
            .slots
            .into_iter()
            .map(|ev| ExpandValue::from(ev.read_value(scope)))
            .collect();
        Self { slots }
    }
}

impl Assign for RecordedScanTupleExpand {
    fn __expand_assign_method(&mut self, scope: &Scope, value: Self) {
        assert_eq!(
            self.slots.len(),
            value.slots.len(),
            "RecordedScanTuple slot count mismatch during assign"
        );
        for (dst, src) in self.slots.iter().zip(value.slots) {
            assign::expand_element(scope, src, *dst);
        }
    }
}

impl CubeDebug for RecordedScanTupleExpand {}

impl AsRefExpand for RecordedScanTupleExpand {
    fn __expand_ref_method(&self, _: &Scope) -> &Self {
        self
    }
}

impl AsMutExpand for RecordedScanTupleExpand {
    fn __expand_ref_mut_method(&mut self, _: &Scope) -> &mut Self {
        self
    }
}

impl Clone for RecordedScanTuple {
    fn clone(&self) -> Self {
        Self
    }
}

/// Launch argument for [`RecordedScanProgram`].
#[allow(dead_code)]
#[derive(CubeType, CubeLaunch)]
pub struct RecordedScanArg {
    pub buffers: Sequence<RecordedBuffer>,
    pub runtime_scalars: Sequence<i64>,
    #[cube(comptime)]
    pub spec: Arc<ScanSpec>,
}

pub struct RecordedScanProgram;

fn zero_scalar(scope: &Scope, elem: ElemType) -> IrValue {
    let name = replay::elem_name(elem).expect("supported scan elem dtype");
    replay::zero(scope, name).expect("zero constant for scan elem")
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

/// Lossless bit-preserving conversion of any supported scalar into 1 or 2 `u32` words.
fn scalar_to_u32_words(scope: &Scope, val: IrValue, elem: ElemType) -> Vec<IrValue> {
    let u32_ty = ElemType::UInt(UIntKind::U32).to_type(scope.ctx());
    let u64_ty = ElemType::UInt(UIntKind::U64).to_type(scope.ctx());
    match elem {
        ElemType::Bool => {
            let one = u32_const(scope, 1);
            let zero = u32_const(scope, 0);
            vec![scope.register_with_result(&SelectOp::new(scope.ctx_mut(), val, one, zero))]
        }
        ElemType::UInt(UIntKind::U8 | UIntKind::U16) => {
            vec![scope.register_with_result(&CastOp::new(scope.ctx_mut(), u32_ty, val))]
        }
        ElemType::Int(IntKind::I8) => {
            let u8_ty = ElemType::UInt(UIntKind::U8).to_type(scope.ctx());
            let raw =
                scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), u8_ty, val));
            vec![scope.register_with_result(&CastOp::new(scope.ctx_mut(), u32_ty, raw))]
        }
        ElemType::Int(IntKind::I16) | ElemType::Float(FloatKind::F16 | FloatKind::BF16) => {
            let u16_ty = ElemType::UInt(UIntKind::U16).to_type(scope.ctx());
            let raw =
                scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), u16_ty, val));
            vec![scope.register_with_result(&CastOp::new(scope.ctx_mut(), u32_ty, raw))]
        }
        ElemType::UInt(UIntKind::U32) => vec![val],
        ElemType::Int(IntKind::I32) | ElemType::Float(FloatKind::F32) => {
            vec![scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), u32_ty, val))]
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
            vec![lo, hi]
        }
        other => panic!("unsupported scan element type for u32 packing: {other:?}"),
    }
}

/// Lossless bit-preserving reconstruction of any supported scalar from 1 or 2 `u32` words.
fn u32_words_to_scalar(scope: &Scope, words: &[IrValue], elem: ElemType) -> IrValue {
    let target_ty = elem.to_type(scope.ctx());
    let u64_ty = ElemType::UInt(UIntKind::U64).to_type(scope.ctx());
    match elem {
        ElemType::Bool => {
            let zero = u32_const(scope, 0);
            scope.register_with_result(&INotEqualOp::new(scope.ctx_mut(), words[0], zero))
        }
        ElemType::UInt(UIntKind::U8 | UIntKind::U16) => {
            scope.register_with_result(&CastOp::new(scope.ctx_mut(), target_ty, words[0]))
        }
        ElemType::Int(IntKind::I8) => {
            let u8_ty = ElemType::UInt(UIntKind::U8).to_type(scope.ctx());
            let raw = scope.register_with_result(&CastOp::new(scope.ctx_mut(), u8_ty, words[0]));
            scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), target_ty, raw))
        }
        ElemType::Int(IntKind::I16) | ElemType::Float(FloatKind::F16 | FloatKind::BF16) => {
            let u16_ty = ElemType::UInt(UIntKind::U16).to_type(scope.ctx());
            let raw = scope.register_with_result(&CastOp::new(scope.ctx_mut(), u16_ty, words[0]));
            scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), target_ty, raw))
        }
        ElemType::UInt(UIntKind::U32) => words[0],
        ElemType::Int(IntKind::I32) | ElemType::Float(FloatKind::F32) => scope
            .register_with_result(&ReinterpretCastOp::new(
                scope.ctx_mut(),
                target_ty,
                words[0],
            )),
        ElemType::UInt(UIntKind::U64)
        | ElemType::Int(IntKind::I64)
        | ElemType::Float(FloatKind::F64) => {
            let lo = scope.register_with_result(&CastOp::new(scope.ctx_mut(), u64_ty, words[0]));
            let hi = scope.register_with_result(&CastOp::new(scope.ctx_mut(), u64_ty, words[1]));
            let hi_shifted = scope.register_with_result(&ShiftLeftOp::new(
                scope.ctx_mut(),
                hi,
                u64_const(scope, 32),
            ));
            let bits =
                scope.register_with_result(&BitwiseOrOp::new(scope.ctx_mut(), hi_shifted, lo));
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
        other => panic!("unsupported scan element type for u32 unpacking: {other:?}"),
    }
}

fn build_scalars(
    arg: &RecordedScanArgExpand,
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

impl ScanProgram for RecordedScanProgram {
    type Arg = RecordedScanArg;
    type Item = RecordedScanTuple;
    type Carry = RecordedScanTuple;

    fn zero_item(_arg: &mut Self::Arg) -> Self::Item {
        unexpanded!()
    }
    fn zero_carry(_arg: &mut Self::Arg) -> Self::Carry {
        unexpanded!()
    }
    fn load_prologue(_arg: &mut Self::Arg, _row: usize, _col: usize) -> (Self::Item, Self::Carry) {
        unexpanded!()
    }
    fn combine(_arg: &mut Self::Arg, _lhs: Self::Item, _rhs: Self::Item) -> Self::Item {
        unexpanded!()
    }
    fn select_item(
        _arg: &mut Self::Arg,
        _cond: bool,
        _if_true: Self::Item,
        _if_false: Self::Item,
    ) -> Self::Item {
        unexpanded!()
    }
    fn shuffle_up(_arg: &mut Self::Arg, _item: Self::Item, _delta: u32) -> Self::Item {
        unexpanded!()
    }
    fn write_shared(
        _arg: &mut Self::Arg,
        _smem: &mut Shared<[u32]>,
        _base: usize,
        _item: Self::Item,
    ) {
        unexpanded!()
    }
    fn read_shared(_arg: &mut Self::Arg, _smem: &mut Shared<[u32]>, _base: usize) -> Self::Item {
        unexpanded!()
    }
    fn pack_u64(_arg: &mut Self::Arg, _item: Self::Item) -> u64 {
        unexpanded!()
    }
    fn unpack_u64(_arg: &mut Self::Arg, _bits: u64) -> Self::Item {
        unexpanded!()
    }
    fn store_epilogue(
        _arg: &mut Self::Arg,
        _row: usize,
        _col: usize,
        _scanned: Self::Item,
        _carry: Self::Carry,
    ) {
        unexpanded!()
    }

    fn __expand_zero_item(
        scope: &Scope,
        arg: &mut RecordedScanArgExpand,
    ) -> RecordedScanTupleExpand {
        let slots = arg
            .spec
            .scan_elems
            .iter()
            .map(|&e| ExpandValue::from(zero_scalar(scope, e)))
            .collect();
        RecordedScanTupleExpand { slots }
    }

    fn __expand_zero_carry(
        scope: &Scope,
        arg: &mut RecordedScanArgExpand,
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
        arg: &mut RecordedScanArgExpand,
        row: NativeExpand<usize>,
        col: NativeExpand<usize>,
    ) -> (RecordedScanTupleExpand, RecordedScanTupleExpand) {
        let ops: Vec<Value> =
            serde_json::from_str(&arg.spec.prologue_ops_json).expect("valid prologue ops JSON");
        let arrays =
            build_array_table(&arg.buffers, &arg.spec.buffer_slots, arg.spec.total_buffers);
        let linear = to_int64(scope, row.read_value(scope));
        let scalars = build_scalars(arg, scope, col);
        let mut values = HashMap::new();
        replay::emit_with_effects(scope, &ops, &arrays, linear, &scalars, &mut values)
            .expect("scan prologue replay");

        let item_slots = arg
            .spec
            .scan_input_ids
            .iter()
            .zip(&arg.spec.scan_elems)
            .map(|(id, &elem)| {
                let raw = *values
                    .get(id)
                    .unwrap_or_else(|| panic!("prologue did not produce scan input {id:?}"));
                ExpandValue::from(cast_if_needed(scope, raw, elem))
            })
            .collect();
        let carry_slots = arg
            .spec
            .carry_ids
            .iter()
            .zip(&arg.spec.carry_elems)
            .map(|(id, &elem)| {
                let raw = *values
                    .get(id)
                    .unwrap_or_else(|| panic!("prologue did not produce carry {id:?}"));
                ExpandValue::from(cast_if_needed(scope, raw, elem))
            })
            .collect();
        (
            RecordedScanTupleExpand { slots: item_slots },
            RecordedScanTupleExpand { slots: carry_slots },
        )
    }

    fn __expand_combine(
        scope: &Scope,
        arg: &mut RecordedScanArgExpand,
        lhs: RecordedScanTupleExpand,
        rhs: RecordedScanTupleExpand,
    ) -> RecordedScanTupleExpand {
        let ops: Vec<Value> =
            serde_json::from_str(&arg.spec.combine_ops_json).expect("valid combine ops JSON");
        let mut values = HashMap::new();
        for (id, ev) in arg.spec.combine_lhs_ids.iter().zip(lhs.slots) {
            values.insert(id.clone(), ev.read_value(scope));
        }
        for (id, ev) in arg.spec.combine_rhs_ids.iter().zip(rhs.slots) {
            values.insert(id.clone(), ev.read_value(scope));
        }
        let zero = int64(scope, 0);
        replay::emit(scope, &ops, &[], zero, &[], &mut values).expect("scan combine replay");

        let out_slots = arg
            .spec
            .combine_out_ids
            .iter()
            .zip(&arg.spec.scan_elems)
            .map(|(id, &elem)| {
                let raw = *values
                    .get(id)
                    .unwrap_or_else(|| panic!("combine_fn did not produce {id:?}"));
                ExpandValue::from(cast_if_needed(scope, raw, elem))
            })
            .collect();
        RecordedScanTupleExpand { slots: out_slots }
    }

    fn __expand_select_item(
        scope: &Scope,
        _arg: &mut RecordedScanArgExpand,
        cond: NativeExpand<bool>,
        if_true: RecordedScanTupleExpand,
        if_false: RecordedScanTupleExpand,
    ) -> RecordedScanTupleExpand {
        let c = cond.read_value(scope);
        let slots = if_true
            .slots
            .into_iter()
            .zip(if_false.slots)
            .map(|(t, f)| {
                let tv = t.read_value(scope);
                let fv = f.read_value(scope);
                ExpandValue::from(scope.register_with_result(&SelectOp::new(
                    scope.ctx_mut(),
                    c,
                    tv,
                    fv,
                )))
            })
            .collect();
        RecordedScanTupleExpand { slots }
    }

    fn __expand_shuffle_up(
        scope: &Scope,
        arg: &mut RecordedScanArgExpand,
        item: RecordedScanTupleExpand,
        delta: NativeExpand<u32>,
    ) -> RecordedScanTupleExpand {
        let d = delta.read_value(scope);
        let slots = item
            .slots
            .into_iter()
            .zip(&arg.spec.scan_elems)
            .map(|(ev, &elem)| {
                let words = scalar_to_u32_words(scope, ev.read_value(scope), elem);
                let shuffled: Vec<IrValue> = words
                    .into_iter()
                    .map(|w| scope.register_with_result(&ShuffleUpOp::new(scope.ctx_mut(), w, d)))
                    .collect();
                ExpandValue::from(u32_words_to_scalar(scope, &shuffled, elem))
            })
            .collect();
        RecordedScanTupleExpand { slots }
    }

    fn __expand_write_shared(
        scope: &Scope,
        arg: &mut RecordedScanArgExpand,
        smem: &mut NativeExpand<Shared<[u32]>>,
        base: NativeExpand<usize>,
        item: RecordedScanTupleExpand,
    ) {
        let base_val = base.read_value(scope);
        let mut word_offset = 0usize;
        for (ev, &elem) in item.slots.into_iter().zip(&arg.spec.scan_elems) {
            let words = scalar_to_u32_words(scope, ev.read_value(scope), elem);
            for w in words {
                let pos = if word_offset == 0 {
                    base_val
                } else {
                    let off = word_offset.into_expand(scope).read_value(scope);
                    scope.register_with_result(&cubecl::ir::dialect::math::IAddOp::new(
                        scope.ctx_mut(),
                        base_val,
                        off,
                    ))
                };
                smem_store_u32::expand(scope, smem, pos.into(), w.into());
                word_offset += 1;
            }
        }
    }

    fn __expand_read_shared(
        scope: &Scope,
        arg: &mut RecordedScanArgExpand,
        smem: &mut NativeExpand<Shared<[u32]>>,
        base: NativeExpand<usize>,
    ) -> RecordedScanTupleExpand {
        let base_val = base.read_value(scope);
        let mut word_offset = 0usize;
        let mut slots = Vec::with_capacity(arg.spec.scan_elems.len());
        for &elem in &arg.spec.scan_elems {
            let nwords = elem.size().div_ceil(4);
            let mut words = Vec::with_capacity(nwords);
            for _ in 0..nwords {
                let pos = if word_offset == 0 {
                    base_val
                } else {
                    let off = word_offset.into_expand(scope).read_value(scope);
                    scope.register_with_result(&cubecl::ir::dialect::math::IAddOp::new(
                        scope.ctx_mut(),
                        base_val,
                        off,
                    ))
                };
                let w = smem_load_u32::expand(scope, smem, pos.into()).read_value(scope);
                words.push(w);
                word_offset += 1;
            }
            slots.push(ExpandValue::from(u32_words_to_scalar(scope, &words, elem)));
        }
        RecordedScanTupleExpand { slots }
    }

    fn __expand_pack_u64(
        scope: &Scope,
        arg: &mut RecordedScanArgExpand,
        item: RecordedScanTupleExpand,
    ) -> NativeExpand<u64> {
        assert_eq!(
            arg.spec.scan_elems.len(),
            1,
            "pack_u64 requires unary scan tuple"
        );
        let elem = arg.spec.scan_elems[0];
        let val = item.slots[0].read_value(scope);
        let u64_ty = ElemType::UInt(UIntKind::U64).to_type(scope.ctx());
        let packed = if elem.size() <= 4 {
            let w = scalar_to_u32_words(scope, val, elem)[0];
            scope.register_with_result(&CastOp::new(scope.ctx_mut(), u64_ty, w))
        } else if elem == ElemType::UInt(UIntKind::U64) {
            val
        } else {
            scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), u64_ty, val))
        };
        packed.into()
    }

    fn __expand_unpack_u64(
        scope: &Scope,
        arg: &mut RecordedScanArgExpand,
        bits: NativeExpand<u64>,
    ) -> RecordedScanTupleExpand {
        assert_eq!(
            arg.spec.scan_elems.len(),
            1,
            "unpack_u64 requires unary scan tuple"
        );
        let elem = arg.spec.scan_elems[0];
        let raw = bits.read_value(scope);
        let scalar = if elem.size() <= 4 {
            let u32_ty = ElemType::UInt(UIntKind::U32).to_type(scope.ctx());
            let w = scope.register_with_result(&CastOp::new(scope.ctx_mut(), u32_ty, raw));
            u32_words_to_scalar(scope, &[w], elem)
        } else if elem == ElemType::UInt(UIntKind::U64) {
            raw
        } else {
            let target_ty = elem.to_type(scope.ctx());
            scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), target_ty, raw))
        };
        RecordedScanTupleExpand {
            slots: vec![ExpandValue::from(scalar)],
        }
    }

    fn __expand_store_epilogue(
        scope: &Scope,
        arg: &mut RecordedScanArgExpand,
        row: NativeExpand<usize>,
        col: NativeExpand<usize>,
        scanned: RecordedScanTupleExpand,
        carry: RecordedScanTupleExpand,
    ) {
        let ops: Vec<Value> =
            serde_json::from_str(&arg.spec.epilogue_ops_json).expect("valid epilogue ops JSON");
        let arrays =
            build_array_table(&arg.buffers, &arg.spec.buffer_slots, arg.spec.total_buffers);
        let linear = to_int64(scope, row.read_value(scope));
        let scalars = build_scalars(arg, scope, col);
        let mut values = HashMap::new();
        for (id, ev) in arg.spec.scan_output_ids.iter().zip(scanned.slots) {
            values.insert(id.clone(), ev.read_value(scope));
        }
        for (id, ev) in arg.spec.carry_ids.iter().zip(carry.slots) {
            values.insert(id.clone(), ev.read_value(scope));
        }
        replay::emit_with_effects(scope, &ops, &arrays, linear, &scalars, &mut values)
            .expect("scan epilogue replay");
    }
}
