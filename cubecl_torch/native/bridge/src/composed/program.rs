//! Heterogeneous `HeldLineFamily` and multi-stage `ComposeProgram` IR replay adapters.

use super::retention::{OuterLiveSlot, RetainedSlot, held_storage_elem};
use super::semantic::BarrierOperandMeta;
use crate::fusion::{RecordedBuffer, build_array_table, int64, to_int64};
use cubecl::frontend::assign;
use cubecl::ir::{
    ElemType, ExpandValue, FloatKind, IntKind, Scope, UIntKind,
    dialect::{
        bitwise::{BitwiseOrOp, ShiftLeftOp, ShiftRightOp},
        cmp::INotEqualOp,
        general::{CastOp, ReinterpretCastOp},
        math::IMulOp,
        vector::{CompositeConstructOp, CompositeExtractOp},
    },
    pliron::{r#type::Typed, value::Value as IrValue},
    types::VectorType,
};
use cubecl::prelude::*;
use cubecl::unexpanded;
use cubecl_torch_compiler::replay;
use cubek_reduce::compose::{ComposeProgram, HeldLineFamily, HeldSlotSpec};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;

// ===========================================================================
// Task 2.2: Heterogeneous HeldLineFamily & Multi-Stage CubeK Replay Adapters
// ===========================================================================

/// Arbitrary heterogeneous per-line held values carried across Stage 0 -> Stage 1
/// in pure SSA registers (`Vec<ExpandValue>`).
pub struct RecordedHeldLine;

#[derive(Clone)]
pub struct RecordedHeldLineExpand {
    pub slots: Vec<ExpandValue>,
}

impl CubeType for RecordedHeldLine {
    type ExpandType = RecordedHeldLineExpand;
}

impl IntoExpand for RecordedHeldLineExpand {
    type Expand = Self;
    fn into_expand(self, _: &Scope) -> Self {
        self
    }
}

impl ExpandTypeClone for RecordedHeldLineExpand {
    fn clone_unchecked(&self) -> Self {
        self.clone()
    }
}

impl PlaceExpand for RecordedHeldLineExpand {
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

impl Assign for RecordedHeldLineExpand {
    fn __expand_assign_method(&mut self, scope: &Scope, value: Self) {
        assert_eq!(
            self.slots.len(),
            value.slots.len(),
            "RecordedHeldLine slot count mismatch during assign"
        );
        for (dst, src) in self.slots.iter().zip(value.slots) {
            assign::expand_element(scope, src, *dst);
        }
    }
}

impl CubeDebug for RecordedHeldLineExpand {}

impl AsRefExpand for RecordedHeldLineExpand {
    fn __expand_ref_method(&self, _: &Scope) -> &Self {
        self
    }
}

impl AsMutExpand for RecordedHeldLineExpand {
    fn __expand_ref_mut_method(&mut self, _: &Scope) -> &mut Self {
        self
    }
}

/// [`HeldLineFamily`] carrying arbitrary heterogeneous SSA values in [`RecordedHeldLine`].
pub struct RecordedHeldFamily;

impl HeldLineFamily for RecordedHeldFamily {
    type Line<N: Size> = RecordedHeldLine;
}

// ---------------------------------------------------------------------------
// Scalar/vector IR helpers for heterogeneous held slots and 32-bit outer words
// ---------------------------------------------------------------------------

fn zero_scalar(scope: &Scope, elem: ElemType) -> IrValue {
    let name = replay::elem_name(elem).expect("supported elem dtype for held slot");
    replay::zero(scope, name).expect("zero constant for held slot")
}

fn cast_if_needed(scope: &Scope, val: IrValue, from: ElemType, to: ElemType) -> IrValue {
    if from == to {
        return val;
    }
    if to == ElemType::Bool {
        let zero = match from {
            ElemType::UInt(UIntKind::U32) => (0u32).into_expand(scope).read_value(scope),
            ElemType::UInt(UIntKind::U8) => (0u8).into_expand(scope).read_value(scope),
            _ => zero_scalar(scope, from),
        };
        return scope.register_with_result(&INotEqualOp::new(scope.ctx_mut(), val, zero));
    }
    let ty = to.to_type(scope.ctx());
    scope.register_with_result(&CastOp::new(scope.ctx_mut(), ty, val))
}

fn construct_vec(scope: &Scope, lanes: usize, elem: ElemType, values: Vec<IrValue>) -> IrValue {
    if lanes == 1 {
        return values[0];
    }
    let ty = VectorType::get(scope.ctx(), elem.to_type(scope.ctx()), lanes).to_handle();
    scope.register_with_result(&CompositeConstructOp::new(scope.ctx_mut(), ty, values))
}

fn extract_lane(scope: &Scope, vec_val: IrValue, lanes: usize, lane: usize) -> IrValue {
    if lanes == 1 {
        vec_val
    } else {
        scope.register_with_result(&CompositeExtractOp::new(scope.ctx_mut(), vec_val, lane))
    }
}

fn line_r_base(scope: &Scope, line: NativeExpand<usize>, lanes: usize) -> IrValue {
    let idx = to_int64(scope, line.read_value(scope));
    if lanes == 1 {
        idx
    } else {
        scope.register_with_result(&IMulOp::new(scope.ctx_mut(), idx, int64(scope, lanes)))
    }
}

/// Bit-exact pack of one scalar `val` of type `elem` into 1 or 2 `u32` IR values.
fn pack_outer_scalar(scope: &Scope, val: IrValue, elem: ElemType) -> Vec<IrValue> {
    let u32_ty = ElemType::UInt(UIntKind::U32).to_type(scope.ctx());
    let u16_ty = ElemType::UInt(UIntKind::U16).to_type(scope.ctx());
    let u8_ty = ElemType::UInt(UIntKind::U8).to_type(scope.ctx());
    let u64_ty = ElemType::UInt(UIntKind::U64).to_type(scope.ctx());
    match elem {
        ElemType::UInt(UIntKind::U32) => vec![val],
        ElemType::Float(FloatKind::F32) | ElemType::Int(IntKind::I32) => {
            vec![scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), u32_ty, val))]
        }
        ElemType::Float(FloatKind::F16 | FloatKind::BF16) | ElemType::Int(IntKind::I16) => {
            let bits =
                scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), u16_ty, val));
            vec![scope.register_with_result(&CastOp::new(scope.ctx_mut(), u32_ty, bits))]
        }
        ElemType::UInt(UIntKind::U16 | UIntKind::U8) | ElemType::Bool => {
            vec![scope.register_with_result(&CastOp::new(scope.ctx_mut(), u32_ty, val))]
        }
        ElemType::Int(IntKind::I8) => {
            let bits =
                scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), u8_ty, val));
            vec![scope.register_with_result(&CastOp::new(scope.ctx_mut(), u32_ty, bits))]
        }
        ElemType::Float(FloatKind::F64)
        | ElemType::Int(IntKind::I64)
        | ElemType::UInt(UIntKind::U64) => {
            let bits = if elem == ElemType::UInt(UIntKind::U64) {
                val
            } else {
                scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), u64_ty, val))
            };
            let lo = scope.register_with_result(&CastOp::new(scope.ctx_mut(), u32_ty, bits));
            let shift32 = (32u64).into_expand(scope).read_value(scope);
            let hi64 =
                scope.register_with_result(&ShiftRightOp::new(scope.ctx_mut(), bits, shift32));
            let hi = scope.register_with_result(&CastOp::new(scope.ctx_mut(), u32_ty, hi64));
            vec![lo, hi]
        }
        other => panic!("unsupported outer_live pack dtype {other:?}"),
    }
}

/// Bit-exact unpack of 1 or 2 `u32` IR values back into a scalar of type `elem`.
fn unpack_outer_scalar(scope: &Scope, words: &[IrValue], elem: ElemType) -> IrValue {
    let target_ty = elem.to_type(scope.ctx());
    let u16_ty = ElemType::UInt(UIntKind::U16).to_type(scope.ctx());
    let u8_ty = ElemType::UInt(UIntKind::U8).to_type(scope.ctx());
    let u64_ty = ElemType::UInt(UIntKind::U64).to_type(scope.ctx());
    match elem {
        ElemType::UInt(UIntKind::U32) => words[0],
        ElemType::Float(FloatKind::F32) | ElemType::Int(IntKind::I32) => scope
            .register_with_result(&ReinterpretCastOp::new(
                scope.ctx_mut(),
                target_ty,
                words[0],
            )),
        ElemType::Float(FloatKind::F16 | FloatKind::BF16) | ElemType::Int(IntKind::I16) => {
            let bits = scope.register_with_result(&CastOp::new(scope.ctx_mut(), u16_ty, words[0]));
            scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), target_ty, bits))
        }
        ElemType::UInt(UIntKind::U16 | UIntKind::U8) | ElemType::Bool => {
            scope.register_with_result(&CastOp::new(scope.ctx_mut(), target_ty, words[0]))
        }
        ElemType::Int(IntKind::I8) => {
            let bits = scope.register_with_result(&CastOp::new(scope.ctx_mut(), u8_ty, words[0]));
            scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), target_ty, bits))
        }
        ElemType::Float(FloatKind::F64)
        | ElemType::Int(IntKind::I64)
        | ElemType::UInt(UIntKind::U64) => {
            let lo64 = scope.register_with_result(&CastOp::new(scope.ctx_mut(), u64_ty, words[0]));
            let hi64 = scope.register_with_result(&CastOp::new(scope.ctx_mut(), u64_ty, words[1]));
            let shift32 = (32u64).into_expand(scope).read_value(scope);
            let hi_shifted =
                scope.register_with_result(&ShiftLeftOp::new(scope.ctx_mut(), hi64, shift32));
            let bits =
                scope.register_with_result(&BitwiseOrOp::new(scope.ctx_mut(), lo64, hi_shifted));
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
        other => panic!("unsupported outer_live unpack dtype {other:?}"),
    }
}

fn unpack_outer_seeds(
    scope: &Scope,
    outer_live: &SequenceExpand<u32>,
    slots: &[OuterLiveSlot],
) -> HashMap<String, IrValue> {
    let mut seeds = HashMap::with_capacity(slots.len());
    for slot in slots {
        let words: Vec<IrValue> = (0..slot.word_count)
            .map(|k| {
                outer_live
                    .__expand_index_method(scope, (slot.word_offset + k).into_expand(scope))
                    .read_value(scope)
            })
            .collect();
        let val = unpack_outer_scalar(scope, &words, slot.elem);
        seeds.insert(slot.id.clone(), val);
    }
    seeds
}

fn runtime_scalar_values(scope: &Scope, runtime_scalars: &SequenceExpand<i64>) -> Vec<IrValue> {
    runtime_scalars
        .iter_cloned()
        .map(|s| s.read_value(scope))
        .collect()
}

// ---------------------------------------------------------------------------
// Unified Barrier-Indexed Program Adapter (ComposeProgram)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BarrierProgramSpec {
    pub elem_ops_json: std::sync::Arc<str>,
    pub outer_ops_json: std::sync::Arc<str>,
    pub items: Vec<BarrierOperandMeta>,
    pub held_reads: Vec<RetainedSlot>,
    pub held_writes: Vec<RetainedSlot>,
    pub outer_reads_before: Vec<OuterLiveSlot>,
    pub outer_writes: Vec<OuterLiveSlot>,
    pub elem_op_vec_plans: Vec<replay::OpVecPlan>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FinalProgramSpec {
    pub ops_json: std::sync::Arc<str>,
    pub held_reads: Vec<RetainedSlot>,
    pub outer_reads: Vec<OuterLiveSlot>,
    pub op_vec_plans: Vec<replay::OpVecPlan>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ProgramSpec {
    pub physical_held_slots: Vec<HeldSlotSpec>,
    pub barriers: Vec<BarrierProgramSpec>,
    pub final_stage: Option<FinalProgramSpec>,
    pub buffer_slots: Vec<usize>,
    pub total_buffers: usize,
    pub lane_count: usize,
}

#[derive(CubeType, CubeLaunch)]
pub struct RecordedProgramArg {
    pub buffers: Sequence<RecordedBuffer>,
    pub runtime_scalars: Sequence<i64>,
    #[cube(comptime)]
    pub spec: Arc<ProgramSpec>,
}

pub struct RecordedComposeProgram;

#[cube]
impl ComposeProgram for RecordedComposeProgram {
    type Arg = RecordedProgramArg;
    type Held = RecordedHeldFamily;

    fn empty_held<N: Size>(arg: &Self::Arg) -> RecordedHeldLine {
        recorded_empty_held(comptime!(Arc::clone(&arg.spec)))
    }

    fn eval_barrier_held<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
        held: &mut RecordedHeldLine,
        outer_words: &Sequence<u32>,
        reduced_inputs: &mut Sequence<Vector<Acc, N>>,
        #[comptime] barrier: usize,
    ) {
        recorded_eval_barrier_held::<Acc, N>(
            &arg.buffers,
            &arg.runtime_scalars,
            row,
            line,
            held,
            outer_words,
            reduced_inputs,
            comptime!(Arc::clone(&arg.spec)),
            barrier,
        );
    }

    fn eval_barrier_streaming<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
        outer_words: &Sequence<u32>,
        reduced_inputs: &mut Sequence<Vector<Acc, N>>,
        #[comptime] barrier: usize,
    ) {
        recorded_eval_barrier_streaming::<Acc, N>(
            &arg.buffers,
            &arg.runtime_scalars,
            row,
            line,
            outer_words,
            reduced_inputs,
            comptime!(Arc::clone(&arg.spec)),
            barrier,
        );
    }

    fn eval_outer<Acc: Numeric>(
        arg: &mut Self::Arg,
        row: usize,
        reduced_results: &Sequence<Acc>,
        reduced_indices: &Sequence<u32>,
        outer_words: &mut Sequence<u32>,
        #[comptime] barrier: usize,
    ) {
        recorded_eval_outer::<Acc>(
            &arg.buffers,
            &arg.runtime_scalars,
            row,
            reduced_results,
            reduced_indices,
            outer_words,
            comptime!(Arc::clone(&arg.spec)),
            barrier,
        );
    }

    fn eval_final_held<N: Size>(
        arg: &mut Self::Arg,
        row: usize,
        line: usize,
        held: &RecordedHeldLine,
        outer_words: &Sequence<u32>,
    ) {
        recorded_eval_final_held(
            &arg.buffers,
            &arg.runtime_scalars,
            row,
            line,
            held,
            outer_words,
            comptime!(Arc::clone(&arg.spec)),
        );
    }

    fn eval_final_streaming<N: Size>(
        arg: &mut Self::Arg,
        row: usize,
        line: usize,
        outer_words: &Sequence<u32>,
    ) {
        recorded_eval_final_streaming(
            &arg.buffers,
            &arg.runtime_scalars,
            row,
            line,
            outer_words,
            comptime!(Arc::clone(&arg.spec)),
        );
    }
}

fn recorded_empty_held(_spec: Arc<ProgramSpec>) -> RecordedHeldLine {
    unexpanded!()
}

mod recorded_empty_held {
    use super::*;

    pub fn expand(scope: &Scope, spec: Arc<ProgramSpec>) -> RecordedHeldLineExpand {
        let lanes = spec.lane_count;
        let slots = spec
            .physical_held_slots
            .iter()
            .map(|slot| {
                let z = zero_scalar(scope, slot.elem);
                let vec_val = construct_vec(scope, lanes, slot.elem, vec![z; lanes]);
                ExpandValue::from(vec_val)
            })
            .collect();
        RecordedHeldLineExpand { slots }
    }
}

#[allow(clippy::extra_unused_type_parameters, clippy::too_many_arguments)]
fn recorded_eval_barrier_held<Acc: Numeric, N: Size>(
    _buffers: &Sequence<RecordedBuffer>,
    _runtime_scalars: &Sequence<i64>,
    _row: usize,
    _line: usize,
    _held: &mut RecordedHeldLine,
    _outer_words: &Sequence<u32>,
    _reduced_inputs: &mut Sequence<Vector<Acc, N>>,
    _spec: Arc<ProgramSpec>,
    _barrier: usize,
) {
    unexpanded!()
}

mod recorded_eval_barrier_held {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    pub fn expand<Acc: Numeric, N: Size>(
        scope: &Scope,
        buffers: &SequenceExpand<RecordedBuffer>,
        runtime_scalars: &SequenceExpand<i64>,
        row: NativeExpand<usize>,
        line: NativeExpand<usize>,
        held: &mut RecordedHeldLineExpand,
        outer_words: &SequenceExpand<u32>,
        reduced_inputs: &mut SequenceExpand<Vector<Acc, N>>,
        spec: Arc<ProgramSpec>,
        barrier: usize,
    ) {
        let b_spec = &spec.barriers[barrier];
        let ops: Vec<Value> =
            serde_json::from_str(&b_spec.elem_ops_json).expect("barrier held ops JSON");
        let arrays = build_array_table(buffers, &spec.buffer_slots, spec.total_buffers);
        let linear = to_int64(scope, row.read_value(scope));
        let lanes = spec.lane_count;
        let r_base = line_r_base(scope, line, lanes);
        let acc_elem = Acc::elem_type(scope);
        let base_scalars = runtime_scalar_values(scope, runtime_scalars);

        // Read all prior retained slots BEFORE overwriting any dead slots in `held_writes`.
        let outer_seeds = unpack_outer_seeds(scope, outer_words, &b_spec.outer_reads_before);
        let read_vecs: Vec<(String, ElemType, IrValue)> = b_spec
            .held_reads
            .iter()
            .map(|slot| {
                (
                    slot.id.clone(),
                    slot.elem,
                    held.slots[slot.slot_idx].read_value(scope),
                )
            })
            .collect();
        let per_lane_seeds: Vec<HashMap<String, IrValue>> = (0..lanes)
            .map(|lane| {
                let mut seeds = outer_seeds.clone();
                for (id, elem, vec_val) in &read_vecs {
                    let raw = extract_lane(scope, *vec_val, lanes, lane);
                    let scalar = cast_if_needed(scope, raw, held_storage_elem(*elem), *elem);
                    seeds.insert(id.clone(), scalar);
                }
                seeds
            })
            .collect();

        let mut operand_meta: Vec<(String, ElemType)> = Vec::new();
        for item in &b_spec.items {
            for (op_id, &op_elem) in item.operand_ids.iter().zip(&item.operand_elems) {
                operand_meta.push((op_id.clone(), op_elem));
            }
        }
        let total_inputs = operand_meta.len();
        let mut requested: Vec<String> =
            Vec::with_capacity(total_inputs + b_spec.held_writes.len());
        for (op_id, _) in &operand_meta {
            requested.push(op_id.clone());
        }
        for slot in &b_spec.held_writes {
            requested.push(slot.id.clone());
        }

        let collected = replay::emit_vector_line(
            scope,
            &ops,
            &arrays,
            linear,
            &base_scalars,
            r_base,
            lanes,
            &b_spec.elem_op_vec_plans,
            &per_lane_seeds,
            &requested,
        )
        .expect("barrier held vector replay");

        for ((_, op_elem), vals) in operand_meta.iter().zip(collected.iter().take(total_inputs)) {
            let reduced_lanes: Vec<IrValue> = vals
                .iter()
                .map(|&v| cast_if_needed(scope, v, *op_elem, acc_elem))
                .collect();
            let reduced_vec = construct_vec(scope, lanes, acc_elem, reduced_lanes);
            reduced_inputs
                .__expand_push_method(scope, NativeExpand::from(ExpandValue::from(reduced_vec)));
        }

        for (slot, vals) in b_spec
            .held_writes
            .iter()
            .zip(collected.into_iter().skip(total_inputs))
        {
            let storage = held_storage_elem(slot.elem);
            let stored: Vec<IrValue> = vals
                .into_iter()
                .map(|v| cast_if_needed(scope, v, slot.elem, storage))
                .collect();
            let new_vec = construct_vec(scope, lanes, storage, stored);
            assign::expand_element(scope, ExpandValue::from(new_vec), held.slots[slot.slot_idx]);
        }
    }
}

#[allow(clippy::extra_unused_type_parameters, clippy::too_many_arguments)]
fn recorded_eval_barrier_streaming<Acc: Numeric, N: Size>(
    _buffers: &Sequence<RecordedBuffer>,
    _runtime_scalars: &Sequence<i64>,
    _row: usize,
    _line: usize,
    _outer_words: &Sequence<u32>,
    _reduced_inputs: &mut Sequence<Vector<Acc, N>>,
    _spec: Arc<ProgramSpec>,
    _barrier: usize,
) {
    unexpanded!()
}

mod recorded_eval_barrier_streaming {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    pub fn expand<Acc: Numeric, N: Size>(
        scope: &Scope,
        buffers: &SequenceExpand<RecordedBuffer>,
        runtime_scalars: &SequenceExpand<i64>,
        row: NativeExpand<usize>,
        line: NativeExpand<usize>,
        outer_words: &SequenceExpand<u32>,
        reduced_inputs: &mut SequenceExpand<Vector<Acc, N>>,
        spec: Arc<ProgramSpec>,
        barrier: usize,
    ) {
        let b_spec = &spec.barriers[barrier];
        let ops: Vec<Value> =
            serde_json::from_str(&b_spec.elem_ops_json).expect("barrier streaming ops JSON");
        let arrays = build_array_table(buffers, &spec.buffer_slots, spec.total_buffers);
        let linear = to_int64(scope, row.read_value(scope));
        let lanes = spec.lane_count;
        let r_base = line_r_base(scope, line, lanes);
        let acc_elem = Acc::elem_type(scope);
        let base_scalars = runtime_scalar_values(scope, runtime_scalars);

        let outer_seeds = unpack_outer_seeds(scope, outer_words, &b_spec.outer_reads_before);
        let per_lane_seeds = vec![outer_seeds; lanes];
        let mut operand_meta: Vec<(String, ElemType)> = Vec::new();
        for item in &b_spec.items {
            for (op_id, &op_elem) in item.operand_ids.iter().zip(&item.operand_elems) {
                operand_meta.push((op_id.clone(), op_elem));
            }
        }
        let requested: Vec<String> = operand_meta.iter().map(|(id, _)| id.clone()).collect();

        let collected = replay::emit_vector_line(
            scope,
            &ops,
            &arrays,
            linear,
            &base_scalars,
            r_base,
            lanes,
            &b_spec.elem_op_vec_plans,
            &per_lane_seeds,
            &requested,
        )
        .expect("barrier streaming vector replay");

        for ((_, op_elem), vals) in operand_meta.iter().zip(collected) {
            let reduced_lanes: Vec<IrValue> = vals
                .iter()
                .map(|&v| cast_if_needed(scope, v, *op_elem, acc_elem))
                .collect();
            let reduced_vec = construct_vec(scope, lanes, acc_elem, reduced_lanes);
            reduced_inputs
                .__expand_push_method(scope, NativeExpand::from(ExpandValue::from(reduced_vec)));
        }
    }
}

#[allow(clippy::extra_unused_type_parameters, clippy::too_many_arguments)]
fn recorded_eval_outer<Acc: Numeric>(
    _buffers: &Sequence<RecordedBuffer>,
    _runtime_scalars: &Sequence<i64>,
    _row: usize,
    _reduced_results: &Sequence<Acc>,
    _reduced_indices: &Sequence<u32>,
    _outer_words: &mut Sequence<u32>,
    _spec: Arc<ProgramSpec>,
    _barrier: usize,
) {
    unexpanded!()
}

mod recorded_eval_outer {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    pub fn expand<Acc: Numeric>(
        scope: &Scope,
        buffers: &SequenceExpand<RecordedBuffer>,
        runtime_scalars: &SequenceExpand<i64>,
        row: NativeExpand<usize>,
        reduced_results: &SequenceExpand<Acc>,
        reduced_indices: &SequenceExpand<u32>,
        outer_words: &mut SequenceExpand<u32>,
        spec: Arc<ProgramSpec>,
        barrier: usize,
    ) {
        let b_spec = &spec.barriers[barrier];
        let ops: Vec<Value> = serde_json::from_str(&b_spec.outer_ops_json).expect("outer ops JSON");
        let arrays = build_array_table(buffers, &spec.buffer_slots, spec.total_buffers);
        let linear = to_int64(scope, row.read_value(scope));
        let mut scalars = runtime_scalar_values(scope, runtime_scalars);
        scalars.push(int64(scope, 0));
        let acc_elem = Acc::elem_type(scope);

        let mut seeds = unpack_outer_seeds(scope, outer_words, &b_spec.outer_reads_before);
        for item in &b_spec.items {
            if let Some(idx_off) = item.index_offset {
                let idx_u32 = reduced_indices
                    .__expand_index_method(scope, idx_off.into_expand(scope))
                    .read_value(scope);
                let idx_i64 = cast_if_needed(
                    scope,
                    idx_u32,
                    ElemType::UInt(UIntKind::U32),
                    ElemType::Int(IntKind::I64),
                );
                if item.returns_index {
                    let red_val = cast_if_needed(
                        scope,
                        idx_i64,
                        ElemType::Int(IntKind::I64),
                        item.reduction_elem,
                    );
                    seeds.insert(item.reduction_id.clone(), red_val);
                } else {
                    let primary_val = reduced_results
                        .__expand_index_method(scope, item.result_offset.into_expand(scope))
                        .read_value(scope);
                    let red_val = cast_if_needed(scope, primary_val, acc_elem, item.reduction_elem);
                    seeds.insert(item.reduction_id.clone(), red_val);
                    for (comp_idx, comp_id, comp_elem) in &item.components {
                        let comp_val = if *comp_idx == 0 {
                            cast_if_needed(scope, primary_val, acc_elem, *comp_elem)
                        } else {
                            cast_if_needed(scope, idx_i64, ElemType::Int(IntKind::I64), *comp_elem)
                        };
                        seeds.insert(comp_id.clone(), comp_val);
                    }
                }
            } else {
                let primary_val = reduced_results
                    .__expand_index_method(scope, item.result_offset.into_expand(scope))
                    .read_value(scope);
                let red_val = cast_if_needed(scope, primary_val, acc_elem, item.reduction_elem);
                seeds.insert(item.reduction_id.clone(), red_val);
                for (comp_idx, comp_id, comp_elem) in &item.components {
                    let comp_acc = reduced_results
                        .__expand_index_method(
                            scope,
                            (item.result_offset + *comp_idx).into_expand(scope),
                        )
                        .read_value(scope);
                    let comp_val = cast_if_needed(scope, comp_acc, acc_elem, *comp_elem);
                    seeds.insert(comp_id.clone(), comp_val);
                }
            }
        }
        let requested: Vec<String> = b_spec.outer_writes.iter().map(|s| s.id.clone()).collect();
        let results =
            replay::emit_with_seeds(scope, &ops, &arrays, linear, &scalars, &seeds, &requested)
                .expect("outer stage replay");

        for (slot, val) in b_spec.outer_writes.iter().zip(results) {
            let words = pack_outer_scalar(scope, val, slot.elem);
            assert_eq!(words.len(), slot.word_count);
            for (k, word) in words.into_iter().enumerate() {
                let dst = outer_words
                    .__expand_index_mut_method(scope, (slot.word_offset + k).into_expand(scope));
                assign::expand_element(scope, ExpandValue::from(word), dst.expand);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn recorded_eval_final_held(
    _buffers: &Sequence<RecordedBuffer>,
    _runtime_scalars: &Sequence<i64>,
    _row: usize,
    _line: usize,
    _held: &RecordedHeldLine,
    _outer_words: &Sequence<u32>,
    _spec: Arc<ProgramSpec>,
) {
    unexpanded!()
}

mod recorded_eval_final_held {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    pub fn expand(
        scope: &Scope,
        buffers: &SequenceExpand<RecordedBuffer>,
        runtime_scalars: &SequenceExpand<i64>,
        row: NativeExpand<usize>,
        line: NativeExpand<usize>,
        held: &RecordedHeldLineExpand,
        outer_words: &SequenceExpand<u32>,
        spec: Arc<ProgramSpec>,
    ) {
        let Some(f_spec) = &spec.final_stage else {
            return;
        };
        let ops: Vec<Value> = serde_json::from_str(&f_spec.ops_json).expect("final held ops JSON");
        let arrays = build_array_table(buffers, &spec.buffer_slots, spec.total_buffers);
        let linear = to_int64(scope, row.read_value(scope));
        let lanes = spec.lane_count;
        let r_base = line_r_base(scope, line, lanes);
        let base_scalars = runtime_scalar_values(scope, runtime_scalars);

        let outer_seeds = unpack_outer_seeds(scope, outer_words, &f_spec.outer_reads);
        let read_vecs: Vec<(String, ElemType, IrValue)> = f_spec
            .held_reads
            .iter()
            .map(|slot| {
                (
                    slot.id.clone(),
                    slot.elem,
                    held.slots[slot.slot_idx].read_value(scope),
                )
            })
            .collect();
        let per_lane_seeds: Vec<HashMap<String, IrValue>> = (0..lanes)
            .map(|lane| {
                let mut seeds = outer_seeds.clone();
                for (id, elem, vec_val) in &read_vecs {
                    let raw = extract_lane(scope, *vec_val, lanes, lane);
                    let scalar = cast_if_needed(scope, raw, held_storage_elem(*elem), *elem);
                    seeds.insert(id.clone(), scalar);
                }
                seeds
            })
            .collect();
        replay::emit_vector_line(
            scope,
            &ops,
            &arrays,
            linear,
            &base_scalars,
            r_base,
            lanes,
            &f_spec.op_vec_plans,
            &per_lane_seeds,
            &[],
        )
        .expect("final held vector replay");
    }
}

fn recorded_eval_final_streaming(
    _buffers: &Sequence<RecordedBuffer>,
    _runtime_scalars: &Sequence<i64>,
    _row: usize,
    _line: usize,
    _outer_words: &Sequence<u32>,
    _spec: Arc<ProgramSpec>,
) {
    unexpanded!()
}

mod recorded_eval_final_streaming {
    use super::*;

    pub fn expand(
        scope: &Scope,
        buffers: &SequenceExpand<RecordedBuffer>,
        runtime_scalars: &SequenceExpand<i64>,
        row: NativeExpand<usize>,
        line: NativeExpand<usize>,
        outer_words: &SequenceExpand<u32>,
        spec: Arc<ProgramSpec>,
    ) {
        let Some(f_spec) = &spec.final_stage else {
            return;
        };
        let ops: Vec<Value> =
            serde_json::from_str(&f_spec.ops_json).expect("final streaming ops JSON");
        let arrays = build_array_table(buffers, &spec.buffer_slots, spec.total_buffers);
        let linear = to_int64(scope, row.read_value(scope));
        let lanes = spec.lane_count;
        let r_base = line_r_base(scope, line, lanes);
        let base_scalars = runtime_scalar_values(scope, runtime_scalars);

        let outer_seeds = unpack_outer_seeds(scope, outer_words, &f_spec.outer_reads);
        let per_lane_seeds = vec![outer_seeds; lanes];
        replay::emit_vector_line(
            scope,
            &ops,
            &arrays,
            linear,
            &base_scalars,
            r_base,
            lanes,
            &f_spec.op_vec_plans,
            &per_lane_seeds,
            &[],
        )
        .expect("final streaming vector replay");
    }
}
