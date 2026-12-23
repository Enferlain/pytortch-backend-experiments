//! Private-chain reduction loops (scalar, strided, lane-accumulator, and vector steps).

use super::{CodegenOptions, Error, Kernel, load_all, store_all};
use crate::ir::{branch, constant};
use crate::reduction::analysis::{closure, operand_ids};
use crate::reduction::combiner::{Combiner, CombinerKind, compensated_add};
use crate::reduction::vector::reduction_vector_values;
use crate::semantic::emit;
use cubecl_core::ir::{
    OpInserter, Scope,
    dialect::{
        branch::{IfOp, RangeLoopOp},
        cmp::SLessThanOp,
        general::CastOp,
        math::{IAddOp, IMulOp},
        memory::{LoadOp, StoreOp},
    },
    pliron::value::Value as IrValue,
};
use serde_json::{Value, json};
use std::collections::HashMap;

impl<'a> Kernel<'a> {
    /// ATen's independent strided chains, scalar loads, followed by a
    /// balanced private merge. This is a physical choice only; logical replay
    /// and all semantic/storage barriers are reused.
    pub(super) fn private_chains(
        &self,
        s: &Scope,
        combiner: Combiner,
        op: &Value,
        ready: &HashMap<String, IrValue>,
    ) -> Result<Vec<IrValue>, Error> {
        let &Kernel {
            private_accumulators,
            private_merge,
            codegen:
                CodegenOptions {
                    uniform_loop,
                    narrow_loop,
                    ..
                },
            batched_loads,
            cooperation,
            ity,
            unit,
            outer,
            zero,
            step,
            reduction_extent,
            ref arrays,
            ..
        } = self;
        let accumulators = (0..private_accumulators)
            .map(|_| {
                combiner
                    .identity_locals(s, &self.acc_types)
                    .map(|(locals, _)| locals)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let count = constant(s, &json!(private_accumulators), "int64")?;
        let advance = s.register_with_result(&IMulOp::new(s.ctx_mut(), step, count));
        let (loop_start, loop_end, loop_step) = if narrow_loop {
            // Runtime launch validation proves 0 <= E <= 2^20.
            // t <= 511, step=2048, and the final increment is <2^21.
            // Only this physical induction variable narrows. Semantic
            // coordinates and every pointer expression remain signed i64.
            let ty =
                cubecl_core::ir::ElemType::UInt(cubecl_core::ir::UIntKind::U32).to_type(s.ctx());
            let cast = |v| s.register_with_result(&CastOp::new(s.ctx_mut(), ty, v));
            (
                cast(if uniform_loop { zero } else { unit }),
                cast(reduction_extent),
                cast(advance),
            )
        } else {
            (
                if uniform_loop { zero } else { unit },
                reduction_extent,
                advance,
            )
        };
        let loop_op = RangeLoopOp::new(s.ctx_mut(), loop_start, loop_end, loop_step);
        let iteration = loop_op.iter_var(s.ctx());
        let child = s.branch_child(OpInserter::new_at_block_end(loop_op.loop_body(s.ctx())));
        let iteration = if narrow_loop {
            child.register_with_result(&CastOp::new(child.ctx_mut(), ity, iteration))
        } else {
            iteration
        };
        let base = if uniform_loop {
            child.register_with_result(&IAddOp::new(child.ctx_mut(), iteration, unit))
        } else {
            iteration
        };
        let value_ids = operand_ids(op);
        let body = closure(&value_ids, &self.ops, ready);
        // Reference-derived mechanism experiment: protect/collect all
        // scalar values before updating independent accumulators. The
        // semantic lazy bodies are unchanged and remain inside guards.
        // Inactive values combine the identity into accumulators that
        // start at the identity (+0 added to +0 for sum). For sum, keep
        // the RN/no-FTZ policy: the neutral additions rely on it (NaN
        // payloads are not a sum contract).
        let mut batch = Vec::new();
        for (i, accumulator) in accumulators.iter().enumerate() {
            let offset = constant(&child, &json!(i as u32 * cooperation), "int64")?;
            let coordinate =
                child.register_with_result(&IAddOp::new(child.ctx_mut(), base, offset));
            let live = child.register_with_result(&SLessThanOp::new(
                child.ctx_mut(),
                coordinate,
                reduction_extent,
            ));
            // Inactive pending values stay at the identity, so the
            // unconditional batch update leaves the accumulator as is.
            let pending = batched_loads
                .then(|| {
                    combiner
                        .identity_locals(&child, &self.acc_types)
                        .map(|(locals, _)| locals)
                })
                .transpose()?;
            // Guard the access itself, not a later select of its value.
            branch(&child, live, |c| {
                let args = self.args(coordinate);
                let mut values = ready.clone();
                emit(c, &body, arrays, outer, &args, &mut values)?;
                let operands: Vec<_> = value_ids.iter().map(|id| values[*id]).collect();
                if let Some(ptr) = &pending {
                    let lifted = combiner.lift(c, &operands, Some(coordinate))?;
                    for (p, v) in ptr.iter().zip(&lifted) {
                        c.register(&StoreOp::new(c.ctx_mut(), *p, *v));
                    }
                    return Ok(());
                }
                let old = load_all(c, accumulator);
                let new = combiner.accumulate(c, &old, &operands, Some(coordinate))?;
                store_all(c, accumulator, &new);
                Ok(())
            })?;
            if let Some(ptr) = pending {
                batch.push((accumulator.clone(), ptr));
            }
        }
        let update = |c: &Scope| -> Result<(), Error> {
            for (accumulator, ptr) in &batch {
                let value = load_all(c, ptr);
                let old = load_all(c, accumulator);
                let new = combiner.combine(c, &old, &value);
                store_all(c, accumulator, &new);
            }
            Ok(())
        };
        if uniform_loop {
            // Preserve even the frozen plan's inactive-update set.
            let live = child.register_with_result(&SLessThanOp::new(
                child.ctx_mut(),
                base,
                reduction_extent,
            ));
            branch(&child, live, update)?;
        } else {
            update(&child)?;
        }
        child.terminate_yield();
        s.register(&loop_op);
        let mut values: Vec<_> = accumulators.iter().map(|a| load_all(s, a)).collect();
        // Both orders are balanced combines (ordinary FP32 adds for
        // sum). The explicit adjacent plan changes only this physical
        // merge, not semantic replay, chain assignment, collective order
        // or FP permissions.
        if private_merge == "adjacent" {
            let left = combiner.combine(s, &values[0], &values[1]);
            let right = combiner.combine(s, &values[2], &values[3]);
            values[0] = combiner.combine(s, &left, &right);
        } else {
            let mut stride = private_accumulators / 2;
            while stride != 0 {
                for i in 0..stride {
                    values[i] = combiner.combine(s, &values[i], &values[i + stride]);
                }
                stride /= 2;
            }
        }
        Ok(values.swap_remove(0))
    }

    /// One accumulator per unit, strided by the cooperation width; or, for
    /// Welford independent planes, several vector chains per lane reading
    /// chain i at offset i * cooperation * width. Compensation applies here.
    pub(super) fn strided_chains(
        &self,
        s: &Scope,
        combiner: Combiner,
        op: &Value,
        ready: &HashMap<String, IrValue>,
        correction: Option<IrValue>,
    ) -> Result<Vec<IrValue>, Error> {
        let &Kernel {
            vector_width,
            private_accumulators,
            private_merge,
            codegen: CodegenOptions {
                final_load_batch, ..
            },
            column,
            chained,
            unit,
            outer,
            zero,
            step,
            reduction_extent,
            valid,
            ref arrays,
            ..
        } = self;
        let fty = self.acc_ty(combiner.acc);
        let (accumulator, neutral) = combiner.identity_locals(s, &self.acc_types)?;
        // Welford "lanes": one accumulator per vector lane across the loop,
        // merged in lane order after it (Triton's R0_BLOCK accumulators;
        // CubeK keeps one per vector lane too).
        let mut lane_accumulators = Vec::new();
        if private_merge == "lanes" {
            lane_accumulators.push(accumulator.clone());
            for _ in 1..vector_width {
                lane_accumulators.push(combiner.identity_locals(s, &self.acc_types)?.0);
            }
        }
        let mut chains = vec![accumulator.clone()];
        for _ in 1..private_accumulators {
            chains.push(combiner.identity_locals(s, &self.acc_types)?.0);
        }
        let width = constant(s, &json!(vector_width), "int64")?;
        let begin = s.register_with_result(&IMulOp::new(s.ctx_mut(), unit, width));
        let chunk = s.register_with_result(&IMulOp::new(s.ctx_mut(), step, width));
        let reduction_step = if private_accumulators > 1 {
            let count = constant(s, &json!(private_accumulators), "int64")?;
            s.register_with_result(&IMulOp::new(s.ctx_mut(), chunk, count))
        } else {
            chunk
        };
        // Triton's first Welford element per accumulator (`welford_reduce`
        // with `is_first`): mean = x, m2 = 0, weight = 1, without the
        // division the update from the empty accumulator costs. When every
        // unit's first vector lies inside the row (a constant extent of at
        // least one vector per unit), it initializes the lane accumulators
        // and the loop starts one step later.
        let peeled = !lane_accumulators.is_empty()
            && combiner.kind == CombinerKind::WelfordReduce
            && self.cooperation as u64 * vector_width as u64 <= self.extent_constant;
        let start = if peeled {
            let value_ids = operand_ids(op);
            let body = closure(&value_ids, &self.ops, ready);
            let lanes = reduction_vector_values(
                s,
                &body,
                arrays,
                outer,
                &self.args(begin),
                ready,
                (&value_ids, vector_width),
            )?;
            for (value, accumulator) in lanes.into_iter().zip(&lane_accumulators) {
                store_all(s, accumulator, &combiner.lift(s, &value, None)?);
            }
            s.register_with_result(&IAddOp::new(s.ctx_mut(), begin, chunk))
        } else if final_load_batch {
            zero
        } else {
            begin
        };
        let loop_op = RangeLoopOp::new(s.ctx_mut(), start, reduction_extent, reduction_step);
        let coordinate = loop_op.iter_var(s.ctx());
        let child = s.branch_child(OpInserter::new_at_block_end(loop_op.loop_body(s.ctx())));
        let coordinate = if final_load_batch {
            child.register_with_result(&IAddOp::new(child.ctx_mut(), coordinate, unit))
        } else {
            coordinate
        };
        let args = self.args(coordinate);
        let value_ids = operand_ids(op);
        let body = closure(&value_ids, &self.ops, ready);
        let operands = |values: &HashMap<String, IrValue>| -> Vec<IrValue> {
            value_ids.iter().map(|id| values[*id]).collect()
        };
        let mut local = ready.clone();
        // `value` holds one element's operand values; the final-load
        // probe (sum only) passes its lifted pending value, the same
        // single component.
        let accumulate = |c: &Scope,
                          accumulator: &[IrValue],
                          value: Vec<IrValue>,
                          coord: Option<IrValue>|
         -> Result<(), Error> {
            let old = load_all(c, accumulator);
            let new = if let Some(ptr) = correction {
                // Compensation is sum-only (one component).
                let low = c.register_with_result(&LoadOp::new(c.ctx_mut(), ptr));
                let (sum, low) = compensated_add(c, combiner.acc, old[0], low, value[0])?;
                c.register(&StoreOp::new(c.ctx_mut(), ptr, low));
                vec![sum]
            } else {
                combiner.accumulate(c, &old, &value, coord)?
            };
            store_all(c, accumulator, &new);
            Ok(())
        };
        if final_load_batch {
            // The already-established uniform-loop/grouped-load
            // expression, isolated to this one-chain final probe.
            let pending: Vec<_> = neutral
                .iter()
                .map(|n| {
                    let p = child.create_local_mut(fty, None);
                    child.register(&StoreOp::new(child.ctx_mut(), p, *n));
                    p
                })
                .collect();
            let live = child.register_with_result(&SLessThanOp::new(
                child.ctx_mut(),
                coordinate,
                reduction_extent,
            ));
            branch(&child, live, |c| {
                emit(c, &body, arrays, outer, &args, &mut local)?;
                let lifted = combiner.lift(c, &operands(&local), None)?;
                store_all(c, &pending, &lifted);
                Ok(())
            })?;
            let value = load_all(&child, &pending);
            accumulate(&child, &accumulator, value, None)?;
        } else if column {
            branch(&child, valid, |c| {
                emit(c, &body, arrays, outer, &args, &mut local)?;
                accumulate(c, &accumulator, operands(&local), Some(coordinate))?;
                Ok(())
            })?;
        } else if vector_width == 1 {
            emit(&child, &body, arrays, outer, &args, &mut local)?;
            accumulate(&child, &accumulator, operands(&local), Some(coordinate))?;
        } else if !lane_accumulators.is_empty() {
            self.lane_step(
                &child,
                (&body, &value_ids, ready),
                &lane_accumulators,
                coordinate,
                &accumulate,
            )?;
        } else {
            for (chain, accumulator) in chains.iter().enumerate() {
                let coordinate = if chain == 0 {
                    coordinate
                } else {
                    let offset = constant(&child, &json!(chain), "int64")?;
                    let offset =
                        child.register_with_result(&IMulOp::new(child.ctx_mut(), chunk, offset));
                    child.register_with_result(&IAddOp::new(child.ctx_mut(), coordinate, offset))
                };
                self.vector_step(
                    &child,
                    combiner,
                    (&body, &value_ids, ready),
                    accumulator,
                    coordinate,
                    &accumulate,
                )?;
            }
        }
        child.terminate_yield();
        s.register(&loop_op);
        if !lane_accumulators.is_empty() {
            let mut merged = load_all(s, &lane_accumulators[0]);
            for lane in &lane_accumulators[1..] {
                merged = combiner.combine(s, &merged, &load_all(s, lane));
            }
            return Ok(merged);
        }
        let mut values: Vec<_> = chains.iter().map(|a| load_all(s, a)).collect();
        if chained {
            // Triton's order: each chain (Triton's warp) reduces
            // across the plane first, then the chains merge.
            for value in &mut values {
                *value = combiner.butterfly(s, value.clone(), &[16, 8, 4, 2, 1])?;
            }
        }
        let mut stride = private_accumulators / 2;
        while stride != 0 {
            for i in 0..stride {
                values[i] = combiner.combine(s, &values[i], &values[i + stride]);
            }
            stride /= 2;
        }
        Ok(values.swap_remove(0))
    }

    /// Whether the vector at `coordinate` lies wholly inside the extent: a
    /// constant when the extent is a constant multiple of the width, so the
    /// compiler drops the ragged tail (Triton unrolls and predicates instead;
    /// a branch per vector cost 12 times its branch instructions, 6.1).
    pub(super) fn full_vector(&self, s: &Scope, coordinate: IrValue) -> Result<IrValue, Error> {
        if self.exact_vectors {
            return constant(s, &json!(true), "bool");
        }
        let offset = constant(s, &json!(self.vector_width - 1), "int64")?;
        let last = s.register_with_result(&IAddOp::new(s.ctx_mut(), coordinate, offset));
        Ok(s.register_with_result(&SLessThanOp::new(s.ctx_mut(), last, self.reduction_extent)))
    }

    /// One vector at `coordinate`, each lane into its own accumulator when the
    /// vector lies wholly inside the extent; the guarded scalar tail, element
    /// by element into its lane's accumulator, otherwise.
    fn lane_step(
        &self,
        child: &Scope,
        (body, value_ids, ready): (&[Value], &[&str], &HashMap<String, IrValue>),
        accumulators: &[Vec<IrValue>],
        coordinate: IrValue,
        accumulate: &impl Fn(&Scope, &[IrValue], Vec<IrValue>, Option<IrValue>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let &Kernel {
            vector_width,
            outer,
            reduction_extent,
            slot,
            ref arrays,
            ..
        } = self;
        let args = self.args(coordinate);
        let full = self.full_vector(child, coordinate)?;
        let vector_branch = IfOp::new(child.ctx_mut(), full);
        let vector = child.branch_child(OpInserter::new_at_block_end(
            vector_branch.then_block(child.ctx()),
        ));
        let lanes = reduction_vector_values(
            &vector,
            body,
            arrays,
            outer,
            &args,
            ready,
            (value_ids, vector_width),
        )?;
        for (value, accumulator) in lanes.into_iter().zip(accumulators) {
            accumulate(&vector, accumulator, value, None)?;
        }
        vector.terminate_yield();
        let tail = child.branch_child(OpInserter::new_at_block_end(
            vector_branch.else_block(child.ctx()),
        ));
        for (lane, accumulator) in accumulators.iter().enumerate() {
            let offset = constant(&tail, &json!(lane), "int64")?;
            let r = tail.register_with_result(&IAddOp::new(tail.ctx_mut(), coordinate, offset));
            let valid =
                tail.register_with_result(&SLessThanOp::new(tail.ctx_mut(), r, reduction_extent));
            branch(&tail, valid, |c| {
                let mut args = args.clone();
                args[slot] = r;
                let mut values = ready.clone();
                emit(c, body, arrays, outer, &args, &mut values)?;
                accumulate(
                    c,
                    accumulator,
                    value_ids.iter().map(|id| values[*id]).collect(),
                    Some(r),
                )
            })?;
        }
        tail.terminate_yield();
        child.register(&vector_branch);
        Ok(())
    }

    /// One vector of `vector_width` elements at `coordinate` into one chain's
    /// accumulator when it lies wholly inside the extent; the guarded scalar
    /// tail otherwise.
    fn vector_step(
        &self,
        child: &Scope,
        combiner: Combiner,
        (body, value_ids, ready): (&[Value], &[&str], &HashMap<String, IrValue>),
        accumulator: &[IrValue],
        coordinate: IrValue,
        accumulate: &impl Fn(&Scope, &[IrValue], Vec<IrValue>, Option<IrValue>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let &Kernel {
            vector_width,
            outer,
            reduction_extent,
            slot,
            ref arrays,
            ..
        } = self;
        let args = self.args(coordinate);
        let full = self.full_vector(child, coordinate)?;
        let vector_branch = IfOp::new(child.ctx_mut(), full);
        let vector = child.branch_child(OpInserter::new_at_block_end(
            vector_branch.then_block(child.ctx()),
        ));
        let lanes = reduction_vector_values(
            &vector,
            body,
            arrays,
            outer,
            &args,
            ready,
            (value_ids, vector_width),
        )?;
        if !combiner.is_welford() {
            for (lane, value) in lanes.into_iter().enumerate() {
                let coord = if combiner.is_arg() {
                    if lane == 0 {
                        Some(coordinate)
                    } else {
                        let off = constant(&vector, &json!(lane), "int64")?;
                        Some(vector.register_with_result(&IAddOp::new(
                            vector.ctx_mut(),
                            coordinate,
                            off,
                        )))
                    }
                } else {
                    None
                };
                accumulate(&vector, accumulator, value, coord)?;
            }
        } else {
            // Welford: the contiguous lanes combine as a balanced
            // pair tree (Triton's per-thread lanes), so equal
            // weights meet with ratio exactly 1/2; then one
            // combine into the accumulator.
            let mut level = lanes
                .iter()
                .map(|v| combiner.lift(&vector, v, None))
                .collect::<Result<Vec<_>, _>>()?;
            while level.len() > 1 {
                level = level
                    .chunks(2)
                    .map(|pair| match pair {
                        [a, b] => combiner.combine(&vector, a, b),
                        [a] => a.clone(),
                        _ => unreachable!(),
                    })
                    .collect();
            }
            let old = load_all(&vector, accumulator);
            let new = combiner.combine(&vector, &old, &level[0]);
            store_all(&vector, accumulator, &new);
        }
        vector.terminate_yield();
        let tail = child.branch_child(OpInserter::new_at_block_end(
            vector_branch.else_block(child.ctx()),
        ));
        for lane in 0..vector_width {
            let offset = constant(&tail, &json!(lane), "int64")?;
            let r = tail.register_with_result(&IAddOp::new(tail.ctx_mut(), coordinate, offset));
            let valid =
                tail.register_with_result(&SLessThanOp::new(tail.ctx_mut(), r, reduction_extent));
            branch(&tail, valid, |c| {
                let mut args = args.clone();
                args[slot] = r;
                let mut values = ready.clone();
                emit(c, body, arrays, outer, &args, &mut values)?;
                accumulate(
                    c,
                    accumulator,
                    value_ids.iter().map(|id| values[*id]).collect(),
                    Some(r),
                )?;
                Ok(())
            })?;
        }
        tail.terminate_yield();
        child.register(&vector_branch);
        Ok(())
    }
}
