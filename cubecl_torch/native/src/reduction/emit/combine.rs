//! Cross-unit reduction merges (`plane_shared`, `shared_tree`) and epilogue/vector stores.

use super::{CodegenOptions, Error, Kernel, load_all, store_all, sync, vector_stores};
use crate::ir::{branch, constant, pointer, vector_pointer, vector_type};
use crate::reduction::analysis::{closure, index_value_ids, operand_ids};
use crate::reduction::combiner::{Combiner, broadcast, compensated_add};
use crate::reduction::vector::{reduction_coefficient, reduction_vector_values, validate_line};
use crate::semantic::index;
use cubecl_core::ir::{
    OpInserter, Scope,
    dialect::{
        branch::{IfOp, RangeLoopOp},
        cmp::{IEqualOp, SLessThanOp},
        math::{FAddOp, IAddOp, IMulOp, SDivOp, SRemOp},
        memory::{LoadOp, StoreOp},
        vector::CompositeConstructOp,
    },
    pliron::value::Value as IrValue,
};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

impl<'a> Kernel<'a> {
    /// Combine every unit's partial into the reduced value all units read.
    pub(super) fn cross_unit(
        &self,
        s: &Scope,
        combiner: Combiner,
        partial: Vec<IrValue>,
        correction: Option<IrValue>,
    ) -> Result<Vec<IrValue>, Error> {
        if self.planes {
            Ok(if self.chained {
                // The chains already reduced across the plane.
                broadcast(s, &partial)
            } else if self.codegen.final_plane {
                // CubeK's independent Plane body and lane-zero writer,
                // using the retained Triton/ATen descending merge order.
                // Generic FSum uses a different order on the CUDA target.
                combiner.butterfly(s, partial, &[16, 8, 4, 2, 1])?
            } else {
                combiner.plane(s, &partial)?
            })
        } else if self.plane_shared {
            self.plane_shared(s, combiner, partial)
        } else {
            self.shared_tree(s, combiner, partial, correction)
        }
    }

    /// Plane collectives, one shared slot per plane, then plane 0 combines
    /// the slots and its leader publishes the result.
    fn plane_shared(
        &self,
        s: &Scope,
        combiner: Combiner,
        partial: Vec<IrValue>,
    ) -> Result<Vec<IrValue>, Error> {
        let &Kernel {
            codegen: CodegenOptions { owner_result, .. },
            reference512,
            shared_size,
            unit,
            zero,
            ..
        } = self;
        let shared = self.shared_slots(combiner);
        let owner_value = owner_result
            .then(|| {
                combiner
                    .identity_locals(s, &self.acc_types)
                    .map(|(locals, _)| locals)
            })
            .transpose()?;
        // The reference-derived plan fixes the complete butterfly
        // order as well as private work assignment. Existing plans
        // retain the generic plane polyfill unchanged.
        let plane_value = if reference512 {
            combiner.butterfly(s, partial, &[16, 8, 4, 2, 1])?
        } else {
            combiner.plane(s, &partial)?
        };
        let divisor = constant(s, &json!(32), "int64")?;
        let plane_id = s.register_with_result(&SDivOp::new(s.ctx_mut(), unit, divisor));
        let plane_lane = s.register_with_result(&SRemOp::new(s.ctx_mut(), unit, divisor));
        let leader = s.register_with_result(&IEqualOp::new(s.ctx_mut(), plane_lane, zero));
        branch(s, leader, |c| {
            for (&(comp_ty, array), value) in shared.iter().zip(&plane_value) {
                self.shared_store(c, comp_ty, pointer(c, array, plane_id), *value);
            }
            Ok(())
        })?;
        sync(s);
        let first_plane = s.register_with_result(&IEqualOp::new(s.ctx_mut(), plane_id, zero));
        branch(s, first_plane, |c| {
            // Lanes beyond the plane count keep the identity.
            let (local, _) = combiner.identity_locals(c, &self.acc_types)?;
            let count = constant(c, &json!(shared_size), "int64")?;
            let live = c.register_with_result(&SLessThanOp::new(c.ctx_mut(), plane_lane, count));
            branch(c, live, |a| {
                for (&(comp_ty, array), l) in shared.iter().zip(&local) {
                    let value = self.shared_load(a, comp_ty, pointer(a, array, plane_lane));
                    a.register(&StoreOp::new(a.ctx_mut(), *l, value));
                }
                Ok(())
            })?;
            let value = load_all(c, &local);
            let final_value = if reference512 {
                // Only the first half-warp is read by the output
                // owner; distances <=8 never mix it with identity lanes.
                combiner.butterfly(c, value, &[8, 4, 2, 1])?
            } else {
                combiner.plane(c, &value)?
            };
            if let Some(local) = &owner_value {
                // Every lane in plane 0 keeps its own result; only unit
                // zero consumes it under the existing outer-store guard.
                store_all(c, local, &final_value);
            } else {
                branch(c, leader, |a| {
                    for (&(comp_ty, array), value) in shared.iter().zip(&final_value) {
                        self.shared_store(a, comp_ty, pointer(a, array, zero), *value);
                    }
                    Ok(())
                })?;
            }
            Ok(())
        })?;
        Ok(if let Some(local) = &owner_value {
            load_all(s, local)
        } else {
            sync(s);
            shared
                .iter()
                .map(|&(comp_ty, array)| self.shared_load(s, comp_ty, pointer(s, array, zero)))
                .collect()
        })
    }

    /// Every unit publishes its partial, then a halving tree over shared
    /// scratch with a barrier per level; compensated residuals ride along.
    fn shared_tree(
        &self,
        s: &Scope,
        combiner: Combiner,
        partial: Vec<IrValue>,
        correction: Option<IrValue>,
    ) -> Result<Vec<IrValue>, Error> {
        let &Kernel {
            compensated,
            cooperation,
            unit,
            lane_outer,
            zero,
            ..
        } = self;
        let shared = self.shared_slots(combiner);
        for (&(comp_ty, array), value) in shared.iter().zip(&partial) {
            let target = pointer(s, array, self.shared_index(s, unit));
            self.shared_store(s, comp_ty, target, *value);
        }
        // Compensation is sum-only: its residuals share component 0's
        // array, offset by the cooperation width along the reduction axis.
        let correction_ptr = |c: &Scope, r: IrValue| {
            let delta = constant(c, &json!(cooperation), "int64").unwrap();
            let index = c.register_with_result(&IAddOp::new(c.ctx_mut(), r, delta));
            let index = if self.column {
                self.shared_index(c, index)
            } else {
                index
            };
            pointer(c, shared[0].1, index)
        };
        if let Some(c) = correction {
            let low = s.register_with_result(&LoadOp::new(s.ctx_mut(), c));
            s.register(&StoreOp::new(s.ctx_mut(), correction_ptr(s, unit), low));
        }
        sync(s);
        let levels = cooperation.ilog2();
        for stride in (0..levels).rev().map(|i| 1 << i) {
            let width = constant(s, &json!(stride), "int64")?;
            let active = s.register_with_result(&SLessThanOp::new(s.ctx_mut(), unit, width));
            branch(s, active, |child| {
                let rhs_unit =
                    child.register_with_result(&IAddOp::new(child.ctx_mut(), unit, width));
                let mut lhs_ptr = Vec::new();
                let mut rhs_ptr = Vec::new();
                for &(comp_ty, array) in &shared {
                    lhs_ptr.push((
                        comp_ty,
                        pointer(child, array, self.shared_index(child, unit)),
                    ));
                    rhs_ptr.push((
                        comp_ty,
                        pointer(child, array, self.shared_index(child, rhs_unit)),
                    ));
                }
                let lhs: Vec<_> = lhs_ptr
                    .iter()
                    .map(|&(comp_ty, p)| self.shared_load(child, comp_ty, p))
                    .collect();
                let rhs: Vec<_> = rhs_ptr
                    .iter()
                    .map(|&(comp_ty, p)| self.shared_load(child, comp_ty, p))
                    .collect();
                let new = if compensated {
                    let lhs_low_ptr = correction_ptr(child, unit);
                    let lhs_low =
                        child.register_with_result(&LoadOp::new(child.ctx_mut(), lhs_low_ptr));
                    let rhs_low = child.register_with_result(&LoadOp::new(
                        child.ctx_mut(),
                        correction_ptr(child, rhs_unit),
                    ));
                    let (sum, low) = compensated_add(child, combiner.acc, lhs[0], lhs_low, rhs[0])?;
                    let low =
                        child.register_with_result(&FAddOp::new(child.ctx_mut(), low, rhs_low));
                    child.register(&StoreOp::new(child.ctx_mut(), lhs_low_ptr, low));
                    vec![sum]
                } else {
                    combiner.combine(child, &lhs, &rhs)
                };
                for (&(comp_ty, p), v) in lhs_ptr.iter().zip(&new) {
                    self.shared_store(child, comp_ty, p, *v);
                }
                Ok(())
            })?;
            sync(s);
        }
        let high: Vec<_> = shared
            .iter()
            .map(|&(comp_ty, array)| {
                let root = pointer(s, array, lane_outer);
                self.shared_load(s, comp_ty, root)
            })
            .collect();
        Ok(if compensated {
            let low = s.register_with_result(&LoadOp::new(s.ctx_mut(), correction_ptr(s, zero)));
            vec![s.register_with_result(&FAddOp::new(s.ctx_mut(), high[0], low))]
        } else {
            high
        })
    }

    /// Outer-scope (per-row) stores together under unit zero, then
    /// reduction-scope (per-element) stores together in one strided loop over
    /// the extent; each group replays the union of its stores' dependency
    /// closures once (Triton's single second loop; CubeK's paired writers).
    /// A group of one store emits exactly that store's former body.
    pub(super) fn stores(
        &self,
        s: &Scope,
        ready: &HashMap<String, IrValue>,
        fused_store_indices: &HashSet<usize>,
    ) -> Result<(), Error> {
        let &Kernel {
            column,
            unit,
            zero,
            step,
            reduction_extent,
            valid,
            ..
        } = self;
        let group = |per_row: bool| -> Option<Vec<Value>> {
            let stores: Vec<&Value> = self
                .ops
                .iter()
                .enumerate()
                .filter(|(idx, op)| {
                    !fused_store_indices.contains(idx)
                        && op["op"] == "store"
                        && (op["iteration_scope"] == "outer") == per_row
                })
                .map(|(_, op)| op)
                .collect();
            if stores.is_empty() {
                return None;
            }
            let ids: Vec<&str> = stores
                .iter()
                .flat_map(|op| {
                    operand_ids(op)
                        .into_iter()
                        .chain(index_value_ids(&op["index"]))
                })
                .collect();
            let mut body = closure(&ids, &self.ops, ready);
            body.extend(stores.into_iter().cloned());
            Some(body)
        };
        if let Some(body) = group(true) {
            let leader = s.register_with_result(&IEqualOp::new(s.ctx_mut(), unit, zero));
            branch(s, leader, |child| {
                let args = self.args(zero);
                if column {
                    branch(child, valid, |c| {
                        self.emit_ops(c, &body, &args, &mut ready.clone())
                    })
                } else {
                    self.emit_ops(child, &body, &args, &mut ready.clone())
                }
            })?;
        }
        if let Some(mut body) = group(false) {
            // The per-element pass re-reads what the reduction pass read: its
            // last use, loaded as streaming (Triton's evict_first second loop;
            // without it L1 drops part of the row first, bead 4z8.33).
            let reductions: Vec<&str> = self
                .ops
                .iter()
                .filter(|op| op["op"] == "reduction")
                .flat_map(operand_ids)
                .collect();
            let reduced: HashSet<u64> = closure(&reductions, &self.ops, &HashMap::new())
                .iter()
                .filter(|op| op["op"] == "load")
                .filter_map(|op| op["buffer"].as_u64())
                .collect();
            for op in body.iter_mut().filter(|op| {
                op["op"] == "load" && op["buffer"].as_u64().is_some_and(|b| reduced.contains(&b))
            }) {
                op["streaming"] = json!(true);
            }
            if self.vector_width > 1 && !column && vector_stores(&body, self.slot) {
                return self.vector_elements(s, &body, ready);
            }
            let loop_op = RangeLoopOp::new(s.ctx_mut(), unit, reduction_extent, step);
            let coordinate = loop_op.iter_var(s.ctx());
            let child = s.branch_child(OpInserter::new_at_block_end(loop_op.loop_body(s.ctx())));
            let args = self.args(coordinate);
            if column {
                branch(&child, valid, |c| {
                    self.emit_ops(c, &body, &args, &mut ready.clone())
                })?;
            } else {
                self.emit_ops(&child, &body, &args, &mut ready.clone())?;
            }
            child.terminate_yield();
            s.register(&loop_op);
        }
        Ok(())
    }

    /// The per-element pass of a vector row plan, with the reduction pass's
    /// vectors: one vector load per buffer and one vector store per output
    /// (Triton's 128-bit second loop; scalar elements issued four times the
    /// memory instructions, wide-reduction-workgroups 6.1). A vector that does
    /// not lie wholly inside the extent runs as guarded scalar elements.
    fn vector_elements(
        &self,
        s: &Scope,
        body: &[Value],
        ready: &HashMap<String, IrValue>,
    ) -> Result<(), Error> {
        let &Kernel {
            vector_width,
            unit,
            step,
            outer,
            reduction_extent,
            slot,
            ref arrays,
            ..
        } = self;
        let (stores, compute): (Vec<&Value>, Vec<&Value>) =
            body.iter().partition(|op| op["op"] == "store");
        let compute: Vec<Value> = compute.into_iter().cloned().collect();
        let stored: Vec<&str> = stores
            .iter()
            .map(|op| op["args"][0].as_str().ok_or("store operand"))
            .collect::<Result<_, _>>()?;
        if stores
            .iter()
            .any(|op| reduction_coefficient(&op["index"], Some(slot)) != Some(1))
        {
            return Err(
                "vector per-element store requires a unit reduction-axis coefficient".into(),
            );
        }
        let width = constant(s, &json!(vector_width), "int64")?;
        let begin = s.register_with_result(&IMulOp::new(s.ctx_mut(), unit, width));
        let chunk = s.register_with_result(&IMulOp::new(s.ctx_mut(), step, width));
        let loop_op = RangeLoopOp::new(s.ctx_mut(), begin, reduction_extent, chunk);
        let coordinate = loop_op.iter_var(s.ctx());
        let child = s.branch_child(OpInserter::new_at_block_end(loop_op.loop_body(s.ctx())));
        let args = self.args(coordinate);
        let full = self.full_vector(&child, coordinate)?;
        let vector_branch = IfOp::new(child.ctx_mut(), full);
        let vector = child.branch_child(OpInserter::new_at_block_end(
            vector_branch.then_block(child.ctx()),
        ));
        let lanes = reduction_vector_values(
            &vector,
            &compute,
            arrays,
            outer,
            &args,
            ready,
            (&stored, vector_width),
        )?;
        for (position, op) in stores.iter().enumerate() {
            let dtype = op["dtype"].as_str().ok_or("store dtype")?;
            let base = index(&vector, &op["index"], outer, &args)?;
            let array = arrays[op["buffer"].as_u64().ok_or("store buffer")? as usize];
            // 16-byte transactions: a float32 store of eight lanes (a 16-bit
            // row upcast, as under autocast) is two of four; a float64 store
            // of four/eight lanes is two/four of two (16-byte double2).
            let size = crate::ir::elem_bytes(dtype)?;
            let per = vector_width.min(16 / size);
            for chunk in 0..vector_width / per {
                let offset = constant(&vector, &json!(chunk * per), "int64")?;
                let coordinate =
                    vector.register_with_result(&IAddOp::new(vector.ctx_mut(), base, offset));
                if op["validate"] == true {
                    validate_line(&vector, op, coordinate, per)?;
                }
                let ptr = vector_pointer(&vector, pointer(&vector, array, coordinate), dtype, per)?;
                let value = vector.register_with_result(&CompositeConstructOp::new(
                    vector.ctx_mut(),
                    vector_type(&vector, dtype, per)?,
                    lanes[chunk * per..(chunk + 1) * per]
                        .iter()
                        .map(|lane| lane[position])
                        .collect(),
                ));
                vector.register(&StoreOp::new(vector.ctx_mut(), ptr, value));
            }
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
                self.emit_ops(c, body, &args, &mut ready.clone())
            })?;
        }
        tail.terminate_yield();
        child.register(&vector_branch);
        child.terminate_yield();
        s.register(&loop_op);
        Ok(())
    }
}
