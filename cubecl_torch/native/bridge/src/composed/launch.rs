//! Composed reduction launch and prepared-handle driver.

use super::program::{
    BarrierProgramSpec, FinalProgramSpec, ProgramSpec, RecordedComposeProgram,
    RecordedProgramArgLaunch,
};
use super::retention::{compute_stage_op_vec_plans, op_vec_plan_compatible};
use super::semantic::{ComposedBody, ComposedSemantic, eval_buffer_min_lens, eval_index_expr};
use crate::fusion::RecordedBuffer;
use cubecl::ir::ElemType;
use cubecl::prelude::*;
use cubek_reduce::compose::{ComposeCandidate, ComposePrepared, PreparedComposeLaunch};
use std::sync::Arc;

// ===========================================================================
// Launch Driver (Single-Registration Program Buffers)
// ===========================================================================

/// Launches a composed reduction `body` over descriptor-ordered `buffers` and
/// runtime `scalars` (empty for static descriptors) using the opaque CubeK
/// `candidate`, assuming 16-byte aligned buffer starts (CubeCL allocations).
#[allow(dead_code)]
pub fn launch(
    client: &Client,
    candidate: &ComposeCandidate,
    body: &ComposedBody,
    buffers: &[(cubecl::server::Handle, ElemType, usize)],
    runtime_scalars: &[i64],
) -> Result<(), String> {
    let default_aligns = vec![16usize; buffers.len()];
    launch_with_aligns(
        client,
        candidate,
        body,
        buffers,
        &default_aligns,
        runtime_scalars,
    )
}

/// Builds the exact comptime [`ProgramSpec`] for `(semantic, is_held, lane_count)`
/// given buffer pointer alignments and runtime index scalars.
pub fn build_program_spec(
    semantic: &ComposedSemantic,
    is_held: bool,
    lane_count: usize,
    buf_aligns: &[usize],
    runtime_scalars: &[i64],
) -> ProgramSpec {
    let total_buffers = semantic.total_buffers;
    let reduction_slot = semantic.num_scalars;
    let active_bufs = if is_held {
        &semantic.held_buffers
    } else {
        &semantic.streaming_buffers
    };
    let buffer_slots: Vec<usize> = active_bufs.iter().map(|&(desc_idx, _)| desc_idx).collect();

    let barriers: Vec<BarrierProgramSpec> = semantic
        .retention
        .barriers
        .iter()
        .enumerate()
        .map(|(k, stage)| {
            let elem_ops = if is_held {
                &stage.held_ops
            } else {
                &stage.streaming_ops
            };
            let elem_op_vec_plans = compute_stage_op_vec_plans(
                elem_ops,
                total_buffers,
                &semantic.declared_elems,
                buf_aligns,
                reduction_slot,
                runtime_scalars,
                lane_count,
            );
            BarrierProgramSpec {
                elem_ops_json: if is_held {
                    Arc::clone(&semantic.barrier_ops_json[k].held_ops)
                } else {
                    Arc::clone(&semantic.barrier_ops_json[k].streaming_ops)
                },
                outer_ops_json: Arc::clone(&semantic.barrier_ops_json[k].outer_ops),
                items: semantic.barrier_items[k].clone(),
                held_reads: if is_held {
                    stage.held_reads.clone()
                } else {
                    Vec::new()
                },
                held_writes: if is_held {
                    stage.held_writes.clone()
                } else {
                    Vec::new()
                },
                outer_reads_before: stage.outer_reads_before.clone(),
                outer_writes: stage.outer_writes.clone(),
                elem_op_vec_plans,
            }
        })
        .collect();

    let final_stage = if semantic.retention.has_final_element_stage {
        let ops = if is_held {
            &semantic.retention.final_held_ops
        } else {
            &semantic.retention.final_streaming_ops
        };
        let op_vec_plans = compute_stage_op_vec_plans(
            ops,
            total_buffers,
            &semantic.declared_elems,
            buf_aligns,
            reduction_slot,
            runtime_scalars,
            lane_count,
        );
        let ops_json = if is_held {
            Arc::clone(
                semantic
                    .final_held_ops_json
                    .as_ref()
                    .expect("precomputed final held ops JSON"),
            )
        } else {
            Arc::clone(
                semantic
                    .final_streaming_ops_json
                    .as_ref()
                    .expect("precomputed final streaming ops JSON"),
            )
        };
        Some(FinalProgramSpec {
            ops_json,
            held_reads: if is_held {
                semantic.retention.final_held_reads.clone()
            } else {
                Vec::new()
            },
            outer_reads: semantic.retention.outer_live_slots.clone(),
            op_vec_plans,
        })
    } else {
        None
    };

    ProgramSpec {
        physical_held_slots: if is_held {
            semantic.retention.physical_held_slots.clone()
        } else {
            Vec::new()
        },
        barriers,
        final_stage,
        buffer_slots,
        total_buffers,
        lane_count,
    }
}

/// Computes the minimum runtime pointer alignment (in bytes) required for each
/// descriptor buffer by `spec`'s compiled vectorized loads and stores.
fn required_buf_aligns(
    semantic: &ComposedSemantic,
    spec: &ProgramSpec,
    active_bufs: &[(usize, bool)],
    is_held: bool,
) -> Vec<usize> {
    let mut required = vec![1usize; semantic.total_buffers];
    for &(desc_idx, _) in active_bufs {
        if let Some(elem) = semantic.declared_elems.get(desc_idx) {
            required[desc_idx] = elem.size().max(1);
        }
    }
    let mut accumulate =
        |ops: &[serde_json::Value], plans: &[cubecl_torch_compiler::replay::OpVecPlan]| {
            for (op, &plan) in ops.iter().zip(plans) {
                let w = plan.vector_width();
                if w > 1
                    && let Some(b) = op["buffer"].as_u64().map(|v| v as usize)
                    && let Some(elem) = semantic.declared_elems.get(b)
                {
                    required[b] = required[b].max(w.saturating_mul(elem.size()));
                }
            }
        };
    for (k, barrier) in spec.barriers.iter().enumerate() {
        let stage = &semantic.retention.barriers[k];
        let ops = if is_held {
            &stage.held_ops
        } else {
            &stage.streaming_ops
        };
        accumulate(ops, &barrier.elem_op_vec_plans);
    }
    if let Some(final_stage) = &spec.final_stage {
        let ops = if is_held {
            &semantic.retention.final_held_ops
        } else {
            &semantic.retention.final_streaming_ops
        };
        accumulate(ops, &final_stage.op_vec_plans);
    }
    required
}

/// Like [`launch`], taking each buffer's actual runtime pointer alignment (in
/// bytes, up to 16) so vectorized global loads/stores never emit misaligned
/// transactions on sliced/offset external tensors.
pub fn launch_with_aligns(
    client: &Client,
    candidate: &ComposeCandidate,
    body: &ComposedBody,
    buffers: &[(cubecl::server::Handle, ElemType, usize)],
    buf_aligns: &[usize],
    runtime_scalars: &[i64],
) -> Result<(), String> {
    body.validate_runtime_extents(runtime_scalars)?;
    let min_buffer_lens = eval_buffer_min_lens(&body.semantic.buffer_spans, runtime_scalars)?;
    for (i, ((_, _, len), &min_len)) in buffers.iter().zip(&min_buffer_lens).enumerate() {
        if *len < min_len {
            return Err(format!(
                "prepared composed reduce: buffer {i} too small ({len} < {min_len} elements)"
            ));
        }
    }
    let problem = body.problem();

    candidate
        .launch::<RecordedComposeProgram>(client, &problem, |prep: &ComposePrepared| {
            let is_held = prep.is_held();
            let lane_count = prep.lane_count();
            let active_bufs = if is_held {
                &body.held_buffers
            } else {
                &body.streaming_buffers
            };

            let mut seq = SequenceArg::<RecordedBuffer>::new();
            for &(desc_idx, writable) in active_bufs {
                let (handle, elem, len) = &buffers[desc_idx];
                // SAFETY: caller guarantees `handle` covers `*len` elements of `*elem`.
                let arg = unsafe { BufferArg::from_raw_parts(handle.clone(), *len) };
                seq.push((arg, *elem, writable));
            }
            let spec = Arc::new(build_program_spec(
                &body.semantic,
                is_held,
                lane_count,
                buf_aligns,
                runtime_scalars,
            ));
            let runtime_seq: SequenceArg<i64> = runtime_scalars.iter().copied().collect();
            RecordedProgramArgLaunch::new(seq, runtime_seq, spec)
        })
        .map_err(|e| format!("{e}"))
}

/// Reusable prepared composed reduction freezing the complete CubeK
/// [`PreparedComposeLaunch`] and [`ProgramSpec`] ABI (active buffers, dtypes,
/// vectorization widths, scalar slot layout, and alignment requirements).
pub struct PreparedComposedReduce {
    launcher: PreparedComposeLaunch<RecordedComposeProgram>,
    semantic: Arc<ComposedSemantic>,
    program_spec: Arc<ProgramSpec>,
    active_buffers: Vec<(usize, ElemType, bool)>,
    required_buf_aligns: Vec<usize>,
    /// Minimum required element span per buffer at prepared `expected_rows` /
    /// `index_scalar_values`; re-evaluated dynamically if either changes.
    min_buffer_lens: Vec<usize>,
    /// `(slot, prepared_value)` for runtime scalars referenced in load/store index expressions.
    index_scalar_values: Vec<(usize, i64)>,
    static_sizes: bool,
    expected_rows: usize,
    expected_reduced_extent: usize,
    is_held: bool,
}

impl PreparedComposedReduce {
    pub fn launcher(&self) -> &PreparedComposeLaunch<RecordedComposeProgram> {
        &self.launcher
    }

    pub fn declared_elems(&self) -> &[ElemType] {
        &self.semantic.declared_elems
    }

    pub fn num_scalars(&self) -> usize {
        self.semantic.num_scalars
    }

    /// Constructs a [`PreparedComposedReduce`] reusing an already-prepared
    /// [`PreparedComposeLaunch`] whose `(ComposeBlueprint, ProgramSpec, fp,
    /// has_outer_rows)` matched on a dynamic (`static_sizes == false`) shape.
    pub fn from_reused_launcher(
        launcher: PreparedComposeLaunch<RecordedComposeProgram>,
        semantic: Arc<ComposedSemantic>,
        program_spec: Arc<ProgramSpec>,
        runtime_scalars: &[i64],
        expected_rows: usize,
        expected_reduced_extent: usize,
        is_held: bool,
    ) -> Result<Self, String> {
        let active_raw = if is_held {
            &semantic.held_buffers
        } else {
            &semantic.streaming_buffers
        };
        let active_buffers: Vec<(usize, ElemType, bool)> = active_raw
            .iter()
            .map(|&(desc_idx, writable)| (desc_idx, semantic.declared_elems[desc_idx], writable))
            .collect();
        let required_buf_aligns =
            required_buf_aligns(&semantic, &program_spec, active_raw, is_held);
        let min_buffer_lens = eval_buffer_min_lens(&semantic.buffer_spans, runtime_scalars)?;
        let index_scalar_values: Vec<(usize, i64)> = semantic
            .index_scalar_slots
            .iter()
            .filter_map(|&slot| runtime_scalars.get(slot).map(|&v| (slot, v)))
            .collect();
        Ok(Self {
            launcher,
            semantic,
            program_spec,
            active_buffers,
            required_buf_aligns,
            min_buffer_lens,
            index_scalar_values,
            static_sizes: false,
            expected_rows,
            expected_reduced_extent,
            is_held,
        })
    }

    pub fn min_buffer_lens(&self) -> &[usize] {
        &self.min_buffer_lens
    }

    /// Launches this prepared composed reduction against fresh runtime `buffers`,
    /// runtime `buf_aligns`, and all canonical packed `runtime_scalars`.
    ///
    /// Enforces exact ABI parity (buffer count, dtypes, alignment ceilings,
    /// scalar count/positivity, `static_sizes` immutability, reduced extent,
    /// `has_outer_rows` regime, and live stage vector-width compatibility when
    /// dynamic rows change) before calling the `unsafe` prepared launcher.
    pub fn launch(
        &self,
        client: &Client,
        buffers: &[(cubecl::server::Handle, ElemType, usize)],
        buf_aligns: &[usize],
        runtime_scalars: &[i64],
    ) -> Result<(), String> {
        if buffers.len() != self.semantic.declared_elems.len() {
            return Err(format!(
                "prepared composed reduce: got {} buffers for {} declared",
                buffers.len(),
                self.semantic.declared_elems.len()
            ));
        }
        if runtime_scalars.len() != self.semantic.num_scalars {
            return Err(format!(
                "prepared composed reduce: got {} runtime scalars for {} declared",
                runtime_scalars.len(),
                self.semantic.num_scalars
            ));
        }
        for (i, (&val, &pos)) in runtime_scalars
            .iter()
            .zip(&self.semantic.scalar_positive)
            .enumerate()
        {
            if pos && val <= 0 {
                return Err(format!(
                    "prepared composed reduce: runtime scalar slot {i} = {val} violates positive index domain"
                ));
            }
        }
        for (i, ((_, elem, _), expected)) in buffers
            .iter()
            .zip(&self.semantic.declared_elems)
            .enumerate()
        {
            if elem != expected {
                return Err(format!(
                    "prepared composed reduce: buffer {i} element {elem:?} != prepared {expected:?}"
                ));
            }
        }
        for (b, &req_align) in self.required_buf_aligns.iter().enumerate() {
            let actual = buf_aligns.get(b).copied().unwrap_or(1);
            if actual < req_align {
                return Err(format!(
                    "prepared composed reduce: buffer {b} alignment {actual} B < required {req_align} B"
                ));
            }
        }

        let rows_i64 = eval_index_expr(&self.semantic.outer_expr, runtime_scalars)?;
        let red_i64 = eval_index_expr(&self.semantic.reduction_extent_expr, runtime_scalars)?;
        if rows_i64 <= 0 || red_i64 <= 0 {
            return Err(format!(
                "prepared composed reduce: invalid extents ({rows_i64}, {red_i64})"
            ));
        }
        let rows = rows_i64 as usize;
        let reduced_extent = red_i64 as usize;
        if (rows > 1) != self.semantic.has_outer_rows {
            return Err(
                "prepared composed reduce: runtime has_outer_rows regime differs from prepared entry"
                    .into(),
            );
        }
        if reduced_extent != self.expected_reduced_extent {
            return Err(format!(
                "prepared composed reduce: runtime reduced_extent {reduced_extent} != prepared {}",
                self.expected_reduced_extent
            ));
        }
        if self.static_sizes && rows != self.expected_rows {
            return Err(format!(
                "prepared composed reduce: static_sizes entry cannot change rows ({rows} != {})",
                self.expected_rows
            ));
        }
        // When dynamic rows or any index-expression scalar changes, confirm that
        // live index-expression vector alignment still admits every compiled stage
        // vector width (changing ordinary computation operand scalars skips this).
        let index_scalars_changed = self
            .index_scalar_values
            .iter()
            .any(|&(slot, expected)| runtime_scalars[slot] != expected);
        if rows != self.expected_rows || index_scalars_changed {
            let live_min_lens = eval_buffer_min_lens(&self.semantic.buffer_spans, runtime_scalars)?;
            for (i, ((_, _, len), &min_len)) in buffers.iter().zip(&live_min_lens).enumerate() {
                if *len < min_len {
                    return Err(format!(
                        "prepared composed reduce: buffer {i} too small ({len} < {min_len} elements)"
                    ));
                }
            }
            let lane_count = self.program_spec.lane_count;
            let total_buffers = self.semantic.total_buffers;
            let reduction_slot = self.semantic.num_scalars;
            for (k, stage) in self.semantic.retention.barriers.iter().enumerate() {
                let elem_ops = if self.is_held {
                    &stage.held_ops
                } else {
                    &stage.streaming_ops
                };
                let live_plans = compute_stage_op_vec_plans(
                    elem_ops,
                    total_buffers,
                    &self.semantic.declared_elems,
                    buf_aligns,
                    reduction_slot,
                    runtime_scalars,
                    lane_count,
                );
                let compiled_plans = &self.program_spec.barriers[k].elem_op_vec_plans;
                for (op_idx, (&live, &compiled)) in
                    live_plans.iter().zip(compiled_plans).enumerate()
                {
                    if !op_vec_plan_compatible(live, compiled) {
                        return Err(format!(
                            "prepared composed reduce: barrier {k} op {op_idx} live vector plan {live:?} incompatible with compiled {compiled:?}"
                        ));
                    }
                }
            }
            if let Some(final_spec) = &self.program_spec.final_stage {
                let ops = if self.is_held {
                    &self.semantic.retention.final_held_ops
                } else {
                    &self.semantic.retention.final_streaming_ops
                };
                let live_plans = compute_stage_op_vec_plans(
                    ops,
                    total_buffers,
                    &self.semantic.declared_elems,
                    buf_aligns,
                    reduction_slot,
                    runtime_scalars,
                    lane_count,
                );
                for (op_idx, (&live, &compiled)) in
                    live_plans.iter().zip(&final_spec.op_vec_plans).enumerate()
                {
                    if !op_vec_plan_compatible(live, compiled) {
                        return Err(format!(
                            "prepared composed reduce: final stage op {op_idx} live vector plan {live:?} incompatible with compiled {compiled:?}"
                        ));
                    }
                }
            }
        } else {
            for (i, ((_, _, len), &min_len)) in
                buffers.iter().zip(&self.min_buffer_lens).enumerate()
            {
                if *len < min_len {
                    return Err(format!(
                        "prepared composed reduce: buffer {i} too small ({len} < {min_len} elements)"
                    ));
                }
            }
        }

        let mut seq = SequenceArg::<RecordedBuffer>::new();
        for &(desc_idx, elem, writable) in &self.active_buffers {
            let (handle, _, len) = &buffers[desc_idx];
            // SAFETY: caller guarantees `handle` covers `*len` elements of `elem`.
            let arg = unsafe { BufferArg::from_raw_parts(handle.clone(), *len) };
            seq.push((arg, elem, writable));
        }
        let runtime_seq: SequenceArg<i64> = runtime_scalars.iter().copied().collect();
        let arg = RecordedProgramArgLaunch::new(seq, runtime_seq, Arc::clone(&self.program_spec));

        // SAFETY: `arg` preserves the exact frozen `ProgramSpec`, active buffer
        // order/dtypes/writability, scalar count, alignment requirements, and
        // live vectorization widths validated above.
        unsafe { self.launcher.launch_with_rows(client, rows, arg) }.map_err(|e| format!("{e}"))
    }
}

/// Prepares a reusable [`PreparedComposedReduce`] for `body` over `candidate`,
/// initial `buffers`, `buf_aligns`, and `runtime_scalars`.
#[allow(clippy::too_many_arguments)]
pub fn prepare_with_aligns(
    client: &Client,
    candidate: &ComposeCandidate,
    body: &ComposedBody,
    buffers: &[(cubecl::server::Handle, ElemType, usize)],
    buf_aligns: &[usize],
    runtime_scalars: &[i64],
    static_sizes: bool,
) -> Result<PreparedComposedReduce, String> {
    body.validate_runtime_extents(runtime_scalars)?;
    let min_buffer_lens = eval_buffer_min_lens(&body.semantic.buffer_spans, runtime_scalars)?;
    for (i, ((_, _, len), &min_len)) in buffers.iter().zip(&min_buffer_lens).enumerate() {
        if *len < min_len {
            return Err(format!(
                "prepared composed reduce: buffer {i} too small ({len} < {min_len} elements)"
            ));
        }
    }
    let problem = body.problem();
    let expected_rows = problem.row_count();
    let expected_reduced_extent = problem.reduced_extent();

    let mut captured: Option<(Arc<ProgramSpec>, bool)> = None;
    let mut run_prepare = || {
        candidate.prepare_launch::<RecordedComposeProgram>(client, &problem, |prep| {
            let is_held = prep.is_held();
            let lane_count = prep.lane_count();
            let active_bufs = if is_held {
                &body.held_buffers
            } else {
                &body.streaming_buffers
            };
            let mut seq = SequenceArg::<RecordedBuffer>::new();
            for &(desc_idx, writable) in active_bufs {
                let (handle, elem, len) = &buffers[desc_idx];
                // SAFETY: caller guarantees `handle` covers `*len` elements of `*elem`.
                let arg = unsafe { BufferArg::from_raw_parts(handle.clone(), *len) };
                seq.push((arg, *elem, writable));
            }
            let spec = Arc::new(build_program_spec(
                &body.semantic,
                is_held,
                lane_count,
                buf_aligns,
                runtime_scalars,
            ));
            captured = Some((Arc::clone(&spec), is_held));
            let runtime_seq: SequenceArg<i64> = runtime_scalars.iter().copied().collect();
            RecordedProgramArgLaunch::new(seq, runtime_seq, spec)
        })
    };
    let launcher = if static_sizes {
        cubecl::with_static_sizes(run_prepare)
    } else {
        run_prepare()
    }
    .map_err(|e| format!("{e}"))?;

    let (program_spec, is_held) =
        captured.ok_or_else(|| "composed prepare did not capture ProgramSpec".to_string())?;
    let active_raw = if is_held {
        &body.held_buffers
    } else {
        &body.streaming_buffers
    };
    let active_buffers: Vec<(usize, ElemType, bool)> = active_raw
        .iter()
        .map(|&(desc_idx, writable)| (desc_idx, body.declared_elems[desc_idx], writable))
        .collect();
    let required_buf_aligns =
        required_buf_aligns(&body.semantic, &program_spec, active_raw, is_held);
    let index_scalar_values: Vec<(usize, i64)> = body
        .semantic
        .index_scalar_slots
        .iter()
        .filter_map(|&slot| runtime_scalars.get(slot).map(|&v| (slot, v)))
        .collect();

    Ok(PreparedComposedReduce {
        launcher,
        semantic: Arc::clone(&body.semantic),
        program_spec,
        active_buffers,
        required_buf_aligns,
        min_buffer_lens,
        index_scalar_values,
        static_sizes,
        expected_rows,
        expected_reduced_extent,
        is_held,
    })
}
