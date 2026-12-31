//! Bridged CubeK matmul and fused-epilogue sink selection, preparation, and
//! warm compiled dispatch on shared [`CompiledComposeLaunch`] +
//! [`TileTensorTemplate`].

use crate::device::Bridged;
use crate::ffi::ptr_align;
use crate::fusion::{
    CoordMapping, RecordedBuffer, RecordedWriteDestination, RecordedWriteOperand, ReplayWriteSpec,
};
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::Dimension;
use cubecl::tile::launch::{StoredTileOperand, TileTensorTemplate, TmaStored};
use cubecl::zspace::{Shape, Strides, metadata::Metadata};
use cubecl_stage0::replay;
use cubek_compose::{
    CompiledComposeLaunch, CompiledHypercubeArgs, CostModelCoefficients, HardwareRates,
    HypercubeMergeArgs, KernelOperandsLaunch, LaunchOperands, PreparedLaunch,
    PreparedTileDestination, TimePredictor,
};
use cubek_matmul::Matmul;
use cubek_matmul::elements::MatmulElements;
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_matmul::kernels::{
    MatmulBatching, MatmulCandidate, MatmulKey, MatmulPrepared, MatmulRace, MatmulReading,
    MatmulRoutineProblem, MatmulTensors, MatmulWorkspace, MatmulWorkspaceBytes, OperandKey,
    OperandKind, OperandLayout,
};
use cubek_microkernel::matmul::{MatmulDestination, MatmulRowsKind};
use cubek_std::Hardware;
use cubek_std::layout::{ColumnRoles, is_nonoverlapping};
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::scope::Scope;
use cubek_std::tune_key::LineAlignment;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Arc;

type Error = Box<dyn std::error::Error>;
type WorkspaceHandles = (Handle, (u64, u64), Handle, (u64, u64));
type RadixDigit = (i64, i64, i64);

/// Analytical candidate metadata returned to Python by `bridge_matmul_candidates`.
#[derive(Clone, Debug)]
pub struct MatmulCandidateInfo {
    pub name: String,
    pub predicted_ns: f64,
    pub requires_workspace: bool,
    pub partials_bytes: u64,
    pub arrivals_bytes: u64,
    pub supports_sink: bool,
    pub scope: String,
    pub rows_kind: String,
}

impl MatmulCandidateInfo {
    pub fn to_json_value(&self) -> Value {
        json!({
            "name": self.name,
            "predicted_ns": self.predicted_ns,
            "requires_workspace": self.requires_workspace,
            "partials_bytes": self.partials_bytes,
            "arrivals_bytes": self.arrivals_bytes,
            "supports_sink": self.supports_sink,
            "scope": self.scope,
            "rows_kind": self.rows_kind,
        })
    }
}

pub(crate) fn default_coefficients() -> CostModelCoefficients {
    CostModelCoefficients {
        unit_single_stage_overlap_ratio: 0.3,
        unit_multi_stage_overlap_ratio: 0.9,
        unit_decoded_overlap_ratio: 0.3,
        engine_overlap_ratio: 1.0,
    }
}

/// Architecture-neutral relative hardware throughput rates derived from
/// `hw.properties.hardware` for `TimePredictor` ranking.
pub fn hardware_rates_for(hw: &Hardware, lhs_elem: ElemType, reading_tf32: bool) -> HardwareRates {
    let sm_count = hw
        .properties
        .hardware
        .num_streaming_multiprocessors
        .unwrap_or(68)
        .max(1) as f64;
    let scale = sm_count / 68.0;
    let vector_ops = 29.8e12 * scale;
    let matrix_ops = match lhs_elem {
        ElemType::Float(FloatKind::BF16 | FloatKind::F16) => vector_ops * 4.0,
        ElemType::Float(FloatKind::F32) if reading_tf32 => vector_ops * 2.0,
        _ => vector_ops,
    };
    let mem_bw = 760.0e9 * scale;
    HardwareRates {
        vector_ops_per_s: Some(vector_ops),
        packed_dot_ops_per_s: Some(vector_ops * 2.0),
        matrix_ops_per_s: Some(matrix_ops),
        memory_bytes_per_s: Some(mem_bw),
        shared_memory_bytes_per_s: Some(14.0e12 * scale),
    }
}

/// Verifies that a 2D or 3D matmul operand has non-overlapping addressable
/// strides without requiring an implicit copy (`make_addressable`).
///
/// For 3D `[B, D0, D1]` operands, stride `0` on the batch axis (`dim 0`) is
/// allowed because `cubek-matmul` natively broadcasts shared-batch operands
/// (`MatmulBatching::Shared`) with zero copies; non-injective or stride-0
/// matrix axes (`M`/`N`/`K`) are rejected so CUDA graph capture never triggers
/// hidden contiguous materialization inside CubeCL.
pub fn check_capture_safe_operand_layout(
    name: &str,
    shape: &[usize],
    strides: &[usize],
) -> Result<(), String> {
    if shape.len() != strides.len() || (shape.len() != 2 && shape.len() != 3) {
        return Err(format!(
            "{name}: expected 2D or 3D shape/strides, got rank {}/{}",
            shape.len(),
            strides.len()
        ));
    }
    if shape.contains(&0) {
        return Ok(());
    }
    let rank = shape.len();
    let mat_shape = &shape[rank - 2..];
    let mat_strides = &strides[rank - 2..];
    // Reject stride-0 broadcast along non-unit matrix axes (M/N/K).
    for (ax, (&dim, &st)) in mat_shape.iter().zip(mat_strides.iter()).enumerate() {
        if dim > 1 && st == 0 {
            return Err(format!(
                "{name}: stride-0 broadcast along matrix axis {ax} (shape={shape:?}, strides={strides:?}) requires caller materialization"
            ));
        }
    }
    // Check 2D matrix slice is non-overlapping (or 3D non-broadcast batch is non-overlapping).
    let check_nonoverlap = if rank == 3 && shape[0] > 1 && strides[0] == 0 {
        is_nonoverlapping(mat_shape, mat_strides)
    } else {
        is_nonoverlapping(shape, strides)
    };
    if !check_nonoverlap {
        return Err(format!(
            "{name}: overlapping strides (shape={shape:?}, strides={strides:?}) require caller materialization"
        ));
    }
    // CubeK's tiled/plain operand views require at least one contiguous (stride-1)
    // matrix axis (row-major or column-major) when non-unit.
    let (r, c) = (mat_shape[0], mat_shape[1]);
    let (sr, sc) = (mat_strides[0], mat_strides[1]);
    let row_major = (c <= 1 || sc == 1) && (r <= 1 || sr >= c);
    let col_major = (r <= 1 || sr == 1) && (c <= 1 || sc >= r);
    if !row_major && !col_major {
        return Err(format!(
            "{name}: neither row-major nor column-major matrix strides (shape={shape:?}, strides={strides:?})"
        ));
    }
    Ok(())
}

fn infer_operand_layout(
    shape: &[usize],
    strides: &[usize],
    row_dim: Dimension,
    col_dim: Dimension,
) -> OperandLayout {
    let rank = shape.len();
    let (r, c) = (shape[rank - 2], shape[rank - 1]);
    let (sr, sc) = (strides[rank - 2], strides[rank - 1]);
    if (c > 1 && sc == 1) || (c <= 1 && r <= 1) || (c <= 1 && sr >= 1) {
        OperandLayout::Along(col_dim)
    } else if r > 1 && sr == 1 {
        OperandLayout::Along(row_dim)
    } else {
        OperandLayout::Along(col_dim)
    }
}

fn infer_batching(shape: &[usize], strides: &[usize]) -> MatmulBatching {
    if shape.len() == 3 && shape[0] > 1 && strides[0] > 0 {
        MatmulBatching::Batched
    } else {
        MatmulBatching::Shared
    }
}

fn line_alignment_for(shape: &[usize], strides: &[usize]) -> LineAlignment {
    let rank = shape.len();
    let (r, c) = (shape[rank - 2], shape[rank - 1]);
    let (sr, sc) = (strides[rank - 2], strides[rank - 1]);
    let (contiguous_extent, outer_stride) = if sc == 1 {
        (c, sr)
    } else if sr == 1 {
        (r, sc)
    } else {
        return LineAlignment::ONE;
    };
    let mut align_elems = contiguous_extent;
    if r > 1 && c > 1 {
        align_elems = gcd(align_elems, outer_stride);
    }
    if rank == 3 && shape[0] > 1 && strides[0] > 0 {
        align_elems = gcd(align_elems, strides[0]);
    }
    LineAlignment::within_extent_count(align_elems)
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

fn make_plain_tensor(
    handle: Handle,
    shape: &[usize],
    strides: &[usize],
    elem: ElemType,
) -> PlainTensor {
    // For 3D shared-batch broadcast (`shape[0] > 1, strides[0] == 0`), present
    // a `[1, D0, D1]` view to `PlainTensor` so `MatmulAdmitter` recognizes
    // `MatmulBatching::Shared` without attempting a contiguous copy.
    if shape.len() == 3 && shape[0] > 1 && strides[0] == 0 {
        let view_shape = vec![1usize, shape[1], shape[2]];
        let view_strides = vec![
            strides[1].saturating_mul(shape[1]).max(1),
            strides[1],
            strides[2],
        ];
        let meta = Metadata::new(Shape::from(view_shape), Strides::from(view_strides));
        return PlainTensor::from_handle(TensorHandle::from_metadata(handle, meta, elem));
    }
    let meta = Metadata::new(Shape::from(shape.to_vec()), Strides::from(strides.to_vec()));
    PlainTensor::from_handle(TensorHandle::from_metadata(handle, meta, elem))
}

/// Lists and ranks deduplicated legal CubeK matmul candidates purely on CPU
/// using the Checkpoint 1 resource-aware [`TimePredictor`] and diversity-aware
/// [`TimePredictor::shortlist_indices`].
#[allow(clippy::too_many_arguments)]
pub fn list_matmul_candidates(
    bridged: &Bridged,
    lhs_shape: &[usize],
    lhs_strides: &[usize],
    rhs_shape: &[usize],
    rhs_strides: &[usize],
    lhs_elem: ElemType,
    rhs_elem: ElemType,
    out_elem: ElemType,
    acc_elem: ElemType,
    reading_tf32: bool,
    has_sink: bool,
    budget: usize,
) -> Result<Vec<MatmulCandidateInfo>, String> {
    check_capture_safe_operand_layout("lhs", lhs_shape, lhs_strides)?;
    check_capture_safe_operand_layout("rhs", rhs_shape, rhs_strides)?;
    let rank = lhs_shape.len();
    if rhs_shape.len() != rank {
        return Err(format!(
            "lhs rank ({rank}) != rhs rank ({})",
            rhs_shape.len()
        ));
    }
    let m = lhs_shape[rank - 2];
    let k = lhs_shape[rank - 1];
    let k_rhs = rhs_shape[rank - 2];
    let n = rhs_shape[rank - 1];
    if k != k_rhs {
        return Err(format!(
            "contraction extent mismatch: lhs K={k}, rhs K={k_rhs}"
        ));
    }
    let batch = if rank == 3 {
        let bl = lhs_shape[0];
        let br = rhs_shape[0];
        if bl != br && bl != 1 && br != 1 {
            return Err(format!("incompatible batch extents: lhs={bl}, rhs={br}"));
        }
        bl.max(br)
    } else {
        1
    };
    if m == 0 || n == 0 || k == 0 || batch == 0 {
        return Ok(Vec::new());
    }
    let reading = if reading_tf32 {
        MatmulReading::RoundedTf32
    } else {
        MatmulReading::AsStored
    };
    let lhs_layout = infer_operand_layout(lhs_shape, lhs_strides, M, K);
    let rhs_layout = infer_operand_layout(rhs_shape, rhs_strides, K, N);
    let lhs_batching = if batch > 1 {
        infer_batching(lhs_shape, lhs_strides)
    } else {
        MatmulBatching::Shared
    };
    let rhs_batching = if batch > 1 {
        infer_batching(rhs_shape, rhs_strides)
    } else {
        MatmulBatching::Shared
    };
    let out_elem_eff = if has_sink { acc_elem } else { out_elem };
    let out_align = LineAlignment::within_extent_count(n);
    let key = MatmulKey {
        elements: MatmulElements {
            lhs: lhs_elem,
            rhs: rhs_elem,
            out: out_elem_eff,
        },
        m_count: m,
        n_count: n,
        k_count: k,
        batch_count: batch,
        lhs: OperandKey {
            kind: OperandKind::Float,
            layout: lhs_layout,
            batching: lhs_batching,
            roles: ColumnRoles::Single,
            line_alignment: line_alignment_for(lhs_shape, lhs_strides),
            start_alignment: Default::default(),
        },
        rhs: OperandKey {
            kind: OperandKind::Float,
            layout: rhs_layout,
            batching: rhs_batching,
            roles: ColumnRoles::Single,
            line_alignment: line_alignment_for(rhs_shape, rhs_strides),
            start_alignment: Default::default(),
        },
        out_layout: OperandLayout::Along(N),
        out_alignment: out_align,
        out_start_alignment: Default::default(),
        destination: if has_sink {
            MatmulDestination::Sink
        } else {
            MatmulDestination::Buffer
        },
        reading,
        has_workspace: true,
        index: None,
    };

    let race = MatmulRace::from_key(&bridged.hw, &key).unwrap_or(MatmulRace::ManyRows);
    let candidates: &[MatmulCandidate] = match race {
        MatmulRace::FewRows => &bridged.matmul_few_rows,
        _ => &bridged.matmul_many_rows,
    };
    let predictor = TimePredictor::new(default_coefficients());
    let rates = hardware_rates_for(&bridged.hw, lhs_elem, reading_tf32);

    let ws_upper = Matmul::workspace_bytes(&bridged.hw, &key);

    struct RankedCand {
        info: MatmulCandidateInfo,
        estimate: cubek_std::microkernel::KernelEstimate,
    }

    let mut seen_prepared: Vec<PreparedLaunch> = Vec::new();
    let mut ranked: Vec<RankedCand> = Vec::new();

    for cand in candidates {
        let Some(prep) = cand.prepare(&key) else {
            continue;
        };
        let pl = prep.prepared_launch().clone();
        if has_sink && !pl.supports_sink() {
            continue;
        }
        if seen_prepared.iter().any(|prev| prev.ptr_eq(&pl)) {
            continue;
        }
        let Some(est) = cand.estimate(&key) else {
            continue;
        };
        let Some(pred) = predictor.predict_with_hardware_and_rates(&bridged.hw, &est, &rates)
        else {
            continue;
        };
        seen_prepared.push(pl.clone());
        let requires_ws =
            cand.settings().uses_workspace() || pl.blueprint().scope() == Scope::Hypercube;
        let (partials_bytes, arrivals_bytes) = if requires_ws {
            if let Some(layout) = pl.workspace_layout() {
                let p = (layout.value_count as u64).saturating_mul(acc_elem.size() as u64);
                let a = (layout.arrival_count as u64).saturating_mul(size_of::<u32>() as u64);
                (p, a)
            } else if let Some(b) = ws_upper {
                (b.partials_bytes, b.arrivals_bytes)
            } else {
                (0, 0)
            }
        } else {
            (0, 0)
        };
        let scope_str = match pl.blueprint().scope() {
            Scope::Unit => "unit",
            Scope::UnitGroup(_) => "unit_group",
            Scope::Plane => "plane",
            Scope::Cube => "cube",
            Scope::PlaneGroup(_) => "plane_group",
            Scope::CubeGroup(_) => "cube_group",
            Scope::Hypercube => "hypercube",
        };
        let rows_str = match cand.settings().rows_kind() {
            MatmulRowsKind::Tiled => "tiled",
            MatmulRowsKind::Whole => "whole",
        };
        ranked.push(RankedCand {
            info: MatmulCandidateInfo {
                name: cand.name(),
                predicted_ns: pred.total_ns,
                requires_workspace: requires_ws,
                partials_bytes,
                arrivals_bytes,
                supports_sink: pl.supports_sink(),
                scope: scope_str.to_string(),
                rows_kind: rows_str.to_string(),
            },
            estimate: est,
        });
    }

    if ranked.is_empty() {
        return Ok(Vec::new());
    }
    let refs: Vec<(usize, f64, &cubek_std::microkernel::KernelEstimate)> = ranked
        .iter()
        .enumerate()
        .map(|(i, r)| (i, r.info.predicted_ns, &r.estimate))
        .collect();
    let cap = if budget == 0 { ranked.len() } else { budget };
    let picked = TimePredictor::shortlist_indices(&refs, cap);
    Ok(picked.into_iter().map(|i| ranked[i].info.clone()).collect())
}

// ===========================================================================
// Standalone PreparedMatmul on shared CompiledComposeLaunch
// ===========================================================================

enum StandaloneKernel {
    Tile {
        compiled: CompiledComposeLaunch<PreparedTileDestination, StoredTileOperand>,
        out_tmpl: TileTensorTemplate,
    },
    Tma {
        compiled: CompiledComposeLaunch<TmaStored, StoredTileOperand>,
        out_tmpl: TileTensorTemplate,
    },
}

/// Reusable compiled standalone CubeK matmul launcher over shared
/// [`CompiledComposeLaunch`] and [`TileTensorTemplate`].
pub struct PreparedMatmul {
    kernel: StandaloneKernel,
    lhs_tmpl: TileTensorTemplate,
    rhs_tmpl: TileTensorTemplate,
    slots_tmpl: Option<TileTensorTemplate>,
    arrival_count: usize,
    min_arrivals_bytes: u64,
    requires_workspace: bool,
    m: usize,
    n: usize,
    batch: usize,
}

impl PreparedMatmul {
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        client: &Client,
        hw: &Hardware,
        candidate: &MatmulCandidate,
        lhs_handle: Handle,
        lhs_mem: (u64, u64),
        lhs_shape: &[usize],
        lhs_strides: &[usize],
        rhs_handle: Handle,
        rhs_mem: (u64, u64),
        rhs_shape: &[usize],
        rhs_strides: &[usize],
        out_handle: Handle,
        out_mem: (u64, u64),
        out_shape: &[usize],
        out_strides: &[usize],
        lhs_elem: ElemType,
        rhs_elem: ElemType,
        out_elem: ElemType,
        reading_tf32: bool,
        workspace: Option<WorkspaceHandles>,
    ) -> Result<Self, String> {
        check_capture_safe_operand_layout("lhs", lhs_shape, lhs_strides)?;
        check_capture_safe_operand_layout("rhs", rhs_shape, rhs_strides)?;
        check_capture_safe_operand_layout("out", out_shape, out_strides)?;
        if ranges_overlap(out_mem, lhs_mem) || ranges_overlap(out_mem, rhs_mem) {
            return Err("matmul output buffer aliases an input buffer".into());
        }
        if let Some((_, ws_p_mem, _, ws_a_mem)) = &workspace {
            validate_workspace_memory(*ws_p_mem, *ws_a_mem, &[lhs_mem, rhs_mem, out_mem])?;
        }
        let rank = out_shape.len();
        let m = out_shape[rank - 2];
        let n = out_shape[rank - 1];
        let batch = if rank == 3 { out_shape[0] } else { 1 };

        let lhs_plain = make_plain_tensor(lhs_handle, lhs_shape, lhs_strides, lhs_elem);
        let rhs_plain = make_plain_tensor(rhs_handle, rhs_shape, rhs_strides, rhs_elem);
        let out_plain = make_plain_tensor(out_handle, out_shape, out_strides, out_elem);

        let rows_kind = candidate.settings().rows_kind();
        let mut tensors = MatmulTensors::writing_into(
            client,
            StoredTensor::plain(lhs_plain),
            StoredTensor::plain(rhs_plain),
            out_plain,
            rows_kind,
        )
        .map_err(|e| format!("matmul admit: {e}"))?;
        if reading_tf32 {
            tensors = tensors.with_reading(MatmulReading::RoundedTf32);
        }
        if let Some((partials, _, arrivals, _)) = workspace {
            tensors = tensors.with_workspace(MatmulWorkspace { partials, arrivals });
        }

        let problem: MatmulRoutineProblem = tensors.problem();
        let mp = MatmulPrepared::prepare(hw, &problem, candidate.settings())
            .map_err(|e| format!("matmul prepare {}: {e}", candidate.name()))?;
        let pl = mp.prepared_launch();
        let meta = pl
            .contract_meta()
            .ok_or_else(|| "prepared matmul missing contract_meta".to_string())?;
        let elements = meta.kernel_elements;
        let output_width_count = pl.width();
        let is_hypercube = pl.blueprint().scope() == Scope::Hypercube;

        if pl.uses_tma_store() {
            if is_hypercube {
                return Err("TMA store with hypercube scope is not supported".into());
            }
            let binding = tensors
                .bind_tma_output_prepared(pl)
                .map_err(|e| format!("matmul bind_tma: {e}"))?;
            let lhs_tmpl = TileTensorTemplate::from_launch(&binding.lhs);
            let rhs_tmpl = TileTensorTemplate::from_launch(&binding.rhs);
            let out_tmpl = TileTensorTemplate::from_launch(&binding.out);
            let partitioning = binding.launcher.partitioning_arg();
            let compiled = CompiledComposeLaunch::<TmaStored, StoredTileOperand>::prepare(
                client,
                pl,
                binding.launcher,
                LaunchOperands {
                    partitioning,
                    operands: KernelOperandsLaunch::two_inputs(binding.lhs, binding.rhs),
                    elements,
                    output_width_count,
                },
                None,
                binding.out,
                HypercubeMergeArgs::empty(),
            )
            .map_err(|e| format!("matmul compile TMA: {e}"))?;
            return Ok(Self {
                kernel: StandaloneKernel::Tma { compiled, out_tmpl },
                lhs_tmpl,
                rhs_tmpl,
                slots_tmpl: None,
                arrival_count: 0,
                min_arrivals_bytes: 0,
                requires_workspace: false,
                m,
                n,
                batch,
            });
        }

        let binding = tensors
            .bind_prepared(pl)
            .map_err(|e| format!("matmul bind: {e}"))?;
        let lhs_tmpl = TileTensorTemplate::from_launch(&binding.lhs);
        let rhs_tmpl = TileTensorTemplate::from_launch(&binding.rhs);
        let (out_tmpl, out_launch) = TileTensorTemplate::from_bound(binding.out, out_elem);

        let (merge_args, slots_tmpl, arrival_count, min_arrivals_bytes) = if is_hypercube {
            let merge = tensors
                .bind_last_arrival_prepared(pl, &binding.launcher)
                .map_err(|e| format!("matmul bind last-arrival: {e}"))?;
            let slots_launch = merge.slots.arg();
            let slots_t = TileTensorTemplate::from_launch(&slots_launch);
            let (arrivals_h, count) = merge.arrivals.into_raw();
            let min_bytes = (count as u64).saturating_mul(size_of::<u32>() as u64);
            // SAFETY: `ArrivalCounters` validated alignment and capacity on `arrivals_h`.
            let arrivals_arg = unsafe { BufferArg::from_raw_parts(arrivals_h, count) };
            (
                HypercubeMergeArgs {
                    aux_out0: None,
                    aux_out1: None,
                    raw_outputs: None,
                    slots: Some(slots_launch),
                    arrivals: Some(arrivals_arg),
                },
                Some(slots_t),
                count,
                min_bytes,
            )
        } else {
            (HypercubeMergeArgs::empty(), None, 0, 0)
        };

        let partitioning = binding.launcher.partitioning_arg();
        let compiled =
            CompiledComposeLaunch::<PreparedTileDestination, StoredTileOperand>::prepare(
                client,
                pl,
                binding.launcher,
                LaunchOperands {
                    partitioning,
                    operands: KernelOperandsLaunch::two_inputs(binding.lhs, binding.rhs),
                    elements,
                    output_width_count,
                },
                None,
                out_launch,
                merge_args,
            )
            .map_err(|e| format!("matmul compile: {e}"))?;

        Ok(Self {
            kernel: StandaloneKernel::Tile { compiled, out_tmpl },
            lhs_tmpl,
            rhs_tmpl,
            slots_tmpl,
            arrival_count,
            min_arrivals_bytes,
            requires_workspace: is_hypercube,
            m,
            n,
            batch,
        })
    }

    pub fn requires_workspace(&self) -> bool {
        self.requires_workspace
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        client: &Client,
        lhs_handle: Handle,
        lhs_mem: (u64, u64),
        rhs_handle: Handle,
        rhs_mem: (u64, u64),
        out_handle: Handle,
        out_mem: (u64, u64),
        workspace: Option<WorkspaceHandles>,
    ) -> Result<(), String> {
        if self.m == 0 || self.n == 0 || self.batch == 0 {
            return Ok(());
        }
        if ranges_overlap(out_mem, lhs_mem) || ranges_overlap(out_mem, rhs_mem) {
            return Err("matmul output buffer aliases an input buffer".into());
        }
        let lhs = self
            .lhs_tmpl
            .rebind_handle(lhs_handle)
            .map_err(|e| format!("matmul lhs rebind: {e}"))?;
        let rhs = self
            .rhs_tmpl
            .rebind_handle(rhs_handle)
            .map_err(|e| format!("matmul rhs rebind: {e}"))?;
        let merge = if let Some(slots_tmpl) = &self.slots_tmpl {
            let (partials_h, ws_p_mem, arrivals_h, ws_a_mem) =
                workspace.ok_or_else(|| "split-K matmul requires workspace handles".to_string())?;
            validate_workspace_memory(ws_p_mem, ws_a_mem, &[lhs_mem, rhs_mem, out_mem])?;
            let arrivals_bytes = ws_a_mem.1;
            if arrivals_bytes < self.min_arrivals_bytes {
                return Err(format!(
                    "matmul arrivals workspace {arrivals_bytes} < required {} bytes",
                    self.min_arrivals_bytes
                ));
            }
            if !arrivals_h.offset_start.unwrap_or(0).is_multiple_of(4) {
                return Err("matmul arrivals buffer offset is not 4-byte aligned".into());
            }
            let slots = slots_tmpl
                .rebind_handle(partials_h)
                .map_err(|e| format!("matmul partials rebind: {e}"))?;
            // SAFETY: caller supplies a pre-zeroed self-resetting u32 arrival counter buffer
            // covering at least `self.arrival_count` u32 entries.
            let arrivals = unsafe { BufferArg::from_raw_parts(arrivals_h, self.arrival_count) };
            CompiledHypercubeArgs::last_arrival(slots, arrivals)
        } else {
            CompiledHypercubeArgs::empty()
        };

        match &self.kernel {
            StandaloneKernel::Tile { compiled, out_tmpl } => {
                let out = out_tmpl
                    .rebind_handle(out_handle)
                    .map_err(|e| format!("matmul out rebind: {e}"))?;
                // SAFETY: all templates preserve the exact compiled ABI and validated spans/aligns.
                unsafe {
                    compiled.launch(
                        client,
                        KernelOperandsLaunch::two_inputs(lhs, rhs),
                        None,
                        out,
                        merge,
                    )
                }
                .map_err(|e| format!("matmul launch: {e}"))
            }
            StandaloneKernel::Tma { compiled, out_tmpl } => {
                let out = out_tmpl
                    .rebind_handle(out_handle)
                    .map_err(|e| format!("matmul TMA out rebind: {e}"))?;
                // SAFETY: all templates preserve the exact compiled ABI and validated spans/aligns.
                unsafe {
                    compiled.launch(
                        client,
                        KernelOperandsLaunch::two_inputs(lhs, rhs),
                        None,
                        out,
                        merge,
                    )
                }
                .map_err(|e| format!("matmul TMA launch: {e}"))
            }
        }
    }
}

// ===========================================================================
// Fused-Epilogue PreparedFusedMatmul on shared CompiledComposeLaunch +
// RecordedWriteDestination (with vectorized LDG/STG and alias safety)
// ===========================================================================

/// Validated epilogue descriptor for a matmul/conv fused sink.
#[derive(Clone, Debug)]
pub struct ParsedMatmulEpilogue {
    pub ops_json: String,
    pub input_id: String,
    pub total_buffers: usize,
    pub elems: Vec<ElemType>,
    /// Active `(desc_buf_idx, writable)` pairs referenced by `ops`.
    pub active_buffers: Vec<(usize, bool)>,
    /// Every `(desc_buf_idx, index_ast)` for `load` ops.
    pub loads: Vec<(usize, Value)>,
    /// Every `(desc_buf_idx, index_ast)` for `store` ops.
    pub stores: Vec<(usize, Value)>,
    pub bool_output: bool,
}

impl ParsedMatmulEpilogue {
    pub fn parse(descriptor_json: &str, input_id: &str) -> Result<Self, Error> {
        let desc: Value = serde_json::from_str(descriptor_json)?;
        // Reuse the descriptor validator's op/dtype checks on schema-3/epilogue descriptors.
        let buffers = desc["buffers"]
            .as_array()
            .ok_or("epilogue descriptor missing buffers")?;
        let total_buffers = buffers.len();
        let mut elems = Vec::with_capacity(total_buffers);
        for (i, b) in buffers.iter().enumerate() {
            let dtype = b["dtype"]
                .as_str()
                .ok_or_else(|| format!("epilogue buffer {i} missing dtype"))?;
            elems.push(replay::elem(dtype)?);
        }
        if desc["scalars"].as_array().is_some_and(|s| !s.is_empty()) {
            return Err("matmul epilogue: runtime scalars are not supported".into());
        }
        let ops = desc["ops"]
            .as_array()
            .ok_or("epilogue descriptor missing ops")?;
        for (i, op) in ops.iter().enumerate() {
            if !op.get("args").is_some_and(|v| v.is_array()) {
                return Err(format!("matmul epilogue: op {i} missing 'args' array").into());
            }
            if let Some(name) = op["op"].as_str()
                && matches!(
                    name,
                    "reduction"
                        | "reduction_component"
                        | "masked"
                        | "indirect"
                        | "rand"
                        | "randn"
                        | "randint64"
                        | "load_seed"
                        | "atomic_add"
                        | "scan"
                        | "sort"
                        | "bucketize"
                        | "scalar_value"
                )
            {
                return Err(format!("matmul epilogue: unsupported op {name:?}").into());
            }
        }
        // Collect referenced buffers in first-seen order and track loads/stores.
        let mut order: Vec<usize> = Vec::new();
        let mut writable: HashMap<usize, bool> = HashMap::new();
        let mut loads: Vec<(usize, Value)> = Vec::new();
        let mut stores: Vec<(usize, Value)> = Vec::new();
        for (i, op) in ops.iter().enumerate() {
            let op_name = op["op"].as_str().unwrap_or("");
            if matches!(op_name, "load" | "store") {
                let buf = op
                    .get("buffer")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize)
                    .ok_or_else(|| format!("epilogue op {i} ({op_name}) missing buffer index"))?;
                if buf >= total_buffers {
                    return Err(format!("epilogue op references out-of-range buffer {buf}").into());
                }
                let index = op
                    .get("index")
                    .ok_or_else(|| format!("epilogue op {i} ({op_name}) missing index"))?
                    .clone();
                let is_store = op_name == "store";
                let entry = writable.entry(buf).or_insert_with(|| {
                    order.push(buf);
                    false
                });
                *entry |= is_store;
                if is_store {
                    stores.push((buf, index));
                } else {
                    loads.push((buf, index));
                }
            } else if let Some(buf) = op
                .get("buffer")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
            {
                if buf >= total_buffers {
                    return Err(format!("epilogue op references out-of-range buffer {buf}").into());
                }
                writable.entry(buf).or_insert_with(|| {
                    order.push(buf);
                    false
                });
            }
        }
        let active_buffers: Vec<(usize, bool)> =
            order.into_iter().map(|b| (b, writable[&b])).collect();
        let ops_json = serde_json::to_string(ops)?;
        Ok(Self {
            ops_json,
            input_id: input_id.to_string(),
            total_buffers,
            elems,
            active_buffers,
            loads,
            stores,
            bool_output: false,
        })
    }
}

pub(crate) fn validate_workspace_memory(
    ws_p_mem: (u64, u64),
    ws_a_mem: (u64, u64),
    other_mems: &[(u64, u64)],
) -> Result<(), String> {
    if !ws_a_mem.0.is_multiple_of(4) {
        return Err(format!(
            "matmul arrivals workspace pointer {:#x} is not 4-byte aligned",
            ws_a_mem.0
        ));
    }
    if ranges_overlap(ws_p_mem, ws_a_mem) {
        return Err("matmul partials and arrivals workspaces overlap".into());
    }
    for (idx, &other) in other_mems.iter().enumerate() {
        if ranges_overlap(ws_p_mem, other) {
            return Err(format!(
                "matmul partials workspace aliases kernel buffer {idx}"
            ));
        }
        if ranges_overlap(ws_a_mem, other) {
            return Err(format!(
                "matmul arrivals workspace aliases kernel buffer {idx}"
            ));
        }
    }
    Ok(())
}

/// Evaluates a pure-constant integer expression in strict signed `i64`.
fn eval_const_i64(node: &Value) -> Result<i64, String> {
    let (lo, hi) = eval_index_range(node, 0)?;
    if lo != hi {
        return Err("expected constant integer expression".into());
    }
    Ok(lo)
}

fn eval_predicate_truth(node: &Value, numel: usize) -> Result<Option<bool>, String> {
    let obj = node
        .as_object()
        .ok_or_else(|| "epilogue index predicate must be a JSON object".to_string())?;
    let op = obj
        .get("op")
        .and_then(Value::as_str)
        .ok_or_else(|| "epilogue index predicate missing 'op'".to_string())?;
    if op == "bool_constant" {
        let v = obj
            .get("value")
            .and_then(Value::as_bool)
            .ok_or_else(|| "bool_constant missing boolean 'value'".to_string())?;
        return Ok(Some(v));
    }
    let args = obj
        .get("args")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("predicate op {op:?} missing 'args'"))?;
    match op {
        "lt" | "le" | "gt" | "ge" | "eq" | "ne" => {
            if args.len() != 2 {
                return Err(format!("comparison op {op:?} requires 2 args"));
            }
            let (a_lo, a_hi) = eval_index_range(&args[0], numel)?;
            let (b_lo, b_hi) = eval_index_range(&args[1], numel)?;
            let truth = match op {
                "lt" => {
                    if a_hi < b_lo {
                        Some(true)
                    } else if a_lo >= b_hi {
                        Some(false)
                    } else {
                        None
                    }
                }
                "le" => {
                    if a_hi <= b_lo {
                        Some(true)
                    } else if a_lo > b_hi {
                        Some(false)
                    } else {
                        None
                    }
                }
                "gt" => {
                    if a_lo > b_hi {
                        Some(true)
                    } else if a_hi <= b_lo {
                        Some(false)
                    } else {
                        None
                    }
                }
                "ge" => {
                    if a_lo >= b_hi {
                        Some(true)
                    } else if a_hi < b_lo {
                        Some(false)
                    } else {
                        None
                    }
                }
                "eq" => {
                    if a_lo == a_hi && b_lo == b_hi && a_lo == b_lo {
                        Some(true)
                    } else if a_hi < b_lo || b_hi < a_lo {
                        Some(false)
                    } else {
                        None
                    }
                }
                _ => {
                    if a_hi < b_lo || b_hi < a_lo {
                        Some(true)
                    } else if a_lo == a_hi && b_lo == b_hi && a_lo == b_lo {
                        Some(false)
                    } else {
                        None
                    }
                }
            };
            Ok(truth)
        }
        "not" => {
            if args.len() != 1 {
                return Err("predicate 'not' requires 1 arg".into());
            }
            Ok(eval_predicate_truth(&args[0], numel)?.map(|b| !b))
        }
        "and" | "or" => {
            if args.len() < 2 {
                return Err(format!("predicate {op:?} requires >= 2 args"));
            }
            let mut results = Vec::with_capacity(args.len());
            for a in args {
                results.push(eval_predicate_truth(a, numel)?);
            }
            if op == "and" {
                if results.contains(&Some(false)) {
                    Ok(Some(false))
                } else if results.iter().all(|r| *r == Some(true)) {
                    Ok(Some(true))
                } else {
                    Ok(None)
                }
            } else if results.contains(&Some(true)) {
                Ok(Some(true))
            } else if results.iter().all(|r| *r == Some(false)) {
                Ok(Some(false))
            } else {
                Ok(None)
            }
        }
        _ => Err(format!("unsupported epilogue index predicate op {op:?}")),
    }
}

/// Conservative exact integer range `(lo, hi)` (inclusive) for a direct index
/// AST over `linear in [0, numel)`, enforcing left-to-right signed `i64`
/// non-overflow (matching `cubecl_torch/runtime/validation.py::_index_range`).
fn eval_index_range(node: &Value, numel: usize) -> Result<(i64, i64), String> {
    let obj = node
        .as_object()
        .ok_or_else(|| "epilogue index AST must be a JSON object".to_string())?;
    let op = obj
        .get("op")
        .and_then(Value::as_str)
        .ok_or_else(|| "epilogue index AST missing 'op'".to_string())?;
    match op {
        "constant" => {
            let v = obj
                .get("value")
                .and_then(Value::as_i64)
                .ok_or_else(|| "epilogue index constant must be a signed int64".to_string())?;
            Ok((v, v))
        }
        "linear" => {
            if numel == 0 {
                return Err("linear index evaluated on empty domain".into());
            }
            let hi = i64::try_from(numel - 1)
                .map_err(|_| "epilogue linear extent exceeds signed int64".to_string())?;
            Ok((0, hi))
        }
        "add" => {
            let args = obj
                .get("args")
                .and_then(Value::as_array)
                .filter(|a| !a.is_empty())
                .ok_or_else(|| "index 'add' requires non-empty args".to_string())?;
            let (mut lo, mut hi) = eval_index_range(&args[0], numel)?;
            for a in &args[1..] {
                let (r_lo, r_hi) = eval_index_range(a, numel)?;
                lo = lo
                    .checked_add(r_lo)
                    .ok_or_else(|| "epilogue index add underflow/overflow".to_string())?;
                hi = hi
                    .checked_add(r_hi)
                    .ok_or_else(|| "epilogue index add overflow".to_string())?;
            }
            Ok((lo, hi))
        }
        "mul" => {
            let args = obj
                .get("args")
                .and_then(Value::as_array)
                .filter(|a| !a.is_empty())
                .ok_or_else(|| "index 'mul' requires non-empty args".to_string())?;
            let (mut lo, mut hi) = eval_index_range(&args[0], numel)?;
            for a in &args[1..] {
                let (r_lo, r_hi) = eval_index_range(a, numel)?;
                let cands = [
                    lo.checked_mul(r_lo),
                    lo.checked_mul(r_hi),
                    hi.checked_mul(r_lo),
                    hi.checked_mul(r_hi),
                ];
                let mut new_lo = i64::MAX;
                let mut new_hi = i64::MIN;
                for c in cands {
                    let v = c.ok_or_else(|| "epilogue index mul overflow".to_string())?;
                    new_lo = new_lo.min(v);
                    new_hi = new_hi.max(v);
                }
                lo = new_lo;
                hi = new_hi;
            }
            Ok((lo, hi))
        }
        "floor_div" | "mod" => {
            let args = obj
                .get("args")
                .and_then(Value::as_array)
                .filter(|a| a.len() == 2)
                .ok_or_else(|| format!("index {op:?} requires 2 args"))?;
            let rhs = eval_const_i64(&args[1])?;
            if rhs <= 0 {
                return Err(format!("index {op:?} requires positive constant divisor"));
            }
            let (l_lo, l_hi) = eval_index_range(&args[0], numel)?;
            if l_lo < 0 {
                return Err(format!("index {op:?} requires non-negative dividend"));
            }
            if op == "floor_div" {
                Ok((l_lo / rhs, l_hi / rhs))
            } else if l_hi < rhs {
                Ok((l_lo, l_hi))
            } else {
                Ok((0, rhs - 1))
            }
        }
        "max" | "min" => {
            let args = obj
                .get("args")
                .and_then(Value::as_array)
                .filter(|a| a.len() >= 2)
                .ok_or_else(|| format!("index {op:?} requires >= 2 args"))?;
            let mut ranges = Vec::with_capacity(args.len());
            for a in args {
                ranges.push(eval_index_range(a, numel)?);
            }
            if op == "max" {
                Ok((
                    ranges.iter().map(|r| r.0).max().unwrap(),
                    ranges.iter().map(|r| r.1).max().unwrap(),
                ))
            } else {
                Ok((
                    ranges.iter().map(|r| r.0).min().unwrap(),
                    ranges.iter().map(|r| r.1).min().unwrap(),
                ))
            }
        }
        "abs" => {
            let args = obj
                .get("args")
                .and_then(Value::as_array)
                .filter(|a| a.len() == 1)
                .ok_or_else(|| "index 'abs' requires 1 arg".to_string())?;
            let (lo, hi) = eval_index_range(&args[0], numel)?;
            if lo >= 0 {
                Ok((lo, hi))
            } else if hi <= 0 {
                let n_hi = hi
                    .checked_neg()
                    .ok_or_else(|| "epilogue index abs overflow".to_string())?;
                let n_lo = lo
                    .checked_neg()
                    .ok_or_else(|| "epilogue index abs overflow".to_string())?;
                Ok((n_hi, n_lo))
            } else {
                let n_lo = lo
                    .checked_neg()
                    .ok_or_else(|| "epilogue index abs overflow".to_string())?;
                Ok((0, n_lo.max(hi)))
            }
        }
        "where" => {
            let args = obj
                .get("args")
                .and_then(Value::as_array)
                .filter(|a| a.len() == 3)
                .ok_or_else(|| "index 'where' requires 3 args".to_string())?;
            let truth = eval_predicate_truth(&args[0], numel)?;
            let t_rng = eval_index_range(&args[1], numel)?;
            let e_rng = eval_index_range(&args[2], numel)?;
            match truth {
                Some(true) => Ok(t_rng),
                Some(false) => Ok(e_rng),
                None => Ok((t_rng.0.min(e_rng.0), t_rng.1.max(e_rng.1))),
            }
        }
        _ => Err(format!("unsupported epilogue index op {op:?}")),
    }
}

/// Extracts radix digits `(const_off, Vec<(div, mod_val, stride)>)` from a
/// direct linear index AST (matching `validation.py::_extract_radix_digits`).
fn extract_radix_digits(node: &Value, numel: i64) -> Option<(i64, Vec<RadixDigit>)> {
    let obj = node.as_object()?;
    let op = obj.get("op")?.as_str()?;
    if let Ok(c) = eval_const_i64(node) {
        return Some((c, Vec::new()));
    }
    match op {
        "linear" => {
            if numel < 1 {
                return None;
            }
            if numel == 1 {
                Some((0, Vec::new()))
            } else {
                Some((0, vec![(1, numel, 1)]))
            }
        }
        "add" => {
            let args = obj.get("args")?.as_array()?;
            if args.is_empty() {
                return None;
            }
            let mut off: i64 = 0;
            let mut digits = Vec::new();
            for a in args {
                let (po, pd) = extract_radix_digits(a, numel)?;
                off = off.checked_add(po)?;
                digits.extend(pd);
            }
            Some((off, digits))
        }
        "mul" => {
            let args = obj.get("args")?.as_array()?;
            if args.is_empty() {
                return None;
            }
            let mut scale: i64 = 1;
            let mut var_args = Vec::new();
            for a in args {
                if let Ok(c) = eval_const_i64(a) {
                    scale = scale.checked_mul(c)?;
                } else {
                    var_args.push(a);
                }
            }
            if scale <= 0 || var_args.len() != 1 {
                return None;
            }
            let (po, pd) = extract_radix_digits(var_args[0], numel)?;
            let scaled_off = scale.checked_mul(po)?;
            let mut scaled_digits = Vec::with_capacity(pd.len());
            for (d, m, st) in pd {
                let sst = scale.checked_mul(st)?;
                if sst <= 0 {
                    return None;
                }
                scaled_digits.push((d, m, sst));
            }
            Some((scaled_off, scaled_digits))
        }
        "floor_div" => {
            let args = obj.get("args")?.as_array()?;
            if args.len() != 2 {
                return None;
            }
            let d = eval_const_i64(&args[1]).ok()?;
            if d <= 0 || numel < 1 {
                return None;
            }
            let lhs = args[0].as_object()?;
            match lhs.get("op")?.as_str()? {
                "linear" => {
                    if numel == 1 {
                        return Some((0, Vec::new()));
                    }
                    if numel % d != 0 {
                        return None;
                    }
                    Some((0, vec![(d, numel / d, 1)]))
                }
                "mod" => {
                    let margs = lhs.get("args")?.as_array()?;
                    if margs.len() != 2
                        || margs[0].get("op").and_then(Value::as_str) != Some("linear")
                    {
                        return None;
                    }
                    let m = eval_const_i64(&margs[1]).ok()?;
                    if m <= 0 || m % d != 0 || numel % d != 0 {
                        return None;
                    }
                    Some((0, vec![(d, (m / d).min(numel / d), 1)]))
                }
                _ => None,
            }
        }
        "mod" => {
            let args = obj.get("args")?.as_array()?;
            if args.len() != 2 {
                return None;
            }
            let m = eval_const_i64(&args[1]).ok()?;
            if m <= 0 || numel < 1 {
                return None;
            }
            let lhs = args[0].as_object()?;
            match lhs.get("op")?.as_str()? {
                "linear" => Some((0, vec![(1, m.min(numel), 1)])),
                "floor_div" => {
                    let dargs = lhs.get("args")?.as_array()?;
                    if dargs.len() != 2
                        || dargs[0].get("op").and_then(Value::as_str) != Some("linear")
                    {
                        return None;
                    }
                    let d = eval_const_i64(&dargs[1]).ok()?;
                    if d <= 0 {
                        return None;
                    }
                    if numel == 1 {
                        return Some((0, Vec::new()));
                    }
                    if numel % d != 0 {
                        return None;
                    }
                    Some((0, vec![(d, m.min(numel / d), 1)]))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// Proves a store index AST is bijective (injective across all `linear in [0, numel)`)
/// and strictly confined inside `[0, buf_elems)` with no `i64` overflow.
fn prove_injective_store(
    node: &Value,
    numel: usize,
    buf_elems: i64,
    buf_idx: usize,
) -> Result<(), String> {
    if numel == 0 {
        return Ok(());
    }
    let numel_i64 = i64::try_from(numel)
        .map_err(|_| format!("epilogue buffer {buf_idx}: numel exceeds signed int64"))?;
    let (lo, hi) = eval_index_range(node, numel)?;
    if lo < 0 || hi >= buf_elems {
        return Err(format!(
            "epilogue buffer {buf_idx} store index range [{lo}, {hi}] out of bounds [0, {buf_elems})"
        ));
    }
    let (const_off, digits) = extract_radix_digits(node, numel_i64).ok_or_else(|| {
        format!("epilogue buffer {buf_idx} store index is not provably injective")
    })?;
    if const_off < 0 {
        return Err(format!(
            "epilogue buffer {buf_idx} store has negative constant offset {const_off}"
        ));
    }
    // 1. Prove exact radix coverage of `linear in [0, numel)`.
    let mut active: Vec<(i64, i64, i64)> = digits.into_iter().filter(|d| d.1 > 1).collect();
    active.sort_by_key(|d| d.0);
    let mut next_div: i64 = 1;
    for &(div, mod_val, _) in &active {
        if div != next_div {
            return Err(format!(
                "epilogue buffer {buf_idx} store index is not injective across linear domain [0, {numel})"
            ));
        }
        next_div = next_div
            .checked_mul(mod_val)
            .ok_or_else(|| format!("epilogue buffer {buf_idx} store radix product overflow"))?;
    }
    if next_div != numel_i64 {
        return Err(format!(
            "epilogue buffer {buf_idx} store index covers {next_div} elements, expected {numel} (non-injective)"
        ));
    }
    // 2. Prove strictly nested positive strides (no inter-digit collisions).
    active.sort_by_key(|d| d.2);
    let mut span: i64 = 0;
    for &(_, mod_val, st) in &active {
        if st <= 0 || span >= st {
            return Err(format!(
                "epilogue buffer {buf_idx} store index has colliding/non-injective strides"
            ));
        }
        let step = (mod_val - 1)
            .checked_mul(st)
            .ok_or_else(|| format!("epilogue buffer {buf_idx} store stride span overflow"))?;
        span = span
            .checked_add(step)
            .ok_or_else(|| format!("epilogue buffer {buf_idx} store span overflow"))?;
    }
    let max_off = const_off
        .checked_add(span)
        .ok_or_else(|| format!("epilogue buffer {buf_idx} store max offset overflow"))?;
    if max_off >= buf_elems {
        return Err(format!(
            "epilogue buffer {buf_idx} store max offset {max_off} >= buffer elements {buf_elems}"
        ));
    }
    Ok(())
}

/// Validates address confinement for every load/store, injectivity for every
/// store, and index equality for every read/write sharing an aliased buffer.
fn validate_epilogue_accesses(
    parsed: &ParsedMatmulEpilogue,
    numel: usize,
    epilogue_mem: &[(u64, u64)],
) -> Result<(), String> {
    if numel == 0 {
        return Ok(());
    }
    // 1. Prove every load is confined to `[0, buf_elems)` without `i64` overflow.
    for (buf_idx, idx_ast) in &parsed.loads {
        let (_, bytes) = epilogue_mem[*buf_idx];
        let elem_bytes = parsed.elems[*buf_idx].size() as u64;
        let buf_elems = i64::try_from(bytes / elem_bytes)
            .map_err(|_| format!("epilogue buffer {buf_idx} element count exceeds int64"))?;
        let (lo, hi) = eval_index_range(idx_ast, numel)?;
        if lo < 0 || hi >= buf_elems {
            return Err(format!(
                "epilogue buffer {buf_idx} load index range [{lo}, {hi}] out of bounds [0, {buf_elems})"
            ));
        }
    }
    // 2. Prove every store is injective and confined to `[0, buf_elems)`.
    for (buf_idx, idx_ast) in &parsed.stores {
        let (_, bytes) = epilogue_mem[*buf_idx];
        let elem_bytes = parsed.elems[*buf_idx].size() as u64;
        let buf_elems = i64::try_from(bytes / elem_bytes)
            .map_err(|_| format!("epilogue buffer {buf_idx} element count exceeds int64"))?;
        prove_injective_store(idx_ast, numel, buf_elems, *buf_idx)?;
    }
    // 3. For every writable memory region (exact `(ptr, bytes)` alias group —
    //    partial overlap with any writer is already refused by `build_epilogue_plan`),
    //    require every store AND every load targeting that memory to use the exact
    //    same index expression (preventing cross-coordinate read-write or multi-store races).
    let mut group_store_idx: HashMap<(u64, u64), &Value> = HashMap::new();
    for (buf_idx, idx_ast) in &parsed.stores {
        let mem = epilogue_mem[*buf_idx];
        match group_store_idx.get(&mem) {
            None => {
                group_store_idx.insert(mem, idx_ast);
            }
            Some(prev) if *prev != idx_ast => {
                return Err(format!(
                    "epilogue buffer {buf_idx} has multiple stores with distinct index expressions"
                ));
            }
            Some(_) => {}
        }
    }
    for (buf_idx, idx_ast) in &parsed.loads {
        let mem = epilogue_mem[*buf_idx];
        if let Some(store_idx) = group_store_idx.get(&mem)
            && *store_idx != idx_ast
        {
            return Err(format!(
                "aliased read/write epilogue buffer {buf_idx} load index does not match store index"
            ));
        }
    }
    Ok(())
}

/// Alias + writability plan for one active epilogue buffer binding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EpilogueBindingSlot {
    pub(crate) desc_idx: usize,
    pub(crate) elem: ElemType,
    pub(crate) writable: bool,
    /// `Some(pos)` when this slot aliases an earlier kernel buffer position
    /// (`2+` = earlier non-alias epilogue binding).
    pub(crate) alias_pos: Option<usize>,
    /// Minimum required byte span for warm launch validation.
    pub(crate) min_bytes: u64,
    /// Minimum required pointer alignment in bytes (1..=16) frozen into
    /// `ReplayWriteSpec::buffer_aligns`.
    pub(crate) required_align: usize,
}

pub(crate) fn build_epilogue_plan(
    parsed: &ParsedMatmulEpilogue,
    numel: usize,
    lhs_mem: (u64, u64),
    rhs_mem: (u64, u64),
    epilogue_mem: &[(u64, u64)],
) -> Result<(Vec<EpilogueBindingSlot>, Vec<usize>), String> {
    if epilogue_mem.len() != parsed.total_buffers {
        return Err(format!(
            "epilogue received {} buffers, expected {}",
            epilogue_mem.len(),
            parsed.total_buffers
        ));
    }
    // Check if any writable active buffer shares memory with lhs/rhs (data race).
    for &(desc_idx, is_w) in &parsed.active_buffers {
        let mem = epilogue_mem[desc_idx];
        if is_w && (ranges_overlap(mem, lhs_mem) || ranges_overlap(mem, rhs_mem)) {
            return Err(format!(
                "writable epilogue buffer {desc_idx} aliases matmul input lhs/rhs"
            ));
        }
    }
    // Pre-pass: if multiple active buffers point to the exact same `(ptr, bytes)`
    // and any of them is writable, mark the base binding writable (`ReadWrite`)
    // so CUDA never emits a `const` pointer for an in-place aliased residual.
    let mut mem_writable: HashMap<(u64, u64), bool> = HashMap::new();
    for &(desc_idx, is_w) in &parsed.active_buffers {
        let entry = mem_writable.entry(epilogue_mem[desc_idx]).or_insert(false);
        *entry |= is_w;
    }

    // Only alias epilogue bindings against earlier epilogue bindings (positions >= 2)
    // that share the exact `(ptr, bytes, elem)`. Read-only epilogue buffers sharing
    // memory with `lhs`/`rhs` (positions 0/1) MUST NOT use `BufferArg::alias(0|1)`
    // because `lhs`/`rhs` are vectorized `TileTensor` bindings (`line_size > 1`),
    // whereas `RecordedBuffer` is scalar (`line_size == 1`); reading immutable memory
    // through distinct `const __restrict__` pointers is well-defined in CUDA C++.
    let mut seen: HashMap<((u64, u64), ElemType), usize> = HashMap::new();
    let mut seen_mem: Vec<((u64, u64), bool)> = Vec::new();
    let mut next_binding_pos: usize = 2;

    let mut slots = Vec::with_capacity(parsed.active_buffers.len());
    let mut buffer_aligns = vec![1usize; parsed.total_buffers];

    for &(desc_idx, is_w) in &parsed.active_buffers {
        let (ptr, bytes) = epilogue_mem[desc_idx];
        let elem = parsed.elems[desc_idx];
        let elem_bytes = elem.size() as u64;
        if bytes % elem_bytes != 0 {
            return Err(format!(
                "epilogue buffer {desc_idx} byte length {bytes} is not a multiple of element size {elem_bytes}"
            ));
        }
        let align = ptr_align(ptr).min(16);
        buffer_aligns[desc_idx] = align;

        let alias_pos = if let Some(&pos) = seen.get(&((ptr, bytes), elem)) {
            Some(pos)
        } else {
            // Reject partial or cross-dtype overlap with any already-registered
            // epilogue buffer when either side writes.
            let eff_w = mem_writable.get(&(ptr, bytes)).copied().unwrap_or(is_w);
            for &(other_mem, other_w) in &seen_mem {
                if (eff_w || other_w) && ranges_overlap((ptr, bytes), other_mem) {
                    return Err(format!(
                        "epilogue buffer {desc_idx} partially overlaps another kernel buffer"
                    ));
                }
            }
            let pos = next_binding_pos;
            next_binding_pos += 1;
            seen.insert(((ptr, bytes), elem), pos);
            seen_mem.push(((ptr, bytes), eff_w));
            None
        };

        let eff_writable = if alias_pos.is_some() {
            is_w
        } else {
            mem_writable.get(&(ptr, bytes)).copied().unwrap_or(is_w)
        };
        slots.push(EpilogueBindingSlot {
            desc_idx,
            elem,
            writable: eff_writable,
            alias_pos,
            min_bytes: bytes,
            required_align: align,
        });
    }

    validate_epilogue_accesses(parsed, numel, epilogue_mem)?;

    Ok((slots, buffer_aligns))
}

pub(crate) fn ranges_overlap((p0, s0): (u64, u64), (p1, s1): (u64, u64)) -> bool {
    if s0 == 0 || s1 == 0 {
        return false;
    }
    let e0 = p0.saturating_add(s0);
    let e1 = p1.saturating_add(s1);
    p0 < e1 && p1 < e0
}

pub(crate) fn build_epilogue_seq_arg(
    slots: &[EpilogueBindingSlot],
    handles: &[Handle],
    mem: &[(u64, u64)],
) -> Result<SequenceArg<RecordedBuffer>, String> {
    let mut seq = SequenceArg::<RecordedBuffer>::new();
    for slot in slots {
        let (ptr, bytes) = mem[slot.desc_idx];
        if bytes < slot.min_bytes {
            return Err(format!(
                "epilogue buffer {} byte span {bytes} < prepared minimum {}",
                slot.desc_idx, slot.min_bytes
            ));
        }
        let elem_bytes = slot.elem.size() as u64;
        if bytes % elem_bytes != 0 {
            return Err(format!(
                "epilogue buffer {} byte span {bytes} not a multiple of element size {elem_bytes}",
                slot.desc_idx
            ));
        }
        if slot.required_align > 1 && ptr_align(ptr) < slot.required_align {
            return Err(format!(
                "epilogue buffer {} alignment {} < prepared alignment {}",
                slot.desc_idx,
                ptr_align(ptr),
                slot.required_align
            ));
        }
        let len = (bytes / elem_bytes) as usize;
        let arg = match slot.alias_pos {
            Some(pos) => BufferArg::alias(pos, len),
            // SAFETY: caller guarantees handle covers `bytes` bytes (`len` elements of `slot.elem`).
            None => unsafe { BufferArg::from_raw_parts(handles[slot.desc_idx].clone(), len) },
        };
        seq.push((arg, slot.elem, slot.writable));
    }
    Ok(seq)
}

/// Reusable compiled fused-epilogue CubeK matmul launcher over shared
/// [`CompiledComposeLaunch<RecordedWriteDestination, StoredTileOperand>`].
pub struct PreparedFusedMatmul {
    compiled: CompiledComposeLaunch<RecordedWriteDestination, StoredTileOperand>,
    lhs_tmpl: TileTensorTemplate,
    rhs_tmpl: TileTensorTemplate,
    slots_tmpl: Option<TileTensorTemplate>,
    arrival_count: usize,
    min_arrivals_bytes: u64,
    requires_workspace: bool,
    write_spec: Arc<ReplayWriteSpec>,
    out_shape_u32: Vec<u32>,
    out_strides_u32: Vec<u32>,
    epilogue_slots: Vec<EpilogueBindingSlot>,
    total_epilogue_buffers: usize,
    m: usize,
    n: usize,
    batch: usize,
}

impl PreparedFusedMatmul {
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        client: &Client,
        hw: &Hardware,
        candidate: &MatmulCandidate,
        lhs_handle: Handle,
        lhs_mem: (u64, u64),
        lhs_shape: &[usize],
        lhs_strides: &[usize],
        rhs_handle: Handle,
        rhs_mem: (u64, u64),
        rhs_shape: &[usize],
        rhs_strides: &[usize],
        lhs_elem: ElemType,
        rhs_elem: ElemType,
        acc_elem: ElemType,
        reading_tf32: bool,
        parsed: &ParsedMatmulEpilogue,
        epilogue_handles: &[Handle],
        epilogue_mem: &[(u64, u64)],
        workspace: Option<WorkspaceHandles>,
    ) -> Result<Self, String> {
        check_capture_safe_operand_layout("lhs", lhs_shape, lhs_strides)?;
        check_capture_safe_operand_layout("rhs", rhs_shape, rhs_strides)?;
        let rank = lhs_shape.len();
        let m = lhs_shape[rank - 2];
        let n = rhs_shape[rank - 1];
        let batch = if rank == 3 {
            if lhs_shape[0] == 0 || rhs_shape[0] == 0 {
                0
            } else {
                lhs_shape[0].max(rhs_shape[0])
            }
        } else {
            1
        };
        let numel = batch
            .checked_mul(m)
            .and_then(|v| v.checked_mul(n))
            .ok_or_else(|| "fused matmul output numel overflow".to_string())?;

        let (epilogue_slots, buffer_aligns) =
            build_epilogue_plan(parsed, numel, lhs_mem, rhs_mem, epilogue_mem)?;
        if let Some((_, ws_p_mem, _, ws_a_mem)) = &workspace {
            let mut others = Vec::with_capacity(2 + epilogue_slots.len());
            others.push(lhs_mem);
            others.push(rhs_mem);
            for s in &epilogue_slots {
                others.push(epilogue_mem[s.desc_idx]);
            }
            validate_workspace_memory(*ws_p_mem, *ws_a_mem, &others)?;
        }
        let epilogue_seq = build_epilogue_seq_arg(&epilogue_slots, epilogue_handles, epilogue_mem)?;

        let lhs_plain = make_plain_tensor(lhs_handle, lhs_shape, lhs_strides, lhs_elem);
        let rhs_plain = make_plain_tensor(rhs_handle, rhs_shape, rhs_strides, rhs_elem);
        let rows_kind = candidate.settings().rows_kind();

        // Deliver `acc_elem` (e.g. f32) to `RecordedWriteDestination::serve::<E, V>` so
        // the recorded epilogue enforces exact Inductor `store_output` rounding boundaries.
        let mut tensors = MatmulTensors::sink_written_in(
            client,
            StoredTensor::plain(lhs_plain),
            StoredTensor::plain(rhs_plain),
            acc_elem,
            rows_kind,
        )
        .map_err(|e| format!("fused matmul admit sink: {e}"))?;
        if reading_tf32 {
            tensors = tensors.with_reading(MatmulReading::RoundedTf32);
        }
        if let Some((partials, _, arrivals, _)) = workspace {
            tensors = tensors.with_workspace(MatmulWorkspace { partials, arrivals });
        }

        let problem = tensors.problem();
        let mp = MatmulPrepared::prepare(hw, &problem, candidate.settings())
            .map_err(|e| format!("fused matmul prepare {}: {e}", candidate.name()))?;
        let pl = mp.prepared_launch();
        if !pl.supports_sink() {
            return Err(format!(
                "candidate {} does not support external sink fusion",
                candidate.name()
            ));
        }
        let meta = pl
            .contract_meta()
            .ok_or_else(|| "prepared fused matmul missing contract_meta".to_string())?;
        let elements = meta.kernel_elements;
        let output_width_count = pl.width();
        let is_hypercube = pl.blueprint().scope() == Scope::Hypercube;

        let binding = tensors
            .bind_prepared(pl)
            .map_err(|e| format!("fused matmul bind sink: {e}"))?;
        let lhs_tmpl = TileTensorTemplate::from_launch(&binding.lhs);
        let rhs_tmpl = TileTensorTemplate::from_launch(&binding.rhs);

        let unbound = binding.out;
        let out_shape_u32: Vec<u32> = unbound
            .geometry
            .shape()
            .iter()
            .map(|&e| u32::try_from(e).expect("output extent fits u32"))
            .collect();
        let out_strides_u32: Vec<u32> = unbound
            .geometry
            .strides()
            .iter()
            .map(|&s| u32::try_from(s).expect("output stride fits u32"))
            .collect();

        let (map_shape, map_strides, linear_axes) = if rank == 3 {
            (
                vec![batch, m, n],
                vec![m.saturating_mul(n), n, 1],
                vec![0, 1, 2],
            )
        } else {
            (vec![m, n], vec![n, 1], vec![0, 1])
        };
        let mapping = CoordMapping {
            shape: map_shape,
            strides: map_strides,
            linear_axes,
            scalar_axes: Vec::new(),
        };
        let buffer_slots: Vec<usize> = epilogue_slots.iter().map(|s| s.desc_idx).collect();
        let write_spec = Arc::new(ReplayWriteSpec {
            ops_json: parsed.ops_json.clone(),
            input_id: parsed.input_id.clone(),
            buffer_slots,
            total_buffers: parsed.total_buffers,
            mapping,
            vector_size: unbound.vector_value_count,
            spec: unbound.spec,
            bool_output: parsed.bool_output,
            buffer_aligns,
        });

        let dest_operand = RecordedWriteOperand::Prepared {
            buffers: epilogue_seq,
            shape: out_shape_u32.clone(),
            strides: out_strides_u32.clone(),
            rank: out_shape_u32.len(),
            replay: Arc::clone(&write_spec),
        };

        let (merge_args, slots_tmpl, arrival_count, min_arrivals_bytes) = if is_hypercube {
            let merge = tensors
                .bind_last_arrival_prepared(pl, &binding.launcher)
                .map_err(|e| format!("fused matmul bind last-arrival: {e}"))?;
            let slots_launch = merge.slots.arg();
            let slots_t = TileTensorTemplate::from_launch(&slots_launch);
            let (arrivals_h, count) = merge.arrivals.into_raw();
            let min_bytes = (count as u64).saturating_mul(size_of::<u32>() as u64);
            // SAFETY: `ArrivalCounters` validated alignment and capacity on `arrivals_h`.
            let arrivals_arg = unsafe { BufferArg::from_raw_parts(arrivals_h, count) };
            (
                HypercubeMergeArgs {
                    aux_out0: None,
                    aux_out1: None,
                    raw_outputs: None,
                    slots: Some(slots_launch),
                    arrivals: Some(arrivals_arg),
                },
                Some(slots_t),
                count,
                min_bytes,
            )
        } else {
            (HypercubeMergeArgs::empty(), None, 0, 0)
        };

        let partitioning = binding.launcher.partitioning_arg();
        let compiled =
            CompiledComposeLaunch::<RecordedWriteDestination, StoredTileOperand>::prepare(
                client,
                pl,
                binding.launcher,
                LaunchOperands {
                    partitioning,
                    operands: KernelOperandsLaunch::two_inputs(binding.lhs, binding.rhs),
                    elements,
                    output_width_count,
                },
                None,
                dest_operand,
                merge_args,
            )
            .map_err(|e| format!("fused matmul compile: {e}"))?;

        Ok(Self {
            compiled,
            lhs_tmpl,
            rhs_tmpl,
            slots_tmpl,
            arrival_count,
            min_arrivals_bytes,
            requires_workspace: is_hypercube,
            write_spec,
            out_shape_u32,
            out_strides_u32,
            epilogue_slots,
            total_epilogue_buffers: parsed.total_buffers,
            m,
            n,
            batch,
        })
    }

    pub fn requires_workspace(&self) -> bool {
        self.requires_workspace
    }

    pub fn total_epilogue_buffers(&self) -> usize {
        self.total_epilogue_buffers
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        client: &Client,
        lhs_handle: Handle,
        lhs_mem: (u64, u64),
        rhs_handle: Handle,
        rhs_mem: (u64, u64),
        epilogue_handles: &[Handle],
        epilogue_mem: &[(u64, u64)],
        workspace: Option<WorkspaceHandles>,
    ) -> Result<(), String> {
        if self.m == 0 || self.n == 0 || self.batch == 0 {
            return Ok(());
        }
        if epilogue_handles.len() != self.total_epilogue_buffers
            || epilogue_mem.len() != self.total_epilogue_buffers
        {
            return Err(format!(
                "fused matmul expected {} epilogue buffers, got {}",
                self.total_epilogue_buffers,
                epilogue_handles.len()
            ));
        }
        // Validate runtime alias topology matches the compiled alias ABI so
        // CUDA never sees unexpected pointer aliasing on `__restrict__` args.
        let mut binding_mem: Vec<(u64, u64)> = vec![lhs_mem, rhs_mem];
        for slot in &self.epilogue_slots {
            let mem = epilogue_mem[slot.desc_idx];
            match slot.alias_pos {
                Some(pos) => {
                    let expected = binding_mem[pos];
                    if mem != expected {
                        return Err(format!(
                            "fused matmul epilogue buffer {} expected to alias binding {pos}",
                            slot.desc_idx
                        ));
                    }
                }
                None => {
                    for (other_pos, &other_mem) in binding_mem.iter().enumerate() {
                        let other_writable = other_pos >= 2
                            && self.epilogue_slots.iter().any(|s| {
                                s.alias_pos.is_none()
                                    && s.writable
                                    && epilogue_mem[s.desc_idx] == other_mem
                            });
                        if (slot.writable || other_writable) && ranges_overlap(mem, other_mem) {
                            return Err(format!(
                                "fused matmul epilogue buffer {} unexpectedly aliases binding {other_pos}",
                                slot.desc_idx
                            ));
                        }
                    }
                    binding_mem.push(mem);
                }
            }
        }

        let lhs = self
            .lhs_tmpl
            .rebind_handle(lhs_handle)
            .map_err(|e| format!("fused matmul lhs rebind: {e}"))?;
        let rhs = self
            .rhs_tmpl
            .rebind_handle(rhs_handle)
            .map_err(|e| format!("fused matmul rhs rebind: {e}"))?;
        let epilogue_seq =
            build_epilogue_seq_arg(&self.epilogue_slots, epilogue_handles, epilogue_mem)?;
        let dest_operand = RecordedWriteOperand::Prepared {
            buffers: epilogue_seq,
            shape: self.out_shape_u32.clone(),
            strides: self.out_strides_u32.clone(),
            rank: self.out_shape_u32.len(),
            replay: Arc::clone(&self.write_spec),
        };

        let merge = if let Some(slots_tmpl) = &self.slots_tmpl {
            let (partials_h, ws_p_mem, arrivals_h, ws_a_mem) = workspace
                .ok_or_else(|| "split-K fused matmul requires workspace handles".to_string())?;
            validate_workspace_memory(ws_p_mem, ws_a_mem, &binding_mem)?;
            let arrivals_bytes = ws_a_mem.1;
            if arrivals_bytes < self.min_arrivals_bytes {
                return Err(format!(
                    "fused matmul arrivals workspace {arrivals_bytes} < required {} bytes",
                    self.min_arrivals_bytes
                ));
            }
            if !arrivals_h.offset_start.unwrap_or(0).is_multiple_of(4) {
                return Err("fused matmul arrivals buffer offset is not 4-byte aligned".into());
            }
            let slots = slots_tmpl
                .rebind_handle(partials_h)
                .map_err(|e| format!("fused matmul partials rebind: {e}"))?;
            // SAFETY: caller supplies a pre-zeroed self-resetting u32 arrival counter buffer.
            let arrivals = unsafe { BufferArg::from_raw_parts(arrivals_h, self.arrival_count) };
            CompiledHypercubeArgs::last_arrival(slots, arrivals)
        } else {
            CompiledHypercubeArgs::empty()
        };

        // SAFETY: all templates, alias topology, spans, and alignments were validated above.
        unsafe {
            self.compiled.launch(
                client,
                KernelOperandsLaunch::two_inputs(lhs, rhs),
                None,
                dest_operand,
                merge,
            )
        }
        .map_err(|e| format!("fused matmul launch: {e}"))
    }
}

/// Helper for computing workspace upper-bound bytes (used by unit tests / diagnostics).
#[allow(dead_code)]
pub fn workspace_bytes_for_problem(
    hw: &Hardware,
    problem: &MatmulRoutineProblem,
) -> Option<MatmulWorkspaceBytes> {
    Matmul::workspace_bytes_for_problem(hw, problem)
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn capture_safe_operand_layout_allows_batch_broadcast_rejects_matrix_stride0() {
        assert!(check_capture_safe_operand_layout("lhs", &[128, 64], &[64, 1]).is_ok());
        assert!(check_capture_safe_operand_layout("rhs_t", &[64, 128], &[1, 64]).is_ok());
        // 3D broadcast RHS (batch stride 0) is natively handled by MatmulBatching::Shared.
        assert!(
            check_capture_safe_operand_layout("rhs_bcast", &[8, 64, 128], &[0, 128, 1]).is_ok()
        );
        // Zero-extent shapes are accepted (short-circuited cleanly).
        assert!(check_capture_safe_operand_layout("empty", &[0, 64], &[64, 1]).is_ok());
        // Stride-0 along M/N/K requires caller materialization.
        assert!(check_capture_safe_operand_layout("bad_m", &[64, 128], &[0, 1]).is_err());
        assert!(check_capture_safe_operand_layout("bad_k", &[64, 128], &[1, 0]).is_err());
        // Non-contiguous general strides require caller materialization.
        assert!(check_capture_safe_operand_layout("bad_strided", &[64, 64], &[128, 2]).is_err());
    }

    #[test]
    fn epilogue_plan_aliases_inplace_residual_and_rejects_lhs_write_alias() {
        let desc = json!({
            "buffers": [
                {"dtype": "bfloat16"},
                {"dtype": "bfloat16"}
            ],
            "ops": [
                {"id": "r", "op": "load", "buffer": 0, "dtype": "bfloat16", "index": {"op": "linear"}, "args": []},
                {"id": "rf", "op": "cast", "dtype": "float32", "args": ["r"]},
                {"id": "s", "op": "add", "dtype": "float32", "args": ["acc", "rf"]},
                {"id": "o", "op": "cast", "dtype": "bfloat16", "args": ["s"]},
                {"op": "store", "buffer": 1, "dtype": "bfloat16", "index": {"op": "linear"}, "args": ["o"]}
            ]
        })
        .to_string();
        let parsed = ParsedMatmulEpilogue::parse(&desc, "acc").unwrap();
        // In-place residual: epilogue buf0 (read) and buf1 (write) share the same pointer.
        let (slots, aligns) = build_epilogue_plan(
            &parsed,
            2048,
            (0x1000, 4096),
            (0x2000, 4096),
            &[(0x3000, 4096), (0x3000, 4096)],
        )
        .unwrap();
        assert_eq!(slots.len(), 2);
        assert_eq!(slots[0].alias_pos, None);
        assert!(
            slots[0].writable,
            "base binding must be ReadWrite when aliased by store"
        );
        assert_eq!(slots[1].alias_pos, Some(2));
        assert_eq!(aligns, vec![16, 16]);

        // Self-aliased lhs == rhs with read-only epilogue referencing lhs:
        // read-only epilogue buffers must bind independently (not alias vectorized
        // TileTensor pos 0/1) so line_size stays scalar (`1`).
        let (sa_slots, _) = build_epilogue_plan(
            &parsed,
            2048,
            (0x1000, 4096),
            (0x1000, 4096),
            &[(0x1000, 4096), (0x3000, 4096)],
        )
        .unwrap();
        assert_eq!(sa_slots[0].alias_pos, None);
        assert_eq!(sa_slots[1].alias_pos, None);

        // Writing to lhs must be rejected cleanly.
        assert!(
            build_epilogue_plan(
                &parsed,
                2048,
                (0x1000, 4096),
                (0x2000, 4096),
                &[(0x3000, 4096), (0x1000, 4096)],
            )
            .is_err()
        );

        // Missing 'args' array must be rejected cleanly during parse.
        let bad_desc = json!({
            "buffers": [{"dtype": "bfloat16"}],
            "ops": [{"id": "r", "op": "load", "buffer": 0, "dtype": "bfloat16", "index": {"op": "linear"}}]
        })
        .to_string();
        assert!(ParsedMatmulEpilogue::parse(&bad_desc, "acc").is_err());
    }

    #[test]
    fn epilogue_plan_enforces_injective_confined_writes_and_aliased_reads() {
        // 1. Store to constant index 0 across numel > 1 must be refused (cross-coordinate race).
        let const0_desc = json!({
            "buffers": [{"dtype": "bfloat16"}],
            "ops": [
                {"id": "o", "op": "cast", "dtype": "bfloat16", "args": ["acc"]},
                {"op": "store", "buffer": 0, "dtype": "bfloat16", "index": {"op": "constant", "value": 0}, "args": ["o"]}
            ]
        })
        .to_string();
        let parsed_c0 = ParsedMatmulEpilogue::parse(&const0_desc, "acc").unwrap();
        assert!(
            build_epilogue_plan(
                &parsed_c0,
                64,
                (0x1000, 4096),
                (0x2000, 4096),
                &[(0x3000, 4096)]
            )
            .is_err()
        );

        // 2. Colliding modulo store (`linear % 16` for numel=64) must be refused.
        let mod_store_desc = json!({
            "buffers": [{"dtype": "bfloat16"}],
            "ops": [
                {"id": "o", "op": "cast", "dtype": "bfloat16", "args": ["acc"]},
                {"op": "store", "buffer": 0, "dtype": "bfloat16",
                 "index": {"op": "mod", "args": [{"op": "linear"}, {"op": "constant", "value": 16}]},
                 "args": ["o"]}
            ]
        })
        .to_string();
        let parsed_mod = ParsedMatmulEpilogue::parse(&mod_store_desc, "acc").unwrap();
        assert!(
            build_epilogue_plan(
                &parsed_mod,
                64,
                (0x1000, 4096),
                (0x2000, 4096),
                &[(0x3000, 4096)]
            )
            .is_err()
        );

        // 3. Undersized store or load buffer must be refused (address confinement).
        let lin_desc = json!({
            "buffers": [{"dtype": "bfloat16"}, {"dtype": "bfloat16"}],
            "ops": [
                {"id": "r", "op": "load", "buffer": 0, "dtype": "bfloat16", "index": {"op": "linear"}, "args": []},
                {"id": "rf", "op": "cast", "dtype": "float32", "args": ["r"]},
                {"id": "s", "op": "add", "dtype": "float32", "args": ["acc", "rf"]},
                {"id": "o", "op": "cast", "dtype": "bfloat16", "args": ["s"]},
                {"op": "store", "buffer": 1, "dtype": "bfloat16", "index": {"op": "linear"}, "args": ["o"]}
            ]
        })
        .to_string();
        let parsed_lin = ParsedMatmulEpilogue::parse(&lin_desc, "acc").unwrap();
        // 64 bf16 elems need 128 bytes; 64 bytes is out-of-bounds.
        assert!(
            build_epilogue_plan(
                &parsed_lin,
                64,
                (0x1000, 4096),
                (0x2000, 4096),
                &[(0x3000, 64), (0x4000, 128)]
            )
            .is_err()
        );
        assert!(
            build_epilogue_plan(
                &parsed_lin,
                64,
                (0x1000, 4096),
                (0x2000, 4096),
                &[(0x3000, 128), (0x4000, 64)]
            )
            .is_err()
        );

        // 4. Aliased read-write with mismatched load vs store index must be refused.
        let race_rw_desc = json!({
            "buffers": [{"dtype": "bfloat16"}, {"dtype": "bfloat16"}],
            "ops": [
                {"id": "r", "op": "load", "buffer": 0, "dtype": "bfloat16",
                 "index": {"op": "mod", "args": [
                     {"op": "add", "args": [{"op": "linear"}, {"op": "constant", "value": 1}]},
                     {"op": "constant", "value": 64}
                 ]},
                 "args": []},
                {"id": "rf", "op": "cast", "dtype": "float32", "args": ["r"]},
                {"id": "s", "op": "add", "dtype": "float32", "args": ["acc", "rf"]},
                {"id": "o", "op": "cast", "dtype": "bfloat16", "args": ["s"]},
                {"op": "store", "buffer": 1, "dtype": "bfloat16", "index": {"op": "linear"}, "args": ["o"]}
            ]
        })
        .to_string();
        let parsed_race = ParsedMatmulEpilogue::parse(&race_rw_desc, "acc").unwrap();
        // Distinct buffers: valid read + injective store!
        assert!(
            build_epilogue_plan(
                &parsed_race,
                64,
                (0x1000, 4096),
                (0x2000, 4096),
                &[(0x3000, 128), (0x4000, 128)]
            )
            .is_ok()
        );
        // Same buffer (aliased): refused as cross-coordinate read-write race!
        assert!(
            build_epilogue_plan(
                &parsed_race,
                64,
                (0x1000, 4096),
                (0x2000, 4096),
                &[(0x3000, 128), (0x3000, 128)]
            )
            .is_err()
        );

        // 5. Valid radix-decomposed transposed store `(linear % 16) * 4 + (linear // 16)` for numel=64.
        let transpose_desc = json!({
            "buffers": [{"dtype": "bfloat16"}],
            "ops": [
                {"id": "o", "op": "cast", "dtype": "bfloat16", "args": ["acc"]},
                {"op": "store", "buffer": 0, "dtype": "bfloat16",
                 "index": {"op": "add", "args": [
                     {"op": "mul", "args": [
                         {"op": "mod", "args": [{"op": "linear"}, {"op": "constant", "value": 16}]},
                         {"op": "constant", "value": 4}
                     ]},
                     {"op": "floor_div", "args": [{"op": "linear"}, {"op": "constant", "value": 16}]}
                 ]},
                 "args": ["o"]}
            ]
        })
        .to_string();
        let parsed_tr = ParsedMatmulEpilogue::parse(&transpose_desc, "acc").unwrap();
        assert!(
            build_epilogue_plan(
                &parsed_tr,
                64,
                (0x1000, 4096),
                (0x2000, 4096),
                &[(0x3000, 128)]
            )
            .is_ok()
        );

        // 6. Workspace overlap and alignment checks.
        assert!(validate_workspace_memory((0x5000, 4096), (0x6000, 64), &[(0x1000, 4096)]).is_ok());
        assert!(
            validate_workspace_memory((0x5000, 4096), (0x5000, 64), &[(0x1000, 4096)]).is_err()
        );
        assert!(
            validate_workspace_memory((0x1000, 4096), (0x6000, 64), &[(0x1000, 4096)]).is_err()
        );
        assert!(
            validate_workspace_memory((0x5000, 4096), (0x6002, 64), &[(0x1000, 4096)]).is_err()
        );
    }
}
