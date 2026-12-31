//! Bridged CubeK native NHWC Conv2d (forward, `dX`, `dW`) and fused-epilogue
//! sink selection, preparation, and warm compiled dispatch on shared
//! [`CompiledComposeLaunch`] + [`TileTensorTemplate`].

use crate::device::Bridged;
use crate::epilogue::{
    EpilogueBindingSlot, ParsedMatmulEpilogue, build_epilogue_plan, build_epilogue_seq_arg,
    ranges_overlap,
};
use crate::fusion::{
    CoordMapping, RecordedWriteDestination, RecordedWriteOperand, ReplayWriteSpec,
};
use crate::matmul::{default_coefficients, hardware_rates_for};
use cubecl::ir::ElemType;
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::Geometry;
use cubecl::tile::launch::{StoredTileOperand, TileTensorTemplate};
use cubecl::zspace::{Shape, Strides, metadata::Metadata};
use cubek_compose::{
    CompiledComposeLaunch, CompiledHypercubeArgs, HypercubeMergeArgs, KernelOperandsLaunch,
    LaunchOperands, PreparedTileDestination, TimePredictor,
};
use cubek_convolution::components::ConvolutionOperation;
use cubek_convolution::kernels::tiled::{
    ConvBias, ConvBinding, ConvFlatten, ConvProblem, ConvTensors, CubeStagedConvCandidate,
    CubeStagedConvPrepared,
};
use cubek_convolution::launch::SpatialWindow;
use cubek_matmul::definition::{MatmulElems, MatmulGlobalElems};
use cubek_matmul::kernels::MatmulReading;
use cubek_std::InputBinding;
use cubek_std::layout::is_nonoverlapping;
use serde_json::{Value, json};
use std::sync::Arc;

/// Parses the integer FFI convolution operation selector.
pub fn parse_conv_op(op: u32) -> Result<ConvolutionOperation, String> {
    match op {
        0 => Ok(ConvolutionOperation::Forward),
        1 => Ok(ConvolutionOperation::BackwardData),
        2 => Ok(ConvolutionOperation::BackwardWeight),
        other => Err(format!(
            "invalid conv op {other}: expected 0 (forward), 1 (backward_data), or 2 (backward_weight)"
        )),
    }
}

/// Builds the 2D spatial window descriptors for `cubek-convolution`.
pub fn make_spatial_windows(
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
) -> [SpatialWindow; 2] {
    [
        SpatialWindow {
            stride: stride[0],
            padding_start: padding[0],
            padding_end: padding[0] as isize,
            dilation: dilation[0],
        },
        SpatialWindow {
            stride: stride[1],
            padding_start: padding[1],
            padding_end: padding[1] as isize,
            dilation: dilation[1],
        },
    ]
}

/// Verifies that a 4D NHWC conv operand has non-overlapping addressable strides
/// without requiring hidden contiguous materialization inside CubeCL.
pub fn check_capture_safe_conv_layout(
    name: &str,
    shape: &[usize],
    strides: &[usize],
) -> Result<(), String> {
    if shape.len() != 4 || strides.len() != 4 {
        return Err(format!(
            "{name}: expected 4D NHWC shape/strides, got rank {}/{}",
            shape.len(),
            strides.len()
        ));
    }
    if shape.contains(&0) {
        return Ok(());
    }
    for (ax, (&dim, &st)) in shape.iter().zip(strides.iter()).enumerate() {
        if dim > 1 && st == 0 {
            return Err(format!(
                "{name}: stride-0 broadcast along axis {ax} (shape={shape:?}, strides={strides:?}) requires caller materialization"
            ));
        }
    }
    if !is_nonoverlapping(shape, strides) {
        return Err(format!(
            "{name}: overlapping strides (shape={shape:?}, strides={strides:?}) require caller materialization"
        ));
    }
    Ok(())
}

/// Orders non-unit axes of a permuted dense row-major `Geometry` (such as
/// `BackwardWeight`'s `[KH, KW, CI/G, CO]` or grouped conv's `[G, N, H, W, CO/G]`)
/// by descending physical stride so `CoordMapping`'s folded `linear` index
/// always matches the unpermuted physical NHWC / `[CO, KH, KW, CI/G]` offset.
fn physical_linear_axes(shape: &[usize], strides: &[usize]) -> Vec<usize> {
    let mut axes: Vec<usize> = (0..shape.len()).filter(|&a| shape[a] > 1).collect();
    axes.sort_by_key(|&a| std::cmp::Reverse(strides[a]));
    axes
}

/// Ranked candidate metadata returned by `bridge_conv_candidates`.
#[derive(Clone, Debug)]
pub struct ConvCandidateInfo {
    pub name: String,
    pub predicted_ns: f64,
    pub flatten: bool,
    pub supports_sink: bool,
    pub out_width: usize,
}

impl ConvCandidateInfo {
    pub fn to_json_value(&self) -> Value {
        json!({
            "name": self.name,
            "predicted_ns": self.predicted_ns,
            "flatten": self.flatten,
            "supports_sink": self.supports_sink,
            "out_width": self.out_width,
        })
    }
}

fn make_geometry(shape: &[usize], strides: &[usize]) -> Geometry {
    let axes: Vec<(usize, usize)> = shape.iter().copied().zip(strides.iter().copied()).collect();
    Geometry::new(&axes)
}

fn make_tensor_binding(
    handle: Handle,
    shape: &[usize],
    strides: &[usize],
    elem: ElemType,
) -> TensorBinding {
    let meta = Metadata::new(Shape::from(shape.to_vec()), Strides::from(strides.to_vec()));
    TensorHandle::from_metadata(handle, meta, elem).binding()
}

/// Lists and ranks deduplicated legal CubeK Conv2d candidates purely on CPU
/// using the Checkpoint 1 resource-aware [`TimePredictor`] and diversity-aware
/// [`TimePredictor::shortlist_indices`].
#[allow(clippy::too_many_arguments)]
pub fn list_conv_candidates(
    bridged: &Bridged,
    op: ConvolutionOperation,
    lhs_shape: &[usize],
    lhs_strides: &[usize],
    rhs_shape: &[usize],
    rhs_strides: &[usize],
    out_shape: &[usize],
    out_strides: &[usize],
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    lhs_elem: ElemType,
    rhs_elem: ElemType,
    out_elem: ElemType,
    acc_elem: ElemType,
    has_bias: bool,
    reading_tf32: bool,
    has_sink: bool,
    budget: usize,
) -> Result<Vec<ConvCandidateInfo>, String> {
    check_capture_safe_conv_layout("lhs", lhs_shape, lhs_strides)?;
    check_capture_safe_conv_layout("rhs", rhs_shape, rhs_strides)?;
    check_capture_safe_conv_layout("out", out_shape, out_strides)?;
    if lhs_shape.contains(&0) || rhs_shape.contains(&0) || out_shape.contains(&0) {
        return Ok(Vec::new());
    }
    if has_bias && (op != ConvolutionOperation::Forward || has_sink) {
        return Ok(Vec::new());
    }

    let window = make_spatial_windows(stride, padding, dilation);
    let out_elem_eff = if has_sink { acc_elem } else { out_elem };
    let dtypes = MatmulElems::from_globals(&MatmulGlobalElems {
        lhs: lhs_elem,
        rhs: rhs_elem,
        out: out_elem_eff,
    });
    let reading = if reading_tf32 {
        MatmulReading::RoundedTf32
    } else {
        MatmulReading::AsStored
    };
    let bias = if has_bias {
        ConvBias::PerChannel
    } else {
        ConvBias::Absent
    };

    let problem = match ConvProblem::from_geometries(
        op,
        [
            make_geometry(lhs_shape, lhs_strides),
            make_geometry(rhs_shape, rhs_strides),
            make_geometry(out_shape, out_strides),
        ],
        &window,
        &dtypes,
        reading,
        bias,
    ) {
        Ok(p) => p,
        Err(_) => return Ok(Vec::new()),
    };

    let predictor = TimePredictor::new(default_coefficients());
    let rates = hardware_rates_for(&bridged.hw, lhs_elem, reading_tf32);

    struct RankedCand {
        info: ConvCandidateInfo,
        estimate: cubek_std::microkernel::KernelEstimate,
    }

    let mut seen_prepared: Vec<CubeStagedConvPrepared> = Vec::new();
    let mut ranked: Vec<RankedCand> = Vec::new();

    for cand in &bridged.conv_candidates {
        let Ok((prep, est)) = cand.prepare_problem_estimated(&problem) else {
            continue;
        };
        let pl = prep.prepared_launch();
        let supports_sink = pl.supports_sink();
        if has_sink && !supports_sink {
            continue;
        }
        if seen_prepared.iter().any(|prev| prev == &prep) {
            continue;
        }
        let Some(pred) = predictor.predict_with_hardware_and_rates(&bridged.hw, &est, &rates)
        else {
            continue;
        };
        let out_width = pl.operand_widths().map_or(1, |w| w[2]);
        seen_prepared.push(prep);
        ranked.push(RankedCand {
            info: ConvCandidateInfo {
                name: cand.settings().to_string(),
                predicted_ns: pred.total_ns,
                flatten: cand.settings().flatten == ConvFlatten::Flattened,
                supports_sink,
                out_width,
            },
            estimate: est,
        });
    }

    ranked.sort_by(|a, b| {
        a.info
            .predicted_ns
            .total_cmp(&b.info.predicted_ns)
            .then_with(|| a.info.name.cmp(&b.info.name))
    });

    if budget == 0 || budget >= ranked.len() {
        return Ok(ranked.into_iter().map(|r| r.info).collect());
    }

    let scored: Vec<(usize, f64, &cubek_std::microkernel::KernelEstimate)> = ranked
        .iter()
        .enumerate()
        .map(|(i, r)| (i, r.info.predicted_ns, &r.estimate))
        .collect();
    let keep = TimePredictor::shortlist_indices(&scored, budget);
    Ok(keep.into_iter().map(|i| ranked[i].info.clone()).collect())
}

// ===========================================================================
// Standalone PreparedConv on shared CompiledComposeLaunch + TileTensorTemplate
// ===========================================================================

/// Reusable compiled standalone CubeK NHWC Conv2d launcher (forward with/without
/// bias, backward `dX`, and backward `dW`) on shared
/// [`CompiledComposeLaunch<PreparedTileDestination, StoredTileOperand>`].
pub struct PreparedConv {
    compiled: CompiledComposeLaunch<PreparedTileDestination, StoredTileOperand>,
    input_tmpl: TileTensorTemplate,
    rhs_tmpl: TileTensorTemplate,
    bias_tmpl: Option<TileTensorTemplate>,
    out_tmpl: TileTensorTemplate,
    min_bias_bytes: u64,
    out_elem_bytes: u64,
    is_empty: bool,
}

impl PreparedConv {
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        client: &Client,
        candidate: &CubeStagedConvCandidate,
        op: ConvolutionOperation,
        lhs_handle: Handle,
        lhs_mem: (u64, u64),
        lhs_shape: &[usize],
        lhs_strides: &[usize],
        rhs_handle: Handle,
        rhs_mem: (u64, u64),
        rhs_shape: &[usize],
        rhs_strides: &[usize],
        bias: Option<(Handle, (u64, u64))>,
        out_handle: Handle,
        out_mem: (u64, u64),
        out_shape: &[usize],
        out_strides: &[usize],
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        lhs_elem: ElemType,
        rhs_elem: ElemType,
        out_elem: ElemType,
        reading_tf32: bool,
    ) -> Result<Self, String> {
        check_capture_safe_conv_layout("lhs", lhs_shape, lhs_strides)?;
        check_capture_safe_conv_layout("rhs", rhs_shape, rhs_strides)?;
        check_capture_safe_conv_layout("out", out_shape, out_strides)?;
        if ranges_overlap(out_mem, lhs_mem)
            || ranges_overlap(out_mem, rhs_mem)
            || bias
                .as_ref()
                .is_some_and(|(_, bm)| ranges_overlap(out_mem, *bm))
        {
            return Err("conv output buffer aliases an input/bias buffer".into());
        }

        let out_elem_bytes = out_elem.size() as u64;
        let min_bias_bytes = (out_shape[3] as u64)
            .checked_mul(out_elem_bytes)
            .ok_or_else(|| "conv bias byte span overflow".to_string())?;
        if let Some((_, (_, bias_bytes))) = &bias
            && (*bias_bytes < min_bias_bytes || *bias_bytes % out_elem_bytes != 0)
        {
            return Err(format!(
                "conv bias byte span {bias_bytes} invalid for {} channels of {out_elem_bytes}B",
                out_shape[3]
            ));
        }

        let window = make_spatial_windows(stride, padding, dilation);
        let dtypes = MatmulElems::from_globals(&MatmulGlobalElems {
            lhs: lhs_elem,
            rhs: rhs_elem,
            out: out_elem,
        });
        let lhs_tb = make_tensor_binding(lhs_handle, lhs_shape, lhs_strides, lhs_elem);
        let rhs_tb = make_tensor_binding(rhs_handle, rhs_shape, rhs_strides, rhs_elem);
        let out_tb = make_tensor_binding(out_handle, out_shape, out_strides, out_elem);
        let bias_in = bias.map(|(h, _)| {
            let co = out_shape[3];
            let tb = make_tensor_binding(h, &[co], &[1], out_elem);
            InputBinding::Normal(tb, out_elem)
        });

        let mut tensors = match op {
            ConvolutionOperation::Forward => ConvTensors::forward(
                client,
                InputBinding::Normal(lhs_tb, lhs_elem),
                InputBinding::Normal(rhs_tb, rhs_elem),
                bias_in,
                out_tb,
                &window,
                dtypes,
            ),
            ConvolutionOperation::BackwardData => {
                if bias_in.is_some() {
                    return Err("bias is only valid for forward convolution".into());
                }
                ConvTensors::backward_data(
                    client,
                    InputBinding::Normal(lhs_tb, lhs_elem),
                    InputBinding::Normal(rhs_tb, rhs_elem),
                    out_tb,
                    &window,
                    dtypes,
                )
            }
            ConvolutionOperation::BackwardWeight => {
                if bias_in.is_some() {
                    return Err("bias is only valid for forward convolution".into());
                }
                ConvTensors::backward_weight(
                    client,
                    InputBinding::Normal(lhs_tb, lhs_elem),
                    InputBinding::Normal(rhs_tb, rhs_elem),
                    out_tb,
                    &window,
                    dtypes,
                )
            }
            ConvolutionOperation::ForwardTransposed => {
                return Err("ForwardTransposed is not supported by bridge conv".into());
            }
        }
        .map_err(|e| format!("conv admit: {e}"))?;
        if reading_tf32 {
            tensors = tensors.with_reading(MatmulReading::RoundedTf32);
        }

        let is_empty = tensors.is_empty();
        let problem = tensors.problem().with_flatten(candidate.settings().flatten);
        let prep = candidate
            .prepare_problem(&problem)
            .map_err(|e| format!("conv prepare {}: {e}", candidate.settings()))?;
        let pl = prep.prepared_launch();
        let widths = pl
            .operand_widths()
            .ok_or_else(|| "prepared conv missing operand widths".to_string())?;
        let operands = tensors.into_operands();
        let launcher = pl
            .launcher(client)
            .map_err(|e| format!("conv launcher: {e}"))?;
        let binding = ConvBinding::bind(launcher, operands, &problem, pl)
            .map_err(|e| format!("conv bind: {e}"))?;

        let input_tmpl = TileTensorTemplate::from_launch(&binding.input);
        let rhs_tmpl = TileTensorTemplate::from_launch(&binding.rhs);
        let bias_tmpl = binding.bias.as_ref().map(TileTensorTemplate::from_launch);
        let (out_tmpl, out_launch) = TileTensorTemplate::from_bound(binding.out, out_elem);

        let partitioning = binding.launcher.partitioning_arg();
        let kernel_operands = KernelOperandsLaunch::three_inputs_with_u32_scalars(
            binding.input,
            binding.rhs,
            binding.bias,
            &[],
        );
        let elements = [
            problem.sum,
            problem.elements.lhs,
            problem.elements.rhs,
            problem.elements.out,
        ];
        let compiled =
            CompiledComposeLaunch::<PreparedTileDestination, StoredTileOperand>::prepare(
                client,
                pl,
                binding.launcher,
                LaunchOperands {
                    partitioning,
                    operands: kernel_operands,
                    elements,
                    output_width_count: widths[2],
                },
                None,
                out_launch,
                HypercubeMergeArgs::empty(),
            )
            .map_err(|e| format!("conv compile: {e}"))?;

        Ok(Self {
            compiled,
            input_tmpl,
            rhs_tmpl,
            bias_tmpl,
            out_tmpl,
            min_bias_bytes,
            out_elem_bytes,
            is_empty,
        })
    }

    pub fn has_bias(&self) -> bool {
        self.bias_tmpl.is_some()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        client: &Client,
        lhs_handle: Handle,
        lhs_mem: (u64, u64),
        rhs_handle: Handle,
        rhs_mem: (u64, u64),
        bias: Option<(Handle, (u64, u64))>,
        out_handle: Handle,
        out_mem: (u64, u64),
    ) -> Result<(), String> {
        if self.is_empty {
            return Ok(());
        }
        if ranges_overlap(out_mem, lhs_mem)
            || ranges_overlap(out_mem, rhs_mem)
            || bias
                .as_ref()
                .is_some_and(|(_, bm)| ranges_overlap(out_mem, *bm))
        {
            return Err("conv output buffer aliases an input/bias buffer".into());
        }
        let input = self
            .input_tmpl
            .rebind_handle(lhs_handle)
            .map_err(|e| format!("conv input rebind: {e}"))?;
        let rhs = self
            .rhs_tmpl
            .rebind_handle(rhs_handle)
            .map_err(|e| format!("conv rhs rebind: {e}"))?;
        let bias_launch = match (&self.bias_tmpl, bias) {
            (Some(tmpl), Some((h, (_, bias_bytes)))) => {
                if bias_bytes < self.min_bias_bytes || bias_bytes % self.out_elem_bytes != 0 {
                    return Err(format!(
                        "conv bias byte span {bias_bytes} invalid (required >= {} aligned to {}B)",
                        self.min_bias_bytes, self.out_elem_bytes
                    ));
                }
                Some(
                    tmpl.rebind_handle(h)
                        .map_err(|e| format!("conv bias rebind: {e}"))?,
                )
            }
            (None, None) => None,
            (Some(_), None) => {
                return Err("conv prepared with bias requires a bias buffer at launch".into());
            }
            (None, Some(_)) => {
                return Err(
                    "conv prepared without bias cannot receive a bias buffer at launch".into(),
                );
            }
        };
        let out = self
            .out_tmpl
            .rebind_handle(out_handle)
            .map_err(|e| format!("conv out rebind: {e}"))?;
        let kernel_operands =
            KernelOperandsLaunch::three_inputs_with_u32_scalars(input, rhs, bias_launch, &[]);
        // SAFETY: `TileTensorTemplate::rebind_handle` verified every buffer's span and alignment
        // against the compiled launch, and non-overlapping output memory was checked above.
        unsafe {
            self.compiled.launch(
                client,
                kernel_operands,
                None,
                out,
                CompiledHypercubeArgs::empty(),
            )
        }
        .map_err(|e| format!("conv launch: {e}"))
    }
}

// ===========================================================================
// Fused-Epilogue PreparedFusedConv on shared CompiledComposeLaunch +
// RecordedWriteDestination
// ===========================================================================

/// Reusable compiled fused-epilogue CubeK NHWC Conv2d launcher on shared
/// [`CompiledComposeLaunch<RecordedWriteDestination, StoredTileOperand>`].
pub struct PreparedFusedConv {
    compiled: CompiledComposeLaunch<RecordedWriteDestination, StoredTileOperand>,
    input_tmpl: TileTensorTemplate,
    rhs_tmpl: TileTensorTemplate,
    write_spec: Arc<ReplayWriteSpec>,
    out_shape_u32: Vec<u32>,
    out_strides_u32: Vec<u32>,
    epilogue_slots: Vec<EpilogueBindingSlot>,
    total_epilogue_buffers: usize,
    is_empty: bool,
}

impl PreparedFusedConv {
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        client: &Client,
        candidate: &CubeStagedConvCandidate,
        op: ConvolutionOperation,
        lhs_handle: Handle,
        lhs_mem: (u64, u64),
        lhs_shape: &[usize],
        lhs_strides: &[usize],
        rhs_handle: Handle,
        rhs_mem: (u64, u64),
        rhs_shape: &[usize],
        rhs_strides: &[usize],
        out_shape: &[usize],
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        lhs_elem: ElemType,
        rhs_elem: ElemType,
        acc_elem: ElemType,
        reading_tf32: bool,
        parsed: &ParsedMatmulEpilogue,
        epilogue_handles: &[Handle],
        epilogue_mem: &[(u64, u64)],
    ) -> Result<Self, String> {
        check_capture_safe_conv_layout("lhs", lhs_shape, lhs_strides)?;
        check_capture_safe_conv_layout("rhs", rhs_shape, rhs_strides)?;
        if out_shape.len() != 4 {
            return Err(format!("conv out_shape must be 4D, got {out_shape:?}"));
        }
        let numel = out_shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| "fused conv output numel overflow".to_string())?;

        let (epilogue_slots, buffer_aligns) =
            build_epilogue_plan(parsed, numel, lhs_mem, rhs_mem, epilogue_mem)?;
        let epilogue_seq = build_epilogue_seq_arg(&epilogue_slots, epilogue_handles, epilogue_mem)?;

        let window = make_spatial_windows(stride, padding, dilation);
        // Deliver `acc_elem` (e.g. f32) to `RecordedWriteDestination::serve::<E, V>` so
        // the recorded epilogue enforces exact Inductor `store_output` rounding boundaries.
        let dtypes = MatmulElems::from_globals(&MatmulGlobalElems {
            lhs: lhs_elem,
            rhs: rhs_elem,
            out: acc_elem,
        });
        let lhs_tb = make_tensor_binding(lhs_handle, lhs_shape, lhs_strides, lhs_elem);
        let rhs_tb = make_tensor_binding(rhs_handle, rhs_shape, rhs_strides, rhs_elem);
        let mut tensors = ConvTensors::sink(
            client,
            op,
            [
                InputBinding::Normal(lhs_tb, lhs_elem),
                InputBinding::Normal(rhs_tb, rhs_elem),
            ],
            out_shape,
            &window,
            dtypes,
        )
        .map_err(|e| format!("fused conv admit sink: {e}"))?;
        if reading_tf32 {
            tensors = tensors.with_reading(MatmulReading::RoundedTf32);
        }

        let is_empty = tensors.is_empty();
        let problem = tensors.problem().with_flatten(candidate.settings().flatten);
        let prep = candidate
            .prepare_problem(&problem)
            .map_err(|e| format!("fused conv prepare {}: {e}", candidate.settings()))?;
        let pl = prep.prepared_launch();
        if !pl.supports_sink() {
            return Err(format!(
                "conv candidate {} does not support external sink fusion",
                candidate.settings()
            ));
        }
        let widths = pl
            .operand_widths()
            .ok_or_else(|| "prepared fused conv missing operand widths".to_string())?;
        let operands = tensors.into_operands();
        let launcher = pl
            .launcher(client)
            .map_err(|e| format!("fused conv launcher: {e}"))?;
        let binding = ConvBinding::bind_sink(launcher, operands, &problem, pl)
            .map_err(|e| format!("fused conv bind sink: {e}"))?;

        let input_tmpl = TileTensorTemplate::from_launch(&binding.input);
        let rhs_tmpl = TileTensorTemplate::from_launch(&binding.rhs);
        let unbound = binding.out;
        let out_shape_u32: Vec<u32> = unbound
            .geometry
            .shape()
            .iter()
            .map(|&e| u32::try_from(e).expect("conv output extent fits u32"))
            .collect();
        let out_strides_u32: Vec<u32> = unbound
            .geometry
            .strides()
            .iter()
            .map(|&s| u32::try_from(s).expect("conv output stride fits u32"))
            .collect();
        let rank = unbound.geometry.shape().len();
        let linear_axes =
            physical_linear_axes(unbound.geometry.shape(), unbound.geometry.strides());
        let mapping = CoordMapping {
            shape: unbound.geometry.shape().to_vec(),
            strides: unbound.geometry.strides().to_vec(),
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
            rank,
            replay: Arc::clone(&write_spec),
        };

        let partitioning = binding.launcher.partitioning_arg();
        let elements = [
            problem.sum,
            problem.elements.lhs,
            problem.elements.rhs,
            problem.elements.out,
        ];
        let compiled =
            CompiledComposeLaunch::<RecordedWriteDestination, StoredTileOperand>::prepare(
                client,
                pl,
                binding.launcher,
                LaunchOperands {
                    partitioning,
                    operands: KernelOperandsLaunch::two_inputs(binding.input, binding.rhs),
                    elements,
                    output_width_count: widths[2],
                },
                None,
                dest_operand,
                HypercubeMergeArgs::empty(),
            )
            .map_err(|e| format!("fused conv compile: {e}"))?;

        Ok(Self {
            compiled,
            input_tmpl,
            rhs_tmpl,
            write_spec,
            out_shape_u32,
            out_strides_u32,
            epilogue_slots,
            total_epilogue_buffers: parsed.total_buffers,
            is_empty,
        })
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
    ) -> Result<(), String> {
        if self.is_empty {
            return Ok(());
        }
        if epilogue_handles.len() != self.total_epilogue_buffers
            || epilogue_mem.len() != self.total_epilogue_buffers
        {
            return Err(format!(
                "fused conv expected {} epilogue buffers, got {}",
                self.total_epilogue_buffers,
                epilogue_handles.len()
            ));
        }
        // Validate runtime alias topology matches the compiled alias ABI.
        let mut binding_mem: Vec<(u64, u64)> = vec![lhs_mem, rhs_mem];
        for slot in &self.epilogue_slots {
            let mem = epilogue_mem[slot.desc_idx];
            match slot.alias_pos {
                Some(pos) => {
                    let expected = binding_mem[pos];
                    if mem != expected {
                        return Err(format!(
                            "fused conv epilogue buffer {} expected to alias binding {pos}",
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
                                "fused conv epilogue buffer {} unexpectedly aliases binding {other_pos}",
                                slot.desc_idx
                            ));
                        }
                    }
                    binding_mem.push(mem);
                }
            }
        }

        let input = self
            .input_tmpl
            .rebind_handle(lhs_handle)
            .map_err(|e| format!("fused conv input rebind: {e}"))?;
        let rhs = self
            .rhs_tmpl
            .rebind_handle(rhs_handle)
            .map_err(|e| format!("fused conv rhs rebind: {e}"))?;
        let epilogue_seq =
            build_epilogue_seq_arg(&self.epilogue_slots, epilogue_handles, epilogue_mem)?;
        let dest_operand = RecordedWriteOperand::Prepared {
            buffers: epilogue_seq,
            shape: self.out_shape_u32.clone(),
            strides: self.out_strides_u32.clone(),
            rank: self.out_shape_u32.len(),
            replay: Arc::clone(&self.write_spec),
        };
        // SAFETY: `TileTensorTemplate::rebind_handle` and `build_epilogue_seq_arg` verified every
        // buffer's span, alignment, and alias topology against the compiled launch.
        unsafe {
            self.compiled.launch(
                client,
                KernelOperandsLaunch::two_inputs(input, rhs),
                None,
                dest_operand,
                CompiledHypercubeArgs::empty(),
            )
        }
        .map_err(|e| format!("fused conv launch: {e}"))
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn capture_safe_conv_layout_checks_rank_stride0_and_overlap() {
        // Contiguous NHWC [2, 16, 16, 64]
        assert!(
            check_capture_safe_conv_layout("x", &[2, 16, 16, 64], &[16384, 1024, 64, 1]).is_ok()
        );
        // Zero-extent accepted cleanly
        assert!(
            check_capture_safe_conv_layout("empty", &[0, 16, 16, 64], &[16384, 1024, 64, 1])
                .is_ok()
        );
        // Stride-0 on non-unit axis rejected
        assert!(
            check_capture_safe_conv_layout("bcast", &[2, 16, 16, 64], &[0, 1024, 64, 1]).is_err()
        );
        // Overlapping strides rejected
        assert!(
            check_capture_safe_conv_layout("overlap", &[2, 16, 16, 64], &[16384, 32, 64, 1])
                .is_err()
        );
        // Wrong rank rejected
        assert!(check_capture_safe_conv_layout("rank3", &[16, 16, 64], &[1024, 64, 1]).is_err());
    }

    #[test]
    fn physical_linear_axes_unpermutes_grouped_and_backward_weight_views() {
        // Grouped forward [G=2, N=2, H=8, W=8, CO/G=16] with NHWC strides [16, 2048, 256, 32, 1]
        assert_eq!(
            physical_linear_axes(&[2, 2, 8, 8, 16], &[16, 2048, 256, 32, 1]),
            vec![1, 2, 3, 0, 4]
        );
        // BackwardWeight [KH=3, KW=3, CI/G=16, CO=32] with [CO, KH, KW, CI/G] strides [48, 16, 1, 144]
        assert_eq!(
            physical_linear_axes(&[3, 3, 16, 32], &[48, 16, 1, 144]),
            vec![3, 0, 1, 2]
        );
        // Unit KH=1 BackwardWeight [KH=1, KW=3, CI/G=4, CO=8] with strides [12, 4, 1, 12]
        assert_eq!(
            physical_linear_axes(&[1, 3, 4, 8], &[12, 4, 1, 12]),
            vec![3, 1, 2]
        );
    }
}
