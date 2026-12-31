//! Fused matmul epilogue `Destination` / `DestinationLaunch` probe.
//!
//! Tests CubeK's `MatmulSink` + `GlobalOperand::sink` seam across real workload epilogues:
//! - `bias_add` (`addmm`)
//! - `bias_silu` (`silu(acc + bias)`)
//! - `bias_gelu_tanh` (`gelu_tanh(acc + bias)`)
//! - `bias_residual` (`acc + bias + residual`)
//! - `cast_f32_residual_unrounded` (`f32(acc) + residual_f32`, eliding BF16 matmul boundary)
//! - `cast_f32_residual_rounded_bf16` (`f32(bf16(acc)) + residual_f32`, preserving Inductor's
//!   `select_algorithm.py:1683` `acc -> output_dtype -> acc` boundary)

use core::marker::PhantomData;
use std::time::Instant;

use cubecl::client::Client;
use cubecl::ir::{ElemType, ExpandValue, FloatKind, VectorSize};
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::kind::{GlobalOperand, Write};
use cubecl::tile::launch::{Destination, DestinationLaunch, SinkLaunch, Unbound};
use cubecl::tile::layout::RuntimeGeometry;
use cubecl::tile::{Partitioning, Tile, TileSpec};
use cubecl::unexpanded;
use cubecl::zspace::{Shape, Strides};
use cubecl_std::tensor::{
    ErasedTensor, ErasedTensorExpand, ErasedTensorOperationsExpand, WriteOnly, WritesLines,
};
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_matmul::kernels::{MatmulCandidate, MatmulKey, MatmulRace, MatmulTensors};
use cubek_microkernel::matmul::MatmulRowsKind;
use cubek_std::Hardware;
use half::bf16;
use serde::Serialize;

use crate::util::{
    AccuracySummary, TimingStats, benchmark_op, check_accuracy_against_samples, decode_bytes_f64,
    det_stored_f64, empty_contiguous_handle, sync_client, upload_contiguous, upload_transposed_2d,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EpilogueMode {
    BiasAdd,
    BiasSilu,
    BiasGeluTanh,
    BiasResidual,
    CastF32ResidualUnrounded,
    CastF32ResidualRoundedBf16,
}

impl EpilogueMode {
    pub fn as_u32(self) -> u32 {
        match self {
            Self::BiasAdd => 0,
            Self::BiasSilu => 1,
            Self::BiasGeluTanh => 2,
            Self::BiasResidual => 3,
            Self::CastF32ResidualUnrounded => 4,
            Self::CastF32ResidualRoundedBf16 => 5,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::BiasAdd => "bias_add",
            Self::BiasSilu => "bias_silu",
            Self::BiasGeluTanh => "bias_gelu_tanh",
            Self::BiasResidual => "bias_residual",
            Self::CastF32ResidualUnrounded => "cast_f32_residual_unrounded",
            Self::CastF32ResidualRoundedBf16 => "cast_f32_residual_rounded_bf16",
        }
    }

    pub fn out_elem(self, base_elem: ElemType) -> ElemType {
        match self {
            Self::CastF32ResidualUnrounded | Self::CastF32ResidualRoundedBf16 => {
                ElemType::Float(FloatKind::F32)
            }
            _ => base_elem,
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub struct FusedEpilogueArg<'a, E: Numeric> {
    out: &'a mut Tensor<E>,
    bias: &'a Tensor<E>,
    residual: &'a Tensor<E>,
    cols: u32,
    shape: Sequence<u32>,
    strides: Sequence<u32>,
    #[cube(comptime)]
    rank: usize,
    #[cube(comptime)]
    spec: TileSpec,
    #[cube(comptime)]
    mode: u32,
    #[cube(comptime)]
    out_is_bf16_round: bool,
}

pub struct FusedEpilogueOperand {
    pub out: TensorArg,
    pub bias: TensorArg,
    pub residual: TensorArg,
    pub cols: u32,
    pub shape: Vec<u32>,
    pub strides: Vec<u32>,
    pub spec: TileSpec,
    pub mode: u32,
    pub out_is_bf16_round: bool,
}

pub struct FusedEpilogueDestination;

#[cube]
impl Destination for FusedEpilogueDestination {
    type Arg<E: Numeric> = FusedEpilogueArg<'static, E>;
    type Served<E: Numeric> = Tile;

    fn serve<E: Numeric, V: Size>(arg: &mut Self::Arg<E>, partitioning: &Partitioning) -> Tile {
        let mut geometry = RuntimeGeometry::new();
        #[unroll]
        for dimension in 0..comptime!(arg.rank) {
            geometry.push(*arg.shape.index(dimension), *arg.strides.index(dimension));
        }
        let sink = fused_epilogue_sink::<E, V>(
            &*arg.out,
            arg.bias,
            arg.residual,
            arg.cols,
            comptime!(arg.mode),
            comptime!(arg.out_is_bf16_round),
        );
        let width = V::value();
        GlobalOperand::sink::<E>(
            sink,
            geometry,
            width,
            comptime!(partitioning.space().clone()),
            comptime!(arg.spec.clone()),
            Write::Replace,
        )
        .tile::<E>(comptime!(partitioning.levels().to_vec()))
    }
}

impl DestinationLaunch for FusedEpilogueDestination {
    type Operand = FusedEpilogueOperand;

    fn arg<E: Numeric>(operand: FusedEpilogueOperand) -> FusedEpilogueArgLaunch<'static, E> {
        let rank = operand.shape.len();
        FusedEpilogueArgLaunch::new(
            operand.out,
            operand.bias,
            operand.residual,
            operand.cols,
            operand.shape.into_iter().collect(),
            operand.strides.into_iter().collect(),
            rank,
            operand.spec,
            operand.mode,
            operand.out_is_bf16_round,
        )
    }
}

#[allow(clippy::extra_unused_type_parameters)]
fn fused_epilogue_sink<E: Numeric, N: Size>(
    _out: &Tensor<E>,
    _bias: &Tensor<E>,
    _residual: &Tensor<E>,
    _cols: u32,
    _mode: u32,
    _out_is_bf16_round: bool,
) -> ErasedTensor<E, WriteOnly> {
    unexpanded!()
}

mod fused_epilogue_sink {
    use super::*;

    pub fn expand<E: Numeric, N: Size>(
        _scope: &Scope,
        out: &<Tensor<E> as CubeType>::ExpandType,
        bias: &<Tensor<E> as CubeType>::ExpandType,
        residual: &<Tensor<E> as CubeType>::ExpandType,
        cols: NativeExpand<u32>,
        mode: u32,
        out_is_bf16_round: bool,
    ) -> ErasedTensorExpand<E, WriteOnly> {
        ErasedTensorExpand::new(FusedEpilogueBacking::<E, N> {
            out: ExpandTypeClone::clone_unchecked(out),
            bias: ExpandTypeClone::clone_unchecked(bias),
            residual: ExpandTypeClone::clone_unchecked(residual),
            cols,
            mode,
            out_is_bf16_round,
            _n: PhantomData,
        })
    }
}

struct FusedEpilogueBacking<E: Numeric, N: Size> {
    out: <Tensor<E> as CubeType>::ExpandType,
    bias: <Tensor<E> as CubeType>::ExpandType,
    residual: <Tensor<E> as CubeType>::ExpandType,
    cols: NativeExpand<u32>,
    mode: u32,
    out_is_bf16_round: bool,
    _n: PhantomData<N>,
}

impl<E: Numeric, N: Size> ErasedTensorOperationsExpand<E> for FusedEpilogueBacking<E, N> {
    fn __expand_vector_size_method(&self, scope: &Scope) -> VectorSize {
        <N as Size>::__expand_value(scope)
    }

    fn __expand_lines_method(&self, scope: &Scope) -> NativeExpand<usize> {
        let scalars = self.out.__expand_len_method(scope);
        let width = <N as Size>::__expand_value(scope).__expand_runtime_method(scope);
        scalars.__expand_div_method(scope, width)
    }

    fn __expand_write_line_method(
        &mut self,
        scope: &Scope,
        index: NativeExpand<usize>,
        value: ExpandValue,
    ) {
        store_fused_epilogue::expand::<E, N>(
            scope,
            &mut self.out,
            &self.bias,
            &self.residual,
            self.cols,
            index,
            value.into(),
            self.mode,
            self.out_is_bf16_round,
        );
    }
}

impl<E: Numeric, N: Size> WritesLines<E> for FusedEpilogueBacking<E, N> {}

#[cube]
fn apply_epilogue_scalar(
    acc: f32,
    b: f32,
    res: f32,
    #[comptime] mode: u32,
    #[comptime] out_is_bf16_round: bool,
) -> f32 {
    if comptime!(mode == 0) {
        // bias_add (addmm: bias in fp32)
        acc + b
    } else if comptime!(mode == 1) {
        // bias_silu (addmm bias in fp32, then optional bf16 boundary, then silu)
        let mut x = acc + b;
        if comptime!(out_is_bf16_round) {
            x = f32::cast_from(bf16::cast_from(x));
        }
        x / (1.0f32 + f32::exp(-x))
    } else if comptime!(mode == 2) {
        // bias_gelu_tanh
        let mut x = acc + b;
        if comptime!(out_is_bf16_round) {
            x = f32::cast_from(bf16::cast_from(x));
        }
        let c = 0.7978845608f32;
        let inner = c * (x + 0.044715f32 * x * x * x);
        0.5f32 * x * (1.0f32 + f32::tanh(inner))
    } else if comptime!(mode == 3) {
        // bias_residual
        let mut x = acc + b;
        if comptime!(out_is_bf16_round) {
            x = f32::cast_from(bf16::cast_from(x));
        }
        x + res
    } else if comptime!(mode == 4) {
        // cast_f32_residual_unrounded: directly uses unrounded fp32 acc
        acc + res
    } else {
        // cast_f32_residual_rounded_bf16: preserves semantic bf16 boundary
        f32::cast_from(bf16::cast_from(acc)) + res
    }
}

#[cube]
fn store_fused_epilogue<E: Numeric, N: Size>(
    out: &mut Tensor<E>,
    bias: &Tensor<E>,
    residual: &Tensor<E>,
    cols: u32,
    index: usize,
    value: Vector<E, N>,
    #[comptime] mode: u32,
    #[comptime] out_is_bf16_round: bool,
) {
    let base = index * N::value();
    let cols_u = cols as usize;
    #[unroll]
    for lane in 0..N::value() {
        let idx = base + lane;
        let col = idx % cols_u;
        let acc = f32::cast_from(value.extract(lane));
        let b = f32::cast_from(bias[col]);
        let res = f32::cast_from(residual[idx]);
        let y = apply_epilogue_scalar(acc, b, res, mode, out_is_bf16_round);
        out[idx] = E::cast_from(y);
    }
}

/// Standalone 1D epilogue kernel for fair unfused (`matmul` + separate `epilogue`) comparison.
#[cube(launch)]
fn standalone_epilogue_kernel<E: Numeric, EO: Numeric>(
    input: &Tensor<E>,
    bias: &Tensor<EO>,
    residual: &Tensor<EO>,
    out: &mut Tensor<EO>,
    cols: u32,
    total: u32,
    #[comptime] mode: u32,
) {
    let idx = ABSOLUTE_POS;
    if idx < total as usize {
        let col = idx % (cols as usize);
        let x = f32::cast_from(input[idx]);
        let b = f32::cast_from(bias[col]);
        let res = f32::cast_from(residual[idx]);
        let y = if comptime!(mode == 0) {
            x + b
        } else if comptime!(mode == 1) {
            let v = x + b;
            v / (1.0f32 + f32::exp(-v))
        } else if comptime!(mode == 2) {
            let v = x + b;
            let c = 0.7978845608f32;
            0.5f32 * v * (1.0f32 + f32::tanh(c * (v + 0.044715f32 * v * v * v)))
        } else if comptime!(mode == 3) {
            x + b + res
        } else {
            x + res
        };
        out[idx] = EO::cast_from(y);
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct EpilogueCaseResult {
    pub case_name: String,
    pub shape_m: usize,
    pub shape_n: usize,
    pub shape_k: usize,
    pub input_dtype: String,
    pub out_dtype: String,
    pub mode: String,
    pub candidate_name: String,
    pub sink_width: usize,
    pub fused_cold_compile_ms: f64,
    pub fused_timing: TimingStats,
    pub unfused_matmul_timing: TimingStats,
    pub unfused_epilogue_timing: TimingStats,
    pub unfused_e2e_timing: TimingStats,
    pub speedup_fused_vs_unfused_gpu: f64,
    pub accuracy_vs_fp64_unrounded: AccuracySummary,
    pub accuracy_vs_fp64_bf16_boundary: AccuracySummary,
    pub notes: String,
}

fn eval_epilogue_f64(acc: f64, b: f64, res: f64, mode: EpilogueMode, round_bf16: bool) -> f64 {
    let r = |v: f64| -> f64 {
        if round_bf16 {
            bf16::from_f64(v).to_f64()
        } else {
            v
        }
    };
    match mode {
        EpilogueMode::BiasAdd => acc + b,
        EpilogueMode::BiasSilu => {
            let x = r(acc + b);
            x / (1.0 + (-x).exp())
        }
        EpilogueMode::BiasGeluTanh => {
            let x = r(acc + b);
            let c = (2.0f64 / std::f64::consts::PI).sqrt();
            0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
        }
        EpilogueMode::BiasResidual => r(acc + b) + res,
        EpilogueMode::CastF32ResidualUnrounded | EpilogueMode::CastF32ResidualRoundedBf16 => {
            r(acc) + res
        }
    }
}

pub fn run_epilogue_suite(client: &Client, hw: &Hardware) -> Vec<EpilogueCaseResult> {
    let specs: Vec<(&str, usize, usize, usize, ElemType, Vec<EpilogueMode>)> = vec![
        (
            "sdxl_l1_attn_fwd",
            4096,
            640,
            640,
            ElemType::Float(FloatKind::BF16),
            vec![
                EpilogueMode::BiasAdd,
                EpilogueMode::BiasSilu,
                EpilogueMode::BiasGeluTanh,
                EpilogueMode::BiasResidual,
                EpilogueMode::CastF32ResidualUnrounded,
                EpilogueMode::CastF32ResidualRoundedBf16,
            ],
        ),
        (
            "anima_mlp_fwd",
            2304,
            8192,
            2048,
            ElemType::Float(FloatKind::BF16),
            vec![
                EpilogueMode::BiasAdd,
                EpilogueMode::BiasGeluTanh,
                EpilogueMode::BiasResidual,
                EpilogueMode::CastF32ResidualRoundedBf16,
            ],
        ),
        (
            "moss_qkv_fwd",
            4352,
            9216,
            3072,
            ElemType::Float(FloatKind::BF16),
            vec![EpilogueMode::BiasSilu, EpilogueMode::BiasResidual],
        ),
        (
            "sdxl_l1_attn_fwd_f16",
            4096,
            640,
            640,
            ElemType::Float(FloatKind::F16),
            vec![EpilogueMode::BiasSilu, EpilogueMode::BiasResidual],
        ),
    ];

    let mut results = Vec::new();

    for (name, m, n, k, in_elem, modes) in specs {
        let a_handle = upload_contiguous(client, &[m, k], in_elem, 101);
        let b_handle = upload_transposed_2d(client, k, n, in_elem, 202);
        let lhs = StoredTensor::plain(PlainTensor::from_handle(a_handle.clone()));
        let rhs = StoredTensor::plain(PlainTensor::from_handle(b_handle.clone()));

        // Pick a strong CubeStaged candidate for this shape via candidate sweep on unfused matmul
        let tmp_out = empty_contiguous_handle(client, &[m, n], in_elem);
        let tensors_unfused = MatmulTensors::writing_into(
            client,
            lhs.clone(),
            rhs.clone(),
            PlainTensor::from_handle(tmp_out.clone()),
            MatmulRowsKind::Tiled,
        )
        .expect("unfused tensors");
        let key = MatmulKey::from_tensors(&tensors_unfused);
        let race = MatmulRace::from_key(hw, &key).unwrap_or(MatmulRace::ManyRows);
        let cands = MatmulCandidate::list_for(hw, race);
        // Select fastest non-workspace CubeStaged candidate (so sink launch needs no workspace)
        let mut best_cand: Option<(MatmulCandidate, f64)> = None;
        for c in cands {
            if c.settings().uses_workspace() {
                continue;
            }
            if !c.name().starts_with("cube-staged") {
                continue;
            }
            if c.prepare(&key).is_none() {
                continue;
            }
            if c.launch(&tensors_unfused).is_err() {
                continue;
            }
            let st = benchmark_op(client, 2, 5, 0, || {
                c.launch(&tensors_unfused).expect("cand launch");
            });
            if best_cand
                .as_ref()
                .is_none_or(|(_, t)| st.gpu_median_us < *t)
            {
                best_cand = Some((c, st.gpu_median_us));
            }
        }
        let (cand, _) = best_cand.expect("at least one CubeStaged candidate");

        // Precompute exact FP64 matmul reference for 128 sampled (row, col) pairs.
        // Note: a is [m, k] row-major, b is [k, n] stored as [n, k] row-major (transposed).
        let mut sample_coords = Vec::with_capacity(128);
        for s in 0..128usize {
            let row = (s * 97 + 13) % m;
            let col = (s * 131 + 7) % n;
            let mut acc = 0.0f64;
            for kk in 0..k {
                let av = det_stored_f64(101, row * k + kk, in_elem);
                let bv = det_stored_f64(202, col * k + kk, in_elem);
                acc += av * bv;
            }
            sample_coords.push((row * n + col, col, acc));
        }

        let unfused_mm_timing = benchmark_op(client, 3, 7, 0, || {
            cand.launch(&tensors_unfused).expect("unfused mm");
        });

        for mode in modes {
            eprintln!("[epilogue] {name}_{}", mode.name());
            let out_elem = mode.out_elem(in_elem);
            let out_fused = empty_contiguous_handle(client, &[m, n], out_elem);
            let out_unfused = empty_contiguous_handle(client, &[m, n], out_elem);
            let bias_handle = upload_contiguous(client, &[n], out_elem, 303);
            let residual_handle = upload_contiguous(client, &[m, n], out_elem, 404);

            // Cold compile + first launch of fused MatmulSink
            let is_bf16_round = matches!(in_elem, ElemType::Float(FloatKind::BF16))
                && !matches!(mode, EpilogueMode::CastF32ResidualUnrounded);

            let launch_fused = |out_h: &TensorHandle| -> usize {
                let sink_tensors = MatmulTensors::sink_written_in(
                    client,
                    lhs.clone(),
                    rhs.clone(),
                    out_elem,
                    MatmulRowsKind::Tiled,
                )
                .expect("sink tensors");
                let sink = cand.prepare_sink(sink_tensors).expect("prepare_sink");
                let w = sink.width();
                sink.launch::<FusedEpilogueDestination>(|unbound: Unbound| {
                    let shape = unbound.geometry.shape().iter().map(|&v| v as u32).collect();
                    let strides = unbound
                        .geometry
                        .strides()
                        .iter()
                        .map(|&v| v as u32)
                        .collect();
                    FusedEpilogueOperand {
                        out: unsafe {
                            TensorArg::from_raw_parts(
                                out_h.handle.clone(),
                                Strides::from(vec![n, 1]),
                                Shape::from(vec![m, n]),
                            )
                        },
                        bias: unsafe {
                            TensorArg::from_raw_parts(
                                bias_handle.handle.clone(),
                                Strides::from(vec![1]),
                                Shape::from(vec![n]),
                            )
                        },
                        residual: unsafe {
                            TensorArg::from_raw_parts(
                                residual_handle.handle.clone(),
                                Strides::from(vec![n, 1]),
                                Shape::from(vec![m, n]),
                            )
                        },
                        cols: n as u32,
                        shape,
                        strides,
                        spec: unbound.spec,
                        mode: mode.as_u32(),
                        out_is_bf16_round: is_bf16_round,
                    }
                });
                w
            };

            sync_client(client);
            let t_cold = Instant::now();
            let sink_width = launch_fused(&out_fused);
            sync_client(client);
            let fused_cold_compile_ms = t_cold.elapsed().as_secs_f64() * 1e3;

            let fused_timing = benchmark_op(client, 3, 7, 0, || {
                let _ = launch_fused(&out_fused);
            });

            // Unfused epilogue kernel launch closure
            let total = (m * n) as u32;
            let cubes = total.div_ceil(256);
            let launch_epi = || unsafe {
                let in_arg = TensorArg::from_raw_parts(
                    tmp_out.handle.clone(),
                    Strides::from(vec![1]),
                    Shape::from(vec![m * n]),
                );
                let b_arg = TensorArg::from_raw_parts(
                    bias_handle.handle.clone(),
                    Strides::from(vec![1]),
                    Shape::from(vec![n]),
                );
                let r_arg = TensorArg::from_raw_parts(
                    residual_handle.handle.clone(),
                    Strides::from(vec![1]),
                    Shape::from(vec![m * n]),
                );
                let o_arg = TensorArg::from_raw_parts(
                    out_unfused.handle.clone(),
                    Strides::from(vec![1]),
                    Shape::from(vec![m * n]),
                );
                match (in_elem, out_elem) {
                    (ElemType::Float(FloatKind::BF16), ElemType::Float(FloatKind::BF16)) => {
                        standalone_epilogue_kernel::launch::<bf16, bf16>(
                            client,
                            CubeCount::Static(cubes, 1, 1),
                            CubeDim::new_1d(256),
                            in_arg,
                            b_arg,
                            r_arg,
                            o_arg,
                            n as u32,
                            total,
                            mode.as_u32(),
                        );
                    }
                    (ElemType::Float(FloatKind::BF16), ElemType::Float(FloatKind::F32)) => {
                        standalone_epilogue_kernel::launch::<bf16, f32>(
                            client,
                            CubeCount::Static(cubes, 1, 1),
                            CubeDim::new_1d(256),
                            in_arg,
                            b_arg,
                            r_arg,
                            o_arg,
                            n as u32,
                            total,
                            mode.as_u32(),
                        );
                    }
                    (ElemType::Float(FloatKind::F16), ElemType::Float(FloatKind::F16)) => {
                        standalone_epilogue_kernel::launch::<half::f16, half::f16>(
                            client,
                            CubeCount::Static(cubes, 1, 1),
                            CubeDim::new_1d(256),
                            in_arg,
                            b_arg,
                            r_arg,
                            o_arg,
                            n as u32,
                            total,
                            mode.as_u32(),
                        );
                    }
                    _ => panic!("unsupported epilogue dtype combo"),
                }
            };

            let unfused_epilogue_timing = benchmark_op(client, 3, 7, 0, launch_epi);
            let unfused_e2e_timing = benchmark_op(client, 3, 7, 0, || {
                cand.launch(&tensors_unfused).expect("unfused mm");
                launch_epi();
            });

            // Read back fused output and check accuracy against BOTH unrounded FP64 and BF16-boundary FP64
            let _ = launch_fused(&out_fused);
            sync_client(client);
            let raw_bytes = client
                .read_one(out_fused.handle.clone())
                .expect("read fused");
            let got = decode_bytes_f64(&raw_bytes, out_elem);

            let ref_unrounded: Vec<(usize, f64)> = sample_coords
                .iter()
                .map(|&(idx, col, acc)| {
                    let b = det_stored_f64(303, col, out_elem);
                    let res = det_stored_f64(404, idx, out_elem);
                    (idx, eval_epilogue_f64(acc, b, res, mode, false))
                })
                .collect();
            let ref_bf16_boundary: Vec<(usize, f64)> = sample_coords
                .iter()
                .map(|&(idx, col, acc)| {
                    let b = det_stored_f64(303, col, out_elem);
                    let res = det_stored_f64(404, idx, out_elem);
                    (idx, eval_epilogue_f64(acc, b, res, mode, true))
                })
                .collect();

            let acc_unrounded = check_accuracy_against_samples(&got, &ref_unrounded);
            let acc_boundary = check_accuracy_against_samples(&got, &ref_bf16_boundary);

            let speedup = unfused_e2e_timing.gpu_median_us / fused_timing.gpu_median_us.max(1e-6);

            let notes = if matches!(mode, EpilogueMode::CastF32ResidualUnrounded) {
                "sink_written_in(F32): receives unrounded f32 accumulator directly; diverges from eager (a@b).to(fp32) by bf16 rounding".to_string()
            } else if matches!(mode, EpilogueMode::CastF32ResidualRoundedBf16) {
                "sink_written_in(F32): applies explicit bf16 rounding inside destination before fp32 residual; matches eager/Triton store_output".to_string()
            } else {
                format!(
                    "sink_written_in({out_elem:?}): CubeK drains accumulator to E={out_elem:?} at width={sink_width}"
                )
            };

            results.push(EpilogueCaseResult {
                case_name: format!("{name}_{}", mode.name()),
                shape_m: m,
                shape_n: n,
                shape_k: k,
                input_dtype: format!("{in_elem:?}"),
                out_dtype: format!("{out_elem:?}"),
                mode: mode.name().to_string(),
                candidate_name: cand.name(),
                sink_width,
                fused_cold_compile_ms,
                fused_timing,
                unfused_matmul_timing: unfused_mm_timing.clone(),
                unfused_epilogue_timing,
                unfused_e2e_timing,
                speedup_fused_vs_unfused_gpu: speedup,
                accuracy_vs_fp64_unrounded: acc_unrounded,
                accuracy_vs_fp64_bf16_boundary: acc_boundary,
                notes,
            });
        }
    }

    results
}
