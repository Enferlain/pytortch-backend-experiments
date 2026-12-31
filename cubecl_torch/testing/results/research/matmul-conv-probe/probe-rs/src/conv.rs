//! Scoreboard Conv2d empirical probe:
//! - NHWC contiguous (base candidate = heuristic vs best candidate, with & without bias)
//! - NCHW zero-copy strided view (permuted strides `[C*H*W, W, 1, H*W]`)
//! - Full NCHW end-to-end execution (NCHW->NHWC + conv + NHWC->NCHW layout conversions)
//! - Forward, BackwardData (`dX`), BackwardWeight (`dW`)
//! - BF16, FP16, FP32-IEEE, FP32-TF32

use std::time::Instant;

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubecl::zspace::{Shape, Strides, metadata::Metadata};
use cubek_convolution::kernels::tiled::{
    ConvTensors, CubeStagedConvCandidate, CubeStagedConvPrepared, CubeStagedConvTuneKey,
};
use cubek_convolution::launch::ConvolutionArgs;
use cubek_matmul::definition::{MatmulElems, MatmulGlobalElems};
use cubek_matmul::kernels::MatmulReading;
use cubek_std::{Hardware, InputBinding};
use half::{bf16, f16};
use serde::Serialize;

use crate::util::{
    AccuracySummary, DtypeSpec, TimingStats, benchmark_op, check_accuracy_against_samples,
    decode_bytes_f64, det_stored_f64, empty_contiguous_handle, sync_client, upload_contiguous,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ConvDirection {
    Forward,
    BackwardData,
    BackwardWeight,
}

#[derive(Debug, Clone)]
pub struct ConvCaseSpec {
    pub name: &'static str,
    pub direction: ConvDirection,
    pub n: usize,
    pub c_in: usize,
    pub h: usize,
    pub w: usize,
    pub c_out: usize,
    pub kh: usize,
    pub kw: usize,
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub dilation: [usize; 2],
    pub with_bias: bool,
    pub dtype: DtypeSpec,
    pub test_nchw: bool,
    pub source_note: &'static str,
}

impl ConvCaseSpec {
    pub fn out_hw(&self) -> (usize, usize) {
        let ho = (self.h + 2 * self.padding[0] - self.dilation[0] * (self.kh - 1) - 1)
            / self.stride[0]
            + 1;
        let wo = (self.w + 2 * self.padding[1] - self.dilation[1] * (self.kw - 1) - 1)
            / self.stride[1]
            + 1;
        (ho, wo)
    }
}

/// Fast 4D transpose kernel: NCHW -> NHWC (`to_nhwc=true`) or NHWC -> NCHW (`to_nhwc=false`).
#[cube(launch)]
fn layout_transpose_4d<E: Numeric>(
    src: &Tensor<E>,
    dst: &mut Tensor<E>,
    n_dim: u32,
    c_dim: u32,
    h_dim: u32,
    w_dim: u32,
    #[comptime] to_nhwc: bool,
) {
    let idx = ABSOLUTE_POS;
    let total = (n_dim as usize) * (c_dim as usize) * (h_dim as usize) * (w_dim as usize);
    if idx < total {
        let c = c_dim as usize;
        let h = h_dim as usize;
        let w = w_dim as usize;
        if comptime!(to_nhwc) {
            // dst is [N, H, W, C], idx is linear in dst
            let cc = idx % c;
            let t1 = idx / c;
            let ww = t1 % w;
            let t2 = t1 / w;
            let hh = t2 % h;
            let nn = t2 / h;
            let src_idx = ((nn * c + cc) * h + hh) * w + ww;
            dst[idx] = src[src_idx];
        } else {
            // dst is [N, C, H, W], idx is linear in dst
            let ww = idx % w;
            let t1 = idx / w;
            let hh = t1 % h;
            let t2 = t1 / h;
            let cc = t2 % c;
            let nn = t2 / c;
            let src_idx = ((nn * h + hh) * w + ww) * c + cc;
            dst[idx] = src[src_idx];
        }
    }
}

fn launch_transpose_4d(
    client: &Client,
    src: &TensorHandle,
    dst: &TensorHandle,
    n: usize,
    c: usize,
    h: usize,
    w: usize,
    elem: ElemType,
    to_nhwc: bool,
) {
    let total = (n * c * h * w) as u32;
    let cubes = total.div_ceil(256);
    unsafe {
        let s_arg = TensorArg::from_raw_parts(
            src.handle.clone(),
            Strides::from(vec![1]),
            Shape::from(vec![n * c * h * w]),
        );
        let d_arg = TensorArg::from_raw_parts(
            dst.handle.clone(),
            Strides::from(vec![1]),
            Shape::from(vec![n * c * h * w]),
        );
        match elem {
            ElemType::Float(FloatKind::BF16) => {
                layout_transpose_4d::launch::<bf16>(
                    client,
                    CubeCount::Static(cubes, 1, 1),
                    CubeDim::new_1d(256),
                    s_arg,
                    d_arg,
                    n as u32,
                    c as u32,
                    h as u32,
                    w as u32,
                    to_nhwc,
                );
            }
            ElemType::Float(FloatKind::F16) => {
                layout_transpose_4d::launch::<f16>(
                    client,
                    CubeCount::Static(cubes, 1, 1),
                    CubeDim::new_1d(256),
                    s_arg,
                    d_arg,
                    n as u32,
                    c as u32,
                    h as u32,
                    w as u32,
                    to_nhwc,
                );
            }
            ElemType::Float(FloatKind::F32) => {
                layout_transpose_4d::launch::<f32>(
                    client,
                    CubeCount::Static(cubes, 1, 1),
                    CubeDim::new_1d(256),
                    s_arg,
                    d_arg,
                    n as u32,
                    c as u32,
                    h as u32,
                    w as u32,
                    to_nhwc,
                );
            }
            other => panic!("unsupported transpose elem {other:?}"),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ConvCaseResult {
    pub name: String,
    pub source_note: String,
    pub direction: ConvDirection,
    pub shape: [usize; 6], // [N, C_in, H, W, C_out, kH*10+kW]
    pub kernel_hw: [usize; 2],
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub with_bias: bool,
    pub dtype: DtypeSpec,
    pub candidates_listed: usize,
    pub candidates_deduped: usize,
    pub prep_total_us: f64,
    pub nhwc_base_name: Option<String>,
    pub nhwc_base_cold_compile_ms: f64,
    pub nhwc_base_timing: Option<TimingStats>,
    pub nhwc_best_name: Option<String>,
    pub nhwc_best_timing: Option<TimingStats>,
    pub nhwc_best_accuracy: Option<AccuracySummary>,
    pub nchw_strided_view_status: Option<String>,
    pub nchw_strided_view_gpu_median_us: Option<f64>,
    pub nchw_converted_e2e_gpu_median_us: Option<f64>,
    pub nchw_transpose_overhead_us: Option<f64>,
    pub status: String,
}

fn matmul_elems_for(dtype: DtypeSpec) -> MatmulElems {
    let elem = dtype.elem();
    let mut dtypes = MatmulElems::from_globals(&MatmulGlobalElems {
        lhs: elem,
        rhs: elem,
        out: elem,
    });
    if dtype.is_tf32() {
        dtypes.lhs_register = ElemType::Float(FloatKind::TF32);
        dtypes.rhs_register = ElemType::Float(FloatKind::TF32);
    }
    dtypes
}

fn sample_conv_forward_ref(spec: &ConvCaseSpec) -> Vec<(usize, f64)> {
    let (ho, wo) = spec.out_hw();
    let elem = spec.dtype.elem();
    let total = spec.n * ho * wo * spec.c_out;
    let num = 64usize.min(total);
    let mut samples = Vec::with_capacity(num);
    for s in 0..num {
        let nn = (s * 3) % spec.n;
        let oh = (s * 37 + 5) % ho;
        let ow = (s * 53 + 11) % wo;
        let co = (s * 71 + 2) % spec.c_out;
        let out_idx = ((nn * ho + oh) * wo + ow) * spec.c_out + co;
        let mut acc = 0.0f64;
        for kh in 0..spec.kh {
            let ih =
                (oh * spec.stride[0] + kh * spec.dilation[0]) as isize - spec.padding[0] as isize;
            if ih < 0 || ih >= spec.h as isize {
                continue;
            }
            for kw in 0..spec.kw {
                let iw = (ow * spec.stride[1] + kw * spec.dilation[1]) as isize
                    - spec.padding[1] as isize;
                if iw < 0 || iw >= spec.w as isize {
                    continue;
                }
                for ci in 0..spec.c_in {
                    let in_idx =
                        ((nn * spec.h + ih as usize) * spec.w + iw as usize) * spec.c_in + ci;
                    let w_idx = ((co * spec.kh + kh) * spec.kw + kw) * spec.c_in + ci;
                    acc += det_stored_f64(501, in_idx, elem) * det_stored_f64(502, w_idx, elem);
                }
            }
        }
        if spec.with_bias {
            acc += det_stored_f64(503, co, elem);
        }
        samples.push((out_idx, acc));
    }
    samples
}

pub fn scoreboard_conv_specs() -> Vec<ConvCaseSpec> {
    vec![
        ConvCaseSpec {
            name: "sdxl_stem_c4_bf16",
            direction: ConvDirection::Forward,
            n: 1,
            c_in: 4,
            h: 128,
            w: 128,
            c_out: 320,
            kh: 3,
            kw: 3,
            stride: [1, 1],
            padding: [1, 1],
            dilation: [1, 1],
            with_bias: true,
            dtype: DtypeSpec::Bf16,
            test_nchw: true,
            source_note: "SDXL input stem (tiny C_in=4)",
        },
        ConvCaseSpec {
            name: "sdxl_l0_res_bf16",
            direction: ConvDirection::Forward,
            n: 1,
            c_in: 320,
            h: 128,
            w: 128,
            c_out: 320,
            kh: 3,
            kw: 3,
            stride: [1, 1],
            padding: [1, 1],
            dilation: [1, 1],
            with_bias: true,
            dtype: DtypeSpec::Bf16,
            test_nchw: true,
            source_note: "SDXL L0 ResNet 3x3 (with bias)",
        },
        ConvCaseSpec {
            name: "sdxl_l0_res_nobias_bf16",
            direction: ConvDirection::Forward,
            n: 1,
            c_in: 320,
            h: 128,
            w: 128,
            c_out: 320,
            kh: 3,
            kw: 3,
            stride: [1, 1],
            padding: [1, 1],
            dilation: [1, 1],
            with_bias: false,
            dtype: DtypeSpec::Bf16,
            test_nchw: false,
            source_note: "SDXL L0 ResNet 3x3 (no bias — checks bias out_width=1 impact)",
        },
        ConvCaseSpec {
            name: "sdxl_l0_res_f32_ieee",
            direction: ConvDirection::Forward,
            n: 1,
            c_in: 320,
            h: 128,
            w: 128,
            c_out: 320,
            kh: 3,
            kw: 3,
            stride: [1, 1],
            padding: [1, 1],
            dilation: [1, 1],
            with_bias: false,
            dtype: DtypeSpec::F32Ieee,
            test_nchw: false,
            source_note: "SDXL L0 ResNet 3x3 (FP32 IEEE)",
        },
        ConvCaseSpec {
            name: "sdxl_l0_res_f32_tf32",
            direction: ConvDirection::Forward,
            n: 1,
            c_in: 320,
            h: 128,
            w: 128,
            c_out: 320,
            kh: 3,
            kw: 3,
            stride: [1, 1],
            padding: [1, 1],
            dilation: [1, 1],
            with_bias: false,
            dtype: DtypeSpec::F32Tf32,
            test_nchw: false,
            source_note: "SDXL L0 ResNet 3x3 (FP32 TF32)",
        },
        ConvCaseSpec {
            name: "sdxl_l1_down_s2_bf16",
            direction: ConvDirection::Forward,
            n: 1,
            c_in: 320,
            h: 128,
            w: 128,
            c_out: 320,
            kh: 3,
            kw: 3,
            stride: [2, 2],
            padding: [1, 1],
            dilation: [1, 1],
            with_bias: true,
            dtype: DtypeSpec::Bf16,
            test_nchw: true,
            source_note: "SDXL L0->L1 Downsample2D stride=2",
        },
        ConvCaseSpec {
            name: "sdxl_l1_1x1_skip_bf16",
            direction: ConvDirection::Forward,
            n: 1,
            c_in: 320,
            h: 64,
            w: 64,
            c_out: 640,
            kh: 1,
            kw: 1,
            stride: [1, 1],
            padding: [0, 0],
            dilation: [1, 1],
            with_bias: true,
            dtype: DtypeSpec::Bf16,
            test_nchw: true,
            source_note: "SDXL L1 1x1 skip conv",
        },
        ConvCaseSpec {
            name: "sdxl_l2_res_fwd_bf16",
            direction: ConvDirection::Forward,
            n: 1,
            c_in: 640,
            h: 32,
            w: 32,
            c_out: 1280,
            kh: 3,
            kw: 3,
            stride: [1, 1],
            padding: [1, 1],
            dilation: [1, 1],
            with_bias: true,
            dtype: DtypeSpec::Bf16,
            test_nchw: true,
            source_note: "SDXL L2 ResNet 3x3 fwd (BF16)",
        },
        ConvCaseSpec {
            name: "sdxl_l2_res_fwd_f16",
            direction: ConvDirection::Forward,
            n: 1,
            c_in: 640,
            h: 32,
            w: 32,
            c_out: 1280,
            kh: 3,
            kw: 3,
            stride: [1, 1],
            padding: [1, 1],
            dilation: [1, 1],
            with_bias: false,
            dtype: DtypeSpec::F16,
            test_nchw: false,
            source_note: "SDXL L2 ResNet 3x3 fwd (FP16)",
        },
        ConvCaseSpec {
            name: "sdxl_l2_res_dx_bf16",
            direction: ConvDirection::BackwardData,
            n: 1,
            c_in: 640,
            h: 32,
            w: 32,
            c_out: 1280,
            kh: 3,
            kw: 3,
            stride: [1, 1],
            padding: [1, 1],
            dilation: [1, 1],
            with_bias: false,
            dtype: DtypeSpec::Bf16,
            test_nchw: false,
            source_note: "SDXL L2 ResNet 3x3 backward dX",
        },
        ConvCaseSpec {
            name: "sdxl_l2_res_dw_bf16",
            direction: ConvDirection::BackwardWeight,
            n: 1,
            c_in: 640,
            h: 32,
            w: 32,
            c_out: 1280,
            kh: 3,
            kw: 3,
            stride: [1, 1],
            padding: [1, 1],
            dilation: [1, 1],
            with_bias: false,
            dtype: DtypeSpec::Bf16,
            test_nchw: false,
            source_note: "SDXL L2 ResNet 3x3 backward dW",
        },
        ConvCaseSpec {
            name: "sdxl_up_l2_heavy_bf16",
            direction: ConvDirection::Forward,
            n: 1,
            c_in: 1280,
            h: 64,
            w: 64,
            c_out: 1280,
            kh: 3,
            kw: 3,
            stride: [1, 1],
            padding: [1, 1],
            dilation: [1, 1],
            with_bias: true,
            dtype: DtypeSpec::Bf16,
            test_nchw: true,
            source_note: "SDXL Up L2->L1 Upsample2D (heaviest conv)",
        },
        ConvCaseSpec {
            name: "sdxl_head_co4_bf16",
            direction: ConvDirection::Forward,
            n: 1,
            c_in: 320,
            h: 128,
            w: 128,
            c_out: 4,
            kh: 3,
            kw: 3,
            stride: [1, 1],
            padding: [1, 1],
            dilation: [1, 1],
            with_bias: true,
            dtype: DtypeSpec::Bf16,
            test_nchw: true,
            source_note: "SDXL output head (tiny C_out=4)",
        },
        ConvCaseSpec {
            name: "cosyvoice_mpd_5x1_bf16",
            direction: ConvDirection::Forward,
            n: 2,
            c_in: 128,
            h: 1387,
            w: 2,
            c_out: 512,
            kh: 5,
            kw: 1,
            stride: [3, 1],
            padding: [2, 0],
            dilation: [1, 1],
            with_bias: true,
            dtype: DtypeSpec::Bf16,
            test_nchw: true,
            source_note: "CosyVoice3 MPD 5x1 anisotropic stride=(3,1)",
        },
        ConvCaseSpec {
            name: "cosyvoice_mrsd_3x9_bf16",
            direction: ConvDirection::Forward,
            n: 2,
            c_in: 32,
            h: 209,
            w: 513,
            c_out: 32,
            kh: 3,
            kw: 9,
            stride: [1, 2],
            padding: [1, 4],
            dilation: [1, 1],
            with_bias: true,
            dtype: DtypeSpec::Bf16,
            test_nchw: true,
            source_note: "CosyVoice3 MRSD 3x9 rectangular",
        },
    ]
}

pub fn run_conv_suite(client: &Client, hw: &Hardware) -> Vec<ConvCaseResult> {
    let specs = scoreboard_conv_specs();
    let all_candidates = CubeStagedConvCandidate::list(hw);
    let mut results = Vec::with_capacity(specs.len());

    for spec in &specs {
        let (ho, wo) = spec.out_hw();
        eprintln!(
            "[conv] {} ({:?} N={} Cin={} H={} W={} Cout={} {}x{} {:?})",
            spec.name,
            spec.direction,
            spec.n,
            spec.c_in,
            spec.h,
            spec.w,
            spec.c_out,
            spec.kh,
            spec.kw,
            spec.dtype
        );
        let elem = spec.dtype.elem();
        let dtypes = matmul_elems_for(spec.dtype);
        let reading = if spec.dtype.is_tf32() {
            MatmulReading::RoundedTf32
        } else {
            MatmulReading::AsStored
        };
        let args = ConvolutionArgs {
            stride: spec.stride,
            padding: spec.padding,
            dilation: spec.dilation,
        };
        let windows = args.windows();

        // Allocate NHWC contiguous tensors
        let x_nhwc = upload_contiguous(client, &[spec.n, spec.h, spec.w, spec.c_in], elem, 501);
        let w_ohwi = upload_contiguous(
            client,
            &[spec.c_out, spec.kh, spec.kw, spec.c_in],
            elem,
            502,
        );
        let b_vec = if spec.with_bias {
            Some(upload_contiguous(client, &[spec.c_out], elem, 503))
        } else {
            None
        };
        let y_nhwc = upload_contiguous(client, &[spec.n, ho, wo, spec.c_out], elem, 504);
        let out_nhwc = match spec.direction {
            ConvDirection::Forward => {
                empty_contiguous_handle(client, &[spec.n, ho, wo, spec.c_out], elem)
            }
            ConvDirection::BackwardData => {
                empty_contiguous_handle(client, &[spec.n, spec.h, spec.w, spec.c_in], elem)
            }
            ConvDirection::BackwardWeight => {
                empty_contiguous_handle(client, &[spec.c_out, spec.kh, spec.kw, spec.c_in], elem)
            }
        };

        let make_tensors = |x_h: &TensorHandle,
                            out_h: &TensorHandle|
         -> Result<ConvTensors, cubecl::tile::launch::Decline> {
            let ct = match spec.direction {
                ConvDirection::Forward => ConvTensors::forward(
                    client,
                    InputBinding::new(x_h.clone().binding(), elem),
                    InputBinding::new(w_ohwi.clone().binding(), elem),
                    b_vec
                        .as_ref()
                        .map(|b| InputBinding::new(b.clone().binding(), elem)),
                    out_h.clone().binding(),
                    &windows,
                    dtypes.clone(),
                ),
                ConvDirection::BackwardData => ConvTensors::backward_data(
                    client,
                    InputBinding::new(y_nhwc.clone().binding(), elem),
                    InputBinding::new(w_ohwi.clone().binding(), elem),
                    out_h.clone().binding(),
                    &windows,
                    dtypes.clone(),
                ),
                ConvDirection::BackwardWeight => ConvTensors::backward_weight(
                    client,
                    InputBinding::new(x_h.clone().binding(), elem),
                    InputBinding::new(y_nhwc.clone().binding(), elem),
                    out_h.clone().binding(),
                    &windows,
                    dtypes.clone(),
                ),
            }?;
            Ok(ct.with_reading(reading))
        };

        let tensors = match make_tensors(&x_nhwc, &out_nhwc) {
            Ok(t) => t,
            Err(e) => {
                results.push(ConvCaseResult {
                    name: spec.name.into(),
                    source_note: spec.source_note.into(),
                    direction: spec.direction,
                    shape: [
                        spec.n,
                        spec.c_in,
                        spec.h,
                        spec.w,
                        spec.c_out,
                        spec.kh * 10 + spec.kw,
                    ],
                    kernel_hw: [spec.kh, spec.kw],
                    stride: spec.stride,
                    padding: spec.padding,
                    with_bias: spec.with_bias,
                    dtype: spec.dtype,
                    candidates_listed: all_candidates.len(),
                    candidates_deduped: 0,
                    prep_total_us: 0.0,
                    nhwc_base_name: None,
                    nhwc_base_cold_compile_ms: 0.0,
                    nhwc_base_timing: None,
                    nhwc_best_name: None,
                    nhwc_best_timing: None,
                    nhwc_best_accuracy: None,
                    nchw_strided_view_status: None,
                    nchw_strided_view_gpu_median_us: None,
                    nchw_converted_e2e_gpu_median_us: None,
                    nchw_transpose_overhead_us: None,
                    status: format!("admit_declined: {e}"),
                });
                continue;
            }
        };

        let key = CubeStagedConvTuneKey::of(&tensors, hw);
        let t_prep = Instant::now();
        let mut unique: Vec<(CubeStagedConvCandidate, CubeStagedConvPrepared)> = Vec::new();
        for c in &all_candidates {
            if let Some(p) = c.prepared(&key) {
                if unique.iter().any(|(_, ex)| ex == &p) {
                    continue;
                }
                unique.push((c.clone(), p));
            }
        }
        let prep_total_us = t_prep.elapsed().as_secs_f64() * 1e6;

        // Measure base candidate (index 0) and sweep up to 16 deduplicated candidates
        let mut base_name = None;
        let mut base_cold_ms = 0.0;
        let mut base_timing = None;
        let mut best_cand_idx: Option<usize> = None;
        let mut best_med_us = f64::INFINITY;

        for (i, (c, _)) in unique.iter().take(8).enumerate() {
            sync_client(client);
            let t_c = Instant::now();
            let res = c.launch(tensors.clone());
            sync_client(client);
            let cold_ms = t_c.elapsed().as_secs_f64() * 1e3;
            if res.is_ok() {
                let st = benchmark_op(client, 2, 5, 0, || {
                    c.launch(tensors.clone()).expect("conv launch");
                });
                if i == 0 || base_name.is_none() {
                    base_name = Some(format!("{}", c.settings()));
                    base_cold_ms = cold_ms;
                    base_timing = Some(st.clone());
                }
                if st.gpu_median_us < best_med_us {
                    best_med_us = st.gpu_median_us;
                    best_cand_idx = Some(i);
                }
            }
        }

        let (best_name, best_timing, best_acc) = if let Some(bi) = best_cand_idx {
            let (ref c, _) = unique[bi];
            c.launch(tensors.clone()).expect("best conv");
            sync_client(client);
            let st = benchmark_op(client, 2, 7, 0, || {
                c.launch(tensors.clone()).expect("best conv bench");
            });
            let acc = if spec.direction == ConvDirection::Forward {
                let raw = client.read_one(out_nhwc.handle.clone()).expect("read conv");
                let got = decode_bytes_f64(&raw, elem);
                let samples = sample_conv_forward_ref(spec);
                Some(check_accuracy_against_samples(&got, &samples))
            } else {
                None
            };
            (Some(format!("{}", c.settings())), Some(st), acc)
        } else {
            (None, None, None)
        };

        // Optional NCHW comparison (strided-view zero-copy vs explicit transpose-to-NHWC + conv + transpose-back)
        let mut nchw_strided_status = None;
        let mut nchw_strided_us = None;
        let mut nchw_conv_e2e_us = None;
        let mut nchw_transpose_us = None;

        if spec.test_nchw && spec.direction == ConvDirection::Forward {
            if let Some(bi) = best_cand_idx {
                let (ref best_c, _) = unique[bi];
                // 1. NCHW zero-copy strided view: backing buffer is [N, C, H, W], viewed as [N, H, W, C]
                let x_nchw_buf =
                    upload_contiguous(client, &[spec.n, spec.c_in, spec.h, spec.w], elem, 601);
                let y_nchw_buf =
                    empty_contiguous_handle(client, &[spec.n, spec.c_out, ho, wo], elem);

                let x_perm = TensorHandle::from_metadata(
                    x_nchw_buf.handle.clone(),
                    Metadata::new(
                        Shape::from(vec![spec.n, spec.h, spec.w, spec.c_in]),
                        Strides::from(vec![
                            spec.c_in * spec.h * spec.w,
                            spec.w,
                            1,
                            spec.h * spec.w,
                        ]),
                    ),
                    elem,
                );
                let y_perm = TensorHandle::from_metadata(
                    y_nchw_buf.handle.clone(),
                    Metadata::new(
                        Shape::from(vec![spec.n, ho, wo, spec.c_out]),
                        Strides::from(vec![spec.c_out * ho * wo, wo, 1, ho * wo]),
                    ),
                    elem,
                );

                match make_tensors(&x_perm, &y_perm) {
                    Ok(t_strided) => {
                        // Try best candidate or fall back to first serving candidate
                        let runner = if best_c.launch(t_strided.clone()).is_ok() {
                            Some(best_c.clone())
                        } else {
                            all_candidates
                                .iter()
                                .find(|c| c.launch(t_strided.clone()).is_ok())
                                .cloned()
                        };
                        if let Some(rc) = runner {
                            let st = benchmark_op(client, 2, 7, 0, || {
                                rc.launch(t_strided.clone()).expect("strided nchw conv");
                            });
                            nchw_strided_status = Some(format!("ok ({})", rc.settings()));
                            nchw_strided_us = Some(st.gpu_median_us);
                        } else {
                            nchw_strided_status = Some("all_candidates_declined".into());
                        }
                    }
                    Err(e) => {
                        nchw_strided_status = Some(format!("admit_declined: {e}"));
                    }
                }

                // 2. Full NCHW end-to-end with explicit transpose NCHW->NHWC + conv + NHWC->NCHW
                let x_tmp_nhwc =
                    empty_contiguous_handle(client, &[spec.n, spec.h, spec.w, spec.c_in], elem);
                let y_tmp_nhwc =
                    empty_contiguous_handle(client, &[spec.n, ho, wo, spec.c_out], elem);
                let t_nhwc_conv = make_tensors(&x_tmp_nhwc, &y_tmp_nhwc).expect("tmp nhwc");
                let st_trans = benchmark_op(client, 2, 7, 0, || {
                    launch_transpose_4d(
                        client,
                        &x_nchw_buf,
                        &x_tmp_nhwc,
                        spec.n,
                        spec.c_in,
                        spec.h,
                        spec.w,
                        elem,
                        true,
                    );
                    launch_transpose_4d(
                        client,
                        &y_tmp_nhwc,
                        &y_nchw_buf,
                        spec.n,
                        spec.c_out,
                        ho,
                        wo,
                        elem,
                        false,
                    );
                });
                let st_e2e = benchmark_op(client, 2, 7, 0, || {
                    launch_transpose_4d(
                        client,
                        &x_nchw_buf,
                        &x_tmp_nhwc,
                        spec.n,
                        spec.c_in,
                        spec.h,
                        spec.w,
                        elem,
                        true,
                    );
                    best_c.launch(t_nhwc_conv.clone()).expect("e2e nhwc conv");
                    launch_transpose_4d(
                        client,
                        &y_tmp_nhwc,
                        &y_nchw_buf,
                        spec.n,
                        spec.c_out,
                        ho,
                        wo,
                        elem,
                        false,
                    );
                });
                nchw_transpose_us = Some(st_trans.gpu_median_us);
                nchw_conv_e2e_us = Some(st_e2e.gpu_median_us);
            }
        }

        results.push(ConvCaseResult {
            name: spec.name.into(),
            source_note: spec.source_note.into(),
            direction: spec.direction,
            shape: [
                spec.n,
                spec.c_in,
                spec.h,
                spec.w,
                spec.c_out,
                spec.kh * 10 + spec.kw,
            ],
            kernel_hw: [spec.kh, spec.kw],
            stride: spec.stride,
            padding: spec.padding,
            with_bias: spec.with_bias,
            dtype: spec.dtype,
            candidates_listed: all_candidates.len(),
            candidates_deduped: unique.len(),
            prep_total_us,
            nhwc_base_name: base_name,
            nhwc_base_cold_compile_ms: base_cold_ms,
            nhwc_base_timing: base_timing,
            nhwc_best_name: best_name,
            nhwc_best_timing: best_timing,
            nhwc_best_accuracy: best_acc,
            nchw_strided_view_status: nchw_strided_status,
            nchw_strided_view_gpu_median_us: nchw_strided_us,
            nchw_converted_e2e_gpu_median_us: nchw_conv_e2e_us,
            nchw_transpose_overhead_us: nchw_transpose_us,
            status: if best_cand_idx.is_some() {
                "ok".into()
            } else {
                "no_candidate_launched".into()
            },
        });
    }

    results
}
