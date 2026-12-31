mod compiled_prep;
mod conv;
mod edges;
mod epilogue;
mod matmul;
mod util;

use std::env;
use std::fs;
use std::path::PathBuf;

use cubecl::cuda::CudaDevice;
use cubek_std::Hardware;
use serde::Serialize;

#[derive(Debug, Serialize)]
struct ProbeReport {
    schema_version: u32,
    device_index: usize,
    device_name: String,
    hardware_name: String,
    compiler_backend: &'static str,
    suite: String,
    matmul: Option<Vec<matmul::MatmulCaseResult>>,
    epilogue: Option<Vec<epilogue::EpilogueCaseResult>>,
    conv: Option<Vec<conv::ConvCaseResult>>,
    compiled_prep: Option<Vec<compiled_prep::DispatchComparison>>,
    edges_and_graphs: Option<edges::EdgeAndGraphSuite>,
    deep_matmul: Option<Vec<matmul::DeepCaseResult>>,
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut device_index: usize = 1; // default RTX 3080 (cuda:1)
    let mut out_path: Option<PathBuf> = None;
    let mut suite = "all".to_string();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--device" => {
                i += 1;
                device_index = args[i].parse().expect("valid --device index");
            }
            "--out" => {
                i += 1;
                out_path = Some(PathBuf::from(&args[i]));
            }
            "--suite" => {
                i += 1;
                suite = args[i].clone();
            }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }

    let cuda = CudaDevice::new(device_index);
    let client = cubecl::Device::Cuda(cuda).client();
    let hw = Hardware::from_client(&client);
    let hw_id = client.hardware_identity();
    eprintln!("Initialized CubeCL CUDA device {device_index}: {hw_id:?}");

    eprintln!("Warming GPU clocks...");
    util::warmup_gpu_clocks(&client);

    let run_all = suite == "all";
    let matmul_res = if run_all || suite == "matmul" {
        Some(matmul::run_matmul_suite(&client, &hw))
    } else {
        None
    };
    let epilogue_res = if run_all || suite == "epilogue" {
        Some(epilogue::run_epilogue_suite(&client, &hw))
    } else {
        None
    };
    let conv_res = if run_all || suite == "conv" {
        Some(conv::run_conv_suite(&client, &hw))
    } else {
        None
    };
    let compiled_res = if run_all || suite == "compiled" {
        Some(compiled_prep::run_compiled_prep_suite(&client, &hw))
    } else {
        None
    };
    let edges_res = if run_all || suite == "edges" {
        Some(edges::run_edge_and_graph_suite(&client, &hw))
    } else {
        None
    };
    let deep_res = if suite == "deep" {
        Some(matmul::run_deep_matmul_probe(&client, &hw))
    } else {
        None
    };

    let report = ProbeReport {
        schema_version: 1,
        device_index,
        device_name: client.name().to_string(),
        hardware_name: format!("{hw_id:?}"),
        compiler_backend: "cuda-cpp (NVRTC)",
        suite,
        matmul: matmul_res,
        epilogue: epilogue_res,
        conv: conv_res,
        compiled_prep: compiled_res,
        edges_and_graphs: edges_res,
        deep_matmul: deep_res,
    };

    let json = serde_json::to_string_pretty(&report).expect("serialize report");
    if let Some(path) = out_path {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent dirs");
        }
        fs::write(&path, &json).expect("write report JSON");
        eprintln!("Wrote report to {}", path.display());
    } else {
        println!("{json}");
    }
}
