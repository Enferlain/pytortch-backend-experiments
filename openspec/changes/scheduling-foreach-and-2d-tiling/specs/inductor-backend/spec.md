# Spec Delta

## MODIFIED Requirements

### Requirement: torch.compile backend entry point

The package SHALL expose `torch.compile(backend=...)` and `configure_backend(...)` supporting
physical-plan, fallback, and CPU policies, modes (`"default"`, `"reduce-overhead"`,
`"max-autotune"`, `"max-autotune-no-cudagraphs"`), CUDA graph, template autotuning, and
`combo_kernels` scheduling options, and a `reset()` hook. Unsupported modes or options SHALL raise
an explicit error. Ordinary vendor-library execution (`inductor_extern`) SHALL be a valid
realization distinct from fallback.

#### Scenario: Compile with the default policy

- **WHEN** a supported function is compiled with the package backend and called
- **THEN** its generated kernels execute through the runtime with CUDA graphs off by default, ordinary vendor-library contractions are valid realizations (`inductor_extern`), and the results match eager PyTorch under the established numerical policy

#### Scenario: Compile with mode="reduce-overhead" or cudagraph options

- **WHEN** a supported CUDA function is compiled with `torch.compile(fn, backend=compile_backend, mode="reduce-overhead")` or `options={"triton.cudagraphs": True}`
- **THEN** Inductor's CUDA graph capture and replay are enabled for the compiled graph, and outputs match eager PyTorch

#### Scenario: Compile with max-autotune modes or template autotuning options

- **WHEN** a supported CUDA function containing matmul or convolution operations is compiled with `mode="max-autotune"`, `mode="max-autotune-no-cudagraphs"`, or `options={"max_autotune": True}` / `options={"max_autotune_gemm": True}`
- **THEN** compilation succeeds without importing Triton, runs GIL-free template selection comparing CubeK templates against vendor-library realizations, and matches eager PyTorch

#### Scenario: Compile with combo_kernels option

- **WHEN** a supported CUDA function is compiled with `options={"combo_kernels": True}`
- **THEN** Inductor horizontal combo-kernel fusion is enabled for eligible pointwise nodes without importing Triton, and outputs match eager PyTorch

#### Scenario: Unsupported mode or option rejected explicitly

- **WHEN** compilation requests an unsupported `mode` or an unsupported optimization option (such as `options={"max_autotune_pointwise": True}`), or specifies both `mode` and `options`
- **THEN** compilation raises an explicit error naming the unsupported mode or option rather than silently dropping it

#### Scenario: Compile with explicit graceful fallback

- **WHEN** a function containing both supported CUDA operations and a recognized unsupported capability is compiled with `fallback="graceful"`
- **THEN** the supported portions execute through CubeCL (including valid `inductor_extern` vendor contractions), the unsupported portion executes through a documented GIL-free, Triton-free fallback path with structured provenance, and the outputs match eager PyTorch
