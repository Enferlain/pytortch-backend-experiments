# Spec Delta

## MODIFIED Requirements

### Requirement: torch.compile backend entry point

The package SHALL expose a `torch.compile(backend=...)` callable and `configure_backend(...)`
helper supporting physical-plan policies (`first_use`, `baseline`, diagnostics), fallback policies
(`strict` default, `graceful`), `cpu_policy`, `mode` (`"default"`, `"reduce-overhead"`), supported
`options` (`triton.cudagraphs`, etc.), and a `reset()` hook for CUDA graph trees. Unsupported modes
or options SHALL raise an explicit policy error rather than being silently ignored.

#### Scenario: Compile with the default policy

- **WHEN** a supported function is compiled with the package backend and called
- **THEN** its generated kernels execute through the runtime with CUDA graphs off by default, and the results match eager PyTorch under the established numerical policy

#### Scenario: Compile with mode="reduce-overhead" or cudagraph options

- **WHEN** a supported CUDA function is compiled with `torch.compile(fn, backend=compile_backend, mode="reduce-overhead")` or `options={"triton.cudagraphs": True}`
- **THEN** Inductor's CUDA graph capture and replay are enabled for the compiled graph, and outputs match eager PyTorch

#### Scenario: Unsupported mode or option rejected explicitly

- **WHEN** compilation requests an unsupported `mode` (such as `"max-autotune"` or `"max-autotune-no-cudagraphs"`) or an unsupported optimization option (such as `options={"max_autotune": True}` or `options={"combo_kernels": True}`), or specifies both `mode` and `options`
- **THEN** compilation raises an explicit error naming the unsupported mode or option rather than silently dropping it

#### Scenario: Compile with explicit graceful fallback

- **WHEN** a function containing both supported CUDA operations and a recognized unsupported capability is compiled with `fallback="graceful"`
- **THEN** the supported portions execute through CubeCL, the unsupported portion executes through a documented GIL-free, Triton-free fallback path with structured provenance, and the outputs match eager PyTorch
