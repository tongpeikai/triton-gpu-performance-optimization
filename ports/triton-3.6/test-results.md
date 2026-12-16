# Triton 3.6.0 port verification

Environment: WSL2, NVIDIA GeForce RTX 5080, 16,303 MiB, compute capability
12.0, CUDA 12.8, PyTorch 2.11.0+cu128, Triton 3.6.0 native wheel.

- Port import: `triton.__version__ == 3.6.0`; Python modules resolve under
  `ports/triton-3.6/python/triton`.
- Autotuner budget: two candidate configurations, `max_measurements=1`, actual
  benchmark calls: 1; non-aligned 1003-element add result passed.
- Incremental disk cache: first isolated process measured 1 configuration;
  second process measured 0 configurations and selected the cached result.
- Fused Kernel: FP16 and BF16, shape 3×257; fused and two-kernel baseline
  outputs matched exactly for the tested inputs.

These are port results and are intentionally separate from the Triton 3.9.0
checkout results under `docs/`.
