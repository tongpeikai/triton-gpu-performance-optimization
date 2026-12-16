# Triton 3.6.0 port changelog

## Local compatibility port

- Adapted resource filtering, bounded autotuning and correctness admission to
  the 3.6.0 Autotuner API.
- Added per-configuration atomic timing cache and verified process-restart
  reuse.
- Added SingleFlight around synchronous JIT compilation.
- Reused the validated fused residual/RMSNorm/INT8 implementation.
