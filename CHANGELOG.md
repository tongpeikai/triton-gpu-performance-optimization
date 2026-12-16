# Changelog

## Local optimization framework (unreleased)

- Added opt-in resource-aware filtering, bounded autotuning, and correctness
  admission hooks to the runtime autotuner.
- Added fine-grained atomic timing cache and process-local SingleFlight helper.
- Added fused residual-add/RMSNorm/per-row INT8 Triton kernel.
- Added CUDA-event percentile and regression primitives.
- Added an isolated Triton 3.6.0 compatibility port with matching native
  runtime validation on RTX 5080.
- Added corrected speedup calculations and final acceptance metrics for
  resources, budgets, cache reuse, SingleFlight, correctness, and regression.
