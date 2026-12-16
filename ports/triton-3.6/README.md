# Triton 3.6.0 optimization port

This is an isolated compatibility port of the optimization framework for the
locally installed Triton 3.6.0 Python/runtime/native combination. The original
checkout remains Triton 3.9.0 and is not overwritten.

The port includes resource-aware filtering, measurement budgets, fine-grained
autotune timing cache, JIT SingleFlight, correctness admission, GPU benchmark
diagnostics, and the fused residual-add/RMSNorm/INT8 kernel.

Run the runtime smoke test from the repository root:

```bash
python -m venv .venv-triton36
.venv-triton36/bin/python -m pip install -r ports/triton-3.6/requirements.txt
PYTHONPATH=ports/triton-3.6/python .venv-triton36/bin/python ports/triton-3.6/verify_runtime.py
```

The test must report `triton 3.6.0` through the port path. The native extension
and backend assets come from the matching installed 3.6.0 wheel; no native
binary is stored in this repository and no 3.9.0 binary is mixed in. Install a
CUDA-enabled PyTorch wheel separately when running the GPU checks.
