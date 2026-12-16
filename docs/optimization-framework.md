# Triton GPU optimization framework

This checkout adds opt-in runtime primitives in `triton.runtime.optimization`,
the fused `triton.runtime.fusion_rmsnorm_int8` kernel, and CUDA-event reporting
in `triton.runtime.gpu_benchmark`. Existing autotuning is unchanged unless
`prune_configs_by` contains one of `resource_filter`, `budget`, or
`correctness_check`.

`resource_filter(config, named_args, **kwargs)` may return a boolean or a
`ResourceDecision`. Unknown compiler metadata is accepted; only deterministic
limits reject a candidate. `budget` accepts `max_measurements` and/or
`time_budget_s`. `correctness_check(config, args, kwargs)` must return a boolean
or `(boolean, reason)` and is run before timing.
Set `fine_grained_cache=True` in the same dictionary to cache each configuration
timing independently; adding or removing configurations then reuses unaffected
measurements. Corrupt individual entries are ignored and remeasured.

The fused kernel computes residual add, FP32 RMS normalization, and per-row
INT8 quantization with `scale=max(abs(y))/127` and scale 1 for an all-zero row.
It supports FP16/BF16 inputs, masked non-power-of-two hidden sizes up to 8192,
and returns `(int8, float32 scale)`. GPU performance claims require running the
benchmark on the modified checkout; CPU unit tests are not GPU evidence.

The fusion comparison can be reproduced with:

```bash
python benchmarks/optimization/bench_fusion_rmsnorm_int8.py --warmup 20 --reps 80
```
