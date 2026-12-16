import time
import torch
import triton
import triton.language as tl

MEASUREMENTS = 0

def count_bench(fn, quantiles):
    global MEASUREMENTS
    MEASUREMENTS += 1
    return triton.testing.do_bench(fn, warmup=2, rep=5, quantiles=quantiles)

@triton.autotune(
    configs=[triton.Config({'BLOCK': 128}, num_warps=2), triton.Config({'BLOCK': 256}, num_warps=4)],
    key=['n'],
    prune_configs_by={
        'budget': {'max_measurements': 1},
        'resource_filter': lambda config, named_args, **kwargs: config.num_warps <= 4,
        'correctness_check': lambda config, args, kwargs: True,
        'fine_grained_cache': True,
    },
    cache_results=True,
    do_bench=count_bench,
)
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, x + y, mask=mask)

def main():
    assert triton.__version__ == '3.6.0'
    x = torch.randn((1003,), device='cuda', dtype=torch.float32)
    y = torch.randn_like(x); out = torch.empty_like(x)
    started = time.perf_counter()
    add_kernel[lambda meta: (triton.cdiv(1003, meta['BLOCK']),)](x, y, out, 1003)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, x + y)
    print('port36 autotuner/runtime: PASS', add_kernel.best_config, 'measurements=', MEASUREMENTS,
          'wall_seconds=', time.perf_counter() - started, 'bench_seconds=', getattr(add_kernel, 'bench_time', 0.0))

if __name__ == '__main__': main()
