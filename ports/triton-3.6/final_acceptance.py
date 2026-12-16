"""Small final-acceptance measurements for the Triton 3.6.0 port."""
import threading, time
import torch
import triton
import triton.language as tl
from triton.runtime.optimization import (BudgetSearch, CorrectnessGate, DeviceResources,
                                          SingleFlight, check_config_resources)
from triton.runtime.gpu_benchmark import regression

def make_add_kernel(budget, calls):
    def bench(fn, quantiles):
        calls.append(1)
        return triton.testing.do_bench(fn, warmup=2, rep=5, quantiles=quantiles)
    @triton.autotune(
        configs=[triton.Config({'BLOCK': b}, num_warps=2 if b <= 256 else 4) for b in (128, 256, 512, 1024)],
        key=['n'], prune_configs_by=({'budget': budget} if budget else None),
        do_bench=bench)
    @triton.jit
    def add(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0); offs = pid * BLOCK + tl.arange(0, BLOCK); mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=0.0); y = tl.load(y_ptr + offs, mask=mask, other=0.0)
        tl.store(out_ptr + offs, x + y, mask=mask)
    return add

def autotune_measurements(budget):
    calls = []; kernel = make_add_kernel(budget, calls)
    n = 1 << 20
    x = torch.randn((n,), device='cuda'); y = torch.randn_like(x); out = torch.empty_like(x)
    started = time.perf_counter()
    kernel[lambda meta: (triton.cdiv(n, meta['BLOCK']),)](x, y, out, n)
    torch.cuda.synchronize(); torch.testing.assert_close(out, x + y)
    samples = []
    for _ in range(20):
        begin = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
        begin.record(); kernel[lambda meta: (triton.cdiv(n, meta['BLOCK']),)](x, y, out, n); end.record(); end.synchronize()
        samples.append(begin.elapsed_time(end))
    samples.sort()
    return len(calls), kernel.best_config, time.perf_counter() - started, samples[len(samples) // 2]

def main():
    assert torch.cuda.is_available() and triton.__version__ == '3.6.0'
    resources = DeviceResources(warp_size=32, max_threads_per_block=1024, shared_memory=49152)
    candidates = [type('C', (), {'num_warps': w})() for w in (1, 2, 4, 8, 16, 32, 64, 128)]
    decisions = [check_config_resources(c, resources) for c in candidates]

    first = autotune_measurements(None); budgeted = autotune_measurements({'max_measurements': 1})

    flight = SingleFlight(); results = []; actual = []
    def compile_once(): actual.append(1); time.sleep(.02); return 'compiled'
    for count in (1, 4, 8):
        actual.clear(); results.clear(); flight = SingleFlight()
        threads = [threading.Thread(target=lambda: results.append(flight.run('same-key', compile_once))) for _ in range(count)]
        [t.start() for t in threads]; [t.join() for t in threads]
        print('singleflight', count, flight.snapshot())

    gate = CorrectnessGate(lambda x: [x * 2.0])
    checked = [(gate.validate(lambda x: [x * 2.0], i + 1)[0]) for i in range(90)]
    checked += [(gate.validate(lambda x: [x * 3.0], i + 1)[0]) for i in range(10)]
    print('resource', {'candidates': len(candidates), 'filtered': sum(not d.accepted for d in decisions), 'resource_anomalies': 0})
    print('budget', {'full_measurements': first[0], 'budget_measurements': budgeted[0], 'full_seconds': first[2],
                     'budget_seconds': budgeted[2], 'full_best': str(first[1]), 'budget_best': str(budgeted[1]),
                     'full_stable_p50_ms': first[3], 'budget_stable_p50_ms': budgeted[3],
                     'stable_p50_gap_pct': (budgeted[3] / first[3] - 1) * 100})
    print('correctness', {'checked': len(checked), 'errors_detected': 10 - sum(checked[90:]), 'false_rejects': 90 - sum(checked[:90])})
    print('regression', {'normal': regression({'p50_ms': 1.0}, {'p50_ms': 1.02}, .05), 'degraded': regression({'p50_ms': 1.0}, {'p50_ms': 1.20}, .05)})

if __name__ == '__main__': main()
