"""Small CUDA-event benchmark and regression primitives."""
from __future__ import annotations
import csv, json, math, statistics, time

def percentile(values, p):
    if not values: raise ValueError("empty sample set")
    x = sorted(values); k = (len(x)-1) * p / 100; lo = math.floor(k); hi = math.ceil(k)
    return x[lo] if lo == hi else x[lo] + (x[hi]-x[lo]) * (k-lo)

def cuda_event_benchmark(fn, warmup=25, rep=100, batch=1):
    import torch
    if not torch.cuda.is_available(): raise RuntimeError("CUDA is unavailable")
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(rep):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(batch): fn()
        end.record(); end.synchronize(); samples.append(start.elapsed_time(end) / batch)
    return {"p50_ms": percentile(samples, 50), "p95_ms": percentile(samples, 95),
            "p99_ms": percentile(samples, 99), "mean_ms": statistics.fmean(samples),
            "samples": samples, "warmup": warmup, "rep": rep, "batch": batch}

def regression(baseline, current, threshold=0.05):
    ratio = current["p50_ms"] / baseline["p50_ms"]
    return {"regressed": ratio > 1 + threshold, "ratio": ratio, "threshold": threshold}

def diagnose_bottleneck(*, measured_bandwidth_gbps=None, theoretical_bandwidth_gbps=None,
                        measured_tflops=None, theoretical_tflops=None,
                        registers_per_thread=None, register_limit=None,
                        shared_memory_bytes=None, shared_memory_limit=None):
    """Return evidence-labelled bottleneck hints; never presents estimates as counters."""
    evidence = []
    if measured_bandwidth_gbps is not None and theoretical_bandwidth_gbps:
        ratio = measured_bandwidth_gbps / theoretical_bandwidth_gbps
        if ratio < .55: evidence.append({"kind": "memory_bandwidth", "source": "measured_vs_theoretical",
                                         "utilization": ratio})
    if measured_tflops is not None and theoretical_tflops:
        ratio = measured_tflops / theoretical_tflops
        if ratio < .55: evidence.append({"kind": "compute_throughput", "source": "measured_vs_theoretical",
                                         "utilization": ratio})
    if registers_per_thread is not None and register_limit and registers_per_thread > .8 * register_limit:
        evidence.append({"kind": "register_pressure", "source": "compiler_metadata",
                         "utilization": registers_per_thread / register_limit})
    if shared_memory_bytes is not None and shared_memory_limit and shared_memory_bytes > .8 * shared_memory_limit:
        evidence.append({"kind": "shared_memory_pressure", "source": "compiler_metadata",
                         "utilization": shared_memory_bytes / shared_memory_limit})
    return evidence

def write_report(path, result):
    with open(path, "w", encoding="utf-8") as f: json.dump(result, f, indent=2, sort_keys=True)
