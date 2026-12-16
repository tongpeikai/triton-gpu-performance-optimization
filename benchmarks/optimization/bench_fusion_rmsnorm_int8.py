"""Reproducible RTX benchmark for the checkout's fused RMSNorm kernel.

Run with the checkout's Python path and a CUDA-enabled Triton environment:
  python benchmarks/optimization/bench_fusion_rmsnorm_int8.py --reps 80
"""
import argparse, importlib.util, json, statistics, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "python" / "triton" / "runtime" / "fusion_rmsnorm_int8.py"
spec = importlib.util.spec_from_file_location("checkout_fusion", SRC)
fusion = importlib.util.module_from_spec(spec); spec.loader.exec_module(fusion)

def eager(x, residual, weight, eps=1e-5):
    z = x.float() + residual.float()
    y = z * torch.rsqrt((z * z).mean(-1, keepdim=True) + eps) * weight.float()
    scale = y.abs().amax(-1) / 127
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    return torch.round(y / scale[:, None]).clamp(-128, 127).to(torch.int8), scale

def measure(fn, args, warmup, reps):
    for _ in range(warmup): fn(*args)
    torch.cuda.synchronize(); values = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
        start.record(); fn(*args); end.record(); end.synchronize()
        values.append(start.elapsed_time(end))
    values.sort(); return {"p50_ms": values[len(values)//2], "p95_ms": values[int(.95*len(values))-1],
                          "p99_ms": values[int(.99*len(values))-1], "mean_ms": statistics.fmean(values)}

def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--warmup", type=int, default=20); parser.add_argument("--reps", type=int, default=80)
    args = parser.parse_args()
    if not torch.cuda.is_available(): raise SystemExit("CUDA is required")
    torch.manual_seed(123); records = []
    for tokens, hidden in ((16, 768), (128, 2048), (512, 4096)):
        x = torch.randn((tokens, hidden), device="cuda", dtype=torch.float16); residual = torch.randn_like(x)
        weight = torch.randn((hidden,), device="cuda", dtype=torch.float16)
        reference = eager(x, residual, weight)
        fused = fusion.residual_rmsnorm_int8(x, residual, weight)
        nonfused = fusion.residual_rmsnorm_int8_nonfused(x, residual, weight)
        torch.cuda.synchronize()
        for name, fn, output, kernels in (("pytorch_eager", eager, reference, "logical_chain"),
                                           ("triton_nonfused", fusion.residual_rmsnorm_int8_nonfused, nonfused, 2),
                                           ("triton_fused", fusion.residual_rmsnorm_int8, fused, 1)):
            timing = measure(fn, (x, residual, weight), args.warmup, args.reps)
            timing.update({"case": name, "tokens": tokens, "hidden": hidden, "kernels": kernels,
                           "q_mismatch": int((output[0] != reference[0]).sum())})
            records.append(timing)
    print(json.dumps({"gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
                      "source": str(SRC), "warmup": args.warmup, "reps": args.reps,
                      "records": records}, indent=2))

if __name__ == "__main__": main()
