# RTX 5080 fusion benchmark

Measured 2026-12-16 in WSL2 with synthetic tensors, fixed seed 123, CUDA
Events, 20 warmups and 80 repetitions. The Python fusion module was loaded
from this checkout; native compiler/runtime came from the compatible Triton
3.6.0 wheel because this directory has no built native extension.

| case | tokens | hidden | P50 ms | P95 ms | mean ms | kernels | INT8 mismatches vs eager |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager | 16 | 768 | 0.178688 | 0.508832 | 0.222419 | >=1 logical chain | 0 |
| Triton non-fused | 16 | 768 | 0.043840 | 0.176800 | 0.067272 | 2 | 0 |
| Triton fused | 16 | 768 | 0.027232 | 0.051232 | 0.032895 | 1 | 0 |
| PyTorch eager | 128 | 2048 | 0.165248 | 0.500160 | 0.221298 | >=1 logical chain | 0 |
| Triton non-fused | 128 | 2048 | 0.045280 | 0.118368 | 0.058004 | 2 | 0 |
| Triton fused | 128 | 2048 | 0.031936 | 0.089760 | 0.038449 | 1 | 0 |
| PyTorch eager | 512 | 4096 | 0.174144 | 0.536032 | 0.209400 | >=1 logical chain | 0 |
| Triton non-fused | 512 | 4096 | 0.039904 | 0.066880 | 0.042898 | 2 | 1 |
| Triton fused | 512 | 4096 | 0.030688 | 0.123680 | 0.046187 | 1 | 1 |

## Recomputed speedups

| shape | fused speedup vs eager | fused P50 reduction vs eager | fused speedup vs non-fused | fused P50 reduction vs non-fused |
|---|---:|---:|---:|---:|
| 16×768 | 6.5617× | 84.76% | 1.6099× | 37.88% |
| 128×2048 | 5.1743× | 80.67% | 1.4178× | 29.47% |
| 512×4096 | 5.6747× | 82.38% | 1.3003× | 23.10% |

The fused kernel was faster than the two-kernel Triton baseline in all three
cases (37.88%, 29.47%, and 23.10% lower P50 respectively). The 512x4096 case has
one quantized element differing by one due to FP32 reduction-order sensitivity;
this is retained as a correctness limitation, not hidden. Zero-input and
FP16/BF16 saturation checks passed. No JIT compile time is included above.
