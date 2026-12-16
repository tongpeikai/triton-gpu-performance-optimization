"""Residual-add/RMSNorm/per-row INT8 quantization Triton kernel.

The kernel is intentionally opt-in and contains no model-specific assumptions.
Inputs are [rows, hidden] fp16/bf16 tensors; reduction and scale computation use
fp32.  A power-of-two BLOCK_SIZE is selected by the launcher and masked for
non-aligned hidden sizes.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def _residual_rmsnorm_quant(x_ptr, r_ptr, w_ptr, q_ptr, s_ptr,
                           rows, hidden, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < hidden
    x = tl.load(x_ptr + row * hidden + offs, mask=mask, other=0).to(tl.float32)
    r = tl.load(r_ptr + row * hidden + offs, mask=mask, other=0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0).to(tl.float32)
    z = x + r
    inv = tl.rsqrt(tl.sum(z * z, axis=0) / hidden + eps)
    y = z * inv * w
    amax = tl.max(tl.abs(y), axis=0)
    scale = tl.where(amax > 0, amax / 127.0, 1.0)
    q = tl.extra.libdevice.round(y / scale)
    q = tl.maximum(tl.minimum(q, 127.0), -128.0)
    tl.store(q_ptr + row * hidden + offs, q.to(tl.int8), mask=mask)
    # Use a tensor mask so exactly one logical element performs the scalar
    # store; no lane-varying scalar control flow is introduced.
    tl.store(s_ptr + row + offs * 0, scale, mask=(offs == 0))

@triton.jit
def _residual_add(x_ptr, r_ptr, z_ptr, rows, hidden, BLOCK: tl.constexpr):
    row = tl.program_id(0); offs = tl.arange(0, BLOCK); mask = offs < hidden
    x = tl.load(x_ptr + row * hidden + offs, mask=mask, other=0).to(tl.float32)
    r = tl.load(r_ptr + row * hidden + offs, mask=mask, other=0).to(tl.float32)
    tl.store(z_ptr + row * hidden + offs, x + r, mask=mask)

@triton.jit
def _rmsnorm_quant(z_ptr, w_ptr, q_ptr, s_ptr, rows, hidden, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0); offs = tl.arange(0, BLOCK); mask = offs < hidden
    z = tl.load(z_ptr + row * hidden + offs, mask=mask, other=0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(z * z, axis=0) / hidden + eps); y = z * inv * w
    amax = tl.max(tl.abs(y), axis=0); scale = tl.where(amax > 0, amax / 127.0, 1.0)
    q = tl.maximum(tl.minimum(tl.extra.libdevice.round(y / scale), 127.0), -128.0)
    tl.store(q_ptr + row * hidden + offs, q.to(tl.int8), mask=mask)
    tl.store(s_ptr + row + offs * 0, scale, mask=(offs == 0))

def residual_rmsnorm_int8(x, residual, weight, eps=1e-5):
    """Run the fused kernel and return ``(int8_output, per_row_scale)``.

    The launcher rejects unsupported devices/shapes rather than silently
    changing semantics. BLOCK_SIZE is capped at 8192 to bound register use.
    """
    if not (x.is_cuda and residual.is_cuda and weight.is_cuda):
        raise RuntimeError("residual_rmsnorm_int8 requires CUDA tensors")
    if x.ndim != 2 or residual.shape != x.shape or weight.ndim != 1 or weight.numel() != x.shape[1]:
        raise ValueError("expected x/residual [rows, hidden] and weight [hidden]")
    if x.dtype not in (torch.float16, torch.bfloat16) or residual.dtype != x.dtype:
        raise TypeError("x and residual must be float16 or bfloat16")
    hidden = x.shape[1]
    if hidden > 8192:
        raise ValueError("hidden size > 8192 is outside the fused kernel support range")
    block = min(8192, max(16, triton.next_power_of_2(hidden)))
    q = torch.empty_like(x, dtype=torch.int8)
    scale = torch.empty((x.shape[0],), device=x.device, dtype=torch.float32)
    _residual_rmsnorm_quant[(x.shape[0],)](x, residual, weight, q, scale, x.shape[0], hidden, eps, BLOCK=block,
                                           num_warps=min(16, max(1, block // 256)))
    return q, scale

def residual_rmsnorm_int8_nonfused(x, residual, weight, eps=1e-5):
    """Two-kernel Triton baseline retaining a FP32 residual intermediate."""
    if not (x.is_cuda and residual.is_cuda and weight.is_cuda):
        raise RuntimeError("residual_rmsnorm_int8_nonfused requires CUDA tensors")
    if x.ndim != 2 or residual.shape != x.shape or weight.ndim != 1 or weight.numel() != x.shape[1]:
        raise ValueError("expected x/residual [rows, hidden] and weight [hidden]")
    hidden = x.shape[1]
    if hidden > 8192: raise ValueError("hidden size > 8192 is outside support")
    block = min(8192, max(16, triton.next_power_of_2(hidden)))
    z = torch.empty(x.shape, device=x.device, dtype=torch.float32)
    q = torch.empty_like(x, dtype=torch.int8); scale = torch.empty((x.shape[0],), device=x.device, dtype=torch.float32)
    grid = (x.shape[0],)
    _residual_add[grid](x, residual, z, x.shape[0], hidden, BLOCK=block, num_warps=min(16, max(1, block // 256)))
    _rmsnorm_quant[grid](z, weight, q, scale, x.shape[0], hidden, eps, BLOCK=block,
                         num_warps=min(16, max(1, block // 256)))
    return q, scale
