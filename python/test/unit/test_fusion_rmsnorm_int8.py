import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

from triton.runtime.fusion_rmsnorm_int8 import residual_rmsnorm_int8

@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_rmsnorm_quant_non_aligned(dtype):
    torch.manual_seed(0)
    x = torch.randn((3, 257), device="cuda", dtype=dtype)
    residual = torch.randn_like(x)
    weight = torch.randn((257,), device="cuda", dtype=dtype)
    q, scale = residual_rmsnorm_int8(x, residual, weight)
    z = x.float() + residual.float()
    y = z * torch.rsqrt((z * z).mean(-1, keepdim=True) + 1e-5) * weight.float()
    ref_scale = y.abs().amax(-1) / 127
    ref_q = torch.round(y / ref_scale[:, None]).clamp(-128, 127).to(torch.int8)
    assert torch.equal(q, ref_q)
    assert torch.allclose(scale, ref_scale, rtol=1e-5, atol=1e-6)
