"""GPU numerical test for the fused HC decode kernels (patch12 / ext v12).

Run with the 1Cat runtime python on a V100, e.g.:
  CUDA_VISIBLE_DEVICES=1 <runtime>/env/bin/python test-hc-fused.py <ext.so>
"""
import os
import sys

import torch

so = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("EXT_SO")
if not so:
    sys.exit("usage: test-hc-fused.py <gguf_skinny_sm70.so> (or set EXT_SO)")
torch.ops.load_library(so)

down_op = torch.ops.gguf_skinny_sm70.skinny_gguf_hc_down_silu_inject_sm70
up_op = torch.ops.gguf_skinny_sm70.skinny_gguf_hc_up_gate_mix_sm70

torch.manual_seed(0)
dev = "cuda"


def ref_project(xn, down_w, up_w, use_combine):
    down_out = torch.nn.functional.linear(xn, down_w)
    if use_combine:
        lora = down_out[:, :256].contiguous()
        injection = down_out[:, 256:260].contiguous()
    else:
        lora = down_out
        injection = torch.empty((xn.shape[0], 0), dtype=torch.float16, device=xn.device)
    lora = (lora.float() / 4.0)
    lora = (lora * torch.sigmoid(lora)).half()
    gate = torch.nn.functional.linear(lora, up_w)
    # hc_gate_mix: sum_s sigmoid(gate_s) * x_s / 4, fp16 output
    xg = xn.float().view(xn.shape[0], 4, 2048)
    gg = gate.float().view(xn.shape[0], 4, 2048)
    block = (torch.sigmoid(gg) * xg).sum(dim=1).div(4.0).half()
    return block, injection


def report(tag, a, b):
    d = (a.float() - b.float()).abs()
    print(f"{tag}: max={d.max().item():.5f} mean={d.mean().item():.6f} "
          f"cos={torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item():.7f}")
    return d.max().item()


worst = 0.0
for m in range(1, 11):
    for use_combine in (True, False):
        xn = (torch.randn(m, 8192, device=dev, dtype=torch.float16) * 0.5)
        n_down = 272 if use_combine else 256
        down_w = (torch.randn(n_down, 8192, device=dev, dtype=torch.float16) * 0.02)
        up_w = (torch.randn(8192, 256, device=dev, dtype=torch.float16) * 0.02)
        lora, inj = down_op(xn, down_w, use_combine)
        block = up_op(xn, lora, up_w)
        assert lora.shape == (m, 256) and lora.dtype == torch.float16
        assert inj.shape == (m, 4 if use_combine else 0)
        assert block.shape == (m, 2048) and block.dtype == torch.float16
        ref_block, ref_inj = ref_project(xn, down_w, up_w, use_combine)
        e1 = report(f"M={m} comb={int(use_combine)} block", block, ref_block)
        worst = max(worst, e1)
        if use_combine:
            e2 = report(f"M={m} comb={int(use_combine)} inj", inj, ref_inj)
            worst = max(worst, e2)
print("WORST", worst)
assert worst < 2e-2, f"numerical mismatch too large: {worst}"
print("PASS")
