#!/usr/bin/env python3
"""Test skinny affine dp4a M=5 kernels (Q8_0 / Q5_K) vs engine GEMM + strided out."""
import os, sys, torch
if os.environ.get("VLLM_SITE_PACKAGES"):
    sys.path.insert(0, os.environ["VLLM_SITE_PACKAGES"])
import vllm._custom_ops as _ops
torch.ops.load_library(sys.argv[1])
dev = "cuda"
torch.manual_seed(3)
for bits, n_vals, out_op_name in [
    (8, 256, torch.ops.gguf_skinny_sm70.skinny_gguf_affine_q8dp4a_m5_out_sm70),
    (5, 32, torch.ops.gguf_skinny_sm70.skinny_gguf_affine_q5dp4a_m5_out_sm70),
]:
    op = getattr(
        torch.ops.gguf_skinny_sm70,
        f"skinny_gguf_affine_q{bits}dp4a_m5_sm70",
    )
    for N, K in [(256, 256), (256, 2048), (512, 2048)]:
        c = torch.randint(0, n_vals, (N, K), dtype=torch.uint8, device=dev)
        sc = (torch.rand(N, K // 32, device=dev) * 0.02 + 0.005).half()
        mn = (-torch.rand(N, K // 32, device=dev) * 0.03).half()
        w, st, meta = torch.ops._C.gguf_affine_sm70_prepare(c, sc, mn, bits, 32)
        W = (
            c.float() * sc.repeat_interleave(32, dim=1).float()
            + mn.repeat_interleave(32, dim=1)
        )
        x = (torch.randn(5, K, device=dev) * 0.5).half()
        ref = (x.float() @ W.T).half()
        a = op(x, w, st, bits, 32, N)
        diff = (a.float() - ref.float()).abs().max().item()
        rel = diff / (ref.float().abs().max().item() + 1e-6)
        big = torch.full((5, N + 37), -3.0, dtype=torch.float16, device=dev)
        view = big[:, 7 : 7 + N]
        out_op_name(view, x, w, st, bits, 32)
        od = (view.float() - a.float()).abs().max().item()
        sent = (int((big[:, :7] == -3).sum()), int((big[:, 7 + N :] == -3).sum()))
        print(
            f"Q{bits}dp4a N{N} K{K}: maxdiff={diff:.4g} rel={rel:.4g} "
            f"outdiff={od:.4g} sentinel={sent}"
        )
        assert rel < 0.01 and od == 0 and sent == (35, 150), (bits, N, K)
        assert meta is not None
print("PASS")
