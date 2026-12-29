"""GPU numerical test for the wmma HC decode kernels (patch25), M = 1..16.

The reference is the engine's canonical path for M > 5 (F.linear + hc_silu +
hc_gate_mix, every intermediate rounded to fp16), which patch 25 replaces for
M in 2..16.

Run with the 1Cat runtime python on a V100, e.g.:
  CUDA_VISIBLE_DEVICES=1 <runtime>/env/bin/python test-hc-wmma.py <gguf_skinny_sm70.so> [<so with the dp4a pair>] bench
The second .so is optional: when given, the patch-12 dp4a kernels (M <= 10) are
compared as well. Append "bench" for a steady-state timing table.
"""
import os
import sys
import time

import torch

so = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("EXT_SO")
if not so:
    sys.exit("usage: test-hc-wmma.py <gguf_skinny_sm70.so> [<dp4a .so>] [bench]")
torch.ops.load_library(so)
if len(sys.argv) > 2 and sys.argv[2] not in ("bench",):
    torch.ops.load_library(sys.argv[2])

ns = torch.ops.gguf_skinny_sm70
new_down = ns.skinny_gguf_hc_down_wmma_sm70
new_up = ns.skinny_gguf_hc_up_wmma_sm70
try:
    old_down = ns.skinny_gguf_hc_down_silu_inject_sm70
    old_up = ns.skinny_gguf_hc_up_gate_mix_sm70
except AttributeError:
    old_down = old_up = None

torch.manual_seed(0)
dev = "cuda"
HIDDEN, STREAMS, X, RANK = 2048, 4, 8192, 256


def canonical(xn, down_w, up_w, use_combine):
    """The engine path this replaces."""
    down_out = torch.nn.functional.linear(xn, down_w)
    if use_combine:
        lora = down_out[:, :RANK].contiguous()
        injection = down_out[:, RANK:RANK + STREAMS].contiguous()
    else:
        lora = down_out
        injection = xn.new_empty((xn.shape[0], 0))
    lora = (lora.float() / 4.0)
    lora = (lora * torch.sigmoid(lora)).half()
    gate = torch.nn.functional.linear(lora, up_w)
    xg = xn.float().view(-1, STREAMS, HIDDEN)
    gg = gate.float().view(-1, STREAMS, HIDDEN)
    block = (torch.sigmoid(gg) * xg).sum(dim=1).div(4.0).half()
    return lora, injection, block


def gate_mix(xn, lora, up_w):
    gate = torch.nn.functional.linear(lora, up_w)
    xg = xn.float().view(-1, STREAMS, HIDDEN)
    gg = gate.float().view(-1, STREAMS, HIDDEN)
    return (torch.sigmoid(gg) * xg).sum(dim=1).div(4.0).half()


def run(fn, secs=4.0):
    for _ in range(200):
        fn()
    torch.cuda.synchronize()
    t_end = time.time() + secs
    n = 0
    t0 = time.time()
    while time.time() < t_end:
        for _ in range(200):
            fn()
        torch.cuda.synchronize()
        n += 200
    return 1e6 * (time.time() - t0) / n


bench = "bench" in sys.argv[2:]
worst_new = worst_old = 0.0
for m in range(1, 17):
    for use_combine in (True, False):
        n_down = RANK + 16 if use_combine else RANK
        xn = torch.randn(m, X, device=dev, dtype=torch.float16) * 0.5
        down_w = torch.randn(n_down, X, device=dev, dtype=torch.float16) * 0.02
        up_w = torch.randn(X, RANK, device=dev, dtype=torch.float16) * 0.02
        lora, inj = new_down(xn, down_w, use_combine)
        block = new_up(xn, lora, up_w)
        r_lora, r_inj, r_block = canonical(xn, down_w, up_w, use_combine)
        assert lora.shape == (m, RANK) and lora.dtype == xn.dtype
        assert inj.shape == (m, STREAMS if use_combine else 0) and inj.dtype == xn.dtype
        assert block.shape == (m, HIDDEN) and block.dtype == xn.dtype
        assert torch.isfinite(block).all() and torch.isfinite(lora).all()
        e_down = (lora.float() - r_lora.float()).abs().max().item()
        e_block = (block.float() - r_block.float()).abs().max().item()
        e_inj = (inj.float() - r_inj.float()).abs().max().item() if use_combine else 0.0
        # up alone, fed the reference lora
        e_up = (new_up(xn, r_lora, up_w).float() - gate_mix(xn, r_lora, up_w).float()).abs().max().item()
        worst_new = max(worst_new, e_block, e_inj)
        e_old = float("nan")
        if old_down is not None and m <= 10:
            o_lora, o_inj = old_down(xn, down_w, use_combine)
            o_block = old_up(xn, o_lora, up_w)
            e_old = max(
                (o_block.float() - r_block.float()).abs().max().item(),
                (o_inj.float() - r_inj.float()).abs().max().item() if use_combine else 0.0,
            )
            worst_old = max(worst_old, e_old)
        if m in (1, 2, 5, 6, 7, 9, 10, 11, 13, 15, 16) or max(e_block, e_inj) >= 2e-2:
            print(f"M={m:2d} combine={int(use_combine)}: block {e_block:.2e} inject {e_inj:.2e} "
                  f"(lora {e_down:.2e}, up fed ref lora {e_up:.2e}) | dp4a pair {e_old:.2e}")
print(f"WORST wmma vs canonical {worst_new:.2e} | dp4a vs canonical {worst_old:.2e} (limit 2e-2)")
print("CORRECT", "PASS" if worst_new < 2e-2 else "FAIL")

if bench:
    lin = torch.nn.functional.linear
    for m in (1, 2, 5, 10, 16):
        xn = torch.randn(m, X, device=dev, dtype=torch.float16) * 0.5
        down_w = torch.randn(RANK + 16, X, device=dev, dtype=torch.float16) * 0.02
        up_w = torch.randn(X, RANK, device=dev, dtype=torch.float16) * 0.02
        lora = torch.randn(m, RANK, device=dev, dtype=torch.float16)
        nd = run(lambda: new_down(xn, down_w, True))
        nu = run(lambda: new_up(xn, lora, up_w))
        od = ou = float("nan")
        if old_down is not None and m <= 10:
            od = run(lambda: old_down(xn, down_w, True))
            ou = run(lambda: old_up(xn, lora, up_w))
        cd = run(lambda: lin(xn, down_w))
        cu = run(lambda: lin(lora, up_w))
        print(f"M={m:2d} down: wmma {nd:5.1f}us dp4a {od:5.1f} cublas fp16 {cd:5.1f} | "
              f"up: wmma {nu:5.1f}us dp4a {ou:5.1f} cublas fp16 {cu:5.1f} | "
              f"pair wmma {nd + nu:5.1f} dp4a {od + ou:5.1f} cublas {cd + cu:5.1f}")
sys.exit(0 if worst_new < 2e-2 else 1)
