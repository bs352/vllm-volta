#!/usr/bin/env python3
"""Fused Muse MLP gate+up+SiLU kernel: parity + timing."""
import argparse
import glob
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_muse_qpn2_gemm import bench_graph, make_case  # reuse helpers


def load_op(so_path):
    if so_path is None:
        here = os.path.dirname(os.path.abspath(__file__))
        cands = sorted(glob.glob(os.path.join(here, "..", "muse-ext", "muse_sm70*.so")))
        so_path = cands[0] if cands else None
    if so_path:
        torch.ops.load_library(so_path)
    return torch.ops.muse_sm70.muse_mlp_gate_up_silu_out


def build_case(n=9984, k=6656, gs=0.005, seed=11):
    x, gcodes, gscales, _, _ = make_case(n, k, gs, seed=seed)
    _, ucodes, uscales, _, _ = make_case(n, k, gs, seed=seed + 1)
    return x, (gcodes, gscales), (ucodes, uscales), gs


def check(op):
    x, (gc, gs_t), (uc, us_t), gs = build_case()
    gate = torch.empty((1, 9984), dtype=torch.float16, device="cuda")
    up = torch.empty((1, 9984), dtype=torch.float16, device="cuda")
    torch.ops._C.nvfp4_qpn2_gemm_sm70_out(gate, x, gc, gs_t, gs, 8, 2)
    torch.ops._C.nvfp4_qpn2_gemm_sm70_out(up, x, uc, us_t, gs, 8, 2)
    ref = (torch.nn.functional.silu(gate) * up)
    out = torch.empty_like(ref)
    for sk in (8, 16, 32):
        for nacc in (1, 2):
            for pf in (False, True):
                op(out, x, gc, gs_t, gs, uc, us_t, gs, sk, nacc, pf)
                torch.cuda.synchronize()
                diff = (out.float() - ref.float()).abs().max().item()
                print(f"[parity] sk={sk:2d} nacc={nacc} pf={int(pf)} max_abs={diff:.5f} "
                      f"max_ref={ref.float().abs().max().item():.3f}")
                assert diff < 0.02, diff


def bench(op):
    x, (gc, gs_t), (uc, us_t), gs = build_case()
    gate = torch.empty((1, 9984), dtype=torch.float16, device="cuda")
    up = torch.empty((1, 9984), dtype=torch.float16, device="cuda")
    out = torch.empty_like(gate)

    def base():
        torch.ops._C.nvfp4_qpn2_gemm_sm70_out(gate, x, gc, gs_t, gs, 8, 2)
        torch.ops._C.nvfp4_qpn2_gemm_sm70_out(up, x, uc, us_t, gs, 8, 2)
        torch.mul(torch.nn.functional.silu(gate), up, out=out)

    base_us = bench_graph(lambda: base, calls=20, replays=3)
    print(f"[base] gate+up + silu*mul: {base_us:.1f}us/layer")
    for sk in (8, 16, 32):
        for nacc in (1, 2):
            for pf in (False, True):
                fn = lambda: op(out, x, gc, gs_t, gs, uc, us_t, gs, sk, nacc, pf)
                us = bench_graph(lambda fn=fn: fn, calls=20, replays=3)
                print(f"[fused] sk={sk:2d} nacc={nacc} pf={int(pf)}: {us:.1f}us/layer  speedup {base_us/us:.2f}x")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", default=None)
    args = ap.parse_args()
    op = load_op(args.so)
    check(op)
    bench(op)
