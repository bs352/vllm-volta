#!/usr/bin/env python3
"""Fused Muse q/k/v/attn-gate projection kernel: parity + timing."""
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
    return torch.ops.muse_sm70.muse_qkv_gate_out


def build_case(k=6656, gs=0.005, seed=5):
    def mk(n):
        x, codes, scales, out, _ = make_case(n, k, gs, seed=seed + n)
        return codes, scales
    qc = mk(2048)
    kc = mk(128)
    vc = mk(128)
    gc = mk(2048)
    g = torch.Generator(device="cuda")
    g.manual_seed(seed)
    x = torch.randn((1, k), dtype=torch.float16, device="cuda", generator=g) * 0.5
    return x, (qc, kc, vc, gc), gs


def check(op):
    x, (qc, kc, vc, gc), gs = build_case()
    outs_ref = []
    for (codes, scales), (n, sk, nacc) in zip(
        (qc, kc, vc, gc), ((2048, 16, 2), (128, 16, 2), (128, 16, 2), (2048, 8, 2))
    ):
        out = torch.empty((1, n), dtype=torch.float16, device="cuda")
        torch.ops._C.nvfp4_qpn2_gemm_sm70_out(out, x, codes, scales, gs, sk, nacc)
        outs_ref.append(out)
    outs = [torch.empty_like(o) for o in outs_ref]
    for sk in (8, 16, 32):
        for nacc in (1, 2):
            for pf in (False, True):
                op(
                    outs[0], outs[1], outs[2], outs[3], x,
                    qc[0], qc[1], gs, kc[0], kc[1], gs, vc[0], vc[1], gs,
                    gc[0], gc[1], gs, sk, nacc, pf,
                )
                torch.cuda.synchronize()
                diffs = [(a.float() - b.float()).abs().max().item() for a, b in zip(outs, outs_ref)]
                print(f"[parity] sk={sk:2d} nacc={nacc} pf={int(pf)} diffs={['%.5f' % d for d in diffs]}")
                assert max(diffs) < 1e-3, diffs


def bench(op):
    x, (qc, kc, vc, gc), gs = build_case()
    outs = [torch.empty((1, n), dtype=torch.float16, device="cuda") for n in (2048, 128, 128, 2048)]
    outs_ref = [torch.empty_like(o) for o in outs]

    def base():
        for o, (codes, scales), (n, sk, nacc) in zip(
            outs_ref, (qc, kc, vc, gc), ((2048, 16, 2), (128, 16, 2), (128, 16, 2), (2048, 8, 2))
        ):
            torch.ops._C.nvfp4_qpn2_gemm_sm70_out(o, x, codes, scales, gs, sk, nacc)

    base_us = bench_graph(lambda: base, calls=30, replays=3)
    print(f"[base] 4 separate projections: {base_us:.1f}us/layer")
    for sk in (8, 16, 32):
        for nacc in (1, 2):
            for pf in (False, True):
                fn = lambda: op(
                    outs[0], outs[1], outs[2], outs[3], x,
                    qc[0], qc[1], gs, kc[0], kc[1], gs, vc[0], vc[1], gs,
                    gc[0], gc[1], gs, sk, nacc, pf,
                )
                us = bench_graph(lambda fn=fn: fn, calls=30, replays=3)
                print(f"[fused] sk={sk:2d} nacc={nacc} pf={int(pf)}: {us:.1f}us/layer  speedup {base_us/us:.2f}x")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", default=None)
    args = ap.parse_args()
    op = load_op(args.so)
    check(op)
    bench(op)
