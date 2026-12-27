#!/usr/bin/env python3
"""Muse SM70 NVFP4 QPN2 dense GEMV: parity + config sweep.

Runs on the engine runtime python (needs `import vllm` for the engine op and
`nvfp4_qpn2_prepare_sm70`). Loads muse_sm70*.so via torch.ops.load_library.
"""
import argparse
import glob
import os
import statistics

import torch

SHAPES = [
    ("gate", 9984, 6656),
    ("down", 6656, 9984),
    ("q", 2048, 6656),
    ("k", 128, 6656),
    ("o", 6656, 2048),
    ("lm_head", 101024, 6656),
]


def load_ext(so_path):
    if so_path is None:
        here = os.path.dirname(os.path.abspath(__file__))
        cands = sorted(glob.glob(os.path.join(here, "..", "muse-ext", "muse_sm70*.so")))
        so_path = cands[0] if cands else None
    if so_path:
        torch.ops.load_library(so_path)
    return torch.ops.muse_sm70.muse_qpn2_gemm_out


def make_case(n, k, gscale=0.005, seed=0):
    import vllm._sm70_ops as sm  # noqa: F401
    g = torch.Generator(device="cuda")
    g.manual_seed(seed)
    w = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device="cuda", generator=g)
    s = torch.full((n, k // 16), 0x38, dtype=torch.uint8, device="cuda")
    s = s.view(torch.float8_e4m3fn)
    codes, scales = sm.nvfp4_qpn2_prepare_sm70(w, s)
    x = torch.randn((1, k), dtype=torch.float16, device="cuda", generator=g) * 0.5
    out = torch.empty((1, n), dtype=torch.float16, device="cuda")
    return x, codes, scales, out, gscale


def bench_graph(fn_factory, calls=20, replays=3):
    # warmup eager
    for _ in range(3):
        fn_factory()()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn_factory()()
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        for _ in range(calls):
            fn_factory()()
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    g.replay()
    torch.cuda.synchronize()
    e0.record()
    for _ in range(replays):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000.0 / (calls * replays)  # us


def check_parity(op, device):
    cases = [("gate", 9984, 6656, 8, 2), ("q", 2048, 6656, 16, 2), ("down", 6656, 9984, 16, 2)]
    for name, n, k, sk, nacc in cases:
        x, codes, scales, out_ref, gs = make_case(n, k, seed=7)
        out_new = torch.empty_like(out_ref)
        torch.ops._C.nvfp4_qpn2_gemm_sm70_out(out_ref, x, codes, scales, gs, sk, nacc)
        for tc in (32, 16):
            for pf in (False, True):
                op(out_new, x, codes, scales, gs, tc, sk, nacc, pf)
                torch.cuda.synchronize()
                diff = (out_new.float() - out_ref.float()).abs()
                print(f"[parity] {name:6s} tc={tc:2d} sk={sk} nacc={nacc} pf={int(pf)} "
                      f"max_abs={diff.max().item():.5f} max_ref={out_ref.float().abs().max().item():.4f} "
                      f"rel={diff.max().item()/max(out_ref.float().abs().max().item(),1e-6):.5f}")


def sweep(op, device, shapes, m_values=(1,)):
    gs = 0.005
    for name, n, k in shapes:
        x, codes, scales, out, gs = make_case(n, k, gs, seed=3)
        nbytes = n * (k // 2) + n * (k // 16)
        groups = k // 16
        rows = []
        for m in m_values:
            xm = x[:1].expand(m, k).contiguous() if m > 1 else x
            outm = torch.empty((m, n), dtype=torch.float16, device="cuda") if m > 1 else out
            for tc in (32, 16):
                if n % tc:
                    continue
                for sk in (8, 12, 16, 32):
                    if groups % sk:
                        continue
                    for nacc in (1, 2):
                        for pf in (True, False):
                            fn = lambda: op(outm, xm, codes, scales, gs, tc, sk, nacc, pf)
                            try:
                                us = bench_graph(lambda fn=fn: fn, calls=20, replays=2)
                            except Exception as exc:
                                print(f"  cfg tc={tc} sk={sk} nacc={nacc} pf={pf} ERR {repr(exc)[:100]}")
                                continue
                            bw = nbytes / (us * 1e-6) / 1e9
                            rows.append((us, tc, sk, nacc, pf, bw))
            # baseline engine op best config
            best = None
            for sk in (8, 12, 16, 32):
                if groups % sk:
                    continue
                for nacc in (1, 2):
                    fn = lambda: torch.ops._C.nvfp4_qpn2_gemm_sm70_out(outm, xm, codes, scales, gs, sk, nacc)
                    try:
                        us = bench_graph(lambda fn=fn: fn, calls=20, replays=2)
                    except Exception:
                        continue
                    if best is None or us < best[0]:
                        best = (us, sk, nacc)
            print(f"== {name:7s} n={n} k={k} m={m} (baseline best {best[0]:.1f}us sk={best[1]} nacc={best[2]}, "
                  f"{nbytes/(best[0]*1e-6)/1e9:.0f}GB/s)")
            rows.sort()
            for us, tc, sk, nacc, pf, bw in rows[:6]:
                print(f"   new {us:6.1f}us  {bw:6.0f}GB/s  tc={tc} sk={sk} nacc={nacc} pf={int(pf)}")
            if rows:
                best_new = rows[0][0]
                print(f"   speedup {best[0]/best_new:.2f}x")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", default=None)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--parity", action="store_true")
    ap.add_argument("--shape", default=None, help="only run this shape name from SHAPES")
    ap.add_argument("--m", default="1")
    args = ap.parse_args()
    op = load_ext(args.so)
    device = torch.device("cuda")
    if args.parity or not args.sweep:
        check_parity(op, device)
    if args.sweep:
        shapes = SHAPES
        if args.shape:
            want = set(args.shape.split(","))
            shapes = [s for s in SHAPES if s[0] in want]
        ms = tuple(int(v) for v in args.m.split(","))
        sweep(op, device, shapes, ms)


if __name__ == "__main__":
    main()
