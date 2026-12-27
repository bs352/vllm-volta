#!/usr/bin/env python3
"""Muse SM70 fused paged decode attention: correctness + benchmark.

Run on the target SM70 machine with the engine runtime python and
muse_sm70*.so loaded via torch.ops.load_library.

Example:
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=... python test_muse_decode_attn.py \
      --so /path/to/muse_sm70*.so [--bench] [--baseline]
"""
import argparse
import glob
import math
import os

import torch

PART = 64
HEADS = 16
D = 128


def load_ext(so_path):
    if so_path is None:
        here = os.path.dirname(os.path.abspath(__file__))
        cands = sorted(
            glob.glob(os.path.join(here, "..", "muse-ext", "muse_sm70*.so"))
        )
        so_path = cands[0] if cands else None
    if so_path:
        torch.ops.load_library(so_path)
    return torch.ops.muse_sm70.muse_decode_attn_out


class Workspace:
    def __init__(self, device, batch, max_parts):
        self.partial = torch.empty(
            (batch, HEADS, max_parts, D), dtype=torch.float16, device=device
        )
        self.maxl = torch.empty(
            (batch, HEADS, max_parts), dtype=torch.float32, device=device
        )
        self.exps = torch.empty_like(self.maxl)

    def run(self, op, out, q, k, v, bt, sl, scale, window_left, grid_x, part=64):
        op(
            out,
            q,
            k,
            v,
            bt,
            sl,
            self.partial,
            self.maxl,
            self.exps,
            scale,
            window_left,
            self.partial.shape[2],
            grid_x,
            part,
        )
        return out

    def run_tc(self, op, out, q, k, v, bt, sl, scale, window_left, grid_x):
        op(
            out, q, k, v, bt, sl, self.partial, self.maxl, self.exps,
            scale, window_left, self.partial.shape[2], grid_x,
        )
        return out


def make_paged_kv(device, max_seq, seed=1):
    nb = (max_seq + 15) // 16
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    k = (torch.randn((nb, 16, 1, D), device=device, generator=g) * 0.1).half()
    v = (torch.randn((nb, 16, 1, D), device=device, generator=g) * 0.1).half()
    return k, v, nb


def make_block_table(device, batch, nb, seed=2):
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    rows = []
    for _ in range(batch):
        rows.append(torch.randperm(nb, generator=g, dtype=torch.int32))
    return torch.stack(rows).to(device=device, dtype=torch.int32)


def reference_attention(q, k_cache, v_cache, block_table, seq_lens,
                        softmax_scale, window_left):
    """Float32 reference for paged causal decode with adaptive sliding window."""
    out = torch.zeros_like(q)
    bs = q.shape[0]
    block_size = k_cache.shape[1]
    for b in range(bs):
        s = int(seq_lens[b].item())
        if s <= 0:
            continue
        min_tok = max(0, s - 1 - window_left) if window_left >= 0 else 0
        toks = torch.arange(min_tok, s, device=q.device)
        lb = toks // block_size
        off = toks - lb * block_size
        phys = block_table[b, lb].long()
        kk = k_cache[phys, off, 0, :].float()  # [T, D]
        vv = v_cache[phys, off, 0, :].float()
        scores = torch.matmul(q[b].float(), kk.t()) * softmax_scale
        probs = torch.softmax(scores, dim=-1)
        out[b] = torch.matmul(probs, vv).half()
    return out


def check_correctness(op, device, tc_op=None):
    scale = 1.0 / math.sqrt(D)
    cases = [
        ("mixed_batch_full", [1, 17, 100, 2050], -1),
        ("mixed_batch_swa", [1, 17, 100, 2050], 2047),
        ("padded_zero", [0, 0, 7, 64], -1),
        ("window_smaller_than_seq", [300, 2048], 1023),
    ]
    for name, seq_list, wl in cases:
        bs = len(seq_list)
        max_seq = max(seq_list)
        k, v, nb = make_paged_kv(device, max(max_seq, 1) + 32, seed=3)
        g = torch.Generator(device=device)
        g.manual_seed(4)
        q = (torch.randn((bs, HEADS, D), device=device, generator=g) * 0.5).half()
        bt = make_block_table(device, bs, nb, seed=5)
        sl = torch.tensor(seq_list, dtype=torch.int32, device=device)
        out = torch.zeros_like(q)
        ref = reference_attention(q, k, v, bt, sl, scale, wl)
        parts = [64] if wl < 0 else [64, 32, 16]
        for part in parts:
            if wl >= 0:
                max_parts = (wl + 1 + part - 1) // part + 3
            else:
                max_parts = (nb * 16 + part - 1) // part + 2
            out.zero_()
            ws = Workspace(device, bs, max_parts)
            ws.run(op, out, q, k, v, bt, sl, scale, wl, grid_x=160, part=part)
            torch.cuda.synchronize()
            diff = (out.float() - ref.float()).abs()
            rel = diff.max().item() / max(ref.float().abs().max().item(), 1e-6)
            print(f"[correct] {name:24s} wl={wl:5d} part={part:2d} max_abs={diff.max().item():.5f} "
                  f"mean_abs={diff.mean().item():.6f} rel={rel:.5f} "
                  f"max_val={ref.float().abs().max().item():.4f}")
            assert diff.max().item() < 0.02, f"{name}: mismatch {diff.max().item()}"
        if tc_op is not None:
            max_parts = (nb * 16 + 63) // 64 + 2
            out.zero_()
            ws = Workspace(device, bs, max_parts)
            ws.run_tc(tc_op, out, q, k, v, bt, sl, scale, wl, 160)
            torch.cuda.synchronize()
            diff = (out.float() - ref.float()).abs()
            rel = diff.max().item() / max(ref.float().abs().max().item(), 1e-6)
            print(f"[correct] {name:24s} wl={wl:5d} TC    max_abs={diff.max().item():.5f} "
                  f"mean_abs={diff.mean().item():.6f} rel={rel:.5f} "
                  f"max_val={ref.float().abs().max().item():.4f}")
            assert diff.max().item() < 0.03, f"{name}: TC mismatch {diff.max().item()}"



def bench_graph(fn, calls=30, replays=5, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    torch.cuda.current_stream().wait_stream(stream)
    with torch.cuda.graph(g):
        for _ in range(calls):
            fn()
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
    return e0.elapsed_time(e1) * 1000.0 / (calls * replays)

def bench_one(fn, iters=30, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / iters  # us


def bench(op, device, seqs, window_choices, grid_choices=(160,), tc_op=None):
    scale = 1.0 / math.sqrt(D)
    for seq in seqs:
        k, v, nb = make_paged_kv(device, seq, seed=11)
        bs = 1
        q = (torch.randn((bs, HEADS, D), device=device) * 0.5).half()
        bt = make_block_table(device, bs, nb, seed=12)
        sl = torch.tensor([seq] * bs, dtype=torch.int32, device=device)
        out = torch.zeros_like(q)
        for wl in window_choices:
            label = "swa" if wl >= 0 else "full"
            parts = (16, 32, 64) if wl >= 0 else (64,)
            for part in parts:
                if wl >= 0:
                    max_parts = (wl + 1 + part - 1) // part + 3
                else:
                    max_parts = (nb * 16 + part - 1) // part + 2
                ws = Workspace(device, bs, max_parts)
                for gx in grid_choices:
                    fn = lambda part=part, ws=ws, gx=gx: ws.run(
                        op, out, q, k, v, bt, sl, scale, wl, gx, part
                    )
                    us = bench_graph(fn)
                    print(f"[bench] seq={seq:6d} {label} part={part:2d} grid={gx} = {us:7.1f}us")
                if tc_op is not None:
                    ws = Workspace(device, bs, max_parts)
                    for gx in (160, 32):
                        fn = lambda ws=ws, gx=gx: ws.run_tc(
                            tc_op, out, q, k, v, bt, sl, scale, wl, gx
                        )
                        us = bench_graph(fn)
                        print(f"[bench] seq={seq:6d} {label} TC      grid={gx} = {us:7.1f}us")


def bench_baseline(device, seqs, window_choices):
    try:
        from flash_attn_v100 import flash_attn_decode_paged
    except Exception as exc:  # pragma: no cover
        print("[baseline] unavailable:", exc)
        return
    scale = 1.0 / math.sqrt(D)
    for seq in seqs:
        k, v, nb = make_paged_kv(device, seq, seed=11)
        q = (torch.randn((1, HEADS, D), device=device) * 0.5).half()
        bt = make_block_table(device, 1, nb, seed=12)
        sl = torch.tensor([seq], dtype=torch.int32, device=device)
        out = torch.zeros_like(q)
        for wl in window_choices:
            label = "swa" if wl >= 0 else "full"
            try:
                fn = lambda: flash_attn_decode_paged(
                    q, k, v, bt, sl, softmax_scale=scale, out=out,
                    kv_cache_dtype="auto", window_size=(wl, 0),
                    max_seq_len_hint=seq, workspace_seq_capacity_hint=seq,
                )
                us = bench_one(fn)
                print(f"[baseline] seq={seq:6d} {label} = {us:7.1f}us")
            except Exception as exc:
                print(f"[baseline] seq={seq:6d} {label} failed: {exc}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", default=None)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--seqs", default="8192,45056,131072")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--tc", action="store_true")
    args = ap.parse_args()
    op = load_ext(args.so)
    tc_op = None
    if args.tc:
        tc_op = torch.ops.muse_sm70.muse_decode_attn_tc_out
    device = torch.device("cuda")
    if args.check or not args.bench:
        check_correctness(op, device, tc_op)
    if args.bench:
        seqs = [int(x) for x in args.seqs.split(",")]
        bench(op, device, seqs, (2047, -1), tc_op=tc_op)
    if args.baseline:
        seqs = [int(x) for x in args.seqs.split(",")]
        bench_baseline(device, seqs, (2047, -1))


if __name__ == "__main__":
    main()
