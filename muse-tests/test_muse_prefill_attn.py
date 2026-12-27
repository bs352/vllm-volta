#!/usr/bin/env python3
"""Muse SM70 tensor-core causal paged prefill attention: correctness + bench."""
import argparse
import glob
import math
import os

import torch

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
    return torch.ops.muse_sm70.muse_prefill_attn_out


def make_inputs(device, q_len, seq_len, seed=1):
    nb = (seq_len + 15) // 16 + 4
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    q = (torch.randn((1, q_len, HEADS, D), device=device, generator=g) * 0.5).half()
    k = (torch.randn((nb, 16, 1, D), device=device, generator=g) * 0.1).half()
    v = (torch.randn((nb, 16, 1, D), device=device, generator=g) * 0.1).half()
    g2 = torch.Generator(device="cpu")
    g2.manual_seed(seed + 1)
    bt = torch.randperm(nb, generator=g2, dtype=torch.int32)[: (seq_len + 15) // 16]
    bt = bt.unsqueeze(0).to(device=device)
    out = torch.empty_like(q)
    return q, k, v, bt, out


def ref_attention(q, k_cache, v_cache, block_table, seq_len, scale, window_left):
    q_len = q.shape[1]
    bs = k_cache.shape[1]
    outs = []
    for i in range(q_len):
        pos = seq_len - q_len + i
        lo = max(0, pos - window_left) if window_left >= 0 else 0
        toks = torch.arange(lo, pos + 1, device=q.device)
        lb = toks // bs
        off = toks - lb * bs
        phys = block_table[0, lb].long()
        kk = k_cache[phys, off, 0, :].float()  # [T, D]
        vv = v_cache[phys, off, 0, :].float()
        scores = torch.matmul(q[0, i].float(), kk.t()) * scale
        probs = torch.softmax(scores, dim=-1)
        outs.append(torch.matmul(probs, vv).half())
    return torch.stack(outs, dim=0).unsqueeze(0)


def check(op, device):
    scale = 1.0 / math.sqrt(D)
    cases = [
        ("full_prompt", 64, 64, -1),
        ("chunk_ctx_full", 64, 300, -1),
        ("tail_odd", 7, 128, -1),
        ("tail_1", 1, 100, -1),
        ("sliding_prompt", 128, 128, 2047),
        ("sliding_chunk", 64, 3000, 2047),
        ("window_small", 32, 3000, 255),
        ("q17_ctx", 17, 500, 2047),
    ]
    for name, q_len, seq_len, wl in cases:
        q, k, v, bt, out = make_inputs(device, q_len, max(seq_len, q_len), seed=3)
        # block table needs at least ceil(seq_len/16) entries
        if bt.shape[1] < (seq_len + 15) // 16:
            bt = bt.repeat(1, 2)[:, : (seq_len + 15) // 16].contiguous()
        op(out, q, k, v, bt, seq_len, scale, wl)
        torch.cuda.synchronize()
        ref = ref_attention(q, k, v, bt, seq_len, scale, wl)
        diff = (out.float() - ref.float()).abs()
        rel = diff.max().item() / max(ref.float().abs().max().item(), 1e-6)
        print(f"[correct] {name:18s} q={q_len:4d} s={seq_len:5d} wl={wl:5d} "
              f"max_abs={diff.max().item():.5f} mean_abs={diff.mean().item():.6f} "
              f"rel={rel:.5f}")
        assert diff.max().item() < 0.03, f"{name}: mismatch {diff.max().item()}"


def bench(op, device, q_len, seqs, windows):
    scale = 1.0 / math.sqrt(D)
    for seq_len in seqs:
        q, k, v, bt, out = make_inputs(device, q_len, seq_len, seed=11)
        if bt.shape[1] < (seq_len + 15) // 16:
            nb = (seq_len + 15) // 16
            bt = torch.arange(nb, dtype=torch.int32, device=device)[None]
        for wl in windows:
            fn = lambda: op(out, q, k, v, bt, seq_len, scale, wl)
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            iters = 5
            s.record()
            for _ in range(iters):
                fn()
            e.record()
            torch.cuda.synchronize()
            us = s.elapsed_time(e) * 1000.0 / iters
            label = "full" if wl < 0 else f"swa{wl}"
            flops = 0.0
            if wl < 0:
                # causal pairs with context: sum over queries of pos+1
                pos0 = seq_len - q_len
                pairs = q_len * (pos0 + 1) + q_len * (q_len - 1) / 2
            else:
                pairs = 0
                for i in range(q_len):
                    pos = seq_len - q_len + i
                    pairs += min(pos + 1, wl + 1)
            flops = pairs * HEADS * D * 4
            print(f"[bench] q={q_len} seq={seq_len} {label} = {us:8.1f}us "
                  f"({flops / (us * 1e-6) / 1e12:6.1f} TFLOPS)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", default=None)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--qlen", type=int, default=2048)
    ap.add_argument("--seqs", default="8192,32768,65536,131072")
    args = ap.parse_args()
    op = load_ext(args.so)
    device = torch.device("cuda")
    if args.check or not args.bench:
        check(op, device)
    if args.bench:
        seqs = [int(x) for x in args.seqs.split(",")]
        bench(op, device, args.qlen, seqs, (-1, 2047))


if __name__ == "__main__":
    main()
