#!/usr/bin/env python3
"""IQ4_XS gate/up + Q4_K affine down prefill macro-kernel correctness test.

Calls torch.ops.gguf_skinny_sm70.skinny_gguf_moe_qpn_prefill_sm70 on random
banks and multiple token/topk shapes (including >64 rows per expert and
duplicate experts in one token) and compares to an FP32 reference.

Run on an idle GPU with the engine python:
  GGUF_SKINNY_EXT_DIR=/path/to/ext <engine python> tests/test-iq4-prefill.py
"""
import argparse
import os
import sys

import numpy as np
import torch

KV = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float64,
)
TOL = 0.02
E, K, INTER, N = 8, 256, 128, 256


def qpn_pack(codes, site, byte_pairs=True):
    if site: sys.path.insert(0, site)
    from vllm.model_executor.layers.fused_moe.experts.skinny_sm70_moe import (
        qpn_prepack,
    )

    n, k = codes.shape
    if byte_pairs:
        perm = torch.tensor(
            [0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15],
            device=codes.device,
        )
        cg = torch.arange(k // 16, device=codes.device) * 16
        idx = (cg.view(-1, 1) + perm.view(1, -1)).reshape(-1)
        codes = codes[:, idx].contiguous()
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    qc, _ = qpn_prepack(
        packed,
        torch.zeros((codes.shape[0], codes.shape[1] // 16), dtype=torch.uint8,
                    device=codes.device),
        16,
    )
    return qc


def dense_lut4(nib, scales):
    kv = torch.from_numpy(KV).to(device=nib.device, dtype=torch.float32)
    return kv[nib.long()] * scales.float().repeat_interleave(32, dim=2)


def dense_affine(nib, scales, mins):
    return (nib.float() * scales.float().repeat_interleave(32, dim=2)
            + mins.float().repeat_interleave(32, dim=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", default=os.environ.get("GGUF_SKINNY_EXT_DIR", "."))
    ap.add_argument("--site", default=os.environ.get("VLLM_SITE_PACKAGES", ""))
    a = ap.parse_args()
    sos = sorted(f for f in os.listdir(a.ext) if f.endswith(".so"))
    assert sos, f"no .so in {a.ext}"
    torch.ops.load_library(os.path.join(a.ext, sos[0]))
    op = torch.ops.gguf_skinny_sm70.skinny_gguf_moe_qpn_prefill_sm70
    dev = "cuda:0"
    torch.manual_seed(123)

    # Gate/up: IQ4_XS [E, INTER, K]; down: Q4_K affine [E, N, INTER].
    g_nib = torch.randint(0, 16, (E, INTER, K), dtype=torch.uint8, device=dev)
    u_nib = torch.randint(0, 16, (E, INTER, K), dtype=torch.uint8, device=dev)
    d_nib = torch.randint(0, 16, (E, N, INTER), dtype=torch.uint8, device=dev)
    sc_lo, sc_hi = 0.0005, 0.0025
    g_sc = (torch.rand(E, INTER, K // 32, device=dev) * (sc_hi - sc_lo)
            + sc_lo).half()
    u_sc = (torch.rand(E, INTER, K // 32, device=dev) * (sc_hi - sc_lo)
            + sc_lo).half()
    d_sc = (torch.rand(E, N, INTER // 32, device=dev) * 0.02 + 0.001).half()
    d_mn = -(torch.rand(E, N, INTER // 32, device=dev) * 0.01 + 0.001).half()

    g_qc = torch.stack([qpn_pack(g_nib[e], a.site) for e in range(E)])
    u_qc = torch.stack([qpn_pack(u_nib[e], a.site) for e in range(E)])
    d_qc = torch.stack([qpn_pack(d_nib[e], a.site, byte_pairs=False) for e in range(E)])
    g_st = torch.stack([g_sc[e].t() for e in range(E)]).contiguous().view(torch.uint8)
    u_st = torch.stack([u_sc[e].t() for e in range(E)]).contiguous().view(torch.uint8)
    d_st = torch.stack([
        torch.stack([d_sc[e].t().contiguous(), d_mn[e].t().contiguous()],
                    dim=-1).contiguous()
        for e in range(E)
    ]).contiguous().view(torch.int32)

    wg = dense_lut4(g_nib, g_sc)
    wu = dense_lut4(u_nib, u_sc)
    wd = dense_affine(d_nib, d_sc, d_mn)

    ok_all = True
    for tokens, topk, dup in [(1, 8, False), (17, 8, False), (130, 4, False),
                              (260, 8, False), (33, 4, True)]:
        ids = torch.randint(0, E, (tokens, topk), device=dev, dtype=torch.int32)
        if not dup:
            for t in range(tokens):
                ids[t] = torch.randperm(E, device=dev)[:topk].to(torch.int32)
        w = torch.rand((tokens, topk), device=dev).float()
        w = w / w.sum(1, keepdim=True)
        x = torch.randn((tokens, K), device=dev, dtype=torch.float16)
        out = torch.empty((tokens, N), device=dev, dtype=torch.float16)
        op(out, x, ids, w, g_qc, g_st, u_qc, u_st, d_qc, d_st, E)
        torch.cuda.synchronize()
        ref = torch.zeros((tokens, N), dtype=torch.float32, device=dev)
        xf = x.float()
        for t in range(tokens):
            for k in range(topk):
                e = int(ids[t, k])
                gf = (xf[t] @ wg[e].t()).half().float()
                uf = (xf[t] @ wu[e].t()).half().float()
                h = (torch.nn.functional.silu(gf) * uf).half().float()
                ref[t] += float(w[t, k]) * (h @ wd[e].t())
        diff = (out.float() - ref).abs().max(1).values
        denom = ref.abs().max(1).values.clamp_min(1e-6)
        rel = (diff / denom)
        worst = rel.max().item()
        ok = worst <= TOL
        ok_all &= ok
        print("T=%d topk=%d dup=%s slots=%d: max rel %.4f (worst tok #%d) %s" % (
            tokens, topk, dup, tokens * topk, worst, int(rel.argmax()),
            "PASS" if ok else "FAIL"))
    print("RESULT:", "PASS" if ok_all else "FAIL")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
