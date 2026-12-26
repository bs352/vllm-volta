#!/usr/bin/env python3
"""Standalone test: skinny_gguf_qsa_prep_int8_sm70 vs PyTorch reference.

Covers: 1D positions + 2D MRoPE interleaved (equal/text rows and distinct
T/H/W rows), fp16/fp32 cos_sin, int64/int32 slot map, invalid slots, and
bit-exact comparison of the int8 cache/scales to the reference quantizer
(amax -> scale/127 -> round-to-nearest-even clamp [-127,127]).
"""
import os
import sys

import torch

D = 256
ROT = 64
DEFAULT_MROPE_H = 11
DEFAULT_MROPE_W = 10


def load_ext(path):
    torch.ops.load_library(path)
    return torch.ops.gguf_skinny_sm70.skinny_gguf_qsa_prep_int8_sm70


def make_cos_sin(max_pos, dtype):
    inv = 1.0 / (10_000_000.0 ** (torch.arange(0, ROT, 2, dtype=torch.float32) / ROT))
    t = torch.arange(max_pos, dtype=torch.float32)
    f = torch.outer(t, inv)
    return torch.cat([f.cos(), f.sin()], dim=-1).to(dtype)


def mrope_row(pair, mrope_h, mrope_w):
    hm = (pair % 3 == 1) and (pair <= 3 * mrope_h)
    wm = (pair % 3 == 2) and (pair <= 3 * mrope_w)
    return 1 if hm else (2 if wm else 0)


def ref_prep(qkv, positions, cos_sin, qw, kw, eps, mrope_h, mrope_w):
    t = qkv.shape[0]
    hq = 8
    x = qkv.float()
    q_src = x[:, : 2 * hq * D].view(t, hq, 2, D)[:, :, 0]
    k_src = x[:, 2 * hq * D : 2 * hq * D + D].view(t, 1, D)
    v_src = x[:, 2 * hq * D + D : 2 * hq * D + 2 * D].view(t, 1, D)

    def norm(z, w):
        rms = torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + eps)
        return (z * rms * (1.0 + w.float())).to(torch.float16).float()

    qn = norm(q_src, qw)
    kn = norm(k_src, kw)

    cs = cos_sin.to(torch.float16).float()
    if positions.dim() == 1:
        p_rows = positions.unsqueeze(0).expand(3, -1)
        is_mrope = False
    else:
        p_rows = positions
        is_mrope = True
    # gather cos/sin per token and pair, rows selected by MRoPE mask
    cos = torch.zeros((t, ROT // 2), device=qkv.device, dtype=torch.float32)
    sin = torch.zeros_like(cos)
    for i in range(ROT // 2):
        row = mrope_row(i, mrope_h, mrope_w) if is_mrope else 0
        p = p_rows[row]
        cos[:, i] = cs[p, i]
        sin[:, i] = cs[p, ROT // 2 + i]

    def rope(z):
        out = z.clone()
        a, b = z[..., : ROT // 2], z[..., ROT // 2 : ROT]
        c = cos[:, None, :]
        s = sin[:, None, :]
        out[..., : ROT // 2] = a * c - b * s
        out[..., ROT // 2 : ROT] = b * c + a * s
        return out.to(torch.float16)

    q = rope(qn)
    k = rope(kn)
    return q, k, v_src.to(torch.float16)


def sanitize(x):
    nan = torch.isnan(x)
    inf = torch.isinf(x)
    out = x.clone()
    out = torch.where(nan, torch.zeros_like(out), out)
    out = torch.where(inf, torch.sign(out) * 65504.0, out)
    return out


def quant_ref(t):
    # t: half [T, D]
    f = sanitize(t.float())
    amax = f.abs().amax(dim=-1, keepdim=True)
    amax = torch.where(torch.isfinite(amax), torch.clamp(amax, max=65504.0),
                       torch.full_like(amax, 65504.0))
    scale = torch.where(amax > 0, amax * (1.0 / 127.0), torch.ones_like(amax))
    inv = torch.where(amax > 0, 127.0 / amax, torch.zeros_like(amax))
    q = torch.round(f * inv).clamp(-127, 127).to(torch.int8)
    return q, scale.squeeze(-1)


def ref_cache(qkv, positions, cos_sin, qw, kw, eps, slot_map, block_size,
              num_blocks, mrope_h, mrope_w):
    q, k, v = ref_prep(qkv, positions, cos_sin, qw, kw, eps, mrope_h, mrope_w)
    t = qkv.shape[0]
    blk_s = block_size * 0 + (D + 4) * block_size  # matches fake padded strides
    kc = torch.zeros((num_blocks, block_size, 1, D), dtype=torch.int8,
                     device=qkv.device)
    vc = torch.zeros_like(kc)
    ks = torch.zeros((num_blocks, block_size, 1), dtype=torch.float32,
                     device=qkv.device)
    vs = torch.zeros_like(ks)
    for tok in range(t):
        slot = int(slot_map[tok])
        if slot < 0:
            continue
        block, off = divmod(slot, block_size)
        if block >= num_blocks:
            continue
        kq, kscl = quant_ref(k[tok, 0].unsqueeze(0))
        vq, vscl = quant_ref(v[tok, 0].unsqueeze(0))
        kc[block, off, 0] = kq[0]
        vc[block, off, 0] = vq[0]
        ks[block, off, 0] = kscl[0]
        vs[block, off, 0] = vscl[0]
    return q, kc, vc, ks, vs


def run_case(op, name, t, block_size, num_blocks, pos_kind, cs_dtype,
             slot_dtype, mrope_h=DEFAULT_MROPE_H, mrope_w=DEFAULT_MROPE_W,
             distinct_rows=False):
    torch.manual_seed(1234 + t)
    hq = 8
    qkv = torch.randn((t, 2 * hq * D + 2 * D), device="cuda",
                      dtype=torch.float16) * 0.5
    qw = torch.randn((D,), device="cuda", dtype=torch.float16) * 0.05
    kw = torch.randn((D,), device="cuda", dtype=torch.float16) * 0.05
    cos_sin = make_cos_sin(512, cs_dtype).cuda()
    eps = 1e-6
    if pos_kind == "1d":
        pos = torch.randint(0, 500, (t,), device="cuda", dtype=torch.int64)
    else:
        base = torch.arange(20, 20 + t, device="cuda", dtype=torch.int64)
        if distinct_rows:
            pos = torch.stack([base, base + 7, base + 3], dim=0)
        else:
            pos = base.unsqueeze(0).expand(3, t).contiguous()
    # unique slots (duplicate slots are undefined-order writers, as in the
    # engine writer), plus one invalid -1 slot
    slots = torch.randperm(block_size * num_blocks, device="cuda")[:t].to(
        slot_dtype
    )
    if t >= 2:
        slots[0] = -1
    query = torch.zeros((t, hq, D), device="cuda", dtype=torch.float16)
    kc = torch.zeros((num_blocks, block_size, 1, D), dtype=torch.int8,
                     device="cuda")
    vc = torch.zeros_like(kc)
    ks = torch.zeros((num_blocks, block_size, 1), dtype=torch.float32,
                     device="cuda")
    vs = torch.zeros_like(ks)
    op(qkv, pos, cos_sin, qw, kw, eps, query, kc, vc, ks, vs, slots, mrope_h,
       mrope_w)
    torch.cuda.synchronize()
    rq, rkc, rvc, rks, rvs = ref_cache(
        qkv, pos, cos_sin, qw, kw, eps, slots, block_size, num_blocks, mrope_h,
        mrope_w)
    qdiff = (query.float() - rq.float()).abs().max().item()
    qeq = bool(torch.equal(query, rq))
    # nvcc may fuse x*c - px*s into FMA (1 half-ulp difference vs two rounded
    # float ops in the PyTorch reference); cache/scale must be bit-exact.
    qok = qeq or qdiff <= 1e-3
    kceq = bool(torch.equal(kc, rkc))
    vceq = bool(torch.equal(vc, rvc))
    kseq = bool(torch.equal(ks, rks))
    vseq = bool(torch.equal(vs, rvs))
    print(f"{name:38s} q max {qdiff:.3e} eq={qeq} kc_eq={kceq} vc_eq={vceq} "
          f"ks_eq={kseq} vs_eq={vseq}")
    return qok, kceq, vceq, kseq, vseq


def bench(op, t, iters=200):
    num_blocks, block_size = 16, 512
    qkv = torch.randn((t, 2 * 8 * D + 2 * D), device="cuda", dtype=torch.float16)
    qw = torch.randn((D,), device="cuda", dtype=torch.float16) * 0.05
    kw = torch.randn((D,), device="cuda", dtype=torch.float16) * 0.05
    cos_sin = make_cos_sin(512, torch.float16).cuda()
    pos = torch.arange(20, 20 + t, device="cuda", dtype=torch.int64)
    pos = pos.unsqueeze(0).expand(3, t)
    slots = torch.arange(0, t, device="cuda", dtype=torch.int64)
    query = torch.empty((t, 8, D), device="cuda", dtype=torch.float16)
    kc = torch.zeros((num_blocks, block_size, 1, D), dtype=torch.int8,
                     device="cuda")
    vc = torch.zeros_like(kc)
    ks = torch.zeros((num_blocks, block_size, 1), dtype=torch.float32,
                     device="cuda")
    vs = torch.zeros_like(ks)
    for _ in range(20):
        op(qkv, pos, cos_sin, qw, kw, 1e-6, query, kc, vc, ks, vs, slots, 11, 10)
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        op(qkv, pos, cos_sin, qw, kw, 1e-6, query, kc, vc, ks, vs, slots, 11, 10)
    ev1.record()
    torch.cuda.synchronize()
    us = ev0.elapsed_time(ev1) * 1000.0 / iters
    print(f"bench M={t}: {us:.2f} us/launch (graph-free eager loop)")


def main():
    ext = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("EXT_SO")
    if not ext:
        sys.exit("usage: test-qsa-prep-int8.py <gguf_skinny_sm70.so> (or set EXT_SO)")
    op = load_ext(ext)
    ok = True
    cases = [
        ("1d pos, fp16 cs, int64 slot", dict(t=5, block_size=512, num_blocks=8,
         pos_kind="1d", cs_dtype=torch.float16, slot_dtype=torch.int64)),
        ("2d pos equal, fp16 cs, int64", dict(t=5, block_size=512, num_blocks=8,
         pos_kind="2d", cs_dtype=torch.float16, slot_dtype=torch.int64)),
        ("2d pos distinct rows, fp16 cs", dict(t=5, block_size=512, num_blocks=8,
         pos_kind="2d", cs_dtype=torch.float16, slot_dtype=torch.int64,
         distinct_rows=True)),
        ("2d pos distinct rows, fp32 cs", dict(t=3, block_size=512, num_blocks=8,
         pos_kind="2d", cs_dtype=torch.float32, slot_dtype=torch.int32,
         distinct_rows=True)),
        ("1d pos, fp32 cs, int32 slot", dict(t=10, block_size=64, num_blocks=32,
         pos_kind="1d", cs_dtype=torch.float32, slot_dtype=torch.int32)),
    ]
    for name, kw in cases:
        res = run_case(op, name, **kw)
        ok &= bool(res[0])
        ok &= all(res[1:])
    for t in (1, 5, 10):
        bench(op, t)
    print("RESULT:", "PASS" if ok else "FAIL")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
