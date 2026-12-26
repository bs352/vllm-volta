#!/usr/bin/env python3
"""Verify skinny_gguf_moe_lattice_w13_silu_sm70 against the engine's own
canonical lattice grouped vec kernel on synthetic prepared banks."""
import os, sys
import numpy as np
import torch

torch.manual_seed(0)
import vllm._C
so = os.environ.get("EXT_SO")
if not so:
    sys.exit("set EXT_SO=/path/to/gguf_skinny_sm70*.so")
torch.ops.load_library(so)
ext_w13 = torch.ops.gguf_skinny_sm70.skinny_gguf_moe_lattice_w13_silu_sm70
ext_route = torch.ops.gguf_skinny_sm70.skinny_gguf_route_stable_sm70

def make_bank(src_type, E, K, N, dev):
    g = K // 32
    w_list, s_list = [], []
    meta = None
    for e in range(E):
        rng = np.random.default_rng(100 + e + src_type * 1000)
        codes = rng.integers(0, 4, size=(N, K), dtype=np.uint8)
        scale_bits = np.array([0x2000, 0x2400, 0x2800, 0x2c00], dtype=np.uint64)[
            rng.integers(0, 4, size=(N, g))
        ]
        signs = rng.integers(0, 1 << 32, size=(N, g), dtype=np.uint64) << np.uint64(16)
        if src_type == 21:
            high = rng.integers(0, 256, size=(N, g), dtype=np.uint64) << np.uint64(48)
        else:
            high = np.zeros((N, g), dtype=np.uint64)
        meta_in = (scale_bits | signs | high).astype(np.int64)
        w, s, mt = torch.ops._C.gguf_lattice_sm70_prepare(
            torch.from_numpy(codes).to(dev),
            torch.from_numpy(meta_in).to(dev),
            src_type,
            32,
        )
        if e == 0:
            meta = mt.tolist()
            print(f"src={src_type} prepare: w {tuple(w.shape)} {w.dtype}, s {tuple(s.shape)} {s.dtype}, meta={meta}")
        else:
            assert mt.tolist() == meta, (mt.tolist(), meta)
        w_list.append(w)
        s_list.append(s)
    return torch.stack(w_list).contiguous(), torch.stack(s_list).contiguous(), meta

def run_case(src_type, K=2048, N=256, E=4, T=5, topk=2, splitk=16, x_slot_major=False, out_sorted=True, seed=0):
    dev = torch.device("cuda")
    torch.manual_seed(seed)
    gw, gs, meta = make_bank(src_type, E, K, N, dev)
    uw, us, meta2 = make_bank(src_type + 100, E, K, N, dev) if False else (None, None, None)
    # second bank with different seed: perturb monkey via direct make
    uw, us, meta2 = make_bank(src_type, E, K, N, dev)
    # make up bank distinct by swapping vals: easiest recompute with xored codes? use make_bank pattern different; use same shape copy and re-prepare with different seed
    # Just reuse a fresh random generation:
    rng = np.random.default_rng(9000 + src_type)
    wl, sl = [], []
    for e in range(E):
        codes = rng.integers(0, 4, size=(N, K), dtype=np.uint8)
        g = K // 32
        scale_bits = np.array([0x2000, 0x2400, 0x2800, 0x2c00], dtype=np.uint64)[
            rng.integers(0, 4, size=(N, g))]
        signs = rng.integers(0, 1 << 32, size=(N, g), dtype=np.uint64) << np.uint64(16)
        high = (rng.integers(0, 256, size=(N, g), dtype=np.uint64) << np.uint64(48)) if src_type == 21 else np.zeros((N,g), np.uint64)
        w, s, _ = torch.ops._C.gguf_lattice_sm70_prepare(
            torch.from_numpy(codes).to(dev),
            torch.from_numpy((scale_bits | signs | high).astype(np.int64)).to(dev),
            src_type, 32)
        wl.append(w); sl.append(s)
    uw, us = torch.stack(wl).contiguous(), torch.stack(sl).contiguous()
    assert gs.dtype == us.dtype

    ids = torch.randint(0, E, (T, topk), dtype=torch.int64, device=dev)
    x = torch.randn(T, K, dtype=torch.float16, device=dev) * 0.1
    perm, inverse, offsets, sorted_ids, gids, goff = ext_route(ids, E)
    # routed x rows in sorted order
    routed_x = x[(perm.to(torch.int64) // topk)]
    S = T * topk
    out = torch.empty(S, N, dtype=torch.float16, device=dev)
    ext_w13(x, gw, gs, uw, us, perm, gids, goff, topk, out, x_slot_major, T, splitk, out_sorted, src_type)
    torch.cuda.synchronize()
    # engine reference
    wp_g, sp_g = torch.ops._C.awq_moe_build_strided_ptrs(gw, gs, *meta, E)
    wp_u, sp_u = torch.ops._C.awq_moe_build_strided_ptrs(uw, us, *meta, E)
    gate_ref = torch.empty(S, N, dtype=torch.float16, device=dev)
    up_ref = torch.empty(S, N, dtype=torch.float16, device=dev)
    torch.ops._C.gguf_lattice_grouped_vec_sm70_out(gate_ref, routed_x, offsets, wp_g, sp_g, src_type, E, 32)
    torch.ops._C.gguf_lattice_grouped_vec_sm70_out(up_ref, routed_x, offsets, wp_u, sp_u, src_type, E, 32)
    torch.cuda.synchronize()
    gate_ref_f = gate_ref.float()
    # mirror kernel half rounding and fp32 silu*up
    gh = gate_ref.float().half().float()
    uh = up_ref.float().half().float()
    ref = (gh / (1.0 + torch.exp(-gh)) * uh)
    if not out_sorted:
        # out rows are original slots; compare with ref[inverse]
        ref = ref[inverse.to(torch.int64)]
    if x_slot_major:
        # x passed as [S,K] already routed? caller would have to; not used here
        pass
    diff = (out.float() - ref).abs()
    denom = ref.abs().clamp_min(1e-3)
    rel = (diff / denom).max().item()
    print(f"src={src_type} K={K} N={N} E={E} T={T} topk={topk} splitk={splitk} "
          f"max_abs={diff.max().item():.6g} mean_abs={diff.mean().item():.6g} "
          f"max_rel={rel:.6g} ref_absmax={ref.abs().max().item():.4g} out_absmax={out.float().abs().max().item():.4g}")
    assert torch.allclose(out.float(), ref, atol=2e-2, rtol=3e-2), (diff.max().item(), rel)
    print("PASS")

if __name__ == "__main__":
    print("device", torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory // (1<<20))
    for src in (18, 21):
        for sk in (4, 8, 16):
            run_case(src, splitk=sk)
    # small shape K=512 for splitk 4? K%64, N%32
    run_case(18, K=512, N=64, E=3, T=4, topk=2, splitk=4, seed=3)
    run_case(21, K=512, N=64, E=3, T=4, topk=2, splitk=8, seed=4)
def run_down_case(src_type, E=4, K=256, N=2048, T=5, topk=2, splitk=4, seed=7):
    dev = torch.device("cuda")
    torch.manual_seed(seed)
    w, st, meta = make_bank(src_type, E, K, N, dev)
    ids = torch.randint(0, E, (T, topk), dtype=torch.int64, device=dev)
    perm, inverse, offsets, sorted_ids, gids, goff = ext_route(ids, E)
    S = T * topk
    x = torch.randn(S, K, dtype=torch.float16, device=dev) * 0.1
    out = torch.empty(S, N, dtype=torch.float16, device=dev)
    down_op = torch.ops.gguf_skinny_sm70.skinny_gguf_moe_lattice_down_sm70
    down_op(x, w, st, gids, goff, out, splitk, src_type)
    torch.cuda.synchronize()
    wp, sp = torch.ops._C.awq_moe_build_strided_ptrs(w, st, *meta, E)
    ref = torch.empty(S, N, dtype=torch.float16, device=dev)
    torch.ops._C.gguf_lattice_grouped_vec_sm70_out(ref, x, offsets, wp, sp, src_type, E, 32)
    torch.cuda.synchronize()
    diff = (out.float() - ref.float()).abs()
    print(f"DOWN src={src_type} K={K} N={N} splitk={splitk} max_abs={diff.max().item():.6g} "
          f"mean_abs={diff.mean().item():.6g} ref_absmax={ref.abs().max().item():.4g}")
    assert torch.allclose(out.float(), ref.float(), atol=2e-2, rtol=3e-2), diff.max().item()
    print("DOWN PASS")

    for src in (18, 21):
        run_down_case(src)
    run_down_case(21, K=512, N=512, splitk=8)
    run_down_case(21, K=256, N=2048, splitk=8)
    print("ALL PASS")
