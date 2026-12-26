#!/usr/bin/env python3
"""Verify the lattice canonical-bank prefill macro kernels against the
engine's canonical grouped kernels on synthetic banks.

Covers gate/up type 18/21 + down lattice (18/21) and the mixed
gate21 + QPN-packed IQ4_XS down (type 23) case used by IQ3_XXS layers 32-39.
"""
import os
import sys

import numpy as np
import torch

torch.manual_seed(0)
import vllm._C  # noqa: F401

so = os.environ.get("EXT_SO")
if not so:
    sys.exit("set EXT_SO=/path/to/gguf_skinny_sm70*.so")
torch.ops.load_library(so)
ext_w13 = torch.ops.gguf_skinny_sm70.skinny_gguf_moe_lattice_w13_silu_sm70
ext_route = torch.ops.gguf_skinny_sm70.skinny_gguf_route_stable_sm70
pf_lat = torch.ops.gguf_skinny_sm70.skinny_gguf_moe_lattice_prefill_sm70
pf_qpn = torch.ops.gguf_skinny_sm70.skinny_gguf_moe_lattice_prefill_qpn_down_sm70


def make_bank(src_type, E, K, N, dev, scale_bits=(0x2000, 0x2400, 0x2800, 0x2c00), tag=0):
    g = K // 32
    sb = np.array(scale_bits, dtype=np.uint64)
    w_list, s_list, meta = [], [], None
    for e in range(E):
        rng = np.random.default_rng(100 + e + src_type * 1000 + tag * 7777)
        codes = rng.integers(0, 4, size=(N, K), dtype=np.uint8)
        scale = sb[rng.integers(0, 4, size=(N, g))]
        signs = rng.integers(0, 1 << 32, size=(N, g), dtype=np.uint64) << np.uint64(16)
        if src_type == 21:
            high = rng.integers(0, 256, size=(N, g), dtype=np.uint64) << np.uint64(48)
        else:
            high = np.zeros((N, g), dtype=np.uint64)
        meta_in = (scale | signs | high).astype(np.int64)
        w, s, mt = torch.ops._C.gguf_lattice_sm70_prepare(
            torch.from_numpy(codes).to(dev), torch.from_numpy(meta_in).to(dev),
            src_type, 32,
        )
        if meta is None:
            meta = mt.tolist()
        else:
            assert mt.tolist() == meta
        w_list.append(w)
        s_list.append(s)
    return (torch.stack(w_list).contiguous(), torch.stack(s_list).contiguous(),
            meta)


def make_iq4_bank(E, K, N, dev):
    """Random IQ4_XS codes/scales -> (canonical weight/stats/meta, qpn codes,
    qpn scales int16 view bytes)."""
    g = K // 32
    w_list, st_list, qc_list = [], [], []
    for e in range(E):
        rng = np.random.default_rng(700 + e)
        codes = rng.integers(0, 16, size=(N, K), dtype=np.uint8)
        scales = (0.05 + 0.1 * rng.random((N, g))).astype(np.float16)
        w, st, mt = torch.ops._C.gguf_lut4_sm70_prepare(
            torch.from_numpy(codes).to(dev),
            torch.from_numpy(scales).to(dev),
            0, 32,
        )
        if e == 0:
            meta = mt.tolist()
        else:
            assert mt.tolist() == meta
        w_list.append(w)
        st_list.append(st)
        qc_list.append(qpn_pack_iq4(torch.from_numpy(codes).to(dev)))
    w_can = torch.stack(w_list).contiguous()
    st_can = torch.stack(st_list).contiguous()
    qc = torch.stack(qc_list).contiguous()
    qs = st_can.contiguous().view(torch.uint8)
    return w_can, st_can, meta, qc, qs


def qpn_pack_iq4(codes, byte_pairs=True):
    """Same packing as patch07's _skinny_gguf_qpn_pack (byte_pairs=True for
    IQ4_XS gate/up and mixed down banks)."""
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
    tiles, cgroups = n // 32, k // 16
    lane = torch.arange(32, device=codes.device)
    col = ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) > 0).long() * 4
    korder = torch.tensor(
        [0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15],
        device=codes.device,
    )
    nib = torch.stack([packed & 0xF, packed >> 4], dim=-1).view(n, k)
    kidx = torch.arange(cgroups, device=codes.device).view(cgroups, 1) * 16 + \
        korder.view(1, 16)
    qc = torch.empty(tiles, cgroups, 32, 8, dtype=torch.uint8, device=codes.device)
    for t in range(tiles):
        ncol = (t * 32 + col).view(32, 1)
        for g in range(cgroups):
            kg = kidx[g].view(1, 16)
            nb = nib[ncol.expand(32, 16), kg.expand(32, 16)]
            qc[t, g] = (nb[:, 0::2] | (nb[:, 1::2] << 4)).to(torch.uint8)
    return qc.view(-1).contiguous()


def ref_gate_up(x_sorted, offsets, gate, up, src, E, meta, inter):
    dev = x_sorted.device
    wp_g, sp_g = torch.ops._C.awq_moe_build_strided_ptrs(gate[0], gate[1], *meta, E)
    wp_u, sp_u = torch.ops._C.awq_moe_build_strided_ptrs(up[0], up[1], *meta, E)
    gate_ref = torch.empty(x_sorted.shape[0], inter,
                           dtype=torch.float16, device=dev)
    up_ref = torch.empty_like(gate_ref)
    torch.ops._C.gguf_lattice_grouped_vec_sm70_out(
        gate_ref, x_sorted, offsets, wp_g, sp_g, src, E, 32)
    torch.ops._C.gguf_lattice_grouped_vec_sm70_out(
        up_ref, x_sorted, offsets, wp_u, sp_u, src, E, 32)
    gh = gate_ref.float().half().float()
    uh = up_ref.float().half().float()
    hidden = (gh / (1.0 + torch.exp(-gh)) * uh).half()
    return hidden, gate_ref, up_ref


def ref_down_lattice(hidden, offsets, down, dtype, E, meta, N):
    wp, sp = torch.ops._C.awq_moe_build_strided_ptrs(down[0], down[1], *meta, E)
    out = torch.empty(hidden.shape[0], N,
                      dtype=torch.float16, device=hidden.device)
    torch.ops._C.gguf_lattice_grouped_vec_sm70_out(
        out, hidden, offsets, wp, sp, dtype, E, 32)
    return out


def run_lattice_case(gate_type, down_type, E=4, M=96, topk=8, K=2048,
                     inter=256, N=2048, seed=0):
    dev = torch.device("cuda")
    torch.manual_seed(seed)
    gw, gs, m_g = make_bank(gate_type, E, K, inter, dev)
    uw, us, m_u = make_bank(gate_type, E, K, inter, dev, tag=1)
    dw, ds, m_d = make_bank(down_type, E, inter, N, dev)
    ids = torch.randint(0, E, (M, topk), dtype=torch.int64, device=dev)
    # make each token's topk distinct, like real routing
    for t in range(M):
        ids[t] = torch.randperm(E, device=dev)[:topk] if topk <= E else ids[t]
    wts = torch.rand(M, topk, dtype=torch.float32, device=dev)
    wts = wts / wts.sum(dim=1, keepdim=True)
    x = (torch.randn(M, K, dtype=torch.float32, device=dev) * 0.01).half()
    flat = ids.reshape(-1)
    order = torch.argsort(flat, stable=True)
    sorted_ids = flat[order]
    boundaries = torch.arange(E + 1, device=dev, dtype=torch.int64)
    offsets = torch.searchsorted(sorted_ids, boundaries).to(torch.int32)
    inverse = torch.empty(M * topk, dtype=torch.long, device=dev)
    inverse[order] = torch.arange(M * topk, device=dev)
    S = M * topk
    x_sorted = x[(order // topk).long()]
    hidden, gate_ref, up_ref = ref_gate_up(x_sorted, offsets, (gw, gs), (uw, us),
                                           gate_type, E, m_g, inter)
    down_ref = ref_down_lattice(hidden, offsets, (dw, ds), down_type, E, m_d, N)
    # unroute sorted rows -> original slots -> weighted token sum
    y_slots = down_ref.float()[inverse]
    y_tok = y_slots.view(M, topk, N)
    ref = (y_tok * wts[..., None]).sum(dim=1).half()

    out = torch.empty((M, N), dtype=torch.float16, device=dev)
    ids32 = ids.to(torch.int32).contiguous()
    pf_lat(out, x, ids32, wts.contiguous(), gw, gs, uw, us, dw, ds,
           E, gate_type, down_type)
    torch.cuda.synchronize()
    diff = (out.float() - ref.float()).abs()
    denom = ref.float().abs().clamp_min(1e-3)
    rel = (diff / denom).max().item()
    print(f"LAT g={gate_type} d={down_type} M={M} topk={topk} E={E}: "
          f"max_abs={diff.max().item():.4g} mean_abs={diff.mean().item():.4g} "
          f"max_rel={rel:.4g} ref_absmax={ref.float().abs().max().item():.4g} "
          f"out_absmax={out.float().abs().max().item():.4g}")
    assert torch.isfinite(out).all()
    assert torch.allclose(out.float(), ref.float(), atol=2e-2, rtol=4e-2), \
        (diff.max().item(), rel)
    print("PASS")


def run_qpn_case(E=8, M=96, topk=8, K=2048, inter=256, N=2048, seed=1):
    dev = torch.device("cuda")
    torch.manual_seed(seed)
    gate_type = 21
    gw, gs, m_g = make_bank(gate_type, E, K, inter, dev)
    uw, us, _ = make_bank(gate_type, E, K, inter, dev, tag=1)
    dw_can, ds_can, m_d, dq, dqs = make_iq4_bank(E, inter, N, dev)
    ids = torch.randint(0, E, (M, topk), dtype=torch.int64, device=dev)
    for t in range(M):
        ids[t] = torch.randperm(E, device=dev)[:topk]
    wts = torch.rand(M, topk, dtype=torch.float32, device=dev)
    wts = wts / wts.sum(dim=1, keepdim=True)
    x = (torch.randn(M, K, dtype=torch.float32, device=dev) * 0.01).half()
    flat = ids.reshape(-1)
    order = torch.argsort(flat, stable=True)
    sorted_ids = flat[order]
    boundaries = torch.arange(E + 1, device=dev, dtype=torch.int64)
    offsets = torch.searchsorted(sorted_ids, boundaries).to(torch.int32)
    inverse = torch.empty(M * topk, dtype=torch.long, device=dev)
    inverse[order] = torch.arange(M * topk, device=dev)
    S = M * topk
    x_sorted = x[(order // topk).long()]
    hidden, _, _ = ref_gate_up(x_sorted, offsets, (gw, gs), (uw, us),
                               gate_type, E, m_g, inter)
    wp, sp = torch.ops._C.awq_moe_build_strided_ptrs(dw_can, ds_can, *m_d, E)
    down_ref = torch.empty(S, N, dtype=torch.float16, device=dev)
    torch.ops._C.gguf_lut4_grouped_gemm_sm70_out(
        down_ref, hidden, offsets, wp, sp, 0, E, 32)
    y_slots = down_ref.float()[inverse].view(M, topk, N)
    ref = (y_slots * wts[..., None]).sum(dim=1).half()

    out = torch.empty((M, N), dtype=torch.float16, device=dev)
    pf_qpn(out, x, ids.to(torch.int32).contiguous(), wts.contiguous(),
           gw, gs, uw, us, dq, dqs, E, gate_type)
    torch.cuda.synchronize()
    diff = (out.float() - ref.float()).abs()
    denom = ref.float().abs().clamp_min(1e-3)
    rel = (diff / denom).max().item()
    print(f"QPN g={gate_type} M={M} topk={topk} E={E}: "
          f"max_abs={diff.max().item():.4g} mean_abs={diff.mean().item():.4g} "
          f"max_rel={rel:.4g} ref_absmax={ref.float().abs().max().item():.4g} "
          f"out_absmax={out.float().abs().max().item():.4g}")
    assert torch.isfinite(out).all()
    assert torch.allclose(out.float(), ref.float(), atol=2e-2, rtol=4e-2), \
        (diff.max().item(), rel)
    print("PASS")


if __name__ == "__main__":
    print("device", torch.cuda.get_device_name(0))
    cases = [
        ("lat18_21", lambda: run_lattice_case(18, 21)),
        ("lat21_21", lambda: run_lattice_case(21, 21)),
        ("lat21_18", lambda: run_lattice_case(21, 18)),
        ("lat18_21_small", lambda: run_lattice_case(18, 21, M=17, topk=4, E=4)),
        ("qpn_g21", lambda: run_qpn_case()),
    ]
    ok = True
    for name, fn in cases:
        try:
            fn()
        except AssertionError as e:
            print(f"FAIL {name}: {e}")
            ok = False
        except Exception as e:
            import traceback
            print(f"ERROR {name}: {type(e).__name__}: {e}")
            traceback.print_exc()
            ok = False
    print("ALL PASS" if ok else "SOME FAILED")
