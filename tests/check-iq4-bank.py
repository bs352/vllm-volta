#!/usr/bin/env python3
"""IQ4_XS bank 对拍（需空闲 SM70 GPU）。

同一份 canonical nibbles/scales 分别喂两条路径，比较输出:
  canonical: gguf_lut4_sm70_prepare → awq_moe_build_strided_ptrs
             → gguf_lut4_grouped_gemm_sm70_out（现役 TurboMind 分组 GEMM）
  skinny:    qpn_prepack 打包 → skinny_gguf_moe_qpn_sm70（本扩展, scale 复用 stats）

两种真实形状各测一轮: gate/up [K=2048, N=256] splitk=8、down [K=256, N=2048] splitk=4。
256 专家抽 8 个量级即可（E=8, 每专家 8 行）。这是补丁 07 上线前的最后一关。
"""
import argparse
import os
import sys

import torch

N_GATE, K_GATE = 256, 2048
N_DOWN, K_DOWN = 2048, 256
E, ROWS = 8, 8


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


def plain_stats_probe(n, k, dev):
    """prepare 的 stats 是 HMMA_884|OPERAND_V 打包序（convert_v3.cu:128），
    不是平凡 [K/32, N] 行主序。用唯一 int16 位型键过一次 prepare，标定
    (block, n) → 存储位置 的映射，返回 gather 索引 [K/32, N]。映射只依赖形状。"""
    kb = k // 32
    key = torch.arange(kb * n, device=dev, dtype=torch.int32).view(kb, n).to(torch.int16)
    probe_scales = key.view(torch.float16).t().contiguous()  # [n, kb] 位型即键
    codes0 = torch.zeros((n, k), dtype=torch.uint8, device=dev)
    _, st, _ = torch.ops._C.gguf_lut4_sm70_prepare(codes0, probe_scales, 0, 32)
    st = st.view(torch.int16)  # [kb, P]
    hit = st.unsqueeze(2) == key.unsqueeze(1)  # [kb, P, n]
    assert bool((hit.sum(1) == 1).all()), "探针键不唯一，映射不可标定"
    return hit.int().argmax(1)  # [kb, n]: 语义列 c 的存储位置


def one_case(op, dev, tag, N, K, splitk, site):
    torch.manual_seed(11 if K == K_GATE else 12)
    codes = torch.randint(0, 16, (E, N, K), dtype=torch.uint8, device=dev)
    scales = (torch.rand(E, N, K // 32, device=dev) * 0.048 + 0.002).half()

    # canonical 路径
    W, ST, meta = [], [], None
    for e in range(E):
        w, st, m = torch.ops._C.gguf_lut4_sm70_prepare(
            codes[e].contiguous(), scales[e].contiguous(), 0, 32)
        W.append(w)
        ST.append(st)
        meta = m.tolist()
    W = torch.stack(W)
    ST = torch.stack(ST)
    wp, sp = torch.ops._C.awq_moe_build_strided_ptrs(W, ST, *meta, E)

    S = E * ROWS
    inp = torch.randn(S, K, device=dev, dtype=torch.half)
    offs = torch.arange(0, S + 1, ROWS, device=dev, dtype=torch.int32)
    out_c = torch.empty((S, N), device=dev, dtype=torch.half)
    torch.ops._C.gguf_lut4_grouped_gemm_sm70_out(
        out_c, inp, offs, wp, sp, 0, E, 32)
    torch.cuda.synchronize()

    # skinny 路径（perm=恒等, x_slot_major=1: x 行=排序位次, 与 canonical 同序）
    qc = torch.stack([qpn_pack(codes[e], site) for e in range(E)])
    # stats 过探针标定成平凡布局再喂内核（与 07 补丁同一手法）
    idx = plain_stats_probe(N, K, dev)  # [kb, n]
    qs = ST.gather(2, idx.unsqueeze(0).expand(E, -1, -1)).contiguous().view(torch.uint8)
    perm = torch.arange(S, device=dev, dtype=torch.int32)
    gids = torch.arange(E, device=dev, dtype=torch.int32)
    goff = torch.cat([
        offs,
        torch.full((S - E,), S, device=dev, dtype=torch.int32),
    ]).contiguous()
    gs = torch.ones(E, device=dev, dtype=torch.float32)
    y = torch.empty((S, N), device=dev, dtype=torch.half)
    op(inp, qc, qs, gs, perm, gids, goff, 1, y, True, S, splitk, 1, 4)
    torch.cuda.synchronize()

    d = (y.float() - out_c.float()).abs()
    denom = out_c.float().abs().max().item()
    maxd = d.max().item()
    rel = maxd / max(denom, 1e-9)

    # 第三方参照：平凡语义 (kvalues × scale[n, k//32]) 的 FP32 矩阵乘，
    # 判定 skinny 与 canonical 各自谁偏离语义
    KV = torch.tensor([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25,
                       38, 53, 69, 89, 113], device=dev, dtype=torch.float32)
    ref = torch.empty((S, N), device=dev, dtype=torch.float32)
    for e in range(E):
        nib_e = codes[e].long()
        sc_e = scales[e].float()  # [N, K/32]
        W = KV[nib_e] * sc_e.repeat_interleave(32, dim=1)  # [N, K] fp32
        ref[e * ROWS:(e + 1) * ROWS] = inp[e * ROWS:(e + 1) * ROWS].float() @ W.t()
    ds = (y.float() - ref).abs().max().item()
    dc = (out_c.float() - ref).abs().max().item()
    ok = maxd <= 0.5 and rel <= 0.01
    print(f"{tag}: skinny vs canonical max|diff|={maxd:.4f} rel={rel:.2e} "
          f"({'PASS' if ok else 'FAIL'}) | skinny vs 语义参照 {ds:.4f} | "
          f"canonical vs 语义参照 {dc:.4f}")
    if not ok:
        i, j = d.argmax().item() // N, d.argmax().item() % N
        print(f"  最差点: row={i} n={j}: skinny={y[i, j].item():.4f} "
              f"canonical={out_c[i, j].item():.4f} 语义参照={ref[i, j].item():.4f}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", default=os.environ.get("GGUF_SKINNY_EXT_DIR", "."))
    ap.add_argument("--site", default=os.environ.get("VLLM_SITE_PACKAGES", ""))
    a = ap.parse_args()
    sos = sorted(f for f in os.listdir(a.ext) if f.endswith(".so"))
    assert sos, f"在 {a.ext} 没找到 .so"
    torch.ops.load_library(os.path.join(a.ext, sos[0]))
    # 引擎算子（gguf_lut4_sm70_prepare 等）注册在 vllm._C 扩展里，必须先加载
    sys.path.insert(0, a.site)
    import vllm._C  # noqa: F401
    op = torch.ops.gguf_skinny_sm70.skinny_gguf_moe_qpn_sm70
    dev = "cuda:0"

    ok1 = one_case(op, dev, "gate/up [K=2048,N=256] splitk=8", N_GATE, K_GATE, 8, a.site)
    ok2 = one_case(op, dev, "down  [K=256,N=2048] splitk=4", N_DOWN, K_DOWN, 4, a.site)
    print("RESULT:", "PASS" if ok1 and ok2 else "FAIL")
    sys.exit(0 if ok1 and ok2 else 1)


if __name__ == "__main__":
    main()
