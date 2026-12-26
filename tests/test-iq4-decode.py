#!/usr/bin/env python3
"""IQ4_XS skinny QPN 内核解码单元测试（需空闲 SM70 GPU）。

用法:
    GGUF_SKINNY_EXT_DIR=/path/to/ext python3 tests/test-iq4-decode.py

两段:
  1. one-hot 精确对拍 (atol=0): x=单位阵, 每行只点亮一个 k, 输出必须逐位等于
     round_fp16(kvalues_iq4nl[nibble] * scale) —— 锁死查表值、(i,i+4) 配对、
     korder 交错、lane→列映射、按 32 码块取 scale 的每一个位置。
  2. 随机 GEMM 对 fp64 NumPy 参考（容差: fp16 输出 + 求和序差异）。

op 契约: qcodes/qscales 是 **E 个专家堆叠**的张量（[E, ...]），goff 长度 S+1
（E+1 个真条目 + S-E 个空组补齐）。E=2 里专家 1 全程空组，顺带覆盖空组路径。

kvalues_iq4nl 取自仓库 ggml-common.h 官方表（与 transform.h 常量表逐值一致）。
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

N, K, E = 32, 64, 2


def qpn_pack(codes, site, byte_pairs=True):
    # 与 patches/07 相同的打包路径：复用引擎的 qpn_prepack（必须走真实现，
    # 不能在测试里重抄一份，否则测试与引擎可能各自一致地错）。
    # v11: byte_pairs=True（IQ4 gate/up）按原 k-pair 字节序打包（列置换取
    # qpn_prepack korder 的逆）；affine down 传 False 保持旧交织布局。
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", default=os.environ.get("GGUF_SKINNY_EXT_DIR", "."))
    ap.add_argument("--site", default=os.environ.get("VLLM_SITE_PACKAGES", ""))
    a = ap.parse_args()

    sos = sorted(f for f in os.listdir(a.ext) if f.endswith(".so")) if os.path.isdir(a.ext) else []
    assert sos, f"在 {a.ext} 没找到 .so"
    torch.ops.load_library(os.path.join(a.ext, sos[0]))
    op = torch.ops.gguf_skinny_sm70.skinny_gguf_moe_qpn_sm70
    dev = "cuda:0"
    torch.manual_seed(7)

    nib = torch.randint(0, 16, (E, N, K), dtype=torch.uint8, device=dev)
    scales = (torch.rand(E, N, K // 32, device=dev) * 0.048 + 0.002).half()
    qc = torch.stack([qpn_pack(nib[e], a.site) for e in range(E)])
    qs = (torch.stack([scales[e].t() for e in range(E)]).contiguous()
          .view(torch.uint8))
    assert qc.numel() == E * N * (K >> 1), qc.numel()
    assert qs.numel() == E * N * (K >> 4), qs.numel()

    # 路由: 64 个槽全给专家 0，perm=恒等（x_slot_major=1，x 行=槽位=k 序号）；
    # goff = [0, S, S] + 空组补齐到 S+1
    T, topk = 64, 1
    S = T * topk
    perm = torch.arange(S, device=dev, dtype=torch.int32)
    gids = torch.arange(E, device=dev, dtype=torch.int32)
    goff = torch.cat([
        torch.tensor([0, S, S], device=dev, dtype=torch.int32),
        torch.full((S - E,), S, device=dev, dtype=torch.int32),
    ]).contiguous()
    assert goff.numel() == S + 1, goff.numel()
    gs = torch.ones(E, device=dev, dtype=torch.float32)
    x = torch.eye(K, device=dev, dtype=torch.half)

    y = torch.empty((S, N), dtype=torch.float16, device=dev)
    op(x, qc, qs, gs, perm, gids, goff, topk, y, True, T, 4, 1, 4)
    torch.cuda.synchronize()

    # 参考: value[n,k] = round_fp16(kvalues[nib[n,k]] * scale[n,k//32])，专家 0
    nib_np = nib[0].cpu().numpy()
    sc_np = scales[0].float().cpu().numpy()
    ref = (KV[nib_np.astype(np.int64)] * sc_np[np.arange(N)[:, None],
                                               np.arange(K) // 32])
    ref = torch.from_numpy(ref).to(dev).half().t().contiguous()  # [S,N] = [K,N]

    # 1) one-hot 逐位对拍
    eq = torch.equal(y, ref)
    if not eq:
        bad = (y != ref).nonzero()
        k_bad = sorted({int(i) for i, _ in bad.tolist()})
        print(f"FAIL one-hot: {bad.numel()} 处不等，涉及 k = {k_bad[:16]}")
        for i, j in bad.tolist()[:8]:
            print(f"  slot(k)={i} n={j}: got {y[i, j].item():.4f} "
                  f"want {ref[i, j].item():.4f} "
                  f"nibble={nib_np[j, i]} scale={sc_np[j, i // 32]:.5f}")
    else:
        print("PASS one-hot (atol=0): 64×64 全部逐位相等")

    # 2) 随机 GEMM 对 fp64 参考（4 槽全给专家 0，goff 补齐到 S2+1=5）
    x2 = torch.randn(4, K, device=dev, dtype=torch.half)
    perm2 = torch.arange(4, device=dev, dtype=torch.int32)
    goff2 = torch.cat([
        torch.tensor([0, 4, 4], device=dev, dtype=torch.int32),
        torch.full((4 - E,), 4, device=dev, dtype=torch.int32),
    ]).contiguous()
    y2 = torch.empty((4, N), dtype=torch.float16, device=dev)
    op(x2, qc, qs, gs, perm2, gids, goff2, 1, y2, True, 4, 4, 1, 4)
    torch.cuda.synchronize()
    W64 = KV[nib_np.astype(np.int64)] * sc_np[np.arange(N)[:, None],
                                              np.arange(K) // 32]
    ref2 = torch.from_numpy(x2.float().cpu().numpy() @ W64.T).to(dev)
    d = (y2.float() - ref2).abs().max().item()
    print(f"random GEMM: max|diff| = {d:.4f} "
          f"({'PASS' if d <= 0.5 else 'FAIL'}, 容差 0.5 = fp16 求和序差)")
    ok = eq and d <= 0.5
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
