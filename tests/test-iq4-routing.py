#!/usr/bin/env python3
"""关卡 3：带随机路由的端到端 MoE 检查（引擎里 apply() 实际走的胶水）。

t1/t2 用的是 perm=恒等、topk=1、每专家固定行数的平凡路由，测不到这些：
  - 槽数 < 专家数（解码恒成立：4 token x 8 = 32 槽 对 256 专家）
  - perm 非恒等 + x_slot_major=False（按 token 存的 x）
  - 输出写回原槽位（不经过 unroute）
  - down 未打包（canonical bank）时排序位次的衔接
  - 同一段里有多行（同 token 内专家重复）
这里直接调用补丁 07 打进 gguf_turbomind_moe.py 的 _skinny_gguf_moe_forward，
对照 FP32 参考。

运行（需空闲 GPU；系统 python3 没有 torch，必须用引擎解释器）：
  GGUF_SKINNY_EXT_DIR=/path/to/ext <engine python> tests/test-iq4-routing.py
空跑（任何有 torch 的机器，不占 GPU）：python3 test-iq4-routing.py --dry-run
  从 07 补丁里原样抽出 _skinny_gguf_moe_forward，内核换成按源码契约写的 CPU 模拟。
  它只验证规划器、数据类型和两种 down 的衔接，不能代替 GPU 上的真跑。
"""
import argparse
import os
import sys
import types

import numpy as np
import torch

KV = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float64,
)
E, N, K, TOPK = 256, 128, 128, 8  # gate/up/down 都是 [K=128 -> N=128]
TOL = 0.02  # 每个 token：max|diff| / max|ref|；路由错位会在 0.1 以上
# scale 的量级要让三层串起来后每一步都是 O(1)。t1 用的 [0.002, 0.05] 只适合单个
# 矩阵乘；三层串联时 down 的单槽位输出约 2% 的概率超过 FP16 上限 65504 变成 inf，
# 会被误判成路由错误。
SC_LO, SC_HI = 0.0005, 0.0025


def qpn_pack(codes, site, byte_pairs=True):
    # 与补丁 07 同一条打包路径（引擎的 qpn_prepack）。
    # v11: IQ4 gate/up byte_pairs=True；affine down byte_pairs=False。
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


def make_qpn_bank(nib, scales, site, dry=False):
    """nib [E,N,K] uint8，scales [E,N,K/32] half -> 补丁登记的两个缓冲。"""
    if dry:  # 空跑：CPU 模拟的内核直接吃稠密权重
        return types.SimpleNamespace(qpn_codes=dense(nib, scales),
                                     qpn_scales=None, n=nib.shape[1])
    codes = torch.stack([qpn_pack(nib[e], site) for e in range(nib.shape[0])])
    # 内核按 [E][K/32][N] 的 FP16 位型直读（MODE 4），即每个专家的 scales 转置。
    stats = torch.stack([scales[e].t() for e in range(nib.shape[0])])
    qs = stats.contiguous().view(torch.uint8)
    e, n, k = nib.shape
    assert codes.numel() == e * n * (k >> 1), codes.numel()
    assert qs.numel() == e * n * (k >> 4), qs.numel()
    return types.SimpleNamespace(qpn_codes=codes, qpn_scales=qs, n=n)


class CanonBank:
    """接口同 GGUFExpertBank.forward(x, offsets, ids)，内部用现役 canonical 算子。"""

    def __init__(self, nib, scales, dry=False):
        self.dry = dry
        self.w = dense(nib, scales) if dry else None
        w, st, meta = [], [], None
        for e in range(0 if dry else nib.shape[0]):
            wi, si, m = torch.ops._C.gguf_lut4_sm70_prepare(
                nib[e].contiguous(), scales[e].contiguous(), 0, 32)
            w.append(wi)
            st.append(si)
            meta = m.tolist()
        if not dry:
            # 保活底层权重/统计张量：strided ptrs 只记裸地址（引擎里由
            # register_buffer 保活），临时 torch.stack 会被释放后复写。
            self._w = torch.stack(w)
            self._st = torch.stack(st)
            self.wp, self.sp = torch.ops._C.awq_moe_build_strided_ptrs(
                self._w, self._st, *meta, nib.shape[0])
        self.n = nib.shape[1]

    def __call__(self, *args):  # 真实 bank 是 nn.Module，引擎里直接 db(...) 调用
        return self.forward(*args)

    def forward(self, x, offsets, ids):
        if self.dry:  # 每专家一段连续行，输入输出都在排序位次上
            out = torch.empty((x.shape[0], self.n), dtype=torch.float16)
            for e in range(E):
                b, t = int(offsets[e]), int(offsets[e + 1])
                if t > b:
                    out[b:t] = (x.float()[b:t] @ self.w[e].t()).half()
            return out
        out = torch.empty((x.shape[0], self.n), dtype=x.dtype, device=x.device)
        torch.ops._C.gguf_lut4_grouped_gemm_sm70_out(
            out, x, offsets, self.wp, self.sp, 0, E, 32)
        return out


def dense(nib, scales):
    """[E,N,K] nibbles + [E,N,K/32] scales -> FP32 权重 [E,N,K]。"""
    kv = torch.from_numpy(KV).to(device=nib.device, dtype=torch.float32)
    return kv[nib.long()] * scales.float().repeat_interleave(32, dim=2)


def dense_affine(nib, scales, mins):
    """nib [E,N,K] 0..15 + scales/mins [E,N,K/32] -> FP32 W = nib*scale + min。
    mins 是加性偏置（Q4_K 转码后为负），与引擎 AffineGGUFProjection 一致。"""
    sc = scales.float().repeat_interleave(32, dim=2)
    mn = mins.float().repeat_interleave(32, dim=2)
    return nib.float() * sc + mn


def make_affine_bank(nib, scales, mins, site, dry=False):
    """Q4_K 风格 affine down bank：dry-run qpn_codes 是稠密 W；GPU 上为 QPN 打包
    codes + [E,K/32,N] int32（低 half=scale，高 half=min）。"""
    if dry:
        return types.SimpleNamespace(
            qpn_codes=dense_affine(nib, scales, mins),
            qpn_aff_scales=torch.zeros(1),
            n=nib.shape[1],
        )
    codes = torch.stack([qpn_pack(nib[e], site, byte_pairs=False) for e in range(nib.shape[0])])
    st = torch.stack([
        torch.stack([scales[e].t().contiguous(),
                     mins[e].t().contiguous()], dim=-1).contiguous()
        for e in range(nib.shape[0])
    ]).contiguous().view(torch.int32)
    return types.SimpleNamespace(qpn_codes=codes, qpn_aff_scales=st,
                                 n=nib.shape[1])


def reference(x, ids, w, wg, wu, wd):
    """out[t] = sum_k w[t,k] * (silu(x_t Wg_e^T) * (x_t Wu_e^T)) Wd_e^T，FP32。"""
    out = torch.zeros((x.shape[0], N), dtype=torch.float32, device=x.device)
    xf = x.float()
    for t in range(x.shape[0]):
        for k in range(ids.shape[1]):
            e = int(ids[t, k])
            h = torch.nn.functional.silu(xf[t] @ wg[e].t()) * (xf[t] @ wu[e].t())
            out[t] += w[t, k].float() * (h @ wd[e].t())
    return out


def one_case(fn, tag, tokens, dup, wg, wu, wd, dev):
    ids = torch.randint(0, E, (tokens, TOPK), device=dev, dtype=torch.int64)
    if not dup:  # 真实 topk 在同一 token 内不重复；dup=True 时刻意允许重复
        for t in range(tokens):
            ids[t] = torch.randperm(E, device=dev)[:TOPK]
    w = torch.rand((tokens, TOPK), device=dev).float()
    w = w / w.sum(1, keepdim=True)
    x = torch.randn((tokens, K), device=dev, dtype=torch.float16)
    ref = reference(x, ids, w, wg, wu, wd)
    y = fn(x, ids, w).float()
    rel = ((y - ref).abs().max(1).values / ref.abs().max(1).values.clamp_min(1e-6))
    worst = rel.max().item()
    ok = worst <= TOL
    if not ok:
        b = int(rel.argmax())
        finite = torch.isfinite(y).all(1)
        print("  诊断 token #%d：输出 max|y|=%.4g，非有限值 %d 个；参考 max|ref|=%.4g"
              % (b, y[b].abs().max().item(), int((~finite).sum()), ref[b].abs().max().item()))
        if not bool(finite.all()):
            print("  → 输出含 inf/nan：多半是 FP16 溢出（测试数据过大），不是路由错误")
        elif worst > 0.1:
            print("  → 误差远大于舍入量级：路由或取行错位")
    print("%s T=%d slots=%d dup=%s: 每 token 相对误差 max %.4f（最差的 token #%d）"
          " %s" % (tag, tokens, tokens * TOPK, dup, worst, int(rel.argmax()),
                   "PASS" if ok else "FAIL (容差 %.2f)" % TOL))
    return ok


def weighted_reduce_rows(expert_rows, topk_weights, dtype):
    # 与引擎 sm70/reduction.py 相同的 FP32 语义
    return (expert_rows.float() * topk_weights[..., None].float()).sum(1).to(dtype)


def emulated_kernel(x, qcodes, qscales, gs, perm, gids, goff, topk, y,
                    x_slot_major, num_tokens, splitk, nacc, scale_mode):
    """按 skinny_moe_qpn_sm70.cu 的契约写的 CPU 模拟：
    grid.y = 槽数；组 g 处理排序位次 goff[g]..goff[g+1])，专家 gids[g]；
    slot = perm[s]；取 x 的第 (x_slot_major ? slot : slot // topk) 行；写 y[slot]。"""
    xf, slots = x.float(), perm.numel()
    for g in range(slots):
        beg, end = int(goff[g]), int(goff[g + 1])
        if end <= beg:
            continue
        orig = [int(perm[s]) for s in range(beg, end)]
        rows = torch.stack([xf[s if x_slot_major else s // topk] for s in orig])
        out = (rows @ qcodes[int(gids[g])].t()).half()
        for i, s in enumerate(orig):
            y[s] = out[i]


def emulated_w13(x, gcodes, gstats, ucodes, ustats, perm, gids, goff, topk,
                 inter, x_slot_major, num_tokens, splitk, out_sorted,
                 zero_out=None):
    """v4/v5 w13_silu 融合内核的 CPU 提交：按压缩路由逐槽位算 gate/up（dry-run
    的 qpn_codes 是稠密权重），half 舍入后 silu(gate)*up 写到 out_sorted ? 排序
    位次 : 原槽位。v8 起可选把 fused down 的输出缓冲清零。"""
    if zero_out is not None:
        zero_out.zero_()
    xf = x.float()
    slots = perm.numel()
    for g in range(slots):
        beg, end = int(goff[g]), int(goff[g + 1])
        if end <= beg:
            continue
        e = int(gids[g])
        for s in range(beg, end):
            slot = int(perm[s])
            row = xf[slot if x_slot_major else slot // topk]
            gf = (row @ gcodes[e].t()).half().float()
            uf = (row @ ucodes[e].t()).half().float()
            inter[s if out_sorted else slot] = (
                torch.nn.functional.silu(gf) * uf).half()


def emulated_affine(x, qcodes, qscales, perm, gids, goff, topk, y,
                    x_slot_major, num_tokens, splitk):
    """QPN affine 解码内核 (skinny_gguf_moe_qpn_affine_sm70) 的 CPU 模拟：
    dry-run 的 qcodes 是稠密 W（qscales/scale-min 不参与）。"""
    xf = x.float()
    slots = perm.numel()
    for g in range(slots):
        beg, end = int(goff[g]), int(goff[g + 1])
        if end <= beg:
            continue
        e = int(gids[g])
        for s in range(beg, end):
            slot = int(perm[s])
            row = xf[slot if x_slot_major else slot // topk]
            y[slot] = (row @ qcodes[e].t()).half()


def emulated_affine_fused(x, qcodes, qscales, perm, gids, goff, topk,
                          topk_w, y, num_tokens, splitk):
    """v8 fused affine down + weighted unroute 的 CPU 模拟：x 是排序序 hidden，
    perm[s] 是排序位次 s 的原槽位，按 token 加权累加（fp16 舍入模拟 atomic）。"""
    slots = perm.numel()
    tw = topk_w.reshape(-1)
    for g in range(slots):
        beg, end = int(goff[g]), int(goff[g + 1])
        if end <= beg:
            continue
        e = int(gids[g])
        for s in range(beg, end):
            slot = int(perm[s])
            tok = slot // topk
            val = (x[s].float() @ qcodes[e].float().t()) * float(tw[slot])
            y[tok] = (y[tok].float() + val).half()


def fake_route(ids, experts):
    """v5 稳定序路由规划的 CPU 替身：与 skinny_gguf_route_stable_kernel 同契约。
    perm[pos]=原槽位, inverse[r]=pos, offsets(E+1) 全前缀, sorted_ids[pos]=e,
    压缩 gids/goff（组按 expert 升序，未用项垫 0/S）。不搬行。"""
    tokens, top_k = ids.shape
    slots = tokens * top_k
    flat = ids.reshape(-1).to(torch.int64)
    order = torch.argsort(flat, stable=True)   # perm: 排序位次 -> 原槽位
    sorted_ids = flat[order]
    inverse = order.argsort().to(torch.int32)
    offsets = torch.searchsorted(
        sorted_ids, torch.arange(experts + 1)).to(torch.int32)
    new_group = torch.ones(slots, dtype=torch.bool)
    new_group[1:] = sorted_ids[1:] != sorted_ids[:-1]
    starts = torch.nonzero(new_group, as_tuple=False).reshape(-1)
    ng = starts.numel()
    gids = torch.zeros(slots, dtype=torch.int32)
    goff = torch.full((slots + 1,), slots, dtype=torch.int32)
    gids[:ng] = sorted_ids[starts].to(torch.int32)
    goff[:ng] = starts.to(torch.int32)
    return order.to(torch.int32), inverse, offsets, sorted_ids, gids, goff


def _install_fake_ops():
    """v2/v3 helper 里 from vllm import _custom_ops —— dry-run 用 CPU 替身顶上。

    语义按引擎源码逐条对照：
    - try_native_plan_skinny_routes_e256：稳定排序出压缩路由，perm[s]=排序位次
      s 的原槽位，gids 长 S、goff 长 S+1（空组垫 S），全 int32。
    - sm70_small_expert_route：_small_route 的 torch 回退分支；
      inverse[原槽位] = 排序位次（int32）。
    - sm70_small_expert_unroute：按 inverse 散写回并乘路由权重求和。
    """
    ops = types.SimpleNamespace()

    def plan(topk_ids, experts):
        tokens, top_k = topk_ids.shape
        slots = tokens * top_k
        if not (0 < experts <= 256 and 1 <= slots <= 512):
            return None  # 与真 planner 的适配带一致，覆盖 helper 的回落分支
        flat = topk_ids.reshape(-1).to(torch.int64)
        order = torch.argsort(flat, stable=True)
        sorted_e = flat[order]
        new_group = torch.ones(slots, dtype=torch.bool)
        new_group[1:] = sorted_e[1:] != sorted_e[:-1]
        gidx = torch.cumsum(new_group, 0) - 1
        goff = torch.full((slots + 1,), slots, dtype=torch.int64)
        goff.scatter_reduce_(0, gidx,
                             torch.arange(slots, dtype=torch.int64),
                             reduce="amin")
        gids = torch.zeros(slots, dtype=torch.int64)
        gids.scatter_(0, gidx, sorted_e)
        return (order.to(torch.int32), gids.to(torch.int32),
                goff.to(torch.int32))

    def route(x, ids, experts):
        m, top_k = ids.shape
        sorted_ids, order = ids.reshape(-1).long().sort(stable=True)  # 引擎 triton 是稳定序
        boundaries = torch.arange(experts + 1)
        offsets = torch.searchsorted(sorted_ids, boundaries).to(torch.int32)
        routed = x[(order // top_k)].contiguous()
        inverse = order.argsort().to(torch.int32)
        return routed, offsets, sorted_ids, inverse

    def unroute(down, inverse, weights):
        m, top_k = weights.shape
        restored = down[inverse.long()].view(m, top_k, down.shape[1])
        return ((restored.float() * weights[:, :, None].float())
                .sum(1).to(down.dtype))

    ops.try_native_plan_skinny_routes_e256 = plan
    vllm = types.ModuleType("vllm")
    vllm._custom_ops = ops
    sys.modules["vllm"] = vllm
    # route/unroute 在引擎里注册于 torch.ops.vllm 命名空间（helper 直呼它），
    # 这里用 torch.library 注册同名 CPU 实现顶上。
    global _FAKE_LIB  # Library 被 GC 会连带注销其注册，须保活
    lib = torch.library.Library("vllm", "FRAGMENT")
    _FAKE_LIB = lib
    lib.define(
        "sm70_small_expert_route(Tensor x, Tensor ids, int experts) "
        "-> (Tensor, Tensor, Tensor, Tensor)")
    lib.impl("sm70_small_expert_route", route, "CPU")
    lib.define(
        "sm70_small_expert_unroute(Tensor down, Tensor inverse, Tensor weights) "
        "-> Tensor")
    lib.impl("sm70_small_expert_unroute", unroute, "CPU")


def load_helper_from_patch(patch_path):
    """从 07 补丁里原样抽出 _skinny_gguf_moe_forward（第一个 hunk 里的函数）。"""
    lines = open(patch_path).read().split("\n")
    i = next(k for k, l in enumerate(lines)
             if l.startswith("+def _skinny_gguf_moe_forward"))
    body = []
    for l in lines[i:]:
        if not l.startswith("+") or l == "+":
            break
        body.append(l[1:])
    ns = {"torch": torch, "_SKINNY_GGUF_QPN_OP": emulated_kernel,
          "_SKINNY_GGUF_ROUTE_OP": fake_route,
          "_SKINNY_GGUF_W13_OP": emulated_w13,
          "_SKINNY_GGUF_AFFINE_OP": emulated_affine,
          "_SKINNY_GGUF_AFFINE_FUSED_OP": emulated_affine_fused,
          "_SKINNY_GGUF_PREFILL_OP": None,  # exercise the torch-glue prefill fallback
          "_skinny_gguf_ones": lambda dev, n: torch.ones(n, dtype=torch.float32),
          "_skinny_gguf_perm": lambda dev, s: torch.arange(s, dtype=torch.int32),
          "weighted_reduce_rows": weighted_reduce_rows}
    exec("\n".join(body), ns)
    return ns["_skinny_gguf_moe_forward"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="不占 GPU：被测函数取自补丁，内核用 CPU 模拟")
    ap.add_argument("--patch", default=os.path.join(os.path.dirname(
        os.path.abspath(__file__)), "..", "patches", "07-skinny-iq4-qpn.patch"))
    ap.add_argument("--ext", default=os.environ.get("GGUF_SKINNY_EXT_DIR", "."))
    ap.add_argument("--site", default=os.environ.get("VLLM_SITE_PACKAGES", ""))
    a = ap.parse_args()

    if a.dry_run:
        _install_fake_ops()
        fn = load_helper_from_patch(a.patch)
        dev = "cpu"
        torch.manual_seed(23)
        nib = [torch.randint(0, 16, (E, N, K), dtype=torch.uint8) for _ in range(3)]
        scales = [(torch.rand(E, N, K // 32) * (SC_HI - SC_LO) + SC_LO).half() for _ in range(3)]
        wg, wu, wd = (dense(nib[i], scales[i]) for i in range(3))
        gate, up = (make_qpn_bank(nib[i], scales[i], None, dry=True) for i in range(2))
        down_qpn = make_qpn_bank(nib[2], scales[2], None, dry=True)
        down_canon = CanonBank(nib[2], scales[2], dry=True)
        mins_aff = -(torch.rand(E, N, K // 32) * (4 * SC_HI)).half()
        wd_aff = dense_affine(nib[2], scales[2], mins_aff)
        down_aff = make_affine_bank(
            nib[2], scales[2], mins_aff, None, dry=True)
        packed = lambda x, ids, w: fn(x, ids, w, gate, up, down_qpn, E)
        canon = lambda x, ids, w: fn(x, ids, w, gate, up, down_canon, E)
        affine = lambda x, ids, w: fn(x, ids, w, gate, up, down_aff, E)
        results = [
            one_case(packed, "全打包      ", 1, False, wg, wu, wd, dev),
            one_case(packed, "全打包      ", 4, False, wg, wu, wd, dev),
            one_case(packed, "全打包      ", 40, False, wg, wu, wd, dev),
            one_case(packed, "全打包(预填回落)", 80, False, wg, wu, wd, dev),
            one_case(packed, "全打包      ", 4, True, wg, wu, wd, dev),
            one_case(canon, "down=canonical", 1, False, wg, wu, wd, dev),
            one_case(canon, "down=canonical", 4, True, wg, wu, wd, dev),
            one_case(affine, "down=affine", 1, False, wg, wu, wd_aff, dev),
            one_case(affine, "down=affine", 4, True, wg, wu, wd_aff, dev),
        ]
        print("RESULT:", "PASS" if all(results) else "FAIL")
        sys.exit(0 if all(results) else 1)

    sos = sorted(f for f in os.listdir(a.ext) if f.endswith(".so")) if os.path.isdir(a.ext) else []
    assert sos, f"在 {a.ext} 没找到 .so"
    torch.ops.load_library(os.path.join(a.ext, sos[0]))
    sys.path.insert(0, a.site)
    from vllm.model_executor.layers.quantization import gguf_turbomind_moe as mod

    assert getattr(mod, "_SKINNY_GGUF_QPN_OP", None) is not None, \
        "补丁 07 没有加载到扩展（检查 GGUF_SKINNY_EXT_DIR）"
    assert getattr(mod, "_SKINNY_GGUF_ROUTE_OP", None) is not None, \
        "稳定序路由内核没加载到（.so 是否重编并部署）"
    assert getattr(mod, "_SKINNY_GGUF_W13_OP", None) is not None, \
        "w13_silu 融合内核没加载到（.so 是否重编并部署）"
    assert getattr(mod, "_SKINNY_GGUF_AFFINE_OP", None) is not None, \
        "affine 解码内核没加载到（.so 是否重编并部署）"
    assert getattr(mod, "_SKINNY_GGUF_AFFINE_FUSED_OP", None) is not None, \
        "affine fused 解码内核没加载到（.so 是否重编并部署）"
    fn = mod._skinny_gguf_moe_forward
    dev = "cuda:0"
    torch.manual_seed(23)

    nib = [torch.randint(0, 16, (E, N, K), dtype=torch.uint8, device=dev)
           for _ in range(3)]
    scales = [(torch.rand(E, N, K // 32, device=dev) * (SC_HI - SC_LO) + SC_LO).half()
              for _ in range(3)]
    wg, wu, wd = (dense(nib[i], scales[i]) for i in range(3))
    gate, up = (make_qpn_bank(nib[i], scales[i], a.site) for i in range(2))
    down_qpn = make_qpn_bank(nib[2], scales[2], a.site)
    down_canon = CanonBank(nib[2], scales[2])
    mins_aff = -(torch.rand(E, N, K // 32, device=dev) * (4 * SC_HI)).half()
    wd_aff = dense_affine(nib[2], scales[2], mins_aff)
    down_aff = make_affine_bank(nib[2], scales[2], mins_aff, a.site)

    # 自检：参考实现对「专家错位」必须敏感，否则下面的 PASS 没有意义。
    ids0 = torch.arange(TOPK, device=dev, dtype=torch.int64).view(1, TOPK)
    w1 = torch.full((1, TOPK), 1.0 / TOPK, device=dev)
    x1 = torch.randn((1, K), device=dev, dtype=torch.float16)
    r_ok = reference(x1, ids0, w1, wg, wu, wd)
    r_bad = reference(x1, (ids0 + 1) % E, w1, wg, wu, wd)
    teeth = ((r_ok - r_bad).abs().max() / r_ok.abs().max()).item()
    print("自检：专家整体错位一位时参考输出相对变化 %.3f（应远大于容差 %.2f）"
          % (teeth, TOL))
    assert teeth > 10 * TOL, "测试没有分辨力"

    packed = lambda x, ids, w: fn(x, ids, w, gate, up, down_qpn, E)
    canon = lambda x, ids, w: fn(x, ids, w, gate, up, down_canon, E)
    affine = lambda x, ids, w: fn(x, ids, w, gate, up, down_aff, E)
    results = [
        one_case(packed, "全打包      ", 1, False, wg, wu, wd, dev),
        one_case(packed, "全打包      ", 4, False, wg, wu, wd, dev),
        one_case(packed, "全打包      ", 40, False, wg, wu, wd, dev),  # 320 槽 > 256 专家
        one_case(packed, "全打包      ", 4, True, wg, wu, wd, dev),   # 同 token 内重复
        one_case(canon, "down=canonical", 1, False, wg, wu, wd, dev),
        one_case(canon, "down=canonical", 4, True, wg, wu, wd, dev),
        one_case(affine, "down=affine", 1, False, wg, wu, wd_aff, dev),
        one_case(affine, "down=affine", 4, True, wg, wu, wd_aff, dev),
        one_case(affine, "down=affine", 40, False, wg, wu, wd_aff, dev),
    ]
    ok = all(results)
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
