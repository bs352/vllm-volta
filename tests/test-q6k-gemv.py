"""Correctness/perf test for skinny Q6_K lm_head GEMV vs exact dequant and llama.cpp ggml."""
import os, sys

import numpy as np
import torch
import vllm._custom_ops as ops
so = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("EXT_SO")
if not so:
    sys.exit("usage: test-q6k-gemv.py <gguf_skinny_sm70.so> (or set EXT_SO)")
torch.ops.load_library(so)
gemv = torch.ops.gguf_skinny_sm70.skinny_gguf_q6k_gemv_sm70

torch.manual_seed(7)
dev = "cuda"
K = 2048
N = 256
blocks = K // 256
row_bytes = 210 * blocks

def make_raw(n):
    raw = torch.randint(0, 256, (n, row_bytes), dtype=torch.uint8, device=dev)
    d_half = torch.tensor([0.002], dtype=torch.float16).view(torch.uint8).cpu()
    for b in range(blocks):
        raw[:, b * 210 + 208] = d_half[0].item()
        raw[:, b * 210 + 209] = d_half[1].item()
    return raw

def ref_dequant(raw):
    r = raw.cpu().numpy()
    n = r.shape[0]
    w = np.zeros((n, K), dtype=np.float32)
    for row in range(n):
        rb = r[row]
        for ib in range(blocks):
            b = rb[ib*210:(ib+1)*210]
            ql = np.frombuffer(b[:128].tobytes(), dtype=np.uint8)
            qh = np.frombuffer(b[128:192].tobytes(), dtype=np.uint8)
            sc = np.frombuffer(b[192:208].tobytes(), dtype=np.int8).astype(np.int32)
            d = float(np.frombuffer(b[208:210].tobytes(), dtype=np.float16)[0])
            for ip in (0, 1):
                for il in range(32):
                    is_ = 8*ip + il//16
                    qhb = int(qh[32*ip+il])
                    idx = ib*256 + 128*ip + il
                    q1 = ((int(ql[64*ip+il]) & 0xF) | ((qhb & 3) << 4)) - 32
                    q2 = ((int(ql[64*ip+32+il]) & 0xF) | (((qhb >> 2) & 3) << 4)) - 32
                    q3 = (((int(ql[64*ip+il]) >> 4) & 0xF) | (((qhb >> 4) & 3) << 4)) - 32
                    q4 = (((int(ql[64*ip+32+il]) >> 4) & 0xF) | (((qhb >> 6) & 3) << 4)) - 32
                    w[row, idx] = d * sc[is_] * q1
                    w[row, idx+32] = d * sc[is_+2] * q2
                    w[row, idx+64] = d * sc[is_+4] * q3
                    w[row, idx+96] = d * sc[is_+6] * q4
    return torch.from_numpy(w)

raw = make_raw(N)
x = (torch.randn(10, K, device=dev, dtype=torch.float16) * 0.5).contiguous()
ref_w = ref_dequant(raw).to(dev)
for M in (1, 5, 10):
    xm = x[:M].contiguous()
    out = gemv(xm, raw)
    exact = (xm.float() @ ref_w.T).half()
    d = (out.float() - exact.float()).abs()
    gg = ops.ggml_mul_mat_vec_a8(raw, xm, 14, N) if M == 1 else ops.ggml_mul_mat_a8(raw, xm, 14, N)
    dg = (out.float() - gg.float()).abs()
    print(f"M={M} vs exact(fp32 x, informational): max={d.max().item():.5f} mean={d.mean().item():.6f} "
          f"argmax_match={(out.argmax(-1)==exact.argmax(-1)).float().mean().item():.3f} | "
          f"vs ggml(q8_1 x): max={dg.max().item():.5f} mean={dg.mean().item():.6f} "
          f"argmax_match={(out.argmax(-1)==gg.argmax(-1)).float().mean().item():.3f}")
    assert dg.max().item() < 0.2 and (out.argmax(-1)==gg.argmax(-1)).all().item(), "ggml mismatch"

# timing on a larger row count that still fits next to production
NT = 32768
raw_big = make_raw(NT)
for M in (1, 5, 10):
    xm = torch.randn(M, K, device=dev, dtype=torch.float16)
    for _ in range(3): gemv(xm, raw_big)
    torch.cuda.synchronize()
    it = 20
    s = torch.cuda.Event(True); e = torch.cuda.Event(True)
    s.record()
    for _ in range(it): gemv(xm, raw_big)
    e.record(); torch.cuda.synchronize()
    us = s.elapsed_time(e) * 1000 / it
    print(f"time M={M} N={NT}: {us:.1f} us  ({NT*1680/us/1e3:.0f} GB/s)  -> full 124160 rows ~{us*124160/NT:.0f} us")
print("PASS")
