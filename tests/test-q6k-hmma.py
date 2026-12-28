"""Correctness test for the HMMA (tensor core) Q6_K lm_head GEMV (ext v0.22.0, patch 24).

Compares skinny_gguf_q6k_hmma_gemv_sm70 against the exact fp32 dequantized matmul
for M = 1..10 on a synthetic shard whose row count is not a multiple of 32 (the
last row group is incomplete), with per-block d and per-subblock scales. ggml's
own kernels are compared alongside when the vllm runtime is importable.

usage: test-q6k-hmma.py <gguf_skinny_sm70.so>     (or set EXT_SO)
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

so = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("EXT_SO")
if not so:
    sys.exit("usage: test-q6k-hmma.py <gguf_skinny_sm70.so> (or set EXT_SO)")
torch.ops.load_library(so)
gemv = torch.ops.gguf_skinny_sm70.skinny_gguf_q6k_hmma_gemv_sm70
try:
    import vllm._custom_ops as ops
except ImportError:
    ops = None

dev = "cuda"
K, BLOCKS = 2048, 8
N = 256 + 37
g = torch.Generator(device=dev).manual_seed(7)
raw = torch.randint(0, 256, (N, 210 * BLOCKS), dtype=torch.uint8, device=dev, generator=g)
d = (torch.rand((N, BLOCKS), device=dev, generator=g) * 0.01 + 0.001).half()
raw.view(N, BLOCKS, 210)[:, :, 208:210] = d.view(torch.uint8).view(N, BLOCKS, 2)
# The layout the kernel reads: each 210 B block in a 224 B slot (16 B aligned).
pad = F.pad(raw.view(N, BLOCKS, 210), (0, 14)).view(N, 224 * BLOCKS).contiguous()


def ref_dequant(raw):
    r = raw.cpu().numpy()
    w = np.zeros((r.shape[0], K), dtype=np.float32)
    for row in range(r.shape[0]):
        for ib in range(BLOCKS):
            b = r[row][ib * 210:(ib + 1) * 210]
            ql, qh = b[:128], b[128:192]
            sc = b[192:208].view(np.int8).astype(np.int32)
            dd = float(b[208:210].view(np.float16)[0])
            for ip in (0, 1):
                for il in range(32):
                    qhb = int(qh[32 * ip + il])
                    is_ = 8 * ip + il // 16
                    idx = ib * 256 + 128 * ip + il
                    q1 = ((int(ql[64 * ip + il]) & 0xF) | ((qhb & 3) << 4)) - 32
                    q2 = ((int(ql[64 * ip + 32 + il]) & 0xF) | (((qhb >> 2) & 3) << 4)) - 32
                    q3 = (((int(ql[64 * ip + il]) >> 4) & 0xF) | (((qhb >> 4) & 3) << 4)) - 32
                    q4 = (((int(ql[64 * ip + 32 + il]) >> 4) & 0xF) | (((qhb >> 6) & 3) << 4)) - 32
                    w[row, idx] = dd * sc[is_] * q1
                    w[row, idx + 32] = dd * sc[is_ + 2] * q2
                    w[row, idx + 64] = dd * sc[is_ + 4] * q3
                    w[row, idx + 96] = dd * sc[is_ + 6] * q4
    return torch.from_numpy(w)


ref_w = ref_dequant(raw).to(dev)
torch.manual_seed(7)
xs = torch.randn(10, K, device=dev, dtype=torch.float16) * 0.5
ok = True
for M in range(1, 11):
    x = xs[:M].contiguous()
    ref = x.float() @ ref_w.T
    out = gemv(x, pad).float()
    idx = out.argmax(-1)
    scale = ref.abs().mean().item()
    rel = (out - ref).abs().max().item() / scale
    # The output is fp16, so a plain argmax comparison is ambiguous whenever the two
    # largest logits are within one fp16 ulp. Instead require the logit the kernel
    # picked to be within 2 ulp of the exact maximum, and agree with ggml's argmax.
    top = ref.max(-1).values
    picked = ref.gather(1, idx[:, None]).squeeze(1)
    near = bool((top - picked <= 2 * top.abs() * 2 ** -10).all().item())
    gg = ""
    if ops is not None:
        gm = (ops.ggml_mul_mat_vec_a8(raw, x, 14, N) if M == 1 else ops.ggml_mul_mat_a8(raw, x, 14, N)).float()
        same = torch.equal(idx, gm.argmax(-1))
        gg = f" | ggml(q8 x) {(gm - ref).abs().max().item() / scale:.2e}, argmax==ggml: {same}"
        ok &= same
    print(f"M={M:2d} max |out - exact| / mean|exact|: hmma {rel:.2e}{gg} | argmax==exact: {torch.equal(idx, ref.argmax(-1))}, within 2 fp16 ulp of the max: {near}")
    ok &= rel < 3e-3 and near
print("CORRECT", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
