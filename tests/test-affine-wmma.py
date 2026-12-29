"""Correctness + sustained-timing test for the tensor-core dense affine projection
(ext v0.23.0 `skinny_gguf_affine_wmma_sm70`, patch 26).

Weights come straight from the Qwen4 GGUF shards and are packed by the engine's own
`GGUFPreparedProjection` (TurboMind layout), so the kernel is checked against the
data the engine really hands out, next to the engine's own result and the exact
FP32 dequantized matmul. Timing replays each op from a CUDA graph for ~4 s (the
150 W cap needs a sustained loop; short bursts run at boost clocks).

usage: test-affine-wmma.py <gguf_skinny_sm70.so> <iq4 gguf shards...> [--bench] [--m 1,2,5,10,16] [--ref=<skinny ext .so>]\n  exit code 0 = CORRECT PASS (correctness run only)
  The .so must register gguf_skinny_sm70.skinny_gguf_affine_wmma_{sm70,out_sm70}; during development a
  test module with namespace `affine_wmma_test` (gemm / gemm_out) is accepted instead.
"""
import os
import sys
import time

import numpy as np
import torch

so = sys.argv[1]
torch.ops.load_library(so)
ns = torch.ops.gguf_skinny_sm70
try:
    wmma = ns.skinny_gguf_affine_wmma_sm70
    wmma_out = ns.skinny_gguf_affine_wmma_out_sm70
except AttributeError:
    ns = torch.ops.affine_wmma_test
    wmma, wmma_out = ns.gemm, ns.gemm_out

import gguf  # noqa: E402
from gguf import GGUFReader  # noqa: E402
from vllm.model_executor.layers.quantization.gguf_transcode import tp_slice_packed, transcode_affine  # noqa: E402
from vllm.model_executor.layers.quantization.gguf_turbomind import GGUFPreparedProjection  # noqa: E402

ARGS = [p.strip() for a in sys.argv[2:] for p in a.split()]
SHARDS = [p for p in ARGS if not p.startswith("--") and p.endswith(".gguf")]
# --ref=<gguf_skinny_sm70.so>: also time the patch 15 skinny GEMV it registers (the incumbent for M<=5)
REF = next((a.split("=", 1)[1] for a in ARGS if a.startswith("--ref=")), None)
if REF:
    torch.ops.load_library(REF)
    GEMV = torch.ops.gguf_skinny_sm70.skinny_gguf_affine_gemv_sm70
else:
    GEMV = None
BENCH = "--bench" in sys.argv
MS = [int(v) for v in next((a.split("=")[1] for a in sys.argv if a.startswith("--m=")), "1,2,5,10,16").split(",")]
dev = "cuda"
torch.manual_seed(7)

_raw = {}


def raw(name):
    """Raw packed rows [N, block_bytes] of one GGUF tensor (uint8)."""
    if name not in _raw:
        for shard in SHARDS:
            for t in GGUFReader(shard).tensors:
                if t.name == name:
                    _raw[name] = (np.ascontiguousarray(t.data.view(np.uint8).reshape(t.data.shape[0], -1)),
                                  int(t.tensor_type))
        assert name in _raw, name
    return _raw[name]


def synth(rows, cols, wtype):
    """Random but valid packed weights: Q8_0 (34 B) and Q5_K (176 B) blocks."""
    from gguf import GGML_QUANT_SIZES as QS
    block, size = QS[wtype]
    assert cols % block == 0
    g = torch.Generator().manual_seed(rows * 1000 + cols)
    b = torch.randint(0, 256, (rows * (cols // block), size), dtype=torch.uint8, generator=g)
    for i in range(b.shape[0]):
        if wtype == 8:
            d = (torch.rand(1, generator=g) * 0.02 + 0.001).half().view(torch.uint8)
            b[i, 0], b[i, 1] = int(d[0]), int(d[1])
        else:
            d = (torch.rand(1, generator=g) * 0.02 + 0.001).half().view(torch.uint8)
            b[i, 0], b[i, 1] = int(d[0]), int(d[1])
            b[i, 2], b[i, 3] = 0, 0  # dmin = 0
    return b.numpy(), wtype


T8, T5K = int(gguf.GGMLQuantizationType.Q8_0), int(gguf.GGMLQuantizationType.Q5_K)
attn, gdn = "blk.11.", "blk.0."


def rows_of(prefix, names, lo=0, hi=None):
    """Rank-0 (TP2) rows of one tensor, or of adjacent same-K tensors packed like QKV."""
    parts, wtype = [], None
    for n in names:
        a, t = raw(prefix + n)
        parts.append(a[: a.shape[0] // 2] if len(names) > 1 else a)  # rank 0 of TP2
        wtype = wtype or t
    assert all(raw(prefix + n)[1] == wtype for n in names), names
    a = np.concatenate(parts, axis=0)
    return (np.ascontiguousarray(a[lo:hi]), wtype)


def half_k(name, wtype):
    d, t = raw(name)
    return (tp_slice_packed(d, t, 0, 2, axis=1), t)


CASES = [
    # name, packed rows, weight type, calls per two-stream step (from the trace)
    ("attn q|k|v  N=4608 K=2048 Q8_0", rows_of(attn, ["attn_q.weight", "attn_k.weight", "attn_v.weight"], 0, 4608), 12),
    ("attn_output N=2048 K=2048 Q8_0", half_k(attn + "attn_output.weight", T8), 12),
    ("ssm_out     N=2048 K=2048 Q8_0", half_k(gdn + "ssm_out.weight", T8), 28),
    ("qkv_gate    N=6144 K=2048 Q5_K", rows_of(gdn, ["attn_qkv_gate.weight"], 0, 6144), 28),
    ("attn_k      N=256  K=2048 Q8_0", rows_of(attn, ["attn_k.weight"], 0, 256), 0),
    ("gate_shexp  N=256  K=2048 Q8_0", rows_of(gdn, ["ffn_gate_shexp.weight"], 0, 256), 0),
    ("down_shexp  N=2048 K=256  Q8_0", half_k(gdn + "ffn_down_shexp.weight", T8), 0),
    ("edge rows   N=70   K=2048 Q8_0", synth(70, 2048, T8), 0),
    ("edge rows   N=70   K=2048 Q5_K", synth(70, 2048, T5K), 0),
    ("edge k      N=64   K=160  Q8_0", synth(64, 160, T8), 0),
    ("edge k      N=64   K=96   Q8_0", synth(64, 96, T8), 0),
    ("edge k      N=64   K=768  Q5_K", synth(64, 768, T5K), 0),
]


def prepare(rows, wtype):
    w = torch.from_numpy(np.ascontiguousarray(rows)).to(dev)
    p = GGUFPreparedProjection(w, wtype, torch.float16, True, 0)
    assert p.kernel is not None, p.rejection_reason
    return p


def engine_call(p, x):
    return p(x)


ok = True
# Metrics, all "max |error| / mean |exact output|":
#   vs exact  - against the exact FP32 dequantized matmul. Floored by the fp16 store of the
#               largest output element (2^-11 relative), which is why the engine's own number
#               (engine) sits next to it.
#   fp16w ulp - elements of `out` that differ from fp16(x @ fp16(W) in FP32) -- what a tensor-
#               core kernel can reach exactly -- as a count, with the worst one in ulp of the
#               largest output element. This is the kernel's own accumulation error.
#   vs engine - against what the engine computes today for this call.
print(f"{'shape':34s} {'M':>3s} {'bits':>4s} {'Npad':>5s} {'code B':>7s} {'vs exact':>9s} {'engine':>9s} {'vs engine':>9s}  {'fp16w: n diff, worst'}")
for name, (rows, wtype), _ in ([] if BENCH else CASES):
    p = prepare(rows, wtype)
    codes, stats = p.codes.detach(), p.stats.detach()
    bits = p.kernel.bits
    nlog = p.logical_output_size
    canonical = transcode_affine(rows, wtype)
    wexact = torch.from_numpy(canonical.dequantize()).to(dev)  # [n, K] fp32
    K = wexact.shape[1]
    for M in (1, 2, 5, 8, 10, 16):
        x = (torch.randn(M, K, device=dev, dtype=torch.float16) * 0.5).contiguous()
        out = wmma(x, codes, stats, bits, 32, nlog).float()
        # out variant into a column slice (how the engine's mixed projection calls it)
        buf = torch.full((M, nlog + 64), float("nan"), dtype=torch.float16, device=dev)
        view = buf[:, 37 : 37 + nlog]
        wmma_out(view, x, codes, stats, bits, 32)
        ok &= bool(torch.equal(view, out.half()) and torch.isnan(buf[:, :37]).all().item()
                   and torch.isnan(buf[:, 37 + nlog :]).all().item())
        exact = x.float() @ wexact.T
        ideal = x.float() @ wexact.half().float().T
        scale = exact.abs().mean().item()
        rel = (out - exact).abs().max().item() / scale
        # out is fp16: compare against the fp16 store of the reachable FP32 result, in ulp of the largest element
        ideal16 = ideal.half().float()
        ndiff = int((out != ideal16).sum().item())
        ulp = (out - ideal16).abs().max().item() / (2.0 ** -10 * ideal.abs().max().item())
        e_exact = None
        try:
            eng = engine_call(p, x)[:, :nlog].float()
            e_exact = (eng - exact).abs().max().item() / scale
            d_eng = (out - eng).abs().max().item() / scale
            eng_s = f"{e_exact:9.2e} {d_eng:9.2e}"
        except Exception:  # the engine path may refuse some M / shapes
            d_eng, eng_s = float("nan"), f"{'n/a':>9s} {'n/a':>9s}"
        print(f"{name:34s} {M:3d} {bits:4d} {stats.shape[1]:5d} {codes.numel() * 4 / 2**20:6.1f}M {rel:9.2e} {eng_s}  {ndiff:6d} {ulp:5.2f}", flush=True)
        # Pass: finite; at most a last-bit difference from the reachable result (<= 1 ulp of the
        # largest element); and no farther from the exact result than the engine's own deviation
        # within noise. That last one is a ratio of two numbers that are both floored by the
        # fp16 store of the largest outputs (about 2e-3), so it fluctuates by tens of percent on
        # its own: bound it by 1.3x of the engine's number, but never below 5e-3.
        good = (torch.isfinite(out).all().item() and ulp <= 1.0
                and rel < max(5e-3, 1.3 * e_exact if e_exact is not None else 0.0))
        ok &= bool(good)

if not BENCH:
    print("CORRECT", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


def sustained(fn, seconds=4.0, per_graph=20):
    """us per call, GPU-bound: replay a CUDA graph of `per_graph` calls for `seconds`."""
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(per_graph):
            fn()
    torch.cuda.synchronize()
    t_end = time.time() + seconds
    n = 0
    t0 = time.time()
    while time.time() < t_end:
        g.replay()
        n += per_graph
        if n % (per_graph * 200) == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    return 1e6 * (time.time() - t0) / n


# Kernel time of today's engine path inside a real two-stream step (trace, M=10, us). In-step
# kernels run ~30% slower than standalone (other stream's kernels interleave), so the saving is
# reported twice: naive = trace - wmma (standalone), scaled = trace * (1 - wmma / engine standalone).
TRACE = {"attn q|k|v": 23.0, "attn_output": 21.4, "ssm_out": 21.4, "qkv_gate": 28.0}
print("props:", torch.cuda.get_device_properties(0).uuid, "| sustained, CUDA-graph replay, us per call")
print(f"{'shape':34s} {'M':>3s} {'code MB':>7s} {'floor':>6s} {'wmma':>7s} {'engine':>7s} {'wmma/eng':>8s} {'gemv15':>7s} {'trace':>6s} {'x/step':>6s}  {'save naive':>9s} {'save scaled':>11s}")
# Dispatch table of patch 26 (gguf_turbomind.py::_AFFINE_WMMA_SHAPES): {decoder: [(K, Npad, max M)]}
WMMA_SHAPES = {8: ((2048, 2048, 16), (2048, 4608, 5))}
def taken(bits, K, n_pad, M):
    return any(K == wk and n_pad == wn and M <= wm for wk, wn, wm in WMMA_SHAPES.get(bits, ()))
tot = {10: [0.0, 0.0], 5: [0.0, 0.0]}  # M -> [naive, scaled]
for name, (rows, wtype), calls in CASES[:7]:
    p = prepare(rows, wtype)
    codes, stats = p.codes.detach(), p.stats.detach()
    bits, nlog, K = p.kernel.bits, p.logical_output_size, int(p.kernel.config.partition_weight_shape[0])
    mb = (codes.numel() * 4 + stats.numel() * stats.element_size()) / 2**20
    floor = mb * 2**20 / 477e9 * 1e6  # reference floor at 477 GB/s (the kernel itself reaches up to ~680)
    trace = next((v for k, v in TRACE.items() if name.startswith(k)), float("nan"))
    for M in MS:
        x = (torch.randn(M, K, device=dev, dtype=torch.float16) * 0.5).contiguous()
        tw = sustained(lambda: wmma(x, codes, stats, bits, 32, nlog))
        try:
            te = sustained(lambda: engine_call(p, x))
        except Exception:
            te = float("nan")
        tg = float("nan")
        if GEMV is not None and M <= 10:  # the engine's own M gate for it is applied per shape
            try:
                tg = sustained(lambda: GEMV(x, codes, stats, bits, 32, nlog))
            except Exception:
                tg = float("nan")
        sn = calls * (trace - tw) / 1e3 if calls else 0.0
        ss = calls * trace * (1 - tw / te) / 1e3 if calls else 0.0
        gate = "*" if taken(bits, K, int(stats.shape[1]), M) else " "
        if gate == "*" and M in tot:
            tot[M][0] += sn
            tot[M][1] += ss
        print(f"{name:34s} {M:3d} {mb:7.2f} {floor:6.1f} {tw:7.1f} {te:7.1f} {tw / te:8.2f} {tg:7.1f} {trace:6.1f} {calls:6d}{gate}{sn:9.3f} {ss:11.3f}", flush=True)
print("* = shape and M that patch 26 routes to this kernel (others are shown for reference only)")
for M, lab in ((10, "两路 (M=10)"), (5, "单路 MTP4 (M=5)")):
    print(f"{lab} 每步预估节省 (ms), 只计 * 项: naive {tot[M][0]:.3f} | scaled {tot[M][1]:.3f}")
