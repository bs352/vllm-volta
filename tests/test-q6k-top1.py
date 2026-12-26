"""Correctness/perf for skinny Q6_K fused top1 vs GEMV+torch.max/ggml."""
import os, sys

import torch
import vllm._custom_ops as ops
so = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("EXT_SO")
if not so:
    sys.exit("usage: test-q6k-top1.py <gguf_skinny_sm70.so> (or set EXT_SO)")
torch.ops.load_library(so)
gemv = torch.ops.gguf_skinny_sm70.skinny_gguf_q6k_gemv_sm70
top1 = torch.ops.gguf_skinny_sm70.skinny_gguf_q6k_top1_sm70
torch.manual_seed(11); dev="cuda"; K=2048
def make_raw(n):
    raw=torch.randint(0,256,(n,1680),dtype=torch.uint8,device=dev)
    dh=torch.tensor([0.002],dtype=torch.float16).view(torch.uint8).cpu()
    for b in range(8): raw[:,b*210+208]=dh[0].item(); raw[:,b*210+209]=dh[1].item()
    return raw
raw=make_raw(1024)
x=torch.randn(5,K,device=dev,dtype=torch.float16)
for M in (1,2,3,5):
    xm=x[:M].contiguous()
    for valid,start in ((1024,0),(1000,248320//2)):
        vals, idx = top1(xm,raw,start,valid)
        logits=gemv(xm,raw[:valid])
        ev, ei = logits.float().max(dim=-1)
        assert vals.shape==(M,) and idx.shape==(M,)
        dv=(vals-ev.float()).abs().max().item()
        assert torch.equal(idx, ei+start), (M, valid, idx, ei+start)
        print(f"M={M} valid={valid} start={start}: idx match, val diff max {dv:.4f}")
        assert dv < 1.0
# perf full size
rawb=make_raw(124160)
x1=torch.randn(1,K,device=dev,dtype=torch.float16)
def bench(fn,it=10):
    for _ in range(2): fn()
    torch.cuda.synchronize(); s=torch.cuda.Event(True); e=torch.cuda.Event(True); s.record()
    for _ in range(it): fn()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e)*1000/it
t_ours=bench(lambda: top1(x1,rawb,0,124160))
t_gem=bench(lambda: gemv(x1,rawb))
def ref_path():
    g=ops.ggml_mul_mat_vec_a8(rawb,x1,14,124160)
    # simulate torch.max + separate small op (no comm); compare first kernel only
    return g.max(dim=-1)
t_gg=bench(lambda: ops.ggml_mul_mat_vec_a8(rawb,x1,14,124160))
t_max=bench(lambda: ref_path())
print(f"full M1 top1={t_ours:.1f}us | our gemv={t_gem:.1f}us | ggml gemv={t_gg:.1f}us | ggml+torch.max={t_max:.1f}us")
x5=torch.randn(5,K,device=dev,dtype=torch.float16)
t_ours5=bench(lambda: top1(x5,rawb,0,124160),it=5)
t_gem5=bench(lambda: gemv(x5,rawb),it=5)
t_gg5=bench(lambda: ops.ggml_mul_mat_a8(rawb,x5,14,124160),it=5)
print(f"full M5 top1={t_ours5:.1f}us | our gemv={t_gem5:.1f}us | ggml gemm={t_gg5:.1f}us")
