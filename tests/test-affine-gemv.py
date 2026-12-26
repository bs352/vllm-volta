#!/usr/bin/env python3
"""Test skinny prepared-affine GEMV (bits8 Q8_0 / bits5 Q5_K) vs engine GEMM."""
import os, sys, torch
if os.environ.get("VLLM_SITE_PACKAGES"):
    sys.path.insert(0, os.environ["VLLM_SITE_PACKAGES"])
import vllm._custom_ops as _ops
torch.ops.load_library(sys.argv[1])
op = torch.ops.gguf_skinny_sm70.skinny_gguf_affine_gemv_sm70
dev = "cuda"
torch.manual_seed(13)
for bits, G, Npad, Nlog, K in [
    (8, 32, 32, 32, 256),
    (8, 32, 256, 224, 256),
    (8, 32, 256, 256, 2048),
    (8, 32, 192, 160, 512),
    (5, 32, 32, 32, 256),
    (5, 32, 256, 224, 256),
    (5, 32, 256, 256, 2048),
    (8, 32, 2048, 2048, 2048),
    (5, 32, 2048, 2048, 2048),
    (5, 32, 192, 160, 512),
]:
    codes = torch.randint(0, 1 << bits, (Npad, K), dtype=torch.uint8, device=dev)
    scales = (torch.rand(Npad, K // G, device=dev) * 0.02 + 0.005).half()
    mins = (-torch.rand(Npad, K // G, device=dev) * 0.02).half()
    w, stats, meta = torch.ops._C.gguf_affine_sm70_prepare(codes, scales, mins, bits, G)
    for M in (1, 2, 5, 10):
        x = torch.randn(M, K, device=dev, dtype=torch.float16) * 0.5
        ref = torch.empty((M, Npad), dtype=torch.float16, device=dev)
        torch.ops._C.gguf_affine_gemm_sm70_out(ref, x, w, stats, bits, int(meta[0]), int(meta[1]), G)
        out = op(x, w, stats, bits, G, Nlog)
        refn = ref[:, :Nlog]
        diff = (out.float() - refn.float()).abs()
        rel = diff.max().item() / (refn.float().abs().max().item() + 1e-6)
        print(f"bits={bits} Npad={Npad} N={Nlog} K={K} M={M}: maxdiff={diff.max().item():.5g} rel={rel:.5g}")
        assert diff.max().item() <= 0.02 or rel < 0.01, (bits, Npad, K, M, diff.max().item())
# quick timing on representative shapes (12 layers ~ per round counts)
def bench(fn, it=30):
    for _ in range(5): fn()
    torch.cuda.synchronize(); s=torch.cuda.Event(True); e=torch.cuda.Event(True); s.record()
    for _ in range(it): fn()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e)*1000/it
for bits, Npad, K, M in [(8, 256, 512, 5), (8, 256, 256, 5), (8, 512, 2048, 5), (8, 2048, 2048, 5), (5, 2048, 2048, 5), (8, 512, 2048, 1), (5, 2048, 2048, 1), (5, 4096, 2048, 5), (8, 4608, 2048, 5)]:
    G=32
    codes=torch.randint(0,1<<bits,(Npad,K),dtype=torch.uint8,device=dev)
    scales=torch.ones(Npad,K//G,dtype=torch.float16,device=dev)*0.01
    mins=torch.zeros(Npad,K//G,dtype=torch.float16,device=dev)
    w,stats,meta=torch.ops._C.gguf_affine_sm70_prepare(codes,scales,mins,bits,G)
    x=torch.randn(M,K,dtype=torch.float16,device=dev)
    ref=torch.empty((M,Npad),dtype=torch.float16,device=dev)
    t_ours=bench(lambda: op(x,w,stats,bits,G,Npad))
    t_ref=bench(lambda: torch.ops._C.gguf_affine_gemm_sm70_out(ref,x,w,stats,bits,int(meta[0]),int(meta[1]),G))
    print(f"TIME bits={bits} N={Npad} K={K} M={M}: ours={t_ours:.2f}us ref={t_ref:.2f}us speedup={t_ref/t_ours:.2f}x")
print("PASS")
