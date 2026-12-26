import os, sys, torch
if os.environ.get("VLLM_SITE_PACKAGES"):
    sys.path.insert(0, os.environ["VLLM_SITE_PACKAGES"])
import vllm._custom_ops as _ops
torch.ops.load_library(sys.argv[1])
op=torch.ops.gguf_skinny_sm70.skinny_gguf_affine_gemv_sm70
outop=torch.ops.gguf_skinny_sm70.skinny_gguf_affine_gemv_out_sm70
dev="cuda"
for bits,Npad,Nlog,K in [(8,256,224,256),(8,256,256,2048),(5,192,160,512),(5,256,256,2048),(8,2048,2016,2048),(5,2048,2048,2048)]:
 c=torch.randint(0,1<<bits,(Npad,K),dtype=torch.uint8,device=dev)
 sc=(torch.rand(Npad,K//32,device=dev)*0.02+0.005).half()
 mn=(-torch.rand(Npad,K//32,device=dev)*0.02).half()
 w,st,meta=torch.ops._C.gguf_affine_sm70_prepare(c,sc,mn,bits,32)
 for M in (1,2,4,5):
  x=torch.randn(M,K,dtype=torch.float16,device=dev)
  a=op(x,w,st,bits,32,Nlog)
  b=torch.empty((M,Nlog),dtype=torch.float16,device=dev); outop(b,x,w,st,bits,32)
  assert torch.equal(a,b)
  big=torch.full((M,Nlog+37),-3.0,dtype=torch.float16,device=dev)
  view=big[:,7:7+Nlog]
  outop(view,x,w,st,bits,32)
  assert torch.equal(view,a)
  assert (big[:,:7]==-3).all() and (big[:,7+Nlog:]==-3).all()
print("OUT PASS")
