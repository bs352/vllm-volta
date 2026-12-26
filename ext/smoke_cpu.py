"""CPU smoke: load the extension via torch.ops.load_library (no PyInit in
this .so — the engine integration loads it exactly this way), then resolve
the op and print its schema. Kernel launch requires an SM70 GPU (V100)."""
import glob
import os

import torch

here = os.path.dirname(os.path.abspath(__file__))
candidates = sorted(glob.glob(os.path.join(here, "gguf_skinny_sm70*.so")))
if not candidates:
    raise SystemExit(f"build the extension first (no gguf_skinny_sm70*.so in {here})")

torch.ops.load_library(candidates[0])

op = torch.ops.gguf_skinny_sm70.skinny_gguf_moe_qpn_sm70
print("op resolved:", op)
print("schema:")
print(op._schemas)
print("SMOKE OK")
