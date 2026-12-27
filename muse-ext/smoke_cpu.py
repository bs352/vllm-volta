"""CPU smoke: load muse_sm70 via torch.ops.load_library and resolve ops."""
import glob
import os

import torch

here = os.path.dirname(os.path.abspath(__file__))
candidates = sorted(glob.glob(os.path.join(here, "muse_sm70*.so")))
if not candidates:
    raise SystemExit(f"build the extension first (no muse_sm70*.so in {here})")

torch.ops.load_library(candidates[0])

op = torch.ops.muse_sm70.muse_decode_attn_out
print("op resolved:", op)
print("schema:")
print(op._schemas)
print("SMOKE OK")
