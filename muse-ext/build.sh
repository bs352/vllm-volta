#!/bin/bash
# Build the standalone Muse SM70 extension (muse_sm70*.so).
# Must pin SM70; build host may have no GPU/CUDA runtime.
set -e
cd "$(dirname "$0")"
rm -rf build muse_sm70*.so
TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-7.0}" python3 setup.py build_ext --inplace
echo "built: $(ls muse_sm70*.so)"
