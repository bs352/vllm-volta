#!/usr/bin/env python3
"""Standalone SM70 dense-attention / NVFP4 Muse extension.

Independent from the Qwen4 GGUF extension (`gguf_skinny_sm70`): different
package name, different TORCH namespace (`muse_sm70`), different source files.
Build on a GPU-less host with the arch list pinned:
    TORCH_CUDA_ARCH_LIST=7.0 python3 setup.py build_ext --inplace
"""
from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension

setup(
    name="muse_sm70",
    version="0.1.0",
    ext_modules=[
        CUDAExtension(
            name="muse_sm70",
            sources=["src/muse_sm70.cu"],
            include_dirs=["src"],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": ["-O3", "-std=c++17"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
