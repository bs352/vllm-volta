#!/usr/bin/env python3
"""Standalone GGUF IQ4_XS skinny QPN extension (M1a).

Build in any environment with a CUDA toolkit and CUDA-enabled torch:
    TORCH_CUDA_ARCH_LIST="7.0" python3 setup.py bdist_wheel
    # or, for an in-place .so:
    TORCH_CUDA_ARCH_LIST="7.0" python3 setup.py build_ext --inplace

The arch list MUST be pinned to 7.0 on a GPU-less build host — torch's
auto-detection has no device to read and the default list drops sm_70
variants silently.
"""
from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension

setup(
    name="gguf_skinny_sm70",
    version="0.22.0",
    ext_modules=[
        CUDAExtension(
            name="gguf_skinny_sm70",
            sources=["src/skinny_gguf_qpn_sm70.cu"],
            include_dirs=["src"],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": ["-O3", "-std=c++17"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
