# tests

内核数值/路由单测，使用合成权重，不需要真实模型文件。需要：

- 编译好的 `gguf_skinny_sm70*.so`（`./build-ext.sh`）
- 与引擎匹配的运行时 Python（torch + 1Cat-vLLM v1.6.1 的 `vllm` 包；若 `vllm` 不在当前 `PYTHONPATH`，设置 `VLLM_SITE_PACKAGES` 指向打过补丁的 `site-packages`）
- 空闲的 SM70 GPU（大部分脚本；`test-iq4-routing.py --dry-run` 仅需 CPU 上的 torch）

通用环境变量：

```bash
export EXT_SO=/path/to/gguf_skinny_sm70.cpython-312-x86_64-linux-gnu.so
export GGUF_SKINNY_EXT_DIR=/path/to/ext-dir   # 目录内只放一个 .so
export VLLM_SITE_PACKAGES=/path/to/qwen4-lab/site-packages
```

## 脚本

| 脚本 | 覆盖 | 运行方式 |
|---|---|---|
| `test-iq4-routing.py` | patch 07 的 Python glue、路由/槽位/三种 down（QPN、canonical、affine）；`--dry-run` 用 CPU 模拟内核 | `python3 tests/test-iq4-routing.py --dry-run`（CPU）；GPU 运行时去掉 `--dry-run` |
| `test-iq4-decode.py` | IQ4 QPN 解码内核：one-hot 逐位对拍 + 随机 GEMM 对 fp64 参考 | `python3 tests/test-iq4-decode.py --ext "$GGUF_SKINNY_EXT_DIR" --site "$VLLM_SITE_PACKAGES"` |
| `check-iq4-bank.py` | canonical bank vs skinny QPN（真实 gate/down 形状） | 同上，Python 运行时 |
| `test-iq4-prefill.py` | IQ4 预填 macro-kernel 对 FP32 参考 | 同上 |
| `test-lattice-skinny.py` | IQ3 lattice w13_silu / down 对引擎 canonical vec 内核 | `EXT_SO="$EXT_SO" python3 tests/test-lattice-skinny.py` |
| `test-lattice-prefill.py` | IQ3 预填 macro-kernel（canonical lattice + QPN down23） | 同上 |
| `test-hc-fused.py` | HC decode down/up 融合内核（M=1..10） | `python3 tests/test-hc-fused.py "$EXT_SO"` |
| `test-q6k-gemv.py` | Q6_K GEMV 对 ggml 参考 + 计时 | `python3 tests/test-q6k-gemv.py "$EXT_SO"` |
| `test-q6k-top1.py` | Q6_K fused top1 对 GEMV+max | `python3 tests/test-q6k-top1.py "$EXT_SO"` |
| `test-q6k-hmma.py` | Q6_K HMMA（Tensor Core）GEMV 对 exact 解量化，M=1..10（patch 24） | `python3 tests/test-q6k-hmma.py "$EXT_SO"` |
| `test-hc-wmma.py` | HC WMMA 融合核对引擎 M>5 的回退路径，M=1..16（patch 25） | `python3 tests/test-hc-wmma.py "$EXT_SO" [含 dp4a 核的 .so] [bench]` |
| `test-affine-wmma.py` | 稠密 affine WMMA GEMM 对 exact 与引擎路径（真实 IQ4_XS 权重形状，bits 8/5） | `python3 tests/test-affine-wmma.py "$EXT_SO" <IQ4 GGUF 分片...> [--bench]` |
| `test-affine-gemv.py` | Q8_0/Q5_K affine GEMV 对引擎 GEMM | `python3 tests/test-affine-gemv.py "$EXT_SO"` |
| `test-affine-out.py` | affine strided out 逐位一致 | `python3 tests/test-affine-out.py "$EXT_SO"` |
| `test-affine-dp4a.py` | 实验性 dp4a M=5 内核（未纳入推荐链） | `python3 tests/test-affine-dp4a.py "$EXT_SO"` |
| `test-qsa-prep-int8.py` | QSA INT8 准备内核 vs PyTorch 参考（含 int8 量化逐位一致） | `python3 tests/test-qsa-prep-int8.py "$EXT_SO"` |

说明：

- `check-iq4-bank.py`、`test-iq4-decode.py`、`test-iq4-prefill.py`、`test-iq4-routing.py` 需要引擎的 `vllm` 扩展算子（`torch.ops._C.*`）与打过补丁的 `gguf_turbomind_moe.py`；用引擎解释器或设置 `VLLM_SITE_PACKAGES`。
- 部分测试会打印耗时，但断言以数值容差为准；GPU 上运行前确认没有其他推理任务占用显存。
- `tests/test-iq4-routing.py` 默认从 `../patches/07-skinny-iq4-qpn.patch` 读取补丁里的 glue，因此仓库目录结构需保持完整。
