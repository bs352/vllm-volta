# muse-ext · Muse-Glimmer 1.5 30B 的独立 SM70 内核扩展

本目录提供 **Muse-Glimmer 1.5 30B（NVFP4 W4A16，head_dim=128，16 个 Q head / 1 个 KV head，滑窗 2048 + 全注意力混合 52 层）** 在 2×V100 16GB（SM70、TP2）上运行于 1Cat-vLLM v1.6.1 时的自写 CUDA 内核与接线 overlay。

## 与 Qwen4 的 `gguf_skinny_sm70` 不冲突

- **包名不同**：本扩展构建为 `muse_sm70`（`TORCH_EXTENSION_NAME=muse_sm70`），TORCH 命名空间为 `torch.ops.muse_sm70.*`；Qwen4 的扩展为 `gguf_skinny_sm70`，命名空间 `torch.ops.gguf_skinny_sm70.*`。
- **文件/目录/环境变量不同**：本扩展的 `.so` 由 `MUSE_SM70_EXT_DIR` 指定目录加载（目录内只放一个 `muse_sm70*.so`）；Qwen4 使用 `GGUF_SKINNY_EXT_DIR`。源码文件为 `muse-ext/src/muse_sm70.cu`，与 `ext/src/*` 无共享导出符号、无共享编译单元。
- **overlay 接线按模型/环境分流**：`overlay/sitecustomize.py` 仅在 `MUSE_SM70_EXT_DIR` 存在时加载本扩展；Muse 路径与 Qwen4 的 GGUF MoE 路径互不引用。两者各自独立加载，不要求二选一。
- **许可证**：本扩展原创代码沿用仓库根 `LICENSE`（MITNC-1.0）；overlay 在运行时 monkey-patch 的 1Cat-vLLM/vLLM 模块属 Apache-2.0（见 `NOTICE`）。

## 目录

```
muse-ext/
  setup.py, build.sh          # 构建（必须 TORCH_CUDA_ARCH_LIST=7.0）
  smoke_cpu.py                 # CPU 冒烟：load_library + schema 解析
  src/muse_sm70.cu             # 全部 CUDA 内核与 TORCH_LIBRARY 注册
  overlay/sitecustomize.py     # Muse vLLM 运行时 overlay（含内核接线）
  overlay/muse_reasoning_parser.py
  launch-vllm.sh               # 最终启动配置（TP2, FP16 KV, native QPN2）
muse-tests/                    # 正确性与独立基准脚本（空闲 SM70 GPU）
```

## 算子契约

所有算子都针对 Muse TP2 单 rank 的形状：`hidden=6656`、每 rank `Hq=16`、`Hkv=1`、`D=128`、`intermediate/rank=9984`、`vocab/rank=101024`，权重为 native QPN2 布局（codes `[N, K/2]` uint8、scales `[N, K/16]` E4M3 uint8，layout 为 `[N/32 tile][K/16 group][32 lane][8 bytes]`）。

| 算子 | 用途 | 说明 |
|---|---|---|
| `muse_decode_attn_out` | 解码 paged attention（滑窗/full） | 纯 SIMT half2、512 线程/CTA（16 warp，每 warp 一个 Q head）、TILE=16，模板 `part_size∈{16,32,64}`（滑窗用 16，full 用 64）；相对分区索引 + 并行归约（`weight` + `combine` 两内核）。 |
| `muse_decode_attn_tc_out` | 解码 paged attention 的 Tensor Core 版 | 128 线程/CTA、每分区 64 token；用 `mma.sync.aligned.m8n8k4`（实测为 4 个独立 quadpair 8×8×4 块）做 QK/PV；softmax 在共享内存后以 fp16 P 做 PV；用于 full 层（长上下文收益最大）。 |
| `muse_prefill_attn_out` | 因果 paged prefill attention（单序列） | 256 线程/CTA，8 个 query token × 16 heads；KV tile=64 token，共享内存带 padding 消 bank 冲突、V 转置为 `[dim][tok]` 后用 `LDS.64` 供 PV；warp 内 xor2/xor4 shuffle 做 online softmax；支持滑窗 `window_left>=0` 与 full `-1`，fp16 in/out。 |
| `muse_qpn2_gemm_out` | 单投影 QPN2 解码 GEMV | 模板 `TileColumns∈{16,32}`、`SplitK∈{8,12,16,32}`、`NAcc∈{1,2}`、`Prefetch`、按 global_scale 选择 rebiased 路径；与引擎原生 QPN2 算子逐位一致（`max_abs=0`）。 |
| `muse_qkv_gate_out` | 融合 q/k/v/attn_gate 四投影 | 单 launch 136 CTA（64+4+4+64 tile），每 tile 32 列、SplitK16；共享同一 `x` 加载。 |
| `muse_mlp_gate_up_silu_out` | 融合 MLP gate+up+SiLU | 每 CTA 同时算 gate/up 两投影、共享 `x` 加载与共享内存归约，直接写 `silu(gate)*up`。 |

网格/形状映射见 `overlay/sitecustomize.py` 中的 `_muse_qpn2_cfg` 以及 `muse_dispatch.qkv_gate` / `mlp_gate_up_silu` 两个 Python opaque op（`m<=8` 走融合自定义内核，否则回退引擎 `sm70_nvfp4_native._dispatch`；预填路径走引擎原生 prefill）。

## 构建与加载

```bash
# 1) 在与引擎一致的 python/torch 环境构建（集群上用 vllm-sm70-build:v1.6.1-sm70 容器）
./muse-ext/build.sh
python3 muse-ext/smoke_cpu.py     # 需 torch；仅解析 schema，不跑 GPU

# 2) 扩展示例 .so 放到目标目录（只保留一个 muse_sm70*.so）
mkdir -p /path/to/ext && cp muse-ext/muse_sm70*.so /path/to/ext/
```

`overlay/sitecustomize.py` 通过 `torch.ops.load_library()` 加载 `MUSE_SM70_EXT_DIR` 下唯一的 `muse_sm70*.so`，注册四个自定义内核与两个融合前向 op，并 patch `flash_v100` 的 decode/prefill 路径。开关：

| 环境变量 | 默认 | 作用 |
|---|---|---|
| `MUSE_SM70_EXT_DIR` | 未设置 | 设置后加载扩展；未设置则完全走原生 vLLM |
| `MUSE_VLLM_CUSTOM_ATTN` | `1` | 解码注意力（滑窗 SIMT part16、full TC） |
| `MUSE_VLLM_CUSTOM_PREFILL` | `1` | 预填注意力（fp16/D128/Hq16/Hkv1/单序列） |
| `MUSE_VLLM_NATIVE_QPN2` | 外部设置 | native QPN2 路径（Muse 必需，启动脚本传入） |
| `MUSE_KERNEL_DEBUG` | 未设置 | 启动时打印 `MUSE_EXT_DEBUG` 加载状态 |

不支持的情况（非 fp16、形状不符、多序列预填、anchor 等）都会自动回退到引擎原生内核。

## 实测结果（2026-12-27，2×V100 16G，TP2，FP16 KV，util 0.90，150W/卡）

| 指标 | vLLM 基线（NVFP4 + native QPN2 + FP16 KV） | + 本扩展（全部自定义内核） | 变化 |
|---|---:|---:|---:|
| 8K 缓存命中解码（512 tok） | 45.6 tok/s | **60.7 tok/s** | **+33%** |
| 128K 缓存命中解码（256 tok） | 23.3 tok/s | **50.7 tok/s** | **+118%** |
| 8K 冷预填 | 5.43 s | **4.72 s** | **−13%** |
| 128K 冷预填 | ~165 s | **120 s** | **−27%** |
| 50 题 ROUGE-1/R2/RL Recall | 75.95/26.79/58.66% | **77.42/27.50/58.73%** | 持平/略高 |
| 50 题均延迟 / 吞吐 | 54.44 s，39.25 tok/s | **38.96 s，54.85 tok/s** | **+40%** |

独立内核基准（`muse-tests/`，空闲 GPU）：

- 解码注意力（q=[1,16,128]，KV fp16）：8K/128K 滑窗 part16 SIMT 15.7 µs（原 paged 内核服务 profiler 下 ~73 µs）；8K full TC 26.7 µs（原 ~121 µs）；128K full TC 309 µs（原 ~1.37 ms）。
- 预填注意力（q_len=2048）：8K full 5.82 ms / 20.7 TFLOPS（原内核 9.21 ms）；128K full 100.9 ms / 21.6 TFLOPS（原 184.6 ms）；滑窗 1.74 ms（8K）/1.71 ms（原 2.96 ms）。
- QPN2 融合内核（standalone，CUDA graph）：qkv_gate ~23.6 µs/layer（四投影分开 ~68.3 µs，2.9×）；gate/up 融合+SiLU ~95.8 µs（分开 ~102.3 µs）；单投影 gate 45.5 µs（822 GB/s）、down 49.4 µs（757 GB/s）、lm_head 510 µs（742 GB/s）。

详细记录与对比见 `results/muse-vllm-kernels-2026-12-27.md`。所有单测（decode attn / prefill attn / QPN2 GEMV / qkv_gate / mlp_gate_up）正确性均通过（与 fp32 参考 `max_abs ≤ 1.2e-4`；QPN2 对引擎原生算子 `max_abs=0`）。
