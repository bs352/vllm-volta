# Muse-Glimmer 1.5 30B @ 2×V100：vLLM 内核级优化记录（2026-12-27）

## 环境与最终配置

- 硬件：2× Tesla V100-SXM2 16GB（SM70，NVLink，150W/卡），AMD Ryzen 7 3800X，62 GiB RAM
- 引擎：1Cat-vLLM v1.6.1+cu128（1CatRT v1.6.1 tag），TP2，Python 3.12 / torch 2.10.0+cu128
- 模型：Muse-Glimmer 1.5 30B NVFP4 W4A16 文本 checkpoint（NVIDIA native QPN2 布局），`max-model-len 262144`
- 启动：`VLLM_SM70_NVFP4_QPN2=1 VLLM_SM70_NVFP4_QPN2_PREFILL=1 MUSE_VLLM_NATIVE_QPN2=1 MUSE_QPN2_ALL_ROLES=1`，FP16 KV cache，`gpu-memory-utilization 0.90`，无 speculative decoding
- 自定义内核：`MUSE_SM70_EXT_DIR` 加载单一 `muse_sm70*.so`，`overlay/sitecustomize.py` 接线（`MUSE_VLLM_CUSTOM_ATTN=1`、`MUSE_VLLM_CUSTOM_PREFILL=1`）

## 端到端变化

解码基准 `muse_decode_bench.py`（缓存命中前缀，output 512/256 tokens，temp 0.7 top_p 0.9）：

| 场景 | vLLM 基线（native QPN2 + FP16 KV） | 最终（自定义内核） | 变化 |
|---|---:|---:|---:|
| 8K 解码（512 tok） | 45.6 tok/s | **60.7 tok/s** | **+33.1%** |
| 128K 解码（256 tok） | 23.3 tok/s | **50.7 tok/s** | **+117.6%** |

冷预填（新提示词，prefix cache 未命中）：

| 场景 | vLLM 基线 | 最终 | 变化 |
|---|---:|---:|---:|
| 8K | 5.43 s | **4.72 s** | **−13%** |
| 128K | ~165 s | **120 s** | **−27%** |

## 50 题静态质量（model-eval general_qa，temp 0，max_tokens 4096，batch 4）

| 指标 | vLLM 基线（`20261227_121526`） | 最终 + 自定义内核（`20261227_171503`） |
|---|---:|---:|
| ROUGE-1 Recall | 75.95% | **77.42%** |
| ROUGE-2 Recall | 26.79% | **27.50%** |
| ROUGE-L Recall | 58.66% | **58.73%** |
| BLEU-1 | 5.96% | 5.85% |
| 均延迟 / 吞吐 | 54.44 s/题，39.25 tok/s | **38.96 s/题，54.85 tok/s** |
| 均输出 tokens / 完成 | 2,137 / 50/50 | 2,137 / **50/50** |

结论：质量未退化（R1/R2/RL 略高在 50 题与贪心分叉噪声内）；平均吞吐 +40%。

## 内核级工作

1. **解码 paged attention（SIMT，滑窗层）**：`muse_decode_attn_out` 模板 Part∈{16,32,64}，滑窗层用 Part16（相对分区索引 + sliding smem 缩放）；并行归约拆为 `weight` + `combine`（原 reduce 在 128K full 单核 ~130 µs，新 ~35 µs）。
2. **解码 paged attention（Tensor Core，full 层）**：`muse_decode_attn_tc_out` 用 m8n8k4 的 quadpair 独立 8×8×4 语义做 QK/PV，128 线程/CTA、每分区 64 token；full 层 128K 单层 standalone 482→309 µs。
3. **因果 paged prefill attention（Tensor Core）**：`muse_prefill_attn_out`（D=128、Hq=16、Hkv=1、fp16、单序列、滑窗/full）：256 线程 CTA 处理 8 个 query token×16 heads；共享内存带 padding 消 bank 冲突、V 转置 `[dim][tok]` 使 PV 用向量 `LDS.64`；warp 内 xor2/xor4 shuffle online softmax；快速 `ex2.approx.ftz` 指数。
4. **native QPN2 解码 GEMV 参数化/调优**：`muse_qpn2_gemm_out` 支持 TileColumns∈{16,32}、SplitK∈{8,12,16,32}、NAcc∈{1,2}、Prefetch、rebiased/fp8 scale；与原生算子逐位一致。映射：gate/up `(32,16,1,false)`、down `(32,12,1,false)`、q/attn_gate `(32,32,1,false)`、k/v `(16,32,2,true)`、o `(32,8,2,true)`、lm_head `(32,8,1,false)`。
5. **融合前向算子**：`muse_qkv_gate_out` 融合 q/k/v/attn_gate 四投影（单 launch，共享 x 加载）；`muse_mlp_gate_up_silu_out` 融合 MLP gate+up+SiLU。通过 `torch.library.Library("muse_dispatch")` 两个 Python opaque op 接入 traced forward，`m<=8` 走自定义内核、否则回退引擎 dispatch。

## 独立内核基准（空闲 GPU，非服务态）

| 内核/形状 | 原引擎内核 | 自定义内核 |
|---|---:|---:|
| decode attn 128K full | ~1.37 ms（服务 profiler 旧内核） | **309 µs**（TC，standalone） |
| decode attn 8K full | ~121 µs（服务 profiler 旧内核） | **26.7 µs**（TC，standalone） |
| decode attn 滑窗（8K/128K） | ~73 µs（服务 profiler 旧内核） | **15.7 µs**（SIMT part16，standalone） |
| prefill attn q=2048, s=8192 full | 9.21 ms | **5.82 ms / 20.7 TFLOPS** |
| prefill attn q=2048, s=131072 full | 184.6 ms | **100.9 ms / 21.6 TFLOPS** |
| prefill attn q=2048, s=131072 swa2047 | 2.96 ms | **1.71 ms** |
| QPN2 qkv_gate（4 投影/layer） | ~68.3 µs | **23.6 µs（2.9×）** |
| QPN2 mlp gate+up+SiLU/layer | ~102.3 µs | **95.8 µs（1.07×）** |
| QPN2 单投影 gate/up | — | 45.5 µs（822 GB/s） |
| QPN2 down | ~56.4 µs | 49.4 µs（757 GB/s） |
| QPN2 lm_head | ~678 µs（旧配置） | 510 µs（742 GB/s） |

正确性：所有 `muse-tests/` 单测通过（decode SIMT part16/32/64 与 TC、prefill 8 组因果/滑窗 case 对 fp32 参考最大绝对误差 ≤1.2e-4；QPN2 parity 对引擎原生算子 `max_abs=0`；融合 QKV/MLP 与分开路径 parity ≤1.2e-4）。
