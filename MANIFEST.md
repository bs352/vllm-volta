# MANIFEST · vllm-volta

发布快照：2026-12-26（IQ4_XS 配置 + IQ3_XXS v20 解码/预填优化）

## 运行环境

- GPU：2× Tesla V100-SXM2 16GB（SM70），TP2，GPU 功耗上限 150W
- 主机：x86_64，AMD Ryzen 7 3800X，62 GiB RAM，CUDA 12.8 runtime，驱动 595 系列
- 引擎：1Cat-vLLM v1.6.1+cu128（`1CatAI/1CatRT` 的 `v1.6.1` tag；旧名 `1Cat-vLLM`）
- Python / torch：Python 3.12，torch 2.10.0+cu128
- 模型：
  - `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`（+ `00002`）
  - `Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf`（+ `00002`）
  - tokenizer 目录（与模型配套）
  - 可选外挂视觉塔资产（`HF_CONFIG_PATH`、`VISUAL_SAFETENSORS`，不随仓库分发）

## 扩展

- 名称/版本：`gguf_skinny_sm70` v0.23.0（`ext/setup.py`）
- 源码：`ext/src/`（13 个头/源文件；`lattice_codebooks.h` 来自 gguf-py/llama.cpp MIT，`LICENSE.v100-skinny` 为 vendored v100-skinny MIT notice）
- 构建：`./build-ext.sh`（`TORCH_CUDA_ARCH_LIST=7.0`）；ABI 需匹配引擎 Python 3.12 / torch 2.10.0+cu128
- 交付：仅源码，不包含预编译 `.so`

## 补丁（按应用顺序）

| 补丁 | 作用 | md5 |
|---|---|---|
| 03-segment-shape-gdn-out | GDN out 的 segment 形状修正（多模态组合必需） | `8463237e151d3a93803d454a7adb9160` |
| 05-small-expert-routing | 小批 MoE 路由整理（E=256/H=2048） | `8d0560527431106786dff0f097aea5ff` |
| 06-lattice-vector-band | IQ3_XXS 小批向量内核形状 | `25294f5d6be7f666d5c7574586cd2498` |
| 07-skinny-iq4-qpn | IQ4_XS skinny QPN + 混合量化保护 | `0253a261c31b2e155e0c9c42a1b7e1b0` |
| 08-gguf-mtp-draft | GGUF MTP 草稿支持（MTP4） | `81d09aa7e3ec832f0877770ea3b250a4` |
| 10-gguf-affine-blas-uncalibrated | 未标定 affine 预填 BLAS scratch | `abb6053ebcb0e9985dbe4b5d7483fd0f` |
| 12-hc-fused-decode | HC decode 融合（M≤5 收窄） | `807217ef082f197babcbd305ddddeb52` |
| 13-q6k-lm-head | Q6_K lm_head GEMV + top1 | `f05a4fa293f0118f8de3a75caf560188` |
| 15-dense-affine-gemv | Q8_0/Q5_K 稠密 affine GEMV | `88b00ae1c427b8c9860cf7f795b9bb9e` |
| 17-qsa-prep-int8 | QSA INT8 prep 融合 | `df6f68b4f37f79d0b4ebdbfbdf6b4a59` |
| 18-gdn-verify-2step | GDN verify replay TT=8 | `3d76e13ad3d6147b1a8b731a28668a96` |
| 19-router-select-plan | router select+plan 融合 | `b1fb6f1be27928780320e328322e71f1` |
| 20-lattice-skinny | IQ3_XXS/IQ3_S canonical 直读 w13_silu | `ef8397e339de721667d156915eb52f7c` |
| 21-lattice-down | IQ3 type21 down 单投影内核 | `7a5f6d851292a1eda56889f6e1d4f936` |
| 22-lattice-prefill | IQ3 预填 macro-kernel（canonical lattice + 混合层 QPN down） | `44ef9f49dd6ae3cfbc73953cf7570128` |
| 23-concurrency-m-gates（可选） | 两路并发 M 门槛放宽（草稿 top1 M=2/3、小形状稠密 affine M≤10） | `fcb890da0c615d537146c76be7064b50` |
| 24-q6k-hmma-lm-head（可选） | Q6_K lm_head 的 HMMA（Tensor Core）GEMV，M≥2（需 ext v0.22.0） | `c645df8e77abff6fd0fbfa4835c3ab0b` |
| 25-hc-wmma-m16（可选） | HC 融合核的 WMMA 版（M=2..16，需 patch 12 + ext v0.23.0） | `ce7a0aba006b4de427cc206eeeb54ac5` |
| 26-affine-wmma-m16（可选） | 稠密 Q8_0 投影的原位解量化 WMMA GEMM（Npad 2048 / 4608，需 patch 15 + ext v0.23.0） | `8cc185e35c2adcf5ffd5613da02ee15d` |

注：补丁 md5 为公开仓库整理后的值；与内部开发快照的差异仅来自补丁头部/注释中的私有路径、主机标签与备份名改写（未改变实际代码改动与 hunk 行数）。

## 配置锚点

- IQ4_XS：`launch.sh`（patch 05 06 07 08 10 12 13 15 17 18 19；`max-model-len=262144`、`max-num-batched-tokens=2048`、`gpu-memory-utilization=0.92`、INT8 KV、MTP4、24 GiB CPU KV offload；视觉塔可选）
- IQ3_XXS：`launch-iq3.sh`（同一 `launch.sh` 模板；追加 patch 20 21 22；默认 `max-model-len=262144`，可用环境变量 `MAX_MODEL_LEN` 调大）
- 环境变量模板见 `config.env.example`

## 验收记录（2026-12-26）

- **IQ4_XS（`results/iq4-p19-after.json`）**：256K/2048/0.92/INT8 KV/MTP4/视觉塔，KV **289,738**（1.11×）；chat 正常；bench `errors=[]`；冷预填 8K–185K 5,977/6,222/5,937/5,497 tok/s，解码 8K ~143、128K ~183、2×45K 单路 ~105/聚合 ~182 tok/s（旧快照）。
- **IQ3_XXS 基线（`results/iq3-quick9101.json`）**：262144/文字/MTP4/INT8 KV；KV **491,175**（1.87×）；quick 8K ~133、128K ~121、2×45K 单路 ~98.5/聚合 ~186 tok/s。
- **IQ3_XXS v19（`results/iq3-opt2-quick9101.json`、`results/iq3-opt2-full9102.json`）**：ext v0.19 + patches 05..21 + 视觉塔 + MTP4；KV **422,189**（1.61×）；chat `2`；视觉 smoke 7/42；`errors=[]`；quick 中位 8K 149.8、128K 149.5、2×45K 单路 118.1/聚合 213.3；trace kernel 19.19→16.66–16.72 ms/步。
- **IQ3_XXS v20（`results/iq3-prefill-quick9103.json`、`results/iq3-prefill-full9104.json`）**：ext v0.20 + patches 05..22 + 视觉塔 + MTP4；KV **422,189**（不变）；chat `2`；视觉 smoke 7/42；`errors=[]`；8K 预填 trace 1.279 s / 6,285 tok/s（kernel 1,185.2 ms；prefill 中 canonical lattice/Lut4 归零）；full 冷预填 8K/64K/128K/185K 6,226/6,056/5,846/5,465 tok/s，2×128K 3,362 tok/s（TTFT 中位 37.845 s）、干扰长解码 77.45/71.92、并发预填 4,166/4,210；decode trace kernel 16.25 ms/步。
- **三方同窗口（`results/threeway-1226/`）**：IQ4 / IQ3 v20 / NVFP4 冷预填与解码、短输出全部 `errors=[]`；中位数见根目录 README。2×128K 预填 IQ4 3,498 / IQ3 3,421 / NVFP4 3,043 tok/s；IQ3 短输出 213.6–264.2 tok/s。
- **IQ3 上下文长度（`results/iq3-ctxlen-w8-w10/`）**：同配置仅调 `max-model-len`。带视觉塔：435K 启动成功、prompt 426,117 双 seed 各 3/3 口令 + 7/42，440K 差 0.03 GiB 启动失败；纯文本：500K 启动成功、prompt 490,875 双 seed 各 3/3，512K 差约 12.7k token。默认启动配置仍保持 262144。

- **两路并发 decode（可选 patch 23 + 24，2026-12-28/29，`results/conc-1228/`）**：IQ4_XS 2× V100 16G（150W）、带视觉塔、256K、MTP4，patches 05..19 为基线。2×45K 稳态两路步内核：基线 22.07 → +23 **20.85** → +24 **19.75 ms/步**（−5.6% / −5.3%，累计 −10.6%）；lm_head 2.58 → 2.02 ms/步，单路目标头 0.64 → 0.50。代价：patch 24 每 rank 多占 136MB，KV 池 289,738 → 281,459（util 0.92→0.93；0.92 下 256K 视觉配置启动失败）。
  同机纯文本 196K 对比（各 6 轮）：NVFP4 vs IQ4+23+24 — 1×8K 239.4 / 220.3，1×128K 214.5 / 228.1，2×45K 单路 157.9 / 143.7、聚合 255.4 / 236.8，两路稳态内核 18.87 / 20.04 ms/步。IQ3_XXS + 23：2×45K 聚合 194.0 → 205.4。各轮 `errors=[]`。
- **稠密块 Tensor Core 内核（patch 25 + 26，2026-12-29 已并入双卡 V100 采用组合，`results/conc-1228/{p2526,iq4txt-ab}/`、`results/final-1229/`）：ext v0.23.0 + patches 05..19 + 23..26，IQ4_XS 带视觉塔 256K、util 0.93。两路稳态步内核 19.75 → **18.44 ms/步**（−6.6%），每步内核数 16.8 万 → 12.7 万；单路 15.42 → 15.00。纯文本 196K 同机对比（各 6 轮）：IQ4 2×45K 单路 168.3 / 聚合 269.2 / 两路稳态 18.53 ms/步，NVFP4 为 157.9 / 255.4 / 18.87；1×8K 230.4 vs 239.4，1×128K 222.2 vs 214.5。patch 26 只对 Npad=2048（M≤16）与 Npad=4608（M≤5）的 Q8_0 形状启用。单测 `test-hc-wmma.py`（对回退路径 1.95e-3）、`test-affine-wmma.py`（自身累加误差 ≤0.35 ulp）全过；各轮 `errors=[]`。终测（`results/final-1229/`）：quick 3 轮 1×8K 179.9 / 1×128K 160.5 / 2×45K 单路 128.4，零失败，接受长度 2.7–3.0；短输出 7 轮 list128 217.8 / code128 288.1 / list256 182.5 / code256 312.1。
  口径：quick 吞吐受 MTP 接受长度整轮波动影响（p23 那两次 2.76，其余 2.53–2.55），并发收益以稳态两路步内核为准。未纳入默认补丁集。

## 复现说明

- 所有基线值受 GPU 功耗上限、集群温度、MTP 接受率与单轮波动影响；解码对比请使用多轮中位。
- 435K/500K 等极限上下文未默认启用；调整 `MAX_MODEL_LEN` 前先确认 KV 池足够（日志中的 `GPU KV cache size`）。
- 仅支持 1Cat-vLLM v1.6.1；上游 v2 已为 Rust 重写，补丁不适用。

## Muse-Glimmer 1.5 30B 独立扩展（2026-12-27）

- 扩展名/命名空间：`muse_sm70`（`torch.ops.muse_sm70`），与 `gguf_skinny_sm70` / `torch.ops.gguf_skinny_sm70` 完全独立、可同时加载。
- 源码：`muse-ext/src/muse_sm70.cu`（解码 SIMT/TC 注意力、预填 TC 注意力、QPN2 GEMV、融合 QKV+gate、融合 MLP gate+up+SiLU）；overlay：`muse-ext/overlay/sitecustomize.py`、`muse-ext/overlay/muse_reasoning_parser.py`；构建：`muse-ext/build.sh`；启动：`muse-ext/launch-vllm.sh`。
- 加载：`MUSE_SM70_EXT_DIR`（目录仅一个 `muse_sm70*.so`）；开关 `MUSE_VLLM_CUSTOM_ATTN=1`、`MUSE_VLLM_CUSTOM_PREFILL=1`。
- 环境：2×V100 16G TP2、1Cat-vLLM v1.6.1+cu128、Muse-Glimmer 1.5 30B NVFP4 W4A16（native QPN2）、FP16 KV、util 0.90、无 spec。
- 验收（`results/muse-vllm-kernels-2026-12-27.md`）：8K 解码 45.6→60.7 tok/s，128K 解码 23.3→50.7 tok/s；8K 冷预填 5.43→4.72 s，128K 冷预填约 165→120 s；`muse-tests/` 全部正确性通过。
- 交付：仅源码，不包含预编译 `.so` 与模型权重。
