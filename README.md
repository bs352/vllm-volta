# vllm-volta

面向 NVIDIA V100（SM70）的 GGUF 推理内核与 **1Cat-vLLM v1.6.1** 补丁集合：自写 SM70 skinny CUDA 扩展 + 19 个引擎补丁 + 启动配置 + 基准/测试脚本。

本仓库由 Qwen4-35B-A3B 在 2×V100 16GB 上的长上下文优化牵引而来，但并非所有改动都绑定该模型：MoE 小批路由、HC 投影融合、Q6_K lm_head、稠密 affine GEMV、QSA INT8 准备、router select+plan、GGUF MTP 草稿等内核/补丁与具体模型解耦，可用于其他 1Cat-vLLM v1.6.1 + GGUF 的模型（需按模型形状和量化格式重新验证；Qwen4 配置在 Qwen4-35B-A3B 上完成验收）。

另有面向 **Muse-Glimmer 1.5 30B（NVFP4 W4A16、head_dim=128、滑窗+全注意力混合）** 的独立扩展 `muse_sm70`：`muse-ext/` + `muse-tests/`（不同包名/TORCH 命名空间/`MUSE_SM70_EXT_DIR`，与 Qwen4 的 `gguf_skinny_sm70` 可同时加载、互不冲突）。它提供解码/预填 Tensor Core 注意力、native QPN2 参数化解码 GEMV、融合 QKV+gate 与 MLP gate+up+SiLU 内核；2026-12-27 实测 vLLM 8K 解码 45.6→60.7 tok/s（+33%）、128K 解码 23.3→50.7 tok/s（+118%）、128K 冷预填约 165→120 s。详见 `muse-ext/README.md` 与 `results/muse-vllm-kernels-2026-12-27.md`。

> 非 1CatAI 官方发布；补丁只针对 `1CatAI/1CatRT` 的 **v1.6.1** tag（旧名 `1Cat-vLLM`）。上游 v2 已改为 Rust 重写，不适用本仓库。

## 与 skinny 的关系

这里的 “skinny” 不是一个新的推理框架，而是针对 SM70 小批量/单 token 解码场景的一类专用内核及其权重布局约定：预先打包权重、在 GEMV/MMA 过程中直接解码、避免通用 grouped GEMM 的调度与小内核开销。本仓库在此基础上增加了 GGUF 量化专属实现和 1Cat-vLLM 接线。

- **直接来源**：`ext/src/skinny_gguf_qpn_sm70.cu` 的前半 vendored 自 1Cat-vLLM v1.6.1 的 `csrc/sm70_turbomind/ops/skinny_moe_qpn_sm70.cu`（Apache-2.0），而后者源自 [`dnv2003/v100-skinny`](https://github.com/dnv2003/v100-skinny)（MIT）。仓库保留这两个来源的许可证声明：`ext/src/skinny_gguf_qpn_sm70.cu` 的 SPDX 头与 `ext/src/LICENSE.v100-skinny`；完整归属见 `NOTICE`。
- **本项目新增**：IQ4_XS 的 QPN/byte-pair 解码与预填 macro-kernel、Q4_K affine 解码、IQ3_XXS/IQ3_S lattice canonical bank 直读与预填、HC 投影融合、Q6_K lm_head、Q8_0/Q5_K affine GEMV、QSA INT8 准备、router 融合，以及把这些算子接入 1Cat-vLLM GGUF 路径的补丁。
- **命名保留**：扩展包名、TORCH 命名空间以及补丁中的变量/环境变量仍沿用 `gguf_skinny_sm70` / `GGUF_SKINNY_EXT_DIR` / `_SKINNY_GGUF_*`，以便与 1Cat-vLLM v1.6.1 的接口和测试契约保持一致。
- **其他参考**：router 融合内核参考 1Cat-vLLM/vLLM 的 Apache-2.0 实现；E2M1 解码参考 TurboMind/LMDeploy；IQ lattice 码表来自 llama.cpp / gguf-py（MIT）。详细许可证归属见 `NOTICE` 与 `LICENSES/`。

## 依赖：1Cat-vLLM v1.6.1 与补丁

本仓库不是独立推理引擎，必须依赖 **1CatAI/1CatRT 的 `v1.6.1` tag**（旧名 `1Cat-vLLM`，Apache-2.0）作为引擎基座；上游 v2 已改为 Rust 重写，不兼容本仓库补丁。

- `ext/` 不能单独工作：补丁 `07` 通过 `GGUF_SKINNY_EXT_DIR` 加载 `gguf_skinny_sm70*.so` 并接入 GGUF MoE 路径；其余补丁分别把对应扩展算子接入引擎，或直接优化引擎侧路径。
- 补丁基于 v1.6.1 的 `site-packages` 用 `apply.sh` 顺序应用；脚本对每个补丁做 `# CHECK:` 固定串校验，匹配失败会整体恢复原文件。补丁不可跨版本套用。
- 两套实测补丁集：
  - IQ4_XS：`05 06 07 08 10 12 13 15 17 18 19`（patch 01–19 中除未采用的 01/02/09/11/16 及实验性 03 外的采用组合）
  - 可选 `03`（实验性）：GDN 输出投影加入小批量段路由形状表；12-22 对照中无独立收益，未纳入上述组合
  - IQ3_XXS：在上一行基础上追加 `20 21 22`（依赖 ext v0.20.0 的 lattice 解码/预填算子）
  - 可选 `23`（两路并发 decode）：追加在上述任一组合之后；只放宽 M 门槛，不依赖新的扩展算子。IQ4 实测 2×45K 稳态内核 −5.6%，IQ3 2×45K 聚合 +5.9%
  - 可选 `24`（并发 decode 第二步，依赖 ext v0.22.0）：追加在 `23` 之后；Q6_K lm_head 在 M≥2 时走 Tensor Core 内核。IQ4 实测再 −5.3%（累计 −10.6%），代价是每 rank 多占 136MB 显存
  - 可选 `25 26`（稠密块的 Tensor Core 内核，依赖 ext v0.23.0）：`25` 依赖 `12`、`26` 依赖 `15`；HC 融合核改 M=2..16 走 WMMA，N=2048 的稠密 Q8_0 投影 M≤16 走原位解量化 GEMM。IQ4 实测两路再 −6.6%、单路 −2.7%，不占额外显存

| 补丁 | 类型 | 依赖/接入点 |
|---|---|---|
| 03（实验性） | 引擎侧 | 无扩展依赖；GDN 输出投影 (2048,2048) 加入小批量段路由形状表；未纳入默认组合 |
| 05 | 引擎侧 | 无扩展依赖；小批 MoE 路由放开到 E=256 / hidden 2048 |
| 06 | 引擎侧 | 无扩展依赖；IQ3_XXS 小批向量内核形状 |
| 07 | 引擎 + 扩展 | 加载 `GGUF_SKINNY_EXT_DIR` 下的 `.so`；依赖 QPN / w13_silu / affine / prefill 算子，是其他扩展补丁的接线基础 |
| 08 | 引擎侧 | 无扩展依赖；GGUF MTP 草稿支持（blk.40） |
| 10 | 引擎侧 | 无扩展依赖；未标定 affine 形状预填走 BLAS scratch |
| 12 | 引擎 + 扩展 | 依赖扩展的 HC down/up 融合算子 |
| 13 | 引擎 + 扩展 | 依赖扩展的 Q6_K GEMV / top1 算子 |
| 15 | 引擎 + 扩展 | 依赖扩展的 prepared affine GEMV `_out` 算子 |
| 17 | 引擎 + 扩展 | 依赖扩展的 QSA INT8 准备算子 |
| 18 | 引擎侧 | 无扩展依赖；GDN verify replay 强制 TT=8 |
| 19 | 引擎 + 扩展 | 依赖扩展的 E256/K8 router select+plan 算子 |
| 20 | 引擎 + 扩展 | 依赖 patch 07 的路由/槽位契约与扩展的 lattice w13/down 算子 |
| 21 | 引擎 + 扩展 | 依赖 patch 20 的 lattice 接入，增加 type21 down 独立内核 |
| 22 | 引擎 + 扩展 | 依赖 patch 20/21 与 ext v0.20.0 的 lattice 预填算子；混合层 down 复用 QPN 预填/解码 |
| 23（可选） | 引擎侧 | 无新增扩展依赖；复用 patch 13 的 top1 算子（M=2/3）与 patch 15 的 affine GEMV（M≤10 小形状）；两路并发 decode |
| 24（可选） | 引擎 + 扩展 | 依赖 ext v0.22.0 的 `skinny_gguf_q6k_hmma_gemv_sm70`；加载时生成 lm_head 的填充副本；M=1 与草稿 top1 不变 |
| 25（可选） | 引擎 + 扩展 | 依赖 patch 12 与 ext v0.23.0 的 `skinny_gguf_hc_down_wmma_sm70` / `skinny_gguf_hc_up_wmma_sm70`（改 `hyperconnection.py`） |
| 26（可选） | 引擎 + 扩展 | 依赖 patch 15 与 ext v0.23.0 的 `skinny_gguf_affine_wmma_sm70` / `_out_sm70`；只对 Npad=2048（M≤16）与 Npad=4608（M≤5）的 Q8_0 形状启用 |

更详细的算子契约见 `ext/README.md`；每个补丁开头的注释记录前置条件、效果、风险与 `CHECK` 自检。

## 两条配置

| 配置 | 扩展/补丁 | 模型 | 256K + 视觉塔 KV 池 |
|---|---|---|---:|
| **IQ4_XS**（推荐配置） | ext v0.23.0 源码；patches `05 06 07 08 10 12 13 15 17 18 19 23 24 25 26`；**12-29 起已并入双卡 V100 采用组合**（util 0.93，KV 池 281,459） | `Qwen4-35B-A3B-UD-IQ4_XS` | **281,459** tokens |
| **IQ3_XXS**（大上下文） | ext v0.23.0；patches `05 06 07 08 10 12 13 15 17 18 19 20 21 22` | `Qwen4-35B-A3B-UD-IQ3_XXS` | **422,189** tokens（1.61×） |

- 测试环境：2× V100-SXM2 16GB（150W/卡），TP2，AMD Ryzen 7 3800X，62 GiB 主机内存，Python 3.12 / torch 2.10.0+cu128 / CUDA 12.8；256K、batch 2048、`gpu-memory-utilization 0.92`、INT8 KV、MTP4、24 GiB CPU KV offload、外挂视觉塔。
- IQ4 基线记录使用 ext v0.18.0；仓库内 ext v0.23.0 是向后兼容的超集（v0.20.0 新增 IQ3 lattice 解码/预填内核，v0.22.0 新增 Q6_K HMMA GEMV，v0.23.0 新增 HC WMMA 与稠密 affine WMMA 内核，均未改已有内核）。IQ3 的 `20/21/22` 补丁依赖 v0.20.0，`24` 依赖 v0.22.0，`25/26` 依赖 v0.23.0。
- IQ3 纯文本模式（无视觉塔）同配置 KV 池为 **491,175**（1.87×）；实验日志中的长度测试可达视觉 435K（prompt 426K）/ 纯文本 500K（prompt 490K），脚本默认仍保守设为 `max-model-len 262144`。

## Muse-Glimmer 1.5 30B 独立内核扩展（muse_sm70）

- 目录：`muse-ext/`（`src/muse_sm70.cu`、overlay、构建/启动脚本）、`muse-tests/`、`results/muse-vllm-kernels-2026-12-27.md`
- 与 Qwen4 的关系：**完全独立、不冲突**——不同扩展名 `muse_sm70` / `gguf_skinny_sm70`、不同 TORCH 命名空间（`torch.ops.muse_sm70` / `torch.ops.gguf_skinny_sm70`）、不同加载目录（`MUSE_SM70_EXT_DIR` / `GGUF_SKINNY_EXT_DIR`），无共享源码或符号；Qwen4 的 `ext/`、`patches/`、`tests/` 未改动。
- 算子：`muse_decode_attn_out`（SIMT 滑窗）、`muse_decode_attn_tc_out`（TC full 层解码）、`muse_prefill_attn_out`（TC 因果预填）、`muse_qpn2_gemm_out`、`muse_qkv_gate_out`、`muse_mlp_gate_up_silu_out`。
- 实测：vLLM 8K 解码 45.6→**60.7 tok/s**，128K 解码 23.3→**50.7 tok/s**；8K 冷预填 5.43→**4.72 s**，128K 冷预填约 165→**120 s**；单测全通过。

## 性能快照（2026-12-26，同窗口同脚本，三/七轮中位）

**冷预填（tok/s）**

| 负载 | IQ4_XS | IQ3_XXS |
|---|---:|---:|
| 1×8K | 6,676 | 6,557 |
| 1×64K | 6,209 | 6,047 |
| 1×128K | 5,922 | 5,788 |
| 1×185K | 5,511 | 5,385 |
| 2×128K | 3,498 | 3,421 |

2×128K TTFT 中位：IQ4 36.39 s，IQ3 37.23 s。单路冷预填 IQ3 为 IQ4 的 97.4–98.2%。
- 24/25/26 落地后：双卡 V100 实测 quick（3 轮，带视觉塔）1×8K 179.9、1×128K 160.5、2×45K 单路 128.4 / 聚合 241.3，接受长度 2.7–3.0，`errors=[]`。

**长输出解码（tok/s，单路 / 聚合）**

| 负载 | IQ4_XS | IQ3_XXS |
|---|---:|---:|
| 1×8K | 151.2 / 150.4 | 143.9 / 143.1 |
| 1×128K | 142.6 / 141.2 | 131.3 / 130.1 |
| 2×45K | 108.2 / 189.1 | 99.4 / 174.9 |

**短输出解码（tok/s，128/256 token 固定输出，7 轮中位）**

| 负载 | IQ4_XS | IQ3_XXS |
|---|---:|---:|
| list128 | 189.5 | 213.6 |
| code128 | 226.9 | 249.9 |
| list256 | 170.4 | 193.2 |
| code256 | 242.8 | 264.2 |

说明：单轮解码波动约 ±15–25%，以上为多轮中位；原始 JSON 见 `results/`。作为参照，同窗 NVFP4 基线的单路预填与 IQ4 基本持平，但 2×128K 预填明显低于 IQ4（3,043 tok/s）；IQ4/IQ3 的主要收益是更大 KV 容量，IQ3 另有更高的短输出速度。所有基准 `errors=[]`。

## 优化内容

| 编号 | 作用 | 主要收益 |
|---|---|---|
| 03（实验性） | GDN 输出投影 (2048,2048) 加入小批量段路由形状表 | 12-22 对照无独立收益，未纳入默认组合 |
| 05 | 小批量 MoE 路由放开到 E=256 / hidden 2048 | 减少解码小内核 |
| 06 | IQ3_XXS lattice 小批向量内核形状 | IQ3 专家解码小 M |
| 07 | IQ4_XS skinny QPN（gate/up，down 可选）+ 预填 macro-kernel；混合量化保护 | 专家块合并为少量 skinny 内核；支持 IQ4/IQ3 混合层 |
| 08 | GGUF MTP 草稿支持（MTP4，blk.40） | 解码接受约 2.6 token/步 |
| 10 | 未标定 affine 形状预填走 BLAS scratch | 冷预填 +7–10% |
| 12 | HC decode 投影融合（M≤5） | 减少 HC 小内核 |
| 13 | Q6_K lm_head GEMV + fused top1 | 约 −0.25 ms/轮 |
| 15 | Q8_0/Q5_K 稠密 affine GEMV（M≤5） | 约 −1.0 ms/轮 |
| 17 | QSA INT8 准备融合（norm + MRoPE + int8 cache） | 0.268 → 0.145 ms/步 |
| 18 | GDN verify replay 强制 TT=8（2-step 16-lane） | 0.663 → 0.560 ms/步 |
| 19 | router select + plan 融合 | 0.531 → 0.425 ms/步 |
| 20 + ext | IQ3 lattice canonical bank 直读 gate/up+SiLU | 内核 −2.52 ms/步；IQ3 解码 +10–12% |
| 21 + ext | IQ3 lattice down 单投影内核 | −0.085 ms/步 |
| 22 + ext | IQ3 预填 macro-kernel（canonical lattice gate/up/down + 混合层 down QPN） | 8K 冷预填 1.533 → 1.458 s；64K–185K +23–27%；2×128K 2,629 → 3,362 tok/s |
| 23（可选） | 两路并发 M 门槛放宽（草稿 top1 M=2/3、小形状稠密 affine M≤10） | 2×45K 稳态两路步内核 22.07 → 20.84 ms/步（−5.6%）；单路场景不变 |
| 24（可选） | Q6_K lm_head 的 HMMA（Tensor Core）GEMV，M≥2 | 2×45K 稳态两路步内核 20.84 → 19.75 ms/步（−5.3%），lm_head 2.58 → 2.02；单路目标头 0.64 → 0.50 ms/步；KV 池 −2.9% |
| 25 + 26（可选） | HC 融合核的 WMMA 版（M=2..16）+ 稠密 Q8_0 投影的原位解量化 WMMA GEMM | 2×45K 稳态两路步内核 19.75 → 18.44 ms/步（−6.6%），每步内核数 16.8 万 → 12.7 万；单路 15.42 → 15.00（−2.7%）；不占额外显存 |

未纳入的负结果/实验：dense 转 FP16（KV 池 −23%）、dp4a affine（引擎收益 <0.5% 且有贪心漂移）、DFlash2（显存和速度不划算）、512K 两卡启动概率性失败、HC 融合核 M>5 分 tile（引擎里比 cutlass 回退慢约 1 ms/步）、Q6_K 目标头 M=10 用 dp4a GEMV（不随 M 摊薄，输给 ggml；已由 patch 24 的 HMMA 内核取代）、草稿 top1 也走 HMMA（引擎里 M=2 比 dp4a 慢）、不占显存直接读原始 [N,1680] 布局（高 M 更慢）、把 M=5 的 dp4a 融合快路分 tile 扩到 M=10（见上）、Q5_K 投影走原位解量化 WMMA GEMM（解码指令约为 Q8 的两倍，输给 TurboMind）。详情见 `ext/README.md` 与 `results/`。

## 目录

```
├── launch.sh / launch-iq3.sh   启动配置（路径/模型/密钥来自环境变量）
├── apply.sh                    幂等打补丁 / none 恢复：apply.sh <site-packages> <补丁...|all|none>
├── build-ext.sh                编译 SM70 扩展（TORCH_CUDA_ARCH_LIST=7.0）
├── config.env.example          环境变量模板
├── ext/                        gguf_skinny_sm70 CUDA 扩展源码与说明
├── patches/                    19 个引擎补丁（23–26 为可选）（对 1Cat-vLLM v1.6.1）
├── bench/                      qwen4-ab-bench.py（冷预填/解码）、qwen4-stress.py、short-decode-bench.py
├── tests/                      内核数值与路由单测（详见 tests/README.md）
├── results/                    验证与基准原始 JSON
├── LICENSE / NOTICE / LICENSES/ 许可证与第三方归属
└── MANIFEST.md                 版本锚点、文件清单与验收记录
```

## 快速开始

### 1. 环境与构建

需要 Python 3.12、CUDA 12.8 工具链、与引擎匹配的 torch 2.10.0+cu128，以及已安装的 1Cat-vLLM v1.6.1。

```bash
./build-ext.sh
python3 ext/smoke_cpu.py            # CPU 冒烟：解析扩展算子 schema
```

产物是 `ext/gguf_skinny_sm70*.so`。架构必须固定 `TORCH_CUDA_ARCH_LIST=7.0`（无 GPU 的构建机默认会漏掉 sm_70）。

### 2. 准备隔离的引擎副本并打补丁

`apply.sh` 要求工作副本 `<site-packages>/vllm` 与原件 `<lab>/orig/vllm` 平级：

```bash
LAB=/path/to/qwen4-lab
SITE=$LAB/site-packages
mkdir -p "$LAB/orig" "$SITE"
cp -a /path/to/1cat-vllm/site-packages/vllm "$LAB/orig/vllm"
cp -a "$LAB/orig/vllm" "$SITE/vllm"

# IQ4_XS 配置
./apply.sh "$SITE" 05 06 07 08 10 12 13 15 17 18 19
# IQ3_XXS 配置（同一副本，重跑即可幂等重建）
./apply.sh "$SITE" 05 06 07 08 10 12 13 15 17 18 19 20 21 22
# 恢复原始文件
./apply.sh "$SITE" none
```

补丁按内容匹配；对不上 v1.6.1 时会自动恢复原样并非零退出。每个补丁头部的 `# CHECK:` 行会在应用后自检。

### 3. 放置扩展并启动

```bash
EXT_DIR=/path/to/qwen4/ext
mkdir -p "$EXT_DIR"
cp ext/gguf_skinny_sm70*.so "$EXT_DIR"/   # 该目录只保留一个 .so

cp config.env.example config.env
$EDITOR config.env                        # 填 ENGINE_BIN / SITE_PACKAGES / EXT_DIR / MODEL / TOKENIZER / QWEN4_API_KEY
set -a; source config.env; set +a

./launch.sh                               # IQ4_XS
# 或
IQ3_MODEL=/path/to/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf ./launch-iq3.sh
```

- `launch.sh` 读取 `ENGINE_BIN`（含 `./vllm` 的 bin 目录）、`SITE_PACKAGES`、`EXT_DIR`、`MODEL`、`TOKENIZER`、`QWEN4_API_KEY`，其余可选变量见 `config.env.example`。
- 外挂视觉塔需要 `HF_CONFIG_PATH` 与 `VISUAL_SAFETENSORS`（资产不随仓库分发）；两者都不设置时以纯文本模式启动。
- 引擎/模型/视觉塔资产需自行准备，本仓库不包含模型权重、tokenizer 和视觉塔权重。
- 验收：`/v1/models` 返回 200、chat 正常；日志中的 `GPU KV cache size` 应接近 289,738（IQ4）或 422,189（IQ3，含视觉塔）——具体数值受显存占用和上下文设置影响。

### 4. 基准与测试

```bash
# 冷预填 + 长输出解码（完整版；--quick 只跑解码；--tag 换一批提示词避免缓存命中）
python3 bench/qwen4-ab-bench.py --base http://127.0.0.1:8000 --key "$QWEN4_API_KEY" \
    --tag 100 --out ab.json

# 短输出解码（list/code 128/256 token）
python3 bench/short-decode-bench.py --base http://127.0.0.1:8000 --key "$QWEN4_API_KEY" \
    --out short.json
```

`qwen4-ab-bench.py` 从同目录加载 `qwen4-stress.py`（已随仓库提供）。这些脚本依赖 1Cat 引擎的 OpenAI 兼容扩展字段（`min_tokens`、`usage.timings`、`cached_tokens`）。

单测需空闲 SM70 GPU 与引擎运行时，用法见 `tests/README.md`。CPU 可先跑：

```bash
python3 tests/test-iq4-routing.py --dry-run
```

## 许可证与归属

- 本仓库原创部分沿用上游当前的 **MIT + NO CLAUDE License（MITNC-1.0）**，全文见 `LICENSE`。
- 补丁目标 `1Cat-vLLM v1.6.1` 及部分源码文件（SPDX 标注 Apache-2.0）来自 1Cat-vLLM / vLLM，保留 **Apache-2.0**，全文见 `LICENSES/Apache-2.0.txt`。
- `ext/src/skinny_gguf_qpn_sm70.cu` 前半 vendored 自 `1Cat-vLLM v1.6.1` / `dnv2003/v100-skinny`（MIT），notice 见 `ext/src/LICENSE.v100-skinny`；`ext/src/lattice_codebooks.h` 的码表来自 llama.cpp / gguf-py（MIT），见 `LICENSES/MIT-ggml-llama.cpp.txt`。
- 完整第三方归属见 `NOTICE`。若再分发请保留 `LICENSE`、`NOTICE` 与 `LICENSES/`。
