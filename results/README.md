# results

基准与 trace 摘要的原始数据（2026-12-26 ~ 2026-12-29）。测量脚本在 `bench/`，输入为合成提示词，输出文本仅保留少量样本片段。
主机名已省略，只保留硬件配置。

## 测试硬件

- **主机 A**（除注明外所有数据都在此机测）：2× Tesla V100-SXM2 16GB（SM70，NVLink，150W/卡），TP2；AMD Ryzen 7 3800X，62 GiB RAM；Python 3.12 / torch 2.10.0+cu128 / CUDA 12.8（驱动 595 系列）。
- **主机 B**（`conc-1228/textonly-hostB/`）：2× Tesla V100-SXM2 16GB（经 PEX 8748 拆分卡，每卡 x8），150W/卡；Intel i7-8700K，32 GiB RAM。

## 三方同窗口（`threeway-1226/`）

- `iq4/`：IQ4_XS 推荐配置（patches 05..19；256K/2048/0.92/INT8 KV/MTP4/视觉塔）
- `iq3/`：IQ3_XXS v20（patches 05..22；同参数）
- `nvfp4/`：NVFP4 基线（无补丁，196K/2048/0.92，`--ple-offload ram`；仅作对照，本仓库不提供 NVFP4 路径）
- `iq4-conc/iq4-conc-decode.json`：IQ4 并发解码（1/2/4/8 路 × 8K/45K/128K）
- `control-nvfp4-nas-auto/`：作废对照——NVFP4 权重放网络盘、PLE 走文件 mmap 时性能不可用（解码个位数 tok/s），仅存档

每个目录：

| 文件 | 含义 |
|---|---|
| `cold-r1..3.json` | `qwen4-ab-bench.py` 冷预填（`--reps 0`）3 轮 |
| `decode.json` | `qwen4-ab-bench.py --quick --reps 3` 长输出解码 3 轮 |
| `short.json` | `short-decode-bench.py --rounds 7` 短输出 7 轮 |

## 并发 decode 优化（`conc-1228/`，2026-12-28/29）

两路并发 decode 的 trace 摘要（`summary-t-*.json`，字段 `kernel_ms_per_token` 等）与 quick 基准（`quick*.json`）。
补丁 05..19 为基线；`23` = 并发 M 门槛放宽，`24` = Q6_K lm_head 的 HMMA 内核（ext v0.22.0），`25`/`26` = HC 融合核与稠密投影的 Tensor Core 内核（ext v0.23.0）。

| 目录 | 模型 / 配置 | 补丁 | 内容 |
|---|---|---|---|
| `base` | IQ4_XS，带视觉塔，256K | 05..19 | 基线，quick 3 轮（`quick.json`）+ 5 轮（`quick5.json`） |
| `v21` | 同上 | + HC 分 tile（ext v0.21.0，已否决） | 负结果 |
| `p23` | 同上 | + 23 | quick 3 轮 + 5 轮（`quick5.json`） |
| `p24` | 同上，util 0.93 | + 23 + 24 | 1×45K / 2×45K trace 摘要 + quick 6 轮 |
| `p24-drafttop1` | 同上，util 0.93 | + 23 + 24（草稿 top1 也走 HMMA，已否决） | 负结果 |
| `p2526` | 同上，util 0.93 | + 25 + 26，ext v0.23.0 | 1×45K / 2×45K trace 摘要 + quick 6 轮 |
| `iq3base`、`iq3p23` | IQ3_XXS，带视觉塔 | 05..22 / + 23 | quick 各 5 轮 |
| `iq4txt-p23-r10` | IQ4_XS，纯文本，196K | + 23 | quick 10 轮 |
| `iq4txt-p24` | IQ4_XS，纯文本，196K | + 23 + 24 | 2×45K trace 摘要 + quick 6 轮 |
| `nvfp4txt` | NVFP4，纯文本，196K（`--ple-offload ram`） | — | 2×45K trace 摘要 + quick 6 轮 |
| `iq4txt-ab` | IQ4_XS，纯文本，196K | + 23 + 24 + 25 + 26 | 2×45K trace 摘要 + quick 6 轮 |
| `textonly-hostB/iq4-p23`、`textonly-hostB/nvfp4` | 主机 B 上的纯文本对比 | + 23 / — | 各 5 轮 quick + 4 个场景 trace 摘要 |

- 稳态两路步只取两路同时在跑的步；summary 的全窗口均值混有单路尾段步，会放大收益。
- **quick 吞吐要连同 quick 窗口的 MTP 接受长度一起看**：采样温度 0.7 下接受长度整轮波动（`p23` 的两次是 2.76，其余 2.53–2.55）。
- 原始 trace（`.pt.trace.json.gz`，每个 50–100MB）没有入库。

## 终测（`final-1229/`，2026-12-29）

IQ4_XS 推荐配置（ext v0.23.0 + patches `05 06 07 08 10 12 13 15 17 18 19 23 24 25 26`，带视觉塔，256K，util 0.93）。
- `quick.json` / `quick.log`：quick 3 轮（1×8K 179.9 / 1×128K 160.5 / 2×45K 单路 128.4 tok/s 中位；接受长度 2.7–3.0）
- `short.json` / `short.log`：短输出 7 轮（list128 217.8 / code128 288.1 / list256 182.5 / code256 312.1 tok/s 中位）

同机纯文本 196K 终测对照（NVFP4 vs IQ4+23..26，各 6 轮，两路稳态 18.87 vs 18.53 ms/步）见 `conc-1228/{nvfp4txt,iq4txt-ab}/quick.json`。

## 单配置与优化过程

- `iq4-p19-after.json`：IQ4 + patch19 后基准（tag 9101）。
- `iq3-quick9101.json` / `iq3-opt-w13only-quick9101.json` / `iq3-opt2-quick9101.json` / `iq3-opt2-full9102.json`：IQ3 从基线到 v19 解码优化的过程。
- `iq3-vision-n06-quick9101.json`：IQ3 v19 + 视觉塔 smoke。
- `iq3-prefill-quick9103.json` / `iq3-prefill-full9104.json`：IQ3 v20 预填优化后的 quick/full 基准。
- `summary-iq3-*.json`：IQ3 各阶段（opt2 / prefill / vision）的 trace 摘要。
- `iq3-ctxlen-w8-w10/`：IQ3 v20 长度测试各档（视觉/纯文本）召回与耗时 JSON。

所有 `*.json` 的 `errors` 字段应为空；解码指标单轮波动约 ±15–25%，对比时取中位。
