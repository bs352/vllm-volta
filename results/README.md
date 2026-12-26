# results

基准结果的原始 JSON（2026-12-26 快照）。测量脚本在 `bench/`，输入为合成提示词，输出文本仅保留少量样本片段。

## 三方同窗口（`threeway-1226/`）

- `iq4/`：IQ4_XS 推荐配置（patches 05..19；256K/2048/0.92/INT8 KV/MTP4/视觉塔）
- `iq3/`：IQ3_XXS v20（patches 05..22；同参数）
- `nvfp4/`：NVFP4 基线（无补丁，196K/2048/0.92，`--ple-offload ram`；仅作对照，本仓库不提供 NVFP4 路径）
- `iq4-conc/iq4-conc-decode.json`：IQ4 并发解码（1/2/4/8 路 × 8K/45K/128K）

每个目录：

| 文件 | 含义 |
|---|---|
| `cold-r1..3.json` | `qwen4-ab-bench.py` 冷预填（`--reps 0`）3 轮 |
| `decode.json` | `qwen4-ab-bench.py --quick --reps 3` 长输出解码 3 轮 |
| `short.json` | `short-decode-bench.py --rounds 7` 短输出 7 轮 |

## 单配置与优化过程

- `iq4-p19-after.json`：IQ4 + patch19 后基准（tag 9101）。
- `iq3-quick9101.json` / `iq3-opt-w13only-quick9101.json` / `iq3-opt2-quick9101.json` / `iq3-opt2-full9102.json`：IQ3 从基线到 v19 解码优化的过程。
- `iq3-vision-n06-quick9101.json`：IQ3 v19 + 视觉塔 smoke。
- `iq3-prefill-quick9103.json` / `iq3-prefill-full9104.json`：IQ3 v20 预填优化后的 quick/full 基准。
- `iq3-ctxlen-w8-w10/`：IQ3 v20 长度测试各档（视觉/纯文本）召回与耗时 JSON。

所有 `*.json` 的 `errors` 字段应为空；解码指标单轮波动约 ±15–25%，对比时取中位。
