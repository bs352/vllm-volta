# gguf_skinny_sm70

1Cat-vLLM v1.6.1（SM70）GGUF 路径的独立 CUDA 扩展：把 Qwen4-35B-A3B 的 MoE 专家、HC 投影、LM head、稠密 affine 投影、QSA 准备和 router 规划替换为手写 skinny 内核。Python 侧接线由 `patches/` 下的补丁完成。

- 目标 GPU：NVIDIA V100（SM70）；TP2 双卡 16GB 为验证配置
- 运行时：Python 3.12，torch 2.10.0+cu128，CUDA 12.8
- 加载方式：`.so` 不导出 PyInit，由引擎用 `torch.ops.load_library` 加载；目录由环境变量 `GGUF_SKINNY_EXT_DIR` 指定（只放一个 `gguf_skinny_sm70*.so`，避免加载到残留旧构建）

## 文件

| 文件 | 说明 |
|---|---|
| `src/skinny_gguf_qpn_sm70.cu` | 单文件 CUDA 扩展入口。前半为 1Cat-vLLM v1.6.1 `skinny_moe_qpn_sm70.cu` 的 vendored/修改版（Apache-2.0，源自 dnv2003/v100-skinny MIT），后半为 IQ4_XS QPN、路由、HC/Q6_K/affine/QSA/router、IQ3 lattice 与预填内核 |
| `src/skinny_gguf_qpn_prefill_iq4.cuh` | IQ4_XS 预填 macro-kernel（hist/scan/scatter → gate/up+SiLU → Q4_K affine down → 加权 reduce） |
| `src/skinny_gguf_hc_sm70.cuh` | Qwen4 HyperConnection 解码投影融合（H=2048/HC=4/rank=256，M=1..10） |
| `src/skinny_gguf_q6k_sm70.cuh` | Q6_K lm_head GEMV 与 fused top1（M=1..10，dp4a） |
| `src/skinny_gguf_q6k_hmma_sm70.cuh` | Q6_K lm_head GEMV 的 Tensor Core 版（M≥2，patch 24） |
| `src/skinny_gguf_affine_wmma_sm70.cuh` | 稠密 affine 投影的 Tensor Core GEMM（M≤16，patch 26），吃 TurboMind prepared 布局 |
| `src/skinny_gguf_affine_sm70.cuh` | Q8_0/Q5_K prepared affine GEMV（M≤5 快路，支持 strided 输出） |
| `src/skinny_gguf_affine_q8dp4a_sm70.cuh` | 实验性 Q8_0/Q5_K M=5 dp4a GEMV（未纳入推荐链） |
| `src/skinny_gguf_qsa_prep_sm70.cuh` | QSA INT8 准备融合（GemmaRMSNorm + MRoPE + cache 量化写出） |
| `src/skinny_gguf_router_plan_sm70.cuh` | 融合 router select+plan（E=256/K=8/M≤8；源自 1Cat-vLLM/vLLM Apache-2.0 router 内核） |
| `src/skinny_gguf_lattice_sm70.cuh` | IQ3_XXS/IQ3_S（lattice type 18/21）canonical bank 直读解码（w13_silu / down） |
| `src/skinny_gguf_lattice_prefill_sm70.cuh` | IQ3 预填 macro-kernel（canonical lattice gate/up/down + 混合层 QPN down） |
| `src/lattice_codebooks.h` | IQ lattice 码表（来自 gguf-py 0.19.0 / llama.cpp，MIT） |
| `src/LICENSE.v100-skinny` | vendored v100-skinny 部分的 MIT notice |
| `setup.py` / `smoke_cpu.py` | 构建脚本与 CPU 冒烟（解析算子 schema） |

## 构建

```bash
./build-ext.sh                 # 等价于 cd ext && TORCH_CUDA_ARCH_LIST=7.0 python3 setup.py build_ext --inplace
python3 ext/smoke_cpu.py       # CPU 冒烟
```

注意事项：

- 无 GPU 的构建机必须固定 `TORCH_CUDA_ARCH_LIST=7.0`，否则 torch 自动探测会漏掉 sm_70 变体。
- nvcc 编译失败有时不体现在外层退出码，构建后检查输出里是否有 `error:`。
- `.so` 的 ABI 必须匹配引擎的 Python/torch 版本；更换运行时时重新编译。
- 部署覆盖运行中的 `.so` 时先写临时文件再 `mv`，避免覆盖进程已映射文件。

## 注册算子（命名空间 `gguf_skinny_sm70`）

| 算子 | 引入 | 作用 |
|---|---|---|
| `skinny_gguf_moe_qpn_sm70(x, qcodes, qscales, gscales, perm, gids, goff, topk, y_slots, x_slot_major, num_tokens, splitk, nacc, scale_mode=4)` | M1a | IQ4_XS（type 23）QPN 分组 MoE GEMM，scale 读 canonical stats（`[K/32, N]` int16 FP16 位型），`scale_mode=4` |
| `skinny_gguf_route_stable_sm70(ids, experts)` | v3→v5 | 稳定序融合路由规划，返回 `(perm, inverse, offsets, sorted_ids, gids, goff)`；planner-only；E≤256、槽数≤512 |
| `skinny_gguf_moe_qpn_w13_silu_sm70(...)` | v4→v8 | IQ4_XS 双 bank gate+up+SiLU 融合（splitk 4/8/16，`out_sorted` 直写，可选 `zero_out`） |
| `skinny_gguf_moe_qpn_affine_sm70(...)` | v6 | Q4_K affine 解码（`nibble*scale + min`，stats 为 int32 half2 scale/min） |
| `skinny_gguf_moe_qpn_affine_fused_sm70(...)` | v8 | affine down + 加权 unroute（按 `perm` 取原槽位、乘 topk 权重、half2 atomicAdd 到 token 主序输出） |
| `skinny_gguf_moe_qpn_prefill_sm70(...)` | v9 | IQ4_XS 预填 macro-kernel（BM=64 w13+SiLU、Q4_K affine down、FP32 加权 reduce）；K%64、inter%32、N%32、topk≤16、E≤1024 |
| `skinny_gguf_hc_down_silu_inject_sm70(xn, down_w, use_combine)` | v12 | HC down 投影 + SiLU + injection；xn [M,8192]，M=1..10 |
| `skinny_gguf_hc_up_gate_mix_sm70(xn, lora, up_w)` | v12 | HC up 投影 + gate_mix；返回 fp16 [M,2048] |
| `skinny_gguf_q6k_gemv_sm70(x, raw)` | v13 | Q6_K GEMV（x [M,2048]，raw uint8 [N,1680]，M=1..10） |
| `skinny_gguf_q6k_top1_sm70(x, raw, vocab_start, valid_rows)` | v13 | Q6_K GEMV + argmax 融合（带 padding 屏蔽；并列取最小行号） |
| `skinny_gguf_hc_down_wmma_sm70(xn, down_w, use_combine)` / `skinny_gguf_hc_up_wmma_sm70(xn, lora, up_w)` | v23 | HC 混合器的 WMMA 版（patch 25）：权重须为 fp16 准备态，M=1..16，耗时与 M 基本无关；down 沿 K 切 8 片、最后到达的块定序求和 |
| `skinny_gguf_affine_wmma_sm70(x, codes, stats, bits, group, logical_n)` / `..._out_sm70(out, ...)` | v23 | 稠密 affine GEMM（patch 26）：prepared codes/stats 原位解量化，K≤2048 且为 32 的倍数，M=1..16，零额外显存；只应在 Npad=2048（M≤16）与 Npad=4608（M≤5）启用 |
| `skinny_gguf_q6k_hmma_gemv_sm70(x, raw)` | v22 | Q6_K GEMV，FP16 HMMA（x [M,2048]，raw uint8 [N,1792] 填充布局，M=1..10）；对 exact 的相对偏差 2e-3，M=1 与小分片上不比 dp4a 版快 |
| `skinny_gguf_affine_gemv_sm70(x, codes, stats, bits, group_size, logical_n)` | v15 | prepared affine GEMV（bits 8/5，group 32；M=1..10；M=5 且 Npad≥2048 走 C=2 双列） |
| `skinny_gguf_affine_gemv_out_sm70(out, x, codes, stats, bits, group_size)` | v15 | 同上，写入 strided 目标切片 |
| `skinny_gguf_affine_q8dp4a_m5_out_sm70` / `q5dp4a_m5_out_sm70` | v16 | 实验性 dp4a M=5 GEMV（未纳入推荐链） |
| `skinny_gguf_qsa_prep_int8_sm70(qkv, positions, cos_sin, qw, kw, eps, query, kc, vc, kscale, vscale, slot_map, mrope_h, mrope_w)` | v17 | INT8 QSA 融合准备：q/k GemmaRMSNorm + MRoPE + NeoX rot64 + int8 K/V cache 与 per-token-head scale |
| `skinny_gguf_router_e256_k8_plan_sm70(...)` | v18 | E=256/K=8/M≤8 router select + 稳定 plan 融合（额外输出 ids/source） |
| `skinny_gguf_moe_lattice_w13_silu_sm70(...)` | v19 | IQ3_XXS(18)/IQ3_S(21) canonical bank 直读 gate+up+SiLU（E≤256、槽数≤512、splitk 4/8/16） |
| `skinny_gguf_moe_lattice_down_sm70(...)` | v19 | IQ3 lattice 单投影 down（type 18/21，sorted-row 输入输出） |
| `skinny_gguf_moe_lattice_prefill_sm70(...)` | v20 | IQ3 预填 macro-kernel（down 为 canonical lattice 18/21） |
| `skinny_gguf_moe_lattice_prefill_qpn_down_sm70(...)` | v20 | IQ3 混合层预填（gate/up 21 + QPN-packed IQ4_XS down 23） |

## 引擎接线

- 补丁 07 的 `_skinny_gguf_load_ext()` 从 `GGUF_SKINNY_EXT_DIR` 加载扩展；旧 `.so` 缺少新算子时通过独立 try 降级/回退，不影响已有路径。
- IQ4_XS gate/up 用 QPN 打包（byte-pair 布局）并丢弃 canonical 权重；Q4_K down 用 affine 打包（scale/min 为 int32 half2）；只有 gate/up 均为 IQ4_XS 的层才替换 down bank，混合量化层保留 canonical。
- 解码条件：`E≤256` 且 `slots=tokens*topk≤512`；预填（`slots>512`）优先 macro-kernel。解码内核每槽读一遍权重，预填走 macro-kernel 才能复用权重 tile。
- IQ3：v19 只处理解码（≤512 槽），读 canonical lattice bank，不额外复制权重；v20 增加预填 macro-kernel。混合层（gate/up 21、down 23）在解码走 QPN，在预填走 `..._qpn_down_sm70`。
- 预填必须用 macro-kernel 或 canonical；用解码内核跑大批量会因权重复读而明显变慢。

## 测试与验证

- CPU 冒烟：`python3 ext/smoke_cpu.py`
- 内核单测位于仓库 `tests/`，需引擎运行时与空闲 SM70 GPU，详见 `tests/README.md`；其中 `tests/test-iq4-routing.py --dry-run` 可在 CPU 上验证 patch 07 的 Python glue 与路由契约。
- 上机前建议按顺序跑：路由/解码/预填单测 → 模型加载与 KV 池检查 → `bench/qwen4-ab-bench.py`。

## 已知坑

- `GGUF_SKINNY_EXT_DIR` 目录只保留一个 `.so`；测试按排序取第一个文件，残留旧构建会静默加载错误版本。
- 部分算子只记裸指针（如 strided bank），传入张量必须在算子执行期间保活。
- `topk_weights` 是 `[T, topk]` 2D，内核按连续 flat 索引 `slot = tok*topk + k`。
- 修改补丁后注意 hunk 行数；`apply.sh` 的 `# CHECK:` 行是固定字符串自检。
- 单测里用随机合成权重即可覆盖数值契约；真实模型权重与视觉塔资产不随本仓库分发。

## 许可证

扩展中混合了不同来源的材料：vendored/改写自 1Cat-vLLM v1.6.1 与 vLLM 的部分为 Apache-2.0；vendored 自 v100-skinny 的部分为 MIT；`lattice_codebooks.h` 源自 llama.cpp（MIT）；其余原创部分沿用仓库顶层 MITNC-1.0。详见仓库根目录 `LICENSE`、`NOTICE` 与 `LICENSES/`。
