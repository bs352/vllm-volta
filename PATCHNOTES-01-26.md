# Qwen4 @ V100 SM70：GGUF 补丁链 01–26 改动简介（供 AI 阅读的事实卡）

- 载体：1Cat-vLLM v1.6.1（vLLM 系 fork）+ 自写 SM70 内核扩展（独立 .so，`TORCH_LIBRARY` 注册）+ Python 接线补丁（`patches/NN-*.patch`）。
- 硬件：双卡 2×V100-SXM2 16G（TP2，组内 NVLink），自 2026-12-13 起 150W 功耗墙；文中 tok/s 均为该功耗下实测。
- 主线模型链：Qwen4-35B-A3B 的 IQ4_XS GGUF，补丁 **05 06 07 08 10 12 13 15 17 18 19 23 24 25 26** + MTP4。
- IQ3_XXS 备选链：在 05..19 之上加 **20 21 22**（IQ3 专用 lattice 内核）。
- 读数口径：`ms/步` = 两路并发 decode 每步 GPU 内核时间合计；`tok/s` = quick 基准（512 token 缓存命中续写，MTP4）中位，**单轮波动 ±15–25%，小于 5% 的改动不能靠 quick 判定，要看内核级 trace**。

## 单补丁简介

| # | 文件 | 内容 | 效率数值 | 状态 |
|---|---|---|---|---|
| 01 | 01-dense-fp16-qsa-gdn.patch | QSA/GDN 稠密投影解包转 FP16 | 预填 +6–8%；代价 +0.55GB/卡、KV 池 −23% | 实验未并入 |
| 02 | 02-dense-fp16-shared-expert.patch | 共享专家 3 投影转 FP16 | 预填 +1%，KV 再 −27K | 实验未并入 |
| 03 | 03-segment-shape-gdn-out.patch | GDN out 的 segment 形状修正（多模态组合必需） | 正确性/兼容修复，无独立提速 | 并入早期链 |
| 04 | （无此编号） | — | — | — |
| 05 | 05-small-expert-routing.patch | 小批量专家路由改走 stable 分组路径（ IQ3/IQ4 通用） | IQ4 解码 64→**80 tok/s**；是整条链第一块基石 | 主线 |
| 06 | 06-lattice-vector-band.patch | 给 IQ3_XXS 专家向量内核补形状 (18,2048,256,256) | 曾实测去掉它 IQ3 解码 −18%（HMMA 反而慢），保留 | 主线 |
| 07 | 07-skinny-iq4-qpn.patch | IQ4_XS 专家 QPN 打包 + skinny w13/down 内核（历经 v6–v11：SPLITK=16+软件预取、byte-pair 打包、256 项共享 LUT、预填 macro-kernel、canonical 直读） | 初版预填代价 17–18%，v9–v11 后反超：冷预填 5762/5638/5464/5312/4982 tok/s（对同场 NVFP4 100–107%）；解码 101.9/100.2/81.3 对 NVFP4 103/101/83（不开 MTP 持平） | 主线 |
| 08 | 08-gguf-mtp-draft.patch | GGUF 主模型开 MTP4 投机解码 | 解码 101.9→**203**（8K）/187（128K）/150（2×45K），约 2× | 主线 |
| 09 | 09-dense-fp16-main-only.patch | 仅主稠密投影转 FP16 | 与 01/02 同族实验 | 未并入 |
| 10 | 10-gguf-affine-blas-uncalibrated.patch | 未标定形状的稠密预填走 dequant+cuBLAS 快路 | 预填 +7–10%（5330/5262/5121/4970/4717 tok/s，达 NVFP4 87–96%）；解码无退化 | 主线 |
| 11 | （已删除） | 早期实验 | trace 无效 | 撤除 |
| 12 | 12-hc-fused-decode.patch | HyperConnection 解码投影融合（down+up 两个自定义内核，可进 CUDA graph） | HC 部分 3.0→2.63 ms/轮（净 −0.4ms）；每轮内核数 −273（−17%）；M=5 down13.1+up13.5=26.5µs、M=10 46.2µs | 主线 |
| 13 | 13-q6k-lm-head.patch | Q6_K lm_head 自写 GEMV+top1 融合（dp4a，q8_1 现场量化） | 目标头 M=5 top1 826→639µs、草稿 M=1 327→311µs，合计 −0.25ms/轮 | 主线（后被 24 部分替代） |
| 14 | 14-moe-route-fused.patch | MoE route 融进 w13/affine（O(S²) 共享内存排序） | 未能稳定胜出，回退 | 否决 |
| 15 | 15-dense-affine-gemv.patch | 稠密量化投影 M≤5 走自写 GEMV（bits8/5） | 微基准 Q5 N2048 1.38×、Q8 N2048 1.44× ref；trace 预期 ~4% | 主线 |
| 16 | （候选归档，未入 patches/） | Q8_0/Q5_K q8_1 激活量化 + `__dp4a` GEMM | 微基准 1.14–1.66×，但引擎实际仅省 0.35% 墙钟，且引入激活量化误差（chat 贪心漂移） | 否决归档 |
| 17 | 17-qsa-prep-int8.patch | QSA prep 融合（norm+MRoPE+INT8 cache write 一个内核） | QSA prep 0.268→**0.145 ms/步**（−45%） | 主线 |
| 18 | 18-gdn-verify-2step.patch | GDN verify replay 强制 TT=8 启用 2-step 路径 | GDN 0.663→**0.560 ms/步**（−15%） | 主线 |
| 19 | 19-router-select-plan.patch | router select+plan 融合内核 | select+route 0.531→**0.425 ms/步**（−20%） | 主线 |
| 20 | 20-lattice-skinny.patch | IQ3 lattice 直读 canonical bank，w13+SiLU 融合 MMA 内核（ext v0.19） | IQ3 解码 −2.52 ms/步（**−13%**） | IQ3 链 |
| 21 | 21-lattice-down.patch | IQ3 lattice down 单投影内核（type21 splitK=4） | 与 20 合计见上；down 单独仅 −0.085 | IQ3 链 |
| 22 | 22-lattice-prefill.patch | IQ3 预填 canonical 清除（lattice prefill macro-kernel，ext v0.20） | 8K 预填 profile 2.46→1.28s；full 冷预填 6226/6056/5846/5465（+19–27%，与 IQ4 持平） | IQ3 链 |
| 23 | 23-concurrency-m-gates.patch | 并发 decode 的 M 门槛重排（修复 M=5→10 后快路整体回退） | 两路稳态 22.07→**20.85 ms/步**（−5.6%） | 主线 |
| 24 | 24-q6k-hmma-lm-head.patch | Q6_K lm_head 换 HMMA 内核（Tensor Core，替代 13 的 dp4a 主路径） | 两路 20.85→**19.75 ms/步**；lm_head 2.58→2.02 ms/步；代价 +136MB/rank（KV −2.9%，util 提到 0.93） | 主线 |
| 25 | 25-hc-wmma-m16.patch | HC 融合核换 WMMA（M=2..16 全覆盖，split-K8+到达计数器归约；M=1 留 dp4a） | 两路 19.75→**18.44 ms/步**（与 26 合计 −6.6%）；单路 15.42→15.00；每步内核数 168,123→126,745 | 主线 |
| 26 | 26-affine-wmma-m16.patch | 稠密量化投影换原位解量化 WMMA GEMM（Npad=2048/4608、M≤16/≤5，吃 prepared 布局零额外显存） | 与 25 合计见上；q|k|v 单路 40.0→25.2µs | 主线（Npad=2048/4608 两档） |

## 合并里程碑（两路 2×45K 并发 decode 稳态内核时间）

| 阶段 | ms/步 | 相对变化 |
|---|---|---|
| 基线（05..19 时代，并发回退慢路） | 22.07 | — |
| + patch 23 | 20.85 | −5.6% |
| + patch 24（ext v0.22.0） | 19.75 | −5.3% |
| + patch 25/26（ext v0.23.0） | **18.44** | −6.6%；**累计 −16.4%** |

终态同机纯文本对照（2026-12-29，6 轮中位，tok/s）：

| 场景 | NVFP4（原厂引擎） | IQ4 + 全补丁 |
|---|---|---|
| 1×8K | 239.4 | 230.4 |
| 1×128K | 214.5 | **222.2** |
| 2×45K 单路 | 157.9 | **168.3** |
| 2×45K 聚合 | 255.4 | **269.2** |
| 两路稳态 | 18.87 ms/步 | **18.53 ms/步** |

即：GGUF IQ4_XS + 15 个补丁，在 150W 功耗墙下把两路并发 decode 追平并略超原厂 NVFP4。

## 已实测否决的方向（供后续 agent 避坑）

- M=5 融合快路分 tile 扩到 M=10：回退路径按 token 更便宜，任何「恢复快路」是在跟更好的实现比。
- HMMA 草稿 top1、Q8_0 原始布局直读、Q5_K 走 WMMA：均劣于现路径。
- dp4a 微基准 1.14–1.66× 但引擎收益仅 0.35%：微基准必须换算成引擎内命中次数与冷态带宽再看。
- 独立跑 10.1µs 的内核进引擎（SM 时钟 ~700MHz、150W）可能慢近一倍：基准要测持续态 + 引擎分片。
- quick 吞吐必须除以 MTP 接受长度再比；接受长度整轮波动是 ±15–25% 噪声的主要来源。
