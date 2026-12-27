# muse-tests

Muse SM70 扩展的正确性与独立基准脚本，需要在空闲的 SM70 GPU 上、用与引擎匹配的 runtime python（`torch.ops.load_library` 加载 `muse_sm70*.so`）运行。

```bash
PY=...   # 例：sudo env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
         #     PYTHONPATH=$RUNTIME/lib/python3.12/site-packages $RUNTIME/bin/python
SO=/path/to/muse_sm70*.so

$PY test_muse_decode_attn.py --so $SO --check --tc   # SIMT part16/32/64 + TC 正确性
$PY test_muse_decode_attn.py --so $SO --bench --tc --seqs 8192,131072
$PY test_muse_prefill_attn.py --so $SO --check       # 预填因果/滑窗正确性
$PY test_muse_prefill_attn.py --so $SO --bench --qlen 2048 --seqs 8192,131072
$PY test_muse_qpn2_gemm.py --so $SO --parity         # 与原生 QPN2 逐位一致
$PY test_muse_qpn2_gemm.py --so $SO --sweep          # SplitK/NAcc/Prefetch 扫描
$PY test_muse_qkv_gate.py --so $SO
$PY test_muse_mlp_gate_up.py --so $SO
```

注意：运行独立测试时最好先停止占用 GPU 的 vLLM 服务（16G 卡显存会被服务占满），并让 GPU 升频后对比延迟。
