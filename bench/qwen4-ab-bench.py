#!/usr/bin/env python3
"""Qwen4 引擎 A/B 基准：改一个启动参数，前后各跑一遍，对比同一组数字。

复用同目录 qwen4-stress.py 的提示词生成与请求函数。四组测试：
  冷预填 8K/64K/128K/185K 单路、2×128K 并发（看 KV 池够不够、会不会抢占）
  缓存命中的解码 8K/128K 单路、45K 两路
  干扰：8K 上下文的 3072 token 解码进行中插入 128K 冷预填，看被拖慢多少
提示词带唯一编号，各配置之间不会互相命中缓存；--tag 换一个整数即换一批提示词。

用法: python3 qwen4-ab-bench.py --base http://127.0.0.1:8000 --key KEY --tag 1 --out ab.json
"""
import argparse
import asyncio
import importlib.util
import json
import os
import random
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("qwen4_stress", os.path.join(_HERE, "qwen4-stress.py"))
DECODE_REPS = 2  # 解码、干扰测试的重复轮数
_q = importlib.util.module_from_spec(_spec)
sys.modules["qwen4_stress"] = _q
_spec.loader.exec_module(_q)

async def interference(base, key, tag, timeout):
    rng = random.Random(tag * 1000 + 991)
    long_msgs = [{"role": "system", "content": _q.SYSTEM},
                 {"role": "user", "content": _q.make_prompt(random.Random(tag * 1000 + 992), int(8000 / _q.SENT_TOKENS), "LONG")}]
    await asyncio.to_thread(_q.one_request, base, key, long_msgs, 8, timeout)  # 预热进缓存
    await asyncio.sleep(6)
    long_msgs += [{"role": "assistant", "content": "好的。"}, {"role": "user", "content": "把上面的记录逐条改写成操作步骤，尽量长。"}]
    pre = [{"role": "system", "content": _q.SYSTEM},
           {"role": "user", "content": _q.make_prompt(rng, int(128000 / _q.SENT_TOKENS), "INTR-" + str(tag))}]
    t0 = time.time()
    long_task = asyncio.create_task(asyncio.to_thread(_q.one_request, base, key, long_msgs, 3072, timeout))
    await asyncio.sleep(3)
    pre_task = asyncio.create_task(asyncio.to_thread(_q.one_request, base, key, pre, 64, timeout))
    lr, pr = await long_task, await pre_task
    return {"长解码t/s": lr["out_tok"] / lr["decode"] if lr.get("decode") else 0, "长解码命中": lr.get("cache_read"),
            "预填t/s": (pr["in_tok"] - pr["cache_read"]) / pr["prefill"] if pr.get("prefill") else 0,
            "错误": [r.get("error") for r in (lr, pr) if r.get("error")]}

async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--key", required=True)
    ap.add_argument("--tag", type=int, required=True, help="换一批提示词的编号，每个配置用不同的值")
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=float, default=1200)
    ap.add_argument("--quick", action="store_true", help="只跑解码项，用于只影响解码的改动")
    ap.add_argument("--reps", type=int, default=DECODE_REPS, help="解码、干扰项的重复轮数（单轮噪声大，比较小的差异用 4 以上）")
    a = ap.parse_args()
    out = {"tag": a.tag, "cold": [], "decode": [], "errors": []}
    cells = [] if a.quick else [("cold", 1, 8, 256), ("cold", 1, 64, 256), ("cold", 1, 128, 256), ("cold", 1, 185, 256), ("cold", 2, 128, 256)]
    cells += [("decode", 1, 8, 512), ("decode", 1, 128, 512), ("decode", 2, 45, 512)] * a.reps
    for i, (mode, conc, k, n) in enumerate(cells):
        cell = await (_q.run_cell if mode == "cold" else _q.run_decode_cell)(a.base, a.key, conc, k, n, a.tag * 100 + i, a.timeout)
        s, errs = (_q.summarize if mode == "cold" else _q.summarize_decode)(cell)
        if mode == "cold":
            pf = sum(r["prefill"] for r in cell["results"] if r.get("prefill"))
            s["预填t/s"] = s["实算合计"] / pf if pf else 0
        out[mode].append(s); out["errors"] += errs
        print(f"{mode:6s} {conc}x{k}K  " + json.dumps(s, ensure_ascii=False), flush=True)
        await asyncio.sleep(6)
    # 解码与干扰项单次采样噪声大，各跑 DECODE_REPS 轮，结果里按轮分列，比较时取中位数
    out["interference"] = []
    for r in range(0 if a.quick else a.reps):
        it = await interference(a.base, a.key, a.tag * 10 + r, a.timeout)
        out["errors"] += it.pop("错误"); out["interference"].append(it)
        print("干扰   " + json.dumps(it, ensure_ascii=False), flush=True)
    json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)

asyncio.run(main())
