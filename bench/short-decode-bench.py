#!/usr/bin/env python3
"""短输出 decode 口径对照（配置无关，OpenAI 路由）。

口径：短上下文 + 固定 128 token 输出（min_tokens=max_tokens=128，temperature 0.7,
top_p 0.9, seed 42），先发 1 次预热（不计分），再连续 3 轮，每轮记录
usage.completion_tokens / usage.timings.decode_s，取 3 轮中位数。

两个负载（都为短输出 128 token）：
  - list128: 666-token 短文档，要求「分三点总结」——短答/列表型（对应 12-12 短答）
  - code128: 77-token 提示，要求写一个 Python 回文函数——代码型

用法：
  python3 short-decode-bench.py --base http://127.0.0.1:8000 --key "$QWEN4_API_KEY" --out short.json
"""
import argparse
import json
import os
import statistics
import time
import urllib.request

MODEL = "Qwen4-35B-A3B"
SYSTEM = "你是一名技术文档助手，回答要准确、具体。"

DOC = (
    "文档编号 test-01。以下是某集群运维评审会的记录要点。\n\n"
    + "\n".join([
        "路由表需要在重启后重新校验，这一点在压测里体现得最明显。",
        "显存预算依赖上一步的协商结果，排查时建议先看链路层。",
        "前缀缓存受限于最慢的那个环节，否则会出现难以复现的超时。",
        "KV 缓存池会随并发数非线性变化，文档里往往没有写清楚。",
        "张量并行在低温环境下表现更稳定，可以用一组对照实验来确认。",
        "流水线并行应当留出两成以上的余量，实际部署时要按最差情况估算。",
        "PCIe 链路不适合用平均值来描述，很多偶发故障都源于此。",
        "NVLink 链路在首次运行时有明显的预热，复核的时候别漏掉这一项。",
    ]) * 4
    + "\n\n请分三点总结这份记录的主要内容。"
)
CODE = ("请用 Python 写一个函数 is_palindrome(s: str) -> bool，"
        "判断字符串是否为回文（忽略大小写和非字母数字字符）。只输出代码，不要解释。")

# name -> (prompt, out_tokens)
CASES = {
    "list128": (DOC, 128),
    "code128": (CODE, 128),
    "list256": (DOC, 256),
    "code256": (CODE, 256),
}


def ask(base, key, prompt, max_tokens, min_tokens=None, timeout=300):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    payload = {"model": MODEL, "messages": msgs, "max_tokens": max_tokens,
               "temperature": 0.7, "top_p": 0.9, "seed": 42}
    if min_tokens is not None:
        payload["min_tokens"] = min_tokens
    req = urllib.request.Request(
        base + "/v1/chat/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    t0 = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=timeout))
    dt = time.time() - t0
    u = d["usage"]
    tm = u.get("timings") or {}
    out = u["completion_tokens"]
    dec_s = tm.get("decode_s") or 0.0
    msg = d["choices"][0]["message"]
    return {"out_tokens": out, "prompt_tokens": u.get("prompt_tokens"),
            "cached_tokens": u.get("prompt_cache_hit_tokens", 0),
            "prefill_s": tm.get("prefill_s"), "decode_s": dec_s,
            "ttft_s": tm.get("ttft_s"), "wall_s": dt,
            "tok_s": out / dec_s if dec_s else 0.0,
            "finish_reason": d["choices"][0].get("finish_reason"),
            "reasoning_chars": len(msg.get("reasoning") or msg.get("reasoning_content") or ""),
            "text_head": (msg.get("content") or "")[:40].replace("\n", " ")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--key", default=os.environ.get("QWEN4_API_KEY"),
                    help="API key (default: $QWEN4_API_KEY)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--cases", default="list128,code128,list256,code256")
    ap.add_argument("--cooldown", type=float, default=2.0)
    a = ap.parse_args()
    if not a.key:
        ap.error("--key or QWEN4_API_KEY is required")
    res = {"base": a.base, "rounds": a.rounds, "temperature": 0.7, "top_p": 0.9,
           "seed": 42, "cases": {}}
    for name in a.cases.split(","):
        prompt, out_tokens = CASES[name]
        warm = ask(a.base, a.key, prompt, 64)  # 预热（不计分；64 token 避免等待太久）
        runs = []
        for r in range(a.rounds):
            time.sleep(a.cooldown)
            v = ask(a.base, a.key, prompt, out_tokens, min_tokens=out_tokens)
            runs.append(v)
            print("%s run%d: out=%d decode_s=%.3f tok/s=%.1f prompt=%d cached=%d prefill_s=%.3f reasoning=%d head=%r" % (
                name, r + 1, v["out_tokens"], v["decode_s"], v["tok_s"],
                v["prompt_tokens"], v["cached_tokens"], v["prefill_s"] or 0,
                v["reasoning_chars"], v["text_head"][:24]), flush=True)
        vals = [v["tok_s"] for v in runs if v["tok_s"] > 0]
        med = statistics.median(vals) if vals else 0
        mean = statistics.mean(vals) if vals else 0
        res["cases"][name] = {"out_tokens": out_tokens, "runs": runs,
                              "raw_tok_s": [round(x, 1) for x in vals],
                              "median_tok_s": round(med, 1), "mean_tok_s": round(mean, 1)}
        print("%s MEDIAN %.1f tok/s  raw=%s  warm_out=%d" % (
            name, med, [round(x, 1) for x in vals], warm["out_tokens"]), flush=True)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
