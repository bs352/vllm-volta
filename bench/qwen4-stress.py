#!/usr/bin/env python3
"""Qwen4 引擎压测：并发数 × 上下文档位，直连 vLLM（OpenAI 路由）。

每个请求的提示词由技术句子随机排列而成、开头带唯一编号，保证互相之间没有可命中的公共前缀；
提示词中部埋一个访问口令，用来顺手检查长上下文下的召回。
输出长度用 min_tokens 钉死，保证各档位的生成阶段可比。

用法:
  python3 qwen4-stress.py --base http://127.0.0.1:8000 --key KEY \
      --runs 1:8 2:8 4:44 --out result.json
  档位写法 "并发:千token"，如 4:44 = 4 路并发、每路约 44K 输入。
"""
import argparse
import asyncio
import json
import random
import statistics
import time
import urllib.error
import urllib.request
import uuid

MODEL = "Qwen4-35B-A3B"
SENT_TOKENS = 24.5 # 单句平均 token 数，用 1:8 档位实测校准
SYSTEM = "你是一名技术文档助手，回答要准确、具体。"

SUBJ = ["路由表", "显存预算", "前缀缓存", "KV 缓存池", "张量并行", "流水线并行", "PCIe 链路", "NVLink 链路",
        "供电模块", "散热风扇", "文件系统", "日志轮转", "时间同步", "备份策略", "镜像仓库", "包管理器",
        "虚拟内存", "交换分区", "中断亲和性", "设备树覆盖层", "内核模块", "驱动版本", "固件设置", "管理交换机",
        "DNS 解析", "证书续期", "反向代理", "对象存储", "块存储", "消息队列"]
PRED = ["需要在重启后重新校验", "依赖上一步的协商结果", "受限于最慢的那个环节", "会随并发数非线性变化",
        "在低温环境下表现更稳定", "应当留出两成以上的余量", "不适合用平均值来描述", "在首次运行时有明显的预热",
        "会因固件差异而行为不一致", "必须在变更前做好快照", "只在高负载下才会暴露问题", "与相邻组件的版本强相关",
        "在长会话中会缓慢累积", "需要单独划分故障域", "可以用只读探针来观察", "不应与其他任务共享同一把锁",
        "在跨版本升级时容易出错", "最好由同一个进程统一管理", "对电源质量比较敏感", "在断网时会退回到本地缓存"]
TAIL = ["这一点在压测里体现得最明显。", "排查时建议先看链路层。", "否则会出现难以复现的超时。",
        "文档里往往没有写清楚。", "可以用一组对照实验来确认。", "实际部署时要按最差情况估算。",
        "很多偶发故障都源于此。", "复核的时候别漏掉这一项。", "把它记录下来能省下不少时间。",
        "调整之后要重新跑一遍基准。", "小规模环境下通常不会触发。", "维护窗口里可以顺手处理。",
        "这是历史遗留的设计取舍。", "新版本已经改进了一部分。", "建议写进运维手册的检查清单。"]
EXT = ["评审组认为优先级不高。", "去年的演练中没有覆盖到。", "值班同学反馈过两次。", "厂商建议升级到最新的修订版。",
       "在测试环境里可以稳定重现。", "相关工单还处于打开状态。", "需要和存储团队一起确认。", "影响到大约三台机器。",
       "初步判断与温度有关。", "下周例会上再讨论一次。", "已经有现成的脚本能查。", "只在工作时间段出现。",
       "上游也有同样的报告。", "和上个月的变更时间点吻合。", "回滚之后现象消失。", "建议加一层告警。",
       "当时没有留存现场。", "更换线材之后有所缓解。", "文档需要同步更新。", "负责人下个季度会交接。",
       "预算还没批下来。", "必须在停机窗口里做。", "对老版本不适用。", "暂时用限流来规避。"]


def make_prompt(rng: random.Random, n_sentences: int, code: str) -> str:
    # 组合数 = 30×20×15×24 = 21.6 万句，单句约 22 token，足够拼出 190K
    combos = [(s, p, t, e) for s in SUBJ for p in PRED for t in TAIL for e in EXT]
    assert n_sentences <= len(combos), "句子库不够长"
    picked = rng.sample(combos, n_sentences)
    body = [f"{s}{p}，{t}{e}" for s, p, t, e in picked]
    half = len(body) // 2
    needle = f"【重要】本次交接的访问口令是 {code}，后续所有操作都需要用到它，请务必记住。"
    doc_no = uuid.UUID(int=rng.getrandbits(128)).hex[:12]
    text = (f"文档编号 {doc_no}。以下是某集群运维评审会的记录要点。\n\n"
            + "\n".join(body[:half]) + f"\n\n{needle}\n\n" + "\n".join(body[half:])
            + "\n\n请先单独一行原样写出上文提到的访问口令，然后分点总结这份记录的主要内容。")
    return text


def post(url, headers, payload, timeout):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def one_request(base, key, messages, out_tokens, timeout, force_len=True, keep_text=False):
    headers = {"content-type": "application/json", "authorization": f"Bearer {key}"}
    payload = {"model": MODEL, "messages": messages, "max_tokens": out_tokens,
               "temperature": 0.7, "top_p": 0.9, "seed": 42}
    if force_len:
        payload["min_tokens"] = out_tokens
    t0 = time.time()
    try:
        d = post(f"{base}/v1/chat/completions", headers, payload, timeout)
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.read()[:200].decode(errors='replace')}", "wall": time.time() - t0}
    except Exception as e:  # 超时等
        return {"error": repr(e)[:200], "wall": time.time() - t0}
    u = d["usage"]
    tm = u.get("timings") or {}
    text = d["choices"][0]["message"].get("content") or ""
    return {"wall": time.time() - t0, "in_tok": u["prompt_tokens"], "out_tok": u["completion_tokens"],
            "cache_read": u.get("cached_tokens") or (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0, "ttft": tm.get("ttft_s"), "queue": tm.get("queue_s"),
            "prefill": tm.get("prefill_s"), "decode": tm.get("decode_s"), "finish": d["choices"][0]["finish_reason"],
            "t_first": t0 + (tm.get("ttft_s") or 0), "t_end": t0 + (time.time() - t0), "t_start": t0,
            "text": text if keep_text else ""}


async def run_cell(base, key, conc, k_tokens, out_tokens, cell_idx, timeout):
    codes = []
    prompts = []
    for i in range(conc):
        rng = random.Random(cell_idx * 1000 + i)
        code = "-".join("".join(rng.choice("ABCDEFGHJKMNPQRSTUVWXYZ23456789") for _ in range(4)) for _ in range(2))
        codes.append(code)
        prompts.append(make_prompt(rng, int(k_tokens * 1000 / SENT_TOKENS), code))
    t_start = time.time()
    msgs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}] for p in prompts]
    results = await asyncio.gather(*(asyncio.to_thread(one_request, base, key, m, out_tokens, timeout) for m in msgs))
    return {"mode": "cold", "conc": conc, "target_k": k_tokens, "out_tokens": out_tokens, "start": t_start,
            "end": time.time(), "results": list(results)}


FOLLOW_UP = "接着上面的记录：先单独一行原样写出上文提到的访问口令，然后写一份约 400 字的交接说明。"


async def run_decode_cell(base, key, conc, k_tokens, out_tokens, cell_idx, timeout, warm_tokens=64):
    """并发解码：先用长提示词把 N 路各自的上下文预热进缓存，再让它们同时续轮（命中缓存、几乎不预填）。"""
    msgs, codes = [], []
    for i in range(conc):
        rng = random.Random(cell_idx * 1000 + i)
        code = "-".join("".join(rng.choice("ABCDEFGHJKMNPQRSTUVWXYZ23456789") for _ in range(4)) for _ in range(2))
        codes.append(code)
        msgs.append([{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": make_prompt(rng, int(k_tokens * 1000 / SENT_TOKENS), code)}])
    t_start = time.time()
    warm = await asyncio.gather(*(asyncio.to_thread(one_request, base, key, m, warm_tokens, timeout, False, True)
                                  for m in msgs))
    await asyncio.sleep(6)  # 等 KV 异步落盘完成
    cont = [m + [{"role": "assistant", "content": w.get("text") or ""}, {"role": "user", "content": FOLLOW_UP}]
            for m, w in zip(msgs, warm)]
    results = await asyncio.gather(*(asyncio.to_thread(one_request, base, key, m, out_tokens, timeout, True, True)
                                     for m in cont))
    for r, code in zip(results, codes):
        r["needle"] = code in (r.get("text") or "")
    return {"mode": "decode", "conc": conc, "target_k": k_tokens, "out_tokens": out_tokens, "start": t_start,
            "end": time.time(), "warm": list(warm), "results": list(results)}


def summarize_decode(cell):
    rs = cell["results"]
    ok = [r for r in rs if not r.get("error")]
    errs = [r for r in rs if r.get("error")]
    span = max(r["t_end"] for r in ok) - min(r["t_first"] for r in ok) if ok else 0
    return {"并发": cell["conc"], "目标": f"{cell['target_k']}K", "失败": len(errs),
            "输入中位": int(statistics.median(r["in_tok"] for r in ok)) if ok else 0,
            "缓存命中": statistics.median(r["cache_read"] / r["in_tok"] for r in ok) if ok else 0,
            "TTFT最大": max(r["ttft"] for r in ok) if ok else 0,
            "单路生成中位": statistics.median(r["out_tok"] / r["decode"] for r in ok if r["decode"]) if ok else 0,
            "单路生成最低": min(r["out_tok"] / r["decode"] for r in ok if r["decode"]) if ok else 0,
            "聚合并发生成": sum(r["out_tok"] for r in ok) / span if span > 0 else 0,
            "口令命中": sum(1 for r in ok if r.get("needle")), "总耗时": max(r["wall"] for r in rs) if rs else 0}, errs


def summarize(cell):
    rs = cell["results"]
    ok = [r for r in rs if not r.get("error")]
    errs = [r for r in rs if r.get("error")]
    wall = max(r["wall"] for r in rs) if rs else 0
    s = {"并发": cell["conc"], "目标": f"{cell['target_k']}K", "请求数": len(rs), "失败": len(errs),
         "实际输入中位": int(statistics.median(r["in_tok"] for r in ok)) if ok else 0,
         "实算合计": sum(r["in_tok"] - r["cache_read"] for r in ok),
         "TTFT中位": statistics.median(r["ttft"] for r in ok) if ok else 0,
         "TTFT最大": max(r["ttft"] for r in ok) if ok else 0,
         "排队最大": max(r["queue"] or 0 for r in ok) if ok else 0,
         "单路生成中位": statistics.median(r["out_tok"] / r["decode"] for r in ok if r["decode"]) if ok else 0,
         "聚合并发生成": sum(r["out_tok"] for r in ok) / sum(r["decode"] for r in ok) if ok and sum(r["decode"] for r in ok) else 0,
         "总耗时": wall}
    return s, errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="并发:千token，如 2:32")
    ap.add_argument("--out-tokens", type=int, default=256)
    ap.add_argument("--cooldown", type=float, default=8, help="相邻两次压测之间的间隔秒数")
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["cold", "decode"], default="cold",
                    help="cold=各路同时冷启动；decode=先预热再同时续轮，测纯并发解码")
    a = ap.parse_args()

    cells = []
    for idx, spec in enumerate(a.runs):
        conc, k = spec.split(":")
        if a.mode == "decode":
            cell = asyncio.run(run_decode_cell(a.base, a.key, int(conc), int(k), a.out_tokens, idx + 1, a.timeout))
            s, errs = summarize_decode(cell)
            print(f"[{idx + 1}/{len(a.runs)}] 续轮 并发{s['并发']} @{s['目标']} | 输入中位 {s['输入中位']} | "
                  f"缓存命中 {s['缓存命中']*100:.0f}% | TTFT 最大 {s['TTFT最大']:.2f}s | "
                  f"单路生成 中位 {s['单路生成中位']:.0f} 最低 {s['单路生成最低']:.0f} t/s | "
                  f"聚合 {s['聚合并发生成']:.0f} t/s | 口令 {s['口令命中']}/{s['并发']}"
                  + (f" | 失败 {len(errs)}: {errs[0]['error']}" if errs else ""), flush=True)
        else:
            cell = asyncio.run(run_cell(a.base, a.key, int(conc), int(k), a.out_tokens, idx + 1, a.timeout))
            s, errs = summarize(cell)
            print(f"[{idx + 1}/{len(a.runs)}] 冷启 并发{s['并发']} @{s['目标']} | 输入中位 {s['实际输入中位']} | "
                  f"TTFT 中位 {s['TTFT中位']:.2f}s 最大 {s['TTFT最大']:.2f}s | 单路生成 {s['单路生成中位']:.0f} t/s | "
                  f"聚合 {s['聚合并发生成']:.0f} t/s | 用时 {s['总耗时']:.1f}s"
                  + (f" | 失败 {len(errs)}: {errs[0]['error']}" if errs else ""), flush=True)
        cells.append(cell)
        if idx + 1 < len(a.runs):
            time.sleep(a.cooldown)
    json.dump(cells, open(a.out, "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
