#!/usr/bin/env python3
"""Benchmark 2K/200 high-concurrency case (2-die C=32, 4-die C=64): TTFT P99, TPOT P99, output tok/s."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import time
from pathlib import Path

import httpx
from transformers import AutoTokenizer


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def load_unique_prompts(corpus_dir: Path, tokenizer_path: str, n: int, prompt_len: int) -> list[list[int]]:
    tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    files = sorted(p for p in corpus_dir.rglob("*") if p.is_file() and p.stat().st_size > 100)
    pool: list[int] = []
    for f in files:
        try:
            txt = f.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        pool.extend(tok.encode(txt, add_special_tokens=False))
        if len(pool) >= (n + 4) * prompt_len:
            break
    while len(pool) < (n + 4) * prompt_len:
        pool.extend(pool[: prompt_len * 4])

    # Unique prefix per request so prefix cache hit = 0% (cold 2K prefill stress!)
    prompts = []
    stride = prompt_len
    for i in range(n):
        prefix = tok.encode(f"Request #{i:04d} independent benchmark slice:\n", add_special_tokens=False)
        body = pool[i * stride : i * stride + prompt_len - len(prefix)]
        ids = (prefix + body)[:prompt_len]
        prompts.append(ids)
    return prompts


async def send_one(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    prompt_ids: list[int],
    max_tokens: int,
) -> dict:
    payload = {
        "model": model,
        "prompt": prompt_ids,
        "max_tokens": max_tokens,
        "ignore_eos": True,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    t_first = None
    t_last = None
    out_toks = 0
    chunks = 0
    err = None
    try:
        async with client.stream(
            "POST",
            f"{base_url.rstrip('/')}/v1/completions",
            json=payload,
            timeout=httpx.Timeout(connect=30.0, read=600.0, write=30.0, pool=None),
        ) as resp:
            if resp.status_code != 200:
                err = f"HTTP {resp.status_code}: {(await resp.aread()).decode('utf-8', 'replace')[:200]}"
            else:
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    chunk = json.loads(data_str)
                    if chunk.get("usage"):
                        out_toks = int(chunk["usage"].get("completion_tokens") or out_toks)
                    choices = chunk.get("choices") or []
                    if choices and (choices[0].get("text") or choices[0].get("token_ids")):
                        now = time.perf_counter()
                        if t_first is None:
                            t_first = now
                        t_last = now
                        chunks += 1
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    t_end = time.perf_counter()
    if out_toks == 0:
        out_toks = chunks
    ttft_ms = ((t_first - t0) * 1000.0) if t_first is not None else 0.0
    decode_s = (t_last - t_first) if (t_first is not None and t_last is not None and t_last > t_first) else 0.0
    tpot_ms = (decode_s * 1000.0 / max(out_toks - 1, 1)) if out_toks > 1 else 0.0
    return {
        "err": err,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "e2e_s": t_end - t0,
        "out_tokens": out_toks,
        "t_first": t_first,
        "t_last": t_last,
    }


async def run_wave(base_url: str, model: str, prompts: list[list[int]], max_tokens: int) -> dict:
    limits = httpx.Limits(max_connections=len(prompts) + 16, max_keepalive_connections=len(prompts) + 16)
    async with httpx.AsyncClient(limits=limits) as client:
        t_wall0 = time.perf_counter()
        res = await asyncio.gather(
            *(send_one(client, base_url, model, p, max_tokens) for p in prompts)
        )
        wall_s = time.perf_counter() - t_wall0
    errs = [r["err"] for r in res if r["err"] is not None]
    ttfts = [r["ttft_ms"] for r in res if r["err"] is None]
    tpots = [r["tpot_ms"] for r in res if r["err"] is None]
    tot_out = sum(r["out_tokens"] for r in res if r["err"] is None)
    return {
        "concurrency": len(prompts),
        "errors": len(errs),
        "total_out_tokens": tot_out,
        "wall_s": round(wall_s, 4),
        "out_tok_s": round(tot_out / max(wall_s, 1e-6), 2),
        "ttft_p50_ms": round(pct(ttfts, 50), 2),
        "ttft_p90_ms": round(pct(ttfts, 90), 2),
        "ttft_p99_ms": round(pct(ttfts, 99), 2),
        "ttft_max_ms": round(max(ttfts), 2) if ttfts else 0.0,
        "tpot_mean_ms": round(statistics.mean(tpots), 3) if tpots else 0.0,
        "tpot_p50_ms": round(pct(tpots, 50), 3),
        "tpot_p90_ms": round(pct(tpots, 90), 3),
        "tpot_p99_ms": round(pct(tpots, 99), 3),
        "tpot_max_ms": round(max(tpots), 3) if tpots else 0.0,
    }


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8100")
    p.add_argument("--model", default="qwen3.8")
    p.add_argument("--tokenizer", default="/mnt/weight/Qwen3.8-27B-w8a8c8")
    p.add_argument("--corpus-path", default="/mnt/share_space/zhangshuai/my-complex-task/qwen/qwen27/env/corpus")
    p.add_argument("--concurrency", type=int, required=True)
    p.add_argument("--prompt-len", type=int, default=2048)
    p.add_argument("--out-len", type=int, default=200)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out-json", required=True)
    args = p.parse_args()

    # Warmup wave (1 wave discarded) + measured repeats with distinct prompts per wave (0% cache hit)
    all_prompts = load_unique_prompts(
        Path(args.corpus_path), args.tokenizer, args.concurrency * (args.repeats + 1), args.prompt_len
    )
    warm = await run_wave(args.base_url, args.model, all_prompts[: args.concurrency], args.out_len)
    print(f"[warmup] {warm}", flush=True)
    waves = []
    for r in range(args.repeats):
        chunk = all_prompts[(r + 1) * args.concurrency : (r + 2) * args.concurrency]
        w = await run_wave(args.base_url, args.model, chunk, args.out_len)
        waves.append(w)
        print(f"[wave {r+1}/{args.repeats}] {w}", flush=True)

    summary = {
        "prompt_len": args.prompt_len,
        "out_len": args.out_len,
        "concurrency": args.concurrency,
        "repeats": args.repeats,
        "waves": waves,
        "median": {
            "ttft_p50_ms": round(statistics.median(w["ttft_p50_ms"] for w in waves), 2),
            "ttft_p99_ms": round(statistics.median(w["ttft_p99_ms"] for w in waves), 2),
            "tpot_p50_ms": round(statistics.median(w["tpot_p50_ms"] for w in waves), 3),
            "tpot_p99_ms": round(statistics.median(w["tpot_p99_ms"] for w in waves), 3),
            "out_tok_s": round(statistics.median(w["out_tok_s"] for w in waves), 2),
            "errors": sum(w["errors"] for w in waves),
        },
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[summary]", json.dumps(summary["median"], indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
