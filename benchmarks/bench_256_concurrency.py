#!/usr/bin/env python3
"""Apples-to-apples 256-tok/req concurrency curve (matching tonyd2wild's 256-tok decode window)."""
import concurrent.futures, json, time, urllib.request

URL = "http://127.0.0.1:8100/v1/chat/completions"

def chat_one(b, i):
    body = json.dumps({
        "model": "mistral-5-nano",
        "messages": [{"role": "user", "content": f"Write a comprehensive technical deep dive #{b}-{i} covering GPU memory hierarchies, HBM/LPDDR5X bandwidth, Tensor Core warp tiling, KV cache paging, and speculative decoding. Write at least 500 words."}],
        "max_tokens": 256,
        "temperature": 0.2,
        "reasoning_effort": "off",
        "stream": False,
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read().decode())
    return data["usage"]["completion_tokens"]

out = []
for B in [1, 2, 4, 8, 16, 24, 32]:
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=B) as ex:
        cts = list(ex.map(lambda i: chat_one(B, i), range(B)))
    wall = time.perf_counter() - t0
    tot = sum(cts)
    agg = tot / wall
    print(f"  [256-tok B={B:2d}] wall={wall:5.2f}s | gen={tot:4d} (min={min(cts)}) | agg={agg:6.2f} tok/s | per_user={agg/B:5.2f} tok/s", flush=True)
    out.append({"B": B, "wall_s": round(wall, 3), "gen": tot, "min_gen": min(cts), "agg_tps": round(agg, 2), "per_user_tps": round(agg/B, 2)})
open("bench_256_concurrency_result.json", "w").write(json.dumps(out, indent=2))
