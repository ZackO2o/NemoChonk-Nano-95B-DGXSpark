#!/usr/bin/env python3
"""REXL3-Grade Exactness & Production Qualification Gate for NemoChonk-Nano-95B on DGX Spark GB10.

Gates:
  1. Cached == Cold (32K & 128K Radix+GDP checkpoint prefix cache exact byte parity)
  2. 5-Depth 128K Needle-in-a-Haystack (10%, 30%, 50%, 70%, 90% depth)
  3. High-Concurrency Decode Scaling (B = 1, 4, 8, 16, 24, 32)
  4. UMA MemAvailable Floor & SwapUsed == 0 telemetry across entire run
  (Offline gates Drafted==Serial and Chunked==Whole are run separately via CLI when server is idle or via --offline-only.)
"""
import argparse
import concurrent.futures
import json
import os
import random
import threading
import time
import urllib.request

URL = "http://127.0.0.1:8100/v1/chat/completions"
MODEL = "mistral-5-nano"

def read_meminfo():
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            info[k.strip()] = int(v.strip().split()[0])  # kB
    avail_gb = info.get("MemAvailable", 0) / (1024 * 1024)
    swap_used_mb = (info.get("SwapTotal", 0) - info.get("SwapFree", 0)) / 1024.0
    return avail_gb, swap_used_mb

class MemMonitor:
    def __init__(self):
        self.min_avail_gb = 999.0
        self.max_swap_mb = 0.0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._t.start()

    def stop(self):
        self._stop.set()
        self._t.join(timeout=2.0)

    def _run(self):
        while not self._stop.is_set():
            av, sw = read_meminfo()
            if av < self.min_avail_gb:
                self.min_avail_gb = av
            if sw > self.max_swap_mb:
                self.max_swap_mb = sw
            time.sleep(0.5)

def chat(messages, max_tokens=64, temperature=0.0, reasoning_effort="off", timeout=600):
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "stream": False,
        "reasoning_effort": reasoning_effort,
    }
    req = urllib.request.Request(
        URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    dt = time.perf_counter() - t0
    data = json.loads(raw)
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    usage = data.get("usage", {})
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    return {
        "content": content,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "cached_tokens": cached,
        "elapsed": dt,
    }

def build_haystack(target_tokens: int, seed: int, needle_text: str | None = None, depth: float = 0.5) -> str:
    rng = random.Random(seed)
    words = [
        "telemetry", "architecture", "memory", "bandwidth", "kernel", "scheduler",
        "protocol", "pipeline", "throughput", "latency", "quantization", "tensor",
        "blackwell", "coherent", "cache", "checkpoint", "vector", "matrix",
        "inference", "decoder", "attention", "routing", "expert", "sparse",
        "dispatch", "stream", "buffer", "register", "warp", "cluster",
        "deterministic", "verification", "benchmark", "precision", "scalar", "fusion",
    ]
    # ~1.35 tokens per word+space; build paragraph blocks of ~120 tokens each.
    n_blocks = max(10, target_tokens // 110)
    insert_at = max(0, min(n_blocks - 1, int(n_blocks * depth)))
    blocks = []
    for i in range(n_blocks):
        if needle_text is not None and i == insert_at:
            blocks.append(f"\n[CRITICAL RECORD #{i}]: {needle_text}\n")
        sent = " ".join(rng.choices(words, k=80))
        blocks.append(f"Log entry {seed}-{i:05d}: {sent}.")
    return "\n".join(blocks)

def run_gate_cached_vs_cold():
    print("\n================ GATE 3: CACHED == COLD (32K & 128K) ================")
    results = []
    for label, approx_toks, seed in [("32K", 31000, 9101), ("128K", 124000, 9202)]:
        key = f"ALPHA-{seed}-OMEGA-7742"
        doc = build_haystack(approx_toks, seed, f"The verification checksum for archive {seed} is {key}.", depth=0.45)
        msgs = [
            {"role": "system", "content": "You are a precise factual assistant. Answer concisely in one sentence."},
            {"role": "user", "content": doc + f"\n\nQuestion: What is the exact verification checksum for archive {seed}? Reply with ONLY the checksum."},
        ]
        r_cold = chat(msgs, max_tokens=48, temperature=0.0)
        r_warm = chat(msgs, max_tokens=48, temperature=0.0)
        exact = (r_cold["content"] == r_warm["content"])
        has_key = (key in r_cold["content"]) and (key in r_warm["content"])
        warm_hit = r_warm["cached_tokens"] > int(r_cold["prompt_tokens"] * 0.90)
        ok = exact and has_key and warm_hit
        print(
            f"[{label}] prompt={r_cold['prompt_tokens']} tok | "
            f"cold={r_cold['elapsed']:.2f}s (cached={r_cold['cached_tokens']}) | "
            f"warm={r_warm['elapsed']:.3f}s (cached={r_warm['cached_tokens']}) | "
            f"byte_exact={exact} key_ok={has_key} -> {'PASS' if ok else 'FAIL'}"
        )
        if not exact:
            print(f"   COLD: {r_cold['content']!r}\n   WARM: {r_warm['content']!r}")
        results.append({
            "label": label, "prompt_tokens": r_cold["prompt_tokens"],
            "cold_s": r_cold["elapsed"], "warm_s": r_warm["elapsed"],
            "warm_cached": r_warm["cached_tokens"], "byte_exact": exact,
            "key_ok": has_key, "pass": ok,
        })
    return results

def run_gate_niah_128k():
    print("\n================ GATE 4: 5-DEPTH 128K NEEDLE-IN-A-HAYSTACK ================")
    depths = [0.10, 0.30, 0.50, 0.70, 0.90]
    results = []
    for idx, d in enumerate(depths):
        seed = 5100 + idx * 17
        secret = f"SPARK-GB10-KEY-{int(d*100):02d}-{seed}"
        doc = build_haystack(124000, seed, f"The classified override token at sector {idx+1} is {secret}.", depth=d)
        msgs = [
            {"role": "system", "content": "Extract the exact requested token verbatim."},
            {"role": "user", "content": doc + f"\n\nWhat is the exact classified override token at sector {idx+1}? Reply with ONLY the token."},
        ]
        r = chat(msgs, max_tokens=48, temperature=0.0)
        ok = secret in r["content"]
        pp_tps = r["prompt_tokens"] / max(r["elapsed"], 1e-6)
        print(
            f"[Depth {int(d*100):2d}%] prompt={r['prompt_tokens']} tok | elapsed={r['elapsed']:.2f}s (~{pp_tps:.0f} eff tok/s) | "
            f"got={r['content'].strip()!r} -> {'PASS' if ok else 'FAIL'}"
        )
        results.append({
            "depth": d, "prompt_tokens": r["prompt_tokens"], "elapsed_s": r["elapsed"],
            "expected": secret, "got": r["content"].strip(), "pass": ok,
        })
    return results

def run_concurrency_scaling():
    print("\n================ GATE 5: CONCURRENCY DECODE SCALING (B=1..32) ================")
    results = []
    for B in [1, 4, 8, 16, 24, 32]:
        prompts = [
            [{"role": "user", "content": f"Write a detailed technical explanation #{B}-{i} of how modern GPU memory hierarchies work across registers, shared memory, L2 cache, and unified DRAM. Be thorough."}]
            for i in range(B)
        ]
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=B) as ex:
            futs = [ex.submit(chat, p, 128, 0.2, "off", 300) for p in prompts]
            outs = [f.result() for f in futs]
        wall = time.perf_counter() - t0
        tot_gen = sum(o["completion_tokens"] for o in outs)
        agg_tps = tot_gen / wall
        per_req = agg_tps / B
        print(f"[B={B:2d}] wall={wall:5.2f}s | total_gen={tot_gen:4d} tok | agg={agg_tps:6.2f} tok/s | per_user={per_req:5.2f} tok/s")
        results.append({
            "batch": B, "wall_s": wall, "total_gen": tot_gen,
            "agg_tps": agg_tps, "per_user_tps": per_req,
        })
    return results

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bench_exactness_result.json")
    ap.add_argument("--skip-niah", action="store_true")
    args = ap.parse_args()

    mon = MemMonitor()
    mon.start()
    summary = {}
    try:
        summary["cached_vs_cold"] = run_gate_cached_vs_cold()
        if not args.skip_niah:
            summary["niah_128k"] = run_gate_niah_128k()
        summary["concurrency_scaling"] = run_concurrency_scaling()
    finally:
        mon.stop()

    av_now, sw_now = read_meminfo()
    summary["uma_telemetry"] = {
        "min_mem_available_gb": round(mon.min_avail_gb, 2),
        "end_mem_available_gb": round(av_now, 2),
        "max_swap_used_mb": round(mon.max_swap_mb, 2),
        "swap_zero_pass": (mon.max_swap_mb < 1.0),
    }
    print(
        f"\n[UMA TELEMETRY] min_MemAvailable={mon.min_avail_gb:.2f} GiB | "
        f"end_MemAvailable={av_now:.2f} GiB | max_SwapUsed={mon.max_swap_mb:.2f} MiB -> "
        f"{'PASS' if mon.max_swap_mb < 1.0 else 'FAIL'}"
    )
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved report -> {args.out}")

if __name__ == "__main__":
    main()
