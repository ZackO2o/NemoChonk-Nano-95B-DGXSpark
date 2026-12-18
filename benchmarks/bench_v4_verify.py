#!/usr/bin/env python3
"""Verification Benchmark (http://127.0.0.1:8100):
  1. Patch 20 Dense CUDA Graph Buckets: B = 1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32
  2. Patch 21 TP=1 HeadTiles Structured JSON Schema decode speed
  3. Patch 22 Confidence-Scheduled MTP (TH=0.20): 1x EN Prose & 1x ZH Prose (temp=1.0)
  4. UMA MemAvailable Floor & SwapUsed == 0 telemetry
"""
import concurrent.futures
import json
import threading
import time
import urllib.request

URL = "http://127.0.0.1:8100/v1/chat/completions"
MODEL = "mistral-5-nano"

def read_mem():
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            info[k.strip()] = int(v.strip().split()[0])
    return info.get("MemAvailable", 0) / (1024 * 1024), (info.get("SwapTotal", 0) - info.get("SwapFree", 0)) / 1024.0

class MemMon:
    def __init__(self):
        self.min_av = 999.0
        self.max_sw = 0.0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
    def start(self): self._t.start()
    def stop(self): self._stop.set(); self._t.join(timeout=2)
    def _run(self):
        while not self._stop.is_set():
            av, sw = read_mem()
            self.min_av = min(self.min_av, av)
            self.max_sw = max(self.max_sw, sw)
            time.sleep(0.5)

def chat(messages, max_tokens=128, temperature=0.2, extra=None):
    body = {
        "model": MODEL, "messages": messages, "max_tokens": max_tokens,
        "temperature": temperature, "stream": False, "reasoning_effort": "off",
    }
    if extra: body.update(extra)
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read().decode())
    dt = time.perf_counter() - t0
    u = data.get("usage", {})
    c = data["choices"][0]["message"].get("content") or ""
    return {"content": c, "gen": u.get("completion_tokens", 0), "prompt": u.get("prompt_tokens", 0), "dt": dt}

def main():
    mon = MemMon()
    mon.start()
    rep = {}
    try:
        print("=== 1. PATCH 20: DENSE CUDA GRAPH BUCKETS (B = 1..32, 128 tok/req) ===")
        buckets = []
        for B in [1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32]:
            prompts = [
                [{"role": "user", "content": f"Write a detailed technical explanation #{B}-{i} of how modern GPU memory hierarchies work across registers, shared memory, L2 cache, and unified DRAM. Be thorough."}]
                for i in range(B)
            ]
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=B) as ex:
                outs = [f.result() for f in [ex.submit(chat, p, 128, 0.2) for p in prompts]]
            wall = time.perf_counter() - t0
            tot = sum(o["gen"] for o in outs)
            agg = tot / wall
            print(f"  [B={B:2d}] wall={wall:5.2f}s | gen={tot:4d} tok | agg={agg:6.2f} tok/s | per_user={agg/B:5.2f} tok/s")
            buckets.append({"B": B, "wall_s": round(wall, 3), "gen": tot, "agg_tps": round(agg, 2), "per_user_tps": round(agg/B, 2)})
        rep["dense_buckets"] = buckets

        print("\n=== 2. PATCH 21: TP=1 HEADTILES JSON SCHEMA CONSTRAINED DECODE ===")
        schema = {
            "type": "json_schema",
            "json_schema": {
                "name": "gpu_report",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "gpu": {"type": "string"},
                        "sm_arch": {"type": "string"},
                        "bandwidth_gbps": {"type": "integer"},
                        "kernels": {"type": "array", "items": {"type": "string"}},
                        "healthy": {"type": "boolean"},
                    },
                    "required": ["gpu", "sm_arch", "bandwidth_gbps", "kernels", "healthy"],
                    "additionalProperties": False,
                },
            },
        }
        js_runs = []
        for i in range(5):
            r = chat(
                [{"role": "user", "content": f"Return a JSON report #{i} for NVIDIA GB10 sm_121a with 273 GB/s bandwidth, 4 kernels (gdp, dsa, mxfp8, moe), healthy=true."}],
                max_tokens=128, temperature=0.0, extra={"response_format": schema},
            )
            obj = json.loads(r["content"])
            tps = r["gen"] / r["dt"]
            js_runs.append({"dt": round(r["dt"], 3), "gen": r["gen"], "tps": round(tps, 2), "valid": obj.get("healthy") is True})
            print(f"  JSON Schema run #{i+1}: {r['gen']} tok in {r['dt']:.3f}s ({tps:.2f} tok/s) | valid={obj.get('healthy') is True}")
        rep["json_schema_headtiles"] = js_runs

        print("\n=== 3. PATCH 22: CONFIDENCE-SCHEDULED MTP (TH=0.20) PROSE (temp=1.0) ===")
        prose = []
        for label, prompt in [
            ("1x EN Prose (temp=1.0)", "Write a vivid 250-word literary essay about autumn rain falling over an old coastal lighthouse."),
            ("1x ZH Prose (temp=1.0)", "请写一篇约300字的现代散文，描写深秋黄昏时分老码头上的灯光、江风与归舟，文笔细腻。"),
            ("1x Code (temp=0.6)", "Write a clean Python implementation of a lock-free ring buffer simulator with unit tests."),
        ]:
            t0 = time.perf_counter()
            r = chat([{"role": "user", "content": prompt}], max_tokens=256, temperature=0.6 if "Code" in label else 1.0, extra={"min_p": 0.005})
            tps = r["gen"] / r["dt"]
            bad = ("\ufffd" in r["content"])
            print(f"  {label:26s}: {r['gen']:3d} tok in {r['dt']:.2f}s -> {tps:5.2f} tok/s | clean={not bad}")
            prose.append({"label": label, "gen": r["gen"], "dt": round(r["dt"], 2), "tps": round(tps, 2), "clean": not bad})
        rep["prose_v4"] = prose
    finally:
        mon.stop()

    av_end, sw_end = read_mem()
    rep["uma"] = {"min_avail_gb": round(mon.min_av, 2), "end_avail_gb": round(av_end, 2), "max_swap_mb": round(mon.max_sw, 2)}
    print(f"\n[UMA] min_MemAvailable={mon.min_av:.2f} GiB | end={av_end:.2f} GiB | max_Swap={mon.max_sw:.2f} MiB")
    with open("bench_v4_verify_result.json", "w") as f:
        json.dump(rep, f, indent=2)
    print("Saved -> bench_v4_verify_result.json")

if __name__ == "__main__":
    main()
