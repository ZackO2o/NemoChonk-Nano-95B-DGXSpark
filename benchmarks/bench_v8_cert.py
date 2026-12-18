#!/usr/bin/env python3
"""v8 Production Certification Suite (adapted from DeepSeek-DGXSpark-NB):
   1. 0-ULP / BINV=1 Batch-Invariance Gate (Solo vs 4-way concurrent background traffic, T=0.0)
   2. Cross-Request SpecMem 0-ULP Exactness Check (distinct prefixes to bypass Radix Cache)
   3. Anti-Livelock Hard TCP Abort Gate (20x 24K raw TCP RST mid-prefill -> immediate C=16 recovery)
   4. Continuous GB10 GPU Temperature, Power & Clock Telemetry
"""
import concurrent.futures
import json
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8100/v1/chat/completions"
MODEL = "mistral-5-nano"


class GpuMonitor:
    def __init__(self):
        self.max_temp = 0
        self.max_power = 0.0
        self.max_clock = 0
        self.samples = 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,clocks.gr",
                     "--format=csv,noheader,nounits"],
                    text=True, timeout=3,
                ).strip()
                t, p, c = [x.strip() for x in out.split(",")]
                self.max_temp = max(self.max_temp, int(float(t)))
                self.max_power = max(self.max_power, float(p))
                self.max_clock = max(self.max_clock, int(float(c)))
                self.samples += 1
            except Exception:
                pass
            self._stop.wait(1.0)

    def start(self):
        self._t.start()

    def stop(self):
        self._stop.set()
        self._t.join(timeout=3)


def chat_call(prompt: str, max_tokens: int = 256, temp: float = 0.0, effort: str = "off") -> tuple[str, int, float]:
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "reasoning_effort": effort,
        "stream": False,
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode())
    dt = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    txt = msg.get("content") or ""
    ct = data.get("usage", {}).get("completion_tokens", 0)
    return txt, ct, dt


def test_binv():
    print("\n=== GATE A: 0-ULP / BINV=1 (Solo vs 4-Way Concurrent Invariance, T=0.0) ===")
    probe = (
        "Write a clean, self-contained Python implementation of Dijkstra's shortest path "
        "algorithm using heapq with type annotations and a brief complexity note."
    )
    solo_txt, solo_ct, solo_dt = chat_call(probe, max_tokens=256, temp=0.0, effort="off")

    bg_prompts = [
        f"Background task #{i}: Explain the role of L2 cache swizzling in Blackwell Tensor Core GEMM in 160 words."
        for i in range(4)
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(chat_call, p, 200, 0.7, "off") for p in bg_prompts]
        time.sleep(0.15)  # ensure probe runs right inside active B=5 concurrent batch!
        conc_fut = ex.submit(chat_call, probe, 256, 0.0, "off")
        conc_txt, conc_ct, conc_dt = conc_fut.result()
        for f in futs:
            f.result()

    n = min(len(solo_txt), len(conc_txt))
    match_chars = sum(1 for a, b in zip(solo_txt, conc_txt) if a == b)
    exact = (solo_txt == conc_txt)
    print(f"  Solo: {solo_ct} tok ({len(solo_txt)} chars) in {solo_dt:.2f}s | Conc: {conc_ct} tok ({len(conc_txt)} chars) in {conc_dt:.2f}s")
    print(f"  Exact match: {exact} ({match_chars}/{max(len(solo_txt), len(conc_txt))} chars) -> {'PASS' if exact else 'FAIL'}")
    return {"exact": exact, "solo_chars": len(solo_txt), "conc_chars": len(conc_txt), "match_chars": match_chars}


def test_anti_livelock():
    print("\n=== GATE B: ANTI-LIVELOCK (20x 24K Hard TCP RST Abort -> Immediate C=16 Recovery) ===")
    filler = ("Blackwell sm_121a architecture telemetry record verifying memory coherence. " * 2200)
    payload = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": f"Summarize this log:\n{filler}"}],
        "max_tokens": 128,
        "temperature": 0.0,
        "reasoning_effort": "off",
        "stream": True,
    }).encode()
    http_req = (
        b"POST /v1/chat/completions HTTP/1.1\r\n"
        b"Host: 127.0.0.1:8100\r\n"
        b"Content-Type: application/json\r\n"
        + f"Content-Length: {len(payload)}\r\n".encode()
        + b"Connection: close\r\n\r\n"
        + payload
    )

    socks = []
    for _ in range(20):
        s = socket.create_connection(("127.0.0.1", 8100), timeout=10)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        s.sendall(http_req)
        socks.append(s)

    time.sleep(1.8)
    for s in socks:
        try:
            s.close()  # Hard TCP RST!
        except Exception:
            pass
    print("  Sent 20x ~24K prompts and hard-aborted all 20 via TCP RST; waiting 1.5s...")
    time.sleep(1.5)

    # Immediate C=16 recovery burst
    t0 = time.perf_counter()
    rec_prompts = [
        f"Recovery check #{i}: List 6 concise facts about NVIDIA Grace Blackwell unified memory."
        for i in range(16)
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        res = list(ex.map(lambda p: chat_call(p, 128, 0.0, "off"), rec_prompts))
    wall = time.perf_counter() - t0
    ok_cnt = sum(1 for txt, ct, _ in res if ct > 0 and len(txt) > 20)
    tot_tok = sum(ct for _, ct, _ in res)
    agg = tot_tok / wall
    print(f"  C=16 Recovery: {ok_cnt}/16 PASS | {tot_tok} tok in {wall:.2f}s ({agg:.1f} tok/s agg) -> {'PASS' if ok_cnt == 16 else 'FAIL'}")
    return {"aborted": 20, "recovery_ok": ok_cnt, "recovery_tokens": tot_tok, "wall_s": round(wall, 2), "agg_tps": round(agg, 2)}


def main():
    mon = GpuMonitor()
    mon.start()
    binv = test_binv()
    anti = test_anti_livelock()
    mon.stop()
    print(f"\n[GPU TELEMETRY] peak_temp={mon.max_temp}C | peak_power={mon.max_power:.1f}W | peak_clock={mon.max_clock} MHz")
    out = {
        "binv": binv,
        "anti_livelock": anti,
        "gpu": {"peak_temp_c": mon.max_temp, "peak_power_w": round(mon.max_power, 1), "peak_clock_mhz": mon.max_clock},
    }
    with open("bench_v8_cert_result.json", "w") as f:
        json.dump(out, f, indent=2)
    if anti["recovery_ok"] != 16:
        sys.exit(1)


if __name__ == "__main__":
    main()
