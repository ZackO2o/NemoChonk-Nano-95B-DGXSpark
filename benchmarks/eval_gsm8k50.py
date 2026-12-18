#!/usr/bin/env python3
"""Official GSM8K-50 exact accuracy evaluator (using tonyd2wild's exact eval/gsm8k50.json)."""
import asyncio, json, pathlib, re, sys, time
import urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8100/v1/chat/completions"
DATA_PATH = sys.argv[2] if len(sys.argv) > 2 else str(pathlib.Path(__file__).with_name("gsm8k50.json"))
CONCURRENCY = int(sys.argv[3]) if len(sys.argv) > 3 else 8

def extract_num(text: str) -> str:
    # Prefer \boxed{...} or #### ... or last number
    m = re.findall(r"\\boxed\{([^}]+)\}", text)
    if m:
        s = m[-1]
    else:
        m2 = re.findall(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", text)
        if m2:
            s = m2[-1]
        else:
            nums = re.findall(r"[-+]?\$?\d[\d,]*(?:\.\d+)?", text)
            s = nums[-1] if nums else ""
    s = s.replace("$", "").replace(",", "").strip()
    m3 = re.search(r"[-+]?\d+(?:\.\d+)?", s)
    if not m3:
        return ""
    val = float(m3.group(0))
    return str(int(val)) if val.is_integer() else str(val)

def solve_one(idx: int, q: str, gold: str) -> dict:
    body = json.dumps({
        "model": "mistral-5-nano",
        "messages": [
            {"role": "system", "content": "Solve the math problem step by step and end your final line with #### <number>."},
            {"role": "user", "content": q},
        ],
        "max_tokens": 512,
        "temperature": 0.0,
        "reasoning_effort": "low",
        "stream": False,
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode())
    dt = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    pred = extract_num(content)
    ok = (pred == gold)
    u = data.get("usage", {})
    return {"idx": idx, "gold": gold, "pred": pred, "ok": ok, "ct": u.get("completion_tokens", 0), "dt": dt, "tail": content[-120:].replace("\n", " ")}

async def main():
    items = json.loads(open(DATA_PATH).read())
    sem = asyncio.Semaphore(CONCURRENCY)
    loop = asyncio.get_running_loop()
    async def run_i(i, it):
        async with sem:
            return await loop.run_in_executor(None, solve_one, i, it["q"], it["a"])
    t0 = time.perf_counter()
    res = await asyncio.gather(*[run_i(i, it) for i, it in enumerate(items)])
    wall = time.perf_counter() - t0
    correct = sum(1 for r in res if r["ok"])
    tot_ct = sum(r["ct"] for r in res)
    print(f"GSM8K-50: {correct}/{len(items)} ({100.0*correct/len(items):.1f}%) | {tot_ct} toks in {wall:.2f}s ({tot_ct/wall:.1f} tok/s agg)")
    misses = [r for r in res if not r["ok"]]
    for m in misses:
        print(f"  MISS #{m['idx']}: gold={m['gold']} pred={m['pred']} | tail={m['tail']}")
    out_path = pathlib.Path("gsm8k50_result.json")
    out_path.write_text(json.dumps({
        "correct": correct, "total": len(items), "accuracy": 100.0*correct/len(items),
        "tokens": tot_ct, "wall_s": round(wall, 2), "agg_tps": round(tot_ct/wall, 2), "misses": misses
    }, indent=2))

asyncio.run(main())
