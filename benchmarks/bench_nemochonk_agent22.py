#!/usr/bin/env python3
"""
22-Case Downstream Agent, Hermes, Cursor/Cline, OpenAI SDK, Anthropic /v1/messages,
and Multimodal Pixtral Vision+Tool Protocol Compliance Suite for NemoChonk-Nano-95B-A7B.
"""

import argparse
import base64
import concurrent.futures
import json
import struct
import sys
import time
import urllib.request
import urllib.error
import zlib
from typing import Any, Dict, List, Tuple


TOOLS_OPENAI = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Execute a Python snippet and return stdout.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python source code"},
                    "note": {"type": "string", "description": "Short explanation"},
                },
                "required": ["code"],
            },
        },
    },
]

TOOLS_STRICT = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    }
]

TOOLS_ANTHROPIC = [
    {
        "name": "get_weather",
        "description": "Get current weather for a city.",
        "input_schema": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    }
]


def make_tiny_red_png_b64() -> str:
    w, h = 112, 112
    rows = b"".join(b"\x00" + bytes([230, 25, 25]) * w for _ in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def post_json(url: str, payload: Dict[str, Any], extra_headers: Dict[str, str] = None, timeout: float = 120.0) -> Dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def post_openai_sse(url: str, payload: Dict[str, Any], timeout: float = 120.0) -> Dict[str, Any]:
    body = dict(payload)
    body["stream"] = True
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    tc_map: Dict[int, Dict[str, Any]] = {}
    finish_reason = None

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            s = line[5:].strip()
            if s == "[DONE]":
                break
            chunk = json.loads(s)
            choices = chunk.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}
            if delta.get("content"):
                content_parts.append(delta["content"])
            if delta.get("reasoning_content"):
                reasoning_parts.append(delta["reasoning_content"])
            for tc in delta.get("tool_calls") or []:
                idx = tc.get("index", 0)
                slot = tc_map.setdefault(
                    idx,
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]

    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": [tc_map[k] for k in sorted(tc_map)],
        "finish_reason": finish_reason,
    }


def post_anthropic_sse(url: str, payload: Dict[str, Any], timeout: float = 120.0) -> Dict[str, Any]:
    body = dict(payload)
    body["stream"] = True
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "anthropic-version": "2023-06-01",
            "x-api-key": "test-key",
        },
        method="POST",
    )
    events: List[Tuple[str, Dict[str, Any]]] = []
    cur_event = ""
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line.startswith("event:"):
                cur_event = line[6:].strip()
            elif line.startswith("data:"):
                events.append((cur_event, json.loads(line[5:].strip())))
    return {"events": events}


def run_suite(base_url: str, model: str) -> int:
    oai = base_url.rstrip("/") + "/v1/chat/completions"
    ant = base_url.rstrip("/") + "/v1/messages"
    ant_headers = {"anthropic-version": "2023-06-01", "x-api-key": "test-key"}
    results: List[Tuple[str, bool, str]] = []

    def check(name: str, fn) -> None:
        t0 = time.perf_counter()
        try:
            ok, detail = fn()
        except Exception as exc:
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        dt = time.perf_counter() - t0
        results.append((name, ok, detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:34s} ({dt:4.2f}s) | {detail}", flush=True)

    def t01():
        r = post_json(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 128, "reasoning_effort": "low",
            "tools": TOOLS_OPENAI,
            "messages": [{"role": "user", "content": "Call get_weather for Tokyo in celsius."}],
        })
        tcs = r["choices"][0]["message"].get("tool_calls") or []
        args = json.loads(tcs[0]["function"]["arguments"]) if tcs else {}
        return bool(tcs and tcs[0]["function"]["name"] == "get_weather" and "tokyo" in str(args).lower()), f"tcs={len(tcs)} args={args}"

    def t02():
        r = post_openai_sse(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 512, "reasoning_effort": "low",
            "tools": TOOLS_OPENAI,
            "messages": [{"role": "user", "content": "Check the weather in Berlin using get_weather."}],
        })
        tcs = r["tool_calls"]
        args = json.loads(tcs[0]["function"]["arguments"]) if tcs else {}
        return bool(tcs and tcs[0]["function"]["name"] == "get_weather" and "berlin" in str(args).lower()), f"reason={len(r['reasoning'])} args={args}"

    def t03():
        r = post_json(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 256, "reasoning_effort": "off",
            "tools": TOOLS_OPENAI,
            "messages": [
                {"role": "user", "content": "What is the weather in Osaka?"},
                {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "call_osaka1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Osaka","unit":"celsius"}'}}
                ]},
                {"role": "tool", "tool_call_id": "call_osaka1", "name": "get_weather", "content": '{"temp_c": 23, "condition": "sunny"}'},
            ],
        })
        txt = r["choices"][0]["message"].get("content") or ""
        return ("23" in txt and "sunny" in txt.lower()), f"reply={txt[:80]!r}"

    def t04():
        r = post_json(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 256, "reasoning_effort": "off",
            "tools": TOOLS_OPENAI,
            "messages": [{"role": "user", "content": "Call get_weather for Paris and London in parallel right now."}],
        })
        tcs = r["choices"][0]["message"].get("tool_calls") or []
        parsed = [json.loads(tc["function"]["arguments"]) for tc in tcs]
        return len(tcs) >= 2, f"count={len(tcs)} parsed={parsed}"

    def t05():
        r = post_openai_sse(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 256, "reasoning_effort": "off",
            "tools": TOOLS_OPENAI,
            "messages": [{"role": "user", "content": "Call get_weather for Seoul and Taipei simultaneously."}],
        })
        tcs = r["tool_calls"]
        parsed = [json.loads(tc["function"]["arguments"]) for tc in tcs]
        return len(tcs) >= 2, f"sse_count={len(tcs)} parsed={parsed}"

    def t06():
        r = post_json(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 128, "reasoning_effort": "off",
            "tools": TOOLS_OPENAI, "tool_choice": "none",
            "messages": [{"role": "user", "content": "Call get_weather for Rome."}],
        })
        msg = r["choices"][0]["message"]
        tcs = msg.get("tool_calls") or []
        return len(tcs) == 0 and bool(msg.get("content")), f"tcs={len(tcs)} content_len={len(msg.get('content') or '')}"

    def t07():
        r = post_json(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 256, "reasoning_effort": "off",
            "tools": TOOLS_OPENAI,
            "tool_choice": {"type": "function", "function": {"name": "run_python"}},
            "messages": [{"role": "user", "content": "Compute 2**16."}],
        })
        tcs = r["choices"][0]["message"].get("tool_calls") or []
        ok = bool(tcs and tcs[0]["function"]["name"] == "run_python")
        if ok:
            json.loads(tcs[0]["function"]["arguments"])
        return ok, f"fn={tcs[0]['function']['name'] if tcs else None}"

    def t08():
        r = post_json(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 192, "reasoning_effort": "off",
            "tools": TOOLS_OPENAI, "tool_choice": "required",
            "messages": [{"role": "user", "content": "Check weather in Madrid."}],
        })
        tcs = r["choices"][0]["message"].get("tool_calls") or []
        return len(tcs) >= 1, f"tcs={len(tcs)}"

    def t09():
        r = post_json(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 192, "reasoning_effort": "off",
            "tools": TOOLS_OPENAI,
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "You are a concise Hermes agent."}]},
                {"role": "user", "content": "Report the weather in Zurich."},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call_zrh99", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Zurich"}'}}
                ]},
                {"role": "tool", "tool_call_id": "call_zrh99", "content": [{"type": "text", "text": "11C overcast"}]},
            ],
        })
        txt = r["choices"][0]["message"].get("content") or ""
        return "11" in txt, f"reply={txt[:80]!r}"

    def t10():
        r = post_openai_sse(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 384, "reasoning_effort": "off",
            "tools": TOOLS_OPENAI,
            "messages": [{
                "role": "user",
                "content": "Call run_python with multi-line code that defines html='<div>你好</div>\\n<p>OK</p>' and prints it, with note='多行测试'.",
            }],
        })
        tcs = r["tool_calls"]
        args = json.loads(tcs[0]["function"]["arguments"]) if tcs else {}
        code = args.get("code", "")
        return bool(tcs and "<div>" in code and "你好" in code), f"args_keys={list(args.keys())} code_len={len(code)}"

    def t11():
        r = post_json(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 128, "reasoning_effort": "off",
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": 'Return JSON with keys "status" ("ok") and "count" (3).'}],
        })
        obj = json.loads(r["choices"][0]["message"]["content"])
        return obj.get("status") == "ok" and obj.get("count") == 3, f"obj={obj}"

    def t12():
        r = post_json(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 128, "reasoning_effort": "off",
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "server_status",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {"healthy": {"type": "boolean"}, "slots": {"type": "integer"}},
                        "required": ["healthy", "slots"],
                        "additionalProperties": False,
                    },
                },
            },
            "messages": [{"role": "user", "content": "Report healthy=true and slots=32 as JSON."}],
        })
        obj = json.loads(r["choices"][0]["message"]["content"])
        return obj == {"healthy": True, "slots": 32}, f"obj={obj}"

    def t13():
        r = post_json(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 512, "reasoning_effort": "low",
            "messages": [{"role": "user", "content": "What is 17 * 23? Answer with the number."}],
        })
        msg = r["choices"][0]["message"]
        txt = msg.get("content") or ""
        rc = msg.get("reasoning_content") or ""
        return ("391" in txt) and ("[THINK]" not in txt) and (len(rc) > 0), f"rc_len={len(rc)} content={txt[:40]!r}"

    def t14():
        r = post_json(ant, {
            "model": model, "max_tokens": 256, "temperature": 0.0,
            "thinking": {"type": "disabled"},
            "tools": TOOLS_ANTHROPIC,
            "messages": [{"role": "user", "content": "Use get_weather for Sydney."}],
        }, extra_headers=ant_headers)
        blocks = r.get("content") or []
        tu = [b for b in blocks if b.get("type") == "tool_use"]
        return bool(tu and tu[0]["name"] == "get_weather" and "sydney" in str(tu[0].get("input")).lower()), f"blocks={[b.get('type') for b in blocks]}"

    def t15():
        r = post_anthropic_sse(ant, {
            "model": model, "max_tokens": 256, "temperature": 0.0,
            "thinking": {"type": "disabled"},
            "tools": TOOLS_ANTHROPIC,
            "messages": [{"role": "user", "content": "Call get_weather for Toronto."}],
        })
        ev_names = [e for e, _ in r["events"]]
        return ("message_start" in ev_names and "content_block_start" in ev_names and "message_stop" in ev_names), f"events={len(ev_names)}"

    def t16():
        r1 = post_json(ant, {
            "model": model, "max_tokens": 128, "temperature": 0.0,
            "thinking": {"type": "disabled"},
            "tools": TOOLS_ANTHROPIC,
            "messages": [
                {"role": "user", "content": "Weather in Singapore?"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_sg1", "name": "get_weather", "input": {"city": "Singapore"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_sg1", "content": "31C humid"}]},
            ],
        }, extra_headers=ant_headers)
        txt = "".join(b.get("text", "") for b in (r1.get("content") or []) if b.get("type") == "text")
        r2 = post_json(ant, {
            "model": model, "max_tokens": 128, "temperature": 0.0,
            "thinking": {"type": "disabled"},
            "tools": TOOLS_ANTHROPIC,
            "tool_choice": {"type": "none"},
            "messages": [{"role": "user", "content": "Call get_weather for Vienna."}],
        }, extra_headers=ant_headers)
        tu2 = [b for b in (r2.get("content") or []) if b.get("type") == "tool_use"]
        return ("31" in txt) and (len(tu2) == 0), f"rt_ok={'31' in txt} none_tu={len(tu2)}"

    def t17():
        b64 = make_tiny_red_png_b64()
        r = post_json(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 192, "reasoning_effort": "off",
            "tools": TOOLS_OPENAI,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": "If the image is red, call get_weather for Kyoto; if blue, call get_weather for Oslo."},
                ],
            }],
        })
        tcs = r["choices"][0]["message"].get("tool_calls") or []
        args = json.loads(tcs[0]["function"]["arguments"]) if tcs else {}
        return bool(tcs and "kyoto" in str(args).lower()), f"args={args}"

    def t18():
        cities = ["Tokyo", "Berlin", "Cairo", "Lima", "Seoul", "Dublin", "Prague", "Austin"]
        def run_one(city: str) -> bool:
            r = post_openai_sse(oai, {
                "model": model, "temperature": 0.0, "max_tokens": 512, "reasoning_effort": "low",
                "tools": TOOLS_OPENAI,
                "messages": [{"role": "user", "content": f"Use get_weather to check {city}."}],
            })
            if not r["tool_calls"]:
                return False
            args = json.loads(r["tool_calls"][0]["function"]["arguments"])
            return city.lower() in str(args).lower()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            oks = list(ex.map(run_one, cities))
        return all(oks), f"valid={sum(oks)}/8"

    def t19():
        r = post_json(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 192, "reasoning_effort": "off",
            "tools": TOOLS_STRICT,
            "messages": [{"role": "user", "content": "Call get_weather for Lisbon."}],
        })
        tcs = r["choices"][0]["message"].get("tool_calls") or []
        args = json.loads(tcs[0]["function"]["arguments"]) if tcs else {}
        return bool(tcs and "lisbon" in str(args).lower()), f"strict_ok args={args}"

    def t20():
        r = post_json(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 192, "reasoning_effort": "off",
            "tools": TOOLS_OPENAI, "parallel_tool_calls": False,
            "messages": [{"role": "user", "content": "Call get_weather for Helsinki."}],
        })
        tcs = r["choices"][0]["message"].get("tool_calls") or []
        args = json.loads(tcs[0]["function"]["arguments"]) if tcs else {}
        return bool(tcs and "helsinki" in str(args).lower()), f"ptc_false_ok args={args}"

    def t21():
        r = post_json(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 64, "reasoning_effort": "off",
            "store": True, "verbosity": "low",
            "messages": [
                {"role": "developer", "content": "Reply with OK only."},
                {"role": "user", "name": "researcher", "content": "Status check."},
            ],
        })
        txt = (r["choices"][0]["message"].get("content") or "").strip()
        return "ok" in txt.lower(), f"reply={txt[:40]!r}"

    def t22():
        b64 = make_tiny_red_png_b64()
        r = post_json(ant, {
            "model": model, "max_tokens": 256, "temperature": 0.0,
            "thinking": {"type": "enabled", "budget_tokens": 128},
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                    {"type": "text", "text": "What color is this solid image? Reply in 1-2 words."},
                ],
            }],
        }, extra_headers=ant_headers)
        blocks = r.get("content") or []
        txt = " ".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        return "red" in txt.lower(), f"blocks={[b.get('type') for b in blocks]} txt={txt[:50]!r}"

    tests = [
        ("01_oai_tool_call", t01),
        ("02_oai_sse_think_tool", t02),
        ("03_oai_tool_roundtrip", t03),
        ("04_oai_parallel_tools", t04),
        ("05_oai_sse_parallel_tools", t05),
        ("06_oai_tool_choice_none", t06),
        ("07_oai_tool_choice_named", t07),
        ("08_oai_tool_choice_required", t08),
        ("09_hermes_array_roles", t09),
        ("10_sse_multiline_html_zh_args", t10),
        ("11_oai_json_object", t11),
        ("12_oai_json_schema", t12),
        ("13_reasoning_separation", t13),
        ("14_anthropic_tool_use", t14),
        ("15_anthropic_sse_stream", t15),
        ("16_anthropic_rt_and_none", t16),
        ("17_vision_plus_tool_call", t17),
        ("18_8way_sse_agent_stress", t18),
        ("19_oai_strict_tools_true", t19),
        ("20_oai_parallel_tools_false", t20),
        ("21_multiagent_name_dev_store", t21),
        ("22_anthropic_vision_thinking", t22),
    ]

    print(f"=== NemoChonk-95B 22-Case Agent / Hermes / Cursor / Anthropic Suite ===")
    print(f"Target: {base_url} | Model: {model}\n", flush=True)
    for name, fn in tests:
        check(name, fn)

    passed = sum(1 for _, ok, _ in results if ok)
    print(f"\nSummary: {passed}/{len(results)} PASS")
    return 0 if passed == len(results) else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8100")
    parser.add_argument("--model", default="mistral-5-nano")
    args = parser.parse_args()
    return run_suite(args.url, args.model)


if __name__ == "__main__":
    sys.exit(main())
