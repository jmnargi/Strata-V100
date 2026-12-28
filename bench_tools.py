#!/usr/bin/env python3
"""Tool-calling + stability probe.

Two things matter for using Strata as the Hermes main model:
  1. tool calling works (finish_reason == "tool_calls", arguments parse as JSON)
  2. the engine survives a burst of concurrent requests without OOM/crash

This script checks both and prints a machine-readable verdict.

Usage: bench_tools.py <port> <label>
"""
import json
import sys
import threading
import time
import urllib.request

port = sys.argv[1] if len(sys.argv) > 1 else "8082"
label = sys.argv[2] if len(sys.argv) > 2 else f"port-{port}"
base = f"http://127.0.0.1:{port}"

TOOLS = [{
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
}]


def post(path, payload, timeout=600):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def get(path, timeout=30):
    with urllib.request.urlopen(base + path, timeout=timeout) as r:
        return json.loads(r.read().decode())


h = get("/health")
model = h.get("model") or "strata"
out = {"label": label, "port": port, "model": model}

# ---------- 1. tool calling ----------
tc = {"calls": [], "errors": []}
tc_prompts = [
    "What's the weather in Taipei right now?",
    "Look up the weather in Osaka, in Fahrenheit.",
]
for p in tc_prompts:
    try:
        r = post("/v1/chat/completions", {
            "model": model,
            "messages": [{"role": "user", "content": p}],
            "tools": TOOLS,
            "tool_choice": "auto",
            "max_tokens": 512,
            "temperature": 0.0,
            "stream": False,
        })
    except Exception as e:
        tc["errors"].append(repr(e))
        continue
    ch = (r.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    tool_calls = msg.get("tool_calls") or []
    rec = {"prompt": p, "finish_reason": ch.get("finish_reason"),
           "n_tool_calls": len(tool_calls)}
    for c in tool_calls:
        fn = (c.get("function") or {})
        raw = fn.get("arguments")
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else raw
            ok = isinstance(parsed, dict)
        except Exception:
            parsed, ok = raw, False
        rec.setdefault("calls", []).append({
            "name": fn.get("name"), "arguments_raw": raw,
            "arguments_parsed": parsed, "json_ok": ok,
        })
    tc["calls"].append(rec)

tc["all_finish_tool_calls"] = all(c.get("finish_reason") == "tool_calls" for c in tc["calls"]) if tc["calls"] else False
tc["all_json_ok"] = all(c.get("json_ok", False) for c in tc["calls"] for c in c.get("calls", [])) if tc["calls"] else False
out["tool_calling"] = tc

# ---------- 2. tool-result round trip ----------
rt = {}
try:
    r = post("/v1/chat/completions", {
        "model": model,
        "messages": [
            {"role": "user", "content": "What's the weather in Taipei?"},
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "get_weather", "arguments": "{\"city\": \"Taipei\", \"unit\": \"celsius\"}"},
            }]},
            {"role": "tool", "tool_call_id": "call_1", "content": "Taipei: 31 C, partly cloudy."},
        ],
        "max_tokens": 256,
        "temperature": 0.0,
        "stream": False,
    })
    msg = (r.get("choices") or [{}])[0].get("message") or {}
    rt = {"finish_reason": (r.get("choices") or [{}])[0].get("finish_reason"),
          "text_len": len(msg.get("content") or ""),
          "text_head": (msg.get("content") or "")[:140].replace("\n", " ")}
except Exception as e:
    rt = {"error": repr(e)}
out["tool_roundtrip"] = rt

# ---------- 3. concurrency burst ----------
N = 4
results = []
lock = threading.Lock()


def worker(i):
    t0 = time.time()
    try:
        r = post("/v1/chat/completions", {
            "model": model,
            "messages": [{"role": "user",
                          "content": f"Explain in one sentence what a transformer is. Variant {i}."}],
            "max_tokens": 384,
            "temperature": 0.0,
            "stream": False,
        })
        t = r.get("timings") or {}
        msg = (r.get("choices") or [{}])[0].get("message") or {}
        with lock:
            results.append({"i": i, "ok": True, "wall_s": round(time.time() - t0, 2),
                            "ctok": (r.get("usage") or {}).get("completion_tokens"),
                            "text_len": len(msg.get("content") or ""),
                            "gen_tok_s": t.get("predicted_per_second")})
    except Exception as e:
        with lock:
            results.append({"i": i, "ok": False, "error": repr(e)[:160]})


t0 = time.time()
threads = [threading.Thread(target=worker, args=(i,)) for i in range(N)]
for t in threads:
    t.start()
for t in threads:
    t.join()
out["concurrency"] = {
    "n": N,
    "wall_s": round(time.time() - t0, 2),
    "ok": sum(1 for r in results if r["ok"]),
    "failed": sum(1 for r in results if not r["ok"]),
    "results": sorted(results, key=lambda x: x["i"]),
}

# ---------- 4. still alive? ----------
try:
    h2 = get("/health")
    out["health_after"] = {k: h2.get(k) for k in ("status", "loaded", "max_context")}
    out["survived"] = h2.get("status") == "ok" and h2.get("loaded") is True
except Exception as e:
    out["survived"] = False
    out["health_after"] = {"error": repr(e)}

print(json.dumps(out, indent=2, ensure_ascii=False))