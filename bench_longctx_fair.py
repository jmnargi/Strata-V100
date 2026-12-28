#!/usr/bin/env python3
"""Fair long-context A/B probe.

Fairness rules this script enforces:
  * The prompt is built from a UNIQUE nonce per run, so the engine's prefix
    cache (32,768-token blocks) can never carry over from a previous request
    and inflate the read rate.
  * The reported read rate is the engine's own prompt_per_second, computed on
    the tokens it actually processed (prompt_n), with cache_n reported
    separately so a cached run is obvious.

Usage: bench_longctx_fair.py <port> <label> [target_prompt_tokens]
"""
import json
import os
import sys
import time
import urllib.request

port = sys.argv[1] if len(sys.argv) > 1 else "8082"
label = sys.argv[2] if len(sys.argv) > 2 else f"port-{port}"
target = int(sys.argv[3]) if len(sys.argv) > 3 else 32768
base = f"http://127.0.0.1:{port}"

nonce = os.urandom(6).hex()
FILLER = (
    f"Record {nonce}: the quick brown fox jumps over the lazy dog while the "
    "distributed inference pipeline streams tokens across two GPUs in a "
    "tensor-parallel split. "
)


def post(path, payload, timeout=3600):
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
out = {"label": label, "port": port, "nonce": nonce,
       "health": {k: h.get(k) for k in ("status", "loaded", "max_context", "model", "images")}}

words = (FILLER * ((target * 2) // len(FILLER.split()) + 200)).split()
prompt = " ".join(words) + "\n\nIn one sentence, what is a transformer language model?"

t0 = time.time()
try:
    r = post("/v1/chat/completions", {
        "model": h.get("model") or "strata",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 128,
        "temperature": 0.0,
        "stream": False,
    })
except Exception as e:
    out["error"] = repr(e)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    sys.exit(1)

dt = time.time() - t0
usage = r.get("usage") or {}
t = r.get("timings") or usage.get("timings") or {}
if "timings" in t:
    t = t["timings"]
msg = (r.get("choices") or [{}])[0].get("message") or {}

out["probe"] = {
    "wall_s": round(dt, 2),
    "prompt_tokens": usage.get("prompt_tokens"),
    "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
    "completion_tokens": usage.get("completion_tokens"),
    "engine_cache_n": t.get("cache_n"),
    "engine_prompt_n": t.get("prompt_n"),
    "engine_prompt_per_second": t.get("prompt_per_second"),
    "engine_predicted_per_second": t.get("predicted_per_second"),
    "engine_prompt_ms": t.get("prompt_ms"),
    "draft_n": t.get("draft_n"),
    "draft_n_accepted": t.get("draft_n_accepted"),
    "reasoning_len": len(msg.get("reasoning_content") or ""),
    "text_len": len(msg.get("content") or ""),
    "text_head": (msg.get("content") or "")[:100].replace("\n", " "),
}
print(json.dumps(out, indent=2, ensure_ascii=False))