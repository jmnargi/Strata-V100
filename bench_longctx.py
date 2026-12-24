#!/usr/bin/env python3
"""Long-context read throughput probe.

The new version's headline feature is prefill read speed at scale: the docs
quote 2,841 tok/s on a 65,536-token prompt with --prefill 8192 and
STRATA_SELECT_SIMT=1, versus 1,588 tok/s with --prefill 2048.

This builds a synthetic long prompt and measures prompt_eval (read) tok/s
plus decode tok/s on the reply. A/B it across engine configs and ports.

Usage: bench_longctx.py <port> <label> [target_prompt_tokens]
"""
import json
import sys
import time
import urllib.request

port = sys.argv[1] if len(sys.argv) > 1 else "8082"
label = sys.argv[2] if len(sys.argv) > 2 else f"port-{port}"
target = int(sys.argv[3]) if len(sys.argv) > 3 else 16384
base = f"http://127.0.0.1:{port}"

# ~4 tokens per chunk of words; tuned so the assembled prompt lands near target
FILLER = (
    "The quick brown fox jumps over the lazy dog while the distributed inference "
    "pipeline streams tokens across two GPUs in a tensor-parallel split. "
)


def post(path, payload, timeout=1800):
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
out = {"label": label, "port": port,
       "health": {k: h.get(k) for k in ("status", "loaded", "max_context", "model", "images")}}

# assemble a long prompt
words = (FILLER * ((target * 2) // len(FILLER.split()) + 50)).split()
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
# NOTE: the engine returns "timings" as a FLAT dict at the top level of the
# response body, not nested under a "timings" key. Reading it the nested way
# silently yields all-None and hides the read/decode rates.
t = r.get("timings") or usage.get("timings") or {}
if "timings" in t:
    t = t["timings"]
msg = (r.get("choices") or [{}])[0].get("message") or {}
text = msg.get("content") or ""

out["probe"] = {
    "wall_s": round(dt, 2),
    "prompt_tokens": usage.get("prompt_tokens"),
    "completion_tokens": usage.get("completion_tokens"),
    "engine_prompt_per_second": t.get("prompt_per_second"),
    "engine_predicted_per_second": t.get("predicted_per_second"),
    "engine_prompt_ms": t.get("prompt_ms"),
    "engine_predicted_ms": t.get("predicted_ms"),
    "draft_n": t.get("draft_n"),
    "draft_n_accepted": t.get("draft_n_accepted"),
    "reasoning_len": len(msg.get("reasoning_content") or ""),
    "text_len": len(text),
    "text_head": text[:100].replace("\n", " "),
}
print(json.dumps(out, indent=2, ensure_ascii=False))