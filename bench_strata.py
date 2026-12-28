#!/usr/bin/env python3
"""Smoke + throughput probe for a Strata server.

Used to A/B the running 8082 engine against the new Strata-V100 build on
another port, with identical prompts. Reports:

  - /health  (status, loaded, max_context, model)
  - prompt eval  (tok/s) from the timing fields the engine returns
  - generation   (tok/s) measured client-side, since the engine's own
    completion timing can exclude queueing

Usage: bench_strata.py <port> [label]
"""
import json
import sys
import time
import urllib.request

port = sys.argv[1] if len(sys.argv) > 1 else "8082"
label = sys.argv[2] if len(sys.argv) > 2 else f"port-{port}"
base = f"http://127.0.0.1:{port}"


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


out = {"label": label, "port": port}

# ---- health ----
try:
    h = get("/health")
    out["health"] = {k: h.get(k) for k in
                     ("status", "loaded", "max_context", "model", "family", "service")}
except Exception as e:
    out["health_error"] = repr(e)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    sys.exit(1)

# ---- prompts: short, medium, and one that exercises reasoning ----
PROMPTS = [
    ("short", "What is 2+2? Answer with just the number."),
    ("medium", "Explain in two sentences why V100 uses NVLink instead of PCIe for GPU-to-GPU traffic."),
    ("code", "Write a Python one-liner that sums a list of ints. Output only the code."),
    ("long", "Describe the difference between KV cache quantisation at int8 versus int4, "
             "covering memory, quality and throughput trade-offs. Aim for about 150 words."),
]

results = []
for name, prompt in PROMPTS:
    t0 = time.time()
    try:
        r = post("/v1/chat/completions", {
            "model": out["health"].get("model") or "strata",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1536,
            "temperature": 0.0,
            "stream": False,
        })
    except Exception as e:
        results.append({"name": name, "error": repr(e)})
        continue
    dt = time.time() - t0
    usage = r.get("usage") or {}
    ct = usage.get("completion_tokens")
    pt = usage.get("prompt_tokens")
    # engine-reported timings, if present
    # "timings" is a FLAT dict at the top level of the response body.
    eng = {}
    if isinstance(r.get("timings"), dict):
        eng = dict(r["timings"])
    for k in ("eval_count", "eval_duration", "prompt_eval_count", "prompt_eval_duration"):
        if k in r:
            eng[k] = r[k]
        elif isinstance(r.get("usage"), dict) and k in r["usage"]:
            eng[k] = r["usage"][k]
    text = ((r.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    results.append({
        "name": name,
        "wall_s": round(dt, 2),
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "tok_s_client": round(ct / dt, 2) if ct else None,
        "engine_timings": eng or None,
        "reasoning_content_len": len(((r.get("choices") or [{}])[0].get("message") or {}).get("reasoning_content") or ""),
        "text_len": len(text),
        "finish_reason": ((r.get("choices") or [{}])[0].get("finish_reason")),
        "text_head": text[:90].replace("\n", " "),
    })

out["probes"] = results

# ---- summary ----
gen = [x["tok_s_client"] for x in results if x.get("tok_s_client")]
out["summary"] = {
    "probes_ok": sum(1 for x in results if not x.get("error")),
    "probes_total": len(results),
    "mean_gen_tok_s": round(sum(gen) / len(gen), 2) if gen else None,
    "total_completion_tokens": sum(x.get("completion_tokens") or 0 for x in results),
}

print(json.dumps(out, indent=2, ensure_ascii=False))