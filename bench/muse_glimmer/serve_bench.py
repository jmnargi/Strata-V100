#!/usr/bin/env python3
"""OpenAI-compatible serving benchmark for strata-muse (DFlash-2 / concurrency / TTFT).

Starts strata-muse with given flags, waits for /health, sends N concurrent chat
completions, records TTFT and output tok/s, then terminates the server.
Inserts a GPU cooldown pause between configurations.
"""
import argparse
import json
import subprocess
import sys
import time
import urllib.request

MODEL = "muse-glimmer-1.5-30b-iq3s"


def gpu_temp():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=5)
        return int(out.strip().splitlines()[0])
    except Exception:
        return -1


def stream_chat(url, obj, timeout=600):
    """Return (first_token_s, decode_s, completion_tokens, prompt_tokens) from SSE stream."""
    req = urllib.request.Request(url, data=json.dumps(obj).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    t_first = None
    t_last = None
    out_toks = 0
    in_toks = 0
    chunk_toks = 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except Exception:
                continue
            usage = chunk.get("usage")
            if usage:
                in_toks = usage.get("prompt_tokens", in_toks)
                out_toks = usage.get("completion_tokens", out_toks)
            choices = chunk.get("choices") or [{}]
            delta = choices[0].get("delta", {})
            text = delta.get("content") or delta.get("reasoning_content") or ""
            if text:
                now = time.time()
                if t_first is None:
                    t_first = now
                t_last = now
                chunk_toks += 1
    if out_toks == 0:
        out_toks = chunk_toks
    ttft = (t_first - t0) if t_first is not None else 0.0
    decode_s = (t_last - t_first) if (t_first is not None and t_last is not None) else 0.0
    return ttft, decode_s, out_toks, in_toks




def wait_health(port, proc, timeout=180):
    url = f"http://127.0.0.1:{port}/health"
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return time.time() - t0
        except Exception:
            time.sleep(1)
    raise TimeoutError("server did not become healthy")


def run_case(exe, model, port, args, prompt_tokens, streams, max_tokens, pause):
    if pause > 0:
        print(f"  cooling {pause}s before case (gpu={gpu_temp()}C)...", flush=True)
        time.sleep(pause)
    cmd = [exe, "--model", model, "--ctx", str(args.ctx), "--kv", args.kv,
           "--host-kv-gb", str(args.host_kv_gb), "--port", str(port)]
    if args.dflash:
        cmd += ["--dflash", args.dflash, "--draft-n", str(args.draft_n)]
    if args.no_pinned:
        cmd += ["--no-pinned"]
    if args.no_fusion:
        cmd += ["--no-fusion"]
    if args.ubatch > 0:
        cmd += ["--n-ubatch", str(args.ubatch)]
    for extra in args.extra.split():
        cmd.append(extra)
    print("  starting:", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=open(args.log, "w"), stderr=subprocess.STDOUT)
    try:
        boot = wait_health(port, p)
        # Build a deterministic long-ish prompt by repeating neutral text; ~4 chars/token.
        base = "The Volta architecture uses DP4A integer dot products for quantized inference. "
        prompt = (base * max(1, prompt_tokens // 14))[:prompt_tokens * 4]
        payload = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                   "max_tokens": max_tokens, "temperature": 0.0, "stream": True,
                   "stream_options": {"include_usage": True}}
        t0 = time.time()
        results = []
        if streams == 1:
            results.append(stream_chat(f"http://127.0.0.1:{port}/v1/chat/completions", payload))
        else:
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=streams) as ex:
                futs = [ex.submit(stream_chat, f"http://127.0.0.1:{port}/v1/chat/completions", payload)
                        for _ in range(streams)]
                results = [f.result() for f in futs]
        repeat_ttft = []
        for _ in range(max(0, getattr(args, "repeat", 1) - 1)):
            r2 = stream_chat(f"http://127.0.0.1:{port}/v1/chat/completions", payload)
            repeat_ttft.append(round(r2[0], 3))
        wall = time.time() - t0
        ttft = max(r[0] for r in results)
        decode_s = max(r[1] for r in results)
        out_toks = sum(r[2] for r in results)
        in_toks = sum(r[3] for r in results)
        decode_rate = (out_toks / streams) / decode_s if decode_s > 0 else 0.0
        print(f"  RESULT boot={boot:.1f}s wall={wall:.2f}s ttft={ttft:.2f}s decode_s={decode_s:.2f}s "
              f"in={in_toks} out={out_toks} decode_tok_s_per_stream={decode_rate:.2f} "
              f"agg_decode_tok_s={out_toks / decode_s if decode_s > 0 else 0:.2f} repeat_ttft={repeat_ttft} temp={gpu_temp()}C",
              flush=True)
        return dict(case=args.name, dflash=bool(args.dflash), draft_n=args.draft_n if args.dflash else 0,
                    streams=streams, prompt_tokens=prompt_tokens, max_tokens=max_tokens,
                    boot_s=round(boot, 2), wall_s=round(wall, 2), ttft_s=round(ttft, 3),
                    decode_s=round(decode_s, 3), in_tokens=in_toks, out_tokens=out_toks,
                    decode_tok_s_per_stream=round(decode_rate, 2),
                    repeat_ttft_s=repeat_ttft,
                    agg_decode_tok_s=round(out_toks / decode_s, 2) if decode_s > 0 else 0,
                    gpu_temp_c=gpu_temp())
    finally:
        p.terminate()
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            p.kill()
        time.sleep(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dflash", default="")
    ap.add_argument("--name", default="serve")
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--kv", default="bf16")
    ap.add_argument("--host-kv-gb", type=int, default=8)
    ap.add_argument("--draft-n", type=int, default=7)
    ap.add_argument("--ubatch", type=int, default=0)
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--no-pinned", action="store_true")
    ap.add_argument("--no-fusion", action="store_true")
    ap.add_argument("--extra", default="", help="space-separated extra flags e.g. '-np 1'")
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--streams", type=int, default=1)
    ap.add_argument("--pause", type=int, default=120)
    ap.add_argument("--log", default="bench/muse_glimmer/serve.log")
    ap.add_argument("--out", default="bench/muse_glimmer/serve_result.json")
    args = ap.parse_args()
    r = run_case(args.exe, args.model, args.port, args,
                 args.prompt_tokens, args.streams, args.max_tokens, args.pause)
    with open(args.out, "w") as f:
        json.dump(r, f, indent=2)
    print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
