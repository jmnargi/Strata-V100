#!/usr/bin/env python3
"""Sweep Muse-Glimmer 1.5 30B prefill/decode configs on the V100 and record results.

Usage:
    python bench/muse_glimmer/sweep.py --exe build-muse-llama/bin/strata-muse.exe \
        --model K:/AIModels/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \
        --out bench/muse_glimmer/results.csv
"""
import argparse
import csv
import os
import re
import subprocess
import sys
import time

FIELD = re.compile(r"([a-z_]+)=([^\s]+)")


def gpu_temp():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=5)
        return int(out.strip().splitlines()[0])
    except Exception:
        return -1


def run_one(exe, model, cfg, timeout):
    cmd = [
        exe, "--model", model,
        "--ctx", str(cfg["ctx"]),
        "--kv", cfg["kv"],
        "--ngl", str(cfg.get("ngl", 99)),
        "--bench-pp", str(cfg["pp"]),
        "--bench-tg", str(cfg["tg"]),
        "--bench-chunk", str(cfg.get("chunk", 2048)),
        "--bench-rep", str(cfg.get("rep", 1)),
    ]
    if cfg.get("batch"):
        cmd += ["--bench-batch", str(cfg["batch"])]
    if cfg.get("kv_swa"):
        cmd += ["--kv-swa", cfg["kv_swa"]]
    if not cfg.get("fa", True):
        cmd += ["--no-flash-attn"]
    if cfg.get("prefix_reuse"):
        cmd += ["--bench-prefix-reuse"]
    env = os.environ.copy()
    for kv_env in cfg.get("env", []):
        k, v = kv_env.split("=", 1)
        env[k] = v
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    wall = time.time() - t0
    row = dict(cfg)
    row["gpu_temp_c"] = gpu_temp()
    row["rc"] = p.returncode
    for line in p.stdout.splitlines():
        if line.startswith("STRATA_MUSE_BENCH"):
            row.update({k: v for k, v in FIELD.findall(line)})
    row["stderr_tail"] = " | ".join(p.stderr.splitlines()[-4:]) if p.returncode else ""
    print(f"  {cfg['name']:38s} pp={row.get('pp_tok_s','?')} tg={row.get('tg_tok_s','?')} "
          f"rc={p.returncode} {wall:.1f}s", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="bench/muse_glimmer/results.csv")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--pause", type=int, default=120,
                    help="seconds to let the V100 cool down between runs (default 120)")
    ap.add_argument("--preset", default="quick",
                    choices=["quick", "full", "context", "hostkv", "env", "kv", "combo", "final16k", "chunk", "batch"])
    args = ap.parse_args()

    if args.preset == "quick":
        configs = [
            dict(name="f16-4k",  ctx=8192,  kv="f16",  pp=4096,  tg=32, chunk=1024),
            dict(name="bf16-4k", ctx=8192,  kv="bf16", pp=4096,  tg=32, chunk=1024),
            dict(name="q8_0-4k", ctx=8192,  kv="q8_0", pp=4096,  tg=32, chunk=1024),
            dict(name="q4_1-4k", ctx=8192,  kv="q4_1", pp=4096,  tg=32, chunk=1024),
            dict(name="f16-nofa-4k", ctx=8192, kv="f16", pp=4096, tg=32, chunk=1024, fa=False),
            dict(name="f16-16k", ctx=16640, kv="f16", pp=16384, tg=32, chunk=1024),
            dict(name="bf16-16k", ctx=16640, kv="bf16", pp=16384, tg=32, chunk=1024),
            dict(name="262k-ctx-smoke", ctx=262144, kv="bf16", pp=4096, tg=32, chunk=2048),
        ]
    elif args.preset == "context":
        configs = []
        for pp in (1024, 4096, 8192, 16384):
            for kv in ("f16", "bf16", "q8_0"):
                configs.append(dict(name=f"{kv}-{pp}", ctx=max(pp + 64, 4096),
                                    kv=kv, pp=pp, tg=32, chunk=1024))
    elif args.preset == "hostkv":
        configs = [
            dict(name="f16-16k-reuse", ctx=16640, kv="f16", pp=16384, tg=32,
                 chunk=1024, prefix_reuse=True),
            dict(name="q8_0-16k-reuse", ctx=16640, kv="q8_0", pp=16384, tg=32,
                 chunk=1024, prefix_reuse=True),
            dict(name="f16-262k-ctx-state", ctx=262144, kv="f16", pp=4096, tg=32,
                 chunk=2048, prefix_reuse=True),
            dict(name="q8_0-262k-ctx-state", ctx=262144, kv="q8_0", pp=4096, tg=32,
                 chunk=2048, prefix_reuse=True),
        ]
    elif args.preset == "final16k":
        configs = [
            dict(name="f16-16k", ctx=16640, kv="f16", pp=16384, tg=64, chunk=1024),
            dict(name="bf16-16k", ctx=16640, kv="bf16", pp=16384, tg=64, chunk=1024),
            dict(name="bf16-16k-nopinned", ctx=16640, kv="bf16", pp=16384, tg=64,
                 chunk=1024, env=["GGML_CUDA_NO_PINNED=1"]),
            dict(name="bf16-16k-nopinned-nofusion", ctx=16640, kv="bf16", pp=16384, tg=64,
                 chunk=1024, env=["GGML_CUDA_NO_PINNED=1", "GGML_CUDA_DISABLE_FUSION=1"]),
        ]
    elif args.preset == "env":
        configs = []
        base = dict(name="base", ctx=16384, kv="f16", pp=8192, tg=32, chunk=2048)
        configs.append(base)
        for name, env in [
            ("force_mmq", ["GGML_CUDA_FORCE_MMQ=1"]),
            ("no_graphs", ["GGML_CUDA_DISABLE_GRAPHS=1"]),
            ("graph_opt0", ["GGML_CUDA_GRAPH_OPT=0"]),
            ("no_fusion", ["GGML_CUDA_DISABLE_FUSION=1"]),
            ("no_pinned", ["GGML_CUDA_NO_PINNED=1"]),
            ("register_host", ["GGML_CUDA_REGISTER_HOST=1"]),
            ("cublas_f16", ["GGML_CUDA_CUBLAS_COMPUTE_TYPE=f16"]),
        ]:
            configs.append(dict(base, name=name, env=env))
    elif args.preset == "kv":
        configs = []
        for kv, swa in [("f16", ""), ("bf16", ""), ("q8_0", ""), ("q4_1", ""),
                        ("f16", "q8_0"), ("q8_0", "f16"), ("bf16", "q8_0")]:
            configs.append(dict(name=f"kv-{kv}-swa-{swa or kv}", ctx=16384,
                                kv=kv, kv_swa=swa, pp=4096, tg=32, chunk=1024))
        configs.append(dict(name="f16-nofa", ctx=16384, kv="f16", pp=4096, tg=32,
                            chunk=1024, fa=False))
    elif args.preset == "combo":
        configs = []
        for env in ([], ["GGML_CUDA_NO_PINNED=1"],
                    ["GGML_CUDA_NO_PINNED=1", "GGML_CUDA_DISABLE_FUSION=1"],
                    ["GGML_CUDA_DISABLE_FUSION=1"]):
            label = "+".join(e.split("=", 1)[0].replace("GGML_CUDA_", "") for e in env) or "base"
            for chunk in (512, 1024, 2048, 4096):
                configs.append(dict(name=f"{label}-c{chunk}", ctx=16384, kv="f16",
                                    pp=4096, tg=32, chunk=chunk, env=env))
    elif args.preset == "chunk":
        configs = [
            dict(name="bf16-16k-c1024", ctx=16640, kv="bf16", pp=16384, tg=64, chunk=1024),
            dict(name="bf16-16k-c2048", ctx=16640, kv="bf16", pp=16384, tg=64, chunk=2048),
            dict(name="bf16-16k-c3072", ctx=16640, kv="bf16", pp=16384, tg=64, chunk=3072),
            dict(name="bf16-16k-c4096", ctx=16640, kv="bf16", pp=16384, tg=64, chunk=4096),
            dict(name="q8_0-16k-c4096", ctx=16640, kv="q8_0", pp=16384, tg=64, chunk=4096),
        ]
    elif args.preset == "batch":
        configs = [
            dict(name="ub3072-b3072",  ctx=16640, kv="bf16", pp=16384, tg=64, chunk=3072),
            dict(name="ub3072-b16384", ctx=16640, kv="bf16", pp=16384, tg=64, chunk=3072, batch=16384),
            dict(name="ub4096-b4096",  ctx=16640, kv="bf16", pp=16384, tg=64, chunk=4096),
            dict(name="ub4096-b16384", ctx=16640, kv="bf16", pp=16384, tg=64, chunk=4096, batch=16384),
        ]
    else:  # full
        configs = []
        for kv in ("f16", "bf16", "q8_0", "q4_1"):
            for kv_swa in ("", "f16", "q8_0"):
                for chunk in (512, 2048, 4096):
                    configs.append(dict(name=f"g-{kv}-s-{kv_swa or kv}-c{chunk}",
                                        ctx=16384, kv=kv, kv_swa=kv_swa,
                                        pp=8192, tg=32, chunk=chunk))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    rows = []
    for i, cfg in enumerate(configs):
        if i > 0 and args.pause > 0:
            print(f"  cooling {args.pause}s (gpu={gpu_temp()}C)...", flush=True)
            time.sleep(args.pause)
        try:
            rows.append(run_one(args.exe, args.model, cfg, args.timeout))
        except subprocess.TimeoutExpired:
            rows.append({**cfg, "rc": -9, "stderr_tail": "timeout"})
    cols = sorted({k for r in rows for k in r.keys()})
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
