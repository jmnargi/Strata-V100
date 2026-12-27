#!/usr/bin/env python3
"""Cooled A/B for additional V100 env/CLI knobs (graph opt, threads, fusion)."""
import argparse, csv, re, subprocess, time

FIELD = re.compile(r"([a-z_]+)=([^\s]+)")

def gpu_temp():
    try:
        return int(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=5).strip().splitlines()[0])
    except Exception:
        return -1

def run_one(exe, model, cfg, timeout=600):
    cmd = [exe, "--model", model, "--ctx", str(cfg["ctx"]), "--kv", "bf16",
           "--bench-pp", str(cfg["pp"]), "--bench-tg", str(cfg["tg"]),
           "--bench-chunk", str(cfg["chunk"])]
    env = None
    if cfg.get("env"):
        import os
        env = os.environ.copy()
        for kv in cfg["env"]:
            k, v = kv.split("=", 1)
            env[k] = v
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    row = dict(cfg); row["rc"] = p.returncode; row["gpu_temp_c"] = gpu_temp()
    row["wall_s"] = round(time.time() - t0, 2)
    for line in p.stdout.splitlines():
        if line.startswith("STRATA_MUSE_BENCH"):
            row.update({k: v for k, v in FIELD.findall(line)})
    print(f"  {cfg['name']:28s} pp={row.get('pp_tok_s','-'):>8s} tg={row.get('tg_tok_s','-'):>7s} "
          f"rc={p.returncode} temp={row['gpu_temp_c']}C", flush=True)
    return row

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="bench/muse_glimmer/ab_env2.csv")
    ap.add_argument("--pause", type=int, default=120)
    args = ap.parse_args()
    cases = [
        dict(name="base-16k",        ctx=16640, pp=16384, tg=64, chunk=1024),
        dict(name="graph_opt1-16k",  ctx=16640, pp=16384, tg=64, chunk=1024,
             env=["GGML_CUDA_GRAPH_OPT=1"]),
        dict(name="nopin+graphopt1", ctx=16640, pp=16384, tg=64, chunk=1024,
             env=["GGML_CUDA_NO_PINNED=1", "GGML_CUDA_GRAPH_OPT=1"]),
        dict(name="nopin-dec64",     ctx=8192,  pp=0,     tg=64, chunk=512,
             env=["GGML_CUDA_NO_PINNED=1"]),
        dict(name="graphopt1-dec64", ctx=8192,  pp=0,     tg=64, chunk=512,
             env=["GGML_CUDA_GRAPH_OPT=1"]),
    ]
    rows = []
    for i, c in enumerate(cases):
        if i > 0 and args.pause > 0:
            print(f"  cooling {args.pause}s (gpu={gpu_temp()}C)...", flush=True)
            time.sleep(args.pause)
        rows.append(run_one(args.exe, args.model, c))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader(); w.writerows(rows)
    print("wrote", args.out, flush=True)

if __name__ == "__main__":
    main()
