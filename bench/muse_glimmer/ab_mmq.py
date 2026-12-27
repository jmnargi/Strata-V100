#!/usr/bin/env python3
"""Cooled A/B benchmark: baseline (dequant+cuBLAS) vs forced fused MMQ on V100."""
import argparse, csv, os, re, subprocess, time

FIELD = re.compile(r"([a-z_]+)=([^\s]+)")

def gpu_temp():
    try:
        return int(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=5).strip().splitlines()[0])
    except Exception:
        return -1

def run_one(exe, model, cfg, timeout=600):
    cmd = [exe, "--model", model, "--ctx", str(cfg["ctx"]), "--kv", cfg["kv"],
           "--bench-pp", str(cfg["pp"]), "--bench-tg", str(cfg["tg"]),
           "--bench-chunk", str(cfg["chunk"])]
    if cfg.get("no_pinned"):
        cmd += ["--no-pinned"]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    row = dict(cfg)
    row["wall_s"] = round(time.time() - t0, 2)
    row["rc"] = p.returncode
    row["gpu_temp_c"] = gpu_temp()
    for line in p.stdout.splitlines():
        if line.startswith("STRATA_MUSE_BENCH"):
            row.update({k: v for k, v in FIELD.findall(line)})
    print(f"  {cfg['variant']:12s} {cfg['name']:22s} pp={row.get('pp_tok_s','-'):>8s} "
          f"tg={row.get('tg_tok_s','-'):>7s} rc={p.returncode} temp={row['gpu_temp_c']}C",
          flush=True)
    return row

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--mmq", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="bench/muse_glimmer/ab_mmq.csv")
    ap.add_argument("--pause", type=int, default=120)
    args = ap.parse_args()
    cases = [
        dict(name="pp4096-c1024", ctx=8192, kv="bf16", pp=4096, tg=32, chunk=1024),
        dict(name="pp16k-c512",   ctx=16640, kv="bf16", pp=16384, tg=32, chunk=512),
        dict(name="pp16k-c1024",  ctx=16640, kv="bf16", pp=16384, tg=32, chunk=1024),
        dict(name="pp16k-c2048",  ctx=16640, kv="bf16", pp=16384, tg=32, chunk=2048),
        dict(name="dec-64",       ctx=8192, kv="bf16", pp=0, tg=64, chunk=512),
        dict(name="pp16k-nopinn", ctx=16640, kv="bf16", pp=16384, tg=32, chunk=1024, no_pinned=True),
    ]
    rows = []
    n = 0
    for c in cases:
        for variant, exe in (("baseline", args.base), ("force_mmq", args.mmq)):
            if n > 0 and args.pause > 0:
                print(f"  cooling {args.pause}s (gpu={gpu_temp()}C)...", flush=True)
                time.sleep(args.pause)
            n += 1
            rows.append(run_one(exe, args.model, dict(c, variant=variant)))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader(); w.writerows(rows)
    print("wrote", args.out, flush=True)

if __name__ == "__main__":
    main()
