#!/usr/bin/env python3
"""Cooled A/B: baseline vs coalesced IQ3 dequant kernels."""
import csv, os, re, subprocess, time

FIELD = re.compile(r"([a-z_]+)=([^\s]+)")
MODEL = "K:/AIModels/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf"

def gpu_temp():
    try:
        return int(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=5).strip().splitlines()[0])
    except Exception:
        return -1

def run_one(exe, name, pp, tg, chunk):
    cmd = [exe, "--model", MODEL, "--ctx", "16640", "--kv", "bf16",
           "--bench-pp", str(pp), "--bench-tg", str(tg), "--bench-chunk", str(chunk)]
    env = os.environ.copy()
    env["PATH"] = os.path.dirname(exe) + ";" + env["PATH"]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=env)
    row = dict(name=name, pp=pp, tg=tg, chunk=chunk, rc=p.returncode,
               wall_s=round(time.time() - t0, 2), gpu_temp_c=gpu_temp())
    for line in p.stdout.splitlines():
        if line.startswith("STRATA_MUSE_BENCH"):
            row.update({k: v for k, v in FIELD.findall(line)})
    print(f"  {name:28s} pp={row.get('pp_tok_s','-'):>8s} tg={row.get('tg_tok_s','-'):>7s} "
          f"rc={p.returncode} temp={row['gpu_temp_c']}C", flush=True)
    return row

def main():
    base = "C:/Users/Jonathan/Desktop/Strata-V100/build-muse-llama/base_bin/strata-muse.exe"
    opt  = "C:/Users/Jonathan/Desktop/Strata-V100/build-muse-llama/bin/strata-muse.exe"
    cases = [("base_pp16k_c3072", base, 16384, 64, 3072),
             ("opt_pp16k_c3072",  opt,  16384, 64, 3072),
             ("base_pp16k_c4096", base, 16384, 64, 4096),
             ("opt_pp16k_c4096",  opt,  16384, 64, 4096),
             ("base_dec64",       base, 0,     64, 512),
             ("opt_dec64",        opt,  0,     64, 512)]
    rows = []
    for i, (name, exe, pp, tg, chunk) in enumerate(cases):
        if i > 0:
            print(f"  cooling 120s (gpu={gpu_temp()}C)...", flush=True)
            time.sleep(120)
        rows.append(run_one(exe, name, pp, tg, chunk))
    with open("bench/muse_glimmer/ab_dequant.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader(); w.writerows(rows)
    print("wrote ab_dequant.csv", flush=True)

if __name__ == "__main__":
    main()
