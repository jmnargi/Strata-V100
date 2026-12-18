#!/usr/bin/env python3
"""tools/nemochonk.py - build, convert, serve and benchmark Mistral 5 Nano (NemoChonk) on a V100.

NemoChonk's architecture (GDP linear attention + DSA sparse MQA, 3-stream wide residuals, MXFP4
latent MoE, MTP) is implemented by llama.cpp at the commit pinned below.  This tool keeps that
checkout separate from the ggml snapshot Strata's own engine uses, converts the official Mistral
checkpoint to GGUF (trunk + MTP head), builds llama-server for Volta (sm_70) and runs a llama.cpp
V100 profile in which the dense trunk is on the GPU and the MXFP4 routed experts live in RAM.

Examples (from the repository root):

    python tools/nemochonk.py fetch
    python tools/nemochonk.py build --cuda-arch 70
    python tools/nemochonk.py convert --model K:/AIModels/NemoChonk-Nano-95B-A7B-Preview \
        --out K:/AIModels/NemoChonk-GGUF
    python tools/nemochonk.py serve --model K:/AIModels/NemoChonk-GGUF/nemochonk-nano-95b-a7b-q8_0.gguf
    python tools/nemochonk.py bench --out bench/results/2026-12-17-nemochonk-v100
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import string
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LLAMA_COMMIT = "80ca635e13fe0baadbb82861e5937b0400ce7ba2"
LLAMA_URL = f"https://github.com/ggml-org/llama.cpp/archive/{LLAMA_COMMIT}.zip"
DEFAULT_LLAMA = ROOT / "third_party" / "llama.cpp-nemochonk"
DEFAULT_BUILD = ROOT / "build-nemochonk"
DEFAULT_PORT = 8080
DEFAULT_CTX = 65536
MODEL_NAME = "nemochonk-nano-95b-a7b-q8_0"

# Reuse the repository's prompt text so NemoChonk rows are comparable to the existing V100 table.
UNIT = (
    "The compute layer interleaves two passes over the model: a prompt pass that reads the "
    "request in large chunks and a token pass that produces one answer token at a time. The "
    "prompt pass borrows cache slots for its chunk buffers, multiplies the experts with "
    "quantized kernels, and streams the next layer's experts while the current layer's "
    "attention runs. The token pass keeps the busiest experts on the graphics card and lets "
    "the CPU finish the rest, so neither waits for the other. The lookup table on the SSD "
    "serves only a few small rows per token, and the small helper model guesses the next few "
    "words while the big model checks them all at once. This is why the same hardware can run "
    "a model that normally needs a server: the work is shared across the whole machine, and "
    "only the parts every token needs stay on the card."
)


def run(cmd: list[str], *, cwd: Path | None = None, env: dict | None = None, check: bool = True) -> int:
    print("+ " + " ".join(str(x) for x in cmd), flush=True)
    rc = subprocess.run([str(x) for x in cmd], cwd=str(cwd) if cwd else None, env=env).returncode
    if check and rc:
        raise SystemExit(rc)
    return rc


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "strata-v100-nemochonk/1"})
    with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        while True:
            b = r.read(8 << 20)
            if not b:
                break
            f.write(b)
            got += len(b)
            if total:
                print(f"\r  {got / 1073741824:.2f}/{total / 1073741824:.2f} GiB", end="", flush=True)
    print()
    part.replace(dest)


def fetch_llama(dest: Path, force: bool = False) -> Path:
    stamp = dest / ".nemochonk-commit"
    if not force and (dest / "src" / "models" / "nemochonk.cpp").is_file() and \
            stamp.is_file() and stamp.read_text().strip() == LLAMA_COMMIT:
        return dest
    if dest.exists() and force:
        shutil.rmtree(dest)
    zip_path = dest.parent / f"llama.cpp-{LLAMA_COMMIT[:7]}.zip"
    if not zip_path.is_file() or zip_path.stat().st_size == 0:
        print(f"Downloading llama.cpp {LLAMA_COMMIT[:7]} ...", flush=True)
        download(LLAMA_URL, zip_path)
    tmp = dest.parent / (dest.name + ".extract")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    print(f"Extracting {zip_path.name} ...", flush=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(tmp)
    roots = [p for p in tmp.iterdir() if p.is_dir()]
    if len(roots) != 1 or not (roots[0] / "src" / "models").is_dir():
        raise SystemExit(f"unexpected archive layout in {zip_path}")
    if dest.exists():
        shutil.rmtree(dest)
    roots[0].replace(dest)
    shutil.rmtree(tmp, ignore_errors=True)
    (dest / ".nemochonk-commit").write_text(LLAMA_COMMIT + "\n", encoding="utf-8")
    return dest


def llama_dir(arg: str | None) -> Path:
    if arg:
        p = Path(arg)
        if not (p / "src" / "models" / "nemochonk.cpp").is_file():
            raise SystemExit(f"{p} has no src/models/nemochonk.cpp; run `fetch` or pass the pinned checkout")
        return p
    local = ROOT / "third_party" / "llama.cpp"
    if (local / "src" / "models" / "nemochonk.cpp").is_file():
        return local
    return fetch_llama(DEFAULT_LLAMA)


def find_tool(name: str, *extra: str | None) -> str | None:
    for c in (*extra, shutil.which(name)):
        if c and Path(c).exists():
            return str(c)
    return None


def find_nvcc(arg: str | None) -> str | None:
    if arg:
        return arg
    env = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
    if env and (Path(env) / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")).exists():
        return str(Path(env) / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc"))
    if os.name == "nt":
        root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
        cands = []
        if root.is_dir():
            for d in sorted(root.glob("v*"), reverse=True):
                exe = d / "bin" / "nvcc.exe"
                if exe.is_file():
                    cands.append(exe)
        if cands:
            return str(cands[0])
    return shutil.which("nvcc")


def find_binary(build_dir: Path, name: str) -> Path:
    exe = name + (".exe" if os.name == "nt" else "")
    cands = [build_dir / "bin" / exe, build_dir / "bin" / "Release" / exe,
             build_dir / "bin" / "RelWithDebInfo" / exe, build_dir / exe]
    for c in cands:
        if c.is_file():
            return c
    for c in build_dir.rglob(exe):
        if "CMakeFiles" not in c.parts:
            return c
    raise SystemExit(f"{name} not found under {build_dir}; run `build` first")


def cmd_fetch(a) -> int:
    p = fetch_llama(Path(a.dir), force=a.force)
    print(f"llama.cpp {LLAMA_COMMIT[:12]} at {p} (src/models/nemochonk.cpp present)")
    return 0


def cmd_build(a) -> int:
    llama = llama_dir(a.llama_dir)
    build = Path(a.build_dir).resolve()

    if not (llama / ".nemochonk-commit").is_file():
        (llama / ".nemochonk-commit").write_text(LLAMA_COMMIT + "\n", encoding="utf-8")

    cmake = find_tool("cmake", r"C:\Program Files\CMake\bin\cmake.exe")
    if not cmake:
        raise SystemExit("cmake not found")
    nvcc = find_nvcc(a.nvcc)
    if a.cuda and not nvcc:
        raise SystemExit("CUDA toolkit nvcc not found; pass --nvcc")
    ninja = find_tool("ninja", str(ROOT.parent / "ninja.exe"), str(ROOT / "ninja.exe"))
    targets = [t.strip() for t in a.targets.split(",") if t.strip()]

    common = [
        "-S", str(llama), "-B", str(build), "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
    ]
    if ninja:
        common += ["-DCMAKE_MAKE_PROGRAM=" + ninja]
    else:
        common = [x for x in common if x != "Ninja"] + ["-DCMAKE_BUILD_TYPE=Release"]
    if a.cuda:
        common += [
            "-DGGML_CUDA=ON",
            "-DCMAKE_CUDA_ARCHITECTURES=" + a.cuda_arch,
            "-DCMAKE_CUDA_COMPILER=" + nvcc,
        ]
    else:
        common += ["-DGGML_CUDA=OFF"]
    common += [
        "-DGGML_NATIVE=ON",
        "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_TOOLS=ON", "-DLLAMA_BUILD_SERVER=ON", "-DLLAMA_BUILD_UI=OFF",
    ]

    if os.name == "nt":
        vcvars = a.vcvars or find_tool(
            "vcvars64.bat",
            r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
            r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
            r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
        )
        if not vcvars:
            raise SystemExit("vcvars64.bat not found; pass --vcvars")
        build.mkdir(parents=True, exist_ok=True)
        bat = build / "configure-build.bat"
        lines = [
            "@echo off",
            f'call "{vcvars}" >nul',
            '"' + cmake + '" ' + " ".join(f'"{x}"' for x in common),
            "if errorlevel 1 exit /b 1",
            '"' + cmake + '" --build "' + str(build) + '" --target ' + " ".join(targets) + f" -j {a.jobs}",
        ]
        bat.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
        run(["cmd.exe", "/c", str(bat)])
    else:
        run([cmake, *common])
        run([cmake, "--build", str(build), "--target", *targets, "-j", str(a.jobs)])

    for t in targets:
        p = find_binary(build, t)
        print(f"built {t}: {p}")
    return 0


def cmd_convert(a) -> int:
    llama = llama_dir(a.llama_dir)
    model = Path(a.model).resolve()
    out_dir = Path(a.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    converter = llama / "convert_hf_to_gguf.py"
    for f in ("params.json", "tekken.json", "consolidated.safetensors.index.json"):
        if not (model / f).is_file():
            raise SystemExit(f"missing {model / f}")

    try:
        import torch  # noqa: F401
        import mistral_common  # noqa: F401
    except ImportError as e:
        req = llama / "requirements" / "requirements-convert_hf_to_gguf.txt"
        raise SystemExit(
            f"converter dependencies missing in {sys.executable} ({e}). Run:\n"
            f"  python -m venv .venv-nemochonk\n"
            f"  .venv-nemochonk/Scripts/python -m pip install -r \"{req}\" \"mistral-common[image]>=2.0.0rc1\"\n"
            f"then run this command with that venv's python."
        )

    name = a.name or f"nemochonk-nano-95b-a7b-{a.outtype}"
    kinds = [("trunk", None, out_dir / f"{name}.gguf"),
             ("mtp", "--mtp", out_dir / f"mtp-{name}.gguf")]
    if a.no_mtp:
        kinds = kinds[:1]
    base = [sys.executable, str(converter), str(model), "--mistral-format",
            "--outtype", a.outtype, "--outfile"]
    if a.outtype == "q8_0":
        base.insert(-1, "--fp8-as-q8")
    manifest = {
        "source": str(model), "llama_cpp_commit": LLAMA_COMMIT,
        "outtype": a.outtype, "fp8_as_q8": a.outtype == "q8_0",
        "targets": {},
    }
    t0 = time.time()
    for kind, flag, out in kinds:
        cmd = base[:-1] + ([flag] if flag else ["--no-nextn"]) + ["--outfile", str(out)]
        if a.dry_run:
            cmd.append("--dry-run")
        if out.is_file() and not a.force:
            print(f"skip {kind}: {out} exists (use --force to rebuild)")
            manifest["targets"][kind] = {"path": str(out), "bytes": out.stat().st_size, "skipped": True}
            continue
        print(f"Converting {kind} -> {out}", flush=True)
        t1 = time.time()
        run(cmd, cwd=llama)
        took = time.time() - t1
        manifest["targets"][kind] = {"path": str(out), "bytes": out.stat().st_size if out.is_file() else 0,
                                     "seconds": round(took, 1)}
        if out.is_file():
            print(f"  {kind}: {out.stat().st_size / 1073741824:.2f} GiB in {took:.0f}s", flush=True)
    manifest["seconds"] = round(time.time() - t0, 1)
    (out_dir / "convert-manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return 0


def serve_argv(a, server: Path, model: Path) -> tuple[list[str], dict]:
    cmd = [str(server), "--model", str(model), "--host", a.host, "--port", str(a.port),
           "--ctx-size", str(a.ctx_size), "--jinja", "--fit", "off", "-np", str(a.parallel)]
    if a.reasoning_effort != "default":
        cmd += ["--reasoning-effort", a.reasoning_effort]
    if a.reasoning_format != "auto":
        cmd += ["--reasoning-format", a.reasoning_format]
    cmd += ["-fa", a.flash_attn]
    if a.cache_type_k:
        cmd += ["-ctk", a.cache_type_k]
    if a.cache_type_v:
        cmd += ["-ctv", a.cache_type_v]
    if a.n_gpu_layers is not None:
        cmd += ["-ngl", str(a.n_gpu_layers)]
    if a.cpu_moe:
        cmd += ["--cpu-moe"]
    if a.n_cpu_moe is not None:
        cmd += ["-ncmoe", str(a.n_cpu_moe)]
    if a.moe_cache_mib:
        cmd += ["--moe-cache-mib", str(a.moe_cache_mib)]
    if a.moe_cache_cpu_share is not None:
        cmd += ["--moe-cache-cpu-share", str(a.moe_cache_cpu_share)]
    if a.moe_cache_fit:
        cmd += ["--moe-cache-fit"]
    if a.load_mode:
        cmd += ["--load-mode", a.load_mode]
    if a.threads is not None:
        cmd += ["-t", str(a.threads)]
    if a.threads_batch is not None:
        cmd += ["-tb", str(a.threads_batch)]
    if a.batch_size is not None:
        cmd += ["-b", str(a.batch_size)]
    if a.ubatch_size is not None:
        cmd += ["-ub", str(a.ubatch_size)]
    if a.cache_ram is not None:
        cmd += ["--cache-ram", str(a.cache_ram)]
    if a.draft:
        draft = Path(a.draft).resolve()
        if not draft.is_file():
            raise SystemExit(f"draft GGUF not found: {draft}; run convert without --no-mtp")
        cmd += ["--spec-draft-model", str(draft), "--spec-type", "draft-mtp",
                "--spec-draft-n-max", str(a.spec_draft_n_max)]
        if a.spec_draft_n_ubatch is not None:
            cmd += ["--spec-draft-n-ubatch", str(a.spec_draft_n_ubatch)]
        if a.draft_cpu_moe:
            cmd += ["--spec-draft-cpu-moe"]
        if a.draft_ngl is not None:
            cmd += ["--spec-draft-ngl", str(a.draft_ngl)]
    if a.tensor_split:
        cmd += ["-ts", a.tensor_split]
    if a.split_mode:
        cmd += ["-sm", a.split_mode]
    if a.main_gpu is not None:
        cmd += ["-mg", str(a.main_gpu)]
    if a.extra:
        cmd += a.extra
    env = dict(os.environ)
    if a.gpus:
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = a.gpus
    return cmd, env


def cmd_serve(a) -> int:
    build = Path(a.build_dir).resolve()
    server = Path(a.server).resolve() if a.server else find_binary(build, "llama-server")
    if a.model:
        model = Path(a.model).resolve()
    else:
        model = Path(a.models).resolve() / f"{MODEL_NAME}.gguf"
    cmd, env = serve_argv(a, server, model)
    if not model.is_file():
        raise SystemExit(f"model GGUF not found: {model}")
    if a.dry_run:
        print(" ".join(f'"{x}"' if " " in x else x for x in cmd))
        if a.gpus:
            print(f"CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={a.gpus}")
        return 0
    print("+ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd, env=env).returncode


# ---------------------------------------------------------------------------------------------- bench
def http_json(url: str, payload=None, timeout: float = 60.0):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    return json.loads(raw.decode("utf-8"))


def gpu_temperature():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        if out:
            return float(out[0].strip())
    except Exception:
        pass
    return None


def cooldown_to(limit_c: float, timeout_s: float) -> None:
    if limit_c <= 0:
        return
    t0 = time.time()
    first = True
    while time.time() - t0 < timeout_s:
        t = gpu_temperature()
        if t is None or t <= limit_c:
            if not first:
                print(f"  cooled to {t:.0f} C in {time.time() - t0:.1f}s", flush=True)
            return
        if first:
            print(f"  cooling {t:.0f} -> {limit_c:.0f} C ...", flush=True)
            first = False
        time.sleep(5)


def fresh_head(rng: random.Random) -> str:
    return "[benchmark-" + "".join(rng.choices(string.ascii_lowercase + string.digits, k=16)) + "]\n\n"


def gpu_sampler(stop: threading.Event, stats: dict):
    while not stop.wait(0.5):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used,temperature.gpu,power.draw,utilization.gpu",
                 "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            continue
        for line in out.splitlines():
            f = [x.strip() for x in line.split(",")]
            if len(f) < 4:
                continue

            def val(s):
                try:
                    return float(s)
                except ValueError:
                    return None
            vram, temp, power, util = (val(x) for x in f[:4])
            if vram is not None:
                stats["max_vram_mib"] = max(stats.get("max_vram_mib", 0), int(vram))
            if temp is not None:
                stats["max_temp_c"] = max(stats.get("max_temp_c", 0.0), temp)
            if power is not None:
                stats["max_power_w"] = max(stats.get("max_power_w", 0.0), power)
            if util is not None:
                stats["max_gpu_util"] = max(stats.get("max_gpu_util", 0.0), util)


def cmd_bench(a) -> int:
    base = a.base.rstrip("/")
    known = http_json(f"{base}/v1/models", timeout=30)
    model = a.model or known["data"][0]["id"]
    rng = random.Random(a.seed) if a.seed is not None else random.Random()
    targets = [int(x) for x in a.targets.split(",") if x.strip()]
    out_dir = Path(a.out).resolve() if a.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    stop = threading.Event()
    if a.monitor:
        threading.Thread(target=gpu_sampler, args=(stop, stats), daemon=True).start()

    def n_tokens_chat(content: str) -> int:
        body = {"model": model, "messages": [{"role": "user", "content": content}],
                "reasoning_effort": a.reasoning_effort}
        r = http_json(f"{base}/v1/chat/completions/input_tokens", body, timeout=120)
        return int(r["input_tokens"])

    # content token count per UNIT (cheap tokenize endpoint, independent of the chat template)
    def n_tokens_raw(s: str) -> int:
        r = http_json(f"{base}/tokenize", {"content": s, "add_special": True}, timeout=60)
        return len(r["tokens"])

    head0 = fresh_head(rng)
    unit_toks = max(1, n_tokens_raw(head0 + UNIT) - n_tokens_raw(head0))
    rows = []
    print(f"model={model} unit_tokens={unit_toks} targets={targets}", flush=True)
    for target in targets:
        for rep in range(a.repeats):
            head = fresh_head(rng)
            # find largest n with templated prompt tokens <= target
            lo, hi = 0, max(1, target // unit_toks + 2)
            def count_with(n):
                return n_tokens_chat(head + UNIT * n)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if count_with(mid) <= target:
                    lo = mid
                else:
                    hi = mid - 1
            n = lo
            content = head + UNIT * n
            prompt_tokens = count_with(n)
            body = {
                "model": model,
                "messages": [{"role": "user", "content": content}],
                "max_tokens": a.max_tokens,
                "temperature": a.temperature,
                "top_p": 1.0,
                "stream": False,
                "ignore_eos": not a.allow_eos,
                "reasoning_effort": a.reasoning_effort,
            }
            print(f"target={target} rep={rep + 1}/{a.repeats} prompt_tokens={prompt_tokens} "
                  f"content_tokens={n_tokens_raw(content)} ...", flush=True)
            cooldown_to(a.cooldown_temp, a.cooldown_timeout)
            t0 = time.time()
            res = http_json(f"{base}/v1/chat/completions", body, timeout=a.timeout)
            wall = time.time() - t0
            tm = res.get("timings") or {}
            usage = res.get("usage") or {}
            row = {
                "target": target, "repeat": rep + 1, "prompt_tokens": int(usage.get("prompt_tokens", prompt_tokens)),
                "completion_tokens": int(usage.get("completion_tokens", tm.get("predicted_n", 0))),
                "wall_s": round(wall, 3),
                "prompt_per_second": tm.get("prompt_per_second"),
                "prompt_ms": tm.get("prompt_ms"),
                "predicted_per_second": tm.get("predicted_per_second"),
                "predicted_ms": tm.get("predicted_ms"),
                "finish_reason": (res.get("choices") or [{}])[0].get("finish_reason"),
                "response_head": (((res.get("choices") or [{}])[0].get("message") or {}).get("content") or "")[:160],
            }
            rows.append(row)
            print("  " + json.dumps(row, ensure_ascii=False), flush=True)
            if out_dir:
                (out_dir / "rows.jsonl").open("a", encoding="utf-8").write(json.dumps(row, ensure_ascii=False) + "\n")
    stop.set()
    summary = {
        "model": model, "targets": targets, "max_tokens": a.max_tokens,
        "temperature": a.temperature, "reasoning_effort": a.reasoning_effort,
        "seed": a.seed, "rows": rows, "gpu": stats,
    }
    if out_dir:
        (out_dir / "bench.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print("\nsummary (medians per target):")
    for target in targets:
        rr = [r for r in rows if r["target"] == target and r["prompt_per_second"]]
        if not rr:
            continue
        pp = sorted(r["prompt_per_second"] for r in rr)[len(rr) // 2]
        tp = sorted(r["predicted_per_second"] for r in rr if r["predicted_per_second"]) or [0]
        pt = sorted(r["prompt_tokens"] for r in rr)[len(rr) // 2]
        print(f"  {target:>6}: prompt {pt} tok, prefill {pp:8.2f} tok/s, decode {sorted(tp)[len(tp) // 2]:7.2f} tok/s")
    if stats:
        print("gpu peak: " + json.dumps(stats))
    return 0


def cmd_doctor(a) -> int:
    print("python:", sys.executable, sys.version.split()[0])
    for mod in ("torch", "mistral_common", "safetensors", "numpy"):
        try:
            m = __import__(mod)
            print(f"  {mod}: {getattr(m, '__version__', 'ok')}")
        except Exception as e:
            print(f"  {mod}: MISSING ({e})")
    print("cmake:", find_tool("cmake", r"C:\Program Files\CMake\bin\cmake.exe"))
    print("ninja:", find_tool("ninja", str(ROOT.parent / "ninja.exe")))
    print("nvcc:", find_nvcc(None))
    p = Path(a.llama_dir) if a.llama_dir else DEFAULT_LLAMA
    print("llama.cpp:", p, "present" if (p / "src" / "models" / "nemochonk.cpp").is_file() else "not fetched")
    print("build dir:", DEFAULT_BUILD)
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
        for line in out.splitlines():
            print("gpu:", line)
    except Exception as e:
        print("gpu: nvidia-smi unavailable", e)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="download the pinned llama.cpp checkout")
    f.add_argument("--dir", default=str(DEFAULT_LLAMA))
    f.add_argument("--force", action="store_true")
    f.set_defaults(func=cmd_fetch)

    b = sub.add_parser("build", help="configure and build llama-server/llama-cli/llama-bench")
    b.add_argument("--llama-dir")
    b.add_argument("--build-dir", default=str(DEFAULT_BUILD))
    b.add_argument("--cuda", action="store_true", default=True)
    b.add_argument("--no-cuda", dest="cuda", action="store_false")
    b.add_argument("--cuda-arch", default="70", help="CMAKE_CUDA_ARCHITECTURES (default: 70 = V100)")
    b.add_argument("--nvcc")
    b.add_argument("--vcvars")
    b.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    b.add_argument("--targets", default="llama-server,llama-cli,llama-bench")
    b.set_defaults(func=cmd_build)

    c = sub.add_parser("convert", help="convert the official Mistral checkpoint to GGUF (trunk + MTP)")
    c.add_argument("--model", required=True, help="directory with params.json, tekken.json, consolidated-*.safetensors")
    c.add_argument("--out", required=True)
    c.add_argument("--llama-dir")
    c.add_argument("--outtype", choices=["q8_0", "bf16", "f16", "auto"], default="q8_0")
    c.add_argument("--name", default=None, help="output name stem (default: nemochonk-nano-95b-a7b-<outtype>)")
    c.add_argument("--no-mtp", action="store_true")
    c.add_argument("--force", action="store_true")
    c.add_argument("--dry-run", action="store_true")
    c.set_defaults(func=cmd_convert)

    s = sub.add_parser("serve", help="launch llama-server with the V100 profile")
    s.add_argument("--server", help="llama-server binary (default: found in --build-dir)")
    s.add_argument("--build-dir", default=str(DEFAULT_BUILD))
    s.add_argument("--model", help="target GGUF (default: --models/<name>.gguf)")
    s.add_argument("--models", default=str(ROOT / "models" / "nemochonk"))
    s.add_argument("--draft", help="MTP draft GGUF; enables 3-token draft-mtp speculating")
    s.add_argument("--spec-draft-n-max", type=int, default=3)
    s.add_argument("--spec-draft-n-ubatch", type=int,
                   help="draft physical batch; keep small (e.g. 256) to fit the V100 16 GB with -ub 12288")
    s.add_argument("--draft-cpu-moe", action="store_true")
    s.add_argument("--draft-ngl", type=int)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=DEFAULT_PORT)
    s.add_argument("--ctx-size", type=int, default=DEFAULT_CTX)
    s.add_argument("--parallel", type=int, default=1)
    s.add_argument("--gpus", help="CUDA_VISIBLE_DEVICES list, e.g. 0 or 0,1")
    s.add_argument("--tensor-split", help="llama.cpp -ts proportions, e.g. 3,1")
    s.add_argument("--split-mode", choices=["none", "layer", "row", "tensor"])
    s.add_argument("--main-gpu", type=int)
    s.add_argument("--n-gpu-layers", type=int, default=99)
    s.add_argument("--cpu-moe", action="store_true", default=True)
    s.add_argument("--no-cpu-moe", dest="cpu_moe", action="store_false")
    s.add_argument("--n-cpu-moe", type=int)
    s.add_argument("--moe-cache-mib", type=int, default=2048,
                   help="VRAM cache for host-resident MXFP4 experts (default: 2048, the x16 V100 sweet spot)")
    s.add_argument("--moe-cache-cpu-share", type=float)
    s.add_argument("--moe-cache-fit", action="store_true")
    s.add_argument("--load-mode", choices=["auto", "none", "mmap", "mlock", "mmap+mlock", "dio"],
                   default="none", help="llama.cpp --load-mode (default: none, full RAM load)")
    s.add_argument("--flash-attn", choices=["auto", "on", "off"], default="auto")
    s.add_argument("--cache-type-k", default="f16")
    s.add_argument("--cache-type-v", default="f16")
    s.add_argument("--threads", type=int)
    s.add_argument("--threads-batch", type=int)
    s.add_argument("--batch-size", type=int, default=12288,
                   help="logical batch (default: 12288; the safe 16 GB V100 prefill profile)")
    s.add_argument("--ubatch-size", type=int, default=12288,
                   help="physical batch: expert reuse across tokens (default: 12288)")
    s.add_argument("--cache-ram", type=int)
    s.add_argument("--reasoning-effort", default="default",
                   choices=["default", "low", "high", "max"])
    s.add_argument("--reasoning-format", default="auto", choices=["auto", "none", "deepseek", "deepseek-legacy"])
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("extra", nargs=argparse.REMAINDER)
    s.set_defaults(func=cmd_serve)

    m = sub.add_parser("bench", help="benchmark a running llama-server (OpenAI chat endpoint)")
    m.add_argument("--base", default=f"http://127.0.0.1:{DEFAULT_PORT}")
    m.add_argument("--model")
    m.add_argument("--targets", default="2048,4096,8192,16384,32768,65280")
    m.add_argument("--max-tokens", type=int, default=64)
    m.add_argument("--repeats", type=int, default=1)
    m.add_argument("--temperature", type=float, default=0.0)
    m.add_argument("--reasoning-effort", default="low", choices=["low", "high", "max", "none"])
    m.add_argument("--allow-eos", action="store_true",
                   help="allow the model to stop early (default: ignore EOS so every row decodes --max-tokens)")
    m.add_argument("--seed", type=int)
    m.add_argument("--cooldown-temp", type=float, default=0.0,
                   help="wait for the GPU to cool to this temperature before each request (default: 0 = off)")
    m.add_argument("--cooldown-timeout", type=float, default=300.0)
    m.add_argument("--timeout", type=float, default=7200.0)
    m.add_argument("--out")
    m.add_argument("--monitor", action="store_true")
    m.set_defaults(func=cmd_bench)

    d = sub.add_parser("doctor", help="print toolchain and device checks")
    d.add_argument("--llama-dir")
    d.set_defaults(func=cmd_doctor)
    return ap


def main() -> int:
    ap = build_parser()
    a = ap.parse_args()
    if getattr(a, "extra", None) and a.extra and a.extra[0] == "--":
        a.extra = a.extra[1:]
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
