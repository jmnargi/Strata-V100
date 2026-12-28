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

Native Strata engine (.strata v3.1 Compact pack on the Volta ncx runtime):

    python tools/nemochonk.py build-native
    python tools/nemochonk.py fetch-pack --build compact --rate 20
    build-nemochonk/ncx.exe run --model K:/AIModels/NemoChonk-Strata/NemoChonk-Nano-95B-A7B-Compact.strata \
        --ids 1,36,3745,...,4 --gen 64 --ctx 8192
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

# Native Strata NemoChonk (.strata v3.1 pack): 35.53 GiB Compact fits the 16 GB V100 + 128 GiB host
# (routed experts ~30.7 GiB stream from RAM; the Ultra pack is 47.22 GiB).
PACK_REPO = "strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata"
PACK_REVISION = "d3b310494081437ae27c6617e733d733ce43a098"
PACK_BUILDS = {
    "compact": ("NemoChonk-Nano-95B-A7B-Compact.strata", 38_153_666_560,
                "27d479070590101277acbeed0efdc0c525b0ee06bbc5b14d464e208560a60812"),
    "ultra": ("NemoChonk-Nano-95B-A7B-Ultra.strata", 50_699_124_736,
              "ee07f145f15acf958082bae3028c328d13b88d1acc2140597dc1cffc2c84eb1c"),
}
PACK_AUX = [
    ("NemoChonk-Nano-95B-A7B-DMTP5.strata", 1_075_544_064,
     "af6e03223b72cf7533fee38bd378751f35c94bb081b6051ea75d68ab227aa86a"),
    ("NemoChonk-Nano-95B-A7B-Vision.strata", 1_742_110_720,
     "61441ddcea8bba6e78495407f3e85ce6b2d04b9c15a16012b664d32c4b7259bf"),
]
# Official ISTA-DASLab GSQ-RCO GGUFs read by the same ncx runtime (smaller expert slabs: IQ2_XS 28.95 GiB file, 25.25 GiB experts).
GSQ_REPO = "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF"
GSQ_REVISION = "e91443894077fb5c48c426c242fe05e277bf9137"
GSQ_BUILDS = {
    "gsq-iq2-xs": ("NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XS.gguf", 31_086_095_968,
                   "4ad38de37c7f537aa6ee4d23699a890f2b1fd05d9c91f53325353e8ebc15997a"),
}
PACK_TOKENIZER = ["tekken.json", "tokenizer.json", "chat_template.jinja", "tokenizer_config.json",
                  "generation_config.json", "config.json", "params.json", "preprocessor_config.json"]
DEFAULT_PACKS = Path("K:/AIModels/NemoChonk-Strata")
NATIVE_DIR = ROOT / "src" / "nemochonk"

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


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fetch_pack_file(repo: str, rev: str, name: str, dest: Path, expected: int, sha: str,
                    rate_mbps: float = 0.0, verify: bool = True) -> Path:
    """Resumable HTTPS download with optional rate limit (MB/s) and SHA-256 check."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size == expected:
        if not verify or _sha256(dest) == sha:
            print(f"  {name}: present ({expected / 1073741824:.2f} GiB)", flush=True)
            return dest
    have = dest.stat().st_size if dest.is_file() else 0
    if have > expected:
        dest.unlink()
        have = 0
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{name}"
    headers = {"User-Agent": "strata-v100-nemochonk/1"}
    if have:
        headers["Range"] = f"bytes={have}-"
    req = urllib.request.Request(url, headers=headers)
    t0 = time.monotonic()
    last = t0
    prev = have
    with urllib.request.urlopen(req, timeout=120) as r:
        mode = "ab" if have and r.status == 206 else "wb"
        with open(dest, mode) as f:
            done = have if mode == "ab" else 0
            prev = done
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
                done += len(b)
                now = time.monotonic()
                if rate_mbps > 0:
                    pause = len(b) / (rate_mbps * 1048576.0) - (now - last)
                    if pause > 0:
                        time.sleep(pause)
                    last = time.monotonic()
                if now - t0 > 5:
                    rate = (done - prev) / (now - t0) / 1048576.0
                    print(f"\r  {name}: {done / 1073741824:.2f}/{expected / 1073741824:.2f} GiB ({rate:.1f} MB/s)",
                          end="", flush=True)
                    t0, prev = now, done
    print(flush=True)
    if dest.stat().st_size != expected:
        raise SystemExit(f"{name}: size {dest.stat().st_size} != expected {expected}")
    if verify:
        got = _sha256(dest)
        if got != sha:
            raise SystemExit(f"{name}: SHA-256 mismatch ({got} != {sha})")
    return dest


def cmd_fetch_pack(a) -> int:
    out = Path(a.out).resolve()
    build = a.build
    if build in GSQ_BUILDS:
        repo, rev, files = GSQ_REPO, GSQ_REVISION, [GSQ_BUILDS[build]]
    elif build in PACK_BUILDS:
        repo, rev, files = PACK_REPO, PACK_REVISION, [PACK_BUILDS[build]]
        if not a.no_aux:
            files += PACK_AUX
    else:
        raise SystemExit(f"unknown build {build!r}; pick from {', '.join([*PACK_BUILDS, *GSQ_BUILDS])}")
    print(f"Fetching {build} into {out}@{rev[:10]} ...", flush=True)
    for name, size, sha in files:
        fetch_pack_file(repo, rev, name, out / name, size, sha,
                        rate_mbps=a.rate, verify=not a.no_verify)
    if not a.no_tokenizer:
        tok = out / "tokenizer"
        for name in PACK_TOKENIZER:
            dest = tok / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.is_file() and dest.stat().st_size > 0:
                continue
            url = f"https://huggingface.co/{PACK_REPO}/resolve/{PACK_REVISION}/tokenizer/{name}"
            req = urllib.request.Request(url, headers={"User-Agent": "strata-v100-nemochonk/1"})
            with urllib.request.urlopen(req, timeout=120) as r:
                dest.write_bytes(r.read())
            print(f"  tokenizer/{name}: {dest.stat().st_size} B", flush=True)
    print(f"pack ready: {out / files[0][0]}")
    return 0


def cmd_build_native(a) -> int:
    """Configure and build src/nemochonk (strata-nemochonk + ncx + nc_unit_test) for Volta sm_70."""
    build = Path(a.build_dir).resolve()
    cmake = find_tool("cmake", r"C:\Program Files\CMake\bin\cmake.exe")
    if not cmake:
        raise SystemExit("cmake not found")
    ninja = find_tool("ninja", r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe",
                      str(ROOT.parent / "ninja.exe"), str(ROOT / "ninja.exe"))
    targets = [t.strip() for t in a.targets.split(",") if t.strip()]
    common = ["-S", str(NATIVE_DIR), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release",
              "-DCMAKE_CUDA_ARCHITECTURES=" + str(a.cuda_arch)]
    if ninja:
        common = common[:4] + ["-G", "Ninja", "-DCMAKE_MAKE_PROGRAM=" + ninja] + common[4:]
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
        ]
        if not a.configure_only:
            lines.append('"' + cmake + '" --build "' + str(build) + '" --target ' + " ".join(targets) + f" -j {a.jobs}")
        bat.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
        run(["cmd.exe", "/c", str(bat)])
        if a.configure_only:
            return 0
    else:
        run([cmake, *common])
        if a.configure_only:
            return 0
        run([cmake, "--build", str(build), "--target", *targets, "-j", str(a.jobs)])
    for t in targets:
        exe = build / (t + (".exe" if os.name == "nt" else ""))
        print(f"built {t}: {exe if exe.is_file() else '(not found)'}")
    return 0


def cmd_repack_trunk(a) -> int:
    """Run the vendored upstream trunk repacker: S8_K fixed trunk tensors -> S4_K / S3_K / MXFP4."""
    script = ROOT / "src" / "nemochonk" / "ncx" / "tools" / "repack_ncx_trunk.py"
    cmd = [sys.executable, str(script), "--src", str(Path(a.src).resolve()), "--out", str(Path(a.out).resolve()),
           "--config", a.config, "--device", a.device]
    if a.orig_dir:
        cmd += ["--orig-dir", str(Path(a.orig_dir).resolve())]
    return run(cmd)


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

    fp_ = sub.add_parser("fetch-pack", help="download the native .strata pack (Compact/Ultra + DMTP5 + Vision + tokenizer)")
    fp_.add_argument("--build", choices=sorted([*PACK_BUILDS, *GSQ_BUILDS]), default="compact",
                     help="compact/ultra .strata pack or gsq-iq2-xs GGUF")
    fp_.add_argument("--out", default=str(DEFAULT_PACKS))
    fp_.add_argument("--rate", type=float, default=20.0, help="download rate limit in MB/s (default 20 to avoid game lag; 0 = unlimited)")
    fp_.add_argument("--no-aux", action="store_true", help="skip the DMTP5 and Vision shards")
    fp_.add_argument("--no-tokenizer", action="store_true")
    fp_.add_argument("--no-verify", action="store_true", help="skip the SHA-256 checks")
    fp_.set_defaults(func=cmd_fetch_pack)

    bn = sub.add_parser("build-native", help="build src/nemochonk (strata-nemochonk, ncx, nc_unit_test) for Volta sm_70")
    bn.add_argument("--build-dir", default=str(ROOT / "build-nemochonk"))
    bn.add_argument("--cuda-arch", default="70", help="CMAKE_CUDA_ARCHITECTURES (default: 70 = V100)")
    bn.add_argument("--nvcc")
    bn.add_argument("--vcvars")
    bn.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    bn.add_argument("--targets", default="ncx,nc_unit_test,strata-nemochonk")
    bn.add_argument("--configure-only", action="store_true")
    bn.set_defaults(func=cmd_build_native)

    rg_ = sub.add_parser("repack-trunk", help="repack Compact/Ultra S8_K trunk tensors (S4_K/S3_K/MXFP4) to free VRAM for the expert pool")
    rg_.add_argument("--src", required=True, help="source .strata pack (Compact or Ultra)")
    rg_.add_argument("--out", required=True, help="output .strata pack path")
    rg_.add_argument("--config", choices=["A", "B", "C", "MX"], required=True,
                     help="A: S4_K GDP+Dense+Shared; B: S4_K all fixed S8_K; C: S3_K all; MX: MXFP4 all")
    rg_.add_argument("--orig-dir", default="", help="original BF16 safetensors dir (avoids S8_K double-quant); needs torch/numpy/zstandard")
    rg_.add_argument("--device", default="cpu", help="torch device (default cpu; needs a CUDA torch build for cuda:0)")
    rg_.set_defaults(func=cmd_repack_trunk)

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
