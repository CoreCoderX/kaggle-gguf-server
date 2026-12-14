#!/usr/bin/env python3
"""
kat_setup.py
============

Run a GGUF model with llama.cpp + CUDA on a Kaggle T4x2 notebook and expose it
through a Cloudflare quick tunnel, so OpenCode (or any OpenAI-compatible client)
can use it.

Usage (inside a Kaggle notebook cell):

    !python kat_setup.py                 # KAT / Qwen3.6-class coder, ctx 131072
    !python kat_setup.py --status        # is it running? GPU in use?
    !python kat_setup.py --stop          # stop server + tunnel
    !python kat_setup.py --ctx 32768     # smaller context if you hit OOM
    !python kat_setup.py --preset qwen4  # Qwen4-35B-A3B (sparse MoE + engram)
    !python kat_setup.py --list-models   # what .gguf files are already cached
    !python kat_setup.py --download URL  # fetch a .gguf (repeatable), size-checked

Presets
-------
`--preset` selects the sampling / offload flags that a model family expects.
The default `kat` preset is unchanged from earlier releases.

  kat    Qwen3.6-class coders (KAT-Coder, Qwen3.6-*, Tiel).
         Defaults, reasoning not preserved between turns.

  qwen4  Qwen4-35B-A3B: 35B total / 3B active MoE, plus a ~20B n-gram
         ("PLE" / engram) table. Sampling follows Qwen's published values.
         The engram table is a lookup, not compute, so it is kept in system
         RAM with -ot per_layer_token_embd=CPU. If VRAM is still tight, add
         --n-cpu-moe 20 to move routed experts to RAM as well.

Why this script exists
----------------------
Every non-obvious failure we hit is handled here:

1. Kaggle images ship CUDA 13, but llama.cpp's prebuilt CUDA binaries need
   CUDA 12 runtime libs (libcudart.so.12, libcublas.so.12, libcublasLt.so.12).
   -> We download llama.cpp's matching `cudart-...` archive too.

2. That archive extracts into its OWN SUBDIRECTORY, so the loader still can't
   find the libs.
   -> We locate the directory with glob() and put it on LD_LIBRARY_PATH.

3. `-ngl 99` does nothing if the CUDA backend fails to load: llama.cpp silently
   falls back to CPU (GPU memory 0 MiB, CPU pegged).
   -> We run `ldd` and refuse to start if a lib is missing.

4. The model is a reasoner: with a small max_tokens the reply has empty
   `content` and everything lands in `reasoning_content`.
   -> Documented in README, and `--no-reasoning-preserve` is on for `kat`.

5. Cloudflare quick tunnel URLs change on every restart.
   -> The URL is printed in a copy-paste block at the end.

6. Jupyter/Kaggle kills a cell's process group when the cell finishes, which
   used to kill llama-server and cloudflared silently right after they
   started.
   -> Both are launched with start_new_session=True.

Tested with: llama.cpp b13171, ubuntu-cuda-12.8-x64, T4 x2, 128k context.
"""

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request

DEFAULT_BUILD = "b13171"
LLAMA_DIR = "/kaggle/temp/llama"
WORK_DIR = "/kaggle/temp"
MODELS_DIR = os.path.join(WORK_DIR, "models")
SERVER_LOG = os.path.join(WORK_DIR, "server.log")
TUNNEL_LOG = os.path.join(WORK_DIR, "tunnel.log")
API_KEY = "sk-local"
ALIAS = "kat-coder-v2.5"
PORT = 8080


# --------------------------------------------------------------------------- #
# presets
# --------------------------------------------------------------------------- #
PRESETS = {
    # Unchanged from earlier releases: this is what has been proven end to end.
    "kat": {
        "desc": "Qwen3.6-class coder (KAT-Coder, Qwen3.6-*, Tiel)",
        "sampling": [],
        "extra": ["--jinja", "--no-reasoning-preserve"],
        "ub": "512",
        "tensor_split": "1,1",
        "split_mode": None,
        "expert_offload": [],
    },
    # Qwen4-35B-A3B. Sampling values are the ones Qwen publishes; llama.cpp's
    # defaults (min-p 0.05, repeat-penalty 1.1) degrade this model.
    "qwen4": {
        "desc": "Qwen4-35B-A3B (sparse MoE + PLE engram table)",
        "sampling": [
            "--temp", "1.0", "--top-p", "0.95", "--top-k", "20",
            "--min-p", "0.0", "--repeat-penalty", "1.0",
        ],
        "extra": ["--jinja", "--no-mmproj", "--reasoning", "on"],
        "ub": "256",
        "tensor_split": "1,1",
        "split_mode": "layer",
        # The n-gram table is a lookup, not a matmul, so RAM is the right home
        # for it and it costs almost nothing in speed.
        "expert_offload": ["-ot", "per_layer_token_embd=CPU"],
    },
}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def sh(cmd, check=False):
    """Run a shell command, return stdout+stderr as text."""
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"command failed: {cmd}\n{p.stdout}\n{p.stderr}")
    return (p.stdout or "") + (p.stderr or "")


def log(msg):
    """Every line is timestamped so a restored cell output can't look live."""
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}Z] {msg}", flush=True)


def kill_all(pattern):
    sh(f"pkill -9 -f '{pattern}' 2>/dev/null; true")
    time.sleep(1)


def port_in_use(port):
    return str(port) in sh(f"fuser {port}/tcp 2>/dev/null || true")


# --------------------------------------------------------------------------- #
# toolchain
# --------------------------------------------------------------------------- #
def download(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 1_000_000:
        log(f"  cached: {os.path.basename(dest)}")
        return
    log(f"  downloading {os.path.basename(dest)} ...")
    urllib.request.urlretrieve(url, dest)
    log(f"  got {os.path.getsize(dest) / 1e6:.0f} MB")


def ensure_toolchain(build):
    """Download + extract llama.cpp CUDA build AND its cudart archive."""
    os.makedirs(LLAMA_DIR, exist_ok=True)
    base = f"https://github.com/ggml-org/llama.cpp/releases/download/{build}/"

    names = [
        f"llama-{build}-bin-ubuntu-cuda-12.8-x64.tar.gz",
        f"cudart-llama-{build}-bin-ubuntu-cuda-12.8-x64.tar.gz",
    ]

    for name in names:
        path = os.path.join(WORK_DIR, name)
        download(base + name, path)
        # ALWAYS extract: a stale `if not found: skip` guard is what left us
        # without the CUDA libs in the first place.
        with tarfile.open(path) as t:
            if hasattr(tarfile, "data_filter"):
                t.extractall(LLAMA_DIR, filter="data")
            else:
                t.extractall(LLAMA_DIR)

    servers = glob.glob(os.path.join(LLAMA_DIR, "**/llama-server"), recursive=True)
    if not servers:
        raise SystemExit("llama-server not found after extraction")
    server = servers[0]

    backends = glob.glob(os.path.join(LLAMA_DIR, "**/libggml-cuda.so"), recursive=True)
    if not backends:
        raise SystemExit(
            "libggml-cuda.so missing: this is a CPU-only build.\n"
            "Use the ubuntu-cuda-12.8-x64 archive, not the plain ubuntu-x64 one."
        )

    # the cudart archive extracts into a subdirectory -> find it explicitly
    lib_dirs = sorted(
        {os.path.dirname(p) for p in
         glob.glob(os.path.join(WORK_DIR, "**/libcudart.so.12*"), recursive=True)}
    )
    if not lib_dirs:
        raise SystemExit("libcudart.so.12 not found anywhere under /kaggle/temp")

    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        [os.path.dirname(server), *lib_dirs, env.get("LD_LIBRARY_PATH", "")]
    )

    missing = sh(
        f"LD_LIBRARY_PATH='{env['LD_LIBRARY_PATH']}' "
        f"ldd {backends[0]} | grep 'not found' || true"
    ).strip()
    if missing:
        raise SystemExit(
            "CUDA backend still cannot load:\n" + missing +
            "\nFix: install the missing CUDA 12 libs, or use the cuda-13.5 build."
        )

    log("  CUDA backend resolves all libraries OK")
    return server, env


# --------------------------------------------------------------------------- #
# model downloads
# --------------------------------------------------------------------------- #
def remote_size(url):
    """Content-Length of a URL, or 0 if the server won't say."""
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as r:
            return int(r.headers.get("Content-Length") or 0)
    except Exception as e:
        log(f"  note: no size check for this URL ({type(e).__name__})")
        return 0


def download_files(urls, dest_dir):
    """Fetch .gguf files with curl (-f so HTTP errors don't save an error page)."""
    os.makedirs(dest_dir, exist_ok=True)
    for url in urls:
        name = url.split("?")[0].rstrip("/").split("/")[-1]
        dest = os.path.join(dest_dir, name)
        expected = remote_size(url)

        if os.path.exists(dest) and expected and os.path.getsize(dest) == expected:
            log(f"  cached: {name} ({expected / 1e9:.2f} GB)")
            continue

        log(f"  downloading {name} ...")
        rc = subprocess.call(
            ["curl", "-L", "-f", "--retry", "5", "-C", "-", "--progress-bar",
             "-o", dest, url]
        )
        if rc != 0:
            raise SystemExit(
                f"download failed: {url}\n"
                "A 404 usually means the filename is wrong (check dots vs dashes)."
            )

        got = os.path.getsize(dest)
        if expected and got != expected:
            raise SystemExit(
                f"size mismatch for {name}: got {got}, expected {expected}.\n"
                "Re-run to resume; if it keeps failing the file is truncated."
            )
        log(f"  got {name} ({got / 1e9:.2f} GB)")


# --------------------------------------------------------------------------- #
# model discovery
# --------------------------------------------------------------------------- #
def find_model(explicit):
    if explicit:
        if os.path.exists(explicit):
            return explicit
        # The path may not match what --download actually saved (it keeps the
        # HuggingFace filename). Try the same basename anywhere under WORK_DIR,
        # then fall back to the only cached model if there is exactly one.
        same = glob.glob(
            os.path.join(WORK_DIR, "**", os.path.basename(explicit)), recursive=True
        )
        if len(same) == 1:
            log(f"  --model {explicit} not found; using {same[0]}")
            return same[0]
        if len(same) > 1:
            raise SystemExit(
                f"{len(same)} files are named {os.path.basename(explicit)}:\n"
                + "\n".join(same)
                + "\nPass the full path you want."
            )
        cached = glob.glob(os.path.join(WORK_DIR, "**/*.gguf"), recursive=True)
        if len(cached) == 1:
            log(f"  --model {explicit} not found; using the only cached model:")
            log(f"    {cached[0]}")
            return cached[0]
        raise SystemExit(
            f"model not found: {explicit}\n"
            f"{len(cached)} .gguf file(s) are cached - see --list-models"
        )

    # preferred: a private Kaggle dataset mounted under /kaggle/input
    hits = []
    for pattern in ("/kaggle/input/**/*.gguf", os.path.join(WORK_DIR, "**/*.gguf")):
        hits = glob.glob(pattern, recursive=True)
        if hits:
            break

    if hits:
        hits.sort(key=lambda p: os.path.getsize(p), reverse=True)
        if len(hits) > 1:
            log(f"  {len(hits)} .gguf files found, using the largest:")
            for p in hits[:6]:
                log(f"    {os.path.getsize(p) / 1e9:6.2f} GB  {p}")
            log("  (pass --model /path/to/file.gguf to pick a different one)")
        return hits[0]

    raise SystemExit(
        "No .gguf found.\n"
        "Best practice: upload the model as a PRIVATE Kaggle dataset and attach it;\n"
        "it then appears under /kaggle/input/<dataset>/*.gguf.\n"
        "Or pass --model /path/to/model.gguf\n"
        "Or fetch one now: --download <huggingface resolve URL>"
    )


def cmd_list_models():
    hits = sorted(
        glob.glob(os.path.join(WORK_DIR, "**/*.gguf"), recursive=True),
        key=os.path.getsize, reverse=True,
    )
    if not hits:
        print(f"no .gguf files under {WORK_DIR}")
        return
    print(f"{len(hits)} .gguf file(s) under {WORK_DIR}:\n")
    total = 0
    for p in hits:
        sz = os.path.getsize(p)
        total += sz
        print(f"{sz / 1e9:7.2f} GB  {p}")
    print(f"\ntotal: {total / 1e9:.2f} GB")
    print("\nchoose one with:  --model <path>")


# --------------------------------------------------------------------------- #
# server
# --------------------------------------------------------------------------- #
def build_server_cmd(server, model, ctx, alias, opts):
    """Assemble the llama-server argv. Kept separate so it can be unit-tested."""
    preset = PRESETS[opts.preset]

    cmd = [
        server, "-m", model,
        "--alias", alias,
        "--host", "0.0.0.0", "--port", str(PORT),
        "--api-key", API_KEY,
        "-ngl", "99",                     # 0 is the default and means CPU-only!
        "--tensor-split", preset["tensor_split"],   # spread across both T4s
        "-fa", "on",
        "-c", str(ctx),
        "-ctk", "q8_0", "-ctv", "q8_0",   # quantized KV cache
        "-b", "2048", "-ub", str(opts.ub or preset["ub"]),
        "--parallel", "1", "--threads", "4",
    ]

    if preset["split_mode"]:
        cmd += ["-sm", preset["split_mode"]]

    # preset-specific behaviour: sampling, reasoning, vision suppression
    cmd += preset["extra"]
    cmd += preset["sampling"]

    # keep the lookup table (and optionally the experts) out of VRAM
    if not opts.no_expert_offload:
        cmd += preset["expert_offload"]

    if opts.n_cpu_moe is not None:
        cmd += ["--n-cpu-moe", str(opts.n_cpu_moe)]
    if opts.moe_cache_mib is not None:
        cmd += ["--moe-cache-mib", str(opts.moe_cache_mib)]

    # extra GGUF shards (Qwen4's separate engram / PLE table)
    if opts.ple:
        if not os.path.exists(opts.ple):
            raise SystemExit(f"--ple file not found: {opts.ple}")
        cmd += ["--ple", opts.ple]

    # LoRA adapter, optionally scaled:  --lora adapter.gguf:0.75
    # rpartition so a Windows drive letter (C:\...) isn't mistaken for a scale.
    if opts.lora:
        path, scale = opts.lora, None
        head, _, tail = opts.lora.rpartition(":")
        if head and tail and re.fullmatch(r"\d*\.?\d+", tail):
            path, scale = head, tail
        if not os.path.exists(path):
            raise SystemExit(f"--lora file not found: {path}")
        cmd += ["--lora-scaled", f"{path}:{scale}" if scale else path]

    if opts.reasoning_budget is not None:
        cmd += ["--reasoning-budget", str(opts.reasoning_budget)]

    if opts.no_kv_offload:
        cmd.append("--no-kv-offload")    # KV cache in RAM, for large contexts

    return cmd


def start_server(server, env, model, ctx, alias, opts):
    kill_all("llama-server")
    if port_in_use(PORT):
        sh(f"fuser -k {PORT}/tcp 2>/dev/null; true")
        time.sleep(2)

    gpu = sh("nvidia-smi --query-gpu=name --format=csv,noheader || true").strip()
    if not gpu:
        raise SystemExit("No GPU visible: attach 'GPU T4 x2' to this notebook.")
    log(f"  GPU: {gpu.replace(chr(10), ', ')}")

    cmd = build_server_cmd(server, model, ctx, alias, opts)

    log(f"  launching (preset={opts.preset}, ctx={ctx}) ...")
    logf = open(SERVER_LOG, "w")
    # start_new_session=True detaches llama-server into its own session.
    # Without it the process inherits the notebook shell's process group, and
    # Jupyter/Kaggle kills that group when the cell finishes - which looks
    # exactly like "server started, then silently vanished".
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env,
                            start_new_session=True)

    txt = ""
    for _ in range(180):                 # up to 15 minutes
        time.sleep(5)
        try:
            txt = open(SERVER_LOG, errors="replace").read()
        except OSError:
            continue
        # llama.cpp versions differ: "server is listening" vs
        # "server_on_li: listening on http://...". Match broadly.
        if "listening on http" in txt or "server is listening" in txt:
            break
        if "unknown argument" in txt or "invalid argument" in txt:
            print(txt[-3000:])
            raise SystemExit(
                "llama-server rejected a flag. Check that the build matches the "
                "preset (--build), or that the quant supports the option."
            )
        if proc.poll() is not None:
            print(txt[-3000:])
            low = txt.lower()
            if "lora" in low and ("does not exist in base model" in low
                                  or "failed to apply" in low):
                raise SystemExit(
                    "LoRA adapter does not match this base model.\n"
                    "Use the other variant: -v3-f16 (fused) instead of "
                    "-v3-unmerged-f16.\n"
                    "The fused variant is the one that works with unsloth "
                    "dynamic GGUFs."
                )
            if "out of memory" in low or "cudamalloc" in low:
                raise SystemExit(
                    "Out of VRAM while loading.\n"
                    "Lower --ctx, or move experts to RAM with --n-cpu-moe 16 "
                    "(raise the number until it loads)."
                )
            raise SystemExit("server died - see the log above")
    else:
        print(txt[-3000:])
        raise SystemExit("timed out waiting for the server to listen")

    log("  server is listening on 0.0.0.0:%d OK" % PORT)

    # verify the GPU is actually being used
    used = sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits || true")
    mibs = [int(x) for x in re.findall(r"\d+", used)]
    if sum(mibs) < 1000:
        log("  WARNING: GPU memory is ~0 - model is probably on CPU.")
        log("           Check `--status`; expect 10+ GB per card.")
    else:
        log(f"  VRAM in use: {', '.join(str(m) + ' MiB' for m in mibs)} OK")
    return proc


# --------------------------------------------------------------------------- #
# tunnel
# --------------------------------------------------------------------------- #
def start_tunnel():
    cf = os.path.join(WORK_DIR, "cloudflared")
    if not os.path.exists(cf):
        log("  downloading cloudflared ...")
        urllib.request.urlretrieve(
            "https://github.com/cloudflare/cloudflared/releases/latest/download/"
            "cloudflared-linux-amd64", cf)
        os.chmod(cf, 0o755)

    kill_all("cloudflared")
    logf = open(TUNNEL_LOG, "w")
    subprocess.Popen(
        [cf, "tunnel", "--url", f"http://127.0.0.1:{PORT}", "--no-autoupdate"],
        stdout=logf, stderr=subprocess.STDOUT,
        start_new_session=True,          # survive the notebook cell ending
    )

    last = ""
    for _ in range(90):                  # up to 3 minutes
        time.sleep(2)
        last = open(TUNNEL_LOG, errors="replace").read()
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", last)
        if m:
            return m.group(0)
        if "failed" in last.lower() or "error" in last.lower():
            break

    print("\ntunnel log tail:")
    print("\n".join(last.splitlines()[-20:]))
    raise SystemExit(
        "no tunnel URL.\n"
        "Common causes: quick-tunnel rate limit (retry in a few minutes), "
        "Internet disabled, or cloudflared could not reach Cloudflare."
    )


# --------------------------------------------------------------------------- #
# status / stop
# --------------------------------------------------------------------------- #
def cmd_status():
    ps = sh("pgrep -af 'llama-server|cloudflared' || true").strip()
    print("processes:\n" + (ps or "  none"))
    print("\nGPU:")
    print(sh("nvidia-smi --query-gpu=index,memory.used,utilization.gpu "
             "--format=csv || true").strip())
    if os.path.exists(SERVER_LOG):
        print("\nserver.log (tail):")
        print("\n".join(open(SERVER_LOG, errors="replace").read().splitlines()[-8:]))
    if os.path.exists(TUNNEL_LOG):
        m = re.findall(r"https://[a-z0-9-]+\.trycloudflare\.com",
                       open(TUNNEL_LOG, errors="replace").read())
        print("\ntunnel:", m[-1] if m else "(none)")

    code = sh(
        f"curl -s -o /dev/null -w '%{{http_code}}' -m 10 "
        f"-H 'Authorization: Bearer {API_KEY}' http://127.0.0.1:{PORT}/v1/models"
    ).strip()
    print(f"local /v1/models: HTTP {code}" + ("  (alive)" if code == "200" else "  (dead)"))


def cmd_clean():
    """Delete every cached .gguf under /kaggle/temp (the toolchain is kept)."""
    hits = sorted(
        glob.glob(os.path.join(WORK_DIR, "**/*.gguf"), recursive=True),
        key=os.path.getsize, reverse=True,
    )
    if not hits:
        print(f"no .gguf files under {WORK_DIR} - nothing to delete")
        return
    total = 0
    for p in hits:
        sz = os.path.getsize(p)
        total += sz
        os.remove(p)
        print(f"deleted {sz / 1e9:7.2f} GB  {p}")
    print(f"\nfreed {total / 1e9:.2f} GB")
    print("kept: /kaggle/temp/llama (llama.cpp build, re-downloaded only if gone)")


def cmd_stop():
    kill_all("llama-server")
    kill_all("cloudflared")
    log("stopped llama-server and cloudflared")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--model", help="path to .gguf (auto-detected if omitted)")
    ap.add_argument("--build", default=DEFAULT_BUILD, help="llama.cpp release tag")
    ap.add_argument("--ctx", type=int, default=131072, help="context size")
    ap.add_argument("--alias", default=ALIAS, help="model name clients must send")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="kat",
                    help="model-family flags (default: kat)")
    ap.add_argument("--no-kv-offload", action="store_true",
                    help="keep KV cache in RAM (use if you hit GPU OOM)")

    # Qwen4 / large-MoE knobs
    ap.add_argument("--n-cpu-moe", type=int, metavar="N",
                    help="keep N routed-expert layers in RAM (0 = all on GPU)")
    ap.add_argument("--moe-cache-mib", type=int, metavar="MIB",
                    help="per-GPU cache for offloaded experts (e.g. 8192)")
    ap.add_argument("--no-expert-offload", action="store_true",
                    help="do NOT move the engram table to RAM (not recommended)")
    ap.add_argument("--ple", metavar="FILE",
                    help="extra GGUF shard, e.g. Qwen4's separate engram table")
    ap.add_argument("--lora", metavar="FILE[:SCALE]",
                    help="LoRA adapter, optionally scaled (e.g. adapter.gguf:0.75)")
    ap.add_argument("--reasoning-budget", type=int, metavar="N",
                    help="cap thinking tokens (preset qwen4 only)")
    ap.add_argument("--ub", metavar="N", help="override the preset's batch size")

    # downloads / introspection
    ap.add_argument("--download", action="append", metavar="URL",
                    help="fetch a .gguf (repeatable); size-checked, resumable")
    ap.add_argument("--model-dir", default=os.path.join(MODELS_DIR, "manual"),
                    help="where --download writes files")
    ap.add_argument("--list-models", action="store_true",
                    help="list cached .gguf files and exit")
    ap.add_argument("--no-warmup", action="store_true",
                    help="skip the warm-up generation (first request will be slow)")
    ap.add_argument("--clean", action="store_true",
                    help="delete every cached .gguf under /kaggle/temp, then exit")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--stop", action="store_true")

    args = ap.parse_args()

    # /kaggle/temp does not exist on a brand-new session, so create it before
    # anything (including --status) touches a path under it.
    os.makedirs(WORK_DIR, exist_ok=True)

    if args.list_models:
        cmd_list_models()
        return
    if args.clean:
        cmd_clean()
        return
    if args.status:
        cmd_status()
        return
    if args.stop:
        cmd_stop()
        return

    if args.download:
        log("[download]")
        download_files(args.download, args.model_dir)

    log("[1/4] toolchain")
    server, env = ensure_toolchain(args.build)

    log("[2/4] model")
    model = find_model(args.model)
    log(f"  {model} ({os.path.getsize(model) / 1e9:.1f} GB)")

    log("[3/4] llama-server")
    start_server(server, env, model, args.ctx, args.alias, args)

    log("[4/4] tunnel")
    url = start_tunnel()

    # self-test: prove the server answers before we claim READY
    code = sh(
        f"curl -s -o /dev/null -w '%{{http_code}}' -m 120 "
        f"-H 'Authorization: Bearer {API_KEY}' http://127.0.0.1:{PORT}/v1/models"
    ).strip()
    log(f"  self-test /v1/models -> HTTP {code}")
    if code != "200":
        raise SystemExit(
            "server is not answering its own endpoint - not ready.\n"
            "Check: !pgrep -af llama-server   and   tail -30 /kaggle/temp/server.log"
        )

    # Warm-up. The FIRST generation after loading takes 2-3 minutes on T4:
    # graph construction plus page-cache faults on the mmap'd weights. The old
    # behaviour was that the user's first real message ate that cost and often
    # timed out in their client. Absorb it here instead, so READY is honest.
    if not args.no_warmup:
        log("  warming up (the first generation is slow, 2-3 min) ...")
        body = json.dumps({"prompt": "Hello", "n_predict": 8, "temperature": 0})
        t0 = time.time()
        out = sh(
            f"curl -s -m 600 -H 'Authorization: Bearer {API_KEY}' "
            f"-H 'Content-Type: application/json' -d '{body}' "
            f"http://127.0.0.1:{PORT}/completion"
        )
        dt = time.time() - t0
        try:
            timings = json.loads(out).get("timings") or {}
            tps = timings.get("predicted_per_second")
            log(f"  warm-up took {dt:.0f}s"
                + (f", {tps:.1f} tok/s after it" if tps else ""))
        except ValueError:
            log(f"  warm-up returned no timings after {dt:.0f}s")
            log("  (server may still be usable - check with --status)")

    print("\n" + "=" * 66)
    print("READY  " + time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime()))
    print("=" * 66)
    print(f"  base URL : {url}/v1")
    print(f"  model    : {args.alias}")
    print(f"  preset   : {args.preset}  ({PRESETS[args.preset]['desc']})")
    print(f"  api key  : {API_KEY}")
    print("\n  test from your PC:")
    print(f'    curl.exe -H "Authorization: Bearer {API_KEY}" {url}/v1/models')
    print("\n  point OpenCode at it:")
    print(f'    .\\update-kat-url.ps1 {url}')
    print("=" * 66)


if __name__ == "__main__":
    main()
