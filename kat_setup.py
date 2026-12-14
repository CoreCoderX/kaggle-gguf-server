#!/usr/bin/env python3
"""
kat_setup.py
============

Run a GGUF model with llama.cpp + CUDA on a Kaggle T4x2 notebook and expose it
through a Cloudflare quick tunnel, so OpenCode (or any OpenAI-compatible client)
can use it.

Usage (inside a Kaggle notebook cell):

    !python kat_setup.py                 # start server + tunnel
    !python kat_setup.py --status        # is it running? GPU in use?
    !python kat_setup.py --stop          # stop server + tunnel
    !python kat_setup.py --ctx 16384     # smaller context if you hit OOM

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
   -> Documented in README, and `--no-reasoning-preserve` is on by default.

5. Cloudflare quick tunnel URLs change on every restart.
   -> The URL is printed in a copy-paste block at the end.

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
SERVER_LOG = os.path.join(WORK_DIR, "server.log")
TUNNEL_LOG = os.path.join(WORK_DIR, "tunnel.log")
API_KEY = "sk-local"
ALIAS = "kat-coder-v2.5"
PORT = 8080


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

    log("  CUDA backend resolves all libraries ✅")
    return server, env


# --------------------------------------------------------------------------- #
# model discovery
# --------------------------------------------------------------------------- #
def find_model(explicit):
    if explicit:
        if not os.path.exists(explicit):
            raise SystemExit(f"model not found: {explicit}")
        return explicit

    # preferred: a private Kaggle dataset mounted under /kaggle/input
    for pattern in ("/kaggle/input/**/*.gguf", os.path.join(WORK_DIR, "**/*.gguf")):
        hits = glob.glob(pattern, recursive=True)
        if hits:
            hits.sort(key=lambda p: os.path.getsize(p), reverse=True)
            return hits[0]

    raise SystemExit(
        "No .gguf found.\n"
        "Best practice: upload the model as a PRIVATE Kaggle dataset and attach it;\n"
        "it then appears under /kaggle/input/<dataset>/*.gguf.\n"
        "Or pass --model /path/to/model.gguf"
    )


# --------------------------------------------------------------------------- #
# server
# --------------------------------------------------------------------------- #
def start_server(server, env, model, ctx, alias, no_kv_offload):
    kill_all("llama-server")
    if port_in_use(PORT):
        sh(f"fuser -k {PORT}/tcp 2>/dev/null; true")
        time.sleep(2)

    gpu = sh("nvidia-smi --query-gpu=name --format=csv,noheader || true").strip()
    if not gpu:
        raise SystemExit("No GPU visible: attach 'GPU T4 x2' to this notebook.")
    log(f"  GPU: {gpu.replace(chr(10), ', ')}")

    cmd = [
        server, "-m", model,
        "--alias", alias,
        "--host", "0.0.0.0", "--port", str(PORT),
        "--api-key", API_KEY,
        "--jinja", "--no-reasoning-preserve",
        "-ngl", "99",                    # 0 is the default and means CPU-only!
        "--tensor-split", "1,1",         # spread across both T4s
        "-fa", "on",
        "-c", str(ctx),
        "-ctk", "q8_0", "-ctv", "q8_0",  # quantized KV cache
        "-b", "2048", "-ub", "512",
        "--parallel", "1", "--threads", "4",
    ]
    if no_kv_offload:
        cmd.append("--no-kv-offload")    # KV cache in RAM, for large contexts

    log(f"  launching (ctx={ctx}) ...")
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
        if proc.poll() is not None:
            print(txt[-3000:])
            raise SystemExit("server died - see the log above (usually OOM)")
    else:
        print(txt[-3000:])
        raise SystemExit("timed out waiting for the server to listen")

    log("  server is listening on 0.0.0.0:%d ✅" % PORT)

    # verify the GPU is actually being used
    used = sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits || true")
    mibs = [int(x) for x in re.findall(r"\d+", used)]
    if sum(mibs) < 1000:
        log("  WARNING: GPU memory is ~0 - model is probably on CPU.")
        log("           Check `--status`; expect 10+ GB per card.")
    else:
        log(f"  VRAM in use: {', '.join(str(m) + ' MiB' for m in mibs)} ✅")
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


def cmd_stop():
    kill_all("llama-server")
    kill_all("cloudflared")
    log("stopped llama-server and cloudflared")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", help="path to .gguf (auto-detected if omitted)")
    ap.add_argument("--build", default=DEFAULT_BUILD, help="llama.cpp release tag")
    ap.add_argument("--ctx", type=int, default=131072, help="context size")
    ap.add_argument("--alias", default=ALIAS, help="model name clients must send")
    ap.add_argument("--no-kv-offload", action="store_true",
                    help="keep KV cache in RAM (use if you hit GPU OOM)")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--stop", action="store_true")
    args = ap.parse_args()

    if args.status:
        cmd_status()
        return
    if args.stop:
        cmd_stop()
        return

    log("[1/4] toolchain")
    server, env = ensure_toolchain(args.build)

    log("[2/4] model")
    model = find_model(args.model)
    log(f"  {model} ({os.path.getsize(model) / 1e9:.1f} GB)")

    log("[3/4] llama-server")
    start_server(server, env, model, args.ctx, args.alias, args.no_kv_offload)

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

    print("\n" + "=" * 66)
    print("READY  " + time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime()))
    print("=" * 66)
    print(f"  base URL : {url}/v1")
    print(f"  model    : {args.alias}")
    print(f"  api key  : {API_KEY}")
    print("\n  test from your PC:")
    print(f'    curl.exe -H "Authorization: Bearer {API_KEY}" {url}/v1/models')
    print("\n  point OpenCode at it:")
    print(f'    .\\update-kat-url.ps1 {url}')
    print("=" * 66)


if __name__ == "__main__":
    main()
