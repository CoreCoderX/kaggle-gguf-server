#!/usr/bin/env python3
"""
gguf_setup.py
============

Run a GGUF model with llama.cpp + CUDA on a Kaggle T4x2 notebook and expose it
through a Cloudflare quick tunnel, so OpenCode (or any OpenAI-compatible client)
can use it.

Usage (inside a Kaggle notebook cell):

    !python gguf_setup.py --recommended   # do everything: proven config + model
    !python gguf_setup.py                 # KAT / Qwen3.6-class coder, ctx 131072
    !python gguf_setup.py --status        # is it running? GPU in use?
    !python gguf_setup.py --stop          # stop server + tunnel
    !python gguf_setup.py --tunnel-only   # new tunnel URL, model stays loaded
    !python gguf_setup.py --ctx 32768     # smaller context if you hit OOM
    !python gguf_setup.py --preset qwen4  # Qwen4-35B-A3B (sparse MoE + engram)
    !python gguf_setup.py --list-models   # what .gguf files are already cached
    !python gguf_setup.py --clean         # delete cached .gguf files
    !python gguf_setup.py --download URL  # fetch a .gguf (repeatable), size-checked
    !python gguf_setup.py --token sk-...  # custom bearer token (default sk-local)

The server requires `Authorization: Bearer <token>` on every request. The
token defaults to `sk-local`; pass `--token <value>` to the start command to
change it. `--status` and `--tunnel-only` must be given the same `--token`
when you use a custom one, because the local self-test authenticates too.

`--recommended` is the one-command path: it downloads KAT-Coder-V2.5-Dev
i1-Q5_K_M (24.7 GB) if it is not cached, then serves it at 131072 context with
the `kat` preset - the configuration measured on T4 x2 at ~50-60 tok/s.

Idempotent by design: running it twice in the same session reuses the build,
the model and the toolchain instead of downloading anything again.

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

7. Different starting points: a brand-new session (nothing on disk), a re-run
   in the same session (everything cached), a half-finished download, and a
   stale toolchain. Each used to need manual cleanup.
   -> The script checks what already exists and only does the missing work:
      build present -> no download/extract, model present -> no download,
      truncated archive or partial .gguf -> repaired rather than trusted.
      `--download` resumes and verifies size + GGUF magic bytes.

8. Kaggle resets Settings -> Internet to Off on new sessions.
   -> Anything that needs the network fails early with that exact instruction
      instead of a urllib traceback.

9. Deleting the model to free disk is common; re-downloading it by hand is
   error prone (HuggingFace filenames use dots, and a wrong name returns a
   tiny HTML page).
   -> `--recommended` knows the URL, and every download is checked for size
      and magic bytes before it is used.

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
DEFAULT_CTX = 131072
LLAMA_DIR = "/kaggle/temp/llama"
WORK_DIR = "/kaggle/temp"
MODELS_DIR = os.path.join(WORK_DIR, "models")
SERVER_LOG = os.path.join(WORK_DIR, "server.log")
TUNNEL_LOG = os.path.join(WORK_DIR, "tunnel.log")
DEFAULT_API_KEY = "sk-local"
API_KEY = DEFAULT_API_KEY          # overwritten by --token in main()
ALIAS = "kat-coder-v2.5"
PORT = 8080

# --recommended: the configuration that was actually measured on T4 x2
# (KAT-Coder-V2.5-Dev, i1 imatrix Q5_K_M, 131k context, ~50-60 tok/s).
RECOMMENDED = {
    "url": ("https://huggingface.co/mradermacher/KAT-Coder-V2.5-Dev-i1-GGUF/"
            "resolve/main/KAT-Coder-V2.5-Dev.i1-Q5_K_M.gguf"),
    "size_gb": 24.73,
    "ctx": DEFAULT_CTX,
    "preset": "kat",
    "min_ram_gb": 8.0,
}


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
def clean_token(token):
    """Validate a bearer token before it goes into argv, curl, or printed help.

    The charset deliberately excludes spaces, quotes and shell metacharacters:
    the token is passed to llama-server and interpolated into single-quoted
    curl headers, so anything else would break or need escaping.
    """
    t = (token or "").strip()
    if not t:
        raise SystemExit("--token must not be empty (omit it to use sk-local)")
    if len(t) > 256 or not re.fullmatch(r"[A-Za-z0-9._~+/=-]+", t):
        raise SystemExit(
            "--token must be 1-256 characters from A-Z a-z 0-9 . _ ~ + / = -\n"
            "(no spaces, quotes, or shell characters)"
        )
    return t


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


def running_procs(pattern):
    """Real matching processes, or "" - never a shell's 'command not found'."""
    if not shutil.which("pgrep"):
        return ""
    out = sh(f"pgrep -af '{pattern}' 2>/dev/null || true")
    return "\n".join(line for line in out.splitlines() if line.strip())


def port_in_use(port):
    if not shutil.which("fuser"):
        return False
    return str(port) in sh(f"fuser {port}/tcp 2>/dev/null || true")


def ensure_dirs(*paths):
    for p in paths:
        os.makedirs(p, exist_ok=True)


def free_gb(path=WORK_DIR):
    try:
        return shutil.disk_usage(path).free / 1e9
    except OSError:
        return 0.0


def ram_available_gb():
    """MemAvailable from /proc/meminfo (Linux/Kaggle only)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024 / 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0.0


def gguf_ok(path, min_mb=1):
    """A real GGUF file starts with the ASCII magic 'GGUF'."""
    try:
        if os.path.getsize(path) < min_mb * 1024 * 1024:
            return False
        with open(path, "rb") as f:
            return f.read(4) == b"GGUF"
    except OSError:
        return False


def internet_ok(timeout=10):
    for url in ("https://huggingface.co", "https://github.com"):
        try:
            urllib.request.urlopen(url, timeout=timeout).close()
            return True
        except Exception:
            continue
    return False


def need_internet(what):
    """Fail with an actionable message instead of a urllib traceback."""
    if internet_ok():
        return
    raise SystemExit(
        f"Internet is off, but {what} needs a download.\n"
        "  Kaggle: Settings -> Internet -> On (it resets to Off on new sessions)\n"
        "  Or attach the model as a private dataset under /kaggle/input so that\n"
        "  no download is needed at all."
    )


SHARD_RE = re.compile(r"-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.I)


def shard_index(path):
    """(index, total) for a split GGUF filename, else None."""
    m = SHARD_RE.search(os.path.basename(path))
    return (int(m.group("idx")), int(m.group("total"))) if m else None


def shard_siblings(path):
    """All parts of a split GGUF that live next to `path`."""
    info = shard_index(path)
    if not info:
        return [path]
    idx, total = info
    root = path[: -len(f"-{idx:05d}-of-{total:05d}.gguf")]
    return [f"{root}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]


# --------------------------------------------------------------------------- #
# toolchain
# --------------------------------------------------------------------------- #
def download(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 1_000_000:
        log(f"  cached: {os.path.basename(dest)}")
        return
    need_internet(f"downloading {os.path.basename(dest)}")
    log(f"  downloading {os.path.basename(dest)} ...")
    urllib.request.urlretrieve(url, dest)
    log(f"  got {os.path.getsize(dest) / 1e6:.0f} MB")


def find_toolchain():
    """(server, cuda_backend, cudart_dirs) if a usable build is already on disk."""
    servers = glob.glob(os.path.join(LLAMA_DIR, "**/llama-server"), recursive=True)
    backends = glob.glob(os.path.join(LLAMA_DIR, "**/libggml-cuda.so"), recursive=True)
    lib_dirs = sorted(
        {os.path.dirname(p) for p in
         glob.glob(os.path.join(WORK_DIR, "**/libcudart.so.12*"), recursive=True)}
    )
    if servers and backends and lib_dirs:
        return servers[0], backends[0], lib_dirs
    return None


def archive_ready(path, min_mb):
    """A cached tarball is only reusable if it is plausibly complete."""
    if not os.path.exists(path):
        return False
    if os.path.getsize(path) < min_mb * 1024 * 1024:
        log(f"  {os.path.basename(path)} looks truncated, fetching again")
        os.remove(path)
        return False
    return True


def ensure_toolchain(build):
    """Make sure a working CUDA build of llama.cpp is on disk.

    Fast path: if llama-server, libggml-cuda.so and the CUDA 12 runtime are all
    present, nothing is downloaded or extracted. That is what makes a re-run
    inside the same session take seconds instead of minutes.
    """
    ensure_dirs(LLAMA_DIR)

    found = find_toolchain()
    if found:
        server, backend, lib_dirs = found
        log(f"  reusing cached build: {server}")
    else:
        need_internet("the llama.cpp build")
        base = f"https://github.com/ggml-org/llama.cpp/releases/download/{build}/"
        # (archive name, minimum sane size in MB)
        specs = [
            (f"llama-{build}-bin-ubuntu-cuda-12.8-x64.tar.gz", 150),
            (f"cudart-llama-{build}-bin-ubuntu-cuda-12.8-x64.tar.gz", 300),
        ]
        for name, min_mb in specs:
            path = os.path.join(WORK_DIR, name)
            if not archive_ready(path, min_mb):
                download(base + name, path)
            log(f"  extracting {name} ...")
            with tarfile.open(path) as t:
                if hasattr(tarfile, "data_filter"):
                    t.extractall(LLAMA_DIR, filter="data")
                else:
                    t.extractall(LLAMA_DIR)

        if not glob.glob(os.path.join(LLAMA_DIR, "**/libggml-cuda.so"), recursive=True):
            raise SystemExit(
                "libggml-cuda.so missing: this is a CPU-only build.\n"
                "Use the ubuntu-cuda-12.8-x64 archive, not the plain ubuntu-x64 one."
            )

        found = find_toolchain()
        if not found:
            raise SystemExit(
                "llama.cpp unpacked but no usable build was found.\n"
                "Delete /kaggle/temp/llama and /kaggle/temp/*.tar.gz, then re-run."
            )
        server, backend, lib_dirs = found

    if not os.access(server, os.X_OK):
        os.chmod(server, 0o755)
        log("  fixed executable bit on llama-server")

    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        [os.path.dirname(server), *lib_dirs, env.get("LD_LIBRARY_PATH", "")]
    )

    missing = sh(
        f"LD_LIBRARY_PATH='{env['LD_LIBRARY_PATH']}' "
        f"ldd {backend} | grep 'not found' || true"
    ).strip()
    if missing:
        raise SystemExit(
            "CUDA backend still cannot load:\n" + missing +
            "\nFix: install the missing CUDA 12 libs, or use a newer --build."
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


def download_files(urls, dest_dir, size_hints=None):
    """Fetch .gguf files: resumable, size-checked, magic-byte verified.

    `size_hints` maps a filename to its known byte size. It is used only when
    the server refuses to answer HEAD, so the disk pre-check and the post-
    download size check still work.
    """
    ensure_dirs(dest_dir)
    size_hints = size_hints or {}

    todo = []
    for url in urls:
        name = url.split("?")[0].rstrip("/").split("/")[-1]
        if not name.lower().endswith(".gguf"):
            raise SystemExit(
                f"--download expects a direct .gguf link, got: {url}\n"
                "Wrong filenames on HuggingFace return a small HTML page."
            )
        dest = os.path.join(dest_dir, name)
        expected = remote_size(url) or size_hints.get(name, 0)

        if os.path.exists(dest) and expected and os.path.getsize(dest) == expected:
            log(f"  cached: {name} ({expected / 1e9:.2f} GB)")
            continue
        todo.append((url, name, dest, expected))

    if not todo:
        return

    # fail before a 25 GB transfer, not halfway through it
    missing_bytes = 0
    for _u, _n, dest, expected in todo:
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        missing_bytes += max(0, (expected or 0) - have)
    if missing_bytes:
        free = free_gb(dest_dir)
        if free * 1e9 < missing_bytes * 1.05:
            raise SystemExit(
                f"Not enough disk: need {missing_bytes / 1e9:.1f} GB, "
                f"have {free:.1f} GB free in {dest_dir}.\n"
                "Free space with --clean, or choose a smaller quant."
            )
        log(f"  {missing_bytes / 1e9:.1f} GB to fetch, {free:.0f} GB free")

    need_internet("downloading a model")

    for url, name, dest, expected in todo:
        if expected and os.path.exists(dest) and os.path.getsize(dest) > expected:
            log(f"  {name} is bigger than expected, starting over")
            os.remove(dest)
        if expected and os.path.exists(dest):
            log(f"  resuming {name} at {os.path.getsize(dest) / 1e9:.2f} GB")

        log(f"  downloading {name} ...")
        rc = subprocess.call(
            ["curl", "-L", "-f", "--retry", "5", "-C", "-", "--progress-bar",
             "-o", dest, url]
        )
        if rc != 0:
            raise SystemExit(
                f"download failed: {url}\n"
                "A 404 usually means the filename is wrong (dots vs dashes).\n"
                "Re-run to resume; the partial file is kept."
            )

        got = os.path.getsize(dest)
        if expected and got != expected:
            raise SystemExit(
                f"size mismatch for {name}: got {got}, expected {expected}.\n"
                "Re-run to resume; if it keeps failing the file is truncated."
            )
        if not gguf_ok(dest):
            raise SystemExit(
                f"{name} is not a valid GGUF (bad magic bytes).\n"
                "The URL probably served an HTML page. Check the filename."
            )
        log(f"  got {name} ({got / 1e9:.2f} GB)")


# --------------------------------------------------------------------------- #
# model discovery
# --------------------------------------------------------------------------- #
def validate_model(path):
    """Reject wrong shard numbers, incomplete shard sets and truncated files."""
    info = shard_index(path)
    if info:
        idx, total = info
        if idx != 1:
            first = shard_siblings(path)[0]
            raise SystemExit(
                f"{os.path.basename(path)} is shard {idx} of {total}.\n"
                f"Point --model at shard 1: {first}\n"
                "llama.cpp loads the remaining shards from the same folder."
            )
        missing = [p for p in shard_siblings(path) if not os.path.exists(p)]
        if missing:
            raise SystemExit(
                "incomplete split GGUF - missing:\n  " + "\n  ".join(missing) +
                "\nDownload every shard into the same folder."
            )
    if not gguf_ok(path):
        raise SystemExit(
            f"not a valid GGUF (bad magic bytes or truncated):\n  {path}\n"
            "Re-run with --download <url> to repair it."
        )
    return path


def find_model(explicit):
    if explicit:
        if os.path.exists(explicit):
            return validate_model(explicit)
        # The path may not match what --download actually saved (it keeps the
        # HuggingFace filename). Try the same basename anywhere under WORK_DIR,
        # then fall back to the only cached model if there is exactly one.
        same = glob.glob(
            os.path.join(WORK_DIR, "**", os.path.basename(explicit)), recursive=True
        )
        if len(same) == 1:
            log(f"  --model {explicit} not found; using {same[0]}")
            return validate_model(same[0])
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
            return validate_model(cached[0])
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
        # shards 2..N are useless as an entry point, and a truncated file would
        # fail later with a confusing error, so filter both out here.
        starts = [p for p in hits if not (shard_index(p) and shard_index(p)[0] != 1)]
        starts = [p for p in starts if gguf_ok(p)] or starts
        hits = starts or hits
        hits.sort(key=lambda p: os.path.getsize(p), reverse=True)
        if len(hits) > 1:
            log(f"  {len(hits)} .gguf files found, using the largest:")
            for p in hits[:6]:
                log(f"    {os.path.getsize(p) / 1e9:6.2f} GB  {p}")
            log("  (pass --model /path/to/file.gguf to pick a different one)")
        return validate_model(hits[0])

    raise SystemExit(
        "No .gguf found.\n"
        "Fastest fix:   --recommended   (downloads the proven KAT Q5_K_M)\n"
        "Other options:\n"
        "  upload the model as a PRIVATE Kaggle dataset and attach it; it appears\n"
        "  under /kaggle/input/<dataset>/*.gguf\n"
        "  or pass --model /path/to/model.gguf\n"
        "  or fetch one:  --download <huggingface resolve URL>"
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
    was_running = running_procs("llama-server")
    kill_all("llama-server")
    if port_in_use(PORT):
        owner = sh(f"ss -ltnp 2>/dev/null | grep ':{PORT} ' || true").strip()
        log(f"  port {PORT} is busy" + (f": {owner}" if owner else ""))
        sh(f"fuser -k {PORT}/tcp 2>/dev/null; true")
        time.sleep(2)
        if port_in_use(PORT):
            raise SystemExit(
                f"port {PORT} is still held by another process.\n"
                f"Find it with:  !ss -ltnp | grep {PORT}"
            )

    gpu = sh("nvidia-smi --query-gpu=name --format=csv,noheader || true").strip()
    if not gpu:
        raise SystemExit(
            "No GPU visible.\n"
            "Kaggle: Settings -> Accelerator -> GPU T4 x2, then start the session."
        )
    log(f"  GPU: {gpu.replace(chr(10), ', ')}")
    ram = ram_available_gb()
    if ram:
        log(f"  RAM available: {ram:.1f} GB")
        if ram < RECOMMENDED["min_ram_gb"]:
            log("  WARNING: very little free RAM - the model may fail to load.")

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
    if was_running:
        log("  (replaced the previous instance)")

    # verify the GPU is actually being used
    used = sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits || true")
    mibs = [int(x) for x in re.findall(r"\d+", used)]
    if sum(mibs) < 1000:
        log("  WARNING: GPU memory is ~0 - model is probably on CPU.")
        log("           Check `--status`; expect 10+ GB per card.")
    else:
        log(f"  VRAM in use: {', '.join(str(m) + ' MiB' for m in mibs)} OK")
        if len(mibs) >= 2 and max(mibs) / max(1, min(mibs)) > 3:
            log("  WARNING: very uneven split across cards; check --tensor-split.")
    return proc


# --------------------------------------------------------------------------- #
# tunnel
# --------------------------------------------------------------------------- #
def local_models_ok(timeout=10):
    """True when the llama-server on this machine answers /v1/models."""
    code = sh(
        f"curl -s -o /dev/null -w '%{{http_code}}' -m {timeout} "
        f"-H 'Authorization: Bearer {API_KEY}' http://127.0.0.1:{PORT}/v1/models"
    ).strip()
    return code == "200"


def tunnel_alive(url, timeout=15):
    """True when the public tunnel URL answers /v1/models from inside Kaggle."""
    code = sh(
        f"curl -s -o /dev/null -w '%{{http_code}}' -m {timeout} "
        f"-H 'Authorization: Bearer {API_KEY}' {url}/v1/models"
    ).strip()
    return code == "200"


def announce(url, alias, preset):
    print("\n" + "=" * 66)
    print("READY  " + time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime()))
    print("=" * 66)
    print(f"  base URL : {url}/v1")
    print(f"  model    : {alias}")
    print(f"  preset   : {preset}  ({PRESETS[preset]['desc']})")
    print(f"  api key  : {API_KEY}")
    if API_KEY != DEFAULT_API_KEY:
        print("  note     : custom token in use - pass the same --token to")
        print("             --status and --tunnel-only")
    print("\n  test from your PC:")
    print(f'    curl.exe -H "Authorization: Bearer {API_KEY}" {url}/v1/models')
    print("\n  point OpenCode at it:")
    if API_KEY == DEFAULT_API_KEY:
        print(f'    .\\update-kat-url.ps1 {url}')
    else:
        print(f'    .\\update-kat-url.ps1 {url} -Token "{API_KEY}"')
    print("=" * 66)


def start_tunnel(attempts=4):
    """Start (or reuse) the quick tunnel, retrying when Cloudflare says 429.

    Quick tunnels have an undocumented hourly limit per IP. A 429 is
    temporary: waiting and asking again usually works, and the model stays
    loaded meanwhile, so retrying is cheap. A tunnel that is already running
    and answering is reused instead of being replaced.
    """
    cf = os.path.join(WORK_DIR, "cloudflared")
    if os.path.exists(cf) and os.path.getsize(cf) < 10_000_000:
        log("  cached cloudflared is incomplete, fetching again")
        os.remove(cf)
    if not os.path.exists(cf):
        need_internet("downloading cloudflared")
        log("  downloading cloudflared ...")
        urllib.request.urlretrieve(
            "https://github.com/cloudflare/cloudflared/releases/latest/download/"
            "cloudflared-linux-amd64", cf)
    os.chmod(cf, 0o755)

    # reuse a tunnel that is genuinely working - avoids burning the rate limit
    if running_procs("cloudflared") and os.path.exists(TUNNEL_LOG):
        old = re.findall(r"https://[a-z0-9-]+\.trycloudflare\.com",
                         open(TUNNEL_LOG, errors="replace").read())
        if old and tunnel_alive(old[-1]):
            log(f"  reusing the running tunnel: {old[-1]}")
            return old[-1]

    wait = 30
    last = ""
    for attempt in range(1, attempts + 1):
        kill_all("cloudflared")
        logf = open(TUNNEL_LOG, "w")
        subprocess.Popen(
            [cf, "tunnel", "--url", f"http://127.0.0.1:{PORT}", "--no-autoupdate"],
            stdout=logf, stderr=subprocess.STDOUT,
            start_new_session=True,      # survive the notebook cell ending
        )

        wait_until = time.time() + 90
        while time.time() < wait_until:
            time.sleep(2)
            last = open(TUNNEL_LOG, errors="replace").read()
            m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", last)
            if m:
                return m.group(0)
            if re.search(r"provisioning failed|failed with status", last, re.I):
                break

        limited = re.search(r"\b429\b|rate.?limit", last, re.I) is not None
        if limited and attempt < attempts:
            log(f"  Cloudflare is rate-limiting quick tunnels (429). "
                f"Attempt {attempt}/{attempts}; retrying in {wait}s.")
            log("  (the model stays loaded, nothing is re-downloaded)")
            time.sleep(wait)
            wait = min(wait * 2, 180)
            continue
        break

    print("\ntunnel log tail:")
    print("\n".join(last.splitlines()[-20:]))
    if re.search(r"\b429\b|rate.?limit", last, re.I):
        raise SystemExit(
            "Cloudflare is still rate-limiting quick tunnels (HTTP 429).\n"
            "This is a per-IP limit, not a bug in this script, and it usually\n"
            "clears after 5-10 minutes.\n"
            "\n"
            "The model is loaded and running - do NOT restart the session.\n"
            "Just retry the tunnel alone:\n"
            "    !python gguf_setup.py --tunnel-only\n"
            "\n"
            "If you cannot wait: use a named tunnel (needs a Cloudflare account)\n"
            "    cloudflared tunnel login\n"
            "    cloudflared tunnel create kat\n"
            "  and point it at http://127.0.0.1:8080."
        )
    raise SystemExit(
        "no tunnel URL.\n"
        "Internet disabled, or cloudflared could not reach Cloudflare.\n"
        "Check Settings -> Internet -> On, then retry: --tunnel-only"
    )


# --------------------------------------------------------------------------- #
# status / stop
# --------------------------------------------------------------------------- #
def cmd_status():
    ps = running_procs("llama-server|cloudflared")
    print("processes:\n" + (ps or "  none"))
    print("\nGPU:")
    print(sh("nvidia-smi --query-gpu=index,memory.used,utilization.gpu "
             "--format=csv || true").strip())
    cached = glob.glob(os.path.join(WORK_DIR, "**/*.gguf"), recursive=True)
    print(f"\ncached models: {len(cached)} "
          f"({sum(os.path.getsize(p) for p in cached) / 1e9:.1f} GB)   "
          f"free disk: {free_gb():.0f} GB   RAM: {ram_available_gb():.1f} GB")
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
    if code != "200":
        print("  start it with:  !python gguf_setup.py --recommended")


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
    running = running_procs("llama-server|cloudflared")
    if not running:
        log("nothing to stop: no llama-server and no cloudflared running")
        return
    kill_all("llama-server")
    kill_all("cloudflared")
    log("stopped llama-server and cloudflared")
    log("the Kaggle session keeps burning GPU hours - use Stop Session when done")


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
    ap.add_argument("--ctx", type=int, default=None,
                    help=f"context size (default {DEFAULT_CTX})")
    ap.add_argument("--alias", default=ALIAS, help="model name clients must send")
    ap.add_argument("--token", default=DEFAULT_API_KEY, metavar="TOKEN",
                    help="bearer token clients must send (default: sk-local); "
                         "pass the same --token to --status and --tunnel-only")
    ap.add_argument("--preset", choices=sorted(PRESETS), default=None,
                    help="model-family flags (default: kat)")
    ap.add_argument("--recommended", action="store_true",
                    help="use the measured T4x2 config: KAT-Coder-V2.5 Q5_K_M, "
                         "ctx 131072 (downloads it if missing)")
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
    ap.add_argument("--tunnel-only", action="store_true",
                    help="retry just the tunnel; the loaded model is kept")

    args = ap.parse_args()

    # --token is process-wide: llama-server's --api-key, the self-test, the
    # warm-up call and the printed curl/OpenCode instructions all use it.
    global API_KEY
    API_KEY = clean_token(args.token)

    # /kaggle/temp does not exist on a brand-new session, so create every path
    # before anything (including --status) touches it.
    ensure_dirs(WORK_DIR, MODELS_DIR, args.model_dir)

    # size fallbacks: used only if HuggingFace refuses to answer HEAD
    size_hints = {
        RECOMMENDED["url"].split("/")[-1]: int(RECOMMENDED["size_gb"] * 1e9)
    }

    # resolve defaults that depend on --recommended
    if args.ctx is None:
        args.ctx = RECOMMENDED["ctx"] if args.recommended else DEFAULT_CTX
    if args.preset is None:
        args.preset = RECOMMENDED["preset"] if args.recommended else "kat"
    if args.recommended:
        urls = [RECOMMENDED["url"]] + (args.download or [])
        args.download = urls
        if not args.model:
            args.model = os.path.join(args.model_dir,
                                      RECOMMENDED["url"].split("/")[-1])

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
    if args.tunnel_only:
        if not local_models_ok():
            raise SystemExit(
                f"--tunnel-only: nothing answers on 127.0.0.1:{PORT}.\n"
                "Start the server first:  !python gguf_setup.py --recommended\n"
                "(if you started it with a custom --token, pass the same\n"
                "--token here; otherwise the probe gets 401 and looks dead)\n"
                "(then retry the tunnel alone as often as you need)"
            )
        log("[tunnel] reusing the loaded model - no reload, no download")
        url = start_tunnel()
        announce(url, args.alias, args.preset)
        return

    if args.download:
        log("[download]")
        download_files(args.download, args.model_dir, size_hints)
        log(f"  files are in {args.model_dir}")

    log(f"environment: disk {free_gb():.0f} GB free, RAM {ram_available_gb():.1f} GB free")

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
    ok = local_models_ok(timeout=120)
    if not ok:
        log("  self-test /v1/models failed, waiting up to 2 more minutes")
        for _ in range(12):
            time.sleep(10)
            ok = local_models_ok(timeout=30)
            if ok:
                break
    log(f"  self-test /v1/models -> {'HTTP 200' if ok else 'no response'}")
    if not ok:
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

    announce(url, args.alias, args.preset)


if __name__ == "__main__":
    main()
