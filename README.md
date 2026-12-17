# kaggle-gguf-server

Serve **any GGUF model** on a free Kaggle T4 x2 GPU and connect it to OpenCode,
Claude Code, or any OpenAI-compatible client through a Cloudflare tunnel.

One script, standard library only, no `pip install`. It handles the toolchain,
GPU offload, verification and tunnel for you.

## Quick start: one cell, everything

Create a Kaggle notebook, set **Accelerator -> GPU T4 x2** and
**Internet -> On**, then paste this into a cell and run it:

```python
import os, subprocess, urllib.request

SETUP = "/kaggle/temp/gguf_setup.py"
os.makedirs("/kaggle/temp", exist_ok=True)

try:
    urllib.request.urlretrieve(
        "https://raw.githubusercontent.com/CoreCoderX/kaggle-gguf-server/main/gguf_setup.py",
        SETUP)
except Exception as e:
    raise SystemExit(f"could not fetch gguf_setup.py ({e}). "
                     "Turn on Settings -> Internet and run the cell again.")

subprocess.run(["python", SETUP, "--recommended"], check=False)
```

That is the whole server side. `--recommended` is the configuration measured on
T4 x2: **KAT-Coder-V2.5-Dev i1-Q5_K_M, 131072 context, ~50-60 tok/s.**

### Use your own model

`--recommended` is only a shortcut for KAT. To download a different `.gguf`
fresh and set it up the same way, change the last line of the cell. Example
with Ornith-1.5-35B-A3B Q6_K (28.51 GB):

```python
subprocess.run(["python", SETUP,
                "--download",
                "https://huggingface.co/AtomicChat/Ornith-1.5-35B-A3B-GGUF/resolve/main/Ornith-1.5-35B-A3B-Q6_K.gguf",
                "--model", "/kaggle/temp/models/manual/Ornith-1.5-35B-A3B-Q6_K.gguf",
                "--ctx", "16384",
                "--alias", "ornith-1.5-35b"], check=False)
```

- The URL must be the direct file link (`.../resolve/main/<file>.gguf`), not
  the repo page. A browser link such as
  `https://huggingface.co/AtomicChat/Ornith-1.5-35B-A3B-GGUF?show_file_info=Ornith-1.5-35B-A3B-Q6_K.gguf`
  is only a page: drop everything from `?`, add `/resolve/main/` after the repo
  name, and put the filename at the end.
- `--model` is the exact path `--download` writes to (`<model-dir>/<URL filename>`),
  so the fresh file is what loads even when other `.gguf` files are cached.
  Without it, the script serves the **largest** cached `.gguf`.
- Q6_K is 28.51 GB of weights against 30 GiB of T4 x2 VRAM, so `--ctx` is kept
  low (16384) and may still run out. The safer quant is Q5_K_M (24.73 GB, same
  size as the KAT Q5_K_M that runs at 131072): swap `Q6_K` for `Q5_K_M` in both
  places. If Q6_K still OOMs, add `"--no-kv-offload"` to keep the KV cache in RAM.
- `--alias` is the model name clients must send; pick a short one. Use
  `"--preset", "qwen4"` only for Qwen4-family models.

File already in the session (uploaded to `/kaggle/working`, or a dataset mount)
needs no download:

```python
subprocess.run(["python", SETUP, "--model", "/kaggle/working/model.gguf"], check=False)
```

`--download` accepts one or more direct `.gguf` URLs, checks size and GGUF
magic bytes (resumes partial files), then carries on with the normal server,
tunnel and warm-up steps.

What it does, in order:

| Step | What happens |
|---|---|
| 1 | Creates `/kaggle/temp` if the session is brand new |
| 2 | Downloads the CUDA 12.8 llama.cpp build + its cudart archive (skipped when present) |
| 3 | Downloads `KAT-Coder-V2.5-Dev.i1-Q5_K_M.gguf`, 24.73 GB (skipped when cached) |
| 4 | Verifies file size *and* GGUF magic bytes before trusting the file |
| 5 | Loads all layers across both T4s at 131072 context |
| 6 | Starts the Cloudflare tunnel, then requires `/v1/models` to return 200 |
| 7 | Runs a warm-up generation so your first message is fast |
| 8 | Prints `READY`, the base URL and the `update-kat-url.ps1` command |

Expected time: **~10 min** on a brand-new session (24.7 GB download + load +
warm-up), **~5 min** when the model is already on disk, **seconds** if the
server is already running.

Re-running is safe. Every step checks first and only does what is missing:

| Situation | Behaviour |
|---|---|
| Brand-new session, no `/kaggle/temp` | Creates it, downloads everything |
| Same session, model cached | Skips both downloads, goes straight to load |
| Server already running | Stops the old instance, starts the new one |
| Port 8080 held by something else | Reports the owner, kills it, verifies it is free |
| Partial / truncated `.gguf` | Resumes with `curl -C -`, then checks size and magic bytes |
| `.gguf` that is really an HTML 404 page | Rejected before llama.cpp sees it |
| Split model, wrong shard passed | Tells you to pass shard `-00001-of-` |
| Split model, shard missing | Lists the missing parts |
| Cached tarball or `cloudflared` truncated | Deletes and re-fetches it |
| **Internet switched Off** | Stops immediately with the Settings -> Internet instruction |
| **Cloudflare 429 (quick-tunnel rate limit)** | Retries by itself (30 s, 60 s, 120 s) with the model still loaded; a running tunnel is reused instead of replaced |
| Not enough disk for the download | Fails before transferring 25 GB, tells you how much short |
| No GPU attached | Stops before loading, names the accelerator to pick |
| `--model` path that does not exist | Falls back to the same filename, then to the only cached model |

Then point your client at the printed URL:

```powershell
.\update-kat-url.ps1 https://<the-url-it-printed>
```

This repo is model-agnostic: it works with any `.gguf`. The worked example
throughout is KAT-Coder-V2.5 (35B-A3B MoE) in Q5_K_M, but you only change the
download URL and the `--alias`.

---

## What you get

```
OpenCode on your PC
        |  HTTPS, Authorization: Bearer sk-local
        v
Cloudflare quick tunnel (https://xxx.trycloudflare.com)
        v
llama-server :8080  on  Kaggle T4 x2
        v
GGUF model, all layers on GPU, ~40-60 tok/s
```

---

## Is one Python file enough?

Yes. `gguf_setup.py` is the whole server side:

- downloads the llama.cpp CUDA build and its CUDA 12 runtime libraries
- links them correctly and verifies the GPU backend before starting
- finds the model, launches the server with all layers on both GPUs
- confirms VRAM is really in use
- starts the tunnel and prints the URL, model name and API key

There are no extra packages to install. You copy one file into the notebook and
run one command.

What it cannot do for you (one-time manual steps, described below):

1. Get the `.gguf` model into the session - either attach it as a private
   Kaggle dataset, or download it into `/kaggle/temp` (both are supported).
2. Set the notebook accelerator to **GPU T4 x2** and turn **Internet on**.
3. Update your local OpenCode config with the printed URL.

---

## Before you start - checklist

| Need | Notes |
|---|---|
| Kaggle account | Phone-verified, so GPU is enabled |
| Kaggle GPU access | Notebook settings -> Accelerator -> **GPU T4 x2** |
| Model file | A `.gguf` that fits 30 GiB of VRAM (`--recommended` fetches Q5_K_M) |
| Local machine | OpenCode installed, plus PowerShell if on Windows |

### Get the model into the session

There are two ways. `gguf_setup.py` finds either one automatically.

**Option A - download it in the notebook (fastest to start, no upload).**

`--recommended` does this for you. This is the exact URL and size it uses, in
case you want to fetch it yourself:

```python
import os, subprocess

os.makedirs("/kaggle/temp/models/manual", exist_ok=True)

url = ("https://huggingface.co/mradermacher/KAT-Coder-V2.5-Dev-i1-GGUF/"
       "resolve/main/KAT-Coder-V2.5-Dev.i1-Q5_K_M.gguf")

subprocess.run(["curl", "-L", "-f", "--retry", "5", "-C", "-", "--progress-bar",
                "-o", "/kaggle/temp/models/manual/KAT-Coder-V2.5-Dev.i1-Q5_K_M.gguf", url],
               check=True)

# sanity check: this file is exactly 24,729,131,840 bytes
sz = os.path.getsize("/kaggle/temp/models/manual/KAT-Coder-V2.5-Dev.i1-Q5_K_M.gguf")
print(sz, "OK" if sz == 24729131840 else "WRONG - see note below")
```

Note the `-f` flag: without it, an HTTP error writes a tiny error page into the
`.gguf` file and the download looks like it "succeeded". Check the size, always.
`gguf_setup.py --recommended` does the same check plus a `GGUF` magic-byte test.

Filename gotcha: the repo is `...-i1-GGUF` but the **file** inside it is
`...Dev.i1-Q5_K_M.gguf` - a dot before `i1`, not a hyphen. A wrong filename
returns `404` with a 15-byte body, so the file ends up 15 bytes.

How that URL is built, piece by piece:

```
https://huggingface.co/mradermacher/KAT-Coder-V2.5-Dev-i1-GGUF/resolve/main/KAT-Coder-V2.5-Dev.i1-Q5_K_M.gguf
                      |------------- user -------------||---------- repo ----------||--------------- file ---------------|
```

- `user` = HuggingFace author (`mradermacher`)
- `repo` = the GGUF repo (`...-i1-GGUF`)
- `file` = the exact `.gguf` inside it; open the repo's **Files and versions**
  tab to copy it. Quant suffixes such as `Q5_K_M` must match exactly.
- Using a different model? Only those three parts change; `resolve/main` and the
  rest of the URL stay the same.
- `-C -` resumes a broken download; re-running the cell is safe.
- Needs **Internet -> On** and HuggingFace reachable.
- `/kaggle/temp` is wiped on every new session, so this re-downloads each time
  (24.7 GB takes a few minutes).
- Always check the size before starting. A partial download loads as a broken
  model.

**Option B - upload it once as a private dataset (survives restarts).**

1. Kaggle -> **Datasets** -> **New Dataset**.
2. Upload `KAT-Coder-V2.5-Dev.i1-Q5_K_M.gguf`.
3. Visibility: **Private**.
4. Create. Then in the notebook: **Add Input** -> your dataset.
5. The file appears under `/kaggle/input/<dataset-slug>/`.

Concrete example: if you name the dataset `kat-model`, the slug is `kat-model`
and the path is:

```
/kaggle/input/kat-model/KAT-Coder-V2.5-Dev.i1-Q5_K_M.gguf
```

The `<dataset-slug>` in the path is the dataset name as Kaggle shows it in the
URL, usually your username plus the name, e.g. `sivap/kat-model` -> the mounted
folder is just `kat-model`.

- Attaches in seconds on every future session, no re-download.
- Best when you plan to use the notebook more than once.

Search order in `gguf_setup.py`: `/kaggle/input/**/*.gguf` first, then
`/kaggle/temp/**/*.gguf`. If both exist, the dataset copy wins.

---

### Placeholders used below

Every `<...>` has a real value from this setup. Substitute yours where different.

| Placeholder | Meaning | Value used here |
|---|---|---|
| `<user>` | HuggingFace author | `mradermacher` |
| `<repo>` | HuggingFace GGUF repo | `KAT-Coder-V2.5-Dev-i1-GGUF` |
| `<file>` | exact `.gguf` filename in the repo | `KAT-Coder-V2.5-Dev.i1-Q5_K_M.gguf` |
| `<dataset-slug>` | Kaggle dataset folder under `/kaggle/input` | `kat-model` |
| `<new-url>` | tunnel URL printed by `gguf_setup.py` | `https://example-words-here.trycloudflare.com` |
| model alias | name clients send in requests | `kat-coder-v2.5` |
| API key | value of `--token` (default) or `--token <value>` | `sk-local` |

`--token` is optional. Without it the bearer token stays `sk-local`, exactly
as before. It accepts 1-256 characters from `A-Z a-z 0-9 . _ ~ + / = -`
(no spaces or quotes, since the value is passed to `llama-server` and into
printed `curl` commands). Use the same `--token` with `--status` and
`--tunnel-only`; both authenticate against the local server, so a different
token gets `401` and looks like a dead server. `--stop` needs no token.

---

## One-time setup

1. Create a Kaggle Notebook.
2. **Settings -> Accelerator -> GPU T4 x2** (not a single T4 - the model will not
   fit on one).
3. **Settings -> Internet -> On** (needed for the downloads and the tunnel).
4. Upload `gguf_setup.py` into the notebook: drag it into `/kaggle/working`, or
   paste it into a cell that begins with `%%writefile gguf_setup.py`.

---

## Start

In a notebook cell, after `gguf_setup.py` exists (see Quick start):

```python
!python gguf_setup.py --recommended
```

Drop `--recommended` to serve whatever `.gguf` is already cached instead
(`/kaggle/input/**` first, then `/kaggle/temp/**`, largest file wins).

What it does, in order:

1. Checks what is already on disk: a usable CUDA build, the model, the
   `cloudflared` binary. Anything present is reused, not re-downloaded.
2. Downloads the **CUDA 12.8** llama.cpp build and its matching `cudart-...`
   archive when they are missing, then extracts them.
3. Locates the directory the CUDA runtime libraries landed in and puts it on
   `LD_LIBRARY_PATH`.
4. Runs `ldd` and refuses to start if any CUDA library is still unresolved.
5. Finds the `.gguf` and validates it: size, `GGUF` magic bytes, and for split
   models that shard 1 was passed and every sibling exists.
6. Launches `llama-server` with all layers on GPU, split across both T4s.
7. Waits for `listening on http`, then checks that VRAM is actually in use.
8. Starts a Cloudflare quick tunnel and prints the public URL.
9. Calls `/v1/models` itself and refuses to print `READY` unless it gets `200`.
10. Runs one warm-up generation. The **first** generation after loading takes
    **2-3 minutes** on T4 (graph build + page-cache faults on the mmap'd
    weights); every request after it is fast. That cost is paid here, so the
    next `READY` means your first message is actually fast. Skip with
    `--no-warmup`.

Expect **~10 minutes** on a brand-new session (24.7 GB download, load, warm-up),
**~5 minutes** when the model is cached, seconds when the server is already up.
You are done when you see:

```
==================================================================
READY  2026-12-14 05:12:41Z
==================================================================
  base URL : https://something-words.trycloudflare.com/v1
  model    : kat-coder-v2.5
  preset   : kat  (Qwen3.6-class coder (KAT-Coder, Qwen3.6-*, Tiel))
  api key  : sk-local
==================================================================
```

The timestamp is there on purpose. A Kaggle notebook restores the **last run's
output** when you reopen it, so an old `READY` block can look live when nothing
is running. If the date is not today, it is stale.

### Useful flags

```python
!python gguf_setup.py --recommended         # everything: proven model + config
!python gguf_setup.py --status              # processes, GPU, log tail, tunnel URL
!python gguf_setup.py --stop                # stop server + tunnel
!python gguf_setup.py --tunnel-only         # new tunnel URL, model stays loaded
!python gguf_setup.py --ctx 16384           # smaller context (more headroom)
!python gguf_setup.py --no-kv-offload       # KV cache in RAM, for huge contexts
!python gguf_setup.py --model /kaggle/input/kat-model/KAT-Coder-V2.5-Dev.i1-Q5_K_M.gguf
!python gguf_setup.py --model /kaggle/temp/models/manual/KAT-Coder-V2.5-Dev.i1-Q5_K_M.gguf
!python gguf_setup.py --alias my-model      # if your client expects another name
!python gguf_setup.py --recommended --token "sk-your-secret-token"   # custom bearer token

!python gguf_setup.py --list-models         # what .gguf files are cached
!python gguf_setup.py --clean               # delete every cached .gguf (keeps the build)
!python gguf_setup.py --recommended --no-warmup   # start faster, first reply slower
!python gguf_setup.py --preset qwen4        # Qwen4-35B-A3B flags (see below)
!python gguf_setup.py --download <url>      # fetch a .gguf, size-checked
!python gguf_setup.py --lora adapter.gguf:0.75
```

---

## Presets

`--preset` selects the flags a model family needs. Default is `kat`, which is
the configuration proven in this repo. Nothing changes if you ignore presets.

| Preset | For | What it sets |
|---|---|---|
| `kat` | Qwen3.6-class coders (KAT-Coder, Qwen3.6-*, Tiel) | defaults, `--no-reasoning-preserve` |
| `qwen4` | Qwen4-35B-A3B | Qwen's sampling values, `--reasoning on`, `--no-mmproj`, engram table in RAM |

### Qwen4-35B-A3B on 2 x T4

Qwen4 is a 35B-total / 3B-active MoE **plus a separate ~20B n-gram ("engram" /
"PLE") table**. That makes the files larger than a plain 35B model:

| Quant | Size |
|---|---|
| `UD-IQ2_XXS` | 23.4 GB |
| `UD-IQ2_M` | 26.6 GB |
| `UD-IQ3_XXS` | 28.7 GB |
| `UD-IQ4_XS` | 32.0 GB |
| `UD-Q4_K_M` | 35.2 GB |

Do not try to fit all of that in VRAM. The engram table is a **lookup**, not a
matrix multiply, and only 3B parameters activate per token - so the `qwen4`
preset keeps the table in system RAM with:

```
-ot per_layer_token_embd=CPU
```

Community reports put this at **40+ tok/s at 262k context on dual T4**. If VRAM
is still tight, move routed experts to RAM too:

```python
!python gguf_setup.py --preset qwen4 \
    --model /kaggle/temp/models/qwen4/q4.gguf \
    --ctx 131072 --n-cpu-moe 20 --moe-cache-mib 8192
```

Notes worth knowing before you spend the download:

- **MTP made decoding slower** on dual T4 in community testing. Leave it off.
- Sampling matters. llama.cpp's defaults (`min-p 0.05`, `repeat-penalty 1.1`)
  degrade Qwen4; the preset sets Qwen's published values instead.
- Several users report **tool-call looping** with the base Qwen4 in agent
  harnesses. A LoRA fine-tune with a measured loop-rate reduction exists:

  ```python
  !python gguf_setup.py --preset qwen4 --lora adapter.gguf:0.75
  ```

- Kaggle gives ~30 GB RAM. Keep `--ctx` at 65536-131072, not 262144.

### Recommended Qwen4 configuration

If you just want the best Qwen4 you can get on 2 x T4 for coding agents, use
this and change nothing else:

```python
!python gguf_setup.py --preset qwen4 --ctx 65536 --reasoning-budget 32768 \
    --model /kaggle/temp/models/manual/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
    --lora /kaggle/temp/models/manual/Qwen4-35B-A3B-Pi-Hermes-Concise-LoRA-v3-f16.gguf:0.75
```

Why these values:

| Choice | Reason |
|---|---|
| `UD-Q4_K_XL` | Highest quant that fits. A 263-sample study measured IQ2_XXS at 79.85% vs BF16 87.07%; quant level is measurable, so pay for bits. |
| `--ctx 65536` | The only context where Q4_K_XL's 24.7 GB of weights stay in VRAM. 128k needs expert offload, which costs speed and RAM. |
| `--lora ...:0.75` | Agent/tool-use tune with a measured loop rate of 1.9% -> 0.7%. 0.75 keeps 128k long-context coherence; 1.0 drops it to ~83%. |
| `--reasoning-budget 32768` | Caps thinking so a looping thought cannot burn the whole context. Lower it to 16384 if replies feel slow. |

LoRA variant matters: use the **fused** `-v3-f16` file. The `-v3-unmerged-f16`
file fails on llama.cpp's unsloth dynamic GGUFs with
`LoRA tensor 'blk.0.attn_gate.weight' does not exist in base model`.

### Recommended model: KAT-Coder-V2.5 Dev, Q5_K_M

`--recommended` uses exactly this, so you do not have to remember it:

```
mradermacher/KAT-Coder-V2.5-Dev-i1-GGUF
  KAT-Coder-V2.5-Dev.i1-Q5_K_M.gguf   24.73 GB
```

Measured on 2 x T4 with `-c 131072`, `-ctk q8_0 -ctv q8_0`:

| Metric | Value |
|---|---|
| Weights | 23.0 GiB |
| VRAM in use | ~26,600 MiB of 30,720 MiB |
| Decode | 50-60 tok/s |
| First token after warm-up | 1.5 s |
| Warm-up (one-time, at startup) | 2-3 min |

Why Q5_K_M and not bigger: **Q6_K does not fit.** At 131k context the KV cache
plus compute buffers take ~2.5 GiB, and `bartowski` Q6_K is 28.0 GiB of weights,
`mradermacher` Q6_K is 26.6 GiB - both leave under 1 GiB of headroom, which
fails on load or on the first long conversation. Q5_K_M is the largest quant
that fits with ~4 GiB to spare.

Why non-abliterated: abliteration removes the refusal direction, which costs
some reasoning accuracy. If you want that uncensored behaviour back, the exact
twin is `KAT-Coder-V2.5-Dev-35B-A3B-MTP-ABLITERATED.i1-Q5_K_M.gguf` (25.35 GB,
~1 GiB more VRAM) - same upgrade, keeps the abliterated weights.

### Switching models

The recommended section above is the proven configuration. If you already have
a different KAT build cached, point `--model` at it explicitly - with several
`.gguf` files present the script picks the **largest** one and will otherwise
load a model you did not expect. `--list-models` shows everything that is cached.

```python
!python gguf_setup.py \
    --model /kaggle/temp/models/other-model.gguf --ctx 131072
```


---

## Stop

**Kaggle -> Session -> Stop Session** (top-right).

This is the important one: GPU hours are consumed while the notebook runs,
whether or not you are using it. Stop the session when you finish working.

`!python gguf_setup.py --stop` only stops the server and tunnel inside a running
session. It does not stop the session or the GPU billing.

---

## Restart

Every restart is the same three steps:

| Step | Where | Do |
|---|---|---|
| 1 | Kaggle | Start Session |
| 2 | Notebook cell | `!python gguf_setup.py --recommended` |
| 3 | Your PC | point OpenCode at the new URL |

Quick tunnel URLs change on every restart. Use the helper with the URL the
script printed:

```powershell
.\update-kat-url.ps1 https://example-words-here.trycloudflare.com
```

`example-words-here` is a placeholder. Each session prints a different random
three-word name - paste whatever `READY` printed, with or without the trailing
`/v1` (the script adds it).

It rewrites `baseURL` in `~/.config/opencode/opencode.json`, backs up the old
file, validates the JSON, and pings the tunnel.

Prefer doing it manually? Edit the `kaggle-kat` provider:

```json
{
  "providers": {
    "kaggle-kat": {
      "name": "Kaggle KAT",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "https://example-words-here.trycloudflare.com/v1",
        "apiKey": "sk-local"
      },
      "models": {
        "kat-coder-v2.5": {
          "name": "KAT-Coder V2.5 Q5_K_M",
          "capabilities": { "tools": true, "input": ["text"], "output": ["text"] },
          "limit": { "context": 131072, "output": 32768 },
          "compatibility": { "maxTokensField": "max_tokens", "streamUsage": true }
        }
      }
    }
  }
}
```

OpenCode reloads config live. No restart needed.

### Verify before blaming OpenCode

```powershell
curl.exe -H "Authorization: Bearer sk-local" https://example-words-here.trycloudflare.com/v1/models
```

One JSON model list means the whole chain works.

---

## Troubleshooting

First, always:

```python
!python gguf_setup.py --status
```

### `429` / `Tunnelstore request failed` (quick-tunnel rate limit)

Cloudflare limits **account-less** quick tunnels per IP, and Kaggle sessions often
share those IPs. This is the limit, not a broken setup.

The script now retries on its own (30 s, 60 s, 120 s) and reuses a tunnel that is
already answering. If it still gives up:

```python
# the model is loaded and running - do NOT restart the session
!python gguf_setup.py --tunnel-only
```

`--tunnel-only` makes a fresh tunnel URL without reloading the 24.7 GB model, so
it costs seconds. Run it again every few minutes until you get a URL. Typical
clear time is **5-10 minutes**.

If it never clears, use a named tunnel (needs a free Cloudflare account):

```bash
cloudflared tunnel login
cloudflared tunnel create kat
```

then run that named tunnel against `http://127.0.0.1:8080`.

| Symptom | Meaning | Action |
|---|---|---|
| `No GPU visible` | Accelerator not set | Settings -> GPU T4 x2, restart session |
| `libggml-cuda.so missing` | CPU-only build | Delete `/kaggle/temp/llama` and re-run |
| `CUDA backend still cannot load` | CUDA 12 libs absent | Check the cudart archive downloaded fully |
| `server died` + `cudaMalloc failed` | Context too big for VRAM | `--ctx 16384` or `--no-kv-offload` |
| VRAM 0 MiB while CPU is pegged | GPU backend not used | Re-run; the `ldd` line in the output says why |
| `nvidia-smi` fine but ~0.5 tok/s | CPU inference | Same as above |
| `not a valid GGUF` | Truncated file, or an HTML error page saved as `.gguf` | Re-run `--download`; it resumes and re-checks |
| `is shard 2 of 3` | Passed a later shard of a split model | Pass the `-00001-of-` file |
| `incomplete split GGUF` | Not every shard was downloaded | Download all parts into one folder |
| `Not enough disk` | Model + build exceed free space | `--clean`, or pick a smaller quant |
| `expects a direct .gguf link` | A repo page URL was pasted | Copy the `resolve/main/....gguf` link |
| `Internet is off` | New session reset the setting | Settings -> Internet -> On |
| `port 8080 is still held` | Another process owns the port | The message names it; kill it or restart the session |
| Tunnel URL `ENOTFOUND` | Session or tunnel died | Restart session, re-run the script |
| Reply empty, only thinking | Reasoning model + small `max_tokens` | Raise the limit to 512 or more |
| `401` or a JSON `error` field | Missing API key header | `Authorization: Bearer sk-local` |

---

## Limits (Kaggle, as observed on this account)

| Limit | Value |
|---|---|
| Weekly GPU quota | **30 GPU-hours**, resets **Saturday 00:00 UTC** |
| Max runtime per session | **12 hours** |
| Idle sessions | Stopped automatically by Kaggle |
| Concurrent sessions | Limited (2) |

- The 12 h is a per-session cap, not a separate budget.
- The 30 h is the weekly pool; restarting does not refund it.
- Whether `GPU T4 x2` consumes quota at 2x wall-clock is unconfirmed. Assume it
  might, and plan for about 15 h of notebook time per week.
- `/kaggle/temp` (model binaries and any download) is wiped each new session, so
  the model is re-fetched every time unless it lives in a private dataset.

---

## Security

- The quick tunnel is a **public URL**. Your only protection is the bearer
  token (`--token`, default `sk-local`). Set a long random value for anything
  beyond a throwaway demo:
  `!python gguf_setup.py --recommended --token "$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"`
  and pass the same `--token` to `--status`, `--tunnel-only`, and
  `update-kat-url.ps1 -Token`.
- `--token` is visible in `ps` output on the notebook host (it becomes
  `llama-server --api-key ...`); this is a shared-machine hygiene limit, not a
  reason to reuse a real API key.
- Keep the model dataset **private**.
- Never commit the tunnel URL or key to a public repository.
- Treat model output as untrusted; it is a language model, not a verifier.

---

## Files

| File | Purpose |
|---|---|
| `gguf_setup.py` | Start / stop / status script (this folder) |
| `README.md` | This document |
| `update-kat-url.ps1` | Rewrites the OpenCode provider URL (and `-Token`) after a restart |
