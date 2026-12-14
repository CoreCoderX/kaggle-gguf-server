# kaggle-gguf-server

Serve **any GGUF model** on a free Kaggle T4 x2 GPU and connect it to OpenCode,
Claude Code, or any OpenAI-compatible client through a Cloudflare tunnel.

One script, standard library only, no `pip install`. It handles the toolchain,
GPU offload, verification and tunnel for you.

```python
!python kat_setup.py
```

This repo is model-agnostic: it works with any `.gguf`. The worked example
throughout is a 35B-A3B MoE in Q4_K_M, but you only change the download URL and
the `--alias`.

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

Yes. `kat_setup.py` is the whole server side:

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
| Model file | A `.gguf` (Q4_K_M or smaller for 2 x T4) |
| Local machine | OpenCode installed, plus PowerShell if on Windows |

### Get the model into the session

There are two ways. `kat_setup.py` finds either one automatically.

**Option A - download it in the notebook (fastest to start, no upload).**

This is the working example already used with this exact model:

```python
import os, subprocess

os.makedirs("/kaggle/temp/kat", exist_ok=True)

url = ("https://huggingface.co/mradermacher/"
       "KAT-Coder-V2.5-Dev-35B-A3B-MTP-ABLITERATED-i1-GGUF/"
       "resolve/main/"
       "KAT-Coder-V2.5-Dev-35B-A3B-MTP-ABLITERATED.i1-Q4_K_M.gguf")

subprocess.run(["curl", "-L", "-f", "--retry", "5", "-C", "-", "--progress-bar",
                "-o", "/kaggle/temp/kat/kat-q4km.gguf", url], check=True)

# sanity check: this file is exactly 21,713,464,000 bytes
sz = os.path.getsize("/kaggle/temp/kat/kat-q4km.gguf")
print(sz, "OK" if sz == 21713464000 else "WRONG - see note below")
```

Note the `-f` flag: without it, an HTTP error writes a tiny error page into the
`.gguf` file and the download looks like it "succeeded". Check the size, always.

Filename gotcha: the repo is `...-ABLITERATED-i1-GGUF` but the **file** inside it
is `...ABLITERATED.i1-Q4_K_M.gguf` - a dot before `i1`, not a hyphen. A wrong
filename returns `404` with a 15-byte body, so the file ends up 15 bytes.

How that URL is built, piece by piece:

```
https://huggingface.co/mradermacher/KAT-Coder-V2.5-Dev-35B-A3B-MTP-ABLITERATED-i1-GGUF/resolve/main/KAT-Coder-V2.5-Dev-35B-A3B-MTP-ABLITERATED.i1-Q4_K_M.gguf
                      |------------- user -------------||---------------- repo ----------------||------------------------------- file -------------------------------|
```

- `user` = HuggingFace author (`mradermacher`)
- `repo` = the GGUF repo (`...-i1-GGUF`)
- `file` = the exact `.gguf` inside it; open the repo's **Files and versions**
  tab to copy it. Quant suffixes such as `Q4_K_M` must match exactly.
- Using a different model? Only those three parts change; `resolve/main` and the
  rest of the URL stay the same.
- `-C -` resumes a broken download; re-running the cell is safe.
- Needs **Internet -> On** and HuggingFace reachable.
- `/kaggle/temp` is wiped on every new session, so this re-downloads each time
  (a 20 GB model takes a few minutes).
- Always check the size with `ls -lh` before starting. A partial download loads
  as a broken model.

**Option B - upload it once as a private dataset (survives restarts).**

1. Kaggle -> **Datasets** -> **New Dataset**.
2. Upload `kat-q4km.gguf`.
3. Visibility: **Private**.
4. Create. Then in the notebook: **Add Input** -> your dataset.
5. The file appears under `/kaggle/input/<dataset-slug>/`.

Concrete example: if you name the dataset `kat-model`, the slug is `kat-model`
and the path is:

```
/kaggle/input/kat-model/kat-q4km.gguf
```

The `<dataset-slug>` in the path is the dataset name as Kaggle shows it in the
URL, usually your username plus the name, e.g. `sivap/kat-model` -> the mounted
folder is just `kat-model`.

- Attaches in seconds on every future session, no re-download.
- Best when you plan to use the notebook more than once.

Search order in `kat_setup.py`: `/kaggle/input/**/*.gguf` first, then
`/kaggle/temp/**/*.gguf`. If both exist, the dataset copy wins.

---

### Placeholders used below

Every `<...>` has a real value from this setup. Substitute yours where different.

| Placeholder | Meaning | Value used here |
|---|---|---|
| `<user>` | HuggingFace author | `mradermacher` |
| `<repo>` | HuggingFace GGUF repo | `KAT-Coder-V2.5-Dev-35B-A3B-MTP-ABLITERATED-i1-GGUF` |
| `<file>` | exact `.gguf` filename in the repo | `KAT-Coder-V2.5-Dev-35B-A3B-MTP-ABLITERATED.i1-Q4_K_M.gguf` |
| `<dataset-slug>` | Kaggle dataset folder under `/kaggle/input` | `kat-model` |
| `<new-url>` | tunnel URL printed by `kat_setup.py` | `https://example-words-here.trycloudflare.com` |
| model alias | name clients send in requests | `kat-coder-v2.5` |
| API key | value of `--api-key` in the script | `sk-local` |

---

## One-time setup

1. Create a Kaggle Notebook.
2. **Settings -> Accelerator -> GPU T4 x2** (not a single T4 - the model will not
   fit on one).
3. **Settings -> Internet -> On** (needed for the downloads and the tunnel).
4. Upload `kat_setup.py` into the notebook: drag it into `/kaggle/working`, or
   paste it into a cell that begins with `%%writefile kat_setup.py`.

---

## Start

In a notebook cell:

```python
!python kat_setup.py
```

What it does, in order:

1. Downloads the **CUDA 12.8** llama.cpp build and its matching `cudart-...`
   archive.
2. Extracts both, locates the directory the CUDA runtime libraries landed in,
   and puts it on `LD_LIBRARY_PATH`.
3. Runs `ldd` and refuses to start if any CUDA library is still unresolved.
4. Finds the `.gguf` (dataset under `/kaggle/input`, or a download in
   `/kaggle/temp`).
5. Launches `llama-server` with all layers on GPU, split across both T4s.
6. Waits for `listening on http`, then checks that VRAM is actually in use.
7. Starts a Cloudflare quick tunnel and prints the public URL.
8. Calls `/v1/models` itself and refuses to print `READY` unless it gets `200`.
9. Runs one warm-up generation. The **first** generation after loading takes
   **2-3 minutes** on T4 (graph build + page-cache faults on the mmap'd
   weights); every request after it is fast. That cost is paid here, so the
   next `READY` means your first message is actually fast. Skip with
   `--no-warmup`.

Expect **2-4 minutes**, mostly model loading. You are done when you see:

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
!python kat_setup.py --status              # processes, GPU, log tail, tunnel URL
!python kat_setup.py --stop                # stop server + tunnel
!python kat_setup.py --ctx 16384           # smaller context (more headroom)
!python kat_setup.py --no-kv-offload       # KV cache in RAM, for huge contexts
!python kat_setup.py --model /kaggle/input/kat-model/kat-q4km.gguf
!python kat_setup.py --model /kaggle/temp/kat/kat-q4km.gguf
!python kat_setup.py --alias my-model      # if your client expects another name

!python kat_setup.py --list-models         # what .gguf files are cached
!python kat_setup.py --clean               # delete every cached .gguf (keeps the build)
!python kat_setup.py --preset qwen4        # Qwen4-35B-A3B flags (see below)
!python kat_setup.py --download <url>      # fetch a .gguf, size-checked
!python kat_setup.py --lora adapter.gguf:0.75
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
!python kat_setup.py --preset qwen4 \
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
  !python kat_setup.py --preset qwen4 --lora adapter.gguf:0.75
  ```

- Kaggle gives ~30 GB RAM. Keep `--ctx` at 65536-131072, not 262144.

### Recommended Qwen4 configuration

If you just want the best Qwen4 you can get on 2 x T4 for coding agents, use
this and change nothing else:

```python
!python kat_setup.py --preset qwen4 --ctx 65536 --reasoning-budget 32768 \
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

### KAT v2.5, non-abliterated

If you want the unmodified weights instead of the abliterated derivative, the
GGUF is published separately. Same architecture, same speed:

```python
# https://huggingface.co/mradermacher/KAT-Coder-V2.5-Dev-i1-GGUF
# KAT-Coder-V2.5-Dev.i1-Q4_K_M.gguf  = 21,166,758,720 bytes
!python kat_setup.py \
    --model /kaggle/temp/models/kat-normal/kat-normal-q4km.gguf --ctx 131072
```

Pass `--model` explicitly: with several `.gguf` files cached, the script picks
the **largest** one and will otherwise load a different model than you expect.
`--list-models` shows everything that is cached.


---

## Stop

**Kaggle -> Session -> Stop Session** (top-right).

This is the important one: GPU hours are consumed while the notebook runs,
whether or not you are using it. Stop the session when you finish working.

`!python kat_setup.py --stop` only stops the server and tunnel inside a running
session. It does not stop the session or the GPU billing.

---

## Restart

Every restart is the same three steps:

| Step | Where | Do |
|---|---|---|
| 1 | Kaggle | Start Session |
| 2 | Notebook cell | `!python kat_setup.py` |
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
          "name": "KAT-Coder V2.5 abliterated Q4",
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
!python kat_setup.py --status
```

| Symptom | Meaning | Action |
|---|---|---|
| `No GPU visible` | Accelerator not set | Settings -> GPU T4 x2, restart session |
| `libggml-cuda.so missing` | CPU-only build | Delete `/kaggle/temp/llama` and re-run |
| `CUDA backend still cannot load` | CUDA 12 libs absent | Check the cudart archive downloaded fully |
| `server died` + `cudaMalloc failed` | Context too big for VRAM | `--ctx 16384` or `--no-kv-offload` |
| VRAM 0 MiB while CPU is pegged | GPU backend not used | Re-run; the `ldd` line in the output says why |
| `nvidia-smi` fine but ~0.5 tok/s | CPU inference | Same as above |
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

- The quick tunnel is a **public URL**. Your only protection is
  `--api-key sk-local`; change it if you care, and keep the URL private.
- Keep the model dataset **private**.
- Never commit the tunnel URL or key to a public repository.
- This serves an abliterated model; treat its output as untrusted.

---

## Files

| File | Purpose |
|---|---|
| `kat_setup.py` | Start / stop / status script (this folder) |
| `README.md` | This document |
| `update-kat-url.ps1` | Rewrites the OpenCode provider URL after a restart |
