# Running Open-Weight Models On Demand with Google Colab CLI

> [!NOTE]
> **Model Name Check:** Based on current open-weight releases, this recipe targets:
> - **Inkling 2 Mini** (`thinkingmachines/Inkling-2-Mini` / `unsloth/Inkling-2-Mini-GGUF`) — Thinking Machines Lab's 26.4B total / 3.4B–5.4B active looped-transformer MoE multimodal model (Apache 2.0, 1M context), matching *"Incogni-mini-2"*.
> - **GLM-5.3** (`zai-org/GLM-5.3`, 744B total / 40B active MoE) and **GLM-5.3-Flash** (`zai-org/GLM-5.3-Flash`, 320B total / 18B active multimodal MoE), matching *"GLM-53"*.

---

## 1. Architecture: On-Demand Colab Model Serving

`google-colab-cli` (v0.8.0) turns Google Colab runtimes into scriptable, ephemeral GPU VMs from your terminal—no browser tab required.

```mermaid
flowchart LR
    Local["Local Terminal / Agent"] -->|"colab new --gpu L4"| VM["Colab GPU VM (/content)"]
    Local -->|"colab exec (bootstrap + health)"| VM
    HF["Hugging Face Hub"] -->|"hf download (Xet)"| VM
    Drive["Google Drive (optional cache)"] -.->|"colab drivemount"| VM
    VM -->|"llama-server :8080 or vLLM :8000"| API["OpenAI-Compatible API"]
    Local <-->|"colab ssh --proxy-mode (SSH -L)"| API
    Local -->|"colab stop (zero idle burn)"| VM
```

### Colab GPU Shapes & Compute-Unit Burn Rates

| `--gpu` Flag | Hardware | VRAM | CPU / System RAM | Disk | Approx. Burn Rate | Plan Tier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `T4` | NVIDIA Tesla T4 | 16 GB | 2 cores / 12 GiB | ~253 GB | ~1.15 CU/hr | Free / Paid |
| `L4` | NVIDIA L4 | 24 GB | 12 cores / 52 GiB | ~253 GB | ~1.94 CU/hr | Pro / AI Pro+ |
| `A100` | NVIDIA A100 | 40 or 80 GB | 12 cores / ~83–167 GiB | ~235–253 GB | ~5.3–7.0 CU/hr | Paid / Pro+ |
| `H100` | NVIDIA H100 | 80 GB | ~26 cores / ~167 GiB | ~235–253 GB | ~18.0 CU/hr | Pro+ / AI Ultra |
| `G4` | RTX PRO 6000 Blackwell | **96 GB** | 48 cores / **176 GiB** | ~253 GB | ~10.05 CU/hr | Pro+ / AI Ultra |

> [!TIP]
> **Sweet spots:**
> - **L4 (24 GB)** is the best bang-for-buck for Inkling 2 Mini (~1.94 CU/hr, boots in seconds, holds 4-bit `UD-Q4_K_XL` + vision projector + DSpark drafter 100% in VRAM).
> - **G4 (96 GB VRAM + 176 GiB RAM = ~272 GiB combined)** is the workhorse for lossless 27B–32B models, vLLM serving, and CPU+GPU offloaded 300B-class MoEs like **GLM-5.3-Flash**.

---

## 2. Installation & Authentication

### Install (already completed in this VM)

```bash
uv tool install google-colab-cli
# or: pip install google-colab-cli
colab version   # -> Version: 0.8.0
```

### Authentication: Desktop vs. Headless Linux

`google-colab-cli` supports two global auth flags (passed *before* the subcommand):

1. **Interactive OAuth2 (`--auth=oauth2`, default)** — best on macOS or desktop Linux with an active OS keyring:
   - Uses Google's remote copy-paste redirect (`https://sdk.cloud.google.com/applicationdefaultauthcode.html`), so it works even over SSH without opening a local callback port.
   - Run `colab usage` or `colab sessions` once, open the printed URL, approve, and paste the auth code.
   - **Headless Linux gotcha:** v0.8.0 stores OAuth tokens in the OS keyring via Python `keyring`. On a headless server/VM with `keyring.backends.fail.Keyring` (no GNOME Keyring/D-Bus), `--auth=oauth2` will succeed for one command but cannot persist the token across commands.
2. **Application Default Credentials (`--auth=adc`)** — best for headless servers, CI, and coding agents:
   ```bash
   gcloud auth application-default login --no-launch-browser \
     --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory

   colab --auth=adc usage
   ```

> [!WARNING]
> Do not confuse `colab auth` with CLI authentication. `colab auth` injects GCP credentials *inside* the remote VM kernel (for BigQuery/GCS); it does not authenticate the `colab` CLI itself.

### SSH Key Requirement (for port forwarding & `colab ssh`)

Colab's SSH gateway **rejects RSA keys** (`id_rsa`). Generate an `ed25519` key if you don't have one:

```bash
ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519 -N ""
```

*(Note: Colab blocks SSH on the Free tier and unlocks it once your account has a paid compute-unit balance. On the Free tier, use `colab exec` / `colab run` instead.)*

---

## 3. Recipe: Running Inkling 2 Mini on Colab CLI

### Hardware Sizing for Inkling 2 Mini

| Preset / Quant | Disk Size | Min VRAM | Recommended Colab GPU | Approx. Decode Speed |
| :--- | :--- | :--- | :--- | :--- |
| `UD-Q2_K_XL` (2-bit) | 9.14 GB | ~11 GB | `--gpu T4` (16 GB, free/cheap) | ~31 tok/s |
| `UD-Q4_K_XL` (4-bit, **98.0% top-1**) + `mmproj` + DSpark | ~18.7 GB | ~20 GB | `--gpu L4` (24 GB, **recommended**) | ~43+ tok/s |
| `UD-Q8_K_XL` (8-bit lossless) + `mmproj` + DSpark | ~23.9 GB | ~28 GB | `--gpu A100` (40/80 GB) or `--gpu G4` (96 GB) | ~67–125+ tok/s |
| Native `thinkingmachines/Inkling-2-Mini` (NVFP4/MXFP8 via vLLM) | ~20 GB | ~24–48 GB+ | `--gpu G4` (96 GB) or `--gpu H100` (80 GB) | High throughput + batching |

### Option A: Interactive OpenAI-Compatible Server (Recommended)

Using the reusable launcher built in [`colab_runner.py`](../colab_runner.py) and [`models.json`](../models.json):

```bash
# 1. Inspect available presets
python3 /home/antigravity/colab-model-runner/colab_runner.py list

# 2. Spin up L4 VM, download Unsloth portable CUDA12 llama-server + Inkling-2-Mini UD-Q4_K_XL,
#    start server on :8080, and wait for /health
python3 /home/antigravity/colab-model-runner/colab_runner.py up inkling-2-mini-l4

# 3a. Query directly over `colab exec` (works without SSH, even on Free tier w/ T4 preset)
python3 /home/antigravity/colab-model-runner/colab_runner.py prompt \
  inkling-2-mini-l4 "Write a fast LRU cache in Python with type hints."

# 3b. Or tunnel :8080 to your machine (paid tier) for curl, OpenAI SDK, coding agents, or WebUI
python3 /home/antigravity/colab-model-runner/colab_runner.py tunnel inkling-2-mini-l4 --port 8080

# 4. ALWAYS release the VM when done so you stop burning compute units
python3 /home/antigravity/colab-model-runner/colab_runner.py down inkling-2-mini-l4
```

Once tunneled, hit the local OpenAI endpoint from any client:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling-2-mini-l4",
    "messages": [{"role": "user", "content": "Explain looped transformers in 3 bullets."}],
    "temperature": 1.0,
    "top_p": 1.0
  }'
```

### Option B: Ephemeral One-Shot Script (`colab run`)

For batch or ad-hoc runs where you **never** want to risk forgetting `colab stop`, [`inkling_oneshot.py`](../inkling_oneshot.py) uses `colab run` as its shebang (`#!/usr/bin/env -S colab run --gpu L4 --timeout 0`):

```bash
/home/antigravity/colab-model-runner/inkling_oneshot.py "Summarize the pros and cons of MoE vs dense models."
```

`colab run` automatically allocates the L4, runs the script, streams output to stdout, and **tears down the VM on exit** (even on error).

---

## 4. Building an On-Demand System You Can Reuse Anytime

To turn this into a repeatable "spin up any model when needed" setup rather than a one-off experiment:

1. **Declarative Preset Catalog ([`models.json`](../models.json)):** Keep GPU tier, Hugging Face repo, quant files, engine (`llama-cpp`, `vllm`), sampling defaults, and context-size flags in JSON so adding a new model is a 10-line entry—no code changes.
2. **Prebuilt Portable Binaries over Source Builds:** Downloading Unsloth's portable CUDA12 `llama-server` tarball takes ~10 seconds vs. 10–15 minutes compiling `llama.cpp` on every fresh VM.
3. **Avoid Re-Downloading Weights (Optional Drive Cache):** `/content` is wiped on `colab stop`. If you spin up the same model frequently (especially 20–150 GB weights), mount Google Drive (`colab drivemount -s <name>`) and pass `--drive-cache` to [`colab_runner.py`](../colab_runner.py) so weights live at `/content/drive/MyDrive/colab-models/`. *(Note: Google Drive FUSE is slower than local SSD on initial model load; for 18 GB Inkling 2 Mini, Hugging Face Xet downloads directly to Colab's fast local SSD in ~30–60s anyway, so Drive caching pays off most for 100+ GB models.)*
4. **Pass Secrets via `--env`, Not Colab Secrets:** Colab's browser Secrets vault times out when called from `colab exec`. Pass gated-model tokens with `--env HF_TOKEN=...` (handled automatically by `colab_runner.py` when `HF_TOKEN` is exported locally).
5. **Hard Idle-Burn Guardrails:** Idle VMs keep burning compute units (e.g., G4 burns ~10.05 CU/hr at 0% utilization). Prefer `colab run` for batch jobs, or add an auto-shutdown watchdog timer inside your remote launcher for interactive sessions.
6. **Know Colab's Hard Limits:** 24-hour max runtime even on Pro+/AI Ultra, dynamic GPU pool capacity (A100/H100 can queue; build a fallback from `G4` -> `A100` -> `L4`), and no public production SLA/static HTTPS URL.

---

## 5. What It Would Take to Run GLM-5.3 (and GLM-5.3-Flash)

Z.ai released two models in the GLM-5.3 family with dramatically different hardware footprints:

| Model | Params (Total / Active) | Native FP8 Size | Smallest Usable GGUF | Good-Quality GGUF | Fits Single Colab VM? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GLM-5.3** (Flagship) | 744B / 40B active | 755.6 GB | `UD-IQ1_S`: **216.7 GB** (~223 GB RAM+VRAM) | `UD-IQ2_M`: **238.6 GB** / `UD-Q4_K_XL`: **467.3 GB** | **No (impractical)** |
| **GLM-5.3-Flash** (Multimodal) | 320B / 18B active | 328.3 GB | `UD-IQ1_S`: **93.1 GB** | `UD-IQ3_XXS`: **120.4 GB** / `UD-IQ4_XS`: **156.8 GB** | **Yes, on `--gpu G4`** |

### Why Full 744B GLM-5.3 Does *Not* Fit Cleanly on Colab

Even on Colab's largest runtime (`--gpu G4`: **96 GB VRAM + 176 GiB RAM = ~272 GiB combined, ~253 GB total disk**):

1. **Disk wall:** After Ubuntu + CUDA + PyTorch, a Colab G4 VM only has ~215–230 GB of free disk space on `/content`. Even the most aggressively compressed 1-bit GGUF (`UD-IQ1_S`, 216.7 GB) or 2-bit GGUF (`UD-IQ2_M`, 238.6 GB) will either run out of disk during download/staging or leave zero room for temporary files.
2. **Memory & quality squeeze:** At 4-bit (`UD-Q4_K_XL`, 467.3 GB — where quality is close to baseline), it exceeds G4's entire 272 GiB combined VRAM+RAM by nearly 200 GB. At 1-bit (`UD-IQ1_S`, 72.6% top-1 accuracy), >125 GB of active MoE weights must stream over CPU RAM bandwidth every token, resulting in sluggish single-digit tok/s for degraded quality.
3. **What full GLM-5.3 actually requires:**
   - **Full-speed FP8 (production/vLLM):** 1 node of **8× H200 (141 GB)** or **8× B200 (180 GB)** on GCP/RunPod/Lambda/Modal.
   - **Quantized self-hosted (4-bit `UD-Q4_K_XL`, ~467 GB):** A **512 GB RAM** server/Mac Studio (or 2×/4× multi-GPU node + 512 GB system RAM).
   - **Fastest/cheapest for ad-hoc use:** Hosted API (Z.ai, OpenRouter, etc.) — usually far cheaper than renting an 8-GPU node unless you have sustained volume or strict data-residency requirements.

### What *Does* Work on Colab Today: GLM-5.3-Flash (`--gpu G4`)

**GLM-5.3-Flash** (320B total / 18B active, MIT license, multimodal, hybrid sparse+linear attention) fits nicely on a single Colab **G4** (`96 GB VRAM + 176 GiB RAM + 48 CPU cores`, ~10.05 CU/hr) using MoE expert offloading in `llama.cpp`:

- **`glm-5.3-flash-g4`** (`UD-IQ3_XXS`, **120.4 GB**, 81.6% top-1): ~90 GB on G4 VRAM + ~35 GB in system RAM, leaving >100 GB free disk and plenty of RAM for KV cache.
- **`glm-5.3-flash-g4-q4`** (`UD-IQ4_XS`, **156.8 GB**, 88.2% top-1): ~90 GB on G4 VRAM + ~70 GB in system RAM, ~60 GB free disk.

Both presets are already wired into [`models.json`](../models.json) and can be launched with the exact same command once you have Colab Pro+ / AI Ultra access:

```bash
python3 /home/antigravity/colab-model-runner/colab_runner.py up glm-5.3-flash-g4
```

> [!IMPORTANT]
> **Extra note for GLM-5.3-Flash:** Unsloth's GLM-5.3-Flash llama.cpp support uses the `glm5next/upstream` branch (compiled automatically by `colab_runner.py` in the `llama-cpp-glm53` engine) and takes ~15–25 minutes on first cold start (build + 120 GB download). Using `--drive-cache` on a large Google Drive plan avoids re-downloading 120–157 GB on future sessions.
