# Inkling 2 Mini — Multi-GPU Colab Baseline, Compilation & Optimization Plan

This plan combines **Google Colab CLI (`v0.8.0`)**, **Google Drive artifact caching**, and [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) (now installed as the `inference-optimisation` skill and cloned into [`inference-optimisation-skill/`](../inference-optimisation-skill)) to systematically baseline, compile, hill-climb, and qualify **Inkling 2 Mini** across Colab GPUs before moving on to **GLM-5.3-Flash**.

---

## Architecture & Google Drive Layout

```mermaid
flowchart TD
    CPU["Phase 1: CPU Session (0.08 CU/hr)"] -->|"hf download + curl"| Drive["Google Drive: MyDrive/colab-llm/"]
    Drive --> W["weights/Inkling-2-Mini-GGUF/ (Q2, Q4, Q8, mmproj, DSpark)"]
    Drive --> B["bin/ (unsloth-portable + sm75/sm80/sm89/sm90/sm120 builds)"]
    Drive --> C["caches/ (vLLM / TorchInductor JIT caches)"]
    Drive --> R["results/ (PLAN.md, THEORY.md, ledger.jsonl, best-config.json)"]

    GPU["Phase 3–4: GPU Session (T4 / L4 / A100 / G4 / H100)"]
    W -->|"Fast copy to local NVMe /content/models/"| GPU
    B -->|"Extract to /content/llama.cpp"| GPU
    GPU -->|"bench.py inside VM (http://127.0.0.1:8080)"| Opt["Interleaved ctl -> cand -> ctl"]
    Opt -->|"colab download + Drive backup"| R
    Opt -->|"Phase 5: Pin winners"| Models["models.json (1-command on-demand presets)"]
```

> [!IMPORTANT]
> **Two Drive Rules Enforced by [`colab_runner.py`](../colab_runner.py):**
> 1. **Stage weights on a CPU VM (0.08 CU/hr)** — never burn 10 CU/hr on a G4 just to download 50 GB from Hugging Face.
> 2. **Always copy Drive → local NVMe (`/content/models/`) before launching** — never `mmap` a GGUF or execute compiled binaries straight off Google Drive FUSE.

---

## Pre-Computed Physics Ceilings (Phase 2 — Complete)

Generated via `inference-optimisation-skill/scripts/ceiling.py` in [`THEORY.md`](../THEORY.md) (using Inkling 2 Mini's 48 logical layer visits, 5.4B effective active params, 8 global-attention KV visits, and conservative ~85–95% effective GPU bandwidths — to be replaced with live `probe-hw` numbers during Phase 3):

| Colab GPU | SM Arch | Est. Eff. BW | Target Quant + KV | c1 Decode Ceiling (4K, no spec) | c1 Decode Ceiling (32K, DSpark n=2) | c4 Ceiling (4K, no spec) | Prefill Ceiling (4K) | Expected Bottleneck & Best Lever |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **T4 (16 GB)** | `sm75` | ~260 GB/s | `UD-Q2_K_XL` + Q8 KV | 112 tok/s | 103 tok/s | 828 tok/s | 2,659 tok/s | Bandwidth + 16 GB VRAM cap → Q2 100% GPU vs. Q4 partial CPU MoE offload |
| **L4 (24 GB)** | `sm89` | ~280 GB/s | `UD-Q4_K_XL` + Q8 KV | 70 tok/s | 68 tok/s | 490 tok/s | 5,499 tok/s | Bandwidth (~60% reached by prebuilt) → SM89 compile + DSpark at long ctx |
| **A100 (40/80 GB)** | `sm80` | ~1,400 GB/s | `UD-Q4_K_XL` + F16 KV | 345 tok/s | 319 tok/s | 2,380 tok/s | 14,180 tok/s | **Kernel-launch bound** in `llama.cpp` → SM80 compile + DSpark + vLLM |
| **G4 (96 GB Blackwell)** | `sm120` | ~1,500 GB/s | `UD-Q4_K_XL` / NVFP4 | 370 tok/s | 342 tok/s | 2,550 tok/s | 22,725 tok/s | **Kernel-launch bound** in `llama.cpp` → **vLLM native NVFP4/MXFP8 + DSpark** |
| **H100 (80 GB)** | `sm90` | ~3,000 GB/s | `UD-Q4_K_XL` / NVFP4 | 739 tok/s | 684 tok/s | 5,100 tok/s | 44,949 tok/s | **Heavily launch bound** in `llama.cpp` → **vLLM nightly + CUDA graphs + DSpark** |

> [!TIP]
> Notice what `ceiling.py` caught before spending a single Compute Unit: at `c4` concurrency, DSpark actually *lowers* the short-context ceiling (e.g., 490 → 434 tok/s on L4) because 4 concurrent streams × multiple draft tokens activate a larger union of the 128 MoE experts. We should therefore sweep DSpark separately for `c1` vs. `c4` and short vs. long context.

---

## Step-by-Step Execution Plan

### Phase 0: Environment, Auth & Entitlement Check (~1 min, 0 CU)
1. Authenticate `google-colab-cli`:
   - **Desktop (macOS/Linux with keyring):** `colab usage` (completes remote copy-paste OAuth2 once).
   - **Headless Linux / this VM:** install `gcloud` and run `gcloud auth application-default login --no-launch-browser --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory`, then pass `--auth=adc`.
2. Ensure an `ed25519` SSH key exists (`~/.ssh/id_ed25519`) for optional port forwarding (`id_rsa` is rejected by Colab).
3. Run `colab usage` to verify balance and record which GPUs are available on your subscription tier (`T4`, `L4`, `A100`, `G4`, `H100`).

### Phase 1: One-Time Google Drive Staging (~5 min on CPU, ~0.01 CU)
Stage the full Inkling 2 Mini test pack (~51 GB total, or ~19 GB with `--only-q4`) into `/content/drive/MyDrive/colab-llm/` using a cheap **CPU** runtime:

```bash
# 1. Create cheap CPU session (0.08 CU/hr)
python3 /home/antigravity/colab-model-runner/colab_runner.py stage-drive -s stage-drive

# 2. Mount Google Drive interactively (required once per session)
colab drivemount -s stage-drive

# 3. Download UD-Q2_K_XL (9.1GB), UD-Q4_K_XL (17.6GB), UD-Q8_K_XL (22.9GB),
#    mmproj-F16 (0.64GB), dspark-Q8_0 (0.40GB), and Unsloth portable CUDA12 tarball
python3 /home/antigravity/colab-model-runner/colab_runner.py stage-drive -s stage-drive --existing-session

# 4. Stop CPU VM immediately
python3 /home/antigravity/colab-model-runner/colab_runner.py down stage-drive
```

### Phase 2: Per-GPU Hardware Probe & Baseline Matrix (~3–5 CU total)
Run the exact same standardized sequence on each available Colab GPU (`T4` → `L4` → `A100` → `G4` → `H100`), stopping each VM immediately after downloading its artifacts:

For each GPU `<G>` (e.g., `L4`, preset `inkling-2-mini-l4`):
1. **Provision & mount Drive:**
   ```bash
   colab new -s bench-l4 --gpu L4
   colab drivemount -s bench-l4
   ```
2. **Real hardware probe (`probe-hw`):** Measure actual device-to-device memory bandwidth (GB/s), BF16/FP16 GEMM TFLOPS, SM arch, VRAM, driver, and boost clocks — update `ceilings/inkling-<G>.json` with *measured* numbers:
   ```bash
   python3 /home/antigravity/colab-model-runner/colab_runner.py probe-hw bench-l4
   ```
3. **Cold-start timing & baseline launch (`up --drive-cache`):** Record Drive→NVMe copy throughput (MB/s) vs. fresh `hf download` speed, and boot the Unsloth prebuilt `llama-server`:
   ```bash
   python3 /home/antigravity/colab-model-runner/colab_runner.py up inkling-2-mini-l4 -s bench-l4 --existing-session --drive-cache
   ```
4. **Standardized baseline benchmark (`bench.py` inside VM):** Fixed 6-prompt panel (`--reps 6` median), `c1` decode, `c4` aggregate, cold prefill (`4K`, `16K`, `32K`), TTFT, and `nvidia-smi` VRAM watchdog:
   ```bash
   python3 /home/antigravity/colab-model-runner/colab_runner.py bench bench-l4 \
     --name l4-prebuilt-base --model inkling-2-mini-l4 --mem-cap-gib 22.0 --prefill-lengths 4096,16384
   ```
5. **Compute cost efficiency:** Record both `tok/s` and **`tokens per Compute Unit`** (`tok/s × 3600 / CU_per_hr`) to identify the true price/performance winner across GPUs!

### Phase 3: Per-GPU Compilation & Hill-Climb Tuning (Same Session per Triplet)

Following `inference-optimisation-skill` ground rules (**1 lever per experiment**, interleaved **`ctl → cand → ctl` inside the same Colab VM**, accept only if beating **both** neighboring controls with <3% regression on any other metric, log all wins & failures in `PLAN.md`):

| Priority | Lever | What We Test | Target GPUs | Expected Payoff |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **SM-Native Compile + Drive Binary Cache** | Run `build-llama <sess> --source mainline --cache-to-drive` (`-DCMAKE_CUDA_ARCHITECTURES=<sm>`, `-DGGML_CUDA_FA_ALL_QUANTS=ON`), then A/B `--bin-mode prebuilt` vs. `--bin-mode drive-native` (and cache the winning tarball in Drive `bin/`!) | All (`sm75`, `sm80`, `sm89`, `sm90`, `sm120`) | Cuts future startup to ~5s; tests whether SM-native kernels beat Unsloth's portable CUDA12 build |
| **2** | **Startup: Drive Copy vs. HF Xet** | Measure cold startup time (download/copy + model load + first token) for Drive→NVMe copy vs. direct `hf download` | `L4`, `G4` | Determines whether Drive caching is actually faster for 18 GB Inkling (vs. essential for 120 GB GLM-5.3-Flash) |
| **3** | **DSpark Speculative Decoding Sweep** | Sweep `--spec-draft-n-max` (`off` vs. `2` vs. `3` vs. `4`) at `4K` and `32K` context for both `c1` and `c4` | `L4`, `A100`, `G4`, `H100` | +10–25% on `c1` / long context; identifies where `c4` should disable or shorten drafting |
| **4** | **KV Cache Quant & Prefix Caching** | Sweep `--cache-type-k/v` (`f16` vs. `q8_0` vs. `q4_1`), verify `cached_tokens > 0`, measure max stable context | All | 2×–3× context capacity with <7% decode cost |
| **5** | **Prefill Batching & T4 Hybrid Offload** | Sweep `-b` / `-ub` (`512`, `1024`, `2048`, `4096`); on **T4**, A/B `UD-Q2_K_XL` (100% GPU) vs. `UD-Q4_K_XL` (`-ot` partial CPU MoE offload) | All / `T4` | Higher prefill tok/s & optimal T4 quality-vs-speed curve |
| **6** | **Engine Showdown: `llama.cpp` vs. `vLLM` (NVFP4/MXFP8)** | On `G4` / `A100` / `H100`, run `inkling-2-mini-vllm` with Drive-persisted `VLLM_CACHE_ROOT` + DSpark (`num_speculative_tokens=7`) and benchmark with the exact same `bench.py` | `A100`, `G4`, `H100` | **Biggest potential jump (2×–4×)** on high-BW GPUs where `llama.cpp` is launch-bound |

### Phase 4: Qualification Gates & Publishing Winners
Before declaring any per-GPU config "final" and writing it into [`models.json`](../models.json):
1. **Long-Context Needle Gate:** Run `bench.py --long <max_ctx>` (50% then 100% of target context, e.g., `32768` on L4, `131072` on G4) — require **3/3 exact-match secret codes** and zero `LOOP`/`REQ_FAIL` flags.
2. **Concurrent Soak:** Verify `c4` concurrent streams stay under the VRAM cap without OOM or silent degradation.
3. **Tool-Calling & Vision Sanity Check:** Run a multi-turn tool call + image prompt against the winning endpoint.
4. **Pin & Publish:** Record exact `llama.cpp` git commit / Unsloth release tag / vLLM nightly wheel digest + Hugging Face commit SHA in [`models.json`](../models.json), save per-GPU `best-config.json` + `PLAN.md` + `ledger.jsonl` locally and to Google Drive, and produce a final **GPU Scorecard** (`tok/s`, `% of ceiling`, `startup_s`, `CU/hr`, `tok/CU`).

---

## Compute Budget & Guardrails
- **Estimated total spend:** ~0.01 CU (Phase 1 CPU staging) + ~3–5 CU (Phase 2 multi-GPU baselines) + ~6–10 CU (Phase 3–4 per-GPU compile & hill-climb) ≈ **10–15 CU total** (well under 1% of a 2,000 CU Google AI Ultra monthly allowance).
- **Hard rule:** Every GPU phase ends with `colab stop -s <session>` + `colab sessions` verification so zero idle VMs are left running.

---

## Decisions Needed Before Starting Live Execution
1. **Which Colab GPUs does your account have access to?** (e.g., Free `T4` only, Pro `T4`/`L4`/`A100`, or Pro+/AI Ultra `T4`/`L4`/`A100`/`G4`/`H100`)
2. **Where should we run the live commands?**
   - Option A: Authenticate `colab` right here in this VM (via `gcloud` ADC or copy-paste OAuth) so I can drive the probes, builds, and `bench.py` loops directly.
   - Option B: You run the exact [`colab_runner.py`](../colab_runner.py) commands from your own terminal and share back `hw_probe.json` + `ledger.jsonl` for analysis and next-lever selection.
3. **Drive staging scope:** Stage all 3 Inkling 2 Mini quants (`UD-Q2_K_XL`, `UD-Q4_K_XL`, `UD-Q8_K_XL` + vision + DSpark ≈ **51 GB**) or start with `UD-Q4_K_XL` only (**~19 GB**)?
