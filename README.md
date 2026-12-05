# local-model-labs-colab

An ephemeral GPU workbench for finding, running, benchmarking, and hill-climbing open-weight LLMs on demand with **Google Colab CLI (`google-colab-cli`)**. Instead of dedicating a local workstation, each preset in [`models.json`](models.json) provisions a clean Colab GPU VM, stages weights onto fast local NVMe (`/content/models`), launches an OpenAI-compatible server on `:8090` (`llama.cpp`) or `:8000` (`vLLM`), and tears the VM down (`colab stop`) so idle burn is zero.

<!-- machine:start -->
## Machine (Colab Ephemeral GPU Fleet)

Measured live via `colab_runner.py probe-hw` (`CUDA 13.0`, Ubuntu container on `/content` ~236 GiB overlay SSD):

- **Tesla T4 (`sm_75`, `1.15 CU/hr` / Free tier):** `15.0 GiB` GDDR6 VRAM (~260 GB/s spec) · 2 vCPUs · `12 GiB` system RAM
- **NVIDIA L4 (`sm_89`, `2.33 CU/hr`):** `22.03 GiB` usable GDDR6 VRAM · **231.5 GB/s** measured copy bandwidth · **60.7 TFLOPS** sustained BF16 GEMM (72W TDP) · 12 vCPUs · `52 GiB` system RAM (`results/inkling-l4/hw_probe.json`)
- **NVIDIA A100-SXM4-40GB (`sm_80`, `5.36 CU/hr`):** `40.0 GiB` HBM2 VRAM (~1,400 GB/s eff.) · 12 vCPUs · `83 GiB` system RAM (`167 GiB` w/ `--high-mem`)
- **High-VRAM Pool Targets (`G4` `10.05 CU/hr` / `H100` `18.0 CU/hr`):** NVIDIA RTX PRO 6000 Blackwell (`sm_120`, `96 GiB` GDDR7 + `176 GiB` RAM, 48 vCPUs) and NVIDIA H100 (`sm_90`, `80 GiB` HBM3 + `167 GiB` RAM)
<!-- machine:end -->

## Current results

Measured live inside Colab VMs using [`colab_runner.py`](colab_runner.py) and [`hillclimb_l4.py`](hillclimb_l4.py):

| Preset | Engine & GPU | Status | Decode (tok/s) | Prefill (short / 16K) | Long Retrieval | Peak VRAM |
|---|---|---|---:|---:|---|---:|
| [`qwen4-35b-t4`](results/qwen4-t4/benchmark.json) | `llama.cpp` b12966 (`T4` · `UD-IQ2_XS` + MTP `n=2`) | qualified | **40.2** / 37.3\* | 638 (8K) | 8.0K ctx (`34.9` tok/s) | 12.84 GiB |
| [`inkling-2-mini-l4`](results/inkling-opt-l4/PLAN.md) | `llama.cpp` b12649 (`L4` · `UD-Q4_K_XL` + F16 KV) | qualified | **39.2** | 914 / 893 | 3/3 @ 25.7K (`34.7` tok/s) | 18.57 GiB |
| [`inkling-2-mini-l4-coding`](results/inkling-opt-l4/PLAN.md) | `llama.cpp` b12649 (`L4` · 64K F16 KV, text-only) | qualified | **39.1** | 911 / 891 | 3/3 @ 25.7K (`34.7` tok/s)† | 18.90 GiB |
| [`inkling-2-mini-l4-dspark-base`](results/inkling-opt-l4/PLAN.md) | `llama.cpp` b12649 (`L4` · Q8 KV + DSpark `n=2`) | baselined | **35.2** | 907 / 867 | — | 19.44 GiB |
| [`inkling-2-small-a100-mmap`](results/inkling-small-a100/benchmark.json) | `llama.cpp` b12649 (`A100` 40GB · 594B `UD-IQ1_S` mmap) | spillover | **0.71** (1.26 pk)‡ | 0.6 (short) | — | 32.94 GiB |

\* `qwen4-35b-t4` hit **40.2 tok/s** on non-thinking codegen (`70.2%` MTP draft acceptance) and **42.2 tok/s** on tool calls vs **37.3 tok/s** with `reasoning_effort: "low"` (`57.3%` MTP acceptance) at **`1.15 CU/hr`** (`35.0 tok/s` per CU/hr).  
† `inkling-2-mini-l4` and `inkling-2-mini-l4-coding` report 6-repetition medians from a single interleaved L4 session (`results/inkling-opt-l4/ledger.jsonl`), with thinking enabled (`temperature: 1.0`); `3/3` exact needle retrieval verified at `25,654` prompt tokens.  
‡ `inkling-2-small-a100-mmap` runs the **594B total / 17B active** MoE (`160.5 GiB` disk) on a `40 GiB VRAM + 83 GiB RAM` standard A100 via `--load-mode mmap --no-repack` (`32.9 GiB` VRAM, `3.3 GiB` heap RSS, `79 GiB` Linux page cache); speed is SSD-page-in bound (`~47 GiB` spillover on `/content`). Use [`inkling-2-small-g4`](models.json) on `G4` (`272 GiB` combined VRAM+RAM) for 100% in-memory serving.

## Visual benchmarks

Charts are generated deterministically from `results/` and `ceilings/` via `python3 scripts/render-report.py`:

![Decode speed comparison](docs/charts/decode-speed.svg)
*Solid bars show short-context single-stream decode (`tok/s`); lighter bars show long-context decode; vertical dashed ticks show the L4 4K no-draft memory-bandwidth ceiling (`58.3 tok/s`).*

![Prompt prefill throughput](docs/charts/prefill-speed.svg)
*Cold prompt-reading throughput (`tok/s`) at 4K–8K and 16K tokens with prefix caching defeated. Enabling Flash Attention (`-fa on`) + `F16` KV lifted L4 16K prefill to `893 tok/s`.*

![Decode speed vs. peak VRAM](docs/charts/speed-vs-memory.svg)
*Peak GPU VRAM (`GiB`) vs. decode speed (`tok/s`) across Colab's `T4` (`15 GiB`), `L4` (`22.0 GiB`), and `A100` (`40 GiB`) tiers, annotated with compute-unit efficiency (`tok/s per CU/hr`).*

![Capability gate scorecard](docs/charts/gates-matrix.svg)
*Functional verification across measured Colab setups (`Load`, `Chat`, `Reasoning`, `Tools`, `Context`, `Speed`, `Vision`). Text-only presets omit `--mmproj` (`N/A` on Vision) to maximize KV headroom.*

![Inkling 2 Mini L4 hill-climb progression](docs/charts/l4-hillclimb.svg)
*All 12 interleaved `ctl → cand → ctl` runs from a single L4 session (`0.84 CU` total cost). Whiskers show 6-repetition min–max spread: disabling DSpark eliminated draft-verification MoE expert-union widening, tightening spread 12× (`32.3–39.7` → `38.9–39.4 tok/s`) while gaining `+11.5%` median speed and freeing `0.87 GiB` VRAM.*

## What's in each recipe

Every preset in [`models.json`](models.json) pairs a Hugging Face checkpoint with an engine, GPU failover chain, and tuned server flags:

| Preset | Weights & Quantization | Engine & Optimization | Status & When to pick it |
|---|---|---|---|
| [`qwen4-35b-t4`](results/qwen4-t4/benchmark.json) | `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ2_XS`: `12.1 GiB` GPU shard + `10.7 GiB` `IQ4_NL` Engram, 35B/3B-active) | `llama.cpp` `b12966` (`CUDA 13`), built-in `draft-mtp` (`n=2`, `57–73%` accept) + `--lazy-mode on -ot per_layer_token_embd=CPU` | **Qualified — Best value & instant availability (`1.15 CU/hr`)**: **40.2 tok/s** code / **37.3 tok/s** think, **638 tok/s** 8K prefill, `12.8 GiB` VRAM |
| [`qwen4-35b-l4`](models.json) | `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS` `19.1 GiB` GPU + `10.7 GiB` Engram + `mmproj-BF16`) | `llama.cpp` `b12966`, `draft-mtp` (`n=2`), Engram in L4's `52 GiB` RAM, upward failover `L4 → A100 → G4` | **Configured (`2.33 CU/hr`)**: 4-bit (`95.2%` vs BF16) + vision + 32K ctx on 24 GB GPUs |
| [`qwen4-35b-a100`](models.json) | `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_XL` `23.0 GiB` GPU + `10.7 GiB` Engram + `mmproj-BF16`) | `llama.cpp` `b12966`, `draft-mtp` (`n=2`), `128K` `q8_0` KV, upward failover `A100 → G4 → H100` | **Configured (`5.36 CU/hr`)**: Long-context 128K multimodal agentic coding on 40–96 GB GPUs |
| [`inkling-2-mini-l4`](results/inkling-opt-l4/PLAN.md) | `unsloth/Inkling-2-Mini-GGUF` (`UD-Q4_K_XL` `17.6 GB` + `mmproj-F16`, 26.4B/5.4B-eff looped MoE) | `llama.cpp` `b12966`, `-fa on`, `32K` `F16` KV, DSpark disabled (hill-climbed winner) | **Qualified (`2.33 CU/hr`)**: **39.2 tok/s** (`67.7%` L4 ceiling), **914 / 893 tok/s** prefill, **3/3 @ 25.7K**, `18.6 GiB` VRAM |
| [`inkling-2-mini-l4-coding`](results/inkling-opt-l4/PLAN.md) | `unsloth/Inkling-2-Mini-GGUF` (`UD-Q4_K_XL` text-only, `17.6 GB`) | `llama.cpp` `b12966`, `-fa on`, **`64K` `F16` KV**, `6.6 s` cold load | **Qualified (`2.33 CU/hr`)**: **39.1 tok/s** with 64K context & verified OpenAI tool calling (`18.9 GiB` VRAM) |
| [`inkling-2-mini-t4`](ceilings/inkling-t4-q2.json) | `unsloth/Inkling-2-Mini-GGUF` (`UD-Q2_K_XL` `9.1 GB`, text-only) | `llama.cpp` `b12966`, `16K` `q8_0` KV, 100% in T4 VRAM | **Configured (`1.15 CU/hr`)**: Budget / Free-tier Inkling 2 Mini fallback (`~11 GiB` VRAM) |
| [`inkling-2-mini-g4`](ceilings/inkling-g4-q4.json) | `unsloth/Inkling-2-Mini-GGUF` (`UD-Q8_K_XL` lossless `23.9 GB` + `mmproj-F16` + `dspark-Q8_0`) | `llama.cpp` `b12966`, `--spec-type draft-dspark --spec-draft-n-max 2`, `128K` ctx | **Configured (`10.05 CU/hr`)**: Lossless 8-bit multimodal + 128K context on Blackwell `G4` |
| [`inkling-2-mini-vllm`](models.json) | `thinkingmachines/Inkling-2-Mini` (native NVFP4/MXFP8, `~20 GB`) | `vLLM` nightly, `--reasoning-parser inkling --tool-call-parser inkling`, DSpark `n=7` | **Configured (`10.05 CU/hr`)**: High-concurrency batching & native NVFP4 serving on `G4` / `H100` |
| [`inkling-2-small-g4`](models.json) | `unsloth/Inkling-2-Small-GGUF` (`UD-IQ2_XXS` `177.5 GiB` + `mmproj-F16`, **594B / 17B active**) | `llama.cpp` `b12966`, `--n-gpu-layers 99 --n-cpu-moe 26 --moe-cache-mib auto`, failover `G4 → H100` | **Configured (`10.05 CU/hr`)**: 100% in-memory 594B frontier MoE across `96 GiB` VRAM + `176 GiB` DDR5 RAM |
| [`inkling-2-small-a100-mmap`](results/inkling-small-a100/benchmark.json) | `unsloth/Inkling-2-Small-GGUF` (`UD-IQ1_S` `160.5 GiB` + `mmproj-F16`, **594B / 17B active**) | `llama.cpp` `b12966`, `--load-mode mmap --no-repack --n-cpu-moe 43 --moe-cache-mib 4096` | **Measured spillover (`5.36 CU/hr`)**: Proof-of-concept 594B load on 40 GB A100 (`0.71–1.26 tok/s`, zero OOM) |
| [`glm-5.3-flash-g4`](docs/colab_cli_model_recipe.md) | `unsloth/GLM-5.3-Flash-GGUF` (`UD-IQ3_XXS` `120.4 GB`, **320B / 18B active**) | `llama-cpp-glm53` (`glm5next/upstream`), `--override-tensor .ffn_.*_exps.=CPU` | **Configured (`10.05 CU/hr`)**: 320B MoE in `96 GiB` VRAM + `176 GiB` RAM (`glm-5.3-flash-g4-q4` for `157 GB` 4-bit) |

Launch any preset, forward its OpenAI endpoint locally, and tear down when finished:

```bash
python3 colab_runner.py up qwen4-35b-t4
python3 colab_runner.py tunnel qwen4-35b-t4 --port 8090
python3 colab_runner.py down qwen4-35b-t4
```

## How the tests work

Benchmarks follow the [`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) methodology adapted for ephemeral cloud GPUs:

1. **Hardware Probe (`colab_runner.py probe-hw`):** Measures real device-to-device memory bandwidth (`GB/s`), sustained BF16/FP16 GEMM throughput (`TFLOPS`), SM architecture, and usable VRAM inside the allocated container rather than trusting datasheet peaks (e.g., Colab's 72W L4 measures `231.5 GB/s` and `60.7 TFLOPS` vs `300 GB/s` / `121 TFLOPS` datasheet).
2. **Physics Ceilings ([`THEORY.md`](THEORY.md) & [`ceilings/`](ceilings/)):** Computes no-draft and speculative bandwidth ceilings (`tok/s = bandwidth ÷ active bytes/token`) across `T4`, `L4`, `A100`, `G4`, and `H100`, accounting for Inkling's 48 logical looped-layer visits (`3.4B` physical → `5.4B` effective active params) and Qwen4's `3B` active MoE + CPU Engram split.
3. **Functional & Agentic Gates ([`test_coding_agent.py`](test_coding_agent.py)):** Verifies `/health`, `/v1/models`, code generation, `<think>` / `reasoning_content` parsing, OpenAI `tools` round-trip (`read_file`), and multimodal `--mmproj` loading.
4. **Single-Session Interleaved Hill-Climbing ([`hillclimb_l4.py`](hillclimb_l4.py)):** Runs all A/B candidates (`ctl-base-1 → cand → ctl-base-2 → ... → ctl-base-3`) inside **one** Colab allocation so cloud GPU silicon bin variance never confounds 3–12% wins, recording 6-repetition medians, cold `4K`/`16K` prefill, peak `nvidia-smi` VRAM, and `3/3` 32K needle retrieval into `ledger.jsonl`.
5. **Zero-Burn Teardown (`colab_runner.py down` / `inkling_oneshot.py`):** Releases the runtime immediately after benchmarking (`0.84 CU` for the 12-run L4 hill-climb; `0.19 CU` for the 4-workload Qwen4 T4 suite).

## Key findings

1. **Best cost-performance coding model on Colab — [`qwen4-35b-t4`](results/qwen4-t4/benchmark.json) (`40.2 tok/s` at `1.15 CU/hr`):** Because `Qwen4-35B-A3B` activates only `3B` parameters per token and stores `10.7 GiB` (`~35%`) of its checkpoint in the `per_layer_token_embd` Engram table (`--lazy-mode on -ot per_layer_token_embd=CPU`), all `12.1 GiB` of `UD-IQ2_XS` MoE + attention weights plus the built-in `draft-mtp` head fit inside a `15 GiB` Tesla T4 (`12.84 GiB` peak VRAM). With MTP depth 2 (`57–73%` draft acceptance), a `1.15 CU/hr` T4 matches or beats `Inkling-2-Mini` on a `2.33 CU/hr` L4 (`35.0` vs `16.8 tok/s per CU/hr`).
2. **Why disabling DSpark sped up `Inkling-2-Mini` by `+11.5%` on L4 ([`PLAN.md`](results/inkling-opt-l4/PLAN.md)):** On a bandwidth-bound L4 (`231.5 GB/s`) at `temperature=1.0`, verifying 2 DSpark draft tokens widens the union of routed experts read across Inkling's `128` experts × `36` MoE visits per step while holding `0.50 GB` of draft weights in VRAM. Turning DSpark off and enabling `-fa on` + `F16` KV lifted median `c1` decode from `34.9–35.5` → **`39.24 tok/s`** (`67.7%` of measured L4 bandwidth ceiling), cut 6-rep variance 12×, improved 16K prefill to **`893 tok/s`**, and freed `0.87 GiB` VRAM (unlocking **`64K` F16 context** on `inkling-2-mini-l4-coding`).
3. **Larger `-ub` ubatches OOM or regress prefill on 24 GB L4:** Raising `-b 4096 -ub 2048` with DSpark expanded the MTP compute buffer to `3.15 GiB` (`CUDA OOM`), and even without DSpark monotonically degraded 16K prefill (`893 → 848 → 779 tok/s`) while adding `+1.65 GiB` VRAM. Keep default `-ub 512` on L4.
4. **Loading 594B `Inkling-2-Small` without OOM when `model > VRAM + RAM` ([`inkling-2-small-a100-mmap`](results/inkling-small-a100/benchmark.json)):** By default, `llama.cpp` repacks CPU-offloaded MoE weights into anonymous heap RAM (`>125 GiB`), triggering an instant Linux OOM-kill on an `83 GiB` RAM VM with `0` swap. Passing `--load-mode mmap --no-repack` alongside `--n-cpu-moe 43 --moe-cache-mib 4096` kept heap RSS at **`3.3 GiB`**, filled `32.9 GiB` A100 VRAM + `79 GiB` page cache, and paged the remaining `~47 GiB` from SSD (`0.71 tok/s` avg / `1.26 tok/s` peak). For interactive speed, run [`inkling-2-small-g4`](models.json) on `G4` (`272 GiB` RAM+VRAM, zero SSD paging).
5. **Six Colab CLI operational traps baked into [`colab_runner.py`](colab_runner.py):**
   - **Port `8080` is occupied by Colab's internal proxy** → serve on **`:8090`** (`llama.cpp`) or **`:8000`** (`vLLM`).
   - **Colab images run CUDA 13.0** → use Unsloth's `cuda13-portable` release (`b12966-mix-e49c75f`); `cuda12` builds silently fall back to CPU (`~4 tok/s`).
   - **Always pass `--parallel 1` on 16–24 GB GPUs** → `llama-server` defaults to `--parallel 4` (4× KV allocation).
   - **Clear `HF_XET_CACHE` between shards on 150+ GB models** → prevents `/root/.cache/huggingface/xet` from exhausting `/content`'s `236 GiB` overlay disk.
   - **Keepalive heartbeats on `colab exec` (`prompt`)** → Colab's Jupyter WebSocket drops after ~60–90s of silent stdout during cold 500B+ prefills; `colab_runner.py` emits a 15s stderr heartbeat and uses `colab ssh` / `colab download` for long benchmarks.
   - **Fast pool failover (`COLAB_CLI_ASSIGN_RETRIES=0`)** → skips 3-minute retry loops when `G4`/`H100`/`L4` return `503 Service Unavailable`; never pass `--high-mem` on single-shape `G4`, `H100`, or `L4` (`400 Bad Request`).

## Start

```bash
# 1. Install Google Colab CLI & authenticate once
uv tool install google-colab-cli
colab usage
[ -f ~/.ssh/id_ed25519 ] || ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519 -N ""   # Colab SSH rejects id_rsa

# 2. List all 12 presets and boot a server on demand
python3 colab_runner.py list
python3 colab_runner.py up qwen4-35b-t4                                         # or inkling-2-mini-l4-coding

# 3. Query via CLI, or tunnel :8090 locally for OpenCode / Claude Code / Codex / Cursor
python3 colab_runner.py prompt qwen4-35b-t4 "Write a fast ring buffer in Python."
python3 colab_runner.py tunnel qwen4-35b-t4 --port 8090
python3 test_coding_agent.py http://127.0.0.1:8090 qwen4-35b-t4

# 4. Tear down VM (zero idle compute-unit burn) & regenerate SVG charts
python3 colab_runner.py down qwen4-35b-t4
python3 scripts/render-report.py --stdout-table
```

For zero-risk batch prompts that auto-terminate the VM on exit, use the executable `colab run` shebang script:

```bash
./inkling_oneshot.py "Explain looped transformers in 3 concise bullet points."
```

## Upstream & sibling projects

| Project | Role |
|---|---|
| [`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) | Benchmark harness (`bench.py`), roofline ceiling model (`ceiling.py`), and interleaved A/B hill-climb method. |
| [`google-colab-cli`](https://pypi.org/project/google-colab-cli/) | Ephemeral Colab VM provisioning (`new`, `exec`, `ssh`, `upload`, `download`, `run`, `stop`). |
| `local-model-labs-m4-max` | Sibling Apple M4 Max (`64 GB` unified) workbench (`Qwen4-35B` `84.4 tok/s`, `LFM2.5-24B` `127.2 tok/s`, `Inkling-2-Mini` `80.6 tok/s`). |
| `local-model-labs-thor` | Sibling NVIDIA Jetson AGX Thor (`122.8 GB` unified `sm_110`) workbench (`Inkling-2-Mini` `43.0 tok/s` `vLLM`, `Qwen3.8-27B` `35.0 tok/s`). |

## Where things are

- [`colab_runner.py`](colab_runner.py) — On-demand launcher, Drive weight cacher, hardware prober, native `llama.cpp` builder, and benchmark runner.
- [`models.json`](models.json) — Declarative 12-preset catalog (`Qwen4-35B-A3B`, `Inkling-2-Mini`, `Inkling-2-Small` 594B, `GLM-5.3-Flash` 320B).
- [`scripts/render-report.py`](scripts/render-report.py) — Deterministic standard-library SVG chart generator (`docs/charts/*.svg`).
- [`hillclimb_l4.py`](hillclimb_l4.py) & [`results/`](results/) — Single-session hill-climb driver, `hw_probe.json`, `ledger.jsonl`, `PLAN.md`, and per-GPU benchmark artifacts.
- [`THEORY.md`](THEORY.md) & [`ceilings/`](ceilings/) — Roofline bandwidth & FLOP ceiling models across `T4`, `L4`, `A100`, `G4`, and `H100`.
- [`docs/colab_cli_model_recipe.md`](docs/colab_cli_model_recipe.md) & [`docs/inkling_test_plan.md`](docs/inkling_test_plan.md) — Deep-dive Colab CLI architecture guide, `GLM-5.3` sizing math, and multi-GPU test plan.
