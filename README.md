# local-model-labs-colab

On-demand LLM serving, benchmarking, and hill-climbing recipes backed by **Google Colab CLI (`google-colab-cli` v0.8.0)** and [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill).

## Measured Results (Inkling 2 Mini on Colab L4)

Hardware probed live (`results/inkling-l4/hw_probe.json`): **NVIDIA L4 (`sm89`)**, 22.03 GiB usable VRAM, **231.5 GB/s** measured copy bandwidth, **60.7 TFLOPS** sustained BF16 GEMM (72W TDP, CUDA 13.0), `2.33 CU/hr`.

| Preset / Run | Context & KV | Startup | c1 Decode (median, 6 reps) | Prefill 4K / 16K | TTFT | Peak VRAM | Gate |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Baseline (`ctl-base-1/2/3`, DSpark n=2, Q8 KV) | 32K Q8_0 + vision | 9.3s | 34.9–35.5 tok/s | 907 / 867 tok/s | 228 ms | 19.45 GiB | — |
| **`inkling-2-mini-l4`** *(DSpark off + F16 KV + `-fa on`)* | **32K F16 + vision** | **8.1s** | **39.24 tok/s** *(67.7% ceiling)* | **914 / 893 tok/s** | **201 ms** | **18.57 GiB** | **3/3 needle @ 25.7K** |
| **`inkling-2-mini-l4-coding`** *(text-only coding agent)* | **64K F16** | **6.6s** | **39.15 tok/s** | **911 / 891 tok/s** | **204 ms** | **18.90 GiB** | Tool calls verified |

Full experiment ledger & negative results: [`results/inkling-opt-l4/PLAN.md`](results/inkling-opt-l4/PLAN.md) · [`results/inkling-opt-l4/ledger.jsonl`](results/inkling-opt-l4/ledger.jsonl) · [`THEORY.md`](THEORY.md).

### Qwen4-35B-A3B (35B / 3B Active MoE + Engram + MTP) on Colab

Measured live (`results/qwen4-t4/benchmark.json`) with Unsloth `b12966-mix-e49c75f` (`--spec-type draft-mtp --spec-draft-n-max 2 --lazy-mode on -ot per_layer_token_embd=CPU`) on **Tesla T4 (`sm75`, 15 GiB VRAM + 12 GiB RAM, `1.15 CU/hr`)**:

| Workload (`qwen4-35b-t4`, `UD-IQ2_XS`, 32K Q8_0 KV) | Decode Speed | Prefill Speed | MTP Draft Accept | VRAM / Heap RSS |
| :--- | :--- | :--- | :--- | :--- |
| Non-thinking codegen (`300` tok) | **`40.21 tok/s`** | `27.5 tok/s` (45 tok) | `174 / 248` (`70.2%`) | `12.84 GiB` / `1.6 GiB` |
| Thinking mode (`reasoning_effort="low"`, `512` tok) | **`37.30 tok/s`** | `95.2 tok/s` (44 tok) | `272 / 475` (`57.3%`) | `12.84 GiB` / `1.6 GiB` |
| Coding-agent tool calling (`read_file`) | **`42.18 tok/s`** | `121.3 tok/s` (189 tok) | `22 / 30` (`73.3%`) | `12.84 GiB` / `1.6 GiB` |
| 8K cold prefill (`7,955` prompt tok + `48` gen tok) | **`34.87 tok/s`** | **`638.39 tok/s`** | `26 / 40` (`65.0%`) | `12.84 GiB` / `1.6 GiB` |

Higher-VRAM presets configured with upward failover: **`qwen4-35b-l4`** (`UD-IQ4_XS` + vision on `L4`, `2.33 CU/hr`) and **`qwen4-35b-a100`** (`UD-Q4_K_XL` + vision + 128K ctx on `A100`, `5.36 CU/hr`).

### Inkling 2 Small (594B / 17B Active MoE) on Colab
- **`inkling-2-small-g4` (`G4,H100`, 100% in-memory):** Runs `unsloth/Inkling-2-Small-GGUF` `UD-IQ2_XXS` (`177.5 GiB`) + vision projector across `G4` (`96 GiB VRAM + 176 GiB RAM`) or `H100` (`80 GiB VRAM + 167 GiB RAM`) with `--n-gpu-layers 99 --n-cpu-moe 26 --moe-cache-mib auto` and zero SSD paging.
- **`inkling-2-small-a100-mmap` (`A100` 40GB spillover fallback, measured live):** Runs `UD-IQ1_S` (`160.5 GiB` staged in `7m 44s` at `~370 MB/s`) on standard `A100-SXM4-40GB` (`40 GiB VRAM + 83 GiB RAM + 236 GiB SSD`) via `--load-mode mmap --no-repack --n-cpu-moe 43 --moe-cache-mib 4096` (`32.9 GiB` VRAM, `3.3 GiB` heap RSS, `79 GiB` page cache, `0.71 tok/s` sustained / `1.26 tok/s` peak decode).

## Quick Start (On Your Machine)

### 1. Install Colab CLI & SSH key
```bash
uv tool install google-colab-cli
# Headless Linux without a desktop keyring? Add `--with keyrings.alt` or use `--auth=adc`.
colab usage                                       # one-time Google OAuth2 sign-in
[ -f ~/.ssh/id_ed25519 ] || ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519 -N ""
```
*(Colab SSH rejects `id_rsa` keys; use `ed25519` or `ecdsa`.)*

### 2. Boot Inkling 2 Mini On Demand & Connect a Local Coding Agent
```bash
# Inspect presets (L4 multimodal, L4 64K coding, T4, G4, vLLM, GLM-5.3-Flash)
python3 colab_runner.py list

# Start the tuned 64K coding-agent preset (or use fast GPU fallback: --gpu G4,H100,A100,L4)
python3 colab_runner.py up inkling-2-mini-l4-coding

# Forward Colab :8090 -> http://127.0.0.1:8090/v1 (keep open in a terminal tab)
python3 colab_runner.py tunnel inkling-2-mini-l4-coding --port 8090

# Verify OpenAI chat + tool-calling round-trip locally
python3 test_coding_agent.py http://127.0.0.1:8090 inkling-2-mini-l4-coding

# ALWAYS tear down when done to avoid idle compute-unit burn
python3 colab_runner.py down inkling-2-mini-l4-coding
```

Point any OpenAI-compatible coding agent (OpenCode, Codex CLI, Cline, Roo Code, Pi, Cursor) at:
- **Base URL:** `http://127.0.0.1:8090/v1`
- **API Key:** `EMPTY`
- **Model:** `inkling-2-mini-l4-coding`
- **Tip:** Inkling 2 Mini defaults to `reasoning_effort="high"`, so use `max_tokens >= 2048` (or pass `"reasoning_effort": "medium"` / `"low"`).

### 3. Ephemeral One-Shot Runs (Zero Idle Burn)
```bash
chmod +x inkling_oneshot.py
./inkling_oneshot.py "Explain looped transformers in 3 concise bullet points."
```

## Colab-Specific Lessons Baked Into These Recipes
1. **Port `8080` is reserved by Colab** → all presets serve on **`:8090`** (`llama.cpp`) or **`:8000`** (`vLLM`).
2. **Colab runs CUDA 13.0** → use Unsloth's **`cuda13-portable`** tarball (`cuda12-portable` silently falls back to CPU at 4 tok/s).
3. **Set `--parallel 1` on 24 GB L4** → `llama-server` defaults to `--parallel 4` (4× KV cache), which OOMs L4.
4. **Use `colab ssh` for long benchmarks & automation** → Jupyter kernel WebSockets (`colab exec`) drop under long runs; `colab ssh` + `colab upload`/`download` is rock-solid.
5. **Fast GPU pool failover:** Set `COLAB_CLI_ASSIGN_RETRIES=0` or pass comma-separated `--gpu G4,H100,A100,L4` to avoid 3-minute retry delays on saturated pools. Never pass `--high-mem` for `G4`, `H100`, or `L4` (single shape only).
6. **Google Drive staging:** Download big weights (e.g. GLM-5.3-Flash 120–157 GB) on a cheap **CPU** VM (`0.08 CU/hr`) via `colab_runner.py stage-drive`, and always copy Drive → `/content/models/` local NVMe before starting `llama-server` (never `mmap` straight off Drive FUSE).
7. **500B+ MoEs on single Colab VMs:** Clear `HF_XET_CACHE` between shards so 170–190 GB downloads don't exhaust `/content`, and pass `--load-mode mmap --no-repack` whenever CPU-offloaded MoE weights exceed physical RAM so `llama-server` doesn't OOM-kill during heap repacking.

## Repository Layout
- [`colab_runner.py`](colab_runner.py) — On-demand launcher (`list`, `stage-drive`, `probe-hw`, `build-llama`, `up`, `bench`, `prompt`, `tunnel`, `status`, `down`)
- [`models.json`](models.json) — Declarative presets for Qwen4-35B-A3B (`T4`, `L4`, `A100`), Inkling 2 Mini (`T4`, `L4`, `L4-coding`, `G4`, `vLLM`), Inkling 2 Small (`G4`/`H100`, `A100` mmap), & GLM-5.3-Flash (`G4` 3-bit / 4-bit)
- [`hillclimb_l4.py`](hillclimb_l4.py) — Automated single-session interleaved `ctl → cand → ctl` hill-climb runner + 32K needle gate
- [`inkling_oneshot.py`](inkling_oneshot.py) — Executable `colab run` shebang script
- [`test_coding_agent.py`](test_coding_agent.py) — OpenAI `/v1/models` + codegen + tool-calling smoke test
- [`THEORY.md`](THEORY.md) & [`ceilings/`](ceilings/) — `ceiling.py` theoretical physics ceilings across Colab GPUs (`T4`, `L4`, `A100`, `G4`, `H100`)
- [`results/`](results/) — Measured hardware probes, `bench.py` ledgers, `best-config.json`, and [`PLAN.md`](results/inkling-opt-l4/PLAN.md)
- [`docs/`](docs/) — Full Colab CLI + GLM-5.3 / GLM-5.3-Flash architecture recipe and multi-GPU test plan

## Benchmarking & Hill-Climbing
Clone [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) into `./inference-optimisation-skill` to use `colab_runner.py bench`:
```bash
git clone --depth=1 https://github.com/sybil-solutions/inference-optimisation-skill
python3 colab_runner.py bench <session> --name <run-name> --model <preset> --reps 6 --skip-cN
```
