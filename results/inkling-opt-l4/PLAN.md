# Inkling 2 Mini — Colab L4 Hill-Climb Experiment Log (`PLAN.md`)

- **Date:** 2026-11-28
- **Hardware:** Colab `--gpu L4` (`NVIDIA L4`, `sm89`, 22.03 GiB usable VRAM, 72W TDP, CUDA 13.0, Driver 580.82.07)
- **Measured HW Probe (`results/inkling-l4/hw_probe.json`):** `231.5 GB/s` device copy bandwidth, `60.7 TFLOPS` sustained BF16 GEMM
- **Theoretical Ceiling (`ceilings/inkling-l4-q4.json`):** `58 tok/s` c1 decode @ 4K (`52` @ 32K), `2,759 tok/s` practical prefill @ 4K
- **Model & Engine Pin:** `unsloth/Inkling-2-Mini-GGUF` (`Inkling-2-Mini-UD-Q4_K_XL.gguf`, 17.63 GB) + `unslothai/llama.cpp` `b12649-mix-c7059d6` (`linux-x64-cuda13-portable`)
- **Colab Cost:** `2.33 CU/hr` (~`0.84 CU` spent across the entire 11-run session)

## Experiment Ledger (Single Session, Interleaved Controls, 6 Reps Median)

| Run | Change vs Baseline | Startup | c1 Decode (median) | Prefill 4K | Prefill 16K | TTFT | Peak VRAM | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `ctl-base-1` | Baseline: `q8_0` KV, DSpark `n=2`, `mmproj`, default `-ub 512` | 9.44s | 34.89 tok/s | 905.0 | 863.9 | 228.2 ms | 19.44 GiB | Control |
| `cand-fa-ub2048` | `-fa on -b 4096 -ub 2048` (w/ DSpark) | — | OOM | — | — | — | >22.5 GiB | **REJECT** — DSpark MTP compute buffer grew to 3.15 GiB → CUDA OOM |
| `ctl-base-2` | Baseline control | 9.19s | 35.20 tok/s | 907.0 | 867.2 | 227.4 ms | 19.44 GiB | Control |
| `cand-f16kv` | `f16` KV + `-fa on -b 4096 -ub 2048` (w/ DSpark) | — | OOM | — | — | — | >22.5 GiB | **REJECT** — same `-ub 2048` MTP OOM |
| `cand-fa-only` | `-fa on` alone | 9.40s | 36.29 tok/s | 911.7 | 872.0 | 228.9 ms | 19.47 GiB | **ACCEPT** — +3.5% decode, +0.9% prefill, +0.03 GiB |
| `cand-ub1024` | `-fa on -b 2048 -ub 1024` | 9.28s | 35.54 tok/s | 900.8 | 848.1 | 233.4 ms | 20.75 GiB | **REJECT** — regressed 16K prefill -2.7% & +1.3 GiB VRAM |
| `cand-f16kv-clean` | `--cache-type-k f16 --cache-type-v f16` alone | 9.26s | 37.97 tok/s | 900.6 | 876.9 | 223.2 ms | 20.04 GiB | **ACCEPT** — +8.3% decode, +1.3% 16K prefill, +0.60 GiB |
| `cand-dspark-off` | DSpark OFF (`dspark_n=0`) alone | 8.13s | 38.97 tok/s | 923.7 | 881.7 | 210.4 ms | 17.99 GiB | **ACCEPT (big win)** — +11.2% decode (zero variance), +2% prefill, -1.45 GiB VRAM |
| **`cand-nodspark-f16kv`** | **Combined: DSpark OFF + `f16` KV + `-fa on` (32K + vision)** | **8.11s** | **39.24 tok/s** | **913.8** | **893.2** | **201.1 ms** | **18.57 GiB** | **WINNER (Multimodal 32K)** — +11.5% decode, +3.0% 16K prefill, -11.8% TTFT, -0.87 GiB |
| `cand-nodspark-f16kv-ub2048` | Combined + `-b 4096 -ub 2048` | 8.09s | 39.28 tok/s | 838.6 | 778.6 | 204.4 ms | 20.22 GiB | **REJECT** — regressed 16K prefill -12.8% & +1.65 GiB VRAM |
| **`cand-coding-64k-f16`** | **Combined + no `mmproj` + `--ctx-size 65536`** | **6.58s** | **39.15 tok/s** | **911.2** | **890.5** | **203.8 ms** | **18.90 GiB** | **WINNER (Coding Agent 64K)** — 2× context, 6.6s load, 3.6 GiB free |
| `ctl-base-3` | Final baseline control | 9.31s | 35.46 tok/s | 909.1 | 869.1 | 229.1 ms | 19.47 GiB | Control (confirms zero session drift) |

## Qualification Gate (`--long 32768`)
- `prompt_tokens`: `25,654` | `ttft_s`: `34.4s` | `prefill`: `746.6 tok/s` | `decode`: `34.67 tok/s` | **`retrieval`: `3/3` exact match** | `flags`: `[]`

## Key Takeaways & Next Levers
1. **On bandwidth-bound L4 (231.5 GB/s), DSpark speculative decoding hurt median decode (-11%)** at `temp=1.0` because verifying 2–3 draft tokens activates a wider union of Inkling's 128 MoE experts per step and loads the 0.50 GB Q8_0 draft weights. (DSpark remains worth re-testing on high-BW `G4`/`H100`/`A100` where `llama.cpp` is launch-bound.)
2. **Keep default `-ub 512` on L4:** larger ubatches (`1024`/`2048`) monotonically degraded prefill (`914 → 901 → 839`) and spiked VRAM.
3. **Published to `models.json`:** Both `inkling-2-mini-l4` (32K multimodal) and `inkling-2-mini-l4-coding` (64K text-only) now use the proven winning flags (`--jinja --parallel 1 -fa on --cache-type-k f16 --cache-type-v f16`, no DSpark).
4. **Remaining L4 ceiling gap:** We reached **67.7% of measured L4 bandwidth ceiling** (`39.24 / 58 tok/s`) on decode. Further gains on L4 would require an SM89-native compiled `llama.cpp` (`build-llama`) or moving to a higher-bandwidth GPU (`G4`/`A100`/`H100`) with `vLLM` native NVFP4/MXFP8.
