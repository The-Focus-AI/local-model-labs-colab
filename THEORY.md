# Inkling 2 Mini — Theoretical Physics Ceilings on Colab GPUs (Pre-Measurement)

> Generated with `inference-optimisation-skill/scripts/ceiling.py` using conservative effective bandwidths (~85–95% of datasheet). Replace each GPU's `bandwidth_gbs` and `peak_tflops` with live `probe-hw` measurements before hill-climbing.

## Architectural Accounting (Looped Transformer)
- **Physical layers:** 24 (6 prelude + 12 looped core + 6 coda) → **48 logical layer visits/token** (layers 6–17 run 3×).
- **Active params per token:** 3.4B unique physical / **5.4B effective** across 48 visits (top-8 of 128 experts).
- **KV cache:** 8 global-attention visits (`8 kv_heads × 128 head_dim`) → **32,768 B/tok (F16)** or **16,384 B/tok (Q8_0)**; 40 sliding-window visits cap at 1,024 tokens (~168 MB fixed in F16).
- **Why this matters:** On slower-bandwidth GPUs (`T4`, `L4`), `llama.cpp` reaches ~40–55% of bandwidth ceiling. On fast GPUs (`A100`, `G4`, `H100`), 48 logical MoE visits make `llama.cpp` **kernel-launch bound** (~10–25% of ceiling), making CUDA graphs, DSpark speculative decoding, and `vLLM` (native NVFP4/MXFP8) the highest-payoff levers.

## NVIDIA Tesla T4 (16 GB GDDR6, SM 7.5) — UD-Q2_K_XL (100% GPU)
Config: `ceilings/inkling-t4-q2.json`
```text
bandwidth 260 GB/s, peak 65 TFLOPS, MFU 0.45

Decode ceiling, concurrency 1 (aggregate tok/s):
  drafts accept       4K      16K      32K
       0    1.0      112      103       93
       2    2.0      107      103       98

Decode ceiling, concurrency 4 (aggregate tok/s):
  drafts accept       4K      16K      32K
       0    1.0      828      713      602
       2    2.0      642      604      561

Prefill ceiling (tok/s, practical):
     4K     2659
    16K     2520
    32K     2357

KV: 4.29 GB per 256K-token stream
```

## NVIDIA L4 (24 GB GDDR6, SM 8.9) — UD-Q4_K_XL + Q8_0 KV
Config: `ceilings/inkling-l4-q4.json`
```text
bandwidth 280 GB/s, peak 121 TFLOPS, MFU 0.5

Decode ceiling, concurrency 1 (aggregate tok/s):
  drafts accept       4K      32K      64K
       0    1.0       70       63       56
       2    2.1       72       68       64
       3    2.4       66       63       60

Decode ceiling, concurrency 4 (aggregate tok/s):
  drafts accept       4K      32K      64K
       0    1.0      490      406      340
       2    2.1      434      399      366
       3    2.4      407      380      353

Prefill ceiling (tok/s, practical):
     4K     5499
    32K     4875
    64K     4315

KV: 4.29 GB per 256K-token stream
```

## NVIDIA A100 40GB (HBM2, SM 8.0) — UD-Q4_K_XL + F16 KV
Config: `ceilings/inkling-a100-q4.json`
```text
bandwidth 1400 GB/s, peak 312 TFLOPS, MFU 0.5

Decode ceiling, concurrency 1 (aggregate tok/s):
  drafts accept       4K      32K     128K
       0    1.0      345      280      170
       2    2.1      356      319      237
       3    2.4      329      301      234

Decode ceiling, concurrency 4 (aggregate tok/s):
  drafts accept       4K      32K     128K
       0    1.0     2380     1701      860
       2    2.1     2142     1829     1219
       3    2.4     2013     1765     1240

Prefill ceiling (tok/s, practical):
     4K    14180
    32K    12570
   128K     9047

KV: 8.59 GB per 256K-token stream
```

## NVIDIA RTX PRO 6000 Blackwell (96 GB GDDR7, SM 12.0) — UD-Q4_K_XL / NVFP4 + F16 KV
Config: `ceilings/inkling-g4-q4.json`
```text
bandwidth 1500 GB/s, peak 500 TFLOPS, MFU 0.5

Decode ceiling, concurrency 1 (aggregate tok/s):
  drafts accept       4K      32K     128K     256K
       0    1.0      370      300      182      120
       2    2.1      381      342      254      188
       3    2.4      353      323      251      193

Decode ceiling, concurrency 4 (aggregate tok/s):
  drafts accept       4K      32K     128K     256K
       0    1.0     2550     1822      921      555
       2    2.1     2295     1960     1306      904
       3    2.4     2157     1891     1329      952

Prefill ceiling (tok/s, practical):
     4K    22725
    32K    20144
   128K    14499
   256K    10555

KV: 8.59 GB per 256K-token stream
```

## NVIDIA H100 80GB (HBM3, SM 9.0) — UD-Q4_K_XL / NVFP4 + F16 KV
Config: `ceilings/inkling-h100-q4.json`
```text
bandwidth 3000 GB/s, peak 989 TFLOPS, MFU 0.5

Decode ceiling, concurrency 1 (aggregate tok/s):
  drafts accept       4K      32K     128K     256K
       0    1.0      739      600      365      240
       2    2.1      762      684      507      377
       3    2.4      705      646      501      386

Decode ceiling, concurrency 4 (aggregate tok/s):
  drafts accept       4K      32K     128K     256K
       0    1.0     5100     3644     1842     1110
       2    2.1     4591     3920     2611     1807
       3    2.4     4314     3782     2658     1903

Prefill ceiling (tok/s, practical):
     4K    44949
    32K    39845
   128K    28679
   256K    20878

KV: 8.59 GB per 256K-token stream
```
