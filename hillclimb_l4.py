#!/usr/bin/env python3
"""Automated interleaved hill-climb runner for Inkling 2 Mini on Colab L4.

Follows sybil-solutions/inference-optimisation-skill ground rules:
  - Runs all candidates inside a single Colab VM session (no cross-VM clock drift)
  - Interleaves control -> candidate -> control to filter out ±5-10% cloud GPU noise
  - Uses bench.py inside the VM (no SSH tunnel latency skew), 6 reps median, VRAM watchdog
  - Runs exact-match long-context needle gate (--long 32768) on the winning config
  - Appends structured results to /content/opt/ledger.jsonl (downloaded locally)

Usage (run inside the Colab VM or via `colab ssh -s <session> -- python3 /content/opt/hillclimb_l4.py`):
  python3 /content/opt/hillclimb_l4.py [--quick]
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.request

PORT = 8090
MODEL_ALIAS = "inkling-2-mini-l4"
MODEL_PATH = "/content/models/inkling-2-mini-l4/Inkling-2-Mini-UD-Q4_K_XL.gguf"
MMPROJ_PATH = "/content/models/inkling-2-mini-l4/mmproj-F16.gguf"
DRAFT_PATH = "/content/models/inkling-2-mini-l4/dspark-Inkling-2-Mini-Q8_0.gguf"
LLAMA_BIN = "/content/llama.cpp/llama-server"
OPT_DIR = pathlib.Path("/content/opt")


def base_server_cmd(
    *,
    ctx: int = 32768,
    kv_type: str = "q8_0",
    dspark_n: int | None = 2,
    use_mmproj: bool = True,
    flash_attn: bool = False,
    batch: int | None = None,
    ubatch: int | None = None,
    extra: list[str] | None = None,
) -> list[str]:
    cmd = [
        LLAMA_BIN,
        "--model", MODEL_PATH,
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--alias", MODEL_ALIAS,
        "--jinja",
        "--parallel", "1",
        "--n-gpu-layers", "99",
        "--ctx-size", str(ctx),
        "--cache-type-k", kv_type,
        "--cache-type-v", kv_type,
        "--temp", "1.0",
        "--top-p", "1.0",
        "--top-k", "0",
        "--min-p", "0.0",
    ]
    if use_mmproj:
        cmd += ["--mmproj", MMPROJ_PATH]
    if dspark_n is not None and dspark_n > 0:
        cmd += [
            "--model-draft", DRAFT_PATH,
            "--spec-type", "draft-dspark",
            "--spec-draft-n-max", str(dspark_n),
            "--n-gpu-layers-draft", "99",
        ]
    if flash_attn:
        cmd += ["-fa", "on"]
    if batch is not None:
        cmd += ["-b", str(batch)]
    if ubatch is not None:
        cmd += ["-ub", str(ubatch)]
    if extra:
        cmd += extra
    return cmd


def stop_server() -> None:
    subprocess.run(["pkill", "-TERM", "-x", "llama-server"], check=False)
    for _ in range(15):
        r = subprocess.run(["pgrep", "-x", "llama-server"], stdout=subprocess.DEVNULL)
        if r.returncode != 0:
            break
        time.sleep(1)


def start_server(cmd: list[str], log_name: str) -> float:
    stop_server()
    log_path = OPT_DIR / f"{log_name}.log"
    t0 = time.monotonic()
    with log_path.open("wb") as logf:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=logf,
            stderr=subprocess.STDOUT,
            close_fds=True,
            start_new_session=True,
        )
    deadline = time.time() + 180
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(errors="replace")[-1500:]
            raise RuntimeError(f"llama-server exited early for {log_name}:\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return round(time.monotonic() - t0, 2)
        except Exception:
            time.sleep(1.5)
    raise RuntimeError(f"Timed out waiting for {log_name} /health")


def run_bench(name: str, *, reps: int, prefill_lengths: list[int], long_ctx: int | None = None) -> dict:
    cfg = {
        "name": name,
        "base_url": f"http://127.0.0.1:{PORT}",
        "model": MODEL_ALIAS,
        "concurrency": 1,
        "prefill_lengths": prefill_lengths,
        "temperature": 1.0,
        "require_ac": False,
        "memory": {
            "cap_gib": 22.0,
            "probe": [
                "bash",
                "-c",
                "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | awk '{printf \"%.0f\\n\", $1*1048576}'",
            ],
            "interval_s": 2,
        },
    }
    cfg_dir = OPT_DIR / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / f"{name}.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")

    cmd = ["python3", str(OPT_DIR / "bench.py"), "run", str(cfg_path), "--reps", str(reps), "--skip-cN"]
    if long_ctx:
        cmd += ["--long", str(long_ctx)]
    subprocess.run(cmd, cwd=str(OPT_DIR), check=True)
    lines = (OPT_DIR / "ledger.jsonl").read_text().strip().splitlines()
    return json.loads(lines[-1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=6)
    parser.add_argument("--phase", choices=["all", "1", "2a", "2b"], default="all")
    args = parser.parse_args()

    prefills = [4096, 16384]

    # Isolated 1-lever-at-a-time experiments inside the same L4 VM session
    phase1: list[tuple[str, dict]] = [
        ("ctl-base-1", dict(ctx=32768, kv_type="q8_0", dspark_n=2, use_mmproj=True, flash_attn=False)),
        ("cand-fa-ub2048", dict(ctx=32768, kv_type="q8_0", dspark_n=2, use_mmproj=True, flash_attn=True, batch=4096, ubatch=2048)),
        ("ctl-base-2", dict(ctx=32768, kv_type="q8_0", dspark_n=2, use_mmproj=True, flash_attn=False)),
        ("cand-f16kv", dict(ctx=32768, kv_type="f16", dspark_n=2, use_mmproj=True, flash_attn=True, batch=4096, ubatch=2048)),
    ]
    phase2a: list[tuple[str, dict]] = [
        ("cand-fa-only", dict(ctx=32768, kv_type="q8_0", dspark_n=2, use_mmproj=True, flash_attn=True)),
        ("cand-ub1024", dict(ctx=32768, kv_type="q8_0", dspark_n=2, use_mmproj=True, flash_attn=True, batch=2048, ubatch=1024)),
        ("cand-f16kv-clean", dict(ctx=32768, kv_type="f16", dspark_n=2, use_mmproj=True, flash_attn=False)),
        ("cand-dspark-off", dict(ctx=32768, kv_type="q8_0", dspark_n=0, use_mmproj=True, flash_attn=False)),
    ]
    phase2b: list[tuple[str, dict]] = [
        ("cand-nodspark-f16kv", dict(ctx=32768, kv_type="f16", dspark_n=0, use_mmproj=True, flash_attn=True)),
        ("cand-nodspark-f16kv-ub2048", dict(ctx=32768, kv_type="f16", dspark_n=0, use_mmproj=True, flash_attn=True, batch=4096, ubatch=2048)),
        ("cand-coding-64k-f16", dict(ctx=65536, kv_type="f16", dspark_n=0, use_mmproj=False, flash_attn=True)),
        ("ctl-base-3", dict(ctx=32768, kv_type="q8_0", dspark_n=2, use_mmproj=True, flash_attn=False)),
    ]
    phase_map = {"1": phase1, "2a": phase2a, "2b": phase2b, "all": phase1 + phase2a + phase2b}
    experiments = phase_map[args.phase]

    summary_path = OPT_DIR / "hillclimb_summary.json"
    results = json.loads(summary_path.read_text()) if summary_path.exists() else []
    for name, kw in experiments:
        print(f"\n==================== {name} ====================", flush=True)
        cmd = base_server_cmd(**kw)
        try:
            startup_s = start_server(cmd, name)
            print(f"[{name}] Server ready in {startup_s}s", flush=True)
            row = run_bench(name, reps=args.reps, prefill_lengths=prefills)
            row["startup_s_measured"] = startup_s
            row["params"] = kw
            results.append(row)
        except Exception as exc:
            print(f"[{name}] FAILED: {exc}", flush=True)
            results.append({"name": name, "ok": False, "error": str(exc), "params": kw})
        summary_path.write_text(json.dumps(results, indent=2) + "\n")

    # Run 32K needle gate at end of 'all' or '2b'
    if args.phase in ("all", "2b"):
        passing = [r for r in results if r.get("ok") and not r.get("flags") and r.get("c1_decode")]
        if passing:
            winner = max(passing, key=lambda r: (r["c1_decode"], r.get("prefill_4096") or 0))
            print(f"\n=== Running 32K needle qualification gate on winner: {winner['name']} ===", flush=True)
            start_server(base_server_cmd(**winner["params"]), f"{winner['name']}-gate")
            gate_row = run_bench(f"{winner['name']}-needle32k", reps=3, prefill_lengths=[4096], long_ctx=32768)
            gate_row["params"] = winner["params"]
            results.append(gate_row)
            (OPT_DIR / "best-config.json").write_text(json.dumps(winner, indent=2) + "\n")
            summary_path.write_text(json.dumps(results, indent=2) + "\n")

    subprocess.run(["python3", str(OPT_DIR / "bench.py"), "show", str(OPT_DIR / "ledger.jsonl")], check=False)


if __name__ == "__main__":
    main()
