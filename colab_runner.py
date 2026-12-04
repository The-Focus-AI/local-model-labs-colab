#!/usr/bin/env python3
"""Reusable on-demand LLM runner + Drive cacher + inference-optimisation benchmark harness
backed by Google Colab CLI (`google-colab-cli`).

Subcommands:
  list                     Show available model presets and hardware estimates
  stage-drive              Download Inkling 2 Mini weights + prebuilt llama.cpp into Google Drive on a cheap CPU VM
  probe-hw <session>       Measure real GPU bandwidth (GB/s), GEMM TFLOPS, SM arch, VRAM, RAM, and disk
  build-llama <session>    Compile SM-native llama.cpp for the session's GPU and cache tarball to Google Drive
  up <preset>              Provision a Colab GPU VM, stage weights to local NVMe, start OpenAI API server
  bench <session>          Run inference-optimisation-skill/scripts/bench.py inside the VM and pull ledger.jsonl
  prompt <session> MSG     Send a chat completion to the server via `colab exec` (no SSH required)
  tunnel <session>         Open an SSH port-forward tunnel to localhost:<port>
  status [session]         Show Colab session status, GPU stats, and server health
  down <session>           Stop and release the Colab VM to avoid idle compute-unit burn
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import textwrap
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "models.json"
OPT_SCRIPTS_DIR = BASE_DIR / "inference-optimisation-skill/skills/inference-optimisation/scripts"
RESULTS_DIR = BASE_DIR / "results"
DRIVE_ROOT = "/content/drive/MyDrive/colab-llm"


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def colab_base_cmd(auth: str) -> list[str]:
    return ["colab", f"--auth={auth}"]


def run_cmd(cmd: list[str], *, input_text: str | None = None, dry_run: bool = False) -> int:
    printable = " ".join(shlex.quote(c) for c in cmd)
    if dry_run:
        print(f"[dry-run] $ {printable}")
        if input_text:
            print("[dry-run] --- stdin payload ---")
            print(textwrap.indent(input_text.strip(), "  "))
            print("[dry-run] --- end stdin ---")
        return 0
    print(f"[runner] $ {printable}", file=sys.stderr)
    proc = subprocess.run(cmd, input=input_text, text=True)
    return proc.returncode


def build_remote_bootstrap_python(
    cfg: dict,
    preset_name: str,
    preset: dict,
    *,
    drive_cache: bool,
    bin_mode: str = "prebuilt",
    bin_tag: str = "mainline",
    extra_args_override: list[str] | None = None,
) -> str:
    """Build a self-contained Python bootstrap script executed via `colab exec`.

    Always stages weights onto local NVMe (`/content/models/`) before launching
    so `llama-server` never mmaps over slow Google Drive FUSE.
    """
    engine = preset["engine"]
    port = preset["port"]
    hf_repo = preset["hf_repo"]
    local_model_dir = f"/content/models/{preset_name}"
    drive_weights_dir = f"{DRIVE_ROOT}/weights/{hf_repo.split('/')[-1]}"
    extra_args = list(preset.get("extra_args", []))
    if extra_args_override:
        extra_args.extend(extra_args_override)

    if engine == "llama-cpp":
        files = preset["files"]
        model_path = f"{local_model_dir}/{preset['model_file']}"
        mmproj_path = f"{local_model_dir}/{preset['mmproj_file']}" if preset.get("mmproj_file") else None
        draft_path = f"{local_model_dir}/{preset['draft_file']}" if preset.get("draft_file") else None
        release_url = cfg["llama_cpp_release_url"]

        server_cmd = [
            "/content/llama.cpp/llama-server",
            "--model", model_path,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--alias", preset_name,
        ]
        if mmproj_path:
            server_cmd += ["--mmproj", mmproj_path]
        if draft_path:
            server_cmd += ["--model-draft", draft_path]
        server_cmd += extra_args

        return textwrap.dedent(f"""\
            import os, pathlib, shlex, shutil, subprocess, sys, time, urllib.request

            def sh(cmd, **kw):
                print("+", cmd, flush=True)
                subprocess.run(cmd, shell=True, check=True, **kw)

            print("=== Hardware Check ===", flush=True)
            sh("nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.free --format=csv")
            sh("df -h /content")

            sm_raw = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], text=True
            ).strip().splitlines()[0].replace(".", "")
            print(f"Detected GPU arch: sm{{sm_raw}}", flush=True)

            # 1. Stage llama-server binary (never execute directly from Drive FUSE)
            llama_dir = pathlib.Path("/content/llama.cpp")
            llama_bin = llama_dir / "llama-server"
            bin_mode = {bin_mode!r}
            drive_bin_tar = pathlib.Path({f"{DRIVE_ROOT}/bin"!r}) / f"llama-{bin_tag}-sm{{sm_raw}}.tar.gz"
            drive_prebuilt_tar = pathlib.Path({f"{DRIVE_ROOT}/bin"!r}) / "unsloth-cuda12-portable.tar.gz"

            if bin_mode == "drive-native":
                if not drive_bin_tar.exists():
                    print(f"ERROR: Native binary {{drive_bin_tar}} not found in Drive. Run `build-llama` first.", flush=True)
                    sys.exit(2)
                sh("rm -rf /content/llama.cpp && mkdir -p /content/llama.cpp")
                sh(f"cp {{shlex.quote(str(drive_bin_tar))}} /tmp/llama-bin.tar.gz && tar -xzf /tmp/llama-bin.tar.gz -C /content/llama.cpp && rm -f /tmp/llama-bin.tar.gz")
            elif not llama_bin.exists():
                sh("mkdir -p /content/llama.cpp")
                if {drive_cache!r} and drive_prebuilt_tar.exists():
                    print(f"Staging prebuilt binary from Drive: {{drive_prebuilt_tar}}", flush=True)
                    sh(f"cp {{shlex.quote(str(drive_prebuilt_tar))}} /tmp/llama.tar.gz")
                else:
                    sh("curl -fsSL -o /tmp/llama.tar.gz {shlex.quote(release_url)}")
                sh("tar -xzf /tmp/llama.tar.gz -C /content/llama.cpp && rm -f /tmp/llama.tar.gz")
            sh("/content/llama.cpp/llama-server --version")

            # 2. Stage weights to fast local NVMe (/content/models/...)
            os.makedirs({local_model_dir!r}, exist_ok=True)
            files = {files!r}
            drive_dir = pathlib.Path({drive_weights_dir!r})
            need_hf = False
            for fname in files:
                dest = pathlib.Path({local_model_dir!r}) / fname
                if dest.exists():
                    print(f"Local NVMe hit: {{dest}} ({{dest.stat().st_size / 1e9:.2f}} GB)", flush=True)
                    continue
                src = drive_dir / fname
                if {drive_cache!r} and src.exists():
                    t0 = time.monotonic()
                    print(f"Copying from Drive -> local NVMe: {{src}} -> {{dest}}", flush=True)
                    shutil.copy2(src, dest)
                    dt = time.monotonic() - t0
                    gb = dest.stat().st_size / 1e9
                    print(f"Copied {{gb:.2f}} GB in {{dt:.1f}}s ({{gb/max(dt,0.1)*1000:.0f}} MB/s)", flush=True)
                else:
                    need_hf = True

            if need_hf:
                sh("uv pip install --system -q 'huggingface_hub[hf_xet]' || pip install -q -U huggingface_hub")
                for fname in files:
                    dest = pathlib.Path({local_model_dir!r}) / fname
                    if dest.exists():
                        continue
                    sh(
                        f"HF_XET_CACHE=/tmp/hf_xet hf download {shlex.quote(hf_repo)} {{shlex.quote(fname)}} "
                        f"--local-dir {shlex.quote(local_model_dir)} && "
                        f"rm -rf /tmp/hf_xet {shlex.quote(local_model_dir)}/.cache"
                    )

            # 3. Stop prior server gracefully, then launch llama-server
            subprocess.run("pkill -TERM -x llama-server || true", shell=True)
            time.sleep(2)

            cmd = {server_cmd!r}
            log_path = "/content/model_server.log"
            print("=== Launching llama-server ===", flush=True)
            print("CMD:", " ".join(cmd), flush=True)
            with open(log_path, "wb") as logf:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=logf,
                    stderr=subprocess.STDOUT,
                    close_fds=True,
                    start_new_session=True,
                )
            print(f"Started llama-server PID={{proc.pid}}, waiting for /health on :{port}...", flush=True)

            deadline = time.time() + {int(preset.get("startup_timeout_s", 300))}
            while time.time() < deadline:
                if proc.poll() is not None:
                    print("Server exited prematurely! Tail of log:", flush=True)
                    print(pathlib.Path("/content/model_server.log").read_text(errors="replace")[-3000:], flush=True)
                    raise RuntimeError("llama-server exited prematurely")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                        if resp.status == 200:
                            print("READY: Server healthy on http://127.0.0.1:{port}/v1", flush=True)
                            break
                except Exception:
                    time.sleep(3)
            else:
                print("Timed out waiting for server health. Tail of log:", flush=True)
                print(pathlib.Path("/content/model_server.log").read_text(errors="replace")[-3000:], flush=True)
                raise RuntimeError("Timed out waiting for llama-server health")
        """)

    if engine == "llama-cpp-glm53":
        include_glob = preset["include_glob"]
        model_path = f"{local_model_dir}/{preset['model_file']}"
        server_cmd = [
            "/content/llama-glm53/llama-server",
            "--model", model_path,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--alias", preset_name,
        ] + extra_args

        return textwrap.dedent(f"""\
            import os, pathlib, shlex, subprocess, sys, time, urllib.request

            def sh(cmd, **kw):
                print("+", cmd, flush=True)
                subprocess.run(cmd, shell=True, check=True, **kw)

            print("=== Hardware Check (GLM-5.3-Flash requires G4 96GB VRAM + 176GB RAM) ===", flush=True)
            sh("nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.free --format=csv")
            sh("free -h && df -h /content")

            llama_bin = pathlib.Path("/content/llama-glm53/llama-server")
            if not llama_bin.exists():
                print("=== Building Unsloth glm5next/upstream llama.cpp ===", flush=True)
                sh("apt-get update -qq && apt-get install -y -qq pciutils build-essential cmake curl libcurl4-openssl-dev git")
                sh("rm -rf /content/llama-glm53 && git clone --depth 1 --branch glm5next/upstream https://github.com/unslothai/llama.cpp /content/llama-glm53")
                sh("cmake /content/llama-glm53 -B /content/llama-glm53/build -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native")
                sh("cmake --build /content/llama-glm53/build --config Release -j --target llama-server llama-cli")
                sh("cp /content/llama-glm53/build/bin/llama-* /content/llama-glm53/")

            print("=== Downloading GLM-5.3-Flash GGUF shards ===", flush=True)
            sh("uv pip install --system -q 'huggingface_hub[hf_xet]' || pip install -q -U huggingface_hub")
            os.makedirs({local_model_dir!r}, exist_ok=True)
            sh("hf download {shlex.quote(hf_repo)} --local-dir {shlex.quote(local_model_dir)} --include {shlex.quote(include_glob)}")

            subprocess.run("pkill -TERM -x llama-server || true", shell=True)
            time.sleep(2)

            cmd = {server_cmd!r}
            print("=== Launching GLM-5.3-Flash llama-server ===", flush=True)
            with open("/content/model_server.log", "wb") as logf:
                proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)

            deadline = time.time() + 600
            while time.time() < deadline:
                if proc.poll() is not None:
                    sh("tail -n 60 /content/model_server.log")
                    sys.exit(1)
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                        if resp.status == 200:
                            print("READY: GLM-5.3-Flash healthy on http://127.0.0.1:{port}/v1", flush=True)
                            break
                except Exception:
                    time.sleep(5)
            else:
                sh("tail -n 60 /content/model_server.log")
                sys.exit(1)
        """)

    if engine == "vllm":
        server_cmd = [
            "vllm", "serve", hf_repo,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--served-model-name", preset_name,
        ] + extra_args

        return textwrap.dedent(f"""\
            import os, subprocess, sys, time, urllib.request

            def sh(cmd):
                print("+", cmd, flush=True)
                subprocess.run(cmd, shell=True, check=True)

            sh("nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.free --format=csv")
            sh("uv pip install --system -U vllm --pre --extra-index-url https://wheels.vllm.ai/nightly")

            if {drive_cache!r} and os.path.isdir("/content/drive/MyDrive"):
                cache_root = {f"{DRIVE_ROOT}/caches/vllm"!r}
                os.makedirs(cache_root, exist_ok=True)
                os.environ["VLLM_CACHE_ROOT"] = cache_root
                os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache_root + "/inductor"

            subprocess.run("pkill -TERM -f 'vllm serve' || true", shell=True)
            time.sleep(2)

            cmd = {server_cmd!r}
            with open("/content/model_server.log", "wb") as logf:
                proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)

            deadline = time.time() + 600
            while time.time() < deadline:
                if proc.poll() is not None:
                    sh("tail -n 80 /content/model_server.log")
                    sys.exit(1)
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                        if resp.status == 200:
                            print("READY: vLLM healthy on http://127.0.0.1:{port}/v1", flush=True)
                            break
                except Exception:
                    time.sleep(5)
            else:
                sh("tail -n 80 /content/model_server.log")
                sys.exit(1)
        """)

    raise ValueError(f"Unsupported engine: {engine}")


def build_stage_drive_python(cfg: dict, files: list[str], hf_repo: str) -> str:
    """Downloads weights and prebuilt llama.cpp into Google Drive on a cheap CPU session."""
    release_url = cfg["llama_cpp_release_url"]
    repo_folder = hf_repo.split("/")[-1]
    return textwrap.dedent(f"""\
        import os, pathlib, shlex, subprocess, sys

        def sh(cmd):
            print("+", cmd, flush=True)
            subprocess.run(cmd, shell=True, check=True)

        if not os.path.isdir("/content/drive/MyDrive"):
            print("ERROR: Google Drive is not mounted at /content/drive/MyDrive.", flush=True)
            print("Run `colab drivemount -s <session>` interactively first.", flush=True)
            sys.exit(2)

        root = pathlib.Path({DRIVE_ROOT!r})
        wdir = root / "weights" / {repo_folder!r}
        bdir = root / "bin"
        rdir = root / "results"
        for d in (wdir, bdir, rdir):
            d.mkdir(parents=True, exist_ok=True)

        tar_dest = bdir / "unsloth-cuda12-portable.tar.gz"
        if not tar_dest.exists():
            print("=== Caching Unsloth portable CUDA12 llama.cpp tarball ===", flush=True)
            sh(f"curl -fsSL -o {{shlex.quote(str(tar_dest))}} {shlex.quote(release_url)}")
        else:
            print(f"Cached binary already present: {{tar_dest}}", flush=True)

        sh("uv pip install --system -q 'huggingface_hub[hf_xet]' || pip install -q -U huggingface_hub")
        for fname in {files!r}:
            dest = wdir / fname
            if dest.exists():
                print(f"Already in Drive: {{dest}} ({{dest.stat().st_size / 1e9:.2f}} GB)", flush=True)
                continue
            print(f"=== Downloading {{fname}} into Drive ===", flush=True)
            sh(f"hf download {shlex.quote(hf_repo)} {{shlex.quote(fname)}} --local-dir {{shlex.quote(str(wdir))}}")

        print("=== Drive staging complete ===", flush=True)
        sh(f"ls -lh {{shlex.quote(str(wdir))}} {{shlex.quote(str(bdir))}}")
    """)


def build_probe_hw_python() -> str:
    """Measure real GPU bandwidth (GB/s), FP16/BF16 GEMM TFLOPS, SM arch, and memory."""
    return textwrap.dedent("""\
        import json, os, platform, subprocess, time, torch

        info = {
            "hostname": platform.node(),
            "cpu_count": os.cpu_count(),
            "cuda_available": torch.cuda.is_available(),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        }
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.total,clocks.max.sm,clocks.max.mem,power.limit",
             "--format=csv,noheader"], text=True
        ).strip()
        info["nvidia_smi"] = smi

        if torch.cuda.is_available():
            dev = torch.device("cuda:0")
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["sm_arch"] = f"sm{props.major}{props.minor}"
            info["vram_gib"] = round(props.total_memory / (1024**3), 2)

            # 1. Device-to-device bandwidth benchmark (512 MiB copy, 20 iters)
            n_elems = 128 * 1024 * 1024  # 512 MiB float32
            a = torch.empty(n_elems, dtype=torch.float32, device=dev)
            b = torch.empty_like(a)
            for _ in range(5):
                b.copy_(a)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            iters = 20
            for _ in range(iters):
                b.copy_(a)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            # Read + write = 2 * 512 MiB per copy
            bw_gbs = (2 * a.numel() * a.element_size() * iters) / dt / 1e9
            info["measured_bandwidth_gbs"] = round(bw_gbs, 1)
            del a, b

            # 2. Large GEMM throughput (8192x8192)
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            x = torch.randn(8192, 8192, dtype=dtype, device=dev)
            y = torch.randn(8192, 8192, dtype=dtype, device=dev)
            for _ in range(5):
                _ = x @ y
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            gemm_iters = 20
            for _ in range(gemm_iters):
                _ = x @ y
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            tflops = (2 * (8192**3) * gemm_iters) / dt / 1e12
            info["gemm_dtype"] = str(dtype)
            info["measured_gemm_tflops"] = round(tflops, 1)
            del x, y
            torch.cuda.empty_cache()

        out_path = "/content/hw_probe.json"
        with open(out_path, "w") as f:
            json.dump(info, f, indent=2)
        print(json.dumps(info, indent=2), flush=True)
    """)


def build_compile_llama_python(*, repo_url: str, branch: str, tag: str, cache_to_drive: bool) -> str:
    """Compile llama.cpp natively for the attached GPU SM arch and optionally cache tarball to Drive."""
    return textwrap.dedent(f"""\
        import os, pathlib, shlex, subprocess, sys

        def sh(cmd):
            print("+", cmd, flush=True)
            subprocess.run(cmd, shell=True, check=True)

        sm = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], text=True
        ).strip().splitlines()[0].replace(".", "")
        print(f"=== Building llama.cpp ({tag}) for native CUDA arch sm{{sm}} ===", flush=True)

        sh("apt-get update -qq && apt-get install -y -qq pciutils build-essential cmake ninja-build curl libcurl4-openssl-dev git")
        src_dir = "/content/src-llama.cpp"
        sh(f"rm -rf {{src_dir}} && git clone --depth 1 --branch {shlex.quote(branch)} {shlex.quote(repo_url)} {{src_dir}}")
        commit = subprocess.check_output(["git", "-C", src_dir, "rev-parse", "--short", "HEAD"], text=True).strip()
        print(f"Checked out commit: {{commit}}", flush=True)

        sh(
            f"cmake {{src_dir}} -B {{src_dir}}/build -G Ninja "
            f"-DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=ON "
            f"-DGGML_CUDA_FA_ALL_QUANTS=ON "
            f"-DCMAKE_CUDA_ARCHITECTURES={{sm}}"
        )
        sh(f"cmake --build {{src_dir}}/build --config Release -j --target llama-server llama-cli llama-bench")

        out_dir = pathlib.Path("/content/llama-native")
        sh(f"rm -rf {{out_dir}} && mkdir -p {{out_dir}}")
        sh(f"cp {{src_dir}}/build/bin/llama-* {{out_dir}}/")
        (out_dir / "BUILD_INFO.txt").write_text(
            f"repo={repo_url}\\nbranch={branch}\\ncommit={{commit}}\\narch=sm{{sm}}\\n"
        )

        tar_local = f"/content/llama-{tag}-sm{{sm}}.tar.gz"
        sh(f"tar -czf {{shlex.quote(tar_local)}} -C {{out_dir}} .")
        sh(f"ls -lh {{shlex.quote(tar_local)}}")

        if {cache_to_drive!r}:
            if os.path.isdir("/content/drive/MyDrive"):
                bdir = pathlib.Path({f"{DRIVE_ROOT}/bin"!r})
                bdir.mkdir(parents=True, exist_ok=True)
                dest = bdir / f"llama-{tag}-sm{{sm}}.tar.gz"
                sh(f"cp {{shlex.quote(tar_local)}} {{shlex.quote(str(dest))}}")
                print(f"Cached compiled tarball to Drive: {{dest}}", flush=True)
            else:
                print("WARNING: --cache-to-drive set, but /content/drive/MyDrive is not mounted.", flush=True)
    """)


def cmd_list(args: argparse.Namespace, cfg: dict) -> int:
    print(f"{'PRESET':<22} {'GPU':<5} {'DISK':<7} {'VRAM':<7} {'CU/HR':<7} DESCRIPTION")
    print("-" * 105)
    for name, p in cfg["presets"].items():
        print(
            f"{name:<22} {p['gpu']:<5} {p['disk_gb']:>4} GB {p['vram_gb']:>4} GB "
            f"{p['est_cu_per_hr']:>5.2f}   {p['description']}"
        )
    return 0


def cmd_stage_drive(args: argparse.Namespace, cfg: dict) -> int:
    session = args.session or "stage-drive"
    files = [
        "Inkling-2-Mini-UD-Q2_K_XL.gguf",
        "Inkling-2-Mini-UD-Q4_K_XL.gguf",
        "Inkling-2-Mini-UD-Q8_K_XL.gguf",
        "mmproj-F16.gguf",
        "dspark-Inkling-2-Mini-Q8_0.gguf",
    ]
    if args.only_q4:
        files = [
            "Inkling-2-Mini-UD-Q4_K_XL.gguf",
            "mmproj-F16.gguf",
            "dspark-Inkling-2-Mini-Q8_0.gguf",
        ]
    hf_repo = "unsloth/Inkling-2-Mini-GGUF"

    if not args.existing_session:
        # Use a cheap CPU runtime (~0.08 CU/hr!) just to download into Google Drive
        rc = run_cmd(colab_base_cmd(args.auth) + ["new", "-s", session], dry_run=args.dry_run)
        if rc != 0:
            return rc
        print(
            f"\n[runner] Next step (interactive): mount Google Drive on '{session}':\n"
            f"  colab --auth={args.auth} drivemount -s {session}\n"
            f"Then re-run with --existing-session to populate Drive, and stop '{session}' when done.\n",
            file=sys.stderr,
        )
        if not args.dry_run:
            return 0

    code = build_stage_drive_python(cfg, files, hf_repo)
    exec_cmd = colab_base_cmd(args.auth) + ["exec", "-s", session, "--timeout", "0"]
    if os.environ.get("HF_TOKEN"):
        exec_cmd += ["--env", f"HF_TOKEN={os.environ['HF_TOKEN']}"]
    return run_cmd(exec_cmd, input_text=code, dry_run=args.dry_run)


def cmd_probe_hw(args: argparse.Namespace, _cfg: dict) -> int:
    code = build_probe_hw_python()
    rc = run_cmd(
        colab_base_cmd(args.auth) + ["exec", "-s", args.session, "--timeout", "120"],
        input_text=code,
        dry_run=args.dry_run,
    )
    if rc != 0:
        return rc
    out_dir = RESULTS_DIR / args.session
    out_dir.mkdir(parents=True, exist_ok=True)
    return run_cmd(
        colab_base_cmd(args.auth) + ["download", "-s", args.session, "/content/hw_probe.json", str(out_dir / "hw_probe.json")],
        dry_run=args.dry_run,
    )


def cmd_build_llama(args: argparse.Namespace, _cfg: dict) -> int:
    if args.source == "unsloth":
        repo_url = "https://github.com/unslothai/llama.cpp"
        branch = args.branch or "main"
    else:
        repo_url = "https://github.com/ggml-org/llama.cpp"
        branch = args.branch or "master"
    tag = args.tag or args.source
    code = build_compile_llama_python(
        repo_url=repo_url,
        branch=branch,
        tag=tag,
        cache_to_drive=args.cache_to_drive,
    )
    return run_cmd(
        colab_base_cmd(args.auth) + ["exec", "-s", args.session, "--timeout", "0"],
        input_text=code,
        dry_run=args.dry_run,
    )


def cmd_up(args: argparse.Namespace, cfg: dict) -> int:
    presets = cfg["presets"]
    if args.preset not in presets:
        print(f"Unknown preset '{args.preset}'. Run `list` to see options.", file=sys.stderr)
        return 2
    preset = presets[args.preset]
    session = args.session or args.preset
    gpu = args.gpu or preset["gpu"]

    if not args.existing_session:
        gpu_candidates = [g.strip() for g in gpu.split(",") if g.strip()]
        allocated_gpu = None
        for idx, cand_gpu in enumerate(gpu_candidates):
            new_cmd = colab_base_cmd(args.auth) + ["new", "-s", session, "--gpu", cand_gpu]
            if preset.get("high_mem") or args.high_mem:
                new_cmd.append("--high-mem")
            # Fast failover when multiple GPU candidates are provided
            is_last = idx == len(gpu_candidates) - 1
            prev_retries = os.environ.get("COLAB_CLI_ASSIGN_RETRIES")
            if len(gpu_candidates) > 1 and not is_last:
                os.environ["COLAB_CLI_ASSIGN_RETRIES"] = "0"
            try:
                rc = run_cmd(new_cmd, dry_run=args.dry_run)
            finally:
                if prev_retries is None:
                    os.environ.pop("COLAB_CLI_ASSIGN_RETRIES", None)
                else:
                    os.environ["COLAB_CLI_ASSIGN_RETRIES"] = prev_retries
            if rc == 0:
                allocated_gpu = cand_gpu
                break
            print(f"[runner] GPU '{cand_gpu}' unavailable (rc={rc}), trying next candidate...", file=sys.stderr)
        if not allocated_gpu:
            return 1

    if args.drive_cache and not args.existing_session:
        print(
            f"[runner] Note: --drive-cache expects Google Drive mounted. "
            f"Run `colab --auth={args.auth} drivemount -s {session}` first, then re-run `up` with --existing-session.",
            file=sys.stderr,
        )

    bootstrap = build_remote_bootstrap_python(
        cfg,
        args.preset,
        preset,
        drive_cache=args.drive_cache,
        bin_mode=args.bin_mode,
        bin_tag=args.bin_tag,
        extra_args_override=args.extra_arg,
    )

    exec_cmd = colab_base_cmd(args.auth) + ["exec", "-s", session, "--timeout", "0"]
    if os.environ.get("HF_TOKEN"):
        exec_cmd += ["--env", f"HF_TOKEN={os.environ['HF_TOKEN']}"]

    rc = run_cmd(exec_cmd, input_text=bootstrap, dry_run=args.dry_run)
    if rc != 0:
        return rc

    port = preset["port"]
    print("\n=== Next Steps ===")
    print(f"1) Benchmark inside VM (inference-optimisation-skill):")
    print(f"   python3 {Path(__file__).name} bench {session} --name {session}-base --model {args.preset} --port {port}")
    print(f"2) Query directly via Colab CLI (no SSH needed):")
    print(f"   python3 {Path(__file__).name} prompt {session} 'Write a quicksort in Python' --port {port} --model {args.preset}")
    print(f"3) Or forward port {port} to your machine via SSH (paid tier):")
    print(f"   python3 {Path(__file__).name} tunnel {session} --port {port}")
    print(f"4) ALWAYS tear down when done to stop compute-unit burn:")
    print(f"   python3 {Path(__file__).name} down {session}")
    return 0


def cmd_bench(args: argparse.Namespace, cfg: dict) -> int:
    bench_py = OPT_SCRIPTS_DIR / "bench.py"
    if not bench_py.exists():
        print(f"ERROR: {bench_py} not found. Clone sybil-solutions/inference-optimisation-skill first.", file=sys.stderr)
        return 2

    preset = cfg["presets"].get(args.model or args.session)
    port = args.port or (preset["port"] if preset else 8090)
    model_name = args.model or args.session
    run_name = args.name or f"{args.session}-baseline"

    bench_cfg = {
        "name": run_name,
        "base_url": f"http://127.0.0.1:{port}",
        "model": model_name,
        "concurrency": args.concurrency,
        "prefill_lengths": [int(x) for x in args.prefill_lengths.split(",")],
        "temperature": args.temperature,
        "require_ac": False,
        "memory": {
            "cap_gib": args.mem_cap_gib,
            "probe": [
                "bash",
                "-c",
                "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | awk '{printf \"%.0f\\n\", $1*1048576}'",
            ],
            "interval_s": 2,
        },
    }

    local_out_dir = RESULTS_DIR / args.session
    local_out_dir.mkdir(parents=True, exist_ok=True)
    local_cfg_path = local_out_dir / f"{run_name}.json"
    local_cfg_path.write_text(json.dumps(bench_cfg, indent=2) + "\n")

    base = colab_base_cmd(args.auth)
    # Upload bench.py + config to /content/opt/ and execute over SSH (avoids Jupyter kernel WS drops)
    rc = run_cmd(
        base + ["ssh", "-s", args.session, "--", "mkdir", "-p", "/content/opt/configs"],
        dry_run=args.dry_run,
    )
    if rc != 0:
        return rc
    rc = run_cmd(base + ["upload", "-s", args.session, str(bench_py), "/content/opt/bench.py"], dry_run=args.dry_run)
    if rc != 0:
        return rc
    rc = run_cmd(
        base + ["upload", "-s", args.session, str(local_cfg_path), f"/content/opt/configs/{run_name}.json"],
        dry_run=args.dry_run,
    )
    if rc != 0:
        return rc

    bench_cmd = f"cd /content/opt && python3 /content/opt/bench.py run /content/opt/configs/{shlex.quote(run_name)}.json --reps {args.reps}"
    if args.long_ctx:
        bench_cmd += f" --long {args.long_ctx}"
    if args.skip_cN:
        bench_cmd += " --skip-cN"
    bench_cmd += " && python3 /content/opt/bench.py show /content/opt/ledger.jsonl"

    rc = run_cmd(base + ["ssh", "-s", args.session, "--", bench_cmd], dry_run=args.dry_run)
    if rc != 0:
        return rc

    return run_cmd(
        base + ["download", "-s", args.session, "/content/opt/ledger.jsonl", str(local_out_dir / "ledger.jsonl")],
        dry_run=args.dry_run,
    )


def cmd_prompt(args: argparse.Namespace, cfg: dict) -> int:
    preset = cfg["presets"].get(args.model or args.session)
    port = args.port or (preset["port"] if preset else 8090)
    model_name = args.model or args.session

    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": args.message}],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
    }
    remote_code = textwrap.dedent(f"""\
        import json, sys, threading, urllib.request

        done = threading.Event()
        def heartbeat():
            while not done.wait(15.0):
                print(".", end="", file=sys.stderr, flush=True)
        threading.Thread(target=heartbeat, daemon=True).start()

        try:
            req = urllib.request.Request(
                "http://127.0.0.1:{port}/v1/chat/completions",
                data={json.dumps(payload).encode()!r},
                headers={{"Content-Type": "application/json"}},
            )
            with urllib.request.urlopen(req, timeout=900) as resp:
                data = json.loads(resp.read().decode())
        finally:
            done.set()
            print("", file=sys.stderr, flush=True)
        msg = data["choices"][0]["message"]
        if msg.get("reasoning_content"):
            print("<reasoning>")
            print(msg["reasoning_content"])
            print("</reasoning>\\n")
        print(msg.get("content", ""))
    """)
    exec_cmd = colab_base_cmd(args.auth) + ["exec", "-s", args.session, "--timeout", "0"]
    return run_cmd(exec_cmd, input_text=remote_code, dry_run=args.dry_run)


def cmd_tunnel(args: argparse.Namespace, _cfg: dict) -> int:
    proxy_cmd = f"colab --auth={args.auth} ssh --proxy-mode -s {shlex.quote(args.session)}"
    ssh_cmd = [
        "ssh",
        "-N",
        "-L", f"{args.local_port}:127.0.0.1:{args.port}",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", f"ProxyCommand={proxy_cmd}",
        "root@colab-runtime",
    ]
    print(f"[runner] Tunneling remote :{args.port} -> http://127.0.0.1:{args.local_port}/v1", file=sys.stderr)
    return run_cmd(ssh_cmd, dry_run=args.dry_run)


def cmd_status(args: argparse.Namespace, _cfg: dict) -> int:
    base = colab_base_cmd(args.auth)
    if not args.session:
        return run_cmd(base + ["sessions"], dry_run=args.dry_run)
    rc = run_cmd(base + ["status", "-s", args.session], dry_run=args.dry_run)
    if rc != 0:
        return rc
    check_py = textwrap.dedent("""\
        import subprocess, urllib.request
        subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv"])
        for port in (8090, 8000):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    print(f"Server on :{port} -> HTTP {r.status}")
            except Exception:
                pass
    """)
    return run_cmd(base + ["exec", "-s", args.session], input_text=check_py, dry_run=args.dry_run)


def cmd_down(args: argparse.Namespace, _cfg: dict) -> int:
    return run_cmd(colab_base_cmd(args.auth) + ["stop", "-s", args.session], dry_run=args.dry_run)


def main() -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="On-demand LLM runner + benchmark harness using Google Colab CLI")
    parser.add_argument("--auth", choices=["oauth2", "adc"], default="oauth2", help="Colab CLI auth mode")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List available model presets")

    p_stage = sub.add_parser("stage-drive", help="Stage Inkling 2 Mini weights + prebuilt binary to Drive on a cheap CPU VM")
    p_stage.add_argument("-s", "--session", default="stage-drive", help="Session name")
    p_stage.add_argument("--existing-session", action="store_true", help="Use already-created session with Drive mounted")
    p_stage.add_argument("--only-q4", action="store_true", help="Only stage UD-Q4_K_XL + mmproj + DSpark (~19 GB)")

    p_probe = sub.add_parser("probe-hw", help="Measure real GPU bandwidth, GEMM TFLOPS, SM arch, and VRAM")
    p_probe.add_argument("session", help="Active Colab GPU session name")

    p_build = sub.add_parser("build-llama", help="Compile SM-native llama.cpp for the session's GPU and optionally cache to Drive")
    p_build.add_argument("session", help="Active Colab GPU session name")
    p_build.add_argument("--source", choices=["mainline", "unsloth"], default="mainline")
    p_build.add_argument("--branch", help="Git branch override")
    p_build.add_argument("--tag", help="Artifact tag name (default: source)")
    p_build.add_argument("--cache-to-drive", action="store_true", help="Save compiled tarball into Drive bin/")

    p_up = sub.add_parser("up", help="Provision VM, stage weights to local NVMe, and start inference server")
    p_up.add_argument("preset", help="Preset name from models.json")
    p_up.add_argument("-s", "--session", help="Colab session name (default: preset name)")
    p_up.add_argument("--gpu", help="Override GPU type (T4, L4, A100, H100, G4)")
    p_up.add_argument("--high-mem", action="store_true", help="Request high-RAM machine shape")
    p_up.add_argument("--existing-session", action="store_true", help="Reuse an already provisioned session")
    p_up.add_argument("--drive-cache", action="store_true", help="Copy cached weights/binary from Google Drive to /content")
    p_up.add_argument("--bin-mode", choices=["prebuilt", "drive-native"], default="prebuilt")
    p_up.add_argument("--bin-tag", default="mainline", help="Tag for --bin-mode drive-native tarball")
    p_up.add_argument("--extra-arg", action="append", default=[], help="Extra flag passed to server (repeatable)")

    p_bench = sub.add_parser("bench", help="Run inference-optimisation-skill bench.py inside the Colab VM")
    p_bench.add_argument("session", help="Active Colab session name")
    p_bench.add_argument("--name", help="Ledger run name (e.g. l4-ctl-a, l4-native-cand)")
    p_bench.add_argument("--model", help="Served model alias (default: session name)")
    p_bench.add_argument("--port", type=int, help="Remote server port (default: 8090)")
    p_bench.add_argument("--reps", type=int, default=6, help="Decode sample repetitions (default: 6 per skill rules)")
    p_bench.add_argument("--concurrency", type=int, default=4, help="cN concurrency (default: 4)")
    p_bench.add_argument("--prefill-lengths", default="4096,16384", help="Comma-separated cold prefill prompt sizes")
    p_bench.add_argument("--long-ctx", type=int, help="Optional long-context exact-match needle gate length (e.g. 32768)")
    p_bench.add_argument("--mem-cap-gib", type=float, default=23.5, help="GPU VRAM watchdog cap in GiB")
    p_bench.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature (Inkling default: 1.0)")
    p_bench.add_argument("--skip-cN", action="store_true", help="Skip concurrent cN test")

    p_prompt = sub.add_parser("prompt", help="Send a prompt via colab exec (no SSH required)")
    p_prompt.add_argument("session", help="Active Colab session name")
    p_prompt.add_argument("message", help="User prompt text")
    p_prompt.add_argument("--port", type=int, help="Remote server port (default: 8090 or preset port)")
    p_prompt.add_argument("--model", help="Served model alias (default: session name)")
    p_prompt.add_argument("--max-tokens", type=int, default=1024)
    p_prompt.add_argument("--temperature", type=float, default=1.0)

    p_tunnel = sub.add_parser("tunnel", help="Forward remote OpenAI API port to localhost via colab ssh")
    p_tunnel.add_argument("session", help="Active Colab session name")
    p_tunnel.add_argument("--port", type=int, default=8090, help="Remote server port")
    p_tunnel.add_argument("--local-port", type=int, default=8090, help="Local forwarded port")

    p_status = sub.add_parser("status", help="Inspect session, GPU utilization, and server health")
    p_status.add_argument("session", nargs="?", help="Optional session name")

    p_down = sub.add_parser("down", help="Stop and release a Colab VM")
    p_down.add_argument("session", help="Session name to stop")

    args = parser.parse_args()
    handlers = {
        "list": cmd_list,
        "stage-drive": cmd_stage_drive,
        "probe-hw": cmd_probe_hw,
        "build-llama": cmd_build_llama,
        "up": cmd_up,
        "bench": cmd_bench,
        "prompt": cmd_prompt,
        "tunnel": cmd_tunnel,
        "status": cmd_status,
        "down": cmd_down,
    }
    return handlers[args.command](args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
