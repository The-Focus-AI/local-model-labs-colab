#!/usr/bin/env -S colab run --gpu L4 --timeout 0
"""Ephemeral one-shot Inkling 2 Mini runner via `colab run`.

Usage:
  chmod +x inkling_oneshot.py
  ./inkling_oneshot.py "Explain looped transformers in 3 bullet points."

What happens automatically:
  1. Provisions a fresh Colab L4 GPU (24 GB VRAM)
  2. Downloads Unsloth's portable CUDA12 llama-cli + Inkling-2-Mini UD-Q4_K_XL
  3. Runs your prompt and streams the reply to stdout
  4. Immediately tears down the Colab VM on exit (even if an error occurs)
"""

import pathlib
import subprocess
import sys

RELEASE_URL = (
    "https://github.com/unslothai/llama.cpp/releases/download/"
    "b12649-mix-c7059d6/app-b12649-mix-c7059d6-linux-x64-cuda12-portable.tar.gz"
)
HF_REPO = "unsloth/Inkling-2-Mini-GGUF"
GGUF_FILE = "Inkling-2-Mini-UD-Q4_K_XL.gguf"
MODEL_DIR = "/content/models/inkling-2-mini"


def sh(cmd: str) -> None:
    subprocess.run(cmd, shell=True, check=True)


def main() -> None:
    prompt = " ".join(sys.argv[1:]).strip() or "Explain looped transformers in 3 concise bullet points."

    if not pathlib.Path("/content/llama.cpp/llama-cli").exists():
        sh("mkdir -p /content/llama.cpp")
        sh(f"curl -fsSL -o /tmp/llama.tar.gz {RELEASE_URL}")
        sh("tar -xzf /tmp/llama.tar.gz -C /content/llama.cpp && rm -f /tmp/llama.tar.gz")

    model_path = pathlib.Path(MODEL_DIR) / GGUF_FILE
    if not model_path.exists():
        sh("uv pip install --system -q 'huggingface_hub[hf_xet]' || pip install -q -U huggingface_hub")
        sh(f"hf download {HF_REPO} {GGUF_FILE} --local-dir {MODEL_DIR}")

    subprocess.run(
        [
            "/content/llama.cpp/llama-cli",
            "--model", str(model_path),
            "--n-gpu-layers", "99",
            "--ctx-size", "16384",
            "--temp", "1.0",
            "--top-p", "1.0",
            "--top-k", "0",
            "--min-p", "0.0",
            "-no-cnv",
            "-p", prompt,
            "-n", "512",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
