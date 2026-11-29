#!/usr/bin/env python3
"""Smoke test verifying OpenAI-compatible chat + tool-calling round-trip for coding agents.

Runs either locally (against an SSH-tunneled http://127.0.0.1:8080/v1) or inside the Colab VM.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8090"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "inkling-2-mini-l4"


def post_chat(payload: dict) -> dict:
    req = urllib.request.Request(
        f"{BASE_URL.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode())
    data["_elapsed_s"] = round(time.perf_counter() - t0, 2)
    return data


def main() -> None:
    print(f"=== 1. Checking /v1/models on {BASE_URL} ===")
    with urllib.request.urlopen(f"{BASE_URL.rstrip('/')}/v1/models", timeout=10) as r:
        models = json.loads(r.read().decode())
    print("Models:", [m.get("id") for m in models.get("data", [])])

    print("\n=== 2. Coding generation test ===")
    res = post_chat(
        {
            "model": MODEL,
            "messages": [
                {"role": "user", "content": "Write a 10-line Python function `is_prime(n: int) -> bool` with docstring. Code only."}
            ],
            "max_tokens": 256,
            "temperature": 1.0,
            "top_p": 1.0,
        }
    )
    usage = res.get("usage", {})
    msg = res["choices"][0]["message"]
    print(f"Elapsed: {res['_elapsed_s']}s | Usage: {usage}")
    print("Content:\n", (msg.get("content") or "")[:400])

    print("\n=== 3. Coding-agent tool-calling round-trip test ===")
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from the local repository.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string", "description": "Relative file path"}},
                    "required": ["path"],
                },
            },
        }
    ]
    res2 = post_chat(
        {
            "model": MODEL,
            "messages": [
                {"role": "user", "content": "Inspect `src/app.py` using the read_file tool before answering."}
            ],
            "tools": tools,
            "tool_choice": "auto",
            "max_tokens": 256,
            "temperature": 1.0,
            "top_p": 1.0,
        }
    )
    msg2 = res2["choices"][0]["message"]
    print(f"Elapsed: {res2['_elapsed_s']}s | Finish: {res2['choices'][0].get('finish_reason')}")
    print("Tool calls:", json.dumps(msg2.get("tool_calls"), indent=2))
    if not msg2.get("tool_calls"):
        print("Content fallback:", (msg2.get("content") or "")[:300])


if __name__ == "__main__":
    main()
