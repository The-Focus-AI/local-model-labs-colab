#!/usr/bin/env python3
"""Generate GitHub-safe SVG benchmark charts and Markdown summary tables
for local-model-labs-colab directly from results/*.json(l) and ceilings/*.json.

Matches the visual style of sibling labs (local-model-labs-m4-max and local-model-labs-thor).
Standard library only.

Usage:
  python3 scripts/render-report.py [--out-dir docs/charts] [--stdout-table]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from xml.sax.saxutils import escape

BASE_DIR = Path(__file__).resolve().parent.parent
GATE_ORDER = ("load", "chat", "reasoning", "tools", "context", "speed", "vision")

GPU_COLORS = {
    "T4": ("#0284c7", "#7dd3fc"),    # sky blue
    "L4": ("#16a34a", "#86efac"),    # emerald green
    "A100": ("#9333ea", "#d8b4fe"),  # purple
    "G4": ("#2563eb", "#93c5fd"),    # royal blue
}


def decode_ceiling_4k(ceiling_path: Path) -> float | None:
    if not ceiling_path.is_file():
        return None
    m = json.loads(ceiling_path.read_text(encoding="utf-8"))
    bw = float(m.get("bandwidth_gbs", 0.0))
    if bw <= 0:
        return None
    union = (m["top_k"] / m["n_experts"]) if m.get("experts_gb") and m.get("n_experts") else 0.0
    bytes_gb = (
        float(m.get("dense_gb", 0.0))
        + float(m.get("lm_head_gb", 0.0))
        + float(m.get("experts_gb", 0.0)) * union
        + float(m.get("kv_bytes_per_token", 0.0)) * 4096 / 1e9
    )
    return bw / bytes_gb if bytes_gb > 0 else None


def load_records(root: Path) -> list[dict]:
    l4_ledger_rows = [
        json.loads(line)
        for line in (root / "results/inkling-opt-l4/ledger.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_name = {r["name"]: r for r in l4_ledger_rows}

    qwen4_t4 = json.loads((root / "results/qwen4-t4/benchmark.json").read_text(encoding="utf-8"))
    inkling_small_a100 = json.loads((root / "results/inkling-small-a100/benchmark.json").read_text(encoding="utf-8"))

    l4_ceil = decode_ceiling_4k(root / "ceilings/inkling-l4-q4.json")
    t4_qwen_ceil = decode_ceiling_4k(root / "ceilings/qwen4-t4-iq2xs.json")

    r_mm = by_name["cand-nodspark-f16kv"]
    r_code = by_name["cand-coding-64k-f16"]
    r_base = by_name["ctl-base-2"]
    r_needle = by_name["cand-nodspark-f16kv-ub2048-needle32k"]

    q_code = qwen4_t4["runs"]["non_thinking_code"]
    q_think = qwen4_t4["runs"]["thinking_code_low"]
    q_pre8k = qwen4_t4["runs"]["prefill_8k"]
    q_vram_gib = round(qwen4_t4["hardware"]["vram_used_mib"] / 1024.0, 2)

    s_warm = inkling_small_a100["runs"]["warm_coding"]
    s_vram_gib = round(inkling_small_a100["hardware"]["vram_used_mib"] / 1024.0, 2)

    records = [
        {
            "slug": "qwen4-35b-t4",
            "gpu": "T4",
            "cu_hr": 1.15,
            "status": "qualified",
            "engine_label": "llama.cpp b12966 (T4 · MTP n=2)",
            "thinking": f"off ({q_think['predicted_per_second']:.1f} think)",
            "c1_decode": float(q_code["predicted_per_second"]),
            "alt_decode": float(q_think["predicted_per_second"]),
            "alt_label": "thinking low",
            "prefill_short": float(q_pre8k["prompt_per_second"]),
            "prefill_short_label": "8K",
            "prefill_long": None,
            "long_tokens": 7955,
            "long_decode": float(q_pre8k["predicted_per_second"]),
            "long_retrieval": "8K ctx",
            "peak_vram": q_vram_gib,
            "ceiling_4k": t4_qwen_ceil,
            "plan_link": "results/qwen4-t4/benchmark.json",
            "gates": {
                "load": "pass",
                "chat": "pass",
                "reasoning": "pass",
                "tools": "pass",
                "context": "pass",
                "speed": "pass",
                "vision": "na",
            },
        },
        {
            "slug": "inkling-2-mini-l4",
            "gpu": "L4",
            "cu_hr": 2.33,
            "status": "qualified",
            "engine_label": "llama.cpp b12649 (L4 · F16 KV)",
            "thinking": "thinking on",
            "c1_decode": float(r_mm["c1_decode"]),
            "alt_decode": None,
            "alt_label": None,
            "prefill_short": float(r_mm["prefill_4096"]),
            "prefill_short_label": "4K",
            "prefill_long": float(r_mm["prefill_16384"]),
            "long_tokens": int(r_needle["long"]["prompt_tokens"]),
            "long_decode": float(r_needle["long"]["decode"]),
            "long_retrieval": r_needle["long"]["retrieval"],
            "peak_vram": float(r_mm["mem_peak_gib"]),
            "ceiling_4k": l4_ceil,
            "plan_link": "results/inkling-opt-l4/PLAN.md",
            "gates": {
                "load": "pass",
                "chat": "pass",
                "reasoning": "pass",
                "tools": "pass",
                "context": "pass",
                "speed": "pass",
                "vision": "pass",
            },
        },
        {
            "slug": "inkling-2-mini-l4-coding",
            "gpu": "L4",
            "cu_hr": 2.33,
            "status": "qualified",
            "engine_label": "llama.cpp b12649 (L4 · 64K F16)",
            "thinking": "thinking on",
            "c1_decode": float(r_code["c1_decode"]),
            "alt_decode": None,
            "alt_label": None,
            "prefill_short": float(r_code["prefill_4096"]),
            "prefill_short_label": "4K",
            "prefill_long": float(r_code["prefill_16384"]),
            "long_tokens": int(r_needle["long"]["prompt_tokens"]),
            "long_decode": float(r_needle["long"]["decode"]),
            "long_retrieval": "3/3",
            "peak_vram": float(r_code["mem_peak_gib"]),
            "ceiling_4k": l4_ceil,
            "plan_link": "results/inkling-opt-l4/PLAN.md",
            "gates": {
                "load": "pass",
                "chat": "pass",
                "reasoning": "pass",
                "tools": "pass",
                "context": "pass",
                "speed": "pass",
                "vision": "na",
            },
        },
        {
            "slug": "inkling-2-mini-l4-dspark-base",
            "gpu": "L4",
            "cu_hr": 2.33,
            "status": "baselined",
            "engine_label": "llama.cpp b12649 (L4 · DSpark n=2)",
            "thinking": "thinking on",
            "c1_decode": float(r_base["c1_decode"]),
            "alt_decode": None,
            "alt_label": None,
            "prefill_short": float(r_base["prefill_4096"]),
            "prefill_short_label": "4K",
            "prefill_long": float(r_base["prefill_16384"]),
            "long_tokens": None,
            "long_decode": None,
            "long_retrieval": None,
            "peak_vram": float(r_base["mem_peak_gib"]),
            "ceiling_4k": l4_ceil,
            "plan_link": "results/inkling-opt-l4/PLAN.md",
            "gates": {
                "load": "pass",
                "chat": "pass",
                "reasoning": "pass",
                "tools": "pass",
                "context": "missing",
                "speed": "pass",
                "vision": "pass",
            },
        },
        {
            "slug": "inkling-2-small-a100-mmap",
            "gpu": "A100",
            "cu_hr": 5.36,
            "status": "gated",
            "engine_label": "llama.cpp b12649 (A100 · 594B mmap)",
            "thinking": "reasoning low",
            "c1_decode": float(s_warm["predicted_per_second"]),
            "alt_decode": float(s_warm["peak_3s_predicted_per_second"]),
            "alt_label": "peak 3s",
            "prefill_short": None,
            "prefill_short_label": "—",
            "prefill_long": None,
            "long_tokens": None,
            "long_decode": None,
            "long_retrieval": None,
            "peak_vram": s_vram_gib,
            "ceiling_4k": None,
            "plan_link": "results/inkling-small-a100/benchmark.json",
            "gates": {
                "load": "pass",
                "chat": "pass",
                "reasoning": "pass",
                "tools": "missing",
                "context": "missing",
                "speed": "fail",
                "vision": "pass",
            },
        },
    ]
    records.sort(key=lambda r: r["c1_decode"], reverse=True)
    return records


def svg_header(width: int, height: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">',
        "<style>",
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; }',
        "  .title { font-size: 18px; font-weight: 700; fill: #0f172a; }",
        "  .sub { font-size: 12px; fill: #475569; }",
        "  .label { font-size: 12.5px; font-weight: 600; fill: #0f172a; }",
        "  .meta { font-size: 10.5px; fill: #64748b; }",
        "  .val { font-size: 11.5px; font-weight: 600; fill: #0f172a; }",
        "  .axis { font-size: 11px; fill: #64748b; }",
        "  .grid { stroke: #e2e8f0; stroke-width: 1; }",
        "  .hdr { font-size: 11px; font-weight: 700; fill: #334155; text-anchor: middle; }",
        "  .badge { font-size: 10px; font-weight: 700; text-anchor: middle; dominant-baseline: central; }",
        "</style>",
        f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="12" fill="#ffffff" stroke="#e2e8f0"/>',
        f'<text x="28" y="34" class="title">{escape(title)}</text>',
        f'<text x="28" y="54" class="sub">{escape(subtitle)}</text>',
    ]


def nice_step(max_val: float, target_ticks: int = 5) -> float:
    raw = max(max_val, 1.0) / target_ticks
    mag = 10 ** math.floor(math.log10(raw))
    for mult in (1, 2, 2.5, 5, 10):
        if mult * mag >= raw:
            return mult * mag
    return 10 * mag


def render_decode_chart(records: list[dict]) -> str:
    w = 920
    left, right = 258, 95
    plot_w = w - left - right
    row_h = 56
    top = 94
    bottom = 52
    h = top + row_h * len(records) + bottom

    # Cap axis at 65 tok/s so measured decode bars (0.7 - 40.2) and L4 ceiling (58.3) read clearly
    x_max = 65.0
    step = 10.0

    lines = svg_header(
        w,
        h,
        "Decode Speed Across Colab GPUs: Short vs. Long Context (tok/s)",
        "Higher is better. Solid bar = short decode (c1); light bar = long-context decode; dashed tick = L4 4K no-draft bandwidth ceiling (58.3 tok/s).",
    )

    lx = 28
    for gpu, label in (("T4", "T4 (1.15 CU/hr)"), ("L4", "L4 (2.33 CU/hr)"), ("A100", "A100 40GB (5.36 CU/hr)")):
        c, _ = GPU_COLORS[gpu]
        lines.append(f'<rect x="{lx}" y="68" width="12" height="10" rx="2" fill="{c}"/>')
        lines.append(f'<text x="{lx + 17}" y="77" class="meta">{escape(label)}</text>')
        lx += 148 if gpu != "A100" else 175
    lines.append(f'<line x1="{lx + 8}" y1="67" x2="{lx + 8}" y2="79" stroke="#0f172a" stroke-width="2" stroke-dasharray="2,2"/>')
    lines.append(f'<text x="{lx + 15}" y="77" class="meta">L4 4K ceiling (58.3)</text>')

    tick = 0.0
    while tick <= x_max + 1e-6:
        x = left + (tick / x_max) * plot_w
        lines.append(f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{h - bottom}" class="grid"/>')
        lines.append(f'<text x="{x:.1f}" y="{h - bottom + 18}" text-anchor="middle" class="axis">{int(tick)}</text>')
        tick += step
    lines.append(f'<text x="{left + plot_w / 2:.1f}" y="{h - 12}" text-anchor="middle" class="axis">Tokens / second (tok/s)</text>')

    for i, r in enumerate(records):
        y = top + i * row_h
        color, long_color = GPU_COLORS.get(r["gpu"], ("#475569", "#cbd5e1"))

        lines.append(f'<text x="{left - 12}" y="{y + 16}" text-anchor="end" class="label">{escape(r["slug"])}</text>')
        sub_meta = f"{r['engine_label']} · {r['cu_hr']:.2f} CU/hr"
        lines.append(f'<text x="{left - 12}" y="{y + 32}" text-anchor="end" class="meta">{escape(sub_meta)}</text>')

        bw = max(3.0, (min(r["c1_decode"], x_max) / x_max) * plot_w)
        lines.append(f'<rect x="{left}" y="{y + 5}" width="{bw:.1f}" height="15" rx="3" fill="{color}"/>')

        if r["alt_decode"] and r["slug"] == "qwen4-35b-t4":
            lines.append(
                f'<text x="{left + bw + 6:.1f}" y="{y + 16}" class="val">{r["c1_decode"]:.1f} (code) / {r["alt_decode"]:.1f} ({escape(r["alt_label"] or "")})</text>'
            )
        elif r["alt_decode"] and r["slug"] == "inkling-2-small-a100-mmap":
            lines.append(
                f'<text x="{left + bw + 6:.1f}" y="{y + 16}" class="val">{r["c1_decode"]:.2f} avg ({r["alt_decode"]:.2f} peak 3s · SSD spillover)</text>'
            )
        else:
            lines.append(f'<text x="{left + bw + 6:.1f}" y="{y + 16}" class="val">{r["c1_decode"]:.2f}</text>')

        if r["long_decode"]:
            lw = (min(r["long_decode"], x_max) / x_max) * plot_w
            ctx_k = f"{r['long_tokens'] / 1000:.1f}K" if r["long_tokens"] else "long"
            lines.append(f'<rect x="{left}" y="{y + 24}" width="{lw:.1f}" height="13" rx="3" fill="{long_color}"/>')
            lines.append(
                f'<text x="{left + lw + 6:.1f}" y="{y + 34}" class="meta">{r["long_decode"]:.1f} @ {ctx_k} ({escape(r["long_retrieval"] or "")})</text>'
            )

        if r["ceiling_4k"] and r["ceiling_4k"] <= x_max:
            cx = left + (r["ceiling_4k"] / x_max) * plot_w
            lines.append(
                f'<line x1="{cx:.1f}" y1="{y + 3}" x2="{cx:.1f}" y2="{y + 22}" stroke="#0f172a" stroke-width="2" stroke-dasharray="2,2"/>'
            )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def render_prefill_chart(records: list[dict]) -> str:
    rows = [r for r in records if r["prefill_short"] is not None]
    rows.sort(key=lambda r: r["prefill_short"] or 0.0, reverse=True)

    w = 920
    left, right = 258, 80
    plot_w = w - left - right
    row_h = 54
    top = 92
    bottom = 52
    h = top + row_h * len(rows) + bottom

    max_v = max([r["prefill_short"] or 0.0 for r in rows] + [r["prefill_long"] or 0.0 for r in rows])
    step = nice_step(max_v * 1.08, 5)
    x_max = math.ceil((max_v * 1.08) / step) * step

    lines = svg_header(
        w,
        h,
        "Prompt Prefill Throughput: Cold 4K–8K vs. 16K Prompts (tok/s)",
        "Higher is better. Measured with unique non-cached prompts. Flash Attention (-fa on) + F16 KV lifted L4 16K prefill to 893 tok/s.",
    )

    lx = w - 265
    lines += [
        f'<rect x="{lx}" y="68" width="12" height="10" rx="2" fill="#0284c7"/>',
        f'<text x="{lx + 17}" y="77" class="meta">4K / 8K prompt</text>',
        f'<rect x="{lx + 118}" y="68" width="12" height="10" rx="2" fill="#7dd3fc"/>',
        f'<text x="{lx + 135}" y="77" class="meta">16K prompt</text>',
    ]

    tick = 0.0
    while tick <= x_max + 1e-6:
        x = left + (tick / x_max) * plot_w
        lines.append(f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{h - bottom}" class="grid"/>')
        lines.append(f'<text x="{x:.1f}" y="{h - bottom + 18}" text-anchor="middle" class="axis">{int(tick)}</text>')
        tick += step
    lines.append(f'<text x="{left + plot_w / 2:.1f}" y="{h - 12}" text-anchor="middle" class="axis">Prefill speed (tok/s)</text>')

    for i, r in enumerate(rows):
        y = top + i * row_h
        lines.append(f'<text x="{left - 12}" y="{y + 16}" text-anchor="end" class="label">{escape(r["slug"])}</text>')
        lines.append(f'<text x="{left - 12}" y="{y + 32}" text-anchor="end" class="meta">{escape(r["engine_label"])}</text>')

        if r["prefill_short"] is not None:
            bw4 = (r["prefill_short"] / x_max) * plot_w
            lines.append(f'<rect x="{left}" y="{y + 5}" width="{bw4:.1f}" height="15" rx="3" fill="#0284c7"/>')
            lines.append(
                f'<text x="{left + bw4 + 6:.1f}" y="{y + 16}" class="val">{r["prefill_short"]:.0f} ({r["prefill_short_label"]})</text>'
            )
        if r["prefill_long"] is not None:
            bw16 = (r["prefill_long"] / x_max) * plot_w
            lines.append(f'<rect x="{left}" y="{y + 24}" width="{bw16:.1f}" height="13" rx="3" fill="#7dd3fc"/>')
            lines.append(f'<text x="{left + bw16 + 6:.1f}" y="{y + 34}" class="meta">{r["prefill_long"]:.0f} (16K)</text>')

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def render_speed_vs_memory(records: list[dict]) -> str:
    w, h = 920, 440
    left, right, top, bottom = 76, 36, 94, 62
    plot_w = w - left - right
    plot_h = h - top - bottom

    x_min, x_max = 10.0, 42.0
    y_max, y_step = 50.0, 10.0

    def px(vram: float) -> float:
        return left + ((vram - x_min) / (x_max - x_min)) * plot_w

    def py(spd: float) -> float:
        return top + plot_h - (spd / y_max) * plot_h

    lines = svg_header(
        w,
        h,
        "Decode Speed vs. Peak GPU VRAM & Tier Ceiling",
        "Top-left is ideal (higher tok/s, smaller VRAM, cheaper GPU). qwen4-35b-t4 delivers 35.0 tok/s per CU/hr inside T4's 15 GiB cap.",
    )

    lx = 28
    for gpu, label in (("T4", "T4 (15 GiB · 1.15 CU/hr)"), ("L4", "L4 (22 GiB · 2.33 CU/hr)"), ("A100", "A100 (40 GiB · 5.36 CU/hr)")):
        c, _ = GPU_COLORS[gpu]
        lines.append(f'<circle cx="{lx + 5}" cy="74" r="5" fill="{c}"/>')
        lines.append(f'<text x="{lx + 15}" y="78" class="meta">{escape(label)}</text>')
        lx += 195

    yv = 0.0
    while yv <= y_max + 1e-6:
        y = py(yv)
        lines.append(f'<line x1="{left}" y1="{y:.1f}" x2="{w - right}" y2="{y:.1f}" class="grid"/>')
        lines.append(f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" class="axis">{int(yv)}</text>')
        yv += y_step
    lines.append(
        f'<text x="20" y="{top + plot_h / 2:.1f}" transform="rotate(-90 20 {top + plot_h / 2:.1f})" text-anchor="middle" class="axis">Short decode (tok/s)</text>'
    )

    xv = x_min
    while xv <= x_max + 1e-6:
        x = px(xv)
        lines.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + plot_h}" class="grid"/>')
        lines.append(f'<text x="{x:.1f}" y="{top + plot_h + 18}" text-anchor="middle" class="axis">{int(xv)} GiB</text>')
        xv += 4.0
    lines.append(f'<text x="{left + plot_w / 2:.1f}" y="{h - 14}" text-anchor="middle" class="axis">Peak GPU VRAM Footprint (GiB)</text>')

    # GPU VRAM tier boundary lines (labels placed near bottom of plot in open space)
    for cap_gib, cap_label, cap_col in ((15.0, "T4 15 GiB", "#0284c7"), (22.03, "L4 22.0 GiB", "#16a34a"), (40.0, "A100 40 GiB", "#9333ea")):
        cx = px(cap_gib)
        lines.append(
            f'<line x1="{cx:.1f}" y1="{top}" x2="{cx:.1f}" y2="{top + plot_h}" stroke="{cap_col}" stroke-width="1.5" stroke-dasharray="5,4" opacity="0.65"/>'
        )
        lines.append(
            f'<text x="{cx - 5:.1f}" y="{top + plot_h - 8:.1f}" text-anchor="end" font-size="10.5" font-weight="700" fill="{cap_col}">{escape(cap_label)}</text>'
        )

    # Custom deterministic label offsets for crisp readability on the clustered L4 points
    manual_offsets = {
        "qwen4-35b-t4": (-14, 58, "start"),
        "inkling-2-mini-l4": (-8, -32, "end"),
        "inkling-2-mini-l4-coding": (14, -14, "start"),
        "inkling-2-mini-l4-dspark-base": (14, 16, "start"),
        "inkling-2-small-a100-mmap": (-14, -18, "end"),
    }

    for r in records:
        x = px(r["peak_vram"])
        y = py(r["c1_decode"])
        color, _ = GPU_COLORS.get(r["gpu"], ("#475569", "#cbd5e1"))
        dx, dy, anchor = manual_offsets.get(r["slug"], (11, -6, "start"))
        lines.append(
            f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{x + (dx * 0.75):.1f}" y2="{y + (dy * 0.55):.1f}" stroke="#cbd5e1" stroke-width="1.2"/>'
        )
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{color}" stroke="#ffffff" stroke-width="2"/>')
        eff = r["c1_decode"] / r["cu_hr"]
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}" class="label">{escape(r["slug"])}</text>')
        lines.append(
            f'<text x="{x + dx:.1f}" y="{y + dy + 13:.1f}" text-anchor="{anchor}" class="meta">{r["c1_decode"]:.1f} tok/s · {r["peak_vram"]:.1f} GiB ({eff:.1f} tok/s per CU/hr)</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def render_gates_matrix(records: list[dict]) -> str:
    w = 920
    col_model = 264
    col_status = 86
    gate_w = (w - col_model - col_status - 24) / len(GATE_ORDER)
    row_h = 48
    top = 104
    bottom = 38
    h = top + row_h * len(records) + bottom

    badge_styles = {
        "pass": ("#dcfce7", "#166534", "PASS"),
        "fail": ("#fee2e2", "#991b1b", "SLOW"),
        "na": ("#f1f5f9", "#475569", "N/A"),
        "missing": ("#f8fafc", "#94a3b8", "—"),
    }
    status_styles = {
        "qualified": ("#dbeafe", "#1e40af", "qualified"),
        "tuned": ("#e0e7ff", "#3730a3", "tuned"),
        "baselined": ("#f1f5f9", "#334155", "baselined"),
        "gated": ("#fef9c3", "#854d0e", "spillover"),
    }

    lines = svg_header(
        w,
        h,
        "Capability Gate Scorecard Across Measured Colab Setups",
        "PASS = verified live on Colab VM; N/A = text-only preset (mmproj omitted); SLOW = <15 tok/s due to 594B SSD mmap spillover on 40 GB A100.",
    )

    lx = 28
    for key, label in (("pass", "PASS"), ("fail", "SLOW (<15 tok/s)"), ("na", "N/A (text-only)"), ("missing", "Not run")):
        bg, fg, _ = badge_styles[key]
        lines.append(f'<rect x="{lx}" y="66" width="14" height="12" rx="3" fill="{bg}"/>')
        lines.append(f'<text x="{lx + 19}" y="76" class="meta">{escape(label)}</text>')
        lx += 138 if key in ("fail", "na") else 90

    hy = top - 10
    lines.append(f'<text x="28" y="{hy}" class="hdr" style="text-anchor:start">Preset</text>')
    lines.append(f'<text x="{col_model + col_status / 2:.1f}" y="{hy}" class="hdr">Stage</text>')
    for j, g in enumerate(GATE_ORDER):
        gx = col_model + col_status + (j + 0.5) * gate_w
        lines.append(f'<text x="{gx:.1f}" y="{hy}" class="hdr">{g.title()}</text>')
    lines.append(f'<line x1="20" y1="{top - 2}" x2="{w - 20}" y2="{top - 2}" stroke="#cbd5e1" stroke-width="1"/>')

    for i, r in enumerate(records):
        y = top + i * row_h
        if i % 2 == 1:
            lines.append(f'<rect x="20" y="{y}" width="{w - 40}" height="{row_h}" fill="#f8fafc"/>')
        lines.append(f'<text x="28" y="{y + 19}" class="label">{escape(r["slug"])}</text>')
        lines.append(f'<text x="28" y="{y + 34}" class="meta">{escape(r["engine_label"])}</text>')

        s_bg, s_fg, s_txt = status_styles.get(r["status"], ("#f1f5f9", "#475569", r["status"]))
        sx = col_model + col_status / 2
        lines.append(f'<rect x="{sx - 36:.1f}" y="{y + 13}" width="72" height="22" rx="6" fill="{s_bg}"/>')
        lines.append(f'<text x="{sx:.1f}" y="{y + 24}" class="badge" fill="{s_fg}">{escape(s_txt)}</text>')

        for j, g in enumerate(GATE_ORDER):
            state = r["gates"].get(g, "missing")
            bg, fg, txt = badge_styles[state]
            gx = col_model + col_status + (j + 0.5) * gate_w
            lines.append(f'<rect x="{gx - 27:.1f}" y="{y + 13}" width="54" height="22" rx="6" fill="{bg}"/>')
            lines.append(f'<text x="{gx:.1f}" y="{y + 24}" class="badge" fill="{fg}">{escape(txt)}</text>')

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def render_l4_hillclimb(root: Path) -> str:
    summary = json.loads((root / "results/inkling-opt-l4/hillclimb_summary.json").read_text(encoding="utf-8"))
    # Filter to main single-session sequence (exclude needle-only run at end if separate)
    runs = [r for r in summary if not r["name"].endswith("-needle32k")]

    w = 920
    left, right = 250, 158
    plot_w = w - left - right
    row_h = 40
    top = 96
    bottom = 50
    h = top + row_h * len(runs) + bottom

    x_min, x_max = 30.0, 48.0

    def px(val: float) -> float:
        return left + ((val - x_min) / (x_max - x_min)) * plot_w

    lines = svg_header(
        w,
        h,
        "Inkling 2 Mini on Colab L4: Single-Session Hill-Climb (12 Interleaved Runs)",
        "6-rep median c1 decode (dot/bar) + min–max whiskers. Disabling DSpark + F16 KV + Flash-Attn gained +11.5% speed, -0.87 GiB VRAM, and 12x tighter variance.",
    )

    lx = 28
    for col, lbl in (("#64748b", "Interleaved control (ctl)"), ("#16a34a", "Accepted / Winner"), ("#f59e0b", "Rejected (prefill/VRAM)"), ("#dc2626", "CUDA OOM")):
        lines.append(f'<rect x="{lx}" y="68" width="12" height="10" rx="2" fill="{col}"/>')
        lines.append(f'<text x="{lx + 17}" y="77" class="meta">{escape(lbl)}</text>')
        lx += 185 if "Interleaved" in lbl or "Rejected" in lbl else 148

    tick = 30.0
    while tick <= x_max + 1e-6:
        x = px(tick)
        lines.append(f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{h - bottom}" class="grid"/>')
        lines.append(f'<text x="{x:.1f}" y="{h - bottom + 18}" text-anchor="middle" class="axis">{int(tick)}</text>')
        tick += 2.0
    lines.append(f'<text x="{left + plot_w / 2:.1f}" y="{h - 12}" text-anchor="middle" class="axis">c1 Decode Speed (tok/s, zoom 30–48)</text>')

    verdicts = {
        "ctl-base-1": ("ctl", "#64748b"),
        "cand-fa-ub2048": ("oom", "#dc2626"),
        "ctl-base-2": ("ctl", "#64748b"),
        "cand-f16kv": ("oom", "#dc2626"),
        "cand-fa-only": ("accept", "#22c55e"),
        "cand-ub1024": ("reject", "#f59e0b"),
        "cand-f16kv-clean": ("accept", "#22c55e"),
        "cand-dspark-off": ("accept", "#16a34a"),
        "cand-nodspark-f16kv": ("winner", "#15803d"),
        "cand-nodspark-f16kv-ub2048": ("reject", "#f59e0b"),
        "cand-coding-64k-f16": ("winner", "#15803d"),
        "ctl-base-3": ("ctl", "#64748b"),
    }

    for i, r in enumerate(runs):
        y = top + i * row_h
        name = r["name"]
        kind, col = verdicts.get(name, ("ctl", "#64748b"))
        if kind == "winner":
            lines.append(f'<rect x="20" y="{y}" width="{w - 40}" height="{row_h - 4}" rx="4" fill="#f0fdf4"/>')

        lines.append(f'<text x="{left - 12}" y="{y + 18}" text-anchor="end" class="label">{escape(name)}</text>')
        p = r.get("params", {})
        p_txt = f"{p.get('kv_type','q8')} · dspark={p.get('dspark_n',2)} · fa={'on' if p.get('flash_attn') else 'off'} · ctx={int(p.get('ctx',32768))//1024}K"
        lines.append(f'<text x="{left - 12}" y="{y + 31}" text-anchor="end" class="meta">{escape(p_txt)}</text>')

        if not r.get("ok"):
            lines.append(f'<rect x="{left + 8}" y="{y + 8}" width="250" height="20" rx="5" fill="#fee2e2"/>')
            lines.append(
                f'<text x="{left + 133}" y="{y + 18}" class="badge" fill="#991b1b">CUDA OOM (MTP buffer 3.15 GiB &gt; 22.0 GiB L4)</text>'
            )
            continue

        med = float(r["c1_decode"])
        samples = [float(v) for v in r.get("c1_all", [med])]
        lo, hi = min(samples), max(samples)

        bw = max(2.0, px(med) - left)
        lines.append(f'<rect x="{left}" y="{y + 9}" width="{bw:.1f}" height="16" rx="3" fill="{col}" opacity="0.88"/>')

        # Min-max whisker across 6 reps
        x_lo, x_hi = px(max(x_min, lo)), px(min(x_max, hi))
        ym = y + 17
        lines.append(f'<line x1="{x_lo:.1f}" y1="{ym}" x2="{x_hi:.1f}" y2="{ym}" stroke="#0f172a" stroke-width="1.6"/>')
        lines.append(f'<line x1="{x_lo:.1f}" y1="{ym - 4}" x2="{x_lo:.1f}" y2="{ym + 4}" stroke="#0f172a" stroke-width="1.6"/>')
        lines.append(f'<line x1="{x_hi:.1f}" y1="{ym - 4}" x2="{x_hi:.1f}" y2="{ym + 4}" stroke="#0f172a" stroke-width="1.6"/>')
        lines.append(f'<circle cx="{px(med):.1f}" cy="{ym}" r="3.5" fill="#0f172a"/>')

        tag = " ★" if kind == "winner" else ""
        lines.append(
            f'<text x="{x_hi + 8:.1f}" y="{y + 21}" class="val">{med:.2f} tok/s · {r["mem_peak_gib"]:.2f} GiB{tag}</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def print_stdout_table(records: list[dict]) -> None:
    print("| Preset | GPU & Engine | Status | Decode (tok/s) | Prefill (short / 16K) | Long Retrieval | Peak VRAM |")
    print("|---|---|---|---:|---:|---|---:|")
    for r in records:
        dec = f"**{r['c1_decode']:.1f}**"
        if r["slug"] == "qwen4-35b-t4" and r["alt_decode"]:
            dec = f"**{r['c1_decode']:.1f}** / {r['alt_decode']:.1f}*"
        elif r["slug"] == "inkling-2-small-a100-mmap" and r["alt_decode"]:
            dec = f"**{r['c1_decode']:.2f}** ({r['alt_decode']:.2f} pk)"
        if r["prefill_short"] and r["prefill_long"]:
            pre = f"{r['prefill_short']:.0f} / {r['prefill_long']:.0f}"
        elif r["prefill_short"]:
            pre = f"{r['prefill_short']:.0f} ({r['prefill_short_label']})"
        else:
            pre = "—"
        lng = (
            f"{r['long_retrieval']} @ {r['long_tokens'] / 1000:.1f}K (`{r['long_decode']:.1f}` tok/s)"
            if r["long_tokens"] and r["long_decode"]
            else "—"
        )
        print(
            f"| [{r['slug']}]({r['plan_link']}) | `{r['engine_label']}` | {r['status']} | {dec} | {pre} | {lng} | {r['peak_vram']:.2f} GiB |"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Render SVG benchmark charts for local-model-labs-colab.")
    parser.add_argument("--out-dir", default="docs/charts", help="Output directory relative to repo root")
    parser.add_argument("--stdout-table", action="store_true", help="Print Markdown summary table")
    args = parser.parse_args()

    records = load_records(BASE_DIR)
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = BASE_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    charts = {
        "decode-speed.svg": render_decode_chart(records),
        "prefill-speed.svg": render_prefill_chart(records),
        "speed-vs-memory.svg": render_speed_vs_memory(records),
        "gates-matrix.svg": render_gates_matrix(records),
        "l4-hillclimb.svg": render_l4_hillclimb(BASE_DIR),
    }
    for fname, svg in charts.items():
        dest = out_dir / fname
        dest.write_text(svg, encoding="utf-8")
        print(f"wrote {dest.relative_to(BASE_DIR)} ({len(svg)} B)")

    if args.stdout_table:
        print()
        print_stdout_table(records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
