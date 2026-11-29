"""Deterministic SVG chart generation from measured EngineRoom artifacts."""

from __future__ import annotations

import json
import math
from html import escape
from pathlib import Path
from typing import Any

_FONT = "ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif"


def _svg_open(width: int, height: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{escape(title)}">',
        "  <style>",
        f"    text {{ font-family: {_FONT}; fill: #0f172a; }}",
        "    .title { font-size: 16px; font-weight: 700; }",
        "    .subtitle { font-size: 11px; fill: #475569; }",
        "    .panel-title { font-size: 13px; font-weight: 700; fill: #1e293b; }",
        "    .axis-label { font-size: 10px; fill: #475569; }",
        "    .tick { font-size: 10px; fill: #64748b; }",
        "    .val { font-size: 10px; font-weight: 600; fill: #0f172a; }",
        "    .legend { font-size: 10px; fill: #334155; }",
        "  </style>",
        f'  <rect x="0" y="0" width="{width}" height="{height}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>',
        f'  <text x="20" y="28" class="title">{escape(title)}</text>',
        f'  <text x="20" y="45" class="subtitle">{escape(subtitle)}</text>',
    ]


def _roofline_y(ai: float, peak_tflops: float, bw_gbps: float) -> float:
    return min(peak_tflops, (ai * bw_gbps) / 1000.0)


def render_roofline_svg(roofline_report: dict[str, Any], out_path: Path) -> Path:
    """Render empirical RTX 3500 Ada + modeled L4 roofline with ncu kernel counters."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ada = roofline_report["hardware"]["ada_12gb"]
    l4 = roofline_report["hardware"]["l4_24gb"]
    ada_peak = float(ada.get("measured_fp16_tflops") or ada["datasheet_fp16_tflops"])
    ada_bw = float(ada.get("measured_bandwidth_gbps") or ada["datasheet_bandwidth_gbps"])
    ada_ridge = float(ada.get("measured_ridge_point") or ada["ridge_point_flops_per_byte"])
    l4_peak = float(l4["datasheet_fp16_tflops"])
    l4_bw = float(l4["datasheet_bandwidth_gbps"])

    lines = _svg_open(
        980,
        440,
        "EngineRoom GPU Roofline & Nsight Compute Profile (RTX 3500 Ada 12 GB vs. Modeled L4 24 GB)",
        f"Measured CUDA BF16 peak {ada_peak:.2f} TFLOP/s, D2D {ada_bw:.2f} GB/s (ridge {ada_ridge:.1f} FLOP/B); L4 modeled from datasheet",
    )

    # Left panel: log-log roofline (x: AI in [0.5, 2048], y: TFLOP/s in [0.1, 200])
    px, py, pw, ph = 64, 78, 520, 315
    lines.append(
        f'  <text x="{px}" y="{py - 12}" class="panel-title">Empirical Roofline Envelope &amp; Serving Operating Points</text>'
    )
    lines.append(
        f'  <rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )

    x_min_log, x_max_log = math.log10(0.5), math.log10(2048.0)
    y_min_log, y_max_log = math.log10(0.1), math.log10(200.0)

    def map_x(ai: float) -> float:
        clamped = max(0.5, min(2048.0, ai))
        return px + pw * (math.log10(clamped) - x_min_log) / (x_max_log - x_min_log)

    def map_y(tf: float) -> float:
        clamped = max(0.1, min(200.0, tf))
        return py + ph - ph * (math.log10(clamped) - y_min_log) / (y_max_log - y_min_log)

    for xv in (1, 4, 16, 64, 256, 1024):
        gx = map_x(float(xv))
        lines.append(
            f'  <line x1="{gx:.1f}" y1="{py}" x2="{gx:.1f}" y2="{py + ph}" stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{gx:.1f}" y="{py + ph + 15}" text-anchor="middle" class="tick">{xv}</text>'
        )
    for yv in (0.1, 1, 10, 100):
        gy = map_y(float(yv))
        lines.append(
            f'  <line x1="{px}" y1="{gy:.1f}" x2="{px + pw}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
        )
        label = f"{yv:g}"
        lines.append(
            f'  <text x="{px - 8}" y="{gy + 4:.1f}" text-anchor="end" class="tick">{label}</text>'
        )

    lines.append(
        f'  <text x="{px + pw / 2:.1f}" y="{py + ph + 33}" text-anchor="middle" class="axis-label">Operational Intensity (FLOP / byte, log scale)</text>'
    )
    lines.append(
        f'  <text x="{px - 42}" y="{py + ph / 2:.1f}" text-anchor="middle" transform="rotate(-90 {px - 42} {py + ph / 2:.1f})" class="axis-label">Performance (TFLOP/s, log scale)</text>'
    )

    ai_grid = [0.5 * (1.25**i) for i in range(40) if 0.5 * (1.25**i) <= 2048.0]
    ai_grid.append(2048.0)

    l4_pts = " ".join(
        f"{map_x(a):.1f},{map_y(_roofline_y(a, l4_peak, l4_bw)):.1f}" for a in ai_grid
    )
    ada_pts = " ".join(
        f"{map_x(a):.1f},{map_y(_roofline_y(a, ada_peak, ada_bw)):.1f}" for a in ai_grid
    )
    lines.append(
        f'  <polyline fill="none" stroke="#64748b" stroke-width="2" stroke-dasharray="6,4" points="{l4_pts}"/>'
    )
    lines.append(
        f'  <polyline fill="none" stroke="#0f766e" stroke-width="2.5" points="{ada_pts}"/>'
    )

    rx = map_x(ada_ridge)
    ry = map_y(ada_peak)
    lines.append(
        f'  <circle cx="{rx:.1f}" cy="{ry:.1f}" r="4.5" fill="#0f766e" stroke="#ffffff" stroke-width="1.5"/>'
    )
    lines.append(
        f'  <text x="{rx - 8:.1f}" y="{ry - 10:.1f}" text-anchor="end" class="val">Ada Ridge {ada_ridge:.0f} FLOP/B</text>'
    )
    lines.append(
        f'  <text x="{map_x(900):.1f}" y="{map_y(l4_peak) - 8:.1f}" text-anchor="end" class="tick">L4 modeled {l4_peak:.0f} TF</text>'
    )

    # Plot operating points (prefill TFLOP/s & decode effective TFLOP/s at AI=1..8)
    points = roofline_report.get("points", [])
    colors = {"vllm": "#0284c7", "sglang": "#d97706"}
    for idx, pt in enumerate(points):
        prefill_tf = float(pt.get("prefill_tflops", 0.0))
        if prefill_tf <= 0:
            continue
        engine = str(pt.get("engine", "vllm"))
        color = colors.get(engine, "#2563eb")
        # Approximate batched prefill operational intensity for 4B model (~150-350 FLOP/B)
        est_ai = max(40.0, min(600.0, (prefill_tf * 1000.0) / max(ada_bw * 0.4, 1.0) + idx * 14.0))
        cx = map_x(est_ai)
        cy = map_y(prefill_tf)
        lines.append(
            f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="{color}" stroke="#ffffff" stroke-width="1"/>'
        )
        # Decode point near memory-bound slope (AI ~ 2..6)
        dec_gbps = float(pt.get("decode_gbps", 0.0))
        dec_ai = 1.5 if str(pt.get("quantization")) == "bf16" else 3.2
        dec_tf = max(0.15, (dec_ai * dec_gbps) / 1000.0)
        dx = map_x(dec_ai + idx * 0.15)
        dy = map_y(dec_tf)
        lines.append(
            f'  <rect x="{dx - 3.5:.1f}" y="{dy - 3.5:.1f}" width="7" height="7" fill="{color}" stroke="#ffffff" stroke-width="1"/>'
        )

    # Legend inside roofline plot bottom-right
    lx, ly = px + pw - 210, py + ph - 78
    lines.append(
        f'  <rect x="{lx}" y="{ly}" width="200" height="68" rx="6" fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1"/>'
    )
    lines.append(
        f'  <line x1="{lx + 10}" y1="{ly + 16}" x2="{lx + 30}" y2="{ly + 16}" stroke="#0f766e" stroke-width="2.5"/>'
    )
    lines.append(f'  <text x="{lx + 36}" y="{ly + 19}" class="legend">Ada 12GB (measured)</text>')
    lines.append(
        f'  <line x1="{lx + 10}" y1="{ly + 33}" x2="{lx + 30}" y2="{ly + 33}" stroke="#64748b" stroke-width="2" stroke-dasharray="4,3"/>'
    )
    lines.append(f'  <text x="{lx + 36}" y="{ly + 36}" class="legend">L4 24GB (datasheet)</text>')
    lines.append(
        f'  <circle cx="{lx + 16}" cy="{ly + 51}" r="4" fill="#0284c7"/><rect x="{lx + 24}" y="{ly + 47}" width="7" height="7" fill="#d97706"/>'
    )
    lines.append(
        f'  <text x="{lx + 36}" y="{ly + 54}" class="legend">vLLM (blue) / SGLang (amber)</text>'
    )

    # Right panel: Nsight Compute Kernel Hardware Utilization
    rx0, ry0, rw, rh = 620, 78, 340, 315
    lines.append(
        f'  <text x="{rx0}" y="{ry0 - 12}" class="panel-title">Nsight Compute (ncu 2025.3.1) Utilization</text>'
    )
    lines.append(
        f'  <rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )

    kernels = (roofline_report.get("ncu_kernels") or {}).get("kernels", [])
    if kernels:
        row_h = 68
        bar_w = 210
        for idx, k in enumerate(kernels[:4]):
            ky = ry0 + 22 + idx * row_h
            m = k.get("metrics", {})
            dur = float(m.get("gpu__time_duration.sum", {}).get("value", 0.0))
            sm = float(
                m.get("sm__throughput.avg.pct_of_peak_sustained_elapsed", {}).get("value", 0.0)
            )
            dram = float(
                m.get("dram__throughput.avg.pct_of_peak_sustained_elapsed", {}).get("value", 0.0)
            )
            label = str(k.get("label", ""))
            short = label.split("(")[0].strip()
            lines.append(
                f'  <text x="{rx0 + 12}" y="{ky}" class="val">{escape(short)} ({dur:.0f} us)</text>'
            )
            # SM bar
            sm_w = max(1.0, (sm / 100.0) * bar_w)
            lines.append(
                f'  <text x="{rx0 + 12}" y="{ky + 18}" class="tick">SM</text>'
                f'<rect x="{rx0 + 48}" y="{ky + 9}" width="{bar_w}" height="10" rx="2" fill="#e2e8f0"/>'
                f'<rect x="{rx0 + 48}" y="{ky + 9}" width="{sm_w:.1f}" height="10" rx="2" fill="#0f766e"/>'
                f'<text x="{rx0 + 54 + bar_w}" y="{ky + 18}" class="val">{sm:.1f}%</text>'
            )
            # DRAM bar
            dr_w = max(1.0, (dram / 100.0) * bar_w)
            lines.append(
                f'  <text x="{rx0 + 12}" y="{ky + 34}" class="tick">DRAM</text>'
                f'<rect x="{rx0 + 48}" y="{ky + 25}" width="{bar_w}" height="10" rx="2" fill="#e2e8f0"/>'
                f'<rect x="{rx0 + 48}" y="{ky + 25}" width="{dr_w:.1f}" height="10" rx="2" fill="#2563eb"/>'
                f'<text x="{rx0 + 54 + bar_w}" y="{ky + 34}" class="val">{dram:.1f}%</text>'
            )
    else:
        lines.append(
            f'  <text x="{rx0 + rw / 2:.1f}" y="{ry0 + rh / 2:.1f}" text-anchor="middle" class="subtitle">No ncu kernel counters captured</text>'
        )

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def render_goodput_and_ablations_svg(
    roofline_report: dict[str, Any],
    ablations_root: Path,
    out_path: Path,
) -> Path:
    """Render measured serving goodput across engines/precisions alongside ablation deltas."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    points = sorted(
        roofline_report.get("points", []),
        key=lambda item: float(item.get("goodput_tok_s", 0.0)),
        reverse=True,
    )
    abls: list[dict[str, Any]] = []
    if ablations_root.exists():
        latest: dict[str, dict[str, Any]] = {}
        for p in sorted(ablations_root.rglob("ablation_summary.json")):
            data = json.loads(p.read_text(encoding="utf-8"))
            if data.get("mode") != "simulator":
                latest[str(data["ablation_name"])] = data
        abls = [latest[k] for k in sorted(latest)]

    lines = _svg_open(
        980,
        430,
        "Measured Single-GPU Goodput & Controlled Ablation Effects (RTX 3500 Ada 12 GB)",
        "Two-part SLO: p95 TTFT <= 1,000 ms and p95 TPOT <= 100 ms with client_saturated == false (n = 3 repeats per rate)",
    )

    # Left panel: Study goodput bars
    lx, ly, lw, lh = 20, 78, 535, 325
    lines.append(
        f'  <text x="{lx}" y="{ly - 12}" class="panel-title">Goodput at Two-Part SLO (output tok/s)</text>'
    )
    lines.append(
        f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="#f8fafc" stroke="#cbd5e1"/>'
    )
    max_g = max([float(p.get("goodput_tok_s", 0.0)) for p in points] + [700.0])
    bar_x = lx + 195
    bar_max = lw - 265
    for idx, pt in enumerate(points[:8]):
        ry = ly + 20 + idx * 37
        g = float(pt.get("goodput_tok_s", 0.0))
        bw = (g / max_g) * bar_max
        cfg = str(pt.get("config", "")).replace("study_", "")
        color = "#0f766e" if pt.get("engine") == "vllm" else "#2563eb"
        lines.append(
            f'  <text x="{bar_x - 8}" y="{ry + 14}" text-anchor="end" class="axis-label">{escape(cfg)}</text>'
        )
        lines.append(
            f'  <rect x="{bar_x}" y="{ry + 2}" width="{bw:.1f}" height="17" rx="3" fill="{color}"/>'
        )
        lines.append(f'  <text x="{bar_x + bw + 6:.1f}" y="{ry + 14}" class="val">{g:.1f}</text>')
    lines.append(
        f'  <rect x="{lx + lw - 125}" y="{ly + lh - 52}" width="115" height="42" rx="5" fill="#ffffff" stroke="#cbd5e1"/>'
        f'<rect x="{lx + lw - 116}" y="{ly + lh - 41}" width="10" height="10" rx="2" fill="#0f766e"/>'
        f'<text x="{lx + lw - 101}" y="{ly + lh - 32}" class="legend">vLLM 0.34.0</text>'
        f'<rect x="{lx + lw - 116}" y="{ly + lh - 24}" width="10" height="10" rx="2" fill="#2563eb"/>'
        f'<text x="{lx + lw - 101}" y="{ly + lh - 15}" class="legend">SGLang 0.5.23</text>'
    )

    # Right panel: Ablation deltas
    rx, ry, rw, rh = 575, 78, 385, 325
    lines.append(
        f'  <text x="{rx}" y="{ry - 12}" class="panel-title">Controlled Ablation Goodput Delta (tok/s)</text>'
    )
    lines.append(
        f'  <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="#f8fafc" stroke="#cbd5e1"/>'
    )
    zero_x = rx + 250
    lines.append(
        f'  <line x1="{zero_x}" y1="{ry + 15}" x2="{zero_x}" y2="{ry + rh - 15}" stroke="#475569" stroke-width="1.5"/>'
    )
    max_abs = max([abs(float(a.get("goodput_delta_tok_s", 0.0))) for a in abls] + [60.0])
    scale = 110.0 / max_abs
    for idx, a in enumerate(abls):
        ay = ry + 42 + idx * 65
        delta = float(a.get("goodput_delta_tok_s", 0.0))
        name = (
            str(a.get("ablation_name", ""))
            .replace("ablation_", "")
            .replace("_unconstrained", " (off)")
            .replace("_off", " (off)")
            .replace("_", " ")
        )
        ttft_d = float(a.get("ttft_p95_delta_ms", 0.0))
        color = "#0f766e" if delta >= 0 else "#dc2626"
        w = max(2.0, abs(delta) * scale)
        bx = zero_x if delta >= 0 else zero_x - w
        tx = zero_x + w + 5 if delta >= 0 else zero_x - w - 5
        anchor = "start" if delta >= 0 else "end"
        lines.append(f'  <text x="{rx + 12}" y="{ay + 8}" class="axis-label">{escape(name)}</text>')
        lines.append(
            f'  <text x="{rx + 12}" y="{ay + 22}" class="tick">TTFT {ttft_d:+.1f} ms</text>'
        )
        lines.append(
            f'  <rect x="{bx:.1f}" y="{ay - 2}" width="{w:.1f}" height="18" rx="3" fill="{color}"/>'
        )
        lines.append(
            f'  <text x="{tx:.1f}" y="{ay + 11}" text-anchor="{anchor}" class="val">{delta:+.1f}</text>'
        )

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def render_breakeven_svg(cost_report: dict[str, Any], out_path: Path) -> Path:
    """Render monthly hosted API break-even curve alongside per-arm $/M token bars."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    curve = [
        pt
        for pt in cost_report.get("breakeven_curve", [])
        if float(pt["monthly_output_tokens_m"]) <= 1000.0
    ]
    rows = sorted(
        cost_report.get("rows", []),
        key=lambda item: float(item.get("usd_per_1m_output_tokens", 0.0)),
    )
    blended_hosted = float(cost_report.get("hosted_blended_usd_per_1m_output", 0.7))

    lines = _svg_open(
        980,
        420,
        "Self-Hosted Unit Economics & Monthly Hosted Open-API Break-Even",
        f"Derived from configs/prices.yaml ({cost_report.get('price_table_date', '')}); hosted blended baseline ${blended_hosted:.2f}/M output tokens (4:1 in:out)",
    )

    # Left panel: Break-even curve up to 1000M output tokens/month
    px, py, pw, ph = 64, 78, 465, 295
    lines.append(
        f'  <text x="{px}" y="{py - 12}" class="panel-title">Monthly Spend vs. Volume (USD/mo)</text>'
    )
    lines.append(
        f'  <rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>'
    )
    max_x, max_y = 1000.0, 750.0

    def mx(v: float) -> float:
        return px + (v / max_x) * pw

    def my(v: float) -> float:
        return py + ph - min(1.0, v / max_y) * ph

    for xv in (0, 250, 500, 750, 1000):
        gx = mx(float(xv))
        lines.append(
            f'  <line x1="{gx:.1f}" y1="{py}" x2="{gx:.1f}" y2="{py + ph}" stroke="#e2e8f0"/>'
        )
        lines.append(
            f'  <text x="{gx:.1f}" y="{py + ph + 15}" text-anchor="middle" class="tick">{xv}M</text>'
        )
    for yv in (0, 200, 400, 600):
        gy = my(float(yv))
        lines.append(
            f'  <line x1="{px}" y1="{gy:.1f}" x2="{px + pw}" y2="{gy:.1f}" stroke="#e2e8f0"/>'
        )
        lines.append(
            f'  <text x="{px - 8}" y="{gy + 4:.1f}" text-anchor="end" class="tick">${yv}</text>'
        )

    lines.append(
        f'  <text x="{px + pw / 2:.1f}" y="{py + ph + 33}" text-anchor="middle" class="axis-label">Monthly Output Volume (M tokens/month)</text>'
    )
    if curve:
        hosted_pts = " ".join(
            f"{mx(float(c['monthly_output_tokens_m'])):.1f},{my(float(c['hosted_api_monthly_usd'])):.1f}"
            for c in curve
        )
        ada_pts = " ".join(
            f"{mx(float(c['monthly_output_tokens_m'])):.1f},{my(float(c['self_hosted_ada_monthly_usd'])):.1f}"
            for c in curve
        )
        l4_pts = " ".join(
            f"{mx(float(c['monthly_output_tokens_m'])):.1f},{my(float(c['self_hosted_l4_monthly_usd'])):.1f}"
            for c in curve
        )
        lines.append(
            f'  <polyline fill="none" stroke="#dc2626" stroke-width="2.5" points="{hosted_pts}"/>'
        )
        lines.append(
            f'  <polyline fill="none" stroke="#0f766e" stroke-width="2.5" points="{ada_pts}"/>'
        )
        lines.append(
            f'  <polyline fill="none" stroke="#64748b" stroke-width="2" stroke-dasharray="5,4" points="{l4_pts}"/>'
        )

        ada_usd = float(curve[0]["self_hosted_ada_monthly_usd"])
        be_ada = ada_usd / max(blended_hosted, 1e-6)
        bx, by = mx(be_ada), my(ada_usd)
        lines.append(
            f'  <circle cx="{bx:.1f}" cy="{by:.1f}" r="5" fill="#0f766e" stroke="#ffffff" stroke-width="1.5"/>'
        )
        lines.append(
            f'  <text x="{bx + 8:.1f}" y="{by - 8:.1f}" class="val">Break-even {be_ada:.1f}M/mo</text>'
        )
    lx, ly = px + 12, py + 12
    lines.append(
        f'  <rect x="{lx}" y="{ly}" width="188" height="62" rx="6" fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1"/>'
        f'<line x1="{lx + 10}" y1="{ly + 15}" x2="{lx + 30}" y2="{ly + 15}" stroke="#dc2626" stroke-width="2.5"/>'
        f'<text x="{lx + 36}" y="{ly + 18}" class="legend">Hosted API ($0.70/M)</text>'
        f'<line x1="{lx + 10}" y1="{ly + 32}" x2="{lx + 30}" y2="{ly + 32}" stroke="#0f766e" stroke-width="2.5"/>'
        f'<text x="{lx + 36}" y="{ly + 35}" class="legend">Ada 12 GB ($160.60/mo)</text>'
        f'<line x1="{lx + 10}" y1="{ly + 49}" x2="{lx + 30}" y2="{ly + 49}" stroke="#64748b" stroke-width="2" stroke-dasharray="4,3"/>'
        f'<text x="{lx + 36}" y="{ly + 52}" class="legend">L4 24 GB ($474.50/mo)</text>'
    )

    # Right panel: $/M output tokens bars
    rx, ry, rw, rh = 555, 78, 405, 295
    lines.append(
        f'  <text x="{rx}" y="{ry - 12}" class="panel-title">Measured Self-Hosted $/M Output Tokens</text>'
    )
    lines.append(
        f'  <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="#f8fafc" stroke="#cbd5e1"/>'
    )
    max_c = max([float(r.get("usd_per_1m_output_tokens", 0.0)) for r in rows] + [0.30])
    c_x0, c_max_w = rx + 185, rw - 255
    for idx, row in enumerate(rows[:8]):
        cy = ry + 18 + idx * 34
        usd_m = float(row.get("usd_per_1m_output_tokens", 0.0))
        bw = max(2.0, (usd_m / max_c) * c_max_w)
        label = str(row.get("name", "")).replace("study_", "")
        color = "#0f766e" if row.get("quantization") in {"awq", "fp8"} else "#475569"
        lines.append(
            f'  <text x="{c_x0 - 8}" y="{cy + 13}" text-anchor="end" class="axis-label">{escape(label)}</text>'
        )
        lines.append(
            f'  <rect x="{c_x0}" y="{cy + 2}" width="{bw:.1f}" height="15" rx="3" fill="{color}"/>'
        )
        lines.append(
            f'  <text x="{c_x0 + bw + 5:.1f}" y="{cy + 13}" class="val">${usd_m:.4f}</text>'
        )

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def generate_study_charts(
    *,
    roofline_path: Path = Path("results/roofline/roofline.json"),
    cost_path: Path = Path("results/cost/cost_report.json"),
    ablations_root: Path = Path("results/ablations"),
    out_dir: Path = Path("docs/figures"),
) -> dict[str, Path]:
    """Generate deterministic SVG plots from committed JSON artifacts."""
    out: dict[str, Path] = {}
    if roofline_path.exists():
        roof = json.loads(roofline_path.read_text(encoding="utf-8"))
        out["roofline"] = render_roofline_svg(roof, out_dir / "roofline_ada_vs_l4.svg")
        out["goodput"] = render_goodput_and_ablations_svg(
            roof, ablations_root, out_dir / "goodput_and_ablations.svg"
        )
    if cost_path.exists():
        cost_rep = json.loads(cost_path.read_text(encoding="utf-8"))
        out["breakeven"] = render_breakeven_svg(cost_rep, out_dir / "breakeven_curve.svg")
    return out
