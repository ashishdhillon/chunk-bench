"""Dependency-free SVG grouped bar chart renderer for chunk-bench results."""

from __future__ import annotations

from html import escape
from typing import Dict, List, Optional

_PALETTE = [
    "#2563eb",
    "#059669",
    "#d97706",
    "#7c3aed",
    "#dc2626",
    "#0891b2",
    "#4f46e5",
    "#65a30d",
]


def render_svg(
    rows: List[dict],
    *,
    metric: str = "hit@3",
    title: Optional[str] = None,
) -> str:
    """Render a grouped SVG bar chart comparing strategies across ``max_words`` budgets."""
    if not rows:
        raise ValueError("render_svg requires at least one benchmark row")
    if metric not in rows[0]:
        raise ValueError(f"metric {metric!r} not found in benchmark rows")

    budgets = sorted({int(r["max_words"]) for r in rows})
    strategies: List[str] = []
    for r in rows:
        s = str(r["strategy"])
        if s not in strategies:
            strategies.append(s)

    lookup: Dict[tuple, float] = {
        (int(r["max_words"]), str(r["strategy"])): float(r[metric]) for r in rows
    }

    bar_w = 24
    bar_gap = 6
    group_gap = 36
    group_w = len(strategies) * (bar_w + bar_gap) - bar_gap
    margin_left = 56
    margin_right = 24
    margin_top = 56
    margin_bottom = 66
    plot_h = 220
    plot_w = max(320, len(budgets) * group_w + max(0, len(budgets) - 1) * group_gap + 40)
    width = margin_left + plot_w + margin_right
    height = margin_top + plot_h + margin_bottom
    chart_title = title or f"chunk-bench comparison ({metric})"

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(chart_title)}">',
        '<style>'
        'text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #1f2937; } '
        '.title { font-size: 15px; font-weight: 600; } '
        '.axis { font-size: 11px; fill: #4b5563; } '
        '.val { font-size: 10px; fill: #374151; } '
        '.legend { font-size: 11px; fill: #1f2937; }'
        '</style>',
        f'<rect width="{width}" height="{height}" fill="#ffffff" rx="8"/>',
        f'<text x="{margin_left}" y="28" class="title">{escape(chart_title)}</text>',
    ]

    # Horizontal gridlines at 0.0 .. 1.0
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = margin_top + plot_h - int(tick * plot_h)
        parts.append(
            f'<line x1="{margin_left}" y1="{y}" x2="{width - margin_right}" y2="{y}" '
            f'stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{margin_left - 8}" y="{y + 4}" text-anchor="end" class="axis">{tick:.2f}</text>'
        )

    # Bars per budget group
    x_cursor = margin_left + 20
    for budget in budgets:
        for idx, strat in enumerate(strategies):
            val = max(0.0, min(1.0, lookup.get((budget, strat), 0.0)))
            h = int(round(val * plot_h))
            x = x_cursor + idx * (bar_w + bar_gap)
            y = margin_top + plot_h - h
            color = _PALETTE[idx % len(_PALETTE)]
            parts.append(
                f'<rect x="{x}" y="{y}" width="{bar_w}" height="{h}" fill="{color}" rx="3">'
                f'<title>{escape(strat)} (max_words={budget}): {val:.3f}</title></rect>'
            )
            parts.append(
                f'<text x="{x + bar_w / 2:.1f}" y="{max(margin_top + 10, y - 4)}" '
                f'text-anchor="middle" class="val">{val:.2f}</text>'
            )
        label_x = x_cursor + group_w / 2
        parts.append(
            f'<text x="{label_x:.1f}" y="{margin_top + plot_h + 18}" '
            f'text-anchor="middle" class="axis">max_words={budget}</text>'
        )
        x_cursor += group_w + group_gap

    # Legend row at bottom
    lx = margin_left
    ly = height - 18
    for idx, strat in enumerate(strategies):
        color = _PALETTE[idx % len(_PALETTE)]
        parts.append(f'<rect x="{lx}" y="{ly - 10}" width="10" height="10" fill="{color}" rx="2"/>')
        parts.append(f'<text x="{lx + 14}" y="{ly - 1}" class="legend">{escape(strat)}</text>')
        lx += max(82, len(strat) * 7 + 26)

    parts.append("</svg>")
    return "\n".join(parts)
