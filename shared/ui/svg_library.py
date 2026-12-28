"""Pure stdlib SVG primitives & WCAG contrast helpers for ADAM OS shared UI."""

from __future__ import annotations

import html

ADAM_EMBLEM_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 28" width="56" height="24" '
    'role="img" aria-label="ADAM OS Emblem //A:">'
    '<rect x="1" y="1" width="62" height="26" rx="4" fill="#0B0E14" stroke="#C8A24A" stroke-width="1.5"/>'
    '<text x="32" y="19" text-anchor="middle" '
    'font-family="ui-monospace,SFMono-Regular,Menlo,monospace" '
    'font-size="14" font-weight="700" fill="#C8A24A">//A:</text>'
    "</svg>"
)


def render_emblem(*, width: int = 56, height: int = 24, label: str = "ADAM OS Emblem //A:") -> str:
    """Return an accessible inline SVG string for the ``//A:`` emblem."""
    safe_label = html.escape(label, quote=True)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 28" width="{int(width)}" height="{int(height)}" '
        f'role="img" aria-label="{safe_label}">'
        '<rect x="1" y="1" width="62" height="26" rx="4" fill="#0B0E14" stroke="#C8A24A" stroke-width="1.5"/>'
        '<text x="32" y="19" text-anchor="middle" '
        'font-family="ui-monospace,SFMono-Regular,Menlo,monospace" '
        'font-size="14" font-weight="700" fill="#C8A24A">//A:</text>'
        "</svg>"
    )


def render_flow_diagram(nodes: list[str], *, title: str = "Process Flow") -> str:
    """Render an accessible horizontal SVG flow diagram from node labels (stdlib only)."""
    cleaned = [n.strip() for n in nodes if n and n.strip()]
    if not cleaned:
        cleaned = ["Input", "Process", "Output"]
    box_w = 160
    box_h = 44
    gap = 34
    pad = 16
    total_w = pad * 2 + len(cleaned) * box_w + (len(cleaned) - 1) * gap
    total_h = box_h + pad * 2
    safe_title = html.escape(title, quote=True)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total_w} {total_h}" '
        f'width="100%" style="max-width:{total_w}px;height:auto" role="img" aria-label="{safe_title}">',
        f"<title>{safe_title}</title>",
    ]
    for idx, label in enumerate(cleaned):
        x = pad + idx * (box_w + gap)
        y = pad
        safe_node = html.escape(label[:26])
        parts.append(
            f'<rect x="{x}" y="{y}" width="{box_w}" height="{box_h}" rx="6" '
            'fill="#111622" stroke="#C8A24A" stroke-width="1.5"/>'
        )
        parts.append(
            f'<text x="{x + box_w // 2}" y="{y + 27}" text-anchor="middle" '
            'font-family="ui-monospace,SFMono-Regular,Menlo,monospace" '
            f'font-size="12" fill="#F3F5F8">{safe_node}</text>'
        )
        if idx + 1 < len(cleaned):
            x1 = x + box_w + 4
            x2 = x + box_w + gap - 4
            ym = y + box_h // 2
            parts.append(f'<line x1="{x1}" y1="{ym}" x2="{x2}" y2="{ym}" stroke="#10B981" stroke-width="2"/>')
            parts.append(f'<polygon points="{x2},{ym} {x2 - 7},{ym - 4} {x2 - 7},{ym + 4}" fill="#10B981"/>')
    parts.append("</svg>")
    return "".join(parts)


def _srgb_channel_luminance(byte_val: int) -> float:
    c = byte_val / 255.0
    return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4


def relative_luminance(hex_color: str) -> float:
    """Compute WCAG 2.1 relative luminance for a 6-digit hex color."""
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) == 3:
        cleaned = "".join(ch * 2 for ch in cleaned)
    if len(cleaned) != 6:
        raise ValueError(f"Expected 6-digit hex color, got {hex_color!r}")
    r = _srgb_channel_luminance(int(cleaned[0:2], 16))
    g = _srgb_channel_luminance(int(cleaned[2:4], 16))
    b = _srgb_channel_luminance(int(cleaned[4:6], 16))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def wcag_contrast_ratio(fg_hex: str, bg_hex: str) -> float:
    """Compute WCAG 2.1 contrast ratio between two hex colors."""
    l1 = relative_luminance(fg_hex)
    l2 = relative_luminance(bg_hex)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)
