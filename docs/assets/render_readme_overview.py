"""Render the README overview figure from the released W32 trace.

Usage: python docs/assets/render_readme_overview.py
Writes dedit_overview.svg and, when Chrome is available, dedit_overview.png.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "dedit/artifacts/paper_figures/paper_figure_data.json"

FIRST, LAST = 8, 20  # visible proposal slots (1-based, inclusive)
W, H = 1280, 660
INK, MUTED, FAINT, LINE = "#1B2432", "#667085", "#98A2B3", "#DDE2EA"
BLUE = "#2F6FDE"
STYLES = {  # fill, stroke, text
    "accepted": ("#E3F4EA", "#A9DBBD", "#17603A"),
    "repaired": ("#1F9D5B", "#1F9D5B", "#FFFFFF"),
    "rejected": ("#E5484D", "#E5484D", "#FFFFFF"),
    "match": ("#E6EEFC", "#B5CCF6", "#2458B3"),
    "other": ("#F4F5F7", "#E1E5EB", "#8A94A6"),
    "mask": ("#FAFBFC", "#CBD2DC", "#A3ACBA"),
}
SANS = "'Avenir Next','Inter','Segoe UI',Helvetica,Arial,sans-serif"
MONO = "'SF Mono',Menlo,Consolas,'DejaVu Sans Mono',monospace"
CHAR, PAD, GAP, TH = 9.03, 18, 6, 42
X0, X1 = 226, 1120
ROW_Y = {"mask": 92, "P1": 190, "P2": 312, "P3": 434, "verify": 548}

out: list[str] = []


def text(x, y, s, size=16, fill=INK, weight=500, anchor="start", font=SANS):
    out.append(
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{font}" font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{s}</text>'
    )


def rect(x, y, w, h, fill, stroke="none", r=9, extra=""):
    out.append(
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="1.3" {extra}/>'
    )


def tile(x, y, w, label, state):
    fill, stroke, ink = STYLES[state]
    rect(
        x,
        y,
        w,
        TH,
        fill,
        stroke,
        extra='stroke-dasharray="4 4"' if state == "mask" else "",
    )
    weight = 700 if state in ("repaired", "rejected") else 500
    text(x + w / 2, y + TH / 2 + 5.2, escape(label), 15, ink, weight, "middle", MONO)


def main() -> None:
    trace = json.loads(DATA.read_text())["iterative_trace"]
    target, stages = trace["target"], trace["stages"]
    slots = range(FIRST - 1, LAST)
    rows = [s["tokens"] for s in stages]
    widths = [max(len(r[i].strip()) for r in rows) * CHAR + PAD for i in slots]
    spare = (X1 - X0 - sum(widths) - GAP * (len(widths) - 1)) / len(widths)
    assert spare >= 0, "tiles overflow the row"
    widths = [w + spare for w in widths]
    xs = [X0 + sum(widths[:j]) + GAP * j for j in range(len(widths))]
    mid = [x + w / 2 for x, w in zip(xs, widths)]

    out.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">'
        "<title>DEdit drafts a full token block, edits it in parallel, then verifies once</title>"
    )
    rect(1, 1, W - 2, H - 2, "#FFFFFF", LINE, 20)

    # Shared-drafter band behind the three passes.
    rect(
        24,
        ROW_Y["P1"] - 38,
        178,
        ROW_Y["P3"] + TH + 20 - ROW_Y["P1"] + 38,
        "#F3F7FE",
        "#D5E2FA",
        16,
    )
    text(82, ROW_Y["P1"] - 13, "Shared drafter", 14, BLUE, 600)

    # Column headings.
    for i, m in zip(slots, mid):
        text(m, 72, str(i + 1), 12.5, FAINT, 500, "middle")
    text(X0, 42, "Proposal slots", 14, MUTED, 600)
    text(1240, 42, "Accepted", 14, MUTED, 600, "end")

    # Flow on the left.
    cx = 54
    ys = {k: y + TH / 2 for k, y in ROW_Y.items()}
    out.append(
        f'<path d="M{cx} {ys["mask"]}V{ys["verify"]}" stroke="#BFD2F5" stroke-width="2.5"/>'
    )
    names = [
        ("mask", "Masked block", None),
        ("P1", "Draft", "1"),
        ("P2", "Edit", "2"),
        ("P3", "Edit", "3"),
        ("verify", "Verify", None),
    ]
    for key, name, num in names:
        y = ys[key]
        if num:
            out.append(f'<circle cx="{cx}" cy="{y}" r="15" fill="{BLUE}"/>')
            text(cx, y + 5.3, num, 15, "#FFFFFF", 700, "middle")
        else:
            fill = INK if key == "verify" else "#FFFFFF"
            stroke = INK if key == "verify" else "#BFD2F5"
            out.append(
                f'<circle cx="{cx}" cy="{y}" r="8" fill="{fill}" stroke="{stroke}" stroke-width="2.5"/>'
            )
        text(
            82,
            y + 6,
            name,
            19 if num else 16,
            INK if num or key == "verify" else MUTED,
            700 if num else 600,
        )

    # Attention fans: every visible slot feeds the repaired slot.
    for before, after, y_a, y_b in ((0, 1, "P1", "P2"), (1, 2, "P2", "P3")):
        fixed = stages[before]["accepted"]
        j = fixed - (FIRST - 1)
        top, bottom = ROW_Y[y_a] + TH + 3, ROW_Y[y_b] - 9
        for k, m in enumerate(mid):
            if k == j:
                continue
            future = k > j
            color, op, sw = (BLUE, 0.75, 1.8) if future else ("#98A2B3", 0.4, 1.3)
            h = bottom - top
            out.append(
                f'<path d="M{m:.1f} {top}C{m:.1f} {top + h * .62:.1f} {mid[j]:.1f} {top + h * .35:.1f} '
                f'{mid[j]:.1f} {bottom}" fill="none" stroke="{color}" stroke-opacity="{op}" stroke-width="{sw}"/>'
            )
        out.append(f'<path d="M{mid[j] - 6:.1f} {bottom - 3}h12l-6 9z" fill="{BLUE}"/>')

    # Token rows.
    for x, w in zip(xs, widths):
        tile(x, ROW_Y["mask"], w, "M", "mask")
    for n, stage in enumerate(stages):
        key, acc = f"P{n + 1}", stage["accepted"]
        prev = stages[n - 1]["accepted"] if n else None
        for i, x, w in zip(slots, xs, widths):
            tok = stage["tokens"][i]
            if i == prev and i < acc:
                state = "repaired"
            elif i < acc:
                state = "accepted"
            elif i == acc:
                state = "rejected"
            else:
                state = "match" if tok == target[i] else "other"
            tile(x, ROW_Y[key], w, tok.strip(), state)
        y, total = ROW_Y[key], trace["proposal_slots"]
        out.append(
            f'<text x="1240" y="{y + 22}" text-anchor="end" font-family="{SANS}" fill="{INK}" '
            f'font-size="25" font-weight="700">{acc}<tspan font-size="15" font-weight="500" '
            f'fill="{MUTED}"> / {total}</tspan></text>'
        )
        rect(1150, y + 33, 90, 7, "#E9EDF2", r=3.5)
        rect(1150, y + 33, 90 * acc / total, 7, "#1F9D5B", r=3.5)
    for key in ("mask", "P1", "P2", "P3"):
        for x in (X0 - 12, X1 + 13):
            text(x, ys[key] + 4, "···", 15, FAINT, 700, "middle")

    rect(X0, ROW_Y["verify"], X1 - X0, TH, INK, r=11)
    text(
        (X0 + X1) / 2,
        ys["verify"] + 6,
        "Frozen target model, one forward pass",
        16,
        "#FFFFFF",
        600,
        "middle",
    )

    # Legend.
    legend = [
        ("accepted", "accepted"),
        ("rejected", "first mismatch"),
        ("repaired", "repaired by editing"),
        ("match", "already correct, after a mismatch"),
        ("other", "incorrect"),
    ]
    x = X0
    for state, label in legend:
        fill, stroke, _ = STYLES[state]
        rect(x, 618, 18, 14, fill, stroke, 4)
        text(x + 26, 630, label, 14, MUTED, 500)
        x += 26 + len(label) * 7.0 + 30
    out.append("</svg>")

    svg = HERE / "dedit_overview.svg"
    svg.write_text("\n".join(out) + "\n")
    chrome = (
        os.environ.get("CHROME")
        or shutil.which("google-chrome")
        or shutil.which("chromium")
        or ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    )
    if Path(chrome).exists():
        subprocess.run(
            [
                chrome,
                "--headless",
                "--disable-gpu",
                "--hide-scrollbars",
                "--force-device-scale-factor=2",
                "--default-background-color=00000000",
                f"--window-size={W},{H}",
                f"--screenshot={HERE / 'dedit_overview.png'}",
                svg.as_uri(),
            ],
            check=True,
            stderr=subprocess.DEVNULL,
            timeout=60,
        )


if __name__ == "__main__":
    main()
