#!/usr/bin/env python3
"""Code-drawn schematics used by the DEdit paper."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

INK = "#252A31"
MUTED = "#667085"
LINE = "#AAB2BD"
BLUE = "#3979B7"
BLUE_SOFT = "#DCE9F4"
GREEN = "#2D7D56"
GREEN_SOFT = "#DDF3DE"
RED = "#B64342"
RED_SOFT = "#F6CFCB"
GOLD = "#956700"
GOLD_SOFT = "#FFF3CC"
GRAY = "#EEF1F4"
WHITE = "#FFFFFF"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "text.color": INK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def save(figure: plt.Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_dir / f"{stem}.pdf",
        bbox_inches="tight",
        pad_inches=0.025,
        facecolor=WHITE,
        metadata={
            "Title": stem,
            "Creator": "DEdit paper figure code",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    figure.savefig(
        output_dir / f"{stem}.png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.025,
        facecolor=WHITE,
    )
    plt.close(figure)


def box(
    axis: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    text: str,
    *,
    face: str = WHITE,
    edge: str = LINE,
    fontsize: float = 7.4,
    weight: str = "normal",
    radius: float = 0.8,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0.16,rounding_size={radius}",
        facecolor=face,
        edgecolor=edge,
        linewidth=1.05,
    )
    axis.add_patch(patch)
    axis.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=weight,
        linespacing=1.15,
    )
    return patch


def arrow(
    axis: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = MUTED,
    connectionstyle: str = "arc3",
    width: float = 1.0,
) -> None:
    axis.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=8,
            linewidth=width,
            color=color,
            connectionstyle=connectionstyle,
            shrinkA=1.0,
            shrinkB=1.0,
        )
    )


def token_strip(
    axis: plt.Axes,
    x: float,
    y: float,
    labels: list[str],
    *,
    width: float = 3.15,
    height: float = 3.5,
    colors: list[tuple[str, str]] | None = None,
    fontsize: float = 6.2,
) -> None:
    for index, label in enumerate(labels):
        face, edge = (GRAY, LINE) if colors is None else colors[index]
        axis.add_patch(
            Rectangle(
                (x + index * width, y),
                width - 0.22,
                height,
                facecolor=face,
                edgecolor=edge,
                linewidth=0.75,
            )
        )
        axis.text(
            x + index * width + (width - 0.22) / 2,
            y + height / 2,
            label,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontfamily="DejaVu Sans Mono",
            color=INK,
        )


def plot_teaser(output_dir: Path) -> None:
    """Render the future-to-past editing teaser."""
    setup_style()
    figure, axis = plt.subplots(figsize=(7.10, 2.18))
    axis.set_xlim(0, 100)
    axis.set_ylim(0, 31)
    axis.axis("off")

    slots = 32
    start_x = 12.0
    cell_w = 2.62
    accepted = [8, 18, 30]
    row_y = [25.0, 20.3, 15.6]
    row_names = ["P1 draft", "P2 edit", "P3 edit"]
    future_matches = {
        0: {9, 10, 11, 12, 13, 19, 24, 29},
        1: {19, 20, 21, 22, 23, 24, 29},
        2: set(),
    }
    first_rejection = [8, 18, 30]
    for row, (name, y, prefix) in enumerate(zip(row_names, row_y, accepted)):
        axis.text(
            0.8,
            y + 1.25,
            name,
            ha="left",
            va="center",
            fontsize=8.2,
            fontweight="bold",
        )
        for index in range(slots):
            if index < prefix:
                face, edge = GREEN_SOFT, GREEN
            elif index == first_rejection[row]:
                face, edge = RED_SOFT, RED
            elif index in future_matches[row]:
                face, edge = BLUE_SOFT, BLUE
            else:
                face, edge = GRAY, "#D2D7DE"
            axis.add_patch(
                Rectangle(
                    (start_x + index * cell_w, y),
                    cell_w - 0.25,
                    2.45,
                    facecolor=face,
                    edgecolor=edge,
                    linewidth=0.65,
                )
            )
            if index == first_rejection[row]:
                axis.text(
                    start_x + index * cell_w + 1.18,
                    y + 1.23,
                    "×",
                    color=RED,
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold",
                )

    arrow(
        axis,
        (start_x + 24.5 * cell_w, 24.4),
        (start_x + 9.0 * cell_w, 21.4),
        color=BLUE,
        connectionstyle="arc3,rad=0.16",
        width=1.2,
    )
    axis.text(
        start_x + 16.7 * cell_w,
        23.7,
        "Future proposal context repairs an earlier mismatch",
        color=BLUE,
        fontsize=6.8,
        ha="center",
        va="bottom",
        bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.82, "pad": 0.8},
    )

    axis.text(
        0.8,
        12.7,
        "Code-token realignment",
        fontsize=7.5,
        fontweight="bold",
        ha="left",
    )
    axis.text(13.0, 11.7, "21", fontsize=6.1, color=MUTED, ha="center")
    axis.text(25.4, 11.7, "22", fontsize=6.1, color=MUTED, ha="center")
    axis.text(37.8, 11.7, "23", fontsize=6.1, color=MUTED, ha="center")
    axis.text(50.2, 11.7, "24", fontsize=6.1, color=MUTED, ha="center")
    axis.text(62.6, 11.7, "25", fontsize=6.1, color=MUTED, ha="center")
    axis.text(75.0, 11.7, "26", fontsize=6.1, color=MUTED, ha="center")
    axis.text(87.4, 11.7, "27", fontsize=6.1, color=MUTED, ha="center")
    detail_x = 7.0
    detail_w = 12.4
    target = ["writing", "string", "string", "string", r"\n\n", "python", "def"]
    p1 = ["removed", "", "", "", "", "", ""]
    p2 = ["a", "string", r"\n\n", "```", "python", r"\n", "def"]
    for label, values, y, face, edge in (
        ("Target", target, 8.1, BLUE_SOFT, BLUE),
        ("P1", p1, 5.0, RED_SOFT, RED),
        ("P2", p2, 1.9, GREEN_SOFT, GREEN),
    ):
        axis.text(
            0.8,
            y + 1.25,
            label,
            fontsize=7.0,
            fontweight="bold",
            va="center",
        )
        for index, value in enumerate(values):
            axis.add_patch(
                Rectangle(
                    (detail_x + index * detail_w, y),
                    detail_w - 0.6,
                    2.45,
                    facecolor=face if value else WHITE,
                    edgecolor=edge if value else "#D2D7DE",
                    linewidth=0.7,
                )
            )
            axis.text(
                detail_x + index * detail_w + (detail_w - 0.6) / 2,
                y + 1.22,
                value or "·",
                fontsize=6.4,
                fontfamily="DejaVu Sans Mono",
                color=INK if value else MUTED,
                ha="center",
                va="center",
            )
    save(figure, output_dir, "DEdit_Figure1_Teaser_v6")


def mini_tokens(
    axis: plt.Axes,
    x: float,
    y: float,
    labels: list[str],
    *,
    face: str,
    edge: str,
    width: float = 3.4,
) -> None:
    colors = [(face, edge)] * len(labels)
    token_strip(
        axis,
        x,
        y,
        labels,
        width=width,
        height=3.2,
        colors=colors,
        fontsize=6.0,
    )


def plot_method_overview(output_dir: Path) -> None:
    """Render the inference/training overview used in the method section."""
    setup_style()
    figure, axis = plt.subplots(figsize=(7.10, 4.24))
    axis.set_xlim(0, 100)
    axis.set_ylim(0, 60)
    axis.axis("off")
    axis.plot([50, 50], [2, 58], color="#D7DCE2", linewidth=0.8)

    axis.text(0.8, 58.0, "(a) Inference", fontsize=9.0, fontweight="bold")
    axis.text(51.0, 58.0, "(b) Training", fontsize=9.0, fontweight="bold")
    axis.text(
        39.4,
        58.0,
        r"Shared $\theta$",
        color=BLUE,
        fontsize=7.5,
        ha="center",
    )
    axis.text(92.0, 58.0, r"Shared $\theta$", color=BLUE, fontsize=7.5)

    box(
        axis,
        1.5,
        28.5,
        13.0,
        8.0,
        "Context\n$x,\\ h(x)$",
        face=BLUE_SOFT,
        edge=BLUE,
        fontsize=7.3,
        weight="bold",
    )
    mini_tokens(axis, 18.2, 52.3, [r"$y_0$", "M", "M", "M", "M"], face=GRAY, edge=LINE)
    axis.text(36.7, 53.8, r"$z^{(0)}$", fontsize=7.0)
    box(
        axis,
        16.6,
        40.4,
        23.5,
        8.0,
        "Drafter  $q_\\theta$\nP1 · Propose",
        face=BLUE_SOFT,
        edge=BLUE,
        fontsize=8.0,
        weight="bold",
    )
    mini_tokens(axis, 18.2, 34.8, [r"$y_0$", "", "", "", ""], face=BLUE_SOFT, edge=BLUE)
    axis.text(36.7, 36.2, r"$z^{(1)}$", fontsize=7.0)
    box(
        axis,
        16.6,
        19.8,
        23.5,
        10.6,
        "Drafter  $q_\\theta$\nP2 ··· PK · Parallel edit\n\nFull bidirectional attention",
        face=BLUE_SOFT,
        edge=BLUE,
        fontsize=7.4,
        weight="bold",
    )
    mini_tokens(axis, 18.2, 13.9, [r"$y_0$", "", "", "", ""], face=BLUE_SOFT, edge=BLUE)
    axis.text(36.7, 15.3, r"$z^{(k)}$", fontsize=7.0)
    box(
        axis,
        16.6,
        3.2,
        23.5,
        6.7,
        "Frozen target\nVerify once",
        face="#F2F3F5",
        edge="#7B8490",
        fontsize=7.7,
        weight="bold",
    )
    for start, end in (
        ((27.8, 52.1), (27.8, 48.6)),
        ((27.8, 40.2), (27.8, 38.2)),
        ((27.8, 34.6), (27.8, 30.7)),
        ((27.8, 19.6), (27.8, 17.4)),
        ((27.8, 13.7), (27.8, 10.1)),
    ):
        arrow(axis, start, end)
    arrow(axis, (14.7, 32.5), (16.4, 44.2), color=BLUE)
    arrow(axis, (14.7, 32.5), (16.4, 25.0), color=BLUE)
    arrow(
        axis,
        (40.4, 24.9),
        (40.4, 43.9),
        color=BLUE,
        connectionstyle="arc3,rad=-0.28",
    )
    axis.text(41.2, 32.7, r"$k < K$", fontsize=6.8)
    axis.text(41.2, 11.0, r"$k = K$", fontsize=6.8)

    box(
        axis,
        51.7,
        28.5,
        12.2,
        8.0,
        "Context\n$x,\\ h(x)$",
        face=BLUE_SOFT,
        edge=BLUE,
        fontsize=7.3,
        weight="bold",
    )
    mini_tokens(axis, 68.0, 52.3, [r"$y_0$", "M", "M", "M", "M"], face=GRAY, edge=LINE)
    axis.text(86.7, 53.8, r"$z^{(0)}$", fontsize=7.0)
    box(
        axis,
        66.0,
        40.6,
        22.5,
        8.0,
        "Drafter  $q_\\theta$\nP1 · Propose",
        face=BLUE_SOFT,
        edge=BLUE,
        fontsize=8.0,
        weight="bold",
    )
    mini_tokens(axis, 68.0, 34.9, [r"$y_0$", "", "", "", ""], face=BLUE_SOFT, edge=BLUE)
    axis.text(86.7, 36.3, r"$z^{(1)}$", fontsize=7.0)
    box(
        axis,
        65.2,
        21.5,
        24.2,
        10.5,
        "ProposalMix\n$c > \\eta$: use GT\n$c \\leq \\eta$: keep P1",
        face=GOLD_SOFT,
        edge="#D79A2B",
        fontsize=7.3,
        weight="bold",
    )
    mini_tokens(
        axis,
        91.4,
        31.0,
        ["", "", "", ""],
        face=GREEN_SOFT,
        edge=GREEN,
        width=2.1,
    )
    axis.text(95.0, 35.1, "GT", color=GREEN, fontsize=7.0, fontweight="bold")
    mini_tokens(axis, 68.0, 14.3, [r"$y_0$", "", "", "", ""], face=BLUE_SOFT, edge=BLUE)
    axis.text(86.7, 15.7, r"$\tilde{z}^{(1)}$", fontsize=7.0)
    box(
        axis,
        66.0,
        3.8,
        22.5,
        7.0,
        "Drafter  $q_\\theta$\nP2 · Edit",
        face=BLUE_SOFT,
        edge=BLUE,
        fontsize=8.0,
        weight="bold",
    )
    for start, end in (
        ((77.2, 52.1), (77.2, 48.8)),
        ((77.2, 40.4), (77.2, 38.3)),
        ((77.2, 34.7), (77.2, 32.3)),
        ((77.2, 21.3), (77.2, 17.7)),
        ((77.2, 14.1), (77.2, 11.1)),
    ):
        arrow(axis, start, end)
    arrow(axis, (64.2, 32.5), (65.0, 26.6), color=BLUE)
    arrow(axis, (91.2, 32.6), (89.6, 27.2), color=GREEN)
    axis.text(80.2, 33.0, "confidence $c$", fontsize=6.6, color=MUTED)
    axis.text(
        77.3,
        1.6,
        r"Same GT targets · weighted CE  $L=L^{(1)}_{\rm CE}+L^{(2)}_{\rm CE}$",
        fontsize=6.8,
        ha="center",
    )
    save(figure, output_dir, "DEdit_Method_Overview_v3")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    plot_teaser(args.output_dir)
    plot_method_overview(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
