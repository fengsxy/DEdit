#!/usr/bin/env python3
"""Plot compact W16/W24/W32 scaling with direct method labels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT_STEM = HERE / "window_scaling_three_methods"

SOURCES = {
    "dflash_w16": (
        HERE / "sources/dflash_w16.json",
        "59a09bec5a069ecac15817e629ece09c53d1d6b17c7f349ca6697f81f63d3343",
    ),
    "dflash_w24": (
        HERE / "sources/dflash_w24.json",
        "528211580fd80ad4e1fec40c576cf087a7db2c0b69f3347e2fcb9f14090fb878",
    ),
    "dflash_w32": (
        HERE / "sources/dflash_w32.json",
        "285f3c61f0e641933a2073ee98b17631d1b104c9a4c1cc2f1db9405defc3dce6",
    ),
    "domino_w16": (
        HERE / "sources/domino_w16.json",
        "05b1f410078d541118c89cd8704d4e7794f12fece30b633a326141e4c5b2e73d",
    ),
    "domino_w24": (
        HERE / "sources/domino_w24.json",
        "f8c91292215a8c2abe94044f6602be4895eb0afb0e1e066abfa46aaee2ade187",
    ),
    "domino_w32": (
        HERE / "sources/domino_w32.json",
        "01621a30c11d2b0cb1326515b2b075d98534909de2b508610f98caa38ba03f3b",
    ),
    "dedit_w16": (
        HERE / "sources/dedit_w16.json",
        "056f4895e82e597ecbeb0f2bf1a5392b0c1fd11551039fb80ece8e83b7e1b307",
    ),
    "dedit_w24_w32": (
        HERE / "sources/dedit_w24_w32.json",
        "df6a62a0bf3dc52819c895acd3954276ae3208b4ca693ca50ef5bd1a80cfc44e",
    ),
}

WINDOW_LABELS = ("W16", "W24", "W32")
STYLE = {
    "DFlash CE (P1)": {
        "color": "#6B7280",
        "marker": "o",
        "linestyle": (0, (1.5, 1.5)),
        "linewidth": 1.6,
        "markersize": 5.2,
        "alpha": 0.88,
    },
    "Domino CE (P1)": {
        "color": "#B64342",
        "marker": "s",
        "linestyle": (0, (5, 2)),
        "linewidth": 1.7,
        "markersize": 5.2,
        "alpha": 0.90,
    },
    "DEdit CE (P3)": {
        "color": "#0F4D92",
        "marker": "D",
        "linestyle": "-",
        "linewidth": 2.7,
        "markersize": 6.2,
        "alpha": 1.0,
    },
}
DISPLAY_LABELS = {
    "DFlash CE (P1)": "DFlash P1",
    "Domino CE (P1)": "Domino P1",
    "DEdit CE (P3)": "DEdit P3",
}
INK = "#272727"
GRID = "#E2E5E9"
SPINE = "#AAB0B8"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_source(name: str) -> dict[str, Any]:
    path, expected_hash = SOURCES[name]
    actual_hash = sha256_file(path)
    if actual_hash != expected_hash:
        raise RuntimeError(
            f"{name}: summary hash changed: {actual_hash} != {expected_hash}"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    protocol = payload["protocol"]
    if int(protocol["max_new_tokens"]) != 2048:
        raise RuntimeError(f"{name}: expected 2048-token evaluation")
    temperatures = [
        float(protocol[key])
        for key in ("temperature", "target_temperature", "proposal_temperature")
        if key in protocol
    ]
    if not temperatures or any(value != 0.0 for value in temperatures):
        raise RuntimeError(f"{name}: expected greedy evaluation")
    if bool(protocol["enable_thinking"]):
        raise RuntimeError(f"{name}: expected enable_thinking=False")
    return payload


def load_data() -> dict[str, np.ndarray]:
    dflash_w16 = load_source("dflash_w16")
    dflash_w24 = load_source("dflash_w24")
    dflash_w32 = load_source("dflash_w32")
    domino_w16 = load_source("domino_w16")
    domino_w24 = load_source("domino_w24")
    domino_w32 = load_source("domino_w32")
    dedit_w16 = load_source("dedit_w16")
    dedit_w24_w32 = load_source("dedit_w24_w32")

    values = {
        "DFlash CE (P1)": np.asarray(
            [
                dflash_w16["macro"]["cells"]["dflash_ce_w16"]["tau"],
                dflash_w24["macro"]["models"]["dflash_w24"]["tau"],
                dflash_w32["macro"]["cells"]["dflash_ce_w32_direct"]["tau"],
            ],
            dtype=float,
        ),
        "Domino CE (P1)": np.asarray(
            [
                domino_w16["macro"]["cells"]["domino_ce_w16"]["tau"],
                domino_w24["macro"]["cells"]["domino_ce_w24_3k"]["tau"],
                domino_w32["macro"]["cells"]["domino_ce_w32_direct"]["tau"],
            ],
            dtype=float,
        ),
        "DEdit CE (P3)": np.asarray(
            [
                dedit_w16["macro"]["pass3"]["tau"],
                dedit_w24_w32["macro"]["w24_step3000"]["pass3"]["tau"],
                dedit_w24_w32["macro"]["w32_direct"]["pass3"]["tau"],
            ],
            dtype=float,
        ),
    }
    for label, series in values.items():
        if series.shape != (3,) or not np.all(np.isfinite(series)):
            raise RuntimeError(f"{label}: invalid window series")
    return values


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.2,
            "axes.labelsize": 8.4,
            "axes.linewidth": 1.0,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 7.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def validate_text_inside_figure(
    figure: plt.Figure,
    text_artists: list[plt.Text],
) -> None:
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    figure_bbox = figure.bbox
    for artist in text_artists:
        bbox = artist.get_window_extent(renderer=renderer)
        if (
            bbox.x0 < figure_bbox.x0
            or bbox.y0 < figure_bbox.y0
            or bbox.x1 > figure_bbox.x1
            or bbox.y1 > figure_bbox.y1
        ):
            raise RuntimeError(f"text outside figure bounds: {artist.get_text()}")


def render(
    values: dict[str, np.ndarray],
    output_stem: Path = OUTPUT_STEM,
) -> None:
    apply_style()
    figure, axis = plt.subplots(figsize=(3.05, 1.78))
    x = np.arange(3, dtype=float)
    direct_labels: list[plt.Text] = []

    for label, series in values.items():
        style = STYLE[label]
        axis.plot(
            x,
            series,
            color=style["color"],
            linewidth=style["linewidth"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            markersize=style["markersize"],
            markerfacecolor=style["color"],
            markeredgecolor="white",
            markeredgewidth=0.8,
            alpha=style["alpha"],
            zorder=4 if label == "DEdit CE (P3)" else 3,
        )
        direct_labels.append(
            axis.text(
                2.10,
                series[-1],
                DISPLAY_LABELS[label],
                color=style["color"],
                fontsize=7.4,
                fontweight="bold" if label == "DEdit CE (P3)" else "normal",
                ha="left",
                va="center",
                clip_on=False,
            )
        )

    dedit = values["DEdit CE (P3)"]
    direct_labels.append(
        axis.text(
            0.03,
            0.97,
            rf"DEdit P3: ${dedit[0]:.2f} \rightarrow {dedit[-1]:.2f}$",
            transform=axis.transAxes,
            color=STYLE["DEdit CE (P3)"]["color"],
            fontsize=7.6,
            fontweight="bold",
            ha="left",
            va="top",
        )
    )

    axis.set_xlim(-0.12, 2.82)
    axis.set_ylim(5.72, 7.84)
    axis.set_yticks([5.8, 6.4, 7.0, 7.6])
    axis.set_xticks(x, WINDOW_LABELS)
    axis.set_ylabel(r"Mean token advance $\tau$")
    axis.grid(axis="y", color=GRID, linewidth=0.65, zorder=0)
    axis.spines["left"].set_color(SPINE)
    axis.spines["bottom"].set_color(SPINE)
    axis.tick_params(axis="x", length=0, pad=4)
    axis.tick_params(axis="y", length=2.5, color=SPINE)

    figure.subplots_adjust(
        left=0.20,
        right=0.985,
        bottom=0.23,
        top=0.97,
    )
    validate_text_inside_figure(figure, direct_labels)

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        metadata = None
        if suffix == "pdf":
            metadata = {
                "Title": output_stem.name,
                "Creator": "DEdit paper figure code",
                "CreationDate": None,
                "ModDate": None,
            }
        figure.savefig(
            output_stem.with_suffix(f".{suffix}"),
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.04,
            facecolor="white",
            metadata=metadata,
        )
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-stem",
        type=Path,
        default=OUTPUT_STEM,
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    render(load_data(), args.output_stem)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
