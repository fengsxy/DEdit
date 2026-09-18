#!/usr/bin/env python3
"""Render the data-backed figures used by the DEdit paper."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle

INK = "#252A31"
MUTED = "#667085"
LINE = "#AAB2BD"
BLUE = "#0F4D92"
BLUE_2 = "#3979B7"
BLUE_SOFT = "#DCE9F4"
GREEN = "#2D7D56"
GREEN_SOFT = "#DDF3DE"
RED = "#B64342"
RED_SOFT = "#F6CFCB"
GOLD = "#956700"
GOLD_SOFT = "#FFF5D8"
GRAY = "#CFCECE"
GRAY_DARK = "#767676"
GRID = "#E0E3E7"
WHITE = "#FFFFFF"


def setup_style(font_size: float = 8.5) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": font_size,
            "axes.labelsize": font_size + 0.4,
            "axes.linewidth": 0.95,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "xtick.labelsize": font_size - 0.5,
            "ytick.labelsize": font_size - 0.5,
            "legend.fontsize": font_size - 0.7,
            "legend.frameon": False,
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
        pad_inches=0.03,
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
        pad_inches=0.03,
        facecolor=WHITE,
    )
    plt.close(figure)


def vector(section: dict[str, Any], name: str, length: int) -> np.ndarray:
    values = np.asarray(section[name], dtype=float)
    if values.shape != (length,) or not np.all(np.isfinite(values)):
        raise RuntimeError(f"{name}: expected {length} finite values")
    return values


def plot_accuracy_gap(data: dict[str, Any], output_dir: Path) -> None:
    setup_style(8.0)
    gaps = vector(data, "gaps", 15)
    rounds = vector(data, "rounds", 15)
    delta = vector(data, "delta", 15)
    low = vector(data, "low", 15)
    high = vector(data, "high", 15)
    if not np.array_equal(gaps, np.arange(15)):
        raise RuntimeError("accuracy-gap bins must be 0 through 14")
    if int(rounds.sum()) + int(data["no_rejection_rounds"]) != int(
        data["eligible_rounds"]
    ):
        raise RuntimeError("accuracy-gap round counts do not close")
    if np.any(low > delta) or np.any(delta > high):
        raise RuntimeError("accuracy-gap estimate lies outside its interval")

    share = 100.0 * rounds / float(data["eligible_rounds"])
    areas = 12.0 + 1.6 * share
    figure, axis = plt.subplots(figsize=(3.05, 1.54))
    axis.axhline(0, color=GRAY_DARK, linewidth=0.85, zorder=0)
    axis.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    axis.fill_between(gaps, low, high, color=BLUE_2, alpha=0.20, linewidth=0)
    axis.plot(gaps, delta, color=BLUE, linewidth=1.8)
    positive = delta >= 0
    axis.scatter(
        gaps[positive],
        delta[positive],
        s=areas[positive],
        color=BLUE,
        edgecolor=WHITE,
        linewidth=0.55,
        zorder=3,
    )
    axis.scatter(
        gaps[~positive],
        delta[~positive],
        s=areas[~positive],
        color=RED,
        edgecolor=WHITE,
        linewidth=0.55,
        zorder=3,
    )
    axis.text(
        0.03,
        0.96,
        "DEdit P2 \N{MINUS SIGN} Domino",
        transform=axis.transAxes,
        fontsize=7.6,
        fontweight="bold",
        ha="left",
        va="top",
    )
    axis.text(0.05, 0.20, "\N{MINUS SIGN}0.02", color=RED, fontsize=7.0)
    axis.text(
        13.72,
        2.76,
        "+2.65",
        color=BLUE,
        fontsize=7.0,
        fontweight="bold",
        ha="right",
    )
    axis.set_xlabel("Correct future tokens", labelpad=2.5)
    axis.set_ylabel(r"$\Delta$ accepted tokens", labelpad=3.0)
    axis.set_xlim(-0.35, 14.35)
    axis.set_ylim(-0.30, 4.02)
    axis.set_xticks(np.arange(0, 15, 2))
    axis.set_yticks([0, 1, 2, 3, 4])
    axis.tick_params(length=2.4, width=0.75, pad=2.0)
    axis.spines["left"].set_color(LINE)
    axis.spines["bottom"].set_color(LINE)
    figure.subplots_adjust(left=0.205, right=0.985, bottom=0.245, top=0.97)
    save(figure, output_dir, "accuracy_acceptance_gap_compact")


def plot_edit_gain(data: dict[str, Any], output_dir: Path) -> None:
    setup_style(8.5)
    support = vector(data, "gain_support", 31).astype(int)
    without = 100.0 * vector(data, "pmf_without", 31)
    with_mix = 100.0 * vector(data, "pmf_with", 31)
    if not np.array_equal(support, np.arange(-15, 16)):
        raise RuntimeError("edit-gain support must be -15 through 15")
    if not np.isclose(without.sum(), 100.0) or not np.isclose(with_mix.sum(), 100.0):
        raise RuntimeError("edit-gain distributions must sum to one")

    labels = [
        "≤−5",
        "−4",
        "−3",
        "−2",
        "−1",
        "+1",
        "+2",
        "+3",
        "+4",
        "+5",
        "+6",
        "+7",
        "≥+8",
    ]
    masks = [
        support <= -5,
        support == -4,
        support == -3,
        support == -2,
        support == -1,
        support == 1,
        support == 2,
        support == 3,
        support == 4,
        support == 5,
        support == 6,
        support == 7,
        support >= 8,
    ]
    binned_without = np.asarray([without[mask].sum() for mask in masks])
    binned_with = np.asarray([with_mix[mask].sum() for mask in masks])
    positions = np.arange(len(labels), dtype=float)

    figure, axis = plt.subplots(figsize=(3.35, 1.95))
    axis.axvspan(-0.5, 4.5, color=RED_SOFT, alpha=0.30, linewidth=0)
    axis.axvspan(4.5, len(labels) - 0.5, color=GREEN_SOFT, alpha=0.35, linewidth=0)
    width = 0.36
    axis.bar(
        positions - width / 2,
        binned_without,
        width=width,
        color=WHITE,
        edgecolor=GRAY_DARK,
        linewidth=0.9,
        label=f"No ProposalMix (<0: {100 * data['negative_rate_without']:.1f}%)",
        zorder=3,
    )
    axis.bar(
        positions + width / 2,
        binned_with,
        width=width,
        color=BLUE,
        edgecolor=BLUE,
        linewidth=0.8,
        label=f"ProposalMix (<0: {100 * data['negative_rate_with']:.1f}%)",
        zorder=3,
    )
    axis.axvline(4.5, color=WHITE, linewidth=1.2, zorder=1)
    axis.grid(axis="y", color=GRID, linewidth=0.5, zorder=0)
    axis.set_xlabel(r"Accepted-token change, $A_{\mathrm{P2}}-A_{\mathrm{P1}}$")
    axis.set_ylabel("Proportion (%)")
    axis.set_xlim(-0.55, len(labels) - 0.45)
    axis.set_ylim(0, 16)
    axis.set_yticks([0, 4, 8, 12, 16])
    axis.set_xticks(positions, labels)
    axis.tick_params(length=2.8, width=0.75)
    axis.tick_params(axis="x", labelsize=6.7, pad=2.0)
    axis.legend(loc="upper right", handlelength=1.0, borderaxespad=0.25)
    figure.subplots_adjust(left=0.145, right=0.985, bottom=0.255, top=0.965)
    save(figure, output_dir, "gt_preserve_edit_gain_5l_ce")


def plot_selection_dynamics(data: dict[str, Any], output_dir: Path) -> None:
    setup_style(8.4)
    steps = vector(data, "steps", 4)
    x = steps / 1000.0
    p1 = 100.0 * vector(data, "p1_accuracy", 4)
    selection = 100.0 * vector(data, "selection_rate", 4)
    overwrite = 100.0 * vector(data, "overwrite_rate", 4)
    if not np.array_equal(steps.astype(int), [0, 12221, 36663, 73326]):
        raise RuntimeError("unexpected ProposalMix checkpoint steps")

    figure, axis = plt.subplots(figsize=(3.35, 2.05))
    axis.plot(
        x,
        p1,
        color="#4D4D4D",
        linewidth=1.5,
        linestyle=(0, (3, 2)),
        marker="o",
        markersize=3.8,
        markerfacecolor=WHITE,
        markeredgewidth=1.0,
        label="P1 accuracy",
    )
    axis.plot(
        x,
        selection,
        color=BLUE,
        linewidth=2.0,
        marker="o",
        markersize=4.2,
        label="GT selection",
    )
    axis.plot(
        x,
        overwrite,
        color=RED,
        linewidth=2.0,
        marker="s",
        markersize=4.0,
        label="Actual overwrite",
    )
    axis.grid(axis="y", color=GRID, linewidth=0.55)
    axis.set_ylabel("Token rate (%)")
    axis.set_xlabel("Checkpoint step")
    axis.set_ylim(0, 60)
    axis.set_xticks(x, ["0", "12K", "36K", "73K"])
    axis.set_yticks(np.arange(0, 61, 10))
    axis.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        columnspacing=0.8,
        handlelength=1.6,
        fontsize=7.0,
    )
    figure.subplots_adjust(left=0.16, right=0.98, bottom=0.20, top=0.84)
    save(figure, output_dir, "gt_preserve_select_dynamics_5l_ce")


def prefix_matches(tokens: list[str], target: list[str]) -> int:
    count = 0
    for token, reference in zip(tokens, target):
        if token != reference:
            break
        count += 1
    return count


def visible_token(token: str) -> str:
    return token.replace(" ", "\N{MIDDLE DOT}").replace("\n", r"\n") or "[empty]"


def plot_iterative_trace(data: dict[str, Any], output_dir: Path) -> None:
    setup_style(7.2)
    target = data["target"]
    stages = data["stages"]
    if int(data["block_size"]) != 32 or len(target) != 31:
        raise RuntimeError("iterative trace must contain 31 W32 proposal slots")
    if [stage["accepted"] for stage in stages] != [8, 18, 30]:
        raise RuntimeError("unexpected iterative-trace prefix lengths")
    for stage in stages:
        if len(stage["tokens"]) != len(target):
            raise RuntimeError("iterative trace contains an incomplete stage")
        if prefix_matches(stage["tokens"], target) != int(stage["accepted"]):
            raise RuntimeError("stored iterative-trace acceptance is inconsistent")

    figure, axes = plt.subplots(3, 1, figsize=(7.10, 3.72), dpi=300)
    for axis, (start, stop) in zip(axes, ((0, 10), (10, 20), (20, 31))):
        width = stop - start
        axis.set_xlim(-2.25, width)
        axis.set_ylim(-0.05, 4.25)
        axis.axis("off")
        axis.text(
            -2.18,
            3.92,
            f"Slots {start + 1}-{stop}",
            fontsize=6.7,
            fontweight="bold",
            va="center",
        )
        for local, position in enumerate(range(start, stop)):
            axis.text(
                local + 0.50,
                3.92,
                str(position + 1),
                fontsize=5.7,
                color=MUTED,
                ha="center",
                va="center",
            )
        rows: list[tuple[str, list[str], int | None]] = [
            ("Target", target, None),
            *[
                (
                    f"{stage['label']}  {stage['accepted']}/31",
                    stage["tokens"],
                    int(stage["accepted"]),
                )
                for stage in stages
            ],
        ]
        for (label, tokens, accepted), y in zip(rows, [3.05, 2.08, 1.11, 0.14]):
            axis.text(
                -2.18,
                y + 0.345,
                label,
                fontsize=6.5,
                fontweight="bold",
                color=GOLD if accepted is None else INK,
                va="center",
            )
            for local, position in enumerate(range(start, stop)):
                if accepted is None:
                    face, edge, text_color = GOLD_SOFT, GOLD, INK
                elif position < accepted:
                    face, edge, text_color = GREEN_SOFT, GREEN, INK
                elif position == accepted:
                    face, edge, text_color = RED_SOFT, RED, RED
                elif tokens[position] == target[position]:
                    face, edge, text_color = BLUE_SOFT, BLUE, BLUE
                else:
                    face, edge, text_color = "#F2F4F7", "#B6BDC7", MUTED
                axis.add_patch(
                    Rectangle(
                        (local + 0.035, y),
                        0.93,
                        0.69,
                        facecolor=face,
                        edgecolor=edge,
                        linewidth=0.8,
                    )
                )
                shown = visible_token(tokens[position])
                size = 5.9 if len(shown) <= 9 else 5.0
                axis.text(
                    local + 0.50,
                    y + 0.345,
                    shown,
                    fontsize=size,
                    fontfamily="DejaVu Sans Mono",
                    fontweight="bold" if edge in {GREEN, RED} else "normal",
                    color=text_color,
                    ha="center",
                    va="center",
                )
    figure.legend(
        handles=[
            Patch(facecolor=GREEN_SOFT, edgecolor=GREEN, label="accepted prefix"),
            Patch(facecolor=RED_SOFT, edgecolor=RED, label="first rejection"),
            Patch(facecolor=BLUE_SOFT, edgecolor=BLUE, label="later target match"),
            Patch(facecolor="#F2F4F7", edgecolor="#B6BDC7", label="other suffix"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=4,
        frameon=False,
        fontsize=6.5,
        columnspacing=1.5,
    )
    figure.subplots_adjust(
        left=0.012,
        right=0.995,
        top=0.992,
        bottom=0.105,
        hspace=0.11,
    )
    save(figure, output_dir, "dedit_w32_iterative_trace")


def plot_future_visibility(data: dict[str, Any], output_dir: Path) -> None:
    setup_style(9.0)
    count = int(data["proposal_tokens"])
    gaps = vector(data, "gaps", count)
    rounds = vector(data, "rounds", count)
    if not np.array_equal(gaps, np.arange(count)):
        raise RuntimeError("future-visibility bins must cover all proposal slots")
    if int(rounds.sum()) + int(data["no_rejection_rounds"]) != int(
        data["eligible_rounds"]
    ):
        raise RuntimeError("future-visibility round counts do not close")
    share = 100.0 * rounds / float(data["eligible_rounds"])
    no_rejection_share = (
        100.0 * float(data["no_rejection_rounds"]) / float(data["eligible_rounds"])
    )
    series = {
        "P2 (same P1 input)": (
            vector(data, "p2_point", count),
            vector(data, "p2_low", count),
            vector(data, "p2_high", count),
            BLUE,
            "o",
            "-",
            -0.075,
        ),
        "P3 (iterative)": (
            vector(data, "p3_point", count),
            vector(data, "p3_low", count),
            vector(data, "p3_high", count),
            RED,
            "s",
            (0, (4, 2)),
            0.075,
        ),
    }
    for point, low, high, *_ in series.values():
        if np.any(low > point) or np.any(point > high):
            raise RuntimeError("future-visibility estimate lies outside interval")

    no_rejection_x = float(gaps.max()) + 1.35
    figure, effect = plt.subplots(figsize=(6.8, 3.25))
    prevalence = effect.twinx()
    prevalence.set_zorder(0)
    effect.set_zorder(1)
    effect.patch.set_visible(False)
    prevalence.bar(
        gaps,
        share,
        width=0.74,
        color=GRAY,
        edgecolor=GRAY_DARK,
        linewidth=0.45,
        alpha=0.48,
    )
    prevalence.bar(
        no_rejection_x,
        no_rejection_share,
        width=0.74,
        color=WHITE,
        edgecolor=GRAY_DARK,
        linewidth=0.65,
        hatch="///",
    )
    prevalence.set_ylim(0, max(share.max(), no_rejection_share) * 1.18)
    prevalence.set_ylabel("Share of eligible rounds (%)", color=GRAY_DARK)
    prevalence.tick_params(axis="y", colors=GRAY_DARK)
    prevalence.spines["right"].set_visible(True)
    prevalence.spines["right"].set_color(GRAY_DARK)

    for label, (point, low, high, color, marker, linestyle, offset) in series.items():
        x = gaps + offset
        effect.errorbar(
            x,
            point,
            yerr=np.vstack((point - low, high - point)),
            fmt="none",
            ecolor=color,
            elinewidth=1.0,
            capsize=1.8,
            alpha=0.65,
        )
        effect.plot(
            x,
            point,
            color=color,
            linewidth=1.65,
            linestyle=linestyle,
            marker=marker,
            markersize=4.2,
            markeredgecolor=WHITE,
            markeredgewidth=0.55,
            label=label,
        )
    effect.axhline(0, color=INK, linewidth=0.8)
    effect.set_xlim(-0.5, no_rejection_x + 0.55)
    effect.set_ylim(-0.85, 2.75)
    effect.set_ylabel("Bidirectional - causal accepted tokens")
    effect.set_xlabel("Correct P1 tokens after first rejection")
    effect.grid(axis="y", color=GRID, linewidth=0.5)
    effect.set_xticks(
        np.append(gaps, no_rejection_x),
        [str(int(gap)) for gap in gaps] + [f"All {count}\naccepted"],
    )
    effect.legend(loc="upper left", ncol=2, handlelength=2.6)
    figure.subplots_adjust(left=0.105, right=0.895, top=0.97, bottom=0.20)
    save(figure, output_dir, "future_visibility_counterfactual")


def draw_metric(
    axis: plt.Axes,
    passes: np.ndarray,
    values: np.ndarray,
    *,
    title: str,
    ylabel: str,
    value_format: str,
) -> None:
    axis.plot(
        passes,
        values,
        color=BLUE,
        linewidth=2.0,
        marker="o",
        markersize=5.8,
        markeredgecolor=WHITE,
        markeredgewidth=0.7,
    )
    axis.scatter(3, values[2], s=50, color=GREEN, edgecolor=WHITE, linewidth=0.8)
    axis.set_title(title, fontweight="semibold")
    axis.set_xlabel("Inference pass")
    axis.set_ylabel(ylabel)
    axis.set_xticks(passes, [f"P{int(value)}" for value in passes])
    axis.grid(axis="y", color=GRID, linewidth=0.6)
    span = float(values.max() - values.min())
    axis.set_ylim(values.min() - 0.22 * span, values.max() + 0.28 * span)
    for x, value in zip(passes, values):
        axis.annotate(
            value_format.format(value),
            (x, value),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=GREEN if x == 3 else INK,
            fontsize=8.8,
            fontweight="semibold" if x == 3 else "normal",
        )


def plot_pass_depth(data: dict[str, Any], output_dir: Path) -> None:
    setup_style(10.0)
    passes = vector(data, "passes", 4)
    tau = vector(data, "tau", 4)
    speedup = vector(data, "speedup", 4)
    if not np.array_equal(passes, [1, 2, 3, 4]):
        raise RuntimeError("pass-depth figure expects P1 through P4")
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.75))
    draw_metric(
        axes[0],
        passes,
        speedup,
        title="(a) End-to-end speedup",
        ylabel="Speedup over target-only",
        value_format="{:.3f}x",
    )
    draw_metric(
        axes[1],
        passes,
        tau,
        title=r"(b) Mean token advance $\tau$",
        ylabel=r"$\tau$",
        value_format="{:.3f}",
    )
    figure.subplots_adjust(left=0.09, right=0.985, bottom=0.21, top=0.88, wspace=0.30)
    save(figure, output_dir, "dedit_ce_w32_pass_depth")


def lane(
    axis: plt.Axes,
    y: float,
    label: str,
    segments: list[tuple[float, float, str, str]],
) -> None:
    height = 0.34
    axis.add_patch(
        Rectangle(
            (0.8, y - height / 2), 9.4, height, facecolor="#F4F5F7", edgecolor="none"
        )
    )
    axis.text(0.62, y, label, ha="right", va="center", fontsize=7.0, color=MUTED)
    for start, end, color, text in segments:
        axis.add_patch(
            Rectangle(
                (start, y - height / 2),
                end - start,
                height,
                facecolor=color,
                edgecolor=WHITE,
                linewidth=0.5,
            )
        )
        axis.text(
            (start + end) / 2,
            y,
            text,
            fontsize=6.5,
            color=WHITE if color in {GREEN, BLUE_2} else INK,
            ha="center",
            va="center",
        )


def draw_enqueue_mechanism(axis: plt.Axes) -> None:
    axis.set_title("(a) Host submission order", loc="left", pad=5)
    axis.set_xlim(-0.55, 10.4)
    axis.set_ylim(0.15, 5.3)
    axis.axis("off")
    axis.text(-0.5, 4.78, "No barrier", fontsize=7.5, fontweight="bold")
    lane(
        axis,
        4.15,
        "CPU",
        [(0.8, 1.65, GREEN, "replay"), (1.65, 5.15, BLUE_SOFT, "enqueue target")],
    )
    lane(
        axis,
        3.48,
        "GPU",
        [
            (1.05, 5.35, "#D97962", "draft graph"),
            (5.35, 9.45, BLUE_2, "target kernels"),
        ],
    )
    axis.text(-0.5, 2.43, "Forced barrier", fontsize=7.5, fontweight="bold")
    lane(
        axis,
        1.8,
        "CPU",
        [
            (0.8, 1.65, GREEN, "replay"),
            (1.65, 5.35, "#FBE8CF", "blocked"),
            (5.35, 8.85, BLUE_SOFT, "enqueue target"),
        ],
    )
    lane(
        axis,
        1.13,
        "GPU",
        [(1.05, 5.35, "#D97962", "draft graph"), (5.8, 9.9, BLUE_2, "target kernels")],
    )
    axis.add_patch(
        FancyArrowPatch(
            (5.1, 4.4),
            (5.1, 3.72),
            arrowstyle="-|>",
            mutation_scale=8,
            color=MUTED,
            linewidth=0.9,
        )
    )


def plot_enqueue_ahead(data: dict[str, Any], output_dir: Path) -> None:
    setup_style(8.0)
    labels = list(data["labels"])
    size = len(labels)
    draft = vector(data, "draft_ms", size)
    compute = vector(data, "target_compute_ms", size)
    wait = vector(data, "target_wait_ms", size)
    total = vector(data, "round_span_ms", size)
    if int(data["target_operation_count"]) != 2294:
        raise RuntimeError("unexpected target operation count")
    if not np.allclose(draft + compute + wait, total, atol=1e-3):
        raise RuntimeError("enqueue-ahead components do not close")

    figure = plt.figure(figsize=(7.15, 2.85))
    grid = figure.add_gridspec(
        1,
        2,
        width_ratios=(1.15, 1.0),
        left=0.035,
        right=0.995,
        bottom=0.16,
        top=0.92,
        wspace=0.15,
    )
    draw_enqueue_mechanism(figure.add_subplot(grid[0, 0]))
    axis = figure.add_subplot(grid[0, 1])
    x = np.arange(size)
    axis.set_title("(b) Measured H100 execution", loc="left", pad=5)
    axis.bar(x, wait, width=0.58, color="#D8DDE3", edgecolor=WHITE, linewidth=0.5)
    axis.bar(
        x,
        compute,
        width=0.58,
        bottom=wait,
        color=BLUE_2,
        edgecolor=WHITE,
        linewidth=0.5,
    )
    target_span = wait + compute
    axis.bar(
        x,
        draft,
        width=0.58,
        bottom=target_span,
        color="#D97962",
        edgecolor=WHITE,
        linewidth=0.5,
    )
    axis.plot(
        x,
        total,
        color=INK,
        marker="o",
        markersize=3.4,
        markerfacecolor=WHITE,
        markeredgewidth=0.9,
        linewidth=1.2,
    )
    axis.set_xlim(-0.65, size - 0.35)
    axis.set_ylim(0, 80)
    axis.set_xticks(x, labels)
    axis.set_yticks([0, 20, 40, 60])
    axis.set_ylabel("Time (ms)", labelpad=3)
    axis.grid(axis="y", color=GRID, linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(
        handles=[
            Patch(facecolor="#D8DDE3", label="Target wait"),
            Patch(facecolor=BLUE_2, label="Target compute"),
            Patch(facecolor="#D97962", label="Draft compute"),
            Line2D(
                [0],
                [0],
                color=INK,
                marker="o",
                markerfacecolor=WHITE,
                linewidth=1.2,
                label="Complete round",
            ),
        ],
        loc="upper left",
        ncol=2,
        columnspacing=0.9,
        handlelength=1.2,
        bbox_to_anchor=(-0.02, 1.01),
    )
    save(figure, output_dir, "cuda_graph_enqueue_ahead")


def render_all(data: dict[str, Any], output_dir: Path) -> None:
    if int(data.get("schema_version", 0)) != 1:
        raise RuntimeError("unsupported paper figure data schema")
    plot_accuracy_gap(data["accuracy_acceptance_gap"], output_dir)
    plot_edit_gain(data["proposal_mix_edit_gain"], output_dir)
    plot_selection_dynamics(data["proposal_mix_dynamics"], output_dir)
    plot_iterative_trace(data["iterative_trace"], output_dir)
    plot_future_visibility(data["future_visibility"], output_dir)
    plot_pass_depth(data["pass_depth"], output_dir)
    plot_enqueue_ahead(data["enqueue_ahead"], output_dir)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    render_all(json.loads(args.data.read_text(encoding="utf-8")), args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
