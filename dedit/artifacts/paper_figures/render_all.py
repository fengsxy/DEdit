#!/usr/bin/env python3
"""Regenerate every figure asset referenced by the DEdit paper."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import plot_diagrams
import plot_results

HERE = Path(__file__).resolve().parent
DATA = HERE / "paper_figure_data.json"
WINDOW_SCRIPT = HERE.parent / "window_scaling" / "plot_window_scaling_three_methods.py"
EXPECTED_STEMS = (
    "DEdit_Figure1_Teaser_v6",
    "DEdit_Method_Overview_v3",
    "window_scaling_three_methods",
    "accuracy_acceptance_gap_compact",
    "gt_preserve_edit_gain_5l_ce",
    "gt_preserve_select_dynamics_5l_ce",
    "dedit_w32_iterative_trace",
    "future_visibility_counterfactual",
    "dedit_ce_w32_pass_depth",
    "cuda_graph_enqueue_ahead",
)


def load_module(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("dedit_window_scaling", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load plotting module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_outputs(output_dir: Path) -> None:
    missing = []
    for stem in EXPECTED_STEMS:
        for suffix in (".pdf", ".png"):
            path = output_dir / f"{stem}{suffix}"
            if not path.is_file() or path.stat().st_size == 0:
                missing.append(str(path))
    if missing:
        raise RuntimeError("missing generated figure files:\n" + "\n".join(missing))


def render(output_dir: Path) -> None:
    data = json.loads(DATA.read_text(encoding="utf-8"))
    plot_diagrams.plot_teaser(output_dir)
    plot_diagrams.plot_method_overview(output_dir)
    plot_results.render_all(data, output_dir)

    window = load_module(WINDOW_SCRIPT)
    window.render(
        window.load_data(),
        output_dir / "window_scaling_three_methods",
    )
    verify_outputs(output_dir)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=HERE / "generated",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="validate that all expected PDF and PNG files already exist",
    )
    args = parser.parse_args()
    if args.check_only:
        verify_outputs(args.output_dir)
    else:
        render(args.output_dir)
    print(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
