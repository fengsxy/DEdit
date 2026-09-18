# Paper figures

This directory contains self-contained plotting code for every figure asset
referenced by the DEdit paper. The compact JSON inputs contain only the values
needed to render the published plots; raw responses, checkpoints, and profiler
databases remain outside the source release.

Install the lightweight plotting environment and regenerate all figures:

```bash
python -m pip install -r dedit/artifacts/paper_figures/requirements.txt
python dedit/artifacts/paper_figures/render_all.py \
  --output-dir dedit/artifacts/paper_figures/generated
```

The command emits vector PDF and 300-DPI PNG files. The filenames match those
used by the paper.

| Paper figure | Generated asset | Plotting code |
|---|---|---|
| Intro teaser | `DEdit_Figure1_Teaser_v6` | `plot_diagrams.py::plot_teaser` |
| Method overview | `DEdit_Method_Overview_v3` | `plot_diagrams.py::plot_method_overview` |
| Window scaling | `window_scaling_three_methods` | `../window_scaling/plot_window_scaling_three_methods.py` |
| Future-token evidence | `accuracy_acceptance_gap_compact` | `plot_results.py::plot_accuracy_gap` |
| ProposalMix edit gain | `gt_preserve_edit_gain_5l_ce` | `plot_results.py::plot_edit_gain` |
| ProposalMix training dynamics | `gt_preserve_select_dynamics_5l_ce` | `plot_results.py::plot_selection_dynamics` |
| W32 iterative trace | `dedit_w32_iterative_trace` | `plot_results.py::plot_iterative_trace` |
| Future-visibility intervention | `future_visibility_counterfactual` | `plot_results.py::plot_future_visibility` |
| Pass-depth trade-off | `dedit_ce_w32_pass_depth` | `plot_results.py::plot_pass_depth` |
| CUDA Graph enqueue-ahead | `cuda_graph_enqueue_ahead` | `plot_results.py::plot_enqueue_ahead` |

The first two figures are code-drawn schematics. The remaining figures are
rendered from `paper_figure_data.json`, except window scaling, whose eight
released aggregate inputs remain in `../window_scaling/sources/`.
