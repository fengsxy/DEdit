# Released artifacts

This directory contains aggregate, paper-facing outputs only.

- `main/` contains the selected Qwen3-4B and Qwen3-8B W32 P1-P4 summaries for
  greedy decoding and the separately reported temperature-1 protocol.
- `window_scaling/` contains the eight hash-pinned aggregate summaries and the
  plotting script used for the W16/W24/W32 comparison.
- `paper_figures/` contains code, compact public inputs, and generated outputs
  for every figure asset referenced by the DEdit paper.

Raw model responses, benchmark caches, timing traces, and model weights are not
included. `SHA256SUMS` seals every released artifact file.
