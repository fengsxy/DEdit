# Release boundary

## Included

- Exact DEdit training source used by the selected Qwen3-4B W32 checkpoint.
- Compatible Qwen3-4B and Qwen3-8B W16/W32 configs.
- Portable training and continuation launchers.
- Frozen single-request evaluation source and small aggregate summaries.
- Matched training-design and future-visibility analysis code.
- Hashes and lineage needed to identify checkpoints and result summaries.

## Excluded from Git

- Any `.pt`, `.bin`, `.safetensors`, optimizer, RNG, or scheduler state.
- Raw target-aligned training data.
- Full response traces and large profiler outputs.
- Machine credentials, cache files, and absolute-path environment snapshots.
- Week 10-12 agentic work, which belongs in `AgenticSepc`.

## Scientific boundary

The main release is the Qwen3-4B/8B, five-layer, W16-to-W32 DEdit family.
Additional edit passes beyond P2 are inference-time recurrences. Main
single-request timing uses CUDA-Graph drafting and eager target verification.
It must not be described as concurrent draft-target GPU execution.

Mechanism diagnostics do not automatically support production-serving claims.
Checkpoint links are published only after file hashes and model-card lineage
match the frozen records.
