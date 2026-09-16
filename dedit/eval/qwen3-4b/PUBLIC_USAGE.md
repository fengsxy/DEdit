# Public checkpoint usage

This directory preserves the Qwen3-4B frozen evaluation harness. Set:

```bash
export DEDIT_QWEN3_4B_W32=/path/to/DEdit-Qwen3-4B-W32
export UE_TARGET_PATH=/path/to/qwen3-4b-revision-1cfa9a7
export UE_RUNNER_DIR=/path/to/pinned-runner
export UE_PINNED_REPO=/path/to/pinned-dflash-source
export EVAL_MODEL_KEY=ce_w32
```

Then invoke `w32_unified_eval.py` with the same subcommands accepted by
`unified_eval.py`. Keep the pinned target revision and source pin unchanged
when reproducing the released numbers.
