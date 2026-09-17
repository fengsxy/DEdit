# Qwen3-4B P1-P4 evaluation

This directory reproduces the fixed-depth P1-P4 evaluation of
[Qwen3-4B DEdit W32](https://huggingface.co/liddlefish/Qwen3-4B-DEdit-800K-W32).
The repository may require Hugging Face authentication during release
preparation; its URL will not change when made public.

The frozen target is
[Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B). Its exact revision and the
seven-suite prompt selections are pinned in the bundled `screen.json` and
`full.json` manifests.

```bash
bash dedit/scripts/setup_eval_dependencies.sh
hf download liddlefish/Qwen3-4B-DEdit-800K-W32 \
  --local-dir checkpoints/qwen3-4b-dedit-w32
export DEDIT_QWEN3_4B_W32=$PWD/checkpoints/qwen3-4b-dedit-w32

python dedit/eval/qwen3-4b/verify_setup.py

OUTPUT_ROOT=$PWD/outputs/qwen3-4b \
RUN_KIND=screen \
SUITE=gsm8k \
NPROC_PER_NODE=1 \
bash dedit/eval/qwen3-4b/run_suite.sh
```

Set `NPROC_PER_NODE` to the number of local GPUs. Screen runs use 20 prompts
and 128 generated tokens. Full runs use all 3,405 prompts / 3,485 response
turns, 2,048 generated tokens, and symmetric P1-P4 timing repeats. Run all
seven screen suites, create `screen_summary.json` with
`dedit/scripts/summarize_eval.py --target qwen3-4b --run-kind screen`, and pass
that file as `SCREEN_SUMMARY` to every full suite command.

The W32 checkpoint is a 3,000-update weights-only continuation from W16 with a
fresh optimizer and scheduler. Its machine-readable identity is registered in
`models.json` and the Hugging Face checkpoint manifest.
