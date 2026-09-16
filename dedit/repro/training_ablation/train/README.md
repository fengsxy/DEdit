# Matched 5L training-design ablation

This directory contains the four-cell Qwen3-4B 100K training-design ablation.
It crosses joint M2T+T2T supervision with the ProposalMix input canvas while
holding architecture, data order, proposal checkpoint, initialization,
optimizer schedule, and token-CE weighting fixed.

| Paper row | Internal mode | ProposalMix | Supervision |
|---|---|---:|---|
| Full | `gt_joint_fixed` | yes | M2T + T2T |
| - joint training | `gt_t2t_only` | yes | T2T only |
| - ProposalMix | `joint_fixed` | no | M2T + T2T |
| - both | `t2t_only` | no | T2T only |

Historical code identifiers retain `gt_preserve` for checkpoint compatibility.

## Frozen inputs

- Target: `Qwen/Qwen3-4B`
- Proposal:
  [Qwen3-4B DFlash 100K](https://huggingface.co/liddlefish/Qwen3-4B-DFlash-100K)
- Shared initialization:
  [fresh 5L editor seed 42](https://huggingface.co/liddlefish/Qwen3-4B-DEdit-Fresh-Editor-5L-Seed42)
- Proposal model SHA-256:
  `2c40ecbb74fee5f23614dd552a96f9313e6fddc27e8857b9868009b88ec492bb`
- Fresh editor SHA-256:
  `b2b8c52e70c2525c0aaeddfa66ec6215f086236e3f62d349b8482b668db0a41a`

## Frozen protocol

The model has five draft layers with target layers `[1, 9, 17, 25, 33]`,
window 16, 256 anchors, ProposalMix threshold 0.5, gamma 7, learning rate
`6e-4`, global batch 8, six epochs / 73,326 steps, maximum length 2,048,
BF16 SDPA, seed 42, and anchor seed 314159.

## Launch one cell

Download the proposal and fresh initialization, then launch eight local
processes. Replace the data and output paths as needed.

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  dedit/repro/training_ablation/train/train_matched_objective.py \
  --mode gt_joint_fixed \
  --target-model-path Qwen/Qwen3-4B \
  --target-model-backend hf \
  --proposal-model-path checkpoints/qwen3-4b-dflash-100k \
  --draft-config-path \
    dedit/repro/training_ablation/train/qwen3-4b-dflash-5l5h.json \
  --trainable-init-path checkpoints/fresh-editor-5l-seed42 \
  --train-data-path /path/to/qwen3-4b-100k.jsonl \
  --expected-total-steps 73326 \
  --expected-world-size 8 \
  --expected-global-batch 8 \
  --save-steps 12221,36663,73326 \
  --output-dir outputs/training-ablation/full
```

Run the other three internal modes for the remaining cells. The published
checkpoints and aggregate evaluation are indexed in the sibling `eval/`
directory.
