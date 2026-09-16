# Matched 5L training-design evaluation

This directory evaluates the four Qwen3-4B 100K cells under one fixed
seven-suite protocol. Public prose uses ProposalMix; historical JSON keys and
training modes retain `gt_preserve` for checkpoint compatibility.

## Checkpoints

- Proposal:
  [DFlash 100K](https://huggingface.co/liddlefish/Qwen3-4B-DFlash-100K)
- [Full](https://huggingface.co/liddlefish/Qwen3-4B-DEdit-100K-Ablation-Full)
- [Minus joint](https://huggingface.co/liddlefish/Qwen3-4B-DEdit-100K-Ablation-Minus-Joint)
- [Minus ProposalMix](https://huggingface.co/liddlefish/Qwen3-4B-DEdit-100K-Ablation-Minus-ProposalMix)
- [Minus both](https://huggingface.co/liddlefish/Qwen3-4B-DEdit-100K-Ablation-Minus-Both)

Download them into the relative locations recorded by `methods.json`, or edit
that file to use equivalent local paths. The repository IDs remain unchanged
when the currently private checkpoints become public.

```bash
hf download liddlefish/Qwen3-4B-DFlash-100K \
  --local-dir checkpoints/qwen3-4b-dflash-100k
hf download liddlefish/Qwen3-4B-DEdit-100K-Ablation-Full \
  --local-dir checkpoints/training-ablation/full
hf download liddlefish/Qwen3-4B-DEdit-100K-Ablation-Minus-Joint \
  --local-dir checkpoints/training-ablation/minus-joint
hf download liddlefish/Qwen3-4B-DEdit-100K-Ablation-Minus-ProposalMix \
  --local-dir checkpoints/training-ablation/minus-proposalmix
hf download liddlefish/Qwen3-4B-DEdit-100K-Ablation-Minus-Both \
  --local-dir checkpoints/training-ablation/minus-both
```

## Protocol

All cells use the pinned
[Qwen3-4B target](https://huggingface.co/Qwen/Qwen3-4B), five draft layers,
target layers `[1, 9, 17, 25, 33]`, B16 / 15 proposals, greedy decoding,
`enable_thinking=False`, one eager target verification per round, all 3,405
prompts / 3,485 response turns, and a 2,048-token cap.

## Minimal smoke

```bash
bash dedit/scripts/setup_eval_dependencies.sh
export UE_METHODS=$PWD/dedit/repro/training_ablation/eval/methods.json

python dedit/repro/training_ablation/eval/unified_eval.py baseline \
  --manifest dedit/repro/training_ablation/eval/manifests/smoke.json \
  --suite gsm8k \
  --max-new-tokens 128 \
  --expected-attn-impl sdpa \
  --out outputs/ablation-smoke/baseline.jsonl

python dedit/repro/training_ablation/eval/unified_eval.py run \
  --manifest dedit/repro/training_ablation/eval/manifests/smoke.json \
  --suite gsm8k \
  --model m2ce_full \
  --decode-mode pass2 \
  --cross-pair-full-graph \
  --max-new-tokens 128 \
  --expected-attn-impl sdpa \
  --baseline-from outputs/ablation-smoke/baseline.jsonl \
  --baseline-spot-check 1 \
  --out outputs/ablation-smoke/full.jsonl
```

The released aggregate result is in `summary.md` and `summary.json`.
