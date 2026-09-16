# Checkpoints

Model weights are published separately from Git. The repository IDs below are
stable, but access is private while the release is being prepared. The same
links will become public at release time.

## Main DEdit checkpoints

| Target | Budget | Window | Recovery | Hugging Face |
|---|---:|---:|---|---|
| Qwen3-4B | 800K | W16 | resume state included | [DEdit W16](https://huggingface.co/liddlefish/Qwen3-4B-DEdit-800K-W16) |
| Qwen3-4B | 800K + 3K continuation | W32 | resume state included | [DEdit W32](https://huggingface.co/liddlefish/Qwen3-4B-DEdit-800K-W32) |
| Qwen3-8B | 800K | W16 | resume state included | [DEdit W16](https://huggingface.co/liddlefish/Qwen3-8B-DEdit-800K-W16) |
| Qwen3-8B | 800K + 3K continuation | W32 | resume state included | [DEdit W32](https://huggingface.co/liddlefish/Qwen3-8B-DEdit-800K-W32) |

The selected paper W32 model hashes are:

- Qwen3-4B: `de2f65a1a0f8547bc2426a9127bb01ff929f0d60d4594c690c1b9af169c21320`
- Qwen3-8B: `607707c756a27ff31e30b98cde1530019f92071295df07ead556107cc71f9eac`

## Baselines already archived

| Method | Target | Budget | Recovery | Hugging Face |
|---|---|---:|---|---|
| DFlash | Qwen3-4B | 100K | weights only | [checkpoint](https://huggingface.co/liddlefish/Qwen3-4B-DFlash-100K) |
| DFlash | Qwen3-4B | 800K | weights only | [checkpoint](https://huggingface.co/liddlefish/Qwen3-4B-DFlash-800K) |
| Domino | Qwen3-4B | 800K | weights only | [checkpoint](https://huggingface.co/liddlefish/Qwen3-4B-Domino-800K) |
| DSpark | Qwen3-4B | 800K | weights only | [checkpoint](https://huggingface.co/liddlefish/Qwen3-4B-DSpark-800K) |
| DFlash | Qwen3-8B | 800K | weights only | [checkpoint](https://huggingface.co/liddlefish/Qwen3-8B-DFlash-800K) |
| Domino | Qwen3-8B | 800K | weights only | [checkpoint](https://huggingface.co/liddlefish/Qwen3-8B-Domino-800K) |
| DSpark | Qwen3-8B | 800K | weights only | [checkpoint](https://huggingface.co/liddlefish/Qwen3-8B-DSpark-800K) |

## Qwen3-4B 100K DEdit controls

| Checkpoint | Recovery | Hugging Face |
|---|---|---|
| Full objective | resume state included | [checkpoint](https://huggingface.co/liddlefish/Qwen3-4B-DEdit-100K-Ablation-Full) |
| Minus joint training | resume state included | [checkpoint](https://huggingface.co/liddlefish/Qwen3-4B-DEdit-100K-Ablation-Minus-Joint) |
| Minus ProposalMix | resume state included | [checkpoint](https://huggingface.co/liddlefish/Qwen3-4B-DEdit-100K-Ablation-Minus-ProposalMix) |
| Minus both components | resume state included | [checkpoint](https://huggingface.co/liddlefish/Qwen3-4B-DEdit-100K-Ablation-Minus-Both) |
| Bidirectional topology control | resume state included; not formally evaluated | [checkpoint](https://huggingface.co/liddlefish/Qwen3-4B-DEdit-100K-Topology-Bidirectional) |
| Causal topology control | resume state included; not formally evaluated | [checkpoint](https://huggingface.co/liddlefish/Qwen3-4B-DEdit-100K-Topology-Causal) |
| Fresh five-layer editor, seed 42 | weights only; untrained initialization | [checkpoint](https://huggingface.co/liddlefish/Qwen3-4B-DEdit-Fresh-Editor-5L-Seed42) |

## Download and verify

After authentication while the repositories are private:

```bash
hf download liddlefish/Qwen3-4B-DEdit-800K-W32 \
  --local-dir checkpoints/qwen3-4b-dedit-w32
```

Each repository contains `checkpoint_manifest.json` with the exact source
lineage, file sizes, and SHA-256 hashes. A resume-capable archive includes its
training state; a weights-only archive supports evaluation and
fresh-optimizer continuation but not exact optimizer/scheduler resume.

Use `dedit/scripts/prepare_hf_checkpoint.py` to derive a lean inference payload
without modifying an archived checkpoint.
