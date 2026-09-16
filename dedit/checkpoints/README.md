# Checkpoints

Model weights are published separately from Git.

| Checkpoint | Target | Window | Passes trained | Expected model SHA-256 | Hugging Face |
|---|---|---:|---|---|---|
| DEdit W32 4B | Qwen3-4B | 32 | P1/P2 | `de2f65a1a0f8547bc2426a9127bb01ff929f0d60d4594c690c1b9af169c21320` | pending |
| DEdit W32 8B | Qwen3-8B | 32 | P1/P2 | `6dfb12d0eeebe085d78d23fc816a481a8b25257fd76891e939a41423c29c697b` | pending |

The public payload is intentionally inference-only:

- `config.json`
- `dflash.py`
- one or more `model*.safetensors` files
- `checkpoint_manifest.json`
- a model card with target revision, training identity, evaluation protocol,
  hashes, and known limitations

Optimizer, scheduler, RNG, and distributed training state are retained in the
private gpu1 archive but are not part of the default public model download.

Use `dedit/scripts/prepare_hf_checkpoint.py` to produce a lean, hash-sealed
directory without modifying the source checkpoint.
