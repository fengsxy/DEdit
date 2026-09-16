# Environment installation

DEdit targets Linux machines with NVIDIA GPUs. The paper environment used
Python 3.11, PyTorch 2.9.1, Transformers 4.57.1, SGLang 0.5.9, BF16, and
PyTorch SDPA. CUDA-Graph evaluation requires a CUDA-capable GPU.

## Create the Python environment

```bash
git clone https://github.com/fengsxy/DEdit.git
cd DEdit
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e .
```

The release versions are pinned in `pyproject.toml`; the installed Python
package retains the upstream name `specforge`. GPU drivers and the CUDA runtime
must already be compatible with the pinned PyTorch build. The default
evaluation path uses SDPA and does not require FlashAttention. The optional
`fa` extra builds `flash-attn` and is not timing-equivalent to the reported
SDPA protocol.

## Prepare the pinned public evaluator dependency

```bash
bash dedit/scripts/setup_eval_dependencies.sh
```

This creates the ignored checkout `vendor/dflash` at the
[pinned DFlash revision](https://github.com/z-lab/dflash/commit/94e4abc5e0c31b67bc1a9d30f1cc34ece28a8756)
and verifies the two source files consumed by the evaluator.

## Download a DEdit checkpoint

While the model repositories are private, authenticate once with
`hf auth login`. The repository IDs do not change when they become public.

```bash
hf download liddlefish/Qwen3-4B-DEdit-800K-W32 \
  --local-dir checkpoints/qwen3-4b-dedit-w32
export DEDIT_QWEN3_4B_W32=$PWD/checkpoints/qwen3-4b-dedit-w32
```

For Qwen3-8B, use `liddlefish/Qwen3-8B-DEdit-800K-W32` and set
`DEDIT_QWEN3_8B_W32`.

## Validate the installation

```bash
python dedit/scripts/verify_release.py
python dedit/eval/qwen3-4b/verify_setup.py --static-only
python dedit/eval/qwen3-8b/verify_setup.py --static-only
python dedit/eval/qwen3-4b/verify_setup.py
```

The final command validates the downloaded model, serialized training state,
target geometry, and pinned public DFlash checkout.

## Runtime notes

- Use `TARGET_BACKEND=hf` for the simplest portable training setup.
- Use `TARGET_BACKEND=sglang` only after installing the matching SGLang/CUDA
  stack; it is the paper backend but is hardware-sensitive.
- Keep `enable_thinking=False`, BF16, SDPA, and the pinned target revision when
  reproducing the reported numbers.
- Throughput depends on GPU model, driver, CUDA, and process layout. Validate
  output parity before comparing timing.
