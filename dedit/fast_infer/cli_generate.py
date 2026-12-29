#!/usr/bin/env python3
"""Open-source plug-and-play CLI for FastDEdit full-CUDA-Graph inference.

Supports loading any Hugging Face target + DEdit/DFlash drafter directly:
  python dedit/fast_infer/cli_generate.py \
      --target Qwen/Qwen3-4B \
      --draft liddlefish/Qwen3-4B-DEdit-800K-W32 \
      --num-passes 3 \
      --precision fp8 \
      --prompt "Solve 2x + 5 = 17 step by step."
"""

from __future__ import annotations

import argparse
import statistics as st
import sys
from pathlib import Path

import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from fast_drafter import FastDEditDrafter  # noqa: E402
from fast_target import FastGraphedTarget, StandardGraphedTarget  # noqa: E402
from generate import ar_generate_fast, fast_dedit_generate  # noqa: E402


def load_draft_model(draft_ref: str, device: torch.device):
    """Load a DEdit/DFlash draft model from either a Hugging Face repo ID or local dir."""
    draft = (
        AutoModel.from_pretrained(
            draft_ref,
            trust_remote_code=True,
            dtype=torch.bfloat16,
        )
        .to(device)
        .eval()
    )
    return draft


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(
        description="FastDEdit single-CUDA-Graph speculative decoding CLI"
    )
    parser.add_argument(
        "--target",
        required=True,
        help="Target HF repo ID or local path (e.g. Qwen/Qwen3-4B)",
    )
    parser.add_argument(
        "--draft", required=True, help="DEdit/DFlash draft HF repo ID or local path"
    )
    parser.add_argument(
        "--prompt",
        default="Explain why speculative decoding speeds up autoregressive LLMs.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-len", type=int, default=4096)
    parser.add_argument(
        "--num-passes",
        type=int,
        default=3,
        help="DEdit passes per round (1=proposal only, 2-3=iterative editing)",
    )
    parser.add_argument(
        "--precision",
        choices=["bf16", "fp8"],
        default="fp8",
        help="Drafter precision (target always verifies in exact BF16)",
    )
    parser.add_argument(
        "--target-backend",
        choices=["standard", "fast"],
        default="standard",
        help="Target verifier backend: 'standard' (default unmodified HF target + CUDA Graph, drafter-only acceleration) or 'fast' (fused Triton target).",
    )
    parser.add_argument(
        "--compare-ar",
        action="store_true",
        help="Also run target-only AR baseline and report speedup",
    )
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Enable Qwen3 thinking mode in chat template",
    )
    args = parser.parse_args()

    dev = torch.device("cuda:0")
    print(f"Device: {torch.cuda.get_device_name(0)}", flush=True)
    print(
        f"Loading target={args.target} (backend={args.target_backend}) and draft={args.draft}...",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.target)
    target = (
        AutoModelForCausalLM.from_pretrained(
            args.target, attn_implementation="sdpa", dtype=torch.bfloat16
        )
        .to(dev)
        .eval()
    )
    draft = load_draft_model(args.draft, dev)
    block_size = int(draft.block_size)

    if args.target_backend == "standard":
        verifier = StandardGraphedTarget(
            target, draft.target_layer_ids, max_len=args.max_len
        )
    else:
        verifier = FastGraphedTarget(
            target, draft.target_layer_ids, max_len=args.max_len, fixed_chunk=256
        )
    verifier.capture(block_size)
    if args.compare_ar:
        verifier.capture(1)

    drafter = FastDEditDrafter(
        draft,
        target,
        block_size=block_size,
        max_len=args.max_len,
        num_passes=args.num_passes,
        precision=args.precision,
    )

    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=args.enable_thinking,
    )
    input_ids = tokenizer.encode(text, return_tensors="pt").to(dev)
    stop_ids = [tokenizer.eos_token_id]

    # Warmup 1 short call
    _ = fast_dedit_generate(drafter, verifier, input_ids, 64, stop_ids)
    spec = fast_dedit_generate(
        drafter, verifier, input_ids, args.max_new_tokens, stop_ids, record_events=True
    )
    spec_tokens = spec.output_ids[0, spec.num_input_tokens :].tolist()
    spec_tps = (
        1.0 / spec.time_per_output_token if spec.time_per_output_token > 0 else 0.0
    )

    print("\n--- Generated Output ---")
    print(tokenizer.decode(spec_tokens, skip_special_tokens=True))
    print("\n--- FastDEdit Stats ---")
    print(
        f"passes={args.num_passes} precision={args.precision} | "
        f"tokens={spec.num_output_tokens} | tau={st.mean(spec.acceptance_lengths):.2f} | "
        f"draft={st.mean(spec.draft_ms):.2f} ms | verify={st.mean(spec.verify_ms):.2f} ms | "
        f"throughput={spec_tps:.1f} tok/s"
    )

    if args.compare_ar:
        _ = ar_generate_fast(verifier, input_ids, 64, stop_ids)
        ar = ar_generate_fast(
            verifier, input_ids, args.max_new_tokens, stop_ids, record_events=True
        )
        ar_tps = 1.0 / ar.time_per_output_token if ar.time_per_output_token > 0 else 0.0
        print(
            f"AR baseline (w=1): tokens={ar.num_output_tokens} | "
            f"step={st.mean(ar.step_ms):.2f} ms | throughput={ar_tps:.1f} tok/s | "
            f"speedup={spec_tps / ar_tps:.2f}x"
        )


if __name__ == "__main__":
    main()
