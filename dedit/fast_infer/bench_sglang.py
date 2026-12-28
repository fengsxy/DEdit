#!/usr/bin/env python3
"""Reference SGLang 0.5.9 offline batch throughput benchmark on Qwen3-4B (B=1,2,4,8,16)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import sglang as sgl
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="SGLang offline batch throughput reference")
    parser.add_argument("--model", default="Qwen/Qwen3-4B", help="Target HF repo ID or local path")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO / "dedit" / "eval" / "qwen3-4b" / "manifests" / "screen.json",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--out-json", type=Path, default=HERE / "bench_sglang.json")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    manifest = json.loads(args.manifest.read_text())

    prompts = []
    for suite in ["math500", "gsm8k", "humaneval", "livecodebench", "aime25", "mbpp", "mt-bench"]:
        for p in manifest["suites"][suite]["prompts"]:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": p["turns"][0]}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            prompts.append(text)
            if len(prompts) >= max(args.batches):
                break
        if len(prompts) >= max(args.batches):
            break

    llm = sgl.Engine(
        model_path=args.model,
        dtype="bfloat16",
        mem_fraction_static=0.75,
        disable_radix_cache=True,
    )
    # Warmup
    _ = llm.generate(prompts[:1], {"temperature": 0.0, "max_new_tokens": 64})

    results = {}
    print(f"{'Batch B':>8s} | {'Total tok':>10s} | {'Time (s)':>9s} | {'Tot tok/s':>10s} | {'Req tok/s':>10s}")
    print("-" * 60)
    for B in args.batches:
        batch_prompts = prompts[:B]
        t0 = time.perf_counter()
        outs = llm.generate(batch_prompts, {"temperature": 0.0, "max_new_tokens": args.max_new_tokens, "ignore_eos": True})
        dt = time.perf_counter() - t0
        tot_tok = sum(o["meta_info"]["completion_tokens"] for o in outs)
        tot_tps = tot_tok / dt
        req_tps = tot_tps / B
        print(f"{B:8d} | {tot_tok:10d} | {dt:9.3f} | {tot_tps:10.1f} | {req_tps:10.1f}", flush=True)
        results[str(B)] = {"total_tokens": tot_tok, "time_s": dt, "total_tok_s": tot_tps, "per_req_tok_s": req_tps}

    llm.shutdown()
    args.out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved SGLang baseline to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
