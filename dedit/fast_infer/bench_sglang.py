#!/usr/bin/env python3
"""Unified End-to-End SGLang reference benchmark (28 prompts across all 7 suites, EOS enabled, 5 repeats)."""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
import time
from pathlib import Path

import sglang as sgl
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SUITES = [
    "gsm8k",
    "math500",
    "aime25",
    "humaneval",
    "mbpp",
    "livecodebench",
    "mt-bench",
]


def ci95(vals: list[float]) -> tuple[float, float]:
    mean = st.mean(vals)
    if len(vals) < 2:
        return mean, 0.0
    sd = st.stdev(vals)
    t_crit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(len(vals), 1.96)
    return mean, t_crit * sd / math.sqrt(len(vals))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified SGLang E2E benchmark across all 7 suites"
    )
    parser.add_argument(
        "--model", default="Qwen/Qwen3-4B", help="Target HF repo ID or local path"
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO / "dedit" / "eval" / "qwen3-4b" / "manifests" / "screen.json",
    )
    parser.add_argument(
        "--prompts-per-suite",
        type=int,
        default=4,
        help="Prompts per suite (4 x 7 = 28)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--out-json", type=Path, default=HERE / "bench_sglang.json")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    manifest = json.loads(args.manifest.read_text())

    prompts: list[str] = []
    for suite in SUITES:
        for p in manifest["suites"][suite]["prompts"][: args.prompts_per_suite]:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": p["turns"][0]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            prompts.append(text)

    llm = sgl.Engine(
        model_path=args.model,
        dtype="bfloat16",
        mem_fraction_static=0.75,
        disable_radix_cache=True,
    )
    sampling = {
        "temperature": 0.0,
        "max_new_tokens": args.max_new_tokens,
        "ignore_eos": False,
    }
    _ = llm.generate(
        prompts[:1], {"temperature": 0.0, "max_new_tokens": 64, "ignore_eos": False}
    )

    results = {
        "model": args.model,
        "n_prompts": len(prompts),
        "max_new_tokens": args.max_new_tokens,
        "repeats": args.repeats,
        "batches": {},
    }
    print(
        f"SGLang unified E2E benchmark (n={len(prompts)}, EOS enabled, {args.repeats} repeats)",
        flush=True,
    )
    print(f"{'Batch B':>8s} | {'E2E tok/s (95% CI)':>20s}")
    print("-" * 34)

    for B in args.batches:
        runs: list[float] = []
        for _ in range(args.repeats):
            tot_tok = 0
            t0 = time.perf_counter()
            for i in range(0, len(prompts), B):
                outs = llm.generate(prompts[i : i + B], sampling)
                tot_tok += sum(o["meta_info"]["completion_tokens"] for o in outs)
            dt = time.perf_counter() - t0
            runs.append(tot_tok / dt)
        mean_tps, ci = ci95(runs)
        print(f"{B:8d} | {mean_tps:9.1f} ± {ci:6.1f}", flush=True)
        results["batches"][str(B)] = {
            "e2e_tok_s": mean_tps,
            "e2e_ci95": ci,
            "runs": runs,
        }

    llm.shutdown()
    args.out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved SGLang baseline to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
