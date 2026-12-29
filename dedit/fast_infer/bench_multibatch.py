#!/usr/bin/env python3
"""Heterogeneous Multi-Batch (B = 1, 2, 4, 8, 16) Full-CUDA-Graph Benchmark.

Evaluates 32 balanced prompts interleaved across all 7 official DEdit suites
(gsm8k, math500, aime25, humaneval, mbpp, livecodebench, mt-bench) so every
power-of-two batch size B in {1, 2, 4, 8, 16} partitions the 32 prompts cleanly
with zero padding. Compares Batched AR (w=1), Fast DFlash W16, FastDEdit W16
(P1, P2), and FastDEdit W32 (P2 for B <= 2) under unified FP8 full-vocabulary
drafting with optional GPU thermal guarding.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

from batched_engine import BatchedFastDEditDrafter, BatchedFastTarget  # noqa: E402

SUITES = [
    "gsm8k",
    "math500",
    "aime25",
    "humaneval",
    "mbpp",
    "livecodebench",
    "mt-bench",
]


def _cuda_time() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def _query_gpu_temp(phys_gpu: int) -> tuple[float, int, bool]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={phys_gpu}",
                "--query-gpu=temperature.gpu,clocks.gr,clocks_throttle_reasons.sw_thermal_slowdown",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return float(parts[0]), int(float(parts[1])), parts[2].lower() == "active"
    except Exception:
        return 0.0, 0, False


def _wait_until_cool(phys_gpu: int, max_temp: float, timeout_s: float = 75.0) -> None:
    if max_temp <= 0:
        return
    t0 = time.time()
    while True:
        temp_c, _, throttled = _query_gpu_temp(phys_gpu)
        if temp_c == 0.0 or (temp_c <= max_temp and not throttled):
            return
        if time.time() - t0 >= timeout_s:
            return
        time.sleep(2.0)


def load_ckpt(ckpt_ref: str, dev: torch.device):
    return (
        AutoModel.from_pretrained(
            ckpt_ref, trust_remote_code=True, dtype=torch.bfloat16
        )
        .to(device=dev)
        .eval()
    )


@torch.inference_mode()
def run_batched_ar(
    tg: BatchedFastTarget, prompt_ids: list[torch.Tensor], steps: int, stop_id: int
):
    B = tg.B
    dev = tg.dev
    starts = []
    cur = torch.empty((B, 1), dtype=torch.long, device=dev)
    for b in range(B):
        nxt, _ = tg.prefill_slot(b, prompt_ids[b])
        starts.append(prompt_ids[b].shape[1])
        cur[b, 0] = nxt[0]

    for _ in range(2):
        post, _ = tg.verify(cur, starts)
        cur.copy_(post)
        starts = [s + 1 for s in starts]

    evs = []
    t0 = _cuda_time()
    for _ in range(steps):
        s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        s_ev.record()
        post, _ = tg.verify(cur, starts)
        e_ev.record()
        evs.append((s_ev, e_ev))
        cur.copy_(post)
        starts = [s + 1 for s in starts]
    dt = _cuda_time() - t0
    total_tokens = B * steps
    return {
        "total_tok_s": total_tokens / dt,
        "per_req_tok_s": steps / dt,
        "step_ms": st.mean([s.elapsed_time(e) for s, e in evs]),
    }


@torch.inference_mode()
def run_batched_spec(
    drafter: BatchedFastDEditDrafter,
    tg: BatchedFastTarget,
    prompt_ids: list[torch.Tensor],
    min_tokens_per_req: int,
    stop_id: int,
):
    B = tg.B
    W = drafter.block_size
    dev = tg.dev

    starts = []
    anchors = torch.empty((B, 1), dtype=torch.long, device=dev)
    for b in range(B):
        nxt, feat = tg.prefill_slot(b, prompt_ids[b])
        drafter.prefill_ctx_slot(b, feat)
        starts.append(prompt_ids[b].shape[1])
        anchors[b, 0] = nxt[0]

    zeros_feat = torch.zeros(B, W, drafter.th_width, dtype=torch.bfloat16, device=dev)
    old_starts = [0] * B
    ctx_lens = [0] * B
    block_ids = drafter.draft_batch(zeros_feat, anchors, old_starts, ctx_lens, starts)
    posterior, feat = tg.verify(block_ids, starts)

    def advance(blk, post, st_list):
        matches = (blk[:, 1:] == post[:, :-1]).cumprod(dim=1).sum(dim=1).tolist()
        acc = [int(a) + 1 for a in matches]
        new_anc = torch.empty((B, 1), dtype=torch.long, device=dev)
        for b_i, a_i in enumerate(matches):
            new_anc[b_i, 0] = post[b_i, int(a_i)]
        old_s = list(st_list)
        new_s = [st_list[b_i] + acc[b_i] for b_i in range(B)]
        return acc, new_anc, old_s, new_s

    acc, anchors, old_starts, starts = advance(block_ids, posterior, starts)
    block_ids = drafter.draft_batch(feat, anchors, old_starts, acc, starts)
    posterior, feat = tg.verify(block_ids, starts)
    acc, anchors, old_starts, starts = advance(block_ids, posterior, starts)

    generated = [0] * B
    all_acc = []
    d_evs, v_evs = [], []
    t0 = _cuda_time()
    while min(generated) < min_tokens_per_req and max(starts) + W + 4 < tg.max_len:
        ds, de = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        ds.record()
        block_ids = drafter.draft_batch(feat, anchors, old_starts, acc, starts)
        de.record()
        d_evs.append((ds, de))

        vs, ve = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        vs.record()
        posterior, feat = tg.verify(block_ids, starts)
        ve.record()
        v_evs.append((vs, ve))

        acc, anchors, old_starts, starts = advance(block_ids, posterior, starts)
        for b_i in range(B):
            generated[b_i] += acc[b_i]
            all_acc.append(acc[b_i])
    dt = _cuda_time() - t0
    total_tokens = sum(generated)
    return {
        "tau": st.mean(all_acc),
        "draft_ms": st.mean([s.elapsed_time(e) for s, e in d_evs]),
        "verify_ms": st.mean([s.elapsed_time(e) for s, e in v_evs]),
        "total_tok_s": total_tokens / dt,
        "per_req_tok_s": (total_tokens / B) / dt,
        "rounds": len(d_evs),
    }


def load_balanced_prompts(
    manifest_path: Path,
    tokenizer,
    num_prompts: int,
    dev: torch.device,
    max_prompt_len: int = 1200,
) -> list[torch.Tensor]:
    """Load `num_prompts` prompts interleaved evenly across all 7 suites."""
    manifest = json.loads(manifest_path.read_text())
    prompts: list[torch.Tensor] = []
    k = 0
    while len(prompts) < num_prompts:
        for suite in SUITES:
            if len(prompts) >= num_prompts:
                break
            plist = manifest["suites"][suite]["prompts"]
            p = plist[k % len(plist)]
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": p["turns"][0]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            ids = tokenizer.encode(text, return_tensors="pt").to(dev)
            if ids.shape[1] > max_prompt_len:
                ids = ids[:, :max_prompt_len].contiguous()
            prompts.append(ids)
        k += 1
    return prompts


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Heterogeneous multi-batch benchmark across all 7 suites"
    )
    parser.add_argument(
        "--target", default="Qwen/Qwen3-4B", help="Target HF repo ID or local path"
    )
    parser.add_argument(
        "--dflash-w16",
        default="liddlefish/Qwen3-4B-DFlash-800K",
        help="DFlash W16 HF repo ID or local path",
    )
    parser.add_argument(
        "--dedit-w16",
        default="liddlefish/Qwen3-4B-DEdit-800K-W16",
        help="DEdit W16 HF repo ID or local path",
    )
    parser.add_argument(
        "--dedit-w32",
        default="liddlefish/Qwen3-4B-DEdit-800K-W32",
        help="DEdit W32 HF repo ID or local path",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO / "dedit" / "eval" / "qwen3-4b" / "manifests" / "screen.json",
    )
    parser.add_argument(
        "--num-prompts",
        type=int,
        default=32,
        help="Number of balanced 7-suite prompts (divisible by 1,2,4,8,16)",
    )
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--min-tokens", type=int, default=256)
    parser.add_argument("--max-len", type=int, default=2048)
    parser.add_argument("--precision", choices=["bf16", "fp8"], default="fp8")
    parser.add_argument(
        "--phys-gpu",
        type=int,
        default=0,
        help="Physical GPU index for optional thermal guard",
    )
    parser.add_argument(
        "--max-temp",
        type=float,
        default=75.0,
        help="Cool down below this temp (C) before each config (0=disable)",
    )
    parser.add_argument("--out-json", type=Path, default=HERE / "bench_multibatch.json")
    args = parser.parse_args()

    dev = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(args.target)
    target = (
        AutoModelForCausalLM.from_pretrained(
            args.target, attn_implementation="sdpa", dtype=torch.bfloat16
        )
        .to(dev)
        .eval()
    )
    dflash_w16 = load_ckpt(args.dflash_w16, dev)
    dedit_w16 = load_ckpt(args.dedit_w16, dev)
    dedit_w32 = load_ckpt(args.dedit_w32, dev)

    all_prompts = load_balanced_prompts(args.manifest, tokenizer, args.num_prompts, dev)
    results = {
        "device": torch.cuda.get_device_name(0),
        "num_prompts": len(all_prompts),
        "precision": args.precision,
        "batches": {},
    }

    for B in args.batches:
        if len(all_prompts) % B != 0:
            raise ValueError(
                f"--num-prompts ({len(all_prompts)}) must be divisible by batch size B={B}"
            )
        n_batches = len(all_prompts) // B
        groups = [all_prompts[i * B : (i + 1) * B] for i in range(n_batches)]

        tg = BatchedFastTarget(
            target, dedit_w32.target_layer_ids, batch_size=B, max_len=args.max_len
        )
        for w in (1, 16, 32):
            tg.capture(w)

        _wait_until_cool(args.phys_gpu, args.max_temp)
        _ = run_batched_ar(tg, groups[0], steps=32, stop_id=tokenizer.eos_token_id)
        ar_runs = [
            run_batched_ar(
                tg, grp, steps=args.min_tokens, stop_id=tokenizer.eos_token_id
            )
            for grp in groups
        ]
        ar_tot = st.mean([r["total_tok_s"] for r in ar_runs])
        ar_step = st.mean([r["step_ms"] for r in ar_runs])

        print(f"\n{'='*96}", flush=True)
        print(
            f"HETEROGENEOUS MULTI-BATCH B = {B} ({n_batches}x{B}={len(all_prompts)} prompts, {args.precision.upper()}, AR={ar_tot:.1f} tok/s)",
            flush=True,
        )
        print(f"{'='*96}", flush=True)
        header = f"{'Method':20s} | {'tau':>5s} | {'Draft':>6s} | {'Verify':>6s} | {'Tot tok/s':>9s} | {'x AR':>5s} | {'vs DFlash':>9s}"
        print(header)
        print("-" * len(header))

        configs = [
            ("Fast DFlash W16", dflash_w16, 16, 1),
            ("FastDEdit W16 P1", dedit_w16, 16, 1),
            ("FastDEdit W16 P2", dedit_w16, 16, 2),
        ]
        if B <= 2:
            configs.append(("FastDEdit W32 P2", dedit_w32, 32, 2))

        b_res = {
            "n_batches": n_batches,
            "ar_total_tok_s": ar_tot,
            "ar_step_ms": ar_step,
            "cells": {},
        }
        df_tot = None
        for label, mdl, W, npass in configs:
            _wait_until_cool(args.phys_gpu, args.max_temp)
            fd = BatchedFastDEditDrafter(
                mdl,
                target,
                batch_size=B,
                block_size=W,
                max_len=args.max_len,
                num_passes=npass,
                precision=args.precision,
            )
            _ = run_batched_spec(
                fd, tg, groups[0], min_tokens_per_req=64, stop_id=tokenizer.eos_token_id
            )
            runs = [
                run_batched_spec(fd, tg, grp, args.min_tokens, tokenizer.eos_token_id)
                for grp in groups
            ]
            tot_s = st.mean([r["total_tok_s"] for r in runs])
            tau = st.mean([r["tau"] for r in runs])
            dm = st.mean([r["draft_ms"] for r in runs])
            vm = st.mean([r["verify_ms"] for r in runs])
            if label == "Fast DFlash W16":
                df_tot = tot_s
            vs_df = (tot_s / df_tot - 1.0) * 100.0 if df_tot else 0.0
            print(
                f"{label:20s} | {tau:5.2f} | {dm:5.2f}m | {vm:5.2f}m | {tot_s:9.1f} | {tot_s/ar_tot:4.2f}x | {vs_df:+8.1f}%",
                flush=True,
            )
            b_res["cells"][label] = {
                "tau": tau,
                "draft_ms": dm,
                "verify_ms": vm,
                "total_tok_s": tot_s,
                "speedup_vs_ar": tot_s / ar_tot,
                "vs_dflash_pct": vs_df,
            }
            del fd
            torch.cuda.empty_cache()

        results["batches"][str(B)] = b_res
        del tg
        torch.cuda.empty_cache()

    args.out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved multi-batch results to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
