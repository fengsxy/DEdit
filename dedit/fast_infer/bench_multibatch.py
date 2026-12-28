#!/usr/bin/env python3
"""Heterogeneous Multi-Batch (B = 1, 2, 4, 8, 16) Full-CUDA-Graph Benchmark.

Each batch slot b in [0, B) decodes a DIFFERENT prompt from the 7 DEdit suites
with its own independent sequence length, KV cache, and acceptance length.
Compares Batched AR (w=1), Batched Fast DFlash W16 (BF16/FP8), and Batched
FastDEdit W32 (BF16 P1-P3, FP8 P1-P3, FP8+V98K P2-P3) in steady-state active
batching (all B slots active during the timed window).
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

from batched_engine import BatchedFastDEditDrafter, BatchedFastTarget  # noqa: E402


def _cuda_time() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def load_ckpt(ckpt_ref: str, dev: torch.device):
    return AutoModel.from_pretrained(
        ckpt_ref, trust_remote_code=True, dtype=torch.bfloat16
    ).to(device=dev).eval()


@torch.inference_mode()
def run_batched_ar(tg: BatchedFastTarget, prompt_ids: list[torch.Tensor], steps: int, stop_id: int):
    B = tg.B
    dev = tg.dev
    starts = []
    cur = torch.empty((B, 1), dtype=torch.long, device=dev)
    for b in range(B):
        nxt, _ = tg.prefill_slot(b, prompt_ids[b])
        starts.append(prompt_ids[b].shape[1])
        cur[b, 0] = nxt[0]

    # Warmup 2 steps
    for _ in range(2):
        post, _ = tg.verify(cur, starts)
        cur.copy_(post)
        starts = [s + 1 for s in starts]

    evs = []
    t0 = _cuda_time()
    for _ in range(steps):
        s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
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

    # Block 0 (outside timed steady-state warmup, 2 warmup rounds)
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
    # 1 more warmup round
    block_ids = drafter.draft_batch(feat, anchors, old_starts, acc, starts)
    posterior, feat = tg.verify(block_ids, starts)
    acc, anchors, old_starts, starts = advance(block_ids, posterior, starts)

    # Timed steady-state rounds until all requests advance >= min_tokens_per_req (or hit max_len margin)
    generated = [0] * B
    all_acc = []
    d_evs, v_evs = [], []
    t0 = _cuda_time()
    while min(generated) < min_tokens_per_req and max(starts) + W + 4 < tg.max_len:
        ds, de = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ds.record()
        block_ids = drafter.draft_batch(feat, anchors, old_starts, acc, starts)
        de.record()
        d_evs.append((ds, de))

        vs, ve = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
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


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="Qwen/Qwen3-4B", help="Target HF repo ID or local path")
    parser.add_argument("--dedit-w32", default="liddlefish/Qwen3-4B-DEdit-800K-W32", help="DEdit W32 HF repo ID or local path")
    parser.add_argument("--dflash-w16", default="liddlefish/Qwen3-4B-DFlash-800K", help="DFlash W16 HF repo ID or local path")
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--min-tokens", type=int, default=256)
    parser.add_argument("--max-len", type=int, default=2048)
    parser.add_argument("--out-json", type=Path, default=HERE / "bench_multibatch.json")
    args = parser.parse_args()

    dev = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(args.target)
    target = AutoModelForCausalLM.from_pretrained(
        args.target, attn_implementation="sdpa", dtype=torch.bfloat16
    ).to(dev).eval()
    dedit_w32 = load_ckpt(args.dedit_w32, dev)
    dflash_w16 = load_ckpt(args.dflash_w16, dev)

    # Pick 16 diverse long-output prompts from math500, gsm8k, humaneval, livecodebench
    manifest = json.loads((REPO / "dedit/eval/qwen3-4b/manifests/screen.json").read_text())
    pool = []
    for suite in ["math500", "gsm8k", "humaneval", "livecodebench", "aime25", "mbpp", "mt-bench"]:
        for p in manifest["suites"][suite]["prompts"]:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": p["turns"][0]}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            ids = tokenizer.encode(text, return_tensors="pt").to(dev)
            if ids.shape[1] < 600:
                pool.append(ids)
            if len(pool) >= max(args.batches):
                break
        if len(pool) >= max(args.batches):
            break

    results = {"device": torch.cuda.get_device_name(0), "batches": {}}
    for B in args.batches:
        print(f"\n{'='*96}", flush=True)
        print(f"HETEROGENEOUS MULTI-BATCH B = {B} (FastGraphedTarget BF16)", flush=True)
        print(f"{'='*96}", flush=True)
        b_prompts = pool[:B]

        tg = BatchedFastTarget(target, dedit_w32.target_layer_ids, batch_size=B, max_len=args.max_len)
        for w in [1, 16, 32]:
            tg.capture(w)

        ar = run_batched_ar(tg, b_prompts, steps=args.min_tokens, stop_id=tokenizer.eos_token_id)
        print(f"Batched AR (w=1): total={ar['total_tok_s']:7.1f} tok/s  per_req={ar['per_req_tok_s']:6.1f} tok/s  step={ar['step_ms']:.2f} ms", flush=True)

        header = f"{'Method':28s} | {'tau':>5s} | {'Draft':>6s} | {'Verify':>6s} | {'Round':>6s} | {'Tot tok/s':>9s} | {'Req tok/s':>9s} | {'x AR':>5s}"
        print(header)
        print("-" * len(header))

        b_res = {"ar": ar, "cells": {}}
        configs = [
            ("Fast DFlash W16 BF16 P1", dflash_w16, 16, 1, "bf16", None),
            ("Fast DFlash W16 FP8  P1", dflash_w16, 16, 1, "fp8",  None),
            ("FastDEdit W32 BF16   P1", dedit_w32,  32, 1, "bf16", None),
            ("FastDEdit W32 BF16   P2", dedit_w32,  32, 2, "bf16", None),
            ("FastDEdit W32 BF16   P3", dedit_w32,  32, 3, "bf16", None),
            ("FastDEdit W32 FP8    P1", dedit_w32,  32, 1, "fp8",  None),
            ("FastDEdit W32 FP8    P2", dedit_w32,  32, 2, "fp8",  None),
            ("FastDEdit W32 FP8    P3", dedit_w32,  32, 3, "fp8",  None),
            ("FastDEdit W32 FP8+V98K P2", dedit_w32, 32, 2, "fp8", 98304),
            ("FastDEdit W32 FP8+V98K P3", dedit_w32, 32, 3, "fp8", 98304),
        ]
        for label, mdl, W, npass, prec, vsz in configs:
            fd = BatchedFastDEditDrafter(
                mdl, target, batch_size=B, block_size=W, max_len=args.max_len,
                num_passes=npass, precision=prec, draft_vocab_size=vsz,
                eos_token_id=tokenizer.eos_token_id,
            )
            r = run_batched_spec(fd, tg, b_prompts, args.min_tokens, tokenizer.eos_token_id)
            x_ar = r["total_tok_s"] / ar["total_tok_s"]
            print(
                f"{label:28s} | {r['tau']:5.2f} | {r['draft_ms']:5.2f}m | {r['verify_ms']:5.2f}m | "
                f"{r['draft_ms']+r['verify_ms']:5.2f}m | {r['total_tok_s']:9.1f} | {r['per_req_tok_s']:9.1f} | {x_ar:5.2f}x",
                flush=True,
            )
            b_res["cells"][label] = {**r, "speedup_vs_ar": x_ar}
            del fd
            torch.cuda.empty_cache()

        results["batches"][str(B)] = b_res
        del tg
        torch.cuda.empty_cache()

    args.out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved multi-batch results to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
