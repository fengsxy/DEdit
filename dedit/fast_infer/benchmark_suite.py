#!/usr/bin/env python3
"""Comprehensive 7-suite full-CUDA-Graph benchmark for FastDEdit.

Evaluates both:
  (A) StandardGraphedTarget (rebuttal target_graph.py, ~9.3 ms verify)
  (B) FastGraphedTarget (fused BF16 single-graph target, ~3.9 ms verify)

Compares AR, same-discipline optimized DFlash W16, Domino W16, Baseline DEdit W32,
and FastDEdit W32 (BF16 exact, FP8 full-vocab, FP8 + lossless vocab shortlist),
reporting macro-average tau, per-round Draft/Verify/Round latency, throughput,
speedup vs AR, speedup vs P1, and exact lossless output parity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics as st
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DFLASH_REPO = Path(os.environ.get("UE_PINNED_REPO", REPO / "vendor" / "dflash"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "dedit" / "scripts"))
sys.path.insert(0, str(REPO / "dedit" / "repro" / "rebuttal_stop_online"))
sys.path.insert(0, str(REPO / "dedit" / "repro" / "rebuttal_window_matched"))
if DFLASH_REPO.exists():
    sys.path.insert(0, str(DFLASH_REPO))

import dflash.model as pm  # noqa: E402
from dedit_graphed_multipass import GraphedMultiPass  # noqa: E402
from dedit_graphed_onepass import GraphedOnePass  # noqa: E402
try:
    from domino_official_port import DominoGraphedRefiner, build_domino_class, domino_refine  # noqa: E402
except ImportError:
    DominoGraphedRefiner = build_domino_class = domino_refine = None  # type: ignore
from fast_drafter import FastDEditDrafter  # noqa: E402
from fast_target import FastGraphedTarget  # noqa: E402
from generate import ar_generate_fast, fast_dedit_generate  # noqa: E402
try:
    from target_graph import GraphedTarget  # noqa: E402
except ImportError:
    GraphedTarget = None  # type: ignore

SUITES = ["gsm8k", "math500", "aime25", "humaneval", "mbpp", "livecodebench", "mt-bench"]


def tok_sha(ids: list[int]) -> str:
    return hashlib.sha256(",".join(str(x) for x in ids).encode()).hexdigest()


def load_dflash_ckpt(ckpt_dir: Path, device: torch.device, is_domino: bool = False):
    cfg = AutoConfig.from_pretrained(ckpt_dir, trust_remote_code=True)
    if is_domino:
        model = build_domino_class(pm)(cfg)
    else:
        model = pm.DFlashDraftModel(cfg)
    state = load_file(str(ckpt_dir / "model.safetensors"), device="cpu")
    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"strict load failed: {missing=}, {unexpected=}")
    model.config._attn_implementation = "sdpa"
    return model.to(device=device, dtype=torch.bfloat16).eval()


@torch.inference_mode()
def run_baseline_dedit(model, target, graphed, tg, input_ids, max_new_tokens, stop_ids, block_size, num_passes):
    _cuda_time = pm._cuda_time
    dev = input_ids.device
    n_in = input_ids.shape[1]
    max_length = n_in + max_new_tokens
    output_ids = torch.full((1, max_length + block_size), model.mask_token_id, dtype=torch.long, device=dev)
    draft_cache = graphed.cache
    draft_cache._len = 0
    tg.reset()

    nxt, target_hidden = tg.prefill(input_ids)
    output_ids[:, :n_in] = input_ids
    output_ids[:, n_in : n_in + 1] = nxt[:, -1:]

    decode_start = _cuda_time()
    acceptance_lengths = []
    start = n_in
    draft_prefill = True
    draft_events, verify_events = [], []
    stop_set = set(stop_ids)

    while start < max_length:
        block_output_ids = output_ids[:, start : start + block_size].clone()
        ctx = target_hidden.shape[1]
        if ctx <= block_size + 1 and not draft_prefill:
            ds, de = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ds.record()
            preds = (
                graphed.draft(target_hidden, block_output_ids, start)
                if num_passes == 1
                else graphed.refine(target_hidden, block_output_ids, start)
            )
            de.record()
            draft_events.append((ds, de))
        else:
            cache_len = draft_cache.get_seq_length()
            span_idx = torch.arange(cache_len, start + block_size, device=dev)
            graphed.mask.fill_(graphed.neg)
            graphed.mask[..., : start + block_size].zero_()
            h1 = model(
                target_hidden=target_hidden,
                noise_embedding=target.model.embed_tokens(block_output_ids),
                position_ids=span_idx.unsqueeze(0),
                attention_mask=graphed.mask,
                past_key_values=draft_cache,
                use_cache=True,
                cache_position=span_idx,
                is_causal=False,
            )
            preds = target.lm_head(h1[:, 1 - block_size :, :]).argmax(dim=-1)
            if draft_prefill:
                draft_prefill = False
                decode_start = _cuda_time()
            for _ in range(1, num_passes):
                nb = block_output_ids.clone()
                nb[:, 1:] = preds
                h = model(
                    target_hidden=target_hidden,
                    noise_embedding=target.model.embed_tokens(nb),
                    position_ids=span_idx.unsqueeze(0),
                    attention_mask=graphed.mask,
                    past_key_values=draft_cache,
                    use_cache=True,
                    cache_position=span_idx,
                    is_causal=False,
                )
                preds = target.lm_head(h[:, 1 - block_size :, :]).argmax(dim=-1)
        draft_cache.crop(start)
        block_output_ids[:, 1:] = preds

        vs, ve = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        vs.record()
        posterior, feat = tg.verify(block_output_ids, start)
        ve.record()
        verify_events.append((vs, ve))

        a = int((block_output_ids[:, 1:] == posterior[:, :-1]).cumprod(dim=1).sum(dim=1)[0].item())
        output_ids[:, start : start + a + 1] = block_output_ids[:, : a + 1]
        output_ids[:, start + a + 1] = posterior[:, a]
        old_start = start
        start += a + 1
        acceptance_lengths.append(a + 1)
        target_hidden = feat[:, : a + 1, :].clone()
        if any(int(t) in stop_set for t in output_ids[0, old_start : start + 1].tolist()):
            break

    out = output_ids[:, : min(start + 1, max_length)]
    st_t = torch.tensor(stop_ids, device=dev)
    idx = torch.isin(out[0, n_in:], st_t).nonzero(as_tuple=True)[0]
    if idx.numel() > 0:
        out = out[:, : n_in + int(idx[0].item()) + 1]
    n_out = out.shape[1] - n_in
    dt = _cuda_time() - decode_start
    return {
        "ids": out[0, n_in:].tolist(),
        "n_out": n_out,
        "tpot": dt / n_out,
        "tau": st.mean(acceptance_lengths),
        "draft_ms": st.mean([s.elapsed_time(e) for s, e in draft_events]) if draft_events else 0.0,
        "verify_ms": st.mean([s.elapsed_time(e) for s, e in verify_events]) if verify_events else 0.0,
    }


@torch.inference_mode()
def run_domino_w16(model, target, refiner, tg, input_ids, max_new_tokens, stop_ids):
    """Domino W16 (shift_label: 16 proposals, verify width 17) on any GraphedTarget."""
    _cuda_time = pm._cuda_time
    dev = input_ids.device
    block_size = 16
    verify_w = 17
    n_in = input_ids.shape[1]
    max_length = n_in + max_new_tokens
    output_ids = torch.full((1, max_length + verify_w), model.mask_token_id, dtype=torch.long, device=dev)
    draft_cache = refiner.cache
    draft_cache._len = 0
    tg.reset()

    nxt, target_hidden = tg.prefill(input_ids)
    output_ids[:, :n_in] = input_ids
    output_ids[:, n_in : n_in + 1] = nxt[:, -1:]

    decode_start = _cuda_time()
    acceptance_lengths = []
    start = n_in
    draft_prefill = True
    draft_events, verify_events = [], []
    stop_set = set(stop_ids)

    while start < max_length:
        noise = output_ids[:, start : start + block_size].clone()
        ctx = target_hidden.shape[1]
        if ctx <= verify_w + 1 and not draft_prefill:
            ds, de = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ds.record()
            preds = refiner.draft(target_hidden, noise, start)
            de.record()
            draft_events.append((ds, de))
        else:
            cache_len = draft_cache.get_seq_length()
            span = torch.arange(cache_len, start + block_size, device=dev)
            refiner.mask.fill_(refiner.neg)
            refiner.mask[..., : start + block_size].zero_()
            h = model(
                target_hidden=target_hidden,
                noise_embedding=target.model.embed_tokens(noise),
                position_ids=span.unsqueeze(0),
                attention_mask=refiner.mask,
                past_key_values=draft_cache,
                use_cache=True,
                cache_position=span,
                is_causal=False,
            )
            preds = domino_refine(model, target.model.embed_tokens, target.lm_head, noise[:, :1], h[:, -block_size:, :])
            if draft_prefill:
                draft_prefill = False
                decode_start = _cuda_time()
        draft_cache.crop(start)
        verify_blk = torch.cat([noise[:, :1], preds], dim=1)  # [1, 17]

        vs, ve = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        vs.record()
        posterior, feat = tg.verify(verify_blk, start)
        ve.record()
        verify_events.append((vs, ve))

        a = int((verify_blk[:, 1:] == posterior[:, :-1]).cumprod(dim=1).sum(dim=1)[0].item())
        output_ids[:, start : start + a + 1] = verify_blk[:, : a + 1]
        output_ids[:, start + a + 1] = posterior[:, a]
        old_start = start
        start += a + 1
        acceptance_lengths.append(a + 1)
        target_hidden = feat[:, : a + 1, :].clone()
        if any(int(t) in stop_set for t in output_ids[0, old_start : start + 1].tolist()):
            break

    out = output_ids[:, : min(start + 1, max_length)]
    st_t = torch.tensor(stop_ids, device=dev)
    idx = torch.isin(out[0, n_in:], st_t).nonzero(as_tuple=True)[0]
    if idx.numel() > 0:
        out = out[:, : n_in + int(idx[0].item()) + 1]
    n_out = out.shape[1] - n_in
    dt = _cuda_time() - decode_start
    return {
        "ids": out[0, n_in:].tolist(),
        "n_out": n_out,
        "tpot": dt / n_out,
        "tau": st.mean(acceptance_lengths),
        "draft_ms": st.mean([s.elapsed_time(e) for s, e in draft_events]) if draft_events else 0.0,
        "verify_ms": st.mean([s.elapsed_time(e) for s, e in verify_events]) if verify_events else 0.0,
    }


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="Qwen/Qwen3-4B", help="Target HF repo ID or local path")
    parser.add_argument("--dedit-w32", default="liddlefish/Qwen3-4B-DEdit-800K-W32", help="DEdit W32 HF repo ID or local path")
    parser.add_argument("--dflash-w16", default="liddlefish/Qwen3-4B-DFlash-800K", help="DFlash W16 HF repo ID or local path")
    parser.add_argument("--domino-w16", default=None, help="Optional Domino W16 local checkpoint dir")
    parser.add_argument("--prompts-per-suite", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--max-len", type=int, default=3584)
    parser.add_argument("--out-json", type=Path, default=HERE / "bench_results_7suite.json")
    args = parser.parse_args()

    dev = torch.device("cuda:0")
    print(f"Device: {torch.cuda.get_device_name(0)}", flush=True)
    print("Loading target and drafter checkpoints...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.target)
    target = AutoModelForCausalLM.from_pretrained(
        args.target, attn_implementation="sdpa", dtype=torch.bfloat16
    ).to(dev).eval()
    dedit_w32 = (
        load_dflash_ckpt(Path(args.dedit_w32), dev)
        if Path(args.dedit_w32).is_dir()
        else AutoModel.from_pretrained(args.dedit_w32, trust_remote_code=True, dtype=torch.bfloat16).to(dev).eval()
    )
    dflash_w16 = (
        load_dflash_ckpt(Path(args.dflash_w16), dev)
        if Path(args.dflash_w16).is_dir()
        else AutoModel.from_pretrained(args.dflash_w16, trust_remote_code=True, dtype=torch.bfloat16).to(dev).eval()
    )
    domino_w16 = (
        load_dflash_ckpt(Path(args.domino_w16), dev, is_domino=True)
        if (args.domino_w16 and DominoGraphedRefiner is not None)
        else None
    )
    stop_ids = [tokenizer.eos_token_id]

    manifest = json.loads((REPO / "dedit/eval/qwen3-4b/manifests/screen.json").read_text())
    prompts = []
    for suite in SUITES:
        for p in manifest["suites"][suite]["prompts"][: args.prompts_per_suite]:
            msgs = [{"role": "user", "content": p["turns"][0]}]
            text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            ids = tokenizer.encode(text, return_tensors="pt").to(dev)
            prompts.append({"suite": suite, "orig_idx": p["original_index"], "ids": ids})
    print(f"Loaded {len(prompts)} prompts ({args.prompts_per_suite}/suite x 7 suites), max_new_tokens={args.max_new_tokens}", flush=True)

    # Ensure max_len is multiple of 256 for StandardGraphedTarget
    max_len = ((args.max_len + 255) // 256) * 256

    all_results = {"device": torch.cuda.get_device_name(0), "n_prompts": len(prompts), "max_new_tokens": args.max_new_tokens, "settings": {}}

    settings_list = [("fast_graphed_target", True)]
    if GraphedTarget is not None:
        settings_list.insert(0, ("standard_graphed_target", False))

    for setting_key, use_fast_tg in settings_list:
        print(f"\n{'='*96}", flush=True)
        print(f"SETTING: {setting_key}", flush=True)
        print(f"{'='*96}", flush=True)

        if not use_fast_tg:
            tg = GraphedTarget(target, pm.extract_context_feature, dedit_w32.target_layer_ids, max_len=max_len)
        else:
            tg = FastGraphedTarget(target, dedit_w32.target_layer_ids, max_len=max_len)
        for w in [1, 16, 17, 32]:
            tg.capture(w)

        # 1. AR baseline
        _ = ar_generate_fast(tg, prompts[0]["ids"], 64, stop_ids)
        ar_rows = []
        for p in prompts:
            r = ar_generate_fast(tg, p["ids"], args.max_new_tokens, stop_ids, record_events=True)
            ar_rows.append({
                "suite": p["suite"],
                "tpot": r.time_per_output_token,
                "step_ms": st.mean(r.step_ms),
                "n_out": r.num_output_tokens,
                "sha": tok_sha(r.output_ids[0, r.num_input_tokens:].tolist()),
            })
        ar_tpot = st.mean([r["tpot"] for r in ar_rows])
        print(f"AR Baseline (w=1): {1/ar_tpot:.1f} tok/s ({ar_tpot*1000:.2f} ms/tok)", flush=True)

        header = (
            f"{'Method':28s} | {'tau':>5s} | {'Draft':>6s} | {'Verify':>6s} | "
            f"{'Round':>6s} | {'tok/s':>7s} | {'x AR':>5s} | {'vs P1':>7s} | {'W32Par':>6s}"
        )
        print(header)
        print("-" * len(header))

        setting_out = {"ar_tok_s": 1.0 / ar_tpot, "ar_tpot_ms": ar_tpot * 1000.0, "cells": {}}
        w32_ref_shas = None
        bf16_p1_toks = None
        fp8_p1_toks = None

        def eval_cell(label: str, run_fn, is_w32: bool = False):
            nonlocal w32_ref_shas, bf16_p1_toks, fp8_p1_toks
            # Warmup on prompt 0
            _ = run_fn(prompts[0]["ids"], 128)
            rows = []
            for idx_p, p in enumerate(prompts):
                r = run_fn(p["ids"], args.max_new_tokens)
                r["suite"] = p["suite"]
                r["sha"] = tok_sha(r["ids"])
                rows.append(r)
            if is_w32 and w32_ref_shas is None:
                w32_ref_shas = [r["sha"] for r in rows]
            par = (
                sum(r["sha"] == w32_ref_shas[i] for i, r in enumerate(rows))
                if (is_w32 and w32_ref_shas is not None)
                else sum(r["sha"] == ar_rows[i]["sha"] for i, r in enumerate(rows))
            )
            # Macro average over suites (matching official DEdit paper aggregation)
            suite_tpots = [st.mean([r["tpot"] for r in rows if r["suite"] == s]) for s in SUITES]
            suite_taus = [st.mean([r["tau"] for r in rows if r["suite"] == s]) for s in SUITES]
            mean_tpot = st.mean(suite_tpots)
            mean_tau = st.mean(suite_taus)
            mean_d = st.mean([r["draft_ms"] for r in rows])
            mean_v = st.mean([r["verify_ms"] for r in rows])
            tok_s = 1.0 / mean_tpot
            x_ar = ar_tpot / mean_tpot

            if label == "FastDEdit W32 BF16 P1":
                bf16_p1_toks = tok_s
            if label == "FastDEdit W32 FP8 P1":
                fp8_p1_toks = tok_s

            vs_p1 = "   —   "
            if "FastDEdit W32 BF16" in label and bf16_p1_toks and label != "FastDEdit W32 BF16 P1":
                vs_p1 = f"{(tok_s / bf16_p1_toks - 1)*100:+6.1f}%"
            elif "FastDEdit W32 FP8" in label and fp8_p1_toks and label != "FastDEdit W32 FP8 P1":
                vs_p1 = f"{(tok_s / fp8_p1_toks - 1)*100:+6.1f}%"

            par_str = f"{par}/{len(prompts)}" if is_w32 else "  n/a "
            print(
                f"{label:28s} | {mean_tau:5.2f} | {mean_d:5.2f}m | {mean_v:5.2f}m | "
                f"{mean_d+mean_v:5.2f}m | {tok_s:7.1f} | {x_ar:5.2f}x | {vs_p1:>7s} | {par_str:>6s}",
                flush=True,
            )
            setting_out["cells"][label] = {
                "tau": mean_tau,
                "draft_ms": mean_d,
                "verify_ms": mean_v,
                "round_ms": mean_d + mean_v,
                "tok_s": tok_s,
                "speedup_vs_ar": x_ar,
                "w32_parity": f"{par}/{len(prompts)}" if is_w32 else None,
                "per_suite": {
                    s: {
                        "tau": st.mean([r["tau"] for r in rows if r["suite"] == s]),
                        "tok_s": 1.0 / st.mean([r["tpot"] for r in rows if r["suite"] == s]),
                    }
                    for s in SUITES
                },
            }

        # 2. Baseline DEdit W32 (P1, P2, P3)
        for npass in [1, 2, 3]:
            base = (
                GraphedOnePass(dedit_w32, target, pm, 32, max_len, 0.0)
                if npass == 1
                else GraphedMultiPass(dedit_w32, target, pm, 32, max_len, 0.0, npass)
            )
            eval_cell(
                f"Baseline DEdit W32 P{npass}",
                lambda ids, mnt, b=base, np_=npass: run_baseline_dedit(dedit_w32, target, b, tg, ids, mnt, stop_ids, 32, np_),
                is_w32=True,
            )
            del base
            torch.cuda.empty_cache()

        # 3. Same-discipline optimized DFlash W16 (BF16 & FP8) + Domino W16
        for prec in ["bf16", "fp8"]:
            fd_df = FastDEditDrafter(dflash_w16, target, 16, max_len, num_passes=1, precision=prec)
            eval_cell(
                f"Fast DFlash W16 ({prec.upper()}) P1",
                lambda ids, mnt, d=fd_df: (
                    lambda r: {
                        "ids": r.output_ids[0, r.num_input_tokens:].tolist(),
                        "n_out": r.num_output_tokens,
                        "tpot": r.time_per_output_token,
                        "tau": st.mean(r.acceptance_lengths),
                        "draft_ms": st.mean(r.draft_ms) if r.draft_ms else 0.0,
                        "verify_ms": st.mean(r.verify_ms) if r.verify_ms else 0.0,
                    }
                )(fast_dedit_generate(d, tg, ids, mnt, stop_ids, record_events=True)),
                is_w32=False,
            )
            del fd_df
            torch.cuda.empty_cache()

        if domino_w16 is not None and DominoGraphedRefiner is not None:
            dom_ref = DominoGraphedRefiner(domino_w16, target, pm, 16, 16, 0.0, max_len=max_len)
            eval_cell(
                "Domino W16 (Graphed) P1",
                lambda ids, mnt, dr=dom_ref: run_domino_w16(domino_w16, target, dr, tg, ids, mnt, stop_ids),
                is_w32=False,
            )
            del dom_ref
            torch.cuda.empty_cache()

        # 4. FastDEdit W32 BF16 (P1, P2, P3)
        for npass in [1, 2, 3]:
            fd = FastDEditDrafter(dedit_w32, target, 32, max_len, num_passes=npass, precision="bf16")
            eval_cell(
                f"FastDEdit W32 BF16 P{npass}",
                lambda ids, mnt, d=fd: (
                    lambda r: {
                        "ids": r.output_ids[0, r.num_input_tokens:].tolist(),
                        "n_out": r.num_output_tokens,
                        "tpot": r.time_per_output_token,
                        "tau": st.mean(r.acceptance_lengths),
                        "draft_ms": st.mean(r.draft_ms) if r.draft_ms else 0.0,
                        "verify_ms": st.mean(r.verify_ms) if r.verify_ms else 0.0,
                    }
                )(fast_dedit_generate(d, tg, ids, mnt, stop_ids, record_events=True)),
                is_w32=True,
            )
            del fd
            torch.cuda.empty_cache()

        # 5. FastDEdit W32 FP8 (full vocab 152K: P1, P2, P3; plus lossless V=98K: P2, P3)
        for vsz, tag in [(None, "FP8"), (98304, "FP8+V98K")]:
            passes = [1, 2, 3] if vsz is None else [2, 3]
            for npass in passes:
                fd = FastDEditDrafter(
                    dedit_w32, target, 32, max_len, num_passes=npass,
                    precision="fp8", draft_vocab_size=vsz, eos_token_id=tokenizer.eos_token_id,
                )
                eval_cell(
                    f"FastDEdit W32 {tag} P{npass}",
                    lambda ids, mnt, d=fd: (
                        lambda r: {
                            "ids": r.output_ids[0, r.num_input_tokens:].tolist(),
                            "n_out": r.num_output_tokens,
                            "tpot": r.time_per_output_token,
                            "tau": st.mean(r.acceptance_lengths),
                            "draft_ms": st.mean(r.draft_ms) if r.draft_ms else 0.0,
                            "verify_ms": st.mean(r.verify_ms) if r.verify_ms else 0.0,
                        }
                    )(fast_dedit_generate(d, tg, ids, mnt, stop_ids, record_events=True)),
                    is_w32=True,
                )
                del fd
                torch.cuda.empty_cache()

        all_results["settings"][setting_key] = setting_out
        del tg
        torch.cuda.empty_cache()

    args.out_json.write_text(json.dumps(all_results, indent=2) + "\n")
    print(f"\nSaved full results to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
