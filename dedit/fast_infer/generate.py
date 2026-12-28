"""Clean, low-overhead speculative decoding & AR loops for full-CUDA-Graph evaluation."""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Optional

import torch


def _cuda_time() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.inference_mode()
def ar_generate_fast(
    verifier,
    input_ids: torch.LongTensor,
    max_new_tokens: int,
    stop_token_ids: Optional[list[int]] = None,
    record_events: bool = False,
):
    """Target-only greedy autoregressive baseline (width 1) on any GraphedTarget."""
    dev = input_ids.device
    n_in = input_ids.shape[1]
    max_length = n_in + max_new_tokens
    stop_set = set(stop_token_ids or [])

    output_ids = torch.empty((1, max_length + 1), dtype=torch.long, device=dev)
    verifier.reset()

    t0 = _cuda_time()
    nxt, _ = verifier.prefill(input_ids)
    output_ids[:, :n_in] = input_ids
    output_ids[:, n_in : n_in + 1] = nxt[:, -1:]
    ttft = _cuda_time() - t0

    decode_start = _cuda_time()
    start = n_in
    step_events = []

    if stop_set and int(nxt[0, -1].item()) in stop_set:
        n_out = 1
        return SimpleNamespace(
            output_ids=output_ids[:, : n_in + 1],
            num_input_tokens=n_in,
            num_output_tokens=n_out,
            time_to_first_token=ttft,
            time_per_output_token=0.0,
            decode_time_s=0.0,
            step_ms=[],
        )

    while start < max_length:
        cur = output_ids[:, start : start + 1]
        if record_events:
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            post, _ = verifier.verify(cur, start)
            e_ev.record()
            step_events.append((s_ev, e_ev))
        else:
            post, _ = verifier.verify(cur, start)
        tok = int(post[0, 0].item())
        start += 1
        output_ids[0, start] = tok
        if tok in stop_set:
            break

    end_len = min(start + 1, max_length)
    out = output_ids[:, :end_len]
    if stop_set:
        st_t = torch.tensor(list(stop_set), device=dev)
        idx = torch.isin(out[0, n_in:], st_t).nonzero(as_tuple=True)[0]
        if idx.numel() > 0:
            out = out[:, : n_in + int(idx[0].item()) + 1]
    n_out = out.shape[1] - n_in
    dt = _cuda_time() - decode_start
    step_ms = [s.elapsed_time(e) for s, e in step_events] if record_events else []
    return SimpleNamespace(
        output_ids=out,
        num_input_tokens=n_in,
        num_output_tokens=n_out,
        time_to_first_token=ttft,
        time_per_output_token=dt / n_out if n_out > 0 else 0.0,
        decode_time_s=dt,
        step_ms=step_ms,
    )


@torch.inference_mode()
def fast_dedit_generate(
    drafter,
    verifier,
    input_ids: torch.LongTensor,
    max_new_tokens: int,
    stop_token_ids: Optional[list[int]] = None,
    record_events: bool = False,
):
    """Full-CUDA-Graph DEdit decoding with zero host-side bloat.

    Timing boundary matches the official DFlash/DEdit protocol:
    - prefill + prompt-wide Pass 1 draft cache fill are excluded from decode_time_s;
    - Pass 2..K of block 0, all verifications, and all subsequent blocks are timed.
    """
    dev = input_ids.device
    W = drafter.block_size
    n_in = input_ids.shape[1]
    max_length = n_in + max_new_tokens
    if max_length + W > min(drafter.max_len, verifier.max_len):
        raise ValueError(
            f"static cache too small: need {max_length + W}, "
            f"have drafter={drafter.max_len}, verifier={verifier.max_len}"
        )

    stop_set = set(stop_token_ids or [])
    output_ids = torch.empty((1, max_length + W + 1), dtype=torch.long, device=dev)
    verifier.reset()

    t0 = _cuda_time()
    nxt, target_hidden = verifier.prefill(input_ids)
    output_ids[:, :n_in] = input_ids
    anchor = nxt[:, -1:].contiguous()
    output_ids[:, n_in : n_in + 1] = anchor
    ttft = _cuda_time() - t0

    # Block 0: prompt-wide Pass 1 outside TPOT boundary (matches official protocol)
    start = n_in
    preds1 = drafter.prefill_pass1(target_hidden, anchor, start)

    decode_start = _cuda_time()
    acceptance_lengths: list[int] = []
    draft_events = []
    verify_events = []

    # Block 0 edit passes (Pass 2..K) ARE timed
    if drafter.num_passes > 1:
        block_ids = drafter.prefill_edit_passes(preds1)
    else:
        block_ids = drafter.out_block_buf

    # Verify block 0
    if record_events:
        vs = torch.cuda.Event(enable_timing=True)
        ve = torch.cuda.Event(enable_timing=True)
        vs.record()
        posterior, feat = verifier.verify(block_ids, start)
        ve.record()
        verify_events.append((vs, ve))
    else:
        posterior, feat = verifier.verify(block_ids, start)

    while True:
        a = int((block_ids[0, 1:] == posterior[0, :-1]).cumprod(dim=0).sum().item())
        accepted = a + 1
        output_ids[0, start : start + accepted] = block_ids[0, :accepted]
        bonus = posterior[0, a : a + 1]
        output_ids[0, start + accepted] = bonus[0]
        old_start = start
        start += accepted
        acceptance_lengths.append(accepted)

        # Check stop token ONLY in the newly committed [old_start .. start] slice!
        if stop_set:
            new_slice = output_ids[0, old_start : start + 1]
            # Fast single-token / small-slice check (at most W+1 tokens, vs full 4096 scan!)
            if any(int(t) in stop_set for t in new_slice.tolist()):
                break
        if start >= max_length:
            break

        # Subsequent rounds: ONE single static CUDA Graph replay for ALL passes!
        if record_events:
            ds = torch.cuda.Event(enable_timing=True)
            de = torch.cuda.Event(enable_timing=True)
            ds.record()
            block_ids = drafter.draft_block(feat, bonus, old_start, accepted, start)
            de.record()
            draft_events.append((ds, de))
        else:
            block_ids = drafter.draft_block(feat, bonus, old_start, accepted, start)

        if record_events:
            vs = torch.cuda.Event(enable_timing=True)
            ve = torch.cuda.Event(enable_timing=True)
            vs.record()
            posterior, feat = verifier.verify(block_ids, start)
            ve.record()
            verify_events.append((vs, ve))
        else:
            posterior, feat = verifier.verify(block_ids, start)

    out = output_ids[:, : min(start + 1, max_length)]
    if stop_set:
        st_t = torch.tensor(list(stop_set), device=dev)
        idx = torch.isin(out[0, n_in:], st_t).nonzero(as_tuple=True)[0]
        if idx.numel() > 0:
            out = out[:, : n_in + int(idx[0].item()) + 1]

    n_out = out.shape[1] - n_in
    dt = _cuda_time() - decode_start
    draft_ms = [s.elapsed_time(e) for s, e in draft_events] if record_events else []
    verify_ms = [s.elapsed_time(e) for s, e in verify_events] if record_events else []
    return SimpleNamespace(
        output_ids=out,
        num_input_tokens=n_in,
        num_output_tokens=n_out,
        time_to_first_token=ttft,
        time_per_output_token=dt / n_out if n_out > 0 else 0.0,
        decode_time_s=dt,
        acceptance_lengths=acceptance_lengths,
        draft_ms=draft_ms,
        verify_ms=verify_ms,
    )
