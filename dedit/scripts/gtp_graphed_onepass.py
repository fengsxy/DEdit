"""DFlash / GT-Preserve pass 1 with the drafter forward under CUDA graph.

The last row needed to close the +-graph matrix: without it the control is
the only arm still paying eager launch tax, and "5L p2 CG beats control by
+24%" conflates the method effect (tau, trained) with the implementation
effect (launches, free). With it, every arm has an eager row and a CG row and
any comparison can be made same-discipline.

This is GraphedTwoPass minus the second forward and the glue: one drafter
forward + lm_head + argmax per bucket, same StaticDraftCache, same masked
static K, same shared memory pool, same lazy per-ctx-width capture, same
eager prompt-wide first block outside the TPOT boundary. Divergence behaviour
is therefore also the same (fixed-K vs growing-K reduction order can flip a
borderline draft argmax; outputs stay byte-equal by verify construction, tau
drifts epsilon-unbiased in aggregate) -- gated by verify_cg_gtp.py --pass1
against the recorded eager rows in results/full.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
from gtp_graphed_multipass import StaticDraftCache


class GraphedOnePass:
    """One graph per ctx width, replaying {forward, lm_head, argmax}."""

    def __init__(
        self,
        model,
        target,
        public_model,
        block_size: int,
        max_len: int,
        temperature: float,
    ) -> None:
        if temperature != 0.0:
            raise ValueError("graphed one-pass supports temperature=0 only")
        self.model = model
        self.embed = target.model.embed_tokens
        self.head = target.lm_head
        self.block = block_size
        dev = target.device
        cfg = model.config
        dtype = next(model.parameters()).dtype
        self.cache = StaticDraftCache(
            cfg.num_hidden_layers,
            cfg.num_key_value_heads,
            getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads),
            max_len,
            dtype,
            dev,
        )
        n_tl = len(model.target_layer_ids)
        self.th_width = n_tl * target.config.hidden_size
        self.mask = torch.zeros(1, 1, block_size, max_len, dtype=dtype, device=dev)
        self.neg = torch.finfo(dtype).min
        self._buckets: dict[int, dict] = {}
        self._pool = None
        self.dev = dev
        self.dtype = dtype

    def _body(self, b: dict) -> None:
        h = self.model(
            target_hidden=b["th"],
            noise_embedding=self.embed(b["blk"]),
            position_ids=b["pos"],
            attention_mask=self.mask,
            past_key_values=self.cache,
            use_cache=True,
            cache_position=b["cpos"],
            is_causal=False,
        )
        logits = self.head(h[:, 1 - self.block :, :])
        b["out"].copy_(logits.argmax(dim=-1))

    def _bucket(self, ctx: int) -> dict:
        b = self._buckets.get(ctx)
        if b is not None:
            return b
        span = ctx + self.block
        b = {
            "th": torch.zeros(1, ctx, self.th_width, dtype=self.dtype, device=self.dev),
            "blk": torch.zeros(1, self.block, dtype=torch.long, device=self.dev),
            "pos": torch.zeros(1, span, dtype=torch.long, device=self.dev),
            "cpos": torch.zeros(span, dtype=torch.long, device=self.dev),
            "out": torch.zeros(1, self.block - 1, dtype=torch.long, device=self.dev),
        }
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self._body(b)
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        if self._pool is None:
            with torch.cuda.graph(g):
                self._body(b)
            self._pool = g.pool()
        else:
            with torch.cuda.graph(g, pool=self._pool):
                self._body(b)
        b["graph"] = g
        self._buckets[ctx] = b
        return b

    @torch.no_grad()
    def draft(self, target_hidden, block_ids, start: int):
        ctx = target_hidden.shape[1]
        b = self._bucket(ctx)
        lo = start - ctx
        span = ctx + self.block
        b["th"].copy_(target_hidden)
        b["blk"].copy_(block_ids)
        idx = torch.arange(lo, lo + span, device=self.dev)
        b["pos"].copy_(idx.unsqueeze(0))
        b["cpos"].copy_(idx)
        self.mask.fill_(self.neg)
        self.mask[..., : start + self.block].zero_()
        b["graph"].replay()
        return b["out"]


@torch.inference_mode()
def dflash_generate_graphed(
    public_model,
    model,
    target,
    graphed: GraphedOnePass,
    input_ids: torch.LongTensor,
    max_new_tokens: int,
    stop_token_ids,
    temperature: float,
    block_size: int,
    return_stats: bool,
    graphed_target=None,
):
    """The pinned dflash_generate with the drafter call replayed per block.

    Control flow mirrors dflash/model.py's dflash_generate (the pinned
    official loop) line for line -- same buffers, same stats boundary (first
    draft forward excluded as prefill), same stop handling -- with the block
    body swapped for a graph replay after the first block.
    """
    sample = public_model.sample
    extract = public_model.extract_context_feature
    _cuda_time = public_model._cuda_time
    mask_token_id = model.mask_token_id
    if graphed_target is not None and float(temperature) != 0.0:
        raise ValueError("target CUDA Graph currently supports greedy decode")

    num_input_tokens = input_ids.shape[1]
    max_length = num_input_tokens + max_new_tokens
    if max_length + block_size > graphed.cache.max_len:
        raise ValueError(
            f"static cache too small: need {max_length + block_size}, "
            f"have {graphed.cache.max_len}"
        )

    output_ids = torch.full(
        (1, max_length + block_size),
        mask_token_id,
        dtype=torch.long,
        device=target.device,
    )
    position_ids = torch.arange(output_ids.shape[1], device=target.device).unsqueeze(0)
    past_key_values_target = (
        None if graphed_target is not None else public_model.DynamicCache()
    )
    draft_cache = graphed.cache
    draft_cache._len = 0

    prefill_start = _cuda_time() if return_stats else None
    if graphed_target is None:
        output = target(
            input_ids,
            position_ids=position_ids[:, :num_input_tokens],
            past_key_values=past_key_values_target,
            use_cache=True,
            logits_to_keep=1,
            output_hidden_states=True,
        )
        anchor = sample(output.logits, temperature)
        target_hidden = extract(output.hidden_states, model.target_layer_ids)
    else:
        anchor, target_hidden = graphed_target.prefill(
            input_ids,
            need_hidden=True,
        )
        anchor = anchor.unsqueeze(1)
        if target_hidden is None:
            raise RuntimeError("target prefill did not return hidden states")
    output_ids[:, :num_input_tokens] = input_ids
    output_ids[:, num_input_tokens : num_input_tokens + 1] = anchor
    time_to_first_token = _cuda_time() - prefill_start if return_stats else None

    decode_start = _cuda_time() if return_stats else None
    acceptance_lengths: list[int] = []
    start = num_input_tokens
    draft_prefill = True

    while start < max_length:
        block_output_ids = output_ids[:, start : start + block_size].clone()
        ctx = target_hidden.shape[1]

        if ctx <= block_size + 1 and not draft_prefill:
            block_output_ids[:, 1:] = graphed.draft(
                target_hidden, block_output_ids, start
            )
        else:
            cache_len = draft_cache.get_seq_length()
            span_idx = torch.arange(cache_len, start + block_size, device=target.device)
            graphed.mask.fill_(graphed.neg)
            graphed.mask[..., : start + block_size].zero_()
            h = model(
                target_hidden=target_hidden,
                noise_embedding=target.model.embed_tokens(block_output_ids),
                position_ids=span_idx.unsqueeze(0),
                attention_mask=graphed.mask,
                past_key_values=draft_cache,
                use_cache=True,
                cache_position=span_idx,
                is_causal=False,
            )
            block_output_ids[:, 1:] = sample(
                target.lm_head(h[:, 1 - block_size :, :]), temperature
            )
        draft_cache.crop(start)

        if draft_prefill:
            draft_prefill = False
            if return_stats:
                decode_start = _cuda_time()

        if graphed_target is None:
            output = target(
                block_output_ids,
                position_ids=position_ids[:, start : start + block_size],
                past_key_values=past_key_values_target,
                use_cache=True,
                output_hidden_states=True,
            )
            posterior = sample(output.logits, temperature)
            next_target_hidden = extract(
                output.hidden_states,
                model.target_layer_ids,
            )
        else:
            posterior, next_target_hidden = graphed_target.replay_verify(
                block_output_ids,
                start=start,
            )
        acceptance_length = (
            (block_output_ids[:, 1:] == posterior[:, :-1])
            .cumprod(dim=1)
            .sum(dim=1)[0]
            .item()
        )
        output_ids[:, start : start + acceptance_length + 1] = block_output_ids[
            :, : acceptance_length + 1
        ]
        output_ids[:, start + acceptance_length + 1] = posterior[:, acceptance_length]
        start += acceptance_length + 1
        if past_key_values_target is not None:
            past_key_values_target.crop(start)
        acceptance_lengths.append(acceptance_length + 1)
        target_hidden = next_target_hidden[:, : acceptance_length + 1, :]

        if stop_token_ids is not None and any(
            stop_token_id in output_ids[:, num_input_tokens:]
            for stop_token_id in stop_token_ids
        ):
            break

    output_ids = output_ids[:, : min(start + 1, max_length)]
    if stop_token_ids is not None:
        stop_tensor = torch.tensor(stop_token_ids, device=output_ids.device)
        stop_indices = torch.isin(
            output_ids[0][num_input_tokens:], stop_tensor
        ).nonzero(as_tuple=True)[0]
        if stop_indices.numel() > 0:
            output_ids = output_ids[:, : num_input_tokens + stop_indices[0] + 1]

    if not return_stats:
        return output_ids
    num_output_tokens = output_ids.shape[1] - num_input_tokens
    total_decode_time = _cuda_time() - decode_start
    return SimpleNamespace(
        output_ids=output_ids,
        num_input_tokens=num_input_tokens,
        num_output_tokens=num_output_tokens,
        time_to_first_token=time_to_first_token,
        time_per_output_token=(
            total_decode_time / num_output_tokens if num_output_tokens > 0 else 0.0
        ),
        acceptance_lengths=acceptance_lengths,
    )
