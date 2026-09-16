"""GT-Preserve iterative refinement under full CUDA graph replay.

Pass 1 predicts from the normal all-mask canvas. Every later pass replaces the
proposal positions with the previous pass's argmax tokens and applies the same
shared drafter again. One graph therefore captures all requested drafter
forwards and token-canvas glue, while the target verifier is still called once
per speculative round.

CUDA graphs require fixed shapes, so context widths are captured lazily in
separate buckets that share one memory pool. A static draft KV cache and an
explicit padded attention mask keep each bucket's shapes fixed. As in the
established P2 Full-CG path, padded-K reductions may change borderline draft
argmaxes, but every committed output token remains target-verified.

The pass-1 confidence softmax from the established P2 protocol is retained
even though token fill plus full update does not consume it. P2, P3, and P4
therefore differ only by added shared-drafter refinement forwards. The
prompt-wide pass-1 cache prefill remains outside the TPOT boundary; every later
operation is timed.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch


class StaticDraftCache:
    """Fixed-shape stand-in for DynamicCache, driving the pinned attention.

    The pinned Qwen3DFlashAttention calls exactly three things on its cache:
    update(k, v, layer_idx, {"cache_position": ...}) inside the forward, and
    get_seq_length()/crop(n) from the generate loop. update() index-copies
    into preallocated buffers and returns them full-length; the mask hides the
    tail. crop() only moves the logical length: later passes index-copy over
    the same slots written by pass 1.
    """

    def __init__(
        self, n_layers: int, kv_heads: int, head_dim: int, max_len: int, dtype, device
    ) -> None:
        self.max_len = max_len
        self.k = [
            torch.zeros(1, kv_heads, max_len, head_dim, dtype=dtype, device=device)
            for _ in range(n_layers)
        ]
        self.v = [
            torch.zeros(1, kv_heads, max_len, head_dim, dtype=dtype, device=device)
            for _ in range(n_layers)
        ]
        self._len = 0

    def update(self, k, v, layer_idx, cache_kwargs):
        pos = cache_kwargs["cache_position"]
        self.k[layer_idx].index_copy_(2, pos, k)
        self.v[layer_idx].index_copy_(2, pos, v)
        return self.k[layer_idx], self.v[layer_idx]

    def get_seq_length(self) -> int:
        return self._len

    def crop(self, n: int) -> None:
        self._len = n


class GraphedMultiPass:
    """One graph per context width, replaying all requested draft passes."""

    NOISE = None  # block_size, set in __init__

    def __init__(
        self,
        model,
        target,
        public_model,
        block_size: int,
        max_len: int,
        temperature: float,
        num_passes: int,
    ) -> None:
        if temperature != 0.0:
            raise ValueError("graphed multi-pass supports temperature=0 only")
        if num_passes < 2:
            raise ValueError("graphed multi-pass requires at least two passes")
        self.model = model
        self.embed = target.model.embed_tokens
        self.head = target.lm_head
        self.sample = public_model.sample
        self.block = block_size
        self.num_passes = num_passes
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
        # Shared across buckets (shapes do not depend on ctx): the mask over
        # the full static K length, sized to the widest query the graphs use.
        self.mask = torch.zeros(1, 1, block_size, max_len, dtype=dtype, device=dev)
        self.neg = torch.finfo(dtype).min
        # Per-bucket state: (graph, input buffers, output buffers)
        self._buckets: dict[int, dict] = {}
        self._pool = None
        self.dev = dev
        self.dtype = dtype

    # ---- the captured region -------------------------------------------

    def _body(self, b: dict) -> None:
        """All passes plus glue, reading and writing only static buffers.

        The first two passes mirror the established week-5 defaults
        (fill=token, final_update=full). Additional passes recursively use the
        previous pass's full argmax proposal.
        """
        model, cache = self.model, self.cache
        h1 = model(
            target_hidden=b["th"],
            noise_embedding=self.embed(b["blk"]),
            position_ids=b["pos"],
            attention_mask=self.mask,
            past_key_values=cache,
            use_cache=True,
            cache_position=b["cpos"],
            is_causal=False,
        )
        logits1 = self.head(h1[:, 1 - self.block :, :])
        predictions = logits1.argmax(dim=-1)
        # Dead under final_update=full; kept so the graphed arm does the same
        # arithmetic as the established P2 Full-CG arm.
        logits1.float().softmax(dim=-1).amax(dim=-1)
        for _ in range(1, self.num_passes):
            next_block = torch.cat([b["blk"][:, :1], predictions], dim=1)
            hidden = model(
                target_hidden=b["th"],
                noise_embedding=self.embed(next_block),
                position_ids=b["pos"],
                attention_mask=self.mask,
                past_key_values=cache,
                use_cache=True,
                cache_position=b["cpos"],
                is_causal=False,
            )
            logits = self.head(hidden[:, 1 - self.block :, :])
            predictions = logits.argmax(dim=-1)
        b["out"].copy_(predictions)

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
        # Warm up on a side stream (cuDNN/cuBLAS autotune must not be captured),
        # then capture into the shared pool so 17 buckets cost one peak, not 17.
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

    # ---- per-block entry point ------------------------------------------

    @torch.no_grad()
    def refine(self, target_hidden, block_ids, start: int):
        """Run one block's iterative refinement; return (1, block-1) tokens.

        `start` is the absolute position of the block's first (committed)
        token; cache slots [start-ctx, start+block) get (re)written exactly as
        the eager loop's append/crop sequence nets out to.
        """
        ctx = target_hidden.shape[1]
        b = self._bucket(ctx)
        lo = start - ctx
        span = ctx + self.block
        b["th"].copy_(target_hidden)
        b["blk"].copy_(block_ids)
        idx = torch.arange(lo, lo + span, device=self.dev)
        b["pos"].copy_(idx.unsqueeze(0))
        b["cpos"].copy_(idx)
        # Valid K = everything written after this block's copies land.
        self.mask.fill_(self.neg)
        self.mask[..., : start + self.block].zero_()
        b["graph"].replay()
        return b["out"]


@torch.inference_mode()
def multi_pass_generate_graphed(
    public_model,
    model,
    target,
    graphed: GraphedMultiPass,
    input_ids: torch.LongTensor,
    max_new_tokens: int,
    stop_token_ids,
    temperature: float,
    block_size: int,
    return_stats: bool,
):
    """Generate with the full multi-pass region replayed per block.

    The prompt-wide first pass-1 forward runs eagerly because its context width
    is unbounded. Its cache prefill is outside the decode-time boundary;
    passes 2 through N and all later blocks remain timed.
    """
    sample = public_model.sample
    extract = public_model.extract_context_feature
    _cuda_time = public_model._cuda_time
    mask_token_id = model.mask_token_id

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
    past_key_values_target = public_model.DynamicCache()
    draft_cache = graphed.cache
    draft_cache._len = 0

    prefill_start = _cuda_time() if return_stats else None
    output = target(
        input_ids,
        position_ids=position_ids[:, :num_input_tokens],
        past_key_values=past_key_values_target,
        use_cache=True,
        logits_to_keep=1,
        output_hidden_states=True,
    )
    output_ids[:, :num_input_tokens] = input_ids
    output_ids[:, num_input_tokens : num_input_tokens + 1] = sample(
        output.logits, temperature
    )
    target_hidden = extract(output.hidden_states, model.target_layer_ids)
    time_to_first_token = _cuda_time() - prefill_start if return_stats else None

    decode_start = _cuda_time() if return_stats else None
    acceptance_lengths: list[int] = []
    start = num_input_tokens
    draft_prefill = True

    while start < max_length:
        block_output_ids = output_ids[:, start : start + block_size].clone()
        ctx = target_hidden.shape[1]

        if ctx <= block_size + 1 and not draft_prefill:
            final_predictions = graphed.refine(target_hidden, block_output_ids, start)
        else:
            # Prompt-wide first block: same math, eager kernels, same cache.
            cache_len = draft_cache.get_seq_length()
            span_idx = torch.arange(cache_len, start + block_size, device=target.device)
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
            logits1 = target.lm_head(h1[:, 1 - block_size :, :])
            pred1 = sample(logits1)

            # Match the pinned timing boundary: exclude only the prompt-wide
            # pass-1 draft-cache prefill, while passes 2 through N stay timed.
            if draft_prefill:
                draft_prefill = False
                if return_stats:
                    decode_start = _cuda_time()

            logits1.float().softmax(dim=-1).amax(dim=-1)
            final_predictions = pred1
            for _ in range(1, graphed.num_passes):
                next_block = block_output_ids.clone()
                next_block[:, 1:] = final_predictions
                hidden = model(
                    target_hidden=target_hidden,
                    noise_embedding=target.model.embed_tokens(next_block),
                    position_ids=span_idx.unsqueeze(0),
                    attention_mask=graphed.mask,
                    past_key_values=draft_cache,
                    use_cache=True,
                    cache_position=span_idx,
                    is_causal=False,
                )
                final_predictions = sample(
                    target.lm_head(hidden[:, 1 - block_size :, :])
                )
        draft_cache.crop(start)
        block_output_ids[:, 1:] = final_predictions

        output = target(
            block_output_ids,
            position_ids=position_ids[:, start : start + block_size],
            past_key_values=past_key_values_target,
            use_cache=True,
            output_hidden_states=True,
        )
        posterior = sample(output.logits, temperature)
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
        past_key_values_target.crop(start)
        acceptance_lengths.append(acceptance_length + 1)
        target_hidden = extract(output.hidden_states, model.target_layer_ids)[
            :, : acceptance_length + 1, :
        ]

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
        num_draft_passes=graphed.num_passes,
    )
