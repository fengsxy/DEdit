"""Full CUDA-graph replay for a frozen drafter and a separate editor."""

from __future__ import annotations

from types import SimpleNamespace

import torch


class StaticDraftCache:
    """Fixed-shape KV cache compatible with the pinned DFlash attention."""

    def __init__(
        self,
        n_layers: int,
        kv_heads: int,
        head_dim: int,
        max_len: int,
        dtype,
        device,
    ) -> None:
        self.max_len = max_len
        self.k = [
            torch.zeros(
                1, kv_heads, max_len, head_dim, dtype=dtype, device=device
            )
            for _ in range(n_layers)
        ]
        self.v = [
            torch.zeros(
                1, kv_heads, max_len, head_dim, dtype=dtype, device=device
            )
            for _ in range(n_layers)
        ]
        self._len = 0

    def update(self, key, value, layer_idx, cache_kwargs):
        positions = cache_kwargs["cache_position"]
        self.k[layer_idx].index_copy_(2, positions, key)
        self.v[layer_idx].index_copy_(2, positions, value)
        return self.k[layer_idx], self.v[layer_idx]

    def get_seq_length(self) -> int:
        return self._len

    def crop(self, length: int) -> None:
        self._len = length


class GraphedCrossPair:
    """Capture pass 1, pass 2, and token-canvas glue in one graph."""

    def __init__(
        self,
        drafter,
        editor,
        target,
        block_size: int,
        max_len: int,
        temperature: float,
    ) -> None:
        if temperature != 0.0:
            raise ValueError("cross-pair graph supports greedy decoding only")
        if drafter is editor:
            raise ValueError("cross-pair graph requires separate model objects")
        if int(drafter.block_size) != int(editor.block_size):
            raise ValueError("drafter/editor block sizes differ")
        if int(drafter.mask_token_id) != int(editor.mask_token_id):
            raise ValueError("drafter/editor mask token ids differ")
        if list(drafter.target_layer_ids) != list(editor.target_layer_ids):
            raise ValueError("drafter/editor target layers differ")
        if next(drafter.parameters()).dtype != next(editor.parameters()).dtype:
            raise ValueError("drafter/editor dtypes differ")
        if next(drafter.parameters()).device != next(editor.parameters()).device:
            raise ValueError("drafter/editor devices differ")

        self.drafter = drafter
        self.editor = editor
        self.embed = target.model.embed_tokens
        self.head = target.lm_head
        self.block_size = block_size
        self.max_len = max_len
        self.device = target.device
        self.dtype = next(drafter.parameters()).dtype

        def make_cache(model):
            config = model.config
            return StaticDraftCache(
                config.num_hidden_layers,
                config.num_key_value_heads,
                getattr(
                    config,
                    "head_dim",
                    config.hidden_size // config.num_attention_heads,
                ),
                max_len,
                self.dtype,
                self.device,
            )

        self.drafter_cache = make_cache(drafter)
        self.editor_cache = make_cache(editor)
        target_width = target.config.hidden_size
        self.target_hidden_width = (
            len(drafter.target_layer_ids) * target_width
        )
        self.mask = torch.zeros(
            1,
            1,
            block_size,
            max_len,
            dtype=self.dtype,
            device=self.device,
        )
        self.mask_value = torch.finfo(self.dtype).min
        self._buckets: dict[int, dict] = {}
        self._pool = None

    def _body(self, bucket: dict) -> None:
        draft_hidden = self.drafter(
            target_hidden=bucket["target_hidden"],
            noise_embedding=self.embed(bucket["block"]),
            position_ids=bucket["position_ids"],
            attention_mask=self.mask,
            past_key_values=self.drafter_cache,
            use_cache=True,
            cache_position=bucket["cache_position"],
            is_causal=False,
        )
        pass1 = self.head(
            draft_hidden[:, 1 - self.block_size :, :]
        ).argmax(dim=-1)
        editor_block = torch.cat(
            [bucket["block"][:, :1], pass1], dim=1
        )
        editor_hidden = self.editor(
            target_hidden=bucket["target_hidden"],
            noise_embedding=self.embed(editor_block),
            position_ids=bucket["position_ids"],
            attention_mask=self.mask,
            past_key_values=self.editor_cache,
            use_cache=True,
            cache_position=bucket["cache_position"],
            is_causal=False,
        )
        final = self.head(
            editor_hidden[:, 1 - self.block_size :, :]
        ).argmax(dim=-1)
        bucket["pass1"].copy_(pass1)
        bucket["final"].copy_(final)

    def _bucket(self, context_width: int) -> dict:
        existing = self._buckets.get(context_width)
        if existing is not None:
            return existing

        span = context_width + self.block_size
        bucket = {
            "target_hidden": torch.zeros(
                1,
                context_width,
                self.target_hidden_width,
                dtype=self.dtype,
                device=self.device,
            ),
            "block": torch.zeros(
                1,
                self.block_size,
                dtype=torch.long,
                device=self.device,
            ),
            "position_ids": torch.zeros(
                1, span, dtype=torch.long, device=self.device
            ),
            "cache_position": torch.zeros(
                span, dtype=torch.long, device=self.device
            ),
            "pass1": torch.zeros(
                1,
                self.block_size - 1,
                dtype=torch.long,
                device=self.device,
            ),
            "final": torch.zeros(
                1,
                self.block_size - 1,
                dtype=torch.long,
                device=self.device,
            ),
        }

        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            for _ in range(3):
                self._body(bucket)
        torch.cuda.current_stream().wait_stream(side_stream)

        graph = torch.cuda.CUDAGraph()
        if self._pool is None:
            with torch.cuda.graph(graph):
                self._body(bucket)
            self._pool = graph.pool()
        else:
            with torch.cuda.graph(graph, pool=self._pool):
                self._body(bucket)
        bucket["graph"] = graph
        self._buckets[context_width] = bucket
        return bucket

    def refine(self, target_hidden, block_ids, start: int):
        context_width = target_hidden.shape[1]
        bucket = self._bucket(context_width)
        lower = start - context_width
        span = context_width + self.block_size
        positions = torch.arange(
            lower, lower + span, device=self.device
        )

        bucket["target_hidden"].copy_(target_hidden)
        bucket["block"].copy_(block_ids)
        bucket["position_ids"].copy_(positions.unsqueeze(0))
        bucket["cache_position"].copy_(positions)
        self.mask.fill_(self.mask_value)
        self.mask[..., : start + self.block_size].zero_()
        bucket["graph"].replay()
        return bucket["pass1"], bucket["final"]


def _first_stop_position(token_ids, stop_token_ids):
    if not stop_token_ids:
        return None
    stop = torch.tensor(
        stop_token_ids, dtype=token_ids.dtype, device=token_ids.device
    )
    positions = torch.isin(token_ids, stop).nonzero(as_tuple=True)[0]
    return int(positions[0].item()) if positions.numel() else None


@torch.inference_mode()
def cross_pair_generate_eager(
    public_model,
    drafter,
    editor,
    target,
    input_ids,
    max_new_tokens: int,
    stop_token_ids,
    temperature: float,
    block_size: int,
    return_stats: bool,
):
    """Eager reference for a frozen proposal and separate editor."""

    if temperature != 0.0:
        raise ValueError("cross-pair eager reference supports greedy decoding only")
    if drafter is editor:
        raise ValueError("cross-pair eager reference requires separate objects")

    sample = public_model.sample
    extract = public_model.extract_context_feature
    cuda_time = public_model._cuda_time
    input_length = input_ids.shape[1]
    max_length = input_length + max_new_tokens

    output_ids = torch.full(
        (1, max_length + block_size),
        int(drafter.mask_token_id),
        dtype=torch.long,
        device=target.device,
    )
    position_ids = torch.arange(
        output_ids.shape[1], device=target.device
    ).unsqueeze(0)
    target_cache = public_model.DynamicCache()
    drafter_cache = public_model.DynamicCache()
    editor_cache = public_model.DynamicCache()

    prefill_start = cuda_time() if return_stats else None
    target_output = target(
        input_ids,
        position_ids=position_ids[:, :input_length],
        past_key_values=target_cache,
        use_cache=True,
        logits_to_keep=1,
        output_hidden_states=True,
    )
    output_ids[:, :input_length] = input_ids
    output_ids[:, input_length : input_length + 1] = sample(
        target_output.logits, temperature
    )
    target_hidden = extract(
        target_output.hidden_states, drafter.target_layer_ids
    )
    time_to_first_token = (
        cuda_time() - prefill_start if return_stats else None
    )

    decode_start = cuda_time() if return_stats else None
    draft_prefill = True
    start = input_length
    acceptance_lengths: list[int] = []
    pass1_acceptance_lengths: list[int] = []

    while start < max_length:
        block = output_ids[:, start : start + block_size].clone()

        drafter_before = drafter_cache.get_seq_length()
        drafter_positions = torch.arange(
            drafter_before,
            start + block_size,
            device=target.device,
        )
        draft_hidden = drafter(
            target_hidden=target_hidden,
            noise_embedding=target.model.embed_tokens(block),
            position_ids=drafter_positions.unsqueeze(0),
            past_key_values=drafter_cache,
            use_cache=True,
            is_causal=False,
        )
        pass1_predictions = sample(
            target.lm_head(
                draft_hidden[:, 1 - block_size :, :]
            ),
            temperature,
        )

        if draft_prefill:
            draft_prefill = False
            if return_stats:
                decode_start = cuda_time()

        editor_block = torch.cat(
            [block[:, :1], pass1_predictions], dim=1
        )
        editor_before = editor_cache.get_seq_length()
        editor_positions = torch.arange(
            editor_before,
            start + block_size,
            device=target.device,
        )
        editor_hidden = editor(
            target_hidden=target_hidden,
            noise_embedding=target.model.embed_tokens(editor_block),
            position_ids=editor_positions.unsqueeze(0),
            past_key_values=editor_cache,
            use_cache=True,
            is_causal=False,
        )
        final_predictions = sample(
            target.lm_head(
                editor_hidden[:, 1 - block_size :, :]
            ),
            temperature,
        )

        drafter_cache.crop(start)
        editor_cache.crop(start)
        block[:, 1:] = final_predictions

        verified = target(
            block,
            position_ids=position_ids[:, start : start + block_size],
            past_key_values=target_cache,
            use_cache=True,
            output_hidden_states=True,
        )
        posterior = sample(verified.logits, temperature)
        target_draft = posterior[:, :-1]
        pass1_accepted = int(
            (pass1_predictions == target_draft)
            .cumprod(dim=1)
            .sum(dim=1)[0]
            .item()
        )
        accepted = int(
            (final_predictions == target_draft)
            .cumprod(dim=1)
            .sum(dim=1)[0]
            .item()
        )

        natural_emitted = accepted + 1
        emitted = min(natural_emitted, max_length - start)
        stop_position = _first_stop_position(
            block[0, :emitted], stop_token_ids
        )
        if stop_position is not None:
            emitted = stop_position + 1

        output_ids[:, start : start + emitted] = block[:, :emitted]
        acceptance_lengths.append(emitted)
        pass1_acceptance_lengths.append(
            min(pass1_accepted + 1, emitted)
        )
        start += emitted
        target_cache.crop(start)

        if stop_position is not None or emitted < natural_emitted:
            break

        output_ids[:, start] = posterior[:, accepted]
        target_hidden = extract(
            verified.hidden_states, drafter.target_layer_ids
        )[:, :emitted, :]

    output_ids = output_ids[:, :start]
    if not return_stats:
        return output_ids

    output_tokens = output_ids.shape[1] - input_length
    decode_time = cuda_time() - decode_start
    return SimpleNamespace(
        output_ids=output_ids,
        num_input_tokens=input_length,
        num_output_tokens=output_tokens,
        time_to_first_token=time_to_first_token,
        time_per_output_token=(
            decode_time / output_tokens if output_tokens else 0.0
        ),
        acceptance_lengths=acceptance_lengths,
        pass1_acceptance_lengths=pass1_acceptance_lengths,
        num_draft_passes=2,
    )


@torch.inference_mode()
def cross_pair_generate_graphed(
    public_model,
    drafter,
    editor,
    target,
    graph: GraphedCrossPair,
    input_ids,
    max_new_tokens: int,
    stop_token_ids,
    temperature: float,
    block_size: int,
    return_stats: bool,
):
    """Greedy two-pass decoding with one target verification per round."""

    if temperature != 0.0:
        raise ValueError("cross-pair graph supports greedy decoding only")

    sample = public_model.sample
    extract = public_model.extract_context_feature
    cuda_time = public_model._cuda_time
    input_length = input_ids.shape[1]
    max_length = input_length + max_new_tokens
    if max_length + block_size > graph.max_len:
        raise ValueError(
            f"static cache too small: need {max_length + block_size}, "
            f"have {graph.max_len}"
        )

    output_ids = torch.full(
        (1, max_length + block_size),
        int(drafter.mask_token_id),
        dtype=torch.long,
        device=target.device,
    )
    position_ids = torch.arange(
        output_ids.shape[1], device=target.device
    ).unsqueeze(0)
    target_cache = public_model.DynamicCache()
    graph.drafter_cache.crop(0)
    graph.editor_cache.crop(0)

    prefill_start = cuda_time() if return_stats else None
    target_output = target(
        input_ids,
        position_ids=position_ids[:, :input_length],
        past_key_values=target_cache,
        use_cache=True,
        logits_to_keep=1,
        output_hidden_states=True,
    )
    output_ids[:, :input_length] = input_ids
    output_ids[:, input_length : input_length + 1] = sample(
        target_output.logits, temperature
    )
    target_hidden = extract(
        target_output.hidden_states, drafter.target_layer_ids
    )
    time_to_first_token = (
        cuda_time() - prefill_start if return_stats else None
    )

    decode_start = cuda_time() if return_stats else None
    draft_prefill = True
    start = input_length
    acceptance_lengths: list[int] = []
    pass1_acceptance_lengths: list[int] = []

    while start < max_length:
        block = output_ids[:, start : start + block_size].clone()
        context_width = target_hidden.shape[1]

        if context_width <= block_size + 1 and not draft_prefill:
            pass1_predictions, final_predictions = graph.refine(
                target_hidden, block, start
            )
        else:
            drafter_before = graph.drafter_cache.get_seq_length()
            draft_positions = torch.arange(
                drafter_before,
                start + block_size,
                device=target.device,
            )
            graph.mask.fill_(graph.mask_value)
            graph.mask[..., : start + block_size].zero_()
            draft_hidden = drafter(
                target_hidden=target_hidden,
                noise_embedding=target.model.embed_tokens(block),
                position_ids=draft_positions.unsqueeze(0),
                attention_mask=graph.mask,
                past_key_values=graph.drafter_cache,
                use_cache=True,
                cache_position=draft_positions,
                is_causal=False,
            )
            pass1_predictions = sample(
                target.lm_head(
                    draft_hidden[:, 1 - block_size :, :]
                ),
                temperature,
            )

            if draft_prefill:
                draft_prefill = False
                if return_stats:
                    decode_start = cuda_time()

            editor_block = torch.cat(
                [block[:, :1], pass1_predictions], dim=1
            )
            editor_before = graph.editor_cache.get_seq_length()
            editor_positions = torch.arange(
                editor_before,
                start + block_size,
                device=target.device,
            )
            editor_hidden = editor(
                target_hidden=target_hidden,
                noise_embedding=target.model.embed_tokens(editor_block),
                position_ids=editor_positions.unsqueeze(0),
                attention_mask=graph.mask,
                past_key_values=graph.editor_cache,
                use_cache=True,
                cache_position=editor_positions,
                is_causal=False,
            )
            final_predictions = sample(
                target.lm_head(
                    editor_hidden[:, 1 - block_size :, :]
                ),
                temperature,
            )

        graph.drafter_cache.crop(start)
        graph.editor_cache.crop(start)
        block[:, 1:] = final_predictions

        verified = target(
            block,
            position_ids=position_ids[:, start : start + block_size],
            past_key_values=target_cache,
            use_cache=True,
            output_hidden_states=True,
        )
        posterior = sample(verified.logits, temperature)
        target_draft = posterior[:, :-1]
        pass1_accepted = int(
            (pass1_predictions == target_draft)
            .cumprod(dim=1)
            .sum(dim=1)[0]
            .item()
        )
        accepted = int(
            (final_predictions == target_draft)
            .cumprod(dim=1)
            .sum(dim=1)[0]
            .item()
        )

        natural_emitted = accepted + 1
        emitted = min(natural_emitted, max_length - start)
        stop_position = _first_stop_position(
            block[0, :emitted], stop_token_ids
        )
        if stop_position is not None:
            emitted = stop_position + 1

        output_ids[:, start : start + emitted] = block[:, :emitted]
        acceptance_lengths.append(emitted)
        pass1_acceptance_lengths.append(
            min(pass1_accepted + 1, emitted)
        )
        start += emitted
        target_cache.crop(start)

        if stop_position is not None or emitted < natural_emitted:
            break

        output_ids[:, start] = posterior[:, accepted]
        target_hidden = extract(
            verified.hidden_states, drafter.target_layer_ids
        )[:, :emitted, :]

    output_ids = output_ids[:, :start]
    if not return_stats:
        return output_ids

    output_tokens = output_ids.shape[1] - input_length
    decode_time = cuda_time() - decode_start
    return SimpleNamespace(
        output_ids=output_ids,
        num_input_tokens=input_length,
        num_output_tokens=output_tokens,
        time_to_first_token=time_to_first_token,
        time_per_output_token=(
            decode_time / output_tokens if output_tokens else 0.0
        ),
        acceptance_lengths=acceptance_lengths,
        pass1_acceptance_lengths=pass1_acceptance_lengths,
        num_draft_passes=2,
    )
