#!/usr/bin/env python3
"""Run a checkpoint with the pinned public DFlash Transformers protocol.

The single-pass path calls the public dflash.model.dflash_generate function
directly. The optional two-pass path preserves the public decode loop and adds
one draft refinement forward before each target verification.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file
from torch import distributed as torch_dist
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    DynamicCache,
)


PINNED_DFLASH_COMMIT = "94e4abc5e0c31b67bc1a9d30f1cc34ece28a8756"
PINNED_BENCHMARK_SHA256 = (
    "12100b7084d2e0b50be3d9c36092361310445fb8daed951e494863489fbd6bdf"
)
PINNED_MODEL_SHA256 = (
    "6dfb12d0eeebe085d78d23fc816a481a8b25257fd76891e939a41423c29c697b"
)
EXPECTED_RECORD_COUNTS = {
    "gsm8k": 1319,
    "math500": 500,
    "humaneval": 164,
    "mbpp": 257,
    "mt-bench": 80,
}
TRACE_KEYS = {
    "schema_version",
    "dataset",
    "dataset_index",
    "turn_index",
    "method",
    "decode_mode",
    "input_tokens",
    "input_token_sha256",
    "baseline_output_tokens",
    "baseline_output_sha256",
    "baseline_tpot_s",
    "baseline_ttft_s",
    "spec_output_tokens",
    "spec_output_sha256",
    "spec_tpot_s",
    "spec_ttft_s",
    "acceptance_lengths",
    "target_verifications",
    "natural_progress_minus_output_tokens",
    "output_matches_baseline",
    "first_output_mismatch",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def token_sha256(token_ids: list[int]) -> str:
    payload = ",".join(str(token_id) for token_id in token_ids)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def first_mismatch(left: list[int], right: list[int]) -> dict[str, Any] | None:
    limit = min(len(left), len(right))
    for index in range(limit):
        if left[index] != right[index]:
            return {
                "index": index,
                "baseline_token": left[index],
                "spec_token": right[index],
            }
    if len(left) == len(right):
        return None
    return {
        "index": limit,
        "baseline_token": left[limit] if limit < len(left) else None,
        "spec_token": right[limit] if limit < len(right) else None,
    }


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            if set(row) != TRACE_KEYS:
                missing = sorted(TRACE_KEYS - set(row))
                extra = sorted(set(row) - TRACE_KEYS)
                raise RuntimeError(
                    f"trace schema mismatch: missing={missing}, extra={extra}"
                )
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    os.replace(temporary, path)


def rank_trace_path(path: Path, rank: int) -> Path:
    suffix = path.suffix or ".jsonl"
    stem = path.name[: -len(path.suffix)] if path.suffix else path.name
    return path.with_name(f"{stem}.rank{rank}{suffix}")


def append_rank_trace(path: Path, row: dict[str, Any]) -> None:
    if set(row) != TRACE_KEYS:
        raise RuntimeError("refusing to write a trace row with an unknown schema")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()


def git_head(repo: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def import_pinned_dflash(repo: Path):
    benchmark_path = repo / "dflash" / "benchmark.py"
    model_path = repo / "dflash" / "model.py"
    observed = {
        "commit": git_head(repo),
        "benchmark_sha256": sha256_file(benchmark_path),
        "model_sha256": sha256_file(model_path),
    }
    expected = {
        "commit": PINNED_DFLASH_COMMIT,
        "benchmark_sha256": PINNED_BENCHMARK_SHA256,
        "model_sha256": PINNED_MODEL_SHA256,
    }
    mismatches = {
        key: {"expected": expected[key], "observed": observed[key]}
        for key in expected
        if observed[key] is not None and observed[key] != expected[key]
    }
    if mismatches:
        raise RuntimeError(f"public DFlash source pin mismatch: {mismatches}")

    sys.path.insert(0, str(repo))
    benchmark = importlib.import_module("dflash.benchmark")
    model = importlib.import_module("dflash.model")
    return benchmark, model, observed


def dist_init() -> None:
    if "RANK" in os.environ:
        torch_dist.init_process_group(backend="nccl", init_method="env://")


def dist_rank() -> int:
    return int(os.environ.get("RANK", 0))


def dist_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", 0))


def dist_size() -> int:
    return int(os.environ.get("WORLD_SIZE", 1))


def dist_gather(value: Any):
    if not torch_dist.is_initialized():
        return [value]
    if dist_rank() == 0:
        gathered = [None for _ in range(dist_size())]
        torch_dist.gather_object(value, gathered, dst=0)
        return gathered
    torch_dist.gather_object(value, dst=0)
    return None


def dist_close() -> None:
    if torch_dist.is_initialized():
        torch_dist.destroy_process_group()


def checkpoint_files(checkpoint: Path) -> list[Path]:
    files = sorted(checkpoint.glob("model*.safetensors"))
    if not files:
        files = sorted(checkpoint.glob("pytorch_model*.bin"))
    if not files:
        raise FileNotFoundError(f"no model weights under {checkpoint}")
    return files


def load_public_draft(
    public_model,
    checkpoint: Path,
    config_path: Path,
    attn_impl: str,
    device: torch.device,
    hash_weights: bool,
):
    config = AutoConfig.from_pretrained(config_path, trust_remote_code=True)
    draft = public_model.DFlashDraftModel(config)
    weight_files = checkpoint_files(checkpoint)
    if len(weight_files) != 1 or weight_files[0].suffix != ".safetensors":
        raise RuntimeError(
            "the aligned runner currently requires one model.safetensors file"
        )
    state_dict = load_file(str(weight_files[0]), device="cpu")
    missing, unexpected = draft.load_state_dict(state_dict, strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"strict draft load failed: missing={missing}, unexpected={unexpected}"
        )
    del state_dict
    draft.config._attn_implementation = attn_impl
    draft = draft.to(device=device, dtype=torch.bfloat16).eval()
    return draft, {
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path / "config.json")
        if config_path.is_dir()
        else sha256_file(config_path),
        "checkpoint": str(checkpoint),
        "weight_files": [
            {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path) if hash_weights else None,
            }
            for path in weight_files
        ],
        "num_hidden_layers": int(draft.config.num_hidden_layers),
        "target_layer_ids": [int(value) for value in draft.target_layer_ids],
        "block_size": int(draft.block_size),
        "parameters": sum(parameter.numel() for parameter in draft.parameters()),
    }


@torch.inference_mode()
def two_pass_generate(
    public_model,
    model,
    target,
    input_ids: torch.LongTensor,
    max_new_tokens: int,
    stop_token_ids: list[int] | None,
    temperature: float,
    block_size: int,
    pass2_fill: str,
    final_update: str,
    confidence_threshold: float,
    return_stats: bool,
):
    """Public DFlash decode loop plus one token-filled refinement forward."""

    num_input_tokens = input_ids.shape[1]
    max_length = num_input_tokens + max_new_tokens
    mask_token_id = model.mask_token_id

    output_ids = torch.full(
        (1, max_length + block_size),
        mask_token_id,
        dtype=torch.long,
        device=target.device,
    )
    position_ids = torch.arange(
        output_ids.shape[1], device=target.device
    ).unsqueeze(0)
    past_key_values_target = DynamicCache()
    past_key_values_draft = DynamicCache()

    prefill_start = public_model._cuda_time() if return_stats else None
    output = target(
        input_ids,
        position_ids=position_ids[:, :num_input_tokens],
        past_key_values=past_key_values_target,
        use_cache=True,
        logits_to_keep=1,
        output_hidden_states=True,
    )

    output_ids[:, :num_input_tokens] = input_ids
    output_ids[:, num_input_tokens : num_input_tokens + 1] = public_model.sample(
        output.logits, temperature
    )
    target_hidden = public_model.extract_context_feature(
        output.hidden_states, model.target_layer_ids
    )
    time_to_first_token = (
        public_model._cuda_time() - prefill_start if return_stats else None
    )

    decode_start = public_model._cuda_time() if return_stats else None
    acceptance_lengths: list[int] = []
    start = num_input_tokens
    draft_prefill = True

    while start < max_length:
        block_output_ids = output_ids[:, start : start + block_size].clone()
        block_position_ids = position_ids[:, start : start + block_size]
        draft_cache_before = past_key_values_draft.get_seq_length()

        noise_embedding = target.model.embed_tokens(block_output_ids)
        draft_hidden_1 = model(
            target_hidden=target_hidden,
            noise_embedding=noise_embedding,
            position_ids=position_ids[
                :, past_key_values_draft.get_seq_length() : start + block_size
            ],
            past_key_values=past_key_values_draft,
            use_cache=True,
            is_causal=False,
        )
        draft_logits_1 = target.lm_head(
            draft_hidden_1[:, 1 - block_size :, :]
        )
        predictions_1 = public_model.sample(draft_logits_1)

        if draft_prefill and return_stats:
            draft_prefill = False
            # This is the same boundary used by public dflash_generate:
            # exclude only the first draft cache prefill.
            decode_start = public_model._cuda_time()

        max_probabilities = torch.softmax(
            draft_logits_1.float(), dim=-1
        ).amax(dim=-1)
        high_mask = max_probabilities > confidence_threshold
        past_key_values_draft.crop(draft_cache_before)

        block_for_pass_2 = output_ids[
            :, start : start + block_size
        ].clone()
        if pass2_fill == "token":
            block_for_pass_2[:, 1:] = predictions_1
        elif pass2_fill == "mask":
            block_for_pass_2[:, 1:] = torch.where(
                high_mask,
                predictions_1,
                block_for_pass_2[:, 1:],
            )
        else:
            raise ValueError(f"unsupported pass-2 fill: {pass2_fill}")

        draft_hidden_2 = model(
            target_hidden=target_hidden,
            noise_embedding=target.model.embed_tokens(block_for_pass_2),
            position_ids=position_ids[
                :, past_key_values_draft.get_seq_length() : start + block_size
            ],
            past_key_values=past_key_values_draft,
            use_cache=True,
            is_causal=False,
        )
        draft_logits_2 = target.lm_head(
            draft_hidden_2[:, 1 - block_size :, :]
        )
        predictions_2 = public_model.sample(draft_logits_2)
        past_key_values_draft.crop(start)

        if final_update == "full":
            final_predictions = predictions_2
        elif final_update == "freeze_high":
            final_predictions = torch.where(
                high_mask, predictions_1, predictions_2
            )
        elif final_update == "freeze_low":
            final_predictions = torch.where(
                high_mask, predictions_2, predictions_1
            )
        else:
            raise ValueError(f"unsupported final update: {final_update}")
        block_output_ids[:, 1:] = final_predictions

        output = target(
            block_output_ids,
            position_ids=block_position_ids,
            past_key_values=past_key_values_target,
            use_cache=True,
            output_hidden_states=True,
        )
        posterior = public_model.sample(output.logits, temperature)
        acceptance_length = (
            (block_output_ids[:, 1:] == posterior[:, :-1])
            .cumprod(dim=1)
            .sum(dim=1)[0]
            .item()
        )
        output_ids[
            :, start : start + acceptance_length + 1
        ] = block_output_ids[:, : acceptance_length + 1]
        output_ids[:, start + acceptance_length + 1] = posterior[
            :, acceptance_length
        ]
        start += acceptance_length + 1
        past_key_values_target.crop(start)
        acceptance_lengths.append(acceptance_length + 1)
        target_hidden = public_model.extract_context_feature(
            output.hidden_states, model.target_layer_ids
        )[:, : acceptance_length + 1, :]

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
            output_ids = output_ids[
                :, : num_input_tokens + stop_indices[0] + 1
            ]

    if not return_stats:
        return output_ids

    num_output_tokens = output_ids.shape[1] - num_input_tokens
    total_decode_time = public_model._cuda_time() - decode_start
    return SimpleNamespace(
        output_ids=output_ids,
        num_input_tokens=num_input_tokens,
        num_output_tokens=num_output_tokens,
        time_to_first_token=time_to_first_token,
        time_per_output_token=total_decode_time / num_output_tokens,
        acceptance_lengths=acceptance_lengths,
    )


def summarize(rows: list[dict[str, Any]], block_size: int) -> dict[str, Any]:
    baseline_tpot = float(np.mean([row["baseline_tpot_s"] for row in rows]))
    spec_tpot = float(np.mean([row["spec_tpot_s"] for row in rows]))
    prompt_taus = [
        float(np.mean(row["acceptance_lengths"])) for row in rows
    ]
    all_acceptance = [
        value for row in rows for value in row["acceptance_lengths"]
    ]
    histogram = [
        all_acceptance.count(value) / len(all_acceptance)
        for value in range(block_size + 1)
    ]
    return {
        "generated_turns": len(rows),
        "baseline_mean_tpot_s": baseline_tpot,
        "baseline_throughput_tps": 1.0 / baseline_tpot,
        "spec_mean_tpot_s": spec_tpot,
        "spec_throughput_tps": 1.0 / spec_tpot,
        "speedup": baseline_tpot / spec_tpot,
        "tau": float(np.mean(prompt_taus)),
        "acceptance_histogram": histogram,
        "acceptance_rounds": len(all_acceptance),
        "output_match_count": sum(
            bool(row["output_matches_baseline"]) for row in rows
        ),
        "output_match_rate": float(
            np.mean([row["output_matches_baseline"] for row in rows])
        ),
    }


def environment_metadata() -> dict[str, Any]:
    import datasets
    import safetensors
    import transformers

    return {
        "python": sys.version,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "safetensors": safetensors.__version__,
        "cuda": torch.version.cuda,
        "cuda_device": torch.cuda.get_device_name(dist_local_rank()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dflash-repo", type=Path, required=True)
    parser.add_argument("--target-model", required=True)
    parser.add_argument("--target-revision")
    parser.add_argument("--draft-config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--method-name", required=True)
    parser.add_argument(
        "--dataset", choices=sorted(EXPECTED_RECORD_COUNTS), required=True
    )
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--decode-mode", choices=["pass1", "pass2"], default="pass1"
    )
    parser.add_argument(
        "--pass2-fill", choices=["token", "mask"], default="token"
    )
    parser.add_argument(
        "--final-update",
        choices=["full", "freeze_high", "freeze_low"],
        default="full",
    )
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--expected-attn-impl", choices=["sdpa", "flash_attention_2"])
    parser.add_argument("--expected-draft-layers", type=int)
    parser.add_argument("--expected-target-layers", type=int, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace-output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    benchmark, public_model, source_pin = import_pinned_dflash(
        args.dflash_repo.resolve()
    )

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    dist_init()
    rank = dist_rank()
    local_rank = dist_local_rank()
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    partial_trace = rank_trace_path(args.trace_output, rank)
    if partial_trace.exists():
        if not args.overwrite:
            raise FileExistsError(partial_trace)
        partial_trace.unlink()
    for path in (args.output, args.trace_output):
        if path.exists() and not args.overwrite:
            raise FileExistsError(path)

    attn_impl = benchmark._get_transformers_attn_impl()
    if args.expected_attn_impl and attn_impl != args.expected_attn_impl:
        raise RuntimeError(
            f"attention backend drift: expected {args.expected_attn_impl}, "
            f"resolved {attn_impl}"
        )

    target = AutoModelForCausalLM.from_pretrained(
        args.target_model,
        revision=args.target_revision,
        attn_implementation=attn_impl,
        dtype=torch.bfloat16,
    ).to(device).eval()
    draft, draft_metadata = load_public_draft(
        public_model,
        args.checkpoint,
        args.draft_config,
        attn_impl,
        device,
        hash_weights=rank == 0,
    )
    if (
        args.expected_draft_layers is not None
        and draft_metadata["num_hidden_layers"] != args.expected_draft_layers
    ):
        raise RuntimeError("draft layer count does not match the run manifest")
    if (
        args.expected_target_layers is not None
        and draft_metadata["target_layer_ids"] != args.expected_target_layers
    ):
        raise RuntimeError("target hidden layers do not match the run manifest")

    tokenizer = AutoTokenizer.from_pretrained(
        args.target_model, revision=args.target_revision
    )
    dataset = benchmark.load_and_process_dataset(args.dataset)
    full_record_count = len(dataset)
    if full_record_count != EXPECTED_RECORD_COUNTS[args.dataset]:
        raise RuntimeError(
            f"{args.dataset}: expected {EXPECTED_RECORD_COUNTS[args.dataset]} "
            f"records, found {full_record_count}"
        )
    dataset = benchmark._limit_dataset(dataset, args.max_samples)
    dataset_cache = benchmark.CACHE_DIR / f"{args.dataset}.jsonl"

    local_rows: list[dict[str, Any]] = []
    local_traces: list[dict[str, Any]] = []
    indices = range(rank, len(dataset), dist_size())
    for dataset_index in indices:
        instance = dataset[dataset_index]
        messages: list[dict[str, str]] = []
        for turn_index, user_content in enumerate(instance["turns"]):
            messages.append({"role": "user", "content": user_content})
            input_text = benchmark._apply_chat_template(
                tokenizer, messages, enable_thinking=False
            )
            input_ids = tokenizer.encode(
                input_text, return_tensors="pt"
            ).to(device)

            baseline = public_model.dflash_generate(
                draft,
                target=target,
                input_ids=input_ids,
                max_new_tokens=args.max_new_tokens,
                stop_token_ids=[tokenizer.eos_token_id],
                temperature=args.temperature,
                block_size=1,
                return_stats=True,
            )
            if args.decode_mode == "pass1":
                spec = public_model.dflash_generate(
                    draft,
                    target=target,
                    input_ids=input_ids,
                    max_new_tokens=args.max_new_tokens,
                    stop_token_ids=[tokenizer.eos_token_id],
                    temperature=args.temperature,
                    block_size=int(draft.block_size),
                    return_stats=True,
                )
            else:
                spec = two_pass_generate(
                    public_model,
                    draft,
                    target,
                    input_ids,
                    args.max_new_tokens,
                    [tokenizer.eos_token_id],
                    args.temperature,
                    int(draft.block_size),
                    args.pass2_fill,
                    args.final_update,
                    args.confidence_threshold,
                    True,
                )

            input_token_ids = input_ids[0].tolist()
            baseline_ids = baseline.output_ids[
                0, baseline.num_input_tokens :
            ].tolist()
            spec_ids = spec.output_ids[0, spec.num_input_tokens :].tolist()
            mismatch = first_mismatch(baseline_ids, spec_ids)
            trace = {
                "schema_version": 1,
                "dataset": args.dataset,
                "dataset_index": dataset_index,
                "turn_index": turn_index,
                "method": args.method_name,
                "decode_mode": args.decode_mode,
                "input_tokens": len(input_token_ids),
                "input_token_sha256": token_sha256(input_token_ids),
                "baseline_output_tokens": baseline.num_output_tokens,
                "baseline_output_sha256": token_sha256(baseline_ids),
                "baseline_tpot_s": baseline.time_per_output_token,
                "baseline_ttft_s": baseline.time_to_first_token,
                "spec_output_tokens": spec.num_output_tokens,
                "spec_output_sha256": token_sha256(spec_ids),
                "spec_tpot_s": spec.time_per_output_token,
                "spec_ttft_s": spec.time_to_first_token,
                "acceptance_lengths": [
                    int(value) for value in spec.acceptance_lengths
                ],
                "target_verifications": len(spec.acceptance_lengths),
                "natural_progress_minus_output_tokens": (
                    sum(spec.acceptance_lengths) - spec.num_output_tokens
                ),
                "output_matches_baseline": mismatch is None,
                "first_output_mismatch": mismatch,
            }
            append_rank_trace(partial_trace, trace)
            local_traces.append(trace)
            local_rows.append(
                {
                    "baseline_tpot_s": baseline.time_per_output_token,
                    "spec_tpot_s": spec.time_per_output_token,
                    "acceptance_lengths": trace["acceptance_lengths"],
                    "output_matches_baseline": trace[
                        "output_matches_baseline"
                    ],
                }
            )

            output_text = tokenizer.decode(
                spec_ids, skip_special_tokens=True
            )
            messages.append({"role": "assistant", "content": output_text})

    gathered_rows = dist_gather(local_rows)
    gathered_traces = dist_gather(local_traces)
    if rank != 0:
        dist_close()
        return

    rows = [row for rank_rows in gathered_rows for row in rank_rows]
    traces = [
        row for rank_rows in gathered_traces for row in rank_rows
    ]
    traces.sort(key=lambda row: (row["dataset_index"], row["turn_index"]))
    summary = summarize(rows, int(draft.block_size))
    payload = {
        "complete": True,
        "protocol": {
            "name": "public-dflash-transformers-aligned-v1",
            "source_pin": source_pin,
            "dataset": args.dataset,
            "full_record_count": full_record_count,
            "selected_record_count": len(dataset),
            "dataset_cache": str(dataset_cache),
            "dataset_cache_sha256": sha256_file(dataset_cache),
            "max_samples": args.max_samples,
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "enable_thinking": False,
            "stop_token_ids": [tokenizer.eos_token_id],
            "attention_implementation": attn_impl,
            "baseline_order": "baseline immediately before spec per response",
            "tau_aggregation": "mean of per-response mean acceptance_lengths",
            "speedup_aggregation": (
                "mean baseline TPOT divided by mean speculative TPOT"
            ),
            "mt_bench_context": (
                "turn 2 conditions on the speculative turn-1 response"
            ),
            "trace_policy": (
                "acceptance lengths, counts, timings, and hashes only; "
                "no hidden states, logits, prompt text, or output text"
            ),
        },
        "environment": environment_metadata(),
        "target": {
            "model": args.target_model,
            "requested_revision": args.target_revision,
            "config_commit_hash": getattr(
                target.config, "_commit_hash", None
            ),
        },
        "draft": draft_metadata,
        "method": {
            "name": args.method_name,
            "decode_mode": args.decode_mode,
            "pass2_fill": args.pass2_fill
            if args.decode_mode == "pass2"
            else None,
            "final_update": args.final_update
            if args.decode_mode == "pass2"
            else None,
            "confidence_threshold": args.confidence_threshold
            if args.decode_mode == "pass2"
            else None,
        },
        "distributed": {
            "world_size": dist_size(),
            "assignment": "range(rank, len(dataset), world_size)",
        },
        "summary": summary,
        "trace_output": str(args.trace_output),
        "trace_sha256": None,
        "trace_bytes": None,
        "partial_trace_outputs": [
            str(rank_trace_path(args.trace_output, value))
            for value in range(dist_size())
        ],
    }
    write_jsonl(args.trace_output, traces)
    payload["trace_sha256"] = sha256_file(args.trace_output)
    payload["trace_bytes"] = args.trace_output.stat().st_size
    atomic_write_json(args.output, payload)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    dist_close()


if __name__ == "__main__":
    main()
