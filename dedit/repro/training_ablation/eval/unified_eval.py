#!/usr/bin/env python3
"""One harness, one prompt set, six models, seven suites.

What this fixes relative to Table 5
-----------------------------------
Table 5 compared Domino against us using two DIFFERENT benchmark scripts. Two
confounds came from that, and this runner removes both:

1. DIFFERENT PROMPTS. The official harness subsamples with
   `random.seed(0); random.shuffle(list)`; Domino's uses
   `Dataset.shuffle(seed=0).select(...)`. On gsm8k at n=20 these share ZERO
   prompts (verified: official picks originals [1101,120,474,...], Domino picks
   [264,725,996,...]). That is a pure random-error term between the two columns,
   not a bias that can be argued away. Here the subset is chosen ONCE, written to
   a manifest, hashed, and every model reads that manifest.

2. DIFFERENT BASELINES. `shift_label=True` makes Domino's block-1 arm run a
   2-token forward to emit 1 token, costing a measured +3.87 ms and inflating its
   speedup denominator. Here every model's baseline is the pinned
   `dflash_generate(block_size=1)`.

What this deliberately does NOT equalise
----------------------------------------
`shift_label` also changes Domino's block-16 geometry: it drafts 16 speculative
tokens where the official path drafts 15, so its tau is drawn from a max of 17
rather than 16. That is a property of the trained checkpoint, not of a harness,
so it is preserved. Every table this produces carries `k_draft` so the geometry
is visible rather than hidden.

Per-turn records are written with the same fields the official runner uses, so
the existing analysis scripts read them unchanged.

Usage
-----
  # 1. pin a shared subset (once per --max-samples value)
  python unified_eval.py make-manifest --max-samples 20 --out manifest_n20.json

  # 2. one model x one suite (torchrun for multi-GPU)
  torchrun --nproc_per_node=8 unified_eval.py run \
      --manifest manifest_n20.json --suite gsm8k --model domino_800k \
      --out results/n20/domino_800k/gsm8k.jsonl
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import random
import statistics as st
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from torch import distributed as torch_dist
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent

# Site paths. Overridable by env so the SAME file runs on the H100 cluster and
# on the A100 hosts -- forking it per site would let the two drift, and a
# cross-hardware comparison is only meaningful if both sides run identical code.
# TARGET_REVISION is NOT overridable: both sites must load the same Qwen3-4B
# snapshot or the comparison is confounded by the target weights.
RUNNER_DIR = Path(os.environ.get(
    "UE_RUNNER_DIR", "/fsx/yuglongx/official_dflash_full_eval_800k_20260725"))
PINNED_REPO = Path(os.environ.get(
    "UE_PINNED_REPO", "/fsx/yuglongx/vendor/dflash-94e4abc5"))
TARGET_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
TARGET_PATH = os.environ.get(
    "UE_TARGET_PATH",
    "/fsx/yuglongx/.cache/huggingface/hub/models--Qwen--Qwen3-4B/"
    f"snapshots/{TARGET_REVISION}")

sys.path.insert(0, str(RUNNER_DIR))
sys.path.insert(0, str(HERE))


def resolve_target(manifest: dict) -> str:
    """Local path to the manifest's target model.

    The manifest records an absolute `target_model`, which makes it site-specific
    -- but the manifest must stay byte-identical across sites, because prompt
    parity is asserted on its hash. So the path is resolved locally instead of
    rewritten, and the revision hash is checked on both sides: the two sites may
    keep the snapshot in different directories, but they must load the SAME
    Qwen3-4B weights or the cross-hardware comparison is confounded.
    """
    recorded = manifest["target_model"]
    if Path(recorded).is_dir():
        return recorded
    if TARGET_REVISION not in recorded:
        raise RuntimeError(
            f"manifest target {recorded} is not the pinned revision "
            f"{TARGET_REVISION}; refusing to substitute a local snapshot"
        )
    if not Path(TARGET_PATH).is_dir():
        raise RuntimeError(
            f"manifest target {recorded} is absent here and UE_TARGET_PATH "
            f"({TARGET_PATH}) does not exist either"
        )
    if TARGET_REVISION not in TARGET_PATH:
        raise RuntimeError(
            f"UE_TARGET_PATH ({TARGET_PATH}) is not revision {TARGET_REVISION}"
        )
    return TARGET_PATH

CKPT = Path(os.environ.get("UE_CKPT_ROOT", "/fsx/yuglongx/SpecForge/outputs"))

# The nine models. `family` selects the decode path; `params` is the measured
# parameter count, asserted at load time so a silently-dropped head cannot pass.
#
# The three DFlash arms answer three different questions and are NOT redundant:
#   dflash_official  the released z-lab weights. Tests whether this harness
#                    reproduces the DFlash paper at all -- external validity. Its
#                    training set and schedule are not ours and not fully known,
#                    so it is a reference point, not a matched control.
#   dflash_800k      our reproduction at our data/schedule/epochs. This is the
#                    only MATCHED same-setting baseline: it differs from
#                    gtp5l_800k in the training objective alone, which is exactly
#                    the comparison Week 5's main table highlighted in green.
#   dflash_100k      the same reproduction at 100K, for the data-scale column.
#
# All three carry k_draft=15 and target_layer_ids [1,9,17,25,33] -- identical
# geometry to GT-Preserve, and 537,427,200 params identical to gtp5l. So the
# DFlash-vs-GT-Preserve contrast is capacity- and geometry-controlled, which the
# Domino contrast is not (Domino trains shift_label=True, so it drafts 16).
MODELS = {
    "domino_100k": {
        "checkpoint": Path("/fsx/yuglongx/transfer_domino_100k/ckpt"),
        "family": "domino", "layers": 5, "params": 588_250_368,
        "display": "Domino 5L (100K)",
    },
    "domino_800k": {
        "checkpoint": CKPT / "domino_5l_800k_a256_e6_2node_20260729/epoch_6_step_289620",
        "family": "domino", "layers": 5, "params": 588_250_368,
        "display": "Domino 5L (800K)",
    },
    "gtp3l_100k": {
        "checkpoint": CKPT / "gt_preserve_3l5h_b16_100k_a256_20260718/epoch_6_step_73326",
        "family": "gt_preserve", "layers": 3, "params": 335_565_568,
        "display": "3L GT-Preserve (100K)",
    },
    "gtp3l_800k": {
        "checkpoint": CKPT / "gt_preserve_3l5h_b16_800k_a256_e6_2node_20260724/epoch_6_step_289620",
        "family": "gt_preserve", "layers": 3, "params": 335_565_568,
        "display": "3L GT-Preserve (800K)",
    },
    "gtp5l_100k": {
        "checkpoint": CKPT / "gt_preserve_week4_b16_100k_a256_20260716/epoch_6_step_73326",
        "family": "gt_preserve", "layers": 5, "params": 537_427_200,
        "display": "5L GT-Preserve (100K)",
    },
    "gtp5l_800k": {
        "checkpoint": CKPT / "gt_preserve_5l5h_b16_800k_a256_e6_2node_20260725/epoch_6_step_289620",
        "family": "gt_preserve", "layers": 5, "params": 537_427_200,
        "display": "5L GT-Preserve (800K)",
    },
    # `family` is gt_preserve for all three DFlash arms because that name selects
    # the decode path, not the training objective: both read the same pinned
    # dflash_generate at k_draft = block_size - 1. Only Domino needs a different
    # path, because shift_label changes the geometry.
    "dflash_official": {
        "checkpoint": Path(
            "/fsx/yuglongx/hf_cache/hub/models--z-lab--Qwen3-4B-DFlash-b16/"
            "snapshots/b74e3a329c4d963783143b1e970d95b002be72bd"),
        "family": "gt_preserve", "layers": 5, "params": 537_427_200,
        "display": "5L DFlash (official z-lab)",
    },
    "dflash_100k": {
        "checkpoint": CKPT / "dflash_reproduce_qwen3_4b_100k_b32_g15_a512_gc_20260716/epoch_6_step_72780",
        "family": "gt_preserve", "layers": 5, "params": 537_427_200,
        "display": "5L DFlash repro (100K)",
    },
    "dflash_800k": {
        "checkpoint": CKPT / "dflash5l_b16_800k_a256_e6_oursetting_1node_20260725/epoch_6_step_579234",
        "family": "gt_preserve", "layers": 5, "params": 537_427_200,
        "display": "5L DFlash repro (800K)",
    },
    # DSpark (deepseek-ai/DeepSpec): block7, markov + confidence heads,
    # trained by us on the matched corpora at its official recipe (batch 256
    # ~ its official 512 regime, NOT our 8-16; disclosed in the tables).
    # Params measured at load; k_draft is VARIABLE (confidence truncation),
    # so records carry proposal_lengths.
    # Official recipe (10 epochs, global batch 512) on the matched corpora --
    # the authors' own training regime, so the row is immune to "you
    # under-trained the baseline". The earlier e6/b256 runs were cancelled:
    # that budget matched neither the official recipe nor our arms' b8-16.
    "dspark_100k": {
        "checkpoint": Path("/fsx/yuglongx/SpecForge/outputs/"
                           "dspark_qwen3_4b_100k_online_e10_b512_20260804/step_latest"),
        "family": "dspark", "layers": 5, "params": 1_393_133_569,
        "display": "DSpark 5L block7 (100K)",
    },
    "dspark_800k": {
        "checkpoint": Path("/fsx/yuglongx/SpecForge/outputs/"
                           "dspark_qwen3_4b_800k_online_e10_b512_20260804/step_latest"),
        "family": "dspark", "layers": 5, "params": 1_393_133_569,
        "display": "DSpark 5L block7 (800K)",
    },
    "dspark_100k_b16": {
        "checkpoint": Path("/fsx/yuglongx/SpecForge/outputs/"
                           "dspark_qwen3_4b_100k_online_e10_b512_block16_20260804/step_latest"),
        "family": "dspark", "layers": 5, "params": 1_393_133_569,
        "display": "DSpark 5L block16 (100K)",
    },
    # Preview-only arm: the cancelled e6/b256 budget. NOT a table row (that
    # budget matched neither the official recipe nor ours); kept because the
    # checkpoint exists and gives a free early look plus an epochs/batch
    # sensitivity datapoint against the official-recipe run.
    "dspark_100k_e6": {
        "checkpoint": Path("/fsx/yuglongx/SpecForge/outputs/"
                           "dspark_qwen3_4b_100k_online_e6_b256_20260803/step_2334"),
        "family": "dspark", "layers": 5, "params": 1_393_133_569,
        "display": "DSpark 5L block7 (100K, e6/b256 preview)",
    },
}

# A site that staged only a flat `<root>/<model_key>` checkpoint tree (the A100
# hosts, which have no shared filesystem with the cluster) sets UE_FLAT_CKPTS.
# The param/layer assertions at load time are what actually guarantee the right
# weights were found, so a wrong path here fails loudly rather than silently.
if os.environ.get("UE_FLAT_CKPTS"):
    _flat = Path(os.environ["UE_FLAT_CKPTS"])
    for _key, _spec in MODELS.items():
        _candidate = _flat / _key
        if _candidate.is_dir():
            _spec["checkpoint"] = _candidate

# Bundle-specific methods are data, not another evaluator fork.
if os.environ.get("UE_METHODS"):
    _methods_path = Path(os.environ["UE_METHODS"])
    _methods_payload = json.loads(_methods_path.read_text(encoding="utf-8"))
    for _spec in _methods_payload["methods"]:
        _key = _spec["id"]
        if _key in MODELS:
            raise RuntimeError(f"duplicate model id from {_methods_path}: {_key}")
        MODELS[_key] = {
            key: value for key, value in _spec.items() if key != "id"
        }


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def token_sha256(ids: list[int]) -> str:
    return hashlib.sha256(
        ",".join(str(int(x)) for x in ids).encode("ascii")
    ).hexdigest()


# --------------------------------------------------------------------------
# manifest: choose the shared prompt subset ONCE
# --------------------------------------------------------------------------
def cmd_make_manifest(args: argparse.Namespace) -> int:
    import official_aligned_eval as runner
    from unified_datasets import (EXPECTED_RECORDS, SUITES, load_suite,
                                  prepare_extra_cache)

    benchmark, _public_model, pin = runner.import_pinned_dflash(PINNED_REPO)
    prepare_extra_cache(benchmark.CACHE_DIR)

    suites = args.suites or SUITES
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "pin": pin,
        "max_samples": args.max_samples,
        "selection": "random.seed(0); random.shuffle(list)  # official harness",
        "target_model": TARGET_PATH,
        "target_revision": TARGET_REVISION,
        "suites": {},
    }
    for suite in suites:
        rows = load_suite(benchmark, suite)
        if len(rows) != EXPECTED_RECORDS[suite]:
            raise RuntimeError(
                f"{suite}: found {len(rows)} records, "
                f"expected {EXPECTED_RECORDS[suite]} -- dataset cache drifted"
            )
        full_count = len(rows)
        # Reseed per suite so each suite's subset is reproducible on its own and
        # does not depend on which suites were requested or in what order.
        random.seed(0)
        chosen = benchmark._limit_dataset(list(rows), args.max_samples)
        # Record the ORIGINAL index of each chosen prompt, so the selection is
        # auditable rather than merely reproducible.
        by_text = {}
        for index, row in enumerate(rows):
            by_text.setdefault(sha256_text(json.dumps(row["turns"])), index)
        prompts = []
        for row in chosen:
            key = sha256_text(json.dumps(row["turns"]))
            prompts.append({
                "original_index": by_text[key],
                "turns": row["turns"],
                "turns_sha256": key,
            })
        manifest["suites"][suite] = {
            "full_record_count": full_count,
            "num_selected": len(prompts),
            "prompts": prompts,
            "prompt_set_sha256": sha256_text(
                "|".join(p["turns_sha256"] for p in prompts)
            ),
        }
        print(f"{suite:14s} {len(prompts):4d}/{full_count:5d}  "
              f"set={manifest['suites'][suite]['prompt_set_sha256'][:12]}",
              flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(f"\nwrote {args.out}")
    print(f"manifest sha256 = {sha256_text(args.out.read_text())[:16]}")
    return 0


# --------------------------------------------------------------------------
# model loading
# --------------------------------------------------------------------------
def load_draft(public_model, spec: dict, device, attn_impl: str):
    checkpoint = Path(spec["checkpoint"])
    if spec["family"] == "dspark":
        # DSpark loads through its own package (its config class is not a
        # DFlashDraftModel); the param assertion below still applies.
        from dspark_official_port import load_dspark
        draft, n_params = load_dspark(str(checkpoint), device, attn_impl)
        if n_params != spec["params"]:
            raise RuntimeError(
                f"parameter count {n_params} != expected {spec['params']}")
        return draft, n_params
    config = AutoConfig.from_pretrained(
        spec.get("config", checkpoint), trust_remote_code=True
    )
    if spec["family"] == "domino":
        from domino_official_port import build_domino_class
        draft = build_domino_class(public_model)(config)
    else:
        draft = public_model.DFlashDraftModel(config)

    weights = sorted(checkpoint.glob("model*.safetensors"))
    if len(weights) != 1:
        raise RuntimeError(f"expected one safetensors file, got {weights}")
    state = load_file(str(weights[0]), device="cpu")
    missing, unexpected = draft.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"strict load failed: missing={missing}, unexpected={unexpected}"
        )
    del state
    draft.config._attn_implementation = attn_impl
    draft = draft.to(device=device, dtype=torch.bfloat16).eval()

    n_params = sum(p.numel() for p in draft.parameters())
    if n_params != spec["params"]:
        raise RuntimeError(
            f"parameter count {n_params} != expected {spec['params']} -- a head "
            f"is missing or the wrong model class was used"
        )
    if int(draft.config.num_hidden_layers) != spec["layers"]:
        raise RuntimeError("draft layer count does not match the model table")
    return draft, n_params


# --------------------------------------------------------------------------
# baseline: measure the block-1 arm ONCE and share it across all six models
# --------------------------------------------------------------------------
# At block_size=1 the pinned dflash_generate never calls the drafter
# (dflash/model.py:110 gates the whole draft branch on `block_size > 1`), so the
# baseline is a pure function of (target, prompt). Verified empirically on the
# pilot runs: baseline_output_sha256 was identical 20/20 across all eight
# checkpoints evaluated so far.
#
# Sharing it is not just ~4.5x cheaper (the baseline is 78% of the runtime); it
# also makes the speedup ratios STRICTLY more comparable, because all six models
# then divide by the same measured denominator instead of six independent noisy
# ones. `run --baseline-from` re-measures a random fraction and hard-fails if any
# token differs, so the assumption is checked rather than trusted.
def cmd_baseline(args: argparse.Namespace) -> int:
    import official_aligned_eval as runner

    benchmark, public_model, pin = runner.import_pinned_dflash(PINNED_REPO)
    manifest = json.loads(args.manifest.read_text())
    if manifest["pin"]["commit"] != pin["commit"]:
        raise RuntimeError("manifest was built against a different source pin")
    suite = manifest["suites"][args.suite]

    random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if "RANK" in os.environ:
        torch_dist.init_process_group(
            backend="nccl", init_method="env://",
            # NCCL communicators are created lazily at the FIRST collective,
            # which is the end-of-run result gather -- by then the fastest
            # rank may be tens of minutes ahead of the slowest (math500's
            # block-1 baseline: ~79 s/prompt x uneven shards). The default
            # 600 s timeout killed that suite three times on the A100 box.
            timeout=datetime.timedelta(hours=3),
        )
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    attn_impl = benchmark._get_transformers_attn_impl()
    if attn_impl != args.expected_attn_impl:
        raise RuntimeError(
            f"attention backend drift: expected {args.expected_attn_impl}, "
            f"resolved {attn_impl}"
        )

    target_path = resolve_target(manifest)
    target = AutoModelForCausalLM.from_pretrained(
        target_path, attn_implementation=attn_impl,
        dtype=torch.bfloat16,
    ).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(target_path)

    # dflash_generate reads only `mask_token_id` and `block_size` off the draft
    # model at block_size=1, and never runs it. Load the smallest drafter purely
    # to satisfy those attribute reads; its weights cannot influence the output.
    draft, _ = load_draft(public_model, MODELS["gtp3l_800k"], device, attn_impl)

    if rank == 0:
        print(f"baseline suite={args.suite} n={suite['num_selected']} "
              f"set={suite['prompt_set_sha256'][:12]} world={world}", flush=True)

    rows: list[dict[str, Any]] = []
    for index in range(rank, len(suite["prompts"]), world):
        prompt = suite["prompts"][index]
        messages: list[dict[str, str]] = []
        for turn_index, user_content in enumerate(prompt["turns"]):
            messages.append({"role": "user", "content": user_content})
            text = benchmark._apply_chat_template(
                tokenizer, messages, enable_thinking=False
            )
            input_ids = tokenizer.encode(text, return_tensors="pt").to(device)
            out = public_model.dflash_generate(
                draft, target=target, input_ids=input_ids,
                max_new_tokens=args.max_new_tokens,
                stop_token_ids=[tokenizer.eos_token_id],
                temperature=args.temperature, block_size=1, return_stats=True,
            )
            ids = out.output_ids[0, out.num_input_tokens:].tolist()
            rows.append({
                "original_index": prompt["original_index"],
                "turn_index": turn_index,
                "turns_sha256": prompt["turns_sha256"],
                "input_tokens": int(input_ids.shape[1]),
                "input_token_sha256": token_sha256(input_ids[0].tolist()),
                "baseline_output_tokens": int(out.num_output_tokens),
                "baseline_output_sha256": token_sha256(ids),
                "baseline_output_text": tokenizer.decode(
                    ids, skip_special_tokens=True),
                "baseline_tpot_s": float(out.time_per_output_token),
                "baseline_ttft_s": float(out.time_to_first_token),
            })
            # A multi-turn baseline must condition on the BASELINE reply.
            messages.append({
                "role": "assistant",
                "content": rows[-1]["baseline_output_text"],
            })

    if world > 1:
        gathered = [None] * world if rank == 0 else None
        torch_dist.gather_object(rows, gathered, dst=0)
        if rank != 0:
            torch_dist.destroy_process_group()
            return 0
        rows = [row for chunk in gathered for row in chunk]

    rows.sort(key=lambda r: (r["original_index"], r["turn_index"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps({
        "suite": args.suite, "responses": len(rows),
        "prompt_set_sha256": suite["prompt_set_sha256"],
        "baseline_tok_s": 1.0 / st.mean([r["baseline_tpot_s"] for r in rows]),
        "mean_output_tokens": st.mean(
            [r["baseline_output_tokens"] for r in rows]),
    }, indent=1))
    if world > 1:
        torch_dist.destroy_process_group()
    return 0


# --------------------------------------------------------------------------
# run: one model x one suite
# --------------------------------------------------------------------------
def cmd_run(args: argparse.Namespace) -> int:
    import official_aligned_eval as runner

    benchmark, public_model, pin = runner.import_pinned_dflash(PINNED_REPO)
    manifest = json.loads(args.manifest.read_text())
    if manifest["pin"]["commit"] != pin["commit"]:
        raise RuntimeError("manifest was built against a different source pin")

    spec = MODELS[args.model]
    suite = manifest["suites"][args.suite]

    random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if "RANK" in os.environ:
        torch_dist.init_process_group(
            backend="nccl", init_method="env://",
            # NCCL communicators are created lazily at the FIRST collective,
            # which is the end-of-run result gather -- by then the fastest
            # rank may be tens of minutes ahead of the slowest (math500's
            # block-1 baseline: ~79 s/prompt x uneven shards). The default
            # 600 s timeout killed that suite three times on the A100 box.
            timeout=datetime.timedelta(hours=3),
        )
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    attn_impl = benchmark._get_transformers_attn_impl()
    if attn_impl != args.expected_attn_impl:
        raise RuntimeError(
            f"attention backend drift: expected {args.expected_attn_impl}, "
            f"resolved {attn_impl}"
        )

    target_path = resolve_target(manifest)
    target = AutoModelForCausalLM.from_pretrained(
        target_path, attn_implementation=attn_impl,
        dtype=torch.bfloat16,
    ).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(target_path)
    draft, n_params = load_draft(public_model, spec, device, attn_impl)
    editor = None
    editor_params = None
    if spec["family"] == "cross_pair":
        editor_spec = dict(spec)
        editor_spec["checkpoint"] = spec["editor_checkpoint"]
        editor, editor_params = load_draft(
            public_model, editor_spec, device, attn_impl
        )
    block_size = int(draft.block_size)

    if spec["family"] == "cross_pair":
        if (args.domino_cuda_graph or args.gtp_cuda_graph
                or args.pass1_cuda_graph or args.domino_full_graph):
            raise SystemExit(
                "cross-pair arms do not accept Domino/GT-Preserve graph flags"
            )
        if args.decode_mode != "pass2":
            raise SystemExit("cross-pair arms require --decode-mode pass2")
        if (args.pass2_fill, args.final_update) != ("token", "full"):
            raise SystemExit(
                "cross-pair arms require fill=token final-update=full"
            )
        from cross_pair_graph import (
            GraphedCrossPair,
            cross_pair_generate_eager,
            cross_pair_generate_graphed,
        )

        k_draft = block_size - 1
        graphed_cross_pair = None
        if args.cross_pair_full_graph:
            graphed_cross_pair = GraphedCrossPair(
                draft,
                editor,
                target,
                block_size,
                max_len=6144,
                temperature=args.temperature,
            )

        def spec_generate(input_ids):
            if graphed_cross_pair is not None:
                return cross_pair_generate_graphed(
                    public_model,
                    draft,
                    editor,
                    target,
                    graphed_cross_pair,
                    input_ids,
                    args.max_new_tokens,
                    [tokenizer.eos_token_id],
                    args.temperature,
                    block_size,
                    True,
                )
            return cross_pair_generate_eager(
                public_model,
                draft,
                editor,
                target,
                input_ids,
                args.max_new_tokens,
                [tokenizer.eos_token_id],
                args.temperature,
                block_size,
                True,
            )
    elif spec["family"] == "dspark":
        if args.cross_pair_full_graph:
            raise SystemExit(
                "--cross-pair-full-graph only applies to cross-pair arms"
            )
        if (args.domino_cuda_graph or args.gtp_cuda_graph
                or args.pass1_cuda_graph or args.domino_full_graph):
            raise SystemExit("no CUDA-graph arm exists for dspark yet")
        if args.decode_mode != "pass1":
            raise SystemExit("dspark supports --decode-mode pass1 only")
        from dspark_official_port import dspark_generate
        # Variable-length proposals: k_draft reported as the MAX (block-1);
        # per-step actual lengths land in each record's proposal_lengths.
        k_draft = block_size - 1

        def spec_generate(input_ids):
            return dspark_generate(
                draft, target, input_ids,
                max_new_tokens=args.max_new_tokens,
                stop_token_ids=[tokenizer.eos_token_id],
                temperature=args.temperature, public_model=public_model,
                confidence_threshold=0.5, return_stats=True,
            )
    elif spec["family"] == "domino":
        if args.cross_pair_full_graph:
            raise SystemExit(
                "--cross-pair-full-graph only applies to cross-pair arms"
            )
        if args.gtp_cuda_graph or args.pass1_cuda_graph:
            raise SystemExit("use --domino-cuda-graph / --domino-full-graph "
                             "for Domino arms")
        if args.domino_cuda_graph and args.domino_full_graph:
            raise SystemExit("--domino-cuda-graph and --domino-full-graph "
                             "are mutually exclusive scopes")
        from domino_official_port import DominoGraphedRefiner, domino_generate
        shift_label = bool(
            getattr(draft.config, "dflash_config", {}).get("shift_label", False)
        )
        k_draft = block_size if shift_label else block_size - 1

        # One refiner per process, shared across prompts: the capture is per
        # (shapes, weights), both of which are fixed for the whole job.
        refiner = DominoGraphedRefiner(
            draft, target, public_model, block_size, k_draft, args.temperature,
        ) if args.domino_cuda_graph else None

        full_graph = None
        if args.domino_full_graph:
            from domino_full_graph import (
                DominoFullGraph, domino_generate_fullgraph)
            # max_len 6144, not 4096: MT-Bench turn-2 inputs include the
            # turn-1 BASELINE reply, whose length is hardware-dependent (bf16
            # numerics differ per GPU), so the H100-measured 3970 max is not a
            # bound for other machines -- A100 hit 4201. Worst case is
            # ~turn1_input + 2048 reply + turn2_prompt + 2048 new + block.
            full_graph = DominoFullGraph(
                draft, target, public_model, block_size, k_draft,
                max_len=6144, temperature=args.temperature)

        def spec_generate(input_ids):
            if full_graph is not None:
                return domino_generate_fullgraph(
                    draft, target, full_graph, input_ids,
                    args.max_new_tokens, [tokenizer.eos_token_id],
                    args.temperature, public_model, block_size, True,
                )
            return domino_generate(
                draft, target, input_ids,
                max_new_tokens=args.max_new_tokens,
                stop_token_ids=[tokenizer.eos_token_id],
                temperature=args.temperature, public_model=public_model,
                block_size=block_size, return_stats=True,
                graphed_refiner=refiner,
            )
    else:
        if args.cross_pair_full_graph:
            raise SystemExit(
                "--cross-pair-full-graph only applies to cross-pair arms"
            )
        if args.domino_cuda_graph:
            raise SystemExit("--domino-cuda-graph only applies to Domino arms")
        k_draft = block_size - 1
        num_draft_passes = int(args.decode_mode.removeprefix("pass"))

        gtp_graphed = None
        if args.gtp_cuda_graph:
            if num_draft_passes < 2:
                raise SystemExit(
                    "--gtp-cuda-graph requires --decode-mode pass2 or later"
                )
            # The graphed loop hard-codes the week-5 defaults its captured
            # body implements; refuse silently-different protocols.
            if (args.pass2_fill, args.final_update) != ("token", "full"):
                raise SystemExit("--gtp-cuda-graph supports "
                                 "fill=token final-update=full only")
            from gtp_graphed_multipass import (
                GraphedMultiPass, multi_pass_generate_graphed)
            gtp_graphed = GraphedMultiPass(
                draft, target, public_model, block_size,
                max_len=6144, temperature=args.temperature,
                num_passes=num_draft_passes)

        p1_graphed = None
        if args.pass1_cuda_graph:
            if args.decode_mode != "pass1":
                raise SystemExit("--pass1-cuda-graph requires --decode-mode pass1")
            from gtp_graphed_onepass import (
                GraphedOnePass, dflash_generate_graphed)
            p1_graphed = GraphedOnePass(
                draft, target, public_model, block_size,
                max_len=6144, temperature=args.temperature)

        def spec_generate(input_ids):
            if gtp_graphed is not None:
                return multi_pass_generate_graphed(
                    public_model, draft, target, gtp_graphed, input_ids,
                    args.max_new_tokens, [tokenizer.eos_token_id],
                    args.temperature, block_size, True,
                )
            if p1_graphed is not None:
                return dflash_generate_graphed(
                    public_model, draft, target, p1_graphed, input_ids,
                    args.max_new_tokens, [tokenizer.eos_token_id],
                    args.temperature, block_size, True,
                )
            if args.decode_mode == "pass1":
                return public_model.dflash_generate(
                    draft, target=target, input_ids=input_ids,
                    max_new_tokens=args.max_new_tokens,
                    stop_token_ids=[tokenizer.eos_token_id],
                    temperature=args.temperature, block_size=block_size,
                    return_stats=True,
                )
            if num_draft_passes != 2:
                raise RuntimeError(
                    "pass3/pass4 are implemented only by --gtp-cuda-graph"
                )
            return runner.two_pass_generate(
                public_model, draft, target, input_ids, args.max_new_tokens,
                [tokenizer.eos_token_id], args.temperature, block_size,
                args.pass2_fill, args.final_update, args.confidence_threshold,
                True,
            )

    if rank == 0:
        print(f"model={args.model} ({spec['display']})  params={n_params}  "
              f"editor_params={editor_params}  block={block_size}  "
              f"k_draft={k_draft}  attn={attn_impl}",
              flush=True)
        print(f"suite={args.suite}  n={suite['num_selected']}  "
              f"set={suite['prompt_set_sha256'][:12]}  world={world}",
              flush=True)

    # Shared baseline. Keyed by (original_index, turn_index).
    cached_baseline: dict[tuple[int, int], dict[str, Any]] = {}
    if args.baseline_from is not None:
        with args.baseline_from.open() as handle:
            for line in handle:
                row = json.loads(line)
                cached_baseline[(row["original_index"], row["turn_index"])] = row
        if not cached_baseline:
            raise RuntimeError(f"{args.baseline_from} is empty")
        if rank == 0:
            print(f"baseline: reusing {len(cached_baseline)} cached responses "
                  f"from {args.baseline_from}, spot-checking "
                  f"{args.baseline_spot_check:.0%}", flush=True)

    # Which prompts this rank re-measures the baseline for despite the cache.
    # Deterministic (seeded by suite name), so the audit is reproducible.
    spot_rng = random.Random(f"{args.suite}:{args.model}")
    spot_check = {
        i for i in range(len(suite["prompts"]))
        if spot_rng.random() < args.baseline_spot_check
    }

    rows: list[dict[str, Any]] = []
    baseline_audit = {"checked": 0, "mismatched": 0}
    for index in range(rank, len(suite["prompts"]), world):
        prompt = suite["prompts"][index]
        messages: list[dict[str, str]] = []
        for turn_index, user_content in enumerate(prompt["turns"]):
            messages.append({"role": "user", "content": user_content})
            text = benchmark._apply_chat_template(
                tokenizer, messages, enable_thinking=False
            )
            input_ids = tokenizer.encode(text, return_tensors="pt").to(device)

            key = (prompt["original_index"], turn_index)
            cached = cached_baseline.get(key)
            local_baseline_tpot = None
            # Turns >= 1 are ALWAYS audited, never sampled. A later turn's
            # prompt depends on the earlier turns' replies, so it is the only
            # place the shared baseline can legitimately drift; a 10% sample can
            # miss that entirely (it did: gtp3l_100k/mt-bench passed by luck
            # while the other five models failed on the same defect).
            measure_baseline = (
                cached is None or turn_index > 0 or index in spot_check
            )
            if measure_baseline:
                baseline = public_model.dflash_generate(
                    draft, target=target, input_ids=input_ids,
                    max_new_tokens=args.max_new_tokens,
                    stop_token_ids=[tokenizer.eos_token_id],
                    temperature=args.temperature, block_size=1,
                    return_stats=True,
                )
                measured_ids = baseline.output_ids[
                    0, baseline.num_input_tokens:].tolist()
            if cached is not None:
                if measure_baseline:
                    # Hard-fail rather than warn: if the block-1 arm is not
                    # model-independent, every shared-baseline speedup in this
                    # run is wrong and the run must not produce a table.
                    baseline_audit["checked"] += 1
                    if token_sha256(measured_ids) != cached[
                            "baseline_output_sha256"]:
                        baseline_audit["mismatched"] += 1
                        raise RuntimeError(
                            f"shared-baseline invariant violated at "
                            f"{args.suite}:{key}: re-measured baseline differs "
                            f"from {args.baseline_from}. The block-1 arm is not "
                            f"model-independent; do not use --baseline-from."
                        )
                baseline_ids_sha = cached["baseline_output_sha256"]
                baseline_tokens = cached["baseline_output_tokens"]
                baseline_tpot = cached["baseline_tpot_s"]
                baseline_ttft = cached["baseline_ttft_s"]
                baseline_text = cached["baseline_output_text"]
                if measure_baseline:
                    # Keep the LOCAL timing too. Token equality only proves the
                    # block-1 arm is model-independent; it says nothing about
                    # whether the cached timing is comparable, since the shared
                    # baseline was measured on a different node at a different
                    # time. The official protocol measures baseline immediately
                    # before spec on the same GPU, so this residual is the one
                    # number that quantifies how far the shared baseline
                    # departs from it. Discarding it (as the first version did)
                    # makes the drift unmeasurable.
                    local_baseline_tpot = float(baseline.time_per_output_token)
            else:
                baseline_ids_sha = token_sha256(measured_ids)
                baseline_tokens = int(baseline.num_output_tokens)
                baseline_tpot = float(baseline.time_per_output_token)
                baseline_ttft = float(baseline.time_to_first_token)
                baseline_text = tokenizer.decode(
                    measured_ids, skip_special_tokens=True)

            speculative = spec_generate(input_ids)
            spec_ids = speculative.output_ids[0, speculative.num_input_tokens:].tolist()
            rows.append({
                "schema_version": 1,
                "model": args.model,
                "family": spec["family"],
                "suite": args.suite,
                "decode_mode": args.decode_mode,
                "domino_cuda_graph": bool(args.domino_cuda_graph),
                "gtp_cuda_graph": bool(args.gtp_cuda_graph),
                "num_draft_passes": int(
                    getattr(speculative, "num_draft_passes",
                            int(args.decode_mode.removeprefix("pass")))
                ),
                "pass1_cuda_graph": bool(args.pass1_cuda_graph),
                "domino_full_graph": bool(args.domino_full_graph),
                "cross_pair_full_graph": bool(args.cross_pair_full_graph),
                "k_draft": k_draft,
                "block_size": block_size,
                "original_index": prompt["original_index"],
                "turn_index": turn_index,
                "turns_sha256": prompt["turns_sha256"],
                "input_tokens": int(input_ids.shape[1]),
                "input_token_sha256": token_sha256(input_ids[0].tolist()),
                "baseline_output_tokens": baseline_tokens,
                "baseline_output_sha256": baseline_ids_sha,
                "baseline_tpot_s": baseline_tpot,
                "baseline_ttft_s": baseline_ttft,
                "baseline_shared": cached is not None,
                # None unless this row was spot-checked; when set, it is the
                # baseline TPOT measured on THIS node back-to-back with the spec
                # arm, i.e. the official-protocol timing for the same prompt.
                "baseline_tpot_s_local": local_baseline_tpot,
                "spec_output_tokens": int(speculative.num_output_tokens),
                "spec_output_sha256": token_sha256(spec_ids),
                "spec_tpot_s": float(speculative.time_per_output_token),
                "spec_ttft_s": float(speculative.time_to_first_token),
                "acceptance_lengths": [
                    int(x) for x in speculative.acceptance_lengths
                ],
                "pass1_acceptance_lengths": [
                    int(x)
                    for x in getattr(
                        speculative, "pass1_acceptance_lengths", []
                    )
                ] or None,
                # dspark only: per-step proposal lengths after confidence
                # truncation (its k_draft varies 0..block-1 per step).
                "proposal_lengths": [
                    int(x) for x in getattr(speculative, "proposal_lengths", [])
                ] or None,
                "target_verifications": len(speculative.acceptance_lengths),
                "output_matches_baseline":
                    token_sha256(spec_ids) == baseline_ids_sha,
            })
            # Feed the BASELINE reply forward on multi-turn suites, not the
            # speculative one. The official runner forwards each system's own
            # reply, which is fine when you evaluate one system in isolation but
            # breaks a six-model comparison: turn-1's prompt would then be a
            # function of the drafter under test, so the six models would be
            # measured on six different turn-1 conversations -- the very defect
            # this harness exists to remove -- and the shared turn-1 baseline
            # would refer to a prompt no speculative arm ever saw. Pinning the
            # prefix keeps every arm on a byte-identical conversation at every
            # turn. Greedy speculative decoding is near-lossless, so this is
            # also what the spec arm would almost always have produced itself;
            # `exact_match_rate` reports how often that held exactly.
            messages.append({"role": "assistant", "content": baseline_text})
        if rank == 0 and (index // max(world, 1)) % 5 == 0:
            print(f"  rank0 {index+1}/{len(suite['prompts'])}", flush=True)

    if world > 1:
        gathered = [None] * world if rank == 0 else None
        torch_dist.gather_object(rows, gathered, dst=0)
        if rank != 0:
            torch_dist.destroy_process_group()
            return 0
        rows = [row for chunk in gathered for row in chunk]

    rows.sort(key=lambda r: (r["original_index"], r["turn_index"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    taus = [st.mean(r["acceptance_lengths"]) for r in rows
            if r["acceptance_lengths"]]
    summary = {
        "model": args.model,
        "baseline_shared": args.baseline_from is not None,
        "baseline_from": str(args.baseline_from) if args.baseline_from else None,
        "baseline_spot_checked": baseline_audit["checked"], "display": spec["display"], "suite": args.suite,
        "decode_mode": args.decode_mode, "params": n_params,
        "editor_params": editor_params,
        "domino_cuda_graph": bool(args.domino_cuda_graph),
        "gtp_cuda_graph": bool(args.gtp_cuda_graph),
        "num_draft_passes": int(args.decode_mode.removeprefix("pass")),
        "pass1_cuda_graph": bool(args.pass1_cuda_graph),
        "domino_full_graph": bool(args.domino_full_graph),
        "cross_pair_full_graph": bool(args.cross_pair_full_graph),
        "block_size": block_size, "k_draft": k_draft,
        "num_responses": len(rows),
        "prompt_set_sha256": suite["prompt_set_sha256"],
        # Official throughput: 1 / mean(TPOT), i.e. dflash/benchmark.py:124.
        "baseline_tok_s": 1.0 / st.mean([r["baseline_tpot_s"] for r in rows]),
        "spec_tok_s": 1.0 / st.mean([r["spec_tpot_s"] for r in rows]),
        "speedup": (st.mean([r["baseline_tpot_s"] for r in rows])
                    / st.mean([r["spec_tpot_s"] for r in rows])),
        # Token-weighted: sum(tokens) / sum(decode time). Reported alongside
        # because the two estimators disagreed in SIGN on Table 5's runs.
        "spec_tok_s_token_weighted": (
            sum(r["spec_output_tokens"] for r in rows)
            / sum(r["spec_tpot_s"] * r["spec_output_tokens"] for r in rows)
        ),
        "baseline_tok_s_token_weighted": (
            sum(r["baseline_output_tokens"] for r in rows)
            / sum(r["baseline_tpot_s"] * r["baseline_output_tokens"] for r in rows)
        ),
        # Official tau: mean of per-response mean acceptance_lengths.
        "tau": st.mean(taus),
        # Round-pooled fraction of the 15 draft proposals accepted by the
        # target. Unlike tau, this excludes the verifier's guaranteed token.
        "draft_acceptance_rate": (
            sum(
                accepted - 1
                for row in rows
                for accepted in row["acceptance_lengths"]
            )
            / (
                k_draft
                * sum(len(row["acceptance_lengths"]) for row in rows)
            )
        ),
        "ms_per_step": 1000.0 * sum(
            r["spec_tpot_s"] * r["spec_output_tokens"] for r in rows
        ) / sum(r["target_verifications"] for r in rows),
        "exact_match_rate": st.mean(
            [1.0 if r["output_matches_baseline"] else 0.0 for r in rows]
        ),
        "pin": pin,
    }
    args.out.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True) + "\n"
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "pin"}, indent=1))
    if world > 1:
        torch_dist.destroy_process_group()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    mm = sub.add_parser("make-manifest")
    mm.add_argument("--max-samples", type=int, default=20)
    mm.add_argument("--suites", nargs="*")
    mm.add_argument("--out", type=Path, required=True)
    mm.set_defaults(func=cmd_make_manifest)

    rn = sub.add_parser("run")
    rn.add_argument("--manifest", type=Path, required=True)
    rn.add_argument("--suite", required=True)
    rn.add_argument("--model", required=True, choices=sorted(MODELS))
    rn.add_argument("--out", type=Path, required=True)
    rn.add_argument(
        "--decode-mode",
        choices=["pass1", "pass2", "pass3", "pass4"],
        default="pass1",
    )
    rn.add_argument("--domino-cuda-graph", action="store_true",
                    help="capture Domino's refinement loop into a CUDA graph "
                         "(replayed per block; bitwise-equal tokens, so tau "
                         "must not move -- only ms/step may). Domino-only.")
    rn.add_argument("--gtp-cuda-graph", action="store_true",
                    help="capture all requested GT-Preserve drafter passes "
                         "plus glue into per-ctx-width CUDA graphs (static KV "
                         "cache, masked "
                         "tail). NOT bitwise vs eager: fixed-K reduction order "
                         "can flip borderline draft argmaxes, so trajectories "
                         "may diverge while target-verified outputs remain "
                         "fixed. GT-Preserve pass2/pass3/pass4 only.")
    rn.add_argument("--domino-full-graph", action="store_true",
                    help="capture Domino's ENTIRE per-block drafter work "
                         "(base forward + lm_head + GRU loop) into per-ctx-"
                         "width CUDA graphs. Scope-symmetric with "
                         "--gtp-cuda-graph, unlike --domino-cuda-graph which "
                         "captures only the loop (bitwise but narrower). Same "
                         "static-K divergence caveat; gate = "
                         "verify_cg_domino_full.py. Domino-only.")
    rn.add_argument("--pass1-cuda-graph", action="store_true",
                    help="capture the single pass-1 drafter forward into "
                         "per-ctx-width CUDA graphs. Same machinery and same "
                         "divergence caveat as --gtp-cuda-graph, minus the "
                         "second pass. This is the control's CG row: without "
                         "it every CG-vs-control comparison mixes the launch-"
                         "tax effect into the method effect. pass1 only.")
    rn.add_argument(
        "--cross-pair-full-graph",
        action="store_true",
        help="capture one frozen-proposal forward, one separate-editor "
             "forward, and token-canvas glue per context width. "
             "cross_pair family only.",
    )
    rn.add_argument("--pass2-fill", choices=["token", "mask"], default="token")
    # `choices` is deliberate: the runner validates this only once it is deep
    # inside the decode loop, so a bad value costs a full job before it raises.
    # "full" matches the week-5 pass-2 protocol (fill=token, threshold=0.5).
    rn.add_argument("--final-update",
                    choices=["full", "freeze_high", "freeze_low"],
                    default="full")
    rn.add_argument("--confidence-threshold", type=float, default=0.5)
    rn.add_argument("--max-new-tokens", type=int, default=2048)
    rn.add_argument("--temperature", type=float, default=0.0)
    rn.add_argument("--expected-attn-impl", default="sdpa")
    rn.add_argument("--baseline-from", type=Path,
                    help="reuse a shared block-1 baseline jsonl produced by the "
                         "`baseline` subcommand (the block-1 arm never calls the "
                         "drafter, so it is model-independent)")
    rn.add_argument("--baseline-spot-check", type=float, default=0.1,
                    help="fraction of prompts whose baseline is re-measured and "
                         "compared against the cache; a mismatch aborts the run")
    rn.set_defaults(func=cmd_run)

    bl = sub.add_parser("baseline")
    bl.add_argument("--manifest", type=Path, required=True)
    bl.add_argument("--suite", required=True)
    bl.add_argument("--out", type=Path, required=True)
    bl.add_argument("--max-new-tokens", type=int, default=2048)
    bl.add_argument("--temperature", type=float, default=0.0)
    bl.add_argument("--expected-attn-impl", default="sdpa")
    bl.set_defaults(func=cmd_baseline)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
