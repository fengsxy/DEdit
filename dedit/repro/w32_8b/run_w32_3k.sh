#!/usr/bin/env bash
set -euo pipefail

: "${RUN_KIND:?set RUN_KIND to smoke or full}"
: "${OUTPUT_DIR:?set OUTPUT_DIR}"

BUNDLE_DIR=${BUNDLE_DIR:-/fsx/yuglongx/experiments/qwen3_8b_gt_ce_w16_to_w32_3k_20260818_v1}
SOURCE_DIR=${SOURCE_DIR:-/fsx/yuglongx/SpecForge_qwen3_8b_gt_ce_w32_20260818_hpd}
BASE_REPO=${BASE_REPO:-/fsx/yuglongx/SpecForge}
VENV_DIR=${VENV_DIR:-$BASE_REPO/.venv}
TARGET_REVISION=b968826d9c46dd6066d109eabc6255188de91218
TARGET_MODEL_PATH=${TARGET_MODEL_PATH:-/fsx/yuglongx/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/$TARGET_REVISION}
FULL_DATA_PATH=$BASE_REPO/cache/dataset/nemotron-mixed-800k-qwen3-8b-nothink.jsonl
SAMPLED_DATA_PATH=$BASE_REPO/cache/dataset/nemotron-mixed-800k-qwen3-8b-nothink-sample200k-seed42.jsonl
SAMPLE_MANIFEST=$SAMPLED_DATA_PATH.sample_manifest.json
SMOKE_DATA_PATH=$BASE_REPO/cache/dataset/nemotron-800k-qwen3-8b-smoke16.jsonl
DRAFT_CONFIG=$BUNDLE_DIR/configs/qwen3-8b-dflash-w32.json
TRAIN_ENTRY=$BUNDLE_DIR/source/scripts/train_dflash.py
INIT_CHECKPOINT=$BASE_REPO/outputs/qwen3_8b_gt_preserve_ce_only_800k_b16_a256_gb16_e6_20260807_v1/epoch_6_step_289692
INPUT_DATA_SHA256=f76885a747ca0a663911ade43639e544e8632108048cc82c70ecae203fe10ea1
INIT_MODEL_SHA256=12c0339e042e21492596d21864a3a6d9e8cfff988d5f38b5a85ff8293b0e1193
INIT_CONFIG_SHA256=211aaca6a6ca15ccc4136d2533cd859ff010fe909212b92a13798702e2829e97

NUM_GPUS_PER_NODE=8
EXPECTED_NODES=2
EXPECTED_GLOBAL_BATCH=16
NUM_NODES=${SLURM_NNODES:-0}
if [[ "$NUM_NODES" -ne "$EXPECTED_NODES" ]]; then
  printf 'requires exactly %s nodes, found %s\n' \
    "$EXPECTED_NODES" "$NUM_NODES" >&2
  exit 2
fi
WORLD_SIZE=$((NUM_NODES * NUM_GPUS_PER_NODE))
MICRO_BATCH=1
ACCUMULATION_STEPS=1
GLOBAL_BATCH=$((WORLD_SIZE * MICRO_BATCH * ACCUMULATION_STEPS))
if [[ "$GLOBAL_BATCH" -ne "$EXPECTED_GLOBAL_BATCH" ]]; then
  printf 'unexpected global batch: %s\n' "$GLOBAL_BATCH" >&2
  exit 2
fi

case "$RUN_KIND" in
  smoke)
    DATA_PATH=$SMOKE_DATA_PATH
    NUM_EPOCHS=1
    LOG_INTERVAL=1
    SAVE_INTERVAL=999999999
    STOP_AFTER_STEP=1
    EXPECTED_SCHEDULE_STEPS=1
    SCHEDULER_PLAN=one_epoch_on_smoke16
    ;;
  full)
    DATA_PATH=$SAMPLED_DATA_PATH
    NUM_EPOCHS=1
    LOG_INTERVAL=10
    SAVE_INTERVAL=3000
    STOP_AFTER_STEP=3000
    EXPECTED_SCHEDULE_STEPS=11891
    SCHEDULER_PLAN=one_full_epoch_on_sampled_200k
    ;;
  *)
    printf 'unknown RUN_KIND: %s\n' "$RUN_KIND" >&2
    exit 2
    ;;
esac

test -x "$VENV_DIR/bin/python"
test -x "$VENV_DIR/bin/torchrun"
test -f "$FULL_DATA_PATH"
test -f "$SAMPLED_DATA_PATH"
test -f "$SAMPLE_MANIFEST"
test -f "$SMOKE_DATA_PATH"
test -f "$DRAFT_CONFIG"
test -f "$TRAIN_ENTRY"
test -f "$BUNDLE_DIR/SOURCE_MANIFEST.sha256"
test -f "$INIT_CHECKPOINT/model.safetensors"
test -f "$INIT_CHECKPOINT/config.json"

(cd "$BUNDLE_DIR" && sha256sum -c SOURCE_MANIFEST.sha256)
"$VENV_DIR/bin/python" "$BUNDLE_DIR/scripts/sample_jsonl.py" \
  --input "$FULL_DATA_PATH" \
  --output "$SAMPLED_DATA_PATH" \
  --manifest "$SAMPLE_MANIFEST" \
  --expected-input-rows 800000 \
  --expected-input-sha256 "$INPUT_DATA_SHA256" \
  --sample-size 200000 \
  --seed 42 \
  --verify-only
"$VENV_DIR/bin/python" "$BUNDLE_DIR/verify_experiment.py" \
  --bundle-dir "$BUNDLE_DIR" \
  --source-dir "$SOURCE_DIR" \
  --input-data-path "$FULL_DATA_PATH" \
  --sampled-data-path "$SAMPLED_DATA_PATH" \
  --sample-manifest "$SAMPLE_MANIFEST" \
  --smoke-data-path "$SMOKE_DATA_PATH" \
  --init-checkpoint "$INIT_CHECKPOINT" \
  --target-model-path "$TARGET_MODEL_PATH"

HF_HOME=${HF_HOME:-/fsx/yuglongx/hf_cache}
HF_HUB_CACHE=${HF_HUB_CACHE:-$HF_HOME/hub}
test -f "$TARGET_MODEL_PATH/config.json"
test -f "$TARGET_MODEL_PATH/model.safetensors.index.json"

if [[ -e "$OUTPUT_DIR" ]]; then
  printf 'output already exists: %s\n' "$OUTPUT_DIR" >&2
  exit 3
fi

mkdir -p "$OUTPUT_DIR"
cp "$BUNDLE_DIR/SOURCE_MANIFEST.sha256" "$OUTPUT_DIR/"
cp "$BUNDLE_DIR/README.md" "$OUTPUT_DIR/"
cp "$BUNDLE_DIR/EXPERIMENT_RECORD.md" "$OUTPUT_DIR/"
cp "$SAMPLE_MANIFEST" "$OUTPUT_DIR/"
sha256sum "$DATA_PATH" > "$OUTPUT_DIR/DATA.sha256"
sha256sum "$INIT_CHECKPOINT/model.safetensors" \
  "$INIT_CHECKPOINT/config.json" > "$OUTPUT_DIR/INIT_CHECKPOINT.sha256"

SAMPLE_SHA256=$(jq -r .output_sha256 "$SAMPLE_MANIFEST")
SAMPLE_INDEX_SHA256=$(jq -r .selected_index_sha256 "$SAMPLE_MANIFEST")

export SPECFORGE_DATA_NUM_PROC=8
export HF_HOME
export HF_HUB_CACHE
export PYTHONPATH="$SOURCE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$VENV_DIR/bin:$PATH"
export TORCHINDUCTOR_CACHE_DIR=$BASE_REPO/cache/compiled_kernels
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

printf '%s\n' \
  "experiment=qwen3_8b_gt_ce_w16_to_w32_3k" \
  "lifecycle=training" \
  "run_kind=$RUN_KIND" \
  "hypothesis=direct_w16_to_w32_ce_continuation_transfers_to_qwen3_8b" \
  "comparison=direct_qwen3_8b_w16_to_w32_ce_continuation" \
  "initialization=weights_only_from_qwen3_8b_gt_ce_800k_w16_final" \
  "optimizer_state_restored=false" \
  "scheduler_state_restored=false" \
  "fresh_optimizer_scheduler=true" \
  "host=$(hostname)" \
  "slurm_job_id=${SLURM_JOB_ID:-unset}" \
  "bundle_dir=$BUNDLE_DIR" \
  "source_dir=$SOURCE_DIR" \
  "training_entry=$TRAIN_ENTRY" \
  "source_base_commit=$(git -C "$SOURCE_DIR" rev-parse HEAD)" \
  "output=$OUTPUT_DIR" \
  "data=$DATA_PATH" \
  "input_800k_data=$FULL_DATA_PATH" \
  "sample_size=200000" \
  "sample_seed=42" \
  "sample_algorithm=python_random_sample_line_indices_v1" \
  "sample_sha256=$SAMPLE_SHA256" \
  "sample_index_sha256=$SAMPLE_INDEX_SHA256" \
  "target_model=$TARGET_MODEL_PATH" \
  "target_revision=$TARGET_REVISION" \
  "init_checkpoint=$INIT_CHECKPOINT" \
  "init_model_sha256=$INIT_MODEL_SHA256" \
  "init_config_sha256=$INIT_CONFIG_SHA256" \
  "training_objective=ce_p1_plus_ce_p2_all_valid_tokens" \
  "distribution_loss=disabled" \
  "draft_layers=5" \
  "target_layer_ids=1,9,17,25,33" \
  "source_block_size=16" \
  "block_size=32" \
  "num_anchors=192" \
  "anchor_policy=match_established_w32_and_w24_proposal_workload" \
  "proposal_positions_per_sequence=6144" \
  "source_loss_decay_gamma=7" \
  "loss_decay_gamma=15" \
  "pre_w32_updates=0" \
  "w32_updates=$STOP_AFTER_STEP" \
  "nodes=$NUM_NODES" \
  "world_size=$WORLD_SIZE" \
  "micro_batch=$MICRO_BATCH" \
  "accumulation_steps=$ACCUMULATION_STEPS" \
  "global_batch=$GLOBAL_BATCH" \
  "num_epochs=$NUM_EPOCHS" \
  "planned_schedule_steps=$EXPECTED_SCHEDULE_STEPS" \
  "scheduler_plan=$SCHEDULER_PLAN" \
  "schedule_truncates_loop_only=true" \
  "stop_after_step=$STOP_AFTER_STEP" \
  "expected_final_step=$STOP_AFTER_STEP" \
  "checkpoint_interval=$SAVE_INTERVAL" \
  "max_length=2048" \
  "learning_rate=1e-4" \
  "warmup_ratio=0.04" \
  "max_grad_norm=1.0" \
  "seed=42" \
  "precision=bf16" \
  "attention_backend=sdpa" \
  "pass1_attention_mode=bidirectional" \
  "pass2_attention_mode=bidirectional" \
  "oput_mode=gt_guided" \
  "oput_conf_threshold=0.5" \
  "oput_pass1_loss=all" \
  "oput_pass2_fill=token" \
  "oput_pass2_loss=all" \
  "teacher_distribution=disabled_l1_alpha_zero" \
  "ce_alpha=1.0" \
  "l1_alpha=0.0" \
  "l1_scope=all" \
  "l1_pass=both" \
  "l1_token_chunk_size=64" \
  > "$OUTPUT_DIR/launch_manifest.txt"

HEAD_NODE=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
exec srun --ntasks="$NUM_NODES" --ntasks-per-node=1 \
  "$VENV_DIR/bin/torchrun" \
  --nnodes "$NUM_NODES" \
  --nproc_per_node "$NUM_GPUS_PER_NODE" \
  --rdzv_id "${SLURM_JOB_ID:-manual}" \
  --rdzv_backend c10d \
  --rdzv_endpoint "$HEAD_NODE:29541" \
  "$TRAIN_ENTRY" \
  --target-model-path "$TARGET_MODEL_PATH" \
  --target-model-backend sglang \
  --draft-config-path "$DRAFT_CONFIG" \
  --init-checkpoint "$INIT_CHECKPOINT" \
  --train-data-path "$DATA_PATH" \
  --output-dir "$OUTPUT_DIR" \
  --cache-dir "$BASE_REPO/cache" \
  --block-size 32 \
  --num-anchors 192 \
  --loss-type dflash \
  --loss-decay-gamma 15 \
  --num-epochs "$NUM_EPOCHS" \
  --batch-size "$MICRO_BATCH" \
  --accumulation-steps "$ACCUMULATION_STEPS" \
  --learning-rate 1e-4 \
  --max-length 2048 \
  --warmup-ratio 0.04 \
  --max-grad-norm 1.0 \
  --seed 42 \
  --chat-template qwen \
  --attention-backend sdpa \
  --pass1-attention-mode bidirectional \
  --pass2-attention-mode bidirectional \
  --log-interval "$LOG_INTERVAL" \
  --eval-interval 1000 \
  --save-interval "$SAVE_INTERVAL" \
  --stop-after-step "$STOP_AFTER_STEP" \
  --report-to none \
  --oput \
  --oput-mode gt_guided \
  --oput-conf-threshold 0.5 \
  --oput-pass1-loss all \
  --oput-pass2-fill token \
  --oput-pass2-loss all \
  --ce-alpha 1.0 \
  --l1-alpha 0.0 \
  --l1-scope all \
  --l1-pass both \
  --l1-token-chunk-size 64
