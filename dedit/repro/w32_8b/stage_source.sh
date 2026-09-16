#!/usr/bin/env bash
set -euo pipefail

BASE_REPO=${BASE_REPO:-/fsx/yuglongx/SpecForge}
SOURCE_DIR=${SOURCE_DIR:-/fsx/yuglongx/SpecForge_qwen3_8b_gt_ce_w32_20260818_hpd}
BASE_COMMIT=0d4f87a29ff335979be017075ce635019bf9abde

if [[ ! -e "$SOURCE_DIR" ]]; then
  git -C "$BASE_REPO" worktree add --detach "$SOURCE_DIR" "$BASE_COMMIT"
fi

test "$(git -C "$SOURCE_DIR" rev-parse HEAD)" = "$BASE_COMMIT"

BUNDLE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cp "$BUNDLE_DIR/source/scripts/train_dflash_upstream.py" \
  "$SOURCE_DIR/scripts/train_dflash.py"
cp "$BUNDLE_DIR/source/specforge/core/dflash.py" \
  "$SOURCE_DIR/specforge/core/dflash.py"
cp "$BUNDLE_DIR/source/specforge/modeling/draft/dflash.py" \
  "$SOURCE_DIR/specforge/modeling/draft/dflash.py"
cp "$BUNDLE_DIR/source/specforge/modeling/target/dflash_target_model.py" \
  "$SOURCE_DIR/specforge/modeling/target/dflash_target_model.py"
cp "$BUNDLE_DIR/source/specforge/modeling/target/sglang_backend/utils.py" \
  "$SOURCE_DIR/specforge/modeling/target/sglang_backend/utils.py"

cmp -s "$BUNDLE_DIR/source/scripts/train_dflash_upstream.py" \
  "$SOURCE_DIR/scripts/train_dflash.py"
cmp -s "$BUNDLE_DIR/source/specforge/core/dflash.py" \
  "$SOURCE_DIR/specforge/core/dflash.py"
cmp -s "$BUNDLE_DIR/source/specforge/modeling/draft/dflash.py" \
  "$SOURCE_DIR/specforge/modeling/draft/dflash.py"
cmp -s "$BUNDLE_DIR/source/specforge/modeling/target/dflash_target_model.py" \
  "$SOURCE_DIR/specforge/modeling/target/dflash_target_model.py"
cmp -s "$BUNDLE_DIR/source/specforge/modeling/target/sglang_backend/utils.py" \
  "$SOURCE_DIR/specforge/modeling/target/sglang_backend/utils.py"

expected_status=$(
  printf '%s\n' \
    ' M scripts/train_dflash.py' \
    ' M specforge/core/dflash.py' \
    ' M specforge/modeling/target/dflash_target_model.py'
)
actual_status=$(git -C "$SOURCE_DIR" status --short --untracked-files=no)
if [[ "$actual_status" != "$expected_status" ]]; then
  printf 'unexpected isolated-source patch set:\n%s\n' "$actual_status" >&2
  exit 4
fi

printf 'staged_source=%s\n' "$SOURCE_DIR"
printf 'base_commit=%s\n' "$BASE_COMMIT"
printf 'controlled_patch_set:\n%s\n' "$actual_status"
