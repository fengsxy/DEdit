#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
DESTINATION=${1:-"$REPO_ROOT/vendor/dflash"}
PINNED_COMMIT=94e4abc5e0c31b67bc1a9d30f1cc34ece28a8756
EXPECTED_BENCHMARK=12100b7084d2e0b50be3d9c36092361310445fb8daed951e494863489fbd6bdf
EXPECTED_MODEL=6dfb12d0eeebe085d78d23fc816a481a8b25257fd76891e939a41423c29c697b

if [[ ! -e "$DESTINATION" ]]; then
  mkdir -p "$(dirname "$DESTINATION")"
  git clone https://github.com/z-lab/dflash.git "$DESTINATION"
fi

if [[ ! -d "$DESTINATION/.git" ]]; then
  printf 'destination exists but is not a Git checkout: %s\n' "$DESTINATION" >&2
  exit 2
fi

CURRENT_COMMIT=$(git -C "$DESTINATION" rev-parse HEAD)
if [[ "$CURRENT_COMMIT" != "$PINNED_COMMIT" ]]; then
  if [[ -n "$(git -C "$DESTINATION" status --short)" ]]; then
    printf 'refusing to change a dirty checkout: %s\n' "$DESTINATION" >&2
    exit 3
  fi
  git -C "$DESTINATION" fetch origin "$PINNED_COMMIT"
  git -C "$DESTINATION" checkout --detach "$PINNED_COMMIT"
fi

hash_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

OBSERVED_BENCHMARK=$(hash_file "$DESTINATION/dflash/benchmark.py")
OBSERVED_MODEL=$(hash_file "$DESTINATION/dflash/model.py")
if [[ "$OBSERVED_BENCHMARK" != "$EXPECTED_BENCHMARK" ]]; then
  printf 'benchmark.py hash mismatch\n' >&2
  exit 4
fi
if [[ "$OBSERVED_MODEL" != "$EXPECTED_MODEL" ]]; then
  printf 'model.py hash mismatch\n' >&2
  exit 5
fi

printf 'pinned DFlash dependency ready: %s @ %s\n' \
  "$DESTINATION" "$PINNED_COMMIT"
