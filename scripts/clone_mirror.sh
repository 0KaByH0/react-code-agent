#!/usr/bin/env bash
# Creates or updates the bare mirror of facebook/react.
set -euo pipefail
DEST="${1:-data/mirrors/react.git}"
if [ -d "$DEST" ]; then
  git -C "$DEST" fetch --prune
else
  mkdir -p "$(dirname "$DEST")"
  git clone --mirror https://github.com/facebook/react.git "$DEST"
fi
git -C "$DEST" rev-parse main
