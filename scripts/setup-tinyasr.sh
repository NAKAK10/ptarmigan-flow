#!/usr/bin/env bash
# Build the TinyASR native library (GPL-3.0-or-later) from the pinned upstream
# revision and fetch model files. Nothing is written to this repository:
# everything goes to ${PTARMIGAN_TINYASR_HOME:-~/.cache/ptarmigan-flow/tinyasr}.
#
# Usage: bash scripts/setup-tinyasr.sh [LANG ...]   (default: ja)
# Requires git and a Rust toolchain >= 1.85 (https://rustup.rs).
# Overrides: PTARMIGAN_TINYASR_REF (upstream commit/tag), PTARMIGAN_TINYASR_REPO
# (GitHub owner/repo), PTARMIGAN_TINYASR_LIB (use a prebuilt library instead).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
exec uv run python -m ptarmigan_flow.stt.tinyasr_artifact setup "$@"
