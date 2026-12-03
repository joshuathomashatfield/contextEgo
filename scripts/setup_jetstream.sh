#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
df -h .
if command -v nvidia-smi >/dev/null; then
  nvidia-smi
fi
if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv
fi
printf '%s\n' 'Virtual environment ready. Select a compatible PyTorch build before installing the project.'
printf '%s\n' 'See docs/jetstream_setup.md for the CPU and GPU installation commands.'
