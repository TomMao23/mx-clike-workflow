#!/usr/bin/env bash
# 提交前的全量官方口径评测（warmup=200, repeat=500）
set -euo pipefail
cd "$(dirname "$0")/.."
python tools/bench.py --all --mode full --note "${1:-提交前全量评测}"
