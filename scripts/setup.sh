#!/usr/bin/env bash
# 环境准备：只装与 torch 无关的小工具，绝不升级/覆盖 torch！
set -euo pipefail
cd "$(dirname "$0")/.."

echo "[1/3] 检查基础工具"
python -c "import ninja" 2>/dev/null || pip install ninja
echo "[2/3] 环境自检"
python tools/env_check.py
echo "[3/3] 快速验证三题评测链路（quick 档）"
python tools/bench.py --all --mode quick --note "首次链路验证"
echo "完成。日常迭代用: python tools/bench.py --task <task名> --mode fast"
