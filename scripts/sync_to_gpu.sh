#!/usr/bin/env bash
# 把本地工作流同步到沐曦实例。用法:
#   1. 把下面 HOST 改为模力方舟实例的 SSH 地址（控制台可复制 ssh 命令）
#   2. bash scripts/sync_to_gpu.sh
# 若无 SSH，也可直接把整个 mx-clike-workflow 目录打成 zip 在 JupyterLab 上传解压。
HOST="root@<你的实例IP>"
PORT="22"
DEST="~/mx-clike-workflow"
rsync -avz --delete -e "ssh -p ${PORT}" \
  --exclude results/ --exclude official_examples/ --exclude __pycache__/ \
  "$(dirname "$0")/.." "${HOST}:${DEST}"
echo "已同步到 ${HOST}:${DEST}"
