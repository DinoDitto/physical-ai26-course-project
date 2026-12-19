#!/bin/bash
# 等 M4 成功結束 → M5 收集 → M5 驗收 → M6。任何一步失敗就停。
cd "$(dirname "$0")/../.."  # 專案根目錄
ts() { date '+%F %T'; }
echo "$(ts) 等待 M4（logs/m4.log）..."
until grep -aq "^\[結束\]" logs/m4.log; do sleep 60; done
grep -aq "M4 全部完成" logs/m4.log || { echo "!!! M4 沒有成功完成，停止"; exit 1; }
echo "$(ts) M4 完成。GPU 狀態："; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "======== $(ts) M5 收集"
scripts/r3/m5_collect.sh || { echo "!!! M5 收集失敗"; exit 1; }
echo "======== $(ts) M5 驗收"
.venv/bin/python scripts/r3/m5_check.py 2>&1 | grep -v Warning || { echo "!!! M5 驗收失敗"; exit 1; }
echo "======== $(ts) M6"
scripts/r3/m6_pipeline.sh || { echo "!!! M6 失敗"; exit 1; }
echo "$(ts) M5、M6 全部完成"
