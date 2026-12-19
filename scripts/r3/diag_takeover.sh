#!/bin/bash
# M1 診斷：takeover() 接手成功率。用法：scripts/r3/diag_takeover.sh [每種情境次數] [seed] [輸出檔]
set -e
cd "$(dirname "$0")/../.."  # 專案根目錄
export CUDA_VISIBLE_DEVICES=1
source scripts/sim_env.sh
python scripts/r3/diag_takeover.py --trials_per_scenario ${1:-10} --seed ${2:-3000} --out ${3:-logs/diag_takeover.jsonl} \
    --device cuda --enable_cameras --headless
