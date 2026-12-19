#!/bin/bash
# 診斷 state machine 在指定區域的失敗原因（不擾動、不接手）
set -e
cd "$(dirname "$0")/../.."  # 專案根目錄
export CUDA_VISIBLE_DEVICES=1
source scripts/sim_env.sh
export R3A_POSE_RANGES='{"blue_cup": {"x": [-0.10, -0.05], "y": [0.0, 0.10]}}'
python scripts/r3/diag_takeover.py --scenarios none --trials_per_scenario 12 --seed 3200 --save_frames 4 \
  --out logs/diag_region.jsonl --frames_dir logs/diag_region_frames --device cuda --enable_cameras --headless
