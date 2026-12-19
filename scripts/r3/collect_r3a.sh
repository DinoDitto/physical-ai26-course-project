#!/bin/bash
# r3a 收資料。用法：scripts/r3/collect_r3a.sh <repo_name> <num_demos> <seed> '<pose_ranges JSON>'
set -e
cd "$(dirname "$0")/../.."  # 專案根目錄
repo="$1"; n="$2"; seed="$3"; export R3A_POSE_RANGES="$4"
export CUDA_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1  # 每行輸出立刻寫進 log
source scripts/sim_env.sh
echo "repo=$repo n=$n seed=$seed ranges=$R3A_POSE_RANGES"
python scripts/r3/collect_r3a.py --task HCIS-CupStacking-SingleArm-v0 --num_demos "$n" --seed "$seed" \
    --device cuda --enable_cameras --headless \
    --record --use_lerobot_recorder --lerobot_dataset_repo_id "${HF_USER}/${repo}"
