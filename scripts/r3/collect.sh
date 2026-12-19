#!/usr/bin/env bash
# 用法：scripts/r3/collect.sh <task_id> <num_demos> <repo_name> [其他參數...]
# 在模擬器環境、GPU 1、headless 收資料
set -e
task="$1"; n="$2"; repo="$3"; shift 3
export CUDA_VISIBLE_DEVICES=1
source scripts/sim_env.sh
echo "HF_USER=$HF_USER  task=$task  num_demos=$n  repo=$repo  GPU=$CUDA_VISIBLE_DEVICES"
python scripts/datagen/generate.py \
    --task "$task" --num_demos "$n" \
    --device cuda --enable_cameras --headless \
    --record --use_lerobot_recorder \
    --lerobot_dataset_repo_id "${HF_USER}/${repo}" "$@"
