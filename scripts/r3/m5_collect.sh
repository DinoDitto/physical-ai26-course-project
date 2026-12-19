#!/bin/bash
# M5：HG-DAgger 正式收集（新手 cup-act-r1r2r3a，依 D2），目標 30 個成功的接手片段（D3）
# seed 1000、集數編號從 1000 開始（不和乾跑的 0~19 重複）
set -e
cd "$(dirname "$0")/../.."  # 專案根目錄
export CUDA_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1
source scripts/sim_env.sh
python scripts/hgdagger_collect.py --task eval/cup_stacking_eval.py \
    --policy_checkpoint_path outputs/train/cup-act-r1r2r3a/checkpoints/last/pretrained_model \
    --seed 1000 --first_attempt 1000 --num_attempts 400 --target_segments 30 \
    --dataset_repo_id DinoDitto/cup-stacking-r3b-hgdagger-it1 \
    --device cuda --enable_cameras --headless
