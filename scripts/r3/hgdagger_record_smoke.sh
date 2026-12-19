#!/bin/bash
# M2 錄製測試：只錄接手片段到 smoke-hgdagger（測試用，之後刪）
set -e
cd "$(dirname "$0")/../.."  # 專案根目錄
rm -rf datasets/DinoDitto/smoke-hgdagger outputs/hgdagger/smoke-hgdagger.jsonl
export CUDA_VISIBLE_DEVICES=1
source scripts/sim_env.sh
python scripts/hgdagger_collect.py --task eval/cup_stacking_eval.py \
    --policy_checkpoint_path outputs/train/cup-act-r1r2/checkpoints/last/pretrained_model \
    --attempt_ids 5,6,13,14,16,0 --seed 1000 \
    --dataset_repo_id DinoDitto/smoke-hgdagger \
    --device cuda --enable_cameras --headless
