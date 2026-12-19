#!/bin/bash
# M2 乾跑：cup-act-r1r2 當新手，eval 檔、seed 1000，不錄資料，只記錄閘門
# 用法：scripts/r3/hgdagger_dryrun.sh [次數] [存影格的集數] [其他參數...]
set -e
cd "$(dirname "$0")/../.."  # 專案根目錄
n=${1:-20}; f=${2:-5}; shift 2 || true
export CUDA_VISIBLE_DEVICES=1
source scripts/sim_env.sh
python scripts/hgdagger_collect.py --task eval/cup_stacking_eval.py \
    --policy_checkpoint_path outputs/train/cup-act-r1r2/checkpoints/last/pretrained_model \
    --num_attempts "$n" --seed 1000 --dry_run --save_frames "$f" \
    --sidecar outputs/hgdagger/dryrun-r1r2.jsonl \
    --device cuda --enable_cameras --headless "$@"
