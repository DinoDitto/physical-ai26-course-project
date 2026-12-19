#!/bin/bash
# 報告用影片素材：存影格（每 2 步 = 30 fps），之後用 scripts/r3/make_report_videos.py 合成 mp4。
# 1) HG-DAgger 接手示範：新手 cup-act-r1r2r3a，第 1 輪的場景（seed 1000，attempt 1001,1002,1008,1015），會真的接手但不存 dataset
# 2) 同一個測試場景、不同模型：seed 42 的第 29、33 題（藍杯最遠角落），observe_only（不接手），只拍影片不收資料
# 注意：GPU 上的 ACT 結果不能逐位元重現，影片裡的成敗可能和 rollout log 不同；以旁記檔的 outcome 為準。
set -e
cd "$(dirname "$0")/../.."  # 專案根目錄
export CUDA_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1
source scripts/sim_env.sh
run() { python scripts/hgdagger_collect.py --task eval/cup_stacking_eval.py --dry_run --video_every 2 \
          --device cuda --enable_cameras --headless "$@"; }
echo "======== $(date '+%F %T') 1. 接手示範"
run --policy_checkpoint_path outputs/train/cup-act-r1r2r3a/checkpoints/last/pretrained_model \
    --seed 1000 --attempt_ids 1001,1002,1008,1015 --save_frames 4 --sidecar outputs/hgdagger/video-takeover.jsonl
for m in r1r2 r1r2r3ab r1r2r3abb2; do
  echo "======== $(date '+%F %T') 2. 測試場景 29、33：cup-act-$m"
  run --policy_checkpoint_path outputs/train/cup-act-$m/checkpoints/last/pretrained_model \
      --seed 42 --allow_eval_seed_for_video --observe_only --attempt_ids 29,33 --save_frames 2 \
      --sidecar outputs/hgdagger/video-eval-$m.jsonl
done
echo "======== $(date '+%F %T') 拍攝全部完成"
