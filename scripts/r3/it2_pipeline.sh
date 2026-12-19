#!/bin/bash
# HG-DAgger 第 2 輪（2026-12-19 使用者要求「繼續用這個方法收資料，看能不能再提升」）
# 新手 = cup-act-r1r2r3ab（82%），閘門與專家設定和第 1 輪相同，目標 30 段
# seed 1000、attempt 從 2000 開始（和第 1 輪 1000~1115 不重複）
# → 合併 r1r2r3ab + it2 → cup-stacking-r1r2r3abb2 → 訓練 cup-act-r1r2r3abb2（同設定）→ rollout（seed 42、50 集）→ 逐集比較
set -e
cd "$(dirname "$0")/../.."  # 專案根目錄
export CUDA_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1
ts() { date '+%F %T'; }
spec=my_specs/cup_stacking/object_pose.ttl
it2=cup-stacking-r3b-hgdagger-it2
out=cup-stacking-r1r2r3abb2
echo "======== $(ts) 1. HG-DAgger 第 2 輪收集 → $it2"
if [ ! -d datasets/DinoDitto/$it2 ]; then
  (source scripts/sim_env.sh
   python scripts/hgdagger_collect.py --task eval/cup_stacking_eval.py \
     --policy_checkpoint_path outputs/train/cup-act-r1r2r3ab/checkpoints/last/pretrained_model \
     --seed 1000 --first_attempt 2000 --num_attempts 500 --target_segments 30 \
     --dataset_repo_id DinoDitto/$it2 --device cuda --enable_cameras --headless)
fi
echo "======== $(ts) 2. 驗收"
.venv/bin/python scripts/r3/m5_check.py $it2 2>&1 | grep -v Warning
echo "======== $(ts) 3. 合併 r1r2r3ab + it2 → $out"
[ -d datasets/DinoDitto/$out ] || .venv/bin/python scripts/r3/merge_datasets.py DinoDitto/$out DinoDitto/cup-stacking-r1r2r3ab DinoDitto/$it2
python3 -c "import json;i=json.load(open('datasets/DinoDitto/$out/meta/info.json'));print('$out 集數',i['total_episodes'],'幀數',i['total_frames'])"
echo "======== $(ts) 4. 訓練 cup-act-r1r2r3abb2（同 cup-act-r1r2 設定）"
.venv/bin/lerobot-train --dataset.repo_id=DinoDitto/$out --dataset.root=datasets/DinoDitto/$out \
  --policy.type=act --policy.device=cuda --policy.chunk_size=100 --policy.n_action_steps=100 --policy.push_to_hub=false \
  --output_dir=outputs/train/cup-act-r1r2r3abb2 --job_name=cup-act-r1r2r3abb2 --wandb.enable=true
echo "======== $(ts) 5. rollout（eval 檔、seed 42、50 集）"
ckpt=outputs/train/cup-act-r1r2r3abb2/checkpoints/last/pretrained_model
ls "$ckpt" >/dev/null
source scripts/sim_env.sh
python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path="$ckpt" --device=cuda --enable_cameras --headless --eval_rounds=50 --seed=42
log=$(ls -t outputs/rollout/*.jsonl | head -1)
echo "rollout log: $log"
echo "======== $(ts) 6. 逐集比較（r1r2 / r1r2r3a / r1r2r3ab / r1r2r3ac2 / r1r2r3abb2）"
python3 scripts/r3/compare_rollouts.py outputs/rollout/20261218-203616.jsonl outputs/rollout/20261219-080833.jsonl \
  outputs/rollout/20261219-114600.jsonl outputs/rollout/20261219-163917.jsonl "$log"
.venv/bin/python scripts/store.py compare --store stores/cup-stacking-r1r2r3a --spec $spec --rollout-log "$log" --format text \
  --json stores/cup-stacking-r1r2r3a/compare_abb2_$(basename $log .jsonl).json || echo "  （compare 結束碼 $?）"
echo "======== $(ts) 第 2 輪全部完成"
