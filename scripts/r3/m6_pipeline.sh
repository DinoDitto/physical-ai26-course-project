#!/bin/bash
# M6：合併 r1r2r3a + r3b → cup-stacking-r1r2r3ab；ingest/verify（r3b 第一幀是接手位置，不代表初始位置）；
#     訓練 cup-act-r1r2r3ab（同 r1r2 設定）；rollout（eval、seed 42、50 集）；compare
set -e
cd "$(dirname "$0")/../.."  # 專案根目錄
export CUDA_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1
ts() { date '+%F %T'; }
spec=my_specs/cup_stacking/object_pose.ttl
echo "======== $(ts) 1. 合併"
[ -d datasets/DinoDitto/cup-stacking-r1r2r3ab ] || .venv/bin/python scripts/r3/merge_datasets.py DinoDitto/cup-stacking-r1r2r3ab DinoDitto/cup-stacking-r1r2r3a DinoDitto/cup-stacking-r3b-hgdagger-it1
echo "======== $(ts) 2. ingest / verify（僅供紀錄）"
for n in cup-stacking-r3b-hgdagger-it1 cup-stacking-r1r2r3ab; do
  .venv/bin/python scripts/store.py ingest --dataset datasets/DinoDitto/$n --task HCIS-CupStacking-SingleArm-v0
  .venv/bin/python scripts/store.py verify --store stores/$n --spec $spec --format text --json stores/$n/verify_object_pose.json || echo "  （verify 結束碼 $?，繼續）"
done
echo "======== $(ts) 3. 訓練 cup-act-r1r2r3ab（同 cup-act-r1r2 設定）"
.venv/bin/lerobot-train --dataset.repo_id=DinoDitto/cup-stacking-r1r2r3ab --dataset.root=datasets/DinoDitto/cup-stacking-r1r2r3ab \
  --policy.type=act --policy.device=cuda --policy.chunk_size=100 --policy.n_action_steps=100 --policy.push_to_hub=false \
  --output_dir=outputs/train/cup-act-r1r2r3ab --job_name=cup-act-r1r2r3ab --wandb.enable=true
echo "======== $(ts) 4. rollout（eval 檔、seed 42、50 集）"
ckpt=outputs/train/cup-act-r1r2r3ab/checkpoints/last/pretrained_model
ls "$ckpt" >/dev/null
source scripts/sim_env.sh
python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path="$ckpt" --device=cuda --enable_cameras --headless --eval_rounds=50 --seed=42
log=$(ls -t outputs/rollout/*.jsonl | head -1)
echo "rollout log: $log"
echo "======== $(ts) 5. compare（用 r1r2r3a 的 store：r3b 的第一幀不是初始位置）"
.venv/bin/python scripts/store.py compare --store stores/cup-stacking-r1r2r3a --spec $spec --rollout-log "$log" --format text \
  --json stores/cup-stacking-r1r2r3a/compare_r3ab_$(basename $log .jsonl).json || echo "  （compare 結束碼 $?）"
echo "======== $(ts) M6 全部完成"
