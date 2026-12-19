#!/bin/bash
# M4：合併 r3a 各批 → cup-stacking-r3a；合併 r1r2 + r3a → cup-stacking-r1r2r3a；
#     ingest / verify；訓練 cup-act-r1r2r3a（設定與 cup-act-r1r2 相同）；rollout（eval 檔、seed 42、50 集）；compare
set -e
cd "$(dirname "$0")/../.."  # 專案根目錄
export CUDA_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1
ts() { date '+%F %T'; }
spec=my_specs/cup_stacking/object_pose.ttl

echo "======== $(ts) 1. 合併 r3a 各批（只收有資料的批次）"
parts=()
for b in b1 b2 b3 b4a b4b; do
  d=datasets/DinoDitto/cup-stacking-r3a-$b
  if [ -d "$d/data" ]; then parts+=("DinoDitto/cup-stacking-r3a-$b"); else echo "  略過 $d（沒有成功的集數）"; fi
done
[ -d datasets/DinoDitto/cup-stacking-r3a ] || .venv/bin/python scripts/r3/merge_datasets.py DinoDitto/cup-stacking-r3a "${parts[@]}"
[ -d datasets/DinoDitto/cup-stacking-r1r2r3a ] || .venv/bin/python scripts/r3/merge_datasets.py DinoDitto/cup-stacking-r1r2r3a DinoDitto/cup-stacking-r1r2 DinoDitto/cup-stacking-r3a

echo "======== $(ts) 2. ingest / verify"
for n in cup-stacking-r3a cup-stacking-r1r2r3a; do
  .venv/bin/python scripts/store.py ingest --dataset datasets/DinoDitto/$n --task HCIS-CupStacking-SingleArm-v0
  .venv/bin/python scripts/store.py verify --store stores/$n --spec $spec --format text --json stores/$n/verify_object_pose.json || echo "  （verify 未全部達標，結束碼 $?，繼續）"
done

echo "======== $(ts) 3. 訓練 cup-act-r1r2r3a（與 cup-act-r1r2 相同：ACT、100k 步、chunk 100、batch 8、seed 預設 1000）"
.venv/bin/lerobot-train --dataset.repo_id=DinoDitto/cup-stacking-r1r2r3a --dataset.root=datasets/DinoDitto/cup-stacking-r1r2r3a \
  --policy.type=act --policy.device=cuda --policy.chunk_size=100 --policy.n_action_steps=100 --policy.push_to_hub=false \
  --output_dir=outputs/train/cup-act-r1r2r3a --job_name=cup-act-r1r2r3a --wandb.enable=true

echo "======== $(ts) 4. rollout（eval 檔、seed 42、50 集）"
ckpt=outputs/train/cup-act-r1r2r3a/checkpoints/last/pretrained_model
ls "$ckpt" >/dev/null
source scripts/sim_env.sh
python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path="$ckpt" --device=cuda --enable_cameras --headless --eval_rounds=50 --seed=42
log=$(ls -t outputs/rollout/*.jsonl | head -1)
echo "rollout log: $log"
deactivate 2>/dev/null || true

echo "======== $(ts) 5. compare"
.venv/bin/python scripts/store.py compare --store stores/cup-stacking-r1r2r3a --spec $spec --rollout-log "$log" --format text \
  --json stores/cup-stacking-r1r2r3a/compare_$(basename $log .jsonl).json || echo "  （compare 結束碼 $?）"
echo "======== $(ts) M4 全部完成"
