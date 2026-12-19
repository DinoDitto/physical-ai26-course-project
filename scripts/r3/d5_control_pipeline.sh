#!/bin/bash
# D5 同幀數對照組：r1r2r3a + 32 集「一般 state machine 完整示範」（約 19k 幀，接近 r3b 的 18,920 幀）
# → cup-stacking-r1r2r3ac → 訓練 cup-act-r1r2r3ac（同 r1r2 設定）→ rollout（eval、seed 42、50 集）→ compare
# 目的：區分「r1r2r3ab 變好是因為 HG-DAgger 片段」還是「只是資料變多」。
# 收集用原本 task cfg 範圍（和 r1/r2 一樣，不覆寫），seed 3500（不是 42）。
set -e
cd "$(dirname "$0")/../.."  # 專案根目錄
export CUDA_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1
ts() { date '+%F %T'; }
spec=my_specs/cup_stacking/object_pose.ttl
echo "======== $(ts) 1. 收集 cup-stacking-r3c-smctrl（32 集，seed 3500，原本範圍）"
[ -d datasets/DinoDitto/cup-stacking-r3c-smctrl ] || scripts/r3/collect_r3a.sh cup-stacking-r3c-smctrl 32 3500 '{}'
.venv/bin/python scripts/r3/cup_cells.py datasets/DinoDitto/cup-stacking-r3c-smctrl 2>&1 | grep -v Warning | head -3
echo "======== $(ts) 2. 合併 r1r2r3a + r3c → cup-stacking-r1r2r3ac"
[ -d datasets/DinoDitto/cup-stacking-r1r2r3ac ] || .venv/bin/python scripts/r3/merge_datasets.py DinoDitto/cup-stacking-r1r2r3ac DinoDitto/cup-stacking-r1r2r3a DinoDitto/cup-stacking-r3c-smctrl
python3 -c "import json;i=json.load(open('datasets/DinoDitto/cup-stacking-r1r2r3ac/meta/info.json'));print('r1r2r3ac 集數',i['total_episodes'],'幀數',i['total_frames'])"
echo "======== $(ts) 3. ingest / verify"
.venv/bin/python scripts/store.py ingest --dataset datasets/DinoDitto/cup-stacking-r1r2r3ac --task HCIS-CupStacking-SingleArm-v0
.venv/bin/python scripts/store.py verify --store stores/cup-stacking-r1r2r3ac --spec $spec --format text --json stores/cup-stacking-r1r2r3ac/verify_object_pose.json || echo "  （verify 結束碼 $?，繼續）"
echo "======== $(ts) 4. 訓練 cup-act-r1r2r3ac（同 cup-act-r1r2 設定）"
.venv/bin/lerobot-train --dataset.repo_id=DinoDitto/cup-stacking-r1r2r3ac --dataset.root=datasets/DinoDitto/cup-stacking-r1r2r3ac \
  --policy.type=act --policy.device=cuda --policy.chunk_size=100 --policy.n_action_steps=100 --policy.push_to_hub=false \
  --output_dir=outputs/train/cup-act-r1r2r3ac --job_name=cup-act-r1r2r3ac --wandb.enable=true
echo "======== $(ts) 5. rollout（eval 檔、seed 42、50 集）"
ckpt=outputs/train/cup-act-r1r2r3ac/checkpoints/last/pretrained_model
ls "$ckpt" >/dev/null
source scripts/sim_env.sh
python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path="$ckpt" --device=cuda --enable_cameras --headless --eval_rounds=50 --seed=42
log=$(ls -t outputs/rollout/*.jsonl | head -1)
echo "rollout log: $log"
echo "======== $(ts) 6. compare"
.venv/bin/python scripts/store.py compare --store stores/cup-stacking-r1r2r3ac --spec $spec --rollout-log "$log" --format text \
  --json stores/cup-stacking-r1r2r3ac/compare_$(basename $log .jsonl).json || echo "  （compare 結束碼 $?）"
python3 scripts/r3/compare_rollouts.py outputs/rollout/20261218-203616.jsonl outputs/rollout/20261219-080833.jsonl outputs/rollout/20261219-114600.jsonl "$log"
echo "======== $(ts) D5 全部完成"
