#!/bin/bash
# D5b：補足同幀數對照組。D5 誤把 --num_demos 當成功集數（其實是嘗試次數），r3c 只有 18 集 10,710 幀。
# 這裡再收 30 次嘗試（seed 3501）→ r3c2，合併 r1r2r3ac + r3c2 → cup-stacking-r1r2r3ac2（目標幀數 ≥ r1r2r3ab 的 71,280）
# → 訓練 cup-act-r1r2r3ac2（同設定）→ rollout（seed 42、50 集）→ compare。
# 收集用原本 task cfg 範圍（和 r1/r2 一樣，不覆寫），seed 3501／3502（不是 42）。
set -e
cd "$(dirname "$0")/../.."  # 專案根目錄
export CUDA_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1
ts() { date '+%F %T'; }
spec=my_specs/cup_stacking/object_pose.ttl
echo "======== $(ts) 1. 收集 cup-stacking-r3c2-smctrl（30 次嘗試，seed 3501，原本範圍）"
[ -d datasets/DinoDitto/cup-stacking-r3c2-smctrl ] || scripts/r3/collect_r3a.sh cup-stacking-r3c2-smctrl 30 3501 '{}'
.venv/bin/python scripts/r3/cup_cells.py datasets/DinoDitto/cup-stacking-r3c2-smctrl 2>&1 | grep -v Warning | head -3
frames() { python3 -c "import json;print(json.load(open('datasets/DinoDitto/$1/meta/info.json'))['total_frames'])"; }
need=$((71280 - $(frames cup-stacking-r1r2r3ac)))
got=$(frames cup-stacking-r3c2-smctrl)
echo "r3c2 幀數 $got，需要 >= $need"
srcs="DinoDitto/cup-stacking-r1r2r3ac DinoDitto/cup-stacking-r3c2-smctrl"
if [ "$got" -lt "$need" ]; then
  echo "======== $(ts) 1b. 幀數不夠，再收 cup-stacking-r3c3-smctrl（20 次嘗試，seed 3502）"
  [ -d datasets/DinoDitto/cup-stacking-r3c3-smctrl ] || scripts/r3/collect_r3a.sh cup-stacking-r3c3-smctrl 20 3502 '{}'
  srcs="$srcs DinoDitto/cup-stacking-r3c3-smctrl"
fi
echo "======== $(ts) 2. 合併 r1r2r3ac + r3c2（+ r3c3）→ cup-stacking-r1r2r3ac2：$srcs"
[ -d datasets/DinoDitto/cup-stacking-r1r2r3ac2 ] || .venv/bin/python scripts/r3/merge_datasets.py DinoDitto/cup-stacking-r1r2r3ac2 $srcs
python3 -c "import json;i=json.load(open('datasets/DinoDitto/cup-stacking-r1r2r3ac2/meta/info.json'));print('r1r2r3ac2 集數',i['total_episodes'],'幀數',i['total_frames'])"
echo "======== $(ts) 3. ingest / verify"
.venv/bin/python scripts/store.py ingest --dataset datasets/DinoDitto/cup-stacking-r1r2r3ac2 --task HCIS-CupStacking-SingleArm-v0
.venv/bin/python scripts/store.py verify --store stores/cup-stacking-r1r2r3ac2 --spec $spec --format text --json stores/cup-stacking-r1r2r3ac2/verify_object_pose.json || echo "  （verify 結束碼 $?，繼續）"
echo "======== $(ts) 4. 訓練 cup-act-r1r2r3ac2（同 cup-act-r1r2 設定）"
.venv/bin/lerobot-train --dataset.repo_id=DinoDitto/cup-stacking-r1r2r3ac2 --dataset.root=datasets/DinoDitto/cup-stacking-r1r2r3ac2 \
  --policy.type=act --policy.device=cuda --policy.chunk_size=100 --policy.n_action_steps=100 --policy.push_to_hub=false \
  --output_dir=outputs/train/cup-act-r1r2r3ac2 --job_name=cup-act-r1r2r3ac2 --wandb.enable=true
echo "======== $(ts) 5. rollout（eval 檔、seed 42、50 集）"
ckpt=outputs/train/cup-act-r1r2r3ac2/checkpoints/last/pretrained_model
ls "$ckpt" >/dev/null
source scripts/sim_env.sh
python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path="$ckpt" --device=cuda --enable_cameras --headless --eval_rounds=50 --seed=42
log=$(ls -t outputs/rollout/*.jsonl | head -1)
echo "rollout log: $log"
echo "======== $(ts) 6. compare"
.venv/bin/python scripts/store.py compare --store stores/cup-stacking-r1r2r3ac2 --spec $spec --rollout-log "$log" --format text \
  --json stores/cup-stacking-r1r2r3ac2/compare_$(basename $log .jsonl).json || echo "  （compare 結束碼 $?）"
python3 scripts/r3/compare_rollouts.py outputs/rollout/20261218-203616.jsonl outputs/rollout/20261219-080833.jsonl outputs/rollout/20261219-114600.jsonl outputs/rollout/20261219-140919.jsonl "$log"
echo "======== $(ts) D5b 全部完成"
