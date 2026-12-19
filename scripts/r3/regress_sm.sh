#!/bin/bash
# 回歸測試：用原本的 generate.py 收 5 集 Cup Stacking（seed 2000），比較 state machine 修改前後
# 用法：scripts/r3/regress_sm.sh before|after
set -e
cd "$(dirname "$0")/../.."  # 專案根目錄
tag="$1"
rm -rf "datasets/DinoDitto/smoke-regress-$tag" ~/.cache/huggingface/lerobot/DinoDitto/smoke-regress-$tag
git -C . diff --stat packages/simulator/src/simulator/datagen/state_machine/cup_stacking.py
scripts/r3/collect.sh HCIS-CupStacking-SingleArm-v0 5 "smoke-regress-$tag" --seed 2000
