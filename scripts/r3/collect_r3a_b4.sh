#!/bin/bash
# r3a 第 4 批：補粉杯剩下的 2 格（藍杯放在專家容易成功的區域）
set -e
cd "$(dirname "$0")/../.."  # 專案根目錄
# 4a：粉杯 x 9.05~9.10, y 6.38~6.43
scripts/r3/collect_r3a.sh cup-stacking-r3a-b4a 12 3303 '{"blue_cup": {"x": [-0.05, 0.05], "y": [-0.10, 0.0]}, "pink_cup": {"x": [-0.05, 0.0], "y": [-0.10, -0.05]}}'
# 4b：粉杯 x 9.15~9.20, y 6.48~6.53
scripts/r3/collect_r3a.sh cup-stacking-r3a-b4b 10 3304 '{"blue_cup": {"x": [-0.05, 0.05], "y": [-0.10, 0.0]}, "pink_cup": {"x": [0.05, 0.10], "y": [0.0, 0.05]}}'
