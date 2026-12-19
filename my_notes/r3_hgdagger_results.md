# r3 結果整理：覆蓋補齊（r3a）與自動閘門 HG-DAgger（r3b）

> 這份是 AI 整理的**報告素材草稿**（數據、表格、圖、限制），不是報告本身。解讀與結論請使用者自己寫進報告。
> 規格：`sdd.md`。逐步過程：`my_notes/實作與學習紀錄.md` 第 23～30 步。

## 1. 實驗設定（所有模型共同）

- 任務：Cup Stacking（Franka，把藍杯疊到粉杯上）。
- policy：LeRobot ACT，100k 步，batch 8，chunk 100，n_action_steps 100，訓練 seed 1000（LeRobot 預設）。**只換訓練資料，其他都不變。**
  - 註：sdd.md 原本寫 cup-act-r1r2 用 seed 42，實際是 1000。所有模型都照實際設定。
- 評估：`eval/cup_stacking_eval.py`，seed 42，50 集，每集 20 秒。成功條件：xy ≤ 2 cm 且高度差 8～10 cm。
- 因為 seed 相同，**每個模型測的是同一組 50 個場景**，可以逐集比較（`scripts/r3/compare_rollouts.py`）。
- 收集資料從不使用 seed 42。r3b 的 116 個場景和測試場景最近差 1.3 cm（4 維位置距離），沒有重複。

## 2. 資料集

| dataset | 內容 | 集數 | 幀數 |
|---|---|---|---|
| cup-stacking-r1r2 | 第 1、2 輪 state machine 示範 | 50 | 29,750 |
| cup-stacking-r3a | 針對 0 集格子縮小範圍收 state machine 示範（M3） | 38 | 22,610 |
| cup-stacking-r3b-hgdagger-it1 | HG-DAgger 第 1 輪：專家接手後的片段（M5） | 30 | 18,920 |
| cup-stacking-r1r2r3a | r1r2 + r3a | 88 | 52,360 |
| cup-stacking-r1r2r3ab | r1r2 + r3a + r3b | 118 | 71,280 |
| cup-stacking-r3c-smctrl | 對照組：一般 state machine 完整示範（D5，32 次嘗試） | 18 | 10,710 |
| cup-stacking-r1r2r3ac | r1r2 + r3a + r3c（幀數比 r1r2r3ab 少 11.5%） | 106 | 63,070 |
| cup-stacking-r3c2-smctrl | 對照組補收（D5b，30 次嘗試，seed 3501） | 19 | 11,305 |
| cup-stacking-r1r2r3ac2 | r1r2r3ac + r3c2（幀數比 r1r2r3ab 多 4.3%） | 125 | 74,375 |
| cup-stacking-r3b-hgdagger-it2 | HG-DAgger 第 2 輪（新手 = cup-act-r1r2r3ab） | 30 | 18,320 |
| cup-stacking-r1r2r3abb2 | r1r2r3ab + it2 | 148 | 89,600 |

Object Pose 覆蓋（`my_specs/cup_stacking/object_pose.ttl`，4×4 格，每格 ≥ 2 集）：

| dataset | 藍杯達標格 | 粉杯達標格 |
|---|---|---|
| r1r2 | 12/16 | 11/16 |
| r1r2r3a | 15/16 | 16/16 |
| r1r2r3ab | 16/16（*） | 16/16（*） |

（*）r3b 每段的第一幀是專家接手時的位置，19/30 段的藍杯已經被新手推動超過 2 cm，所以這一列只能當參考。sdd 規定 r3b 不參與覆蓋判定。

## 3. 主要結果：三方比較（同一組 50 個測試場景）

| 模型 | 訓練資料 | 集數 | 幀數 | 成功 | rollout log |
|---|---|---|---|---|---|
| cup-act-r1r2 | r1r2 | 50 | 29,750 | 20/50（40%） | `outputs/rollout/20261218-203616.jsonl` |
| cup-act-r1r2r3a | r1r2r3a | 88 | 52,360 | 17/50（34%） | `outputs/rollout/20261219-080833.jsonl` |
| cup-act-r1r2r3ab | r1r2r3ab | 118 | 71,280 | **41/50（82%）** | `outputs/rollout/20261219-114600.jsonl` |
| cup-act-r1r2r3ac（對照，幀數不足） | r1r2r3ac | 106 | 63,070 | 20/50（40%） | `outputs/rollout/20261219-140919.jsonl` |
| cup-act-r1r2r3ac2（同幀數對照） | r1r2r3ac2 | 125 | 74,375 | 19/50（38%） | `outputs/rollout/20261219-163917.jsonl` |
| cup-act-r1r2r3abb2（HG-DAgger 第 2 輪） | r1r2r3abb2 | 148 | 89,600 | **46/50（92%）** | `outputs/rollout/20261219-212213.jsonl` |

![各區域成功率](figures/r3/success_by_region.png)

分區域（區域依 r1r2 的 compare 結果劃分，就是 r3a 要補的地方）：

| 區域 | 集數 | r1r2 | r1r2r3a | r1r2r3ab |
|---|---|---|---|---|
| 藍杯 x < 8.85 | 16 | 0 | 2 | 11 |
| 其中 M3 補不到的角落（x < 8.85、y ≥ 6.53） | 4 | 0 | 0 | 2 |
| 粉杯 y < 6.43 | 13 | 3 | 3 | 7 |
| 其他 | 26 | 17 | 12 | 26 |

同幀數對照 r1r2r3ac2 的分區域：藍杯 x < 8.85 是 2/16、角落 0/4、粉杯 y < 6.43 是 3/13、其他 14/26。

逐集比較（McNemar 精確檢定，只看「一邊成功、另一邊失敗」的集數）：

| 比較 | 只有前者成功 | 只有後者成功 | p |
|---|---|---|---|
| r1r2 vs r1r2r3a | 7 | 4 | 0.55 |
| r1r2 vs r1r2r3ab | 1 | 22 | < 0.001 |
| r1r2r3a vs r1r2r3ab | 0 | 24 | < 0.001 |
| r1r2r3ac2 vs r1r2r3ab | 0 | 22 | < 0.001 |
| r1r2 vs r1r2r3ac2 | 7 | 6 | 1.0 |
| r1r2r3ab vs r1r2r3abb2 | 1 | 6 | 0.125 |
| r1r2r3ac2 vs r1r2r3abb2 | 1 | 28 | < 0.001 |

store compare 的結果：
- r1r2r3a：覆蓋內 17/46，覆蓋外 0/4。
- r1r2r3ab（用 r1r2r3a 的 store）：覆蓋內 39/46，覆蓋外 2/4。
- 圖：`stores/cup-stacking-r1r2r3a/figures/compare/object_pose__20261219-080833__*.png`、`object_pose__20261219-114600__*.png`。

## 4. HG-DAgger 第 1 輪收集統計（M5）

- 新手 = cup-act-r1r2r3a。專家 = `CupStackingStateMachine`，從新手當下的狀態接手。閘門是規則式（M2 設定，沒有再調）。
- 116 次嘗試（eval 檔、seed 1000、attempt 1000～1115），1 小時 26 分。

![嘗試結果](figures/r3/attempt_outcomes.png)

| 結果 | 次數 |
|---|---|
| 新手自己成功 | 47 |
| 介入 → 專家成功（存下） | 30 |
| 介入 → 專家失敗（丟棄） | 36 |
| abort（藍杯倒） | 3 |

- 介入率 66/113 = 58%。介入前平均 398 步。**全部在 S0**（新手還沒夾起杯子）。
- 專家接手成功率 30/66 = 45%（M1 診斷時：S0 夾爪關 14/18、開 5/10）。

![閘門介入](figures/r3/gate_takeovers.png)

| 閘門原因 | 夾爪 | 介入 | 專家成功 |
|---|---|---|---|
| diverge | 關 | 31 | 18 |
| diverge | 開 | 19 | 7 |
| time | 關 | 15 | 5 |
| time | 開 | 1 | 0 |

- M3 補不到的角落：有 7 次嘗試的初始位置在那格，專家接手成功 3 次（從頭開始約 30 次 0 成功）。接手時藍杯只被推動 0.6～2.1 cm。

## 5. 同幀數對照組（D5）

目的：區分「r1r2r3ab 變好是因為 HG-DAgger 片段」還是「只是資料變多」。對照組加入的是一般 state machine 從頭開始的完整示範（原本 task cfg 範圍，seed 3500 起）。

- D5（`scripts/r3/d5_control_pipeline.sh`）：原本要收 32 集成功示範，但 `--num_demos` 其實是嘗試次數，只收到 18 集。r1r2r3ac 是 63,070 幀，比 r1r2r3ab 少 11.5%。
  - 結果 20/50（40%）。和 r1r2r3ab 逐集比較：只有 ab 成功 23 集、只有 ac 成功 2 集（p < 0.001）。
- D5b（`scripts/r3/d5b_control_pipeline.sh`）：再收 30 次嘗試（19 集）→ r1r2r3ac2 74,375 幀（比 r1r2r3ab 多 4.3%）→ cup-act-r1r2r3ac2。
  - 結果 19/50（38%）。和 r1r2r3ab 逐集比較：只有 ab 成功 22 集、只有 ac2 成功 0 集（p < 0.001）。和 r1r2 比較 p = 1.0。

只加一般示範時，幀數和成功率：

| 模型 | 幀數 | 成功 |
|---|---|---|
| r1r2 | 29,750 | 40% |
| r1r2r3a | 52,360 | 34% |
| r1r2r3ac | 63,070 | 40% |
| r1r2r3ac2 | 74,375 | 38% |
| r1r2r3ab（含 HG-DAgger 片段） | 71,280 | 82% |

## 5b. HG-DAgger 第 2 輪

- 新手 = cup-act-r1r2r3ab（82%）。閘門和專家設定和第 1 輪相同，attempt 從 2000 開始（seed 1000）。場景和測試題最近差 1.5 cm。
- 流程：`scripts/r3/it2_pipeline.sh`；旁記檔 `outputs/hgdagger/cup-stacking-r3b-hgdagger-it2.jsonl`。

| | 第 1 輪 | 第 2 輪 |
|---|---|---|
| 新手（考試成績） | r1r2r3a（34%） | r1r2r3ab（82%） |
| 嘗試次數 | 116 | 182 |
| 新手自己成功 | 47/113（42%） | 127/180（71%） |
| 介入率 | 58% | 29% |
| 專家接手成功 | 30/66（45%） | 30/53（57%） |
| 介入時夾爪關／開 | 46／20 | 15／38 |
| 介入原因 | diverge 50、time 16 | diverge 34、time 18、drop 1 |
| 收到的片段 | 30 段、18,920 幀 | 30 段、18,320 幀 |
| 訓練後的考試成績 | 82% | **92%** |

- 分區域（第 1 輪 → 第 2 輪）：藍杯 x < 8.85 是 11 → 12/16，最遠角落 2 → 4/4，粉杯 y < 6.43 是 7 → 12/13，其他 26 → 26/26。
- 逐集比較第 1 輪 vs 第 2 輪：6 對 1，p = 0.125（趨勢，但不顯著）。第 2 輪 vs 對照組 r1r2r3ac2：28 對 1，p < 0.001。
- 第 2 輪沒有做同幀數對照組。

## 6. 限制（請在報告中說明）

1. **專家是腳本（state machine），不是人**。閘門也是手調的規則，不是人判斷何時介入。所以這是「自動化的 HG-DAgger 變體」，不是原始的人類 HG-DAgger。
2. **只做了 2 輪迭代**（k = 2）。第 2 輪的進步（82% → 92%）在 50 集的考試裡還不顯著（p = 0.125），也沒有做第 2 輪的同幀數對照組。
3. **只評估 50 集**。r1r2 和 r1r2r3a 的差距在雜訊範圍內（p = 0.55）。
4. **GPU 上的 ACT rollout 不能逐位元重現**，同一個 checkpoint 再跑一次可能差幾集。每個模型也只訓練一次（一個訓練 seed）。
5. **資料量不同**：r1r2r3ab 比 r1r2r3a 多 36% 幀數，D5／D5b 對照組就是為了處理這點。對照組控制了幀數，但沒有控制「片段從中途開始」和「狀態分佈」這兩個差異；這兩點正是 HG-DAgger 方法本身的一部分。
6. **r3a 同時增加了覆蓋和資料量**（38 集，比最低需求 13 集多），所以 r1r2 → r1r2r3a 不是只改變覆蓋。
7. **專家本身有做不到的地方**：從頭開始時，最遠的藍杯角落成功率約 0。依照決策 A，沒有修改專家。
8. **r3b 片段的第一幀不是初始姿勢**，所以 store 的 Object Pose 覆蓋不能用來評估 r3b。
9. 閘門參數是在 seed 1000 的 20 集乾跑上確認的，沒有做敏感度分析。
10. 收集用的是 eval 檔（seed 1000）。物體範圍和測試分佈相同，但場景不重複。

## 7. 重現

- 收集：`scripts/hgdagger_collect.py`（M2/M5）、`scripts/r3/collect_r3a.py` + `scripts/r3/collect_r3a.sh`（M3）。
- 合併：`scripts/r3/merge_datasets.py`。
- 流程：`scripts/r3/m4_pipeline.sh`、`scripts/r3/m5_collect.sh`、`scripts/r3/m5_check.py`、`scripts/r3/m6_pipeline.sh`、`scripts/r3/d5_control_pipeline.sh`。
- 第 2 輪：`scripts/r3/it2_pipeline.sh`。
- 比較與圖：`scripts/r3/compare_rollouts.py`、`scripts/r3/make_r3_figures.py <對照 rollout> <第 2 輪 rollout>`。
- 這些腳本都在 `scripts/r3/`，說明和執行順序見 `scripts/r3/README.md`。
