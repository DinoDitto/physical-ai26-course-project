# scripts/r3：Cup Stacking 第三輪（r3a 覆蓋補齊 + r3b 自動閘門 HG-DAgger）

規格：`sdd.md`。結果：`my_notes/r3_hgdagger_results.md`。過程：`my_notes/實作與學習紀錄.md` 第 23～30 步。
主要的收集程式是 `scripts/hgdagger_collect.py`（不在這個資料夾）。

## 使用前注意

- 都在**專案根目錄**執行，例如 `scripts/r3/m4_pipeline.sh`。`.sh` 會自己 `cd` 到專案根目錄。
- `.sh` 裡寫死 `CUDA_VISIBLE_DEVICES=1`（原本那台機器的 GPU 0 是別人在用）。你的機器只有一張 GPU 的話，改成 `0`。
- dataset 的 repo_id 用 `$HF_USER`。部分流程寫死 `DinoDitto/...`，換帳號要改。
- `d5*_control_pipeline.sh` 和 `make_r3_figures.py` 裡寫死了原本那台機器的 rollout 檔名（`outputs/rollout/2026121x-xxxxxx.jsonl`），重跑時要換成你自己的。
- 長時間的流程（訓練約 1.5 小時、rollout 50 集約 30～40 分鐘）請在 `tmux` 裡跑。
- 有些腳本會把輸出寫到 `logs/`，如果你的專案沒有這個資料夾，先 `mkdir logs`。

## 依里程碑的執行順序

| 里程碑 | 腳本 | 做什麼 |
|---|---|---|
| M1 | `regress_sm.sh` | 修改 state machine 前後各收 5 集（seed 2000），確認逐幀相同（回歸測試） |
| M1 | `diag_takeover.py`、`diag_takeover.sh` | 專家從各種狀態接手的成功率診斷（S0 開／關、S1、S2、原流程） |
| M2 | `hgdagger_dryrun.sh` | `hgdagger_collect.py` 乾跑：只看閘門何時介入、專家能不能救回，不存 dataset |
| M2 | `hgdagger_record_smoke.sh` | 錄製測試：存 2 段，確認 dataset 格式 |
| M3 | `cup_cells.py` | 用每集第一幀算 4×4 每格有幾集（和 `store.py` 規則相同） |
| M3 | `collect_r3a.py`、`collect_r3a.sh`、`collect_r3a_b4.sh` | 執行時暫時縮小物體範圍收 state machine 示範（不改 task cfg）。**注意 `--num_demos` 是嘗試次數，不是成功集數** |
| M3 | `diag_region.sh` | 特定區域的 state machine 診斷（藍杯最遠角落） |
| M3～M6 | `merge_datasets.py` | 合併多個本機 dataset（每個來源各自的 root） |
| M4 | `m4_pipeline.sh` | 合併 r3a → r1r2r3a → ingest/verify → 訓練 → rollout → compare |
| M5 | `m5_collect.sh`、`m5_check.py` | HG-DAgger 第 1 輪收集（目標 30 段）＋驗收 |
| M5/M6 | `m5_m6_chain.sh` | 等 M4 完成後自動接 M5 → 驗收 → M6 |
| M6 | `m6_pipeline.sh` | 合併 r1r2r3ab → 訓練 → rollout → compare |
| D5 | `d5_control_pipeline.sh`、`d5b_control_pipeline.sh` | 同幀數對照組：加一般 state machine 示範，訓練、rollout |
| M7 | `compare_rollouts.py` | 逐集比較多個 rollout（同 seed → 同場景），分區域成功數，McNemar 檢定 |
| M7 | `make_r3_figures.py` | 產生 `my_notes/figures/r3/` 的圖（參數：對照組、第 2 輪的 rollout log） |
| — | `collect.sh` | 一般收資料（`generate.py` 的包裝），`regress_sm.sh` 會用到 |
| 第 2 輪 | `it2_pipeline.sh` | HG-DAgger 第 2 輪：新手 cup-act-r1r2r3ab → 收 30 段 → r1r2r3abb2 → 訓練 → rollout → 比較 |
| 報告 | `make_method_diagram.py` | 方法流程圖 `my_notes/figures/r3/method_flow.png` |
| 報告 | `film_report_videos.sh` | 用 `hgdagger_collect.py --dry_run --video_every 2` 拍影格（接手示範＋同場景三模型） |
| 報告 | `make_report_videos.py` | 影格 → `my_notes/videos/r3/*.mp4` 和關鍵影格圖（`--only takeover/keyframes/eval`） |

## 例子

```bash
# 逐集比較兩個 rollout
python3 scripts/r3/compare_rollouts.py outputs/rollout/A.jsonl outputs/rollout/B.jsonl

# 看某個 dataset 每格有幾集
.venv/bin/python scripts/r3/cup_cells.py datasets/DinoDitto/cup-stacking-r1r2r3a
```
