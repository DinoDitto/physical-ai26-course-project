# 報告素材清單（圖片與影片）

> AI 整理的素材清單：每個檔案是什麼、建議放在報告哪一段、要注意什麼。圖片和影片的**解讀與結論請自己寫**。
> 數據表格：`my_notes/r3_hgdagger_results.md`。過程：`my_notes/實作與學習紀錄.md` 第 23～34 步。

## 建議的報告順序與對應素材

| 報告段落 | 素材 |
|---|---|
| 1. 問題：r1r2 的 policy 哪裡失敗 | `coverage/r1r2__blue_cup.png`、`coverage/r1r2__pink_cup.png` |
| 2. 第一個嘗試：補覆蓋（r3a）為什麼沒用 | `coverage/r1r2r3a__*.png`、`success_by_region.png`（橘色） |
| 3. 方法：自動閘門 HG-DAgger | `method_flow.png`、`takeover_keyframes_1008.png`、影片 `takeover_attempt1008.mp4` |
| 4. 收集過程 | `gate_takeovers.png`、`attempt_outcomes.png`、`rounds_comparison.png` |
| 5. 結果與對照組 | `success_by_region.png`、`coverage/*.png`、`same_scene_eval33_final.png`、影片 `same_scene_eval33_3models.mp4` |
| 6. 限制 | 影片 `takeover_attempt1001/1002/1015.mp4`（專家也會失敗） |

## 圖片（`my_notes/figures/r3/`）

| 檔案 | 內容 | 注意 |
|---|---|---|
| `method_flow.png` | 方法流程圖：新手 → 閘門 → 專家接手 → 只存接手後片段 → 重新訓練 → 評估 → 下一輪 | — |
| `success_by_region.png` | **主要結果**：5 個模型在同一組 50 題的成功率，分 4 個區域 | 每個模型只訓練一次、考一次 |
| `rounds_comparison.png` | 第 1 輪和第 2 輪收集時，每次嘗試的結果比例 | — |
| `gate_takeovers.png` | 第 1 輪：66 次介入，依閘門原因和夾爪狀態分，專家成功幾次 | 只有第 1 輪 |
| `attempt_outcomes.png` | 第 1 輪：116 次嘗試的結果 | 和 `rounds_comparison.png` 有重複，二選一 |
| `takeover_keyframes_1008.png` | 接手過程 7 格：新手 3 格 → 閘門觸發 → 專家 3 格（成功疊好） | 前方相機，放大手臂和杯子的區域 |
| `takeover_keyframes_1001/1002/1015.png` | 同上，但專家最後失敗（杯子倒） | 可以當「專家也有極限」的例子 |
| `same_scene_eval33_final.png` | **前後對比**：同一題（第 33 題，藍杯在最遠角落）三個模型的最後畫面：r1r2 失敗、第 1 輪失敗、第 2 輪成功 | 這題第 1 輪也失敗，是第 2 輪才學會的例子 |
| `same_scene_eval29_final.png` | 同上，第 29 題 | 同上 |
| `loss_curves.png` | 6 個模型的 ACT 訓練 loss 曲線（左：全程對數刻度；右：後 50k 步放大），圖例附 rollout 成功率 | 作業 §6.4 要求的 training loss 曲線。loss 最低的 r1 成功率最差（10%），loss 最高的第 2 輪最好（92%）：loss 不能代表成功率。d5（r1r2r3ac）沒畫，只畫報告用到的對照組 d5b |
| `coverage/<模型>__blue_cup.png`、`__pink_cup.png` | `store.py compare` 的熱度圖：左邊是資料每格幾集，右邊是測試每格成功率 | r1r2r3ab、r1r2r3abb2 的左圖用的是 r1r2r3a 的 store（r3b 片段第一幀不是初始位置，不能算覆蓋） |

## 影片（`my_notes/videos/r3/`，30 fps，約即時速度）

| 檔案 | 長度 | 內容 |
|---|---|---|
| `takeover_attempt1008.mp4` | 20 秒 | **接手示範（成功）**：新手 cup-act-r1r2r3a 執行 → 第 317 步閘門判斷 diverge（越走越遠）→ 停 2 秒 → 專家 state machine 接手、疊好。左邊前方相機，右邊手腕相機 |
| `takeover_attempt1001/1002/1015.mp4` | 約 21 秒 | 接手示範（專家失敗，藍杯倒） |
| `same_scene_eval33_3models.mp4` | 22 秒 | **同一個測試場景三個模型並排**（第 33 題）：r1r2、第 1 輪 r1r2r3ab、第 2 輪 r1r2r3abb2，都不接手。結束時標示成功或失敗 |
| `same_scene_eval29_3models.mp4` | 22 秒 | 同上，第 29 題 |

## 影片是怎麼拍的（報告的方法或附錄可以寫）

- `rollout.py` 不能存影片，而且規定不能修改，所以用 `scripts/hgdagger_collect.py` 的 `--dry_run`（不存 dataset）加 `--video_every 2`（每 2 步存一張影格）重新執行一次，再用 `scripts/r3/make_report_videos.py` 合成。
- 接手示範用第 1 輪的場景（seed 1000）。三模型比較用 eval 的第 29、33 題（seed 42），用 `--allow_eval_seed_for_video`：**只拍影片，不存任何資料**。已確認拍攝場景的杯子位置和 rollout log 完全相同。
- GPU 上的 ACT 不能逐位元重現，所以重拍的結果可能和原本不同：
  - 接手示範：第 1 輪收集時這 4 個 attempt 專家都成功，但這次重拍只有 1008 成功。
  - 三模型比較：結果和 rollout log 一致（r1r2、r1r2r3ab 失敗，r1r2r3abb2 成功）。
- 在不接手的情況下，閘門「會」在什麼時候觸發（只記錄，不接手）：

| 模型 | 第 29 題 | 第 33 題 |
|---|---|---|
| r1r2 | 第 301 步 diverge | 第 303 步 diverge |
| r1r2r3ab | 第 516 步 time | 第 506 步 time |
| r1r2r3abb2 | 不會觸發（自己成功） | 不會觸發（自己成功） |

## 作業 §6.4 要求、但還沒準備好的項目（2026-12-20 盤點）

| 作業要求 | 現況 |
|---|---|
| Training loss 曲線 | 已補：`loss_curves.png`（`scripts/r3/plot_loss_curves.py` 從訓練 log 畫出） |
| Resources：最佳 checkpoint 的連結 | 已上傳（2026-12-20，公開）：https://huggingface.co/DinoDitto/cup-act-r1r2r3abb2（第 100000 步） |
| Data Collection：各收集方法的集數比例 | 數字在 `r3_hgdagger_results.md`，報告要整理成「state machine 完整示範 vs HG-DAgger 接手片段」的比例 |
| Work Distribution（分工與百分比） | 需要和組員討論 |
| Discussion（心得、挑戰、教訓） | 需要使用者自己寫，可參考學習紀錄的「我的理解」 |

## 重新產生

```bash
.venv/bin/python scripts/r3/plot_loss_curves.py                  # 訓練 loss 曲線（幾秒）
scripts/r3/film_report_videos.sh                                 # 拍影格（約 15 分鐘，GPU）
.venv/bin/python scripts/r3/make_report_videos.py                # 合成影片和關鍵影格圖（約 15 分鐘）
.venv/bin/python scripts/r3/make_report_videos.py --only keyframes   # 只重做關鍵影格圖
.venv/bin/python scripts/r3/make_r3_figures.py outputs/rollout/20261219-163917.jsonl outputs/rollout/20261219-212213.jsonl
.venv/bin/python scripts/r3/make_method_diagram.py
```
