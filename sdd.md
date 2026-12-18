# SDD：Cup Stacking 第三輪資料（r3）— 自動閘門 HG-DAgger

> 規格驅動開發（Spec-Driven Development）文件。給 Claude Code CLI agent 照著實作，也給使用者審核。
> 撰寫：2026-12-19。狀態：**草稿，待使用者確認第 9 節的決策後開工**。
> 使用者寫的是「HA-DAgger」，本文件假設指的是 **HG-DAgger（Human-Gated DAgger, Kelly et al. 2019）**。

---

## 0. 給 agent 的開工須知（必讀）

1. 先讀 `CLAUDE.md`、`logs/session_handoff.md`、`my_notes/實作與學習紀錄.md` 第 16～20 步。
2. 以繁體中文回報。使用者是 Linux 初學者，回報時每個指令附上用途。
3. 機器規則（違反任何一條就停下來問）：
   - 只用 **GPU 1**：`export CUDA_VISIBLE_DEVICES=1`。開跑前 `nvidia-smi`、`who` 確認。
   - 只停自己啟動的程序。tmux 工作區 `proj` 是使用者的，不要碰。
   - 長時間工作一律用 `./run_bg.sh <名稱> <腳本>`，複雜指令先寫成腳本檔再丟進去。
   - Isaac Sim 一律 `--headless --enable_cameras`。
   - 大檔案放專案硬碟，不放 `/tmp`。
4. **不可修改**：`eval/`、`scripts/rollout.py`、`scripts/store.py`、`specs/`、原本的 dataset（r1、r2、r1r2）。
5. Git：在新分支 `hgdagger-r3` 上 commit，commit 身分已在 repo 設定好。**不要 push，等使用者同意。** 絕不 push 到 upstream。不 commit dataset、checkpoint、token。
6. 每完成第 7 節的一個里程碑，就在 `my_notes/實作與學習紀錄.md` 加一段，格式「我做的 / AI 協助 / 結果 / 我的理解（自己寫）」。**「我的理解」只放引導問題，不可代寫。**「我做的」只寫使用者實際做的事（例如「核准 sdd.md、要求 agent 實作」）。
7. 完成每個里程碑後更新 `CLAUDE.md` 的進度清單。

---

## 1. 背景與動機

| 版本 | 訓練資料 | rollout 成功率（eval 檔、seed 42、50 集） |
|---|---|---|
| cup-act-r1 | r1，23 集 | 5/50（10%） |
| cup-act-r1r2 | r1+r2，50 集 | 20/50（40%） |

`cup-act-r1r2` 的 compare 結果（`stores/cup-stacking-r1r2/figures/compare/`）顯示兩種失敗：

1. **覆蓋外的失敗（主要）**：藍杯 x < 8.85、粉杯 y < 6.43 的格子訓練資料是 0 集，落在這裡的 rollout 幾乎全失敗。這是「初始位置覆蓋」問題，多收 state machine 示範就能補。
2. **覆蓋內的失敗（次要）**：兩個杯子都在有資料的格子裡，仍有 6/19 失敗。這是 policy 中途走偏（compounding error）的問題，單純多收示範效果有限。**HG-DAgger 針對的就是這一種。**

所以 r3 分成兩部分：

- **r3a 覆蓋補齊**：用原本的 state machine，在 0 集的格子收示範。
- **r3b HG-DAgger**：讓 policy 自己跑，快失敗時由 state machine 接手，只保存接手那段。

分開收、分開訓練，報告裡才能分辨「補覆蓋」和「HG-DAgger」各自的貢獻。

## 2. 目標與非目標

**目標**
- G1：r3a 讓 `my_specs/cup_stacking/object_pose.ttl` 的 verify 達標（每格 ≥ 2 集），或至少補滿 compare 指出的 0 集格子。
- G2：實作自動閘門 HG-DAgger 收集腳本，收出 r3b。
- G3：在同一個 eval 設定下比較三個 policy，產出報告可用的表格與圖。
- G4：記錄 HG-DAgger 的標準指標：介入率、介入前步數、介入原因分佈。

**非目標**
- 不做 Cutlery、Toy Blocks。
- 不換模型架構。全部用 ACT，訓練超參數與 r1r2 相同（100k 步、chunk 100、seed 42）。
- 不做真人遙控介入（機器沒有圖形介面，teleop 無法使用）。

## 3. 方法：把 HG-DAgger 的「人」換成程式

原版 HG-DAgger：policy 執行，真人專家判斷「快出錯了」就接手，只把接手片段加入資料集。

本專案的對應：

| HG-DAgger 元件 | 本專案的實作 |
|---|---|
| 新手（novice） | 目前最好的 ACT checkpoint（第一輪迭代用 `outputs/train/cup-act-r1r2/checkpoints/last/pretrained_model`） |
| 專家（expert） | `CupStackingStateMachine`，加上「從當下狀態接手」的能力 |
| 閘門（gate，原本是人的判斷） | 程式規則，見 3.2 |
| 加入資料集的內容 | 只有接手後到成功為止的片段 |

報告中必須稱為「以自動閘門與腳本專家取代人類的 HG-DAgger 變體」，不可宣稱是原版 HG-DAgger。

### 3.1 任務進度階段（閘門與接手共用）

每一步根據模擬器狀態判斷目前在哪個階段：

| 階段 | 判斷條件（數值由 agent 校正，見 M1） |
|---|---|
| S0 接近 | 尚未夾住藍杯 |
| S1 已夾住 | 藍杯離桌面高度 > `LIFTED_DZ`（建議 0.03 m），且夾爪指令為關閉，且夾爪末端到藍杯距離 < `GRASP_DIST` |
| S2 對準 | S1 成立，且藍杯與粉杯的水平距離 < 0.03 m |
| S3 成功 | `CupStackingStateMachine.success_mask()` 為真 |

杯子初始高度可在 reset 後第一步讀取，當作桌面基準。

### 3.2 閘門規則（何時接手）

每一步 policy 動作執行後檢查，任一條件成立就觸發接手，並記錄原因代碼：

| 代碼 | 條件 | 理由 |
|---|---|---|
| `stall` | 停在同一個進度階段超過該階段的時間預算。預算 = state machine 對應階段步數總和 × `STALL_FACTOR`（建議 2.0） | policy 卡住或繞圈 |
| `drop` | 曾到達 S1，之後藍杯離開夾爪且不在粉杯上方 | 夾到又掉 |
| `diverge` | 夾爪末端在 S0 時離藍杯越來越遠，連續 `DIVERGE_STEPS`（建議 60）步距離增加且已大於 0.15 m | 明顯走錯方向 |
| `time` | 剩餘步數 < 專家完成剩餘工作需要的步數 + 安全餘量 60 步 | 確保專家來得及完成 |

以下情況**不接手，直接放棄這一集**（記錄為 `abort`，不存資料）：

- 粉杯被推動超過 0.03 m，或任一杯子傾倒（傾角 > 30°）或掉下桌面。
- 原因：場景已偏離 eval 分佈，專家示範的價值低。

閘門參數全部放在腳本開頭的常數或命令列參數，方便調整。

### 3.3 專家接手（state machine 從中途開始）

在 `CupStackingStateMachine` 新增方法，**不改原有方法的行為**（原本的收資料流程必須完全不受影響）：

```python
def takeover(self, env, stage: str) -> None:
    """從目前的模擬器狀態接手，依進度階段選擇起始 phase。"""
```

起始 phase 對應：

| 接手時的階段 | 起始 phase | 補充 |
|---|---|---|
| S0，夾爪開著 | phase 0（移到藍杯上方） | `_initial_ee_pos_w` 設成目前夾爪位置，內插從這裡開始 |
| S0，夾爪關著（沒夾到東西） | 新增 recovery phase：張開夾爪並上抬 0.05 m，約 40 步，之後進 phase 0 | 避免夾著空氣撞杯子 |
| S1 | phase 4（移到粉杯上方） | phase 4 從目前位置出發，可能需要像 phase 0 一樣加內插，避免動作跳太大 |
| S2 | phase 5（下放並放開） | |

注意事項：
- state machine 用步數切換 phase，從中途開始時 `_step_count` 歸零，`_event` 設成起始 phase。
- 若某些 phase 依賴前一個 phase 寫入的狀態（例如 `_gripper_down_yaw_w`），接手時要正確初始化。agent 必須讀完整個 `cup_stacking.py`（含 `_joint_position_franka_action`、`_gripper_down_quat_w`）再實作。
- `_clamp_delta` 已限制每步最大移動量，接手瞬間不會暴衝，但要在 M1 用診斷確認。

### 3.4 錄製

- 新腳本 `scripts/hgdagger_collect.py`，以 `scripts/rollout.py`（policy 載入與推論）和 `scripts/datagen/generate.py`（recorder 設定）為範本組合而成。**複製需要的程式碼，不要 import 或修改 rollout.py。**
- 環境：先試用 `eval/cup_stacking_eval.py`（初始分佈和燈光最接近考試）。若它的 recorder 或 `object_position` 欄位無法使用，改用 `HCIS-CupStacking-SingleArm-v0`（收資料用的 task cfg），並在紀錄中寫明。
- **seed 不可用 42**。42 是我們固定的考試 seed，用它收資料等於拿考題練習，before/after 比較就不公平。預設 seed 1000 起。agent 要確認 eval 檔開頭的 `configure_seed(42)` 不會蓋掉 `env_cfg.seed`，若會，必須找出讓初始位置序列和 seed 42 不同的方法，並用實際的初始位置比對驗證。
- 動作空間：兩支腳本都呼叫 `env_cfg.use_joint_position_actions()`（`use_teleop_device` 只是它的別名），state machine 和 ACT 都輸出 8 維（7 關節 + 夾爪），可以直接互換。
- **只保存接手片段**：policy 執行的部分不寫入 dataset。實作方式由 agent 研究 `packages/simulator/src/simulator/utils/lerobot_recorder.py` 和 leisaac 的 recorder 決定，建議在接手當下清空該 env 的 episode buffer，或接手前不呼叫 record。
- 只匯出成功的片段（`EXPORT_SUCCEEDED_ONLY`）。
- 片段少於 `MIN_SEGMENT_STEPS`（建議 60）步的丟棄。
- `num_envs=1`，先求正確再求快。
- 輸出 dataset：`datasets/DinoDitto/cup-stacking-r3b-hgdagger-it1`（第 k 輪迭代用 `-itk`）。

### 3.5 旁記檔（sidecar）

`store.py ingest` 用每集**第一幀**的 `object_position` 當作初始位置。接手片段的第一幀是接手當下的位置，藍杯可能已被移動，所以 r3b 的 verify 熱度圖代表的是「接手位置」，不是「考試初始位置」。

因此每一集另外寫一行 JSON 到 `outputs/hgdagger/<dataset名稱>.jsonl`：

```json
{"attempt": 12, "seed": 1000, "initial_object_position": {"blue_cup": [x,y,z], "pink_cup": [x,y,z]},
 "gated": true, "gate_reason": "stall", "stage_at_gate": "S0", "policy_steps": 412,
 "expert_steps": 380, "outcome": "success", "saved_episode_index": 7}
```

沒觸發閘門而 policy 自己成功的集數也要記錄（`gated: false`），這是計算介入率的分母。

## 4. r3a：覆蓋補齊（state machine 示範）

1. 從 `stores/cup-stacking-r1r2` 的 verify 結果列出所有 < 2 集的格子。
2. 用 `logs/collect.sh` 收資料，不改 task cfg 的預設範圍。收完後只挑初始位置落在目標格子的集數。
   - 若命中率太低（目標格面積小），改為暫時縮小 task cfg 的範圍到目標區，收完**還原**，並在紀錄中寫明改了什麼、何時還原。優先用命令列或額外 cfg 覆寫，避免改到已 commit 的檔案。
3. 目標：補到每個不足的格子 ≥ 2 集，總數至少 13 集（compare 的建議）。
4. 輸出：`datasets/DinoDitto/cup-stacking-r3a`。ingest 到 `stores/cup-stacking-r3a`，再合併 r1r2+r3a 後 verify。

## 5. 實驗設計

三個 policy，訓練設定全部相同（ACT、100k 步、chunk 100、seed 42），只差資料：

| 名稱 | 訓練資料 | 回答的問題 |
|---|---|---|
| `cup-act-r1r2`（已有） | r1+r2 | 基準 |
| `cup-act-r1r2r3a` | r1+r2+r3a | 補覆蓋的效果 |
| `cup-act-r1r2r3ab` | r1+r2+r3a+r3b | HG-DAgger 的額外效果 |

公平性：r3b 片段比完整示範短。報告裡要同時列出「集數」和「幀數」，避免讀者誤以為 HG-DAgger 用的資料比較少或比較多。若時間允許，加一組對照：r1r2r3a 再加上與 r3b **幀數相近**的 state machine 完整示範，確認進步不只是因為資料變多。

評估：每個 policy 都用 `eval/cup_stacking_eval.py`、`--seed=42`、`--eval_rounds=50`，跑法照 `logs/rollout_cup_act_r1r2.sh`。再用 `store.py compare` 對照覆蓋。

HG-DAgger 的迭代：第 1 輪新手是 `cup-act-r1r2`。若時間允許，第 2 輪用 `cup-act-r1r2r3ab` 當新手再收一次（`-it2`），觀察介入率是否下降。**建議第 1 輪的新手改用 `cup-act-r1r2r3a`**（見第 9 節決策 D2），這樣 HG-DAgger 修的是覆蓋問題解決之後剩下的錯誤。

## 6. 指標

| 指標 | 定義 |
|---|---|
| rollout 成功率 | eval 檔 50 集的成功數 / 50 |
| 覆蓋內 / 覆蓋外成功率 | compare 的分組 |
| 介入率 | 觸發閘門的集數 / 未 abort 的集數 |
| 介入前平均步數 | policy 執行多少步才被接手，越大代表 policy 越穩 |
| 專家接手成功率 | 接手後成功的集數 / 觸發閘門的集數，太低代表接手邏輯有問題 |
| 介入原因分佈 | 各代碼的次數，判斷 policy 主要錯在哪個階段 |

## 7. 里程碑與驗收條件

每個里程碑完成後：寫學習紀錄、更新 CLAUDE.md、向使用者簡短回報，再進下一個。

**M0 環境確認（約 10 分鐘）**
- `nvidia-smi`、`who` 確認 GPU 1 可用。開分支 `hgdagger-r3`。
- 驗收：回報 GPU 使用狀況。

**M1 專家接手功能 + 診斷（約半天）**
- 實作 3.3 的 `takeover()`，寫診斷腳本 `logs/diag_takeover.py`：
  在收資料環境中讓 state machine 正常跑到某個時間點，再把手臂隨機擾動（例如隨機關節偏移、或在 phase 1 中途突然張開夾爪），然後呼叫 `takeover()`，看能否完成任務。
- 測試四種接手情境（S0 夾爪開、S0 夾爪關、S1、S2），各至少 10 次。
- 驗收：
  - ~~每種情境接手成功率 ≥ 80%。~~ **2026-12-19 使用者核准放寬**：改為「接手成功率不明顯低於原本流程的成功率」。理由：診斷顯示不擾動的原本流程只有 7/10（r1、r2 收資料約 50%），失敗多半是專家本身抓杯或放杯失敗，不是接手邏輯；改善專家會讓 r3a/r3b 的示範品質與 r1/r2 不同，混淆第 5 節的比較。只保存成功片段，所以專家不穩只增加收集時間。若之後 rollout 顯示 policy 主要失敗在放杯，再把修專家當成獨立的一輪（r4）。
  - 原本的 `generate.py` 收 5 集，成功率和行為與修改前一致（確認沒破壞原流程）。
  - 抽幾集用 `ffmpeg` 擷取影格檢查動作是否自然。

**M2 閘門 + 收集腳本（約半天）**
- 實作 3.2、3.4、3.5。先做「乾跑模式」`--dry_run`：不錄製，只印出每集的閘門紀錄。
- 用 `cup-act-r1r2` 乾跑 20 集。
- 驗收：
  - 每集都有旁記紀錄，原因代碼合理（人工抽查 5 集影格）。
  - 專家接手成功率不明顯低於原本流程（M1 對照組 70%、歷史約 50%）；明顯更低才回 M1 調整。（2026-12-19 依 M1 放寬）
  - 回報介入率與原因分佈，讓使用者確認閘門門檻是否合理，**再開始正式錄製**。

**M3 r3a 覆蓋補齊（收資料約 2～4 小時，可和 M1/M2 並行，但 GPU 1 一次只跑一個 Isaac Sim）**
- 依第 4 節執行。
- 驗收：r1r2+r3a 合併後 verify，原本 0 集的格子都 ≥ 2 集。

**M4 訓練 cup-act-r1r2r3a + rollout（約 2 小時）**
- 用 `lerobot-edit-dataset --operation.type merge` 合併，訓練、rollout、compare。
- 驗收：產出成功率與 compare 圖。

**M5 r3b HG-DAgger 正式收集（約 3～5 小時）**
- 新手依決策 D2。目標約 30 個成功的接手片段（決策 D3）。
- 驗收：dataset 能用 `LeRobotDataset` 載入、欄位與 r1r2 相同（state 9 維、action 8 維、兩個相機 480×640、60 fps），旁記檔集數吻合。

**M6 訓練 cup-act-r1r2r3ab + rollout（約 2 小時）**
- 驗收：產出三個 policy 的比較表（第 5、6 節的所有指標）。

**M7 整理報告素材**
- `my_notes/r3_hgdagger_results.md`：三方比較表、介入原因分佈、compare 圖路徑、逐集比較（哪些集從失敗變成功）。
- 圖：成功率長條圖、介入原因長條圖。
- 誠實列出限制：專家是腳本不是人、閘門是手調規則、只跑了 k 輪迭代、只評估 50 集。

**M8 上傳（需使用者同意）**
- r3a、r3b dataset 上傳 HF Hub（公開，與之前一致）。checkpoint 是否上傳問使用者。

## 8. 風險與對策

| 風險 | 對策 |
|---|---|
| state machine 從任意姿勢接手失敗率高 | M1 先驗證。失敗多的情境改成「先回到安全高度再重新開始 phase 0」 |
| 閘門太敏感，幾乎每集一開始就接手，r3b 退化成普通示範 | M2 回報介入前平均步數；若過短，放寬門檻 |
| 閘門太遲鈍，接手時已無法挽回 | 看專家接手成功率與 `abort` 比例，調早 |
| 片段從中途開始，ACT 推論時遇到「從頭開始」的狀態分佈變少 | r3b 只是附加資料，r1r2r3a 的完整示範仍佔多數；回報幀數比例 |
| 接手片段的 `object_position` 第一幀不是初始位置，verify 被誤讀 | 第 3.5 節的旁記檔；報告中說明 r3b 不參與 Object Pose 覆蓋判定 |
| 用 eval 檔收資料等於偷看考題 | 不用 seed 42，並驗證初始位置序列不同；最終評估只用 seed 42 |
| GPU 1 被其他人佔用 | 開跑前檢查；被佔用就等待並回報，不搶 GPU 0 |
| 修改 state machine 影響原本流程 | 只新增方法；M1 用原流程收 5 集回歸測試 |

## 9. 待使用者決定（開工前確認，括號內為預設值）

- **D1 是否同時做 r3a 與 r3b**（是）。只做 r3b 會讓 HG-DAgger 去修覆蓋問題，效果難以解讀。
- **D2 HG-DAgger 第一輪的新手**（`cup-act-r1r2r3a`，也就是先完成 M3、M4 再做 M5）。選 `cup-act-r1r2` 可以早點開始，但會有大量介入發生在 0 集格子。
- **D3 r3b 目標片段數**（30 個成功片段；第 2 輪迭代視時間決定）。
- **D4 收集環境**（先試 eval 檔，換 seed；不行再用 task cfg）。
- **D5 是否做「同幀數對照組」**（時間允許才做）。

## 10. 預估總時程

開發約 1～1.5 天（M1、M2），收資料與訓練約 12～16 小時 GPU 時間（可放隔夜在 tmux 跑）。
