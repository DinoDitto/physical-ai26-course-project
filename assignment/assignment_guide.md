# Course Project：Robot Learning from Evaluation Feedback — 作業整理

> 原始文件：[Course_Project_Robot_Learning_from_Evaluation_Feedback.pdf](Course_Project_Robot_Learning_from_Evaluation_Feedback.pdf)
> 課程：Physical AI, TAICA（NYCU HCIS Lab, Fall 2026）

---

## 1. 一句話說明

在 **NVIDIA Isaac Sim** 模擬的教室裡，讓 **Franka 機械手臂**用**模仿學習（Imitation Learning）**學會一個 pick-and-place 任務。
重點**不只是訓練出模型**，而是透過「**資料覆蓋驗證 + 評估失敗分析**」找出資料哪裡不足，補資料再訓練，形成迭代改善的循環。

```
任務設定 → 定義覆蓋需求(spec) → 收資料 → 驗證資料 → 訓練 policy
   ↑                                                      ↓
   └──── 覆蓋不足？補資料 ←── 驗證/比對 ←── Rollout 評估 ←┘
```

評分看重的是：**能不能用證據說明「哪裡失敗、為什麼、怎麼改善」**，並提供 **before / after 比較**，而不只是最後的成功率。

---

## 2. 專案層級

| 層級 | 是否必做 | 內容 |
|---|---|---|
| **Entry Level** | ✅ 必做 | 從 3 個預設任務選 1 個，完成收資料 → 訓練 → 評估 → 資料驗證 → 迭代 |
| **Advanced Level** | ⭕ 選做（依學校公告） | 自訂任務、環境、成功條件、評估指標；擴充 ontology 驗證工具；需附重現性 checklist |

> Advanced 必須先完成 Entry Level，且全部在模擬中進行。

### Entry Level 可以調整的部分
- **Training Data**：收集方法、環境設定、資料量
- **Policy Design & Deployment**：模型架構、訓練設定、rollout 參數

### Entry Level 要求
1. 選一個預設任務（依學校公告）
   - 本組目前三個任務都先收資料、跑流程；PDF 要求報告與 leaderboard **以一個任務為主**，公告後集中資源
2. 設定環境並收集示範資料
3. 用提供的工具訓練並評估 policy
4. 用**至少一個**泛化軸（generalization axis）驗證資料集，並在報告說明需求怎麼選的

---

## 3. 三個預設任務

| | Cup Stacking | Cutlery Arrangement | Toy Blocks Collection |
|---|---|---|---|
| Task ID | `HCIS-CupStacking-SingleArm-v0` | `HCIS-CutleryArrangement-SingleArm-v0` | `HCIS-ToyBlocksCollection-SingleArm-v0` |
| 物件 | blue_cup, pink_cup | plate, fork, knife | green/blue/red_block, storage_box |
| 目標 | 藍杯疊到粉杯上 | 叉子放盤子左、刀子放右 | 三個積木放進收納盒 |
| 成功條件 | 藍杯在粉杯 x/y ±2 cm 內，且高 8–10 cm | 叉/刀各在距盤心 12 cm、10×10 cm 方格內；叉在左（小 x）刀在右 | 每個積木在盒子範圍內（每邊縮 1 cm）、離盒底 0–11 cm |
| Rollout 時長 | 20 s | 40 s | 60 s |
| Eval 檔 | `eval/cup_stacking_eval.py` | `eval/cutlery_arrangement_eval.py` | `eval/toy_blocks_collection_eval.py` |

每次 reset 會隨機化：**物體位置**（幾公分）、**燈光強度與色溫**、**task text 用名稱或顏色指稱物體**。物體旋轉與顏色不變。

---

## 4. 資料驗證的三個軸（STAR-Gen taxonomy）

| Spec 檔 | 軸 | 檢查的因子 |
|---|---|---|
| `object_pose.ttl` | Object Poses (VB-POSE) | 物體初始位置（把桌面切成網格，數每格有幾集） |
| `image_augmentation.ttl` | Image Augmentations (V-AUG) | 燈光（強度、色溫） |
| `object_property.ttl` | Object Properties (S-PROP) | task text 用顏色指稱物體 |

驗證用到的知識表示工具：**Ontology / OWL / RDF (Turtle) / SHACL / SPARQL**。

> ⚠️ Coverage 是**診斷**不是**證明**：沒覆蓋的區域代表可能有資料缺口；全覆蓋也不保證 policy 會成功。

---

## 5. 分步驟執行流程

### Step 0：確認硬體與帳號 ⚠️

本機（Windows）大概無法直接跑，需求如下：
- **Linux x86_64，Ubuntu 22.04+**
- **NVIDIA RTX GPU ≥ 16 GB VRAM**，需有 RT cores（A100/H100/V100 只能訓練，不能收資料/rollout）
- Driver：PDF 寫 ≥ 570；但 repo 較新的 `docs/getting_started.md` 要求 **580.x 且 ≥ 580.65.06，不要用 570.x / 595.x**（以 repo 為準）
- RTX 50 系列（如 5090，sm_120）：`.venv` 的 torch 必須是 **cu128** 版（PyPI 預設 cu126 不支援），本組已在 `pyproject.toml` 修正
- 約 40 GB 硬碟、有桌面環境（Isaac Sim 視窗）
- Python 3.11 + `uv`、Git、ffmpeg、cmake/gcc/make

**選項：**
- 使用課程提供的 **GlowsAI** GPU 雲端機器（[設定教學](https://docs.google.com/presentation/d/1xPHm3gNNvLbX7aOWnY_xW5dfVLEa9XiBuskMbRsgxI8/edit?usp=sharing)）
- 或自備 Linux + RTX 機器

**帳號：**
- [ ] Hugging Face 帳號 + access token
- [ ] Weights & Biases 帳號

---

### Step 1：Fork & Clone repo（§4.3）

> 🚫 **絕對不要 push 到課程 repo**（`HCIS-lab/physical-ai26-course-project`），只 push 到自己的 fork（`origin`）。

1. 組內一人 fork 課程 repo，其他組員加為 collaborator
2. 每個人 clone **fork**：

```bash
git clone https://github.com/<github-user>/physical-ai26-course-project
cd physical-ai26-course-project
git remote add upstream https://github.com/HCIS-lab/physical-ai26-course-project
git remote -v
```

同步課程更新：
```bash
git fetch upstream
git merge upstream/main
git push origin main
```

`datasets/`、`checkpoints/`、`outputs/` 不進 Git，改用 Hugging Face Hub 分享。

---

### Step 2：安裝環境（§4.4）

有**兩個獨立環境**：

| 環境 | 用途 | 指令 |
|---|---|---|
| General（`.venv`） | 訓練、資料驗證 | `make install-gen` → `make launch-gen` |
| Simulator（`.venv-sim`） | 收資料、rollout | `make install-sim`（~20 GB）→ `make launch-sim` |

```bash
conda deactivate          # 若有 conda 環境先關掉
make install-gen
make launch-gen           # prompt 應只顯示 (general)
hf auth login
wandb login
export HF_USER=<your-huggingface-username>   # 每個新 terminal 都要設

make install-sim
make launch-sim           # prompt 顯示 (simulator)
```

替代方案：Isaac Lab container
```bash
make launch-isaaclab                 # 本機
make launch-isaaclab-glowsai-4090    # RTX 4090
make launch-isaaclab-glowsai-l40s    # L40S
```

- 第一次啟動 Isaac Sim 會編譯 shader，要等幾分鐘
- `make test` 確認 Python 環境正常

---

### Step 3：選任務、讀程式碼

| 路徑 | 內容 |
|---|---|
| `packages/simulator/src/simulator/tasks/<task>/<task>_env_cfg.py` | 場景、物件、隨機化、成功條件 |
| `packages/simulator/src/simulator/tasks/template/single_arm_franka_cfg.py` | 共用的機器人、相機、action 設定 |
| `packages/simulator/src/simulator/datagen/state_machine/<task>.py` | 該任務的 scripted state machine |
| `specs/<task>/` | 各軸 spec 範本 |
| `eval/` | 評估檔（rollout 永遠用這裡的設定） |
| `queries/` | SPARQL 範例 |
| `docs/` | 詳細說明（`object_pose.md`、`lerobot_training.md`、`rollout.md` …） |

---

### Step 4：收集示範資料（§5.4，**simulator shell**）

**方法 A：State machine（自動）**
```bash
python scripts/datagen/generate.py \
    --task <task_id> \
    --num_demos 50 \
    --device cuda --enable_cameras --headless \
    --record --use_lerobot_recorder \
    --lerobot_dataset_repo_id $HF_USER/<repo_name>
```
- `--num_demos` 是嘗試次數，只有成功的會存
- `--resume` 追加到既有 dataset；`--seed` 設隨機種子

**方法 B：鍵盤遙控**
```bash
python scripts/teleop.py \
    --task <task_id> --teleop_device keyboard \
    --device cuda --enable_cameras \
    --record --use_lerobot_recorder \
    --lerobot_dataset_repo_id $HF_USER/<repo_name> \
    --num_demos 20
```

| 鍵 | 動作 |
|---|---|
| B | 開始控制（開始錄） |
| W/S, A/D, K/J | 前(+y)/後(−y)、左(−x)/右(+x)、上(+z)/下(−z) |
| H/L, U/I, E/Q | Pitch, Roll, Yaw |

> ⚠️ 上表依 PDF。repo 的 `docs/data_collection.md` 寫 J/K 上下、H/L Roll、U/I Pitch，與 PDF 不一致；實際以程式啟動時印出的按鍵表為準。
| C / M | 開 / 關夾爪 |
| N | 存檔並 reset（只在真的成功時按） |
| R | 丟棄並 reset |

**可以調整來控制資料分布（§5.4.3）：**
- state machine 常數（`datagen/state_machine/<task>.py` 開頭）
- 物體隨機範圍、起始位置
- `randomize_light_conditions` 的 `intensity_range`、`color_temperature_range`
- `reference_weights`（task text 用顏色指稱的比例）

> ⚠️ 一定要加 `--use_lerobot_recorder`，否則只會存 HDF5，不能訓練也不能驗證。
> ⚠️ 用 Ctrl+C 停止，**不要 `kill -9`**，否則 dataset 會壞掉。
> ⚠️ 資料夾已存在會直接 `FileExistsError` 停止；要追加資料一定要加 `--resume`。

**Recorder 行為（§5.4.4）：**
- 每個 `env.step()` 錄一幀，**60 fps**；每次 reset 後**前 5 步不錄**
- 成功的 episode 在下次 reset 時存檔，失敗的丟掉
- 額外欄位：`object_position.<name>`（固定物件 plate、storage_box 沒有）、`lighting.rect_light`（強度、色溫）、`object_color.<name>`、`task_index`

> 📝 §5.4.3：對收集方式做的**任何調整**（state machine 常數、隨機範圍、燈光、reference_weights）都要寫進報告的 data-collection design。

**檢查資料（§5.4.5）：**
1. 用 [LeRobot Dataset Visualizer](https://huggingface.co/spaces/lerobot/visualize_dataset) 看第一幀/最後一幀、兩個相機、state 曲線
2. Python 載入看數字：
```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("<HF_USER>/<repo_name>", root="datasets/<HF_USER>/<repo_name>")
print(ds.num_episodes, ds.num_frames, ds.fps)
print(list(ds.features))
```
3. 上傳 HF（下載用 `hf download <id> --repo-type dataset --local-dir ...`，加 `--revision <commit>` 指定版本）：
```bash
hf upload $HF_USER/<repo_name> datasets/$HF_USER/<repo_name> --repo-type dataset
```

---

### Step 5：資料驗證（§5.5，**general shell**）⭐

```bash
# 1. 匯入 dataset
uv run python scripts/store.py ingest --dataset datasets/$HF_USER/<repo_name>

# 2. 複製 spec 並把 "TODO" 換成你的需求
mkdir -p my_specs && cp specs/<task>/object_pose.ttl my_specs/
#    數字不加引號、文字保留引號；object_property.ttl 的名稱/顏色詞不要改

# 3. 驗證
uv run python scripts/store.py verify --store stores/<repo_name> \
    --spec my_specs/object_pose.ttl

# 4. 摘要
uv run python scripts/store.py explore --store stores/<repo_name>

# 5. SPARQL 查詢（例：哪些格子資料不夠）
uv run python scripts/store.py query --store stores/<repo_name> \
    --query-file queries/uncovered_cells.rq
```

> ⚠️ 收了新資料後重跑 `ingest`，會**清掉之前的驗證結果**，要重新 verify / compare。

報告輸出的意義：
- **ERROR**：檢查跑不起來（例如還有 TODO）
- **VIOLATION**：需求未達成（例如某格集數不足）
- **WARNING**：允許但要注意（例如某集在需求範圍外）
- **RESULT: coverage spec met**：全部通過
- 結束碼：全部通過 = 0，否則 = 1；`--strict` 連 WARNING 也算失敗；`--json <file>` 輸出完整結果；`--no-figures` 不畫圖
- 報告每種最多印 10 行，完整結果在 `stores/<repo_name>/findings/`

> 建議先做 **Object Poses** 軸（最直觀）。spec 的區域範圍、網格數、每格最少集數要依任務、評估條件、收集預算自行決定，**報告要說明理由**。

---

### Step 6：訓練 Policy（§5.6，**general shell**）

```bash
lerobot-train \
  --dataset.repo_id=$HF_USER/<repo_name> \
  --dataset.root=datasets/$HF_USER/<repo_name> \
  --policy.type=act \
  --policy.device=cuda \
  --policy.repo_id=$HF_USER/<policy_name> \
  --output_dir=outputs/train/<job_name> \
  --job_name=<job_name> \
  --wandb.enable=true
```

- `--policy.type`：建議 `diffusion`、`act`、`groot`；另有 `smolvla`、`xvla`、`pi0`、`pi05`
- 各 policy 的指令與 GPU 記憶體需求見 `docs/lerobot_training.md`
- OOM 就降 `--batch_size`
- `--policy.n_action_steps`：每次推論後開環執行的 action 數
- 訓練需數小時到一天以上
- Checkpoint 在 `outputs/train/<job_name>/checkpoints/last/pretrained_model`

上傳 checkpoint：
```bash
hf upload $HF_USER/<policy_name> outputs/train/<job_name>/checkpoints/last/pretrained_model --repo-type model
```

> 📝 記錄每個 dataset 與 checkpoint 的 **commit hash**，以便重現。

---

### Step 7：Rollout 評估（§5.7，**simulator shell**）

```bash
python scripts/rollout.py \
  --task=eval/<task>_eval.py \
  --policy_type=lerobot-act \
  --policy_checkpoint_path=outputs/train/<job_name>/checkpoints/last/pretrained_model \
  --device=cuda --enable_cameras --headless \
  --eval_rounds=50 \
  --seed=42
```

| Flag | 說明 |
|---|---|
| `--eval_rounds` | 評估集數，**一定要給正數**才會印成功率 |
| `--num_envs` | 平行環境數 |
| `--policy_action_horizon` | 覆寫 checkpoint 的 `n_action_steps` |
| `--seed` | 固定才能公平比較不同 checkpoint（預設 42） |
| `--headless` | 不開 GUI，比較快 |
| `--episode_length_s` | 每集時間上限（預設為任務規定的 20 / 40 / 60 s） |
| `--policy_language_instruction` | 每集都用同一句 task text（語言條件 policy 用；預設每集各自的 task text） |

每次 rollout 會自動寫出 log：`outputs/rollout/<timestamp>.jsonl`

**Rollout contract（預設 I/O）：**

| Key | 方向 | shape | 說明 |
|---|---|---|---|
| `observation.state` | 輸入 | (9,) | 7 個手臂關節 (rad) + 2 個手指 (m) |
| `observation.images.front` | 輸入 | (480, 640, 3) | 前方固定相機 RGB |
| `observation.images.wrist` | 輸入 | (480, 640, 3) | 手腕相機 RGB |
| `task` | 輸入 | string | task text（ACT/Diffusion 會忽略） |
| `action` | 輸出 | (8,) | [0:7] 關節絕對位置目標 (rad)；[7] 夾爪 <0 關、≥0 開（用 ±1） |

---

### Step 8：比對 Dataset 與 Rollout（§5.8，**general shell**）

```bash
uv run python scripts/store.py compare --store stores/<repo_name> \
    --spec my_specs/object_pose.ttl \
    --rollout-log outputs/rollout/<timestamp>.jsonl
```

- 輸出：**覆蓋範圍內 vs 範圍外的成功率**，以及下一輪該補什麼資料的建議
- 圖存在 `stores/<repo_name>/figures/compare/`
- 範圍外成功率明顯較低 → 問題多半在**資料**而非模型
- 一次 rollout 要**每個軸都被覆蓋**才算 in-distribution；多個 spec 檔時，最後的 `COMBINED` 區塊要每個 spec 都覆蓋才算
- ⚠️ 重新 `verify` 會刪掉之前的 compare 結果，要重跑 compare

---

### Step 9：迭代 🔁

依 compare 結果補收資料 → 重新 ingest → verify → train → rollout → compare。
PDF **沒有規定輪數**，但評分要求「有證據的改善 + **before / after 比較**」，所以實務上至少要兩輪。

---

### Step 10：報告、影片、繳交

#### 報告（§6.4）
- **英文 PDF**、**≤ 15 頁**（含參考文獻與附錄）
- 必須依以下順序：

1. **Task Description**：介紹任務
2. **Data Collection**
   - 總集數，以及 state machine / 鍵盤遙控 / 自製方法各佔比例
   - （選）自製收集方法的理由與實作
   - 用提供工具做的資料視覺化
3. **Policy Training**
   - 模型架構與關鍵設定；（選）修改處與動機
   - 訓練流程、關鍵超參數與優化設定
4. **Experimental Results**
   - **Data Quality Analysis**
     - 選了哪些軸、spec 需求、數值理由
     - 驗證結果：哪些需求滿足/未滿足
     - Coverage 圖
     - 覆蓋範圍內 vs 外的 rollout 成功率
     - 資料是否足夠、下一輪做了什麼改變
   - **Quantitative & Qualitative Results**
     - Training loss 曲線與分析
     - N 次 rollout 的成功率（說明 N 與成功標準）
     - Rollout 截圖
5. **Discussion**：心得、挑戰、教訓、未來方向
6. **Work Distribution**：每人負責內容 + 貢獻百分比（加總 100%）
7. **Resources**：HF dataset 連結、最佳 checkpoint 連結、GitHub repo 連結

#### 簡報 / 影片（§6.3，依學校規定）
- **英文**、**≤ 15 分鐘**
- 涵蓋：Task Description、Pipeline & Method Modifications、Key Learnings & Insights

#### 繳交（§7）
```
<group-id>_cp.zip
|-- report.pdf
`-- video.mp4   (if required)
```
- zip 根目錄直接放檔案，**不要多包一層資料夾**
- 不要把 token、dataset、checkpoint 推到 GitHub
- 禁止抄襲（§7.2）

---

## 6. 評分重點（§6.1）

- 示範資料的品質與有效性
- 訓練與評估的嚴謹度與可重現性
- 資料覆蓋與泛化分析的品質
- **找出評估失敗並做出有證據支持的改善**（要有 before/after 比較）
- 報告：完整、正確、清楚、精簡
- 可能用**自動化腳本**檢查成功率、資料覆蓋、可重現性、必要檔案
- Leaderboard（若有）：用**私有測試設定**排名，各任務第一名可能有加分
  - 私有測試一定照**預設 rollout contract**：兩個相機 + 9 維 state 輸入、8 維 action 輸出，**不要改**

---

## 7. 進度 Checklist

- [ ] 準備 GPU 機器（GlowsAI 或 Linux + RTX）
- [ ] 建立 HF、W&B 帳號
- [ ] Fork repo、組員加入 collaborator、clone
- [ ] `make install-gen` / `make install-sim` 完成，`make test` 通過
- [ ] 確認分配到的任務
- [ ] 第 1 輪：收資料（記錄集數與方法比例）
- [ ] 第 1 輪：視覺化檢查 + 上傳 HF
- [ ] 填 spec（至少一個軸）並 verify
- [ ] 第 1 輪：訓練（存 loss 曲線）
- [ ] 第 1 輪：rollout（記錄 N、成功率、截圖）
- [ ] 第 1 輪：compare，分析失敗原因
- [ ] 第 2 輪：依結果補資料、重新訓練、評估、比較
- [ ] 整理 before/after 結果
- [ ] 記錄所有 dataset / checkpoint commit hash
- [ ] 寫報告（英文、≤15 頁、依規定結構）
- [ ] 錄影片（若需要，英文、≤15 分鐘）
- [ ] 打包 `<group-id>_cp.zip` 繳交

---

## 8. 建議時間分配

| 階段 | 估計時間 |
|---|---|
| 環境安裝、熟悉 repo | 1–3 天 |
| 第 1 輪：收資料 → 驗證 → 訓練 → 評估 | 3–5 天（訓練最耗時） |
| 第 2 輪以上：迭代改善 | 3–5 天 |
| 報告 + 影片 | 2–3 天 |
