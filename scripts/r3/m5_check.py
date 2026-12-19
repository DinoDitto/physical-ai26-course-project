"""M5 驗收：r3b 能用 LeRobotDataset 載入、欄位與 r1r2 相同、旁記檔集數吻合；印出介入指標。
用法：python scripts/r3/m5_check.py [dataset 名稱，預設 cup-stacking-r3b-hgdagger-it1]"""
import json, collections, sys
from lerobot.datasets.lerobot_dataset import LeRobotDataset
name = sys.argv[1] if len(sys.argv) > 1 else "cup-stacking-r3b-hgdagger-it1"
d = LeRobotDataset(f"DinoDitto/{name}", root=f"datasets/DinoDitto/{name}")
ref = json.load(open("datasets/DinoDitto/cup-stacking-r1r2/meta/info.json"))
fa = {k: (v["dtype"], tuple(v["shape"])) for k, v in d.meta.info["features"].items()}
fb = {k: (v["dtype"], tuple(v["shape"])) for k, v in ref["features"].items()}
rows = [json.loads(l) for l in open(f"outputs/hgdagger/{name}.jsonl")]
saved = [r for r in rows if r["saved_episode_index"] is not None]
print(f"dataset: {d.meta.total_episodes} 集, {d.meta.total_frames} 幀, fps {d.meta.fps}; 欄位與 r1r2 相同: {fa == fb}")
print(f"旁記檔: {len(rows)} 次嘗試, 存了 {len(saved)} 段 (與 dataset 集數吻合: {len(saved) == d.meta.total_episodes})")
print(f"存下片段的幀數合計 {sum(r['expert_steps'] for r in saved)}")
na = [r for r in rows if r["outcome"] != "abort"]
g = [r for r in rows if r["gated"]]
print("結果分佈", collections.Counter(r["outcome"] for r in rows))
print(f"介入率 {len(g)}/{len(na)} = {len(g)/max(len(na),1):.0%}；介入前平均步數 {sum(r['policy_steps'] for r in g)/max(len(g),1):.0f}")
print(f"專家接手成功率 {sum(r['outcome']=='expert_success' for r in g)}/{len(g)}")
print("介入原因", collections.Counter(r["gate_reason"] for r in g), "階段", collections.Counter(r["stage_at_gate"] for r in g))
print("abort 原因", collections.Counter(r["abort"] for r in rows if r["outcome"] == "abort"))
x = d[0]; print("讀取第 0 幀 OK:", tuple(x["observation.state"].shape), tuple(x["action"].shape), tuple(x["observation.images.front"].shape))
