"""合併本機 LeRobot dataset（每個來源各自指定路徑）。原本的 dataset 不會被改動。
用法：.venv/bin/python scripts/r3/merge_datasets.py <輸出 repo_id> <來源 repo_id> [<來源 repo_id> ...]
dataset 都在 datasets/<repo_id>。"""
import sys
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.dataset_tools import merge_datasets

out_id, src_ids = sys.argv[1], sys.argv[2:]
out_dir = Path("datasets") / out_id
if out_dir.exists():
    sys.exit(f"{out_dir} 已存在，不覆蓋")
srcs = [LeRobotDataset(r, root=Path("datasets") / r) for r in src_ids]
for r, d in zip(src_ids, srcs):
    print(f"來源 {r}: {d.meta.total_episodes} 集, {d.meta.total_frames} 幀")
m = merge_datasets(srcs, output_repo_id=out_id, output_dir=out_dir)
print(f"輸出 {out_id}: {m.meta.total_episodes} 集, {m.meta.total_frames} 幀 "
      f"(來源合計 {sum(d.meta.total_episodes for d in srcs)} 集, {sum(d.meta.total_frames for d in srcs)} 幀)")
