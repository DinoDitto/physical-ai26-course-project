"""r3a：暫時縮小物體範圍收資料，不改 task cfg 和 generate.py。

在 generate.py 呼叫 gym.make 之前，用環境變數 R3A_POSE_RANGES（JSON）覆寫
env_cfg.events.domain_randomize_0.params["pose_ranges"]，其餘照原樣執行 generate.py。
範圍是相對於 init_state 的偏移（藍杯 8.90, 6.48；粉杯 9.10, 6.48）。

用法（在 .venv-sim）：
  R3A_POSE_RANGES='{"blue_cup": {"x": [-0.10, 0.0], "y": [-0.05, 0.10]}}' \
  python scripts/r3/collect_r3a.py --task HCIS-CupStacking-SingleArm-v0 --num_demos 40 ...（generate.py 的參數）
"""
import json
import os
import runpy
import sys

if __name__ == "__main__":
    import gymnasium as gym

    ranges = json.loads(os.environ["R3A_POSE_RANGES"])
    _orig_make = gym.make

    def make(task_id, cfg=None, **kwargs):
        pose_ranges = cfg.events.domain_randomize_0.params["pose_ranges"]
        for obj, rng in ranges.items():
            pose_ranges[obj].update({k: tuple(v) for k, v in rng.items()})
        print(f"[r3a] pose_ranges override: {pose_ranges}", flush=True)
        return _orig_make(task_id, cfg=cfg, **kwargs)

    gym.make = make
    script = "scripts/datagen/generate.py"
    sys.argv = [script] + sys.argv[1:]
    runpy.run_path(script, run_name="__main__")
