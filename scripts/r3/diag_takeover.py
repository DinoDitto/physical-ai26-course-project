"""M1 診斷：CupStackingStateMachine.takeover() 從擾動後的狀態接手，能不能完成疊杯。

每次試驗：
  1. state machine 正常跑到某個隨機時間點（依情境）。
  2. 擾動：用隨機的關節偏移當動作跑幾十步，模擬 policy 走偏（S0_closed 另外會關夾爪）。
  3. 用和閘門相同的規則判斷進度階段（S0/S1/S2/S3），檢查是否該放棄（abort），然後呼叫 takeover()。
  4. state machine 跑到結束，記錄是否成功。

結果一行一筆寫到 --out（jsonl），前 --save_frames 次試驗另存前鏡頭影格（PNG）。
不錄 dataset。不改 generate.py。

用法（在 .venv-sim）：
  python scripts/r3/diag_takeover.py --trials_per_scenario 10 --seed 3000 --headless --enable_cameras --device cuda
"""

import multiprocessing

if multiprocessing.get_start_method() != "spawn":
    multiprocessing.set_start_method("spawn", force=True)

import argparse
import json
import math
import os
import random

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Diagnose CupStackingStateMachine.takeover().")
parser.add_argument("--task", type=str, default="HCIS-CupStacking-SingleArm-v0")
parser.add_argument("--seed", type=int, default=3000)
parser.add_argument("--trials_per_scenario", type=int, default=10)
parser.add_argument("--scenarios", type=str, default="S0_open,S0_closed,S1,S2,none")
parser.add_argument("--out", type=str, default="logs/diag_takeover.jsonl")
parser.add_argument("--frames_dir", type=str, default="logs/diag_takeover_frames")
parser.add_argument("--save_frames", type=int, default=2, help="Save front-camera frames for the first N trials of each scenario.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(vars(args_cli))
simulation_app = app_launcher.app

import gymnasium as gym
import simulator.tasks  # noqa: F401
import torch
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab.utils.math import quat_apply

from simulator.datagen.state_machine.cup_stacking import CupStackingStateMachine

# ---- 閘門與階段判斷用的參數（M2 會搬到 hgdagger_collect.py）----
LIFTED_DZ = 0.03          # 藍杯離桌面高度超過這個值才算舉起
GRASP_DIST = 0.15         # 夾爪 (panda_hand) 到藍杯 root 的距離上限（先放寬，看 ee_blue_dist 再校正）
ALIGN_XY = 0.03           # S2：藍杯與粉杯水平距離
ABORT_PINK_MOVE = 0.03    # 粉杯被推動超過這個距離就放棄
ABORT_TILT_DEG = 30.0     # 任一杯子傾角超過就放棄
FALL_Z = 0.0              # 掉下桌面
POST_MAX_STEPS = 900      # 接手後最多跑幾步（正常流程 600 步 + recovery 40 步，留餘量）

GRIPPER_OPEN, GRIPPER_CLOSE = 1.0, -1.0

# 各情境：觸發點（event, step 範圍）、擾動步數、關節偏移幅度（rad）、擾動時夾爪指令
SCENARIOS = {
    "S0_open":   {"triggers": [(0, 80, 159), (1, 0, 60)], "perturb_steps": 60, "amp": 0.30, "grip": GRIPPER_OPEN},
    "S0_closed": {"triggers": [(1, 20, 70)],              "perturb_steps": 30, "amp": 0.15, "grip": GRIPPER_CLOSE},
    "S1":        {"triggers": [(3, 60, 99), (4, 0, 60)],  "perturb_steps": 40, "amp": 0.10, "grip": GRIPPER_CLOSE},
    "S2":        {"triggers": [(5, 0, 15)],               "perturb_steps": 20, "amp": 0.03, "grip": GRIPPER_CLOSE},
    # 對照：原本的流程，不擾動、不接手（看專家本身的成功率與失敗位置）
    "none":      {"triggers": [(99, 0, 0)],               "perturb_steps": 0,  "amp": 0.0,  "grip": GRIPPER_OPEN},
}
Z0_STEP = 30  # 杯子生成後會落到桌面，等這麼多步再讀桌面高度基準


def pos(env, name):
    return (env.scene[name].data.root_pos_w - env.scene.env_origins)[0]


def tilt_deg(env, name):
    q = env.scene[name].data.root_quat_w[0:1]
    z = torch.tensor([[0.0, 0.0, 1.0]], device=q.device, dtype=q.dtype)
    zw = quat_apply(q, z)[0]
    return math.degrees(math.acos(max(-1.0, min(1.0, float(zw[2])))))


def r(v, n=4):
    if isinstance(v, torch.Tensor) and v.ndim > 0:
        return [round(float(x), n) for x in v]
    return round(float(v), n)


def classify(env, sm, z0, gripper_cmd):
    """與閘門相同的進度階段判斷。回傳 (stage, info)。"""
    robot = env.scene["robot"]
    blue, pink = pos(env, "blue_cup"), pos(env, "pink_cup")
    ee = (sm._ee_pos_w(robot) - env.scene.env_origins)[0]
    dz = float(blue[2]) - z0
    ee_blue = float(torch.linalg.norm(ee - blue))
    xy = float(torch.linalg.norm(blue[:2] - pink[:2]))
    info = {"blue_dz": r(dz), "ee_blue_dist": r(ee_blue), "blue_pink_xy": r(xy),
            "gripper_cmd": gripper_cmd, "fingers_closed": bool(sm.gripper_is_closed(env)[0])}
    s1 = dz > LIFTED_DZ and gripper_cmd == GRIPPER_CLOSE and ee_blue < GRASP_DIST
    if s1 and xy < ALIGN_XY:
        return "S2", info
    if s1:
        return "S1", info
    if bool(sm.success_mask(env)[0]):  # 已放開且水平對準 = 已疊好
        return "S3", info
    return "S0", info


def abort_reason(env, pink0):
    if float(torch.linalg.norm(pos(env, "pink_cup")[:2] - pink0[:2])) > ABORT_PINK_MOVE:
        return "pink_moved"
    for n in ("blue_cup", "pink_cup"):
        if tilt_deg(env, n) > ABORT_TILT_DEG:
            return f"{n}_tilted"
        if float(pos(env, n)[2]) < FALL_Z:
            return f"{n}_fell"
    return None


def save_frame(obs, path):
    from PIL import Image
    img = obs["policy"]["front"][0].cpu().numpy().astype("uint8")
    Image.fromarray(img).save(path)


def main():
    rng = random.Random(args_cli.seed)
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    env_cfg.use_teleop_device("keyboard")
    env_cfg.seed = args_cli.seed
    if hasattr(env_cfg.terminations, "time_out"):
        env_cfg.terminations.time_out = None
    if hasattr(env_cfg.terminations, "success"):
        env_cfg.terminations.success = None
    env_cfg.recorders = None
    if os.environ.get("R3A_POSE_RANGES"):  # 診斷特定區域（同 scripts/r3/collect_r3a.py）
        pr = env_cfg.events.domain_randomize_0.params["pose_ranges"]
        for obj, rng_ in json.loads(os.environ["R3A_POSE_RANGES"]).items():
            pr[obj].update({k: tuple(v) for k, v in rng_.items()})
        print(f"[DIAG] pose_ranges override: {pr}", flush=True)
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped

    sm = CupStackingStateMachine()
    sm.setup(env)
    env.reset()
    sm.reset()
    robot = env.scene["robot"]

    os.makedirs(os.path.dirname(args_cli.out) or ".", exist_ok=True)
    os.makedirs(args_cli.frames_dir, exist_ok=True)
    out = open(args_cli.out, "a")

    scenarios = args_cli.scenarios.split(",")
    trial = 0
    with torch.inference_mode():
        for k in range(args_cli.trials_per_scenario):
            for scen in scenarios:
                cfg = SCENARIOS[scen]
                trial += 1
                frames = k < args_cli.save_frames
                fdir = os.path.join(args_cli.frames_dir, f"{trial:03d}_{scen}")
                if frames:
                    os.makedirs(fdir, exist_ok=True)

                obs, _ = env.reset()
                sm.reset()
                ev_t, lo, hi = rng.choice(cfg["triggers"])
                st_t = rng.randint(lo, hi)
                rec = {"trial": trial, "scenario": scen, "trigger": [ev_t, st_t]}

                # 1) state machine 正常跑到觸發點
                z0 = None
                pink0 = None
                steps = 0
                normal_grasp_dist = None
                lift_dz = None
                while not (sm._event == ev_t and sm._step_count == st_t) and not sm.is_episode_done:
                    a = sm.get_action(env)
                    obs, *_ = env.step(a)
                    if steps + 1 == Z0_STEP:
                        z0 = float(pos(env, "blue_cup")[2])
                        pink0 = pos(env, "pink_cup").clone()
                        rec["initial"] = {"blue_cup": r(pos(env, "blue_cup")), "pink_cup": r(pink0)}
                    if sm._step_count == sm._events_dt[min(sm._event, 6)] - 1:
                        ee_ = (sm._ee_pos_w(robot) - env.scene.env_origins)[0]
                        rec.setdefault("phase_end", []).append({"ev": sm._event, "ee": r(ee_), "blue": r(pos(env, "blue_cup")),
                            "blue_tilt": r(tilt_deg(env, "blue_cup"), 1),
                            "arm_q": r(robot.data.joint_pos[0, sm._arm_joint_ids], 3)})
                    if sm._event == 3 and sm._step_count == 99:
                        ee = (sm._ee_pos_w(robot) - env.scene.env_origins)[0]
                        normal_grasp_dist = r(torch.linalg.norm(ee - pos(env, "blue_cup")))
                        lift_dz = r(float(pos(env, "blue_cup")[2]) - z0)
                    sm.advance()
                    steps += 1
                rec["normal_steps"] = steps
                rec["normal_ee_blue_after_lift"] = normal_grasp_dist
                rec["normal_lift_dz"] = lift_dz
                if scen == "none":
                    rec["success"] = bool(sm.success_mask(env)[0])
                    rec["abort_at_end"] = abort_reason(env, pink0)
                    rec["final"] = {"blue_cup": r(pos(env, "blue_cup")), "pink_cup": r(pos(env, "pink_cup"))}
                    print(f"[DIAG] trial {trial} none success={rec['success']} lift_dz={lift_dz}", flush=True)
                    out.write(json.dumps(rec) + "\n")
                    out.flush()
                    continue

                # 2) 擾動：關節目標 = 觸發時關節 + 線性漸增的隨機偏移
                q0 = robot.data.joint_pos[0, sm._arm_joint_ids].clone()
                off = torch.tensor([rng.uniform(-cfg["amp"], cfg["amp"]) for _ in range(7)],
                                   device=env.device, dtype=q0.dtype)
                n = cfg["perturb_steps"]
                for i in range(n):
                    q = q0 + off * (i + 1) / n
                    a = torch.cat([q, torch.tensor([cfg["grip"]], device=env.device, dtype=q.dtype)]).unsqueeze(0)
                    obs, *_ = env.step(a)
                    if frames and i % 10 == 0:
                        save_frame(obs, os.path.join(fdir, f"a_perturb_{i:03d}.png"))

                # 3) 判斷階段、檢查 abort、接手
                stage, info = classify(env, sm, z0, cfg["grip"])
                rec["stage"] = stage
                rec["at_takeover"] = info
                ab = abort_reason(env, pink0)
                rec["abort_at_takeover"] = ab
                sm.takeover(env, stage, gripper_closed=(cfg["grip"] == GRIPPER_CLOSE))
                rec["takeover_event"] = sm._event
                rec["recovery"] = sm._recovery_steps_left > 0

                # 4) 專家跑到結束
                post = 0
                max_jump = 0.0
                prev_q = robot.data.joint_pos[0, sm._arm_joint_ids].clone()
                while not sm.is_episode_done and post < POST_MAX_STEPS:
                    a = sm.get_action(env)
                    max_jump = max(max_jump, float((a[0, :7] - prev_q).abs().max()))
                    obs, *_ = env.step(a)
                    prev_q = robot.data.joint_pos[0, sm._arm_joint_ids].clone()
                    sm.advance()
                    post += 1
                    if frames and post % 30 == 0:
                        save_frame(obs, os.path.join(fdir, f"b_expert_{post:03d}.png"))
                rec["expert_steps"] = post
                rec["max_action_minus_q"] = r(max_jump)
                rec["success"] = bool(sm.success_mask(env)[0])
                rec["abort_at_end"] = abort_reason(env, pink0)
                rec["final"] = {"blue_cup": r(pos(env, "blue_cup")), "pink_cup": r(pos(env, "pink_cup"))}
                print(f"[DIAG] trial {trial} {scen} stage={stage} abort={ab} "
                      f"success={rec['success']} expert_steps={post}", flush=True)
                out.write(json.dumps(rec) + "\n")
                out.flush()

    out.close()
    env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
    finally:
        simulation_app.close()
