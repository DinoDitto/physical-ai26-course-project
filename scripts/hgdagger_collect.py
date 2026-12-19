"""HG-DAgger style data collection with an automatic gate and a scripted expert (Cup Stacking).

A variant of HG-DAgger (Kelly et al. 2019) in which the human is replaced by code:

- novice: a LeRobot checkpoint drives the robot from the start of every episode;
- gate: rules on the simulator state decide when the novice is about to fail
  (``stall``, ``drop``, ``diverge``, ``time``), or that the scene is beyond
  saving (``abort``: the episode is dropped);
- expert: ``CupStackingStateMachine.takeover()`` continues from the current
  state at the phase matching the task stage;
- data: only the expert segment, from takeover to the end, is saved, and only
  when it succeeds and is at least ``--min_segment_steps`` long.

Every attempt also writes one JSON line to the sidecar file (default
``outputs/hgdagger/<dataset name>.jsonl``): the initial object positions, whether
and why the gate fired, step counts, and the outcome. Episodes the novice
finishes on its own are logged too (``gated: false``): they are the
denominator of the intervention rate.

Policy loading and inference are copied from ``scripts/rollout.py`` and the
recorder setup from ``scripts/datagen/generate.py``; neither file is imported
or changed.

Usage (in .venv-sim, see scripts/sim_env.sh):
    python scripts/hgdagger_collect.py --task eval/cup_stacking_eval.py \
        --policy_checkpoint_path outputs/train/cup-act-r1r2/checkpoints/last/pretrained_model \
        --num_attempts 20 --seed 1000 --dry_run \
        --device cuda --enable_cameras --headless
"""

import json
import multiprocessing
import os
import time
import traceback
from pathlib import Path

if multiprocessing.get_start_method() != "spawn":
    multiprocessing.set_start_method("spawn", force=True)

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="HG-DAgger collection with an automatic gate (Cup Stacking).")
parser.add_argument("--task", type=str, default="eval/cup_stacking_eval.py",
                    help="Gym id, eval .py file or module:Class (as in rollout.py).")
parser.add_argument("--seed", type=int, default=1000,
                    help="Seed of the object-position/lighting sequence. Never 42: that is the evaluation seed.")
parser.add_argument("--first_attempt", type=int, default=0,
                    help="Episode id of the first attempt (to continue a sequence without repeating scenes).")
parser.add_argument("--num_attempts", type=int, default=20, help="Maximum number of episodes to run.")
parser.add_argument("--attempt_ids", type=str, default=None,
                    help="Comma-separated episode ids to run instead of first_attempt..first_attempt+num_attempts-1.")
parser.add_argument("--observe_only", action="store_true",
                    help="Counterfactual check of the gate: record when and why it would fire, but never take over; "
                         "the novice runs to success, abort or time-out. Implies --dry_run.")
parser.add_argument("--target_segments", type=int, default=0,
                    help="Stop once this many expert segments are saved (0: run all attempts).")
parser.add_argument("--policy_type", type=str, default="lerobot-act")
parser.add_argument("--policy_checkpoint_path", type=str, required=True)
parser.add_argument("--policy_action_horizon", type=int, default=None)
parser.add_argument("--dry_run", action="store_true", help="Do not record a dataset; only run the gate and log.")
parser.add_argument("--dataset_repo_id", type=str, default=None,
                    help="LeRobot repo id, e.g. DinoDitto/cup-stacking-r3b-hgdagger-it1 (required unless --dry_run).")
parser.add_argument("--resume", action="store_true", help="Append to an existing dataset.")
parser.add_argument("--sidecar", type=str, default=None,
                    help="Sidecar jsonl path. Default outputs/hgdagger/<dataset name or dryrun-<time>>.jsonl.")
parser.add_argument("--save_criterion", choices=["eval", "sm"], default="eval",
                    help="Which success decides saving a segment: the eval file's success term, or the state "
                         "machine's success_mask (the criterion of rounds r1/r2).")
parser.add_argument("--save_frames", type=int, default=0,
                    help="Save front+wrist frames (PNG) for the first N attempts, under <sidecar>_frames/.")
parser.add_argument("--video_every", type=int, default=0,
                    help="With --save_frames: save a frame every N steps in both phases (2 -> 30 fps video) "
                         "instead of the sparse default (policy every 60, expert every 40).")
parser.add_argument("--allow_eval_seed_for_video", action="store_true",
                    help="Allow --seed 42 together with --dry_run, only to film the evaluation scenes "
                         "for the report. Nothing is recorded to a dataset.")
# Gate parameters (sdd.md section 3.2)
parser.add_argument("--lifted_dz", type=float, default=0.03)
parser.add_argument("--grasp_dist", type=float, default=0.12,
                    help="panda_hand to blue cup root distance for 'in hand' (normal grasp ~0.07-0.09 m, M1).")
parser.add_argument("--align_xy", type=float, default=0.03)
parser.add_argument("--stall_factor", type=float, default=2.0)
parser.add_argument("--diverge_steps", type=int, default=60)
parser.add_argument("--diverge_dist", type=float, default=0.15)
parser.add_argument("--drop_settle_steps", type=int, default=15,
                    help="Steps the 'dropped' condition must hold before the gate fires (lets the cup land).")
parser.add_argument("--time_margin", type=int, default=60)
parser.add_argument("--abort_pink_move", type=float, default=0.03)
parser.add_argument("--abort_tilt_deg", type=float, default=30.0)
parser.add_argument("--min_segment_steps", type=int, default=60)
parser.add_argument("--z0_step", type=int, default=30, help="Step at which the resting cup height is read.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.observe_only:
    args_cli.dry_run = True
if args_cli.seed == 42 and not (args_cli.allow_eval_seed_for_video and args_cli.dry_run):
    raise SystemExit("--seed 42 is the evaluation seed; collecting with it would train on the test scenes.")
if not args_cli.dry_run and not args_cli.dataset_repo_id:
    raise SystemExit("--dataset_repo_id is required unless --dry_run.")

app_launcher = AppLauncher(vars(args_cli))
simulation_app = app_launcher.app

import math
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import DatasetExportMode, TerminationTermCfg
from isaaclab.sensors import Camera
from isaaclab.utils.math import quat_apply
from isaaclab_tasks.utils import parse_env_cfg
from lerobot.async_inference.helpers import raw_observation_to_observation
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

import leisaac  # noqa: F401
import simulator.tasks  # noqa: F401
from leisaac.enhance.managers import EnhanceDatasetExportMode
from simulator import FRANKA_JOINT_NAMES
from simulator.datagen.state_machine.cup_stacking import CupStackingStateMachine
from simulator.tasks.external import resolve_task
from simulator.utils.rollout_log import start_factors

GRIPPER_OPEN, GRIPPER_CLOSE = 1.0, -1.0

# State-machine phase lengths, as in CupStackingStateMachine._events_dt:
# 0 above blue 160, 1 approach 80, 2 grasp 20, 3 lift 100, 4 above pink 120, 5 lower 40, 6 away 80.
_SM = CupStackingStateMachine()
_DT = _SM._events_dt
STAGE_BUDGET = {  # steps the expert spends on a stage, times --stall_factor = stall budget
    "S0": sum(_DT[0:3]),
    "S1": sum(_DT[3:5]),
    "S2": sum(_DT[5:7]),
}
EXPERT_NEED = {  # steps the expert needs to finish from a stage (sdd.md 3.2, gate 'time')
    "S0": sum(_DT),
    "S0_closed": sum(_DT) + 40,  # + recovery
    "S1": sum(_DT[4:]),
    "S2": sum(_DT[5:]),
}


# ---------------------------------------------------------------------------
# Policy (copied from scripts/rollout.py, num_envs == 1)
# ---------------------------------------------------------------------------
_LEROBOT_INCOMPAT_CONFIG_FIELDS = ("use_peft", "resize_shape", "crop_ratio", "compile_model", "compile_mode")


def _patch_lerobot_config(checkpoint_dir: str) -> None:
    cfg_path = Path(checkpoint_dir) / "config.json"
    if not cfg_path.is_file():
        return
    try:
        cfg = json.loads(cfg_path.read_text())
    except (OSError, ValueError):
        return
    stripped = [k for k in _LEROBOT_INCOMPAT_CONFIG_FIELDS if k in cfg]
    if stripped:
        for k in stripped:
            cfg.pop(k, None)
        cfg_path.write_text(json.dumps(cfg, indent=2))


class LeRobotSyncPolicy:
    """Local LeRobot inference, as LeRobotSyncPolicy in scripts/rollout.py (one env)."""

    def __init__(self, policy_type, pretrained_name_or_path, camera_infos, actions_per_chunk, device):
        self.device = device
        self.state_joint_names = FRANKA_JOINT_NAMES
        self.camera_keys = list(camera_infos.keys())
        self.lerobot_features = {
            "observation.state": {
                "dtype": "float32",
                "shape": (len(self.state_joint_names),),
                "names": [f"{n}.pos" for n in self.state_joint_names],
            }
        }
        for key, shape in camera_infos.items():
            self.lerobot_features[f"observation.images.{key}"] = {
                "dtype": "image", "shape": (shape[0], shape[1], 3), "names": ["height", "width", "channels"]}
        _patch_lerobot_config(pretrained_name_or_path)
        self.policy = get_policy_class(policy_type).from_pretrained(pretrained_name_or_path, local_files_only=True)
        self.policy.to(device)
        self.policy.eval()
        if actions_per_chunk is not None:
            self.policy.config.n_action_steps = actions_per_chunk
            self.reset()
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            self.policy.config,
            pretrained_path=pretrained_name_or_path,
            preprocessor_overrides={"device_processor": {"device": device},
                                    "rename_observations_processor": {"rename_map": {}}},
            postprocessor_overrides={"device_processor": {"device": device}},
        )

    def reset(self):
        if callable(getattr(self.policy, "reset", None)):
            self.policy.reset()

    def get_action(self, obs: dict, task: str) -> torch.Tensor:
        raw = {k: obs[k].cpu().numpy().astype(np.uint8)[0] for k in self.camera_keys}
        raw["task"] = task
        joint_pos = obs["joint_pos"].cpu().numpy()
        for i, n in enumerate(self.state_joint_names):
            raw[f"{n}.pos"] = joint_pos[0, i].item()
        o = raw_observation_to_observation(raw, self.lerobot_features, self.policy.config.image_features)
        o = self.preprocessor(o)
        with torch.inference_mode():
            a = self.policy.select_action(o)
        a = self.postprocessor(a).to("cpu").numpy()
        if a.shape[-1] != 8:
            raise ValueError(f"Expected 8 action values, got {a.shape[-1]}.")
        return torch.from_numpy(a)


def get_camera_infos(env, policy_obs: dict) -> dict:
    return {k: s.image_shape for k, s in env.scene.sensors.items() if isinstance(s, Camera) and k in policy_obs}


# ---------------------------------------------------------------------------
# Scene measurements, stage and gate
# ---------------------------------------------------------------------------
def pos(env, name) -> torch.Tensor:
    return (env.scene[name].data.root_pos_w - env.scene.env_origins)[0]


def tilt_deg(env, name) -> float:
    q = env.scene[name].data.root_quat_w[0:1]
    z = torch.tensor([[0.0, 0.0, 1.0]], device=q.device, dtype=q.dtype)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(quat_apply(q, z)[0, 2])))))


def rl(v, n=4):
    if isinstance(v, torch.Tensor) and v.ndim > 0:
        return [round(float(x), n) for x in v]
    return round(float(v), n)


class Gate:
    """Per-episode stage tracking and gate rules (sdd.md 3.1, 3.2)."""

    def __init__(self, env, sm, a):
        self.env, self.sm, self.a = env, sm, a
        self.z0 = None
        self.pink0 = None
        self.stage = "S0"
        self.stage_steps = 0
        self.reached_s1 = False
        self.drop_steps = 0
        self.prev_dist = None
        self.diverge_run = 0
        self.last = {}

    def measure(self, gripper_cmd: float) -> str:
        env, sm, a = self.env, self.sm, self.a
        blue, pink = pos(env, "blue_cup"), pos(env, "pink_cup")
        ee = (sm._ee_pos_w(env.scene["robot"]) - env.scene.env_origins)[0]
        dz = float(blue[2]) - self.z0
        ee_blue = float(torch.linalg.norm(ee - blue))
        xy = float(torch.linalg.norm(blue[:2] - pink[:2]))
        in_hand = dz > a.lifted_dz and gripper_cmd < 0 and ee_blue < a.grasp_dist
        if in_hand and xy < a.align_xy:
            stage = "S2"
        elif in_hand:
            stage = "S1"
        elif bool(sm.success_mask(env)[0]):
            stage = "S3"
        else:
            stage = "S0"
        self.last = {"blue_dz": rl(dz), "ee_blue_dist": rl(ee_blue), "blue_pink_xy": rl(xy),
                     "gripper_cmd": rl(gripper_cmd, 3)}
        if stage == self.stage:
            self.stage_steps += 1
        else:
            self.stage, self.stage_steps = stage, 1
        if stage in ("S1", "S2"):
            self.reached_s1 = True
        # drop: had the cup in hand, now it is out of hand and not over the pink cup
        if self.reached_s1 and stage == "S0" and xy > 0.05:
            self.drop_steps += 1
        else:
            self.drop_steps = 0
        # diverge: in S0 the hand keeps moving away from the blue cup
        if stage == "S0" and self.prev_dist is not None and ee_blue > self.prev_dist + 1e-5:
            self.diverge_run += 1
        else:
            self.diverge_run = 0
        self.prev_dist = ee_blue
        return stage

    def abort_reason(self) -> str | None:
        env, a = self.env, self.a
        if float(torch.linalg.norm(pos(env, "pink_cup")[:2] - self.pink0[:2])) > a.abort_pink_move:
            return "pink_moved"
        for n in ("blue_cup", "pink_cup"):
            if float(pos(env, n)[2]) < self.z0 - 0.2:
                return f"{n}_fell"
            if tilt_deg(env, n) > a.abort_tilt_deg:
                return f"{n}_tilted"
        return None

    def gate_reason(self, steps_left: int, gripper_closed: bool) -> str | None:
        a, stage = self.a, self.stage
        if stage == "S3":
            return None  # released over the pink cup: let the episode run out
        if self.drop_steps >= a.drop_settle_steps:
            return "drop"
        if stage == "S0" and self.diverge_run >= a.diverge_steps and self.prev_dist > a.diverge_dist:
            return "diverge"
        if self.stage_steps > STAGE_BUDGET[stage] * a.stall_factor:
            return "stall"
        need_key = "S0_closed" if stage == "S0" and gripper_closed else stage
        if steps_left < EXPERT_NEED[need_key] + a.time_margin:
            return "time"
        return None


# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------
def configure_env_cfg(env_cfg, a):
    """Manual episode control (as generate.py): no auto time-out/success resets; the script decides."""
    env_cfg.use_joint_position_actions()
    env_cfg.seed = a.seed
    eval_success = getattr(env_cfg.terminations, "success", None)
    if hasattr(env_cfg.terminations, "time_out"):
        env_cfg.terminations.time_out = None
    if a.dry_run:
        env_cfg.terminations.success = None
        env_cfg.recorders = None
    else:
        env_cfg.recorders.dataset_export_mode = (
            EnhanceDatasetExportMode.EXPORT_SUCCEEDED_ONLY_RESUME if a.resume
            else DatasetExportMode.EXPORT_SUCCEEDED_ONLY)
        env_cfg.recorders.dataset_export_dir_path = "./datasets"
        env_cfg.recorders.dataset_filename = "hgdagger"
        env_cfg.terminations.success = TerminationTermCfg(
            func=lambda env: torch.zeros(env.num_envs, dtype=torch.bool, device=env.device))
    return eval_success


def set_success_flag(env, success: bool):
    """Success term the recorder reads at the next reset (generate.py auto_terminate, one env)."""
    if "success" not in env.termination_manager.active_terms:
        return
    mask = torch.full((env.num_envs,), bool(success), dtype=torch.bool, device=env.device)
    env.termination_manager.set_term_cfg("success", TerminationTermCfg(func=lambda env: mask))
    env.termination_manager.compute()


def reset_episode(env, episode_id: int):
    """Reset with factors keyed by (seed, episode id), as reset_rollout_round in rollout.py."""
    env._rollout_episode_ids = [episode_id]
    env._rollout_explicit_reset = True
    try:
        return env.reset()
    finally:
        env._rollout_explicit_reset = False


def save_frames(obs, path):
    from PIL import Image
    p = obs["policy"]
    imgs = [p[k][0].cpu().numpy().astype("uint8") for k in ("front", "wrist") if k in p]
    Image.fromarray(np.concatenate(imgs, axis=1)).save(path)


# ---------------------------------------------------------------------------
def main():
    a = args_cli
    task_id = resolve_task(a.task)
    env_cfg = parse_env_cfg(task_id, device=a.device, num_envs=1)
    eval_success_term = configure_env_cfg(env_cfg, a)
    env: ManagerBasedRLEnv = gym.make(task_id, cfg=env_cfg).unwrapped
    max_steps = int(round(env_cfg.episode_length_s / env.step_dt))

    recorder = None
    if not a.dry_run:
        del env.recorder_manager
        from leisaac.enhance.datasets.lerobot_dataset_handler import LeRobotDatasetCfg
        from simulator.utils.lerobot_recorder import LeRobotRecorderManager
        env.recorder_manager = LeRobotRecorderManager(
            env_cfg.recorders, LeRobotDatasetCfg(repo_id=a.dataset_repo_id, fps=60), env)
        recorder = env.recorder_manager

    name = a.dataset_repo_id.split("/")[-1] if a.dataset_repo_id else f"dryrun-{time.strftime('%Y%m%d-%H%M%S')}"
    sidecar = a.sidecar or os.path.join("outputs", "hgdagger", f"{name}.jsonl")
    os.makedirs(os.path.dirname(sidecar), exist_ok=True)
    frames_dir = os.path.splitext(sidecar)[0] + "_frames"
    print(f"[hgdagger] task={task_id} seed={a.seed} max_steps={max_steps} dry_run={a.dry_run} sidecar={sidecar}",
          flush=True)
    print(f"[hgdagger] stage budgets={STAGE_BUDGET} x{a.stall_factor}, expert need={EXPERT_NEED}", flush=True)

    for _ in range(20):  # renderer warm-up before the first reset (rollout.py)
        simulation_app.update()

    sm = CupStackingStateMachine()
    with torch.inference_mode():
        sm.setup(env)
        obs, _ = reset_episode(env, a.first_attempt)
    task_text = lambda: env_cfg.task_text(env, 0) if hasattr(env_cfg, "task_text") else env_cfg.task_description
    policy = LeRobotSyncPolicy(a.policy_type.split("lerobot-", 1)[1], a.policy_checkpoint_path,
                               get_camera_infos(env, obs["policy"]), a.policy_action_horizon, a.device)

    def eval_success() -> bool:
        if eval_success_term is not None:
            return bool(eval_success_term.func(env, **eval_success_term.params)[0])
        return bool(sm.success_mask(env)[0])

    saved = recorder.exported_successful_episode_count if recorder else 0
    saved_start = (recorder._dataset_file_handler.get_num_episodes() if recorder and a.resume else 0)
    out = open(sidecar, "a")
    needs_reset = False  # the first attempt starts from the reset above
    ids = ([int(x) for x in a.attempt_ids.split(",")] if a.attempt_ids
           else [a.first_attempt + k for k in range(a.num_attempts)])
    if ids[0] != a.first_attempt:
        needs_reset = True
    for k, episode_id in enumerate(ids):
        if a.target_segments and saved >= a.target_segments:
            print(f"[hgdagger] reached {saved} saved segments; stopping.", flush=True)
            break
        with torch.inference_mode():
            if needs_reset:
                obs, _ = reset_episode(env, episode_id)
            needs_reset = True
            sm.reset()
            policy.reset()
            factors = start_factors(env.scene, env_cfg, [0])[0]
        text = task_text()
        gate = Gate(env, sm, a)
        fdir = os.path.join(frames_dir, f"{episode_id:04d}")
        want_frames = k < a.save_frames
        if want_frames:
            os.makedirs(fdir, exist_ok=True)

        rec = {"attempt": episode_id, "seed": a.seed, "initial_object_position": factors.get("object_position"),
               "instruction": text, "gated": False, "gate_reason": None, "stage_at_gate": None,
               "gate_measure": None, "policy_steps": 0, "expert_steps": 0, "outcome": None, "abort": None,
               "eval_success": None, "sm_success": None, "saved_episode_index": None}
        step, gripper_cmd, reason = 0, GRIPPER_OPEN, None
        # ---- novice ----
        with torch.inference_mode():
            while step < max_steps:
                action = policy.get_action(obs["policy"], text).to(env.device)
                gripper_cmd = float(action[0, 7])
                obs, *_ = env.step(action)
                step += 1
                if want_frames and step % (a.video_every or 60) == 0:
                    save_frames(obs, os.path.join(fdir, f"a_policy_{step:04d}.png"))
                if step == a.z0_step:
                    gate.z0 = float(pos(env, "blue_cup")[2])
                    gate.pink0 = pos(env, "pink_cup").clone()
                if gate.z0 is None:
                    continue
                if eval_success():
                    rec["outcome"] = "policy_success"
                    break
                ab = gate.abort_reason()
                if ab:
                    rec["outcome"], rec["abort"] = "abort", ab
                    break
                gate.measure(gripper_cmd)
                reason = gate.gate_reason(max_steps - step, gripper_cmd < 0)
                if reason and a.observe_only:
                    if rec.get("would_gate") is None:
                        rec["would_gate"] = {"reason": reason, "stage": gate.stage, "step": step,
                                             "measure": gate.last}
                    reason = None
                    continue
                if reason:
                    break
        rec["policy_steps"] = step
        if rec["outcome"] is None and reason is None:
            rec["outcome"] = "policy_fail"  # ran out of time without the gate firing (e.g. stuck in S3)

        # ---- expert ----
        if reason:
            rec.update(gated=True, gate_reason=reason, stage_at_gate=gate.stage, gate_measure=gate.last)
            if want_frames:
                save_frames(obs, os.path.join(fdir, f"b_gate_{step:04d}_{reason}.png"))
            with torch.inference_mode():
                sm.takeover(env, gate.stage, gripper_closed=gripper_cmd < 0)
                if recorder is not None:
                    recorder._buffers.discard(0)  # drop the novice part: only the expert segment is recorded
                e = 0
                while not sm.is_episode_done and e < 1000:
                    obs, *_ = env.step(sm.get_action(env))
                    sm.advance()
                    e += 1
                    if want_frames and e % (a.video_every or 40) == 0:
                        save_frames(obs, os.path.join(fdir, f"c_expert_{e:04d}.png"))
                rec["expert_steps"] = e
                rec["abort"] = gate.abort_reason()
                ok = eval_success() if a.save_criterion == "eval" else bool(sm.success_mask(env)[0])
                rec["outcome"] = "expert_success" if ok else "expert_fail"

        with torch.inference_mode():
            rec["eval_success"] = eval_success()
            rec["sm_success"] = bool(sm.success_mask(env)[0])
            rec["final_object_position"] = {n: rl(pos(env, n)) for n in ("blue_cup", "pink_cup")}
            keep = (recorder is not None and rec["outcome"] == "expert_success"
                    and rec["expert_steps"] >= a.min_segment_steps)
            if recorder is not None:
                if not rec["gated"]:
                    recorder._buffers.discard(0)  # novice-only episodes are never saved
                set_success_flag(env, keep)
                before = recorder.exported_successful_episode_count
                obs, _ = reset_episode(env, episode_id + 1)  # exports (or drops) the segment
                needs_reset = False
                if recorder.exported_successful_episode_count > before:
                    rec["saved_episode_index"] = saved_start + saved
                    saved = recorder.exported_successful_episode_count
                set_success_flag(env, False)
        out.write(json.dumps(rec) + "\n")
        out.flush()
        print(f"[hgdagger] attempt {episode_id}: outcome={rec['outcome']} gate={rec['gate_reason']} "
              f"stage={rec['stage_at_gate']} policy_steps={rec['policy_steps']} expert_steps={rec['expert_steps']} "
              f"abort={rec['abort']} eval_success={rec['eval_success']} saved={rec['saved_episode_index']}",
              flush=True)

    out.close()
    if recorder is not None and hasattr(recorder, "finalize"):
        recorder.finalize()
    print(f"[hgdagger] done. saved segments: {saved}. sidecar: {sidecar}", flush=True)
    env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        os._exit(1)
    simulation_app.close()
