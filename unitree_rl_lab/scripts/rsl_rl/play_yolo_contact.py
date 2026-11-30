"""Run the working contact-aware apple grasp or the complete SHOP aisle mission."""

import argparse
import json
import math
from pathlib import Path

from isaaclab.app import AppLauncher

import cli_args

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--target", default="apple", help="YOLO class to approach.")
parser.add_argument("--yolo_model", default="yolov8n-seg.pt", help="YOLO weights file.")
parser.add_argument("--conf", type=float, default=0.25, help="Minimum YOLO confidence.")
parser.add_argument("--detect_every", type=int, default=5, help="Steps between detections.")
parser.add_argument("--show", action="store_true", help="Show the head camera; the stance is drawn in the simulator viewport.")
parser.add_argument("--inspire_urdf", help="Path to the G1 Inspire DFQ URDF in unitree_ros.")
parser.add_argument("--walk_only", action="store_true", help="Run the aisle demo with the original walking robot.")
parser.add_argument("--ik_diagnostic", action="store_true", help="Test one fixed-base grasp using the simulated apple pose.")
parser.add_argument("--record_pickup_trace", type=Path, help="Save a successful diagnostic's arm and finger commands for training.")
parser.add_argument("--pickup_debug", action="store_true", help="Print tracking errors and left-arm contacts during pickup.")
# Experimental force feedback. Existing contact_forces is unfiltered in many
# SHOP setups; that cannot reliably distinguish fruit from shelf contacts.
parser.add_argument("--reach_force_n", type=float, default=2.0,
                    help="Approx. hand contact threshold for REACH stop (N). Tune in simulation.")
parser.add_argument("--finger_force_n", type=float, default=0.8,
                    help="Approx. per-finger contact threshold (N). Tune in simulation.")
parser.add_argument("--contact_near_m", type=float, default=0.16,
                    help="Max virtual TCP distance from target to accept contact (m).")
parser.add_argument("--contact_close_timeout_s", type=float, default=3.5,
                    help="Abort contact-based CLOSE if thumb+other-finger evidence never appears (s).")
parser.add_argument("--finger_close_seconds", type=float, default=2.5,
                    help="Time for the fingers to reach their capped closure target.")
parser.add_argument("--max_finger_close", type=float, default=1.0,
                    help="Upper bound on normalized closure command, 0..1.")
parser.add_argument("--require_filtered_contact", action="store_true",
                    help="Refuse to run unless contact_forces filters exclusively for target_object.")
parser.add_argument("--stance_only", action="store_true", help="Use the affordance planner and Stage 1 to reach a stance, then stop.")
parser.add_argument("--stop_after_pickup", action="store_true", help="Verify floating-base pickup and stop before walking back.")
parser.add_argument("--fixed_standoff", action="store_true", help="Run the original fixed-offset walking and pickup baseline.")
parser.add_argument("--diagnostic_carry", action="store_true", help="Compatibility flag for the fixed-base lift and retract.")
parser.add_argument("--diagnostic_stance", type=float, nargs=3, metavar=("X", "Y", "YAW_DEG"),
                    help="Fixed-base diagnostic spawn stance relative to the aisle origin.")
parser.add_argument("--diagnostic_grasp_yaw", type=float, help="Grasp heading in degrees for the fixed-base diagnostic.")
parser.add_argument("--pickup_standoff", type=float, default=0.45, help="Across-aisle approach offset in metres.")
parser.add_argument("--aisle_obstacle", type=float, nargs=5, metavar=("X", "Y", "SIZE_X", "SIZE_Y", "HEIGHT"),
                    help="Place a physical test box in the aisle. All values are in metres.")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if not args.checkpoint and not args.ik_diagnostic:
    parser.error("--checkpoint must point to a trained walking or pickup-balance policy")
if args.ik_diagnostic and (args.walk_only or args.show):
    parser.error("--ik_diagnostic uses the configured target_object and cannot be combined with --walk_only or --show")
if args.stance_only and (args.walk_only or args.ik_diagnostic or args.fixed_standoff):
    parser.error("--stance_only uses the Inspire robot and the affordance planner")
if (args.diagnostic_stance or args.diagnostic_grasp_yaw is not None or args.diagnostic_carry) and not args.ik_diagnostic:
    parser.error("Fixed-base diagnostic options require --ik_diagnostic")
if args.stop_after_pickup and (args.walk_only or args.ik_diagnostic or args.fixed_standoff or args.stance_only):
    parser.error("--stop_after_pickup uses the floating-base affordance mission")
if args.record_pickup_trace and not args.ik_diagnostic:
    parser.error("--record_pickup_trace requires --ik_diagnostic")
if not math.isfinite(args.pickup_standoff) or args.pickup_standoff <= 0:
    parser.error("--pickup_standoff must be positive and finite")
if args.detect_every < 1:
    parser.error("--detect_every must be at least 1")
if (args.reach_force_n <= 0 or args.finger_force_n <= 0
        or not 0 < args.max_finger_close <= 1
        or args.contact_near_m <= 0 or args.finger_close_seconds <= 0
        or args.contact_close_timeout_s <= 0):
    parser.error("Invalid contact-grasp thresholds; all forces/times/distances must be positive and close in (0,1]")
if args.aisle_obstacle and (not all(map(math.isfinite, args.aisle_obstacle))
                            or min(args.aisle_obstacle[2:]) <= 0):
    parser.error("--aisle_obstacle requires finite coordinates and positive dimensions")
args.enable_cameras = not args.ik_diagnostic
simulation_app = AppLauncher(args).app

import cv2
import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner
from ultralytics import YOLO

import isaaclab_tasks  # noqa: F401
import unitree_rl_lab.tasks  # noqa: F401
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg
from shop_aisle_playback import SETTLE_SECONDS, detection_xyz, walk_to_detection
from shop_contact_pickup import FruitPickup, STANCE_LIFT_M, STANCE_PARAMETERS, configure_contact_grasp

TASK = "Unitree-G1-29dof-Velocity"


@torch.inference_mode()
def run_ik_diagnostic(env, heading):
    env.reset()
    pickup = FruitPickup(env, args)
    if not pickup.robot.is_fixed_base:
        raise RuntimeError("IK diagnostic requires a fixed-base Inspire articulation")
    zeros = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
    dt = env.step_dt
    for _ in range(math.ceil(SETTLE_SECONDS / dt)):
        env.step(zeros)
    pickup.start(pickup.fruit.data.root_pos_w[0], heading, carry=args.diagnostic_carry)
    samples = []
    while simulation_app.is_running():
        q_target = pickup.step(dt)
        if args.record_pickup_trace:
            samples.append(torch.cat((q_target, q_target.new_tensor([pickup.closure]))))
        if pickup.result_printed:
            if pickup.lift_hold < 0.4:
                raise RuntimeError("Fixed-base pickup failed. Check the phase and tracking log above.")
            if args.record_pickup_trace:
                with args.record_pickup_trace.open("x", encoding="utf-8") as file:
                    json.dump({"dt": dt, "samples": torch.stack(samples).cpu().tolist()}, file)
                print(f"[PICKUP] Saved training trace to {args.record_pickup_trace}")
            return
        _, _, terminated, timed_out, _ = env.step(zeros)
        if terminated[0].item() or timed_out[0].item():
            raise RuntimeError("Fixed-base diagnostic reset before pickup completed")


def main():
    args.target = args.target.strip().lower()
    if not args.walk_only and args.target != "apple":
        raise ValueError("The SHOP aisle spawns an apple. Select --target apple for pickup.")
    env_cfg = parse_env_cfg(TASK, device=args.device, entry_point_key="play_env_cfg_entry_point")
    checkpoint = retrieve_file_path(args.checkpoint) if args.checkpoint else None
    env_cfg.enable_aisle(obstacle=args.aisle_obstacle)
    if not args.walk_only:
        env_cfg.enable_inspire(args.inspire_urdf, checkpoint)
        configure_contact_grasp(env_cfg)
    if args.ik_diagnostic:
        env_cfg.scene.head_camera = None
        robot_cfg = env_cfg.scene.robot
        robot_cfg.spawn.fix_base = True
        x, y, _ = env_cfg.scene.target_object.init_state.pos
        heading = math.copysign(math.pi / 2, y)
        stance_x, stance_y = x, y - math.copysign(args.pickup_standoff, y)
        stance_yaw = heading
        if args.diagnostic_stance:
            stance_x, stance_y, stance_yaw_deg = args.diagnostic_stance
            stance_yaw = math.radians(stance_yaw_deg)
        if args.diagnostic_grasp_yaw is not None:
            heading = math.radians(args.diagnostic_grasp_yaw)
        robot_cfg.init_state.pos = (stance_x, stance_y, robot_cfg.init_state.pos[2])
        robot_cfg.init_state.rot = (math.cos(stance_yaw / 2), 0.0, 0.0, math.sin(stance_yaw / 2))
        env = gym.make(TASK, cfg=env_cfg)
        try:
            run_ik_diagnostic(env.unwrapped, heading)
        finally:
            env.close()
        return

    env_cfg.commands.base_velocity.debug_vis = False
    model = YOLO(args.yolo_model)
    target_class = next((index for index, name in model.names.items() if name == args.target), None)
    if target_class is None:
        raise ValueError(f"YOLO weights {args.yolo_model!r} do not contain class {args.target!r}")

    agent_cfg = cli_args.parse_rsl_rl_cfg(TASK, args)
    print(f"[INFO] Loading policy checkpoint: {checkpoint}")
    env = gym.make(TASK, cfg=env_cfg)
    try:
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(checkpoint)
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        pickup = None if args.walk_only else FruitPickup(env.unwrapped, args)
        urdf = None if args.walk_only or args.fixed_standoff else env_cfg.scene.robot.spawn.asset_path
        walk_to_detection(
            env, policy, model, target_class, pickup, urdf, args, simulation_app, detection_xyz,
            stance_lift_m=STANCE_LIFT_M, return_home=not args.fixed_standoff, **STANCE_PARAMETERS,
        )
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        if args.show:
            cv2.destroyAllWindows()
        simulation_app.close()
