# Paired with manipulation/g1_arm_isaaclab_self_collision_protection.py.
# SIMULATION ONLY: arm-torso proximity is monitored using a simplified geometric proxy.
# The controller does NOT validate collisions against the shelf or exact USD meshes.
"""YOLO -> RGB-D target localization -> G1 left-arm reach/grasp test.

Designed for S.H.O.P.'s current Isaac Lab aisle setup.

Workflow:
    1. Manually drive the G1 near the object.
    2. Stop close enough for the left arm to reach.
    3. YOLO detects the requested class in the head RGB image.
    4. Depth at the detection is converted to a 3-D point.
    5. The point is transformed from camera -> world -> torso_link.
    6. Press G to start the left-arm controller toward that target.
    7. The Inspire left hand closes during CLOSE.
    8. A proxy-based arm/torso proximity monitor can abort unsafe pickup motion.

Run from the unitree_rl_lab folder, for example:
    python scripts/rsl_rl/play_yolo_grasp_self_collision.py --task Unitree-G1-29dof-Aisle-Inspire \
        --checkpoint <checkpoint> --target apple --show

Keys (click the Isaac Sim viewport first):
    Arrow Up / Down     walk forward / backward
    Arrow Left / Right  step left / right
    Z / X               turn left / right
    L                   stop walking
    G                   grasp the currently detected target
    O                   open the left hand
    R                   reset arm after DONE/FAILED and release safety hold
"""

import argparse

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Use YOLO + depth to command the G1 left arm toward an object.")
parser.add_argument("--task", type=str, default="Unitree-G1-29dof-Aisle-Inspire", help="Name of the task.")
parser.add_argument("--forward_speed", type=float, default=0.5, help="Forward/backward speed in m/s.")
parser.add_argument("--side_speed", type=float, default=0.3, help="Sideways speed in m/s.")
parser.add_argument("--turn_speed", type=float, default=0.2, help="Turning speed in rad/s.")
parser.add_argument("--camera", type=str, default="head_camera", help="Camera name in the scene config.")
parser.add_argument("--yolo_model", type=str, default="yolo26n.pt", help="YOLO weights file.")
parser.add_argument("--target", type=str, default="apple", help="Single YOLO class to grasp.")
parser.add_argument("--conf", type=float, default=0.25, help="Minimum YOLO confidence.")
parser.add_argument("--detect_every", type=int, default=10, help="Run YOLO every N environment steps.")
parser.add_argument("--show", action="store_true", default=False, help="Show camera image with YOLO boxes.")
parser.add_argument(
    "--approach_offset",
    type=float,
    default=0.08,
    help="Place the wrist this many meters behind the detected object along torso +X/-X approach direction.",
)
parser.add_argument(
    "--wrist_z_offset",
    type=float,
    default=0.0,
    help="Additional wrist target Z offset in torso coordinates (meters).",
)
parser.add_argument(
    "--close_distance",
    type=float,
    default=0.04,
    help="Begin closing the hand when wrist is within this distance of its target (meters).",
)
parser.add_argument("--close_time", type=float, default=0.5, help="Seconds for the Inspire hand to close/open.")
parser.add_argument(
    "--max_depth",
    type=float,
    default=2.0,
    help="Reject target depths farther than this many meters.",
)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Everything below runs after Isaac Sim has started."""

import os
import sys
import time

import cv2
import gymnasium as gym
import numpy as np
import torch
import yaml
from rsl_rl.runners import OnPolicyRunner
from ultralytics import YOLO

import isaaclab_tasks  # noqa: F401
from isaaclab.devices import Se2Keyboard, Se2KeyboardCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path

import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.assets.robots.g1_inspire import G1_BODY_JOINTS, hand_joint_targets
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg

# feature/g1-manipulation currently stores this module at the repository root:
#     manipulation/g1_arm_isaaclab.py
# Add the repository root to sys.path so it is importable when this script is
# launched from unitree_rl_lab/scripts/rsl_rl.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from manipulation.g1_arm_isaaclab_self_collision_protection import G1LeftArmController, Phase  # noqa: E402


def check_body_joint_order(robot, run_dir: str):
    """Verify that the Inspire robot's 29 body joints match the trained policy order."""
    body_order_now = [n for n in robot.joint_names if n in set(G1_BODY_JOINTS)]

    deploy_path = None
    for root, _, files in os.walk(run_dir):
        if "deploy.yaml" in files:
            deploy_path = os.path.join(root, "deploy.yaml")
            break

    if deploy_path is None:
        print("[CHECK] deploy.yaml not found; skipping trained joint-order check.")
        return body_order_now

    with open(deploy_path) as f:
        ids_map = yaml.safe_load(f)["joint_ids_map"]

    trained_order = [G1_BODY_JOINTS[sdk_index] for sdk_index in ids_map]
    if trained_order != body_order_now:
        raise RuntimeError(
            "Body joint order differs from the trained policy!\n"
            f"  trained: {trained_order}\n"
            f"  now:     {body_order_now}"
        )

    print("[CHECK] Body joint order matches the trained policy. OK")
    return body_order_now


def camera_frame_bgr(env, camera_name: str) -> np.ndarray:
    """Return robot-0 RGB camera frame as BGR uint8 for YOLO/OpenCV."""
    rgb = env.unwrapped.scene[camera_name].data.output["rgb"][0, ..., :3]
    return np.ascontiguousarray(rgb.cpu().numpy().astype(np.uint8)[:, :, ::-1])


def detect_target(model, frame_bgr: np.ndarray, target_name: str, conf: float):
    """Run YOLO and return (result, best_matching_detection_or_None).

    Detection format is a dict with class/confidence/bbox.
    """
    result = model.predict(frame_bgr, conf=conf, verbose=False)[0]
    best = None

    if result.boxes is None:
        return result, None

    for cls_id, score, box in zip(
        result.boxes.cls.tolist(),
        result.boxes.conf.tolist(),
        result.boxes.xyxy.tolist(),
    ):
        name = model.names[int(cls_id)]
        if name != target_name:
            continue
        candidate = {
            "class": name,
            "confidence": float(score),
            "bbox": [float(v) for v in box],
        }
        if best is None or candidate["confidence"] > best["confidence"]:
            best = candidate

    return result, best


def quat_apply_wxyz(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vector v by quaternion q=[w,x,y,z]."""
    q_xyz = q[1:]
    t = 2.0 * torch.cross(q_xyz, v, dim=0)
    return v + q[0] * t + torch.cross(q_xyz, t, dim=0)


def quat_apply_inverse_wxyz(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate world-frame vector into local frame for q=[w,x,y,z]."""
    q_xyz = q[1:]
    t = 2.0 * torch.cross(q_xyz, v, dim=0)
    return v - q[0] * t + torch.cross(q_xyz, t, dim=0)


def robust_depth_at_bbox(camera, bbox, max_depth: float):
    """Return (u, v, depth_m) using the median depth near the bbox center.

    A central crop is used instead of one pixel so object edges/background pixels
    do not dominate the depth estimate.
    """
    depth = camera.data.output["distance_to_image_plane"][0]
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]

    h, w = depth.shape
    x1, y1, x2, y2 = bbox
    x1 = int(max(0, min(w - 1, round(x1))))
    x2 = int(max(0, min(w - 1, round(x2))))
    y1 = int(max(0, min(h - 1, round(y1))))
    y2 = int(max(0, min(h - 1, round(y2))))

    if x2 <= x1 or y2 <= y1:
        return None

    # Use the middle 40% of the YOLO box.
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    half_w = max(2, int(0.20 * (x2 - x1)))
    half_h = max(2, int(0.20 * (y2 - y1)))

    px1 = max(0, int(cx) - half_w)
    px2 = min(w, int(cx) + half_w + 1)
    py1 = max(0, int(cy) - half_h)
    py2 = min(h, int(cy) + half_h + 1)

    patch = depth[py1:py2, px1:px2]
    valid = patch[torch.isfinite(patch) & (patch > 0.05) & (patch < max_depth)]
    if valid.numel() == 0:
        return None

    z = torch.median(valid)
    return float(cx), float(cy), z


def detection_to_torso_xyz(camera, robot, torso_id: int, bbox, max_depth: float):
    """Convert a YOLO bounding box + RGB-D depth into an XYZ point in torso_link.

    distance_to_image_plane is the camera optical-axis depth. Camera intrinsics
    deproject the bbox-center pixel into the ROS camera convention:
        +X right, +Y down, +Z forward.
    Camera pose then maps that point to world coordinates; the torso pose maps
    world -> torso coordinates.
    """
    depth_sample = robust_depth_at_bbox(camera, bbox, max_depth)
    if depth_sample is None:
        return None

    u, v, z = depth_sample
    K = camera.data.intrinsic_matrices[0]
    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]

    # Pinhole deprojection in ROS optical-camera convention (+Z forward).
    p_cam = torch.stack(
        (
            (torch.as_tensor(u, device=z.device, dtype=z.dtype) - cx) * z / fx,
            (torch.as_tensor(v, device=z.device, dtype=z.dtype) - cy) * z / fy,
            z,
        )
    )

    cam_pos_w = camera.data.pos_w[0]
    cam_quat_w_ros = camera.data.quat_w_ros[0]
    p_world = cam_pos_w + quat_apply_wxyz(cam_quat_w_ros, p_cam)

    torso_pos_w = robot.data.body_pos_w[0, torso_id]
    torso_quat_w = robot.data.body_quat_w[0, torso_id]
    p_torso = quat_apply_inverse_wxyz(torso_quat_w, p_world - torso_pos_w)

    return p_torso, float(z.item()), (u, v)


def main():
    # ------------------------------------------------------------------
    # Environment + trained locomotion policy
    # ------------------------------------------------------------------
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=1,
        entry_point_key="play_env_cfg_entry_point",
    )
    cmd_cfg = env_cfg.commands.base_velocity
    cmd_cfg.resampling_time_range = (1.0e9, 1.0e9)
    cmd_cfg.rel_standing_envs = 0.0
    env_cfg.events.push_robot = None
    env_cfg.episode_length_s = 1.0e6

    env_cfg.viewer.origin_type = "asset_root"
    env_cfg.viewer.asset_name = "robot"
    env_cfg.viewer.env_index = 0
    env_cfg.viewer.eye = (1.5, 1.5, 1.6)
    env_cfg.viewer.lookat = (0.5, 0.0, 0.8)

    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    if args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    print(f"[INFO] Loading model checkpoint from: {resume_path}")

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    robot = env.unwrapped.scene["robot"]
    camera = env.unwrapped.scene[args_cli.camera]
    print(f"[INFO] Robot has {robot.num_joints} joints.")

    body_order_now = check_body_joint_order(robot, os.path.dirname(resume_path))

    # ------------------------------------------------------------------
    # Left arm controller
    # ------------------------------------------------------------------
    arm = G1LeftArmController(robot, env_id=0)
    arm_joint_names = [robot.joint_names[j] for j in arm.joint_ids]

    # The trained action has one entry for each of the 29 body joints in
    # body_order_now. Find which seven action columns correspond to the left arm.
    arm_action_ids = [body_order_now.index(name) for name in arm_joint_names]
    print(f"[ARM] Joint names: {arm_joint_names}")
    print(f"[ARM] Policy action indices: {arm_action_ids}")

    action_scale = env_cfg.actions.JointPositionAction.scale
    if not isinstance(action_scale, (int, float)):
        raise RuntimeError(
            "This integration assumes a scalar JointPositionAction scale. "
            f"Current value is: {action_scale!r}"
        )
    action_scale = float(action_scale)

    # ------------------------------------------------------------------
    # Inspire left hand
    # ------------------------------------------------------------------
    open_targets = hand_joint_targets("L", 0.0)
    closed_targets = hand_joint_targets("L", 1.0)
    hand_names = list(open_targets.keys())
    hand_ids = [robot.joint_names.index(n) for n in hand_names]
    q_open = torch.tensor([open_targets[n] for n in hand_names], device=robot.device).unsqueeze(0)
    q_closed = torch.tensor([closed_targets[n] for n in hand_names], device=robot.device).unsqueeze(0)

    hand_state = {"goal": 0.0}
    closure = 0.0
    close_started_for_this_grasp = False

    # ------------------------------------------------------------------
    # YOLO
    # ------------------------------------------------------------------
    model = YOLO(args_cli.yolo_model)
    if args_cli.target not in set(model.names.values()):
        raise ValueError(
            f"YOLO model '{args_cli.yolo_model}' has no class '{args_cli.target}'. "
            f"Available classes include: {list(model.names.values())[:20]} ..."
        )
    print(f"[YOLO] Model {args_cli.yolo_model} loaded. Target class: '{args_cli.target}'")

    # ------------------------------------------------------------------
    # Keyboard
    # ------------------------------------------------------------------
    keyboard = Se2Keyboard(
        Se2KeyboardCfg(
            v_x_sensitivity=args_cli.forward_speed,
            v_y_sensitivity=args_cli.side_speed,
            omega_z_sensitivity=args_cli.turn_speed,
            sim_device=env.unwrapped.device,
        )
    )

    grasp_request = {"pending": False}

    def reset_arm():
        if arm.phase not in (Phase.IDLE, Phase.DONE, Phase.FAILED):
            print(f"[ARM] Cannot reset while running ({arm.phase.value}).")
            return
        arm.reset()
        grasp_request["pending"] = False
        print("[ARM] Reset to IDLE; policy now controls the arm again.")

    def request_grasp():
        if arm.phase not in (Phase.IDLE, Phase.DONE, Phase.FAILED):
            print(f"[GRASP] Arm is already running ({arm.phase.value}).")
            return
        grasp_request["pending"] = True
        print(f"[GRASP] Requested. Looking for '{args_cli.target}' in the current camera frame...")

    def open_hand():
        hand_state["goal"] = 0.0
        print("[HANDS] opening left hand")

    keyboard.add_callback("G", request_grasp)
    keyboard.add_callback("O", open_hand)
    keyboard.add_callback("R", reset_arm)
    print(keyboard)
    print("[CONTROL] Walk manually, stop near the object, then press G to grasp. O=open hand, R=reset arm.")

    command_term = env.unwrapped.command_manager.get_term("base_velocity")

    # ------------------------------------------------------------------
    # Control loop
    # ------------------------------------------------------------------
    dt = env.unwrapped.step_dt
    obs = env.get_observations()
    step_count = 0
    current_wrist_target = None
    last_phase = arm.phase
    last_terminal_report = None
    last_safety_log_step = -100000

    while simulation_app.is_running():
        loop_start = time.time()
        step_count += 1

        # Always advance keyboard so key state/callbacks stay live.
        keyboard_cmd = keyboard.advance()

        # Force the robot to stand while the manipulation sequence is active.
        arm_active = arm.phase not in (Phase.IDLE, Phase.DONE, Phase.FAILED)
        if arm_active or grasp_request["pending"] or arm.phase == Phase.FAILED:
            command_term.vel_command_b.zero_()
        else:
            command_term.vel_command_b[:] = keyboard_cmd

        # Run normal periodic perception, and force a fresh detection when G is pressed.
        run_detection = (step_count % max(1, args_cli.detect_every) == 0) or grasp_request["pending"]
        if run_detection:
            frame = camera_frame_bgr(env, args_cli.camera)
            result, hit = detect_target(model, frame, args_cli.target, args_cli.conf)

            if hit is not None:
                print(
                    f"[YOLO t={step_count * dt:6.1f}s] "
                    f"{hit['class']} conf={hit['confidence']:.2f} bbox={[round(v) for v in hit['bbox']]}"
                )

                if grasp_request["pending"]:
                    localized = detection_to_torso_xyz(
                        camera=camera,
                        robot=robot,
                        torso_id=arm.torso_id,
                        bbox=hit["bbox"],
                        max_depth=args_cli.max_depth,
                    )

                    if localized is None:
                        print("[GRASP] YOLO saw the object, but no valid depth was found inside its box.")
                    else:
                        object_xyz_torso, depth_m, pixel = localized

                        # The arm controller expects WRIST position, not object-center position.
                        # Stay slightly behind the object along torso X so the wrist itself does
                        # not aim directly through the object's center.
                        wrist_target = object_xyz_torso.clone()
                        wrist_target[0] -= args_cli.approach_offset
                        wrist_target[2] += args_cli.wrist_z_offset

                        print(
                            "[GRASP] Object XYZ in torso frame: "
                            f"[{object_xyz_torso[0].item():+.3f}, "
                            f"{object_xyz_torso[1].item():+.3f}, "
                            f"{object_xyz_torso[2].item():+.3f}] m "
                            f"(depth={depth_m:.3f} m, pixel=({pixel[0]:.1f},{pixel[1]:.1f}))"
                        )
                        print(
                            "[GRASP] Wrist target in torso frame: "
                            f"[{wrist_target[0].item():+.3f}, "
                            f"{wrist_target[1].item():+.3f}, "
                            f"{wrist_target[2].item():+.3f}] m"
                        )

                        # Start with the hand open.
                        hand_state["goal"] = 0.0
                        closure = 0.0
                        close_started_for_this_grasp = False
                        current_wrist_target = wrist_target.clone()

                        try:
                            # start_pickup expects OBJECT CENTER in WORLD coordinates,
                            # not the offset WRIST target in TORSO coordinates.
                            torso_p_w = robot.data.body_pos_w[0, arm.torso_id]
                            torso_q_w = robot.data.body_quat_w[0, arm.torso_id]
                            object_xyz_w = torso_p_w + quat_apply_wxyz(
                                torso_q_w, object_xyz_torso
                            )
                            w, x, y, z = torso_q_w.unbind(-1)
                            facing_yaw = torch.atan2(
                                2.0 * (w * z + x * y),
                                1.0 - 2.0 * (y * y + z * z),
                            )
                            arm.start_pickup(object_xyz_w, facing_yaw)
                            print(
                                "[GRASP] Sequence: PRE_GRASP -> APPROACH -> REACH "
                                "-> CLOSE -> LIFT"
                            )
                        except Exception as exc:
                            print(f"[GRASP] Could not start arm controller: {exc}")
                            current_wrist_target = None

                    grasp_request["pending"] = False
            else:
                if grasp_request["pending"]:
                    print(f"[GRASP] No '{args_cli.target}' detection. Reposition the robot and press G again.")
                    grasp_request["pending"] = False

            if args_cli.show:
                cv2.imshow("head_camera + YOLO grasp", result.plot())
                cv2.waitKey(1)

        with torch.inference_mode():
            # Smooth Inspire-hand motion. These joints are outside the 29-D RL action,
            # so direct finger position targets are not overwritten by env.step(actions).
            hand_step = dt / max(args_cli.close_time, 1e-3)
            if hand_state["goal"] > closure:
                closure = min(hand_state["goal"], closure + hand_step)
            else:
                closure = max(hand_state["goal"], closure - hand_step)
            robot.set_joint_position_target(q_open + closure * (q_closed - q_open), joint_ids=hand_ids)

            # Normal locomotion policy action.
            actions = policy(obs)

            # During FAILED, continue overriding the policy with the frozen
            # arm target; otherwise the RL policy could immediately undo
            # the safety stop. Press R to return control to the policy.
            if arm.phase not in (Phase.IDLE, Phase.DONE):
                # The new pickup controller owns the CLOSE phase. Do not
                # close fingers based on the OLD wrist target (different frame).
                arm_joint_ids, q_arm, phase = arm.step(dt)
                if (arm.safety_clearance_m is not None
                        and phase not in (Phase.FAILED, Phase.DONE)
                        and step_count - last_safety_log_step >= max(1, int(1.0 / dt))):
                    print(
                        f"[SAFETY] {phase.value}: arm-torso proxy clearance="
                        f"{arm.safety_clearance_m * 100:.1f} cm "
                        f"(closest={arm.safety_link})"
                    )
                    last_safety_log_step = step_count
                if phase == Phase.CLOSE and not close_started_for_this_grasp:
                    hand_state["goal"] = 1.0
                    close_started_for_this_grasp = True
                    print("[HANDS] CLOSE phase -> closing Inspire left hand")

                # JointPositionActionCfg in this task uses:
                #     q_target = default_joint_pos + scale * raw_action
                # Therefore invert it so the ManagerBasedRLEnv sends q_arm to these joints.
                default_arm_q = robot.data.default_joint_pos[0, arm_joint_ids]
                arm_raw_action = (q_arm - default_arm_q) / action_scale
                actions[0, arm_action_ids] = arm_raw_action

                if phase != last_phase:
                    print(f"[ARM] {last_phase.value} -> {phase.value}")
                    last_phase = phase

            obs, _, _, _ = env.step(actions)

        # Report terminal controller state once.
        if arm.phase != last_phase:
            print(f"[ARM] {last_phase.value} -> {arm.phase.value}")
            last_phase = arm.phase

        if arm.phase in (Phase.FAILED, Phase.DONE):
            if arm.phase != last_terminal_report:
                if arm.phase == Phase.FAILED:
                    print(f"[ARM] FAILED: {arm.failure_reason}")
                    print("[SAFETY] Arm held and locomotion command zeroed. "
                          "Inspect clearance, then press R to reset.")
                else:
                    print("[ARM] Manipulation sequence complete.")
                last_terminal_report = arm.phase
            current_wrist_target = None
        else:
            last_terminal_report = None

        sleep_time = dt - (time.time() - loop_start)
        if sleep_time > 0:
            time.sleep(sleep_time)

    if args_cli.show:
        cv2.destroyAllWindows()
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()