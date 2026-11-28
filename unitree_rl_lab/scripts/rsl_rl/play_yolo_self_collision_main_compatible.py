"""Walk the Stage 1 G1 policy to the banana, then reach, grasp, and lift it.

Uses the separate G1 self-collision-protection controller. This version does
not support carry retraction: run the affordance mission with
--stop_after_pickup until a collision-checked retract is implemented.

Run from unitree_rl_lab with --checkpoint /path/to/stage1.pt.
Use --show to display detections in a desktop session.
"""

import argparse
import json
import math
import sys
from importlib.metadata import version
from pathlib import Path

from isaaclab.app import AppLauncher

import cli_args

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--target", default="banana", help="YOLO class to approach.")
parser.add_argument("--yolo_model", default="yolov8n-seg.pt", help="YOLO weights file.")
parser.add_argument("--conf", type=float, default=0.25, help="Minimum YOLO confidence.")
parser.add_argument("--detect_every", type=int, default=5, help="Steps between detections.")
parser.add_argument("--show", action="store_true", help="Show the head camera and live affordance map.")
parser.add_argument("--inspire_urdf", help="Path to the G1 Inspire DFQ URDF in unitree_ros.")
parser.add_argument("--walk_only", action="store_true", help="Run the aisle demo with the original walking robot.")
parser.add_argument("--ik_diagnostic", action="store_true", help="Test one fixed-base grasp using the simulated banana pose.")
parser.add_argument("--record_pickup_trace", type=Path, help="Save a successful diagnostic's arm and finger commands for training.")
parser.add_argument("--pickup_debug", action="store_true", help="Print tracking errors and left-arm contacts during pickup.")
parser.add_argument("--stance_only", action="store_true", help="Use the affordance planner and Stage 1 to reach a stance, then stop.")
parser.add_argument("--stop_after_pickup", action="store_true", help="Verify floating-base pickup and stop before walking back.")
parser.add_argument("--fixed_standoff", action="store_true", help="Run the original fixed-offset walking and pickup baseline.")
parser.add_argument("--diagnostic_carry", action="store_true", help="Include the carry retract in a fixed-base diagnostic.")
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
if args.ik_diagnostic and (args.walk_only or args.show or args.target.strip().lower() != "banana"):
    parser.error("--ik_diagnostic tests the banana directly and cannot be combined with --walk_only or --show")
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
if args.aisle_obstacle and (not all(map(math.isfinite, args.aisle_obstacle))
                            or min(args.aisle_obstacle[2:]) <= 0):
    parser.error("--aisle_obstacle requires finite coordinates and positive dimensions")
args.enable_cameras = not args.ik_diagnostic
simulation_app = AppLauncher(args).app

import cv2
import gymnasium as gym
import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner
from ultralytics import YOLO

import isaaclab_tasks  # noqa: F401
import unitree_rl_lab.tasks  # noqa: F401
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.math import quat_apply
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from unitree_rl_lab.assets.robots.unitree import INSPIRE_LEFT_GRASP
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg
from shop_affordance import BLOCKED, OBSTACLE, TCP_OFFSET, UNKNOWN, FloorMap, ReachabilityMap
from shop_affordance import select_stance, yaw_rotation

TASK = "Unitree-G1-29dof-Velocity"
TARGET_SAMPLES = 2  # lock the target on the first detection with valid depth
TARGET_SPREAD_M = 0.15
SETTLE_SECONDS = 0.5
# Stop in the aisle in front of the object instead of walking straight at it (it sits inside the shelf).
APPROACH_STOP_M = 0.20  # how close to the approach spot counts as "there"


def detection_xyz(camera_data, result, max_depth=6.0):
    """Localize the highest-confidence detection with usable aligned depth."""
    if result.boxes is None:
        return None

    depth = camera_data.output["distance_to_image_plane"][0].squeeze(-1)
    depth = depth.cpu().numpy()
    height, width = depth.shape
    intrinsics = camera_data.intrinsic_matrices[0]
    polygons = result.masks.xy if result.masks is not None else None
    for index in result.boxes.conf.argsort(descending=True).tolist():
        if polygons is not None:
            mask = np.zeros(depth.shape, dtype=np.uint8)
            polygon = np.rint(polygons[index]).astype(np.int32)
            if len(polygon) < 3:
                continue
            cv2.fillPoly(mask, [polygon], 1)
            # Exclude edge pixels where depth can belong to the background.
            inner_mask = cv2.erode(mask, np.ones((3, 3), dtype=np.uint8))
            region = inner_mask if inner_mask.any() else mask
        else:
            # Box-only weights can use the central 40% of the detection.
            x1, y1, x2, y2 = result.boxes.xyxy[index].tolist()
            left = max(0, int(x1 + 0.3 * (x2 - x1)))
            right = min(width, math.ceil(x2 - 0.3 * (x2 - x1)))
            top = max(0, int(y1 + 0.3 * (y2 - y1)))
            bottom = min(height, math.ceil(y2 - 0.3 * (y2 - y1)))
            region = np.zeros(depth.shape, dtype=bool)
            region[top:bottom, left:right] = True

        rows, cols = np.nonzero(region & np.isfinite(depth) & (depth > 0.1) & (depth < max_depth))
        if len(rows) < 3:
            continue
        values = depth[rows, cols]
        z = float(np.median(values))
        u = float(np.median(cols))
        v = float(np.median(rows))
        # ROS camera coordinates use +Z forward, +X right, and +Y down.
        point_camera = torch.stack(
            (
                (u - intrinsics[0, 2]) * z / intrinsics[0, 0],
                (v - intrinsics[1, 2]) * z / intrinsics[1, 1],
                intrinsics.new_tensor(z),
            )
        )
        point_world = camera_data.pos_w[:1] + quat_apply(camera_data.quat_w_ros[:1], point_camera.unsqueeze(0))
        return point_world[0]
    return None


class BananaPickup:
    """Coordinate the left arm and Inspire fingers while PPO controls the remaining joints."""

    def __init__(self, env):
        # The manipulation controller lives alongside unitree_rl_lab in the SHOP checkout.
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        try:
            from manipulation.g1_arm_isaaclab_self_collision_protection import ArmConfig, G1LeftArmController, Phase
        finally:
            sys.path.pop(0)
        self.Phase = Phase
        self.arm_module = sys.modules[G1LeftArmController.__module__]
        self.robot = env.scene["robot"]
        self.banana = env.scene["target_object"]
        self.action = env.action_manager.get_term("JointPositionAction")
        self.command = env.command_manager.get_term("base_velocity")
        self.contact_sensor = env.scene["contact_forces"]
        self.arm_contact_ids, _ = self.contact_sensor.find_bodies(
            r"left_(shoulder|elbow|wrist).*|L_.*"
        )
        self.arm = G1LeftArmController(
            self.robot, config=ArmConfig(max_speed_rad_s=0.40, reach_tolerance_m=0.022, lift_m=0.09,
                                         torso_radius_m=0.07)
        )
        self.finger_ids = [self.robot.joint_names.index(name) for name in INSPIRE_LEFT_GRASP]
        self.closed = self.robot.data.joint_pos.new_tensor(list(INSPIRE_LEFT_GRASP.values())).unsqueeze(0)
        self.reset()

    def reset(self):
        self.arm.reset()
        self.start_height = None
        self.lift_hold = 0.0
        self.done_time = 0.0
        self.result_printed = False
        self.closure = 0.0
        self.debug_elapsed = 0.0
        self.peak_drift = self.closed.new_zeros(())

    def start(self, goal, heading, carry=False):
        direction = None
        if carry:
            xy = self.robot.data.root_pos_w[0, :2] - goal[:2]
            direction = torch.cat((xy / xy.norm().clamp_min(1e-6), xy.new_zeros(1)))
        # The self-collision controller takes (world_target, facing_yaw), unlike
        # the original controller on main which also accepted a carry vector.
        # Never silently discard a requested carry/retract trajectory.
        if carry:
            raise RuntimeError(
                "Self-collision arm does not implement carry retraction yet. "
                "Use --stop_after_pickup to test grasp + lift safely."
            )
        self.arm.start_pickup(goal, heading)
        self.action.begin_pickup([0])
        self.start_height = self.banana.data.root_pos_w[0, 2].item()
        print(f"[PICKUP] Reaching toward detected XYZ {goal.tolist()}.")

    def has_payload(self):
        fruit = self.banana.data.root_pos_w[0]
        center, _ = self.arm.grasp_pose_w()
        return (fruit[2].item() - self.start_height >= 0.045
                and (fruit - center).norm().item() < 0.13)

    def step(self, dt):
        if self.start_height is None:
            self.robot.set_joint_position_target(self.closed * 0.0, joint_ids=self.finger_ids)
            return

        phase_before = self.arm.phase
        _, q_target, phase = self.arm.step(dt)
        if phase != self.Phase.FAILED:
            self.closure = self.arm.finger_closure
        self.action.set_arm_targets([0], q_target)
        self.robot.set_joint_position_target(self.closed * self.closure, joint_ids=self.finger_ids)
        drift = (self.robot.data.root_pos_w[0, :2] - self.command.hold_xy_w[0]).norm()
        self.peak_drift = torch.maximum(self.peak_drift, drift)
        if phase != phase_before:
            print(f"[PICKUP] {phase.value}")
        if (args.pickup_debug or args.ik_diagnostic) and not self.result_printed:
            self.debug_elapsed += dt
            if self.debug_elapsed >= 0.5 or phase != phase_before:
                self.report_tracking(phase)
                self.debug_elapsed = 0.0
        if self.result_printed:
            return q_target
        if phase == self.Phase.FAILED:
            self.result_printed = True
            print(f"[PICKUP] {self.arm.failure_reason}. Peak base drift: {self.peak_drift.item():.3f} m.")
        elif phase == self.Phase.DONE:
            self.done_time += dt
            fruit = self.banana.data.root_pos_w[0]
            lift = fruit[2].item() - self.start_height
            holding = self.has_payload()
            self.lift_hold = self.lift_hold + dt if holding else 0.0
            if self.lift_hold >= 0.4 or self.done_time >= 2.0:
                status = "Picked up banana" if self.lift_hold >= 0.4 else "Grasp not verified"
                print(f"[PICKUP] {status}. Banana lift: {lift:.3f} m. Peak base drift: {self.peak_drift.item():.3f} m.")
                self.result_printed = True
        return q_target

    def report_tracking(self, phase):
        if self.arm.tracking_error is None:
            return
        pos, rot = self.arm.tracking_error
        lower, upper = self.robot.data.soft_joint_pos_limits[0, self.arm.joint_ids].unbind(dim=-1)
        q = self.arm.arm_q()
        near_limit = ((q - lower < 0.03) | (upper - q < 0.03)).sum().item()
        contact_peak = 0.0
        if self.arm_contact_ids:
            forces = self.contact_sensor.data.net_forces_w_history[0, :, self.arm_contact_ids]
            contact_peak = forces.norm(dim=-1).amax().item()
        yaw_error = math.remainder((self.command.hold_yaw_w[0] - self.command._root_yaw([0])[0]).item(), math.tau)
        clearance = getattr(self.arm, "safety_clearance_m", None)
        proximity = (f" torso_clearance~{clearance:.3f} m"
                     if clearance is not None else "")
        print(
            f"[PICKUP DEBUG] {phase.value} pos={pos:.3f} m rot={math.degrees(rot):.1f} deg "
            f"joints_near_limit={near_limit} arm_contact={contact_peak:.1f} N "
            f"peak_drift={self.peak_drift.item():.3f} m yaw_error={math.degrees(yaw_error):+.1f} deg{proximity}"
        )


def walk_to_detection(env, policy, model, target_class, pickup=None):
    """Acquire a stationary world target and let Stage 1 track it."""
    scene = env.unwrapped.scene
    camera = scene["head_camera"]
    robot = scene["robot"]
    command = env.unwrapped.command_manager.get_term("base_velocity")
    original_stop = command.cfg.stop_distance
    dt = env.unwrapped.step_dt

    obs = env.get_observations()
    if version("rsl-rl-lib").startswith("2.3."):
        obs, _ = obs

    samples = []
    goal = None
    nearby_xyz = None
    settled_time = 0.0
    arrived = False
    facing = False  # False = walking to the approach spot, True = turning to face the object
    approach_time = 0.0
    step = 0
    last_detection_frame = -1
    print(f"[YOLO] Waiting for {args.target}.")
    with torch.inference_mode():
        while simulation_app.is_running():
            if pickup is not None:
                pickup.step(dt)
            obs, _, dones, _ = env.step(policy(obs))
            step += 1
            if dones[0].item():
                goal = None
                nearby_xyz = None
                samples.clear()
                settled_time = 0.0
                arrived = False
                facing = False
                approach_time = 0.0
                command.cfg.stop_distance = original_stop
                last_detection_frame = -1
                if pickup is not None:
                    pickup.reset()
                print(f"[AISLE] Episode reset. Looking for {args.target} again.")
                continue

            close_to_goal = goal is not None and command.target_distance[0].item() < 0.65
            refine_grasp = pickup is not None and close_to_goal and not arrived
            if (goal is None or refine_grasp or args.show) and step % args.detect_every == 0:
                data = camera.data
                frame_number = camera.frame[0].item()
                if goal is None and frame_number == last_detection_frame:
                    continue
                last_detection_frame = frame_number
                rgb = data.output["rgb"][0, ..., :3].cpu().numpy()
                frame = np.ascontiguousarray(rgb[:, :, ::-1], dtype=np.uint8)
                result = model.predict(
                    frame, imgsz=max(frame.shape[:2]), classes=[target_class], conf=args.conf, verbose=False
                )[0]
                if args.show:
                    cv2.imshow("G1 head camera", result.plot())
                    cv2.waitKey(1)
                if goal is None:
                    point = detection_xyz(data, result)
                    if point is None or not torch.isfinite(point).all().item():
                        samples.clear()
                        continue
                    samples.append(point)
                    if len(samples) < TARGET_SAMPLES:
                        continue
                    points = torch.stack(samples)
                    candidate = points.median(dim=0).values
                    if (points[:, :2] - candidate[:2]).norm(dim=1).amax().item() > TARGET_SPREAD_M:
                        samples.pop(0)
                        continue

                    goal = candidate
                    # Walk to a spot in the aisle in front of the object (on the aisle side of it).
                    side = 1.0 if (goal[1] - scene.env_origins[0, 1]).item() >= 0.0 else -1.0
                    approach = goal[:2].clone()
                    approach[1] -= side * args.pickup_standoff
                    command.cfg.stop_distance = APPROACH_STOP_M
                    command.set_target_xy([0], approach)
                    print(f"[AISLE] Walking to the spot in front of it: XY={approach.tolist()}")
                    # The next command update supplies Stage 1's existing target and yaw observations.
                    dx, dy = (goal[:2] - robot.data.root_pos_w[0, :2]).tolist()
                    yaw = command._root_yaw([0]).item()
                    bearing = math.remainder(math.atan2(dy, dx) - yaw, math.tau)
                    print(
                        f"[YOLO] Locked {args.target}: r={math.hypot(dx, dy):.2f} m, "
                        f"theta={math.degrees(bearing):+.1f} deg, world XYZ={goal.tolist()}"
                    )
                elif refine_grasp:
                    point = detection_xyz(data, result)
                    if point is not None and (point - goal).norm().item() < 0.12:
                        nearby_xyz = point if nearby_xyz is None else torch.lerp(nearby_xyz, point, 0.35)

            if goal is not None and not arrived and not facing:
                # Step 1: walk to the approach spot. Once stopped there, aim at the object itself,
                # with a stop distance larger than the standoff so it only turns on the spot.
                distance = command.target_distance[0].item()
                xy_speed = robot.data.root_lin_vel_w[0, :2].norm().item()
                at_spot = distance <= command.cfg.stop_distance and xy_speed < 0.08
                approach_time = approach_time + dt if at_spot else 0.0
                if approach_time >= SETTLE_SECONDS:
                    facing = True
                    command.cfg.stop_distance = original_stop
                    command.set_target_xy([0], goal[:2])
                    print("[AISLE] In front of the shelf. Turning to face the object.")

            elif goal is not None and not arrived:
                # Step 2: turning to face the object, then settle and start the pickup.
                distance = command.target_distance[0].item()
                xy_speed = robot.data.root_lin_vel_w[0, :2].norm().item()
                yaw_error = abs(command.metrics["target_yaw_error"][0].item())
                yaw_rate = abs(robot.data.root_ang_vel_w[0, 2].item())
                if step % 50 == 0:
                    print(
                        f"[DEBUG] dist={distance:.2f} (need <= {command.cfg.stop_distance:.2f})  "
                        f"speed={xy_speed:.3f} (need < 0.05)  "
                        f"yaw_err={math.degrees(yaw_error):.1f} deg (need < 15)  "
                        f"yaw_rate={yaw_rate:.2f} (need < 0.3)"
                    )
                settled = (
                    distance <= command.cfg.stop_distance
                    and xy_speed < 0.05
                    and yaw_error < math.radians(15)
                    and yaw_rate < 0.3
                )
                settled_time = settled_time + dt if settled else 0.0
                if settled_time >= SETTLE_SECONDS:
                    arrived = True
                    print(f"[AISLE] Settled {distance:.3f} m from the detected point.")
                    if pickup is not None:
                        target = goal if nearby_xyz is None else nearby_xyz
                        dx, dy = (target[:2] - robot.data.root_pos_w[0, :2]).tolist()
                        heading = math.atan2(dy, dx)  # point the grasp at the banana even if the body is a few degrees off
                        pickup.start(target, heading)
                    if args.target == "banana":
                        # Simulation diagnostic only. Navigation uses RGB-D exclusively.
                        banana_xy = goal.new_tensor(env.unwrapped.cfg.scene.target_object.init_state.pos[:2])
                        banana_xy += scene.env_origins[0, :2]
                        banana_distance = (banana_xy - robot.data.root_pos_w[0, :2]).norm().item()
                        print(f"[AISLE] Distance to the banana USD origin: {banana_distance:.3f} m.")


def depth_points_world(data, stride):
    depth = data.output["distance_to_image_plane"][0].squeeze(-1)
    v, u = torch.meshgrid(
        torch.arange(0, depth.shape[0], stride, device=depth.device),
        torch.arange(0, depth.shape[1], stride, device=depth.device),
        indexing="ij",
    )
    z = depth[v, u]
    valid = torch.isfinite(z) & (z > 0.10) & (z < 6.0)
    z, u, v = z[valid], u[valid], v[valid]
    k = data.intrinsic_matrices[0]
    points = torch.stack(((u - k[0, 2]) * z / k[0, 0], (v - k[1, 2]) * z / k[1, 1], z), dim=-1)
    world = data.pos_w[0] + quat_apply(data.quat_w_ros[0].expand(len(points), 4), points)
    return world.cpu().numpy(), valid.cpu().numpy()


def show_affordance(floor, labels, sampled_pixels, depth_labels, image, robot_xy, route, stance):
    """Display the same grid the planner consumes, together with visible floor pixels."""
    palette = np.array(((35, 35, 35), (0, 150, 255), (35, 45, 230), (15, 20, 150)), dtype=np.uint8)
    camera_labels = np.zeros(sampled_pixels.shape, dtype=np.uint8)
    camera_labels[sampled_pixels] = depth_labels
    camera_labels = cv2.resize(camera_labels, image.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    visible = camera_labels != UNKNOWN
    image[visible] = (0.47 * image[visible] + 0.53 * palette[camera_labels[visible]]).astype(np.uint8)
    cv2.imshow("G1 head camera", image)

    observed = np.vstack((np.argwhere(labels != UNKNOWN), floor.cells(robot_xy)))
    lower = np.maximum(observed.min(axis=0) - 8, 0)
    upper = np.minimum(observed.max(axis=0) + 9, labels.shape)
    crop = labels[lower[0]:upper[0], lower[1]:upper[1]]
    grid = palette[crop.T[::-1]]
    scale = max(2, min(8, 650 // max(grid.shape[:2])))
    grid = cv2.resize(grid, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

    def pixel(xy):
        x, y = floor.cells(xy) - lower
        return int(x * scale + scale // 2), int((crop.shape[1] - 1 - y) * scale + scale // 2)

    if len(route):
        path = np.asarray([pixel(xy) for xy in (robot_xy, *route)], dtype=np.int32)
        cv2.polylines(grid, [path], False, (255, 255, 255), 2, cv2.LINE_AA)
    if stance is not None:
        xy = stance.xy
        heading = xy + 0.20 * np.array((math.cos(stance.yaw), math.sin(stance.yaw)))
        cv2.circle(grid, pixel(xy), 6, (255, 245, 0), -1)
        cv2.arrowedLine(grid, pixel(xy), pixel(heading), (255, 245, 0), 2, cv2.LINE_AA)
    cv2.circle(grid, pixel(robot_xy), 5, (255, 255, 255), -1)

    canvas = np.full((grid.shape[0] + 62, max(450, grid.shape[1]), 3), 28, dtype=np.uint8)
    canvas[62:, :grid.shape[1]] = grid
    for x, y, caption, color in (
        (12, 22, "Walkable floor", palette[1]), (212, 22, "Obstacle / clearance", palette[2]),
        (12, 47, "Selected grasp stance", (255, 245, 0)), (212, 47, "Robot / route", (255, 255, 255)),
    ):
        cv2.rectangle(canvas, (x, y - 12), (x + 12, y), tuple(map(int, color)), -1)
        cv2.putText(canvas, caption, (x + 20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.imshow("SHOP aisle affordances - press Q to exit", canvas)
    return cv2.waitKey(1) & 0xFF == ord("q")


def torso_pose(arm):
    robot = arm.robot
    torso_xyz = robot.data.body_link_pos_w[0, arm.torso_id]
    quat = robot.data.body_link_quat_w[0, arm.torso_id]
    basis = torch.eye(3, device=quat.device, dtype=quat.dtype)
    return torso_xyz.cpu().numpy(), quat_apply(quat.expand(3, 4), basis).T.cpu().numpy()


@torch.inference_mode()
def run_affordance_mission(env, policy, model, target_class, pickup, urdf):
    """Walk to a verified stance, pick up, and carry the banana back to the spawn point."""
    from collections import deque

    scene = env.unwrapped.scene
    robot, command, arm = pickup.robot, pickup.command, pickup.arm
    camera = scene["head_camera"]
    dt = env.unwrapped.step_dt
    origin = scene.env_origins[0].cpu().numpy()
    command.cfg.stop_distance = 0.09
    pregrasp = pickup.arm_module.PRE_GRASP.numpy()
    if args.stance_only:
        # The same stance and kinematic checks are used for the full mission.
        print("[SHOP] Stance-only validation.")
    limits = robot.data.soft_joint_pos_limits[0, arm.joint_ids].cpu().numpy()
    reach = ReachabilityMap(urdf, [robot.joint_names[i] for i in arm.joint_ids], limits, pregrasp)
    foot_ids, _ = pickup.contact_sensor.find_bodies(r"(left|right)_ankle_roll_link")
    if len(foot_ids) != 2:
        raise RuntimeError("Expected left and right ankle-roll contact bodies")
    foot_links = [robot.body_names.index(f"{side}_ankle_roll_link") for side in ("left", "right")]
    masses = robot.root_physx_view.get_masses()[0].to(robot.data.root_pos_w)

    floor = FloorMap(origin[:2])
    start = robot.data.root_pos_w[0, :2].cpu().numpy().copy()
    start_yaw = command._root_yaw([0])[0].item()
    scan_headings = deque(start_yaw + math.radians(offset) for offset in (0, 45, -45, 85, -85, 160, -150))
    samples = deque(maxlen=3)
    pending = deque()
    rejected = []
    target = None
    stance = None
    state = "scan"
    settled = 0.0
    target_yaw = scan_headings.popleft()
    last_frame = -1
    last_plan_frame = -1
    scan_started_frame = -1
    lost_time = 0.0
    fk_checked = False
    step = 0
    last_detection_step = -args.detect_every
    command.set_target_xy([0], robot.data.root_pos_w[0, :2].clone(), target_yaw)
    obs = env.get_observations()
    if version("rsl-rl-lib").startswith("2.3."):
        obs, _ = obs

    def send(xy, yaw):
        command.set_target_xy([0], robot.data.root_pos_w.new_tensor(xy), float(yaw))

    def send_waypoint(final_yaw):
        waypoint = pending.popleft()
        if pending:
            delta = pending[0] - waypoint
            send(waypoint, math.atan2(delta[1], delta[0]))
        else:
            send(waypoint, final_yaw)

    while simulation_app.is_running():
        pickup.step(dt)
        obs, _, dones, _ = env.step(policy(obs))
        step += 1
        if dones[0].item():
            if state == "parked":
                return
            raise RuntimeError(f"SHOP episode ended during {state}")
        if not fk_checked:
            torso_xyz, torso_basis = torso_pose(arm)
            expected_point, expected_basis, _, _ = reach.fk(arm.arm_q().cpu().numpy())
            wrist_xyz = robot.data.body_link_pos_w[0, arm.wrist_id]
            wrist_quat = robot.data.body_link_quat_w[0, arm.wrist_id]
            measured = wrist_xyz + quat_apply(wrist_quat, wrist_xyz.new_tensor(TCP_OFFSET))
            actual_basis = quat_apply(wrist_quat.expand(3, 4), torch.eye(3, device=wrist_quat.device)).T
            if (np.linalg.norm(torso_xyz + torso_basis @ expected_point - measured.cpu().numpy()) > 0.025
                    or np.linalg.norm(torso_basis @ expected_basis - actual_basis.cpu().numpy()) > 0.12):
                raise RuntimeError("Inspire URDF FK disagrees with the simulated wrist/TCP pose")
            fk_checked = True
        xy = robot.data.root_pos_w[0, :2].cpu().numpy().copy()
        yaw = command._root_yaw([0])[0].item()
        yaw_error = abs(math.remainder(target_yaw - yaw, math.tau))
        stopped = (command.target_distance[0].item() <= command.cfg.stop_distance
                   and robot.data.root_lin_vel_w[0, :2].norm().item() < 0.06
                   and abs(robot.data.root_ang_vel_w[0, 2].item()) < 0.25)
        settled = settled + dt if stopped and (pending or yaw_error < math.radians(11)) else 0.0

        frame_number = camera.frame[0].item()
        if state in ("scan", "outbound", "refine", "parked") and frame_number != last_frame:
            last_frame = frame_number
            data = camera.data
            points, sampled_pixels = depth_points_world(data, stride=4)
            floor.observe(points, xy, origin[2])
            labels = floor.labels() if args.show or state == "outbound" else None
            can_detect = step - last_detection_step >= args.detect_every
            detect = can_detect and (state in ("scan", "refine")
                                     or (state == "outbound" and np.linalg.norm(xy - stance.xy) < 0.7))
            image = None
            if detect or args.show:
                rgb = data.output["rgb"][0, ..., :3].cpu().numpy()
                image = np.ascontiguousarray(rgb[:, :, ::-1], dtype=np.uint8)
            if detect:
                last_detection_step = step
                result = model.predict(image, imgsz=max(image.shape[:2]), classes=[target_class],
                                       conf=args.conf, verbose=False)[0]
                if args.show:
                    image = result.plot()
                point = detection_xyz(data, result)
                if point is not None:
                    point = point.cpu().numpy()
                    if target is None or np.linalg.norm(point - target) < 0.18:
                        samples.append((frame_number, point))
            route = []
            if state == "outbound":
                active_waypoint = command.target_pos_w[0].cpu().numpy()
                route = [active_waypoint, *pending]
                cells = floor.segment_cells(xy, active_waypoint)
                stance_cell = floor.cells(stance.xy)
                blocked = (labels[tuple(cells[floor.valid(cells)].T)] >= BLOCKED).any()
                if blocked or labels[tuple(stance_cell)] >= BLOCKED:
                    print("[SHOP] New obstacle or clearance conflict. Replanning from the current position.")
                    pending.clear()
                    route = []
                    stance = None
                    scan_headings = deque(yaw + math.radians(angle) for angle in (-35, 35))
                    scan_started_frame = -1
                    target_yaw = yaw
                    send(xy, yaw)
                    settled = 0.0
                    state = "scan"
            if args.show and show_affordance(
                floor, labels, sampled_pixels, floor.depth_labels(points, origin[2], labels),
                image, xy, route, stance,
            ):
                return

        if state == "scan":
            if settled < SETTLE_SECONDS or frame_number == last_plan_frame:
                continue
            if scan_started_frame < 0:
                scan_started_frame = frame_number
            if frame_number - scan_started_frame < 3:
                continue
            last_plan_frame = frame_number
            if len(samples) >= 2:
                points = np.stack([point for _, point in samples])
                candidate = np.median(points, axis=0)
                if np.max(np.linalg.norm(points - candidate, axis=1)) <= TARGET_SPREAD_M:
                    target = candidate
            if target is not None:
                torso_xyz, torso_basis = torso_pose(arm)
                body_to_torso = yaw_rotation(-yaw) @ (torso_xyz - np.r_[xy, 0.0])
                torso_in_heading = yaw_rotation(-yaw) @ torso_basis
                occupied = np.asarray(list(floor.points.values())).reshape(-1, 3)
                home = arm.arm_q().cpu().numpy()

                def score(pose_xy, pose_yaw, grasp_yaw):
                    heading_basis = yaw_rotation(pose_yaw)
                    return reach.check_grasp(
                        target, grasp_yaw, np.r_[pose_xy, 0.0] + heading_basis @ body_to_torso,
                        heading_basis @ torso_in_heading, pregrasp, occupied, home, pose_xy
                    )

                shelf_yaw = math.copysign(math.pi / 2, target[1] - origin[1])
                projected = reach.project_stances(target, shelf_yaw, body_to_torso, torso_in_heading)
                stance = select_stance(xy, target, shelf_yaw, floor.routes(xy), score,
                                       rejected, args.pickup_standoff, projected)
            if stance is not None:
                print(f"[SHOP] Stance {stance.xy.round(3).tolist()}, yaw={math.degrees(stance.yaw):.1f} deg, "
                      f"grasp yaw={math.degrees(stance.grasp_yaw):.1f} deg, {len(stance.route)} waypoint(s).")
                pending.extend(stance.route)
                target_yaw = stance.yaw
                send_waypoint(target_yaw)
                settled = 0.0
                state = "outbound"
            elif scan_headings:
                target_yaw = scan_headings.popleft()
                send(xy, target_yaw)
                settled = 0.0
                scan_started_frame = -1
            else:
                raise RuntimeError("No reachable stance with an observed walking route to the banana")

        elif state in ("outbound", "return"):
            if state == "return":
                lost_time = 0.0 if pickup.has_payload() else lost_time + dt
                if lost_time > 0.25:
                    command.hold_position([0])
                    raise RuntimeError("Banana slipped during the return leg")
            if settled < SETTLE_SECONDS:
                continue
            if pending:
                send_waypoint(target_yaw)
                settled = 0.0
            elif state == "outbound":
                state = "refine"
                scan_started_frame = frame_number
            else:
                command.hold_position([0])
                print("[SHOP] Mission successful: returned to spawn with the banana.")
                return

        elif state == "refine" and frame_number - scan_started_frame >= 4:
            foot_forces = pickup.contact_sensor.data.net_forces_w_history[0, :, foot_ids]
            both_feet = (foot_forces.norm(dim=-1).amax(dim=0) > 15.0).all().item()
            com = ((robot.data.body_com_pos_w[0] * masses[:, None]).sum(dim=0) / masses.sum()).cpu().numpy()
            feet = robot.data.body_link_pos_w[0, foot_links].cpu().numpy()
            ground_frame = yaw_rotation(yaw)
            projected = (com @ ground_frame)[:2]
            foot_xy = (feet @ ground_frame)[:, :2]
            sole_allowance = np.array((0.06, 0.025))
            supported = ((projected >= foot_xy.min(axis=0) - sole_allowance)
                         & (projected <= foot_xy.max(axis=0) + sole_allowance)).all()
            if settled < SETTLE_SECONDS or not both_feet or not supported:
                continue
            fresh = [point for frame, point in samples if frame > scan_started_frame]
            if len(fresh) < 2 and frame_number - scan_started_frame < 10:
                continue
            grasp = np.median(fresh, axis=0) if fresh else None
            torso_xyz, torso_basis = torso_pose(arm)
            occupied = np.asarray(list(floor.points.values())).reshape(-1, 3)
            quality = None if grasp is None else reach.check_grasp(
                grasp, stance.grasp_yaw, torso_xyz, torso_basis, pregrasp,
                occupied, arm.arm_q().cpu().numpy(), xy,
            )
            if quality is None:
                rejected.append(stance.xy)
                stance = None
                scan_headings = deque(yaw + math.radians(angle) for angle in (-30, 30))
                scan_started_frame = frame_number
                state = "scan"
                continue
            if args.stance_only:
                command.hold_position([0])
                print("[SHOP] Stance validated from the actual stopped pose.")
                if args.show:
                    state = "parked"
                    continue
                return
            pickup.start(robot.data.root_pos_w.new_tensor(grasp), stance.grasp_yaw,
                         carry=not args.stop_after_pickup)
            state = "pickup"

        elif state == "pickup":
            if pickup.peak_drift.item() > 0.15:
                raise RuntimeError("Base drift exceeded 0.15 m during pickup")
            if not pickup.result_printed:
                continue
            if pickup.lift_hold < 0.4:
                raise RuntimeError("Pickup failed before return")
            if args.stop_after_pickup:
                print("[SHOP] Floating-base pickup verified.")
                return
            path = floor.routes(xy).path(start)
            if path is None:
                raise RuntimeError("No observed return route to the starting point")
            pending.extend(path)
            target_yaw = start_yaw
            send_waypoint(target_yaw)
            settled = 0.0
            state = "return"
            print("[SHOP] Pickup verified. Walking back with the banana.")


@torch.inference_mode()
def run_ik_diagnostic(env, heading):
    env.reset()
    pickup = BananaPickup(env)
    if not pickup.robot.is_fixed_base:
        raise RuntimeError("IK diagnostic requires a fixed-base Inspire articulation")
    zeros = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
    dt = env.step_dt
    for _ in range(math.ceil(SETTLE_SECONDS / dt)):
        env.step(zeros)
    pickup.start(pickup.banana.data.root_pos_w[0], heading, carry=args.diagnostic_carry)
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
    # Explicitly reject the carry path until it is implemented in this controller.
    # 'fixed_standoff' performs a pickup without a return mission.
    if args.diagnostic_carry:
        raise ValueError("--diagnostic_carry is unsupported by the self-collision controller")
    if not (args.walk_only or args.ik_diagnostic or args.stance_only
            or args.fixed_standoff or args.stop_after_pickup):
        raise ValueError(
            "The self-collision controller currently ends at LIFT. "
            "Add --stop_after_pickup; return/carry needs a separate controller update."
        )
    if not args.walk_only and args.target != "banana":
        raise ValueError("Pickup is configured for banana. Use --walk_only to approach another class.")
    env_cfg = parse_env_cfg(TASK, device=args.device, entry_point_key="play_env_cfg_entry_point")
    checkpoint = retrieve_file_path(args.checkpoint) if args.checkpoint else None
    env_cfg.enable_aisle(pickup=not args.walk_only, obstacle=args.aisle_obstacle)
    if not args.walk_only:
        env_cfg.enable_inspire(args.inspire_urdf, checkpoint)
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
        pickup = None if args.walk_only else BananaPickup(env.unwrapped)
        if args.walk_only or args.fixed_standoff:
            walk_to_detection(env, policy, model, target_class, pickup)
        else:
            run_affordance_mission(env, policy, model, target_class, pickup, env_cfg.scene.robot.spawn.asset_path)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        if args.show:
            cv2.destroyAllWindows()
        simulation_app.close()
