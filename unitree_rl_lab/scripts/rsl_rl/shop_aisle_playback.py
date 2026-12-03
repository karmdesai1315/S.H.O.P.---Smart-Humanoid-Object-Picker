"""Shared Stage 1 aisle playback. The caller provides its detector and pickup controller."""

import json
import math
from importlib.metadata import version

import cv2
import numpy as np
import torch
from isaaclab.utils.math import quat_apply

from shop_affordance import APPROACH_Z, ReachabilityMap, build_stance_region, yaw_rotation

TARGET_SAMPLES = 2
TARGET_SPREAD_M = 0.15
SETTLE_SECONDS = 1.5
APPROACH_STOP_M = 0.20
# Stop this many grid rows (4.5 cm each) inside the stance area instead of on its outer edge.
# On the edge the robot ends up ~0.57 m from the apple and the arm can't get over the shelf.
# 2 rows puts it ~0.46 m away, about where the fixed-base pickup (and the training trace) was recorded.
STOP_INSET_ROWS = 1
# how long it must stand inside the stop area before it starts turning (kept short: it sways at the edge)
ARRIVE_SECONDS = 0.5
# must face the shelf within this before the arm starts. 15 let it stop ~13 deg off, which swings the
# left shoulder ~10 cm toward the shelf and sends the hand under it
SETTLE_YAW_DEG = 8.0
# Stand where the working fixed-base pickup stood (--diagnostic_stance 2.13 0.34 90 with the apple at x=2.0):
# 13 cm along the aisle so the apple is in front of the LEFT shoulder, ~0.46 m back from the detected point,
# facing straight at the shelf. Centred on the apple the left arm had to reach across the body.
SIDE_OFFSET_M = 0.17
STANDOFF_M = 0.50
STOP_RADIUS_M = 0.05    # counts as "at the spot" within this distance
FACE_RADIUS_M = 0.15    # while turning, only give up if it wanders further than this
# The camera point is on the visible front/top of the apple. In sim it sits ~3.4 cm in front of and ~6 cm above
# the point the working fixed-base grasp aims at, so shift it before handing it to the arm.
APPLE_GRASP_SHIFT_Y = 0.034
APPLE_GRASP_DROP_Z = 0.06
# While carrying the apple back, turn and walk gently (a ~3 rad/s spin flings the apple out).
# The legs ignore the turn-rate command and swing round to face wherever the target is,
# so we move the target slowly instead.
# Turn: stay in the same "hold" mode the legs used during the pickup (stand on the spot), and
# swing the held heading round at CARRY_TURN_RATE with the target just in front of the robot.
# A far-away target with no walking (what we did before) made it shuffle backwards and sway.
# Walk: straight to the start point itself, the same way it walks to the shelf, so it slows down
# and stops on its own near the end. (A target kept 0.5 m ahead didn't slow it down: it walked at
# ~0.9 m/s, then ran ~1 m past the start when told to stop.)
CARRY_TURN_RATE = 0.3       # rad/s, about 90 deg in 5 s
CARRY_TURN_TARGET_M = 0.3   # m, target distance in front while turning
HOME_STOP_M = 0.30          # counts as delivered within this distance of the start



def spot_mask(region, spot_xy, radius):
    """Stance-grid cells within radius of one spot (always at least the nearest cell)."""
    centers = region.origin + (np.indices(region.mask.shape).transpose(1, 2, 0) + 0.5) * region.resolution
    dist = np.linalg.norm(centers - np.asarray(spot_xy), axis=-1)
    return (dist <= radius) | (dist == dist.min())


def inner_stop_mask(region, side):
    """The stance area minus its outer rows (the side facing the middle of the aisle)."""
    rows = np.flatnonzero(region.mask.any(axis=0))
    k = min(STOP_INSET_ROWS, len(rows) - 1)
    outer = rows[:k] if side > 0 else rows[len(rows) - k:]
    stop = region.mask.copy()
    stop[:, outer] = False
    return stop, k


def detection_xyz(camera_data, result, max_depth=6.0, env_id=0):
    """Localize the highest-confidence detection with usable aligned depth."""
    if result.boxes is None:
        return None

    depth = camera_data.output["distance_to_image_plane"][env_id].squeeze(-1)
    depth = depth.cpu().numpy()
    height, width = depth.shape
    intrinsics = camera_data.intrinsic_matrices[env_id]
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
        point_world = camera_data.pos_w[env_id:env_id + 1] + quat_apply(camera_data.quat_w_ros[env_id:env_id + 1], point_camera.unsqueeze(0))
        return point_world[0]
    return None



@torch.inference_mode()
def run_fixed_base_pickup(env, pickup_factory, heading, args, simulation_app):
    """Run one physical grasp with the pelvis locked and no walking policy."""
    env.reset()
    pickup = pickup_factory(env)
    if not pickup.robot.is_fixed_base:
        raise RuntimeError("Fixed-base pickup requires a fixed-base Inspire articulation")
    zeros = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
    dt = env.step_dt

    def step_sim():
        _, _, terminated, timed_out, _ = env.step(zeros)
        return bool(terminated[0].item() or timed_out[0].item())

    for _ in range(math.ceil(SETTLE_SECONDS / dt)):
        if not simulation_app.is_running():
            return
        if step_sim():
            raise RuntimeError("Fixed-base scene reset before the grasp started")

    data = pickup.object.data
    # The apple asset's mass center is a better grasp reference than its USD origin.
    target = data.root_com_pos_w[0].clone()
    print("[PICKUP] Base locked. Starting automatic reach, close, and lift.")
    pickup.start(target, heading, carry=args.diagnostic_carry)
    samples = []
    while simulation_app.is_running():
        q_target = pickup.step(dt)
        if args.record_pickup_trace:
            samples.append(torch.cat((q_target, q_target.new_tensor([pickup.closure]))))
        if pickup.result_printed:
            if pickup.lift_hold < 0.4:
                reason = pickup.arm.failure_reason or "object did not stay lifted near the hand"
                raise RuntimeError(f"Fixed-base grasp failed in {pickup.arm.phase.value}: {reason}")
            if args.record_pickup_trace:
                with args.record_pickup_trace.open("x", encoding="utf-8") as file:
                    json.dump({"dt": dt, "samples": torch.stack(samples).cpu().tolist()}, file)
                print(f"[PICKUP] Saved training trace to {args.record_pickup_trace}")
            if not args.headless and not args.record_pickup_trace:
                print("[PICKUP] Lift verified. Holding the object in view.")
                while simulation_app.is_running():
                    if step_sim():
                        return
                    pickup.step(dt)
                    if not pickup.has_payload():
                        print("[PICKUP] Object slipped after the verified lift.")
                        return
            return
        if step_sim():
            raise RuntimeError("Fixed-base scene reset before the grasp completed")


def walk_to_detection(env, policy, model, target_class, pickup, urdf, args, simulation_app, detection_xyz,
                      *, grasp_height=0.0, approach_height=APPROACH_Z, grasp_retreat=0.0, approach_retreat=0.0,
                      stance_lift_m=None, return_home=False, pickup_policy=None):
    """Acquire a stationary world target and let Stage 1 track it."""
    scene = env.unwrapped.scene
    camera = scene["head_camera"]
    robot = scene["robot"]
    command = env.unwrapped.command_manager.get_term("base_velocity")
    original_stop = command.cfg.stop_distance
    dt = env.unwrapped.step_dt
    home = robot.data.root_pos_w[0, :2].clone()
    return_phase = None
    carry_yaw = 0.0  # direction of the slowly turning target during the return turn
    anchor_xy = None  # where the robot stands while it turns round
    return_settle = 0.0
    lost_time = 0.0
    origin = scene.env_origins[0].cpu().numpy()
    floor_z = float(origin[2])
    reach = None
    draw = None
    obstacle = None
    if urdf is not None:
        arm = pickup.arm
        limits = robot.data.soft_joint_pos_limits[0, arm.joint_ids].cpu().numpy()
        reach = ReachabilityMap(urdf, [robot.joint_names[i] for i in arm.joint_ids],
                                limits, pickup.arm_module.PRE_GRASP.numpy())
        scene_cfg = env.unwrapped.cfg.scene
        left, right = scene_cfg.left_board_0, scene_cfg.right_board_0
        aisle_bounds = np.array((right.init_state.pos[1] + right.spawn.size[1] / 2,
                                 left.init_state.pos[1] - left.spawn.size[1] / 2)) + origin[1]
        if args.aisle_obstacle:
            x, y, size_x, size_y, _ = args.aisle_obstacle
            obstacle = (origin[:2] + (x, y), np.array((size_x, size_y)) / 2)
        draw = stance_debug_draw(args.headless)

    obs = env.get_observations()
    if version("rsl-rl-lib").startswith("2.3."):
        obs, _ = obs

    samples = []
    goal = None
    nearby_xyz = None
    approach = None
    region = None
    rejected_target = None
    settled_time = 0.0
    arrived = False
    facing = False  # False = walking to the approach spot, True = turning to face the object
    approach_time = 0.0
    out_of_stance_time = 0.0
    step = 0
    last_detection_frame = -1
    print(f"[YOLO] Waiting for {args.target}.")
    with torch.inference_mode():
        while simulation_app.is_running():
            if pickup is not None:
                pickup.step(dt)
                if args.stop_after_pickup and pickup.result_printed:
                    if pickup.lift_hold < 0.4:
                        raise RuntimeError("Floating-base pickup was not verified")
                    return
            # walk, turn and settle with the walking policy, then hand the legs to the balance policy
            # for the arm motion (and the walk back) once the robot has settled at the stance
            active_policy = pickup_policy if (pickup_policy is not None and arrived) else policy
            obs, _, dones, _ = env.step(active_policy(obs))
            step += 1
            if dones[0].item():
                goal = None
                nearby_xyz = None
                approach = None
                region = None
                rejected_target = None
                draw_stance_region(draw, None, floor_z)
                samples.clear()
                settled_time = 0.0
                arrived = False
                facing = False
                approach_time = 0.0
                return_phase = None
                return_settle = lost_time = 0.0
                home = robot.data.default_root_state[0, :2] + scene.env_origins[0, :2]
                command.cfg.stop_distance = original_stop
                last_detection_frame = -1
                if pickup is not None:
                    pickup.reset()
                print(f"[AISLE] Episode reset. Looking for {args.target} again.")
                continue

            if return_home and pickup is not None and pickup.result_printed:
                if return_phase is None:
                    if pickup.lift_hold < 0.4:
                        raise RuntimeError("Floating-base pickup failed before return")
                    command.clear_stop_region()
                    command.cfg.stop_distance = 0.20
                    carry_yaw = command._root_yaw([0])[0].item()  # start from the way it faces now
                    anchor_xy = robot.data.root_pos_w[0, :2].clone()
                    return_phase = "turn"
                    print("[SHOP] Lift and retract verified. Turning toward the start.")
                root_xy = robot.data.root_pos_w[0, :2]
                to_home = home - root_xy
                home_dist = to_home.norm().item()
                turn_left = 0.0
                if return_phase == "turn":
                    # stand still on the anchor in hold mode (as during the pickup) and swing the held
                    # heading round slowly, with the target a short way in front in that direction
                    home_yaw = math.atan2((home - anchor_xy)[1].item(), (home - anchor_xy)[0].item())
                    turn_left = math.remainder(home_yaw - carry_yaw, math.tau)
                    step_turn = CARRY_TURN_RATE * dt
                    carry_yaw += max(-step_turn, min(step_turn, turn_left))
                    ahead = anchor_xy.new_tensor((math.cos(carry_yaw), math.sin(carry_yaw)))
                    command.target_pos_w[0] = anchor_xy + CARRY_TURN_TARGET_M * ahead
                    command.hold_xy_w[0] = anchor_xy
                    command.hold_yaw_w[0] = carry_yaw
                    command.holding[0] = True
                elif return_phase == "walk":
                    # only switch to standing still once it has slowed down inside the stop zone by itself
                    slow = robot.data.root_lin_vel_w[0, :2].norm().item() < 0.10
                    return_settle = return_settle + dt if command.target_reached[0].item() and slow else 0.0
                    if return_settle >= 0.5:
                        command.hold_position([0])  # stand still on the spot, same hold mode as the pickup
                        return_phase = "stop"
                        return_settle = 0.0
                        print(f"[SHOP] At the start ({home_dist:.2f} m away). Stopping.")
                # while carrying, only check the apple is still at the hand. The pickup check also wants it
                # 4.5 cm above where it sat on the shelf, but the hand bobs up and down while the robot
                # turns and walks, so that failed with the apple still in the hand.
                apple_gap = (pickup.fruit.data.root_pos_w[0] - pickup.arm.grasp_pose_w()[0]).norm().item()
                held = apple_gap < 0.13
                lost_time = 0.0 if held else lost_time + dt
                if lost_time >= 0.5:
                    fruit = pickup.fruit.data.root_pos_w[0]
                    center, _ = pickup.arm.grasp_pose_w()
                    print(f"[RETURN] Lost the apple: {(fruit[2].item() - pickup.start_height) * 100:.1f} cm above its start, "
                          f"{(fruit - center).norm().item() * 100:.1f} cm from the hand, "
                          f"yaw_rate={robot.data.root_ang_vel_w[0, 2].item():+.2f} rad/s, "
                          f"speed={robot.data.root_lin_vel_w[0, :2].norm().item():.2f}")
                    raise RuntimeError("Apple dropped during return")
                speed = robot.data.root_lin_vel_w[0, :2].norm().item()
                yaw_rate = robot.data.root_ang_vel_w[0, 2].abs().item()
                yaw_err = command.metrics["target_yaw_error"][0].item()
                if step % 25 == 0:
                    apple_up = pickup.fruit.data.root_pos_w[0, 2].item() - pickup.start_height
                    moved = (root_xy - anchor_xy).norm().item()
                    print(f"[RETURN] {return_phase}: {home_dist:.2f} m from start, moved {moved:.2f} m, "
                          f"target still to turn {math.degrees(turn_left):+.0f} deg, "
                          f"yaw_err={math.degrees(yaw_err):+.0f} deg, "
                          f"yaw_rate={yaw_rate:.2f}, speed={speed:.2f}, apple {apple_up * 100:.1f} cm up, "
                          f"{apple_gap * 100:.1f} cm from the hand, held={held}")
                if return_phase == "turn":
                    # done once the target has finished turning and the robot faces it (no need to stand
                    # perfectly still first, it sways a little with the apple held up)
                    facing_home = abs(turn_left) < math.radians(1) and abs(yaw_err) < math.radians(8)
                    return_settle = return_settle + dt if facing_home else 0.0
                    if return_settle >= 0.5:
                        command.set_target_xy([0], home)  # walk to the start itself, like walking to the shelf
                        return_phase = "walk"
                        return_settle = 0.0
                        print("[SHOP] Facing the start. Walking back.")
                elif return_phase == "stop":
                    return_settle = return_settle + dt if held and home_dist <= HOME_STOP_M else 0.0
                    if return_settle >= SETTLE_SECONDS:
                        print(f"[SHOP] Delivered the apple to the start ({home_dist:.2f} m away).")
                        return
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

                    side = 1.0 if (candidate[1] - scene.env_origins[0, 1]).item() >= 0.0 else -1.0
                    approach = candidate[:2].clone()
                    approach[1] -= side * args.pickup_standoff
                    if reach is not None:
                        point_w = candidate.cpu().numpy()
                        if rejected_target is not None and np.linalg.norm(point_w - rejected_target) < 0.045:
                            samples.pop(0)
                            continue
                        torso_xyz, torso_basis = torso_pose(pickup.arm)
                        root_xy = robot.data.root_pos_w[0, :2].cpu().numpy()
                        world_to_heading = yaw_rotation(-command._root_yaw([0])[0].item())
                        region = build_stance_region(
                            reach, point_w, approach.cpu().numpy(), floor_z,
                            world_to_heading @ (torso_xyz - np.r_[root_xy, floor_z]),
                            world_to_heading @ torso_basis, aisle_bounds,
                            pickup.arm.cfg.lift_m if stance_lift_m is None else stance_lift_m, obstacle,
                            grasp_height=grasp_height, approach_height=approach_height,
                            grasp_retreat=grasp_retreat, approach_retreat=approach_retreat,
                        )
                        if region is None:
                            rejected_target = point_w
                            samples.pop(0)
                            print(f"[SHOP] Detected {args.target}. No feasible stance cells for this target.")
                            continue
                        # stand like the working fixed-base pickup: apple in front of the left shoulder, facing the shelf
                        approach = candidate[:2].clone()
                        approach[0] += side * SIDE_OFFSET_M
                        approach[1] -= side * STANDOFF_M
                        face_xy = approach.new_tensor((approach[0].item(), candidate[1].item()))
                        stop_mask = spot_mask(region, approach.cpu().numpy(), STOP_RADIUS_M)
                        face_mask = spot_mask(region, approach.cpu().numpy(), FACE_RADIUS_M)
                        command.set_stop_region(stop_mask, region.origin, region.resolution)
                        draw_stance_region(draw, region, floor_z)
                        print(f"[SHOP] Stance map: {np.count_nonzero(region.mask)} reachable floor cells. "
                              f"Stopping edge: {np.count_nonzero(region.stop_mask)} cells, "
                              f"{region.outward_shift * 100:.1f} cm farther out.")
                    goal = candidate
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
                # Keep the original walk-then-face handoff and substitute the stance mask for arrival.
                xy_speed = robot.data.root_lin_vel_w[0, :2].norm().item()
                at_spot = command.target_reached[0].item() and xy_speed < 0.08
                approach_time = approach_time + dt if at_spot else max(0.0, approach_time - 0.5 * dt)
                if step % 100 == 0:
                    spot_dist = (approach - robot.data.root_pos_w[0, :2]).norm().item()
                    print(f"[WALK] {spot_dist:.2f} m from the stop spot, in stop area={command.target_reached[0].item()}, "
                          f"speed={xy_speed:.3f}")
                if approach_time >= ARRIVE_SECONDS:
                    facing = True
                    out_of_stance_time = 0.0
                    command.cfg.stop_distance = original_stop
                    if region is not None:
                        # The stopping edge is a single row of cells (one cell wide). Every small step while
                        # turning left it and sent the robot back to walking, so it circled. While turning,
                        # count the whole reachable stance area instead (the arm can reach from anywhere in it).
                        command.set_stop_region(face_mask, region.origin, region.resolution)
                    # face straight at the shelf (not at the apple), like the fixed-base pickup
                    face_target = face_xy if region is not None else goal[:2]
                    command.set_target_xy([0], face_target, turn_only=region is not None)
                    print("[AISLE] In front of the shelf. Turning to face the object.")

            elif goal is not None and not arrived:
                # Face the object using the original bearing. Recover the stance if turning drifts outside it.
                in_stance = command.target_reached[0].item()
                # only give up on the turn if it has really left the stance area (not a one-step wobble)
                out_of_stance_time = 0.0 if in_stance else out_of_stance_time + dt
                if region is not None and out_of_stance_time >= SETTLE_SECONDS:
                    facing = False
                    command.set_stop_region(stop_mask, region.origin, region.resolution)
                    approach_time = settled_time = 0.0
                    command.cfg.stop_distance = APPROACH_STOP_M
                    command.set_target_xy([0], approach)
                    continue
                distance = command.target_distance[0].item()
                xy_speed = robot.data.root_lin_vel_w[0, :2].norm().item()
                yaw_error = abs(command.metrics["target_yaw_error"][0].item())
                yaw_rate = abs(robot.data.root_ang_vel_w[0, 2].item())
                if step % 50 == 0:
                    print(
                        f"[DEBUG] dist={distance:.2f} in_stance={in_stance}  "
                        f"speed={xy_speed:.3f} (need < 0.08)  "
                        f"yaw_err={math.degrees(yaw_error):.1f} deg (need < {SETTLE_YAW_DEG:.0f})  "
                        f"yaw_rate={yaw_rate:.2f} (need < 0.5)"
                    )
                # a little looser than before: the policy sways while standing, which kept this from passing
                settled = (
                    in_stance
                    and xy_speed < 0.08
                    and yaw_error < math.radians(SETTLE_YAW_DEG)
                    and yaw_rate < 0.5
                )
                settled_time = settled_time + dt if settled else 0.0
                if settled_time >= SETTLE_SECONDS:
                    arrived = True
                    print(f"[AISLE] Settled {distance:.3f} m from the detected point.")
                    if args.stance_only:
                        command.hold_position([0])
                        print("[SHOP] Stance validated from the actual stopped pose.")
                    elif pickup is not None:
                        target = goal if nearby_xyz is None else nearby_xyz
                        dx, dy = (target[:2] - robot.data.root_pos_w[0, :2]).tolist()
                        heading = math.atan2(dy, dx)
                        if region is not None:
                            heading = side * math.pi / 2  # straight at the shelf, like the fixed-base pickup
                        if args.target == "apple":
                            # aim where the working fixed-base grasp aims, not at the visible surface point
                            target = target + target.new_tensor((0.0, side * APPLE_GRASP_SHIFT_Y, -APPLE_GRASP_DROP_Z))
                        pickup.start(target, heading)
                    if args.target == "apple":
                        # Simulation diagnostic only. Navigation uses RGB-D exclusively.
                        object_xy = goal.new_tensor(env.unwrapped.cfg.scene.target_object.init_state.pos[:2])
                        object_xy += scene.env_origins[0, :2]
                        object_distance = (object_xy - robot.data.root_pos_w[0, :2]).norm().item()
                        print(f"[AISLE] Distance to the {args.target} USD origin: {object_distance:.3f} m.")


def stance_debug_draw(headless):
    """Draw viewport-only floor markings so the RGB-D sensor sees the original scene."""
    if headless:
        return None
    try:
        import omni.kit.app

        manager = omni.kit.app.get_app().get_extension_manager()
        manager.set_extension_enabled_immediate("isaacsim.util.debug_draw", True)
        from isaacsim.util.debug_draw import _debug_draw
    except (ImportError, RuntimeError) as error:
        print(f"[SHOP] Viewport stance overlay unavailable: {error}")
        return None
    return _debug_draw.acquire_debug_draw_interface()


def draw_stance_region(draw, region, floor_z):
    if draw is None:
        return
    draw.clear_lines()
    if region is None:
        return
    centers = region.centers()
    # Two strokes per cell give a floor patch without a rendered scene prim.
    half = region.resolution / 2
    z = floor_z + 0.008
    starts = [(float(x - half), float(y + row * half), z) for x, y in centers for row in (-0.5, 0.5)]
    ends = [(float(x + half), float(y + row * half), z) for x, y in centers for row in (-0.5, 0.5)]
    draw.draw_lines(starts, ends, [(1.0, 0.42, 0.02, 1.0)] * len(starts), [4.0] * len(starts))


def torso_pose(arm):
    robot = arm.robot
    torso_xyz = robot.data.body_link_pos_w[0, arm.torso_id]
    quat = robot.data.body_link_quat_w[0, arm.torso_id]
    basis = torch.eye(3, device=quat.device, dtype=quat.dtype)
    return torso_xyz.cpu().numpy(), quat_apply(quat.expand(3, 4), basis).T.cpu().numpy()