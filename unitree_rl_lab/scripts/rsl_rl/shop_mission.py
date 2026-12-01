"""SHOP training for walking to a reachable stance and for the full apple round trip."""

from collections import Counter, deque
from importlib import import_module
import math

import numpy as np
import torch
from isaaclab.managers import EventTermCfg, RewardTermCfg, TerminationTermCfg
from isaaclab.utils.math import quat_apply
from ultralytics import YOLO
from unitree_rl_lab.assets.robots.unitree import g1_inspire_cfg

from shop_affordance import ReachabilityMap, build_stance_region, yaw_rotation
from shop_aisle_playback import SETTLE_SECONDS, TARGET_SPREAD_M, detection_xyz
from shop_contact_pickup import (
    ARM_NAMES, FruitPickup, Phase, PRE_GRASP, STANCE_LIFT_M, STANCE_PARAMETERS,
    configure_contact_grasp, contact_training_options,
)

SCAN, WALK, FACE, GRASP, RETRACT, TURN_HOME, RETURN = range(7)
HOME_RADIUS = 0.20
WALK_APPLE_X = 3.0
MILESTONES = {"stance": 5.0, "lift": 15.0, "delivery": 40.0, "drop": -50.0}


def configure_mission(cfg, checkpoint, urdf, *, walk_only):
    """Add the aisle and configure the requested SHOP training phases."""
    module = import_module("unitree_rl_lab.tasks.locomotion.robots.g1.29dof.velocity_env_cfg")
    num_envs = cfg.scene.num_envs
    episode_length = cfg.episode_length_s
    push_robot = cfg.events.push_robot
    yaw_gain = cfg.commands.base_velocity.yaw_gain
    arm_urdf = g1_inspire_cfg(urdf).spawn.asset_path
    module.RobotPlayEnvCfg.enable_aisle(cfg)
    cfg.scene.num_envs = num_envs
    cfg.scene.replicate_physics = False  # Separate collision groups for each aisle's assets.
    cfg.scene.contact_forces.prim_path = "{ENV_REGEX_NS}/Robot/.*"
    cfg.commands.base_velocity.debug_vis = False
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.5, 0.5)
    cfg.events.reset_shop_mission = EventTermCfg(func=reset_mission, mode="reset")
    cfg.terminations.shop_end = TerminationTermCfg(func=update_mission)
    # Keep the walking reward parameters and use the planned strip as the stop zone.
    cfg.rewards.target_distance.func = target_distance_reward
    cfg.rewards.target_stop.func = target_stop_reward
    cfg.rewards.target_heading.func = target_heading_reward
    if walk_only:
        # Extend the middle shelf so the apple has support on both sides of x=3 m.
        cfg.scene.left_board_1 = module.board(+1, 1, length=3.0)
        cfg.scene.target_object = module.grocery_item("TargetApple", "013_apple.usd", +1, 1, WALK_APPLE_X)
        cfg.episode_length_s = episode_length
        cfg.events.push_robot = push_robot
        cfg.commands.base_velocity.yaw_gain = yaw_gain
        cfg.commands.base_velocity.stop_yaw_at_target = True
        cfg.rewards.gait.params["use_target_distance"] = False
        return arm_urdf

    # Keep manipulation and the full-mission overrides available for round-trip training.
    cfg.enable_inspire(arm_urdf, checkpoint)
    cfg.commands.base_velocity.stop_distance = HOME_RADIUS
    cfg.episode_length_s = 40.0
    cfg.events.physics_material = None
    cfg.events.add_base_mass = None
    cfg.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)
    cfg.observations.policy.enable_corruption = False
    cfg.rewards.gait.params["use_target_distance"] = False
    configure_contact_grasp(cfg)
    cfg.terminations.apple_dropped = TerminationTermCfg(func=drop_done)
    cfg.rewards.target_distance.weight *= 0.6
    cfg.rewards.pickup_drift = RewardTermCfg(func=pickup_stability, weight=-1.5)
    for name, amount in MILESTONES.items():
        setattr(cfg.rewards, f"shop_{name}", RewardTermCfg(
            func=milestone_reward, weight=amount, params={"event": name},
        ))
    for term in ("joint_vel", "joint_acc", "action_rate", "dof_pos_limits", "energy", "joint_deviation_arms"):
        old = getattr(cfg.rewards, term)
        setattr(cfg.rewards, term, RewardTermCfg(func=controlled_joint_cost, weight=old.weight, params={"term": term}))
    cfg.rewards.undesired_contacts.func = body_contact_cost
    # The drop event has its own termination term and penalty.
    return arm_urdf


class ShopMission:
    def __init__(self, env, urdf, model_path, confidence, detect_every, *, walk_only):
        self.env = env
        self.walk_only = walk_only
        self.robot = env.scene["robot"]
        self.apple = env.scene["target_object"]
        self.camera = env.scene["head_camera"]
        self.command = env.command_manager.get_term("base_velocity")
        self.action = env.action_manager.get_term("JointPositionAction")
        self.dt = env.step_dt
        self.n = env.num_envs
        self.model = YOLO(model_path)
        self.apple_class = next((index for index, name in self.model.names.items() if name == "apple"), None)
        if self.apple_class is None:
            raise ValueError(f"YOLO model {model_path!r} does not contain apple")
        self.confidence = confidence
        self.detect_every = detect_every
        self.tick = 0
        arm_joints = [self.robot.joint_names.index(f"left_{name}_joint") for name in ARM_NAMES]
        self.torso_id = self.robot.body_names.index("torso_link")
        limits = self.robot.data.soft_joint_pos_limits[0, arm_joints].cpu().numpy()
        self.reach = ReachabilityMap(urdf, [self.robot.joint_names[j] for j in arm_joints],
                                     limits, PRE_GRASP.numpy())
        self.left_arm_ids = arm_joints
        self.contacts = env.scene["contact_forces"]
        self.foot_ids, _ = self.contacts.find_bodies(r".*ankle_roll.*")
        if len(self.foot_ids) != 2:
            raise RuntimeError("SHOP needs two ankle contact bodies")
        if not walk_only:
            options = contact_training_options()
            self.pickups = [FruitPickup(env, options, i, verbose=False) for i in range(self.n)]
            self.arms = [pickup.arm for pickup in self.pickups]
            self.finger_ids = self.pickups[0].finger_ids
            self.closed = self.pickups[0].closed
            self.finger_contact_ids, _ = self.contacts.find_bodies(r"L_.*")
            if not self.finger_contact_ids:
                raise RuntimeError("SHOP round trip needs Inspire left finger contact bodies")
        self.origins = env.scene.env_origins.cpu().numpy()
        self.samples = [deque(maxlen=2) for _ in range(self.n)]
        self.regions = [None] * self.n
        self.stop_centers = [None] * self.n
        self.fresh_refinements = [None] * self.n
        self.frame = [-1] * self.n
        ref = self.robot.data.root_pos_w
        self.phase = torch.zeros(self.n, dtype=torch.long, device=env.device)
        self.start = self.robot.data.default_root_state[:, :2] + env.scene.env_origins[:, :2]
        self.goal = ref.new_zeros((self.n, 3))
        self.approach = ref.new_zeros((self.n, 2))
        self.apple_initial_z = ref.new_zeros(self.n)
        self.payload_offset = ref.new_zeros((self.n, 3))
        self.phase_time = ref.new_zeros(self.n)
        self.settle = ref.new_zeros(self.n)
        self.slip_time = ref.new_zeros(self.n)
        self.failed = torch.zeros_like(self.phase, dtype=torch.bool)
        self.events = {name: torch.zeros_like(self.failed) for name in MILESTONES}
        self.counts = Counter()

    def reset(self, ids):
        self.phase[ids] = SCAN
        self.phase_time[ids] = self.settle[ids] = self.slip_time[ids] = 0
        self.failed[ids] = False
        for event in self.events.values():
            event[ids] = False
        if not self.walk_only:
            finger_targets = self.closed.new_zeros((len(ids), len(self.finger_ids)))
            self.robot.set_joint_position_target(finger_targets, joint_ids=self.finger_ids, env_ids=ids)
        for i in ids.tolist():
            if not self.walk_only:
                self.pickups[i].reset()
            self.samples[i].clear()
            self.regions[i] = self.stop_centers[i] = self.fresh_refinements[i] = None
            self.frame[i] = -1

    def target_reached(self):
        xy = self.robot.data.root_pos_w[:, :2]
        reached = self.command.target_distance <= HOME_RADIUS
        for i in ((self.phase >= WALK) & (self.phase <= FACE)).nonzero().flatten().tolist():
            mask, origin, resolution = self.regions[i]
            cell = ((xy[i] - origin) / resolution).floor().long()
            x, y = cell.unbind()
            nx, ny = mask.shape
            reached[i] = (x >= 0) & (y >= 0) & (x < nx) & (y < ny) & mask[x.clamp(0, nx-1), y.clamp(0, ny-1)]
        return reached

    def _phase(self, ids, phase):
        self.phase[ids] = phase
        self.phase_time[ids] = self.settle[ids] = 0

    def _mark(self, name, ids):
        self.events[name][ids] = True
        self.counts[name] += len(ids)

    def _set_stance(self, i, point):
        robot = self.robot
        origin = self.origins[i]
        torso_xyz = robot.data.body_link_pos_w[i, self.torso_id].cpu().numpy()
        torso_quat = robot.data.body_link_quat_w[i, self.torso_id]
        axes = torch.eye(3, device=torso_quat.device, dtype=torso_quat.dtype)
        torso_basis = quat_apply(torso_quat.expand(3, 4), axes).T.cpu().numpy()
        root_xy = robot.data.root_pos_w[i, :2].cpu().numpy()
        inverse_heading = yaw_rotation(-self.command._root_yaw([i])[0].item())
        goal = point.cpu().numpy()
        side = math.copysign(1.0, goal[1] - origin[1])
        region = build_stance_region(
            self.reach, goal, goal[:2] - (0.0, side * 0.45), origin[2],
            inverse_heading @ (torso_xyz - np.r_[root_xy, origin[2]]), inverse_heading @ torso_basis,
            origin[1] + np.array((-0.7, 0.7)), STANCE_LIFT_M, **STANCE_PARAMETERS,
        )
        if region is None:
            self.counts["no_stance"] += 1
            self.failed[i] = True
            return
        origin_t = point.new_tensor(region.origin)
        mask = torch.from_numpy(region.stop_mask).to(device=point.device)
        self.regions[i] = (mask, origin_t, region.resolution)
        self.stop_centers[i] = origin_t + (mask.nonzero().to(point.dtype) + 0.5) * region.resolution
        self.goal[i] = point
        self.approach[i] = point.new_tensor(region.approach)
        self.command.set_target_xy([i], self.approach[i])
        self._phase([i], WALK)
        self.counts["target_locked"] += 1

    def _perceive(self):
        phase = self.phase.tolist()
        nearby = (self.command.target_distance <= 0.65).tolist()
        active = [
            i for i, state in enumerate(phase)
            if state == SCAN or (not self.walk_only and (state == FACE or (state == WALK and nearby[i])))
        ]
        if not active:
            return
        data = self.camera.data
        frame = self.camera.frame.tolist()
        ids = [i for i in active if frame[i] > 0 and self.frame[i] != frame[i]]
        if not ids:
            return
        images = data.output["rgb"][ids, ..., :3].cpu().numpy()
        images = [np.ascontiguousarray(image[..., ::-1], dtype=np.uint8) for image in images]
        results = self.model.predict(images, classes=[self.apple_class], conf=self.confidence,
                                     imgsz=max(images[0].shape[:2]), verbose=False)
        self.counts["camera_frames"] += len(ids)
        for i, result in zip(ids, results, strict=True):
            self.frame[i] = frame[i]
            point = detection_xyz(data, result, env_id=i)
            valid = point is not None and torch.isfinite(point).all().item()
            if not valid:
                self.samples[i].clear()
                continue
            self.counts["yolo_hits"] += 1
            if phase[i] == SCAN:
                self.samples[i].append(point)
                if len(self.samples[i]) == 2:
                    first, latest = self.samples[i]
                    if (first[:2] - latest[:2]).norm().item() <= TARGET_SPREAD_M:
                        self._set_stance(i, torch.minimum(first, latest))
            elif (point - self.goal[i]).norm().item() < 0.12:
                previous = self.fresh_refinements[i]
                self.fresh_refinements[i] = point if previous is None else torch.lerp(previous, point, 0.35)

    def update(self):
        self.tick += 1
        for event in self.events.values():
            event.zero_()
        xy = self.robot.data.root_pos_w[:, :2]
        self.phase_time += self.dt
        if self.tick % self.detect_every == 0:
            self._perceive()
        speed = self.robot.data.root_lin_vel_w[:, :2].norm(dim=-1)
        yaw_rate = self.robot.data.root_ang_vel_w[:, 2].abs()
        upright = self.robot.data.projected_gravity_b[:, 2] < -0.9
        foot_contacts = self.contacts.data.net_forces_w_history[:, :, self.foot_ids].norm(dim=-1)
        two_feet = (foot_contacts.amax(dim=1) > 15.0).all(dim=1)
        stopped = (speed < 0.05) & (yaw_rate < 0.3) & upright & two_feet
        scan_timeout = (self.phase == SCAN) & (self.phase_time >= 5.0) & ~self.failed
        self.counts["scan_timeout"] += int(scan_timeout.count_nonzero().item())
        self.failed |= scan_timeout
        reached = self.target_reached()
        yaw = self.command._root_yaw(slice(None))
        delta = self.command.target_pos_w - xy
        yaw_err = (torch.atan2(delta[:, 1], delta[:, 0]) - yaw + math.pi).remainder(math.tau) - math.pi
        phase = self.phase.clone()
        stable = (
            ((phase == WALK) & reached & (speed < 0.08)) |
            ((phase == FACE) & reached & stopped & (yaw_err.abs() < math.radians(15))) |
            ((phase == TURN_HOME) & stopped & (yaw_err.abs() < math.radians(20))) |
            ((phase == RETURN) & reached & stopped)
        )
        locomoting = (phase == WALK) | (phase == FACE) | (phase >= TURN_HOME)
        self.settle[locomoting] = torch.where(stable, self.settle + self.dt, 0.0)[locomoting]
        ready = stable & (self.settle >= SETTLE_SECONDS)
        ids = (ready & (phase == WALK)).nonzero().flatten()
        self.command.set_target_xy(ids, self.goal[ids, :2], turn_only=True)
        self._phase(ids, FACE)
        ids = ((phase == FACE) & ~reached).nonzero().flatten()
        self.command.set_target_xy(ids, self.approach[ids])
        self._phase(ids, WALK)
        if self.walk_only:
            arrived = ready & (phase == FACE)
            self.counts["stance"] += int(arrived.count_nonzero().item())
            return self.failed | arrived

        # Round trip continues from the settled stance through grasping and delivery.
        for i in (ready & (phase == FACE)).nonzero().flatten().tolist():
            point = self.fresh_refinements[i]
            if point is None:
                point = self.goal[i]
            dx, dy = (point[:2] - xy[i]).tolist()
            self.pickups[i].start(point, math.atan2(dy, dx))
            self.apple_initial_z[i] = self.apple.data.root_com_pos_w[i, 2]
            self._mark("stance", [i])
            self._phase([i], GRASP)
        for i in ((phase >= GRASP) & ~self.failed).nonzero().flatten().tolist():
            pickup = self.pickups[i]
            pickup.step(self.dt)
            arm_phase = pickup.arm.phase
            self.counts["tactile_samples"] += 1
            self.counts["tactile_contacts"] += int(pickup.last_apple_contact >= 0.1)
            if arm_phase == Phase.FAILED:
                self.failed[i] = True
                self.counts["ik_failed"] += 1
                if self.counts["ik_failed"] <= 4:
                    print(f"[SHOP] env {i}: {self.arms[i].failure_reason}")
                continue
            point = self.apple.data.root_com_pos_w[i]
            tcp, wrist = self.arms[i].grasp_pose_w()
            if phase[i] == GRASP:
                held = bool(((point[2] - self.apple_initial_z[i] >= 0.045) &
                             ((point - tcp).norm() < 0.13)).item())
                if arm_phase in (Phase.RETRACT, Phase.DONE):
                    self.settle[i] = (self.settle[i] + self.dt) if held else 0.0
                    if self.settle[i] >= 0.4:
                        inverse_wrist = wrist.clone()
                        inverse_wrist[1:] *= -1
                        self.payload_offset[i] = quat_apply(inverse_wrist, point - tcp)
                        self._mark("lift", [i])
                        self._phase([i], RETRACT)
                if self.phase_time[i] >= 24.0:
                    self.failed[i] = True
                    self.counts["lift_timeout"] += 1
                continue
            expected = tcp + quat_apply(wrist, self.payload_offset[i])
            held = bool(((point - expected).norm() < 0.08).item()) and point[2].item() > self.origins[i, 2] + 0.12
            self.slip_time[i] = 0.0 if held else self.slip_time[i] + self.dt
            if self.slip_time[i] >= 0.15:
                self._mark("drop", [i])
                continue
            if phase[i] == RETRACT and arm_phase == Phase.DONE:
                self.command.set_target_xy([i], self.start[i], turn_only=True)
                self._phase([i], TURN_HOME)
                self.counts["carry_ready"] += 1
            elif phase[i] == TURN_HOME and ready[i]:
                self.command.set_target_xy([i], self.start[i])
                self._phase([i], RETURN)
            elif phase[i] == RETURN and ready[i] and held:
                self._mark("delivery", [i])
        return self.failed | self.events["delivery"]


def reset_mission(env, env_ids):
    if getattr(env, "shop_mission", None) is not None:
        env.shop_mission.reset(env_ids)


def update_mission(env):
    mission = getattr(env, "shop_mission", None)
    return env.episode_length_buf < 0 if mission is None else mission.update()


def drop_done(env):
    mission = getattr(env, "shop_mission", None)
    return env.episode_length_buf < 0 if mission is None else mission.events["drop"]


def milestone_reward(env, event):
    mission = getattr(env, "shop_mission", None)
    if mission is None:
        return env.episode_length_buf.float() * 0
    # Isaac Lab multiplies each reward term by step_dt. Preserve event magnitudes.
    return mission.events[event].float() / env.step_dt


def target_distance_reward(env, beta, command_name="base_velocity"):
    mission = env.shop_mission
    command = env.command_manager.get_term(command_name)
    stop_distance = command.cfg.stop_distance
    distance = (command.target_distance - stop_distance).clamp_min(0.0)
    xy = mission.robot.data.root_pos_w[:, :2]
    for i in ((mission.phase == WALK) | (mission.phase == FACE)).nonzero().flatten().tolist():
        center_delta = (mission.stop_centers[i] - xy[i]).abs()
        distance[i] = (center_delta - mission.regions[i][2] / 2).clamp_min(0).norm(dim=-1).min()
    distance = torch.where(command.holding, 0.0, distance)
    return torch.exp(-beta * (distance + stop_distance).square()) * (mission.phase != SCAN)


def target_stop_reward(env, std, command_name="base_velocity"):
    command = env.command_manager.get_term(command_name)
    mission = env.shop_mission
    body_speed = command._error_in_yaw_frame(
        mission.robot.data.root_lin_vel_w[:, :2], command._root_yaw(slice(None)),
    )
    error = body_speed - command.command[:, :2] * command.holding.unsqueeze(-1)
    return torch.exp(-error.square().sum(dim=1) / std**2) * (
        (command.target_reached | command.holding) & (mission.phase != SCAN)
    )


def target_heading_reward(env, std, command_name="base_velocity"):
    command = env.command_manager.get_term(command_name)
    mission = env.shop_mission
    yaw = command._root_yaw(slice(None))
    delta = command.target_pos_w - mission.robot.data.root_pos_w[:, :2]
    bearing = torch.atan2(delta[:, 1], delta[:, 0])
    bearing = torch.where(command.holding, command.hold_yaw_w, bearing)
    error = (bearing - yaw + math.pi).remainder(math.tau) - math.pi
    active = (mission.phase == FACE) | (mission.phase == TURN_HOME) | command.holding
    return torch.exp(-error.square() / std**2) * active


def pickup_stability(env):
    m = env.shop_mission
    robot, cmd = m.robot, m.command
    xy = (robot.data.root_pos_w[:, :2] - cmd.hold_xy_w).norm(dim=-1) / 0.05
    speed = robot.data.root_lin_vel_w[:, :2].norm(dim=-1) / 0.10
    yaw = (cmd._root_yaw(slice(None)) - cmd.hold_yaw_w + math.pi).remainder(math.tau) - math.pi
    tilt_rate = robot.data.root_ang_vel_b[:, :2].norm(dim=-1) / 0.35
    return (xy.square() + speed.square() + (yaw / 0.15).square() + tilt_rate.square()).clamp(max=16) * cmd.holding


def controlled_joint_cost(env, term):
    mission = env.shop_mission
    data = mission.robot.data
    if term == "action_rate":
        cost = (env.action_manager.action - env.action_manager.prev_action).square()
        ids = mission.action._arm_columns
    else:
        limits = data.soft_joint_pos_limits
        position = data.joint_pos
        values = {
            "joint_vel": data.joint_vel.square,
            "joint_acc": data.joint_acc.square,
            "energy": lambda: (data.applied_torque * data.joint_vel).abs(),
            "dof_pos_limits": lambda: (limits[..., 0] - position).clamp_min(0) +
                                       (position - limits[..., 1]).clamp_min(0),
            "joint_deviation_arms": lambda: (position - data.default_joint_pos).abs(),
        }
        cost = values[term]()
        ids = mission.left_arm_ids
        if term == "joint_deviation_arms":
            arms = [i for i, name in enumerate(mission.robot.joint_names)
                    if name.startswith(("left_", "right_")) and any(
                        part in name for part in ("shoulder", "elbow", "wrist"))]
            cost = cost[:, arms]
            ids = [arms.index(i) for i in mission.left_arm_ids]
    total = cost.sum(dim=1) - cost[:, ids].sum(dim=1) * mission.action.active
    if term not in ("action_rate", "joint_deviation_arms"):
        total -= cost[:, mission.finger_ids].sum(dim=1)
    return total


def body_contact_cost(env, threshold, sensor_cfg):
    mission = env.shop_mission
    forces = mission.contacts.data.net_forces_w_history
    touching = forces.norm(dim=-1).amax(dim=1) > threshold
    excluded = touching[:, mission.finger_contact_ids].sum(dim=1) * mission.action.active
    return touching[:, sensor_cfg.body_ids].sum(dim=1) - excluded


def smoke_rollout(env, runner, mission, steps):
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    obs = env.get_observations()
    if isinstance(obs, tuple):
        obs = obs[0]
    finish = "stance" if mission.walk_only else "delivery"
    with torch.inference_mode():
        for _ in range(steps):
            obs, reward, _, _ = env.step(policy(obs))
            if not torch.isfinite(reward).all().item():
                raise RuntimeError("SHOP smoke rollout produced non-finite rewards")
            if mission.counts[finish]:
                break
    print(f"[SHOP SMOKE] {dict(mission.counts)}")
    required = ("camera_frames", "yolo_hits", "target_locked", "stance")
    if not mission.walk_only:
        required += ("tactile_contacts", "lift", "carry_ready", "delivery")
    missing = [name for name in required if not mission.counts[name]]
    if missing:
        raise RuntimeError(f"SHOP smoke did not verify: {', '.join(missing)}")
