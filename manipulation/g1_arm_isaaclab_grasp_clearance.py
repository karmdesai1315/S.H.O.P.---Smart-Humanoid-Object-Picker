"""Unitree G1 left-arm controller for integration into an existing Isaac Lab loop.

SIMULATION ONLY. This module does NOT step the simulator, alter other joints,
apply torques, or command hardware. The host supplies an Articulation, timestep,
and either a torso-frame wrist point or a world-frame grasp point (meters).

The returned joint-position targets must be merged with the host's existing
whole-body command. Host owns locomotion, actuator gains, scene collision monitoring,
and simulation stepping. NOT validated against a specific G1 USD asset.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional
import torch

ARM_NAMES = (
    "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
    "wrist_roll", "wrist_pitch", "wrist_yaw",
)
# Original motor indices 15..21 are NOT Isaac Lab joint indices.
PRE_GRASP = torch.tensor([0.50, 0.0, 0.0, -0.70, 0.0, -0.05, 0.0])
REACH_REFERENCE = torch.tensor([-0.75, 0.20, 0.0, 0.35, 0.0, 0.10, 0.0])


class Phase(str, Enum):
    IDLE = "IDLE"
    PRE_GRASP = "PRE_GRASP"
    APPROACH = "APPROACH"
    REACH = "REACH"
    CLOSE = "CLOSE"
    LIFT = "LIFT"
    RETRACT = "RETRACT"
    RETURN_PRE_GRASP = "RETURN_PRE_GRASP"
    RETURN_HOME = "RETURN_HOME"
    DONE = "DONE"
    FAILED = "FAILED"


@dataclass
class ArmConfig:
    damping: float = 0.05
    max_ik_step_rad: float = 0.05
    max_speed_rad_s: float = 0.45
    reach_tolerance_m: float = 0.010
    joint_tolerance_rad: float = 0.09
    lift_m: float = 0.05
    retract_m: float = 0.10
    settle_s: float = 0.3
    stage_timeout_s: float = 12.0
    pregrasp_duration_s: float = 2.0
    return_duration_s: float = 3.0

    # Conservative PROXY geometry, not USD mesh collision detection.
    # Tune these with the actual G1 asset while watching safety_clearance_m.
    torso_radius_m: float = 0.12
    arm_radius_m: float = 0.045
    torso_safety_margin_m: float = 0.025
    torso_warning_margin_m: float = 0.035
    avoidance_share: float = 0.55  # Fraction of joint rate reserved for null-space avoidance.

    # Shelf apple grasp: the detected object center is NOT the palm target.
    # Retreat along approach heading (away from the shelf/fruit) and stay above
    # the center so the virtual grasp center does not drive through the fruit.
    # These are initial, experimental values: tune against the actual Inspire TCP.
    grasp_retreat_m: float = 0.045
    grasp_height_m: float = 0.035
    approach_retreat_m: float = 0.090
    approach_height_m: float = 0.020
    close_hold_s: float = 1.25
    grasp_pitch_rad: float = 0.0  # tilt the fingertips down (+) so the palm faces the fruit more
    lift_back_m: float = 0.0  # (unused now that LIFT retreats in joint space; kept so old configs still load)
    lift_duration_s: float = 3.0  # time to retreat from the grasp back to the approach pose
    grasp_side_m: float = 0.0  # shift the grasp sideways along the shelf, in metres (+ = robot's left)
    retract_after_lift: bool = False  # after LIFT, slide the hand (and the object) straight back out of the shelf by retract_m



def _rotation_inverse(q_wxyz: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """Rotate world-frame vector into local frame; q=[w,x,y,z]."""
    w = q_wxyz[..., :1]
    xyz = q_wxyz[..., 1:]
    t = 2.0 * torch.cross(xyz, vector, dim=-1)
    return vector - w * t + torch.cross(xyz, t, dim=-1)


class G1LeftArmController:
    """Single-environment (env_id) left-arm controller, no simulator ownership."""

    def __init__(self, robot, env_id: int = 0, config: Optional[ArmConfig] = None):
        self.robot = robot
        self.env_id = env_id
        self.cfg = config or ArmConfig()
        self.device = robot.data.joint_pos.device
        self.dtype = robot.data.joint_pos.dtype
        self.joint_ids = self._find_arm_joints()
        self.torso_id = self._find_body("torso_link")
        self.wrist_id = self._find_body("left_wrist_yaw_link")
        # Only for the pickup self-proximity monitor. Names must match this USD.
        self.elbow_id = self._find_body("left_elbow_link")
        self.pelvis_id = self._find_body("pelvis")
        self.phase = Phase.IDLE
        self.elapsed = 0.0
        self.stable = 0.0
        self._last_command = self.arm_q().clone()
        self._phase_start = self._last_command.clone()
        self._home = self._last_command.clone()
        self._reach_xyz = None
        self._target_xyz = None
        self._failure_reason = None
        self._pickup_world = None
        self.tracking_error = None
        self.safety_clearance_m = None  # Proxy surface-to-surface clearance, meters.
        self.safety_link = None
        self.grasp_target_w = None
        self._close_hold_q = None

    def _find_arm_joints(self):
        names = list(self.robot.joint_names)
        ids = []
        for short in ARM_NAMES:
            expected = f"left_{short}_joint"
            matches = [i for i, name in enumerate(names) if name == expected]
            if len(matches) != 1:
                raise ValueError(f"Expected one '{expected}' in Isaac Lab articulation; got {matches}. Available: {names}")
            ids.append(matches[0])
        return ids

    def _find_body(self, name):
        matches = [i for i, actual in enumerate(self.robot.body_names) if actual == name]
        if len(matches) != 1:
            raise ValueError(f"Body '{name}' missing/ambiguous. Available: {self.robot.body_names}")
        return matches[0]

    def arm_q(self):
        return self.robot.data.joint_pos[self.env_id, self.joint_ids].clone()

    def _limits(self):
        # Isaac Lab joint limits are (num_envs, num_joints, 2).
        lim = self.robot.data.soft_joint_pos_limits[self.env_id, self.joint_ids]
        return lim[:, 0], lim[:, 1]

    def _clip(self, q):
        lower, upper = self._limits()
        return torch.maximum(lower, torch.minimum(upper, q))

    def wrist_xyz_torso(self):
        d = self.robot.data
        torso_p = d.body_pos_w[self.env_id, self.torso_id]
        torso_q = d.body_quat_w[self.env_id, self.torso_id]
        wrist_p = d.body_pos_w[self.env_id, self.wrist_id]
        return _rotation_inverse(torso_q, wrist_p - torso_p)

    def _jacobian_torso(self):
        jac = self.robot.root_physx_view.get_jacobians()
        offset = jac.shape[-1] - self.robot.num_joints
        if offset not in (0, 6):
            raise RuntimeError(f"Unexpected PhysX Jacobian joint offset {offset}")
        body_offset = len(self.robot.body_names) - jac.shape[1]
        wrist_row = self.wrist_id - body_offset
        torso_row = self.torso_id - body_offset
        if wrist_row < 0 or wrist_row >= jac.shape[1]:
            raise RuntimeError("Wrist body has no valid PhysX Jacobian row")
        cols = [j + offset for j in self.joint_ids]
        jw = jac[self.env_id, wrist_row, :3, :][:, cols]
        if torso_row >= 0:
            jt = jac[self.env_id, torso_row, :3, :][:, cols]
            jw = jw - jt
        # Rotation of torso with respect to arm joints is normally zero.
        # If a custom articulation violates this, extend the relative Jacobian.
        torso_q = self.robot.data.body_quat_w[self.env_id, self.torso_id]
        return torch.stack([_rotation_inverse(torso_q, jw[:, i]) for i in range(7)], dim=1)

    def _ik_command(self, xyz_target, dt):
        error = xyz_target - self.wrist_xyz_torso()
        J = self._jacobian_torso()
        regularizer = (self.cfg.damping ** 2) * torch.eye(3, device=self.device, dtype=self.dtype)
        dq = J.T @ torch.linalg.solve(J @ J.T + regularizer, error)
        dq = dq.clamp(-self.cfg.max_ik_step_rad, self.cfg.max_ik_step_rad)
        dq = dq.clamp(-self.cfg.max_speed_rad_s * dt, self.cfg.max_speed_rad_s * dt)
        return self._clip(self.arm_q() + dq), float(torch.linalg.norm(error).item())

    def _smooth_command(self, goal, duration, dt):
        u = min(1.0, self.elapsed / max(duration, dt))
        alpha = 3 * u * u - 2 * u * u * u
        raw = self._phase_start + alpha * (goal - self._phase_start)
        # Rate limit relative to previous command (not current measured state).
        max_delta = self.cfg.max_speed_rad_s * dt
        return self._clip(self._last_command + (raw - self._last_command).clamp(-max_delta, max_delta))

    def _enter(self, phase):
        self.phase = phase
        self.elapsed = 0.0
        self.stable = 0.0
        self._phase_start = self.arm_q()

    def start(self, reach_xyz_torso):
        """Start from measured posture; target is WRIST XYZ in torso frame, meters.

        Caller must confirm reach_xyz_torso corresponds to the Isaac Lab asset,
        not copy MuJoCo world coordinates. No object pickup/gripper implemented.
        """
        if self.phase not in (Phase.IDLE, Phase.DONE, Phase.FAILED):
            raise RuntimeError("Controller already running")
        xyz = torch.as_tensor(reach_xyz_torso, dtype=self.dtype, device=self.device)
        if xyz.shape != (3,) or not bool(torch.isfinite(xyz).all()):
            raise ValueError("reach_xyz_torso must be 3 finite coordinates in meters")
        self._reach_xyz = xyz.clone()
        self._pickup_world = None
        self._home = self.arm_q()
        self._last_command = self._home.clone()
        self._failure_reason = None
        self._enter(Phase.PRE_GRASP)

    def reset(self):
        """Release pickup state after the host resets the environment."""
        self._pickup_world = None
        self.grasp_target_w = None
        self._close_hold_q = None
        self._enter(Phase.IDLE)

    def start_pickup(self, target_xyz_w, facing_yaw, *, verbose=True):
        """Approach a shelf object with the Inspire grasp center in world coordinates."""
        from isaaclab.utils.math import quat_from_euler_xyz

        self.start([0.0, 0.0, 0.0])
        self._pickup_world = target_xyz_w.to(device=self.device, dtype=self.dtype).clone()
        if self._pickup_world.shape != (3,) or not bool(torch.isfinite(self._pickup_world).all()):
            self.reset()
            raise ValueError("Pickup requires a finite world XYZ point")
        yaw = self._pickup_world.new_tensor(facing_yaw)
        self._grasp_quat = quat_from_euler_xyz(yaw.new_tensor(torch.pi / 2), yaw.new_tensor(self.cfg.grasp_pitch_rad), yaw)
        self._grasp_offset = self._pickup_world.new_tensor((0.13, 0.0, 0.0))  # grasp point in the palm, centred across the hand
        # Keep the wrist-link -> virtual TCP transform above unchanged. Apply
        # clearance ONLY to the world-space target to avoid double offsets.
        approach_forward = torch.stack((torch.cos(yaw), torch.sin(yaw), yaw.new_zeros(())))
        self._approach_forward = approach_forward  # used to pull the fruit back out of the shelf during LIFT
        up = self._pickup_world.new_tensor((0.0, 0.0, 1.0))
        left = torch.stack((-torch.sin(yaw), torch.cos(yaw), yaw.new_zeros(())))  # robot's left when facing the shelf
        self.grasp_target_w = (
            self._pickup_world - self.cfg.grasp_retreat_m * approach_forward
            + self.cfg.grasp_height_m * up
            + self.cfg.grasp_side_m * left
        )
        self._approach_world = (
            self.grasp_target_w - self.cfg.approach_retreat_m * approach_forward
            + self.cfg.approach_height_m * up
        )
        self._lift_world = None  # Set from measured TCP at the end of CLOSE.
        self._sag_bias = self._pickup_world.new_zeros(7)
        self._q_approach = None  # joint pose at the end of APPROACH; LIFT retreats back to it
        self._close_hold_q = None
        if verbose:
            print(
                '[GRASP TARGET] object XYZ=' + str(self._pickup_world.detach().cpu().tolist())
                + ' -> offset TCP XYZ=' + str(self.grasp_target_w.detach().cpu().tolist())
                + ' -> approach XYZ=' + str(self._approach_world.detach().cpu().tolist())
            )
        # Start with a JOINT-space PRE_GRASP waypoint. The camera-based
        # approach interpolation begins only after that waypoint is reached.
        pre = PRE_GRASP.to(device=self.device, dtype=self.dtype)
        low, high = self._limits()
        if not bool(((pre >= low) & (pre <= high)).all()):
            self.reset()
            raise ValueError("PRE_GRASP is outside Isaac Lab joint limits")
        self._phase_xyz_w, start_quat = self.grasp_pose_w()
        self._start_grasp_quat = torch.where(
            (start_quat * self._grasp_quat).sum() < 0, -start_quat, start_quat
        )
        self.tracking_error = None
        self.safety_clearance_m = None
        self.safety_link = None

    def grasp_pose_w(self):
        """Position of the Inspire grasp center and orientation of the wrist link."""
        from isaaclab.utils.math import quat_apply

        data = self.robot.data
        pos = data.body_link_pos_w[self.env_id, self.wrist_id]
        quat = data.body_link_quat_w[self.env_id, self.wrist_id]
        return pos + quat_apply(quat.unsqueeze(0), self._grasp_offset.unsqueeze(0))[0], quat

    @property
    def finger_closure(self):
        if self.phase == Phase.CLOSE:
            return min(1.0, self.elapsed / 1.0)
        return float(self.phase in (Phase.LIFT, Phase.RETRACT, Phase.DONE))

    def _body_linear_jacobian(self, body_id, jacobians):
        """World-frame derivative of a body LINK origin wrt the seven left-arm joints.

        PhysX exposes COM-referenced Jacobians. Shift the linear part to the
        link origin using omega x (link_position - body_COM_position).
        """
        offset = jacobians.shape[-1] - self.robot.num_joints
        body_offset = len(self.robot.body_names) - jacobians.shape[1]
        row = body_id - body_offset
        if row < 0:
            # fixed base: the root (pelvis) is locked, so the arm joints don't move it
            return jacobians.new_zeros((3, 7))
        if offset not in (0, 6) or body_offset not in (0, 1) or not 0 <= row < jacobians.shape[1]:
            raise RuntimeError(f"Unsupported Jacobian layout for body {body_id}: {tuple(jacobians.shape)}")
        cols = [j + offset for j in self.joint_ids]
        jac = jacobians[self.env_id, row, :, :][:, cols]
        lever = (self.robot.data.body_link_pos_w[self.env_id, body_id]
                 - self.robot.data.body_com_pos_w[self.env_id, body_id])
        return jac[:3] + torch.cross(jac[3:].T, lever.expand(7, -1), dim=-1).T

    def _torso_clearance(self, jacobians, dq=None):
        """Linearized clearance between a torso capsule and sampled forearm points.

        Capsule axis: pelvis LINK origin -> torso LINK origin. The left elbow,
        forearm quarter points, midpoint, and wrist are sampled as spheres.
        Radii are approximations, NOT the USD's collision meshes.

        dq represents an incremental left-arm joint displacement. Jacobian
        extrapolation is valid only for small steps (rate-limited by the host).
        Returns (surface_clearance_m, joint_gradient, closest_sample_name).
        """
        d = self.robot.data
        elbow = d.body_link_pos_w[self.env_id, self.elbow_id]
        wrist = d.body_link_pos_w[self.env_id, self.wrist_id]
        pelvis = d.body_link_pos_w[self.env_id, self.pelvis_id]
        torso = d.body_link_pos_w[self.env_id, self.torso_id]
        j_elbow = self._body_linear_jacobian(self.elbow_id, jacobians)
        j_wrist = self._body_linear_jacobian(self.wrist_id, jacobians)
        j_pelvis = self._body_linear_jacobian(self.pelvis_id, jacobians)
        j_torso = self._body_linear_jacobian(self.torso_id, jacobians)

        if dq is not None:
            elbow = elbow + j_elbow @ dq
            wrist = wrist + j_wrist @ dq
            pelvis = pelvis + j_pelvis @ dq
            torso = torso + j_torso @ dq

        axis = torso - pelvis
        axis_norm2 = (axis * axis).sum().clamp_min(1.0e-8)
        samples = []
        for fraction, name in ((0.0, "elbow"), (0.25, "forearm_25"),
                               (0.5, "forearm_50"), (0.75, "forearm_75"),
                               (1.0, "wrist")):
            point = elbow * (1.0 - fraction) + wrist * fraction
            jac_point = j_elbow * (1.0 - fraction) + j_wrist * fraction
            t = ((point - pelvis) * axis).sum() / axis_norm2
            t = t.clamp(0.0, 1.0)
            on_axis = pelvis + t * axis
            # At the closest point, the derivative of t has no first-order
            # effect on radial distance for an interior capsule segment.
            jac_axis = j_pelvis + t * (j_torso - j_pelvis)
            delta = point - on_axis
            norm = torch.linalg.vector_norm(delta).clamp_min(1.0e-8)
            clearance = norm - self.cfg.torso_radius_m - self.cfg.arm_radius_m
            grad = (delta / norm) @ (jac_point - jac_axis)
            samples.append((clearance, grad, name))
        closest = min(samples, key=lambda item: float(item[0].item()))
        if not bool(torch.isfinite(closest[0])) or not bool(torch.isfinite(closest[1]).all()):
            raise RuntimeError("Non-finite torso clearance/Jacobian")
        return closest

    def _safe_pickup_command(self, cmd, jacobians):
        """Block a small joint step that would enter or deepen proxy overlap.

        This is a *local, linearized, sampled* check; not full swept-volume
        collision checking. It deliberately fails closed when predicted to
        worsen an already-too-close arm posture.
        """
        current_clearance, _, current_link = self._torso_clearance(jacobians)
        self.safety_clearance_m = float(current_clearance.item())
        self.safety_link = current_link
        # predict from this tick's change in command (the sag fix keeps cmd ahead of the measured arm on purpose)
        proposed_clearance, _, predicted_link = self._torso_clearance(
            jacobians, cmd - self._last_command
        )
        min_clearance = self.cfg.torso_safety_margin_m
        is_below_margin = float(proposed_clearance.item()) < min_clearance
        is_worsening = float(proposed_clearance.item()) < float(current_clearance.item()) - 1.0e-5
        if is_below_margin and is_worsening:
            self._fail(
                f"Torso proximity in {self.phase.value}: {predicted_link}, "
                f"current={float(current_clearance.item()):.3f} m, "
                f"predicted={float(proposed_clearance.item()):.3f} m, "
                f"required>={min_clearance:.3f} m (proxy)"
            )
            return self._last_command.clone(), False
        return cmd, True

    def _pickup_ik(self, xyz, goal_quat, dt):
        from isaaclab.utils.math import compute_pose_error

        point, quat = self.grasp_pose_w()
        pos_error, rot_error = compute_pose_error(
            point.unsqueeze(0), quat.unsqueeze(0), xyz.unsqueeze(0), goal_quat.unsqueeze(0),
            rot_error_type="axis_angle",
        )
        jacobians = self.robot.root_physx_view.get_jacobians()
        col_offset = jacobians.shape[-1] - self.robot.num_joints
        # Fixed-base PhysX Jacobians omit the root body.
        body_offset = len(self.robot.body_names) - jacobians.shape[1]
        row = self.wrist_id - body_offset
        if body_offset not in (0, 1) or col_offset not in (0, 6) or not 0 <= row < jacobians.shape[1]:
            raise RuntimeError(f"Unexpected wrist Jacobian layout {tuple(jacobians.shape)}")
        columns = [index + col_offset for index in self.joint_ids]
        jacobian = jacobians[self.env_id, row, :, :][:, columns]
        # PhysX returns a COM-referenced Jacobian. Shift it to the grasp center.
        lever = point - self.robot.data.body_com_pos_w[self.env_id, self.wrist_id]
        angular = jacobian[3:, :]
        linear = jacobian[:3, :] + torch.cross(angular.T, lever.expand(7, -1), dim=-1).T
        orientation_weight = 0.6  # hold the hand angle firmly so it doesn't twist on the way down (was 0.18)
        task_jacobian = torch.cat((linear, orientation_weight * angular), dim=0)
        error = torch.cat((pos_error[0], orientation_weight * rot_error[0]))
        damping = (self.cfg.damping ** 2) * torch.eye(6, device=self.device, dtype=self.dtype)
        dq = task_jacobian.T @ torch.linalg.solve(task_jacobian @ task_jacobian.T + damping, error)
        # a joint already commanded to its limit can't give any more. Without this the IK keeps asking
        # wrist_roll for roll it can't deliver, so the hand rolls thumb-side down on the way in and the
        # thumb hits the apple first. Solve again without the stuck joints so the others take over.
        lower, upper = self._limits()
        stuck = (((self._last_command >= upper - 0.02) & (dq > 0))
                 | ((self._last_command <= lower + 0.02) & (dq < 0)))
        if bool(stuck.any()) and not bool(stuck.all()):
            free_jacobian = task_jacobian * (~stuck).to(task_jacobian.dtype)  # zero the stuck joints' columns
            dq = free_jacobian.T @ torch.linalg.solve(free_jacobian @ free_jacobian.T + damping, error)
        # 7 joints for a 6D task: try to move away from the torso in the
        # damped null space, while preserving the hand task as much as possible.
        clearance, clearance_grad, _ = self._torso_clearance(jacobians)
        warning = self.cfg.torso_safety_margin_m + self.cfg.torso_warning_margin_m
        if float(clearance.item()) < warning:
            # Avoid multiplying by a huge gain near an ill-conditioned pose.
            gradient_norm = torch.linalg.vector_norm(clearance_grad)
            if float(gradient_norm.item()) > 1.0e-7:
                j_pinv = task_jacobian.T @ torch.linalg.solve(
                    task_jacobian @ task_jacobian.T + damping,
                    torch.eye(6, device=self.device, dtype=self.dtype),
                )
                projector = torch.eye(7, device=self.device, dtype=self.dtype) - j_pinv @ task_jacobian
                direction = projector @ (clearance_grad / gradient_norm)
                direction_norm = torch.linalg.vector_norm(direction)
                if float(direction_norm.item()) > 1.0e-7:
                    strength = max(0.0, min(1.0, (warning - float(clearance.item())) /
                                             max(self.cfg.torso_warning_margin_m, 1.0e-6)))
                    dq = dq + (direction / direction_norm) * (
                        self.cfg.max_speed_rad_s * dt * self.cfg.avoidance_share * strength
                    )
        # step from where the arm really is (fast, steady tracking), plus a slowly built-up bias that
        # cancels the gravity sag. The bias is capped at 0.15 rad so the arm can't shove when blocked.
        # only build the sag correction up while the hand is close to its target. If it's far off
        # (blocked, or a joint at its limit) let it fade instead, otherwise it winds up and throws the arm around.
        if pos_error.norm().item() < 0.08:  # bigger than the normal ~4 cm sag, much smaller than a runaway
            self._sag_bias = (self._sag_bias + 0.02 * dq).clamp(-0.15, 0.15)
        else:
            self._sag_bias = self._sag_bias * 0.95
        desired = self._clip(self.arm_q() + dq.clamp(-0.15, 0.15) + self._sag_bias)
        max_delta = self.cfg.max_speed_rad_s * dt
        cmd = self._clip(self._last_command + (desired - self._last_command).clamp(-max_delta, max_delta))
        return cmd, pos_error.norm().item(), rot_error.norm().item()

    def _step_pickup(self, dt):
        if self.phase in (Phase.DONE, Phase.FAILED):
            return self.joint_ids, self._last_command, self.phase
        self.elapsed += dt
        if self.elapsed > self.cfg.stage_timeout_s:
            return self.joint_ids, self._fail(f"Pickup timeout in {self.phase.value}"), self.phase

        # First move the arm to the manually tuned shelf-clearance pose.
        # Do not treat APPROACH (a Cartesian IK waypoint) as PRE_GRASP.
        if self.phase == Phase.PRE_GRASP:
            pre = PRE_GRASP.to(device=self.device, dtype=self.dtype)
            cmd = self._smooth_command(pre, self.cfg.pregrasp_duration_s, dt)
            if not bool(torch.isfinite(cmd).all()):
                return self.joint_ids, self._fail("Non-finite PRE_GRASP command"), self.phase
            self._last_command = cmd.clone()
            reached = bool(((self.arm_q() - pre).abs() < self.cfg.joint_tolerance_rad).all())
            reached = reached and self.elapsed >= self.cfg.pregrasp_duration_s
            self.stable = self.stable + dt if reached else 0.0
            if self.stable >= self.cfg.settle_s:
                # Rebase world-space interpolation at the actual grasp pose.
                self._phase_xyz_w, current_quat = self.grasp_pose_w()
                self._start_grasp_quat = torch.where(
                    (current_quat * self._grasp_quat).sum() < 0,
                    -current_quat, current_quat
                )
                self._enter(Phase.APPROACH)
            return self.joint_ids, cmd, self.phase

        # CLOSE holds the last safe position command instead of running IK
        # toward the fruit: continuing the approach can crush/push the apple.
        if self.phase == Phase.CLOSE:
            if self._close_hold_q is None:
                self._close_hold_q = self._last_command.clone()
            cmd = self._close_hold_q.clone()
            if self.elapsed >= self.cfg.close_hold_s:
                point, _ = self.grasp_pose_w()
                self._lift_world = (point.detach().clone() + point.new_tensor((0.0, 0.0, self.cfg.lift_m))
                                    - self.cfg.lift_back_m * self._approach_forward)
                self._phase_xyz_w = point.detach().clone()
                self._enter(Phase.LIFT)
            return self.joint_ids, cmd, self.phase

        if self.phase == Phase.LIFT:
            # Retreat the way we came in: move the joints back to the pose recorded at the end of APPROACH
            # (above and behind the fruit). Cartesian IK here pulled a stretched-out arm into its joint
            # limits and diverged; interpolating between two poses the arm has already been in can't.
            goal_q = self._q_approach if self._q_approach is not None else PRE_GRASP.to(self._last_command)
            if self.elapsed <= 1.5 * dt:
                # start from the last command, not the measured joints, so the arm doesn't drop
                # (the measured joints sit a few cm below the command because of gravity sag)
                self._phase_start = self._last_command.clone()
            cmd = self._smooth_command(goal_q, self.cfg.lift_duration_s, dt)
            self._last_command = cmd.clone()
            point, _ = self.grasp_pose_w()
            self.tracking_error = (float((point - self._approach_world).norm().item()), 0.0)
            # finish when the arm has actually got back to the approach pose (or give it 3 s extra at most)
            reached = bool(((self.arm_q() - goal_q).abs() < self.cfg.joint_tolerance_rad).all())
            if (self.elapsed >= self.cfg.lift_duration_s and reached) or self.elapsed >= self.cfg.lift_duration_s + 3.0:
                self._enter(Phase.RETRACT if self.cfg.retract_after_lift else Phase.DONE)
            return self.joint_ids, cmd, self.phase

        if self.phase == Phase.RETRACT:
            # slide the hand straight back toward the robot, out of the shelf, keeping its height and angle
            if self.elapsed <= 1.5 * dt:
                self._phase_xyz_w = self.grasp_pose_w()[0].detach().clone()
                # start the sag correction at the current sag, so the arm doesn't jump or drop
                self._sag_bias = (self._last_command - self.arm_q()).clamp(-0.15, 0.15)
            goal = self._approach_world - self.cfg.retract_m * self._approach_forward
            u = min(1.0, self.elapsed / self.cfg.return_duration_s)
            xyz = torch.lerp(self._phase_xyz_w, goal, u * u * (3.0 - 2.0 * u))
            cmd, position_error, rotation_error = self._pickup_ik(xyz, self._grasp_quat, dt)
            self.tracking_error = (position_error, rotation_error)
            if not bool(torch.isfinite(cmd).all()):
                return self.joint_ids, self._fail("Non-finite RETRACT command"), self.phase
            cmd, safe = self._safe_pickup_command(cmd, self.robot.root_physx_view.get_jacobians())
            if not safe:
                return self.joint_ids, cmd, self.phase
            self._last_command = cmd
            if u == 1.0 and (position_error < 0.03 or self.elapsed >= self.cfg.return_duration_s + 3.0):
                self._enter(Phase.DONE)
            return self.joint_ids, cmd, self.phase

        goal, duration, next_phase = {
            Phase.APPROACH: (self._approach_world, 5.0, Phase.REACH),
            Phase.REACH: (self.grasp_target_w, 5.0, Phase.CLOSE),  # slow drop so the arm doesn't lag and swing
            Phase.LIFT: (self._lift_world, 3.5, Phase.DONE),  # slow lift, the fruit's weight makes fast lifts sway
        }[self.phase]
        u = min(1.0, self.elapsed / duration)
        blend = u * u * (3.0 - 2.0 * u)
        xyz = torch.lerp(self._phase_xyz_w, goal, blend)
        if self.phase == Phase.APPROACH:
            # go up first, then forward over the shelf. a straight line from the hip only cleared the
            # shelf edge within a ~2 cm window of stance, which a walking robot can't hit reliably
            uz = min(1.0, u / 0.5)
            uxy = max(0.0, (u - 0.35) / 0.65)
            xyz = xyz.clone()
            xyz[..., 2:] = torch.lerp(self._phase_xyz_w[..., 2:], goal[..., 2:], uz * uz * (3.0 - 2.0 * uz))
            xyz[..., :2] = torch.lerp(self._phase_xyz_w[..., :2], goal[..., :2], uxy * uxy * (3.0 - 2.0 * uxy))
        goal_quat = self._grasp_quat
        if self.phase == Phase.APPROACH:
            goal_quat = torch.lerp(self._start_grasp_quat, goal_quat, blend)
            goal_quat = goal_quat / goal_quat.norm()
        cmd, position_error, rotation_error = self._pickup_ik(xyz, goal_quat, dt)
        self.tracking_error = (position_error, rotation_error)
        if not bool(torch.isfinite(cmd).all()):
            return self.joint_ids, self._fail("Non-finite pickup IK result"), self.phase
        cmd, safe = self._safe_pickup_command(cmd, self.robot.root_physx_view.get_jacobians())
        if not safe:
            return self.joint_ids, cmd, self.phase
        self._last_command = cmd
        close_enough = position_error < self.cfg.reach_tolerance_m and rotation_error < 0.35
        self.stable = self.stable + dt if u == 1.0 and close_enough else 0.0
        if self.stable >= self.cfg.settle_s:
            self._phase_xyz_w, _ = self.grasp_pose_w()
            if next_phase == Phase.REACH:
                self._q_approach = self._last_command.clone()  # remember this pose to retreat to after the grasp
            if next_phase == Phase.CLOSE:
                self._close_hold_q = self._last_command.clone()
            self._enter(next_phase)
        return self.joint_ids, cmd, self.phase

    @property
    def failure_reason(self):
        return self._failure_reason

    def _fail(self, message):
        self._failure_reason = message
        self.phase = Phase.FAILED
        # Freeze output at measured posture; host should enter its safe mode.
        self._last_command = self.arm_q()
        return self._last_command.clone()

    def step(self, dt: float):
        """Call ONCE per physics/control tick after state refresh.

        Returns (joint_ids, q_target, phase). Never writes to the robot.
        Host must retain its own non-arm targets and merge only these 7 joints.
        """
        if dt <= 0:
            raise ValueError("dt must be positive")
        if self._pickup_world is not None:
            return self._step_pickup(dt)
        if self.phase in (Phase.IDLE, Phase.DONE, Phase.FAILED):
            return self.joint_ids, self.arm_q(), self.phase
        self.elapsed += dt
        if self.elapsed > self.cfg.stage_timeout_s:
            return self.joint_ids, self._fail(f"Timeout in {self.phase.value}"), self.phase

        if self.phase in (Phase.PRE_GRASP, Phase.RETURN_PRE_GRASP, Phase.RETURN_HOME):
            if self.phase == Phase.RETURN_HOME:
                goal = self._home
            else:
                goal = PRE_GRASP.to(device=self.device, dtype=self.dtype)
            duration = (self.cfg.pregrasp_duration_s if self.phase == Phase.PRE_GRASP
                        else self.cfg.return_duration_s)
            cmd = self._smooth_command(goal, duration, dt)
            within = float((self.arm_q() - goal).abs().max()) < self.cfg.joint_tolerance_rad
            within = within and self.elapsed >= duration
        else:
            if self.phase == Phase.REACH:
                xyz = self._reach_xyz
            elif self.phase == Phase.LIFT:
                xyz = self._reach_xyz + torch.tensor([0., 0., self.cfg.lift_m], device=self.device, dtype=self.dtype)
            else:
                xyz = self._reach_xyz + torch.tensor([-self.cfg.retract_m, 0., self.cfg.lift_m], device=self.device, dtype=self.dtype)
            cmd, error_m = self._ik_command(xyz, dt)
            within = error_m < self.cfg.reach_tolerance_m

        self._last_command = cmd.clone()
        self.stable = self.stable + dt if within else 0.0
        if self.stable >= self.cfg.settle_s:
            next_phase = {
                Phase.PRE_GRASP: Phase.REACH,
                Phase.REACH: Phase.LIFT,
                Phase.LIFT: Phase.RETRACT,
                Phase.RETRACT: Phase.RETURN_PRE_GRASP,
                Phase.RETURN_PRE_GRASP: Phase.RETURN_HOME,
                Phase.RETURN_HOME: Phase.DONE,
            }[self.phase]
            self._enter(next_phase)
        return self.joint_ids, cmd, self.phase
