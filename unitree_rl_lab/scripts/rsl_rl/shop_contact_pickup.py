"""Contact-aware Inspire pickup shared by playback and SHOP training."""

from pathlib import Path
import sys
from types import SimpleNamespace
import math

import torch
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensorCfg
from unitree_rl_lab.assets.robots.unitree import INSPIRE_LEFT_GRASP
from unitree_rl_lab.tasks.locomotion import mdp

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
try:
    from manipulation.g1_arm_isaaclab_grasp_clearance import ARM_NAMES, ArmConfig, G1LeftArmController, Phase, PRE_GRASP
finally:
    sys.path.pop(0)

PALM_PRESS_S = 0.3

# Keep the calibrated stance IK query used by the working 6e88fc2 playback.
STANCE_PARAMETERS = dict(grasp_height=0.035, approach_height=0.020,
                         grasp_retreat=0.03, approach_retreat=0.090)
STANCE_LIFT_M = 0.09


def contact_training_options():
    return SimpleNamespace(
        target="apple", reach_force_n=2.0, finger_force_n=0.8,
        contact_near_m=0.16, contact_close_timeout_s=3.5, finger_close_seconds=2.5,
        max_finger_close=1.0, require_filtered_contact=True, pickup_debug=False, ik_diagnostic=False,
    )


def configure_contact_grasp(cfg):
    """Install the same apple-specific contacts and material as the working diagnostic."""
    cfg.events.target_friction = EventTermCfg(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={"asset_cfg": SceneEntityCfg("target_object"), "static_friction_range": (1.5, 1.5),
                "dynamic_friction_range": (1.2, 1.2), "restitution_range": (0.0, 0.0), "num_buckets": 1},
    )
    for digit, link in (("thumb", "L_thumb_proximal"), ("thumb_tip", "L_thumb_distal"),
                        ("index", "L_index_intermediate"), ("middle", "L_middle_intermediate"),
                        ("ring", "L_ring_intermediate"), ("little", "L_pinky_intermediate"),
                        ("palm", "left_wrist_yaw_link")):
        setattr(cfg.scene, f"fruit_contact_{digit}", ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/" + link,
            filter_prim_paths_expr=[cfg.scene.target_object.prim_path],
        ))


class ContactAwareArmMixin:
    """Host-side contact handshake for the existing grasp-clearance controller.

    Applied to the arm instance in this YOLO script only. The original arm
    controller file is neither modified nor replaced. Uses the existing
    controller's Phase enum, joint command and lift waypoint calculations.
    This is SIMULATION-ONLY and relies on private methods of the known version.
    """

    def update_contact_state(self, *, reach_contact=False, grasp_ready=False):
        self._host_reach_contact = bool(reach_contact)
        self._host_grasp_ready = bool(grasp_ready)

    def _step_pickup(self, dt):
        if self.phase == self._host_phase.REACH and self._host_reach_contact:
            # Stop commanding IK toward the fruit after a qualifying hand touch.
            self._close_hold_q = self._last_command.detach().clone()
            self._enter(self._host_phase.CLOSE)
            self._host_reach_contact = False
            return self.joint_ids, self._close_hold_q.clone(), self.phase

        if self.phase == self._host_phase.CLOSE:
            # Override only CLOSE: never auto-LIFT on the arm's timer alone.
            self.elapsed += dt
            # keep pushing the palm toward the grasp target (just inside the fruit) so it stays pinned while the fingers close
            cmd, _, _ = self._pickup_ik(self.grasp_target_w, self._grasp_quat, dt)
            self._last_command = cmd
            if self._host_grasp_ready:
                point, _ = self.grasp_pose_w()
                # lift up and pull back out of the shelf at the same time, so the hand clears the shelf above
                self._lift_world = (point.detach().clone() + point.new_tensor((0.0, 0.0, self.cfg.lift_m))
                                    - self.cfg.lift_back_m * self._approach_forward)
                self._phase_xyz_w = point.detach().clone()
                self._host_grasp_ready = False
                self._enter(self._host_phase.LIFT)
            elif self.elapsed > self._host_contact_timeout_s:
                return self.joint_ids, self._fail(
                    "CLOSE timed out: insufficient confirmed finger contact"
                ), self.phase
            return self.joint_ids, cmd, self.phase

        # PRE_GRASP, APPROACH, REACH without touch, and LIFT are unchanged.
        return super()._step_pickup(dt)


class FruitPickup:
    """Coordinate the left arm and Inspire fingers while PPO controls the remaining joints."""

    def __init__(self, env, args, env_id=0, *, verbose=True):
        self.args = args
        self.env_id = env_id
        # Isaac Lab wants env_ids as a tensor when joint_ids are also given (a plain list crashes)
        self.env_ids = torch.tensor([env_id], device=env.device)
        self.verbose = verbose
        self.Phase = Phase
        self.arm_module = sys.modules[G1LeftArmController.__module__]
        self.robot = env.scene["robot"]
        self.fruit = env.scene["target_object"]
        self.action = env.action_manager.get_term("JointPositionAction")
        self.command = env.command_manager.get_term("base_velocity")
        self.contact_sensor = env.scene["contact_forces"]
        self.arm_contact_ids, _ = self.contact_sensor.find_bodies(
            r"left_(shoulder|elbow|wrist).*|L_.*"
        )
        # Identify fingers using the sensor's *own* body indexing, not robot
        # joint indexes. If hand links are absent, fail instead of blind CLOSE.
        self.contact_body_names = list(self.contact_sensor.body_names)
        digit_aliases = {
            "thumb": ("thumb",), "index": ("index", "forefinger"),
            "middle": ("middle",), "ring": ("ring",),
            "little": ("little", "pinky", "pinkie"),
        }
        def digit_of(name):
            lower = name.lower()
            if not (lower.startswith("l_") or lower.startswith("left_")):
                return None
            return next((digit for digit, aliases in digit_aliases.items()
                         if any(alias in lower for alias in aliases)), None)
        self.digit_of = digit_of
        self.contact_digit_ids = {
            digit: [i for i, name in enumerate(self.contact_body_names)
                    if digit_of(name) == digit]
            for digit in digit_aliases
        }
        # Optional accurate mode: one fruit-filtered ContactSensor per digit.
        # Isaac Lab cannot filter many sensor bodies to one object in one sensor;
        # configure distinct sensors named fruit_contact_thumb, etc. in scene.
        target_prim = str(getattr(self.fruit.cfg, "prim_path", ""))
        self.fruit_filtered_sensors = {}
        for digit in digit_aliases:
            name = f"fruit_contact_{digit}"
            try:
                sensor = env.scene[name]
            except (KeyError, AttributeError):
                continue
            filters = list(getattr(sensor.cfg, "filter_prim_paths_expr", []) or [])
            if (len(filters) != 1 or filters[0] != target_prim
                    or len(sensor.body_names) != 1):
                raise RuntimeError(
                    f"{name} must monitor exactly one finger rigid body and be "
                    f"filtered exclusively to target_object {target_prim!r}; got {filters}"
                )
            self.fruit_filtered_sensors[digit] = sensor
        # palm touching the fruit (apple-only sensor), used to end REACH when the palm lands on it
        try:
            self.palm_sensor = env.scene["fruit_contact_palm"]
        except (KeyError, AttributeError):
            self.palm_sensor = None
        # second thumb sensor on the tip; the thumb can touch with its base or its tip
        try:
            self.thumb_tip_sensor = env.scene["fruit_contact_thumb_tip"]
        except (KeyError, AttributeError):
            self.thumb_tip_sensor = None
        self.filtered_target_contact = (
            "thumb" in self.fruit_filtered_sensors
            and any(d != "thumb" for d in self.fruit_filtered_sensors)
        )
        if args.require_filtered_contact and not self.filtered_target_contact:
            raise RuntimeError(
                "Filtered contact requires fruit_contact_thumb AND another fruit_contact_<digit> "
                "scene sensor. Configure one filtered ContactSensorCfg per finger link "
                "with filter_prim_paths_expr=[scene.target_object.prim_path]."
            )
        if not self.filtered_target_contact:
            print("[CONTACT WARNING] Unfiltered NET forces: shelf contact can look like fruit contact. "
                  "Proximity gating is only a simulation heuristic, NOT fruit-specific sensing.")
        available = ([d for d in self.fruit_filtered_sensors]
                     if self.filtered_target_contact else
                     [d for d, ids in self.contact_digit_ids.items() if ids])
        if self.verbose:
            print(f"[CONTACT] finger bodies: {available}; target filtered={self.filtered_target_contact}")
        if "thumb" not in available or not any(k != "thumb" for k in available):
            raise RuntimeError(
                "Contact sensors must report thumb + another left finger. "
                f"Available contact bodies: {self.contact_body_names}. "
                "For strict mode, configure separate fruit_contact_<digit> sensors in the scene."
            )
        # Local adapter changes only the controller behavior used by this YOLO.
        # No change to manipulation/g1_arm_isaaclab_grasp_clearance.py.
        class ContactAwareArm(ContactAwareArmMixin, G1LeftArmController):
            _host_phase = Phase
            _host_contact_timeout_s = args.contact_close_timeout_s

        self.arm = ContactAwareArm(
            self.robot, env_id=env_id, config=ArmConfig(max_speed_rad_s=0.40, reach_tolerance_m=0.022, lift_m=0.06,
                                         torso_radius_m=0.07, grasp_height_m=0.02, grasp_retreat_m=0.03,
                                         approach_retreat_m=0.06, approach_height_m=0.14, grasp_pitch_rad=-0.3,
                                         lift_back_m=0.10, grasp_side_m=0.02,
                                         retract_after_lift=True, retract_m=0.10)
        )
        self.arm.update_contact_state()
        self.finger_joint_names = list(INSPIRE_LEFT_GRASP)
        self.finger_ids = [self.robot.joint_names.index(name) for name in self.finger_joint_names]
        self.finger_digit = [digit_of(name) for name in self.finger_joint_names]
        if any(digit is None for digit in self.finger_digit):
            raise RuntimeError(f"Unrecognized Inspire finger joint name(s): {self.finger_joint_names}")
        self.closed = self.robot.data.joint_pos.new_tensor(list(INSPIRE_LEFT_GRASP.values())).unsqueeze(0)
        self.thumb_yaw_index = self.finger_joint_names.index("L_thumb_proximal_yaw_joint")
        self.reset()

    def reset(self):
        self.arm.reset()
        self.arm.update_contact_state()
        self.start_height = None
        self.lift_hold = 0.0
        self.done_time = 0.0
        self.result_printed = False
        self.closure = 0.0
        self.close_fraction = torch.zeros_like(self.closed)
        self.finger_locked = {digit: False for digit in self.contact_digit_ids}
        self.contact_ticks = {digit: 0 for digit in self.contact_digit_ids}
        self.warned_shelf_contact = False
        self.debug_elapsed = 0.0
        self.peak_drift = self.closed.new_zeros(())
        self.press_time = 0.0
        self.last_apple_contact = 0.0

    def start(self, goal, heading, carry=False):
        self.arm.start_pickup(goal, heading, verbose=self.verbose)
        self.close_fraction.zero_()
        self.finger_locked = {digit: False for digit in self.contact_digit_ids}
        self.contact_ticks = {digit: 0 for digit in self.contact_digit_ids}
        self.closure = 0.0
        self.warned_shelf_contact = False
        self.action.begin_pickup([self.env_id])
        self.start_height = self.fruit.data.root_pos_w[self.env_id, 2].item()
        if self.verbose:
            print(f"[PICKUP] Reaching toward detected XYZ {goal.tolist()}.")
        # some hand links already touch each other at rest (~73 N every run); record it so only NEW contact counts
        norms = torch.linalg.vector_norm(self.contact_sensor.data.net_forces_w[self.env_id], dim=-1)
        self.contact_baseline = norms.clone()
        touching = [(self.contact_body_names[i], round(float(f), 1)) for i, f in enumerate(norms)
                    if f > 1.0 and not self.contact_body_names[i].endswith("ankle_roll_link")]
        if self.verbose:
            print(f"[CONTACT] already touching at start (ignored): {touching}")

    def has_payload(self):
        fruit = self.fruit.data.root_pos_w[self.env_id]
        center, _ = self.arm.grasp_pose_w()
        return (fruit[2].item() - self.start_height >= 0.045
                and (fruit - center).norm().item() < 0.13)

    def _filtered_force(self, sensor):
        matrix = sensor.data.force_matrix_w
        if matrix is None or matrix.shape[1:3] != (1, 1):
            raise RuntimeError("Expected one hand body filtered to one apple body per aisle")
        return float(torch.linalg.vector_norm(matrix[self.env_id, 0, 0]).item())

    def contact_forces_by_digit(self):
        """Return per-digit contact magnitudes and overall hand force.

        Prefer per-digit fruit-filtered force_matrix_w. When unavailable, fall
        back to UNFILTERED net forces with geometric proximity gating. Contact
        forces alone do not measure pressure at the fruit surface.
        """
        per_digit = {digit: 0.0 for digit in self.contact_digit_ids}
        if self.filtered_target_contact:
            for digit, sensor in self.fruit_filtered_sensors.items():
                per_digit[digit] = self._filtered_force(sensor)
            if self.thumb_tip_sensor is not None:
                per_digit["thumb"] = max(per_digit["thumb"], self._filtered_force(self.thumb_tip_sensor))
            hand = max(per_digit.values(), default=0.0)
            if self.palm_sensor is not None:
                hand = max(hand, self._filtered_force(self.palm_sensor))
            return per_digit, hand

        data = self.contact_sensor.data
        forces = getattr(data, "net_forces_w", None)
        if forces is None:
            history = getattr(data, "net_forces_w_history", None)
            if history is None:
                raise RuntimeError("ContactSensor has no net force tensor")
            forces = history[:, -1]
        if not bool(torch.isfinite(forces).all()):
            raise RuntimeError("Non-finite contact force signal; stopping pickup")
        norms = torch.linalg.vector_norm(forces[self.env_id], dim=-1)
        if len(norms) != len(self.contact_body_names):
            raise RuntimeError("Contact sensor body count changed at runtime")
        if getattr(self, "contact_baseline", None) is not None:
            norms = (norms - self.contact_baseline).clamp(min=0.0)  # only force above the resting value
        per_digit = {digit: max((float(norms[i].item()) for i in ids), default=0.0)
                     for digit, ids in self.contact_digit_ids.items()}
        hand_ids = [i for ids in self.contact_digit_ids.values() for i in ids]
        wrist_palm = [i for i, name in enumerate(self.contact_body_names)
                      if name.lower().startswith(("left_wrist", "l_palm", "left_palm"))]
        hand_force = max((float(norms[i].item()) for i in hand_ids + wrist_palm), default=0.0)
        return per_digit, hand_force

    def drive_contact_fingers(self, dt, per_digit, within_object):
        """Slowly close individual fingers and latch them at measured contact.

        A digit is held at its measured angle after 3 consecutive force ticks.
        This reduces continued squeeze, but is not calibrated force control.
        """
        increment = dt / max(self.args.finger_close_seconds, 1.0e-3)
        new_locks = []
        for digit, force in per_digit.items():
            self.contact_ticks[digit] = (self.contact_ticks[digit] + 1
                                        if within_object and force >= self.args.finger_force_n
                                        else 0)
            if self.contact_ticks[digit] >= 3 and not self.finger_locked[digit]:
                self.finger_locked[digit] = True
                new_locks.append(digit)
                if self.verbose:
                    print(f"[CONTACT] {digit} held at closure={self.closure:.2f} force~{force:.2f} N")
        # Do not keep commanding an angle that the actuators have not reached;
        # on contact, clamp the digit to its currently measured joint positions.
        measured = self.robot.data.joint_pos[self.env_id, self.finger_ids]
        for j, digit in enumerate(self.finger_digit):
            if digit in new_locks and abs(float(self.closed[0, j])) > 1.0e-6:
                fraction_measured = float((measured[j] / self.closed[0, j]).clamp(0.0, 1.0).item())
                # hold just past where it touched, so the finger keeps pressing into the fruit
                self.close_fraction[0, j] = min(1.0, fraction_measured + 0.25)
            elif not self.finger_locked[digit]:
                self.close_fraction[0, j] = min(self.args.max_finger_close,
                                               float(self.close_fraction[0, j].item()) + increment)
        self.closure = float(self.close_fraction.mean().item())
        locked = [digit for digit, held in self.finger_locked.items() if held]
        palm_on_fruit = (self.palm_sensor is not None and self._filtered_force(self.palm_sensor) >= self.args.finger_force_n)
        # thumb + one finger (pinch), or palm + two fingers wrapped around the fruit (power grasp)
        # thumb + two fingers, or palm + two fingers. thumb + one finger was a weak pinch that slipped on lift
        return (self.finger_locked["thumb"] and len(locked) >= 3) or (palm_on_fruit and len(locked) >= 2)

    def step(self, dt):
        if self.start_height is None:
            self.robot.set_joint_position_target(self.closed * 0.0, joint_ids=self.finger_ids, env_ids=self.env_ids)
            return

        phase_before = self.arm.phase
        per_digit, hand_force = self.contact_forces_by_digit()
        self.last_apple_contact = hand_force if self.filtered_target_contact else 0.0
        tcp, _ = self.arm.grasp_pose_w()
        distance_to_fruit = float((tcp - self.fruit.data.root_pos_w[self.env_id]).norm().item())
        close_to_fruit = distance_to_fruit <= self.args.contact_near_m
        # Any hand collision in APPROACH is premature (often the shelf).
        # During REACH, a contact too far from the fruit cannot authorize CLOSE.
        if ((phase_before == self.Phase.APPROACH and hand_force >= self.args.reach_force_n)
                or (phase_before == self.Phase.REACH
                    and hand_force >= self.args.reach_force_n and not close_to_fruit)):
            self.arm._fail(f"Premature/remote hand collision in {phase_before.value}: "
                           f"force~{hand_force:.2f} N, TCP gap={distance_to_fruit:.3f} m")
            if self.verbose:
                print(f"[CONTACT STOP] {self.arm.failure_reason}")
        # only start closing once the PALM is on the fruit (or the hand is right at the grasp point).
        # the thumb tip touching first used to start CLOSE with the palm still ~9 cm away -> weak pinch that slipped
        palm_force = self._filtered_force(self.palm_sensor) if self.palm_sensor is not None else 0.0
        grasp_gap = float((tcp - self.arm.grasp_target_w).norm().item())
        at_grasp = grasp_gap < 0.025
        touching = (phase_before == self.Phase.REACH and close_to_fruit
                    and (palm_force >= self.args.reach_force_n
                         or (at_grasp and hand_force >= self.args.reach_force_n)
                         # the hand has arrived at the grasp point: close now instead of pushing on
                         # (on legs the extra push toppled the apple)
                         or grasp_gap < 0.015))
        # keep pressing the palm down for PALM_PRESS_S after the first touch, so the fruit is pinned
        # before the fingers close (otherwise the fingers just roll it away)
        self.press_time = self.press_time + dt if touching else 0.0
        reach_contact = self.press_time >= PALM_PRESS_S
        ready = False
        if phase_before == self.Phase.CLOSE:
            ready = self.drive_contact_fingers(dt, per_digit, close_to_fruit)
        self.arm.update_contact_state(reach_contact=reach_contact, grasp_ready=ready)
        _, q_target, phase = self.arm.step(dt)
        if phase == self.Phase.FAILED:
            # Simulation fail-safe: do not maintain squeezing commands after a fault.
            self.close_fraction.zero_()
        self.action.set_arm_targets([self.env_id], q_target)
        # clench only after the hand has lifted for 0.5 s, so the curling fingertips don't dig into the shelf
        if (phase == self.Phase.LIFT and self.arm.elapsed > 0.5) or phase in (self.Phase.RETRACT, self.Phase.DONE):
            self.close_fraction.add_(dt / 0.6).clamp_(max=self.args.max_finger_close)
        # turn the thumb to face the fingers once the palm is on the fruit, so it blocks it from rolling out
        # (doing it earlier makes the thumb hang under the palm and hit the fruit on the way in)
        # turn it over 1 s instead of snapping, a sudden swing shoves the fruit sideways
        if phase in (self.Phase.CLOSE, self.Phase.LIFT, self.Phase.RETRACT, self.Phase.DONE):
            i = self.thumb_yaw_index
            self.close_fraction[0, i] = min(1.0, float(self.close_fraction[0, i].item()) + dt / 1.0)
        # All digits start open. During CLOSE, each digit advances until its
        # own persistent contact or the conservative closure cap.
        self.robot.set_joint_position_target(self.closed * self.close_fraction,
                                             joint_ids=self.finger_ids, env_ids=self.env_ids)
        drift = (self.robot.data.root_pos_w[self.env_id, :2] - self.command.hold_xy_w[self.env_id]).norm()
        self.peak_drift = torch.maximum(self.peak_drift, drift)
        if phase != phase_before:
            if self.verbose:
                print(f"[PICKUP] {phase.value}")
        if (self.args.pickup_debug or self.args.ik_diagnostic) and not self.result_printed:
            self.debug_elapsed += dt
            if self.debug_elapsed >= 0.5 or phase != phase_before:
                self.report_tracking(phase)
                self.debug_elapsed = 0.0
        if self.result_printed:
            return q_target
        if phase == self.Phase.FAILED:
            self.result_printed = True
            if self.verbose:
                print(f"[PICKUP] {self.arm.failure_reason}. Peak base drift: {self.peak_drift.item():.3f} m.")
        elif phase == self.Phase.DONE:
            self.done_time += dt
            fruit = self.fruit.data.root_pos_w[self.env_id]
            lift = fruit[2].item() - self.start_height
            holding = self.has_payload()
            self.lift_hold = self.lift_hold + dt if holding else 0.0
            if self.lift_hold >= 0.4 or self.done_time >= 2.0:
                status = f"Picked up {self.args.target}" if self.lift_hold >= 0.4 else "Grasp not verified"
                if self.verbose:
                    print(f"[PICKUP] {status}. Object lift: {lift:.3f} m. Peak base drift: {self.peak_drift.item():.3f} m.")
                self.result_printed = True
        return q_target

    def report_tracking(self, phase):
        if self.arm.tracking_error is None:
            return
        pos, rot = self.arm.tracking_error
        lower, upper = self.robot.data.soft_joint_pos_limits[self.env_id, self.arm.joint_ids].unbind(dim=-1)
        q = self.arm.arm_q()
        near_limit = ((q - lower < 0.03) | (upper - q < 0.03)).sum().item()
        contact_peak = 0.0
        top_link = "-"
        if self.arm_contact_ids:
            forces = self.contact_sensor.data.net_forces_w_history[self.env_id, :, self.arm_contact_ids]
            contact_peak = forces.norm(dim=-1).amax().item()
            # which arm/hand part has the biggest contact force right now
            top_link = self.contact_body_names[self.arm_contact_ids[int(forces.norm(dim=-1).amax(dim=0).argmax())]]
        yaw_error = math.remainder((self.command.hold_yaw_w[self.env_id] - self.command._root_yaw([self.env_id])[0]).item(), math.tau)
        clearance = getattr(self.arm, "safety_clearance_m", None)
        proximity = (f" torso_clearance~{clearance:.3f} m"
                     if clearance is not None else "")
        fingers = {k: round(v, 1) for k, v in self.contact_forces_by_digit()[0].items()}
        # joints whose COMMAND is pinned at a limit (the measured joint can lag behind because of sag)
        cmd = self.arm._last_command
        cmd_limit = [self.robot.joint_names[i].replace("left_", "").replace("_joint", "")
                     for i, near in zip(self.arm.joint_ids, ((cmd - lower < 0.03) | (upper - cmd < 0.03)).tolist()) if near]
        at_limit = [self.robot.joint_names[i].replace("left_", "").replace("_joint", "")
                    for i, near in zip(self.arm.joint_ids, ((q - lower < 0.03) | (upper - q < 0.03)).tolist()) if near]
        if self.verbose:
            print(
            f"[PICKUP DEBUG] {phase.value} pos={pos:.3f} m rot={math.degrees(rot):.1f} deg "
            f"joints_near_limit={near_limit} arm_contact={contact_peak:.1f} N top_contact={top_link} "
            f"peak_drift={self.peak_drift.item():.3f} m yaw_error={math.degrees(yaw_error):+.1f} deg{proximity} "
            f"fingers={fingers} at_limit={at_limit} cmd_at_limit={cmd_limit}"
        )
