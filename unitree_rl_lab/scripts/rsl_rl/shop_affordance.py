"""Geometry for SHOP's flat-floor RGB-D aisle demo."""

from collections import deque
from dataclasses import dataclass
from itertools import product
import math
import xml.etree.ElementTree as ET

import numpy as np


UNKNOWN, WALKABLE, BLOCKED, OBSTACLE = range(4)
TCP_OFFSET = (0.185, -0.025, 0.0)
APPROACH_Z = 0.07
LIFT_Z = 0.09


def rotation(axis, angle):
    x, y, z = axis
    skew = np.array(((0, -z, y), (z, 0, -x), (-y, x, 0)))
    angle = np.asarray(angle)[..., None, None]
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)


def yaw_rotation(yaw):
    return rotation((0, 0, 1), yaw)


def grasp_rotation(yaw):
    return yaw_rotation(yaw) @ rotation((1, 0, 0), math.pi / 2)


def vec(element, name, default):
    return np.fromstring(element.get(name, default), sep=" ")


def orientation_error(target, current):
    difference = target @ current.T
    cross = np.array((difference[2, 1] - difference[1, 2],
                      difference[0, 2] - difference[2, 0],
                      difference[1, 0] - difference[0, 1])) / 2
    cosine = np.clip((np.trace(difference) - 1) / 2, -1, 1)
    sine = np.linalg.norm(cross)
    if sine < 1e-6 and cosine < 0:
        _, axes = np.linalg.eigh((difference + difference.T) / 2)
        return math.pi * axes[:, -1]
    return cross * (math.atan2(sine, cosine) / max(sine, 1e-9))


class ReachabilityMap:
    """Sample the Inspire arm in the torso frame, retaining 6D poses and IK seeds."""

    def __init__(self, urdf, joint_names, limits, nominal, samples=12000):
        joint_names = list(joint_names)
        joints = {j.find("child").get("link"): j for j in ET.parse(urdf).getroot().findall("joint")}
        self.chain = []
        link = "left_wrist_yaw_link"
        while link != "torso_link":
            joint = joints[link]
            link = joint.find("parent").get("link")
            origin = joint.find("origin")
            xyz = vec(origin, "xyz", "0 0 0") if origin is not None else np.zeros(3)
            roll, pitch, yaw = vec(origin, "rpy", "0 0 0") if origin is not None else np.zeros(3)
            basis = yaw_rotation(yaw) @ rotation((0, 1, 0), pitch) @ rotation((1, 0, 0), roll)
            column = None
            axis = None
            if joint.get("type") != "fixed":
                column = joint_names.index(joint.get("name"))
                element = joint.find("axis")
                axis = vec(element, "xyz", "1 0 0") if element is not None else np.array((1., 0., 0.))
                axis /= np.linalg.norm(axis)
            self.chain.append((xyz, basis, axis, column))
        self.chain.reverse()
        if sorted(c for _, _, _, c in self.chain if c is not None) != list(range(7)):
            raise ValueError("Expected seven Inspire arm joints on the torso-to-wrist chain")
        self.low, self.high = np.asarray(limits).T
        rng = np.random.default_rng(41)
        uniform = rng.uniform(self.low, self.high, size=(samples // 2, 7))
        local = np.clip(rng.normal(nominal, 0.65, size=(samples // 2, 7)), self.low, self.high)
        self.seeds = np.vstack((nominal, uniform, local))
        self.points, self.rotations, _, _ = self.fk(self.seeds)
        self.inverse_points = -(self.rotations.swapaxes(-1, -2) @ self.points[..., None])[..., 0]

    def fk(self, joints):
        shape = joints.shape[:-1]
        point = np.zeros((*shape, 3))
        basis = np.broadcast_to(np.eye(3), (*shape, 3, 3))
        pivots = np.empty((*shape, 7, 3))
        axes = np.empty_like(pivots)
        for offset, orient, axis, column in self.chain:
            point = point + (basis @ offset[..., None])[..., 0]
            basis = basis @ orient
            if column is not None:
                pivots[..., column, :] = point
                axes[..., column, :] = (basis @ axis[..., None])[..., 0]
                basis = basis @ rotation(axis, joints[..., column])
        point = point + (basis @ np.asarray(TCP_OFFSET)[..., None])[..., 0]
        return point, basis, pivots, axes

    def seeds_for(self, xyz, orient, count=3):
        # Compare the requested torso origin in the grasp frame with the inverted samples.
        inverse_point = -(orient.T @ xyz)
        translation = ((self.inverse_points - inverse_point) ** 2).sum(axis=1)
        angle = ((self.rotations - orient) ** 2).sum(axis=(1, 2))
        distance = translation + 0.025 * angle
        return self.seeds[np.argsort(distance)[:count]]

    def stance_reach(self, goals, orientations):
        """Test the approach, grasp and lift endpoints for a batch of standing poses."""
        # Seed from the precomputed reachability samples closest to the approach pose.
        approach = goals["approach"]
        position_cost = np.sum(self.points**2, axis=1) - 2 * approach @ self.points.T
        orientation_cost = -2 * orientations.reshape(-1, 9) @ self.rotations.reshape(-1, 9).T
        joints = self.seeds[np.argmin(position_cost + 0.025 * orientation_cost, axis=1)]
        feasible = np.ones(len(joints), dtype=bool)
        for xyz in (approach, goals["grasp"], goals["lift"]):
            indices = np.flatnonzero(feasible)
            if not len(indices):
                break
            q = joints[indices]
            desired = orientations[indices]
            for _ in range(55):
                point, basis, pivots, axes = self.fk(q)
                pos_error = xyz[indices] - point
                delta = desired @ basis.swapaxes(-1, -2)
                vector = np.stack((delta[:, 2, 1] - delta[:, 1, 2], delta[:, 0, 2] - delta[:, 2, 0],
                                   delta[:, 1, 0] - delta[:, 0, 1]), axis=1) / 2
                sine = np.linalg.norm(vector, axis=1)
                cosine = np.clip((np.trace(delta, axis1=1, axis2=2) - 1) / 2, -1, 1)
                angle = np.arctan2(sine, cosine)
                reached = (np.linalg.norm(pos_error, axis=1) < 0.015) & (angle < 0.23)
                if reached.all():
                    break
                rot_error = vector * (angle / np.maximum(sine, 1e-9))[:, None]
                jac = np.concatenate((np.cross(axes, point[:, None] - pivots), 0.18 * axes), axis=-1)
                jac = jac.swapaxes(-1, -2)
                transpose = jac.swapaxes(-1, -2)
                error = np.concatenate((pos_error, 0.18 * rot_error), axis=-1)
                step = transpose @ np.linalg.solve(jac @ transpose + 0.05**2 * np.eye(6), error[..., None])
                update = np.clip(step[..., 0], -0.15, 0.15)
                q = np.clip(q + np.where(reached[:, None], 0, update), self.low, self.high)
            joints[indices] = q
            feasible[indices] = reached
        return feasible

    def project_stances(self, goal, grasp_yaw, body_to_torso, torso_in_heading):
        """Place the inverted samples at the grasp and slice for upright G1 stances."""
        grasp_basis = grasp_rotation(grasp_yaw)
        torso_xyz = goal + self.inverse_points @ grasp_basis.T
        heading_basis = grasp_basis @ self.rotations.swapaxes(-1, -2) @ torso_in_heading.T
        ground_xyz = torso_xyz - (heading_basis @ body_to_torso[:, None])[..., 0]
        angles = np.arctan2(heading_basis[:, 1, 0], heading_basis[:, 0, 0])
        upright = heading_basis[:, 2, 2]
        distance = np.linalg.norm(ground_xyz[:, :2] - goal[:2], axis=1)
        quality = np.abs(ground_xyz[:, 2]) + 0.35 * (1 - upright)
        valid = np.flatnonzero((np.abs(ground_xyz[:, 2]) < 0.07) & (upright > 0.94)
                               & (distance > 0.28) & (distance < 0.75))
        ordered = valid[np.argsort(quality[valid])]
        proposals = {}
        for index in ordered:
            xy = ground_xyz[index, :2]
            yaw = angles[index]
            toward = math.atan2(goal[1] - xy[1], goal[0] - xy[0])
            if abs(math.remainder(toward - yaw, math.tau)) > 0.55:
                continue
            key = tuple(np.rint(np.r_[xy / 0.08, yaw / 0.15]).astype(int))
            proposals.setdefault(key, (xy, yaw))
            if len(proposals) >= 12:
                break
        return list(proposals.values())

    def solve(self, xyz, orient, seed):
        joints = np.clip(seed, self.low, self.high)
        for _ in range(75):
            point, basis, pivots, axes = self.fk(joints)
            pos = xyz - point
            rot = orientation_error(orient, basis)
            jacobian = np.concatenate((np.cross(axes, point - pivots).T, 0.18 * axes.T))
            if np.linalg.norm(pos) < 0.014 and np.linalg.norm(rot) < 0.22:
                margin = np.min(np.minimum(joints - self.low, self.high - joints))
                return joints, np.linalg.svd(jacobian, compute_uv=False)[-1] + 0.15 * margin
            delta = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + 0.05**2 * np.eye(6), np.r_[pos, 0.18 * rot]
            )
            joints = np.clip(joints + np.clip(delta, -0.15, 0.15), self.low, self.high)
        return None

    def check_grasp(self, goal, heading, torso_xyz, torso_basis, pregrasp, occupied, home=None, carry_xy=None):
        """Solve the commanded waypoints and check the sampled arm sweep against observed depth."""
        approach = goal + (0, 0, APPROACH_Z)
        lift = goal + (0, 0, LIFT_Z)
        point, _, _, _ = self.fk(pregrasp)
        start = torso_xyz + torso_basis @ point
        nearby = occupied[(np.abs(occupied - goal) < (0.95, 0.95, 0.85)).all(axis=1)]
        # Target points are expected to contact the gripper.
        nearby = nearby[np.linalg.norm(nearby - goal, axis=1) > 0.065]
        joints = pregrasp
        scores = []
        orient = torso_basis.T @ grasp_rotation(heading)
        start_basis = self.fk(pregrasp)[1]
        if home is not None:
            for posture in np.linspace(home, pregrasp, 8):
                if self.collides(posture, torso_xyz, torso_basis, nearby):
                    return None
        waypoints = [start, approach, goal, lift]
        if carry_xy is not None:
            direction = carry_xy - goal[:2]
            carry_offset = 0.13 * direction / max(np.linalg.norm(direction), 1e-6)
            waypoints.append(lift + np.r_[carry_offset, 0.0])
        for phase, (a, b) in enumerate(zip(waypoints, waypoints[1:])):
            for fraction in (0.25, 0.5, 0.75, 1.0):
                xyz = torso_basis.T @ (a + fraction * (b - a) - torso_xyz)
                basis = orient
                if phase == 0:
                    blended = start_basis + fraction * (orient - start_basis)
                    u, _, v = np.linalg.svd(blended)
                    u[:, -1] *= np.linalg.det(u @ v)
                    basis = u @ v
                solution = self.solve(xyz, basis, joints)
                if solution is None:
                    for seed in self.seeds_for(xyz, basis):
                        solution = self.solve(xyz, basis, seed)
                        if solution is not None:
                            break
                if solution is None:
                    return None
                next_joints, score = solution
                if any(self.collides(q, torso_xyz, torso_basis, nearby)
                       for q in np.linspace(joints, next_joints, 4)):
                    return None
                joints = next_joints
                scores.append(score)
        return min(scores)

    def collides(self, joints, torso_xyz, torso_basis, obstacles):
        point, _, pivots, _ = self.fk(joints)
        ends = torso_xyz + np.vstack((pivots, point)) @ torso_basis.T
        # Sample centerlines; the final TCP may pass close to the shelf surface.
        segments = ends[:-1, None] + np.linspace(0, 1, 5)[None, :, None] * np.diff(ends, axis=0)[:, None]
        radii = np.r_[np.full(6, 0.045), 0.022]
        return bool(np.any(((segments[:, :, None] - obstacles) ** 2).sum(axis=-1) < radii[:, None, None] ** 2))


class FloorMap:
    """Fuse observed floor and obstacle points into an inflated XY grid."""

    def __init__(self, origin, resolution=0.05, radius=0.30):
        self.resolution = resolution
        self.radius = radius
        self.origin = np.asarray(origin) - 7.0
        self.floor = np.zeros((round(14 / resolution),) * 2, dtype=bool)
        self.obstacles = self.floor.copy()
        self.points = {}
        self.robot_seen = self.floor.copy()

    def cells(self, xy):
        return np.floor((np.asarray(xy) - self.origin) / self.resolution).astype(int)

    def xy(self, cell):
        return self.origin + (np.asarray(cell) + 0.5) * self.resolution

    def valid(self, cells):
        return ((cells >= 0) & (cells < self.floor.shape)).all(axis=-1)

    def observe(self, points, robot_xy, floor_z):
        cells = self.cells(points[:, :2])
        height = points[:, 2] - floor_z
        valid = self.valid(cells)
        floor_cells = cells[valid & (np.abs(height) < 0.045)]
        self.floor[tuple(floor_cells.T)] = True
        # Flat aisle assumption: the projected sightline to a visible floor return
        # connects it to the current footprint. Obstacle evidence always wins.
        robot = self.cells(robot_xy)
        visible = np.unique(floor_cells, axis=0)
        if len(visible):
            steps = max(2, int(np.abs(visible - robot).max()) + 1)
            rays = np.rint(robot + np.linspace(0, 1, steps)[:, None, None] * (visible - robot)).astype(int)
            self.floor[tuple(rays.reshape(-1, 2).T)] = True
        obstacles = valid & (height > 0.075) & (height < 1.75)
        obstacles &= np.linalg.norm(points[:, :2] - robot_xy, axis=1) > 0.25
        self.obstacles[tuple(cells[obstacles].T)] = True
        solid = points[obstacles]
        indices = np.floor(solid / 0.035).astype(int)
        self.points.update(zip(map(tuple, indices), solid))
        # The robot's immediate footprint is observed through its ground contact.
        r = math.ceil((self.radius + 0.10) / self.resolution)
        self.stamp(self.robot_seen, robot, r)

    def stamp(self, grid, center, radius):
        cells = np.asarray([center + (i, j) for i, j in product(range(-radius, radius + 1), repeat=2)
                            if i * i + j * j <= radius * radius])
        grid[tuple(cells[self.valid(cells)].T)] = True

    def labels(self):
        # Close small holes between sampled floor pixels without filling unseen regions.
        known = self.floor.copy()
        for axis in (0, 1):
            view = known.T if axis else known
            view[1:-1] |= view[:-2] & view[2:]
            fill = view[:-3] & view[3:]
            view[1:-2] |= fill
            view[2:-1] |= fill
        radius = math.ceil(self.radius / self.resolution)
        inflated = np.zeros_like(self.obstacles)
        padded = np.pad(self.obstacles, radius)
        n, m = inflated.shape
        for i, j in product(range(-radius, radius + 1), repeat=2):
            if i * i + j * j <= radius * radius:
                inflated |= padded[radius+i:radius+i+n, radius+j:radius+j+m]
        labels = np.full(self.floor.shape, UNKNOWN, dtype=np.uint8)
        labels[known | self.robot_seen] = WALKABLE
        labels[inflated] = BLOCKED
        labels[self.obstacles] = OBSTACLE
        return labels

    def routes(self, start, labels=None):
        return Routes(self, start, labels)

    def segment_cells(self, a, b):
        n = 1 + math.ceil(np.linalg.norm(np.asarray(a) - b) / (self.resolution / 3))
        return self.cells(np.linspace(a, b, n))

    def depth_labels(self, points, floor_z, labels):
        """Color only measured floor and obstacle pixels, preserving occlusions."""
        cells = self.cells(points[:, :2])
        valid = self.valid(cells)
        height = points[:, 2] - floor_z
        floor = valid & (np.abs(height) < 0.045)
        above_floor = valid & (height > 0.075) & (height < 1.75)
        values = np.full(len(points), UNKNOWN, dtype=np.uint8)
        values[floor] = labels[tuple(cells[floor].T)]
        values[above_floor] = np.where(labels[tuple(cells[above_floor].T)] == OBSTACLE, OBSTACLE, UNKNOWN)
        return values


class Routes:
    def __init__(self, floor_map, start, labels=None):
        self.floor_map = floor_map
        self.free = (floor_map.labels() if labels is None else labels) == WALKABLE
        cell = tuple(floor_map.cells(start))
        self.parents = {}
        if not floor_map.valid(np.array(cell)) or not self.free[cell]:
            return
        n, m = self.free.shape
        queue = deque([cell])
        self.parents[cell] = None
        while queue:
            x, y = queue.popleft()
            for i, j in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                other = (x + i, y + j)
                if (0 <= other[0] < n and 0 <= other[1] < m
                        and self.free[other] and other not in self.parents):
                    self.parents[other] = (x, y)
                    queue.append(other)

    def clear_segment(self, a, b):
        cells = self.floor_map.segment_cells(a, b)
        return self.floor_map.valid(cells).all() and self.free[tuple(cells.T)].all()

    def path(self, goal):
        cell = tuple(self.floor_map.cells(goal))
        if cell not in self.parents:
            return None
        chain = []
        while cell is not None:
            chain.append(self.floor_map.xy(cell))
            cell = self.parents[cell]
        chain.reverse()
        chain[-1] = np.asarray(goal)
        waypoints = []
        while len(chain) > 1:
            end = 1
            while end + 1 < len(chain) and self.clear_segment(chain[0], chain[end + 1]):
                end += 1
            waypoints.append(chain[end])
            chain = chain[end:]
        return waypoints or [np.asarray(goal)]


@dataclass
class Stance:
    xy: np.ndarray
    yaw: float
    grasp_yaw: float
    route: list


@dataclass
class StanceRegion:
    origin: np.ndarray
    resolution: float
    mask: np.ndarray
    stop_mask: np.ndarray
    approach: np.ndarray
    outward_shift: float

    def centers(self):
        return self.origin + (np.argwhere(self.mask) + 0.5) * self.resolution


def build_stance_region(reach, goal, preferred, ground_z, torso_offset, torso_basis, aisle_bounds,
                        lift_height, obstacle=None, *, grasp_height=0.0, approach_height=APPROACH_Z,
                        grasp_retreat=0.0, approach_retreat=0.0):
    """Rasterize reachable body positions on the aisle side of the detected target."""
    resolution = 0.045
    # Extend the old grid two rows toward the aisle, preserving all original cell centers.
    shape = (17, 19)
    side = math.copysign(1.0, goal[1] - np.mean(aisle_bounds))
    origin = goal[:2] - (0, side * (0.37 + resolution)) - np.asarray(shape) * resolution / 2
    cells = np.indices(shape).reshape(2, -1).T
    xy = origin + (cells + 0.5) * resolution
    relative = goal[:2] - xy
    usable = (relative[:, 1] * side > 0.20) & (np.linalg.norm(relative, axis=1) < 0.74 + 2 * resolution)
    usable &= (xy[:, 1] >= aisle_bounds[0] + 0.18) & (xy[:, 1] <= aisle_bounds[1] - 0.18)
    if obstacle is not None:
        center, half_size = obstacle
        usable &= (np.abs(xy - center) > half_size + 0.23).any(axis=1)
    cells, xy, relative = cells[usable], xy[usable], relative[usable]
    if not len(cells):
        return None
    yaw = np.arctan2(relative[:, 1], relative[:, 0])
    basis = yaw_rotation(yaw)
    torso_positions = np.column_stack((xy, np.full(len(xy), ground_z))) + (basis @ torso_offset[:, None])[..., 0]
    inverse_torso = (basis @ torso_basis).swapaxes(-1, -2)
    grasp_in_torso = inverse_torso @ grasp_rotation(yaw)
    forward = basis[:, :, 0]
    grasp = goal + (0, 0, grasp_height) - grasp_retreat * forward
    approach = grasp + (0, 0, approach_height) - approach_retreat * forward
    goals = {
        name: (inverse_torso @ (xyz - torso_positions)[..., None])[..., 0]
        for name, xyz in (("approach", approach), ("grasp", grasp), ("lift", grasp + (0, 0, lift_height)))
    }
    reachable = reach.stance_reach(goals, grasp_in_torso)
    mask = np.zeros(shape, dtype=bool)
    mask[tuple(cells[reachable].T)] = True
    if not mask.any():
        return None
    # Aim for an interior cell near the original approach point where possible.
    padded = np.pad(mask, 1)
    interior = mask & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    candidates = origin + (np.argwhere(interior if interior.any() else mask) + 0.5) * resolution
    baseline = candidates[np.argmin(np.linalg.norm(candidates - preferred, axis=1))]
    rows = np.flatnonzero(mask.any(axis=0))
    edge_row = rows[0] if side > 0 else rows[-1]
    stop_mask = mask & (np.arange(shape[1]) == edge_row)
    edge = origin + (np.argwhere(stop_mask) + 0.5) * resolution
    approach = edge[np.argmin(np.abs(edge[:, 0] - baseline[0]))]
    outward_shift = float(side * (baseline[1] - approach[1]))
    return StanceRegion(origin, resolution, mask, stop_mask, approach, outward_shift)


def select_stance(start, target, shelf_yaw, routes, score_grasp, rejected, standoff, projected=()):
    poses = list(projected)
    for distance, lateral, turn in product(
        (standoff, standoff + 0.08, standoff - 0.06, standoff + 0.15),
        (0., -0.13, 0.13, -0.24, 0.24), (0., -0.18, 0.18),
    ):
        if distance < 0.28:
            continue
        xy = target[:2] + (yaw_rotation(shelf_yaw) @ (-distance, lateral, 0))[:2]
        yaw = math.atan2(target[1] - xy[1], target[0] - xy[0]) + turn
        poses.append((xy, yaw))
    candidates = []
    for xy, yaw in poses:
        if any(np.linalg.norm(xy - old) < 0.075 for old in rejected):
            continue
        path = routes.path(xy)
        if path is not None:
            length = np.linalg.norm(np.diff(np.vstack((start, path)), axis=0), axis=1).sum()
            turn = abs(math.remainder(shelf_yaw - yaw, math.tau))
            candidates.append((length + 0.4 * turn, xy, yaw, path))
    best = None
    best_cost = math.inf
    # Keep the planning cost bounded after finding several feasible stances.
    feasible = 0
    for travel, xy, yaw, path in sorted(candidates, key=lambda candidate: candidate[0]):
        for heading in (shelf_yaw, shelf_yaw - 0.26, shelf_yaw + 0.26):
            quality = score_grasp(xy, yaw, heading)
            if quality is None:
                continue
            feasible += 1
            cost = travel - 2.0 * quality + 0.2 * abs(heading - shelf_yaw)
            if cost < best_cost:
                best = Stance(xy, yaw, heading, path)
                best_cost = cost
        if feasible >= 4:
            break
    return best
