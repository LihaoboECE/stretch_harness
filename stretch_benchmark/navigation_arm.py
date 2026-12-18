"""Estimate arm clearance in transit and validate stationary joint adjustments."""

import mujoco
import numpy as np
from scipy.spatial import cKDTree

from stretch3_harness.gripper_path import MANIP_JOINTS
from .navigation_space import local, robot_boxes, rotation, sweep


TRANSPORT_AXES = ("lift", "arm", "wrist_yaw")
TRAVEL_PARTS = ("link_arm", "link_wrist", "link_DW3", "link_gripper",
                "rubber_tip", "link_SG3", "link_d405")
TRAVEL_MARGIN = .015


def travel_boxes(sim, base):
    """Copy measured arm geometry in base coordinates under the simulation lock."""
    transform = rotation(-base[2]) @ sim.map_from_world[:3, :3]
    return [(name, center, axes, half.copy())
            for name, center, axes, half in robot_boxes(sim.model, sim.data, transform)
            if name.startswith(TRAVEL_PARTS)]


def grip_state(sim):
    """A close command can back off slightly while the pads are still loaded."""
    jaw = sim.gripper
    measured = sim.data.joint("joint_gripper_slide").qpos[0]
    # Measure deflection against the actual servo setpoint, not a future goal
    # or the direction of the last command. This is not a grasp verdict.
    return bool(measured - jaw.control[0] > .01 * np.ptp(jaw.slide))


def arm_clearance(scene, poses):
    """Report new proximity to observed surfaces. Never turn a 2D crossing into a veto."""
    boxes = scene.arm_boxes
    if not boxes or not len(poses) or not len(scene.points):
        return None
    if scene.point_tree is None:
        scene.point_tree = cKDTree(scene.points)
    summary = dict(margin_m=TRAVEL_MARGIN)
    first = len(poses)
    c, s = np.cos(poses[:, 2]), np.sin(poses[:, 2])
    for name, center, axes, half in boxes:
        # Broad phase in 3D, then test each point against the oriented box
        # at the corresponding pose. This also covers in-place turns.
        xy = sweep(poses, center[None])[:, 0]
        xyz = np.c_[xy, np.full(len(xy), center[2])]
        near = scene.point_tree.query_ball_point(xyz, np.linalg.norm(half + TRAVEL_MARGIN))
        counts = np.fromiter(map(len, near), int)
        if not counts.any():
            continue
        i = np.repeat(np.arange(len(poses)), counts)
        ids = np.concatenate(near).astype(int)
        dx, dy, dz = (scene.points[ids] - xyz[i]).T
        local_delta = np.c_[c[i]*dx + s[i]*dy, c[i]*dy - s[i]*dx, dz]
        gap = (np.abs(local_delta @ axes) - half).max(axis=1)
        close = gap <= TRAVEL_MARGIN
        if not close.any():
            continue
        initial = close & (i == 0)
        if initial.any():
            summary["near_at_start"] = True
            baseline = np.full(len(scene.points), np.inf)
            baseline[ids[initial]] = gap[initial]
            close &= gap < baseline[ids] - .001
        if close.any():
            k = np.flatnonzero(close)[0]
            if i[k] < first:
                first = int(i[k])
                summary["near_ahead"] = dict(part=name, sample=first,
                    xyz_m=scene.points[ids[k]].astype(float).round(3).tolist(),
                    bottom_m=round(float(center[2] - abs(axes[2]) @ half), 3))
    return summary


def joint_names(axis):
    return [f"joint_arm_l{i}" for i in range(4)] if axis == "arm" else ["joint_" + axis]


def arm_state(sim):
    result = {}
    for axis in TRANSPORT_AXES:
        q = sum(sim.data.joint(name).qpos[0] for name in joint_names(axis))
        result[axis] = dict(current=round(float(q), 4), limits=sim.model.actuator(axis).ctrlrange.tolist())
    return result


def hand_points(sim, base):
    """Measured robot geometry only. Caller holds the simulation lock."""
    pads = []
    for side in ("left", "right"):
        body = sim.model.body("rubber_tip_" + side)
        index = next(i for i in range(body.geomadr[0], body.geomadr[0] + body.geomnum[0])
                     if sim.model.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX)
        pads.append(sim.data.geom_xpos[index])
    xyz = np.array([sim.data.body("link_grasp_center").xpos, *pads,
                    sim.data.body("link_SG3_gripper_body").xpos])
    return local(xyz @ sim.map_from_world[:3, :3].T + sim.map_from_world[:3, 3], base)


def check_adjustment(sim, lock, scene, axis, target, cancel):
    """Replay a single monotone joint motion without writing to the simulation."""
    if axis not in TRANSPORT_AXES or not np.isfinite(target):
        raise ValueError("Invalid transport joint or target. Preserve wrist tilt.")
    model = sim.model
    data = mujoco.MjData(model)
    root = model.body("base_link").id
    own = model.body_rootid == root
    with lock:
        if sim.goal or sim.manip_base_x is not None or np.linalg.norm(sim.base_command) > .001:
            raise ValueError("Stop the base before adjusting the arm.")
        base = sim.base()
        transform = rotation(-base[2]) @ sim.map_from_world[:3, :3]
        current = arm_state(sim)[axis]
        # Copy proprioception only. The simulator's scene objects are never
        # used for planning or obstacle clearance.
        for j in np.flatnonzero(own[model.jnt_bodyid]):
            data.joint(j).qpos[:] = sim.data.joint(j).qpos
    low, high = current["limits"]
    delta = target - current["current"]
    if not low <= target <= high or abs(delta) < .002:
        raise ValueError(f"Choose a different {axis} target within [{low}, {high}].")
    names = joint_names(axis)
    start = np.array([data.joint(n).qpos[0] for n in names])
    steps = int(np.ceil(abs(delta) / (.01 if axis in ("lift", "arm") else .03)))
    # This check is only for a requested stationary joint motion, never a driving veto.
    points = local(scene.points, base)
    tree = cKDTree(points)
    previous = {}
    i = 0
    while i <= steps:
        if cancel.is_set():
            raise InterruptedError("Arm adjustment cancelled")
        for name, initial in zip(names, start):
            data.joint(name).qpos[0] = initial + (target - start.sum()) * i / (steps * len(names))
        mujoco.mj_fwdPosition(model, data)
        bodies = model.geom_bodyid[data.contact.geom].reshape(-1, 2)
        self_hits = {tuple(pair) for pair in bodies[own[bodies].all(axis=1)]}
        if i == 0:
            existing = self_hits
        if self_hits - existing:
            raise ValueError("Arm adjustment would contact the robot.")
        nearby = {}
        for box, (name, center, axes, half) in enumerate(robot_boxes(model, data, transform)):
            if not name.startswith((*TRAVEL_PARTS, "link_lift")):
                continue
            radius = np.linalg.norm(half + .01)
            indices = tree.query_ball_point(center, radius)
            if not indices:
                continue
            # Signed distance to the nearest face in box coordinates. A negative
            # value measures penetration. Keep each box/point pair separate.
            gaps = (np.abs((points[indices] - center) @ axes) - half).max(axis=1)
            for k in np.flatnonzero(gaps <= .01):
                point = indices[k]
                pair = (box, point)
                gap = gaps[k]
                nearby[pair] = gap
                if i == 0:
                    continue
                if pair not in previous:
                    reason = "new proximity"
                elif gap < previous[pair] - 1e-8:
                    reason = "moving deeper"
                elif i == steps:
                    reason = "still within 10 mm at endpoint"
                else:
                    continue
                obstacle = points[point] @ rotation(base[2]).T + [*base[:2], 0.]
                return dict(blocked=name, obstacle=obstacle.round(3).tolist(), fraction=round(i / steps, 3),
                            reason=reason, gap_m=round(float(gap), 5))
        if i == 0 and nearby:
            # Resolve the initial direction of escape before a coarse step
            # can cross a thin contact. Re-entry counts as a new obstruction.
            steps = int(np.ceil(abs(delta) / (.005 if axis == "wrist_yaw" else .002)))
        previous = nearby
        i += 1
    return None


def move_arm(robot, axis, target):
    # travel_arm addresses one actuator, never changes the finger servo or base.
    sent = robot.client.send_action(dict(travel_arm={axis: target}))
    tolerance = .01 if axis in ("arm", "lift") else .04
    result = robot._wait(lambda s: abs(s["joint_positions"][MANIP_JOINTS[axis]] - target) < tolerance,
                         step=sent["step"], arm_motion=True, watched=[MANIP_JOINTS[axis]])
    return result["target_reached"]
