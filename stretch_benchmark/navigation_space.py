"""Measured navigation scene and the base portion of the swept-volume check."""
from itertools import product
from math import cos, sin
from time import monotonic

import numpy as np

from .blender_workspace import read_snapshot


def rotation(yaw):
    c, s = cos(yaw), sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def local(points, base):
    return (points - [*base[:2], 0]) @ rotation(base[2])


def robot_boxes(model, data, transform):
    root = model.body("base_link").id
    offset = data.body(root).xpos.copy()
    offset[2] = 0.
    own = model.body_rootid[model.geom_bodyid] == root
    active = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    boxes = []
    for i in np.flatnonzero(own & active):
        name = model.body(model.geom_bodyid[i]).name
        center = transform @ (data.geom_xpos[i] - offset)
        axes = transform @ data.geom_xmat[i].reshape(3, 3)
        box = model.geom_aabb[i]
        boxes.append((name, center + axes @ box[:3], axes, box[3:]))
    return boxes


def sweep(poses, points):
    c, s = np.cos(poses[:, 2:3]), np.sin(poses[:, 2:3])
    x, y = points[:, 0], points[:, 1]
    return np.stack((poses[:, 0:1] + c*x - s*y, poses[:, 1:2] + s*x + c*y), axis=-1)


# The SE3 base tapers behind the wheels. This outline encloses its collision
# mesh with a margin without adding fictitious rectangular rear corners.
def inside_base(x, y):
    return -.29 <= x <= .08 and abs(y) <= .19 - 1.3 * max(0., -.215-x)


BASE = np.array([(x,y) for x,y in product(np.linspace(-.29,.08,19), np.linspace(-.19,.19,19))
                 if inside_base(x, y)])


class Scene:
    arm = None
    arm_boxes = None
    point_tree = None
    grip_active = False
    hand = None  # Base-relative grasp centre, left/right pads and palm, in metres.

    def __init__(self, snapshot):
        self.base = snapshot["base"]
        self.joints = snapshot.get("joint_positions")
        self.capture_ns = int(snapshot.get("capture_ns", 0))
        self.head_capture_ns = int(snapshot.get("head_capture_ns", 0))
        self.bridge_id = str(snapshot.get("bridge_id", ""))
        self.head_rgb = snapshot.get("head_rgb")
        self.wrist_rgb = snapshot.get("wrist_rgb")
        self.head_pose = snapshot.get("head_pose")
        self.origin, self.step = snapshot["origin"], float(snapshot["step"])
        self.stamp = float(snapshot["stamp"])
        self.known = snapshot["known"].astype(bool)
        self.blocked = snapshot["occupied"].astype(bool)
        self.points = snapshot["points"]
        if not snapshot["padding"]:
            idx = tuple(self.cells(sweep(self.base[None], BASE)[0]).T)
            self.blocked[idx] &= snapshot["raw"][idx].astype(bool)

    @classmethod
    def read(cls, file, period):
        snapshot = read_snapshot(file)
        if monotonic() - float(snapshot["stamp"]) > max(2., 2 * period + .5):
            raise ValueError("Navigation map stale. Stop and obtain fresh depth.")
        return cls(snapshot)

    def cells(self, points):
        idx = np.floor((points[..., :2] - self.origin) / self.step).astype(int)
        if (idx < 0).any() or (idx >= self.known.shape).any():
            raise ValueError("Outside map")
        return idx

    def check(self, poses):
        """Include turns and the braking horizon using the same footprint as route previews."""
        for start in range(0, len(poses), 48):
            batch = poses[start:start+48]
            xy = sweep(batch, BASE)
            idx = self.cells(xy)
            known = self.known[tuple(idx.T)].T
            blocked = self.blocked[tuple(idx.T)].T
            if np.any(~known | blocked):
                i, j = np.argwhere(~known | blocked)[0]
                why = "unknown floor" if not known[i, j] else "occupied floor"
                return dict(blocked=why, sample=start + int(i), base_xyt=batch[i].round(3).tolist(),
                            obstacle=xy[i, j].round(3).tolist())
        return None
