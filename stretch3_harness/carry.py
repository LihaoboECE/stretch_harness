"""Compare a stationary surface with a gripper-relative hypothesis using live RGB-D."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def transform(pose):
    xyz = np.array([pose[k] for k in ("x", "y", "z")])
    rotation = Rotation.from_euler("xyz", [pose[k] for k in ("roll", "pitch", "yaw")])
    return xyz, rotation


def support(points, colors, cameras):
    """Count distinct pixels. Closer occluders and missing depth give no negative evidence."""
    matches = exposed = 0
    for rgb, depth, K, pose in cameras:
        p = (points - pose[:3, 3]) @ pose[:3, :3]
        ids = np.flatnonzero(p[:, 2] > .01)
        uv = p[ids] @ K.T
        x, y = np.rint(uv[:, :2] / uv[:, 2:]).astype(int).T
        h, w = depth.shape
        keep = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        x, y, ids = x[keep], y[keep], ids[keep]
        # Only the nearest hypothesized surface is visible in each pixel.
        order = np.argsort(p[ids, 2])
        _, first = np.unique((y * w + x)[order], return_index=True)
        idx = order[first]
        x, y, ids = x[idx], y[idx], ids[idx]
        delta = depth[y, x] - p[ids, 2]
        valid = np.isfinite(delta) & (depth[y, x] > .01)
        similar = np.abs(rgb[y, x].astype(float) - colors[ids]).mean(1) < 55
        matches += int(np.count_nonzero(valid & (np.abs(delta) <= .012) & similar))
        exposed += int(np.count_nonzero(valid & (delta > .018)))
    return dict(matches=matches, clear_behind=exposed)


class Carry:
    """Single rigid-load estimate. Only observed points are stored, in the grasp frame."""
    def __init__(self, name, points, colors, pose, angle):
        self.name = name
        self.initial = points.copy()
        self.colors = colors.copy()
        self.origin, rotation = transform(pose)
        self.local = rotation.inv().apply(points - self.origin)
        self.angle = angle
        self.attached = False
        self.misses = 0
        self.report = dict(name=name, status="candidate", attached=False)

    def predict(self, pose):
        origin, rotation = transform(pose)
        return rotation.apply(self.local) + origin

    def assess(self, pose, cameras):
        predicted = self.predict(pose)
        delta = (predicted - self.initial).mean(axis=0)
        moving = support(predicted, self.colors, cameras)
        static = support(self.initial, self.colors, cameras)
        m, s = moving["matches"], static["matches"]
        displaced = np.linalg.norm(delta) >= .018
        # Require actual surface evidence, never the commanded displacement alone.
        follows = displaced and m >= 8 and m > 1.25 * s and m > moving["clear_behind"] * .4
        absent = moving["clear_behind"] >= max(10, m * 4)
        stayed = displaced and s >= 8 and s > 1.6 * m and absent
        if self.attached:
            self.misses = self.misses + 1 if absent else 0
            if self.misses >= 2:
                self.attached = False
                status = "lost"
            else:
                status = "retained_likely" if m >= 8 and not absent else "uncertain"
        elif follows:
            self.attached = True
            status = "moving_with_gripper"
        elif stayed:
            status = "stationary_likely"
        else:
            status = "uncertain" if displaced else "candidate"
        self.report = dict(name=self.name, status=status, attached=self.attached,
                           predicted_center_m=predicted.mean(0).round(5).tolist(),
                           predicted_delta_m=delta.round(5).tolist(), live_pixels_if_carried=moving,
                           live_pixels_if_stationary=static)
        return predicted


def grasp_surface(points, center, voxel_size):
    """Flood from the closest sample, excluding disconnected mask/depth artifacts."""
    radius = np.clip(2 * voxel_size, .025, .08)
    tree = cKDTree(points)
    selected = np.zeros(len(points), dtype=bool)
    frontier = [tree.query(center)[1]]
    selected[frontier] = True
    while len(frontier):
        ids = np.unique(np.concatenate(tree.query_ball_point(points[frontier], radius)))
        frontier = ids[~selected[ids]]
        selected[frontier] = True
    return selected


def candidate(cloud, pose, angle):
    """Require nearby surface evidence and avoid ambiguous automatic assignments."""
    center, _ = transform(pose)
    choices = []
    for key in cloud.centers:
        points = cloud.points[cloud.labels == key]
        if len(points) < 5 or np.ptp(points, axis=0).max() > .65:
            continue
        near = np.linalg.norm(points - center, axis=1)
        if (near <= .105).sum() < 5:
            continue
        surface = grasp_surface(points, center, cloud.voxel_size_for(key))
        distance = np.linalg.norm(points[surface].mean(0) - center)
        if (near[surface] <= .105).sum() >= 5 and distance <= .25:
            choices.append((distance, key, surface))
    if not choices:
        return None
    choices.sort()
    if len(choices) > 1 and choices[1][0] - choices[0][0] < .02:
        return None
    _, key, surface = choices[0]
    mask = cloud.labels == key
    track = Carry(key, cloud.points[mask][surface], cloud.rgb[mask][surface], pose, angle)
    track.surface = surface
    return track
