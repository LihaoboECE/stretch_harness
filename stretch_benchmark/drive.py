"""Smooth differential-drive paths in the planar map."""
from math import atan2, cos, hypot, pi, sin, sqrt

import numpy as np


BASE_XY_TOLERANCE_M = .030
# Leave room for wheel slip during the final turn after a translation.
FINAL_TURN_DISTANCE_M = .008
BASE_ACCELERATION = np.array([.12, .50])  # m/s², rad/s²


def braking_path(pose, speed, turn, reaction_s=.20):
    """Coast through a monitor tick plus latency, then brake each axis to rest."""
    velocity = np.array([speed, turn])
    stop = np.abs(velocity) / BASE_ACCELERATION
    t = np.linspace(0., reaction_s + stop.max(), 17)
    braking = np.maximum(t[:, None] - reaction_s, 0.)
    rates = np.sign(velocity) * np.maximum(0., np.abs(velocity) - braking * BASE_ACCELERATION)
    ds, da = ((rates[1:] + rates[:-1]) * (.5 * t[1])).T
    yaw = pose[2] + da.cumsum()
    mid = yaw - da / 2
    return np.vstack((pose, np.c_[pose[0] + (ds*np.cos(mid)).cumsum(),
                                  pose[1] + (ds*np.sin(mid)).cumsum(), yaw]))


def wrap(angle):
    return atan2(sin(angle), cos(angle))


def path(start, goal, via, reverse=False):
    """Trim corners with tangent quadratic Beziers. Sample translation AND turns."""
    points = [np.asarray(start[:2], float)]
    for xy in via:
        if np.linalg.norm(xy - points[-1]) < .05:
            raise ValueError("Separate intermediate points by at least 5 cm.")
        points.append(np.asarray(xy, float))
    if via and np.linalg.norm(goal[:2] - points[-1]) < .05:
        raise ValueError("Do not repeat the destination.")
    points.append(np.asarray(goal[:2], float))
    if not np.isfinite(np.r_[np.ravel(points), start[2], goal[2]]).all():
        raise ValueError("Invalid route coordinates")
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    if sum(lengths) > 15:
        raise ValueError("Route exceeds 15 m. Choose an intermediate destination.")
    xy = [points[0]]

    def line(end):
        n = int(np.ceil(np.linalg.norm(end - xy[-1]) / .018))
        xy.extend(np.linspace(xy[-1], end, n + 1)[1:])

    for i, corner in enumerate(points[1:-1], 1):
        before = (corner - points[i-1]) / lengths[i-1]
        after = (points[i+1] - corner) / lengths[i]
        radius = min(.40, .43 * min(lengths[i-1], lengths[i]))
        if before @ after < -.6:
            raise ValueError("Hairpin bend. Give the turn more room.")
        a, b = corner - radius * before, corner + radius * after
        line(a)
        for t in np.linspace(0, 1, int(np.ceil(2 * radius / .018)) + 1)[1:]:
            xy.append((1-t)**2 * a + 2*t*(1-t)*corner + t*t*b)
    if lengths[-1] >= BASE_XY_TOLERANCE_M:
        line(points[-1])
    xy = np.asarray(xy)
    tangent = np.gradient(xy, axis=0) if len(xy) > 1 else np.zeros_like(xy)
    yaw = np.arctan2(tangent[:, 1], tangent[:, 0]) + (pi if reverse else 0.)
    if len(xy) == 1:
        yaw[0] = start[2]
    poses = np.c_[xy, yaw]
    return poses, sample_path(start, poses, goal[2])


def sample_path(start, poses, final_yaw):
    samples = [np.asarray(start, float)]
    for p in [*poses, np.r_[poses[-1, :2], final_yaw]]:
        prev = samples[-1]
        delta = wrap(p[2] - prev[2])
        n = max(1, int(np.ceil(abs(delta) / .018)))
        for k in range(1, n + 1):
            samples.append(prev + (p - prev) * (k / n))
            samples[-1][2] = wrap(prev[2] + delta * k / n)
    return np.asarray(samples)


def segment(start, goal, via, reverse, *, flexible=False, yaw=None, stop_short_m=0.):
    """The model chooses the endpoint. Only a requested exact station imposes goal yaw."""
    final = not via or bool(np.linalg.norm(goal[:2] - via[-1]) < .001)
    end = goal if final else np.r_[via[-1], start[2]]
    curve, samples = path(start, end, via[:-1], reverse)
    if final and not flexible:
        return goal, curve, samples, True
    if flexible and stop_short_m:
        # Discard the unwanted tail before clearance checks, including its turn.
        lengths = np.linalg.norm(np.diff(curve[:, :2], axis=0), axis=1)
        remaining = np.r_[lengths[::-1].cumsum()[::-1], 0.]
        if remaining[0] <= stop_short_m:
            raise ValueError("Already inside stop_short_m. Assess the view or choose a closer tolerance.")
        curve = curve[:np.flatnonzero(remaining <= stop_short_m)[0]+1]
    target = curve[-1].copy()
    if yaw is not None and not (flexible and stop_short_m):
        target[2] = wrap(yaw)
    elif final and len(curve) == 1:
        target[2] = goal[2]
    if np.linalg.norm(target[:2]-start[:2]) < .003 and abs(wrap(target[2]-start[2])) < .005:
        raise ValueError("No motion. Inspect a point, choose another endpoint or report the outcome.")
    return target, curve, sample_path(start, curve, target[2]), final


class Follower:
    """Follow a checked curve without stopping at every intermediate sample."""
    def __init__(self, poses, reverse, relaxed_stop=False):
        self.poses = np.asarray(poses)
        self.relaxed_stop = relaxed_stop
        self.direction = -1 if reverse else 1
        self.index = 0
        self.turning = True
        self.distance = np.r_[0., np.linalg.norm(np.diff(self.poses[:, :2], axis=0), axis=1).cumsum()]

    def control(self, pose, speed_limit=.10):
        poses, i = self.poses, self.index
        j = i + np.argmin(np.linalg.norm(poses[i:i+6, :2] - pose[:2], axis=1))
        self.index = int(j)
        remaining = self.distance[-1] - self.distance[j]
        dx, dy = poses[-1, :2] - pose[:2]
        distance = hypot(dx, dy)
        if self.relaxed_stop and remaining < .06 and distance < .04:
            return None
        if remaining < .06 and distance < FINAL_TURN_DISTANCE_M:
            return None  # hand over to the terminal heading controller
        if self.turning:
            error = wrap(poses[0, 2] - pose[2])
            if abs(error) > .025:
                return 0., np.sign(error) * min(.5, 2 * abs(error), sqrt(.68 * abs(error)))
            self.turning = False
        k = min(len(poses)-1, np.searchsorted(self.distance, self.distance[j] + .095))
        x, y = poses[k, :2] - pose[:2]
        error = wrap(atan2(y, x) + (pi if self.direction < 0 else 0.) - pose[2])
        curvature = 2 * sin(error) / max(.04, hypot(x, y))
        speed = min(speed_limit, 1.9 * max(remaining, distance), sqrt(.15 * max(remaining, distance)),
                    .40 / max(.01, abs(curvature)))
        if abs(error) > .55:
            return 0., np.sign(error) * min(.42, 1.5 * abs(error))
        return self.direction * speed, speed * curvature
