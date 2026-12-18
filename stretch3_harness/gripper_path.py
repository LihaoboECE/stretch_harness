"""Map-frame waypoint convention shared by the tool schema and the executor."""

from math import isfinite

MANIP_JOINTS = {"lift": 3, "arm": 4, "wrist_roll": 6, "wrist_pitch": 7, "wrist_yaw": 8}
POSE_AXES = ("x", "y", "z", "roll", "pitch", "yaw")


def pose_fields(position, rotation):
    return dict(zip(POSE_AXES, [*position, *rotation.as_euler("xyz").tolist()]))


def waypoint_pose(previous, waypoint):
    if not waypoint or set(waypoint).difference((*POSE_AXES, "open_fraction")):
        raise ValueError("A waypoint needs a pose component or open_fraction")
    target = previous.copy()
    for axis, value in waypoint.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
            raise ValueError(f"Invalid waypoint {axis}")
        if axis == "open_fraction":
            if not 0 <= value <= 1:
                raise ValueError("open_fraction must be in [0, 1]")
        else:
            target[axis] = value
    return target
