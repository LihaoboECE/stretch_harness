"""Expand only the waypoint fields requested by the investigator."""
from itertools import product
from math import prod

from stretch3_harness.gripper_path import POSE_AXES, waypoint_pose


PATH_LIMIT = 64
SEARCH = dict(
    type="array", minItems=1, maxItems=8,
    description="Cartesian product, up to 64 paths per batch. Indices start at 1. "
                "Set absolute values or offset the original resolved fields. "
                "Unspecified fields inherit normally. Include the original value to test it.",
    items=dict(type="object", additionalProperties=False, required=["waypoints", "field", "values"],
               properties=dict(
                   waypoints=dict(type="array", minItems=1, uniqueItems=True,
                                  items=dict(type="integer", minimum=1)),
                   field=dict(type="string", enum=[*POSE_AXES, "open_fraction"]),
                   mode=dict(type="string", enum=["set", "offset"], default="set"),
                   values=dict(type="array", minItems=1, maxItems=PATH_LIMIT, uniqueItems=True,
                               items=dict(type="number")))))


def expand(args, axes, state, remaining):
    """Resolve offsets before edits so linked waypoints never double an offset."""
    if prod(len(axis["values"]) for axis in axes) > remaining:
        raise ValueError(f"Search exceeds batch budget. {remaining} paths remain.")
    if not axes:
        return [(args, {})]
    steps = args["waypoints"]
    pose = dict(state["gripper_pose_map"], open_fraction=state.get("measured_open_fraction"))
    original = []
    for wp in steps:
        pose = waypoint_pose(pose, wp)
        pose["open_fraction"] = wp.get("open_fraction", pose["open_fraction"])
        original.append(pose)

    fields = {}
    for axis in axes:
        field = axis["field"]
        for index in axis["waypoints"]:
            i = int(index) - 1
            if i >= len(steps) or (i, field) in fields:
                raise ValueError(f"Unknown or repeated waypoint field {index}.{field}")
            base = original[i][field] if axis.get("mode") == "offset" else 0
            if base is None:
                raise ValueError("Unknown starting opening. Set absolute open_fraction values.")
            fields[i, field] = base

    paths = []
    for values in product(*(axis["values"] for axis in axes)):
        updated = [wp.copy() for wp in steps]
        params = {}
        for axis, value in zip(axes, values):
            field = axis["field"]
            for index in axis["waypoints"]:
                i = int(index) - 1
                updated[i][field] = fields[i, field] + value
                params[f"{i+1}.{field}"] = updated[i][field]
                waypoint_pose({}, updated[i])
        paths.append((dict(args, waypoints=updated), params))
    return paths
