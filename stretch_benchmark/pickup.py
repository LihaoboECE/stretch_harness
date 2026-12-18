"""Bounded pickup search using the same observed scene and IK as Blender trials."""
import json

import numpy as np
from scipy.spatial import cKDTree

from stretch3_harness.gripper_path import POSE_AXES
from .blender_workspace import motion_key, preview_summary, ranking_cost


def approach(plan):
    return [{"open_fraction": 1.0}, *[dict(zip(POSE_AXES, pose)) for pose in plan["waypoints_map"].values()]]


def motion(steps):
    return dict(tool="move_gripper", arguments=dict(waypoints=steps, command_head=False))


def prepare_clearance(work):
    """Separate named obstacles from duplicate scene samples of the grasp surface."""
    if work.load_name or not len(work.target):
        raise ValueError("Need a stationary mapped target and an empty hand")
    scene = work.cloud["scene"]
    if not len(scene):
        raise ValueError("Missing scene geometry")
    # Coarse scene samples may represent the same wall as the fine SAM3 cloud.
    # Never remove another named object or the supporting plane below the pinch.
    lo, hi = np.percentile(work.target, [5, 95], axis=0)
    surface = work.target[np.all((work.target >= lo - .01) & (work.target <= hi + .01), axis=1)]
    distance = cKDTree(surface).query(scene)[0]
    bottom = lo[2]
    keep = (distance > .012) | (scene[:, 2] <= bottom + .01)
    work.other = np.vstack([scene[keep], work.cloud["other"]])
    if not len(work.other):
        raise ValueError("Missing surrounding geometry")
    work.other_tree = cKDTree(work.other)


def validate_pickup(trial):
    fit = trial.get("contact_fit")
    if not fit or not fit["closing"] or fit["alignment"] != "near_center":
        raise ValueError("No supported centered closure")
    if (fit["contact_span_ratio"] < .85 or fit["pad_edge_margin_m"] < .002
            or max(abs(g) for g in fit["signed_gaps_m"]) > .002):
        raise ValueError("Insufficient opposing pad contact")
    gaps = [p.get("sampled_min_map_gap_m") for p in trial["pads"].values()]
    if len(gaps) != 2 or None in gaps or min(gaps) < .002:
        raise ValueError("Insufficient sampled finger clearance")
    return min(gaps)


def choose_pickup(work, report, lift_m, prefix):
    """Compare the reachable seeds, refining pad position before first contact."""
    prepare_clearance(work)
    reports, feasible, seen = [], [], set()
    for i, seed in enumerate([report, *report.get("alternatives", [])], 1):
        item = dict(candidate=f"{prefix}_{i}")
        reports.append(item)
        try:
            steps = approach(seed)
            entry = work.trial(motion(steps))
            hint = entry.get("contact_fit", {}).get("contact_hint")
            if not hint:
                raise ValueError("Unable to estimate opposing contacts from this surface")
            goal = steps[-1].copy()
            steps = [*steps[:-1], goal]
            delta = np.subtract(hint["xyz_m"], [goal[k] for k in "xyz"])
            if np.linalg.norm(delta) > .03:
                raise ValueError("Contact correction too large")
            goal.update(zip("xyz", hint["xyz_m"]))
            steps.extend([dict(open_fraction=hint["open_fraction"]), dict(z=goal["z"] + lift_m)])
            action = motion(steps)
            signature = motion_key(action)
            if signature in seen:
                raise ValueError("Duplicate pickup")
            seen.add(signature)
            trial = work.trial(action)
            gap = validate_pickup(trial)
            item.update(min_gap_m=gap, travel_m=trial["travel_m"], **preview_summary(trial))
            item["ranking_cost"] = ranking_cost(trial, item)
            feasible.append((item, trial))
        except ValueError as exc:
            item["rejected"] = str(exc)[:220]
    if feasible:
        best, trial = min(feasible, key=lambda pair: pair[0]["ranking_cost"])
        best["preview_id"] = best["candidate"]
        work.render_trial(best["preview_id"], trial)
    (work.directory / f"{prefix}_batch.json").write_text(json.dumps(reports, allow_nan=False))
    if not feasible:
        raise ValueError("No pickup passed geometry checks. " + reports[0]["rejected"])
    return best["preview_id"], trial


def grasp_candidates(robot, points):
    """Use only the delegated surface and a private snapshot IK solver."""
    from stretch3_harness.graspgenx import predict, select_candidates
    if len(points) < 100:
        return dict(status="insufficient_target_points", point_count=len(points))
    points = np.ascontiguousarray(points, dtype=np.float32)
    prediction = predict(points)
    return select_candidates(robot, dict(prediction, status="no_candidates", target_xyz_map=points),
                             poses_only=True, candidate_limit=4)


def grasp_references(report):
    if report["status"] != "poses_ready":
        return dict(status=report["status"], point_count=report.get("point_count"))
    return [dict(pose=dict(zip(POSE_AXES, seed["waypoints_map"]["approach"])),
                 score=seed["score"], opening=seed["recommended_open_fraction"],
                 support=seed["reference_status"]) for seed in [report, *report.get("alternatives", [])]]
