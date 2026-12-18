"""GraspGen-X planning on the map node and SG3 waypoint planning on the robot node."""

import atexit
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time_ns
from threading import Lock

import numpy as np
from scipy.spatial.transform import Rotation

from .gripper_path import POSE_AXES, pose_fields
from .robot import body_to_grasp_center
from .worker import Worker


_inference = None
_predict_lock = Lock()


def close_predictor():
    global _inference
    if _inference is not None:
        _inference.close()
        _inference = None


atexit.register(close_predictor)


def predict(points):
    # A timed-out wrist reference may still be using the single-request worker.
    with _predict_lock:
        return _predict(points)


def _predict(points):
    global _inference
    runtime = Path(os.environ["STRETCH_RESOURCES"]) / "graspgenx_sim"
    python = os.environ.get("GRASPGENX_PYTHON", Path.home() / "anaconda3/envs/Evo1/bin/python")
    weights = os.environ.get("GRASPGENX_WEIGHTS", runtime / "weights/release")
    with TemporaryDirectory(prefix="graspgenx-") as tmp:
        episode = Path(tmp)
        np.savez(episode / "observation.npz", target_xyz_map=points)
        if _inference is None:
            _inference = Worker([str(python), "-u", "-B", str(Path(__file__).with_name("infer.py")),
                                 str(Path(__file__).with_name("sg3_graspgenx.json")), "--serve",
                                 "--weights", str(weights), "--samples", "100", "--seed", "0"],
                                env=dict(os.environ, PYTHONPATH=str(runtime / ".model_deps")), timeout=180)
        stats = _inference.request({"directory": tmp})
        print(f"[graspgenx] {stats}", flush=True)
        with np.load(episode / "candidates.npz") as result:
            return {"poses": result["poses"].tolist(), "scores": result["scores"].tolist()}


def closing_reference(points_map, body_pose):
    """Estimate the absolute SG3 contact opening at the selected grasp (metres)."""
    sweep = json.loads(Path(__file__).with_name("sg3_graspgenx.json").read_text())
    mid, opened = (np.array(sweep["extents_" + state]) for state in ("mid", "open"))
    mid_center, open_center = (np.array(sweep["offset_" + state]) for state in ("mid", "open"))
    # Estimate contact about the measured opening midpoint rather than the planning box.
    mid_center[0] = -.0001826668424709972
    mid_center[2] = .2310480185690679
    open_center[2] = .24606393603844386
    local = (np.asarray(points_map).reshape(-1, 3) - body_pose[:3, 3]) @ body_pose[:3, :3]
    # In the YZ plane the 40 mm pads sweep along local Z as they close.
    # Extrapolate their centre from the two measured openings to zero gap.
    closed_center = mid_center - mid[0] * (open_center - mid_center) / (opened[0] - mid[0])
    z_nearest = np.clip(local[:, 2], closed_center[2], open_center[2])
    inside_pad = ((local[:, 1] - mid_center[1]) / (mid[1] / 2))**2 + (
        (local[:, 2] - z_nearest) / (mid[2] / 2))**2 <= 1
    x = local[inside_pad, 0] - mid_center[0]
    result = {"recommended_open_fraction": None, "estimated_contact_width_m": None}
    if np.count_nonzero(x < 0) < 3 or np.count_nonzero(x > 0) < 3:
        return dict(result, reference_status="insufficient_pad_surface")
    lo, hi = np.percentile(x, [2, 98])
    if not lo < 0 < hi:
        return dict(result, reference_status="insufficient_pad_surface")
    width = float(hi - lo)
    result["estimated_contact_width_m"] = width
    if width > opened[0]:
        return dict(result, reference_status="wider_than_opening")
    # Half-open and fully open are commanded fractions 0.5 and 1.0.
    # Use contact width without adding a preload or estimating gripping force.
    fraction = .5 + .5 * (width - mid[0]) / (opened[0] - mid[0])
    return dict(result, recommended_open_fraction=float(np.clip(fraction, 0, 1)), reference_status="estimated")


def pick(robot, maps, name, *, preview=False, candidate_limit=1):
    robot.confirm_standstill()
    plan = maps.call("graspgenx_plan", name=name, after_ns=time_ns())
    return select_candidates(robot, plan, preview=preview, candidate_limit=candidate_limit)


def select_candidates(robot, plan, *, preview=False, candidate_limit=1, poses_only=False):
    poses, scores = plan.pop("poses", []), plan.pop("scores", [])
    points = plan.pop("target_xyz_map", [])
    report = {**plan, "candidate_count": len(poses), "proposed_actions": []}
    if not poses:
        return report
    transform = body_to_grasp_center(robot)
    position, rotation = robot.grasp_pose_map()
    # The object-only model scores both sides of the target. Prefer a nearby
    # entry when opposing grasps score similarly, including wrist rotation travel.
    bodies = np.asarray(poses)
    goals = bodies @ transform
    pre_centers = goals[:, :3, 3] - .07 * bodies[:, :3, 2]
    turns = (rotation.inv() * Rotation.from_matrix(goals[:, :3, :3])).magnitude()
    reach = np.linalg.norm(transform[:3, 3])
    travel = np.linalg.norm(pre_centers - position, axis=1) + reach * turns
    ordering = np.argsort(-np.asarray(scores) / (1 + travel / reach), kind="stable")
    candidates = []
    for index in ordering:
        goal = goals[index]
        pre = goal.copy()
        pre[:3, 3] = pre_centers[index]
        rpy = Rotation.from_matrix(goal[:3, :3]).as_euler("xyz").tolist()
        steps = {stage: [*matrix[:3, 3].tolist(), *rpy]
                 for stage, matrix in (("pregrasp", pre), ("approach", goal))}
        if not poses_only and turns[index] > np.pi / 4:
            # Changing from a downward wrist to a side grasp beside the object
            # swings the palm through it. Reorient above the pregrasp first.
            height = max(position[2], pre[2, 3] + .10)
            entry = {}
            if height - position[2] > .015:
                entry["raise_for_entry"] = [*position[:2].tolist(), height, *rotation.as_euler("xyz").tolist()]
            entry["align_above"] = [*pre[:2, 3].tolist(), height, *rpy]
            steps = {**entry, **steps}
        try:
            for target in ([steps["approach"]] if poses_only else steps.values()):
                robot._grasp_joint_target(*target)
        except ValueError:
            continue
        candidates.append(dict(rank=int(index) + 1, score=scores[index], waypoints_map=steps,
                               **closing_reference(points, bodies[index])))
        if len(candidates) >= candidate_limit:
            break
    if not candidates:
        return dict(report, status="no_reachable_candidate")
    if len(candidates) > 1:
        report["alternatives"] = candidates[1:]
    report.update(candidates[0])
    if poses_only:
        return dict(report, status="poses_ready")
    actions = [{"stage": "open", "name": "move_gripper", "arguments": {"waypoints": [{"open_fraction": 1.0}]}}]
    for stage, target in report["waypoints_map"].items():
        waypoint = dict(zip(POSE_AXES, target))
        actions.append({"stage": stage, "name": "move_gripper", "arguments": {"waypoints": [waypoint]}})
    return dict(report, status="preview" if preview else "plan_ready", proposed_actions=actions,
                start_pose_map=pose_fields(position.tolist(), rotation))
