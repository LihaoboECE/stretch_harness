"""Bound dual-agent request size without altering episode records."""
from collections import Counter

import numpy as np


def compact(value):
    if isinstance(value, dict):
        result = {k: compact(v) for k, v in value.items() if k != "points_xyz"}
        if "points_xyz" in value:
            pts = np.asarray(value["points_xyz"], dtype=float).reshape(-1, 3)
            result["point_count"] = len(pts)
            if len(pts):
                result["bounds_m"] = np.vstack([pts.min(0), pts.max(0)]).round(5).tolist()
                result["percentiles_5_95_m"] = np.percentile(pts, [5, 95], axis=0).round(5).tolist()
        return result
    if isinstance(value, (list, tuple)):
        return [compact(item) for item in value]
    if isinstance(value, float):
        return round(value, 5)
    return value


def robot_state(state):
    result = compact({k: v for k, v in state.items() if k != "world_time"})
    if "reachable_xyz" in result:
        result["reachable_xyz"] = {k: v for k, v in result["reachable_xyz"].items() if k in ("x", "y", "z")}
    return result


def history(entries):
    """Keep recent commands, measured results and an index of older evidence."""
    result = []
    if len(entries) > 5:
        counts = Counter()
        measurements, issues = {}, []
        for entry in entries[:-5]:
            number = entry["round"]
            for call in entry["calls"]:
                tool, args = call["tool"], call["arguments"]
                outcome = call.get("outcome", {})
                counts[tool] += 1
                if call["status"] != "executed" or outcome.get("target_reached") is False:
                    issues.append([number, tool, call.get("message") or outcome.get("reason") or call["status"]])
                    continue
                if tool == "back_project" and "point_xyz" in outcome:
                    measurements[f"pixel_{number}_{len(measurements)}"] = [number, args, outcome["point_xyz"]]
                if isinstance(args, dict) and args.get("name"):
                    key = args["name"]
                    if tool == "delete_object":
                        measurements.pop(key, None)
                    elif "center" in outcome:
                        measurements[key] = [number, outcome["center"]]
        result.append(dict(through_round=entries[-6]["round"], calls_by_tool=dict(counts),
                           old_measurements=list(measurements.items())[-12:], issues=issues[-3:]))
    for entry in entries[-5:]:
        item = {k: entry[k] for k in ("round", "planner_review") if k in entry}
        item["calls"] = []
        for call in entry["calls"]:
            record = call.copy()
            if "outcome" in call:
                record["outcome"] = {k: v for k, v in call["outcome"].items()
                                     if k not in ("start_pose_map", "camera_capture_ns", "waypoints_map",
                                                  "proposed_actions", "alternatives", "target_xyz_map", "poses")}
            item["calls"].append(record)
        result.append(item)
    return compact(result)
