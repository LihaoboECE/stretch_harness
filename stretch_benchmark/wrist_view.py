"""Project measured points into the D405 and check observation-only routes."""
import numpy as np


def check_view(trial):
    if any("open_fraction" in wp for wp in trial["action"]["arguments"]["waypoints"]):
        raise ValueError("An observation route must preserve the finger command")
    if len(trial["pads"]) != 2 or any(
        (pad.get(key) or 0) < .018 for pad in trial["pads"].values()
        for key in ("sampled_min_target_gap_m", "sampled_min_map_gap_m")
    ):
        raise ValueError("Insufficient sampled pad clearance for a non-contact view")
    if max(map(abs, trial["base_shift_from_start_m"])) > .08:
        raise ValueError("Reposition the base first for this view")
    view = trial["wrist_view"]
    if not view["in_frame"]:
        raise ValueError("Focus outside the wrist camera frame")
    if view.get("sightline_gap_m", 0) < .012:
        raise ValueError("Wrist sightline obstructed or missing surrounding geometry")


def project_view(work, pose):
    """Camera-frame metres and line of sight to the measured focus or target median."""
    cam = pose @ work.camera
    center = np.median(work.target, axis=0) if work.focus is None else np.asarray(work.focus)
    ray = center - cam[:3, 3]
    xyz = ray @ cam[:3, :3]
    # Same D405 vertical field of view and native aspect ratio as the benchmark bridge.
    x, y, z = xyz
    half_height = z * np.tan(np.deg2rad(58) / 2)
    in_frame = z > 0 and abs(y) <= half_height and abs(x) <= half_height * 424 / 240
    view = dict(focus_camera_m=xyz.round(5).tolist(), in_frame=bool(in_frame))
    if len(work.other):
        sightline = cam[:3, 3] + np.linspace(.1, .85, 16)[:, None] * ray
        view["sightline_gap_m"] = round(float(work.other_tree.query(sightline)[0].min()), 5)
    return view
