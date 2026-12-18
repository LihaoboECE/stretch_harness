"""Live Blender map and isolated, observation-only SG3 path trials."""
import base64
from io import BytesIO
from itertools import combinations
import json
import os
from pathlib import Path
import shutil
import subprocess
from threading import Event, Lock, Thread
from time import sleep
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation, Slerp
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform

from harness_sim.gripper import FINGER
from harness_sim.scene import stretch_xml
from stretch3_harness.robot import Robot, body_to_grasp_center
from stretch3_harness.worker import Worker
from stretch3_harness.gripper_path import POSE_AXES, waypoint_pose
from .world import STRETCH
from .grasp_contacts import contact_fit


def midpoint(pads):
    return np.mean([pad[:3, 3] for pad, _ in pads.values()], axis=0)


def find_blender():
    configured = os.getenv("BLENDER_BIN")
    candidates = [configured] if configured else ["blender", "/mnt/d/blender/blender.exe"]
    for name in candidates:
        path = shutil.which(name)
        if path:
            return Path(path).resolve()
    raise FileNotFoundError("Set BLENDER_BIN in gpu.env, e.g. /mnt/d/blender/blender.exe")


class BlenderSession:
    """Keep Blender alive across all consultations in one episode."""
    def __init__(self, binary, root):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        script = Path(__file__).with_name("blender_render.py")

        def host(path):
            if os.name != "nt" and binary.suffix.lower() == ".exe":
                return subprocess.check_output(["wslpath", "-w", str(path.resolve())], text=True).strip()
            return str(path.resolve())

        self.log = (self.root / "blender.log").open("a", encoding="utf8")
        self.worker = Worker([str(binary), "--background", "--factory-startup", "--disable-autoexec",
                              "--python-exit-code", "1", "--python", host(script), "--",
                              "--serve", host(self.root)], log=self.log)
        self.lock = Lock()
        self.stop = Event()
        self.watcher = None

    def follow(self, path):
        """Coalesce atomic publications. Updates do not require a VLM call or render."""
        def watch():
            previous = None
            while not self.stop.wait(.5):
                try:
                    stamp = path.stat().st_mtime_ns
                    if stamp == previous:
                        continue
                    with self.lock:
                        if self.stop.is_set():
                            return
                        snapshot = read_snapshot(path)
                        # Copy to the Blender side instead of holding open the producer's
                        # atomic publication across the Windows/WSL boundary.
                        carried = str(snapshot.get("carried_name", ""))
                        labels = snapshot["semantic_labels"]
                        load = labels == carried if carried else np.zeros(len(labels), bool)
                        np.savez(self.root / "live.npz", scene=snapshot["geometry_points"],
                                 scene_rgb=snapshot["geometry_rgb"], other=snapshot["semantic_points"][~load],
                                 other_rgb=snapshot["semantic_rgb"][~load], load=snapshot["semantic_points"][load],
                                 load_rgb=snapshot["semantic_rgb"][load])
                        self.worker.request({"sync": True})
                        previous = stamp
                except FileNotFoundError:
                    continue
                except Exception as exc:
                    print(f"[blender] Live update failed: {exc}", flush=True)
                    self.stop.wait(2)
        self.watcher = Thread(target=watch, name="blender-map", daemon=True)
        self.watcher.start()

    def render(self, spec):
        relative = spec.resolve().relative_to(self.root).as_posix()
        with self.lock:
            if self.stop.is_set():
                raise RuntimeError("Blender session closed")
            stats = self.worker.request({"spec": relative})
        with (self.root / "renders.jsonl").open("a") as stream:
            print(json.dumps(dict(spec=relative, **stats)), file=stream)

    def close(self):
        self.stop.set()
        if self.watcher:
            self.watcher.join()
        with self.lock:
            self.worker.close()
            self.log.close()


def render(blender, directory, arrays, view):
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(directory / "geometry.npz", **arrays)
    spec = directory / "view.json"
    spec.write_text(json.dumps(view, allow_nan=False), encoding="utf8")
    if isinstance(blender, BlenderSession):
        blender.render(spec)
    else:
        session = BlenderSession(blender, directory)
        try:
            session.render(spec)
        finally:
            session.close()
    sheet = Image.new("RGB", (1304, 520), "#0c1422")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    for i, label in enumerate(("TOP     +X right / +Y up", "SIDE     +Y right / +Z up",
                               f"ORBIT     az {view['azimuth']:g} / el {view['elevation']:g}")):
        x = i * 436
        with Image.open(directory / f"view{i}.png") as picture:
            sheet.paste(picture, (x, 42))
        draw.text((x + 16, 12), label, font=font, fill="#d8e6f4")
    title, color = ("TRIAL", "#ff7856") if view["preview"] else ("MEASURED", "#52c5ff")
    for x, label, c in [(16, title, color), (168, "Target", "#ffcf45"), (260, "Pads", "#4affa8"),
                        (340, "Grasp center", "white"), (483, "Path", "#d0aaff"),
                        (566, "Focus" if view["focus"] else "", "#ff63bc"),
                        (628, "Load" if len(arrays.get("load", ())) else "", "#d574ff"),
                        (696, f"Frame width {view['span']:.3f} m", "#a2b6ce"),
                        (937, "Map XYZ   " + "   ".join(f"{a:.3f}" for a in view['center']), "#a2b6ce")]:
        draw.text((x, 485), label, font=font, fill=c)
    pending = directory / "views.tmp.png"
    sheet.save(pending, compress_level=1)
    pending.replace(directory / "views.png")
    return (directory / "views.png").read_bytes()


def comparison_sheet(directory, views):
    """Paired native crops use the same pixel bounds and scale in every column."""
    if not views:
        return None
    sheet = Image.new("RGB", (930, 78 + 236 * len(views)), "#0c1422")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    for i, label in enumerate(("LIVE RGB", "BLENDER   /   TARGET", "SURFACE CHECK")):
        draw.text((68 + 288 * i, 12), label, fill="#dde8f6", font=font)
    for row, (name, data) in enumerate(views.items()):
        y = 40 + 236 * row
        draw.text((8, y + 100), name.upper(), fill="#a7b9d5", font=font)
        bounds = data["camera"]["crop"]
        for i, source in enumerate(("live", "map", "overlay")):
            path = directory / f"{name}_{source}.png"
            if source != "map":
                path.write_bytes(base64.b64decode(data[source]))
            with Image.open(path) as original:
                tile = original.convert("RGB").crop(bounds)
            scale = min(284 / tile.width, 230 / tile.height)
            size = tuple(max(1, round(n * scale)) for n in tile.size)
            tile = tile.resize(size, Image.Resampling.NEAREST)
            sheet.paste(tile, (68 + 288 * i + (284 - tile.width)//2, y + (230 - tile.height)//2))
    for x, label, color in ((68, "SAM outline", "#54f59a"), (221, "Missing", "#00c9ff"),
                            (338, "Extra / exposed", "#ff5148"), (517, "Nearer / occluded", "#be7dff"),
                            (722, "Support leak?", "#ff9824")):
        draw.text((x, sheet.height - 30), label, fill=color, font=font)
    sheet.save(directory / "comparison.png")
    return (directory / "comparison.png").read_bytes()


def frame(p, r):
    t = np.eye(4)
    t[:3, :3] = np.reshape(r, (3, 3))
    t[:3, 3] = p
    return t


def pose_frame(pose):
    x, y, z, *angles = [pose[k] for k in POSE_AXES]
    return frame([x, y, z], Rotation.from_euler("xyz", angles).as_matrix())


def robot_model():
    # Compile only Stretch's assets. No benchmark scene or live simulator state.
    models = STRETCH / "stretch_mujoco/models"
    root = stretch_xml(models).getroot()
    root.find("compiler").set("assetdir", str(models / "assets"))
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class SnapshotRobot:
    """Only FK/IK methods, using private solver state. No live controller or sockets."""
    grasp_pose_map = Robot.grasp_pose_map
    _grasp_joint_target = Robot._grasp_joint_target
    held_target = None

    def __init__(self, state, arm_mounts=None):
        from stretch.motion.kinematics import HelloStretchKinematics
        self.model = HelloStretchKinematics(urdf_path=os.getenv("ROBOT_URDF_DIR", ""))
        if arm_mounts:
            from .kinematics import align_arm
            align_arm(self.model, arm_mounts)
        self.client = self
        self.base = np.array(state["base_pose"])
        joints = state["joint_angles"]
        self.q = np.array([0., 0., 0.] + [joints[k] for k in (
            "lift_m", "arm_m", "gripper_rad", "wrist_roll_rad", "wrist_pitch_rad",
            "wrist_yaw_rad", "head_pan_rad", "head_tilt_rad")])

    def get_joint_positions(self):
        return self.q.copy()

    def get_base_pose(self):
        return self.base.copy()

    def reach_examples(self):
        """Map-frame endpoints at maximum lift, with no base translation."""
        solver = self.model.manip_ik_solver
        index = solver.controlled_joints_by_name
        low, high = solver.model.lowerPositionLimit, solver.model.upperPositionLimit
        q = self.q.copy()
        q[3] = high[index["joint_lift"]]
        rows = []
        for pitch in dict.fromkeys((q[7], 0., -.7)):
            q[7] = pitch
            endpoints = []
            for limit in (low, high):
                q[4] = sum(limit[index[f"joint_arm_l{i}"]] for i in range(4))
                xyz, rotation = self.grasp_pose_map(dict(joint_positions=q, base_pose=self.base))
                endpoints.append(xyz.round(4).tolist())
            rows.append(dict(rpy=rotation.as_euler("xyz").round(4).tolist(),
                             retracted=endpoints[0], extended=endpoints[1]))
        return rows


def hand(model, body_from_center, angle):
    """Free-space mesh and rubber pad collision boxes in link_grasp_center."""
    d = mj.MjData(model)
    slide = np.interp(angle, FINGER, model.actuator("gripper").ctrlrange)
    d.joint("joint_gripper_slide").qpos[0] = slide
    for side in ("left", "right"):
        d.joint(f"joint_gripper_finger_{side}_open").qpos[0] = slide * 10
    mj.mj_forward(model, d)
    body = d.body("link_SG3_gripper_body")
    center_from_world = np.linalg.inv(frame(body.xpos, body.xmat) @ body_from_center)
    meshes, pads = {}, {}
    for link in ("link_SG3_gripper_body", "link_gripper_finger_left", "link_gripper_finger_right",
                 "rubber_tip_left", "rubber_tip_right"):
        b = model.body(link)
        for i in range(b.geomadr[0], b.geomadr[0] + b.geomnum[0]):
            t = center_from_world @ frame(d.geom_xpos[i], d.geom_xmat[i])
            if link.startswith("rubber") and model.geom_type[i] == mj.mjtGeom.mjGEOM_BOX:
                pads[link] = (t, model.geom_size[i].copy())
            if model.geom_group[i] != 2 or model.geom_type[i] != mj.mjtGeom.mjGEOM_MESH:
                continue
            mid = model.geom_dataid[i]
            v, f = model.mesh_vertadr[mid], model.mesh_faceadr[mid]
            verts = model.mesh_vert[v:v + model.mesh_vertnum[mid]]
            meshes[f"{link}_{i}"] = (verts @ t[:3, :3].T + t[:3, 3],
                                     model.mesh_face[f:f + model.mesh_facenum[mid]])
    if len(pads) != 2 or not meshes:
        raise RuntimeError("SG3 geometry unavailable")
    return meshes, pads


def pad_distances(points, transform, half):
    local = (points - transform[:3, 3]) @ transform[:3, :3]
    outside = np.maximum(np.abs(local) - half, 0)
    return np.linalg.norm(outside, axis=1)


def distance(points, transform, half):
    if len(points):
        return round(float(pad_distances(points, transform, half).min()), 5)


def motion_key(action):
    args = action["arguments"]
    return args.get("command_head", True), tuple(tuple(sorted(wp.items())) for wp in args["waypoints"])


def samples(path, min_steps=1):
    yield path[0]
    for a, b in zip(path, path[1:]):
        r = Rotation.from_matrix([a[:3, :3], b[:3, :3]])
        delta = b[:3, 3] - a[:3, 3]
        count = int(np.ceil(max(min_steps, np.linalg.norm(delta) / .01, (r[0].inv() * r[1]).magnitude() / .08)))
        slerp = Slerp([0, 1], r)
        for t in np.linspace(0, 1, count + 1)[1:]:
            yield frame(a[:3, 3] + t * delta, slerp(t).as_matrix())


def check_start(robot, pose, angle, base_pose):
    p, r = robot.grasp_pose_map()
    start = pose_frame(pose)
    base = robot.client.get_base_pose()
    if not (np.linalg.norm(p - start[:3, 3]) <= .01 and
            (r.inv() * Rotation.from_matrix(start[:3, :3])).magnitude() <= .05 and
            abs(robot.client.get_joint_positions()[5] - angle) <= .05 and
            np.linalg.norm(np.subtract(base[:2], base_pose[:2])) <= .01 and
            abs(np.sin((base[2] - base_pose[2]) / 2)) <= .02):
        raise ValueError("Robot moved since capture. Re-observe before planning again.")


def read_snapshot(path):
    """Read one atomic publication. Geometry and semantics may have different ages."""
    # A Windows/WSL reader can briefly miss the name during replacement.
    # Reopen the current publication, never substitute an older scene.
    for delay in (.02, .04, .08, .16, .2, None):
        try:
            # Close the shared file before ZIP decompression and array conversion.
            with np.load(BytesIO(path.read_bytes()), allow_pickle=False) as data:
                return {k: data[k] for k in data.files if k not in ("semantic_scores", "semantic_obs_ids")}
        except (FileNotFoundError, PermissionError):
            if delay is None:
                raise
            sleep(delay)


class WaypointError(ValueError):
    def __init__(self, index, reason):
        self.index = index
        self.reason = reason
        super().__init__(f"Waypoint {index}: {reason}")


def ranking_cost(info, report):
    """Lower is preferable. Estimates are bounded hints, never feasibility checks."""
    # Map samples may include the intended contact. Treat small gaps as advisory.
    clearance = report["min_gap_m"]
    cost = 2 * max(0, .04 - clearance) if clearance is not None else 0.
    foreground = min((p.get("nearby_discrepancy_m", {}).get("unknown_foreground", .025)
                      for p in info["pads"].values()), default=.025)
    cost += 2 * max(0, .025 - foreground)
    fit = info.get("contact_fit")
    if fit and fit["closing"]:
        cost += 3 * fit["cost_m"]
    # An exact prefix generally needs another decision. No reward for extra
    # waypoints or distance by themselves. Travel only breaks close matches.
    decisions = report.get("remaining_decisions", 1 if report.get("shorter_prefix") else 0)
    cost += .025 * min(3, decisions) - .04 * report.get("goal_progress", 0)
    return cost + .01 * min(1., info["travel_m"])


class Workspace:
    measured_patches = False

    def __init__(self, blender, directory, map_file, state, robot, model, target, focus=None):
        self.blender, self.directory, self.robot, self.model = blender, directory, robot, model
        self.start = state["gripper_pose_map"]
        self.robot_opening = state.get("measured_open_fraction")
        self.angle = state["joint_angles"]["gripper_rad"]
        self.base = np.asarray(state["base_pose"])
        self.focus = focus
        self.camera = None
        self.possible_self = np.empty((0, 3))
        self.comparison = None
        self.comparison_png = None
        if focus is not None and np.linalg.norm(np.subtract(focus, self.base[:3] * [1, 1, 0])) > 5:
            raise ValueError("Check focus_m. Expected a nearby measurement in map metres.")
        self.body_from_center = body_to_grasp_center(robot)
        self.meshes, self.pads = hand(model, self.body_from_center, self.angle)
        data = map_file if isinstance(map_file, dict) else read_snapshot(map_file)
        labels = data["semantic_labels"]
        self.load_name = str(data["carried_name"]) if "carried_name" in data else ""
        self.load = data["carried_local"] if self.load_name else np.empty((0, 3))
        carried = labels == self.load_name
        chosen = labels == target if target else np.zeros(len(labels), dtype=bool)
        if target and not chosen.any():
            raise ValueError(f"Missing {target!r} in semantic map. Use sam3 first or correct the label.")
        self.target = data["semantic_points"][chosen & ~carried]
        other = ~(chosen | carried)
        self.cloud = dict(scene=data["geometry_points"], scene_rgb=data["geometry_rgb"],
                          other=data["semantic_points"][other], other_rgb=data["semantic_rgb"][other],
                          load_rgb=data["semantic_rgb"][carried],
                          target=self.target, target_rgb=data["semantic_rgb"][chosen & ~carried])
        self.voxel = dict(zip(data["used_names"], data["semantic_voxel_sizes_m"])).get(target)
        if not len(self.load) and not any(len(self.cloud[k]) for k in ("scene", "other", "target")):
            raise ValueError("Empty map. Refresh geometry or acquire semantic points.")
        self.other = np.vstack([self.cloud["scene"], self.cloud["other"]])
        self.target_tree = cKDTree(self.target) if len(self.target) else None
        self.hand_cache = {self.angle: (self.meshes, self.pads)}
        # Keys only have meaning for this measured pose, map, target and focus.
        self.trials = {}
        self.rendered = {}
        self.other_tree = cKDTree(self.other)
        self.obstacles = cKDTree(np.vstack([self.other, self.target])) if len(self.load) else None

    def gripper(self, angle):
        if angle not in self.hand_cache:
            self.hand_cache[angle] = hand(self.model, self.body_from_center, angle)
        return self.hand_cache[angle]

    def pads_at(self, fraction):
        model = self.robot.model
        angle = model.GRIPPER_CLOSED + fraction * (model.GRIPPER_OPEN - model.GRIPPER_CLOSED)
        return self.gripper(angle)[1]

    def pad_closure(self, index, pose, start, end):
        """Compare both openings at the same wrist pose to isolate finger travel."""
        model = self.robot.model
        span = model.GRIPPER_OPEN - model.GRIPPER_CLOSED
        before, after = [pose[:3, :3] @ midpoint(self.gripper(a)[1]) + pose[:3, 3]
                         for a in (start, end)]
        return dict(waypoint=index, open_fraction=[round(float((a - model.GRIPPER_CLOSED) / span), 4)
                                                  for a in (start, end)],
                    before_m=before.round(5).tolist(), after_m=after.round(5).tolist(),
                    finger_delta_m=(after - before).round(5).tolist())

    def observed_patches(self, index, pose, pads):
        patches, masks, centers = {}, [], []
        for label, (box, half) in pads.items():
            distances = pad_distances(self.target, pose @ box, half)
            masks.append(distances < .005)
            nearby = self.target[masks[-1]]
            patches[label] = dict(gap_m=round(float(distances.min()), 5), samples=len(nearby))
            if len(nearby):
                centers.append(np.median(nearby, axis=0))
                patches[label]["center_m"] = centers[-1].round(5).tolist()
        result = dict(waypoint=index, pads=patches, shared_samples=int((masks[0] & masks[1]).sum()))
        if len(centers) == 2:
            result["center_separation_m"] = round(float(np.linalg.norm(centers[0] - centers[1])), 5)
        return result

    def nearest_map_point(self, transform, half):
        # No point beyond this bounding sphere can beat the nearest centre sample.
        center = transform[:3, 3]
        radius = self.other_tree.query(center)[0] + np.linalg.norm(half)
        ids = self.other_tree.query_ball_point(center, radius)
        points = self.other[ids]
        distances = pad_distances(points, transform, half)
        index = distances.argmin()
        return float(distances[index]), points[index]

    def map_gap(self, transform, half):
        if len(self.other):
            return round(self.nearest_map_point(transform, half)[0], 5)

    def check_start(self):
        check_start(self.robot, self.start, self.angle, self.base)

    def current(self, name="current"):
        """Keep the measured hand legible even if the last target is across the room."""
        info = self.measured_geometry()
        return info, self.draw(name, info, self.arrays(self.meshes, pose_frame(self.start)))

    def measured_geometry(self):
        info, _ = self.analyze(self.start, self.angle, None)
        if isinstance(self.robot, SnapshotRobot):
            info["max_lift_reach_m"] = self.robot.reach_examples()
        if len(self.target):
            info["target_p05_p50_p95_m"] = np.percentile(self.target, [5, 50, 95], axis=0).round(5).tolist()
        if len(self.target) and len(self.pads) == 2:
            info["pad_midpoint_local_m"] = {str(f): midpoint(self.pads_at(f)).round(5).tolist()
                                            for f in (1, .75, .5, .25, 0)}
        if self.comparison and self.issue_trees:
            # Provide evidence before the first decision, even for a direct
            # adjustment whose requested opening is not known yet.
            start = pose_frame(self.start)
            model = self.robot.model
            for field, end in (("closing", model.GRIPPER_CLOSED), ("opening", model.GRIPPER_OPEN)):
                fingers = [self.gripper(a)[1] for a in np.linspace(self.angle, end, 7)]
                for key, (_, half) in self.pads.items():
                    nearby = self.nearby([start @ p[key][0] for p in fingers], half)
                    if nearby:
                        info["pads"][key][field + "_envelope_m"] = nearby
        if info["view"]["span"] > .85:
            center = np.array(info["path_centers_m"][0])
            if len(self.target):
                # Keep nearby targets visible even if segmentation includes distant outliers.
                offset = np.median(self.target, axis=0) - center
                if np.linalg.norm(offset) < .85:
                    center += offset / 2
            info["view"].update(center=center.tolist(), span=.85)
        return info

    def nearby(self, sweep, half):
        nearby = {}
        radius = np.linalg.norm(half) + .025
        for kind, tree in self.issue_trees.items():
            for t in sweep:
                ids = tree.query_ball_point(t[:3, 3], radius)
                if ids:
                    gap = distance(tree.data[ids], t, half)
                    if gap <= .025:
                        nearby[kind] = min(nearby.get(kind, gap), gap)
        return nearby

    def preview(self, name, action=None, view=None):
        self.check_start()
        if action:
            return self.render_trial(name, self.trial(action), view)
        info, arrays = self.analyze(self.start, self.angle, action, view)
        return info, self.draw(name, info, arrays)

    def trial(self, action):
        key = motion_key(action)
        if key not in self.trials:
            try:
                self.trials[key], _ = self.analyze(self.start, self.angle, action)
            except WaypointError as exc:
                # Cache the failure without retaining the analysis traceback.
                self.trials[key] = (exc.index, exc.reason)
            except ValueError as exc:
                self.trials[key] = str(exc)
        result = self.trials[key]
        if isinstance(result, tuple):
            raise WaypointError(*result)
        if isinstance(result, str):
            raise ValueError(result)
        return result

    def render_trial(self, name, info, view=None):
        key = motion_key(info["action"]), json.dumps(view, sort_keys=True)
        if key not in self.rendered:
            meshes, _ = self.gripper(info["free_gripper_rad"])
            arrays = self.arrays(meshes, pose_frame(info["end_pose"]))
            info = dict(info, preview_id=name, view=info["view"] | (view or {}))
            self.rendered[key] = info, self.draw(name, info, arrays)
        return self.rendered[key]

    def analyze(self, pose, angle, action, view=None):
        path, shifts = [pose_frame(pose)], []
        angles = [angle]
        if action:
            for wp in action["arguments"]["waypoints"]:
                pose = waypoint_pose(pose, wp)
                if any(axis in wp for axis in POSE_AXES):
                    try:
                        joints, _ = self.robot._grasp_joint_target(**pose)
                    except (RuntimeError, ValueError) as exc:
                        raise WaypointError(len(path), str(exc)) from exc
                    shifts.append(round(float(joints[0] - self.robot.client.get_joint_positions()[0]), 4))
                else:
                    shifts.append(shifts[-1] if shifts else 0.)
                if "open_fraction" in wp:
                    m = self.robot.model
                    angle = m.GRIPPER_CLOSED + wp["open_fraction"] * (m.GRIPPER_OPEN - m.GRIPPER_CLOSED)
                path.append(pose_frame(pose))
                angles.append(angle)

        meshes, pads = self.gripper(angle)
        arrays = self.arrays(meshes, path[-1])
        centers = np.array([t[:3, 3] for t in path])
        lo, hi = centers.min(0), centers.max(0)
        info = {"base_shift_from_start_m": shifts, "pads": {}, "target_points": len(self.target)}
        if self.camera is not None:
            from .wrist_view import project_view
            info["wrist_view"] = project_view(self, path[-1])
        if len(self.possible_self):
            info["possible_self_inside_start_pads_m"] = self.possible_self[:6].round(5).tolist()
        if len(self.target):
            a, b = self.target.min(0), self.target.max(0)
            lo, hi = np.minimum(lo, a), np.maximum(hi, b)
            info.update(target_bounds_m=[a.tolist(), b.tolist()], target_mean_m=self.target.mean(0).tolist(),
                        voxel_m=float(self.voxel) if self.voxel is not None else None)
        if self.focus is not None:
            lo, hi = np.minimum(lo, self.focus), np.maximum(hi, self.focus)
            info["focus_m"] = self.focus
        elif not len(self.target) and len(self.other):
            # No semantic selection yet. Keep the closest observed surface in frame.
            near = self.other[np.linalg.norm(self.other - centers[-1], axis=1).argmin()]
            lo, hi = np.minimum(lo, near), np.maximum(hi, near)
        # Interpolate the fingers within each segment, including stationary changes.
        path_samples, sample_angles = [path[0]], [angles[0]]
        boundaries = [0]
        for a, b, start, end in zip(path, path[1:], angles, angles[1:]):
            segment = list(samples([a, b], min_steps=6 if start != end else 1))[1:]
            path_samples.extend(segment)
            boundaries.append(len(path_samples) - 1)
            sample_angles.extend(np.linspace(start, end, len(segment) + 1)[1:])
        info["waypoint_gripper_rad"] = angles[1:]
        if self.measured_patches and len(self.target) and len(pads) == 2:
            closing = [i for i in range(1, len(angles)) if angles[i] < angles[i - 1]]
            if closing:
                index = closing[-1]
                contact_pads = self.gripper(angles[index])[1]
                info["pad_closures"] = [self.pad_closure(i, path[i], angles[i - 1], angles[i]) for i in closing]
                info["observed_patches"] = self.observed_patches(index, path[index], contact_pads)
        elif len(self.target) and not self.load_name and len(pads) == 2:
            # Evaluate at closure, even for paths that continue into a lift.
            # For an open approach show what closing at this pose would do.
            closing = [i for i in range(1, len(angles)) if angles[i] < angles[i - 1]]
            index = closing[-1] if closing else len(path) - 1
            fit = contact_fit(self.target, path[index], self.gripper(angles[index])[1], self.pads_at)
            if fit:
                info["contact_fit"] = dict(fit, waypoint=index, closing=bool(closing))
        if len(self.load):
            def load_at(t):
                return self.load @ t[:3, :3].T + t[:3, 3]

            load = arrays["load"]
            a, b = load.min(0), load.max(0)
            lo, hi = np.minimum(lo, a), np.maximum(hi, b)
            info["carried"] = dict(name=self.load_name, model="rigid until release",
                                   bounds_m=[a.tolist(), b.tolist()], bottom_z_m=float(a[2]),
                                   center_m=load.mean(0).tolist())
            if self.obstacles.n:
                # This is a sample-to-sample distance. Coarse scene points may include the load.
                tree = self.obstacles
                gaps = [float(tree.query(load_at(t))[0].min()) for t in path_samples]
                info["carried"].update(sampled_min_scene_gap_m=min(gaps), end_scene_gap_m=gaps[-1])
        # Include the whole palm as well as the contact area, even when looking down.
        vertices = np.vstack([v for k, v in arrays.items() if k.endswith("_v")])
        lo, hi = np.minimum(lo, vertices.min(0)), np.maximum(hi, vertices.max(0))
        pad_tracks = []
        for key, (pad, half) in pads.items():
            end = path[-1] @ pad
            report = dict(center_m=end[:3, 3].round(5).tolist(),
                          target_gap_m=distance(self.target, end, half),
                          map_gap_m=self.map_gap(end, half))
            if self.focus is not None:
                report["focus_gap_m"] = distance(np.array([self.focus]), end, half)
            if len(self.load):
                report["load_gap_m"] = distance(arrays["load"], end, half)
            if action:
                sweep = [t @ self.gripper(a)[1][key][0] for t, a in zip(path_samples, sample_angles)]
                if self.measured_patches:
                    pad_tracks.append(np.asarray(sweep)[:, :3, 3])
                if len(self.other):
                    hits = [self.nearest_map_point(t, half) for t in sweep]
                    gap, point = min(hits, key=lambda pair: pair[0])
                    report["map_gap_by_segment_m"] = [round(min(h[0] for h in hits[i:j+1]), 4)
                                                      for i, j in zip(boundaries, boundaries[1:])]
                    report["sampled_min_map_gap_m"] = round(gap, 5)
                    if gap < .015:
                        report["nearest_map_xyz_m"] = point.astype(float).round(5).tolist()
                        if self.target_tree is not None:
                            report["nearest_map_to_target_m"] = round(float(self.target_tree.query(point)[0]), 5)
                for label, points in (("target", self.target), ("focus", [self.focus] if self.focus is not None else [])):
                    if len(points):
                        cloud = np.asarray(points)
                        gaps = [distance(cloud, t, half) for t in sweep]
                        report[f"sampled_min_{label}_gap_m"] = min(gaps)
                        report[f"{label}_gap_by_segment_m"] = [min(gaps[i:j+1])
                                                               for i, j in zip(boundaries, boundaries[1:])]
            if self.comparison:
                nearby = self.nearby(sweep if action else [end], half)
                if nearby:
                    report["nearby_discrepancy_m"] = nearby
            info["pads"][key] = report
        if action and self.measured_patches:
            # Keep the resampled motion out of JSON reports and VLM context.
            self.traces[motion_key(action)] = motion_trace(path_samples, pad_tracks)
        if pads and len(self.target):
            midpoint = np.mean([(path[-1] @ pad)[:3, 3] for pad, _ in pads.values()], axis=0)
            offset = (self.target.mean(0) - midpoint) @ path[-1][:3, :3]
            info["pad_mid_to_sample_mean_local_m"] = offset.round(5).tolist()
        view = dict(center=((lo + hi) / 2).tolist(), span=max(.38, float(np.linalg.norm(hi-lo)) + .07),
                    azimuth=-45, elevation=32) | (view or {})
        info.update(view=view, path_centers_m=centers.tolist(), free_gripper_rad=float(angle), action=action)
        info["end_pose"] = pose
        info["travel_m"] = round(float(np.linalg.norm(np.diff(centers, axis=0), axis=1).sum()), 5)
        return info, arrays

    def arrays(self, meshes, end):
        arrays = dict(self.cloud)
        for key, (v, f) in meshes.items():
            arrays[key + "_v"] = v @ end[:3, :3].T + end[:3, 3]
            arrays[key + "_f"] = f
        if len(self.load):
            arrays["load"] = self.load @ end[:3, :3].T + end[:3, 3]
        return arrays

    def set_comparison(self, data):
        self.comparison = data
        self.trials.clear()
        self.rendered.clear()
        # Only live samples can be self returns. A stale mapped surface near
        # the hand is still map evidence, never evidence of a live obstacle.
        issues = data["issues"]
        self.issue_trees = {k: cKDTree(points) for k, points in issues.items()
                            if len(points) and k not in ("missing", "foreground")}
        measured = pose_frame(self.start)
        hand_tree = cKDTree(np.vstack([v for v, _ in self.meshes.values()]))
        self_points = []
        for kind, label in (("missing", "target_missing"), ("foreground", "unknown_foreground")):
            points = np.asarray(issues.get(kind, []))
            if not len(points):
                continue
            if kind == "foreground" and "target_missing" in self.issue_trees:
                # The same live voxel may also be part of the matched SAM mask.
                points = points[self.issue_trees["target_missing"].query(points)[0] > .001]
            local = (points - measured[:3, 3]) @ measured[:3, :3]
            near_hand = hand_tree.query(local)[0] <= .006
            for pad, half in self.pads.values():
                delta = (local - pad[:3, 3]) @ pad[:3, :3]
                near_hand |= (np.abs(delta) <= half + .006).all(axis=1)
            self_points.extend(points[near_hand])
            if (~near_hand).any():
                self.issue_trees[label] = cKDTree(points[~near_hand])
        if self_points:
            self.issue_trees["possible_hand"] = cKDTree(self_points)

    def draw(self, name, info, arrays):
        dest = self.directory / name
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "analysis.json").write_text(json.dumps(info, indent=2, allow_nan=False))
        print(f"[blender] {name} -> {dest}", flush=True)
        view = dict(**info["view"], path=info["path_centers_m"], preview=bool(info["action"]), focus=self.focus)
        compare = self.comparison if name in ("current", "measured") else None
        if compare:
            if self.load_name and self.load_name == compare["report"]["name"]:
                view["target_layer"] = "Carried surface (estimated)"
            view["cameras"] = {cam: v["camera"] for cam, v in compare["views"].items()}
            (dest / "comparison.json").write_text(json.dumps(compare["report"], indent=2))
        result = render(self.blender, dest, arrays, view)
        if compare:
            self.comparison_png = comparison_sheet(dest, compare["views"])
        return result

    def rotation_variants(self, action, failed):
        """Move a failed intermediate wrist turn toward the next position.

        Preserve the absolute pose at the next waypoint and every finger command.
        A change to the final or contact pose must come from the planner.
        """
        args = action["arguments"]
        steps = args["waypoints"]
        i = failed - 1
        if i + 1 >= len(steps) or not any(k in steps[i] for k in POSE_AXES[3:]):
            return
        opening = steps[i].get("open_fraction")
        previous = next((w["open_fraction"] for w in reversed(steps[:i]) if "open_fraction" in w),
                        self.robot_opening)
        if opening is not None and (previous is None or opening < previous):
            return
        if not any(k in steps[i+1] for k in ("x", "y")):
            return
        pose = self.start
        for wp in steps[:i+1]:
            pose = waypoint_pose(pose, wp)
        end = waypoint_pose(pose, steps[i+1])
        for fraction in (.5, .8, 1.):
            turn = dict(steps[i])
            for k in ("x", "y"):
                turn[k] = pose[k] + fraction * (end[k] - pose[k])
            updated = [*steps[:i], turn, dict(steps[i+1], x=end["x"], y=end["y"]), *steps[i+2:]]
            yield dict(action, arguments=dict(args, waypoints=updated))

    def batch(self, prefix, candidates, limit=2, *, estimates=None):
        """Compare independent actions from this snapshot and render the best two."""
        self.check_start()
        ranked, reports, previews = [], [], {}
        seen, feasible = set(), {}
        for index, action in enumerate(candidates, 1):
            key = f"{prefix}_{index}"
            signature = motion_key(action)
            if signature in seen:
                reports.append(dict(candidate=key, rejected="Duplicate candidate"))
                continue
            seen.add(signature)
            try:
                info = self.trial(action)
            except ValueError as exc:
                reports.append(dict(candidate=key, rejected=str(exc)[:220]))
                if isinstance(exc, WaypointError):
                    reports[-1]["failed_waypoint"] = exc.index
                continue
            gaps = [p["sampled_min_map_gap_m"] for p in info["pads"].values()
                    if "sampled_min_map_gap_m" in p]
            load_gap = info.get("carried", {}).get("sampled_min_scene_gap_m")
            if load_gap is not None:
                gaps.append(load_gap)
            clearance = min(gaps, default=None)
            report = dict(candidate=key, travel_m=info["travel_m"], min_gap_m=clearance)
            if estimates:
                report.update(estimates[index - 1])
            if "contact_fit" in info:
                report["contact_fit"] = info["contact_fit"]
            reports.append(report)
            feasible[signature] = info, report

        for (head, steps), (info, report) in feasible.items():
            if any(h == head and len(other) > len(steps) and other[:len(steps)] == steps
                   for h, other in feasible):
                report["shorter_prefix"] = True
            rank = ranking_cost(info, report)
            report["ranking_cost"] = round(rank, 5)
            ranked.append((rank, report["candidate"], info, report))

        selected = sorted(ranked)[:limit]
        # A short open prefix must not crowd all actual pinch trials out of review.
        pinches = [row for row in ranked if row[2].get("contact_fit", {}).get("closing")]
        if pinches and selected and not any(row[2].get("contact_fit", {}).get("closing") for row in selected):
            selected[-1] = min(pinches)
        for _, key, info, report in selected:
            info, png = self.render_trial(key, info)
            ident = info["preview_id"]
            previews[ident] = info, png
            report.update(preview_id=ident, **preview_summary(info))
        (self.directory / f"{prefix}_batch.json").write_text(json.dumps(reports, indent=2))
        return reports, previews


def preview_summary(stage):
    summary = dict(action=stage["action"], end_pose=stage["end_pose"])
    for label, pad in stage["pads"].items():
        summary[label] = {k: v for k, v in pad.items() if k in
                          ("target_gap_m", "focus_gap_m", "sampled_min_map_gap_m", "nearest_map_xyz_m",
                           "load_gap_m", "nearby_discrepancy_m")}
    for key in ("carried", "pad_mid_to_sample_mean_local_m", "contact_fit"):
        if key in stage:
            summary[key] = stage[key]
    return summary

def motion_trace(path, pad_tracks):
    """Compare hand motion at equal fractions of travel, regardless of waypoint density."""
    frames = np.asarray(path)
    # Track both pad centres (including finger retraction) and the grasp frame.
    # A 5 cm lever arm converts wrist rotation to metres without Euler wraparound.
    axes = .05 * frames[:, :3, :3].reshape(len(frames), 9)
    points = np.column_stack([frames[:, :3, 3], axes, *pad_tracks])
    travel = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    grid = np.linspace(0., travel[-1], 65)
    return np.concatenate([np.interp(grid, travel, column) for column in points.T])


def diverse_previews(traces, limit=4):
    """Maximize the closest pair's separation, then total separation. Keep input order."""
    n = len(traces)
    if not 1 <= limit <= 4:
        raise ValueError("Select between one and four rendered paths.")
    if n <= limit or limit == 1:
        return tuple(range(min(n, limit)))
    distances = squareform(pdist(traces)).tolist()

    def separation(group):
        gaps = [distances[i][j] for i, j in combinations(group, 2)]
        return min(gaps), sum(gaps)

    # The search budget bounds this at C(64,4) = 635376 groups. Stream them
    # so memory scales with the pairwise distance matrix, not the group count.
    return max(combinations(range(n), limit), key=separation)


class SearchWorkspace(Workspace):
    """C12 trials use observed surfaces and compare paths in input order."""
    measured_patches = True

    def __init__(self, *args, view_only=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.traces = {}
        model = self.model
        if view_only:
            data = mj.MjData(model)
            mj.mj_forward(model, data)
            body, camera = data.body("link_SG3_gripper_body"), data.camera("d405_rgb")
            center = frame(body.xpos, body.xmat) @ self.body_from_center
            self.camera = np.linalg.solve(center, frame(camera.xpos, camera.xmat)) @ np.diag([1, -1, -1, 1])
        # Separate isolated depth returns strictly inside a measured pad. Never
        # change the published cloud, semantic objects, or points along a future pose.
        scene = self.cloud["scene"]
        interior = np.zeros(len(scene), dtype=bool)
        for pad, half in self.pads.values():
            t = pose_frame(self.start) @ pad
            local = (scene - t[:3, 3]) @ t[:3, :3]
            interior |= (np.abs(local) < half - .002).all(axis=1)
        if interior.any():
            interior[interior] = cKDTree(scene).query_ball_point(scene[interior], .01, return_length=True) == 1
        self.possible_self = scene[interior]
        self.other = np.vstack([scene[~interior], self.cloud["other"]])
        self.other_tree = cKDTree(self.other)

    def batch(self, prefix, candidates, limit=4, *, parameters=None):
        """Render all feasible paths up to the limit, then select by motion diversity."""
        self.check_start()
        reports, feasible, previews = [], [], {}
        seen = set()
        if parameters is None:
            parameters = [{} for _ in candidates]
        for index, (action, params) in enumerate(zip(candidates, parameters, strict=True), 1):
            report = dict(candidate=f"{prefix}_{index}")
            reports.append(report)
            if params:
                report["parameters"] = params
            signature = motion_key(action)
            if signature in seen:
                report["rejected"] = "Duplicate candidate"
                continue
            seen.add(signature)
            try:
                info = self.trial(action)
            except ValueError as exc:
                report["rejected"] = str(exc)[:220]
                if isinstance(exc, WaypointError):
                    report["failed_waypoint"] = exc.index
                continue
            report.update(travel_m=info["travel_m"], base_shift_from_start_m=info["base_shift_from_start_m"],
                          **search_summary(info))
            for label, field in (("map", "min_gap_m"), ("target", "min_target_gap_m"), ("focus", "min_focus_gap_m")):
                key = f"sampled_min_{label}_gap_m"
                gaps = [pad[key] for pad in info["pads"].values() if key in pad]
                if gaps or label == "map":
                    report[field] = min(gaps, default=None)
            feasible.append((report, info))

        traces = [self.traces[motion_key(info["action"])] for _, info in feasible]
        for index in diverse_previews(traces, limit):
            report, info = feasible[index]
            trial, png = self.render_trial(report["candidate"], info)
            report["preview_id"] = trial["preview_id"]
            previews[trial["preview_id"]] = trial, png
        (self.directory / f"{prefix}_batch.json").write_text(json.dumps(reports, indent=2))
        return reports, previews


def search_summary(stage):
    summary = dict(action=stage["action"], end_pose=stage["end_pose"])
    for label, pad in stage["pads"].items():
        summary[label] = {k: v for k, v in pad.items() if k in
                          ("target_gap_m", "focus_gap_m", "sampled_min_focus_gap_m", "focus_gap_by_segment_m",
                           "sampled_min_target_gap_m", "sampled_min_map_gap_m", "nearest_map_xyz_m",
                           "nearest_map_to_target_m", "nearby_discrepancy_m",
                           "map_gap_by_segment_m", "target_gap_by_segment_m")}
    for key in ("wrist_view", "pad_mid_to_sample_mean_local_m", "possible_self_inside_start_pads_m", "observed_patches", "pad_closures"):
        if key in stage:
            summary[key] = stage[key]
    return summary
