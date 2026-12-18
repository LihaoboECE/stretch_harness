"""GPU map service; acquisition and fusion continue during robot motion."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import zmq

from .rpc import encode_image, png, tool_result


def navigation_grid(world, head, state):
    import torch
    occupied, known = world.geometry.get_2d_map()
    grid = world.space.grid
    origin = grid.grid_coords_to_xy(torch.zeros(2)).numpy()
    known = known.cpu().numpy()
    if state.get("bridge_id") or state.get("is_simulation"):
        # DynaMem rounds obstacle points to cell centres but truncates the
        # visited disk centre. Rasterize its existing radius at the actual GPS
        # position so a turn doesn't hit a one-cell ring of unknown floor.
        step = grid.resolution
        center = (np.asarray(head.gps) - origin) / step
        radius = world.geometry.local_radius / step
        lo = np.maximum(0, np.floor(center - radius).astype(int))
        hi = np.minimum(known.shape, np.ceil(center + radius).astype(int) + 1)
        x, y = np.ogrid[lo[0]:hi[0], lo[1]:hi[1]]
        known = known.copy()
        known[lo[0]:hi[0], lo[1]:hi[1]] |= (x-center[0])**2 + (y-center[1])**2 <= radius**2
        origin = origin - step / 2
    return origin, occupied, known


class MapService:
    def __init__(self, receiver, world, state_builder, geometry_hz, viewer=None):
        if not math.isfinite(geometry_hz) or geometry_hz <= 0:
            raise ValueError("geometry_hz must be finite and positive")
        self.receiver = receiver
        self.world = world
        self.state_builder = state_builder
        self.viewer = viewer
        self.period = 1.0 / geometry_hz
        self.acquisition_error = None
        self.resume_counts = None
        self.round_frames = None
        self.comparisons = {}
        self.round_panoramas = {}
        self.round_capture_ns = {}
        self.held_name = None
        self.last_release = None
        self.round_hold_report = None
        self.navigation_dir = None
        self.next_geometry = monotonic()

    def capture(self, *, after_ns=None, **options):
        try:
            return self.receiver.capture(after_ns=after_ns, **options)
        except TimeoutError as error:
            self.resume_counts = self.receiver.message_counts()
            self.next_geometry = monotonic() + max(1.0, self.period)
            self.acquisition_error = (
                f"GPU acquisition failed: {error}. "
                "Check the bridge streams and tunnels. Waiting for fresh data on all three streams."
            )
            print(f"[map] {self.acquisition_error}", flush=True)
            raise

    def update_geometry(self, *, after_ns=None):
        recovering = self.resume_counts is not None
        if recovering and after_ns is None:
            frames = self.receiver.capture_if_resumed(self.resume_counts)
            if frames is None:
                self.next_geometry = monotonic() + max(1.0, self.period)
                return
        else:
            options = dict(require_fresh_wrist_rgb=True) if self.navigation_dir else {}
            frames = self.capture(after_ns=after_ns, **options)
        head, wrist, state = frames
        self.resume_counts = None
        self.world.update_geometry(head)
        track = getattr(self.world, "carry", None)
        carrying = track is not None and track.attached is True
        if carrying:
            # Follow measured kinematics during navigation too. Only fresh round
            # snapshots may change the grasp verdict.
            pose = self.state_builder.build(state)["gripper_pose_map"]
            self.world.move_load(track.predict(pose))
        if self.navigation_dir:
            self.publish_navigation(state, head, wrist)
        self.world.save()
        self.acquisition_error = None
        if recovering:
            print("[map] All three streams recovered; geometry fusion resumed.", flush=True)
        if self.viewer is not None:
            self.viewer.log_geometry(self.world, self.state_builder.geometry(state))
            if carrying:
                self.viewer.log_semantics(self.world)
        # Keep the fixed cadence; skip missed ticks instead of catch-up bursts.
        self.next_geometry += self.period
        if after_ns is not None or self.next_geometry <= monotonic():
            self.next_geometry = monotonic() + self.period

    def publish_navigation(self, state, head, wrist, directory=None):
        """Publish a consistent grid and cloud without another camera or model call."""
        world = self.world
        origin, occupied, known = navigation_grid(world, head, state)
        grid = world.space.grid
        points, _ = world.geometry_points()
        pending = (directory or Path(self.navigation_dir.name)) / "navigation.tmp.npz"
        np.savez(pending, stamp=monotonic(), base=state["base_pose"],
                 joint_positions=state.get("joint_positions", []),
                 capture_ns=state.get("capture_started_ns", 0),
                 head_capture_ns=state.get("camera_capture_ns", {}).get("head", 0),
                 bridge_id=state.get("bridge_id", ""),
                 head_rgb=head.rgb, head_pose=head.camera_pose,
                 **({"wrist_rgb": wrist.ee_rgb} if wrist is not None else {}),
                 origin=origin, step=grid.resolution,
                 known=known, occupied=occupied.cpu().numpy(),
                 raw=getattr(world.geometry, "unpadded_obstacles", occupied).cpu().numpy(),
                 padding=world.start_padding_cells, points=points)
        pending.replace(pending.with_name("navigation.npz"))

    def _update_hold(self, name, frames, panoramas):
        report = self.world.update_held_object(name, frames, panoramas)
        self.held_name = name if report["hold"] else None
        self.round_hold_report = report
        if report["updated_cameras"] and self.viewer is not None:
            self.viewer.log_semantics(self.world)
        return report

    def grip_change(self, pose, start, end, goal):
        from .carry import candidate
        world = self.world
        track = world.carry
        if track and end - track.angle > .055 and goal > start:
            self.last_release = dict(name=track.name, status="opened_recheck_support", attached=False)
            if track.attached:
                world.move_load(track.predict(pose))
                world.unverified |= {track.name}
            world.carry = None
            world.save()
            return self.last_release
        if goal < start and end < start and track is None:
            track = world.carry = candidate(world.semantic, pose, end)
            if track:
                self.last_release = None
                if self.held_name == track.name:
                    self.held_name = None
                    self.round_hold_report = None
        if track:
            track.angle = min(end, track.angle)
        return track.report if track else {"status": "no_candidate"}

    def update_carry(self, state, frames):
        world = self.world
        track = world.carry
        if not track:
            if self.last_release:
                state["grasp_tracking"] = self.last_release
                self.last_release = None
            return
        views = [world._camera_view(frame, camera) for camera, frame in frames.items()]
        predicted = track.assess(state["gripper_pose_map"], views)
        state["grasp_tracking"] = track.report
        if track.attached:
            if track.report["status"] == "moving_with_gripper" and not track.surface.all():
                # Only discard disconnected samples once motion has been observed.
                keep = world.semantic.labels != track.name
                keep[~keep] = track.surface
                world.semantic.keep_points(keep)
            world.move_load(predicted)
            world.save()
            if self.viewer is not None:
                self.viewer.log_semantics(world)
        elif track.report["status"] in ("stationary_likely", "lost"):
            if track.report["status"] == "lost":
                world.unverified |= {track.name}
            world.carry = None
            world.save()

    def remeasure(self, name, state):
        """Use the same fresh camera pair for live evidence and collision replay."""
        from .scene_compare import compare_object, repair_object
        world = self.world
        track = world.carry
        world.update_geometry(self.round_frames["head"])
        world.save()
        report = dict(target=name, capture_ns=self.round_capture_ns, geometry="head")
        if not name:
            return report
        if track and track.name == name:
            return dict(report, tracking=track.report["status"], verified=bool(track.attached))
        if name not in world.semantic.centers:
            return dict(report, verified=False, reason="Mapped target is absent.")
        if name in world.unverified:
            raise ValueError("Reobserve released target before execution.")
        payload, edits = compare_object(world, self.round_frames, self.round_panoramas, name, summary_only=True)
        views = payload["report"]["views"]
        # Only add depth corroborated by an instance mask at the mapped pose.
        # A second object with the same class must not replace this target.
        matched = any(v["mask"] == "matched" for v in views.values())
        aligned = sum(v["valid"] - v["exposed"] - v["nearer"] for v in views.values())
        verified = matched or aligned >= max(5, .35 * sum(v["valid"] for v in views.values()))
        if matched:
            report["fusion"] = repair_object(world, name, edits, "reconcile")
            if self.viewer:
                self.viewer.log_semantics(world)
        return dict(report, views=views, verified=bool(verified))

    def dispatch(self, method, arguments):
        if method == "navigation_watch":
            if self.navigation_dir:
                self.navigation_dir.cleanup()
                self.navigation_dir = None
            if not arguments["active"]:
                return {}
            # Both benchmark processes run in the same Linux namespace. Keep
            # live atomic swaps off the Windows-mounted history directory.
            self.navigation_dir = TemporaryDirectory(prefix="stretch-nav-")
            self.update_geometry(after_ns=arguments["after_ns"])
            return dict(period=self.period, file=str(Path(self.navigation_dir.name) / "navigation.npz"))
        if method == "grip_change":
            return self.grip_change(**arguments)
        if method == "graspgenx_plan":
            from .graspgenx import predict

            if set(arguments) != {"name", "after_ns"}:
                raise ValueError("graspgenx_plan requires a mapped object name and a post-motion timestamp")
            name = arguments["name"]
            self.world.query_object(name)
            prompt = self.world.object_prompts[name]
            head, wrist, state = self.capture(after_ns=arguments["after_ns"], require_fresh_wrist_rgb=True)
            frames = {"head": head, "wrist": wrist}
            panoramas = self.world.camera_panoramas(frames)
            refresh = {}
            for camera, obs in frames.items():
                result = self.world.segment(obs, name, prompt, camera=camera, panorama=panoramas[camera])
                matched = any(obj["name"] == name for obj in result.get("objects", []))
                refresh[camera] = "updated" if matched else result.get("status", "target_not_observed")
            report = self.world.query_object(name)
            cloud = self.world.semantic
            points = np.ascontiguousarray(cloud.points[cloud.labels == name], dtype=np.float32)
            report.update(point_source="semantic_map", point_count=len(points), refresh=refresh,
                          camera_capture_ns=state["camera_capture_ns"])
            if "updated" not in refresh.values():
                return dict(report, status="target_not_refreshed")
            if self.viewer is not None:
                self.viewer.log_semantics(self.world)
            if len(points) < 100:
                return dict(report, status="insufficient_target_points")
            candidates = predict(points)
            if not candidates["poses"]:
                return dict(report, status="no_candidates", **candidates)
            # The robot selects the reachable pose. Give it the same target cloud
            # for estimating the closing reference at that pose.
            return dict(report, status="planned", target_xyz_map=points.tolist(), **candidates)
        if method == "scan_view":
            self.update_geometry(after_ns=arguments["after_ns"])
            return {"geometry_count": self.world.geometry_count}
        if method == "held_target":
            return {"target": self.world.query_object(self.held_name) if self.held_name is not None else None}
        if method == "snapshot":
            self.round_frames = None
            self.comparisons.clear()
            self.round_panoramas = {}
            self.round_capture_ns = {}
            head, wrist, state = self.receiver.capture(after_ns=arguments["after_ns"], require_fresh_wrist_rgb=True)
            text_state = self.state_builder.build(state)
            frames = {"head": head, "wrist": wrist}
            self.update_carry(text_state, frames)
            self.round_panoramas = self.world.camera_panoramas(frames)
            self.round_frames = frames
            self.round_capture_ns = dict(state["camera_capture_ns"])
            text_state["rgb_size_wh"] = {cam: list(view.rgb.shape[1::-1])
                                         for cam, view in self.round_panoramas.items()}
            self.round_hold_report = None
            if self.held_name is not None:
                report = self._update_hold(self.held_name, self.round_frames, self.round_panoramas)
                text_state["held_observe"] = ({**report, **self.world.observe3d(self.held_name)}
                                              if self.held_name is not None else report)
            visible, missing, depth_reports = {}, {}, {}
            for camera, depth, intrinsics, pose in (
                ("head", head.depth, head.camera_K, head.camera_pose),
                ("wrist", wrist.ee_depth, wrist.ee_camera_K, wrist.ee_camera_pose),
            ):
                visible[camera], missing[camera] = self.world.camera_objects(
                    depth, intrinsics, pose, self.round_panoramas[camera],
                    depth_report=depth_reports.setdefault(camera, {}) if arguments.get("compare_map") else None)
            text_state["visible_objects"] = visible
            seen = {obj["name"] for objects in visible.values() for obj in objects}
            missing = {cam: [obj for obj in objects if obj["name"] not in seen]
                       for cam, objects in missing.items()}
            if any(missing.values()):
                text_state["possibly_missing_objects"] = missing
            result = {
                "text": text_state,
                "camera_capture_ns": state["camera_capture_ns"],
                "images": {cam + "_rgb": encode_image(png(view.rgb))
                           for cam, view in self.round_panoramas.items()},
            }
            if arguments.get("compare_map") and self.world.semantic.centers:
                text_state["mapped_instances_m"] = {
                    str(key): center.round(3).tolist() for key, center in self.world.semantic.centers.items()}
            if arguments.get("include_birdseye"):
                view = self.world.birdseye(self.state_builder.geometry(state))
                result["overhead"] = {"birdseye": encode_image(view.pop("image")),
                                      "navigation_map": encode_image(view.pop("navigation_image"))}
                view.pop("sample_map_xy", None)
                text_state["birdseye"] = view
            if arguments.get("wrist_target") is not None:
                result["remeasurement"] = self.remeasure(arguments["wrist_target"], text_state)
            if depth_reports:
                result["map_depth"] = depth_reports
            self.acquisition_error = None
            return result
        if method == "query_object":
            return {"text": self.world.query_object(**arguments), "images": []}
        if method == "observe3d":
            name = arguments["name"]
            if arguments.get("hold") and self.world.carry and self.world.carry.name == name:
                raise ValueError("Grasp tracking is already active. Gaze hold is for stationary objects.")
            if "hold" not in arguments:
                return {"text": self.world.observe3d(name), "images": []}
            self.world.query_object(name)
            if arguments["hold"]:
                if "after_ns" in arguments:
                    head, wrist, _ = self.capture(after_ns=arguments["after_ns"], require_fresh_wrist_rgb=True)
                    frames = {"head": head, "wrist": wrist}
                    report = self._update_hold(name, frames, self.world.camera_panoramas(frames))
                elif self.round_frames is None:
                    raise RuntimeError("observe3d hold needs a current head and wrist snapshot")
                else:
                    report = (self.round_hold_report if self.held_name == name
                              else self._update_hold(name, self.round_frames, self.round_panoramas))
            else:
                if self.held_name == name:
                    self.held_name = None
                report = {"hold": False}
            return {"text": {**self.world.observe3d(name), **report}, "images": []}
        if method == "delete_object":
            result = self.world.delete_object(**arguments)
            if self.held_name == arguments["name"]:
                self.held_name = None
            if self.viewer is not None:
                self.viewer.log_semantics(self.world)
            return {"text": result, "images": []}
        if self.acquisition_error is not None:
            raise RuntimeError(self.acquisition_error)
        if method == "refresh_map":
            name = arguments["name"]
            if self.round_frames is None:
                raise ValueError("Capture both cameras before refreshing the target.")
            self.world.query_object(name)
            if self.world.carry and self.world.carry.name == name:
                raise ValueError("Do not refresh a tracked grasp.")
            if name in self.world.unverified:
                raise ValueError("Use sam3 with a tight selection to localize a released object.")
            report = self.world.update_held_object(name, self.round_frames, self.round_panoramas)
            self.comparisons.pop(name, None)
            if self.viewer is not None and report["updated_cameras"]:
                self.viewer.log_semantics(self.world)
            report.pop("hold", None)
            return dict(text={**report, "updated": bool(report["updated_cameras"])}, images=[])
        if method in ("compare_object", "repair_object"):
            from .scene_compare import compare_object, repair_object
            if self.round_frames is None:
                raise ValueError("Needs current observation.")
            name = arguments["name"]
            if method == "compare_object":
                payload, edits = compare_object(self.world, self.round_frames, self.round_panoramas, name,
                                                summary_only=arguments.get("summary_only", False))
                self.comparisons[name] = edits
                return payload
            if name not in self.comparisons:
                raise ValueError("No current comparison for that target. Inspect the target before editing.")
            result = repair_object(self.world, edits=self.comparisons.pop(name), **arguments)
            if self.viewer is not None and result["updated"]:
                self.viewer.log_semantics(self.world)
            return dict(text=result, images=[])
        if method == "back_project":
            from .back_projection import back_project

            camera = arguments["camera"]
            if camera not in ("head", "wrist"):
                raise ValueError("camera must be head or wrist")
            if self.round_frames is None:
                raise RuntimeError("back_project needs the displayed head/wrist snapshot; capture and inspect a snapshot first")
            obs = self.round_frames[camera]
            _, depth, K, pose = self.world._camera_view(obs, camera)
            result = back_project(self.round_panoramas[camera], depth, K, pose,
                                  **{key: value for key, value in arguments.items() if key != "camera"},
                                  min_depth=self.world.geometry.min_depth, max_depth=self.world.geometry.max_depth)
            result.update(camera=camera, capture_ns=self.round_capture_ns[camera])
            return tool_result(result)
        if method == "sam3":
            if self.round_frames is None:
                raise RuntimeError("SAM3 needs a snapshot of the current round camera images")
            camera = arguments["camera"]
            obs, panorama = self.round_frames[camera], self.round_panoramas[camera]
            result = self.world.segment(obs, panorama=panorama, **arguments)
            result["threshold"] = arguments.get("threshold", self.world.processor.confidence_threshold)
            if result.get("status") == "name_conflict":
                return {"text": result, "images": []}
            if self.viewer is not None and result.get("updated", True):
                self.viewer.log_semantics(self.world)
            return tool_result(result)
        if method == "route_preview":
            head, wrist, state = self.capture()
            if not hasattr(self, "preview_dir"):
                self.preview_dir = TemporaryDirectory(prefix="stretch-preview-")
            directory = Path(self.preview_dir.name)
            self.publish_navigation(state, head, wrist, directory)
            return dict(file=str(directory / "navigation.npz"), period=self.period)
        if method == "birdseye":
            _, _, state = self.capture()
            geometry = self.state_builder.geometry(state)
            view = self.world.birdseye(geometry)
            images = [encode_image(view.pop(key)) for key in ("image", "navigation_image")]
            return {"text": view, "images": images}
        raise ValueError(f"Unknown map method: {method}")

    def _reply(self, request):
        try:
            return self.dispatch(request["method"], request["arguments"])
        except Exception as error:
            result = {"error": f"{type(error).__name__}: {error}", "error_type": type(error).__name__}
            return result

    def serve(self, address):
        # One socket owner serializes map requests and scheduled geometry updates.
        with zmq.Context() as context:
            self._serve_map(context, address)

    def _serve_map(self, context, address):
        try:
            with context.socket(zmq.REP) as socket:
                socket.linger = 0
                socket.bind(address)
                print(f"GPU map service ready at {address}", flush=True)
                while True:
                    paused = (self.acquisition_error is not None and self.resume_counts is None)
                    timeout = -1 if paused else max(
                        0, math.ceil((self.next_geometry - monotonic()) * 1000)
                    )
                    if socket.poll(timeout):
                        socket.send_json(self._reply(socket.recv_json()))
                    if (monotonic() >= self.next_geometry
                            and (self.acquisition_error is None or self.resume_counts is not None)):
                        try:
                            self.update_geometry()
                        except Exception as error:
                            if isinstance(error, TimeoutError) and self.resume_counts is not None:
                                continue
                            self.resume_counts = None
                            self.acquisition_error = f"Geometry update failed: {error}"
                            print(f"[map] {self.acquisition_error}", flush=True)
        except zmq.ContextTerminated:
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-ip", default="127.0.0.1")
    parser.add_argument("--obs-port", type=int, default=4401)
    parser.add_argument("--state-port", type=int, default=4403)
    parser.add_argument("--servo-port", type=int, default=4404)
    parser.add_argument("--bind", default="tcp://127.0.0.1:5557")
    parser.add_argument("--geometry-hz", type=float, default=1.0)
    parser.add_argument(
        "--start-padding-cells", type=int, choices=(0, 1), default=0,
        help="Obstacle padding under the starting footprint, in 5 cm grid cells (default: %(default)s)",
    )
    parser.add_argument("--sam3-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--arm-mounts", type=json.loads)
    parser.add_argument("--urdf-path", default="")
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="Serve live maps to Rerun 0.18 at ws://127.0.0.1:9877",
    )
    args = parser.parse_args()
    if not args.sam3_dir or not args.output_dir:
        parser.error("The map service requires --sam3-dir and --output-dir")
    from .capture import MapReceiver
    from .mapping import WorldMap
    from .robot import StateBuilder
    viewer = None
    if args.rerun:
        from .visualization import MapViewer

        viewer = MapViewer()
    world = WorldMap(
        checkpoint_dir=args.sam3_dir, output_dir=args.output_dir,
        start_padding_cells=args.start_padding_cells,
    )
    receiver = MapReceiver(
        robot_ip=args.robot_ip,
        recv_port=args.obs_port,
        recv_state_port=args.state_port,
        recv_servo_port=args.servo_port,
        urdf_path=args.urdf_path,
    )
    service = MapService(
        receiver, world, StateBuilder(args.urdf_path, arm_mounts=args.arm_mounts), args.geometry_hz, viewer=viewer
    )
    service.update_geometry()
    service.serve(args.bind)


if __name__ == "__main__":
    main()
