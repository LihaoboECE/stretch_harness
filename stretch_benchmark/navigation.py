"""Plan a complete route from measured geometry. Hand exceptions to the operator."""
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from time import monotonic, time_ns

import numpy as np

from stretch3_harness.rpc import png
from .corridors import corridors
from .drive import BASE_XY_TOLERANCE_M, braking_path, segment, wrap
from .dual_agent import dump, tool, TEXT
from .navigation_space import Scene
from .navigation_arm import arm_clearance, arm_state, grip_state, hand_points, travel_boxes
from .navigation_view import views

VIEW_RADIUS_M = .15
VIEW_YAW_RAD = .10


def navigation_profile(profile):
    """Expose a single intent-aware base action in autonomous episodes."""
    tools = dict(profile.tools)
    if "scan_360" in tools:
        tools["scan_360"] = dict(tools["scan_360"], description=(
            "Observe surrounding geometry via eight checked turns with the arm held fixed. "
            "Use only when unloaded with clear space. Release observe3d hold first. Partial scans report the blocker."))
    old = tools["navigate_to"]
    props = {key: old["schema"]["properties"][key] for key in ("x", "y", "yaw")}
    tools["navigate_to"] = tool("Request one map station. A* checks the measured arm and base. "
                                "For observations flexible=true allows a nearby position. "
                                "Check the returned view yourself.", **props)
    schema = tools["navigate_to"]["schema"]
    schema["properties"].update(
        carrying=dict(type="boolean", description="Set true for every leg carrying an object, including turns."),
        intent=dict(TEXT, description="Why move? Include target location, desired view or positioning constraints."),
        flexible=dict(type="boolean", description="Allow arrival within 15 cm and 0.1 rad. Requires intent. Default false."))
    system = profile.system_prompt
    system += """

For a blocked path examine the reported point and link. Observe unknown floor from a
reachable station or adjust travel_arm at rest, then request a feasible destination.
Only observed geometry is checked. Allow space for the load and unseen obstacles.
Use additional views and sam3 when the stationary target is unclear. Closing the
fingers can shift the object. Judge the hold from live images before driving.
Set carrying=true when planning or starting a route that transports an object.
On slip prioritize saving the object over delivery. If still held and safe support
is within reach, lower it there promptly without driving. Verify support before
opening. With empty fingers locate the dropped item and remap it at rest.
Check release visually. Stored surfaces can become stale.
While driving, camera samples may be new but overhead maps and arm pose are from departure.
Use query_object or observe3d for independent reads, wait_for_event(on_progress=true)
for the next significant view, or stop_navigation(reason) to brake. Send either control alone.
After arrival use the new stationary frame to recheck the scene. Never use moving pixels
for measurement. Each tool call is part of the current episode only."""
    return profile._replace(system_prompt=system, tools=tools)


def closest(samples, pose, cursor):
    # Restrict matches to the next part of this route, even if the track loops.
    window = samples[cursor:cursor+45]
    delta = window - pose
    delta[:, 2] = .35 * np.arctan2(np.sin(delta[:, 2]), np.cos(delta[:, 2]))
    index = np.argmin(np.linalg.norm(delta, axis=1))
    return cursor + int(index), float(np.linalg.norm(delta[index]))


@dataclass
class Drive:
    target: np.ndarray
    curve: np.ndarray
    samples: np.ndarray
    final: bool
    options: dict
    flexible: bool = False

    def __post_init__(self):
        distances = np.linalg.norm(np.diff(self.samples[:, :2], axis=0), axis=1)
        self.distance = np.r_[0., distances.cumsum()]
        self.speed = self.options.get("speed_m_s", .10)
        self.gaze = self.options.get("gaze_xyz")
        self.review_at = self.options.get("review_after_m", 0.)
        self.relaxed = bool(self.flexible and self.distance[-1] > .04 and
                            ("yaw" not in self.options or self.options.get("stop_short_m")))

    def command(self):
        return dict(xyt=self.target.tolist(), route=self.curve.tolist(),
                    reverse=self.options["reverse"], speed_m_s=self.speed,
                    relaxed_stop=self.relaxed)

    def trial(self, scene):
        issue = scene.check(self.samples)
        turns = np.abs(np.diff(np.unwrap(self.samples[:, 2]))).sum()
        summary = dict(endpoint=self.target.round(3).tolist(), distance_m=round(float(self.distance[-1]), 3),
                       turn_rad=round(float(turns), 3))
        if issue is None:
            clearance = arm_clearance(scene, self.samples)
            if clearance:
                summary["arm_sweep"] = clearance
            return dict(summary, clear=True, ready=not (clearance or {}).get("near_ahead"))
        i = issue["sample"]
        phase = ("start" if not i else "departure_turn" if self.distance[i] == 0
                 else "arrival_turn" if self.distance[i] == self.distance[-1] else "travel")
        return dict(summary, clear=False, ready=False, phase=phase, at_m=round(float(self.distance[i]), 3), **issue)


def direct_route(base, goal, scene, flexible):
    """Compare straight approaches including departure and arrival sweeps."""
    candidates = []
    for reverse in (False, True):
        try:
            drive = Drive(*segment(base, goal, [], reverse, flexible=flexible),
                          dict(via=[], reverse=reverse), flexible=flexible)
            trial = drive.trial(scene)
        except ValueError:
            continue
        key = (not trial["clear"], "near_ahead" in trial.get("arm_sweep", {}), trial["turn_rad"])
        candidates.append((key, drive.samples, dict(reverse=reverse, **trial)))
        if drive.distance[-1] == 0:
            break
    if not candidates:
        return None, None
    _, route, detail = min(candidates, key=lambda item: item[0])
    return route, detail


def sweep_issue(scene, samples):
    issue = scene.check(samples)
    if issue:
        return issue
    near = (arm_clearance(scene, samples) or {}).get("near_ahead")
    if near:
        return dict(blocked="arm proximity", obstacle=near["xyz_m"],
                    base_xyt=samples[near["sample"]].round(4).tolist(), **near)


def plan_route(base, goal, scene, cancel, carrying=False):
    """Try both directions, then smooth A* corridors and recheck the actual curves."""
    conflicts = []
    last = {"blocked": "No connected route on observed floor"}

    def choose(via):
        nonlocal last
        valid = []
        for reverse in (False, True):
            if cancel.is_set():
                raise InterruptedError("Navigation cancelled")
            try:
                options = dict(reverse=reverse, via=via, speed_m_s=.065 if carrying else .10)
                drive = Drive(*segment(base, goal, [*via, goal[:2]] if via else [], reverse), options)
                issue = sweep_issue(scene, drive.samples)
            except ValueError as exc:
                last = dict(blocked=str(exc))
                continue
            if issue:
                last = issue
                conflicts.append(issue)
            else:
                turns = np.abs(np.diff(np.unwrap(drive.samples[:, 2]))).sum()
                valid.append((turns, drive))
                if turns < .01:
                    break
        if valid:
            return min(valid, key=lambda item: item[0])[1]

    start = scene.check(base[None])
    if start:
        return None, start
    drive = choose([])
    if not drive:
        for via in corridors(scene, base, goal, conflicts, cancel):
            drive = choose(via)
            if drive:
                break
    return (drive, None) if drive else (None, last)


class Navigator:
    watch_grip = False
    stop_requested = False
    progress = None
    route_event = "driving"

    def __init__(self, directory, simulation, lock, report=None):
        self.simulation, self.lock, self.report = simulation, lock, report
        self.root = directory / "navigation"
        self.root.mkdir(exist_ok=True)
        self.serial = 0

    def begin(self):
        # One navigator per runtime, one base owner. Reset before the worker starts.
        self.stop_requested = False
        self.progress = None

    def publish(self, phase, pose, scene):
        # Publish one coherent reference. Encoding on the operator thread pool
        # keeps the drive heartbeat independent of camera and VLM latency.
        self.progress = (phase, pose.copy(), scene.stamp, scene.head_rgb, scene.wrist_rgb)

    def new_view_since(self, previous):
        sample = self.progress
        if sample is None:
            return False
        _, pose, stamp, _, _ = sample
        if stamp <= previous.get("map_stamp", -1):
            return False
        if "measured_base_xyt" not in previous:
            return True
        delta = pose - previous["measured_base_xyt"]
        return np.linalg.norm(delta[:2]) >= .35 or abs(wrap(delta[2])) >= .6

    def transit_view(self):
        sample = self.progress
        if sample is None:
            return dict(phase="starting"), {}
        phase, pose, stamp, head, wrist = sample
        frames = {key: png(frame) for key, frame in (("head_rgb", head), ("wrist_rgb", wrist))
                  if frame is not None}
        return dict(phase=phase, map_stamp=stamp, measured_base_xyt=pose.round(4).tolist(),
                    map_age_s=round(monotonic()-stamp, 2)), frames

    def scene(self):
        with self.lock:
            base = self.simulation.base()
            arm = arm_state(self.simulation)
            hand = hand_points(self.simulation, base)
            boxes = travel_boxes(self.simulation, base)
            grip_active = grip_state(self.simulation)
        scene = Scene.read(self.file, self.period)
        scene.arm = arm
        scene.hand = hand
        scene.arm_boxes = boxes
        scene.grip_active = grip_active
        return base, scene

    def scan(self, number, robot, maps, cancel=None):
        """Use the same checked turns for panoramic exploration as for navigation."""
        self.begin()
        cancel = cancel or Event()
        result = dict(completed=False, views_mapped=0)
        if cancel.is_set():
            raise InterruptedError("Scan cancelled")
        if not robot.look_at(0., -.6)["target_reached"]:
            return dict(text=dict(result, reason="Head did not reach the scan angle."), images=[])
        start = np.asarray(robot.navigation_pose(), float).copy()
        for i in range(1, 9):
            x, y, yaw = robot.navigation_pose()
            target = wrap(start[2] + i * np.pi / 4)
            if np.hypot(x-start[0], y-start[1]) > BASE_XY_TOLERANCE_M or not 0 < wrap(target-yaw) < np.pi/2:
                result["reason"] = "Measured stance changed during scan."
                break
            turn = self.run(number, robot, maps, dict(x=float(x), y=float(y), yaw=target), cancel)["text"]
            if not turn["arrived"]:
                result["reason"] = turn["reason"]
                break
            update = maps.call("scan_view", after_ns=time_ns())
            result.update(views_mapped=i, geometry_count=update["geometry_count"], base_map_xyt=turn["base_map_xyt"])
        else:
            result["completed"] = True
        return dict(text=result, images=[])

    def run(self, number, robot, maps, arguments, cancel=None):
        cancel = cancel or Event()
        self.serial += 1
        goal = np.array([arguments[k] for k in ("x","y","yaw")], float)
        if not np.isfinite(goal).all():
            raise ValueError("Nonfinite destination")
        folder = self.root / f"r{number:04d}_{self.serial:03d}"
        folder.mkdir()
        def log(event, **data):
            entry = dict(event=event, goal=goal.tolist(), **data)
            with (folder / "events.jsonl").open("a", encoding="utf8") as f:
                print(dump(entry), file=f)
            if self.report:
                self.report(number, event, role="nav", goal=goal.tolist(), **data)
            print(f"[navigation] {event} {dump(data)[:220]}", flush=True)

        flexible = bool(arguments.get("flexible"))
        intent = arguments.get("intent", "").strip()
        if flexible and not intent:
            raise ValueError("An alternate stance requires an explicit navigation intent.")

        carrying = bool(arguments.get("carrying"))
        self.watch_grip = False

        def result(reason=None, evidence=None, grip_issue=None):
            measured = robot.navigation_pose()
            exact = bool(np.linalg.norm(measured[:2]-goal[:2]) < BASE_XY_TOLERANCE_M and abs(wrap(measured[2]-goal[2])) < .02)
            if not flexible and not exact and reason is None:
                reason = "Settled pose outside station tolerance."
            if flexible and reason is None and (np.linalg.norm(measured[:2]-goal[:2]) > VIEW_RADIUS_M
                    or abs(wrap(measured[2]-goal[2])) > VIEW_YAW_RAD):
                reason = "Settled pose outside viewing tolerance."
            arrived = reason is None
            detail = dict(arrived=arrived, target_reached=arrived, base_map_xyt=measured.tolist(),
                          exact_pose=exact, goal_map_xyt=goal.tolist(), navigation=folder.name)
            if flexible:
                # A reached station does not prove the desired object was visible.
                verify = arrived and not evidence
                detail.update(intent_met=None if verify else arrived, evidence=evidence,
                              needs_verification=verify)
            if reason is not None:
                detail.update(reason=reason)
            if grip_issue:
                detail["grip_issue"] = grip_issue
            log("arrived" if arrived else "blocked", **detail)
            return dict(text=detail, images=[])

        log("mapping", intent=intent, flexible=flexible, carrying=carrying)
        robot.client.switch_to_navigation_mode()
        try:
            watch = maps.call("navigation_watch", active=True, after_ns=time_ns())
            self.period, self.file = watch["period"], Path(watch["file"])
            base, scene = self.scene()
            xy_tol, yaw_tol = (VIEW_RADIUS_M, VIEW_YAW_RAD) if flexible else (BASE_XY_TOLERANCE_M, .02)
            if (np.linalg.norm(base[:2]-goal[:2]) < xy_tol and abs(wrap(base[2]-goal[2])) < yaw_tol):
                return result()
            self.watch_grip = carrying and scene.grip_active
            for leg in range(1, 33):
                self.publish("planning", base, scene)
                if self.stop_requested:
                    return result("Operator stopped navigation at a segment boundary.")
                if cancel.is_set():
                    raise InterruptedError("Navigation cancelled")
                if not scene.arm_boxes or not len(scene.points):
                    return result("Missing arm geometry or observed 3D cloud. Refresh the map.")
                if self.watch_grip and not scene.grip_active:
                    return result("Grip signal changed. Inspect the live wrist.", grip_issue="uncertain")
                drive, hit = plan_route(base, goal, scene, cancel, carrying)
                if self.stop_requested:
                    return result("Operator stopped navigation before departure.")
                if hit and hit.get("blocked") == "unknown floor" and not cancel.is_set():
                    # A low sight line can fill the thin blind strip between the
                    # visited disk and distant floor. Never mark it free by fiat.
                    point = [*hit["obstacle"][:2], 0.]
                    log("rechecking", point=point, blocked=hit["blocked"])
                    robot.aim_at_object(point)
                    maps.call("scan_view", after_ns=time_ns())
                    base, scene = self.scene()
                    drive, hit = plan_route(base, goal, scene, cancel, carrying)
                if hit:
                    return result(dump(hit))
                samples = drive.samples
                (folder / f"{leg}_route.png").write_bytes(views(scene, goal, samples, base=base))
                (folder / f"{leg}_route.json").write_text(dump(samples.round(6).tolist()), encoding="utf8")
                # Keep one unmodified camera pair per planned leg for the dashboard and replay.
                cameras = []
                for key, frame in (("head", scene.head_rgb), ("wrist", scene.wrist_rgb)):
                    if frame is not None:
                        (folder / f"{leg}_{key}.png").write_bytes(png(frame))
                        cameras.append(key)
                measured, scene = self.scene()
                if (np.linalg.norm(measured[:2]-base[:2]) > .01 or abs(wrap(measured[2]-base[2])) > .02):
                    return result("Base moved during planning. Reobserve the station.")
                if not scene.arm_boxes or not len(scene.points):
                    return result("Arm or obstacle geometry lost before departure.")
                if self.watch_grip and not scene.grip_active:
                    return result("Grip signal changed before departure.", grip_issue="uncertain")
                if conflict := sweep_issue(scene, samples):
                    return result(dump(conflict))
                if monotonic() - scene.stamp > max(2., 2*self.period + .5):
                    return result("Map expired during planning. Observe again.")
                if self.stop_requested:
                    return result("Operator stopped navigation before departure.")
                self.publish("driving", measured, scene)
                log(self.route_event, view=f"{folder.name}/{leg}", route=drive.options, cameras=cameras,
                    samples=len(samples), endpoint=drive.target.tolist(), distance_m=float(drive.distance[-1]))
                outcome = self.follow(robot, drive, scene, cancel)
                if not outcome.get("completed"):
                    return result(dump(outcome), grip_issue=outcome.get("grip_issue"))
                if outcome["final"]:
                    return result()
                # Physical controllers stop at each short segment. Replan from
                # the settled pose and fresh camera capture, never a predicted pose.
                maps.call("scan_view", after_ns=time_ns())
                previous = base
                base, scene = self.scene()
                if np.linalg.norm(base[:2]-previous[:2]) < .01:
                    return result("No measured progress. Inspect the route.")
            return result("Segment budget exhausted. Review current stance.")
        except InterruptedError:
            log("cancelled")
            raise
        except (ValueError, TimeoutError) as exc:
            return result(str(exc)[:300])
        except Exception as exc:
            log("blocked", error=str(exc)[:300])
            raise
        finally:
            maps.call("navigation_watch", active=False)

    def follow(self, robot, drive, scene, cancel):
        """Monitor measured progress and new obstacles without model polling."""
        cursor = 0
        started = progress = monotonic()
        next_gaze = started
        last_map = None
        samples = drive.samples
        try:
            if cancel.is_set():
                raise InterruptedError("Navigation cancelled")
            robot.client.send_action(drive.command())
            while not cancel.wait(.12):
                if self.stop_requested:
                    return dict(blocked="Operator requested stop")
                pose = robot.navigation_pose()
                now = monotonic()
                with self.lock:
                    sim = self.simulation
                    active = sim.route_deadline is not None and sim.goal
                    done = active and sim.controller.is_done()
                    speed, turn = sim.base_command.copy()
                if not active:
                    return dict(blocked="Drive watchdog stopped the route")
                index, error = closest(samples, pose, cursor)
                if index > cursor:
                    cursor, progress = index, now
                if error > .045 or now-progress > 5 or now-started > 45 + drive.distance[-1]*65:
                    return dict(blocked="Tracking deviation or no progress", base_xyt=pose.tolist())
                stamp = self.file.stat().st_mtime_ns
                if stamp != last_map:
                    _, updated = self.scene()
                    scene, last_map = updated, stamp
                if monotonic() - scene.stamp > max(2., 2*self.period + .5):
                    return dict(blocked="Map stopped updating")
                # Include current motion in the braking horizon even when the
                # follower is offset from the nominal spline.
                self.publish("driving", pose, scene)
                predicted = braking_path(pose, speed, turn)
                if self.watch_grip and not scene.grip_active:
                    return dict(blocked="Grip signal changed. Inspect live wrist.", grip_issue="uncertain")
                issue = sweep_issue(scene, np.vstack((predicted, samples[cursor:cursor+45])))
                if issue:
                    return issue
                if (drive.flexible and drive.final and drive.distance[-1] - drive.distance[cursor] < .05
                        and np.linalg.norm(pose[:2] - drive.target[:2]) < .04
                        and (drive.relaxed or abs(wrap(pose[2] - drive.target[2])) <= VIEW_YAW_RAD)):
                    return dict(completed=True, final=True)
                if done:
                    relaxed = drive.relaxed
                    if (np.linalg.norm(pose[:2]-drive.target[:2]) < (.05 if relaxed else BASE_XY_TOLERANCE_M)
                            and (relaxed or abs(wrap(pose[2]-drive.target[2])) < .02)):
                        return dict(completed=True, final=drive.final)
                    return dict(blocked="Measured arrival outside tolerance")
                if now >= next_gaze:
                    if drive.gaze is not None:
                        robot.aim_at_object(drive.gaze, wait=False)
                    elif drive.distance[-1] > .15:
                        # Look beyond the local endpoint, not down at the wheels.
                        tangent = samples[min(cursor+20, len(samples)-1), :2] - pose[:2]
                        norm = np.linalg.norm(tangent)
                        if norm > .08:
                            xy = pose[:2] + 1.15 * tangent / norm
                            robot.aim_at_object([*xy, .35], wait=False)
                    next_gaze = now + .35
                robot.client.send_action(dict(route_heartbeat=True, speed_m_s=drive.speed))
            raise InterruptedError("Navigation cancelled")
        finally:
            # The runtime also issues a stop on a human interrupt. Its cancelled
            # command scope forbids sending anything else from this worker.
            if not cancel.is_set():
                robot.client.send_action(dict(stop_joints=["base"]))
                robot._wait(lambda s: True, check_base=True, watched=[0])
