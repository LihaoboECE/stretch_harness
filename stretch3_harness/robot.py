"""Stretch 3 motion through stretch_ai, and map-frame state from its bridge."""

from datetime import datetime, timezone
from importlib.resources import files
from itertools import product
from pathlib import Path
from time import monotonic, sleep, time_ns
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .gripper_path import pose_fields, waypoint_pose


def joint_config(q):
    """The bridge's eleven-element configuration in URDF joint names."""
    return {
        "joint_fake": 0.0,
        "joint_lift": float(q[3]),
        **{f"joint_arm_l{i}": float(q[4]) / 4 for i in range(4)},
        "joint_wrist_roll": float(q[6]),
        "joint_wrist_pitch": float(q[7]),
        "joint_wrist_yaw": float(q[8]),
        "joint_head_pan": float(q[9]),
        "joint_head_tilt": float(q[10]),
        "joint_gripper_finger_left": float(q[5]),
        "joint_gripper_finger_right": float(q[5]),
    }


def body_to_grasp_center(robot):
    solver = robot.model.manip_ik_solver
    config = joint_config(robot.client.get_joint_positions())
    names = {frame.name for frame in solver.model.frames}
    transforms = []
    for link in ("link_gripper_s3_body", "link_grasp_center"):
        if link not in names:
            raise ValueError(f"SG3 grasp requires the robot URDF frame {link}")
        position, quat = solver.compute_fk(config, link)
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_quat(quat).as_matrix()
        transform[:3, 3] = position
        transforms.append(transform)
    return np.linalg.solve(transforms[0], transforms[1])


class Robot:
    """The only action client; commands do not depend on the GPU map service."""

    motion_guard = None
    held_target = None
    check_simulation = None
    gripper_max_rad = None

    def _wait(self, reached, check_base=False, timeout=None, step=None, replan_when=None,
              track_driving=False, cancel=None, watched=None, arm_motion=False):
        """Wait for acknowledged standstill or a navigation replanning point."""
        if step is None:
            step = self.client._iter - 1
        self.pending_standstill = (step, check_base)
        timeout = self.motion_timeout if timeout is None else timeout
        started = monotonic()
        previous = None
        stable_state = None
        stable_since = None
        next_report = started
        next_head_update = started
        print(
            f"[motion] Checking state for step {step} "
            f"(timeout {timeout:g}s)",
            flush=True,
        )
        while monotonic() - started < timeout:
            sleep(0.02)
            if cancel and cancel.is_set():
                raise InterruptedError("Motion cancelled")
            if self.motion_guard:
                self.motion_guard()
            if self.check_simulation:
                self.check_simulation()
            with self.client._state_lock:
                state = self.client._state
            q = np.asarray(state["joint_positions"])
            if state["step"] < step or state is previous:
                if monotonic() >= next_report:
                    print(
                        f"[motion] step={step}, state_step={state['step']}, "
                        f"ack={state['step'] >= step}, fresh={state is not previous}, "
                        f"head={q[9:11].tolist()}; waiting for acknowledged fresh state",
                        flush=True,
                    )
                    next_report = monotonic() + 2.0
                continue
            pose = np.asarray(state["base_pose"])
            if track_driving and self.held_target and "center" in self.held_target and monotonic() >= next_head_update:
                self.aim_at_object(self.held_target["center"], wait=False)
                next_head_update = monotonic() + 0.25
            if replan_when is not None and replan_when(pose):
                return {"step": step, "replan_while_driving": True, "base_map_xyt": pose.tolist()}
            velocities = np.asarray(state["joint_velocities"])
            speed_index = int(np.argmax(np.abs(velocities)))
            max_speed = np.max(np.abs(velocities if watched is None else velocities[watched]))
            if stable_state is None:
                stable_state = state
                stable_since = monotonic()
            # Measure the whole settling window, not adjacent message deltas:
            # frequent samples of slow motion must not look stationary.
            delta = pose - np.asarray(stable_state["base_pose"])
            delta[2] = np.arctan2(np.sin(delta[2]), np.cos(delta[2]))
            pose_delta = np.linalg.norm(delta)
            changes = q - stable_state["joint_positions"]
            joint_delta = np.max(np.abs(changes if watched is None else changes[watched]))
            stopped = (
                (not state.get("gripper_closing", False) or (watched is not None and 5 not in watched))
                and (not check_base or pose_delta < 0.001)
                and joint_delta < 0.002
                and max_speed < 0.01
            )
            previous = state
            target_reached = bool(reached(state))
            # On the benchmark wait for the ramp to end before counting stable
            # physics samples. Keep the start guard on unprofiled commands.
            profiled = arm_motion and "arm_profile_done" in state
            if profiled:
                stopped = stopped and state["arm_profile_done"]
                stable = state["simulation_time_s"] - stable_state["simulation_time_s"] >= .14
                if check_base and not state["at_goal"]:
                    stable = monotonic() - started >= 1.5 and monotonic() - stable_since >= .5
            else:
                stopped = stopped and monotonic() - started >= 1.
                stable = monotonic() - stable_since >= .5
            if not stopped:
                stable_state = state
                stable_since = monotonic()
            elif stable:
                self.pending_standstill = None
                result = {"step": step, "target_reached": target_reached}
                if check_base:
                    result.update(base_map_xyt=pose.tolist(), bridge_at_goal=bool(state["at_goal"]))
                return result
            if monotonic() >= next_report:
                print(
                    f"[motion] step={step}, state_step={state['step']}, "
                    f"head={q[9:11].tolist()}, target_reached={target_reached}, "
                    f"stopped={stopped}, pose_delta={pose_delta:.5g} (check_base={check_base}), "
                    f"joint_delta={joint_delta:.5g} (<0.002), "
                    f"max_joint_speed={max_speed:.5g} (<0.01, index={speed_index})",
                    flush=True,
                )
                next_report = monotonic() + 2.0
        error = TimeoutError(
            f"Motion {step} has not reached an acknowledged standstill. "
            f"Last state step={state['step']}, base_pose={state['base_pose']}, "
            f"joint_positions={state['joint_positions']}, "
            f"joint_velocities={state['joint_velocities']}"
        )
        # Upstream stop() joins its receiving threads before closing sockets;
        # a stalled stream can otherwise hide this error during caller cleanup.
        print(f"[motion] {error}", flush=True)
        raise error

    def confirm_standstill(self):
        if self.pending_standstill is not None:
            step, check_base = self.pending_standstill
            self._wait(lambda state: True, check_base=check_base, step=step)

    def navigation_pose(self):
        with self.client._state_lock:
            state = self.client._state
            if not 0 <= time_ns() - state["capture_started_ns"] <= 500_000_000:
                raise TimeoutError("No local base state within 0.5 s for navigation")
            return np.array(state["base_pose"], dtype=float)

    def grasp_pose_map(self, state=None):
        q = self.client.get_joint_positions() if state is None else state["joint_positions"]
        x, y, yaw = self.client.get_base_pose() if state is None else state["base_pose"]
        p, quat = self.model.manip_ik_solver.compute_fk(joint_config(q))
        base = Rotation.from_euler("z", yaw)
        return np.array([x, y, 0.0]) + base.apply(p), base * Rotation.from_quat(quat)

    def _send_arm(self, target, gripper=None):
        # arm_to() supplies a look-at-EE target if head is omitted.
        from stretch.motion.conversions import config_to_manip_command

        action = {"joint": config_to_manip_command(target)}
        if self.held_target:
            action["head_to"] = target[9:11].tolist()
        if gripper is not None:
            action["gripper"] = gripper
        self.client.send_action(action, reliable=False)

    def follow_gripper_waypoints(self, waypoints, *, command_head=True, on_opening=None):
        if not waypoints:
            raise ValueError("Provide at least one target waypoint")
        self.client.switch_to_manipulation_mode()
        start = pose_fields(*self.grasp_pose_map())
        measured = start
        previous = start
        report = {"start_pose_map": start, "total_waypoints": len(waypoints), "completed_waypoints": 0}
        for index, waypoint in enumerate(waypoints, 1):
            try:
                pose = waypoint_pose(previous, waypoint)
            except ValueError as error:
                status, reason = "invalid_step", str(error)
                break
            moving = any(axis != "open_fraction" for axis in waypoint)
            opening = waypoint.get("open_fraction")
            if moving:
                try:
                    target, _ = self._grasp_joint_target(**pose)
                except (ValueError, RuntimeError) as error:
                    status, reason = "ik_failed", str(error)
                    break
            try:
                if opening is None:
                    self._execute_gripper_target(target, command_head)
                else:
                    start_angle = float(self.client.get_joint_positions()[5])
                    closed = self.model.GRIPPER_CLOSED
                    span = self.model.GRIPPER_OPEN - closed
                    goal = closed + opening * span
                    if moving:
                        self._execute_gripper_target(target, command_head, gripper=goal)
                    else:
                        self.set_gripper(opening)
            except Exception as error:
                raise RuntimeError(f"Waypoint {index}/{len(waypoints)}: {error}. "
                                   f"Completed {index - 1}; subsequent waypoints were not sent.") from error
            position, rotation = self.grasp_pose_map()
            measured = pose_fields(position, rotation)
            if opening is not None:
                end = float(self.client.get_joint_positions()[5])
                # The simulator clips the servo command below the URDF open limit.
                achievable = min(goal, self.gripper_max_rad) if self.gripper_max_rad is not None else goal
                reached = abs(end - achievable) < .05
                change = dict(waypoint=index, requested_open_fraction=opening, reached=reached,
                              measured_open_fraction=float((end - closed) / span), measured_gripper_rad=end)
                change.update(opening=goal > start_angle + .02, closing=goal < start_angle - .02,
                              measured_xyz_m=position.tolist())
                report.setdefault("opening_changes", []).append(change)
                report.update(measured_gripper_rad=end, measured_open_fraction=change["measured_open_fraction"])
                if on_opening is not None:
                    report["grasp_tracking"] = on_opening(pose=measured, start=start_angle, end=end, goal=goal)
                if not reached:
                    # A supported object may stop the fingers before the free-space goal.
                    if goal < start_angle and goal < end <= start_angle + .002:
                        change["closing_stopped_short"] = True
                    else:
                        status, reason = "opening_off_target", "Fingers stopped outside the requested opening"
                        break
            xyz = [pose[axis] for axis in ("x", "y", "z")]
            goal_rotation = Rotation.from_euler("xyz", [pose[axis] for axis in ("roll", "pitch", "yaw")])
            pos_error = float(np.linalg.norm(position - xyz))
            angle_error = float((rotation.inv() * goal_rotation).magnitude())
            if not (pos_error <= 0.015 and angle_error <= 0.05):
                status, reason = "off_target", f"Stopped {pos_error:.4f} m and {angle_error:.4f} rad from waypoint"
                break
            previous = pose
            report["completed_waypoints"] = index
        else:
            return dict(report, target_reached=True, status="completed", measured_pose_map=measured)
        return dict(report, target_reached=False, status=status, reason=reason, failed_waypoint=index,
                    measured_pose_map=measured)

    def move_gripper(self, x, y, z, roll, pitch, yaw, *, command_head=True):
        """Set link_grasp_center to an exact map-frame pose, using upstream IK."""
        self.client.switch_to_manipulation_mode()
        target, _ = self._grasp_joint_target(x, y, z, roll, pitch, yaw)
        return self._execute_gripper_target(target, command_head)

    def _execute_gripper_target(self, target, command_head, gripper=None):
        indices = [0, 3, 4, 6, 7, 8]
        tolerance = [0.01, 0.01, 0.01, 0.03, 0.03, 0.03]
        if command_head:
            self.client.arm_to(target, gripper=gripper, head=target[9:11], blocking=False, reliable=False)
            indices += [9, 10]
            tolerance += [0.03, 0.03]
        else:
            self._send_arm(target, gripper=gripper)
        return self._wait(
            lambda state: np.all(
                np.abs(np.asarray(state["joint_positions"])[indices] - target[indices])
                < tolerance
            ),
            check_base=True,
        )

    def _grasp_joint_target(self, x, y, z, roll, pitch, yaw):
        q = self.client.get_joint_positions().copy()
        base = self.client.get_base_pose()
        base_origin_in_map = [base[0], base[1], 0]
        map_to_base = Rotation.from_euler("z", base[2]).inv()
        position = np.array([x, y, z])
        orientation = Rotation.from_euler("xyz", [roll, pitch, yaw])
        solver = self.model.manip_ik_solver
        current_config = joint_config(q)
        position_in_base = map_to_base.apply(position - base_origin_in_map)
        orientation_in_base = map_to_base * orientation
        solution, success, _ = solver.compute_ik(
            position_in_base,
            orientation_in_base.as_quat(),
            q_init=current_config,
        )
        if not success:
            raise ValueError(
                "Requested map-frame gripper pose is unreachable at this base pose"
            )
        base_shift = float(solution[0])
        # Bridge base X is measured from the start of manipulation mode.
        # IK base X is a displacement from the current base pose.
        target = self.model._from_manip_format(solution, q)
        target[0] = q[0] + base_shift
        if self.held_target:
            # Include gaze in the same arm command when IK also translates the base.
            offset = map_to_base.inv().apply([base_shift, 0, 0])
            target[9:11] = self._object_head_angles(np.asarray(self.held_target["center"]) - offset)
        command_config = joint_config(target)
        command_config["joint_fake"] = base_shift
        for name in self.model._manip_mode_controlled_joints:
            index = solver.controlled_joints_by_name[name]
            low = solver.model.lowerPositionLimit[index]
            high = solver.model.upperPositionLimit[index]
            value = command_config[name]
            if low <= value <= high:
                continue
            side, limit = ("upper", high) if value > high else ("lower", low)
            unit = "rad" if name.startswith("joint_wrist_") else "m"
            if unit == "rad":
                _, quat = solver.compute_fk(current_config)
                rpy = (map_to_base.inv() * Rotation.from_quat(quat)).as_euler("xyz")
                hint = (
                    "Choose a different map-frame gripper orientation. To translate while "
                    f"preserving the current orientation, use map roll={rpy[0]:.5f}, "
                    f"pitch={rpy[1]:.5f}, yaw={rpy[2]:.5f} rad."
                )
            elif name == "joint_lift":
                direction = "lower" if value > high else "higher"
                hint = f"For the same orientation, choose a {direction} target map z."
            elif name.startswith("joint_arm_l"):
                direction = "closer to" if value > high else "farther from"
                hint = f"This limit is per telescoping stage. Consider a base pose {direction} the target on the arm side."
            else:
                hint = "Reposition the base toward the manipulation site and use the fresh map state."
            raise ValueError(
                f"IK requested {name}={value:+.5f} {unit}, outside the URDF {side} "
                f"limit {limit:+.5f} {unit} by {abs(value-limit):.5f} {unit} "
                f"(allowed [{low:+.5f}, {high:+.5f}] {unit}). {hint} "
                f"IK requested a base shift of {base_shift:+.4f} m along base X."
            )
        actual_position, actual_quat = solver.compute_fk(command_config)
        position_error = np.linalg.norm(position_in_base - actual_position)
        orientation_error = (
            orientation_in_base.inv() * Rotation.from_quat(actual_quat)
        ).magnitude()
        if position_error > 0.005 or orientation_error > 0.03:
            raise ValueError(
                "Stretch 3's coupled joint command cannot reproduce the gripper pose. "
                f"Position error={position_error:.4f} m, "
                f"orientation error={orientation_error:.4f} rad."
            )
        return target, [*position.tolist(), *orientation.as_euler("xyz").tolist()]

    def set_gripper(self, open_fraction):
        if not 0 <= open_fraction <= 1:
            raise ValueError("open_fraction must be between 0 (closed) and 1 (open)")
        self.client.switch_to_manipulation_mode()
        target = self.model.GRIPPER_CLOSED + open_fraction * (
            self.model.GRIPPER_OPEN - self.model.GRIPPER_CLOSED
        )
        self.client.gripper_to(target, blocking=False, reliable=False)
        return self._wait(
            lambda state: abs(state["joint_positions"][5] - target) < 0.05,
        )

    def _object_head_angles(self, center):
        # Use the measured optical axis and its paired joint angles. The head RGB
        # image may be rotated in-plane, which leaves the optical Z axis unchanged.
        with self.client._obs_lock:
            obs = self.client._obs
            camera = np.asarray(obs["camera_pose"])
            pan, tilt = obs["joint"][9:11]
        ray = camera[:3, 2]
        direction = np.asarray(center) - camera[:3, 3]
        if not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-6:
            raise ValueError("Cannot aim head at this map point")
        azimuth = np.arctan2(direction[1], direction[0]) - np.arctan2(ray[1], ray[0])
        pan_candidates = pan + np.arctan2(np.sin(azimuth), np.cos(azimuth)) + 2*np.pi*np.arange(-1, 2)
        bounded = np.clip(pan_candidates, -np.pi, np.pi/4)
        best = np.argmin(np.abs(pan_candidates - bounded))
        elevation = np.arctan2(direction[2], np.linalg.norm(direction[:2]))
        current = np.arctan2(ray[2], np.linalg.norm(ray[:2]))
        return np.array([bounded[best], np.clip(tilt + elevation - current, -np.pi/2, 0)])

    def aim_at_object(self, center, *, wait=True):
        target = self._object_head_angles(center)
        if np.max(np.abs(target - self.client.get_joint_positions()[9:11])) < 0.03:
            return
        if wait:
            self.look_at(*target)
        else:
            self.client.head_to(*target, blocking=False, reliable=False)

    def look_at(self, pan, tilt):
        # These are the actual upstream head_to command limits, which otherwise
        # silently clip the request before sending it to the bridge.
        if not -np.pi <= pan <= np.pi / 4 or not -np.pi / 2 <= tilt <= 0:
            raise ValueError(
                "stretch_ai head_to supports pan [-pi, pi/4], tilt [-pi/2, 0] radians"
            )
        target = np.array([pan, tilt])
        self.client.head_to(pan, tilt, blocking=False, reliable=False)
        result = self._wait(
            lambda state: np.all(
                np.abs(np.asarray(state["joint_positions"])[9:11] - target) < 0.03
            ),
            timeout=min(self.motion_timeout, 10.0),
        )
        actual = np.asarray(self.client.get_joint_positions())[9:11]
        error = target - actual
        result.update(
            target_reached=bool(np.all(np.abs(error) < 0.03)),
            target=target.tolist(),
            actual=actual.tolist(),
            error=error.tolist(),
        )
        return result

    def wrist_images(self):
        observation = self.client.get_servo_observation()
        return observation.ee_rgb, observation.ee_depth

    def close(self):
        self.client.stop()


class StateBuilder:
    """Compute map-frame robot state on the GPU host using stretch_ai FK."""

    links = {
        "lift": "link_lift",
        "arm_base": "link_arm_l4",
        "wrist_yaw": "link_wrist_yaw",
        "wrist_pitch": "link_wrist_pitch",
        "wrist_roll": "link_wrist_roll",
        "gripper": "link_grasp_center",
    }

    distance_factor = 0.50

    def __init__(self, urdf_path="", *, arm_mounts=None):
        from stretch.motion.kinematics import HelloStretchKinematics

        self.model = HelloStretchKinematics(urdf_path=urdf_path)
        if arm_mounts:
            from stretch_benchmark.kinematics import align_arm
            align_arm(self.model, arm_mounts)
        self.solver = self.model.manip_ik_solver
        self.urdf = ET.parse(self.model.manip_mode_urdf_path).getroot()

        def limits(name):
            if arm_mounts:
                i = self.solver.controlled_joints_by_name[name]
                return self.solver.model.lowerPositionLimit[i], self.solver.model.upperPositionLimit[i]
            limit = self.urdf.find(f"joint[@name='{name}']/limit")
            return float(limit.attrib["lower"]), float(limit.attrib["upper"])

        # All four stages move by one quarter of the commanded extension.
        stages = [limits(f"joint_arm_l{i}") for i in range(4)]
        arm = (4 * max(lo for lo, _ in stages), 4 * min(hi for _, hi in stages))
        wrist = [limits(f"joint_wrist_{axis}") for axis in ("roll", "pitch", "yaw")]
        self.reach_samples = self._reach_samples(limits("joint_lift"), arm, *wrist)
        self.arm_lengths = []
        for extension in arm:
            q = np.zeros(11)
            q[4] = extension
            config = joint_config(q)
            lift, wrist = (self.solver.compute_fk(config, self.links[key])[0]
                           for key in ("lift", "wrist_yaw"))
            self.arm_lengths.append(float(np.linalg.norm(wrist - lift)))
        self.meshes = None

    def _reach_samples(self, lift, arm, *wrist):
        """Sample grasp-center positions in base_link with the base held still."""
        arm_samples = np.linspace(
            arm[0], arm[1], int(np.ceil((arm[1] - arm[0]) / 0.05)) + 1
        )
        wrist_samples = [
            np.linspace(lo, hi, int(np.ceil((hi - lo) / (np.pi / 12))) + 1)
            for lo, hi in wrist
        ]
        xyz = []
        q = np.zeros(11)
        # A prismatic lift translates every sampled grasp point by the same vector.
        q[3] = lift[1]
        top, _ = self.model.manip_fk(q)
        q[3] = lift[0]
        bottom, _ = self.model.manip_fk(q)
        for extension, roll, pitch, yaw in product(arm_samples, *wrist_samples):
            q[[3, 4, 6, 7, 8]] = [lift[0], extension, roll, pitch, yaw]
            point, _ = self.model.manip_fk(q)
            xyz.append(point)
        xyz = np.asarray(xyz)
        return np.concatenate((xyz, xyz + (top - bottom)))

    def geometry(self, state):
        """Private mesh coordinates and directions for birdseye rendering and the map viewer."""
        base = np.asarray(state["base_pose"])
        rotation = Rotation.from_euler("z", base[2])
        translation = np.array([base[0], base[1], 0.0])
        config = joint_config(state["joint_positions"])
        poses = {
            name: self.solver.compute_fk(config, link)
            for name, link in self.links.items()
        }
        points = {
            name: (rotation.apply(pose[0]) + translation).tolist()
            for name, pose in poses.items()
        }
        if self.meshes is None:
            import trimesh

            mesh_dir = Path(str(files("stretch_urdf"))) / "SE3" / "meshes"
            self.meshes = []
            for link in self.urdf.findall("link"):
                for collision in link.findall("collision"):
                    mesh = collision.find("geometry/mesh")
                    if mesh is None:
                        continue
                    origin = collision.find("origin")
                    offset = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                    angles = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                    vertices = trimesh.load_mesh(
                        mesh_dir / Path(mesh.get("filename")).name
                    ).vertices
                    scale = np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
                    vertices = (
                        Rotation.from_euler("xyz", angles).apply(vertices * scale)
                        + offset
                    )
                    self.meshes.append((link.get("name"), vertices))
        body_points = []
        for link, vertices in self.meshes:
            position, quat = self.solver.compute_fk(config, link)
            local = Rotation.from_quat(quat).apply(vertices) + position
            body_points.append(rotation.apply(local) + translation)
        gripper_direction = rotation.apply(
            Rotation.from_quat(poses["gripper"][1]).apply([0, 0, 1])
        )
        arm_direction = np.asarray(points["wrist_yaw"]) - np.asarray(points["arm_base"])
        arm_direction /= np.linalg.norm(arm_direction)
        return {
            "base_pose": base.tolist(),
            "key_joints": points,
            "gripper_direction": gripper_direction.tolist(),
            "arm_direction": arm_direction.tolist(),
            "body_points": np.concatenate(body_points).tolist(),
        }

    def build(self, state):
        base = np.asarray(state["base_pose"])
        rotation = Rotation.from_euler("z", base[2])
        translation = np.array([base[0], base[1], 0.0])
        q = np.asarray(state["joint_positions"])
        config = joint_config(q)
        poses = {name: self.solver.compute_fk(config, link) for name, link in self.links.items()}
        points = {name: (rotation.apply(p) + translation).tolist() for name, (p, _) in poses.items()}
        # Transform the samples at the single measured heading before taking bounds.
        map_samples = rotation.apply(self.reach_samples) + translation
        ranges = np.stack((map_samples.min(axis=0), map_samples.max(axis=0)), axis=1)
        inset = (1 - self.distance_factor) * (ranges[:, 1] - ranges[:, 0]) / 2
        ranges[:, 0] += inset
        ranges[:, 1] -= inset
        names = [
            "lift_m",
            "arm_m",
            "gripper_rad",
            "wrist_roll_rad",
            "wrist_pitch_rad",
            "wrist_yaw_rad",
            "head_pan_rad",
            "head_tilt_rad",
        ]
        return {
            "base_pose": base.tolist(),
            "key_joints": points,
            "joint_angles": dict(zip(names, q[3:].tolist())),
            "measured_open_fraction": float((q[5] - self.model.GRIPPER_CLOSED) /
                                            (self.model.GRIPPER_OPEN - self.model.GRIPPER_CLOSED)),
            "gripper_pose_map": pose_fields(points["gripper"], rotation * Rotation.from_quat(poses["gripper"][1])),
            "arm_length_m": {
                "current": float(np.linalg.norm(np.subtract(points["wrist_yaw"], points["lift"]))),
                "retracted": self.arm_lengths[0],
                "extended": self.arm_lengths[1],
            },
            "reachable_xyz": {
                **dict(zip(("x", "y", "z"), ranges.tolist())),
                "distance_factor": self.distance_factor,
                "sampling_step_rad": float(np.pi / 12),
                "arm_step_m": 0.05,
                "description": (
                    "Absolute map X, Y and Z bounds of the grasp center with the base fixed. "
                    "Each axis retains distance_factor of its sampled span about its midpoint. "
                    "Reachability of a specific gripper pose depends on its orientation."
                ),
            },
            "world_time": datetime.now(timezone.utc).isoformat(),
        }
