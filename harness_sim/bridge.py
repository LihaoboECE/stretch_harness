"""Run the Stretch 3 kitchen and publish the harness robot protocol on loopback."""

import traceback
from contextlib import ExitStack
from time import time_ns

import mujoco
import numpy as np
import zmq
from stretch.motion.constants import STRETCH_NAVIGATION_Q, STRETCH_PREGRASP_Q
from stretch.motion.control.goto_controller import GotoVelocityController, xyt_base_to_global
from stretch.utils import compression
from stretch.utils.config import get_control_config

from .gripper import FINGER, SimGripper
from .protocol import HOST, OBS, SERVO

JOINTS = ("lift", "arm", "gripper", "wrist_roll", "wrist_pitch", "wrist_yaw", "head_pan", "head_tilt")


def socket(stack, context, kind, port):
    sock = stack.enter_context(context.socket(kind))
    sock.linger = 0
    sock.sndhwm = 1
    if kind == zmq.SUB:
        sock.subscribe(b"")
    sock.bind(f"{HOST}:{port}")
    return sock


def transform(xyz, rotation):
    result = np.eye(4)
    result[:3, :3] = rotation.reshape(3, 3)
    result[:3, 3] = xyz
    return result


class KitchenRobot:
    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)
        self.map_from_world = np.eye(4)
        self.mode = "navigation"
        self.step = -1
        self.controller = GotoVelocityController(get_control_config("noplan_velocity_sim"))
        cfg = self.controller.cfg
        cfg.lin_error_tol = cfg.ang_error_tol = .03
        cfg.min_lin_error_tol = min(.03, cfg.min_lin_error_tol)
        cfg.min_ang_error_tol = min(.03, cfg.min_ang_error_tol)
        self.controller.update_velocity_profile(.30, .75, .16, .30)
        self.velocity = (0., 0.)
        self.goal = False
        self.manip_base_x = None
        self.gripper = SimGripper(model, self.data)
        self.slide = self.gripper.slide
        self.set_joint("gripper", STRETCH_NAVIGATION_Q[5])
        self.set_posture(STRETCH_NAVIGATION_Q)
        self.set_joint("head_tilt", -.60)
        self.gripper.advance(round(2 / model.opt.timestep))
        mujoco.mj_forward(model, self.data)
        x, y, yaw = self.base()
        c, s = np.cos(yaw), np.sin(yaw)
        self.map_from_world[:2, :2] = [[c, s], [-s, c]]
        self.map_from_world[:2, 3] = -self.map_from_world[:2, :2] @ [x, y]
        self.origin = self.base()

    def base(self):
        body = self.data.body("base_link")
        pose = self.map_from_world @ transform(body.xpos, body.xmat)
        return np.array([*pose[:2, 3], np.arctan2(pose[1, 0], pose[0, 0])])

    def set_posture(self, q):
        for name, value in zip(JOINTS, q[3:]):
            if name != "gripper":
                self.set_joint(name, value)

    def set_joint(self, name, value):
        if name == "gripper":
            self.gripper.command(value)
        else:
            self.data.actuator(name).ctrl = value

    def set_goal(self, target):
        self.origin = None
        self.manip_base_x = None
        self.controller.update_pose_feedback(self.base())
        self.controller.update_goal(np.asarray(target))
        self.goal = True

    def action(self, a):
        if a["step"] <= self.step:
            return
        requested_mode = a.get("posture", a.get("control_mode"))
        mode = requested_mode or self.mode
        # Explicit driving can take place while the client stays in manipulation
        # mode. Anchor the next arm session to where that drive actually ended.
        if mode != self.mode or (self.origin is None and requested_mode == "manipulation"):
            self.goal = False
            self.manip_base_x = None
            self.velocity = (0., 0.)
            self.origin = self.base()
        self.mode = mode
        if "posture" in a:
            self.set_posture(STRETCH_NAVIGATION_Q if mode == "navigation" else STRETCH_PREGRASP_Q)
        if "joint" in a:
            base_x, *arm = a["joint"]
            if self.origin is None:
                self.origin = self.base()
            self.manip_base_x = base_x
            self.goal = False
            for name, value in zip(("lift", "arm", "wrist_yaw", "wrist_pitch", "wrist_roll"), arm):
                self.set_joint(name, value)
        if "gripper" in a:
            self.set_joint("gripper", a["gripper"])
        if "head_to" in a:
            for name, value in zip(("head_pan", "head_tilt"), a["head_to"]):
                self.set_joint(name, value)
        if "xyt" in a:
            target = a["xyt"]
            self.set_goal(xyt_base_to_global(target, self.base()) if a.get("nav_relative") else target)
        if "base_velocity" in a:
            self.origin = None
            self.goal = False
            self.manip_base_x = None
            self.velocity = (a["base_velocity"]["v"], a["base_velocity"]["w"])
        self.step = a["step"]

    def manip_base_error(self, pose):
        heading = np.array([np.cos(self.origin[2]), np.sin(self.origin[2])])
        distance = self.manip_base_x - (pose[:2] - self.origin[:2]) @ heading
        yaw = self.origin[2] - pose[2]
        return distance, np.arctan2(np.sin(yaw), np.cos(yaw))

    def advance(self, steps):
        if self.manip_base_x is not None:
            # The arm IK controls a prismatic joint along the manipulation heading.
            # Turning to a navigation XY goal also sweeps the extended gripper.
            distance, yaw = self.manip_base_error(self.base())
            self.velocity = (np.clip(3 * distance, -.15, .15), np.clip(3 * yaw, -.6, .6))
        elif self.goal:
            self.controller.update_pose_feedback(self.base())
            self.velocity = self.controller.compute_control()
        self._drive_wheels(*self.velocity, steps * self.model.opt.timestep)
        self.gripper.advance(steps)
        mujoco.mj_kinematics(self.model, self.data)

    def _drive_wheels(self, speed, turn, dt):
        for name, side in (("left_wheel_vel", -1), ("right_wheel_vel", 1)):
            actuator = self.model.actuator(name)
            target = (speed + side * .3153 / 2 * turn) / .0508 * actuator.gear[0]
            self.data.actuator(name).ctrl = np.clip(target, *actuator.ctrlrange)

    def state(self):
        pose = self.base()
        q = np.zeros(11)
        dq = np.zeros(11)
        if self.mode == "manipulation" and self.origin is not None:
            heading = np.array([np.cos(self.origin[2]), np.sin(self.origin[2])])
            q[0] = (pose[:2] - self.origin[:2]) @ heading
            dof = self.model.body("base_link").dofadr[0]
            dq[0] = heading @ self.map_from_world[:2, :2] @ self.data.qvel[dof:dof + 2]
        for i, name in enumerate(JOINTS, 3):
            names = [f"joint_arm_l{j}" for j in range(4)] if name == "arm" else [
                "joint_gripper_slide" if name == "gripper" else "joint_" + name]
            q[i] = sum(self.data.joint(n).qpos[0] for n in names)
            dq[i] = sum(self.data.joint(n).qvel[0] for n in names)
        q[5] = np.interp(q[5], self.slide, FINGER)
        dq[5] *= np.ptp(FINGER) / np.ptp(self.slide)
        effort = np.zeros(11)
        # Convert slide actuator force to the effort conjugate to q[5] in radians.
        effort[5] = self.data.actuator("gripper").force[0] * np.ptp(self.slide) / np.ptp(FINGER)
        ee = self.data.body("link_grasp_center")
        at_goal = self.goal and self.controller.is_done()
        if self.manip_base_x is not None:
            distance, yaw = self.manip_base_error(pose)
            at_goal = bool(abs(distance) < .005 and abs(yaw) < .01)
        return dict(base_pose=pose, ee_pose=self.map_from_world @ transform(ee.xpos, ee.xmat),
                    joint_positions=q, joint_velocities=dq, joint_efforts=effort,
                    gripper_closing=bool(self.gripper.closing), simulation_time_s=float(self.data.time),
                    control_mode=self.mode, at_goal=at_goal,
                    is_simulation=True, is_homed=True, is_runstopped=False,
                    step=self.step, capture_started_ns=time_ns())


def render_camera(renderer, model, data, name, rotate, options, *, mapping=None, pinched=()):
    camera = data.camera(name)
    renderer.update_scene(data, camera=name, scene_option=options)
    renderer.disable_depth_rendering()
    rgb = renderer.render()
    renderer.enable_depth_rendering()
    depth = renderer.render()
    renderer.disable_depth_rendering()
    if rotate:
        # Only the static map excludes the grasped object's silhouette.
        renderer.enable_segmentation_rendering()
        ids, types = renderer.render().transpose(2, 0, 1)
        renderer.disable_segmentation_rendering()
        is_geom = types == mujoco.mjtObj.mjOBJ_GEOM
        roots = model.body_rootid[model.geom_bodyid]
        self_geom = roots == model.body("base_link").id
        # At a silhouette a multisampled depth pixel may contain the robot
        # while its segmentation ID belongs to the background.
        import cv2
        mask = np.zeros(depth.shape, np.uint8)
        kernel = np.ones((3, 3), np.uint8)
        mask[is_geom] = self_geom[ids[is_geom]]
        depth[cv2.dilate(mask, kernel) != 0] = 0
        if mapping is not None and pinched:
            mask[is_geom] = np.isin(roots[ids[is_geom]], list(pinched))
            # Match the rotated D435i depth. Keep simulator identities local.
            mapping["geometry_exclude"] = np.rot90(cv2.dilate(mask, kernel), -1).astype(bool)
    height, width = depth.shape
    focal = height / (2 * np.tan(np.deg2rad(model.camera(name).fovy[0]) / 2))
    pose = transform(camera.xpos, camera.xmat)
    pose[:3, :3] = pose[:3, :3] @ np.diag([1, -1, -1])
    if rotate:
        rgb, depth = np.rot90(rgb, -1), np.rot90(depth, -1)
        pose[:3, :3] = pose[:3, :3] @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    height, width = depth.shape
    K = np.array([[focal, 0, (width-1)/2], [0, focal, (height-1)/2], [0, 0, 1]])
    mm = np.where((depth > 0) & (depth < 10), depth * 1000, 0).astype(np.uint16)
    return compression.to_jpg(rgb), compression.to_jp2(mm, 1000), K, pose, rgb.shape


def camera_frame(robot, lock, renderer, data, options):
    with lock:
        stamp = time_ns()
        data.qpos[:] = robot.data.qpos
        pinched = robot.gripper.pinched_roots()
        state = robot.state()
    mujoco.mj_forward(robot.model, data)
    msg = {"ee/pose": state["ee_pose"], "robot/config": state["joint_positions"],
           "capture_started_ns": stamp, "wrist_rgb_capture_ns": stamp, "is_simulation": True}
    for prefix, name in (("head_cam", "d435i_camera_rgb"), ("ee_cam", "d405_rgb")):
        head = prefix == "head_cam"
        mapping = {}
        rgb, depth, K, pose, shape = render_camera(renderer, robot.model, data, name, head, options,
                                                  mapping=mapping, pinched=pinched)
        pose = robot.map_from_world @ pose
        fields = dict(color_image=rgb, depth_image=depth, color_camera_K=K, depth_camera_K=K,
                      pose=pose, image_scaling=1., depth_scaling=.001)
        msg.update({f"{prefix}/{k}": v for k, v in fields.items()})
        if head:
            # Stretch's client passes rgb_height as Camera.from_K's width argument.
            obs = dict(rgb=rgb, depth=depth, camera_K=K, camera_pose=pose,
                       rgb_height=shape[1], rgb_width=shape[0], gps=state["base_pose"][:2],
                       compass=state["base_pose"][2:], joint=state["joint_positions"],
                       ee_pose=state["ee_pose"], step=state["step"], at_goal=state["at_goal"],
                       control_mode=state["control_mode"], capture_started_ns=stamp,
                       is_simulation=True, lidar_points=None, lidar_timestamp=None, **mapping)
    return obs, msg


def cameras(robot, context, lock, stop, preview=None):
    model = robot.model
    data = mujoco.MjData(model)
    options = mujoco.MjvOption()
    options.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False
    with ExitStack() as stack:
        obs = socket(stack, context, zmq.PUB, OBS)
        servo = socket(stack, context, zmq.PUB, SERVO)
        failures = 0
        while not stop.is_set():
            try:
                with mujoco.Renderer(model, height=240, width=424) as renderer:
                    while not stop.is_set():
                        # Publish only complete pairs. Recovery never resends an action.
                        head, wrist = camera_frame(robot, lock, renderer, data, options)
                        obs.send_pyobj(head)
                        servo.send_pyobj(wrist)
                        if preview is not None:
                            preview(head, wrist)
                        if failures:
                            print("[camera] Head and wrist streams recovered", flush=True)
                        failures = 0
                        stop.wait(.02)
            except Exception:
                failures += 1
                if failures >= 3:
                    raise
                traceback.print_exc()
                print(f"[camera] Dropped frame; restarting renderer ({failures}/2)", flush=True)
                stop.wait(.2)
