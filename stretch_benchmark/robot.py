"""Motion profiles for Stretch in the benchmark physics loop."""

from math import atan2, cos, hypot, pi, sin, sqrt

import numpy as np

from harness_sim.bridge import KitchenRobot
from .drive import BASE_ACCELERATION, BASE_XY_TOLERANCE_M, FINAL_TURN_DISTANCE_M, Follower


# (maximum velocity, maximum acceleration), m/s and m/s² for lift/arm,
# rad/s and rad/s² for the rotary joints. Lift/arm use the SE3 default profile.
JOINT_PROFILES = {
    "lift": (.11, .20), "arm": (.14, .14),
    "wrist_yaw": (1.0, 2.0), "wrist_pitch": (.8, 1.6), "wrist_roll": (1.0, 2.0),
    "head_pan": (1.2, 2.4), "head_tilt": (1.2, 2.4),
}


def wrap_angle(angle):
    return atan2(sin(angle), cos(angle))


class BaseController:
    """Differential drive with a latched direction and separate final turn."""
    follower = None
    speed_limit = .10

    def update_pose_feedback(self, pose):
        self.pose = pose

    def update_goal(self, goal):
        self.speed_limit = .10
        self.follower = None
        self.target = goal
        self.aligning = None
        self.done = False
        self.direction = None

    def is_done(self):
        return self.done

    def compute_control(self):
        if self.follower is not None:
            if self.done:
                return 0., 0.
            command = self.follower.control(self.pose, self.speed_limit)
            if command is not None:
                return command
            if self.follower.relaxed_stop:
                self.done = True
                return 0., 0.
            self.follower = None
            self.aligning = True
        dx, dy, yaw = self.target - self.pose
        distance = hypot(dx, dy)
        # Accept a new heading anywhere within 30 mm. Once translation is
        # needed, leave room for drift instead of switching at the boundary.
        if self.aligning is None:
            self.aligning = distance < BASE_XY_TOLERANCE_M
        elif self.aligning and distance >= BASE_XY_TOLERANCE_M:
            self.aligning = False
            self.direction = None
        elif distance < FINAL_TURN_DISTANCE_M:
            self.aligning = True
        if self.aligning:
            error = wrap_angle(yaw)
            self.done = abs(error) < (.015 if self.done else .005)
            if self.done:
                return 0., 0.
            speed = 0.
        else:
            self.done = False
            bearing = wrap_angle(atan2(dy, dx) - self.pose[2])
            if self.direction is None:
                self.direction = -1 if distance < .50 and abs(bearing) > pi / 2 else 1
            error = wrap_angle(bearing + (pi if self.direction < 0 else 0))
            # Leave braking margin for the acceleration-limited wheel drive.
            speed = self.direction * min(.10, 2 * distance, sqrt(2 * .085 * distance))
            speed *= max(0., 1 - abs(error) / .35)
        turn = min(.50, 2 * abs(error), sqrt(2 * .35 * abs(error)))
        return speed, turn if error > 0 else -turn


class BenchmarkRobot(KitchenRobot):
    def __init__(self, model):
        self.joint_goals = None  # The existing reset settles the initial posture first.
        super().__init__(model)
        self.joint_ids = [model.actuator(name).id for name in JOINT_PROFILES]
        self.joint_limits = model.actuator_ctrlrange[self.joint_ids].T
        self.joint_goals = self.data.ctrl[self.joint_ids].copy()
        self.joint_speeds = np.zeros_like(self.joint_goals)
        self.braking = np.zeros(len(self.joint_goals), dtype=bool)
        self.max_speed, self.acceleration = np.array(list(JOINT_PROFILES.values())).T
        self.base_command = np.zeros(2)
        self.controller = BaseController()
        self.route_deadline = None

    def set_joint(self, name, value):
        if self.joint_goals is None or name == "gripper":
            super().set_joint(name, value)
            return
        actuator = self.model.actuator(name)
        index = self.joint_ids.index(actuator.id)
        self.braking[index] = False
        self.joint_goals[index] = np.clip(value, *actuator.ctrlrange)

    def state(self):
        state = super().state()
        # An acknowledged setpoint can still be at the start of a slow ramp.
        error = self.joint_goals[:5] - self.data.ctrl[self.joint_ids[:5]]
        state["arm_profile_done"] = bool(np.max(abs(error)) < 1e-6 and
                                         np.max(abs(self.joint_speeds[:5])) < 1e-5)
        return state

    def action(self, action):
        if action["step"] <= self.step:
            return
        super().action(action)
        if "route" in action:
            self.controller.follower = Follower(action["route"], action["reverse"], action.get("relaxed_stop", False))
            self.controller.speed_limit = action.get("speed_m_s", .10)
            self.route_deadline = self.data.time + .8
        elif "xyt" in action or not self.goal:
            self.route_deadline = None
        elif action.get("route_heartbeat") and self.route_deadline is not None:
            self.route_deadline = self.data.time + .8
            if "speed_m_s" in action:
                self.controller.speed_limit = action["speed_m_s"]
        # Independent actuator targets preserve the active base goal and mode.
        for name, value in action.get("travel_arm", {}).items():
            if name in ("lift", "arm", "wrist_yaw", "wrist_pitch", "wrist_roll"):
                self.set_joint(name, value)
        # Stop on the physics clock, without retargeting to a delayed sensor pose.
        for name in action.get("stop_joints", []):
            if name == "base":
                self.route_deadline = None
                self.goal = False
                self.manip_base_x = None
                self.velocity = (0., 0.)
                self.base_command.fill(0)
                continue
            if name == "gripper":
                self.gripper.goal = self.gripper.requested = float(self.gripper.control[0])
                continue
            index = self.joint_ids.index(self.model.actuator(name).id)
            speed = self.joint_speeds[index]
            self.joint_goals[index] = np.clip(
                self.data.ctrl[self.joint_ids[index]] + speed * abs(speed) / (2 * self.acceleration[index]),
                self.joint_limits[0, index], self.joint_limits[1, index])
            self.braking[index] = True

    def advance(self, steps, observer=None):
        # Live retargets start from the running position and velocity. The
        # physics integrator and contact-aware gripper retain their normal clock.
        period = max(1, round(.01 / self.model.opt.timestep))
        while steps > 0:
            n = min(steps, 1 if observer is not None else period)
            dt = n * self.model.opt.timestep
            position = self.data.ctrl[self.joint_ids]
            error = self.joint_goals - position
            dv = self.acceleration * dt
            braking_speed = np.sqrt((dv / 2)**2 + 2 * self.acceleration * abs(error)) - dv / 2
            # A final fractional step must not overshoot and keep reversing
            # around the goal while the continuous braking law decays.
            limit = np.minimum(self.max_speed, braking_speed)
            desired = np.clip(error / dt, -limit, limit)
            previous_speed = self.joint_speeds.copy()
            self.joint_speeds += np.clip(desired - self.joint_speeds, -dv, dv)
            command = position + self.joint_speeds * dt
            # A jog release decelerates in its current direction, then holds.
            mask = self.braking
            speed = previous_speed[mask]
            stop_dt = np.minimum(dt, abs(speed) / self.acceleration[mask])
            self.joint_speeds[mask] = np.sign(speed) * np.maximum(0, abs(speed) - dv[mask])
            command[mask] = position[mask] + (speed + self.joint_speeds[mask]) * stop_dt / 2
            bounded = np.clip(command, *self.joint_limits)
            self.joint_speeds[bounded != command] = 0
            self.data.ctrl[self.joint_ids] = bounded
            super().advance(n)
            if observer is not None:
                observer(self.data)
            steps -= n

    def _drive_wheels(self, speed, turn, dt):
        if self.route_deadline is not None and self.data.time > self.route_deadline:
            self.route_deadline = None
            self.goal = False
            speed = turn = 0.
            self.velocity = (speed, turn)
        # Honour an explicit stop (including a mode switch) immediately.
        if not self.goal and self.manip_base_x is None and speed == turn == 0:
            self.base_command.fill(0)
        limit = np.clip(self.controller.speed_limit, .02, .10) if self.route_deadline is not None else .10
        desired = np.clip([speed, turn], [-limit, -.50], [limit, .50])
        dv = BASE_ACCELERATION * dt
        self.base_command += np.clip(desired - self.base_command, -dv, dv)
        super()._drive_wheels(*self.base_command, dt)
