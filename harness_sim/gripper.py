"""Stretch finger commands on the MuJoCo simulation clock."""

import mujoco
import numpy as np
from stretch.motion.constants import GRIPPER_CLOSE_RATE_RAD_S


FINGER = (-0.376, 0.56)
TARGET_PAD_FORCE_N = 1.0
MAX_HOLD_TRAVEL_M = 0.006  # additional slide travel beyond the requested position


class SimGripper:
    def __init__(self, model, data):
        self.model, self.data = model, data
        self.slide = model.actuator("gripper").ctrlrange
        self.control = data.actuator("gripper").ctrl
        self.goal = float(self.control[0])
        self.requested = self.goal
        self.hold_enabled = False
        self.pads = [model.body(name).id for name in ("rubber_tip_left", "rubber_tip_right")]
        self.fingers = [(pad, model.body("link_gripper_finger_" + side).id)
                        for pad, side in zip(self.pads, ("left", "right"))]
        # Tune the rubber contact patches and their compliant mounts on both fingers.
        for pad in self.pads:
            body = model.body(pad)
            for geom in range(body.geomadr[0], body.geomadr[0] + body.geomnum[0]):
                if model.geom_contype[geom] or model.geom_conaffinity[geom]:
                    model.geom_friction[geom] = (3.0, 0.03, 0.12)  # slide, spin, roll
                    model.geom_solref[geom] = (0.022, 1.0)  # contact time constant (s), damping ratio
            joints = slice(body.jntadr[0], body.jntadr[0] + body.jntnum[0])
            model.jnt_stiffness[joints] = 0.9  # N·m/rad for the two rubber-tip hinges
        self.robot_root = model.body("base_link").id
        self.feedback_steps = max(1, round(0.02 / model.opt.timestep))
        self.step_size = GRIPPER_CLOSE_RATE_RAD_S * np.ptp(self.slide) / np.ptp(FINGER) * model.opt.timestep

    def command(self, finger_angle):
        target = float(np.interp(finger_angle, FINGER, self.slide))
        if target > self.requested:
            self.hold_enabled = False
            self.goal = target
        elif target < self.requested:
            self.hold_enabled = True
            self.goal = min(target, self.goal)
        self.requested = target
        measured = self.data.joint("joint_gripper_slide").qpos[0]
        self.control[0] = max(self.goal, min(self.control[0], measured))

    @property
    def closing(self):
        return self.control[0] > self.goal

    def pinched_roots(self):
        """Free bodies touching both opposing fingers in this physics frame."""
        model = self.model
        contacts = self.data.contact
        bodies = model.geom_bodyid[contacts.geom[contacts.dist <= 0]]
        sides = []
        for finger in self.fingers:
            rows, cols = np.nonzero(np.isin(bodies, finger))
            roots = model.body_rootid[bodies[rows, 1 - cols]]
            sides.append(set(roots) - {0, self.robot_root})
        return {root for root in sides[0] & sides[1]
                if model.body_jntnum[root] and
                model.jnt_type[model.body_jntadr[root]] == mujoco.mjtJoint.mjJNT_FREE}

    def _grasp_force(self):
        """Weaker pad's normal force on a common movable body, or zero."""
        bodies = self.model.geom_bodyid[self.data.contact.geom]
        forces = {}
        for side, pad in enumerate(self.pads):
            rows, cols = np.nonzero(bodies == pad)
            for row, col in zip(rows, cols):
                other = bodies[row, 1 - col]
                body = self.model.body_weldid[other]
                if body == 0 or self.model.body_rootid[other] == self.robot_root:
                    continue
                wrench = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, int(row), wrench)
                pair = forces.setdefault(body, [0.0, 0.0])
                pair[side] += wrench[0]
        return max((min(pair) for pair in forces.values()), default=0.0)

    def _step_position_servo(self, steps):
        while steps and self.closing:
            self.control[0] = max(self.goal, self.control[0] - self.step_size)
            mujoco.mj_step(self.model, self.data)
            steps -= 1
        if steps:
            mujoco.mj_step(self.model, self.data, nstep=steps)

    def advance(self, steps):
        limit = max(self.slide[0], self.requested - MAX_HOLD_TRAVEL_M)
        while steps and self.hold_enabled and self.goal > limit:
            n = min(steps, self.feedback_steps)
            if not self.closing:
                force = self._grasp_force()
                if 0 < force < TARGET_PAD_FORCE_N:
                    correction = self.step_size * n * (1 - force / TARGET_PAD_FORCE_N)
                    self.goal = max(limit, self.goal - correction)
            self._step_position_servo(n)
            steps -= n
        self._step_position_servo(steps)
