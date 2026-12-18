import unittest

import mujoco
import numpy as np

from harness_sim.bridge import JOINTS
from stretch_benchmark.robot import BenchmarkRobot
from stretch_benchmark.world import build, catalogue


class BenchmarkMotionTest(unittest.TestCase):
    def test_jog_release_brakes_without_reversing_or_resetting_other_joints(self):
        model = mujoco.MjModel.from_xml_string(build(catalogue()["R01"]))
        robot = BenchmarkRobot(model)
        tick = round(.02 / model.opt.timestep)
        for step, (name, direction) in enumerate((
                ("lift", 1), ("lift", -1), ("arm", 1), ("arm", -1),
                ("wrist_yaw", 1), ("wrist_yaw", -1), ("wrist_pitch", 1),
                ("wrist_pitch", -1), ("wrist_roll", 1), ("wrist_roll", -1)), 1):
            with self.subTest(name=name, direction=direction):
                index = robot.joint_ids.index(model.actuator(name).id)
                start = float(robot.data.actuator(name).ctrl[0])
                robot.set_joint(name, start + direction * (.12 if name in ("lift", "arm") else .5))
                robot.advance(20 * tick)
                before = robot.data.ctrl[robot.joint_ids].copy()
                goals = robot.joint_goals.copy()
                robot.action({"step": step, "stop_joints": [name]})
                other = np.arange(len(goals)) != index
                np.testing.assert_array_equal(robot.joint_goals[other], goals[other])
                previous = before[index]
                state_index = JOINTS.index(name) + 3
                measured = [robot.state()["joint_positions"][state_index]]
                for _ in range(75):
                    robot.advance(tick)
                    current = float(robot.data.actuator(name).ctrl[0])
                    self.assertGreaterEqual(direction * (current - previous), -1e-10)
                    previous = current
                    measured.append(robot.state()["joint_positions"][state_index])
                self.assertAlmostEqual(current, robot.joint_goals[index], places=8)
                self.assertEqual(robot.joint_speeds[index], 0.)
                motion = direction * np.array(measured)
                tolerance = .002 if name in ("lift", "arm") else np.deg2rad(.5)
                self.assertLess(np.max(np.maximum.accumulate(motion) - motion), tolerance)
                # Repeated stop messages must not move the hold target.
                robot.action({"step": step, "stop_joints": [name]})
                self.assertAlmostEqual(current, robot.joint_goals[index], places=8)

    def test_lowering_after_base_turn_preserves_new_heading(self):
        model = mujoco.MjModel.from_xml_string(build(catalogue()["R03"]))
        robot = BenchmarkRobot(model)
        tick = round(.02 / model.opt.timestep)
        robot.action({"step": 1, "control_mode": "manipulation"})
        goal = robot.base() + [0., 0., 2.27]
        robot.action({"step": 2, "xyt": goal})
        robot.advance(650 * tick)
        start = robot.state()
        self.assertLess(abs(start["base_pose"][2] - goal[2]), .05)
        robot.action({"step": 3, "control_mode": "manipulation"})
        q = robot.state()["joint_positions"]
        robot.action({"step": 4, "joint": [q[0], q[3] - .16, q[4], q[8], q[7], q[6]]})
        robot.advance(300 * tick)
        end = robot.state()
        self.assertLess(abs(end["base_pose"][2] - start["base_pose"][2]), .02)
        displacement = end["ee_pose"][:3, 3] - start["ee_pose"][:3, 3]
        self.assertLess(np.linalg.norm(displacement[:2]), .015)
        self.assertAlmostEqual(displacement[2], -.16, delta=.015)

        robot.action({"step": 5, "base_velocity": {"v": .08, "w": .2}})
        robot.advance(100 * tick)
        robot.action({"step": 6, "base_velocity": {"v": 0., "w": 0.}})
        robot.advance(20 * tick)
        self.assertEqual(robot.state()["joint_positions"][0], 0.)
        start = robot.base()
        robot.action({"step": 7, "joint": [.06, q[3], q[4], q[8], q[7], q[6]]})
        robot.advance(200 * tick)
        end = robot.base()
        forward = np.array([np.cos(start[2]), np.sin(start[2])])
        self.assertAlmostEqual((end[:2] - start[:2]) @ forward, .06, delta=.01)
        robot.action({"step": 8, "control_mode": "manipulation"})
        self.assertAlmostEqual(robot.state()["joint_positions"][0], .06, delta=.01)

    def test_retarget_reverses_smoothly_and_explicit_stop_clears_wheels(self):
        model = mujoco.MjModel.from_xml_string(build(catalogue()["R01"]))
        robot = BenchmarkRobot(model)
        tick = round(.02 / model.opt.timestep)
        dt = tick * model.opt.timestep
        arm = robot.data.actuator("arm").ctrl
        robot.set_joint("arm", .20)
        robot.advance(10 * tick)
        self.assertTrue(0 < arm[0] < .20)
        previous = arm[0]
        robot.set_joint("arm", 0.)
        self.assertEqual(arm[0], previous)
        robot.advance(tick)
        self.assertGreater(arm[0], previous)  # Brake before changing direction.
        for _ in range(80):
            previous = arm[0]
            robot.advance(tick)
            self.assertLessEqual(abs(arm[0] - previous), .14 * dt + 1e-10)
        self.assertAlmostEqual(arm[0], 0., places=5)

        robot.action({"step": 1, "base_velocity": {"v": .5, "w": 0.}})
        robot.advance(tick)
        self.assertTrue(0 < robot.base_command[0] <= .12 * dt + 1e-10)
        robot.action({"step": 2, "base_velocity": {"v": 0., "w": 0.}})
        robot.advance(tick)
        np.testing.assert_array_equal(robot.base_command, [0., 0.])
