import unittest
from unittest.mock import ANY, Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation
from jsonschema import validate

from stretch3_harness.prompts import TOOLS

from stretch3_harness.graspgenx import closing_reference, pick


class GraspGenXTest(unittest.TestCase):
    def test_width_reference_uses_pad_region_in_body_frame(self):
        body = np.eye(4)
        body[:3, :3] = Rotation.from_euler("zy", [1.2, .6]).as_matrix()
        body[:3, 3] = [.2, -.5, .7]
        for width, expected in ((.0638895118848, .5), (.103272168682, .75), (.18, None)):
            with self.subTest(width=width):
                local = [[x, y, .237] for x in (-width/2, width/2) for y in (-.01, 0., .01)]
                local.extend([[-.2, .06, .24], [.2, 0., .30]])
                points = np.array(local) @ body[:3, :3].T + body[:3, 3]
                ref = closing_reference(points, body)
                self.assertAlmostEqual(ref["estimated_contact_width_m"], width)
                if expected is None:
                    self.assertIsNone(ref["recommended_open_fraction"])
                else:
                    self.assertAlmostEqual(ref["recommended_open_fraction"], expected)
                self.assertIsNone(closing_reference(points[:3], body)["recommended_open_fraction"])

    def test_insufficient_points_send_no_commands(self):
        robot, maps = Mock(), Mock()
        maps.call.return_value = {"status": "insufficient_target_points", "point_count": 0}
        result = pick(robot, maps, "cup_1")
        maps.call.assert_called_once_with("graspgenx_plan", name="cup_1", after_ns=ANY)
        self.assertEqual(result["status"], "insufficient_target_points")
        self.assertEqual(result["proposed_actions"], [])
        robot.move_gripper.assert_not_called()
        robot.set_gripper.assert_not_called()

    def test_preview_converts_sg3_frame_and_sends_no_commands(self):
        robot, maps = Mock(), Mock()
        body = np.eye(4)
        body[:3, :3] = Rotation.from_euler("x", -90, degrees=True).as_matrix()
        body[:3, 3] = [.1, -.5, .8]
        center = np.eye(4)
        center[2, 3] = .23
        robot.grasp_pose_map.return_value = (np.zeros(3), Rotation.identity())
        maps.call.return_value = {"poses": [body.tolist()], "scores": [.8]}
        with patch("stretch3_harness.graspgenx.body_to_grasp_center", return_value=center):
            result = pick(robot, maps, "cup_1", preview=True)
        self.assertEqual(result["status"], "preview")
        steps = result["waypoints_map"]
        np.testing.assert_allclose(steps["pregrasp"][:3], [.1, -.34, .8])
        np.testing.assert_allclose(steps["approach"][:3], [.1, -.27, .8])
        self.assertEqual(list(steps), ["raise_for_entry", "align_above", "pregrasp", "approach"])
        np.testing.assert_allclose(steps["raise_for_entry"][:3], [0., 0., .9])
        np.testing.assert_allclose(steps["align_above"][:3], [.1, -.34, .9])
        self.assertEqual(robot._grasp_joint_target.call_count, len(steps))
        robot.move_gripper.assert_not_called()
        robot.set_gripper.assert_not_called()

    def test_multiple_reachable_seeds_keep_the_best_approach(self):
        robot, maps = Mock(), Mock()
        center = np.eye(4)
        center[2, 3] = .23
        poses = np.repeat(np.eye(4)[None], 3, axis=0)
        poses[:, 0, 3] = [.1, .2, .3]
        maps.call.return_value = dict(poses=poses.tolist(), scores=[1., .8, .7])
        robot.grasp_pose_map.return_value = (np.zeros(3), Rotation.identity())
        with patch("stretch3_harness.graspgenx.body_to_grasp_center", return_value=center):
            result = pick(robot, maps, "cup", candidate_limit=2)
        self.assertEqual(len(result["alternatives"]), 1)
        self.assertAlmostEqual(result["alternatives"][0]["waypoints_map"]["approach"][0], .2)
        self.assertAlmostEqual(result["proposed_actions"][-1]["arguments"]["waypoints"][0]["x"], .1)

    def test_pick_returns_ordered_executable_proposal_without_motion(self):
        robot, maps = Mock(), Mock()
        center = np.eye(4)
        center[2, 3] = .23
        points = [[x, y, .235] for x in (-.04, .04) for y in (-.01, 0., .01)]
        maps.call.return_value = {"poses": [np.eye(4).tolist()], "scores": [.8], "target_xyz_map": points}
        robot.grasp_pose_map.return_value = (np.array([0., 0., .30]), Rotation.identity())
        with patch("stretch3_harness.graspgenx.body_to_grasp_center", return_value=center):
            result = pick(robot, maps, "cup")
        self.assertEqual(result["status"], "plan_ready")
        actions = result["proposed_actions"]
        self.assertEqual([a["stage"] for a in actions], ["open", "pregrasp", "approach"])
        self.assertEqual(actions[0], {"stage": "open", "name": "move_gripper", "arguments": {"waypoints": [{"open_fraction": 1.}]}})
        for action in actions:
            validate(action["arguments"], TOOLS[action["name"]]["schema"])
        for action in actions[1:]:
            self.assertEqual(action["name"], "move_gripper")
            waypoint, = action["arguments"]["waypoints"]
            self.assertEqual([waypoint[k] for k in ("x", "y", "z", "roll", "pitch", "yaw")],
                             result["waypoints_map"][action["stage"]])
        self.assertEqual(result["start_pose_map"]["z"], .30)
        self.assertAlmostEqual(result["estimated_contact_width_m"], .08)
        robot.set_gripper.assert_not_called()
        robot.move_gripper.assert_not_called()
        self.assertNotIn("target_xyz_map", result)
