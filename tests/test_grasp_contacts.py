"""Offline tests for planning approach and closure in the same preview."""
import unittest
from unittest.mock import Mock, patch
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from stretch_benchmark.blender_workspace import Workspace, frame
from stretch_benchmark.grasp_contacts import contact_fit, round_section


def pads_at(opening):
    # Two flat pads that also retract in X as the fingers close.
    half = np.array([.02, .02, .01])
    rot = Rotation.from_euler("x", np.pi / 2).as_matrix()
    return {side: (frame([.04 * (opening - .6), sign * .1 * opening, 0], rot), half)
            for side, sign in (("left", 1), ("right", -1))}


def arc():
    angles = np.linspace(np.pi / 2, 3 * np.pi / 2, 80)
    return np.c_[.034 * np.cos(angles) + .022, .034 * np.sin(angles), np.zeros_like(angles)]


class ContactTest(unittest.TestCase):
    def test_partial_wall_and_rotated_hand_predict_shallow_closure(self):
        tf = frame([1.14, -.82, .86], Rotation.from_euler("z", .7).as_matrix())
        points = arc() @ tf[:3, :3].T + tf[:3, 3]
        info = contact_fit(points, tf, pads_at(.92), pads_at)
        self.assertEqual(info["alignment"], "near_center")
        self.assertEqual(info["fixed_pose_first_touch"]["alignment"], "shallow")
        hint = info["contact_hint"]
        adjusted = tf.copy()
        adjusted[:3, 3] = hint["xyz_m"]
        fit = contact_fit(points, adjusted, pads_at(hint["open_fraction"]), pads_at)
        self.assertEqual(fit["alignment"], "near_center")
        np.testing.assert_allclose(fit["signed_gaps_m"], 0, atol=.0003)
        self.assertGreater(fit["contact_span_ratio"], .99)
        self.assertGreater(fit["pad_edge_margin_m"], .01)
        self.assertAlmostEqual(hint["open_fraction"], .44, delta=.002)

    def test_uncertain_or_non_round_geometry(self):
        self.assertIsNone(round_section(arc()[:20], 0))
        self.assertIsNone(round_section(arc(), .2))
        flat = arc()
        flat[:, 0] = 0
        self.assertIsNone(round_section(flat, 0))
        self.assertIsNone(contact_fit(arc(), np.eye(4), {}, pads_at))
        fit = contact_fit(arc() * 3, np.eye(4), pads_at(.92), pads_at)
        self.assertEqual(fit["alignment"], "outside_opening_range")
        self.assertNotIn("contact_hint", fit)

    def test_batch_compares_pinches_before_lift_and_preserves_prefix(self):
        robot = Mock()
        robot.model.GRIPPER_CLOSED, robot.model.GRIPPER_OPEN = 0., 1.
        robot.client.get_joint_positions.return_value = [0.]
        robot._grasp_joint_target.return_value = [0.], None
        state = dict(gripper_pose_map=dict(x=0., y=0., z=0., roll=0., pitch=0., yaw=0.),
                     joint_angles=dict(gripper_rad=.92), base_pose=[0., 0., 0.])
        cloud = dict(semantic_labels=np.full(len(arc()), "cup"), semantic_points=arc(),
                     semantic_rgb=np.zeros_like(arc()), geometry_points=np.empty((0, 3)),
                     geometry_rgb=np.empty((0, 3)), used_names=["cup"], semantic_voxel_sizes_m=[.005])
        meshes = dict(palm=(np.zeros((3, 3)), np.array([[0, 1, 2]])))
        def move(*steps):
            return dict(tool="move_gripper", arguments=dict(waypoints=list(steps)))

        with TemporaryDirectory() as tmp, patch("stretch_benchmark.blender_workspace.body_to_grasp_center"), \
                patch("stretch_benchmark.blender_workspace.hand", side_effect=lambda m, t, f: (meshes, pads_at(f))), \
                patch.object(Workspace, "check_start"), patch.object(Workspace, "draw", return_value=b"view"):
            w = Workspace(None, Path(tmp), cloud, state, robot, Mock(), "cup")
            hint = w.current()[0]["contact_fit"]["contact_hint"]
            good = move(dict(x=hint["xyz_m"][0]), dict(open_fraction=hint["open_fraction"]), dict(z=.08))
            bad = move(dict(x=.001), dict(open_fraction=.39), dict(z=.08))
            reports, rendered = w.batch("pick", [move(dict(x=.002)), bad, good])
            self.assertEqual(set(rendered), {"pick_1", "pick_3"})
            self.assertEqual(reports[1]["contact_fit"]["alignment"], "shallow")
            self.assertLess(reports[2]["ranking_cost"], reports[1]["ranking_cost"])
            self.assertEqual(reports[2]["contact_fit"]["waypoint"], 2)
            self.assertEqual(reports[2]["action"], good)
            self.assertEqual(reports[2]["end_pose"]["z"], .08)
