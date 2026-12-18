"""Sensor-only grasp hypothesis, semantic lifecycle and virtual load motion."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from stretch3_harness.carry import candidate
from stretch3_harness.robot import Robot
from stretch3_harness.controller import Controller
from stretch3_harness.gpu import MapService
from stretch3_harness.mapping import WorldMap
from stretch_benchmark.blender_workspace import Workspace
from text_dynamem.labels import TextPointCloud


class CarryTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root / "pointclouds.npz"
        self.pose = dict(x=0., y=0., z=1., roll=0., pitch=0., yaw=0.)
        self.K = np.array([[180., 0, 48], [0, 180., 48], [0, 0, 1]])
        self.world = w = WorldMap.__new__(WorldMap)
        w.output_dir, w.semantic_count = self.root, 1
        w.wrist_origins, w.object_prompts = {}, {}
        w.geometry_points = lambda: (np.array([[0, .24, 1.]]), np.zeros((1, 3), np.uint8))
        w.semantic = TextPointCloud(.002)
        pts = np.array([[x / 180, y / 180, 1.] for x in range(-4, 5) for y in range(-4, 5)])
        rgb = np.tile([242, 179, 28], (len(pts), 1)).astype(np.uint8)
        w.semantic.add(pts, rgb, np.array(["cup"] * len(pts)), np.ones(len(pts)), 1)
        w.semantic.update_centers()
        self.s = MapService(None, w, None, 1)
        self.s.held_name = "cup"
        self.s.grip_change(self.pose, .55, .15, .1)
        self.track = w.carry

    def observe(self, pose, actual=None, background=1.8):
        rgb = np.zeros((96, 96, 3), np.uint8)
        depth = np.full((96, 96), background, dtype=float)
        if actual:
            pts = self.track.predict(actual)
            uv = pts @ self.K.T
            x, y = np.rint(uv[:, :2] / uv[:, 2:]).astype(int).T
            rgb[y, x], depth[y, x] = self.track.colors, pts[:, 2]
        frame = SimpleNamespace(rgb=rgb, depth=depth, camera_K=self.K, camera_pose=np.eye(4))
        state = {"gripper_pose_map": pose}
        self.s.update_carry(state, {"head": frame})
        return state["grasp_tracking"]

    def test_transient_publication_failure_keeps_complete_snapshot(self):
        replace = Path.replace
        attempts = []
        def flaky(path, destination):
            attempts.append(path)
            if len(attempts) == 1:
                raise FileNotFoundError()
            return replace(path, destination)
        with patch.object(Path, "replace", flaky):
            self.world.save()
        self.assertEqual(len(attempts), 2)
        with np.load(self.file) as snapshot:
            self.assertEqual(set(snapshot["semantic_labels"]), {"cup"})

    def test_lift_transport_rotation_and_release(self):
        self.assertIsNone(self.s.held_name)
        self.assertEqual(self.observe(self.pose, self.pose)["status"], "candidate")
        lift = dict(self.pose, z=1.06)
        status = self.observe(lift, lift)
        self.assertEqual(status["status"], "moving_with_gripper")
        with self.assertRaises(ValueError):
            self.world.delete_object("cup")
        with self.assertRaises(ValueError):
            self.s.dispatch("observe3d", dict(name="cup", hold=True))
        move = dict(lift, x=.11, yaw=np.pi/2)
        self.assertEqual(self.observe(move, move)["status"], "retained_likely")
        np.testing.assert_allclose(self.world.semantic.points, self.track.predict(move), atol=1e-6)
        self.assertEqual(self.world.query_object("cup")["center_source"], "gripper_prediction")
        with np.load(self.file, allow_pickle=False) as data:
            np.testing.assert_allclose(data["carried_local"], self.track.local)
            self.assertEqual(str(data["carried_name"]), "cup")
        self.s.grip_change(move, .15, .18, .19)
        self.assertIsNotNone(self.world.carry)
        self.s.grip_change(move, .18, .38, .4)
        self.assertIsNone(self.world.carry)
        self.assertIn("cup", self.world.semantic.centers)
        self.assertEqual(self.world.query_object("cup")["center_source"], "last_grasp_estimate_reobserve")
        self.assertEqual(self.observe(self.pose)["status"], "opened_recheck_support")
        with np.load(self.file) as data:
            self.assertEqual(str(data["carried_name"]), "")
        self.assertTrue(self.world.delete_object("cup")["deleted"])

    def test_transport_and_other_scans_keep_local_point_correspondence(self):
        lift = dict(self.pose, z=1.06)
        self.observe(lift, lift)
        pose = dict(lift, x=.1, yaw=1.1)
        self.s.state_builder = Mock()
        self.s.state_builder.build.return_value = dict(gripper_pose_map=pose)
        self.s.receiver = Mock()
        self.s.receiver.capture.return_value = (None, None, {})
        self.world.update_geometry = Mock()
        self.s.update_geometry()
        self.assertEqual(self.track.report["status"], "moving_with_gripper")

        def scan(name):
            self.world._fuse_surfaces([np.array([], dtype=int)], [
                (np.array([[.8, .1, 1.]]), np.zeros((1, 3), np.uint8), np.array([name]), np.ones(1))])

        scan("shelf")
        cloud = self.world.semantic
        np.testing.assert_allclose(cloud.points[cloud.labels == "cup"], self.track.predict(pose))
        self.assertEqual(self.observe(pose, pose)["status"], "retained_likely")
        self.s.grip_change(pose, .15, .4, .4)
        scan("cup")
        self.assertNotIn("center_source", self.world.query_object("cup"))
        np.testing.assert_allclose(self.world.semantic.centers["cup"], [.8, .1, 1.])

    def test_stationary_object_and_missing_depth(self):
        move = dict(self.pose, x=.12)
        self.assertEqual(self.observe(move, background=0)["status"], "uncertain")
        self.assertEqual(self.observe(move, self.pose)["status"], "stationary_likely")
        self.assertIsNone(self.world.carry)
        np.testing.assert_allclose(self.world.semantic.points, self.track.initial)
        self.assertIsNone(candidate(self.world.semantic, dict(move, x=1), .2))

    def test_disconnected_depth_leak_is_not_carried(self):
        cloud = self.world.semantic
        cloud.add(np.array([[.35, .2, .97]]), np.zeros((1, 3), np.uint8),
                  np.array(["cup"]), np.ones(1), 2)
        self.track = self.world.carry = candidate(cloud, self.pose, .15)
        self.assertEqual(len(cloud.points), 82)
        self.assertEqual(len(self.track.local), 81)
        move = dict(self.pose, x=.16)
        self.assertEqual(self.observe(move, move)["status"], "moving_with_gripper")
        np.testing.assert_allclose(cloud.points, self.track.predict(move))
        self.assertLess(np.ptp(cloud.points[:, 0]), .05)

    def test_occlusion_does_not_confirm_or_drop(self):
        lift = dict(self.pose, z=1.06)
        self.observe(lift, lift)
        state = self.observe(lift, background=.25)
        self.assertEqual(state["status"], "uncertain")
        self.assertTrue(state["attached"])
        self.assertEqual(self.observe(lift)["status"], "uncertain")
        self.assertEqual(self.observe(lift)["status"], "lost")
        self.assertIsNone(self.world.carry)
        self.assertEqual(self.world.query_object("cup")["center_source"], "last_grasp_estimate_reobserve")

    def test_controller_uses_measured_opening_despite_short_close(self):
        robot, maps = Robot.__new__(Robot), Mock()
        robot.model = SimpleNamespace(GRIPPER_CLOSED=-.3, GRIPPER_OPEN=.6)
        robot.client = Mock()
        robot.client.get_joint_positions.side_effect = [[.5]*11, [.16]*11]
        robot.grasp_pose_map = Mock(return_value=(np.array([0, 0, 1]), Rotation.identity()))
        robot.set_gripper = Mock(return_value=dict(target_reached=False))
        robot._grasp_joint_target = Mock(return_value=(1, None))
        robot._execute_gripper_target = Mock()
        robot._execute_gripper_target.side_effect = lambda *a: maps.call.assert_called_once()
        result = Controller(robot, maps, track_carry=True).execute(
            "move_gripper", dict(waypoints=[dict(open_fraction=.4), dict(x=.01)]))
        self.assertTrue(result["text"]["target_reached"])
        self.assertTrue(result["text"]["opening_changes"][0]["closing_stopped_short"])
        robot.set_gripper.assert_called_once_with(.4)
        robot._grasp_joint_target.assert_called_once()
        self.assertAlmostEqual(result["text"]["measured_gripper_rad"], .16)
        self.assertAlmostEqual(result["text"]["measured_open_fraction"], .46/.9)
        self.assertEqual(maps.call.call_args.args[0], "grip_change")
        self.assertEqual(maps.call.call_args.kwargs["end"], .16)

    def test_blender_previews_carry_without_duplicate_static_target(self):
        lift = dict(self.pose, z=1.06)
        self.observe(lift, lift)
        robot = Mock()
        robot._grasp_joint_target.return_value = ([0.], None)
        robot.client.get_joint_positions.return_value = [0.]
        state = dict(gripper_pose_map=lift, joint_angles=dict(gripper_rad=.15), base_pose=[0,0,0])
        meshes = {"body": (np.zeros((3, 3)), np.array([[0, 1, 2]]))}
        with patch("stretch_benchmark.blender_workspace.body_to_grasp_center"), \
                patch("stretch_benchmark.blender_workspace.hand", return_value=(meshes, {})), \
                patch.object(Workspace, "check_start"), \
                patch("stretch_benchmark.blender_workspace.render", return_value=b"image") as render:
            w = Workspace(None, self.root, self.file, state, robot, Mock(), "cup")
            goal = dict(lift, y=.1, yaw=1.5)
            info, _ = w.preview("a", dict(tool="move_gripper", arguments=dict(waypoints=[goal])))
            arrays = render.call_args.args[2]
            self.assertEqual(len(arrays["target"]) + len(arrays["other"]), 0)
            np.testing.assert_allclose(arrays["load"], self.track.predict(goal))
            self.assertEqual(info["carried"]["name"], "cup")
            self.assertAlmostEqual(info["carried"]["bottom_z_m"], 1.06)
            self.assertGreater(info["carried"]["sampled_min_scene_gap_m"], 0)
