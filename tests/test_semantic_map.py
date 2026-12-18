import base64
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image

from stretch3_harness.controller import Controller
from stretch3_harness.gpu import MapService
from stretch3_harness.mapping import WorldMap
from stretch3_harness.prompts import TOOLS
from stretch3_harness.rendering import CameraPanorama
from stretch3_harness.surface_observation import surface_continuity, wrist_view_novelty_deg
from stretch.mapping.grid.grid import GridParams
from text_dynamem.labels import TextPointCloud


class SemanticMapTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        world = WorldMap.__new__(WorldMap)
        world.output_dir = Path(directory.name)
        world.geometry = SimpleNamespace(min_depth=0.1, max_depth=2.5, voxel_resolution=.04, voxel_pcd=Mock())
        world.geometry.voxel_pcd.get_pointcloud.return_value = (None, None, None, None)
        world.semantic = TextPointCloud(voxel_size=0.04)
        world.semantic_count = 0
        world.wrist_origins = {}
        world.object_prompts = {}
        world.device_type = "cpu"
        world.processor = Mock(confidence_threshold=0.5)
        self.world = world
        self.obs = SimpleNamespace(rgb=np.zeros((32, 48, 3), dtype=np.uint8),
                                   depth=np.ones((32, 48), dtype=np.float32),
                                   camera_K=np.array([[40., 0, 24], [0, 40., 16], [0, 0, 1]]),
                                   camera_pose=np.eye(4))
        self.service = MapService(None, world, None, 1)
        self.service.round_frames = {"head": self.obs}
        # The naming and voxel tests below specify masks directly on a pinhole grid.
        def identity_views(frames):
            views = {}
            for cam, obs in frames.items():
                rgb = world._camera_view(obs, cam)[0]
                h, w = rgb.shape[:2]
                pixels = np.arange(h*w).reshape(h, w)
                views[cam] = CameraPanorama(rgb, pixels, np.ones((h, w), bool),
                                           np.arange(w), np.broadcast_to(np.arange(h)[:, None], (h, w)),
                                           np.ones((h, w), bool))
            return views
        self.world.camera_panoramas = identity_views
        self.service.round_panoramas = identity_views(self.service.round_frames)
        self.left = np.zeros(self.obs.depth.shape, dtype=bool)
        self.left[10:20, 4:14] = True
        self.right = np.roll(self.left, 24, axis=1)

    def segment(self, name, *masks, **options):
        self.world.processor.set_text_prompt.return_value = {
            "masks": torch.tensor(np.stack(masks))[:, None], "scores": torch.ones(len(masks))}
        return self.service.dispatch("sam3", dict(name=name, camera="head", prompt="cup", **options))["text"]

    def test_clicks_and_box_can_segment_without_text(self):
        h, w = self.left.shape
        predict = self.world.processor.model.predict_inst
        # Highest scoring mask spills onto the negative click.
        predict.return_value = (np.stack([self.left | self.right, self.left]),
                                np.array([.95, .84]), None)
        args = dict(camera="head", name="cup", points=[
            {"x": 8 / w, "y": 12 / h, "label": 1},
            {"x": 32 / w, "y": 12 / h, "label": 0}])
        result = self.service.dispatch("sam3", args)["text"]
        self.assertEqual([obj["name"] for obj in result["objects"]], ["cup"])
        call = predict.call_args.kwargs
        np.testing.assert_allclose(call["point_coords"], [[8, 12], [32, 12]])
        np.testing.assert_array_equal(call["point_labels"], [1, 0])
        self.assertLess(self.world.semantic.points[:, 0].max(), 0)
        self.assertEqual(self.world.object_prompts["cup"], "cup")
        predict.return_value = (self.right[None], np.array([.8]), None)
        result = self.service.dispatch("sam3", dict(camera="head", name="mug", bbox=[.5,.25,1,.75]))["text"]
        self.assertEqual(result["objects"][0]["name"], "mug")
        np.testing.assert_allclose(predict.call_args.kwargs["box"], [24, 8, 48, 24])
        self.world.processor.set_text_prompt.assert_not_called()
        with self.assertRaises(ValueError):
            self.service.dispatch("sam3", dict(camera="head", name="mug"))

    def test_sam_threshold_reaches_detector_for_one_call(self):
        mask = torch.tensor(self.left)[None, None]
        class Processor:
            confidence_threshold = .5
            def set_image(self, image):
                return {}
            def set_text_prompt(self, prompt, state):
                scores = torch.tensor([.4])
                keep = scores > self.confidence_threshold
                return {"scores": scores[keep], "masks": mask[keep]}
        self.world.processor = Processor()
        args = dict(camera="head", name="cup", prompt="cup")
        for options, count in (({}, 0), ({"threshold": .35}, 1), ({}, 0)):
            result = self.service.dispatch("sam3", {**args, **options})["text"]
            self.assertEqual(len(result["objects"]), count)
            self.assertEqual(result["threshold"], options.get("threshold", .5))
        with self.assertRaises(ValueError):
            self.service.dispatch("sam3", {**args, "threshold": 1.1})

    def test_sam_uses_displayed_panorama_but_fuses_only_measured_rays(self):
        del self.world.camera_panoramas  # Use the actual cylindrical renderer.
        self.obs.depth[15:18, 23:26] = 0
        self.obs.rgb[:] = [40, 80, 120]
        self.world.geometry.voxel_pcd.get_pointcloud.return_value = (
            torch.tensor([[1., 0., .4]]), None, None, torch.tensor([[255, 30, 10]]))
        wrist = SimpleNamespace(ee_rgb=self.obs.rgb, ee_camera_pose=self.obs.camera_pose,
                                ee_camera_K=self.obs.camera_K, ee_depth=self.obs.depth)
        self.service.receiver = Mock()
        self.service.receiver.capture.return_value = self.obs, wrist, {"camera_capture_ns": {}}
        self.service.state_builder = Mock()
        self.service.state_builder.build.return_value = {}
        snap = self.service.dispatch("snapshot", {"after_ns": 0})
        self.assertEqual(set(snap["images"]), {"head_rgb", "wrist_rgb"})
        shown = np.array(Image.open(BytesIO(base64.b64decode(snap["images"]["head_rgb"]))))
        h, w = shown.shape[:2]
        self.assertEqual(snap["text"]["rgb_size_wh"]["head"], [w, h])
        self.assertGreater(w, self.obs.rgb.shape[1])
        historical = (shown == [255, 30, 10]).all(axis=2)
        self.assertTrue(historical.any())
        box = self.service.round_panoramas["head"].pixel_box(np.argwhere(historical)[:, ::-1])
        with patch.object(self.world, "camera_panoramas", side_effect=AssertionError("snapshot was re-rendered")):
            result = self.segment("cup", historical, bbox=box)
            self.assertFalse(result["updated"])
            self.assertEqual(self.world.semantic_count, 0)
            # Include every displayed pixel, including unknown, rendered points and seam.
            result = self.segment("cup", np.ones((h, w), bool), voxel_size_m=.001)
            self.assertEqual(result["objects"][0]["name"], "cup")
        np.testing.assert_array_equal(np.asarray(self.world.processor.set_image.call_args.args[0]), shown)
        panorama = self.service.round_panoramas["head"]
        xyz, valid = self.world._surface_xyz(self.obs.depth, self.obs.camera_K, self.obs.camera_pose)
        expected = xyz[valid & panorama.reliable]
        points = self.world.semantic.points
        self.assertEqual(set(map(tuple, points)), set(map(tuple, expected)))
        self.assertTrue((self.world.semantic.rgb == [40, 80, 120]).all())

        live = (shown == [40, 80, 120]).all(axis=2)
        self.world.processor.set_text_prompt.return_value = {
            "masks": torch.tensor(np.stack([historical, live]))[:, None], "scores": torch.ones(2)}
        mixed = self.service.dispatch("sam3", dict(name="cup", prompt="cup", camera="head"))
        overlay = np.array(Image.open(BytesIO(base64.b64decode(mixed["images"][0]))))
        self.assertTrue((overlay[historical] != shown[historical]).any())
        self.assertEqual([obj["name"] for obj in mixed["text"]["objects"]], ["cup"])
        report = self.world.update_held_object("cup", self.service.round_frames, self.service.round_panoramas)
        self.assertEqual(report["candidate_counts"], {"head": 1, "wrist": 1})
        self.assertEqual(report["updated_cameras"], ["head", "wrist"])
        self.assertEqual(set(map(tuple, self.world.semantic.points)), set(map(tuple, expected)))

    def test_instance_resolution_and_map_grasp(self):
        cup = self.segment("cup", self.left, voxel_size_m=.005)["objects"][0]
        table = self.segment("table", self.right, voxel_size_m=.1)["objects"][0]
        self.assertEqual(cup["point_count"], 100)
        self.assertLess(table["point_count"], cup["point_count"])
        self.assertEqual(self.segment("table", self.right)["objects"][0]["voxel_size_m"], .1)
        points = self.world.observe3d("cup")["points_xyz"]
        self.assertEqual(len(points), 100)
        with np.load(self.world.output_dir / "pointclouds.npz") as saved:
            self.assertEqual(dict(zip(saved["used_names"], saved["semantic_voxel_sizes_m"])), {"cup": .005, "table": .1})
        self.world.processor.reset_mock()
        wrist = SimpleNamespace(ee_rgb=self.obs.rgb, ee_depth=self.obs.depth, ee_camera_K=self.obs.camera_K,
                                ee_camera_pose=self.obs.camera_pose)
        self.service.receiver = Mock()
        stamps = {"head": 2, "wrist": 2, "wrist_rgb": 2}
        self.service.receiver.capture.return_value = self.obs, wrist, {"camera_capture_ns": stamps}
        enlarged = self.left.copy()
        enlarged[9, 4:14] = True
        def detection(mask):
            return {"masks": torch.tensor(mask)[None, None], "scores": torch.ones(1)}
        self.world.processor.set_text_prompt.side_effect = [
            detection(enlarged), detection(enlarged), detection(np.zeros_like(self.right)), detection(self.right),
            detection(self.right), detection(self.right)]
        with patch("stretch3_harness.graspgenx.predict", return_value={"poses": [], "scores": []}) as predict:
            report = self.service.dispatch("graspgenx_plan", {"name": "cup", "after_ns": 1})
            self.service.receiver.capture.assert_called_once_with(after_ns=1, require_fresh_wrist_rgb=True)
            self.assertEqual(report["refresh"], {"head": "updated", "wrist": "updated"})
            np.testing.assert_array_equal(predict.call_args.args[0], self.world.observe3d("cup")["points_xyz"])
            self.assertEqual(report["point_count"], 110)
            too_sparse = self.service.dispatch("graspgenx_plan", {"name": "table", "after_ns": 1})
            self.assertEqual(too_sparse["status"], "insufficient_target_points")
            self.assertEqual(too_sparse["refresh"], {"head": "target_not_observed", "wrist": "updated"})
            missing = self.service.dispatch("graspgenx_plan", {"name": "cup", "after_ns": 1})
            self.assertEqual(missing["status"], "target_not_refreshed")
            predict.assert_called_once()
            with self.assertRaisesRegex(ValueError, "mapped object name"):
                self.service.dispatch("graspgenx_plan", {"name": "cup", "point_source": "fresh"})
        self.assertEqual(self.world.processor.set_image.call_count, 6)
        self.world.processor.set_text_prompt.side_effect = None
        coarse = self.segment("cup", self.left, voxel_size_m=.1)["objects"][0]
        self.assertLess(coarse["point_count"], cup["point_count"])
        self.world.delete_object("cup")
        new = self.segment("cup", self.left)["objects"][0]
        self.assertEqual(new["voxel_size_m"], .04)

    def test_birdseye_samples_only_connected_cells(self):
        grid = GridParams((42, 42), 0.05)
        mask = torch.ones((3, 3), dtype=torch.bool)
        self.world.space = SimpleNamespace(grid=grid, _oriented_masks=[mask], get_oriented_mask=lambda yaw: mask)
        self.world.start_padding_cells = 0  # This map supplies only the padded grid.
        occupied = torch.zeros((42, 42), dtype=torch.bool)
        occupied[25, :] = True
        self.world.geometry.get_2d_map = lambda: (occupied, torch.ones_like(occupied))
        robot = {"base_pose": [0., 0., 0.], "body_points": [[0., 0., 0.]]}
        view = self.world.birdseye(robot)
        self.assertEqual(view["reachable_sample_count"], len(view["sample_map_xy"]))
        self.assertGreater(view["reachable_sample_count"], 12)
        self.assertIn("P1", view["waypoint_map_xy"])
        self.assertTrue(all(xy in view["sample_map_xy"] for xy in view["waypoint_map_xy"].values()))
        self.assertEqual(view["sample_spacing_m"], 0.20)
        self.assertTrue(all(x < 0.2 for x, _ in view["sample_map_xy"]))
        self.assertNotEqual(view["image"], view["navigation_image"])
        occupied[21, 21] = True
        blocked = self.world.birdseye(robot)
        self.assertIn("invalid start", blocked["start_status"])
        self.assertEqual(blocked["sample_map_xy"], [])
        self.assertEqual(blocked["waypoint_map_xy"], {})

    def test_observe3d_reads_all_and_only_the_named_points(self):
        self.segment("cup", self.left)
        self.segment("bottle", self.right)
        cloud = self.world.semantic
        expected = cloud.points[cloud.labels == "cup"]
        self.assertGreater(len(expected), 0)
        self.assertLess(len(expected), len(cloud.points))
        # No receiver or robot geometry is available on this one-shot read.
        maps = SimpleNamespace(observe=lambda method, **args: self.service.dispatch(method, args))
        controller = Controller(None, maps)
        version = self.world.semantic_count
        self.world.processor.reset_mock()
        result = controller.execute("observe3d", {"name": "cup"})
        self.assertEqual(result["images"], [])
        obj = result["text"]
        self.assertEqual((obj["name"], obj["frame"], obj["unit"], obj["point_count"]),
                         ("cup", "map", "m", len(expected)))
        np.testing.assert_array_equal(obj["points_xyz"], expected)
        self.assertEqual(self.world.semantic_count, version)
        self.world.processor.set_image.assert_not_called()
        with self.assertRaisesRegex(ValueError, "Unknown map object"):
            controller.execute("observe3d", {"name": "missing"})
        self.assertEqual(TOOLS["observe3d"]["schema"]["required"], ["name"])
        self.assertEqual(TOOLS["observe3d"]["properties"]["hold"]["type"], "boolean")
        self.assertNotIn("back_projection", TOOLS)

    def test_named_refresh_uses_both_views_without_gaze_hold(self):
        self.segment("cup", self.left)
        wrist = SimpleNamespace(ee_rgb=self.obs.rgb, ee_depth=self.obs.depth.copy(),
                                ee_camera_pose=self.obs.camera_pose.copy(), ee_camera_K=self.obs.camera_K)
        self.service.round_frames["wrist"] = wrist
        self.service.round_panoramas = self.world.camera_panoramas(self.service.round_frames)
        with patch.object(self.world, "_sam_candidates", return_value=[(self.left, .9)]):
            report = self.service.dispatch("refresh_map", dict(name="cup"))["text"]
            self.assertEqual(report["updated_cameras"], ["head", "wrist"])
            self.assertIsNone(self.service.held_name)
            check = self.service.dispatch("compare_object", dict(name="cup", summary_only=True))
            self.assertEqual(set(check), {"report"})
            self.assertEqual(set(check["report"]["views"]), {"head", "wrist"})

    def test_hold_fuses_only_unique_views_and_releases_on_ambiguity(self):
        self.segment("mug2", self.left)
        wrist = SimpleNamespace(ee_rgb=self.obs.rgb, ee_depth=self.obs.depth.copy(),
                                ee_camera_pose=self.obs.camera_pose.copy(), ee_camera_K=self.obs.camera_K)
        # Distinct origins make the two contributions distinguishable in the saved cloud.
        wrist.ee_camera_pose[0, 3] = 0.1
        self.service.receiver = Mock()
        self.service.receiver.capture.return_value = self.obs, wrist, {"camera_capture_ns": {}}
        self.service.state_builder = Mock()
        self.service.state_builder.build.side_effect = lambda state: {}
        snapshot = lambda: self.service.dispatch("snapshot", {"after_ns": 0})["text"]
        snapshot()

        def detections(head_masks, wrist_masks):
            self.world.processor.set_text_prompt.side_effect = [
                {"masks": torch.from_numpy(np.array(masks, dtype=bool).reshape(-1, 1, *self.left.shape)),
                 "scores": torch.ones(len(masks))} for masks in (head_masks, wrist_masks)]

        def observe(**opts):
            return self.service.dispatch("observe3d", {"name": "mug2", **opts})["text"]

        detections([self.left], [self.right])
        start = observe(hold=True)
        self.assertEqual(start["updated_cameras"], ["head", "wrist"])
        for call in self.world.processor.set_text_prompt.call_args_list[-2:]:
            self.assertEqual(call.kwargs["prompt"], "cup")
        with np.load(self.world.output_dir / "pointclouds.npz") as saved:
            self.assertEqual(set(saved["semantic_labels"]), {"mug2"})
            xs = saved["semantic_points"][saved["semantic_obs_ids"] == self.world.semantic_count, 0]
            self.assertLess(xs.min(), -0.1)
            self.assertGreater(xs.max(), 0.1)
        observe()
        for head, hand, cameras in [([], [], []), ([self.left], [], ["head"]),
                                    ([], [self.right], ["wrist"])]:
            version = self.world.semantic_count
            detections(head, hand)
            state = snapshot()["held_observe"]
            self.assertEqual(state["updated_cameras"], cameras)
            self.assertTrue(state["hold"])
            self.assertEqual(state["points_xyz"], self.world.observe3d("mug2")["points_xyz"])
            self.assertEqual(state["point_count"], len(state["points_xyz"]))
            self.assertEqual(self.world.semantic_count, version + bool(cameras))
        for ambiguous in ("wrist", "head"):
            path = self.world.output_dir / "pointclouds.npz"
            before = path.read_bytes()
            version = self.world.semantic_count
            multiple = [self.left, self.right]
            detections(multiple if ambiguous == "head" else [self.left],
                       multiple if ambiguous == "wrist" else [self.right])
            # First conflict occurs on a later round, second on reactivation.
            state = snapshot()["held_observe"] if ambiguous == "wrist" else observe(hold=True)
            self.assertEqual(state["status"], "multiple_candidates")
            self.assertEqual(state["candidate_counts"][ambiguous], 2)
            self.assertFalse(state["hold"])
            if ambiguous == "wrist":
                self.assertNotIn("points_xyz", state)
            self.assertEqual(state["updated_cameras"], [])
            self.assertEqual(self.world.semantic_count, version)
            self.assertEqual(path.read_bytes(), before)
            self.assertNotIn("held_observe", snapshot())
        detections([], [])
        observe(hold=True)
        observe(hold=False)
        self.assertNotIn("held_observe", snapshot())
        detections([], [])
        observe(hold=True)
        self.service.dispatch("delete_object", {"name": "mug2"})
        self.assertNotIn("held_observe", snapshot())

    def test_wrist_direction_compares_against_all_previous_sightlines(self):
        center = np.array([1., 2., 3.])
        origins = center + np.array([[1, 0, 0], [2, 0, 0], [0, 1, 0], [3, 0, 0]])
        self.assertIsNone(wrist_view_novelty_deg(center, origins[:1]))
        for count, expected in [(2, 0), (3, 90), (4, 0)]:
            self.assertAlmostEqual(wrist_view_novelty_deg(center, origins[:count]), expected)

        self.segment("cup", self.left)
        wrist = SimpleNamespace(ee_rgb=self.obs.rgb, ee_depth=self.obs.depth,
                                ee_camera_K=self.obs.camera_K, ee_camera_pose=self.obs.camera_pose)
        self.service.round_frames["wrist"] = wrist
        self.service.round_panoramas = self.world.camera_panoramas(self.service.round_frames)
        args = dict(name="cup", camera="wrist", prompt="cup")
        first = self.service.dispatch("sam3", args)["text"]["objects"][0]
        self.assertIsNone(first["wrist_view_novelty_deg"])
        self.service.dispatch("sam3", args)
        self.assertAlmostEqual(self.world.observe3d("cup")["wrist_view_novelty_deg"], 0, places=5)
        self.world.delete_object("cup")
        self.assertNotIn("cup", self.world.wrist_origins)

    def test_surface_continuity_closed_open_and_unresolved(self):
        i = np.arange(1000) + 0.5
        z = 1 - 2 * i / len(i)
        azimuth = np.pi * (3 - np.sqrt(5)) * i
        r = np.sqrt(1 - z**2)
        sphere = np.column_stack((r * np.cos(azimuth), r * np.sin(azimuth), z))
        self.assertEqual(surface_continuity(sphere, 0.1)["score"], 1)
        half = surface_continuity(sphere[z > 0], 0.1)
        self.assertGreater(half["boundary_points"], 0)
        self.assertLess(half["score"], 1)
        self.assertIsNone(surface_continuity(sphere[::100], 0.1)["score"])
        self.assertIsNone(surface_continuity(np.zeros((1, 3)), 0.1)["score"])

    def test_birdseye_canvas_tracks_map_extent_at_constant_scale(self):
        grid = GridParams((256, 256), 0.05)
        mask = torch.ones((3, 3), dtype=torch.bool)
        self.world.space = SimpleNamespace(grid=grid, _oriented_masks=[mask], get_oriented_mask=lambda yaw: mask)
        self.world.start_padding_cells = 1
        occupied = torch.zeros((256, 256), dtype=torch.bool)
        occupied[:30, :] = occupied[-30:, :] = True
        occupied[:, :30] = occupied[:, -30:] = True
        occupied[128, 128] = True  # No waypoint badges over the test cells.
        occupied[138, 133] = True
        known = torch.zeros_like(occupied)
        self.world.geometry.get_2d_map = lambda: (occupied, known)
        xy = np.array([0.525, 0.275])  # Centre of occupied cell (138,133).
        self.world.geometry.voxel_pcd.get_pointcloud.return_value = (
            torch.tensor([[*xy, 0.7]]), None, None, torch.tensor([[240, 20, 30]]))
        robot = {"base_pose": [0, 0, 0], "body_points": [[0., 0., 0.]]}
        for dx, dy in ((20, 10), (40, 20), (20, 10)):
            known.zero_()
            known[128-dx:128+dx, 128-dy:128+dy] = True
            view = self.world.birdseye(robot)
            expected = (2 * dx * 8 + 48, 2 * dy * 8 + 48)
            self.assertEqual(view["image_size_px"], list(expected))
            self.assertEqual(view["m_per_pixel"], 1 / 160)
            uv = np.rint((xy - view["top_left_map_xy"]) * [160, -160]).astype(int)
            for field, color in (("image", (240, 20, 30)), ("navigation_image", (144, 82, 57))):
                with Image.open(BytesIO(view[field])) as im:
                    self.assertEqual(im.size, expected)
                    self.assertEqual(im.getpixel(tuple(uv)), color)
        self.assertTrue(occupied[0, :].all())
        # Before the first observation, frame the robot even away from map origin.
        known.zero_()
        self.world.geometry.voxel_pcd.get_pointcloud.return_value = (None, None, None, None)
        robot = {"base_pose": [2., 1., 0.], "body_points": [[2., 1., 0.]]}
        self.assertEqual(self.world.birdseye(robot)["image_size_px"], [48, 48])

    def test_conflict_delete_and_reuse(self):
        self.assertIn("delete_object", TOOLS)
        self.segment("cup", self.left)
        original = self.world.query_object("cup")["center"]
        self.assertEqual(self.segment("cup", self.left)["objects"][0]["name"], "cup")
        path = self.world.output_dir / "pointclouds.npz"
        before = path.read_bytes()
        seq = self.world.semantic_count
        # Even when the same request also detects the original, write neither mask.
        for masks in ((self.right,), (self.left, self.right)):
            conflict = self.segment("Cup", *masks)
            self.assertEqual(conflict["status"], "name_conflict")
            self.assertEqual(conflict["name"], "cup")
            self.assertEqual(conflict["matched_in_frame"], len(masks) == 2)
            self.assertEqual(conflict["mapped_center"], original)
            candidate, = conflict["candidates"]
            actual = np.linalg.norm(np.subtract(candidate["observed_center"], original))
            self.assertAlmostEqual(candidate["distance_m"], actual)
            self.assertAlmostEqual(actual, 0.6, delta=0.04)
            self.assertEqual(self.world.semantic_count, seq)
            self.assertEqual(self.world.query_object()["names"], ["cup"])
            self.assertEqual(path.read_bytes(), before)

        self.segment("other_cup", self.right)
        other = self.world.query_object("other_cup")
        self.assertEqual(self.segment("cup", self.right)["candidates"][0]["matched_name"], "other_cup")
        self.obs.depth[:] = 0
        self.assertEqual(self.segment("cup", self.right)["objects"], [])
        self.obs.depth[:] = 1
        controller = Controller(None, SimpleNamespace(observe=lambda method, **args: self.service.dispatch(method, args)))
        with self.assertRaises(ValueError):
            controller.execute("delete_object", {"name": "unknown"})
        with patch.object(self.world, "save", side_effect=OSError("disk full")), self.assertRaises(OSError):
            controller.execute("delete_object", {"name": "cup"})
        self.assertIn("cup", self.world.query_object()["names"])
        result = controller.execute("delete_object", {"name": "cup"})
        self.assertTrue(result["text"]["deleted"])
        self.assertEqual(other, self.world.query_object("other_cup"))
        with np.load(path) as saved:
            self.assertEqual(set(saved["semantic_labels"]), {"other_cup"})
            self.assertNotIn("cup", saved["used_names"])
        # Mark a third location under the released name.
        self.assertEqual(self.segment("cup", np.roll(self.left, 12, axis=1))["objects"][0]["name"], "cup")

    def test_released_load_can_be_reacquired_at_a_different_location(self):
        self.segment("cup", self.left)
        self.world.unverified = frozenset(["cup"])
        self.assertFalse(self.segment("cup", self.right)["updated"])
        self.segment("cup", self.right, bbox=[28/48, 10/32, 38/48, 20/32])
        self.assertEqual(self.world.query_object()["names"], ["cup"])
        self.assertGreater(self.world.semantic.points[:, 0].min(), 0.)
        self.assertNotIn("center_source", self.world.query_object("cup"))

    def test_small_overlapping_patch_recovers_the_original_name_in_3d(self):
        self.segment("cup", self.left)
        patch_mask = np.zeros_like(self.left)
        patch_mask[14:16, 8:10] = True
        result = self.segment("cup", patch_mask)
        self.assertEqual([obj["name"] for obj in result["objects"]], ["cup"])
        self.assertEqual(self.world.query_object()["names"], ["cup"])

    def test_missing_evidence_requires_a_clear_view_of_the_old_site(self):
        self.segment("cup", self.left)
        for depth, expected in ((1.0, (["cup"], [])), (0.7, ([], [])),
                                (0.0, ([], [])), (3.0, ([], [])), (1.5, ([], ["cup"]))):
            self.obs.depth[:] = depth
            visible, missing = self.world.camera_objects(self.obs.depth, self.obs.camera_K, self.obs.camera_pose)
            self.assertEqual(([o["name"] for o in visible], [o["name"] for o in missing]), expected)
        self.obs.camera_pose[0, 3] = 5.0
        self.assertEqual(self.world.camera_objects(self.obs.depth, self.obs.camera_K, self.obs.camera_pose), ([], []))
        self.assertEqual(self.world.query_object()["names"], ["cup"])

    def compare_cup(self, mask):
        with patch.object(self.world, "_sam_candidates", return_value=[(mask, .9)]):
            return self.service.dispatch("compare_object", {"name": "cup"})

    def test_same_depth_different_silhouette_and_local_repair(self):
        self.segment("cup", self.left, voxel_size_m=.005)
        mask = np.roll(self.left, 4, axis=1)
        before = self.world.semantic.points.copy()
        check = self.compare_cup(mask)
        np.testing.assert_array_equal(self.world.semantic.points, before)
        report = check["report"]["views"]["head"]
        self.assertEqual(report["mask"], "matched")
        self.assertEqual(report["exposed"], 0)
        self.assertGreater(report["extra"], 0)
        self.assertGreater(report["missing"], 0)
        params = dict(name="cup", mode="extra", center_m=check["issues"]["extra"][0], radius_m=.01)
        edit = self.service.dispatch("repair_object", params)["text"]
        self.assertEqual(edit["removed"], 1)
        with self.assertRaisesRegex(ValueError, "No current comparison"):
            self.service.dispatch("repair_object", params)
        self.compare_cup(mask)
        result = self.service.dispatch("repair_object", dict(name="cup", mode="fill"))["text"]
        self.assertGreater(result["added_voxels"], 0)
        with np.load(self.world.output_dir / "pointclouds.npz") as data:
            np.testing.assert_array_equal(data["semantic_points"], self.world.semantic.points)

    def test_occlusion_invalid_depth_and_ambiguous_mask_preserve_object(self):
        self.segment("cup", self.left, voxel_size_m=.005)
        self.obs.depth[:, 4:7] = .6
        self.obs.depth[:, 7:9] = 0.
        mask = self.left.copy()
        mask[:, :9] = False
        check = self.compare_cup(mask)
        report = check["report"]["views"]["head"]
        self.assertGreater(report["nearer"], 0)
        self.assertTrue(len(check["issues"]["foreground"]))
        np.testing.assert_allclose(np.asarray(check["issues"]["foreground"])[:, 2], .6, atol=.003)
        self.assertLess(report["valid"], report["projected"])
        self.assertEqual(check["report"]["extra_candidates"], 0)
        with patch.object(self.world, "_sam_candidates", return_value=[(mask, .9), (self.right, .8)]):
            check = self.service.dispatch("compare_object", {"name": "cup"})
        self.assertEqual(check["report"]["views"]["head"]["mask"], "unconfirmed")
        self.assertFalse(self.service.dispatch("repair_object", dict(name="cup", mode="extra"))["text"]["updated"])

    def test_fill_skips_support_and_preserves_old_map_when_save_fails(self):
        self.segment("cup", self.left, voxel_size_m=.005)
        mask = np.roll(self.left, 4, axis=1)
        before = self.world.semantic.points.copy()
        with patch("stretch3_harness.scene_compare.on_support",
                   side_effect=lambda xyz, plane: np.ones(len(xyz), dtype=bool)):
            report = self.compare_cup(mask)["report"]["views"]["head"]
        self.assertGreater(report["ambiguous_support"], 0)
        result = self.service.dispatch("repair_object", dict(name="cup", mode="fill"))
        self.assertFalse(result["text"]["updated"])
        self.compare_cup(mask)
        with patch.object(self.world, "save", side_effect=OSError("full")), self.assertRaises(OSError):
            self.service.dispatch("repair_object", dict(name="cup", mode="extra"))
        np.testing.assert_array_equal(before, self.world.semantic.points)

    def test_stale_or_carried_surface_cannot_be_repaired(self):
        self.segment("cup", self.left, voxel_size_m=.005)
        params = dict(name="cup", mode="extra")
        self.compare_cup(self.left)
        self.world.semantic.points[0, 0] += .002
        with self.assertRaisesRegex(ValueError, "Map changed"):
            self.service.dispatch("repair_object", params)
        self.compare_cup(self.left)
        self.world.carry = SimpleNamespace(name="cup", attached=True, report={})
        with self.assertRaisesRegex(ValueError, "protected"):
            self.service.dispatch("repair_object", params)

    def test_support_leak_requires_plane_color_and_separation(self):
        from stretch3_harness.scene_compare import on_support, support_leaks, support_plane
        u = np.linspace(0, 2 * np.pi, 60, endpoint=False)
        table = np.column_stack([.1*np.cos(u), .1*np.sin(u), np.zeros_like(u)])
        body = np.column_stack([.03*np.cos(u), .03*np.sin(u), np.linspace(.01, .1, len(u))])
        points = np.vstack([body, table[:4], [.03, 0., 0.]])
        rgb = np.tile([235, 180, 10], (len(points), 1))
        rgb[-5:] = [224, 205, 156]
        plane = support_plane(points, table, .005)
        self.assertTrue(on_support(table, plane).all())
        self.assertFalse(on_support(body, plane).any())
        selected = support_leaks(points, rgb, np.tile(rgb[-1], (len(table), 1)), .005, plane)
        self.assertEqual(np.flatnonzero(selected).tolist(), [60, 61, 62, 63])
        self.assertIsNone(support_plane(points, table + [0., 0., .05], .005))

    def test_compare_depth_uses_front_surface_and_ignores_invalid_pixels(self):
        self.segment("cup", self.left)
        cloud = self.world.semantic
        cloud.points = np.array([[0., 0., 1.], [0., 0., 1.2], [.1, 0., 1.], [-.1, 0., 1.]])
        cloud.labels = np.array(["cup"] * 4)
        self.obs.depth[:] = 0.
        self.obs.depth[16, 24] = .98
        self.obs.depth[16, 28] = 1.04
        report = {}
        self.world.camera_objects(self.obs.depth, self.obs.camera_K, self.obs.camera_pose, depth_report=report)
        self.assertEqual(report["cup"]["projected_pixels"], 3)
        self.assertEqual(report["cup"]["valid_pixels"], 2)
        self.assertEqual(report["cup"]["live_minus_map_m_p10_50_90"], [-.014, .01, .034])

    def test_snapshot_suppresses_missing_hint_when_other_camera_sees_cup(self):
        self.segment("cup", self.left)
        wrist = SimpleNamespace(ee_rgb=self.obs.rgb, ee_camera_pose=self.obs.camera_pose,
                                ee_camera_K=self.obs.camera_K, ee_depth=self.obs.depth.copy())
        self.obs.depth[:] = 1.5
        self.service.receiver = Mock()
        stamps = {"head": 101, "wrist": 102}
        self.service.receiver.capture.return_value = self.obs, wrist, {"camera_capture_ns": stamps}
        self.service.state_builder = Mock()
        self.service.state_builder.build.side_effect = lambda state: {}
        with patch.object(self.world, "birdseye", return_value={
            "image": b"map", "navigation_image": b"nav", "sample_map_xy": [[0.125, 1.025]]}) as render:
            self.world.processor.reset_mock()
            snapshot = self.service.dispatch("snapshot", {"after_ns": 0})
            self.world.processor.set_image.assert_not_called()
            self.assertNotIn("held_observe", snapshot["text"])
            state = snapshot["text"]
            self.assertEqual(set(snapshot["images"]), {"head_rgb", "wrist_rgb"})
            self.assertNotIn("navigation", state)
            render.assert_not_called()
            view = self.service.dispatch("birdseye", {})
            self.assertEqual(len(view["images"]), 2)
            self.assertEqual(view["text"]["sample_map_xy"], [[0.125, 1.025]])
            self.assertNotIn("possibly_missing_objects", state)
            self.assertEqual(state["visible_objects"]["wrist"][0]["name"], "cup")
            self.assertNotIn("map_depth", snapshot)
            depth = self.service.dispatch("snapshot", {"after_ns": 0, "compare_map": True})["map_depth"]
            self.assertEqual(depth["head"]["cup"]["live_minus_map_m_p10_50_90"][1], .5)
            self.assertEqual(depth["wrist"]["cup"]["live_minus_map_m_p10_50_90"][1], 0.)
            wrist.ee_depth[:] = 0
            state = self.service.dispatch("snapshot", {"after_ns": 0})["text"]
            self.assertEqual(state["possibly_missing_objects"]["head"][0]["name"], "cup")
            self.assertEqual(state["possibly_missing_objects"]["wrist"], [])


if __name__ == "__main__":
    unittest.main()
