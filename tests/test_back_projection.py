import base64
from io import BytesIO
from types import SimpleNamespace
import unittest

from jsonschema import ValidationError, validate
import numpy as np
from PIL import Image

from stretch3_harness.back_projection import back_project
from stretch3_harness.controller import Controller
from stretch3_harness.gpu import MapService
from stretch3_harness.mapping import WorldMap
from stretch3_harness.prompts import OBSERVATION_TOOLS
from stretch_benchmark.dual_agent import outer_profile
from stretch3_harness.rendering import camera_panorama


class BackProjectionTest(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((61, 81, 3), 170, np.uint8)
        self.K = np.array([[64., 0, 39.], [0, 70., 28.], [0, 0, 1.]])
        self.pose = np.array([[0., -1, 0, 1.2], [1., 0, 0, -.4], [0, 0, 1, .8], [0, 0, 0, 1.]])
        self.depth = np.full((61, 81), 1.25)
        self.view = camera_panorama(self.rgb, self.K, self.pose, np.empty((0, 3)),
                                    np.empty((0, 3), np.uint8), np.empty(0))
        self.row, self.col = map(int, np.unravel_index(self.view.native_index[22, 55], self.view.rgb.shape[:2]))

    def project(self, **kwargs):
        return back_project(self.view, self.depth, self.K, self.pose,
                            **(dict(row=self.row, col=self.col) | kwargs))

    def test_display_pixel_to_native_depth_and_map(self):
        result = self.project()
        self.assertEqual(result["native_pixel"], [22, 55])
        self.assertNotEqual(result["native_pixel"], result["pixel"])
        x, y, z = (55-39)*1.25/64, (22-28)*1.25/70, 1.25
        np.testing.assert_allclose(result["point_camera_xyz"], [x, y, z])
        np.testing.assert_allclose(result["point_xyz"], [1.2-y, -.4+x, .8+z])
        self.assertEqual((result["frame"], result["unit"]), ("map", "m"))
        image = np.asarray(Image.open(BytesIO(result["image"])))
        np.testing.assert_array_equal(image[self.row, self.col], [255, 0, 0])
        self.assertEqual(result["valid_depth_pixels"], 1)

    def test_never_uses_map_fill_or_cyan_seam(self):
        with self.assertRaisesRegex(ValueError, "live camera"):
            self.project(col=0)
        cyan = np.all(self.view.rgb == [53, 213, 220], axis=2)
        row, col = map(int, np.argwhere(cyan)[len(np.argwhere(cyan))//2])
        with self.assertRaisesRegex(ValueError, "cyan seam"):
            self.project(row=row, col=col)

    def test_invalid_depth_has_no_implicit_neighbour_fallback(self):
        for invalid in (0, np.nan, np.inf, -.1, .1, 2.5, 100):
            self.depth[22, 55] = invalid
            with self.subTest(depth=invalid), self.assertRaisesRegex(ValueError, "No valid measured depth"):
                self.project()
        self.depth[22, 55] = 0
        result = self.project(window_radius=1)
        self.assertEqual(result["valid_depth_pixels"], 8)
        self.assertEqual(result["depth_m"], 1.25)
        self.assertEqual(result["depth_range_m"], [1.25, 1.25])

    def test_bounds_and_registered_depth(self):
        for arguments in (dict(row=-1), dict(col=self.view.rgb.shape[1]), dict(row=2.5),
                          dict(col=True), dict(window_radius=6)):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                self.project(**arguments)
        self.depth = self.depth[:-1]
        with self.assertRaisesRegex(ValueError, "registered"):
            self.project()

    def test_head_and_wrist_dispatch_use_pinned_frames_without_capture(self):
        # Use the real camera field selection; no detector, GPU or robot connection.
        world = WorldMap.__new__(WorldMap)
        world.geometry = SimpleNamespace(min_depth=.1, max_depth=2.5)
        service = MapService(None, world, None, geometry_hz=1)
        head = SimpleNamespace(rgb=self.rgb, depth=self.depth, camera_K=self.K, camera_pose=self.pose)
        wrist_pose = self.pose.copy()
        wrist_pose[0, 3] += .5
        wrist = SimpleNamespace(ee_rgb=self.rgb, ee_depth=self.depth*.5,
                                ee_camera_K=self.K, ee_camera_pose=wrist_pose)
        service.round_frames = dict(head=head, wrist=wrist)
        service.round_panoramas = dict(head=self.view, wrist=self.view)
        service.round_capture_ns = dict(head=101, wrist=202)
        for camera, expected_depth, stamp in (("head", 1.25, 101), ("wrist", .625, 202)):
            result = service.dispatch("back_project", dict(camera=camera, row=self.row, col=self.col))
            text = result["text"]
            self.assertEqual((text["camera"], text["depth_m"], text["capture_ns"]), (camera, expected_depth, stamp))
            expected = self.project()["point_camera_xyz"]
            if camera == "wrist":
                expected = np.array(expected)*.5
            pose = self.pose if camera == "head" else wrist_pose
            np.testing.assert_allclose(text["point_xyz"], pose[:3, :3] @ expected + pose[:3, 3])
            self.assertEqual(len(result["images"]), 1)
            Image.open(BytesIO(base64.b64decode(result["images"][0]))).verify()
        service.round_frames = None
        with self.assertRaisesRegex(RuntimeError, "snapshot"):
            service.dispatch("back_project", dict(camera="head", row=0, col=0))

    def test_observation_routing_and_profiles(self):
        args = dict(camera="wrist", row=self.row, col=self.col)
        profile = outer_profile()
        schema = profile.tools["back_project"]["schema"]
        validate(args, schema)
        with self.assertRaises(ValidationError):
            validate(dict(args, row=.5), schema)
        self.assertIn("back_project", profile.system_prompt)
        self.assertIn("back_project", OBSERVATION_TOOLS)
        received = []

        def observe(name, **arguments):
            received.append((name, arguments))
            return {"text": {"point_xyz": [1., 2., 3.]}, "images": []}

        controller = Controller(None, SimpleNamespace(observe=observe))
        self.assertEqual(controller.execute("back_project", args)["text"]["point_xyz"], [1., 2., 3.])
        self.assertEqual(received, [("back_project", args)])


if __name__ == "__main__":
    unittest.main()
