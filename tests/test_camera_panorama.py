import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from stretch3_harness.rendering import camera_panorama


class CameraPanoramaTest(unittest.TestCase):
    def test_camera_pose_left_right_occlusion_and_live_alignment(self):
        rgb = np.full((51, 71, 3), [100, 110, 120], np.uint8)
        rgb[21:26, 28:33] = [200, 180, 0]
        K = np.array([[55., 0, 30], [0, 60, 23], [0, 0, 1]])
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("xyz", [.2, -.5, 1.2]).as_matrix()
        pose[:3, 3] = [1.5, -.4, .9]
        angles = np.deg2rad([-65, 65, 65, 0, 120])
        ranges = np.array([1, .8, 1.5, 1, 1])
        local = np.column_stack((np.sin(angles), np.zeros(len(angles)), np.cos(angles))) * ranges[:, None]
        points = local @ pose[:3, :3].T + pose[:3, 3]
        colors = np.array([[0, 210, 0], [220, 0, 0], [0, 0, 200], [1, 2, 3], [9, 9, 9]], np.uint8)
        view = camera_panorama(rgb, K, pose, points, colors, np.full(len(points), .04)).rgb
        width = view.shape[1]
        for angle, expected in [(-65, colors[0]), (65, colors[1]), (0, [200, 180, 0]),
                                (84, [36, 40, 45])]:
            np.testing.assert_array_equal(view[23, int((.5 + angle / 180) * width)], expected)

    def test_empty_map_only_shows_live_and_unknown(self):
        rgb = np.full((30, 40, 3), 175, np.uint8)
        K = np.array([[40., 0., 19.5], [0., 40., 14.5], [0., 0., 1.]])
        view = camera_panorama(rgb, K, np.eye(4), np.empty((0, 3)), np.empty((0, 3), np.uint8), np.empty(0)).rgb
        np.testing.assert_array_equal(view[15, 0], [36, 40, 45])
        np.testing.assert_array_equal(view[15, view.shape[1] // 2], [175, 175, 175])
