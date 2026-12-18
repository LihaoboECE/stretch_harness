"""RPent-style pixel localization on the harness's displayed RGB-D snapshot."""

import numpy as np
from PIL import Image, ImageDraw

from .rpc import png


def back_project(panorama, depth, intrinsics, map_from_camera, *, row, col,
                 window_radius=0, min_depth=.1, max_depth=2.5):
    """Project a displayed pixel using measured native depth, never map fill."""
    for name, value in (("row", row), ("col", col), ("window_radius", window_radius)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer")
    height, width = panorama.rgb.shape[:2]
    if not 0 <= row < height or not 0 <= col < width:
        raise ValueError(f"Pixel row={row}, col={col} is outside the displayed {width}x{height} image")
    if not 0 <= window_radius <= 5:
        raise ValueError("window_radius must be between 0 and 5 native pixels")
    if not panorama.live[row, col]:
        raise ValueError("Pixel is on the cyan seam or outside the live camera view; aim at it and use a new snapshot")
    depth = np.asarray(depth)
    if depth.shape != panorama.native_index.shape:
        raise ValueError("Depth must be registered to the native RGB image used for this snapshot")
    native_col = int(np.rint(panorama.source_x[col]))
    native_row = int(np.rint(panorama.source_y[row, col]))
    h, w = depth.shape
    patch = depth[max(0, native_row-window_radius):min(h, native_row+window_radius+1),
                  max(0, native_col-window_radius):min(w, native_col+window_radius+1)]
    valid = patch[np.isfinite(patch) & (patch > min_depth) & (patch < max_depth)]
    if not valid.size:
        raise ValueError(f"No valid measured depth at the selected pixel/window ({min_depth:g} < depth < {max_depth:g} m)")
    z = float(np.median(valid))
    K, pose = np.asarray(intrinsics), np.asarray(map_from_camera)
    ray = np.linalg.solve(K, [native_col, native_row, 1.])
    camera_xyz = ray * (z / ray[2])
    point = pose[:3, :3] @ camera_xyz + pose[:3, 3]
    if not np.isfinite(point).all():
        raise ValueError("Camera calibration/pose produced a non-finite map point")
    image = Image.fromarray(panorama.rgb.copy())
    draw = ImageDraw.Draw(image)
    for color, thickness, radius in (("black", 5, 8), ("red", 2, 7)):
        draw.line((col-radius, row, col+radius, row), fill=color, width=thickness)
        draw.line((col, row-radius, col, row+radius), fill=color, width=thickness)
    return dict(frame="map", unit="m", pixel=[row, col], native_pixel=[native_row, native_col],
                rgb_size_wh=[width, height], depth_m=z, window_radius=window_radius,
                valid_depth_pixels=int(valid.size), depth_range_m=[float(valid.min()), float(valid.max())],
                point_camera_xyz=camera_xyz.tolist(), point_xyz=point.tolist(),
                source="snapshot_rgbd", image=png(image))
