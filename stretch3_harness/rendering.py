"""Map-frame point-cloud projections; rendering never captures or moves the robot."""

from io import BytesIO
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, maximum_filter


def png(image):
    stream = BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


@dataclass
class CameraPanorama:
    rgb: np.ndarray
    # For each native RGB-D pixel, its nearest displayed pixel and whether
    # that pixel actually displays live RGB (excluding the cyan seam).
    native_index: np.ndarray
    reliable: np.ndarray
    # Displayed pixel -> native RGB-D sampling coordinates; live excludes the seam.
    source_x: np.ndarray
    source_y: np.ndarray
    live: np.ndarray

    def displayed_pixels(self, pixels):
        x, y = pixels.T
        indices = self.native_index[y, x][self.reliable[y, x]]
        v, u = np.unravel_index(indices, self.rgb.shape[:2])
        return np.column_stack((u, v))

    def pixel_box(self, pixels):
        return (np.r_[pixels.min(axis=0), pixels.max(axis=0) + 1]
                / np.tile(self.rgb.shape[1::-1], 2)).tolist()


def camera_panorama(rgb, intrinsics, map_from_camera, points, colors, voxel_sizes):
    """180° cylindrical RGB view. Columns are bearings about the camera's down axis."""
    h, w = rgb.shape[:2]
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[:2, 2]
    width = max(2, min(1280, round(np.pi * fx)))
    scale = width / (np.pi * fx)
    height = max(1, round(h * scale))
    canvas = np.full((height, width, 3), (36, 40, 45), np.uint8)

    # Map XYZ -> optical coordinates (right, down, forward). Keep a depth
    # ordering across all splat sizes so nearby surfaces occlude distant ones.
    xyz = (points - map_from_camera[:3, 3]) @ map_from_camera[:3, :3]
    front = np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 0)
    x, y, z = xyz[front].T
    rho = np.hypot(x, z)
    u = (np.arctan2(x, z) / np.pi + .5) * width
    v = (fy * y / rho + cy + .5) * scale
    visible = (v >= 0) & (v < height) & (u >= 0) & (u < width)
    if visible.any():
        order = np.argsort(-rho[visible], kind="stable")
        row = v[visible][order].astype(int)
        col = u[visible][order].astype(int)
        palette = colors[front][visible][order]
        radius = .5 * max(fx, fy) * scale * voxel_sizes[front][visible][order] / rho[visible][order]
        radii = np.array([1, 2, 4, 8])
        footprint = radii[np.searchsorted(radii, np.clip(radius, 1, 8))]
        ranks = np.arange(1, len(order) + 1, dtype=np.int32)
        nearest = np.zeros((height, width), dtype=np.int32)
        for r in np.unique(footprint):
            group = footprint == r
            layer = np.zeros_like(nearest)
            np.maximum.at(layer, (row[group], col[group]), ranks[group])
            maximum_filter(layer, size=2 * r + 1, mode="constant", output=layer)
            np.maximum(nearest, layer, out=nearest)
        hit = nearest > 0
        canvas[hit] = palette[nearest[hit] - 1]

    # Sample the live pinhole image on exactly the same cylindrical rays.
    angle = ((np.arange(width) + .5) / width - .5) * np.pi
    source_x = cx + fx * np.tan(angle)
    source_y = cy + (((np.arange(height)[:, None] + .5) / scale - .5) - cy) / np.cos(angle)
    live = (source_x >= 0) & (source_x <= w - 1) & (source_y >= 0) & (source_y <= h - 1)
    sample = cv2.remap(rgb, np.broadcast_to(source_x, live.shape).astype(np.float32),
                       source_y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    canvas[live] = sample[live]
    inside = cv2.erode(live.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    canvas[live & ~inside] = (53, 213, 220)
    # Inverse correspondence for measuring SAM3 masks with native depth.
    native_angle = np.arctan((np.arange(w) - cx) / fx)
    col = np.floor((native_angle / np.pi + .5) * width).astype(np.int32)
    row = np.floor(((np.arange(h)[:, None] - cy) * np.cos(native_angle) + cy + .5) * scale).astype(np.int32)
    within = (row >= 0) & (row < height) & (col >= 0) & (col < width)
    index = np.clip(row, 0, height - 1) * width + np.clip(col, 0, width - 1)
    return CameraPanorama(canvas, index, within & inside.ravel()[index], source_x, source_y, inside)


def segmentation_overlay(rgb, labels):
    image = Image.fromarray(rgb.copy())
    overlay = np.asarray(image).copy()
    palette = [(255, 100, 40), (40, 200, 255), (180, 80, 255), (80, 230, 100)]
    names = np.unique(labels[np.not_equal(labels, None)])
    for i, name in enumerate(names):
        mask = labels == name
        overlay[mask] = (
            overlay[mask] * 0.5 + np.asarray(palette[i % len(palette)]) * 0.5
        ).astype(np.uint8)
    image = Image.fromarray(overlay)
    draw = ImageDraw.Draw(image)
    for name in names:
        y, x = np.nonzero(labels == name)
        draw.text(
            (int(x.min()), int(y.min())),
            str(name),
            fill="white",
            stroke_width=1,
            stroke_fill="black",
        )
    return png(image)


def arrow(draw, start, end, color, width=4):
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    draw.line([tuple(start), tuple(end)], fill=color, width=width)
    direction = end - start
    length = np.linalg.norm(direction)
    if length < 1:
        draw.ellipse(
            (start[0] - 4, start[1] - 4, start[0] + 4, start[1] + 4), fill=color
        )
        return
    direction /= length
    side = np.array([-direction[1], direction[0]])
    draw.polygon(
        [
            tuple(end),
            tuple(end - 11 * direction + 5 * side),
            tuple(end - 11 * direction - 5 * side),
        ],
        fill=color,
    )


BIRDSEYE_PIXELS_PER_METRE = 160  # Eight pixels per 5 cm navigation cell.


def projection(points, colors, bounds_points, center, right, up, forward, size=None, *, splat_m):
    """Orthographic z-buffer sized from all requested scene and robot extents."""
    basis = np.column_stack((right, up, forward))
    projected = (points - center) @ basis
    bounds = (bounds_points - center) @ basis
    lower, upper = bounds[:, :2].min(axis=0), bounds[:, :2].max(axis=0)
    if size is None:
        # Anchor the pixel lattice in map space so a growing crop only translates
        # existing features by whole pixels. Leave 24 px around the content.
        scale = BIRDSEYE_PIXELS_PER_METRE
        lo_px = np.floor(lower * scale).astype(int)
        hi_px = np.ceil(upper * scale).astype(int)
        width, height = (hi_px - lo_px + 48).tolist()
        middle = (lo_px + hi_px) / (2 * scale)
    else:
        span = np.maximum(upper - lower + 2 * splat_m, 0.1)
        width, height = size
        scale = min((width - 36) / span[0], (height - 36) / span[1])
        middle = (lower + upper) / 2

    def pixels(xyz):
        xy = (np.asarray(xyz) - center) @ basis[:, :2]
        uv = (xy - middle) * scale
        return np.column_stack((uv[:, 0] + width / 2, height / 2 - uv[:, 1]))

    uv = np.rint(pixels(points)).astype(int)
    inside = (
        (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    )
    uv, depth, rgb = uv[inside], projected[inside, 2], colors[inside]
    # Furthest points first: each pixel finally holds its nearest visible surface.
    order = np.argsort(depth)[::-1]
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    # Rasterize the measured voxel footprint; the frontmost surface wins.
    ranks = np.zeros((height, width), dtype=np.int32)
    np.maximum.at(ranks, (uv[order, 1], uv[order, 0]), np.arange(1, len(order) + 1))
    radius = max(1, round((scale * splat_m - 1) / 2))
    ranks = maximum_filter(ranks, size=2 * radius + 1, mode="constant")
    hit = ranks > 0
    canvas[hit] = rgb[order[ranks[hit] - 1]]
    return Image.fromarray(canvas), pixels


def draw_robot(draw, pixels, robot):
    base = np.r_[robot["base_pose"][:2], 0.05]
    yaw = robot["base_pose"][2]
    joints = robot["key_joints"]
    gripper = np.asarray(joints["gripper"])
    arm_base = np.asarray(joints["arm_base"])
    wrist = np.asarray(joints["wrist_yaw"])
    chain = pixels(np.asarray([base, joints["lift"], arm_base, wrist, gripper]))
    draw.line([tuple(p) for p in chain], fill=(90, 90, 95), width=5)
    arrow(draw, *pixels([arm_base, wrist]), "blue")
    arrow(
        draw,
        *pixels([gripper, gripper + np.asarray(robot["gripper_direction"]) * 0.2]),
        "green",
    )
    arrow(
        draw,
        *pixels([base, base + np.array([np.cos(yaw), np.sin(yaw), 0]) * 0.4]),
        "red",
    )


def birdseye(geometry_points, geometry_rgb, semantic, robot, grid_bounds):
    """Original-colour top view and its map-to-pixel transform for both images."""
    body = np.asarray(robot["body_points"]).reshape(-1, 3)
    points = np.concatenate((geometry_points, semantic.points, body))
    colors = np.concatenate((geometry_rgb, semantic.rgb, np.tile([90, 90, 95], (len(body), 1))))
    image, pixels = projection(
        points, colors, np.vstack((points, grid_bounds)), np.zeros(3),
        np.array([1, 0, 0]), np.array([0, 1, 0]), np.array([0, 0, -1]),
        splat_m=0.05,
    )
    draw_map_annotations(image, pixels, semantic, robot)
    return image, pixels


def draw_map_annotations(image, pixels, semantic, robot):
    draw = ImageDraw.Draw(image)
    if robot.get("key_joints"):
        draw_robot(draw, pixels, robot)
    # Stagger names of nearby objects, keeping a leader to the measured centre.
    boxes = []
    for name, center in sorted(semantic.centers.items()):
        x, y = pixels([center])[0]
        w = int(draw.textlength(str(name))) + 4
        left = max(0, min(int(x) + 5, image.width - w))
        top = min(max(0, int(y) - 7), image.height - 16)
        for _ in range(len(boxes)):
            if all(left + w < l or r < left or top + 14 < t or b < top for l, t, r, b in boxes):
                break
            top = (top + 16) % (image.height - 15)
        boxes.append((left, top, left + w, top + 14))
        draw.line((x, y, left, top + 7), fill="#795025")
        draw.text((left, top), str(name), fill="black", stroke_width=1, stroke_fill="white")
    return boxes


def waypoint_labels(samples, centers, pixels):
    """Prioritize samples by mapped objects, then cover the remaining visible area."""
    xy = np.asarray(samples).reshape(-1, 2)
    if not len(xy):
        return {}
    uv = pixels(np.column_stack((xy, np.zeros(len(xy)))))
    chosen = []
    distance = np.full(len(xy), np.inf)

    def add(i):
        chosen.append(i)
        np.minimum(distance, np.linalg.norm(uv - uv[i], axis=1), out=distance)

    for name in sorted(centers):
        i = np.argmin(np.linalg.norm(xy - np.asarray(centers[name])[:2], axis=1))
        if distance[i] >= 65 and len(chosen) < 16:
            add(i)
    if not chosen:
        add(np.argmin(np.linalg.norm(uv - uv.mean(axis=0), axis=1)))
    while len(chosen) < 16 and distance.max() >= 85:
        add(np.argmax(distance))
    return {f"P{k}": xy[i].tolist() for k, i in enumerate(chosen, 1)}


def navigation_birdseye(occupied, known, reachable, lower_xy, resolution, size, pixels, semantic, robot,
                       samples, labels):
    """Paint planner cells at the same map coordinates and scale as the RGB view."""
    cells = np.zeros((*known.shape, 3), dtype=np.uint8)
    unknown = (216, 220, 225)
    cells[:] = unknown
    cells[known] = (250, 248, 241)
    cells[reachable] = (175, 223, 205)
    cells[occupied] = (204, 147, 115)
    cells[occupied & ~binary_erosion(occupied)] = (144, 82, 57)
    raster = Image.fromarray(cells.transpose(1, 0, 2))
    corner, adjacent = pixels([[*lower_xy, 0], [lower_xy[0] + resolution, lower_xy[1], 0]])
    step = adjacent[0] - corner[0]
    image = raster.transform(size, Image.Transform.AFFINE,
                             (1 / step, 0, -corner[0] / step, 0, -1 / step, corner[1] / step),
                             resample=Image.Resampling.NEAREST, fillcolor=unknown)
    if len(semantic.points):
        uv = np.rint(pixels(semantic.points)).astype(int)
        ImageDraw.Draw(image).point(uv.ravel().tolist(), fill="#c78624")
    draw = ImageDraw.Draw(image)
    if len(samples):
        for x, y in pixels(np.column_stack((samples, np.zeros(len(samples))))):
            draw.ellipse((x-2, y-2, x+2, y+2), fill="#367b78")
    boxes = draw_map_annotations(image, pixels, semantic, robot)
    for name, xy in labels.items():
        x, y = np.rint(pixels([[*xy, 0]])[0]).astype(int)
        # Leave the dot at the exact target and offset the badge to preserve object names.
        w, h = 40, 21
        for dx, dy in ((5,-h-3), (5,4), (-w-5,-h-3), (-w-5,4), (5,-2*h-4)):
            l = int(np.clip(x+dx, 0, size[0]-w))
            t = int(np.clip(y+dy, 0, size[1]-h))
            if all(l+w < a or b < l or t+h < c or d < t for a,c,b,d in boxes):
                break
        boxes.append((l,t,l+w,t+h))
        draw.line((x,y,int(np.clip(x,l,l+w)),int(np.clip(y,t,t+h))), fill="#18495e", width=2)
        draw.ellipse((x-3,y-3,x+3,y+3), fill="#16485e", outline="white")
        badge = Image.new("RGB", (25, 13), "#16485e")
        ink = ImageDraw.Draw(badge)
        a, b, c, d = ink.textbbox((0, 0), name)
        ink.text(((25-c-a)//2, (13-d-b)//2), name, fill="white")
        image.paste(badge.resize((w,h), Image.Resampling.NEAREST), (l,t))
    return image
