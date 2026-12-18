"""Pixel labels and a sparse, text-labelled point cloud. No model dependencies."""

from __future__ import annotations

import numpy as np


def merge_masks(shape, predictions):
    """Assign overlapping pixels to the highest-scoring mask; ties keep the first."""
    labels = np.full(shape, None, dtype=object)
    scores = np.zeros(shape, dtype=np.float32)
    for name, mask, score in predictions:
        selected = mask & (score > scores)
        labels[selected] = name
        scores[selected] = score
    return labels, scores


class TextPointCloud:
    """Keep the latest named point per (spatial voxel, text)."""

    def __init__(self, voxel_size=0.05):
        self.voxel_size = voxel_size
        self.object_voxel_sizes = {}
        self.points = np.empty((0, 3), dtype=np.float32)
        self.rgb = np.empty((0, 3), dtype=np.uint8)
        self.labels = np.empty(0, dtype=object)
        self.scores = np.empty(0, dtype=np.float32)
        self.obs_ids = np.empty(0, dtype=np.int64)
        self.used_names = set()
        self.renames = {}
        self.centers = {}

    def voxel_size_for(self, name):
        return self.object_voxel_sizes.get(name, self.voxel_size)

    def update_centers(self):
        """Centroids of the currently retained surface points, in world metres."""
        self.centers = object_centers(self.points, self.labels)

    def rename(self, changes):
        """Rename all retained points, including surfaces outside the current view."""
        if not changes:
            return
        targets = [new.casefold() for new in changes.values()]
        reserved = {name.casefold() for name in self.used_names | set(self.labels)}
        if len(targets) != len(set(targets)) or any(name in reserved for name in targets):
            raise ValueError("A renamed object must have an unused name")
        for old, new in changes.items():
            self.labels[self.labels == old] = new
            if old in self.object_voxel_sizes:
                self.object_voxel_sizes[new] = self.object_voxel_sizes.pop(old)
            self.renames = {key: new if value == old else value
                            for key, value in self.renames.items()}
            self.renames[old] = new
            self.used_names.update((old, new))
        self.update_centers()

    def visible_objects(self, depth, intrinsics, pose, max_depth):
        """Project depth-consistent old surfaces into the current RGB image."""
        indices, pixels, z = self._project(depth.shape, intrinsics, pose, max_depth)
        observed = depth[pixels[:, 1], pixels[:, 0]]
        on_surface = np.isfinite(observed) & (observed > 0.01) & (np.abs(observed - z) <= 0.1)
        indices, pixels = indices[on_surface], pixels[on_surface]
        height, width = depth.shape
        objects = []
        for name in np.unique(self.labels[indices]):
            support = np.unique(pixels[self.labels[indices] == name], axis=0)
            lower, upper = support.min(axis=0), support.max(axis=0) + 1
            objects.append({
                "name": name,
                "bbox": [float(lower[0] / width), float(lower[1] / height),
                         float(upper[0] / width), float(upper[1] / height)],
                "pixels": support,
            })
        return objects

    def _project(self, shape, intrinsics, pose, max_depth):
        camera_points = (self.points - pose[:3, 3]) @ pose[:3, :3]
        z = camera_points[:, 2]
        indices = np.flatnonzero((z > 0.01) & (z <= max_depth))
        projected = camera_points[indices] @ intrinsics.T
        pixels = np.floor(projected[:, :2] / projected[:, 2:3]).astype(np.int64)
        height, width = shape
        inside = (
            (pixels[:, 0] >= 0) & (pixels[:, 0] < width)
            & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
        )
        indices, pixels = indices[inside], pixels[inside]
        return indices, pixels, z[indices]

    def clear_visible(self, depth, intrinsics, pose, max_depth):
        """Refresh visible surfaces; preserve points outside the view or behind occluders.

        Follows the depth visibility rule in stretch.utils.voxel.clear_points.
        Text arrays are filtered together with XYZ so labels stay aligned.
        """
        indices, pixels, z = self._project(depth.shape, intrinsics, pose, max_depth)
        observed = depth[pixels[:, 1], pixels[:, 0]]
        visible = np.isfinite(observed) & (observed > 0.01) & (observed >= z - 0.1)
        keep = np.ones(len(self.points), dtype=bool)
        keep[indices[visible]] = False
        self.keep_points(keep)
        self.update_centers()

    def keep_points(self, keep):
        """Apply the same mask or indices to all aligned point attributes."""
        for key in ("points", "rgb", "labels", "scores", "obs_ids"):
            setattr(self, key, getattr(self, key)[keep])

    def add(self, points, rgb, labels, scores, obs_id):
        labelled = np.not_equal(labels, None)
        points, rgb, labels, scores = points[labelled], rgb[labelled], labels[labelled], scores[labelled]
        self.used_names.update(labels)
        self.points = np.concatenate((self.points, points))
        self.rgb = np.concatenate((self.rgb, rgb))
        self.labels = np.concatenate((self.labels, labels))
        self.scores = np.concatenate((self.scores, scores))
        self.obs_ids = np.concatenate((self.obs_ids, np.full(len(points), obs_id)))

        # Text is categorical: never average labels.
        names, label_ids = np.unique(self.labels, return_inverse=True)
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            sizes = np.asarray([self.voxel_size_for(name) for name in names], dtype=self.points.dtype)
            cells = np.floor(self.points / sizes[label_ids, None])
        if not np.all(np.isfinite(sizes) & (sizes > 0)) or not np.all(np.abs(cells) < 2**63):
            raise ValueError("Voxel size outside the representable range for these map coordinates")
        voxels = cells.astype(np.int64)
        keys = np.column_stack((voxels, label_ids))
        _, reversed_indices = np.unique(keys[::-1], axis=0, return_index=True)
        keep = len(keys) - 1 - reversed_indices
        self.keep_points(keep)
        self.update_centers()


def object_centers(points, labels):
    """One center per name; unlabelled geometry has no object center."""
    named = np.not_equal(labels, None)
    names, inverse, counts = np.unique(labels[named], return_inverse=True, return_counts=True)
    sums = np.zeros((len(names), 3), dtype=np.float64)
    np.add.at(sums, inverse, points[named])
    return {name: center for name, center in zip(names, sums / counts[:, None])}
