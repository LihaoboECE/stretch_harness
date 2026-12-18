"""Local surface support and wrist-view direction from measured map geometry."""

import numpy as np
from scipy.spatial import cKDTree


def wrist_view_novelty_deg(center, camera_origins):
    """Smallest angle of the latest object-to-camera ray to an earlier wrist ray."""
    if len(camera_origins) < 2:
        return None
    rays = np.asarray(camera_origins) - center
    lengths = np.linalg.norm(rays, axis=1)
    usable = lengths > 1e-6
    if not usable[-1] or not usable[:-1].any():
        return None
    directions = rays[usable] / lengths[usable, None]
    cosines = directions[:-1] @ directions[-1]
    return float(np.degrees(np.arccos(np.clip(cosines.max(), -1, 1))))


def surface_continuity(points, voxel_size):
    """Fraction of all retained points surrounded on a locally resolved surface."""
    counts = {"interior_points": 0, "boundary_points": 0, "unresolved_points": len(points)}
    if len(points) < 7:
        return {"score": None, **counts}
    # Use a bounded neighbourhood so a distant patch cannot fill a local gap.
    dist, indices = cKDTree(points).query(points, k=min(13, len(points)),
                                         distance_upper_bound=2.5 * voxel_size)
    valid = np.isfinite(dist) & (dist > 1e-8)
    offsets = points[np.minimum(indices, len(points) - 1)] - points[:, None, :]
    offsets[~valid] = 0
    # Fit a tangent plane through each query point. Line-like or volumetric
    # neighbourhoods have no reliable tangent plane at this resolution.
    values, axes = np.linalg.eigh(offsets.transpose(0, 2, 1) @ offsets)
    resolved = ((valid.sum(axis=1) >= 6) & (values[:, 1] > 0.1 * values[:, 2])
                & (values[:, 0] <= 0.35 * values[:, 1]))
    xy = offsets @ axes[:, :, 1:]
    angles = np.arctan2(xy[:, :, 1], xy[:, :, 0])
    valid &= np.linalg.norm(xy, axis=2) > 1e-8
    resolved &= valid.sum(axis=1) >= 6
    # Repeat a valid angle in unused slots, then include the circular wrap gap.
    first = np.argmax(valid, axis=1)
    angles = np.sort(np.where(valid, angles, angles[np.arange(len(points)), first, None]), axis=1)
    gaps = np.diff(angles, axis=1, append=angles[:, :1] + 2 * np.pi)
    interior = resolved & (gaps.max(axis=1) < 2 * np.pi / 3)
    n_resolved = int(resolved.sum())
    n_interior = int(interior.sum())
    return {"score": n_interior / len(points) if n_resolved else None,
            "interior_points": n_interior, "boundary_points": n_resolved - n_interior,
            "unresolved_points": len(points) - n_resolved}
