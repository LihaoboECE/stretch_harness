"""Episode-local height hint from measured closing poses."""
from zipfile import BadZipFile

import numpy as np
from scipy.ndimage import convolve, distance_transform_edt, label


def support_hint(xyz, points):
    """Compare local support around a measured point, without moving the requested target."""
    center = np.asarray(xyz, dtype=float)
    # Slightly wider cells than the 4 cm voxels reduce holes from grid misalignment.
    step, mid = .05, 12
    delta = points - center
    cells = np.rint(delta[:, :2] / step).astype(int) + mid
    nearby = ((cells > 0) & (cells < 2 * mid)).all(axis=1)
    flat = nearby & (abs(delta[:, 2]) <= .015)
    if flat.sum() < 12:
        return None
    grid = np.zeros((2 * mid + 1, 2 * mid + 1), dtype=bool)
    grid[tuple(cells[flat].T)] = True
    # Fill isolated sampling holes, leaving sustained breaks in support.
    neighbors = convolve(grid.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), mode="constant")
    surface = grid | (neighbors >= 7)
    above = nearby & (delta[:, 2] > .025) & (delta[:, 2] < .30)
    surface[tuple(cells[above].T)] = False
    regions, _ = label(surface)
    source = regions[mid, mid]
    if not source:
        return None
    margin = np.maximum(0, distance_transform_edt(regions == source) - .5) * step
    distances = np.linalg.norm(delta[flat, :2], axis=1)
    values = margin[tuple(cells[flat].T)]
    usable = distances <= .24
    if not usable.any():
        return None
    # Prefer an equally good nearby sample to a larger arm excursion.
    best = np.argmax(np.where(usable, values - .12 * distances, -1))
    hint = dict(at_point_m=round(float(margin[mid, mid]), 3))
    if values[best] >= .08 and values[best] - margin[mid, mid] >= step - 1e-6:
        hint.update(interior_xyz_m=points[flat][best].astype(float).round(4).tolist(),
                    interior_margin_m=round(float(values[best]), 3))
    return hint


def read_geometry(path):
    try:
        with np.load(path, allow_pickle=False) as data:
            return data["geometry_points"]
    except (OSError, KeyError, ValueError, BadZipFile):
        return np.empty((0, 3))


def placement_reference(xyz, points):
    """Estimate the pickup plane from a broad horizontal patch around the closing hand."""
    x, y, z = xyz
    ref = {"gripper_z_m": round(z, 4)}
    px, py, heights = points.T
    r2 = (px - x)**2 + (py - y)**2
    patch = points[(r2 >= .07**2) & (r2 <= .25**2) & (heights <= z) & (heights >= z - .4)]
    if len(patch) < 10:
        return ref
    bins, counts = np.unique(np.rint(patch[:, 2] / .01), return_counts=True)
    plane = patch[np.abs(patch[:, 2] - bins[counts.argmax()] * .01) <= .015]
    if len(plane) >= 10 and len(plane) > len(patch) / 2 and np.ptp(plane[:, :2], axis=0).min() >= .16:
        surface = float(np.median(plane[:, 2]))
        ref.update(source_surface_z_m=round(surface, 4), offset_m=round(z - surface, 4))
    return ref


class PlacementHeight:
    def __init__(self, map_file):
        self.map_file = map_file
        self.reference = None

    def annotate(self, state):
        if self.reference:
            state["placement_reference"] = self.reference
        else:
            state.pop("placement_reference", None)

    def update(self, outcome):
        if self.reference and "point_xyz" in outcome:
            hint = support_hint(outcome["point_xyz"], read_geometry(self.map_file))
            if hint:
                outcome["support_margin"] = hint
        for change in outcome.get("opening_changes", []):
            if change.get("opening"):
                self.reference = None
            elif change.get("closing") and self.reference is None:
                # Keep the pickup height across tightening and lift.
                xyz = change["measured_xyz_m"]
                self.reference = placement_reference(xyz, read_geometry(self.map_file))
