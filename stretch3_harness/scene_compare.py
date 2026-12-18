"""Compare one mapped instance with fresh camera rays. No simulator access."""
from copy import copy
from hashlib import blake2b

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
from scipy.spatial import cKDTree

from .rpc import encode_image, png


def revision(points):
    return blake2b(points.tobytes(), digest_size=12).hexdigest()


def support_plane(points, scene, voxel):
    """Find a horizontal surface under a small, finely sampled object."""
    if len(points) < 30 or not len(scene) or voxel > .012:
        return None
    center = np.median(points, axis=0)
    low = np.percentile(points[:, 2], 3)
    if center[2] - low < .02:
        return None
    radial = np.linalg.norm(scene[:, :2] - center[:2], axis=1)
    ring = (radial > .06) & (radial < .28) & (np.abs(scene[:, 2] - low) < .008)
    if ring.sum() < 12:
        return None
    height = np.median(scene[ring, 2])
    plane = np.abs(scene[:, 2] - height) <= .002
    if (plane & ring).sum() < .7 * ring.sum():
        return None
    return height, ring & plane, cKDTree(scene[plane, :2])


def on_support(points, plane):
    if plane is None:
        return np.zeros(len(points), bool)
    height, _, tree = plane
    return (np.abs(points[:, 2] - height) < .003) & (tree.query(points[:, :2])[0] < .06)


def support_leaks(points, rgb, scene_rgb, voxel, plane):
    """Flag a minority on a broad horizontal support with contrasting chromaticity."""
    empty = np.zeros(len(points), bool)
    if plane is None:
        return empty
    height, ring, _ = plane

    def chroma(colors):
        return colors / np.maximum(colors.max(axis=1, keepdims=True), 1)

    colors = chroma(rgb)
    main = np.median(colors[points[:, 2] > height + .01], axis=0)
    background = np.median(chroma(scene_rgb[ring]), axis=0)
    difference = np.linalg.norm(colors - main, axis=1)
    similar = np.linalg.norm(colors - background, axis=1)
    # Protect the projected footprint of the observed body, including the base.
    body = points[:, 2] > height + .01
    outside = cKDTree(points[body, :2]).query(points[:, :2])[0] > max(.006, 1.5 * voxel)
    suspect = on_support(points, plane) & outside & (difference > .32)
    suspect &= (similar < difference + .15)
    return suspect if suspect.mean() < .2 else empty


def compare_view(world, obs, panorama, camera, name, points, voxel, support, plane, *, summary_only=False):
    """Project into native RGB-D. Never use the map-filled panorama as live evidence."""
    rgb, depth, K, pose = world._camera_view(obs, camera)
    h, w = depth.shape
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    ids = np.flatnonzero((local[:, 2] > .01) & (local[:, 2] <= world.geometry.max_depth))
    uv = local[ids] @ K.T
    x, y = np.rint(uv[:, :2] / uv[:, 2:]).astype(int).T
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y, ids = x[inside], y[inside], ids[inside]
    if not len(ids):
        return None
    order = np.argsort(local[ids, 2])
    index = order[np.unique((y * w + x)[order], return_index=True)[1]]
    x, y, ids = x[index], y[index], ids[index]
    xyz, valid = world._surface_xyz(depth, K, pose)
    valid &= panorama.reliable
    ok = valid[y, x]
    z = local[ids, 2]
    tol = float(np.clip(1.6 * voxel, .006, .018))
    delta = depth[y, x] - z
    nearer = ok & (delta < -tol)
    exposed = ok & (delta > tol)
    aligned = ok & (np.abs(delta) <= tol)
    report = dict(projected=len(ids), valid=int(ok.sum()), nearer=int(nearer.sum()),
                  exposed=int(exposed.sum()), tolerance_m=tol, mask="unconfirmed")
    marked = rgb.copy()
    marked[y[nearer], x[nearer]] = (190, 125, 255)
    marked[y[exposed], x[exposed]] = (255, 63, 55)
    # Ignore isolated distant projections when prompting the instance decoder.
    bounds = np.percentile(np.column_stack((x, y)), [3, 97], axis=0)
    lo, hi = bounds
    margin = np.maximum(.15 * (hi - lo), 3)
    box = np.clip(np.r_[lo - margin, hi + margin] / [w, h, w, h], 0, 1)
    missing = np.zeros_like(valid)
    surplus = np.zeros(len(points), bool)
    confirmed = np.zeros(len(points), bool)
    score = 0.
    if ok.sum() >= 12 and max(hi - lo) >= 6:
        candidates = world._sam_candidates(rgb, name, box=box.tolist())
        if len(candidates) == 1:
            mask, score = candidates[0]
            mask = mask.astype(bool)
            supported = mask[y, x] & aligned
            measured = mask & valid
            # Prevent an empty, unrelated or full-frame mask from erasing a target.
            if (supported.sum() >= max(5, .2 * aligned.sum()) and measured.sum() >= 10
                    and mask.sum() < .8 * h * w):
                confirmed[ids[supported]] = True
                outside = ~binary_dilation(mask, iterations=2)[y, x]
                surplus[ids[(aligned & outside) | exposed]] = True
                distances = cKDTree(points).query(xyz[measured])[0]
                # A fresh silhouette may include tabletop pixels around a rim.
                # Keep these ambiguous pixels out of both fill and missing counts.
                gaps = distances > tol
                ambiguous = on_support(xyz[measured][gaps], plane)
                gaps[gaps] = ~ambiguous
                missing[measured] = gaps
                report["ambiguous_support"] = int(ambiguous.sum())
                report.update(mask="matched", mask_valid=int(measured.sum()), missing=int(missing.sum()),
                              extra=int(surplus.sum()), supported=int(supported.sum()))
                marked[mask & ~binary_erosion(mask)] = (84, 245, 154)
                marked[missing] = (0, 201, 255)
                extra = surplus[ids]
                marked[y[extra], x[extra]] = (255, 63, 55)
    leak = support[ids] & aligned
    marked[y[leak], x[leak]] = (255, 152, 36)
    view = dict(K=K.tolist(), pose=pose.tolist(), width=w, height=h,
                crop=np.r_[np.maximum(lo - 2 * margin, 0), np.minimum(hi + 2 * margin, [w, h])].astype(int).tolist())
    return dict(report=report, camera=view, live=None if summary_only else encode_image(png(rgb)),
                overlay=None if summary_only else encode_image(png(marked)),
                confirmed=confirmed, surplus=surplus, exposed=points[ids[exposed]], missing=xyz[missing],
                foreground=xyz[y[nearer], x[nearer]],
                addition=(xyz[missing], rgb[missing], float(score)))


def compare_object(world, frames, panoramas, name, *, summary_only=False):
    obj = world.query_object(name)
    selected = world.semantic.labels == name
    points, colors = world.semantic.points[selected], world.semantic.rgb[selected]
    voxel = obj["voxel_size_m"]
    scene, scene_rgb = world.geometry_points()
    plane = support_plane(points, scene, voxel)
    support = support_leaks(points, colors, scene_rgb, voxel, plane)
    comparisons = {}
    for camera, obs in frames.items():
        view = compare_view(world, obs, panoramas[camera], camera, name, points, voxel, support, plane,
                            summary_only=summary_only)
        if view:
            comparisons[camera] = view
    confirmed = np.zeros(len(points), bool)
    extra = np.zeros(len(points), bool)
    issues = dict(support=points[support])
    for view in comparisons.values():
        confirmed |= view["confirmed"]
        extra |= view["surplus"]
    # Cross-camera support overrides an individual view's negative evidence.
    extra &= ~confirmed
    issues["extra"] = points[extra]
    # Use the live surface on occluded rays, not the hidden map point behind it.
    # This is observation evidence only and never a proposed map edit.
    for key in ("missing", "exposed", "foreground"):
        groups = [view[key] for view in comparisons.values() if len(view[key])]
        issues[key] = np.unique(np.floor(np.vstack(groups) / .004), axis=0) * .004 + .002 if groups else np.empty((0, 3))
    report = dict(name=name, revision=revision(points), support_candidates=int(support.sum()),
                  extra_candidates=int(extra.sum()), views={cam: v["report"] for cam, v in comparisons.items()})
    report["regions_m"] = {k: np.percentile(v, [5, 95], axis=0).round(4).tolist()
                           for k, v in issues.items() if len(v)}
    if support.any() and (~support).any():
        report["support_mean_bias_m"] = (points.mean(0) - points[~support].mean(0)).round(5).tolist()
    payload = dict(report=report, views={cam: {k: v[k] for k in ("camera", "live", "overlay")}
                                       for cam, v in comparisons.items()},
                   issues={k: v.round(5).tolist() for k, v in issues.items() if len(v)})
    additions = [view["addition"] for view in comparisons.values() if len(view["missing"])]
    edits = dict(revision=report["revision"], support=support, extra=extra, additions=additions)
    return ({"report": report} if summary_only else payload), edits


def repair_object(world, name, edits, mode, center_m=None, radius_m=None):
    """Apply only evidence from the current comparison, with an optional spatial limit."""
    world.query_object(name)
    if world.carry and world.carry.name == name:
        raise ValueError("Tracked grasp surface is protected until release.")
    if name in world.unverified:
        raise ValueError("Reobserve the released object with sam3 before local repairs.")
    indices = np.flatnonzero(world.semantic.labels == name)
    points = world.semantic.points[indices]
    if revision(points) != edits["revision"]:
        raise ValueError("Map changed since comparison. Inspect the next snapshot.")
    if (center_m is None) != (radius_m is None):
        raise ValueError("Specify both center_m and radius_m or neither.")

    def region(p):
        return np.ones(len(p), bool) if center_m is None else np.linalg.norm(p - center_m, axis=1) <= radius_m

    if mode not in ("support", "extra", "fill", "reconcile"):
        raise ValueError("Choose support, extra, fill or reconcile.")
    if mode == "reconcile":
        # Apply both edits against the same revision. Large discrepancies
        # require a new view or an explicit replacement by the operator.
        prune = edits["extra"] | edits["support"]
        if prune.sum() > len(points) / 3:
            return dict(name=name, updated=False, status="inspect_changed_surface")
        removed = indices[prune]
    else:
        removed = indices[region(points) & edits[mode]] if mode != "fill" else indices[:0]
    surfaces = []
    if mode in ("fill", "reconcile"):
        for xyz, rgb, score in edits["additions"]:
            keep = region(xyz)
            if keep.any():
                surfaces.append((xyz[keep], rgb[keep], np.full(keep.sum(), name, object), np.full(keep.sum(), score)))
    if not len(removed) and not surfaces:
        return dict(name=name, updated=False, status="no_evidence_in_region")
    if len(removed) >= len(points):
        raise ValueError("Local repair cannot erase a complete object.")
    if surfaces:
        world._fuse_surfaces([removed], surfaces)
    else:
        # A deletion must preserve every other instance and carried row verbatim.
        cloud = copy(world.semantic)
        keep = np.ones(len(cloud.points), dtype=bool)
        keep[removed] = False
        cloud.keep_points(keep)
        cloud.update_centers()
        world.save(semantic=cloud)
        world.semantic = cloud
        world.semantic_count += 1
    count = int((world.semantic.labels == name).sum())
    return dict(name=name, updated=True, mode=mode, removed=len(removed), point_count=count,
                added_voxels=count - len(points) + len(removed), center=world.semantic.centers[name].tolist())
