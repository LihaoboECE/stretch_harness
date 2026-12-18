"""Contact geometry in the grasp frame. Estimates use only the selected map surface."""
import numpy as np


def round_section(points, height):
    """Fit a round wall across the pads, allowing uneven sampling around the arc."""
    band = points[np.abs(points[:, 2] - height) <= .01, :2]
    if len(band) < 16:
        return None
    # Suppress distant segmentation specks without assuming the mean is the axis.
    origin = np.median(band, axis=0)
    xy = band - origin
    radii = np.linalg.norm(xy, axis=1)
    xy = xy[radii <= 2.5 * np.percentile(radii, 85)]
    if len(xy) < 16:
        return None
    fit = np.linalg.lstsq(np.c_[2 * xy, np.ones(len(xy))], (xy * xy).sum(axis=1), rcond=None)[0]
    radial = xy - fit[:2]
    distances = np.linalg.norm(radial, axis=1)
    radius = np.median(distances)
    error = np.sqrt(np.mean((distances - radius) ** 2))
    angles = np.sort(np.arctan2(radial[:, 1], radial[:, 0]))
    arc = 2 * np.pi - np.diff(np.r_[angles, angles[0] + 2 * np.pi]).max()
    # A tiny arc, sparse corners or a flat face cannot determine the opposing wall.
    if (radius < .005 or error > min(.002, .045 * radius) or arc < np.deg2rad(130)
            or len(np.unique(np.floor(angles / np.deg2rad(15)))) < 8
            or radial[:, 1].min() > -.8 * radius or radial[:, 1].max() < .8 * radius):
        return None
    return origin + fit[:2], radius, error


def wall_contacts(pads, center, radius):
    """Closest points of the oriented pad boxes to a circular section at pad height."""
    contacts, gaps, margins = [], [], []
    for pad, half in pads.values():
        delta = np.r_[center, pad[2, 3]] - pad[:3, 3]
        box_point = np.clip(delta @ pad[:3, :3], -half, half)
        nearest = pad[:3, 3] + pad[:3, :3] @ box_point
        # Local box Z is the thickness of the SG3 pad.
        margins.append(min(half[:2] - np.abs(box_point[:2])))
        radial = nearest[:2] - center
        length = np.linalg.norm(radial)
        gaps.append(length - radius)
        contacts.append(np.r_[center + radius * radial / max(length, 1e-9), nearest[2]])
    return np.array(contacts), np.array(gaps), min(margins)


def midpoint(pads):
    return np.mean([pad[:3, 3] for pad, _ in pads.values()], axis=0)


def fit_cost(offset, radius, gaps, span, margin):
    # Geometric ranking only. Reward opposition and broad pad support, penalize
    # asymmetric contact, penetration, an open gap, and off-axis pinches.
    return float(np.linalg.norm(offset) + 2 * np.max(np.abs(gaps)) + abs(gaps[0] - gaps[1])
                 + 2 * radius * (1 - span) + 2 * max(0., .006 - margin))


def alignment(offset, radius):
    if abs(offset[0]) > .35 * radius:
        return "shallow" if offset[0] > 0 else "deep"
    return "off_center" if abs(offset[1]) > .15 * radius else "near_center"


def first_touch(pads_at, radius, axis_at):
    """Search for onset of contact. Return no solution for a miss or excessive width."""
    low, high = 0., 1.
    for _ in range(10):
        fraction = (low + high) / 2
        pair = pads_at(fraction)
        mid = midpoint(pair)[:2]
        axis = axis_at(mid)
        tips, signed, edge = wall_contacts(pair, axis, radius)
        if signed.min() > 0:
            high = fraction
        else:
            low = fraction
    if abs(signed.min()) < .001:
        return fraction, mid, axis, tips, signed, edge


def contact_fit(points, frame, pads, pads_at):
    """Estimate the current fit and an alternative at the same height and orientation."""
    if len(pads) != 2 or not len(points):
        return None
    local = (points - frame[:3, 3]) @ frame[:3, :3]
    mid = midpoint(pads)
    if np.min(np.linalg.norm(local - mid, axis=1)) > .13:
        return None
    section = round_section(local, mid[2])
    if section is None:
        return None
    center, radius, error = section
    contacts, gaps, margin = wall_contacts(pads, center, radius)

    def world(xyz):
        return (xyz @ frame[:3, :3].T + frame[:3, 3]).round(5).tolist()

    def span(pair):
        return np.linalg.norm(pair[0, :2] - pair[1, :2]) / (2 * radius)

    offset = center - mid[:2]
    result = dict(section_center_m=world(np.r_[center, mid[2]]), radius_m=round(float(radius), 5),
                  fit_rms_m=round(float(error), 5), center_minus_pad_mid_xy_m=offset.round(5).tolist(),
                  wall_points_m=world(contacts), signed_gaps_m=gaps.round(5).tolist(),
                  contact_span_ratio=round(float(span(contacts)), 3), pad_edge_margin_m=round(float(margin), 5),
                  cost_m=round(fit_cost(offset, radius, gaps, span(contacts), margin), 5))
    # Search near the axis for opposing first contacts. The midpoint moves
    # backwards during closure, and a perfectly centred box can contact on its edge.
    best = None
    for depth in np.linspace(-.3, .3, 7) * radius:
        shift = np.array([depth, 0.])
        trial = first_touch(pads_at, radius, lambda mid: mid + shift)
        if trial is None:
            continue
        fraction, _, axis, tips, signed, edge = trial
        if signed.max() > .001:
            continue
        cost = fit_cost(shift, radius, signed, span(tips), edge)
        if best is None or cost < best[0]:
            best = cost, axis, fraction
    if best is None:
        result["alignment"] = "outside_opening_range"
        return result
    _, axis, fraction = best
    result["contact_hint"] = dict(xyz_m=world(np.r_[center - axis, 0.]), open_fraction=round(fraction, 4))
    result["alignment"] = alignment(offset, radius)
    if gaps.min() > .001:
        trial = first_touch(pads_at, radius, lambda mid: center)
        if trial:
            f, touch_mid, _, _, signed, _ = trial
            result["fixed_pose_first_touch"] = dict(
                alignment=alignment(center - touch_mid, radius), open_fraction=round(f, 4),
                other_gap_m=round(float(signed.max()), 5), center_minus_pad_mid_xy_m=(center - touch_mid).round(5).tolist())
        else:
            result["fixed_pose_first_touch"] = dict(alignment="no_predicted_contact")
    return result
