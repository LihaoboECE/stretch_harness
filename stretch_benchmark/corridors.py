"""Generate candidate corridors. Only the full 3D sweep can authorize a drive."""
from heapq import heappop, heappush
from math import hypot

import numpy as np
from scipy.ndimage import distance_transform_edt


def astar(cost, start, end, cancel):
    """Eight-connected A* with a Euclidean lower bound and no corner cutting."""
    queue = [(0., 0., start)]
    parent, best = {start: None}, {start: 0.}
    moves = [(i, j, hypot(i, j)) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
    while queue:
        if cancel.is_set():
            raise InterruptedError("Navigation cancelled")
        _, g, node = heappop(queue)
        if g > best[node]:
            continue
        if node == end:
            route = []
            while node is not None:
                route.append(node)
                node = parent[node]
            return route[::-1]
        x, y = node
        for i, j, length in moves:
            a, b = x+i, y+j
            if not (0 <= a < cost.shape[0] and 0 <= b < cost.shape[1]):
                continue
            if i and j and not np.isfinite(cost[x, b] + cost[a, y]):
                continue
            score = g + length * cost[a, b]
            if score < best.get((a, b), float("inf")):
                parent[a, b], best[a, b] = node, score
                heappush(queue, (score + hypot(end[0]-a, end[1]-b), score, (a, b)))
    return []


def simplify(points, tolerance):
    if len(points) <= 2:
        return list(points)
    d = points[-1] - points[0]
    offset = points - points[0]
    fraction = np.clip(offset @ d / max(d @ d, 1.e-9), 0., 1.)
    errors = np.linalg.norm(offset - fraction[:, None] * d, axis=1)
    k = int(errors.argmax())
    if errors[k] <= tolerance:
        return [points[0], points[-1]]
    return simplify(points[:k+1], tolerance)[:-1] + simplify(points[k:], tolerance)


def corridors(scene, base, goal, conflicts, cancel):
    """Bias later searches away from failed body poses, including overhead conflicts."""
    cells = scene.cells(np.array([base[:2], goal[:2]]))
    if np.array_equal(*cells):
        return
    step = scene.step
    margin = int(np.ceil(15 / step))
    lower = np.maximum(0, cells.min(0) - margin)
    upper = cells.max(0) + margin + 1
    crop = tuple(slice(a, b) for a, b in zip(lower, upper))
    free = scene.known[crop] & ~scene.blocked[crop]
    start, end = map(tuple, cells - lower)
    clearance = distance_transform_edt(free) * step
    # Prefer broad corridors, but allow the asymmetric base to approach a table.
    cost = 1. + 6. * np.maximum(0., 1-clearance/.37)**2
    cost[~free] = np.inf
    xx, yy = np.ogrid[:cost.shape[0], :cost.shape[1]]
    seen = set()
    for attempt in range(5):
        # The caller appends the first failing pose of each checked curve.
        for hit in conflicts:
            if "base_xyt" not in hit:
                continue
            xy = np.array(hit["base_xyt"][:2])
            if "obstacle" in hit:
                xy = .75 * xy + .25 * np.array(hit["obstacle"][:2])
            x, y = (xy - scene.origin) / step - lower - .5
            radius = (.30 + .08 * attempt) / step
            cost += 9. * np.maximum(0., 1-((xx-x)**2+(yy-y)**2)/radius**2)**2
        conflicts.clear()
        route = astar(cost, start, end, cancel)
        if not route:
            return
        points = scene.origin + (np.array(route) + lower + .5) * step
        points[0], points[-1] = base[:2], goal[:2]
        for tolerance in (.11, .045):
            via = simplify(points, tolerance)[1:-1]
            waypoints = []
            last = base[:2]
            for p in via:
                if min(np.linalg.norm(p-last), np.linalg.norm(p-goal[:2])) >= .055:
                    waypoints.append(tuple(p))
                    last = p
            key = tuple(waypoints)
            if key and key not in seen:
                seen.add(key)
                yield [list(p) for p in key]
        if not conflicts:
            return
