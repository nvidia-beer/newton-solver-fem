# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Float64 reference distances and the folded block of cubes that the tests of self-contact share."""

import itertools

import numpy as np

SPACING = 0.02
GAP = 0.005


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def point_segment_distance(p, a, b):
    side = b - a
    t = np.clip(dot(p - a, side) / dot(side, side), 0.0, 1.0)
    return np.linalg.norm(p - a - t[..., None] * side, axis=-1)


def point_triangle_distance(p, a, b, c):
    """Float64 distance: the height above the plane where the foot lies inside the triangle, else the nearest side."""
    normal = np.cross(b - a, c - a)
    area = dot(normal, normal)
    u = dot(np.cross(b - p, c - p), normal) / area
    v = dot(np.cross(c - p, a - p), normal) / area
    height = np.abs(dot(p - a, normal)) / np.sqrt(area)
    sides = np.minimum(
        np.minimum(point_segment_distance(p, a, b), point_segment_distance(p, b, c)),
        point_segment_distance(p, c, a),
    )
    return np.where((u >= 0.0) & (v >= 0.0) & (u + v <= 1.0), np.minimum(height, sides), sides)


def segment_segment_distance(a0, a1, b0, b1):
    """Float64 distance: the distance of the lines where both feet lie inside the segments, else the nearest end."""
    da, db, r = a1 - a0, b1 - b0, a0 - b0
    normal = np.cross(da, db)
    area = dot(normal, normal)
    skew = area > 1.0e-12 * dot(da, da) * dot(db, db)
    safe = np.where(skew, area, 1.0)
    s = -dot(np.cross(r, db), normal) / safe
    t = -dot(np.cross(r, da), normal) / safe
    lines = np.abs(dot(r, normal)) / np.sqrt(safe)
    ends = np.minimum(
        np.minimum(point_segment_distance(a0, b0, b1), point_segment_distance(a1, b0, b1)),
        np.minimum(point_segment_distance(b0, a0, a1), point_segment_distance(b1, a0, a1)),
    )
    return np.where(skew & (s >= 0.0) & (s <= 1.0) & (t >= 0.0) & (t <= 1.0), np.minimum(lines, ends), ends)


def block(cells):
    """Return (positions, tetrahedra) of a block of cubes of side SPACING, each split into six positive tetrahedra."""
    index = np.arange(np.prod(np.add(cells, 1))).reshape(np.add(cells, 1))
    positions = SPACING * np.stack(np.unravel_index(index.ravel(), index.shape), axis=1).astype(np.float64)
    tetrahedra = []
    for cube in np.ndindex(*cells):
        for order in itertools.permutations(range(3)):
            corner = np.array(cube)
            path = [index[tuple(corner)]]
            for axis in order:
                corner[axis] += 1
                path.append(index[tuple(corner)])
            if np.linalg.det(positions[path[1:]] - positions[path[0]]) < 0.0:
                path[2], path[3] = path[3], path[2]
            tetrahedra.append(path)
    return positions, np.array(tetrahedra, dtype=np.int32)


def folded(positions, fold_at):
    """Fold a sheet lying in z in [0, SPACING] back over itself about a line parallel to y at x = ``fold_at``.

    The bottom keeps its length and turns on a half circle of radius SPACING + GAP / 2; beyond the turn the sheet
    runs back above its first part, top surfaces facing each other at distance GAP.
    """
    radius = SPACING + 0.5 * GAP
    along = positions[:, 0] - fold_at
    angle = np.clip(along / radius, 0.0, np.pi)
    beyond = np.maximum(along - np.pi * radius, 0.0)
    reach = radius - positions[:, 2]
    turned = along > 0.0
    out = positions.copy()
    out[turned, 0] = fold_at + reach[turned] * np.sin(angle[turned]) - beyond[turned]
    out[turned, 2] = radius - reach[turned] * np.cos(angle[turned])
    return out
