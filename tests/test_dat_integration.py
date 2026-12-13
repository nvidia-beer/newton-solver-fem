# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Divide and Truncate on the real contact surface and detector keeps solids free of crossings and inversions."""

import importlib.util
import itertools
import os
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np
import warp as wp

from newton_solver_fem._src.solvers.neural_soft_optimizer.detection import SurfaceContactDetector
from newton_solver_fem._src.solvers.neural_soft_optimizer.self_contact import SelfContactPenalty
from newton_solver_fem._src.solvers.neural_soft_optimizer.surface import ContactSurface
from newton_solver_fem._src.solvers.neural_soft_optimizer.truncation import DivideAndTruncate

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")
BAYMAX = Path(__file__).resolve().parents[1] / "src/newton_solver_fem/examples/assets/tet_baymax.usda"
GAMMA = 0.85
EPS = 1.0e-6  # separation distance [m] of pairs whose coordinates stay below 2 m
STIFFNESS = 1000.0

# The detector decides "closer than the query radius" in FP32 and the checks here measure in float64. The
# coordinates stay below 1 m, where FP32 numbers are 6e-8 m apart, and a distance combines a handful of them.
DISTANCE_TOLERANCE = 1.0e-6


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _point_segment_distance(p, a, b):
    side = b - a
    t = np.clip(_dot(p - a, side) / _dot(side, side), 0.0, 1.0)
    return np.linalg.norm(p - a - t[..., None] * side, axis=-1)


def _point_triangle_distance(p, a, b, c):
    """Float64 distance: the height above the plane where the foot lies inside the triangle, else the nearest side."""
    normal = np.cross(b - a, c - a)
    area = _dot(normal, normal)
    u = _dot(np.cross(b - p, c - p), normal) / area
    v = _dot(np.cross(c - p, a - p), normal) / area
    height = np.abs(_dot(p - a, normal)) / np.sqrt(area)
    sides = np.minimum(
        np.minimum(_point_segment_distance(p, a, b), _point_segment_distance(p, b, c)),
        _point_segment_distance(p, c, a),
    )
    return np.where((u >= 0.0) & (v >= 0.0) & (u + v <= 1.0), np.minimum(height, sides), sides)


def _segment_segment_distance(a0, a1, b0, b1):
    """Float64 distance: the distance of the lines where both feet lie inside the segments, else the nearest end."""
    da, db, r = a1 - a0, b1 - b0, a0 - b0
    normal = np.cross(da, db)
    area = _dot(normal, normal)
    skew = area > 1.0e-12 * _dot(da, da) * _dot(db, db)
    safe = np.where(skew, area, 1.0)
    s = -_dot(np.cross(r, db), normal) / safe
    t = -_dot(np.cross(r, da), normal) / safe
    lines = np.abs(_dot(r, normal)) / np.sqrt(safe)
    ends = np.minimum(
        np.minimum(_point_segment_distance(a0, b0, b1), _point_segment_distance(a1, b0, b1)),
        np.minimum(_point_segment_distance(b0, a0, a1), _point_segment_distance(b1, a0, a1)),
    )
    return np.where(skew & (s >= 0.0) & (s <= 1.0) & (t >= 0.0) & (t <= 1.0), np.minimum(lines, ends), ends)


def _signed_volumes(x, tets):
    """Six times the signed volume [m^3] of every tetrahedron, in float64."""
    x = np.asarray(x, dtype=np.float64)
    corner = x[tets[:, 0]]
    return _dot(x[tets[:, 1]] - corner, np.cross(x[tets[:, 2]] - corner, x[tets[:, 3]] - corner))


def _overlapping_boxes(lower_a, upper_a, lower_b, upper_b):
    """Return the index pairs (i, j) of the boxes a_i and b_j that overlap, found on a uniform grid.

    Every box is entered in each grid cell it reaches and two boxes are compared when they share a cell. Two
    overlapping boxes both reach the cell of the lowest corner of their intersection; the pair is reported
    from that cell alone, so it comes out once.
    """
    origin = np.minimum(lower_a.min(axis=0), lower_b.min(axis=0))
    # Twice the typical box: most boxes reach one or two cells per axis, and a cell holds few of them.
    cell = 2.0 * np.median(np.concatenate(((upper_a - lower_a).max(axis=1), (upper_b - lower_b).max(axis=1))))

    def index(points):
        return np.floor((points - origin) / cell).astype(np.int64)

    cells = index(np.maximum(upper_a.max(axis=0), upper_b.max(axis=0))) + 1

    def key(indices):
        return (indices[:, 0] * cells[1] + indices[:, 1]) * cells[2] + indices[:, 2]

    def entries(lower, upper):
        first = index(lower)
        span = index(upper) - first + 1
        number = span.prod(axis=1)
        box = np.repeat(np.arange(len(lower)), number)
        local = np.arange(number.sum()) - np.repeat(np.cumsum(number) - number, number)
        depth, height = span[box, 2], span[box, 1]
        offset = np.stack((local // (height * depth), local // depth % height, local % depth), axis=1)
        return box, key(first[box] + offset)

    box_a, key_a = entries(lower_a, upper_a)
    box_b, key_b = entries(lower_b, upper_b)
    order = np.argsort(key_b, kind="stable")
    stored = key_b[order]
    first = np.searchsorted(stored, key_a, side="left")
    count = np.searchsorted(stored, key_a, side="right") - first
    i = np.repeat(box_a, count)
    j = box_b[order[np.repeat(first - (np.cumsum(count) - count), count) + np.arange(count.sum())]]
    corner = np.maximum(lower_a[i], lower_b[j])
    overlap = np.all(corner <= np.minimum(upper_a[i], upper_b[j]), axis=1)
    overlap &= key(index(corner)) == np.repeat(key_a, count)
    return i[overlap], j[overlap]


def _all_boxes(lower_a, upper_a, lower_b, upper_b):
    """Return every index pair (i, j): the exhaustive counterpart of ``_overlapping_boxes``."""
    i, j = np.meshgrid(np.arange(len(lower_a)), np.arange(len(lower_b)), indexing="ij")
    return i.ravel(), j.ravel()


def _orientation(u, v, w, z):
    """Return the signs of the volumes of the tetrahedra (u, v, w, z), exact for the given floating-point positions.

    Float64 decides wherever the volume exceeds 1e-13 of the product of the three edge lengths, a hundred times
    its rounding error; the few other cases, coplanar points of flat faces, are decided by rational arithmetic.
    """
    a, b, c = v - u, w - u, z - u
    volume = _dot(np.cross(a, b), c)
    sign = np.sign(volume).astype(np.int64)
    scale = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) * np.linalg.norm(c, axis=1)
    for k in np.flatnonzero(np.abs(volume) <= 1.0e-13 * scale):
        rows = [
            [Fraction(float(p)) - Fraction(float(o)) for p, o in zip(point[k], u[k], strict=True)]
            for point in (v, w, z)
        ]
        (ax, ay, az), (bx, by, bz), (cx, cy, cz) = rows
        exact = (ay * bz - az * by) * cx + (az * bx - ax * bz) * cy + (ax * by - ay * bx) * cz
        sign[k] = (exact > 0) - (exact < 0)
    return sign


def _crossings(x, edges, faces, candidates=_overlapping_boxes):
    """Return (edge ids, triangle ids) of the edges that pass through a triangle they share no vertex with.

    Exact orientation signs decide: the ends of the edge lie on different sides of the triangle's plane, or
    one of them in it, and the line of the edge passes between the three sides or through one of them. An
    edge that lies in the plane of the triangle is not counted.
    """
    x = np.asarray(x, dtype=np.float64)
    ends, corners = x[edges], x[faces]
    e, f = candidates(ends.min(axis=1), ends.max(axis=1), corners.min(axis=1), corners.max(axis=1))
    apart = ~(edges[e][:, :, None] == faces[f][:, None, :]).any(axis=(1, 2))
    e, f = e[apart], f[apart]
    side_p = _orientation(corners[f, 0], corners[f, 1], corners[f, 2], ends[e, 0])
    side_q = _orientation(corners[f, 0], corners[f, 1], corners[f, 2], ends[e, 1])
    through = (side_p * side_q <= 0) & ((side_p != 0) | (side_q != 0))
    e, f = e[through], f[through]
    p, q = ends[e, 0], ends[e, 1]
    a, b, c = corners[f, 0], corners[f, 1], corners[f, 2]
    around = np.stack([_orientation(p, q, a, b), _orientation(p, q, b, c), _orientation(p, q, c, a)])
    between = np.all(around >= 0, axis=0) | np.all(around <= 0, axis=0)
    return e[between], f[between]


def _filter_keys(offsets, entries, width):
    """Return the sorted keys ``row * width + entry`` of a compressed filter."""
    offsets, entries = offsets.numpy(), entries.numpy()
    rows = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    return rows.astype(np.int64) * width + entries


def _contains(sorted_keys, keys):
    """Return which of ``keys`` occur in the ascending array ``sorted_keys``."""
    slot = np.minimum(np.searchsorted(sorted_keys, keys), len(sorted_keys) - 1)
    return sorted_keys[slot] == keys


def _row_entries(pairs, count):
    """Return (row, entry) of the valid entries of detector rows."""
    pairs, count = pairs.numpy(), count.numpy()
    valid = np.arange(pairs.shape[1]) < count[:, None]
    return np.nonzero(valid)[0], pairs[valid]


class SurfaceReference:
    """Host copy of a contact surface for float64 checks that share no code with the detector or the truncation."""

    def __init__(self, surface):
        self.faces = surface.faces.numpy()
        self.edges = surface.edges.numpy()
        self.vertices = surface.vertices.numpy()
        self.vt_filter = _filter_keys(surface.vt_filter_offsets, surface.vt_filter, len(self.faces))
        self.ee_filter = _filter_keys(surface.ee_filter_offsets, surface.ee_filter, len(self.edges))
        self.vertex_row = np.full(surface.vertex_count, -1, dtype=np.int64)
        self.vertex_row[self.vertices] = np.arange(len(self.vertices))
        # Edge ids of the three sides of every triangle; the edges are sorted, so their keys are too.
        edge_keys = self.edges[:, 0].astype(np.int64) * surface.vertex_count + self.edges[:, 1]
        sides = np.sort(self.faces[:, [[0, 1], [1, 2], [2, 0]]], axis=2).astype(np.int64)
        self.face_sides = np.searchsorted(edge_keys, sides[..., 0] * surface.vertex_count + sides[..., 1])

    def crossings(self, x, candidates=_overlapping_boxes):
        """Return the number of crossings DAT rules out and the number it does not.

        An edge can come to pass through a triangle only by one of its ends meeting the triangle or by the
        edge meeting one of the triangle's sides. DAT rules a crossing out when the filters exclude none of
        these two vertex-triangle and three edge-edge pairs.
        """
        e, f = _crossings(x, self.edges, self.faces, candidates)
        filtered = np.zeros(len(e), dtype=bool)
        for end in range(2):
            filtered |= _contains(self.vt_filter, self.vertex_row[self.edges[e, end]] * len(self.faces) + f)
        for side in range(3):
            other = self.face_sides[f, side]
            filtered |= _contains(self.ee_filter, np.minimum(e, other) * len(self.edges) + np.maximum(e, other))
        return int(np.count_nonzero(~filtered)), int(np.count_nonzero(filtered))

    def pair_distances(self, x):
        """Return the float64 distances of all (S, F) vertex-triangle and (E, E) edge-edge pairs.

        Pairs that the filters exclude are infinite, and so is the lower triangle of the edge pairs: each
        unordered pair belongs to the row of its lower edge.
        """
        x = np.asarray(x, dtype=np.float64)
        corners, ends = x[self.faces], x[self.edges]
        vt = _point_triangle_distance(
            x[self.vertices][:, None], corners[None, :, 0], corners[None, :, 1], corners[None, :, 2]
        )
        ee = _segment_segment_distance(ends[:, None, 0], ends[:, None, 1], ends[None, :, 0], ends[None, :, 1])
        vt.ravel()[self.vt_filter] = np.inf
        ee.ravel()[self.ee_filter] = np.inf
        ee[np.tril_indices(len(ee))] = np.inf
        return vt, ee

    def listed_vertex_triangle_distances(self, detector, x):
        """Return (vertex ids, triangles (n, 3), float64 distances) of the vertex-triangle pairs in the rows."""
        x = np.asarray(x, dtype=np.float64)
        rows, entries = _row_entries(detector.vt_pairs, detector.vt_count)
        corners = self.faces[entries]
        distance = _point_triangle_distance(
            x[self.vertices[rows]], x[corners[:, 0]], x[corners[:, 1]], x[corners[:, 2]]
        )
        return self.vertices[rows], corners, distance

    def listed(self, detector):
        """Return the dense (S, F) and (E, E) matrices of the pairs in the detector's rows."""
        vt = np.zeros((len(self.vertices), len(self.faces)), dtype=bool)
        ee = np.zeros((len(self.edges), len(self.edges)), dtype=bool)
        vt[_row_entries(detector.vt_pairs, detector.vt_count)] = True
        ee[_row_entries(detector.ee_pairs, detector.ee_count)] = True
        return vt, ee


class Scene:
    """One mesh under the real surface, detector and truncation, advanced by "project; if refresh: detect"."""

    def __init__(self, surface, tets, start, *, query_radius, vt_capacity, ee_capacity, pair_capacity=None):
        self.detector = SurfaceContactDetector(
            surface, query_radius, vt_capacity=vt_capacity, ee_capacity=ee_capacity, pair_capacity=pair_capacity
        )
        self.dat = DivideAndTruncate(surface, self.detector, tets, gamma=GAMMA)
        self.current = wp.array(np.asarray(start, dtype=np.float32), dtype=wp.vec3, device=DEVICE)
        self.proposed = wp.zeros_like(self.current)
        self.out = wp.zeros_like(self.current)
        self.dat.detect(self.current)

    def project(self, target):
        """Move from the current positions towards ``target``; returns the new FP32 positions on the host."""
        self.proposed.assign(np.asarray(target, dtype=np.float32))
        self.dat.project(self.current, self.proposed, self.out)
        self.current, self.out = self.out, self.current
        return self.current.numpy()

    def refresh(self):
        """Detect at the current positions if a surface vertex has used its travel; returns whether it did."""
        if self.dat.refresh.numpy()[0] == 0:
            return False
        self.dat.detect(self.current)
        return True

    def longest_rows(self):
        """Return the longest vertex-triangle row and the longest edge-edge row."""
        return int(self.detector.vt_count.numpy().max()), int(self.detector.ee_count.numpy().max())


def _block(cells, spacing):
    """Return (positions, tetrahedra) of a block of boxes of size ``spacing`` [m], each split into six tetrahedra."""
    index = np.arange(np.prod(np.add(cells, 1))).reshape(np.add(cells, 1))
    positions = np.stack(np.unravel_index(index.ravel(), index.shape), axis=1) * np.asarray(spacing, dtype=np.float64)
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


def _two_blocks():
    """Return (positions, tetrahedra, body) of two 3 x 3 x 3 blocks of 20 mm cells, 4 mm apart, corner to face.

    ``body`` is 0 for the vertices of the first block and 1 for those of the second, which is tilted.
    """
    block, tetrahedra = _block((3, 3, 3), 0.02)
    axis = np.array([1.0, 2.0, 0.5]) / np.linalg.norm([1.0, 2.0, 0.5])
    angle = 0.2
    cross = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    turn = np.eye(3) + np.sin(angle) * cross + (1.0 - np.cos(angle)) * cross @ cross
    other = block @ turn.T
    other[:, 0] += block[:, 0].max() - other[:, 0].min() + 0.004
    body = np.repeat([0, 1], len(block))
    return np.concatenate((block, other)), np.concatenate((tetrahedra, tetrahedra + len(block))), body


def _folded_strip():
    """Return (rest, folded, tetrahedra, flap) of a 16 x 3 x 1 strip of 10 x 10 x 4 mm cells folded into a U.

    The middle of the strip turns by half a circle about a line parallel to y. Its mid-surface keeps its
    length on a radius of 6 mm, so the inside of the turn has 0.67 and the outside 1.33 of its rest length
    and no tetrahedron inverts. The two flaps then lie above each other, 8 mm apart. ``flap`` is -1 for the
    vertices of the lower flap, 1 for the upper one and 0 on the turn.
    """
    rest, tetrahedra = _block((16, 3, 1), (0.01, 0.01, 0.004))
    radius = 0.006
    start = 0.5 * (rest[:, 0].max() - np.pi * radius)
    along = rest[:, 0] - start
    angle = np.clip(along / radius, 0.0, np.pi)
    beyond = np.maximum(along - np.pi * radius, 0.0)
    # The top of the strip is the inside of the turn.
    reach = radius + 0.002 - rest[:, 2]
    folded = rest.copy()
    turned = along > 0.0
    folded[turned, 0] = start + reach[turned] * np.sin(angle[turned]) - beyond[turned]
    folded[turned, 2] = radius + 0.002 - reach[turned] * np.cos(angle[turned])
    flap = np.where(along <= 0.0, -1, np.where(beyond > 0.0, 1, 0))
    return rest, folded, tetrahedra, flap


# Baymax stands with its arms stretched out along x; they leave the torso at |x| = SHOULDER [m] and their
# mid-line lies at the height ARM_HEIGHT [m]. Material above and below it is at most 0.11 m away.
SHOULDER = 0.17
ARM_HEIGHT = 0.155
BEND_RADIUS = 0.15


def _arms_down(rest, pull):
    """Return Baymax with both arms bent a quarter turn downward and the width beyond 0.14 m scaled by ``pull``.

    The mid-line of an arm keeps its length on an arc of BEND_RADIUS and is straight beyond it; material keeps
    its distance to the mid-line. The volume ratio of this map is 1 + (y - ARM_HEIGHT) / BEND_RADIUS on the
    arc, above 0.26, and the scaling of the width is monotone: no tetrahedron inverts and the surface does not
    meet itself as long as the arms stay beside the torso.
    """
    out = rest.copy()
    for side in (-1.0, 1.0):
        along = side * rest[:, 0] - SHOULDER
        arm = along > 0.0
        angle = np.minimum(along[arm] / BEND_RADIUS, 0.5 * np.pi)
        beyond = along[arm] - angle * BEND_RADIUS
        reach = BEND_RADIUS + rest[arm, 1] - ARM_HEIGHT
        out[arm, 0] = side * (SHOULDER + reach * np.sin(angle) + beyond * np.cos(angle))
        out[arm, 1] = ARM_HEIGHT - BEND_RADIUS + reach * np.cos(angle) - beyond * np.sin(angle)
    excess = np.abs(out[:, 0]) - 0.14
    outer = excess > 0.0
    out[outer, 0] = np.sign(out[outer, 0]) * (0.14 + pull * excess[outer])
    return out


def _pressed_and_squashed(rest, start):
    """Return the pose that drives Baymax: the arms 0.1 m further inside, through the torso, at half the height."""
    final = start.copy()
    final[:, 0] -= np.sign(rest[:, 0]) * 0.1 * np.clip((np.abs(rest[:, 0]) - SHOULDER) / 0.1, 0.0, 1.0)
    floor = final[:, 1].min()
    final[:, 1] = floor + 0.5 * (final[:, 1] - floor)
    return final


class TestCrossingCheck(unittest.TestCase):
    """The float64 checks of this module find what they are meant to find."""

    def test_grid_search_returns_the_overlapping_boxes_of_the_exhaustive_search(self):
        rng = np.random.default_rng(1)
        lower = rng.uniform(0.0, 0.4, (2, 400, 3))
        # Mostly small boxes, some flat ones and a few that span many cells.
        size = rng.uniform(0.0, 0.04, (2, 400, 3)) * (rng.uniform(size=(2, 400, 3)) > 0.1)
        size[:, :8] *= 12.0
        upper = lower + size
        i, j = _overlapping_boxes(lower[0], upper[0], lower[1], upper[1])
        overlap = np.all((lower[0][:, None] <= upper[1][None]) & (lower[1][None] <= upper[0][:, None]), axis=2)
        self.assertGreater(int(overlap.sum()), 500)
        found = np.zeros_like(overlap)
        found[i, j] = True
        np.testing.assert_array_equal(found, overlap)
        self.assertEqual(len(i), int(overlap.sum()))

    def test_edges_through_triangles_are_counted_and_coplanar_neighbours_are_not(self):
        triangle = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        faces = np.array([[0, 1, 2]])
        edges = np.array([[3, 4]])
        for ends, crossing in (
            ([[0.25, 0.25, -1.0], [0.25, 0.25, 1.0]], True),  # through the inside
            ([[0.25, 0.25, 0.0], [0.25, 0.25, 1.0]], True),  # one end on the triangle
            ([[0.5, 0.5, -1.0], [0.5, 0.5, 1.0]], True),  # through a side
            ([[0.75, 0.75, -1.0], [0.75, 0.75, 1.0]], False),  # past the triangle
            ([[0.25, 0.25, 0.5], [0.25, 0.25, 1.0]], False),  # ends above it
            ([[0.25, 0.25, 0.0], [0.5, 0.25, 0.0]], False),  # in its plane
        ):
            with self.subTest(ends=ends):
                x = np.concatenate((triangle, ends))
                self.assertEqual(len(_crossings(x, edges, faces)[0]), int(crossing))

        # A flat face that is not aligned with the axes: its rounded vertices are coplanar only to 1e-17 m and
        # the float64 volumes are rounding noise of either sign, which the rational fallback resolves.
        rest, folded, tetrahedra, _flap = _folded_strip()
        reference = SurfaceReference(ContactSurface(tetrahedra, rest, device=DEVICE))
        self.assertEqual(reference.crossings(folded), (0, 0))
        self.assertEqual(reference.crossings(folded, _all_boxes), (0, 0))

    def test_grid_pruned_crossings_equal_the_exhaustive_ones_for_colliding_blocks(self):
        rest, tetrahedra, body = _two_blocks()
        reference = SurfaceReference(ContactSurface(tetrahedra, rest, filter_rings=2, device=DEVICE))
        rng = np.random.default_rng(2)
        x = rest + np.where(body == 0, 0.02, -0.02)[:, None] * [1.0, 0.0, 0.0] + rng.normal(scale=0.01, size=rest.shape)
        pruned = _crossings(x, reference.edges, reference.faces)
        exhaustive = _crossings(x, reference.edges, reference.faces, _all_boxes)
        self.assertGreater(len(exhaustive[0]), 50)
        order = np.lexsort(pruned[::-1])
        np.testing.assert_array_equal(np.stack(pruned)[:, order], np.stack(exhaustive))
        # Both kinds occur: crossings between the two blocks, which DAT rules out, and crossings between
        # neighbours within one block, which the ring filter leaves to the tetrahedra.
        ruled_out, left = reference.crossings(x)
        self.assertGreater(ruled_out, 20)
        self.assertGreater(left, 5)
        self.assertEqual(ruled_out + left, len(exhaustive[0]))


class TestBodiesInContact(unittest.TestCase):
    """Small solids driven into contact by large random proposals through "project; if refresh: detect"."""

    def drive(self, rest, start, tetrahedra, propose, *, query_radius, steps):
        """Run the loop with every check after every step; returns what happened for the caller's own bounds."""
        surface = ContactSurface(tetrahedra, rest, filter_rings=2, device=DEVICE)
        reference = SurfaceReference(surface)
        self.assertEqual(reference.crossings(start), (0, 0))
        self.assertGreater(_signed_volumes(start, tetrahedra).min(), 0.0)
        scene = Scene(surface, tetrahedra, start, query_radius=query_radius, vt_capacity=128, ee_capacity=256)
        contact_radius = (1.0 - GAMMA) * query_radius
        penalty = SelfContactPenalty(scene.detector, radius=contact_radius, stiffness=STIFFNESS)
        energy = wp.zeros(1, dtype=wp.float64, device=DEVICE)
        seen = {"failing proposals": 0, "detections": 0, "contacts": 0, "closest": np.inf, "closest unlisted": np.inf}
        x = np.asarray(start, dtype=np.float32)
        for step in range(steps):
            target = propose(step).astype(np.float32)
            if reference.crossings(target)[0] > 0 or _signed_volumes(target, tetrahedra).min() <= 0.0:
                seen["failing proposals"] += 1
            x = scene.project(target)

            self.assertEqual(reference.crossings(x)[0], 0)
            self.assertGreater(_signed_volumes(x, tetrahedra).min(), 0.0)
            np.testing.assert_array_equal(scene.detector.overflow.numpy(), 0)
            vt, ee = reference.pair_distances(x)
            seen["closest"] = min(seen["closest"], vt.min(), ee.min())

            # The rows are those of the last detection. A pair that was not listed then was a query radius
            # apart, and no surface vertex has travelled further than gamma / 2 of that radius since. The
            # tolerance is 1e-6 m for the detector's FP32 distances plus 1e-5 of the travel radius, twice,
            # for the FP32 solution of the travel ball.
            listed_vt, listed_ee = reference.listed(scene.detector)
            unlisted = min(vt[~listed_vt].min(), ee[~listed_ee].min())
            seen["closest unlisted"] = min(seen["closest unlisted"], unlisted)
            self.assertGreater(unlisted, contact_radius - DISTANCE_TOLERANCE - 2.0e-5 * scene.dat.travel_radius)

            # So a penalty of a radius up to (1 - gamma) query radius sees every pair it acts on: its energy
            # over the rows equals the energy over all unfiltered pairs. The kernel measures distances from
            # differences of nearby FP32 coordinates, which are exact, so its error is a few ulps of the
            # extent of a pair, at most 20 mm, below 2e-8 m; an error of the distance changes a pair's energy
            # by its load.
            depth = np.maximum(contact_radius - np.concatenate((vt[np.isfinite(vt)], ee[np.isfinite(ee)])), 0.0)
            expected = float(np.sum(STIFFNESS * depth**3 / (3.0 * contact_radius)))
            load = float(np.sum(STIFFNESS * depth**2 / contact_radius))
            energy.zero_()
            penalty.add_energy(scene.current, energy)
            self.assertAlmostEqual(float(energy.numpy()[0]), expected, delta=2.0e-8 * load + 1.0e-6 * expected)
            seen["contacts"] += int(np.count_nonzero(depth))
            seen["detections"] += scene.refresh()
        return seen

    def assert_contact_was_made(self, seen, steps, *, query_radius, contacts):
        """Check that the loop did what its guarantees are about."""
        # Nearly every raw proposal crosses or inverts, and most steps use up the travel radius.
        self.assertGreater(seen["failing proposals"], 0.95 * steps)
        self.assertGreater(seen["detections"], steps // 3)
        # The solids are pressed together until pairs sit at the separation distance of two eps, of which FP32
        # rounding leaves more than one, and many pairs are inside the contact radius.
        self.assertLess(seen["closest"], 1.0e-5)
        self.assertGreater(seen["closest"], EPS)
        self.assertGreater(seen["contacts"], contacts)
        # Pairs that no row holds have approached by more than one travel radius: both sides moved.
        self.assertLess(seen["closest unlisted"], (1.0 - 0.5 * GAMMA) * query_radius)

    def test_two_blocks_thrown_at_each_other_never_cross_and_no_contact_pair_is_missed(self):
        rng = np.random.default_rng(1)
        rest, tetrahedra, body = _two_blocks()
        towards = np.where(body == 0, 1.0, -1.0)[:, None] * np.array([1.0, 0.0, 0.0])

        def propose(step):
            # Cycles of twenty steps around the undeformed blocks: for fourteen steps they are asked to overlap
            # by 10 to 40 mm, for six to stand 30 to 60 mm apart, out of each other's query radius. Each block
            # is also shifted sideways as a whole by 8 mm and every vertex thrown half a cell off its place.
            distance = -rng.uniform(0.01, 0.04) if step % 20 < 14 else rng.uniform(0.03, 0.06)
            shift = towards * 0.5 * (0.004 - distance) + rng.normal(scale=0.008, size=(2, 3))[body]
            return rest + shift + rng.normal(scale=0.01, size=rest.shape)

        steps = 300
        seen = self.drive(rest, rest, tetrahedra, propose, query_radius=0.02, steps=steps)
        # The volume rule of the tetrahedra lets a vertex follow its half cell of noise, where the planes of the
        # tetrahedra held it back: the faces are rougher and fewer pairs sit inside the contact radius at once,
        # 7500 to 8300 over the run against 20000 with the planes.
        self.assert_contact_was_made(seen, steps, query_radius=0.02, contacts=5000)

    def test_folded_strip_pressed_flat_never_crosses_and_no_contact_pair_is_missed(self):
        rng = np.random.default_rng(1)
        rest, folded, tetrahedra, flap = _folded_strip()

        def propose(step):
            # Cycles of twenty steps around the folded strip, whose flaps are 8 mm apart: for fourteen steps
            # they are asked to overlap by 4 to 12 mm, for six to stand 20 to 30 mm apart, out of each other's
            # query radius. Flaps and turn also slide as wholes by 3 mm and every vertex is thrown the
            # thickness of the strip off its place.
            distance = -rng.uniform(0.004, 0.012) if step % 20 < 14 else rng.uniform(0.02, 0.03)
            move = np.zeros_like(folded)
            move[:, 2] = flap * 0.5 * (distance - 0.008)
            slide = rng.normal(scale=0.003, size=(3, 3))[flap + 1]
            return folded + move + slide + rng.normal(scale=0.004, size=folded.shape)

        steps = 300
        seen = self.drive(rest, folded, tetrahedra, propose, query_radius=0.01, steps=steps)
        self.assert_contact_was_made(seen, steps, query_radius=0.01, contacts=30000)

    def test_unlisted_pairs_come_as_close_as_the_largest_complete_contact_radius(self):
        query_radius, hair = 0.02, 1.0e-4
        block, tetrahedra = _block((2, 2, 2), 0.02)
        other = block + [block[:, 0].max() + query_radius + hair, 0.0, 0.0]
        rest = np.concatenate((block, other))
        tetrahedra = np.concatenate((tetrahedra, tetrahedra + len(block)))
        surface = ContactSurface(tetrahedra, rest, filter_rings=2, device=DEVICE)
        reference = SurfaceReference(surface)
        scene = Scene(surface, tetrahedra, rest, query_radius=query_radius, vt_capacity=64, ee_capacity=64)
        # The blocks are a hair further apart than the query radius: no pair between them is listed.
        between = np.ix_(reference.vertices < len(block), (reference.faces >= len(block)).all(axis=1))
        self.assertFalse(reference.listed(scene.detector)[0][between].any())

        # Thrown at each other by 30 mm each, every surface vertex stops at its travel radius, gamma / 2 of
        # the query radius: the facing sides end (1 - gamma) query radius and the hair apart, still unlisted.
        towards = np.where(np.arange(len(rest)) < len(block), 1.0, -1.0)[:, None] * np.array([0.03, 0.0, 0.0])
        x = scene.project(rest + towards)
        self.assertEqual(int(scene.dat.refresh.numpy()[0]), 1)
        self.assertGreater(_signed_volumes(x, tetrahedra).min(), 0.0)
        vt, ee = reference.pair_distances(x)
        listed_vt, listed_ee = reference.listed(scene.detector)
        bound = (1.0 - GAMMA) * query_radius
        # 1e-5 of the 8.5 mm travel radius for the FP32 solution of the ball on either side, as above.
        for unlisted in (vt[~listed_vt].min(), ee[~listed_ee].min()):
            self.assertAlmostEqual(unlisted, bound + hair, delta=2.0e-5 * scene.dat.travel_radius + 1.0e-7)

        # A penalty of the radius (1 - gamma) query radius misses nothing; one of a larger radius acts on
        # pairs that the rows do not hold.
        energy = wp.zeros(2, dtype=wp.float64, device=DEVICE)
        for slot, radius in enumerate((bound, bound + 2.0 * hair)):
            penalty = SelfContactPenalty(scene.detector, radius=radius, stiffness=STIFFNESS)
            penalty.add_energy(scene.current, energy[slot : slot + 1])
            depth = np.maximum(radius - np.concatenate((vt[np.isfinite(vt)], ee[np.isfinite(ee)])), 0.0)
            expected = float(np.sum(STIFFNESS * depth**3 / (3.0 * radius)))
            self.assertEqual(expected > 0.0, slot == 1)
        np.testing.assert_array_equal(energy.numpy(), 0.0)


@unittest.skipUnless(importlib.util.find_spec("pxr") is not None, "Install the examples extra for USD assets")
class TestShortPairList(unittest.TestCase):
    """A pair list without room for every pair changes no result: the planes and the penalty then read the rows."""

    def test_two_colliding_blocks_move_bitwise_as_with_a_complete_pair_list(self):
        rng = np.random.default_rng(6)
        rest, tetrahedra, body = _two_blocks()
        surface = ContactSurface(tetrahedra, rest, filter_rings=2, device=DEVICE)
        towards = np.where(body == 0, 1.0, -1.0)[:, None] * np.array([1.0, 0.0, 0.0])
        options = {"query_radius": 0.02, "vt_capacity": 128, "ee_capacity": 256}
        complete = Scene(surface, tetrahedra, rest, **options)
        short = Scene(surface, tetrahedra, rest, pair_capacity=6000, **options)
        radius = (1.0 - GAMMA) * options["query_radius"]
        penalties = [
            SelfContactPenalty(scene.detector, radius=radius, stiffness=STIFFNESS) for scene in (complete, short)
        ]
        gradients = [wp.zeros(len(rest), dtype=wp.vec3, device=DEVICE) for _ in range(2)]
        x = rest.astype(np.float32)
        steps = 120
        beyond_the_list = detections = pushed = 0
        for step in range(steps):
            # Every other step is small, so that the travel radius is reached only now and then.
            if step % 2:
                target = x + towards * 0.0005 + rng.normal(scale=0.0005, size=x.shape)
            else:
                target = x + towards * rng.uniform(-0.01, 0.03) + rng.normal(scale=0.01, size=x.shape)
            x = complete.project(target)
            np.testing.assert_array_equal(short.project(target), x)
            np.testing.assert_array_equal(short.dat._travel.numpy(), complete.dat._travel.numpy())
            for scene, penalty, gradient in zip((complete, short), penalties, gradients, strict=True):
                gradient.zero_()
                penalty.add_gradient(scene.current, gradient)
            expected = gradients[0].numpy()
            pushed += int(np.count_nonzero(expected))
            # Bitwise: the pushes on a vertex are added as integers, in whatever order the threads reach it.
            np.testing.assert_array_equal(gradients[1].numpy(), expected)
            listed = int(short.detector.pair_count.numpy()[0])
            self.assertEqual(listed, int(complete.detector.pair_count.numpy()[0]))
            beyond_the_list += listed > short.detector.pair_capacity
            detected = complete.refresh()
            self.assertEqual(short.refresh(), detected)
            detections += detected
        # The list was read in some steps and the rows in others, the blocks were in contact, and no pair
        # was dropped: the list reports its own overflow and the rows none.
        self.assertGreater(beyond_the_list, 30)
        self.assertGreater(steps - beyond_the_list, 15)
        self.assertGreater(detections, 15)
        self.assertGreater(pushed, 1000)
        for scene in (complete, short):
            np.testing.assert_array_equal(scene.detector.overflow.numpy(), 0)
        self.assertEqual(int(complete.detector.list_overflow.numpy()[0]), 0)
        self.assertGreater(int(short.detector.list_overflow.numpy()[0]), 5)


class TestBaymax(unittest.TestCase):
    """The uncut Baymax with a 15 mm query radius, a 2.5 mm rest exclusion, two filter rings and rows of 128 and 256."""

    QUERY_RADIUS = 0.015
    VT_CAPACITY = 128
    EE_CAPACITY = 256

    @classmethod
    def setUpClass(cls):
        from newton_solver_fem import load_mesh

        mesh = load_mesh(BAYMAX)[0]
        cls.rest = mesh.vertices.astype(np.float64)
        cls.tets = mesh.indices.astype(np.int32)
        cls.surface = ContactSurface(cls.tets, cls.rest, filter_rings=2, rest_exclusion_radius=0.0025, device=DEVICE)
        cls.reference = SurfaceReference(cls.surface)

    def scene(self, start):
        return Scene(
            self.surface,
            self.tets,
            start,
            query_radius=self.QUERY_RADIUS,
            vt_capacity=self.VT_CAPACITY,
            ee_capacity=self.EE_CAPACITY,
        )

    def test_arms_pressed_into_the_body_and_a_squash_under_noise_leave_no_crossing_and_no_inversion(self):
        rng = np.random.default_rng(3)
        rest, tets, reference = self.rest, self.tets, self.reference
        start = _arms_down(rest, 0.4)
        self.assertEqual(reference.crossings(start), (0, 0))
        self.assertGreater(_signed_volumes(start.astype(np.float32), tets).min(), 0.0)
        # The pose that the proposals pull towards is not a valid one: the arms pass through the torso.
        final = _pressed_and_squashed(rest, start)
        self.assertGreater(reference.crossings(final)[0], 500)
        self.assertGreater(np.count_nonzero(_signed_volumes(final, tets) <= 0.0), 2000)

        scene = self.scene(start)
        steps, detections, longest = 100, 0, np.zeros(2, dtype=int)
        for step in range(steps):
            # The prescribed pose is reached over 60 steps and held; every vertex is thrown 2 cm off it.
            reach = min(1.0, (step + 1) / 60.0)
            x = scene.project(start + reach * (final - start) + rng.normal(scale=0.02, size=start.shape))
            # Crossings between neighbours that the ring filter excludes do occur here, up to about 170 at a
            # time; they are the second number and are not DAT's to prevent.
            self.assertEqual(reference.crossings(x)[0], 0)
            self.assertGreater(_signed_volumes(x, tets).min(), 0.0)
            np.testing.assert_array_equal(scene.detector.overflow.numpy(), 0)
            longest = np.maximum(longest, scene.longest_rows())
            detections += scene.refresh()

        # 2 cm of noise uses the 6.4 mm travel radius in every step, and the rows do fill: beyond the 64 and
        # 128 entries that suffice for a pose without compression.
        self.assertEqual(detections, steps)
        self.assertGreater(longest[0], 64)
        self.assertGreater(longest[1], 128)
        # Baymax has lost more than a third of its height and a quarter of its width,
        self.assertLess(np.ptp(x[:, 1]), 2.0 / 3.0 * np.ptp(start[:, 1]))
        self.assertLess(np.ptp(x[:, 0]), 0.75 * np.ptp(start[:, 0]))
        # and the arms lie against the torso: listed pairs of an arm vertex and a torso triangle are closer
        # than 1 mm, down to the separation distance, of which FP32 rounding leaves one eps.
        vertex, triangle, distance = reference.listed_vertex_triangle_distances(scene.detector, x)
        arm = np.abs(rest[vertex, 0]) > 0.25
        torso = (np.abs(rest[triangle, 0]) < 0.16).all(axis=1) & (rest[triangle, 1] < 0.05).all(axis=1)
        self.assertGreater(np.count_nonzero(distance[arm & torso] < 1.0e-3), 50)
        self.assertLess(distance[arm & torso].min(), 1.0e-5)
        self.assertGreater(distance.min(), EPS)

    def test_rigid_free_fall_spends_no_travel_and_asks_for_no_detection(self):
        start = self.rest.astype(np.float32)
        scene = self.scene(start)
        # Pairs are listed at rest, so every projection builds planes.
        self.assertGreater(int(scene.detector.vt_count.numpy().sum() + scene.detector.ee_count.numpy().sum()), 5000)
        fall = 0.0125 * np.array([0.48, -0.8, 0.36])
        x = start
        for _ in range(100):
            target = (x + fall).astype(np.float32)
            moved = scene.project(target)
            # proposed - current is rounded once, to half an ulp of the largest coordinate M, so the relative
            # displacements are rounding residues of at most two ulps; adding the mean and the position rounds
            # twice more: |out - proposed| <= 3.5 ulp(M) per coordinate.
            ulp = 2.0**-23 * max(np.abs(x).max(), np.abs(target).max())
            self.assertLessEqual(np.abs(moved.astype(np.float64) - target).max(), 4.0 * ulp)
            self.assertEqual(int(scene.dat.refresh.numpy()[0]), 0)
            x = moved
        # Baymax is 1.25 m from where it started, and the detector still holds the pairs of the start.
        np.testing.assert_allclose(x.astype(np.float64).mean(axis=0) - start.mean(axis=0), 100.0 * fall, atol=1.0e-5)
        np.testing.assert_array_equal(scene.detector.reference.numpy(), start)

    def test_rigid_rotation_asks_for_detection_when_a_surface_vertex_has_turned_by_the_travel_radius(self):
        start = self.rest.astype(np.float32)
        scene = self.scene(start)
        radius = scene.dat.travel_radius
        on_surface = self.reference.vertices
        centre = start.astype(np.float64).mean(axis=0)
        # Turning about any axis along z moves a vertex, relative to the mean of all vertices, on a circle about
        # the mean. The farthest surface vertex has travelled 2 lever sin(k angle / 2) after k steps: 0.947 of
        # the travel radius after nine steps and 1.05 after ten.
        lever = np.linalg.norm((start[on_surface] - centre)[:, :2], axis=1).max()
        angle = radius / (9.5 * lever)
        turn = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
        pivot = centre + [0.3, -0.2, 0.1]
        fall = np.array([0.0, -0.0125, 0.0])

        def travelled(positions):
            moved = positions.astype(np.float64) - start
            return np.linalg.norm((moved - moved.mean(axis=0))[on_surface], axis=1).max()

        x = start
        for step in range(1, 11):
            target = ((x - pivot) @ turn.T + pivot + fall).astype(np.float32)
            moved = scene.project(target)
            ulp = 2.0**-23 * max(np.abs(x).max(), np.abs(target).max())
            if step < 10:
                # A rotation this small is not truncated: the result is the proposal, to the rounding above.
                self.assertLessEqual(np.abs(moved.astype(np.float64) - target).max(), 4.0 * ulp)
                self.assertLess(travelled(moved), 0.95 * radius)
                self.assertEqual(int(scene.dat.refresh.numpy()[0]), 0)
            else:
                # The tenth step is cut at the ball: 1e-5 of its radius for the FP32 solution, and the travel
                # read off the positions carries their rounding, four ulps a step as above.
                self.assertGreater(travelled(target), 1.04 * radius)
                self.assertAlmostEqual(travelled(moved), radius, delta=1.0e-5 * radius + 10 * 4.0 * ulp)
                self.assertEqual(int(scene.dat.refresh.numpy()[0]), 1)
            x = moved
        # A detection at the turned pose restores the budget.
        self.assertTrue(scene.refresh())
        scene.project(((x - pivot) @ turn.T + pivot + fall).astype(np.float32))
        self.assertEqual(int(scene.dat.refresh.numpy()[0]), 0)


class TestCapturedLoop(unittest.TestCase):
    """The loop "project; if refresh: detect" recorded once in a CUDA graph and replayed."""

    def setUp(self):
        if not wp.get_device(DEVICE).is_cuda:
            self.skipTest("CUDA graph capture requires a CUDA device.")

    def replay(self, surface, tets, start, propose, *, query_radius, steps, pair_capacity=None):
        """Replay the recorded loop against an eager twin.

        Returns in how many steps the twin detected and how many steps ended with more pairs than the pair
        list of the recorded loop holds; ``pair_capacity`` shortens that list and not the twin's.

        The comparison is bitwise. Nothing in the loop depends on the order of threads: a fraction is a minimum
        over pairs, the common translation is summed in a fixed order, and the detector sorts its rows.
        """
        options = {"query_radius": query_radius, "vt_capacity": 128, "ee_capacity": 256}
        recorded = Scene(surface, tets, start, pair_capacity=pair_capacity, **options)
        eager = Scene(surface, tets, start, **options)
        beyond_the_list = 0
        # A third instance loads the kernels of the projection: no module may load while a graph is recorded.
        Scene(surface, tets, start, **options).project(start)

        def detect():
            recorded.dat.detect(recorded.current)

        with wp.ScopedCapture(device=DEVICE) as capture:
            recorded.dat.project(recorded.current, recorded.proposed, recorded.out)
            wp.copy(recorded.current, recorded.out)
            wp.capture_if(recorded.dat.refresh, detect)

        detections = 0
        x = np.asarray(start, dtype=np.float32)
        for step in range(steps):
            target = propose(step, x.astype(np.float64)).astype(np.float32)
            recorded.proposed.assign(target)
            wp.capture_launch(capture.graph)
            x = eager.project(target)
            detections += eager.refresh()
            np.testing.assert_array_equal(recorded.current.numpy(), x)
            np.testing.assert_array_equal(recorded.dat.mean.numpy(), eager.dat.mean.numpy())
            # The reference positions change only in a detection, so they show that the branch was taken in
            # the same steps; a detection lowers the flag again.
            np.testing.assert_array_equal(recorded.detector.reference.numpy(), eager.detector.reference.numpy())
            self.assertEqual(int(recorded.dat.refresh.numpy()[0]), 0)
            listed = int(recorded.detector.pair_count.numpy()[0])
            self.assertEqual(listed, int(eager.detector.pair_count.numpy()[0]))
            beyond_the_list += listed > recorded.detector.pair_capacity
        for rows in ("vt", "ee"):
            count = getattr(recorded.detector, rows + "_count").numpy()
            np.testing.assert_array_equal(count, getattr(eager.detector, rows + "_count").numpy())
            valid = np.arange(getattr(recorded.detector, rows + "_pairs").shape[1]) < count[:, None]
            np.testing.assert_array_equal(
                getattr(recorded.detector, rows + "_pairs").numpy()[valid],
                getattr(eager.detector, rows + "_pairs").numpy()[valid],
            )
        np.testing.assert_array_equal(recorded.detector.overflow.numpy(), 0)
        return detections, beyond_the_list

    def test_replayed_loop_of_two_colliding_blocks_equals_the_eager_loop_bitwise(self):
        rng = np.random.default_rng(4)
        rest, tetrahedra, body = _two_blocks()
        surface = ContactSurface(tetrahedra, rest, filter_rings=2, device=DEVICE)
        towards = np.where(body == 0, 1.0, -1.0)[:, None] * np.array([1.0, 0.0, 0.0])

        def propose(step, x):
            # Every other step is small, so that the travel radius is reached only now and then.
            if step % 2:
                return x + towards * 0.0005 + rng.normal(scale=0.0005, size=x.shape)
            return x + towards * rng.uniform(-0.01, 0.03) + rng.normal(scale=0.01, size=x.shape)

        steps = 240
        detections, beyond_the_list = self.replay(surface, tetrahedra, rest, propose, query_radius=0.02, steps=steps)
        self.assertEqual(beyond_the_list, 0)
        # Both branches of the recorded condition were taken many times.
        self.assertGreater(detections, 30)
        self.assertLess(detections, steps - 30)

    def test_replayed_loop_with_a_short_pair_list_equals_the_eager_loop_with_a_complete_one_bitwise(self):
        rng = np.random.default_rng(4)
        rest, tetrahedra, body = _two_blocks()
        surface = ContactSurface(tetrahedra, rest, filter_rings=2, device=DEVICE)
        towards = np.where(body == 0, 1.0, -1.0)[:, None] * np.array([1.0, 0.0, 0.0])

        def propose(step, x):
            if step % 2:
                return x + towards * 0.0005 + rng.normal(scale=0.0005, size=x.shape)
            return x + towards * rng.uniform(-0.01, 0.03) + rng.normal(scale=0.01, size=x.shape)

        # The blocks record 1,500 pairs at first and 16,000 once they are pressed together. The recorded
        # projection reads the list while it holds them and the rows from then on, by the count alone.
        steps = 240
        detections, beyond_the_list = self.replay(
            surface, tetrahedra, rest, propose, query_radius=0.02, steps=steps, pair_capacity=6000
        )
        self.assertGreater(detections, 30)
        self.assertGreater(beyond_the_list, 30)
        self.assertGreater(steps - beyond_the_list, 30)

    @unittest.skipUnless(importlib.util.find_spec("pxr") is not None, "Install the examples extra for USD assets")
    def test_replayed_loop_of_baymax_pressed_and_squashed_equals_the_eager_loop_bitwise(self):
        from newton_solver_fem import load_mesh

        rng = np.random.default_rng(5)
        mesh = load_mesh(BAYMAX)[0]
        rest, tets = mesh.vertices.astype(np.float64), mesh.indices.astype(np.int32)
        surface = ContactSurface(tets, rest, filter_rings=2, rest_exclusion_radius=0.0025, device=DEVICE)
        start = _arms_down(rest, 0.4)
        final = _pressed_and_squashed(rest, start)

        def propose(step, x):
            # Every other step pulls towards the pressed and squashed pose; the steps between only shake.
            if step % 2:
                return x + rng.normal(scale=0.0003, size=x.shape)
            return start + min(1.0, (step + 2) / 40.0) * (final - start) + rng.normal(scale=0.005, size=x.shape)

        steps = 60
        detections, beyond_the_list = self.replay(surface, tets, start, propose, query_radius=0.015, steps=steps)
        # The squashed body records up to 303,024 pairs.
        self.assertEqual(beyond_the_list, 0)
        self.assertGreater(detections, 15)
        self.assertLess(detections, steps - 15)


if __name__ == "__main__":
    unittest.main()
