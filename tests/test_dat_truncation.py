# SPDX-License-Identifier: Apache-2.0
"""Truncated updates keep listed surface pairs apart, tetrahedra uninverted and rigid translations untouched."""

import importlib.util
import math
import os
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import warp as wp

from newton_solver_fem._src.solvers.neural_soft_optimizer.contact.truncation import DivideAndTruncate

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")
BAYMAX = Path(__file__).resolve().parents[1] / "src/newton_solver_fem/examples/assets/tet_baymax.usda"
GAMMA = 0.85
EPS = 1.0e-6  # separation distance [m] of pairs whose coordinates stay below 2 m


def dot(a, b):
    return np.einsum("...i,...i", a, b)


def point_segment_distance(p, a, b):
    d = b - a
    t = np.clip(dot(p - a, d) / np.maximum(dot(d, d), 1.0e-300), 0.0, 1.0)
    return np.linalg.norm(p - a - t[..., None] * d, axis=-1)


def point_triangle_distance(p, a, b, c):
    ab, ac, ap = b - a, c - a, p - a
    n = np.cross(ab, ac)
    nn = np.maximum(dot(n, n), 1.0e-300)
    v = dot(np.cross(ap, ac), n) / nn
    w = dot(np.cross(ab, ap), n) / nn
    inside = (v >= 0.0) & (w >= 0.0) & (v + w <= 1.0)
    edges = np.minimum(
        np.minimum(point_segment_distance(p, a, b), point_segment_distance(p, b, c)), point_segment_distance(p, c, a)
    )
    return np.where(inside, np.abs(dot(ap, n)) / np.sqrt(nn), edges)


def segment_segment_distance(p1, q1, p2, q2):
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, b, c, f = dot(d1, d1), dot(d2, d2), dot(d1, d2), dot(d1, r), dot(d2, r)
    den = a * e - b * b
    interior = den > 1.0e-12 * a * e
    s = np.where(interior, (b * f - c * e) / np.where(interior, den, 1.0), 0.0)
    t = np.where(interior, (a * f - b * c) / np.where(interior, den, 1.0), 0.0)
    interior &= (s >= 0.0) & (s <= 1.0) & (t >= 0.0) & (t <= 1.0)
    lines = np.linalg.norm(r + s[..., None] * d1 - t[..., None] * d2, axis=-1)
    ends = np.minimum(
        np.minimum(point_segment_distance(p1, p2, q2), point_segment_distance(q1, p2, q2)),
        np.minimum(point_segment_distance(p2, p1, q1), point_segment_distance(q2, p1, q1)),
    )
    return np.where(interior, np.minimum(lines, ends), ends)


def signed_volumes(x, tets):
    """Six times the signed volume of every tetrahedron, in float64."""
    x = np.asarray(x, dtype=np.float64)
    corner = x[tets[:, 0]]
    return dot(x[tets[:, 1]] - corner, np.cross(x[tets[:, 2]] - corner, x[tets[:, 3]] - corner))


class SurfaceStandIn:
    """The attributes of a contact surface that truncation reads, built from boundary triangles in NumPy."""

    def __init__(self, vertex_count, triangles, surface_vertices=None):
        self.triangles = np.asarray(triangles, dtype=np.int32).reshape(-1, 3)
        sides = np.sort(self.triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
        self.edge_ids = np.unique(sides, axis=0).astype(np.int32).reshape(-1, 2)
        self.vertex_ids = np.unique(self.triangles if surface_vertices is None else surface_vertices).astype(np.int32)
        flags = np.zeros(vertex_count, dtype=np.int32)
        flags[self.vertex_ids] = 1
        self.vertex_count = vertex_count
        self.faces = wp.array(self.triangles, dtype=wp.vec3i, device=DEVICE)
        self.edges = wp.array(self.edge_ids, dtype=wp.vec2i, device=DEVICE)
        self.vertices = wp.array(self.vertex_ids, dtype=wp.int32, device=DEVICE)
        self.is_surface = wp.array(flags, dtype=wp.int32, device=DEVICE)


class RowsStandIn:
    """The attributes of a pair detector that truncation reads, with rows the test writes and a no-op ``detect``."""

    def __init__(self, surface, query_radius, vt_rows=(), ee_rows=()):
        self.query_radius = query_radius
        vertex_rows, edge_rows = len(surface.vertex_ids), len(surface.edge_ids)
        vt_pairs = np.zeros((vertex_rows, max(len(surface.triangles), 1)), dtype=np.int32)
        ee_pairs = np.zeros((edge_rows, max(edge_rows, 1)), dtype=np.int32)
        vt_count, ee_count = np.zeros(vertex_rows, dtype=np.int32), np.zeros(edge_rows, dtype=np.int32)
        for pairs, count, rows in ((vt_pairs, vt_count, vt_rows), (ee_pairs, ee_count, ee_rows)):
            for row, entries in rows:
                pairs[row, : len(entries)] = entries
                count[row] = len(entries)
        self.vt_pairs = wp.array(vt_pairs, dtype=wp.int32, device=DEVICE)
        self.vt_count = wp.array(vt_count, dtype=wp.int32, device=DEVICE)
        self.ee_pairs = wp.array(ee_pairs, dtype=wp.int32, device=DEVICE)
        self.ee_count = wp.array(ee_count, dtype=wp.int32, device=DEVICE)

    def detect(self, x):
        pass


class ListStandIn(RowsStandIn):
    """A rows stand-in that also keeps a pair list in the form of the real detector, written by the test.

    ``listed`` holds the pairs of the list as ``(vt_rows, ee_rows)``; ``pair_count`` counts them. ``tail`` holds
    pairs in the same form that are stored behind them, where a complete list is not read. ``capacity`` cuts
    the stored list short, so that the count exceeds it.
    """

    def __init__(
        self, surface, query_radius, vt_rows=(), ee_rows=(), *, listed, tail=((), ()), capacity=None, rng=None
    ):
        super().__init__(surface, query_radius, vt_rows, ee_rows)
        counted, behind = (self.entries(surface, *rows) for rows in (listed, tail))
        if rng is not None:
            # The real list is in the order of a thread schedule.
            counted = rng.permutation(counted)
        stored = np.concatenate((counted, behind))[:capacity]
        self.pairs = wp.array(stored, dtype=wp.vec2i, device=DEVICE)
        self.pair_count = wp.array([len(counted)], dtype=wp.int32, device=DEVICE)

    @staticmethod
    def entries(surface, vt_rows, ee_rows):
        """Return rows as list entries: (v, f) for the mesh vertex of a vertex row, (-1 - i, j) for an edge row."""
        pairs = [(surface.vertex_ids[row], face) for row, faces in vt_rows for face in faces]
        pairs += [(-1 - row, other) for row, others in ee_rows for other in others]
        return np.array(pairs, dtype=np.int32).reshape(-1, 2)


class BruteForceDetector(RowsStandIn):
    """Rows of every pair without a common vertex that is closer than the query radius, by float64 distances."""

    def __init__(self, surface, query_radius):
        super().__init__(surface, query_radius)
        self.surface = surface

    def pair_distances(self, x):
        """Distances [m] of all vertex-triangle and edge-edge pairs; pairs with a common vertex are infinite."""
        s = self.surface
        x = np.asarray(x, dtype=np.float64)
        corners = [x[s.triangles[:, k]][None] for k in range(3)]
        vt = point_triangle_distance(x[s.vertex_ids][:, None], *corners)
        vt[(s.triangles[None] == s.vertex_ids[:, None, None]).any(axis=2)] = np.inf
        a0, a1 = x[s.edge_ids[:, 0]], x[s.edge_ids[:, 1]]
        ee = segment_segment_distance(a0[:, None], a1[:, None], a0[None], a1[None])
        ee[(s.edge_ids[:, None, :, None] == s.edge_ids[None, :, None, :]).any(axis=(2, 3))] = np.inf
        return vt, ee

    def listed_rows(self, x):
        """Rows ``(row, entries)`` of the pairs closer than the query radius at host positions ``x``."""
        vt, ee = self.pair_distances(x)
        ee[np.tril_indices(len(ee))] = np.inf  # each unordered pair once, in the row of its lower edge
        return [
            [(row, np.flatnonzero(listed)) for row, listed in enumerate(distances < self.query_radius)]
            for distances in (vt, ee)
        ]

    def detect(self, x):
        rows = self.listed_rows(x.numpy())
        for entries, pairs, count in zip(
            rows, (self.vt_pairs, self.ee_pairs), (self.vt_count, self.ee_count), strict=True
        ):
            table = np.zeros(pairs.shape, dtype=np.int32)
            for row, listed in entries:
                table[row, : len(listed)] = listed
            pairs.assign(table)
            count.assign(np.array([len(listed) for _, listed in entries], dtype=np.int32))


def cube(origin, size):
    """A cube of twelve tetrahedra around its centre: positions (9, 3), tetrahedra (12, 4), boundary triangles (12, 3)."""
    corners = np.array([[i, j, k] for k in (0, 1) for j in (0, 1) for i in (0, 1)], dtype=np.float64)
    x = (np.concatenate([corners, [[0.5, 0.5, 0.5]]]) * size + origin).astype(np.float32)
    quads = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
    triangles = np.array([[q[0], q[1], q[2]] for q in quads] + [[q[0], q[2], q[3]] for q in quads], dtype=np.int32)
    tets = np.concatenate([triangles, np.full((12, 1), 8, dtype=np.int32)], axis=1)
    flipped = signed_volumes(x, tets) < 0.0
    tets[flipped, :2] = tets[flipped, 1::-1]
    return x, tets, triangles


def two_cubes(size, gap, shift=(0.3, 0.2)):
    """Two such cubes ``gap`` apart along x, the second shifted sideways so that corners face faces: 18 vertices."""
    xa, tets, triangles = cube(np.zeros(3), size)
    xb, _, _ = cube(np.array([size + gap, shift[0] * size, shift[1] * size]), size)
    return np.concatenate([xa, xb]), np.concatenate([tets, tets + 9]), np.concatenate([triangles, triangles + 9])


def crossings(x, edges, triangles):
    """Number of edges that pass through a triangle they share no vertex with, by float64 orientation signs."""
    x = np.asarray(x, dtype=np.float64)
    p, q = x[edges[:, 0]][:, None], x[edges[:, 1]][:, None]
    a, b, c = (x[triangles[:, k]][None] for k in range(3))

    def volume(u, v, w, z):
        return dot(np.cross(v - u, w - u), z - u)

    side_p, side_q = volume(a, b, c, p), volume(a, b, c, q)
    around = np.stack([volume(p, q, a, b), volume(p, q, b, c), volume(p, q, c, a)])
    through = (side_p * side_q <= 0.0) & ((side_p != 0.0) | (side_q != 0.0))
    inside = np.all(around >= 0.0, axis=0) | np.all(around <= 0.0, axis=0)
    shared = (edges[:, None, :, None] == triangles[None, :, None, :]).any(axis=(2, 3))
    return int(np.count_nonzero(through & inside & ~shared))


def random_tets(rng, count, minimum_volume6=0.1):
    """Independent positively oriented tetrahedra of about unit size: positions (4 count, 3) and indices (count, 4)."""
    x = rng.normal(size=(3 * count, 4, 3))
    volume6 = np.linalg.det(x[:, 1:] - x[:, :1])
    x[volume6 < 0.0, :2] = x[volume6 < 0.0, 1::-1]
    x = x[np.abs(volume6) > minimum_volume6][:count]
    return x.reshape(-1, 3).astype(np.float32), np.arange(4 * count, dtype=np.int32).reshape(count, 4)


def thin_tets(rng, count, offset):
    """Tetrahedra flattened by up to 1e-4 and stretched by up to 100, 1 mm to 1 m long, shifted by ``offset`` [m]."""
    x = rng.normal(size=(count, 4, 3))
    volume6 = np.linalg.det(x[:, 1:] - x[:, :1])
    x[volume6 < 0.0, :2] = x[volume6 < 0.0, 1::-1]
    for exponent, sign in ((rng.uniform(0.0, 4.0, (count, 1, 1)), -1.0), (rng.uniform(0.0, 2.0, (count, 1, 1)), 1.0)):
        axis = rng.normal(size=(count, 1, 3))
        axis /= np.linalg.norm(axis, axis=2, keepdims=True)
        x = x + (10.0 ** (sign * exponent) - 1.0) * dot(x, axis)[..., None] * axis
    x *= (
        10.0 ** rng.uniform(-3.0, 0.0, (count, 1, 1))
        / np.abs(x - x.mean(axis=1, keepdims=True)).max(axis=(1, 2))[:, None, None]
    )
    return (x + offset).astype(np.float32).reshape(-1, 3)


def smallest_distance(x, tets):
    """Smallest of the four heights and three opposite-edge line distances [m] of every tetrahedron, and its longest edge."""
    x = np.asarray(x, dtype=np.float64)
    p0, p1, p2, p3 = (x[tets[:, k]] for k in range(4))
    e01, e02, e03, e12, e13, e23 = p1 - p0, p2 - p0, p3 - p0, p2 - p1, p3 - p1, p3 - p2
    pairs = ((e12, e13), (e02, e03), (e01, e03), (e01, e02), (e01, e23), (e02, e13), (e03, e12))
    widest = np.max([np.linalg.norm(np.cross(u, v), axis=1) for u, v in pairs], axis=0)
    longest = np.max([np.linalg.norm(e, axis=1) for e in (e01, e02, e03, e12, e13, e23)], axis=0)
    return dot(e01, np.cross(e02, e03)) / widest, longest


def four_pair_fractions(x, dx):
    """Float64 port of the plane rule for the four vertex-face pairs of one tetrahedron, without the edge pairs.

    Valid when every vertex projects into its opposite face, where the closest-point axis is the face normal.
    """
    fraction = np.ones(4)
    for i in range(4):
        face = [j for j in range(4) if j != i]
        a, b, c = x[face]
        n = np.cross(b - a, c - a)
        n /= np.linalg.norm(n)
        gap = n @ (x[i] - a)
        n, gap = n * np.sign(gap), abs(gap)
        v, w, _ = np.linalg.solve(np.stack([b - a, c - a, n], axis=1), x[i] - a)
        assert min(v, w, 1.0 - v - w) > 0.0 and gap > 2.0 * EPS
        vertex_approach = max(-(n @ dx[i]), 0.0)
        face_approach = max(max(n @ dx[j] for j in face), 0.0)
        share = 0.5
        if vertex_approach + face_approach > 0.0:
            share = face_approach / (vertex_approach + face_approach)
        lo = max(0.05, EPS / gap)
        point = a + min(max(share, lo), 1.0 - lo) * gap * n
        for j, side in [(i, 1.0)] + [(j, -1.0) for j in face]:
            s0 = side * (n @ (x[j] - point)) - EPS
            s1 = s0 + side * (n @ dx[j])
            if s1 < 0.0:
                fraction[j] = min(fraction[j], float(np.clip(GAMMA * s0 / (s0 - s1), 0.0, 1.0)))
    return fraction


def positions(values):
    return wp.array(np.asarray(values, dtype=np.float32), dtype=wp.vec3, device=DEVICE)


def project(dat, current, proposed):
    """One projection of NumPy positions; returns the FP32 result."""
    out = wp.zeros(len(current), dtype=wp.vec3, device=DEVICE)
    dat.project(positions(current), positions(proposed), out)
    return out.numpy()


class TestVertexAgainstTriangle(unittest.TestCase):
    """One triangle (vertices 0 to 2) under one loose vertex (3) at height ``H``."""

    H = 0.01
    X = np.array([[0.0, 0.0, 0.0], [0.125, 0.0, 0.0], [0.0, 0.125, 0.0], [0.03125, 0.03125, H]], dtype=np.float32)

    def make(self, *, listed=True, fixed=(1, 1, 1, 0), surface_vertices=(0, 1, 2, 3), query_radius=0.05):
        surface = SurfaceStandIn(4, [[0, 1, 2]], surface_vertices)
        detector = RowsStandIn(surface, query_radius, vt_rows=[(3, [0])] if listed else [])
        return DivideAndTruncate(surface, detector, np.zeros((0, 4), dtype=np.int32), fixed=fixed)

    def test_vertex_driven_through_a_fixed_triangle_stops_at_the_gamma_fraction_of_its_room(self):
        dat = self.make()
        target = self.X.copy()
        target[3, 2] = -0.05
        out = project(dat, self.X, target)
        np.testing.assert_array_equal(out[:3], self.X[:3])
        np.testing.assert_array_equal(out[3, :2], self.X[3, :2])
        # The triangle does not approach, so it keeps a twentieth of the gap and the vertex gamma of the rest less
        # eps. FP32 evaluates this at 1e-2 m with a few ulps of 1e-9 m each.
        expected = self.H - GAMMA * (0.95 * self.H - EPS)
        self.assertAlmostEqual(float(out[3, 2]), expected, delta=1.0e-8)
        self.assertEqual(int(dat.refresh.numpy()[0]), 0)
        np.testing.assert_array_equal(dat.mean.numpy(), np.zeros((1, 3), dtype=np.float32))

    def test_vertex_and_free_triangle_driven_together_keep_a_positive_gap(self):
        dat = self.make(fixed=None)
        target = self.X.copy()
        target[3, 2] = -0.05
        out = project(dat, self.X, target).astype(np.float64)
        # The common translation is a quarter of the vertex displacement; relative to it both sides approach and
        # each keeps the fraction 1 - gamma of its room: (1 - gamma) H + 2 gamma eps remains.
        np.testing.assert_allclose(dat.mean.numpy()[0], [0.0, 0.0, -0.015], atol=1.0e-9)
        gap = out[3, 2] - out[:3, 2]
        np.testing.assert_allclose(gap, (1.0 - GAMMA) * self.H + 2.0 * GAMMA * EPS, atol=1.0e-8)
        self.assertGreater(gap.min(), 2.0 * EPS)
        self.assertEqual(int(dat.refresh.numpy()[0]), 0)
        # Without the row the same proposal passes whole, up to the travel radius, and the vertex ends below.
        unlisted = project(self.make(listed=False, fixed=None), self.X, target)
        self.assertLess(float(unlisted[3, 2] - unlisted[0, 2]), 0.0)

    def test_tangential_and_separating_motion_is_kept_whole(self):
        for shift in ([0.25, -0.5, 0.0], [0.0, 0.0, 0.015625], [-0.125, 0.25, 0.5]):
            with self.subTest(shift=shift):
                dat = self.make(query_radius=8.0)
                target = self.X.copy()
                target[3] += np.array(shift, dtype=np.float32)
                target[:3] += np.float32(1.0)  # ignored: the triangle is fixed
                out = project(dat, self.X, target)
                self.assertTrue(np.all(dat._fraction.numpy() == 1.0))
                # The shifts are multiples of 2^-6 at coordinates below 1: FP32 adds them without rounding, apart
                # from the height H of the vertex, which costs at most one ulp of the result.
                np.testing.assert_array_equal(out[3, :2], target[3, :2])
                self.assertLessEqual(abs(float(out[3, 2]) - float(target[3, 2])), 2.0**-23 * abs(float(target[3, 2])))
                np.testing.assert_array_equal(out[:3], self.X[:3])

    def test_unlisted_vertex_moves_at_most_the_travel_radius_and_asks_for_detection(self):
        dat = self.make(listed=False)
        radius = dat.travel_radius
        self.assertAlmostEqual(radius, GAMMA * 0.05 / 2.0, delta=1.0e-15)
        direction = np.array([0.6, 0.0, -0.8])
        target = self.X.copy()
        target[3] += (100.0 * direction).astype(np.float32)
        current = positions(self.X)
        proposed, out = positions(target), wp.zeros(4, dtype=wp.vec3, device=DEVICE)
        dat.project(current, proposed, out)
        moved = out.numpy()[3].astype(np.float64) - self.X[3]
        # The ball is solved in FP32 and the result stored at 1e-2 m with an ulp of 1e-9 m, 1e-7 of the radius;
        # 1e-5 leaves room for the rounding of the root itself.
        self.assertAlmostEqual(np.linalg.norm(moved) / radius, 1.0, delta=1.0e-5)
        np.testing.assert_allclose(moved / np.linalg.norm(moved), direction, atol=1.0e-5)
        self.assertEqual(int(dat.refresh.numpy()[0]), 1)

        # The budget is spent: the same proposal from the new position does not move the vertex any further.
        again = wp.zeros(4, dtype=wp.vec3, device=DEVICE)
        dat.project(out, proposed, again)
        self.assertLess(np.linalg.norm(again.numpy()[3] - out.numpy()[3]), 1.0e-5 * radius)
        self.assertLessEqual(np.linalg.norm(dat._travel.numpy()[3]), radius * (1.0 + 1.0e-5))
        self.assertEqual(int(dat.refresh.numpy()[0]), 1)

        dat.detect(again)
        self.assertEqual(int(dat.refresh.numpy()[0]), 0)
        np.testing.assert_array_equal(dat._travel.numpy(), np.zeros((4, 3), dtype=np.float32))
        dat.project(again, proposed, out)
        self.assertAlmostEqual(
            np.linalg.norm(out.numpy()[3].astype(np.float64) - again.numpy()[3]) / radius, 1.0, delta=1.0e-5
        )

    def test_travel_accumulates_over_projections_and_bounds_only_surface_vertices(self):
        dat = self.make(listed=False)
        radius = dat.travel_radius
        x = self.X.copy()
        for expected, raised in ((0.6, 0), (1.0, 1)):
            target = x.copy()
            target[3, 0] += np.float32(0.6 * radius)
            x = project(dat, x, target)
            self.assertAlmostEqual(float(x[3, 0] - self.X[3, 0]) / radius, expected, delta=1.0e-5)
            self.assertEqual(int(dat.refresh.numpy()[0]), raised)

        interior = self.make(listed=False, surface_vertices=(0, 1, 2))
        target = self.X.copy()
        target[3] += np.array([64.0, 0.0, -128.0], dtype=np.float32)
        out = project(interior, self.X, target)
        # Rounding of H against 128 m: half an ulp of 128 m in the difference and in the sum.
        np.testing.assert_allclose(out[3], target[3], atol=2.0**-23 * 128.0, rtol=0.0)
        self.assertEqual(int(interior.refresh.numpy()[0]), 0)

    def test_invalid_arguments_are_rejected(self):
        surface = SurfaceStandIn(4, [[0, 1, 2]], (0, 1, 2, 3))
        detector = RowsStandIn(surface, 0.05)
        tets = np.zeros((0, 4), dtype=np.int32)
        for gamma in (0.0, 1.0, float("nan")):
            with self.assertRaises(ValueError):
                DivideAndTruncate(surface, detector, tets, gamma=gamma)
        with self.assertRaises(ValueError):
            DivideAndTruncate(surface, detector, np.zeros((1, 3), dtype=np.int32))
        with self.assertRaises(ValueError):
            DivideAndTruncate(surface, detector, np.array([[0, 1, 2, 4]], dtype=np.int32))
        with self.assertRaises(ValueError):
            DivideAndTruncate(surface, detector, tets, fixed=np.zeros(3, dtype=np.int32))
        with self.assertRaises(ValueError):
            DivideAndTruncate(surface, RowsStandIn(surface, 0.0), tets)
        dat = DivideAndTruncate(surface, detector, tets)
        x = positions(self.X)
        with self.assertRaises(ValueError):
            dat.project(x, positions(self.X), x)
        with self.assertRaises(ValueError):
            dat.project(x, positions(self.X[:3]), wp.zeros(4, dtype=wp.vec3, device=DEVICE))
        if wp.is_cuda_available():
            # Warp 1.20 does not refuse every launch with an array of another device: a CPU launch that writes
            # to a CUDA array ends the process. The class has to refuse it first.
            elsewhere = "cpu" if wp.get_device(DEVICE).is_cuda else "cuda:0"
            with self.assertRaises(ValueError):
                dat.project(x, positions(self.X), wp.zeros(4, dtype=wp.vec3, device=elsewhere))
            misplaced = RowsStandIn(surface, 0.05)
            misplaced.vt_count = wp.zeros(misplaced.vt_count.shape[0], dtype=wp.int32, device=elsewhere)
            with self.assertRaises(ValueError):
                DivideAndTruncate(surface, misplaced, tets)


class TestCommonTranslation(unittest.TestCase):
    def make(self, x, tets, triangles, **options):
        surface = SurfaceStandIn(len(x), triangles)
        detector = BruteForceDetector(surface, 0.02)
        dat = DivideAndTruncate(surface, detector, tets, **options)
        dat.detect(positions(x))
        return dat

    def test_translation_by_exact_binary_fractions_passes_bitwise(self):
        x, tets, triangles = two_cubes(0.125, 0.015625, shift=(0.25, 0.125))
        dat = self.make(x, tets, triangles)
        self.assertGreater(int(dat._detector.vt_count.numpy().sum()), 0)
        for shift in ([3.5, -2.25, 1024.0], [-4096.0, 0.0, 0.015625]):
            target = x + np.array(shift, dtype=np.float32)
            # Every coordinate here is a multiple of 2^-6 below 2^13: all sums are exact in FP32.
            np.testing.assert_array_equal((target - x).astype(np.float64), np.tile(shift, (len(x), 1)))
            out = project(dat, x, target)
            np.testing.assert_array_equal(out, target)
            np.testing.assert_array_equal(dat.mean.numpy()[0], np.array(shift, dtype=np.float32))
            np.testing.assert_array_equal(dat._travel.numpy(), np.zeros_like(x))
            self.assertEqual(int(dat.refresh.numpy()[0]), 0)

    def test_translation_passes_within_four_ulps_and_spends_no_travel(self):
        rng = np.random.default_rng(21)
        x, tets, triangles = two_cubes(0.1, 0.004)
        x = (x + rng.normal(scale=0.002, size=x.shape)).astype(np.float32)
        self.assertGreater(signed_volumes(x, tets).min(), 0.0)
        steps = 8
        for size in (1.0e-3, 0.3, 30.0):
            dat = self.make(x, tets, triangles)
            current, largest_ulp = x, 0.0
            for _ in range(steps):
                direction = rng.normal(size=3)
                target = (current + (size * direction / np.linalg.norm(direction)).astype(np.float32)).astype(
                    np.float32
                )
                out = project(dat, current, target)
                # proposed - current is rounded once (half an ulp of the largest coordinate M), so the relative
                # displacements are rounding residues of at most two ulps, kept or truncated; adding the mean and
                # the position rounds twice more: |out - proposed| <= 3.5 ulp(M) per coordinate.
                ulp = 2.0**-23 * max(np.abs(current).max(), np.abs(target).max())
                largest_ulp = max(largest_ulp, ulp)
                self.assertLessEqual(np.abs(out.astype(np.float64) - target).max(), 4.0 * ulp)
                self.assertEqual(int(dat.refresh.numpy()[0]), 0)
                self.assertGreater(signed_volumes(out, tets).min(), 0.0)
                current = out
            # The travel holds only the rounding residues, at most two ulps per coordinate and step. Even 240 m
            # of translation, eight steps of 30 m, use less than a tenth of the 8.5 mm travel radius.
            travel = np.linalg.norm(dat._travel.numpy(), axis=1).max()
            self.assertLessEqual(travel, steps * 2.0 * np.sqrt(3.0) * largest_ulp)
            self.assertLess(travel, 0.1 * dat.travel_radius)

    def test_fixed_vertex_stops_the_frame_and_stays_where_it_is(self):
        x, tets, triangles = two_cubes(0.1, 0.004)
        fixed = np.zeros(len(x), dtype=np.int32)
        fixed[4] = 1
        x[4, 1] = -0.0
        dat = self.make(x, tets, triangles, fixed=fixed)
        target = x + np.array([1.0, 0.0, 0.0], dtype=np.float32)
        out = project(dat, x, target)
        np.testing.assert_array_equal(dat.mean.numpy(), np.zeros((1, 3), dtype=np.float32))
        # The fixed row is copied, not summed with a zero step: even the sign of a zero coordinate survives.
        np.testing.assert_array_equal(out[4], x[4])
        self.assertTrue(np.signbit(out[4, 1]))
        # In the world frame the translation is ordinary travel: every surface vertex stops at the radius.
        moved = np.linalg.norm(out.astype(np.float64) - x, axis=1)
        surface = np.setdiff1d(np.unique(triangles), [4])
        self.assertLessEqual(moved[surface].max(), dat.travel_radius * (1.0 + 1.0e-5))
        self.assertGreater(moved[surface].min(), 0.0)
        self.assertEqual(int(dat.refresh.numpy()[0]), 1)
        self.assertGreater(signed_volumes(out, tets).min(), 0.0)

    def test_mean_of_every_tree_of_sums_is_the_rounded_float64_mean_and_repeats_bitwise(self):
        rng = np.random.default_rng(23)
        no_faces, no_tets = np.zeros((0, 3), dtype=np.int32), np.zeros((0, 4), dtype=np.int32)
        # The sums are taken ten at a time: one vertex, one block, and up to five levels whose last blocks are
        # full, hold one term or lack one.
        for count in (1, 2, 9, 10, 11, 99, 100, 101, 1000, 1001, 8965, 10001, 12345):
            with self.subTest(count=count):
                x = (rng.normal(size=(count, 3)) + 100.0).astype(np.float32)
                target = (x + rng.normal(scale=3.0, size=x.shape) + np.array([40.0, -7.0, 0.01])).astype(np.float32)
                surface = SurfaceStandIn(count, no_faces)
                dat = DivideAndTruncate(surface, RowsStandIn(surface, 0.02), no_tets)
                first = project(dat, x, target)
                mean = dat.mean.numpy()[0].copy()
                # The kernel widens the FP32 differences. Their float64 sum errs by at most (count - 1) 2^-53
                # of the summed magnitudes in whatever order it is taken, the division by 2^-53 of the mean,
                # and the mean is rounded once to FP32. A term left out moves the mean by 3 / count.
                steps = (target - x).astype(np.float64)
                exact = np.array([math.fsum(steps[:, axis]) for axis in range(3)]) / count
                slack = count * 2.0**-53 * np.abs(steps).mean(axis=0) + 2.0**-52 * np.abs(exact)
                error = np.abs(mean.astype(np.float64) - exact)
                self.assertTrue(np.all(error <= 0.5 * np.spacing(np.abs(mean)).astype(np.float64) + slack))
                for _ in range(2):
                    np.testing.assert_array_equal(project(dat, x, target), first)
                    np.testing.assert_array_equal(dat.mean.numpy()[0], mean)

    def test_common_translation_is_the_mean_displacement_and_repeats_bitwise(self):
        rng = np.random.default_rng(22)
        x, tets = random_tets(rng, 2500)
        x += np.float32(100.0)
        target = (x + rng.normal(scale=3.0, size=x.shape) + np.array([40.0, -7.0, 0.01])).astype(np.float32)
        surface = SurfaceStandIn(len(x), np.zeros((0, 3), dtype=np.int32))
        dat = DivideAndTruncate(surface, RowsStandIn(surface, 0.02), tets)
        first = project(dat, x, target)
        mean = dat.mean.numpy()[0].copy()
        # Block sums in float64 of the FP32 differences are exact to 1e-12; the mean is then rounded once to FP32.
        expected = (target - x).astype(np.float64).mean(axis=0)
        np.testing.assert_allclose(mean, expected, atol=1.0e-10, rtol=2.0**-23)
        np.testing.assert_array_equal(project(dat, x, target), first)
        np.testing.assert_array_equal(dat.mean.numpy()[0], mean)


class TestTetrahedra(unittest.TestCase):
    def make(self, vertex_count, tets, **options):
        # No vertex is on the surface: only the seven pairs of every tetrahedron limit the update.
        surface = SurfaceStandIn(vertex_count, np.zeros((0, 3), dtype=np.int32))
        return DivideAndTruncate(surface, RowsStandIn(surface, 0.02), tets, **options)

    def test_squash_through_opposite_edges_is_stopped_by_seven_pairs_but_not_by_four(self):
        x = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float64)
        tets = np.array([[1, 0, 2, 3]], dtype=np.int32)
        self.assertGreater(signed_volumes(x, tets)[0], 0.0)
        target = x * np.array([1.0, 1.0, -0.5])
        self.assertLess(signed_volumes(target, tets)[0], 0.0)

        # Every vertex stays on its side of the plane it shares with its opposite face, and the volume flips.
        fraction = four_pair_fractions(x, target - x)
        np.testing.assert_array_equal(fraction, np.ones(4))
        self.assertLess(signed_volumes(x + fraction[:, None] * (target - x), tets)[0], 0.0)

        dat = self.make(4, tets)
        out = project(dat, x, target)
        # The edges 0-3 and 1-2 are 2 m apart and approach by 1.5 m each: both keep gamma (1 - eps) / 1.5 of it.
        np.testing.assert_allclose(dat._fraction.numpy(), GAMMA * (1.0 - EPS) / 1.5, rtol=1.0e-6)
        self.assertGreater(signed_volumes(out, tets)[0], 0.0)
        self.assertGreater(float(out[0, 2] - out[1, 2]), 2.0 * EPS)
        without = project(self.make(4, tets, prevent_inversion=False), x, target)
        self.assertLess(signed_volumes(without, tets)[0], 0.0)

    def test_a_surface_without_primitives_launches_no_thread_over_pairs(self):
        x = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float64)
        dat = self.make(4, np.array([[1, 0, 2, 3]], dtype=np.int32))
        with mock.patch.object(wp, "launch", wraps=wp.launch) as launch:
            project(dat, x, 0.5 * x)
        threads = {call.args[0].func.__name__: call.args[1] for call in launch.call_args_list}
        # The guard of the tetrahedra is launched and the planes of the pairs are not: Warp launches no kernel
        # for a dimension of zero.
        self.assertEqual(threads["_truncate_tetrahedra"], 1)
        self.assertEqual(threads["_truncate_pairs"], 0)

    def test_random_tetrahedra_under_large_displacements_keep_positive_volume(self):
        rng = np.random.default_rng(31)
        x, tets = random_tets(rng, 10000)
        dat = self.make(len(x), tets)
        inverted_proposals = 0
        for _ in range(4):
            target = (x + rng.normal(scale=2.0, size=x.shape)).astype(np.float32)
            inverted_proposals += int(np.count_nonzero(signed_volumes(target, tets) <= 0.0))
            out = project(dat, x, target)
            self.assertGreater(signed_volumes(out, tets).min(), 0.0)
            # The update is shortened, not cancelled: tetrahedra still move by a good part of their size.
            self.assertGreater(np.median(np.linalg.norm(out - x, axis=1)), 0.02)
            x = out
        self.assertGreater(inverted_proposals, 10000)

    @unittest.skipUnless(importlib.util.find_spec("pxr") is not None, "Install the examples extra for USD assets")
    def test_baymax_under_five_centimetre_noise_keeps_every_volume_positive(self):
        from newton_solver_fem import load_mesh

        mesh = load_mesh(BAYMAX)[0]
        rng = np.random.default_rng(32)
        tets = mesh.indices.astype(np.int32)
        x = mesh.vertices.astype(np.float32)
        self.assertGreater(signed_volumes(x, tets).min(), 0.0)
        surface = SurfaceStandIn(len(x), mesh.surface_triangles)
        dat = DivideAndTruncate(surface, RowsStandIn(surface, 0.01), tets)
        for _ in range(3):
            target = (x + rng.normal(scale=0.05, size=x.shape)).astype(np.float32)
            self.assertGreater(np.count_nonzero(signed_volumes(target, tets) <= 0.0), 10000)
            out = project(dat, x, target)
            self.assertGreater(signed_volumes(out, tets).min(), 0.0)
            moved = np.linalg.norm(out.astype(np.float64) - x - dat.mean.numpy()[0], axis=1)
            on_surface = surface.is_surface.numpy() == 1
            self.assertLessEqual(moved[on_surface].max(), dat.travel_radius * (1.0 + 1.0e-4))
            self.assertGreater(np.median(moved), 1.0e-4)
            self.assertEqual(int(dat.refresh.numpy()[0]), 1)
            dat.detect(positions(out))
            x = out

    def compare_early_out(self, x, tets, target, minimum_skipped, fixed=None):
        """Both variants of one projection; returns which tetrahedra are skipped and which the full rule leaves whole.

        The skipped ones follow from a float64 evaluation of the criterion: they show that the comparison is not
        empty, not which FP32 branch a borderline tetrahedron took.
        """
        results = []
        for early_out in (True, False):
            dat = self.make(len(x), tets, _tet_early_out=early_out, fixed=fixed)
            results.append((project(dat, x, target), dat._fraction.numpy(), dat._relative.numpy()))
        np.testing.assert_array_equal(results[0][1], results[1][1])
        np.testing.assert_array_equal(results[0][0], results[1][0])

        distance, longest = smallest_distance(x, tets)
        valid = distance > 0.0
        eps = np.maximum(EPS, 4.0 * 2.0**-23 * np.abs(x[tets]).max(axis=(1, 2)))
        lost = 32.0 * eps + 32.0 * longest * (eps + 2.0**-23 * longest) / np.where(valid, distance, np.inf)
        reach = 2.0 * np.linalg.norm(results[0][2].astype(np.float64)[tets], axis=2).max(axis=1)
        skipped = valid & (reach < 0.9 * (distance - lost))
        self.assertGreater(skipped.mean(), minimum_skipped)
        return skipped, np.all(results[1][1][tets] == 1.0, axis=1)

    def test_early_out_never_changes_the_fractions_of_thin_tetrahedra(self):
        rng = np.random.default_rng(33)
        count = 30000
        tets = np.arange(4 * count, dtype=np.int32).reshape(count, 4)
        # A fixed dummy vertex keeps the common translation at zero.
        fixed = np.zeros(4 * count + 1, dtype=np.int32)
        fixed[-1] = 1
        for offset in (0.0, 1.0, 10.0):
            for one_sided in (False, True):
                with self.subTest(offset=offset, one_sided=one_sided):
                    x = thin_tets(rng, count, offset)
                    distance, _ = smallest_distance(x, tets)
                    # Displacements of 0.3 to 0.5 of the smallest distance sit on both sides of the criterion,
                    # which fires below 0.45. One-sided: three vertices move a twentieth as far, so the shares
                    # of the planes sit at their clamp.
                    step = np.abs(distance)[:, None, None] * rng.uniform(0.3, 0.5, (count, 1, 1)) * np.ones((1, 4, 1))
                    if one_sided:
                        step[:, 1:] *= 0.05 * rng.uniform(0.5, 1.5, (count, 3, 1))
                    direction = rng.normal(size=(count, 4, 3))
                    direction /= np.linalg.norm(direction, axis=2, keepdims=True)
                    target = (x + (direction * step).reshape(-1, 3)).astype(np.float32)
                    skipped, untouched = self.compare_early_out(
                        np.concatenate([x, x[:1]]), tets, np.concatenate([target, x[:1]]), 0.01, fixed
                    )
                    # The full rule truncates many of these tetrahedra, through rounded closest-point axes, and
                    # none of those is among the skipped ones.
                    self.assertTrue(np.all(untouched[skipped]))
                    self.assertGreater(np.mean(~untouched), 0.02)

    def test_early_out_never_changes_the_result_for_regular_tetrahedra(self):
        rng = np.random.default_rng(34)
        x, tets = random_tets(rng, 20000)
        distance, _ = smallest_distance(x, tets)
        step = rng.normal(size=x.shape)
        step *= (
            np.repeat(distance * rng.uniform(0.05, 1.5, len(tets)), 4)[:, None] / np.linalg.norm(step, axis=1)[:, None]
        )
        skipped, untouched = self.compare_early_out(x, tets, (x + step).astype(np.float32), 0.2)
        # Every skipped tetrahedron is one the full rule leaves whole, and the full rule truncates others.
        self.assertTrue(np.all(untouched[skipped]))
        self.assertGreater(np.mean(~untouched), 0.05)

    @unittest.skipUnless(importlib.util.find_spec("pxr") is not None, "Install the examples extra for USD assets")
    def test_early_out_never_changes_the_result_for_baymax(self):
        from newton_solver_fem import load_mesh

        mesh = load_mesh(BAYMAX)[0]
        rng = np.random.default_rng(35)
        tets = mesh.indices.astype(np.int32)
        x = mesh.vertices.astype(np.float32)
        for scale, minimum_skipped in ((2.0e-4, 0.9), (2.0e-3, 0.2)):
            with self.subTest(scale=scale):
                target = (x + rng.normal(scale=scale, size=x.shape)).astype(np.float32)
                self.compare_early_out(x, tets, target, minimum_skipped)


class TestListedPairs(unittest.TestCase):
    def test_two_bodies_pushed_into_each_other_never_intersect(self):
        rng = np.random.default_rng(41)
        size, query_radius = 0.1, 0.02
        x, tets, triangles = two_cubes(size, 0.004)
        surface = SurfaceStandIn(len(x), triangles)
        detector = BruteForceDetector(surface, query_radius)
        dat = DivideAndTruncate(surface, detector, tets)
        current, proposed = positions(x), positions(x)
        out = wp.zeros(len(x), dtype=wp.vec3, device=DEVICE)
        dat.detect(current)
        first_body = np.arange(len(x)) < 9
        raw_failures = refreshes = listed = 0
        closest = np.inf
        for _ in range(100):
            start = current.numpy()
            # Each body is thrown at the other by up to half its size, and every vertex by a few centimetres more.
            push = rng.uniform(0.2, 0.5) * size * np.where(first_body, 1.0, -1.0)
            target = start + rng.normal(scale=0.03, size=start.shape)
            target[:, 0] += push
            target = target.astype(np.float32)
            if crossings(target, surface.edge_ids, triangles) > 0 or signed_volumes(target, tets).min() <= 0.0:
                raw_failures += 1
            proposed.assign(target)
            dat.project(current, proposed, out)

            result = out.numpy()
            self.assertEqual(crossings(result, surface.edge_ids, triangles), 0)
            self.assertGreater(signed_volumes(result, tets).min(), 0.0)
            vt, ee = detector.pair_distances(result)
            closest = min(closest, vt.min(), ee.min())
            self.assertLessEqual(np.linalg.norm(dat._travel.numpy(), axis=1).max(), dat.travel_radius * (1.0 + 1.0e-4))
            listed += int(detector.vt_count.numpy().sum() + detector.ee_count.numpy().sum())
            current, out = out, current
            if dat.refresh.numpy()[0]:
                dat.detect(current)
                refreshes += 1
        # Nearly every raw proposal would have intersected or inverted, the bodies did meet, and rows were in use.
        self.assertGreater(raw_failures, 90)
        self.assertGreater(listed, 1000)
        self.assertGreater(refreshes, 10)
        self.assertLess(closest, 1.0e-4)
        # Pairs end at least eps from their plane on either side; one eps is left to FP32 rounding over 100 steps.
        self.assertGreater(closest, EPS)
        final = current.numpy()
        self.assertGreater(np.abs(final - x).max(), 0.01)


class TestPairList(unittest.TestCase):
    """The planes are placed from the detector's pair list while it is complete and from its rows otherwise."""

    # Reaches 36 vertex-triangle and 75 edge-edge pairs between two cubes of 100 mm that are 4 mm apart.
    QUERY_RADIUS = 0.05

    def setUp(self):
        self.rng = np.random.default_rng(61)
        self.x, self.tets, triangles = two_cubes(0.1, 0.004)
        self.surface = SurfaceStandIn(len(self.x), triangles)
        # The centre of the first cube is no surface vertex: the vertex rows of the second cube are not its ids.
        self.assertFalse(np.array_equal(self.surface.vertex_ids, np.arange(len(self.surface.vertex_ids))))
        self.rows = BruteForceDetector(self.surface, self.QUERY_RADIUS).listed_rows(self.x)
        self.half = [[(row, entries) for row, entries in kind if row % 2 == 0] for kind in self.rows]
        self.rest = [[(row, entries) for row, entries in kind if row % 2 == 1] for kind in self.rows]
        # The cubes are thrown 16 mm into each other; only the planes of the pairs hold them apart.
        first_body = (np.arange(len(self.x)) < 9)[:, None]
        push = np.where(first_body, 1.0, -1.0) * np.array([0.01, 0.0, 0.0])
        self.target = (self.x + self.rng.normal(scale=0.004, size=self.x.shape) + push).astype(np.float32)

    def project(self, detector, threads=None):
        """Return the fractions and the positions of one projection with ``detector``."""
        dat = DivideAndTruncate(self.surface, detector, self.tets, prevent_inversion=False)
        if threads is not None:
            dat._pair_threads = threads
        out = project(dat, self.x, self.target)
        return dat._fraction.numpy(), out

    def assert_same(self, detector, expected, threads=None):
        fraction, out = self.project(detector, threads)
        # Bitwise: a fraction is a minimum over the planes of its vertex in whatever order they come.
        np.testing.assert_array_equal(fraction, expected[0])
        np.testing.assert_array_equal(out, expected[1])

    def test_planes_of_the_pair_list_equal_those_of_the_rows(self):
        surface, rows, half, rest = self.surface, self.rows, self.half, self.rest
        every = self.project(RowsStandIn(surface, self.QUERY_RADIUS, *rows))
        some = self.project(RowsStandIn(surface, self.QUERY_RADIUS, *half))
        none = self.project(RowsStandIn(surface, self.QUERY_RADIUS))
        counts = [sum(len(entries) for row, entries in kind) for kind in rows]
        self.assertEqual(counts, [36, 75])
        # Vertices of both cubes are held back, by the pairs alone, and the planes of the second half of the
        # rows hold some of them.
        self.assertGreaterEqual(int(np.count_nonzero(every[0] < 1.0)), 8)
        self.assertGreaterEqual(int(np.count_nonzero(every[0] < some[0])), 2)
        np.testing.assert_array_equal(none[0], 1.0)

        # A complete list in another order than the rows.
        self.assert_same(ListStandIn(surface, self.QUERY_RADIUS, *rows, listed=rows, rng=self.rng), every)
        # The list is what is read: empty rows beside it change nothing, and nothing behind its count is read.
        self.assert_same(ListStandIn(surface, self.QUERY_RADIUS, listed=rows, rng=self.rng), every)
        self.assert_same(ListStandIn(surface, self.QUERY_RADIUS, *half, listed=half, tail=rest, rng=self.rng), some)
        self.assert_same(ListStandIn(surface, self.QUERY_RADIUS, *rows, listed=half, rng=self.rng), some)
        # A list that ends with its last pair is complete.
        self.assert_same(ListStandIn(surface, self.QUERY_RADIUS, listed=rows, capacity=sum(counts)), every)
        # Fewer threads than pairs, as for a list longer than the largest launch: each takes several pairs.
        for threads in (1, 7, sum(counts) - 1):
            self.assert_same(ListStandIn(surface, self.QUERY_RADIUS, listed=rows, rng=self.rng), every, threads)

    def test_a_pair_list_that_is_too_short_is_not_read_and_the_rows_are(self):
        surface, rows, half = self.surface, self.rows, self.half
        every = self.project(RowsStandIn(surface, self.QUERY_RADIUS, *rows))
        total = sum(len(entries) for kind in rows for row, entries in kind)
        # The count says that pairs found no room. Then the rows hold every pair and the list only some: one
        # pair short, a few, one, and a list without any entry.
        for capacity in (total - 1, 5, 1, 0):
            with self.subTest(capacity=capacity):
                detector = ListStandIn(surface, self.QUERY_RADIUS, *rows, listed=rows, capacity=capacity, rng=self.rng)
                self.assertEqual(detector.pairs.shape[0], capacity)
                self.assertEqual(int(detector.pair_count.numpy()[0]), total)
                self.assert_same(detector, every)
                # Fewer threads than rows: each takes several rows.
                self.assert_same(detector, every, threads=3)
        # The rows decide alone: half of them under a list that names every pair give the planes of that half.
        some = self.project(RowsStandIn(surface, self.QUERY_RADIUS, *half))
        self.assert_same(ListStandIn(surface, self.QUERY_RADIUS, *half, listed=rows, capacity=total - 1), some)

    def test_the_pair_in_every_position_of_the_list_places_its_plane(self):
        surface, rows = self.surface, self.rows
        every = self.project(RowsStandIn(surface, self.QUERY_RADIUS, *rows))
        detector = ListStandIn(surface, self.QUERY_RADIUS, listed=rows)
        entries = detector.pairs.numpy()
        total = len(entries)
        self.assertEqual(total, 111)
        binding = 0
        for shift in range(total):
            # Every pair is the last of the list once, and the first once.
            detector.pairs.assign(np.roll(entries, shift, axis=0))
            detector.pair_count.assign([total])
            self.assert_same(detector, every)
            # Without the last pair of the list a vertex moves further whenever the plane of that pair binds.
            detector.pair_count.assign([total - 1])
            binding += not np.array_equal(self.project(detector)[0], every[0])
        # Leaving out the last pair is seen only where its plane binds, which several pairs do.
        self.assertGreaterEqual(binding, 4)

    def test_the_launch_over_the_pairs_has_threads_for_the_list_and_for_the_rows(self):
        surface, rows = self.surface, self.rows
        row_count = len(surface.vertex_ids) + len(surface.edge_ids)
        total = sum(len(entries) for kind in rows for row, entries in kind)
        self.assertEqual((row_count, total), (52, 111))
        cuda = wp.get_device(DEVICE).is_cuda
        # On CUDA one thread per entry of the list or per row, whichever are more: the rows are read when the
        # list is too short for the pairs, and each then has a thread of its own. On the CPU one thread takes all.
        for capacity, threads in ((total, 111), (row_count + 1, 53), (row_count, 52), (row_count - 1, 52), (1, 52)):
            with self.subTest(capacity=capacity):
                detector = ListStandIn(surface, self.QUERY_RADIUS, *rows, listed=rows, capacity=capacity)
                dat = DivideAndTruncate(surface, detector, self.tets)
                self.assertEqual(dat._pair_threads, threads if cuda else 1)
        dat = DivideAndTruncate(surface, RowsStandIn(surface, self.QUERY_RADIUS, *rows), self.tets)
        self.assertEqual(dat._pair_threads, row_count if cuda else 1)


class TestGraphCapture(unittest.TestCase):
    def setUp(self):
        if not wp.get_device(DEVICE).is_cuda:
            self.skipTest("CUDA graph capture requires a CUDA device")

    def replay(self, x, tets, triangles, targets, *, expect_truncation):
        """Projections replayed from one captured graph against eager projections of a second instance."""
        surface = SurfaceStandIn(len(x), triangles)
        # Rows of the start positions, written on the host; the stand-in's detect does nothing, so that the
        # truncation's own part of detect can be recorded.
        vt_rows, ee_rows = BruteForceDetector(surface, 0.02).listed_rows(x)
        graph_dat, eager_dat = (
            DivideAndTruncate(surface, RowsStandIn(surface, 0.02, vt_rows, ee_rows), tets) for _ in range(2)
        )
        current, proposed = positions(x), positions(x)
        graph_out, eager_out = (wp.zeros(len(x), dtype=wp.vec3, device=DEVICE) for _ in range(2))
        graph_dat.project(current, proposed, graph_out)  # loads the kernels; the proposal is the current state
        np.testing.assert_array_equal(graph_dat._travel.numpy(), np.zeros_like(x))
        with wp.ScopedCapture(device=DEVICE) as capture:
            graph_dat.project(current, proposed, graph_out)
        with wp.ScopedCapture(device=DEVICE) as clear:
            graph_dat.detect(current)

        truncated = 0
        for step, target in enumerate(targets):
            proposed.assign(target)
            wp.capture_launch(capture.graph)
            eager_dat.project(current, proposed, eager_out)
            # Bitwise in every case: each fraction is a minimum over pairs, which no thread order changes, and the
            # mean is reduced in a fixed order.
            np.testing.assert_array_equal(graph_out.numpy(), eager_out.numpy())
            np.testing.assert_array_equal(graph_dat._travel.numpy(), eager_dat._travel.numpy())
            np.testing.assert_array_equal(graph_dat.mean.numpy(), eager_dat.mean.numpy())
            np.testing.assert_array_equal(graph_dat.refresh.numpy(), eager_dat.refresh.numpy())
            truncated += int(np.count_nonzero(graph_dat._fraction.numpy() < 1.0))
            self.assertFalse(np.array_equal(graph_out.numpy(), current.numpy()))
            current.assign(graph_out.numpy())
            if step == len(targets) // 2:
                wp.capture_launch(clear.graph)
                eager_dat.detect(current)
                np.testing.assert_array_equal(graph_dat._travel.numpy(), np.zeros_like(x))
                self.assertEqual(int(graph_dat.refresh.numpy()[0]), 0)
        self.assertEqual(truncated > 0, expect_truncation)

    def test_replayed_projection_without_active_pairs_equals_the_eager_one_bitwise(self):
        rng = np.random.default_rng(51)
        x, tets, triangles = two_cubes(0.1, 0.03)
        targets = [None] * 6
        state = x
        for i in range(6):
            # Sub-millimetre updates of 10 cm cubes that are 3 cm apart: no plane and no travel bound is reached.
            targets[i] = (state + rng.normal(scale=2.0e-4, size=x.shape) + [0.01, 0.0, 0.3]).astype(np.float32)
            state = targets[i]
        self.replay(x, tets, triangles, targets, expect_truncation=False)

    def test_replayed_projection_with_active_pairs_equals_the_eager_one_bitwise(self):
        rng = np.random.default_rng(52)
        x, tets, triangles = two_cubes(0.1, 0.004)
        first_body = (np.arange(len(x)) < 9)[:, None]
        targets = [None] * 6
        state = x
        for i in range(6):
            push = np.where(first_body, 1.0, -1.0) * np.array([0.003, 0.0, 0.0])
            targets[i] = (state + rng.normal(scale=0.002, size=x.shape) + push).astype(np.float32)
            state = targets[i]
        self.replay(x, tets, triangles, targets, expect_truncation=True)


if __name__ == "__main__":
    unittest.main()
