# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Division planes certify separated pairs in FP32 and their truncation keeps every vertex on its own side."""

import itertools
import os
import unittest

import numpy as np
import warp as wp

from newton_solver_fem._src.solvers.neural_soft_optimizer.contact.detection import vertex_triangle_separation
from newton_solver_fem._src.solvers.neural_soft_optimizer.contact.separators import (
    ee_division_plane,
    pair_separation_eps,
    plane_truncation_t,
    triangle_closest_point,
    vt_division_plane,
)

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")
GAMMA = 0.85
# Rows of a pair are (vertex, triangle corner, corner, corner) or (edge a end, a end, edge b end, b end); the sign
# says on which side of the plane the row lies, the normal pointing to the positive side.
VT_SIDES = np.array([1.0, -1.0, -1.0, -1.0])
EE_SIDES = np.array([1.0, 1.0, -1.0, -1.0])


@wp.kernel(enable_backward=False)
def _divide(
    x: wp.array2d[wp.vec3],
    dx: wp.array2d[wp.vec3],
    edge_edge: int,
    gamma: float,
    valid: wp.array[wp.int32],
    normal: wp.array[wp.vec3],
    point: wp.array[wp.vec3],
    eps: wp.array[float],
    fraction: wp.array2d[float],
):
    i = wp.tid()
    x0, x1, x2, x3 = x[i, 0], x[i, 1], x[i, 2], x[i, 3]
    d0, d1, d2, d3 = dx[i, 0], dx[i, 1], dx[i, 2], dx[i, 3]
    if edge_edge == 0:
        ok, n, p, e = vt_division_plane(x0, d0, x1, d1, x2, d2, x3, d3)
        valid[i] = wp.where(ok, 1, 0)
        normal[i] = n
        point[i] = p
        eps[i] = e
        fraction[i, 0] = plane_truncation_t(x0, d0, n, p, gamma, e)
        fraction[i, 1] = plane_truncation_t(x1, d1, -n, p, gamma, e)
    else:
        ok, n, p, e = ee_division_plane(x0, d0, x1, d1, x2, d2, x3, d3)
        valid[i] = wp.where(ok, 1, 0)
        normal[i] = n
        point[i] = p
        eps[i] = e
        fraction[i, 0] = plane_truncation_t(x0, d0, n, p, gamma, e)
        fraction[i, 1] = plane_truncation_t(x1, d1, n, p, gamma, e)
    fraction[i, 2] = plane_truncation_t(x2, d2, -normal[i], point[i], gamma, eps[i])
    fraction[i, 3] = plane_truncation_t(x3, d3, -normal[i], point[i], gamma, eps[i])


@wp.kernel(enable_backward=False)
def _eps_of(scale: wp.array[float], eps: wp.array[float]):
    # A pair whose largest coordinate, of either sign, is the scale.
    origin = wp.vec3(0.0)
    eps[wp.tid()] = pair_separation_eps(origin, origin, wp.vec3(0.0, -scale[wp.tid()], 0.0), origin)


@wp.kernel(enable_backward=False)
def _closest(x: wp.array2d[wp.vec3], by_point: wp.array[float], by_differences: wp.array[float]):
    i = wp.tid()
    by_point[i] = wp.length(x[i, 0] - triangle_closest_point(x[i, 1], x[i, 2], x[i, 3], x[i, 0]))
    separation, _weights = vertex_triangle_separation(x[i, 0], x[i, 1], x[i, 2], x[i, 3])
    by_differences[i] = wp.length(separation)


def divide(x, dx, edge_edge):
    """Planes and fractions of ``count`` pairs with FP32 rows ``x`` and ``dx`` of shape (count, 4, 3), as float64."""
    count = len(x)
    valid = wp.zeros(count, dtype=wp.int32, device=DEVICE)
    normal = wp.zeros(count, dtype=wp.vec3, device=DEVICE)
    point = wp.zeros(count, dtype=wp.vec3, device=DEVICE)
    eps = wp.zeros(count, dtype=float, device=DEVICE)
    fraction = wp.zeros((count, 4), dtype=float, device=DEVICE)
    wp.launch(
        _divide,
        count,
        [
            wp.array(x, dtype=wp.vec3, device=DEVICE),
            wp.array(dx, dtype=wp.vec3, device=DEVICE),
            int(edge_edge),
            GAMMA,
        ],
        [valid, normal, point, eps, fraction],
        device=DEVICE,
    )
    return (
        valid.numpy().astype(bool),
        normal.numpy().astype(np.float64),
        point.numpy().astype(np.float64),
        eps.numpy().astype(np.float64),
        fraction.numpy().astype(np.float64),
    )


def dot(a, b):
    return np.einsum("...i,...i", a, b)


def unit(rng, count):
    direction = rng.normal(size=(count, 3))
    return direction / np.linalg.norm(direction, axis=1, keepdims=True)


def point_segment_distance(p, a, b):
    d = b - a
    t = np.clip(dot(p - a, d) / np.maximum(dot(d, d), 1.0e-300), 0.0, 1.0)
    return np.linalg.norm(p - a - t[..., None] * d, axis=-1)


def point_triangle_distance(p, a, b, c):
    """Float64 distance: the height above the plane where the foot lies inside the triangle, else the nearest side.

    A triangle without area has only its sides; the sides also bound the height of a needle, whose foot test is
    the one ill-conditioned step.
    """
    ab, ac, ap = b - a, c - a, p - a
    n = np.cross(ab, ac)
    nn = dot(n, n)
    safe = np.where(nn > 0.0, nn, 1.0)
    v = dot(np.cross(ap, ac), n) / safe
    w = dot(np.cross(ab, ap), n) / safe
    inside = (nn > 0.0) & (v >= 0.0) & (w >= 0.0) & (v + w <= 1.0)
    edges = np.minimum(
        np.minimum(point_segment_distance(p, a, b), point_segment_distance(p, b, c)), point_segment_distance(p, c, a)
    )
    return np.where(inside, np.minimum(np.abs(dot(ap, n)) / np.sqrt(safe), edges), edges)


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


def vertex_triangle_pairs(rng, count, size, offset):
    """Vertices at 1e-6 to 1 times ``size`` from a point of a random triangle: its inside, an edge or a corner."""
    triangle = rng.uniform(-1.0, 1.0, (count, 3, 3)) * size
    weights = rng.dirichlet(np.ones(3), count)
    feature = rng.integers(0, 3, count)
    weights[feature == 1, 0] = 0.0
    weights[feature == 2, :2] = 0.0
    weights /= weights.sum(axis=1, keepdims=True)
    foot = np.einsum("ni,nij->nj", weights, triangle)
    normal = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    direction = np.where(rng.random((count, 1)) < 0.5, normal * rng.choice([-1.0, 1.0], (count, 1)), unit(rng, count))
    vertex = foot + size * 10.0 ** rng.uniform(-6.0, 0.0, (count, 1)) * direction
    return (np.concatenate([vertex[:, None], triangle], axis=1) + offset).astype(np.float32)


def needle_pairs(rng, count, base, offset):
    """Vertices 1e-6 to 1 times ``base`` from a point of a needle triangle whose corners are listed in random order.

    One edge is ``base`` [m] long. The third corner lies over a point of it or up to half its length beyond an end,
    one time in five exactly over an end, at a height of 1e-7 to 1e-1 of ``base``, one time in five at no
    height: such corners are collinear before rounding, and over an end two of them coincide.
    """
    along = np.where(rng.random(count) < 0.2, 0.0, rng.uniform(-0.5, 1.5, count))
    height = np.where(rng.random(count) < 0.2, 0.0, 10.0 ** rng.uniform(-7.0, -1.0, count))
    triangle = np.zeros((count, 3, 3))
    triangle[:, 1, 0] = base
    triangle[:, 2, 0] = along * base
    triangle[:, 2, 1] = height * base
    weights = rng.dirichlet(np.ones(3), count)
    feature = rng.integers(0, 3, count)
    weights[feature == 1, 0] = 0.0
    weights[feature == 2, :2] = 0.0
    weights /= weights.sum(axis=1, keepdims=True)
    foot = np.einsum("ni,nij->nj", weights, triangle)
    normal = np.array([0.0, 0.0, 1.0]) * rng.choice([-1.0, 1.0], (count, 1))
    direction = np.where(rng.random((count, 1)) < 0.5, normal, unit(rng, count))
    vertex = foot + base * 10.0 ** rng.uniform(-6.0, 0.0, (count, 1)) * direction
    order = np.argsort(rng.random((count, 3)), axis=1)
    triangle = np.take_along_axis(triangle, order[:, :, None], axis=1)
    # A random orthogonal frame for every pair, so that no edge is aligned with a coordinate axis.
    frame = np.linalg.qr(rng.normal(size=(count, 3, 3)))[0]
    local = np.concatenate([vertex[:, None], triangle], axis=1)
    return (np.einsum("nij,nkj->nki", frame, local) + offset).astype(np.float32)


def first_corner_sine_sq(x64):
    """sin^2 of the angle at the first listed triangle corner of float64 pairs; 0 where an edge there has no length."""
    u, v = x64[:, 2] - x64[:, 1], x64[:, 3] - x64[:, 1]
    lengths = dot(u, u) * dot(v, v)
    across = np.cross(u, v)
    return np.where(lengths > 0.0, dot(across, across) / np.where(lengths > 0.0, lengths, 1.0), 0.0)


def edge_edge_pairs(rng, count, size, offset, log_angle=None):
    """Edges whose lines are 1e-6 to 1 times ``size`` apart; ``log_angle`` bounds log10 of a small angle between them."""
    a0 = rng.uniform(-1.0, 1.0, (count, 3)) * size
    da = unit(rng, count) * size * rng.uniform(0.2, 2.0, (count, 1))
    if log_angle is None:
        db = unit(rng, count) * size * rng.uniform(0.2, 2.0, (count, 1))
    else:
        tilt = unit(rng, count)
        tilt -= dot(tilt, da)[:, None] * da / dot(da, da)[:, None]
        tilt /= np.linalg.norm(tilt, axis=1, keepdims=True)
        # One pair in ten is exactly parallel before rounding.
        angle = 10.0 ** rng.uniform(log_angle[0], log_angle[1], (count, 1)) * (rng.random((count, 1)) > 0.1)
        along = da / np.linalg.norm(da, axis=1, keepdims=True)
        db = (along * np.cos(angle) + tilt * np.sin(angle)) * size * rng.uniform(0.2, 2.0, (count, 1))
    across = np.cross(da, db)
    parallel = np.linalg.norm(across, axis=1) < 1.0e-9 * size * size
    across[parallel] = np.cross(da[parallel], unit(rng, int(parallel.sum())))
    across /= np.linalg.norm(across, axis=1, keepdims=True)
    on_a = a0 + rng.uniform(-0.2, 1.2, (count, 1)) * da
    b0 = on_a + size * 10.0 ** rng.uniform(-6.0, 0.0, (count, 1)) * across - rng.uniform(-0.2, 1.2, (count, 1)) * db
    return (np.stack([a0, a0 + da, b0, b0 + db], axis=1) + offset).astype(np.float32)


def displacements(rng, x, size):
    """Random displacements of 1e-3 to 10 times ``size`` per vertex: most of them drive the pair through itself."""
    count = len(x)
    direction = rng.normal(size=(count, 4, 3))
    direction /= np.linalg.norm(direction, axis=2, keepdims=True)
    return (direction * size * 10.0 ** rng.uniform(-3.0, 1.0, (count, 4, 1))).astype(np.float32)


class TestDivisionPlanes(unittest.TestCase):
    # (primitive size [m], coordinate offset [m]): unit and millimetre primitives at the origin and 1 m away,
    # centimetre primitives as in the target mesh, and unit primitives 10 m away where eps grows with the coordinates.
    # The three families of unit size establish the certification of every pair but the sides of some only, see
    # the end of check_pairs.
    FAMILIES = ((1.0, 0.0), (1.0e-3, 0.0), (1.0, 1.0), (1.0e-3, 1.0), (2.0e-2, 0.5), (1.0, 10.0))
    COUNT = 20000

    def check_pairs(self, x, size, edge_edge, minimum_distance):
        """Certification and the side of every vertex before and after truncation, for pairs far enough apart.

        The sides are established for a ``size`` up to 0.1 m. Above it the rounding that the float64 check has to
        allow reaches eps, and for the pairs where it does only the certification is.
        """
        rng = np.random.default_rng(len(x) + int(edge_edge))
        dx = displacements(rng, x, size)
        valid, normal, point, eps, fraction = divide(x, dx, edge_edge)
        x64, dx64 = x.astype(np.float64), dx.astype(np.float64)
        if edge_edge:
            distance = segment_segment_distance(x64[:, 0], x64[:, 1], x64[:, 2], x64[:, 3])
        else:
            distance = point_triangle_distance(x64[:, 0], x64[:, 1], x64[:, 2], x64[:, 3])
        tested = distance >= minimum_distance(eps, x64)
        self.assertGreater(tested.sum(), len(x) // 4)
        self.assertTrue(valid[tested].all(), f"{np.sum(~valid[tested])} separated pairs were not certified")

        sides = EE_SIDES if edge_edge else VT_SIDES
        before = sides * dot(normal[:, None], x64 - point[:, None])
        after = sides * dot(normal[:, None], x64 + fraction[:, :, None] * dx64 - point[:, None])
        np.testing.assert_allclose(np.linalg.norm(normal[tested], axis=1), 1.0, atol=1.0e-6)
        self.assertTrue(np.all((fraction >= 0.0) & (fraction <= 1.0)))

        # FP32 rounding that the float64 check has to allow. A dot product n . w of three products and two sums
        # with a rounded difference w is off by at most 4 * 2^-24 |w| = 2^-22 |w|.
        # Placement: the gap is the difference of two such projections of vectors inside the pair, and the plane
        # point is stored with half an ulp of the largest coordinate per component.
        extent = np.linalg.norm(x64 - x64[:, 2:3], axis=2).max(axis=1)
        largest = np.maximum(np.abs(x64).max(axis=(1, 2)), np.abs(point).max(axis=1))
        placement = (2.0**-21 * extent + 2.0**-23 * largest)[:, None]
        # Evaluation: plane_truncation_t projects x - d and the displacement once each.
        evaluation = 2.0**-22 * (np.linalg.norm(x64 - point[:, None], axis=2) + np.linalg.norm(dx64, axis=2))

        # A vertex that has eps of room keeps it; one that is closer, in a gap below 2 eps, does not approach.
        floor = np.minimum(before, eps[:, None]) - evaluation
        self.assertTrue(np.all(after[tested] >= floor[tested]), "a truncated vertex ended too close to its plane")
        # The 2 eps rule itself: a gap along the returned normal that is safely above 2 eps gives both sides eps.
        along = dot(normal[:, None], x64)
        gap = np.where(sides > 0, along, np.inf).min(axis=1) - np.where(sides < 0, along, -np.inf).max(axis=1)
        wide = tested & (gap >= 3.0 * eps + placement[:, 0])
        self.assertGreater(wide.sum(), tested.sum() // 2)
        self.assertTrue(np.all(before[wide] >= (eps[:, None] - placement)[wide]), "the plane is too close to a side")
        self.assertTrue(np.all(after[wide] >= (eps[:, None] - placement - evaluation)[wide]))
        if size <= 0.1:
            # For primitives up to decimetres the rounding is a fraction of eps, so the statements above put every
            # vertex strictly on its own side, at least eps / 2 from the plane.
            self.assertLess((placement + evaluation)[tested].max(), 0.5 * eps.min())
            self.assertGreater(after[wide].min(), 0.5 * eps.min())
        else:
            # For primitives of metre size the rounding allowed above is of the order of eps: placing a plane
            # costs up to 2^-21 of an extent of a few metres and evaluating it 2^-22 of displacements of up to
            # 10 m. At the origin and 1 m away, where eps is 1 um, the two exceed eps for about nine pairs in ten
            # (median 1.7 eps, up to 4.5 eps); 10 m away, where eps is 5 um, for one pair in 300 (median 0.6 eps,
            # up to 1.2 eps). For such a pair the statements above bound the error by the rounding model and do
            # not show on which side of its plane a vertex ends. The three families of metre size therefore
            # establish the certification of every pair, and the sides only of the pairs with a smaller allowance.
            self.assertGreater(((placement + evaluation) / eps[:, None])[tested].max(), 1.0)
        # The displacements are large enough to matter: most pairs are truncated.
        self.assertGreater(np.mean(fraction[tested].min(axis=1) < 1.0), 0.5)

    def test_separated_vertex_triangle_pairs_are_certified_and_stay_on_their_sides(self):
        rng = np.random.default_rng(11)
        for size, offset in self.FAMILIES:
            with self.subTest(size=size, offset=offset):
                x = vertex_triangle_pairs(rng, self.COUNT, size, offset * np.array([1.0, -0.7, 0.4]))
                # Measured over 2.4 million such pairs: all at 4 eps or more were certified; 10 eps keeps a margin.
                self.check_pairs(x, size, False, lambda eps, x64: 10.0 * eps)

    def test_needle_triangles_are_certified_in_every_corner_order(self):
        rng = np.random.default_rng(14)
        # Needles of 30 mm, the longest surface edges of the target mesh, at the origin and at coordinates as in
        # its scene, and of 2 mm. No height is left out: the family runs from a tenth of the edge down to
        # 1e-7 of it, below the rounding of the corners, and to corners that are collinear or coincide. Measured
        # separately over 25 million such pairs at 4 eps or more, with edges of 1 mm, 30 mm and 1 m and
        # coordinates up to 11 m: every pair was certified. That is a measurement and no proof. Not promised are
        # pairs closer than 4 eps and the width of the certified gap, which against a needle can be a small part
        # of the distance: the closest-point axis is accepted as soon as it certifies 2 eps.
        for base, offset in ((3.0e-2, 0.0), (3.0e-2, 0.5), (2.0e-3, 0.5)):
            with self.subTest(base=base, offset=offset):
                x = needle_pairs(rng, 3 * self.COUNT, base, offset * np.array([1.0, -0.7, 0.4]))
                x64 = x.astype(np.float64)
                far = point_triangle_distance(x64[:, 0], x64[:, 1], x64[:, 2], x64[:, 3]) >= 1.0e-5
                sine_sq = first_corner_sine_sq(x64)
                # The family holds what a face normal from the first corner alone cannot serve: corners below
                # 1e-4 rad, where the cross product of their edges is rounding, and triangles without area.
                self.assertGreater(np.count_nonzero(far & (sine_sq <= 1.0e-8)), len(x) // 10)
                area = np.linalg.norm(np.cross(x64[:, 2] - x64[:, 1], x64[:, 3] - x64[:, 1]), axis=1)
                self.assertGreater(np.count_nonzero(far & (area == 0.0)), len(x) // 100)
                self.check_pairs(x, base, False, lambda eps, x64: 10.0 * eps)

    def test_vertex_does_not_pass_through_a_needle_in_any_corner_order(self):
        rng = np.random.default_rng(15)
        count = 20000
        # The reviewed case: base 30 mm, height 2 um, a right angle at one end; the vertex 10 to 316 um above a
        # point of the face is driven 4 mm straight through it. With the sharp corner listed first the cross
        # product of the two long edges is rounding, and a face normal taken from it certified 4 pairs in 10.
        base, height, drive = 3.0e-2, 2.0e-6, 4.0e-3
        corners = np.array([[0.0, 0.0, 0.0], [base, 0.0, 0.0], [0.0, height, 0.0]])
        for order in itertools.permutations(range(3)):
            with self.subTest(order=order):
                foot = rng.dirichlet(np.ones(3), count) @ corners
                lift = 1.0e-6 * 10.0 ** rng.uniform(1.0, 2.5, (count, 1)) * rng.choice([-1.0, 1.0], (count, 1))
                local = np.concatenate(
                    [(foot + lift * [0.0, 0.0, 1.0])[:, None], np.broadcast_to(corners[list(order)], (count, 3, 3))],
                    axis=1,
                )
                frame = np.linalg.qr(rng.normal(size=(count, 3, 3)))[0]
                x = (np.einsum("nij,nkj->nki", frame, local) + [0.3, -0.2, 0.25]).astype(np.float32)
                x64 = x.astype(np.float64)
                # The right-angle corner gives the face normal of the rounded triangle to float64 accuracy.
                right = 1 + order.index(0)
                normal = np.cross(
                    x64[:, 1 + order.index(1)] - x64[:, right], x64[:, 1 + order.index(2)] - x64[:, right]
                )
                normal /= np.linalg.norm(normal, axis=1, keepdims=True)
                above = dot(x64[:, 0] - x64[:, right], normal)
                self.assertGreater(np.abs(above).min(), 9.0e-6)
                dx = np.zeros_like(x)
                dx[:, 0] = -np.sign(above)[:, None] * normal * drive
                valid, _, _, eps, fraction = divide(x, dx, False)
                self.assertTrue(valid.all(), f"{np.sum(~valid)} of {count} pairs were not certified")
                np.testing.assert_array_equal(fraction[:, 1:], 1.0)
                after = np.sign(above) * (above + fraction[:, 0] * dot(dx[:, 0].astype(np.float64), normal))
                # The vertex stops above the face: it keeps eps from a plane that has the whole triangle behind it.
                self.assertGreater(after.min(), 0.5 * eps.min())
                self.assertLess(after.max(), np.abs(above).max())

    def test_closest_point_and_detector_separation_agree_and_differ_in_rounding_only(self):
        rng = np.random.default_rng(16)
        size = 2.0e-2
        errors = {}
        for offset in (0.5, 100.0):
            x = vertex_triangle_pairs(rng, self.COUNT, size, offset * np.array([1.0, -0.7, 0.4]))
            by_point = wp.zeros(len(x), dtype=float, device=DEVICE)
            by_differences = wp.zeros(len(x), dtype=float, device=DEVICE)
            wp.launch(
                _closest, len(x), [wp.array(x, dtype=wp.vec3, device=DEVICE)], [by_point, by_differences], device=DEVICE
            )
            x64 = x.astype(np.float64)
            distance = point_triangle_distance(x64[:, 0], x64[:, 1], x64[:, 2], x64[:, 3])
            ulp = float(np.spacing(np.float32(offset)))
            errors[offset] = (
                np.abs(by_point.numpy() - distance).max(),
                np.abs(by_differences.numpy() - distance).max(),
            )
            # Both are the distance to the same closest point. The one of the division planes is taken to a point
            # stored in coordinates and is off by up to about two of their ulps (measured 1.4 over 500,000 pairs
            # at either offset), which the four ulps of eps cover.
            self.assertLess(errors[offset][0], 3.0 * ulp)
            # The one of the detector is assembled from differences inside the pair: its error is a part of the
            # size of the pair (5e-6 measured) wherever the pair is.
            self.assertLess(errors[offset][1], 2.0e-5 * size)
        # Why two functions exist: at 100 m the point in coordinates is off by micrometres, twenty times the
        # tolerance of a detection there, and the differences are as exact as at the origin.
        self.assertGreater(errors[100.0][0], 20.0 * errors[100.0][1])
        self.assertGreater(errors[100.0][0], 5.0e-6)

    def test_separated_edge_edge_pairs_are_certified_and_stay_on_their_sides(self):
        rng = np.random.default_rng(12)
        for size, offset in self.FAMILIES:
            with self.subTest(size=size, offset=offset):
                x = edge_edge_pairs(rng, self.COUNT, size, offset * np.array([1.0, -0.7, 0.4]))
                self.check_pairs(x, size, True, lambda eps, x64: 10.0 * eps)

    def test_near_parallel_edges_are_certified_beyond_their_angle_tolerance(self):
        def minimum_distance(eps, x64):
            # The common normal of edges within 1e-4 rad is not trusted, and the remaining axes separate two
            # crossing edges only if they are further apart than that angle times their length.
            length = np.maximum(
                np.linalg.norm(x64[:, 1] - x64[:, 0], axis=1), np.linalg.norm(x64[:, 3] - x64[:, 2], axis=1)
            )
            return 10.0 * eps + 2.0e-4 * length

        rng = np.random.default_rng(13)
        for size, offset in self.FAMILIES:
            with self.subTest(size=size, offset=offset):
                x = edge_edge_pairs(rng, self.COUNT, size, offset * np.array([1.0, -0.7, 0.4]), log_angle=(-7.0, -2.0))
                self.check_pairs(x, size, True, minimum_distance)

    def test_touching_pairs_are_skipped(self):
        # Coordinates are multiples of 1/8 so that contact is exact in FP32, in three axis orders and at two offsets.
        vertex_triangle = np.array(
            [
                [[0.25, 0.25, 0.0], [0, 0, 0], [1, 0, 0], [0, 1, 0]],  # inside the triangle
                [[0.5, 0.0, 0.0], [0, 0, 0], [1, 0, 0], [0, 1, 0]],  # on an edge
                [[0.5, 0.5, 0.0], [0, 0, 0], [1, 0, 0], [0, 1, 0]],  # on the hypotenuse
                [[0.0, 0.0, 0.0], [0, 0, 0], [1, 0, 0], [0, 1, 0]],  # on a corner
            ],
            dtype=np.float64,
        )
        edge_edge = np.array(
            [
                [[0, 0, 0], [1, 0, 0], [0.5, -0.5, 0], [0.5, 0.5, 0]],  # crossing
                [[0, 0, 0], [1, 0, 0], [0.5, 0, 0], [0.5, 1, 0]],  # end on the other edge
                [[0, 0, 0], [1, 0, 0], [0.5, 0, 0], [1.5, 0, 0]],  # collinear and overlapping
                [[0, 0, 0], [1, 0, 0], [1, 0, 0], [1, 1, 1]],  # sharing an end
            ],
            dtype=np.float64,
        )
        for base, is_edge in ((vertex_triangle, False), (edge_edge, True)):
            pairs = np.concatenate(
                [base[:, :, order] + shift for order in ([0, 1, 2], [1, 2, 0], [2, 0, 1]) for shift in (0.0, 4.0)]
            ).astype(np.float32)
            dx = displacements(np.random.default_rng(3), pairs, 1.0)
            valid, _, _, _, _ = divide(pairs, dx, is_edge)
            self.assertFalse(valid.any())
            # The same pairs with the vertex or the first edge moved off are certified, so contact is what was rejected.
            lifted = pairs.copy()
            lifted[:, : 2 if is_edge else 1] += np.array([0.125, 0.25, 0.5], dtype=np.float32)
            self.assertTrue(divide(lifted, dx, is_edge)[0].all())

    def test_gap_is_shared_by_own_approach_with_a_twentieth_kept_for_either_side(self):
        height = 0.5
        pair = np.array([[0.25, 0.25, height], [0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        # (vertex approach, triangle approach) [m] and the expected share of the gap below the plane.
        cases = (
            (1.0, 0.0, 0.05),
            (0.0, 1.0, 0.95),
            (1.0, 1.0, 0.5),
            (3.0, 1.0, 0.25),
            (0.0, 0.0, 0.5),
            (1.0, 0.01, 0.05),
        )
        x = np.repeat(pair[None], len(cases), axis=0)
        dx = np.zeros_like(x)
        for i, (vertex, triangle, _) in enumerate(cases):
            dx[i, 0, 2] = -vertex
            dx[i, 1:, 2] = triangle
        valid, normal, point, eps, fraction = divide(x, dx, False)
        self.assertTrue(valid.all())
        np.testing.assert_allclose(normal, np.tile([0.0, 0.0, 1.0], (len(cases), 1)), atol=1.0e-6)
        # The plane is measured from the triangle: its height is the triangle's share of the gap. The formula
        # printed in the paper would give the complement, 0.95 for the first case.
        np.testing.assert_allclose(point[:, 2] / height, [share for _, _, share in cases], rtol=1.0e-6)
        # Each side keeps the fraction gamma of its room in front of the plane, less eps.
        for i, (vertex, triangle, share) in enumerate(cases):
            if vertex > 0.0:
                room = (1.0 - share) * height - eps[i]
                self.assertAlmostEqual(fraction[i, 0], min(1.0, GAMMA * room / vertex), delta=1.0e-6)
            if triangle > 0.0:
                room = share * height - eps[i]
                np.testing.assert_allclose(fraction[i, 1:], min(1.0, GAMMA * room / triangle), atol=1.0e-6)

    def test_gap_below_two_eps_is_halved_and_only_separation_is_allowed(self):
        height = 1.5e-6
        pair = np.array([[0.25, 0.25, height], [0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        x = np.repeat(pair[None], 3, axis=0)
        dx = np.zeros_like(x)
        dx[0, 0, 2] = -1.0  # the vertex approaches
        dx[1, 1:, 2] = 1.0e-7  # the triangle approaches, by less than the gap
        dx[2, 0] = [3.0, -2.0, 1.0]  # the vertex leaves
        dx[2, 1:] = [-1.0, 4.0, 0.0]  # the triangle slides
        valid, normal, point, eps, fraction = divide(x, dx, False)
        self.assertTrue(valid.all())
        self.assertLess(height, 2.0 * eps[0])
        # Neither side can be given eps, so the plane halves the gap whatever the approach, and nothing may approach.
        np.testing.assert_allclose(point[:, 2], 0.5 * np.float32(height), rtol=1.0e-5)
        np.testing.assert_array_equal(fraction[0], [0.0, 1.0, 1.0, 1.0])
        np.testing.assert_array_equal(fraction[1], [1.0, 0.0, 0.0, 0.0])
        np.testing.assert_array_equal(fraction[2], [1.0, 1.0, 1.0, 1.0])

    def test_separating_and_tangential_displacements_are_kept_whole(self):
        rng = np.random.default_rng(5)
        pair = np.array([[0.25, 0.25, 0.125], [0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        x = np.repeat(pair[None], 64, axis=0)
        dx = rng.uniform(1.0, 8.0, x.shape).astype(np.float32) * rng.choice([-1.0, 1.0], x.shape).astype(np.float32)
        # The normal is exactly +z here: the vertex may move up or sideways and the triangle down or sideways.
        dx[:, 0, 2] = np.abs(dx[:, 0, 2]) * (np.arange(64) % 2)
        dx[:, 1:, 2] = -np.abs(dx[:, 1:, 2]) * (np.arange(64) % 2)[:, None]
        valid, _, _, _, fraction = divide(x, dx, False)
        self.assertTrue(valid.all())
        self.assertTrue(np.all(fraction == 1.0))
        # The same displacements reversed approach the plane and are truncated.
        _, _, _, _, reversed_fraction = divide(x[1::2], -dx[1::2], False)
        self.assertTrue(np.all(reversed_fraction < 1.0))

    def test_separation_distance_follows_the_coordinate_magnitude(self):
        scale = np.array([0.0, 1.0, 2.0, 10.0, 1000.0], dtype=np.float32)
        eps = wp.zeros(len(scale), dtype=float, device=DEVICE)
        wp.launch(_eps_of, len(scale), [wp.array(scale, dtype=float, device=DEVICE)], [eps], device=DEVICE)
        # 1e-6 m up to about 2 m, then four FP32 ulps of the coordinate (2^-23 relative each).
        expected = np.maximum(1.0e-6, 4.0 * 2.0**-23 * scale.astype(np.float64))
        np.testing.assert_allclose(eps.numpy(), expected, rtol=1.0e-6)
        self.assertGreater(eps.numpy()[3], 4.0e-6)


if __name__ == "__main__":
    unittest.main()
