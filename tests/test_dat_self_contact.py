# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""The self-contact penalty is the gradient of its cubic energy and exerts no net force or torque."""

import itertools
import os
import unittest

import numpy as np
import warp as wp

from newton_solver_fem._src.solvers.neural_soft_optimizer.detection import SurfaceContactDetector
from newton_solver_fem._src.solvers.neural_soft_optimizer.self_contact import SelfContactPenalty
from newton_solver_fem._src.solvers.neural_soft_optimizer.surface import ContactSurface

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")

SPACING = 0.02
GAP = 0.005
QUERY_RADIUS = 0.012
RADIUS = 0.008
STIFFNESS = 1000.0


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


def _block(cells):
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


def _folded(positions, fold_at):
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


class _FoldedSheet:
    """A folded 12 x 4 x 1 sheet in self-contact: detection at one pose, evaluation at a slightly moved one."""

    def __init__(self, pair_capacity=None):
        rest, tetrahedra = _block((12, 4, 1))
        random = np.random.default_rng(3)
        detected = (_folded(rest, fold_at=4 * SPACING) + random.uniform(-0.0008, 0.0008, rest.shape)).astype(np.float32)
        # The pairs stay those of the detection while the distances follow the evaluated positions.
        self.positions = detected + random.uniform(-0.0003, 0.0003, rest.shape).astype(np.float32)
        self.surface = ContactSurface(tetrahedra, rest, filter_rings=2, device=DEVICE)
        self.detector = SurfaceContactDetector(
            self.surface, QUERY_RADIUS, vt_capacity=64, ee_capacity=64, pair_capacity=pair_capacity
        )
        self.detector.detect(wp.array(detected, dtype=wp.vec3, device=DEVICE))
        assert not self.detector.overflow.numpy().any()
        self.penalty = SelfContactPenalty(self.detector, radius=RADIUS, stiffness=STIFFNESS)
        self.x = wp.array(self.positions, dtype=wp.vec3, device=DEVICE)

        faces, edges, vertices = self.surface.faces.numpy(), self.surface.edges.numpy(), self.surface.vertices.numpy()
        count = self.detector.vt_count.numpy()
        rows, slots = np.nonzero(np.arange(self.detector.vt_capacity) < count[:, None])
        self.vt = np.column_stack((vertices[rows], faces[self.detector.vt_pairs.numpy()[rows, slots]]))
        count = self.detector.ee_count.numpy()
        rows, slots = np.nonzero(np.arange(self.detector.ee_capacity) < count[:, None])
        self.ee = np.column_stack((edges[rows], edges[self.detector.ee_pairs.numpy()[rows, slots]]))

    def distances(self, x):
        """Return the float64 distances of the recorded vertex-triangle and edge-edge pairs at positions ``x``."""
        vt = _point_triangle_distance(x[self.vt[:, 0]], x[self.vt[:, 1]], x[self.vt[:, 2]], x[self.vt[:, 3]])
        ee = _segment_segment_distance(x[self.ee[:, 0]], x[self.ee[:, 1]], x[self.ee[:, 2]], x[self.ee[:, 3]])
        return np.concatenate((vt, ee))

    def energy(self, x):
        """Return the float64 reference energy [J] of the recorded pairs at positions ``x``."""
        return float((STIFFNESS * np.maximum(RADIUS - self.distances(x), 0.0) ** 3 / (3.0 * RADIUS)).sum())

    def gradient(self):
        gradient = wp.zeros(len(self.positions), dtype=wp.vec3, device=DEVICE)
        self.penalty.add_gradient(self.x, gradient)
        return gradient.numpy().astype(np.float64)


def _other_device():
    """Return a Warp device other than DEVICE, or None where Warp has only one."""
    if wp.get_device(DEVICE).is_cuda:
        return "cpu"
    return "cuda:0" if wp.is_cuda_available() else None


def _hovering_tetrahedra(height):
    """Return (positions, tetrahedra): the apex (vertex 4) of an upper tetrahedron ``height`` above a lower one's face.

    The face and the foot of the apex have coordinates that are sums of a few powers of two, so the FP32
    closest point is exact: weights (1/2, 1/4, 1/4) and a separation along z of exactly the FP32 height.
    """
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.25, 0.25, height],
            [0.75, 0.25, height + 0.5],
            [0.0, 0.75, height + 0.5],
            [0.0, 0.0, height + 0.5],
        ]
    )
    return positions, np.array([[0, 2, 1, 3], [4, 5, 6, 7]])


class TestSelfContactPenalty(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sheet = _FoldedSheet()

    def test_energy_matches_the_float64_reference(self):
        sheet = self.sheet
        energy = wp.zeros(1, dtype=wp.float64, device=DEVICE)
        sheet.penalty.add_energy(sheet.x, energy)
        reference = sheet.energy(sheet.positions.astype(np.float64))
        self.assertGreater(int((sheet.distances(sheet.positions.astype(np.float64)) < RADIUS).sum()), 300)
        # FP32 positions near 0.2 m are 1.5e-8 m apart, a relative 3e-6 of a penetration of 5 mm and three
        # times that in its cube; over 853 active pairs the errors average out further (2e-7 observed).
        self.assertAlmostEqual(float(energy.numpy()[0]), reference, delta=1.0e-5 * reference)
        sheet.penalty.add_energy(sheet.x, energy)
        self.assertAlmostEqual(float(energy.numpy()[0]), 2.0 * reference, delta=2.0e-5 * reference)

    def test_gradient_matches_finite_differences_of_the_energy(self):
        sheet = self.sheet
        gradient = sheet.gradient()
        base = sheet.positions.astype(np.float64)
        touched = np.unique(np.concatenate((sheet.vt.ravel(), sheet.ee.ravel())))
        expected = np.zeros_like(gradient)
        # The energy is twice differentiable away from changes of the closest feature, with third derivatives of
        # order 2 k / r = 2.5e5 N/m^2: a central step of 1e-6 m errs by 1e-7 N, far below the FP32 error.
        step = 1.0e-6
        for vertex, axis in itertools.product(touched, range(3)):
            moved = base.copy()
            moved[vertex, axis] += step
            forward = sheet.energy(moved)
            moved[vertex, axis] -= 2.0 * step
            expected[vertex, axis] = (forward - sheet.energy(moved)) / (2.0 * step)
        scale = np.abs(expected).max()
        self.assertGreater(scale, 1.0)
        # A load k p^2 / r inherits twice the relative FP32 error of the penetration p: positions near 0.2 m are
        # 1.5e-8 m apart, 3e-6 of a penetration of 5 mm. 2e-5 of the largest entry bounds that with room for
        # the sum over the pairs of a vertex (1e-6 observed); a wrong weight or sign is of order 1.
        np.testing.assert_allclose(gradient, expected, atol=2.0e-5 * scale, rtol=0.0)
        untouched = np.setdiff1d(np.arange(len(base)), touched)
        np.testing.assert_array_equal(gradient[untouched], 0.0)

    def test_gradient_adds_to_the_given_array(self):
        sheet = self.sheet
        offset = np.random.default_rng(5).normal(size=sheet.positions.shape).astype(np.float32)
        gradient = wp.array(offset, dtype=wp.vec3, device=DEVICE)
        sheet.penalty.add_gradient(sheet.x, gradient)
        expected = sheet.gradient()
        # Adding onto entries of order one and reordering the atomic additions costs FP32 rounding only;
        # overwriting the array instead would be off by the offsets themselves.
        np.testing.assert_allclose(gradient.numpy() - offset, expected, atol=1.0e-5 * np.abs(expected).max())

    def test_total_force_and_torque_of_the_contact_gradient_vanish(self):
        sheet = self.sheet
        gradient = sheet.gradient()
        base = sheet.positions.astype(np.float64)
        force_scale = np.linalg.norm(gradient, axis=1).sum()
        torque_scale = (np.linalg.norm(base, axis=1) * np.linalg.norm(gradient, axis=1)).sum()
        self.assertGreater(force_scale, 10.0)
        # Each pair cancels up to FP32 rounding (6e-8 relative) of its four contributions; 1e-6 of the summed
        # magnitudes leaves room for their accumulation (4e-8 observed) and is far below the order-1 imbalance
        # of a wrong weight.
        np.testing.assert_allclose(gradient.sum(axis=0), 0.0, atol=1.0e-6 * force_scale)
        np.testing.assert_allclose(np.cross(base, gradient).sum(axis=0), 0.0, atol=1.0e-6 * torque_scale)

    def test_a_pair_list_that_is_too_short_changes_neither_energy_nor_gradient(self):
        sheet = self.sheet
        total = int(sheet.detector.pair_count.numpy()[0])
        self.assertEqual(total, len(sheet.vt) + len(sheet.ee))
        self.assertGreater(total, 1000)
        self.assertEqual(int(sheet.detector.list_overflow.numpy()[0]), 0)
        expected = sheet.gradient()
        energy = wp.zeros(1, dtype=wp.float64, device=DEVICE)
        sheet.penalty.add_energy(sheet.x, energy)
        expected_energy = float(energy.numpy()[0])
        self.assertGreater(np.abs(expected).max(), 1.0)
        rows = sheet.detector.vt_count.shape[0] + sheet.detector.ee_count.shape[0]
        self.assertEqual(rows, 514)
        cuda = wp.get_device(DEVICE).is_cuda
        # One pair short, a few pairs and one: the penalty then reads the rows, which hold every pair.
        for capacity in (total - 1, 16, 1):
            with self.subTest(capacity=capacity):
                short = _FoldedSheet(pair_capacity=capacity)
                self.assertEqual(int(short.detector.pair_count.numpy()[0]), total)
                self.assertEqual(int(short.detector.list_overflow.numpy()[0]), 1)
                # On CUDA the launch has a thread for every row as well, however short the list is.
                self.assertEqual(short.penalty._threads, max(capacity, rows) if cuda else 1)
                # Bitwise, although the threads reach a vertex in another order: its pushes are added as integers.
                np.testing.assert_array_equal(short.gradient(), expected)
                energy.zero_()
                short.penalty.add_energy(short.x, energy)
                self.assertAlmostEqual(float(energy.numpy()[0]), expected_energy, delta=1.0e-12 * expected_energy)

    def test_a_list_one_pair_short_is_not_read_by_the_penalty(self):
        sheet = self.sheet
        total = int(sheet.detector.pair_count.numpy()[0])
        expected = sheet.gradient()
        self.assertGreater(int(np.count_nonzero(np.abs(expected).max(axis=1) > 0.0)), 50)
        energy = wp.zeros(1, dtype=wp.float64, device=DEVICE)
        sheet.penalty.add_energy(sheet.x, energy)
        expected_energy = float(energy.numpy()[0])
        self.assertGreater(expected_energy, 0.0)
        short = _FoldedSheet(pair_capacity=total - 1)
        self.assertEqual(int(short.detector.list_overflow.numpy()[0]), 1)
        # What a list without room for every pair holds must not matter: here one pair in every entry, which
        # pushes on four vertices at most.
        entries = short.detector.pairs.numpy()
        self.assertEqual(len(entries), total - 1)
        entries[:] = entries[0]
        short.detector.pairs.assign(entries)
        np.testing.assert_array_equal(short.gradient(), expected)
        energy.zero_()
        short.penalty.add_energy(short.x, energy)
        self.assertAlmostEqual(float(energy.numpy()[0]), expected_energy, delta=1.0e-12 * expected_energy)

    def test_fewer_threads_than_pairs_change_neither_energy_nor_gradient(self):
        sheet = _FoldedSheet()
        total = int(sheet.detector.pair_count.numpy()[0])
        cuda = wp.get_device(DEVICE).is_cuda
        # On CUDA every pair has a thread of its own up to the largest launch, on the CPU one thread takes all.
        self.assertEqual(sheet.penalty._threads, sheet.detector.pair_capacity if cuda else 1)
        self.assertGreater(sheet.detector.pair_capacity, total)
        expected = sheet.gradient()
        energy = wp.zeros(1, dtype=wp.float64, device=DEVICE)
        sheet.penalty.add_energy(sheet.x, energy)
        expected_energy = float(energy.numpy()[0])
        # As for a list longer than the largest launch: thread k takes the pairs k, k + threads, ...
        for threads in (1, 7, total - 1):
            with self.subTest(threads=threads):
                sheet.penalty._threads = threads
                np.testing.assert_array_equal(sheet.gradient(), expected)
                energy.zero_()
                sheet.penalty.add_energy(sheet.x, energy)
                self.assertAlmostEqual(float(energy.numpy()[0]), expected_energy, delta=1.0e-12 * expected_energy)

    def test_gradient_does_not_depend_on_the_order_of_the_pairs_and_repeats_bitwise(self):
        sheet = _FoldedSheet()
        detector = sheet.detector
        total = int(detector.pair_count.numpy()[0])
        offset = np.random.default_rng(8).normal(size=sheet.positions.shape).astype(np.float32)
        expected = sheet.gradient()
        pushed = np.abs(expected).max(axis=1) > 0.0
        self.assertGreater(int(np.count_nonzero(pushed)), 50)
        onto = wp.array(offset, dtype=wp.vec3, device=DEVICE)
        sheet.penalty.add_gradient(sheet.x, onto)
        expected_onto = onto.numpy()
        # The sums of the pushes are empty again after an evaluation, and an evaluation leaves the entries of
        # the vertices that no pair pushes as they are.
        np.testing.assert_array_equal(sheet.gradient(), expected)
        np.testing.assert_array_equal(expected_onto[~pushed], offset[~pushed])
        # Up to 33 pairs push on a vertex. In FP32 their sum would depend on their order in the last bits;
        # here the list is reversed and shuffled, as another thread schedule of the detection would leave it.
        listed = detector.pairs.numpy()
        rng = np.random.default_rng(9)
        for order in (np.arange(total)[::-1], rng.permutation(total), rng.permutation(total)):
            shuffled = listed.copy()
            shuffled[:total] = listed[order]
            detector.pairs.assign(shuffled)
            np.testing.assert_array_equal(sheet.gradient(), expected)
            onto.assign(offset)
            sheet.penalty.add_gradient(sheet.x, onto)
            np.testing.assert_array_equal(onto.numpy(), expected_onto)

    def test_pushes_are_counted_in_units_that_full_rows_cannot_overflow(self):
        rest, tetrahedra = _block((12, 4, 1))
        surface = ContactSurface(tetrahedra, rest, filter_rings=2, device=DEVICE)
        rows = surface.vertices.shape[0] + surface.edges.shape[0]
        self.assertEqual(rows, 514)
        # 2^40 units make the largest load of a pair while the rows hold fewer than 2^21 pairs; every doubling
        # of the rows beyond that halves the units, so that 2 pushes per pair on one vertex stay below 2^63.
        for capacity, bits in ((64, 40), (4080, 40), (4081, 39), (8161, 38)):
            detector = SurfaceContactDetector(surface, QUERY_RADIUS, vt_capacity=capacity, ee_capacity=capacity)
            penalty = SelfContactPenalty(detector, radius=RADIUS, stiffness=STIFFNESS)
            self.assertEqual(penalty._units_of_load, 2.0**bits)
            self.assertLess(2 * rows * capacity * penalty._units_of_load * (1.0 + 1.0e-6), 2.0**63)
        # The gradient is the same with coarser units, up to half a unit of k r / 2^30 = 7.5e-9 N for each of
        # up to 33 pushes on a vertex and the rounding of the sum to FP32.
        sheet = self.sheet
        expected = sheet.gradient()
        coarse = SelfContactPenalty(sheet.detector, radius=RADIUS, stiffness=STIFFNESS)
        coarse._units_of_load = 2.0**30
        gradient = wp.zeros(len(sheet.positions), dtype=wp.vec3, device=DEVICE)
        coarse.add_gradient(sheet.x, gradient)
        difference = np.abs(gradient.numpy().astype(np.float64) - expected)
        bound = 33 * 0.5 * STIFFNESS * RADIUS / 2.0**30 + np.spacing(np.abs(expected).astype(np.float32))
        self.assertTrue(np.all(difference <= bound))
        self.assertGreater(difference.max(), 0.0)

    def test_a_push_of_a_fraction_of_a_unit_is_rounded_to_the_nearest_unit(self):
        # Powers of two: the largest load k r = 8 N has 2^40 units of 2^-37 N, and an apex j FP32 steps of
        # 2^-31 m inside the radius has the exact FP32 load k r (j 2^-24)^2 = j^2 / 256 units, of which the
        # corners of the face take 1/2, 1/4 and 1/4.
        radius, stiffness = 2.0**-7, 1024.0
        unit = stiffness * radius / 2.0**40
        for steps, axis in itertools.product((12, 20, 28), range(3)):
            with self.subTest(steps=steps, axis=axis):
                height = radius - steps * 2.0**-31
                self.assertEqual(float(np.float32(height)), height)
                positions, tetrahedra = _hovering_tetrahedra(height)
                # The normal of the face along z, x and y in turn: a cyclic exchange of the axes keeps the
                # orientation of the tetrahedra.
                positions = np.roll(positions, axis, axis=1)
                normal = (2 + axis) % 3
                tangents = [k for k in range(3) if k != normal]
                surface = ContactSurface(tetrahedra, positions, filter_rings=2, device=DEVICE)
                detector = SurfaceContactDetector(surface, 2.0 * radius)
                x = wp.array(positions, dtype=wp.vec3, device=DEVICE)
                detector.detect(x)
                self.assertEqual(int(detector.vt_count.numpy().sum()), 1)
                self.assertEqual(int(detector.ee_count.numpy().sum()), 0)
                penalty = SelfContactPenalty(detector, radius=radius, stiffness=stiffness)
                self.assertEqual(penalty._units_of_load, 2.0**40)
                gradient = wp.zeros(len(positions), dtype=wp.vec3, device=DEVICE)
                penalty.add_gradient(x, gradient)
                units = gradient.numpy().astype(np.float64) / unit
                load = steps**2 / 256.0
                # 12: 0.5625, 20: 1.5625, 28: 3.0625 units; no share is half a unit, and truncated shares differ.
                expected = [np.floor(share * load + 0.5) for share in (1.0, 0.5, 0.25, 0.25)]
                self.assertNotEqual(expected, [np.floor(share * load) for share in (1.0, 0.5, 0.25, 0.25)])
                self.assertEqual(units[4, normal], -expected[0])
                np.testing.assert_array_equal(units[:3, normal], expected[1:])
                np.testing.assert_array_equal(units[:5][:, tangents], 0.0)
                np.testing.assert_array_equal(units[[3, 5, 6, 7]], 0.0)

    def test_a_stiffness_too_small_for_fp32_gives_no_force(self):
        sheet = _FoldedSheet()
        self.assertGreater(np.abs(sheet.gradient()).max(), 1.0)
        # k r = 8e-43 N is a denormal FP32 number without an FP32 reciprocal.
        sheet.penalty.set_stiffness(1.0e-40)
        gradient = sheet.gradient()
        self.assertTrue(np.all(np.isfinite(gradient)))
        np.testing.assert_array_equal(gradient, 0.0)
        sheet.penalty.set_stiffness(STIFFNESS)
        self.assertGreater(np.abs(sheet.gradient()).max(), 1.0)

    def test_stiffness_scales_energy_and_gradient(self):
        sheet = _FoldedSheet()
        before = sheet.gradient()
        sheet.penalty.set_stiffness(3.0 * STIFFNESS)
        energy = wp.zeros(1, dtype=wp.float64, device=DEVICE)
        sheet.penalty.add_energy(sheet.x, energy)
        reference = 3.0 * sheet.energy(sheet.positions.astype(np.float64))
        self.assertAlmostEqual(float(energy.numpy()[0]), reference, delta=1.0e-5 * reference)
        # Tripling k triples every pair load up to one rounding; the sums follow to FP32 accuracy.
        np.testing.assert_allclose(sheet.gradient(), 3.0 * before, rtol=1.0e-5, atol=1.0e-5 * np.abs(before).max())
        sheet.penalty.set_stiffness(0.0)
        np.testing.assert_array_equal(sheet.gradient(), 0.0)

    def test_load_and_energy_vanish_continuously_at_the_contact_radius(self):
        radius = 0.01
        loads = []
        for fraction in (0.5, 0.1, 0.01, 0.001, 0.0, -0.001):
            positions, tetrahedra = _hovering_tetrahedra(radius * (1.0 - fraction))
            surface = ContactSurface(tetrahedra, positions, filter_rings=2, device=DEVICE)
            detector = SurfaceContactDetector(surface, 2.0 * radius)
            x = wp.array(positions, dtype=wp.vec3, device=DEVICE)
            detector.detect(x)
            self.assertEqual(int(detector.vt_count.numpy().sum()), 1)
            self.assertEqual(int(detector.ee_count.numpy().sum()), 0)
            penalty = SelfContactPenalty(detector, radius=radius, stiffness=STIFFNESS)
            gradient = wp.zeros(len(positions), dtype=wp.vec3, device=DEVICE)
            energy = wp.zeros(1, dtype=wp.float64, device=DEVICE)
            penalty.add_gradient(x, gradient)
            penalty.add_energy(x, energy)
            # The FP32 height of the apex is the exact distance of the pair, so only the few roundings of the
            # load itself (6e-8 relative each) separate the kernel from this float64 value.
            penetration = max(float(np.float32(radius)) - float(np.float32(positions[4, 2])), 0.0)
            load = STIFFNESS * penetration**2 / radius
            gradient = gradient.numpy()
            np.testing.assert_allclose(gradient[4], [0.0, 0.0, -load], rtol=1.0e-5, atol=0.0)
            np.testing.assert_allclose(gradient[:3, 2], np.multiply([0.5, 0.25, 0.25], load), rtol=1.0e-5, atol=0.0)
            np.testing.assert_array_equal(gradient[:3, :2], 0.0)
            np.testing.assert_array_equal(gradient[[3, 5, 6, 7]], 0.0)
            self.assertAlmostEqual(
                float(energy.numpy()[0]), load * penetration / 3.0, delta=1.0e-5 * load * penetration
            )
            loads.append(load)
        # k r (1 - d / r)^2: 2.5 N at half the radius, 1e-5 N one thousandth inside it, nothing at and beyond it.
        np.testing.assert_allclose(loads[:4], [2.5, 0.1, 1.0e-3, 1.0e-5], rtol=1.0e-3)
        self.assertEqual(loads[4:], [0.0, 0.0])

    def test_coincident_closest_points_give_energy_but_no_force(self):
        radius = 0.01
        positions, tetrahedra = _hovering_tetrahedra(0.0)
        surface = ContactSurface(tetrahedra, positions, filter_rings=2, device=DEVICE)
        detector = SurfaceContactDetector(surface, 2.0 * radius)
        x = wp.array(positions, dtype=wp.vec3, device=DEVICE)
        detector.detect(x)
        self.assertEqual(int(detector.vt_count.numpy().sum()), 1)
        self.assertEqual(int(detector.ee_count.numpy().sum()), 0)
        penalty = SelfContactPenalty(detector, radius=radius, stiffness=STIFFNESS)
        gradient = wp.zeros(len(positions), dtype=wp.vec3, device=DEVICE)
        energy = wp.zeros(1, dtype=wp.float64, device=DEVICE)
        penalty.add_gradient(x, gradient)
        penalty.add_energy(x, energy)
        np.testing.assert_array_equal(gradient.numpy(), 0.0)
        self.assertAlmostEqual(
            float(energy.numpy()[0]), STIFFNESS * radius**2 / 3.0, delta=1.0e-6 * STIFFNESS * radius**2
        )

    def test_a_recorded_gradient_follows_a_later_stiffness(self):
        if not wp.get_device(DEVICE).is_cuda:
            self.skipTest("CUDA graph capture requires a CUDA device.")
        sheet = _FoldedSheet()
        gradient = wp.zeros(len(sheet.positions), dtype=wp.vec3, device=DEVICE)
        with wp.ScopedCapture(device=DEVICE) as capture:
            gradient.zero_()
            sheet.penalty.add_gradient(sheet.x, gradient)
        wp.capture_launch(capture.graph)
        before = gradient.numpy().copy()
        self.assertGreater(np.abs(before).max(), 1.0)
        sheet.penalty.set_stiffness(3.0 * STIFFNESS)
        wp.capture_launch(capture.graph)
        # Tripling k triples every pair load up to one rounding; the sums follow to FP32 accuracy.
        np.testing.assert_allclose(gradient.numpy(), 3.0 * before, rtol=1.0e-5, atol=1.0e-5 * np.abs(before).max())

    def test_invalid_input_is_rejected(self):
        detector = self.sheet.detector
        for radius, stiffness in (
            (0.0, 1.0),
            (2.0 * QUERY_RADIUS, 1.0),
            (float("nan"), 1.0),
            (RADIUS, -1.0),
            (RADIUS, float("inf")),
        ):
            with self.assertRaises(ValueError):
                SelfContactPenalty(detector, radius=radius, stiffness=stiffness)
        penalty = self.sheet.penalty
        with self.assertRaises(ValueError):
            penalty.set_stiffness(-1.0)
        short = wp.zeros(len(self.sheet.positions) - 1, dtype=wp.vec3, device=DEVICE)
        with self.assertRaises(ValueError):
            penalty.add_gradient(self.sheet.x, short)
        with self.assertRaises(ValueError):
            penalty.add_energy(self.sheet.x, wp.zeros(1, dtype=wp.float32, device=DEVICE))
        with self.assertRaises(ValueError):
            penalty.add_energy(self.sheet.x, wp.zeros(2, dtype=wp.float64, device=DEVICE))

    def test_arrays_on_another_device_are_rejected(self):
        other = _other_device()
        if other is None:
            self.skipTest("Warp has no second device on this machine.")
        sheet = self.sheet
        count = len(sheet.positions)
        elsewhere = wp.array(sheet.positions, dtype=wp.vec3, device=other)
        gradient = wp.zeros(count, dtype=wp.vec3, device=DEVICE)
        energy = wp.zeros(1, dtype=wp.float64, device=DEVICE)
        # Each argument alone on the other device, then both: without the check a CPU penalty reads a CUDA
        # pointer as host memory and the process dies.
        for x, output in (
            (elsewhere, gradient),
            (sheet.x, wp.zeros(count, dtype=wp.vec3, device=other)),
            (elsewhere, wp.zeros(count, dtype=wp.vec3, device=other)),
        ):
            with self.assertRaises(ValueError):
                sheet.penalty.add_gradient(x, output)
        for x, output in (
            (elsewhere, energy),
            (sheet.x, wp.zeros(1, dtype=wp.float64, device=other)),
            (elsewhere, wp.zeros(1, dtype=wp.float64, device=other)),
        ):
            with self.assertRaises(ValueError):
                sheet.penalty.add_energy(x, output)
        # The refused calls added nothing.
        np.testing.assert_array_equal(gradient.numpy(), 0.0)
        self.assertEqual(float(energy.numpy()[0]), 0.0)


if __name__ == "__main__":
    unittest.main()
