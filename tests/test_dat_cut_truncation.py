# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Divide and Truncate and the contact penalty in node space keep the proxies of a cut block apart."""

import importlib.util
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import warp as wp

from newton_solver_fem._src.solvers.neural_soft_optimizer.contact import parallel
from newton_solver_fem._src.solvers.neural_soft_optimizer.contact.detection import SurfaceContactDetector
from newton_solver_fem._src.solvers.neural_soft_optimizer.contact.embedded_contact import (
    EmbeddedDivideAndTruncate,
    EmbeddedSelfContactPenalty,
    ProxyEmbedding,
    _limit_proxy,
)
from newton_solver_fem._src.solvers.neural_soft_optimizer.contact.embedded_surface import VERTEX_RECESSED
from newton_solver_fem._src.solvers.neural_soft_optimizer.contact.self_contact import SelfContactPenalty
from newton_solver_fem._src.solvers.neural_soft_optimizer.contact.truncation import DivideAndTruncate

_SPEC = importlib.util.spec_from_file_location("dat_cut_fixture", Path(__file__).with_name("dat_cut_fixture.py"))
fixture = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fixture)

DEVICE = fixture.DEVICE
ON_CUDA = fixture.ON_CUDA
CONTACT_RADIUS = fixture.CONTACT_RADIUS
QUERY_RADIUS = fixture.QUERY_RADIUS
DEPTH = 0.5 * CONTACT_RADIUS
GAMMA = 0.85
TRAVEL_RADIUS = 0.5 * GAMMA * QUERY_RADIUS
# Radius of the audits: every pair inside the contact radius and a margin.
AUDIT_RADIUS = 1.2 * CONTACT_RADIUS
# The separation distance of the division planes at coordinates below 2 m.
EPS = 1.0e-6


def vec3_array(values):
    return wp.array(np.asarray(values, dtype=np.float32), dtype=wp.vec3, device=DEVICE)


class SlicedBlock:
    """The test block after one horizontal slice, with the contact objects on the rows of its active particles.

    Attributes:
        rows: Particle of every row, ascending, shape (R,).
        rest: Rest positions of the rows [m], shape (R, 3).
        top: Which rows belong to the upper piece, shape (R,).
        height: Height [m] of the cut.
    """

    def __init__(self, *, prevent_inversion=True, fixed_rows=(), pair_capacity=None, query_radius=QUERY_RADIUS):
        points, elements = fixture.block()
        self.body = fixture.CutBody(points, elements)
        self.height = 0.5 * (points[:, 2].min() + points[:, 2].max()) + 0.013 * np.ptp(points[:, 2])
        self.body.cut(fixture.quad(2, self.height))
        self.surface = self.body.surface()
        self.rows = np.flatnonzero(self.body.active)
        row_of_particle = np.full(len(self.body.rest), -1)
        row_of_particle[self.rows] = np.arange(len(self.rows))
        self.rest = self.body.rest[self.rows]
        self.top = self.body.pieces()[self.rows] == 0
        self.embedding = ProxyEmbedding(self.surface, len(self.rows), self.rows)
        fixed = np.zeros(len(self.rows), dtype=np.int32)
        fixed[list(fixed_rows)] = 1
        self.detector = SurfaceContactDetector(
            self.surface,
            query_radius,
            vt_capacity=128,
            ee_capacity=192,
            pair_capacity=pair_capacity,
            bvh_constructor="lbvh",
        )
        self.truncation = EmbeddedDivideAndTruncate(
            self.embedding,
            self.detector,
            row_of_particle[self.body.fragments],
            gamma=GAMMA,
            prevent_inversion=prevent_inversion,
            fixed=fixed,
        )

    def particles(self, x):
        """Positions of all particles [m] for the row positions ``x``; idle particles stay at rest."""
        q = self.body.rest.astype(np.float32)
        q[self.rows] = x.numpy()
        return vec3_array(q)

    def proxies(self, x):
        """Proxies [m] of the row positions ``x``, in float64 from the weights of the surface, shape (S, 3)."""
        q = self.particles(x).numpy().astype(np.float64)
        nodes, weights = self.surface.proxy_nodes.numpy(), self.surface.proxy_weights.numpy().astype(np.float64)
        return np.einsum("sk,ski->si", weights, q[nodes])

    def audit(self, x):
        return self.surface.audit(self.particles(x), radius=AUDIT_RADIUS)


class TestEmbedding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.block = SlicedBlock()

    @classmethod
    def tearDownClass(cls):
        del cls.block

    def test_a_proxy_is_the_convex_combination_of_its_nodes(self):
        block, rng = self.block, np.random.default_rng(1)
        embedding = block.embedding
        weights = embedding.weights.numpy().astype(np.float64)
        self.assertGreaterEqual(weights.min(), 0.0)
        np.testing.assert_allclose(weights.sum(axis=1), 1.0, rtol=0.0, atol=6.0e-8)
        self.assertTrue(np.all(weights[:, 0] >= weights[:, 1:].max(axis=1)))
        # Coordinates below 0.25 m, where FP32 numbers are 1.5e-8 m apart.
        x = vec3_array(block.rest + rng.normal(0.0, 0.01, block.rest.shape))
        embedded = wp.zeros(embedding.proxy_count, dtype=wp.vec3, device=DEVICE)
        embedding.embed(x, embedded)
        np.testing.assert_allclose(embedded.numpy(), block.proxies(x), rtol=0.0, atol=6.0e-8)
        # Some proxies lie inside a fragment and some are nodes.
        self.assertGreater(np.count_nonzero(weights[:, 1] > 0.0), 100)
        self.assertGreater(np.count_nonzero(weights[:, 1] == 0.0), 50)

    def test_a_proxy_bound_to_one_node_is_a_copy_of_it(self):
        block, rng = self.block, np.random.default_rng(2)
        embedding = block.embedding
        values = rng.normal(0.0, 1.0, block.rest.shape).astype(np.float32)
        values[::7] = -0.0
        embedded = wp.zeros(embedding.proxy_count, dtype=wp.vec3, device=DEVICE)
        embedding.embed(vec3_array(values), embedded)
        single = embedding.weights.numpy()[:, 1] == 0.0
        nodes = embedding.nodes.numpy()[single, 0]
        self.assertEqual(embedded.numpy()[single].tobytes(), values[nodes].tobytes())

    def test_a_translation_of_the_nodes_translates_every_proxy(self):
        block = self.block
        embedding = block.embedding
        shift = np.array((0.25, -0.5, 1.0), dtype=np.float32)
        here = wp.zeros(embedding.proxy_count, dtype=wp.vec3, device=DEVICE)
        there = wp.zeros_like(here)
        embedding.embed(vec3_array(block.rest), here)
        embedding.embed(vec3_array(block.rest.astype(np.float32) + shift), there)
        # One rounding of each node at coordinates up to 1.25 m and one of the proxy.
        np.testing.assert_allclose(
            there.numpy() - here.numpy(), np.broadcast_to(shift, (embedding.proxy_count, 3)), atol=2.5e-7
        )

    def test_the_transpose_carries_proxy_gradients_to_the_rows(self):
        block, rng = self.block, np.random.default_rng(3)
        embedding = block.embedding
        nodes = rng.normal(0.0, 1.0, block.rest.shape).astype(np.float32)
        proxies = rng.normal(0.0, 1.0, (embedding.proxy_count, 3)).astype(np.float32)
        embedded = wp.zeros(embedding.proxy_count, dtype=wp.vec3, device=DEVICE)
        embedding.embed(vec3_array(nodes), embedded)
        start = rng.normal(0.0, 1.0, block.rest.shape).astype(np.float32)
        carried = vec3_array(start)
        embedding.add_transposed(vec3_array(proxies), carried)
        added = carried.numpy().astype(np.float64) - start
        # <E n, p> = <n, E^T p>, and E^T keeps the sum because the weights of a proxy sum to one.
        left = float(np.sum(embedded.numpy().astype(np.float64) * proxies))
        right = float(np.sum(nodes.astype(np.float64) * added))
        self.assertAlmostEqual(left, right, delta=2.0e-5 * np.abs(nodes).sum() ** 0.5 * np.abs(proxies).sum() ** 0.5)
        np.testing.assert_allclose(added.sum(axis=0), proxies.astype(np.float64).sum(axis=0), atol=2.0e-4)
        # Rows without weight in a proxy are not written.
        idle = block.embedding.supports.numpy() == 0
        self.assertEqual(carried.numpy()[idle].tobytes(), start[idle].tobytes())
        again = vec3_array(start)
        embedding.add_transposed(vec3_array(proxies), again)
        self.assertEqual(again.numpy().tobytes(), carried.numpy().tobytes())

    def test_rows_and_arrays_that_do_not_fit_are_refused(self):
        block = self.block
        count = len(block.rows)
        with self.assertRaisesRegex(ValueError, "EmbeddedContactSurface"):
            ProxyEmbedding(types.SimpleNamespace(), count, block.rows)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            ProxyEmbedding(block.surface, 0, block.rows)
        with self.assertRaisesRegex(ValueError, "model index"):
            ProxyEmbedding(block.surface, count, block.rows[:-1])
        with self.assertRaisesRegex(ValueError, "different particles"):
            ProxyEmbedding(block.surface, count, np.zeros(count, dtype=np.int32))
        # A solver that has no row for a particle with weight in a proxy cannot carry the surface.
        supporting = block.rows[np.flatnonzero(block.embedding.supports.numpy())[0]]
        with self.assertRaisesRegex(ValueError, "no row"):
            ProxyEmbedding(block.surface, count - 1, block.rows[block.rows != supporting])
        with self.assertRaisesRegex(ValueError, "no row"):
            ProxyEmbedding(block.surface, 10)
        embedded = wp.zeros(block.embedding.proxy_count, dtype=wp.vec3, device=DEVICE)
        with self.assertRaisesRegex(ValueError, "one vec3 per row"):
            block.embedding.embed(embedded, embedded)
        with self.assertRaisesRegex(ValueError, "one vec3 per row"):
            block.embedding.add_transposed(vec3_array(block.rest), vec3_array(block.rest))
        with self.assertRaisesRegex(ValueError, "ProxyEmbedding"):
            EmbeddedDivideAndTruncate(block.surface, block.detector, np.zeros((0, 4), dtype=np.int32))
        other = SurfaceContactDetector(block.body.surface(), QUERY_RADIUS)
        with self.assertRaisesRegex(ValueError, "of the embedded surface"):
            EmbeddedDivideAndTruncate(block.embedding, other, np.zeros((0, 4), dtype=np.int32))
        with self.assertRaisesRegex(ValueError, "of the embedded surface"):
            EmbeddedSelfContactPenalty(block.embedding, other, radius=CONTACT_RADIUS, stiffness=1.0)


def two_blocks(gap):
    """Two uncut test blocks, the second ``gap`` [m] above the first, as one body with its contact surface.

    Returns the nodes [m], the tetrahedra, the embedded surface and the same surface in node ids as
    ``DivideAndTruncate`` and ``SurfaceContactDetector`` read one: identical triangles, edges and filters.
    """
    one, cells = fixture.block()
    other = one + (0.0, 0.0, np.ptp(one[:, 2]) + gap)
    points = np.concatenate((one, other))
    elements = np.concatenate((cells, cells + len(one))).astype(np.int32)
    surface = fixture.CutBody(points, elements).surface()
    nodes = surface.proxy_nodes.numpy()[:, 0]
    flags = np.zeros(len(points), dtype=np.int32)
    flags[nodes] = 1
    mirror = types.SimpleNamespace(
        vertex_count=len(points),
        rest_positions=vec3_array(points),
        faces=wp.array(nodes[surface.faces.numpy()], dtype=wp.vec3i, device=DEVICE),
        edges=wp.array(nodes[surface.edges.numpy()], dtype=wp.vec2i, device=DEVICE),
        vertices=wp.array(nodes, dtype=wp.int32, device=DEVICE),
        is_surface=wp.array(flags, dtype=wp.int32, device=DEVICE),
        vt_filter_offsets=surface.vt_filter_offsets,
        vt_filter=surface.vt_filter,
        ee_filter_offsets=surface.ee_filter_offsets,
        ee_filter=surface.ee_filter,
    )
    return points, elements, surface, mirror


class TestOneNodeProxies(unittest.TestCase):
    """On a body without cut faces every proxy is a node, and the rules are those of the uncut solver."""

    @classmethod
    def setUpClass(cls):
        cls.points, cls.elements, cls.surface, cls.mirror = two_blocks(0.004)
        cls.embedding = ProxyEmbedding(cls.surface, len(cls.points))

    def detectors(self, radius):
        options = dict(vt_capacity=64, ee_capacity=96)
        return SurfaceContactDetector(self.surface, radius, **options), SurfaceContactDetector(
            self.mirror, radius, **options
        )

    def test_the_fractions_are_those_of_divide_and_truncate(self):
        ours_detector, theirs_detector = self.detectors(0.02)
        ours = EmbeddedDivideAndTruncate(self.embedding, ours_detector, self.elements)
        theirs = DivideAndTruncate(self.mirror, theirs_detector, self.elements)
        rng = np.random.default_rng(1)
        x = vec3_array(self.points)
        ours.detect(x)
        theirs.detect(x)
        self.assertGreater(int(ours_detector.pair_count.numpy()[0]), 500)
        np.testing.assert_array_equal(ours_detector.vt_pairs.numpy(), theirs_detector.vt_pairs.numpy())
        np.testing.assert_array_equal(ours_detector.ee_pairs.numpy(), theirs_detector.ee_pairs.numpy())
        a, b = wp.zeros_like(x), wp.zeros_like(x)
        binding = 0
        for step in range(40):
            proposed = x.numpy() + rng.normal(0.0, 0.003, self.points.shape).astype(np.float32)
            # The lower block rises into the upper one.
            proposed[: len(self.points) // 2, 2] += 0.001
            proposed = vec3_array(proposed)
            ours.project(x, proposed, a)
            theirs.project(x, proposed, b)
            fractions, expected = ours._fraction.numpy(), theirs._fraction.numpy()
            binding += np.count_nonzero(expected < 1.0)
            if ON_CUDA:
                # The two kernels are compiled apart and contract other products into fused multiply-adds, so
                # a plane differs in its last bits. Over these projections the fractions differed by up to
                # 6e-6 and the positions by 2e-8 m.
                np.testing.assert_allclose(fractions, expected, rtol=0.0, atol=1.0e-4, err_msg=f"step {step}")
                np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=0.0, atol=2.0e-7, err_msg=f"step {step}")
            else:
                self.assertEqual(fractions.tobytes(), expected.tobytes(), f"step {step}")
                self.assertEqual(a.numpy().tobytes(), b.numpy().tobytes(), f"step {step}")
            self.assertEqual(int(ours.refresh.numpy()[0]), int(theirs.refresh.numpy()[0]), f"step {step}")
            # Both continue from one state, so that a last bit does not grow into another trajectory.
            wp.copy(x, b)
            wp.copy(ours._travel, theirs._travel)
            if theirs.refresh.numpy()[0]:
                ours.detect(x)
                theirs.detect(x)
        self.assertGreater(binding, 1000)

    def test_the_penalty_gradient_is_that_of_the_penalty_at_the_nodes(self):
        ours_detector, theirs_detector = self.detectors(0.02)
        x = vec3_array(self.points)
        proxies = wp.zeros(self.embedding.proxy_count, dtype=wp.vec3, device=DEVICE)
        self.embedding.embed(x, proxies)
        ours_detector.detect(proxies)
        theirs_detector.detect(x)
        ours = EmbeddedSelfContactPenalty(self.embedding, ours_detector, radius=0.01, stiffness=1000.0)
        theirs = SelfContactPenalty(theirs_detector, radius=0.01, stiffness=1000.0)
        rng = np.random.default_rng(2)
        start = rng.normal(0.0, 1.0, self.points.shape)
        gradient, expected = vec3_array(start), vec3_array(start)
        ours.add_gradient(x, gradient)
        theirs.add_gradient(x, expected)
        self.assertGreater(np.abs(expected.numpy() - start).max(), 1.0)
        self.assertEqual(gradient.numpy().tobytes(), expected.numpy().tobytes())


class TestProxyPlanes(unittest.TestCase):
    def test_noisy_pushes_cannot_bring_the_lips_through_each_other(self):
        block = SlicedBlock()
        truncation = block.truncation
        rng = np.random.default_rng(0)
        x = vec3_array(block.rest)
        out = wp.zeros_like(x)
        truncation.detect(x)
        self.assertGreater(int(block.detector.pair_count.numpy()[0]), 2000)
        detections, closest = 1, np.inf
        for step in range(60):
            # The upper piece is pushed 0.5 mm into the lower one, and every node 0.2 mm at random.
            proposed = x.numpy().astype(np.float64)
            proposed[block.top, 2] -= 0.0005
            proposed += rng.normal(0.0, 0.0002, proposed.shape)
            truncation.project(x, vec3_array(proposed), out)
            wp.copy(x, out)
            if truncation.refresh.numpy()[0]:
                truncation.detect(x)
                detections += 1
            audit = block.audit(x)
            self.assertEqual((audit.crossings, audit.enclosed_vertices), (0, 0), f"step {step}")
            self.assertEqual((audit.vt_unseparated, audit.ee_unseparated), (0, 0), f"step {step}")
            self.assertGreater(audit.distance, 0.0, f"step {step}")
            closest = min(closest, audit.distance)
            self.assertGreater(block.body.volumes(block.particles(x).numpy()).min(), 0.0, f"step {step}")
        # The pushes did close the lips, down to the separation distance of the planes, and moved the pieces
        # far enough for new detections.
        self.assertLess(closest, 5.0 * EPS)
        self.assertGreater(detections, 3)
        self.assertEqual(block.detector.overflow.numpy().tolist(), [0, 0])

    def test_the_pair_list_and_the_rows_give_the_same_fractions(self):
        listed, by_rows = SlicedBlock(), SlicedBlock(pair_capacity=1)
        rng = np.random.default_rng(4)
        x = vec3_array(listed.rest)
        proposed = listed.rest.copy()
        proposed[listed.top, 2] -= 0.002
        proposed = vec3_array(proposed + rng.normal(0.0, 0.0005, proposed.shape))
        outputs = []
        for block in (listed, by_rows):
            out = wp.zeros_like(x)
            block.truncation.detect(x)
            block.truncation.project(x, proposed, out)
            outputs.append((block.truncation._fraction.numpy().copy(), out.numpy().copy()))
        self.assertEqual(int(listed.detector.list_overflow.numpy()[0]), 0)
        self.assertEqual(int(by_rows.detector.list_overflow.numpy()[0]), 1)
        self.assertLess(outputs[0][0].min(), 0.5)
        self.assertEqual(outputs[0][0].tobytes(), outputs[1][0].tobytes())
        self.assertEqual(outputs[0][1].tobytes(), outputs[1][1].tobytes())

    def test_an_update_inside_the_room_of_every_proxy_is_applied_whole(self):
        block = SlicedBlock()
        x = vec3_array(block.rest)
        # The closed lips are one contact radius apart; each piece comes 0.2 mm closer in the common frame,
        # which is less than the 0.75 mm less eps that the plane in the middle leaves to either side.
        proposed = block.rest.copy()
        proposed[block.top, 2] -= 0.0004
        proposed = vec3_array(proposed)
        out = wp.zeros_like(x)
        block.truncation.detect(x)
        block.truncation.project(x, proposed, out)
        self.assertEqual(float(block.truncation._fraction.numpy().min()), 1.0)
        # The positions are rounded once more than the proposal: at the mean and at the relative displacement.
        np.testing.assert_allclose(out.numpy(), proposed.numpy(), rtol=0.0, atol=3.0e-8)

    def test_a_proxy_stays_in_its_room_when_only_one_of_its_nodes_approaches(self):
        # Without the guard of the tetrahedra the planes of the proxies are the only limit. The travel ball is
        # 12.75 mm wide.
        block = SlicedBlock(prevent_inversion=False, query_radius=0.03)
        travel_radius = block.truncation.travel_radius
        embedding, truncation = block.embedding, block.truncation
        weights, nodes = embedding.weights.numpy().astype(np.float64), embedding.nodes.numpy()
        proxies = block.proxies(vec3_array(block.rest))
        # A proxy of the lower lip, well inside it, with the most unequal first two weights.
        inside = np.all(
            np.abs(proxies[:, :2] - proxies[:, :2].mean(axis=0)) < 0.25 * np.ptp(proxies[:, :2], axis=0), axis=1
        )
        lower = (block.surface.vertex_classes == VERTEX_RECESSED) & (proxies[:, 2] < block.height)
        candidates = np.flatnonzero(inside & lower & (weights[:, 1] >= 0.1))
        proxy = int(candidates[np.argmax(weights[candidates, 0] - weights[candidates, 1])])
        first, second = nodes[proxy, 0], nodes[proxy, 1]
        # The first node rises by so much that it alone lifts the proxy by 12 mm, eight times the gap of the
        # lips, and the second sinks by so much that the proxy would stay where it is. Both are asked beyond
        # the travel ball, which stops the second. The proxy is not alone here: its two nodes carry other
        # proxies, whose planes limit them as well, so this shows the bound on the block and not the need for
        # the positive parts. TestProxyRule isolates one proxy and one plane for that.
        lift = 0.012
        rise, sink = lift / weights[proxy, 0], lift / weights[proxy, 1]
        self.assertGreater(min(rise, sink), travel_radius)
        self.assertGreater((weights[proxy, 0] - weights[proxy, 1]) * travel_radius, CONTACT_RADIUS)
        proposed = block.rest.copy()
        proposed[first, 2] += rise
        proposed[second, 2] -= sink
        x, proposed = vec3_array(block.rest), vec3_array(proposed)
        out = wp.zeros_like(x)
        truncation.detect(x)
        truncation.project(x, proposed, out)
        relative = out.numpy().astype(np.float64) - block.rest - truncation.mean.numpy()[0]
        # The plane leaves a side at most 0.95 of the gap, and a node whose proxy lacks room keeps gamma of it.
        risen = float(weights[proxy] @ relative[nodes[proxy], 2])
        self.assertLess(risen, 0.95 * CONTACT_RADIUS)
        self.assertLess(float(truncation._fraction.numpy()[first]), GAMMA * 0.95 * CONTACT_RADIUS / lift + 1.0e-3)
        self.assertLess(np.linalg.norm(relative[second]), travel_radius * (1.0 + 1.0e-5))
        audit = block.audit(out)
        self.assertEqual((audit.crossings, audit.enclosed_vertices), (0, 0))

    def test_the_travel_ball_bounds_every_row_with_weight_in_a_proxy(self):
        block = SlicedBlock(prevent_inversion=False)
        truncation, rng = block.truncation, np.random.default_rng(5)
        supports = block.embedding.supports.numpy() != 0
        self.assertGreater(np.count_nonzero(supports), 60)
        x = vec3_array(block.rest)
        truncation.detect(x)
        # Random steps of 3 mm: no row is asked beyond the ball in one projection, many are after three.
        current, out = x, wp.zeros_like(x)
        for _ in range(3):
            proposed = vec3_array(current.numpy() + rng.normal(0.0, 0.003, block.rest.shape))
            truncation.project(current, proposed, out)
            current, out = out, wp.zeros_like(x)
        travel = np.linalg.norm(truncation._travel.numpy().astype(np.float64), axis=1)
        self.assertLess(travel[supports].max(), TRAVEL_RADIUS * (1.0 + 1.0e-5))
        self.assertGreater(travel[supports].max(), TRAVEL_RADIUS * (1.0 - 1.0e-5))
        self.assertEqual(int(truncation.refresh.numpy()[0]), 1)
        # A proxy has travelled no further than its nodes.
        embedded = wp.zeros(block.embedding.proxy_count, dtype=wp.vec3, device=DEVICE)
        block.embedding.embed(truncation._travel, embedded)
        self.assertLess(np.linalg.norm(embedded.numpy(), axis=1).max(), TRAVEL_RADIUS * (1.0 + 1.0e-5))
        truncation.detect(current)
        self.assertEqual(int(truncation.refresh.numpy()[0]), 0)
        self.assertEqual(float(np.abs(truncation._travel.numpy()).max()), 0.0)

    def test_fixed_rows_do_not_move_and_stop_the_common_translation(self):
        block = SlicedBlock(fixed_rows=range(5))
        x = vec3_array(block.rest)
        proposed = vec3_array(block.rest + (0.0, 0.0, -0.001))
        out = wp.zeros_like(x)
        block.truncation.detect(x)
        block.truncation.project(x, proposed, out)
        self.assertEqual(out.numpy()[:5].tobytes(), x.numpy()[:5].tobytes())
        self.assertEqual(block.truncation.mean.numpy().tolist(), [[0.0, 0.0, 0.0]])
        audit = block.audit(out)
        self.assertEqual((audit.crossings, audit.enclosed_vertices), (0, 0))

    @unittest.skipUnless(ON_CUDA, "CUDA graphs need a CUDA device")
    def test_a_recorded_detection_and_projection_replay_as_they_run(self):
        eager, recorded = SlicedBlock(), SlicedBlock()
        rng = np.random.default_rng(6)
        start = eager.rest.copy()
        start[eager.top, 2] += 0.002
        proposed = start.copy()
        proposed[eager.top, 2] -= 0.006
        proposed = vec3_array(proposed + rng.normal(0.0, 0.0005, proposed.shape))
        x, out = vec3_array(start), wp.zeros(len(start), dtype=wp.vec3, device=DEVICE)
        with wp.ScopedCapture(device=DEVICE) as capture:
            recorded.truncation.detect(x)
            recorded.truncation.project(x, proposed, out)
        wp.capture_launch(capture.graph)
        expected = wp.zeros_like(out)
        eager.truncation.detect(x)
        eager.truncation.project(x, proposed, expected)
        self.assertLess(float(eager.truncation._fraction.numpy().min()), 0.5)
        self.assertEqual(out.numpy().tobytes(), expected.numpy().tobytes())
        self.assertEqual(recorded.truncation._travel.numpy().tobytes(), eager.truncation._travel.numpy().tobytes())


@wp.kernel(enable_backward=False)
def _limit_one_proxy(
    position: wp.vec3,
    normal: wp.vec3,
    point: wp.vec3,
    eps: float,
    gamma: float,
    relative: wp.array[wp.vec3],
    nodes: wp.array2d[wp.int32],
    weights: wp.array[wp.vec4],
    fraction: wp.array[float],
):
    _limit_proxy(0, position, normal, point, eps, gamma, relative, nodes, weights, fraction)


class TestProxyRule(unittest.TestCase):
    """The rule of one plane for one proxy, on arrays made by hand: no other proxy and no other plane takes part."""

    # The plane z = 0 with the proxy above it; node k moves ``-approaches[k]`` along z and 1 mm sideways.
    NORMAL = (0.0, 0.0, 1.0)

    def fractions(self, weights, approaches, room, *, start=1.0):
        """Fractions of the four nodes after the rule, shape (4,), for a proxy ``room`` + EPS [m] above the plane.

        ``weights`` are those of the nodes, the largest first and zero for an unused one, and ``approaches`` [m]
        how far each node moves towards the plane; a negative one moves away.
        """
        relative = np.array([(0.001, -0.001, -approach) for approach in approaches], dtype=np.float32)
        used = [k if weights[k] > 0.0 else 0 for k in range(4)]
        fraction = wp.array(np.full(4, start, dtype=np.float32), dtype=float, device=DEVICE)
        wp.launch(
            _limit_one_proxy,
            1,
            [
                wp.vec3(0.0, 0.0, room + EPS),
                wp.vec3(*self.NORMAL),
                wp.vec3(0.0, 0.0, 0.0),
                EPS,
                GAMMA,
                vec3_array(relative),
                wp.array(np.array([used], dtype=np.int32), dtype=wp.int32, device=DEVICE),
                wp.array(np.array([weights], dtype=np.float32), dtype=wp.vec4, device=DEVICE),
                fraction,
            ],
            device=DEVICE,
        )
        return fraction.numpy().astype(np.float64)

    def test_the_approaches_of_the_nodes_are_summed_by_their_positive_parts(self):
        # One node approaches by 8 mm and the other recedes by 8 mm: the proxy between them does not move, and
        # its net approach is zero. The sum of the positive parts is 4 mm, four times the room.
        room, approach = 0.001, 0.008
        fractions = self.fractions((0.5, 0.5, 0.0, 0.0), (approach, -approach, 0.0, 0.0), room)
        self.assertAlmostEqual(fractions[0], GAMMA * room / (0.5 * approach), delta=1.0e-4)
        # Whatever stops the receding node afterwards, the proxy keeps the share gamma of its room.
        for kept in (0.0, 0.3, 1.0):
            moved = 0.5 * fractions[0] * approach - 0.5 * kept * approach
            self.assertLess(moved, GAMMA * room * (1.0 + 1.0e-4))

    def test_a_node_that_does_not_approach_keeps_its_whole_update(self):
        room = 0.001
        weights, approaches = (0.4, 0.3, 0.2, 0.1), (0.01, -0.02, 0.0, 0.004)
        fractions = self.fractions(weights, approaches, room)
        total = 0.4 * 0.01 + 0.1 * 0.004
        expected = GAMMA * room / total
        self.assertLess(expected, 0.25)
        np.testing.assert_allclose(fractions[[0, 3]], expected, rtol=1.0e-4)
        # The receding node and the node that moves along the plane are not written.
        self.assertEqual(fractions[[1, 2]].tolist(), [1.0, 1.0])

    def test_an_approach_within_the_room_is_applied_whole(self):
        room = 0.001
        weights = (0.4, 0.3, 0.2, 0.1)
        # The sum of the positive parts is 0.9 of the room, above the share gamma that a limited proxy keeps.
        self.assertGreater(0.9, GAMMA)
        inside = [0.9 * room, 0.0, 0.0, 0.9 * room]
        inside[0] /= 2.0 * weights[0]
        inside[3] /= 2.0 * weights[3]
        self.assertEqual(self.fractions(weights, inside, room).tolist(), [1.0, 1.0, 1.0, 1.0])
        # A fifth more is 1.08 of the room, and both approaching nodes are limited to gamma of the room.
        beyond = [1.2 * value for value in inside]
        fractions = self.fractions(weights, beyond, room)
        np.testing.assert_allclose(fractions[[0, 3]], GAMMA / 1.08, rtol=1.0e-4)
        self.assertEqual(fractions[[1, 2]].tolist(), [1.0, 1.0])

    def test_a_proxy_without_room_lets_no_node_approach(self):
        # Half the separation distance in front of the plane: closer than the planes allow.
        fractions = self.fractions((0.4, 0.3, 0.2, 0.1), (1.0e-7, -0.02, 0.0, 0.004), -0.5 * EPS)
        self.assertEqual(fractions.tolist(), [0.0, 1.0, 1.0, 0.0])

    def test_a_node_keeps_the_smallest_fraction_of_all_planes(self):
        # A fraction that another plane left below the one of this plane stays.
        room, approach = 0.001, 0.008
        expected = GAMMA * room / (0.5 * approach)
        fractions = self.fractions((0.5, 0.5, 0.0, 0.0), (approach, -approach, 0.0, 0.0), room, start=0.5 * expected)
        np.testing.assert_allclose(fractions, 0.5 * expected, rtol=1.0e-6)
        fractions = self.fractions((0.5, 0.5, 0.0, 0.0), (approach, -approach, 0.0, 0.0), room, start=0.9)
        self.assertAlmostEqual(fractions[0], expected, delta=1.0e-4)
        self.assertAlmostEqual(fractions[1], 0.9, delta=1.0e-7)

    def test_a_proxy_on_one_node_follows_the_rule_of_a_vertex(self):
        room, approach = 0.001, 0.008
        fractions = self.fractions((1.0, 0.0, 0.0, 0.0), (approach, 0.0, 0.0, 0.0), room)
        self.assertAlmostEqual(fractions[0], GAMMA * room / approach, delta=1.0e-4)
        self.assertEqual(self.fractions((1.0, 0.0, 0.0, 0.0), (0.9 * room, 0.0, 0.0, 0.0), room)[0], 1.0)
        self.assertEqual(self.fractions((1.0, 0.0, 0.0, 0.0), (-approach, 0.0, 0.0, 0.0), -0.5 * EPS)[0], 1.0)
        self.assertEqual(self.fractions((1.0, 0.0, 0.0, 0.0), (1.0e-7, 0.0, 0.0, 0.0), -0.5 * EPS)[0], 0.0)


@unittest.skipIf(ON_CUDA, "Parallel contact launches are CPU-only.")
class TestParallelContact(unittest.TestCase):
    @mock.patch.object(parallel, "WORKERS", 3)
    def test_dense_and_overfull_lists_give_identical_node_limits_and_gradients(self):
        block = SlicedBlock(query_radius=0.06)
        embedding = block.embedding
        # Repeating a tet leaves its minimum unchanged, and exercises the partitioned inversion guard.
        tets = np.repeat(block.truncation._tets.numpy(), 32, axis=0)
        rng = np.random.default_rng(19)
        pressed = block.rest.copy()
        pressed[block.top] += (0.003, 0.0, -0.0006)
        x = vec3_array(pressed)
        proposals = [vec3_array(pressed + rng.normal(0.0, scale, pressed.shape)) for scale in (0.03, 0.0, 0.005)]
        reference = []
        for threaded, capacity in ((False, 100_000), (True, 100_000), (True, 17)):
            detector = SurfaceContactDetector(
                block.surface,
                0.06,
                vt_capacity=128,
                ee_capacity=192,
                pair_capacity=capacity,
                parallel_cpu=threaded,
            )
            guard = EmbeddedDivideAndTruncate(embedding, detector, tets)
            penalty = EmbeddedSelfContactPenalty(embedding, detector, radius=CONTACT_RADIUS, stiffness=1000.0)
            guard.detect(x)
            self.assertGreater(detector.pair_count.numpy()[0], 32768)
            self.assertEqual(detector.list_overflow.numpy()[0], int(capacity == 17))
            np.testing.assert_array_equal(detector.overflow.numpy(), 0)
            for i, proposal in enumerate(proposals):
                out, gradient = wp.empty_like(x), wp.zeros_like(x)
                guard.project(x, proposal, out)
                penalty.add_gradient(out, gradient)
                if i == 1:
                    self.assertGreater(np.abs(gradient.numpy()).max(), 0.1)
                result = (out, guard._fraction, guard.refresh, gradient)
                if threaded:
                    for actual, expected in zip(result, reference[i], strict=True):
                        np.testing.assert_array_equal(actual.numpy().view(np.uint8), expected)
                else:
                    reference.append([a.numpy().view(np.uint8).copy() for a in result])


class TestProxyPenalty(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.block = SlicedBlock()
        cls.penalty = EmbeddedSelfContactPenalty(
            cls.block.embedding, cls.block.detector, radius=CONTACT_RADIUS, stiffness=1000.0
        )
        # The upper piece 0.6 mm inside the contact radius of the lower one, turned by 0.1 rad about the
        # vertical and moved 3 mm sideways: the two lips carry the same triangles, and edges that lie exactly
        # above each other have no single pair of closest points to push on.
        rest, top = cls.block.rest, cls.block.top
        centre = rest[top].mean(axis=0)
        turned = rest[top] - centre
        cosine, sine = np.cos(0.1), np.sin(0.1)
        turned[:, :2] = turned[:, :2] @ np.array(((cosine, sine), (-sine, cosine)))
        pressed = rest.copy()
        pressed[top] = turned + centre + (0.003, 0.0, -0.0006)
        cls.x = vec3_array(pressed)
        cls.block.truncation.detect(cls.x)

    @classmethod
    def tearDownClass(cls):
        del cls.block, cls.penalty, cls.x

    def gradient(self, x):
        gradient = wp.zeros_like(x)
        self.penalty.add_gradient(x, gradient)
        return gradient.numpy()

    def test_the_gradient_is_the_gradient_at_the_proxies_carried_to_the_nodes(self):
        block, rng = self.block, np.random.default_rng(8)
        embedding = block.embedding
        gradient = self.gradient(self.x).astype(np.float64)
        self.assertGreater(np.abs(gradient).max(), 0.1)
        proxies, moved = (wp.zeros(embedding.proxy_count, dtype=wp.vec3, device=DEVICE) for _ in range(2))
        embedding.embed(self.x, proxies)
        at_proxies = wp.zeros_like(proxies)
        SelfContactPenalty(block.detector, radius=CONTACT_RADIUS, stiffness=1000.0).add_gradient(proxies, at_proxies)
        at_proxies = at_proxies.numpy().astype(np.float64)
        for _ in range(4):
            direction = rng.normal(0.0, 1.0, gradient.shape).astype(np.float32)
            embedding.embed(vec3_array(direction), moved)
            # The chain rule of E_c(s(q)) for proxies s that are linear in the nodes: <dE/dq, d> = <dE_c/ds, s(d)>.
            # Each product carries a few FP32 roundings, 1e-7 of its size; a wrong weight changes it whole.
            terms = at_proxies * moved.numpy()
            self.assertAlmostEqual(
                float(np.sum(gradient * direction)), float(terms.sum()), delta=1.0e-5 * float(np.abs(terms).sum())
            )
        self.assertGreater(block.top.sum(), 0)

    def test_the_pieces_push_each_other_apart_with_opposite_forces(self):
        block = self.block
        gradient = self.gradient(self.x).astype(np.float64)
        on_top, on_bottom = -gradient[block.top].sum(axis=0), -gradient[~block.top].sum(axis=0)
        # The lips overlap their contact radius by 0.6 mm over 0.03 m^2: the upper piece is pushed up.
        self.assertGreater(on_top[2], 1.0)
        np.testing.assert_allclose(on_top + on_bottom, 0.0, atol=1.0e-6 * np.abs(gradient).sum())
        # Rows without weight in a proxy take no force.
        idle = block.embedding.supports.numpy() == 0
        self.assertEqual(float(np.abs(gradient[idle]).max(initial=0.0)), 0.0)

    def test_the_gradient_has_the_same_bits_in_every_evaluation(self):
        first = self.gradient(self.x)
        for _ in range(5):
            self.assertEqual(self.gradient(self.x).tobytes(), first.tobytes())


if __name__ == "__main__":
    unittest.main()
