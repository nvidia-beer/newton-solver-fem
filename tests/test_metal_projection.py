# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""GPU Divide and Truncate: Warp agreement, isolated plane rules and repeated cut-body motion."""

import importlib.util
import sys
import unittest

import numpy as np


@unittest.skipUnless(
    sys.platform == "darwin" and importlib.util.find_spec("mlx") is not None,
    "Install the metal extra on Apple Silicon to run Metal tests.",
)
class TestMetalProjection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mlx.core as mx

        if not mx.metal.is_available():
            raise unittest.SkipTest("No Metal GPU is available.")
        from newton_solver_fem._src.solvers.neural_soft_optimizer.metal import projection

        cls.mx = mx
        cls.projection = projection

    def test_compensated_mean_keeps_small_residuals_and_rigid_translations(self):
        mx = self.mx
        rng = np.random.default_rng(36)
        for count in (1, 127, 128, 129, 16385):
            with self.subTest(count=count):
                delta = rng.normal(size=(count, 3)).astype(np.float32)
                delta[:, 0] = np.float32(0.12345)
                if count > 1:
                    delta[[0, -1], 1] = [1.0e5, -1.0e5]
                mean = self.projection._mean(mx.array(delta), mx.array([count], dtype=mx.float32))
                expected = delta.mean(axis=0, dtype=np.float64).astype(np.float32)
                np.testing.assert_array_equal(np.asarray(mean)[0], expected)

    def test_cut_block_matches_warp_and_is_independent_of_pair_order(self):
        from test_dat_cut_truncation import SlicedBlock, vec3_array

        mx = self.mx
        block = SlicedBlock()
        guard = block.truncation
        project = self.projection.MetalProjection(guard).project
        current = vec3_array(block.rest)
        guard.detect(current)
        n = int(block.detector.pair_count.numpy()[0])
        pairs = block.detector.pairs.numpy()[:n]
        self.assertEqual(len(pairs), n)
        self.assertGreater(n, 2000)
        self.assertTrue(np.any(pairs[:, 0] < 0) and np.any(pairs[:, 0] >= 0))
        proposed = vec3_array(block.rest + np.random.default_rng(4).normal(0.0, 0.002, block.rest.shape))
        reference = vec3_array(block.rest)
        guard.project(current, proposed, reference)
        self.assertLess(guard._fraction.numpy().min(), 0.5)
        args = [mx.array(a.numpy()) for a in (current, proposed, guard._points)]
        travel = mx.zeros_like(args[0])
        out, moved, refresh = project(*args, mx.array(pairs), travel)
        self.assertEqual(refresh.shape, ())
        self.assertTrue(refresh.item())
        self.assertEqual(refresh.item(), guard.refresh.numpy()[0])
        np.testing.assert_allclose(np.asarray(out), reference.numpy(), rtol=0, atol=2.0e-7)
        np.testing.assert_allclose(np.asarray(moved), guard._travel.numpy(), rtol=0, atol=2.0e-7)
        again = project(*args, mx.array(pairs[::-1].copy()), travel)
        for actual, expected in zip(again, (out, moved, refresh), strict=True):
            np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))

    def test_travel_clips_only_supported_rows_in_the_translating_frame(self):
        from test_dat_cut_truncation import (
            EmbeddedDivideAndTruncate,
            ProxyEmbedding,
            SurfaceContactDetector,
            two_blocks,
        )

        mx = self.mx
        rest, tets, surface, _ = two_blocks(0.004)
        embedding = ProxyEmbedding(surface, len(rest))
        detector = SurfaceContactDetector(surface, 0.01)
        guard = EmbeddedDivideAndTruncate(embedding, detector, tets, prevent_inversion=False)
        project = self.projection.MetalProjection(guard).project
        radius = guard.travel_radius
        supports = embedding.supports.numpy()
        a, b = np.flatnonzero(supports)[:2]
        c, d = np.flatnonzero(supports == 0)[:2]
        x = mx.zeros(rest.shape)
        points = mx.zeros((embedding.proxy_count, 3))
        pairs = mx.zeros((0, 2), mx.int32)
        out, moved, refresh = project(x, x + 1.0, points, pairs, mx.zeros_like(x))
        np.testing.assert_array_equal(np.asarray(out), 1.0)
        np.testing.assert_array_equal(np.asarray(moved), 0.0)
        self.assertFalse(refresh.item())

        # Both start halfway out along +x. One goes further out and the other
        # through the centre, taking opposite branches of the quadratic solve.
        travel = np.zeros_like(rest, dtype=np.float32)
        travel[[a, b], 0] = 0.5 * radius
        target = np.zeros_like(travel)
        target[[a, c], 0] = 2.0 * radius
        target[[b, d], 0] = -2.0 * radius
        out, moved, refresh = project(x, mx.array(target), points, pairs, mx.array(travel))
        target[[a, b], 0] = [0.5 * radius, -1.5 * radius]
        travel[[a, b], 0] = [radius, -radius]
        np.testing.assert_allclose(np.asarray(out), target, atol=1.0e-9)
        np.testing.assert_allclose(np.asarray(moved), travel, atol=1.0e-9)
        self.assertTrue(refresh.item())

    def test_one_proxy_approach_is_not_cancelled_by_a_receding_node(self):
        from test_dat_cut_truncation import SlicedBlock, vec3_array

        from newton_solver_fem._src.solvers.neural_soft_optimizer.contact.embedded_contact import (
            EmbeddedDivideAndTruncate,
        )

        mx = self.mx
        block = SlicedBlock(prevent_inversion=False, query_radius=0.1)
        embedding = block.embedding
        weights, nodes = embedding.weights.numpy(), embedding.nodes.numpy()
        v = int(np.argmax(weights[:, 1]))
        first, second = nodes[v, :2]
        # One disjoint face made of single-node proxies. Fix all rows except the
        # two we drive, so there is no common translation in this experiment.
        faces = block.surface.faces.numpy()
        candidates = (weights[faces, 1] == 0.0) & ~np.isin(nodes[faces, 0], nodes[v])
        face = int(np.flatnonzero(candidates.all(axis=1))[0])
        fixed = np.ones(len(block.rows), dtype=np.int32)
        fixed[[first, second]] = 0
        guard = EmbeddedDivideAndTruncate(embedding, block.detector, np.empty((0, 4), np.int32), fixed=fixed)
        x = np.zeros_like(block.rest, dtype=np.float32)
        x[nodes[faces[face], 0], :2] = [[-0.01, -0.01], [0.01, -0.01], [0.0, 0.01]]
        x[nodes[v], 2] = 0.002
        embedding.embed(vec3_array(x), guard._points)
        target = x.copy()
        target[first, 2] -= 0.004 / weights[v, 0]
        target[second, 2] += 0.005 / weights[v, 1]
        out, _, refresh = self.projection.MetalProjection(guard).project(
            mx.array(x), mx.array(target), mx.array(guard._points.numpy()), mx.array([[v, face]]), mx.zeros(x.shape)
        )
        # The net approach is negative and the plane halves the gap. The
        # positive part alone is 4 mm, so only the first node is shortened.
        expected = target.copy()
        expected[first, 2] = x[first, 2] - guard.gamma * (0.001 - 1.0e-6) / weights[v, 0]
        np.testing.assert_allclose(np.asarray(out), expected, rtol=0, atol=1.0e-8)
        self.assertFalse(refresh.item())

    def test_opposite_edges_stop_inversion_even_without_surface_pairs(self):
        from test_dat_cut_truncation import EmbeddedDivideAndTruncate, ProxyEmbedding, SurfaceContactDetector, fixture
        from test_dat_truncation import signed_volumes

        mx = self.mx
        x = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float32)
        tet = np.array([[1, 0, 2, 3]], dtype=np.int32)
        surface = fixture.CutBody(x.astype(np.float64), tet).surface()
        embedding = ProxyEmbedding(surface, 4)
        detector = SurfaceContactDetector(surface, 8.0)
        points = mx.array(x[embedding.nodes.numpy()[:, 0]])
        # Squash through each pair of opposite edges. The vertex-face planes
        # alone would accept the whole step (test_dat_truncation).
        for enabled in (False, True):
            guard = EmbeddedDivideAndTruncate(embedding, detector, tet, prevent_inversion=enabled)
            project = self.projection.MetalProjection(guard).project
            for axis in range(3):
                target = x.copy()
                target[:, axis] *= -0.5
                out, _, refresh = project(
                    mx.array(x), mx.array(target), points, mx.zeros((0, 2), mx.int32), mx.zeros(x.shape)
                )
                expected = target.copy()
                if enabled:
                    expected[:, axis] = x[:, axis] * (1.0 - guard.gamma * (1.0 - 1.0e-6))
                np.testing.assert_allclose(np.asarray(out), expected, atol=2.0e-7, rtol=0)
                self.assertEqual(signed_volumes(np.asarray(out), tet)[0] > 0, enabled)
                self.assertFalse(refresh.item())

    def test_needle_and_nearly_parallel_pairs_have_certified_separators(self):
        from test_dat_separators import edge_edge_pairs, needle_pairs, point_triangle_distance, segment_segment_distance

        mx = self.mx
        probe = mx.fast.metal_kernel(
            name="test_newton_dat_separators",
            input_names=["x"],
            output_names=["axes"],
            header=self.projection.DISTANCES + self.projection.PLANES,
            source=r"""
            int i = thread_position_in_grid.x;
            auto v = (device const packed_float3*)x + 4*i;
            float3 a = v[0], b = v[1], c = v[2], d = v[3];
            float eps = pair_eps(a,b,c,d);
            Separator sep = EE ? ee_separator(a,b,c,d,eps) : vt_separator(a,b,c,d,eps);
            ((device float4*)axes)[i] = float4(sep.n, sep.gap);
            """,
        )
        rng = np.random.default_rng(14)
        offset = np.array([0.5, -0.35, 0.2])
        for ee in (False, True):
            if ee:
                x = edge_edge_pairs(rng, 8192, 0.03, offset, log_angle=(-7.0, -2.0))
                distance = segment_segment_distance
            else:
                x = needle_pairs(rng, 8192, 0.03, offset)
                distance = point_triangle_distance
            axes = probe(
                inputs=[mx.array(x)],
                template=[("EE", ee)],
                grid=(len(x), 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(len(x), 4)],
                output_dtypes=[mx.float32],
            )[0]
            x64 = x.astype(np.float64)
            # Beyond 10 um plus the angular tolerance of nearly parallel edges.
            far = distance(*x64.transpose(1, 0, 2)) >= (2.2e-5 if ee else 1.0e-5)
            self.assertGreater(far.sum(), 2000)
            axes = np.asarray(axes)[far]
            self.assertTrue(np.all(axes[:, 3] > 0.0))
            along = np.einsum("nij,nj->ni", x64[far], axes[:, :3])
            split = 2 if ee else 1
            gap = along[:, :split].min(axis=1) - along[:, split:].max(axis=1)
            self.assertGreater(gap.min(), 0.0)
            np.testing.assert_allclose(axes[:, 3], gap, atol=2.0e-8)

    def test_repeated_noisy_pushes_keep_the_cut_open_and_bound_travel(self):
        from test_dat_cut_truncation import SlicedBlock, vec3_array

        mx = self.mx
        block = SlicedBlock()
        guard = block.truncation
        project = self.projection.MetalProjection(guard).project
        rng = np.random.default_rng(0)
        current = mx.array(block.rest, dtype=mx.float32)
        detect = True
        detections = 0
        for _ in range(20):
            x = vec3_array(np.asarray(current))
            if detect:
                guard.detect(x)
                n = int(block.detector.pair_count.numpy()[0])
                pairs = mx.array(block.detector.pairs.numpy()[:n])
                travel = mx.zeros_like(current)
                detections += 1
            else:
                guard.embedding.embed(x, guard._points)
            delta = rng.normal(0.0, 0.0002, block.rest.shape)
            delta[block.top, 2] -= 0.0005
            proposed = current + mx.array(delta, dtype=mx.float32)
            current, travel, refresh = project(current, proposed, mx.array(guard._points.numpy()), pairs, travel)
            detect = refresh.item()
            self.assertLessEqual(np.linalg.norm(np.asarray(travel), axis=1).max(), guard.travel_radius * 1.00001)
            out = vec3_array(np.asarray(current))
            audit = block.audit(out)
            self.assertEqual(
                (audit.crossings, audit.enclosed_vertices, audit.vt_unseparated, audit.ee_unseparated), (0,) * 4
            )
            self.assertGreater(block.body.volumes(block.particles(out).numpy()).min(), 0.0)
        self.assertGreater(detections, 1)


if __name__ == "__main__":
    unittest.main()
