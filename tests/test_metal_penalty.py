# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Compare Metal closest points and embedded self-contact gradients with Warp."""

import importlib.util
import sys
import unittest

import numpy as np
import warp as wp

from newton_solver_fem._src.solvers.neural_soft_optimizer.contact.detection import (
    edge_edge_separation,
    vertex_triangle_separation,
)
from newton_solver_fem._src.solvers.neural_soft_optimizer.contact.embedded_contact import EmbeddedSelfContactPenalty
from newton_solver_fem._src.solvers.neural_soft_optimizer.metal.distances import DISTANCES


@wp.kernel(enable_backward=False)
def _separations(x: wp.array2d[wp.vec3], out: wp.array2d[wp.vec3]):
    i = wp.tid()
    a, b, c, d = x[i, 0], x[i, 1], x[i, 2], x[i, 3]
    vt, weights = vertex_triangle_separation(a, b, c, d)
    ee, s, t = edge_edge_separation(a, b, c, d)
    out[i, 0] = vt
    out[i, 1] = weights
    out[i, 2] = ee
    out[i, 3] = wp.vec3(s, t, 0.0)


@unittest.skipUnless(
    sys.platform == "darwin" and importlib.util.find_spec("mlx") is not None,
    "Install the metal extra on Apple Silicon to run Metal tests.",
)
class TestMetalPenalty(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mlx.core as mx

        if not mx.metal.is_available():
            raise unittest.SkipTest("No Metal GPU is available.")
        from newton_solver_fem._src.solvers.neural_soft_optimizer.metal.penalty import MetalPenalty
        from tests.test_dat_cut_truncation import CONTACT_RADIUS, SlicedBlock, vec3_array

        cls.mx = mx
        block = SlicedBlock()
        # Press one cut lip into the other, with a lateral offset to activate both kinds of pairs.
        pressed = block.rest.copy()
        pressed[block.top] += (0.003, 0.0002, -0.0006)
        cls.x = vec3_array(pressed)
        detector = block.detector
        block.truncation.detect(cls.x)
        cls.pairs = detector.pairs.numpy()[: detector.pair_count.numpy()[0]].copy()
        cls.contact = EmbeddedSelfContactPenalty(block.embedding, detector, radius=CONTACT_RADIUS, stiffness=1000.0)
        cls.metal = MetalPenalty(cls.contact)
        cls.points = mx.array(detector.reference.numpy())
        cls.initial = np.random.default_rng(42).standard_normal(pressed.shape, dtype=np.float32)

    def test_closest_points_and_degeneracies(self):
        mx = self.mx
        kernel = mx.fast.metal_kernel(
            name="newton_fem_test_distances",
            input_names=["points"],
            output_names=["values"],
            header=DISTANCES,
            source=r"""
            uint i = 4 * thread_position_in_grid.x;
            device const packed_float3* x = (device const packed_float3*)points + i;
            device packed_float3* out = (device packed_float3*)values + i;
            float3 weights;
            float s, t;
            out[0] = vt_separation(x[0], x[1], x[2], x[3], weights);
            out[1] = weights;
            out[2] = ee_separation(x[0], x[1], x[2], x[3], s, t);
            out[3] = float3(s, t, 0.0f);
            """,
        )
        o, x, y, z = (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)
        cases = [
            [o, o, o, o],
            [o, o, z, z],
            [o, (1e-10, 0, 0), (-1, 1, 0), (1, 1, 0)],
            [o, x, (0.5, 1, 0), (0.5, 1, 0)],
            [o, x, y, (1, 1, 0)],
            [o, x, (0.5, 1, 0), (1.5, 1, 0)],
            [o, x, (1.5, 1, 0), (0.5, 1, 0)],
            [o, x, (0.25, -1, 1), (0.25, 1, 1)],
            [(0.25, 0.25, 1), o, x, y],
            [(0.5, 1, 0), o, x, (2, 0, 0)],
            [(0.5, 1, 0), o, o, x],
            [(2, 2, 1), o, x, y],
            [(-1, 0.25, 1), o, x, y],
        ]
        points = np.array(cases, dtype=np.float32)
        ref = wp.empty((len(points), 4), dtype=wp.vec3, device="cpu")
        wp.launch(_separations, len(points), [wp.array(points, dtype=wp.vec3, device="cpu"), ref], device="cpu")
        got = kernel(
            inputs=[mx.array(points)],
            grid=(len(points), 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[points.shape],
            output_dtypes=[mx.float32],
            stream=mx.gpu,
        )[0]
        np.testing.assert_allclose(np.asarray(got), ref.numpy(), atol=1e-6, rtol=0)

    def test_gradient_matches_warp_and_is_bitwise_repeatable_in_any_order(self):
        mx = self.mx
        self.assertTrue(np.any(self.pairs[:, 0] < 0))
        self.assertTrue(np.any(self.pairs[:, 0] >= 0))
        self.assertFalse(self.contact.detector.list_overflow.numpy().any())
        reference = wp.array(self.initial, dtype=wp.vec3, device="cpu", copy=True)
        self.contact.add_gradient(self.x, reference)
        self.assertGreater(np.abs(reference.numpy() - self.initial).max(), 0.1)
        gradient = mx.array(self.initial)
        result = self.metal.add_gradient(gradient, self.points, mx.array(self.pairs))
        self.assertEqual(result.dtype, mx.float32)
        expected = np.asarray(result)
        np.testing.assert_allclose(expected, reference.numpy(), atol=2e-5, rtol=2e-6)
        np.testing.assert_array_equal(np.asarray(gradient), self.initial)
        rng = np.random.default_rng(17)
        for pairs in (self.pairs, self.pairs[::-1].copy(), rng.permutation(self.pairs), rng.permutation(self.pairs)):
            again = self.metal.add_gradient(gradient, self.points, mx.array(pairs))
            self.assertEqual(np.asarray(again).tobytes(), expected.tobytes())

    def test_empty_pairs_zero_distance_and_zero_stiffness_leave_gradient_unchanged(self):
        mx = self.mx
        gradient = mx.array(self.initial)
        pairs = mx.array(self.pairs)
        empty = self.metal.add_gradient(gradient, self.points, pairs[:0])
        np.testing.assert_array_equal(np.asarray(empty), self.initial)
        coincident = self.metal.add_gradient(gradient, mx.zeros_like(self.points), pairs)
        np.testing.assert_array_equal(np.asarray(coincident), self.initial)
        self.contact.stiffness.fill_(0.0)
        self.addCleanup(self.contact.stiffness.fill_, 1000.0)
        disabled = self.metal.add_gradient(gradient, self.points, pairs)
        np.testing.assert_array_equal(np.asarray(disabled), self.initial)

    def test_invalid_input_is_rejected(self):
        mx = self.mx
        gradient = mx.array(self.initial)
        pairs = mx.array(self.pairs)
        with self.assertRaisesRegex(TypeError, "MLX"):
            self.metal.add_gradient(gradient, self.points, self.pairs)
        with self.assertRaisesRegex(ValueError, "active node"):
            self.metal.add_gradient(gradient[:-1], self.points, pairs)
        with self.assertRaisesRegex(ValueError, "proxy"):
            self.metal.add_gradient(gradient, self.points.astype(mx.float16), pairs)
        with self.assertRaisesRegex(ValueError, "compact"):
            self.metal.add_gradient(gradient, self.points, pairs.flatten())


if __name__ == "__main__":
    unittest.main()
