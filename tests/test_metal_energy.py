# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Compare native Apple GPU potential operations with their Warp counterparts on identical active rows."""

import importlib.util
import sys
import unittest

import newton
import numpy as np
import warp as wp
from test_neural_cut_slivers import DEVICE, DT, SPACING, box, cut_like_model, squashed_fan, vectors

from newton_solver_fem import IncrementalPotential


def compact_model(*, fixed=False):
    """One skew tetrahedron with an inactive row between its corners."""
    rest = np.array([[0, 0, 0], [0.05, 0, 0.01], [0, 0.04, 0.01], [0.01, 0.01, 0.06]], np.float32)
    builder = newton.ModelBuilder()
    for i, point in enumerate(rest.tolist()):
        if i == 2:
            builder.add_particle(pos=(9.0, 9.0, 9.0), vel=(0.0, 0.0, 0.0), mass=0.0, radius=0.0, flags=0)
        mass = 0.0 if fixed and i == 0 else 0.001 * (i + 1)
        builder.add_particle(pos=point, vel=(0.0, 0.0, 0.0), mass=mass, radius=0.0)
    builder.add_tetrahedron(0, 1, 3, 4, k_mu=1000.0, k_lambda=2000.0, k_damp=0.0)
    return builder.finalize(device=DEVICE), rest


@unittest.skipUnless(
    sys.platform == "darwin" and importlib.util.find_spec("mlx") is not None,
    "Install the metal extra on Apple Silicon to run Metal tests.",
)
class TestMetalEnergy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mlx.core as mx

        if not mx.metal.is_available():
            raise unittest.SkipTest("No Metal GPU is available.")
        from newton_solver_fem._src.solvers.neural_soft_optimizer.metal.energy import MetalEnergy

        cls.mx = mx
        cls.energy = MetalEnergy

    def compare_gradient(self, potential, gpu, x, start, velocity):
        potential.begin_step(vectors(start), vectors(velocity))
        expected = vectors(np.zeros_like(x))
        potential.gradient(vectors(x), expected)
        array = self.mx.array
        actual = gpu.gradient(array(x), array(potential.start.numpy()), array(potential.inertial_displacement.numpy()))
        self.assertEqual(actual.dtype, self.mx.float32)
        np.testing.assert_allclose(np.asarray(actual), expected.numpy(), atol=2e-6, rtol=3e-6)

    def test_gradient_on_active_rows_with_and_without_material(self):
        model, rest = compact_model()
        for material in (True, False):
            if not material:
                model.tet_materials.zero_()
            potential = IncrementalPotential(model, DT, mass_damping=5.0)
            np.testing.assert_array_equal(potential.active_particles.numpy(), [0, 1, 3, 4])
            gpu = self.energy(potential)
            for scale in (0.9, 0.0, -0.5):
                x = rest.copy()
                x[3] *= scale
                self.compare_gradient(potential, gpu, x, rest, rest * 3)
            proposed = self.mx.array(x)
            self.assertIs(gpu.soft_node_steps(proposed, proposed), proposed)
            self.assertIs(gpu.raise_volumes(proposed), proposed)

    def test_newton_steps_replace_only_soft_rows_and_use_the_latest_predictor(self):
        points, tets = box()
        end = np.flatnonzero(np.all(np.isclose(points, points[0] + (SPACING, 0.0, 0.0)), axis=1))[0]
        # Two shared soft nodes. Their unscaled local Hessian determinants underflow float32.
        fractions = np.where(((tets == 0) | (tets == end)).any(axis=1), 1e-18, 1.0)
        model, _, _, _ = cut_like_model(fractions)
        potential = IncrementalPotential(model, DT, mass_damping=5.0)
        np.testing.assert_array_equal(potential.soft_nodes.numpy(), [0, end])
        gpu = self.energy(potential)
        rng = np.random.default_rng(37)
        x = (points + rng.normal(scale=0.002, size=points.shape)).astype(np.float32)
        update = rng.normal(scale=0.001, size=points.shape).astype(np.float32)
        initial = self.mx.array(update)
        for _ in range(2):
            self.compare_gradient(potential, gpu, x, points, rng.normal(scale=0.2, size=x.shape))
            expected = vectors(update.copy())
            potential.soft_node_steps(vectors(x), expected)
            actual = gpu.soft_node_steps(self.mx.array(x), initial)
            self.assertEqual(actual.dtype, self.mx.float32)
            np.testing.assert_allclose(np.asarray(actual), expected.numpy(), atol=3e-9, rtol=5e-6)
            np.testing.assert_array_equal(np.asarray(initial), update)

    def compare_projection(self, potential, gpu, x):
        expected = vectors(x.copy())
        potential.raise_volumes(expected)
        proposed = self.mx.array(x)
        actual = gpu.raise_volumes(proposed)
        self.assertEqual(actual.dtype, self.mx.float32)
        np.testing.assert_allclose(np.asarray(actual), expected.numpy(), atol=1e-8, rtol=0)
        np.testing.assert_array_equal(np.asarray(proposed), x)

    def test_projection_uses_maximum_shared_requests_and_ignores_uncut_tets(self):
        model, _, _, squashed = squashed_fan()
        potential = IncrementalPotential(model, DT)
        self.compare_projection(potential, self.energy(potential), squashed)
        model, points, _, _ = cut_like_model()
        potential = IncrementalPotential(model, DT)
        points[-1] -= SPACING  # Collapse an uncut tetrahedron: no cut fragment asks for a correction.
        self.compare_projection(potential, self.energy(potential), points.astype(np.float32))

    def test_projection_bounds_needles_and_handles_zero_volume_gradient(self):
        model, rest = compact_model()
        model.cut_volume_fractions = wp.array([0.5], dtype=wp.float32, device=DEVICE)
        potential = IncrementalPotential(model, DT)
        gpu = self.energy(potential)
        for scale in ((1, 1, -0.5), (0.5, 1e-4, 1e-4), (3, 1e-4, 1e-4), (0, 0, 0)):
            with self.subTest(scale=scale):
                self.compare_projection(potential, gpu, rest * np.array(scale, np.float32))

    def test_rejects_fixed_nodes_and_builtin_floor(self):
        with self.assertRaisesRegex(ValueError, "free nodes"):
            self.energy(IncrementalPotential(compact_model(fixed=True)[0], DT))
        with self.assertRaisesRegex(ValueError, "floor"):
            self.energy(IncrementalPotential(compact_model()[0], DT, floor_stiffness=np.ones(5)))
