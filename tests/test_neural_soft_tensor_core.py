# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Compatibility of the neural solver's network selection with CPU inference."""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import newton
import numpy as np

from newton_solver_fem import SolverNeuralSoftOptimizer, load_weights, save_weights

# Load by path under both unittest discovery and tests.<module>.
_SPEC = importlib.util.spec_from_file_location(
    "neural_soft_reference", Path(__file__).with_name("neural_soft_reference.py")
)
reference = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = reference
_SPEC.loader.exec_module(reference)

DT = 1.0 / 240.0


def two_tetrahedra():
    """Two tetrahedra sharing a face, with 10 g per particle."""
    builder = newton.ModelBuilder()
    for point in ((0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, 0.0, 0.1), (0.1, 0.1, 0.1)):
        builder.add_particle(pos=point, vel=(0.0, 0.0, 0.0), mass=0.01, radius=0.0)
    for tetrahedron in ((0, 1, 2, 3), (1, 2, 3, 4)):
        builder.add_tetrahedron(*tetrahedron, k_mu=1.0e4, k_lambda=1.0e4, k_damp=0.0)
    return builder.finalize(device="cpu")


class TestSolverChoice(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(15)
        self.model = two_tetrahedra()
        self.weights = reference.random_weights(self.rng, 96, 1)

    def stepped(self, weights, **options):
        solver = SolverNeuralSoftOptimizer(self.model, weights, dt=DT, iterations=2, **options)
        self.assertEqual(solver.network, "float32")
        state = self.model.state()
        solver.step(state, state, None, None, DT)
        moved = state.particle_q.numpy() - self.model.particle_q.numpy()
        self.assertTrue(np.isfinite(moved).all())
        self.assertGreater(np.abs(moved).max(), 0.0)
        return moved

    def test_default_and_explicit_float32_steps_match(self):
        np.testing.assert_array_equal(self.stepped(self.weights), self.stepped(self.weights, network="float32"))

    def test_saved_variant_steps_with_auto_and_float32(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "variant.npz"
            save_weights(path, reference.drawn_weights(self.rng, reference.VARIANT))
            weights = load_weights(path)
        self.assertEqual(weights.declaration.stages, reference.VARIANT.stages)
        np.testing.assert_array_equal(self.stepped(weights, network="auto"), self.stepped(weights, network="float32"))

    def test_explicit_tensor_core_request_never_falls_back(self):
        for weights in (self.weights, reference.random_weights(self.rng, 16, 2)):
            with (
                self.subTest(units=weights.declaration.units),
                self.assertRaisesRegex(ValueError, "tensor_core.*unavailable"),
            ):
                SolverNeuralSoftOptimizer(self.model, weights, dt=DT, network="tensor_core")

    def test_unknown_networks_list_the_accepted_choices(self):
        for name in ("fp32", "Auto", None, 32):
            message = f"one of 'auto', 'tensor_core', 'float32', 'metal', got {name!r}"
            with self.subTest(network=name), self.assertRaisesRegex(ValueError, message):
                SolverNeuralSoftOptimizer(self.model, self.weights, dt=DT, network=name)


if __name__ == "__main__":
    unittest.main()
