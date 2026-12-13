# SPDX-License-Identifier: Apache-2.0
"""Static finite grips supply a frozen conservative objective to learned steps."""

import os
import unittest

import numpy as np
import warp as wp

from newton_solver_fem import MaterialHolds

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")


class TestMaterialHoldEnergy(unittest.TestCase):
    def make_hold(self):
        positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        q = wp.array(positions, dtype=wp.vec3, device=DEVICE)
        holds = MaterialHolds(DEVICE, capacity=2, stiffness=20.0, damping=0.0, radius=2.0, maximum_speed=0.5)
        holds.set_tet_surface([[0, 1, 2, 3]], [[1, 2, 3]], fixed_vertices=[0])
        barycentric = np.array([0.2, 0.3, 0.5], dtype=np.float32)
        point = barycentric @ positions[[1, 2, 3]]
        self.assertTrue(holds.begin_surface(0, barycentric, point, q))
        holds.move(point + (0.2, -0.1, 0.3))
        holds.advance_targets(0.01)
        return holds, q

    def evaluate(self, holds, q):
        energy = wp.zeros(1, dtype=wp.float64, device=DEVICE)
        gradient = wp.zeros_like(q)
        holds.add_energy_gradient(q, energy, gradient)
        return float(energy.numpy()[0]), gradient.numpy()

    def test_candidate_gradient_matches_energy_and_warp_tape(self):
        holds, q = self.make_hold()
        positions = q.numpy()
        positions[1:] += np.array([[0.01, 0.03, -0.02], [-0.02, 0.01, 0.02], [0.01, -0.03, 0.04]])
        q.assign(positions)
        energy, gradient = self.evaluate(holds, q)
        direction = np.array([[0.1, 0.2, 0.3], [0.3, -0.2, 0.1], [-0.2, 0.1, 0.4], [0.1, 0.3, -0.2]], dtype=np.float32)
        epsilon = 2.0e-3
        plus = wp.array(positions + epsilon * direction, dtype=wp.vec3, device=DEVICE)
        minus = wp.array(positions - epsilon * direction, dtype=wp.vec3, device=DEVICE)
        difference = (self.evaluate(holds, plus)[0] - self.evaluate(holds, minus)[0]) / (2 * epsilon)
        self.assertAlmostEqual(difference, float(np.sum(gradient * direction)), delta=2.0e-5)
        differentiable_q = wp.array(positions, dtype=wp.vec3, device=DEVICE, requires_grad=True)
        differentiable_energy = wp.zeros(1, dtype=wp.float64, device=DEVICE, requires_grad=True)
        with wp.Tape() as tape:
            holds.add_energy(differentiable_q, differentiable_energy)
        tape.backward(loss=differentiable_energy)
        self.assertAlmostEqual(float(differentiable_energy.numpy()[0]), energy, delta=1.0e-12)
        np.testing.assert_allclose(tape.gradients[differentiable_q].numpy(), gradient, atol=1.0e-7)

    def test_energy_calls_preserve_targets_state_and_add_outputs(self):
        holds, q = self.make_hold()
        driven, requested, positions = holds.driven.numpy(), holds.requested.numpy(), q.numpy()
        energy = wp.zeros(1, dtype=wp.float64, device=DEVICE)
        gradient = wp.zeros_like(q)
        value, derivative = self.evaluate(holds, q)
        for _ in range(12):
            holds.add_energy_gradient(q, energy, gradient)
        np.testing.assert_array_equal(holds.driven.numpy(), driven)
        np.testing.assert_array_equal(holds.requested.numpy(), requested)
        np.testing.assert_array_equal(q.numpy(), positions)
        self.assertAlmostEqual(float(energy.numpy()[0]), 12 * value, delta=1.0e-10)
        np.testing.assert_allclose(gradient.numpy(), 12 * derivative, atol=2.0e-7)
        self.assertAlmostEqual(float(np.linalg.norm(driven[0] - np.array([0.2, 0.3, 0.5]))), 0.005, delta=1.0e-7)

    def test_diagonal_matches_binding_hessian_and_release_disables_energy(self):
        holds, q = self.make_hold()
        diagonal = wp.ones(4, dtype=float, device=DEVICE)
        holds.add_diagonal(diagonal)
        np.testing.assert_allclose(diagonal.numpy(), 1.0 + 20 * np.array([0.0, 0.2, 0.3, 0.5]) ** 2, atol=1.0e-6)
        holds.finish()
        self.assertIsNone(holds.active)
        self.assertGreater(self.evaluate(holds, q)[0], 0.0)
        self.assertTrue(holds.remove(0))
        self.assertEqual(holds.count, 0)
        value, gradient = self.evaluate(holds, q)
        self.assertEqual(value, 0.0)
        np.testing.assert_array_equal(gradient, 0.0)

    def test_fixed_surface_cannot_be_grabbed_and_shared_interior_face_is_rejected(self):
        holds, q = self.make_hold()
        holds.set_tet_surface([[0, 1, 2, 3]], [[1, 2, 3]], fixed_vertices=[1, 2, 3])
        self.assertFalse(holds.begin_surface(0, [0.2, 0.3, 0.5], [0.2, 0.3, 0.5], q))
        with self.assertRaisesRegex(ValueError, "unique tetrahedral owner"):
            holds.set_tet_surface([[0, 1, 2, 3], [4, 1, 3, 2]], [[1, 2, 3]])


if __name__ == "__main__":
    unittest.main()
