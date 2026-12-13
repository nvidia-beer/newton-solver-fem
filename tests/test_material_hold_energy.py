# SPDX-License-Identifier: Apache-2.0
"""Static finite grips supply a frozen conservative objective to learned steps, and a force limit bounds their pull."""

import math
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


class TestHoldForceLimit(unittest.TestCase):
    """``MaterialHolds.maximum_force`` keeps the driven target within ``maximum_force / stiffness`` of the grip."""

    STIFFNESS = 20.0  # [N/m]
    SPEED = 0.5  # [m/s]
    DT = 0.01  # [s]

    def grabbed_tetrahedron(self, **arguments):
        """Return holds on one tetrahedron with a grip at a point of its free face, the positions and the point."""
        positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        q = wp.array(positions, dtype=wp.vec3, device=DEVICE)
        holds = MaterialHolds(
            DEVICE, capacity=2, stiffness=self.STIFFNESS, damping=0.0, radius=2.0, maximum_speed=self.SPEED, **arguments
        )
        holds.set_tet_surface([[0, 1, 2, 3]], [[1, 2, 3]])
        barycentric = np.array([0.2, 0.3, 0.5], dtype=np.float32)
        point = barycentric @ positions[[1, 2, 3]]
        self.assertTrue(holds.begin_surface(0, barycentric, point, q))
        # One triangle gives one anchor, at the grabbed point: the grip is that point of the tetrahedron.
        self.assertEqual(int(holds.enabled.numpy().sum()), 1)
        return holds, q, point.astype(np.float64)

    def test_without_a_limit_the_target_advances_at_the_speed_limit_with_or_without_positions(self):
        direction = np.array([0.6, 0.0, 0.8])
        driven = []
        for give_positions in (False, True):
            holds, q, point = self.grabbed_tetrahedron()
            self.assertEqual(holds.maximum_force, math.inf)
            holds.move(point + direction)
            for _ in range(40):
                if give_positions:
                    holds.advance_targets(self.DT, q)
                else:
                    holds.advance_targets(self.DT)
            driven.append(holds.driven.numpy().copy())
            np.testing.assert_allclose(driven[-1][0], point + 40 * self.SPEED * self.DT * direction, atol=2.0e-6)
        np.testing.assert_array_equal(driven[0], driven[1])

    def test_the_target_stops_at_the_reach_of_a_body_that_does_not_follow_and_goes_on_when_it_does(self):
        force = 1.0  # [N]
        reach = force / self.STIFFNESS
        holds, q, point = self.grabbed_tetrahedron(maximum_force=force)
        self.assertEqual(holds.maximum_force, force)
        direction = np.array([0.6, 0.0, 0.8])
        request = point + 0.5 * direction
        holds.move(request)
        # Five substeps bring the target to 0.025 m, half the reach; the limit has not acted yet.
        for _ in range(5):
            holds.advance_targets(self.DT, q)
        np.testing.assert_allclose(holds.driven.numpy()[0], point + 0.025 * direction, atol=1.0e-6)
        # The body stays, so the target stops at the reach, on the way to the request, and the request is kept.
        for _ in range(40):
            holds.advance_targets(self.DT, q)
        np.testing.assert_allclose(holds.driven.numpy()[0], point + reach * direction, atol=1.0e-6)
        np.testing.assert_allclose(holds.requested.numpy()[0], request, atol=1.0e-6)
        self.assertFalse(holds.driven.numpy()[1].any())

        # The springs then pull with the limit: the forces at rest sum to maximum_force along the direction.
        forces = wp.zeros_like(q)
        holds.add_forces(q, wp.zeros_like(q), forces, self.DT)
        np.testing.assert_allclose(forces.numpy().astype(np.float64).sum(axis=0), force * direction, atol=1.0e-5)
        energy = wp.zeros(1, dtype=wp.float64, device=DEVICE)
        gradient = wp.zeros_like(q)
        holds.add_energy_gradient(q, energy, gradient)
        np.testing.assert_allclose(gradient.numpy().astype(np.float64).sum(axis=0), -force * direction, atol=1.0e-5)
        self.assertAlmostEqual(float(energy.numpy()[0]), 0.5 * self.STIFFNESS * reach**2, delta=1.0e-7)

        # The body gives way by 0.04 m: the target goes on at the speed limit.
        positions = q.numpy().copy()
        q.assign(positions + (0.04 * direction).astype(np.float32))
        holds.advance_targets(self.DT, q)
        np.testing.assert_allclose(
            holds.driven.numpy()[0], point + (reach + self.SPEED * self.DT) * direction, atol=1.0e-6
        )
        # With the body 0.03 m short of the request, the target arrives there.
        q.assign(positions + (0.47 * direction).astype(np.float32))
        for _ in range(100):
            holds.advance_targets(self.DT, q)
        np.testing.assert_allclose(holds.driven.numpy()[0], request, atol=1.0e-6)

        # A body that is pulled away draws the target after it, to the reach.
        q.assign(positions + (0.47 * direction + (0.0, 0.3, 0.0)).astype(np.float32))
        holds.advance_targets(self.DT, q)
        grip = point + 0.47 * direction + (0.0, 0.3, 0.0)
        offset = holds.driven.numpy()[0] - grip
        self.assertAlmostEqual(float(np.linalg.norm(offset)), reach, delta=1.0e-6)
        np.testing.assert_allclose(offset / reach, (request - grip) / np.linalg.norm(request - grip), atol=1.0e-4)

        # A removed grip is not limited: with the body far away its slot only advances towards its request.
        holds.finish()
        self.assertTrue(holds.remove(0))
        left = holds.driven.numpy()[0].astype(np.float64)
        q.assign(positions)
        holds.advance_targets(self.DT, q)
        towards = (request - left) / np.linalg.norm(request - left)
        np.testing.assert_allclose(holds.driven.numpy()[0], left + self.SPEED * self.DT * towards, atol=1.0e-6)

    def test_a_limit_needs_positions_and_valid_arguments(self):
        holds, q, _ = self.grabbed_tetrahedron(maximum_force=1.0)
        with self.assertRaisesRegex(ValueError, "requires the positions"):
            holds.advance_targets(self.DT)
        for force in (0.0, -1.0, math.nan):
            with self.subTest(force=force), self.assertRaisesRegex(ValueError, "force limit must be positive"):
                MaterialHolds(DEVICE, maximum_force=force)
        with self.assertRaisesRegex(ValueError, "requires a positive stiffness"):
            MaterialHolds(DEVICE, stiffness=0.0, maximum_force=1.0)
        self.assertEqual(MaterialHolds(DEVICE, stiffness=0.0).maximum_force, math.inf)


if __name__ == "__main__":
    unittest.main()
