# SPDX-License-Identifier: Apache-2.0
"""Real clipped-surface quadrature has coupled conservative plane derivatives."""

import os
import unittest

import newton
import numpy as np
import warp as wp

from newton_solver_fem import CutModel, LinearTetCut
from newton_solver_fem._src.cutting.embedded_plane_contact import EmbeddedPlaneContact
from newton_solver_fem._src.cutting.tetrahedral_cut import LinearCutSurface

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")


class TestEmbeddedPlaneContact(unittest.TestCase):
    def setUp(self):
        self.points = np.asarray(((0, 0, 0), (0.1, 0, 0), (0, 0.1, 0), (0, 0, 0.1)), dtype=np.float64)
        elements = np.asarray(((0, 1, 2, 3),), dtype=np.int32)
        self.cutter = LinearTetCut(self.points, elements, fragment_capacity=8, node_copies=3, device=DEVICE)
        pool = np.tile(self.points, (3, 1))
        self.q = wp.array(pool, dtype=wp.vec3, device=DEVICE)
        self.qd = wp.zeros_like(self.q)
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        builder.add_particles(pool.tolist(), np.zeros_like(pool).tolist(), np.ones(len(pool)).tolist())
        base = builder.finalize(device=DEVICE)
        self.factory = CutModel(base, self.points, elements, density=1000, young_modulus=1000)
        polygon = np.asarray(((-0.2, -0.2, 0.03), (0.2, -0.2, 0.03), (0.2, 0.2, 0.03), (-0.2, 0.2, 0.03)))
        result = self.cutter.propose_triangles(self.q, polygon[np.asarray(((0, 1, 2), (0, 2, 3)))])
        self.assertEqual(result["fragment_count"], 2)
        self.model, self.state = self.factory.build(
            self.cutter.pending_geometry.parent,
            self.cutter.candidate.nodes,
            self.cutter.volume_fractions,
            self.cutter.mass_integrals,
            result["fragment_count"],
            self.q,
            self.qd,
            capacity=self.cutter.capacity,
        )
        self.cutter.commit()

    def contact(self, *, height=0.0, stiffness=200.0):
        return EmbeddedPlaneContact(
            self.model.particle_q, self.cutter.surface, height=height, stiffness=stiffness, model=self.model
        )

    def evaluate(self, contact, q):
        energy = wp.zeros(1, dtype=wp.float64, device=DEVICE)
        gradient = wp.zeros_like(q)
        contact.add_energy_gradient(q, energy, gradient)
        return float(energy.numpy()[0]), gradient.numpy()

    @staticmethod
    def dense_binding(contact):
        result = np.zeros((contact.sample_count, contact.particle_count), dtype=np.float64)
        np.add.at(
            result,
            (np.repeat(np.arange(contact.sample_count), 4), contact.nodes.numpy().ravel()),
            contact.weights.numpy().ravel(),
        )
        return result

    def test_actual_cut_energy_gradient_force_and_tape_agree(self):
        contact = self.contact()
        positions = self.q.numpy()
        positions[:, 2] -= 0.2
        q = wp.array(positions, dtype=wp.vec3, device=DEVICE, requires_grad=True)
        energy, gradient = self.evaluate(contact, q)
        binding = self.dense_binding(contact)
        penalties = contact.sample_stiffness.numpy()
        gaps = np.minimum(binding @ positions[:, 2], 0)
        self.assertGreater(np.count_nonzero(np.count_nonzero(binding, axis=1) > 1), 0)
        self.assertAlmostEqual(energy, 0.5 * np.sum(penalties * gaps**2), delta=2e-12)
        np.testing.assert_allclose(gradient[:, 2], binding.T @ (penalties * gaps), rtol=2e-6, atol=2e-8)
        np.testing.assert_array_equal(gradient[:, :2], 0)
        forces = wp.zeros_like(q)
        contact.add_forces(q, forces)
        np.testing.assert_allclose(forces.numpy(), -gradient, rtol=2e-6, atol=2e-8)
        self.assertGreater(float(forces.numpy()[:, 2].sum()), 0)
        differentiated = wp.zeros(1, dtype=wp.float64, device=DEVICE, requires_grad=True)
        with wp.Tape() as tape:
            contact.add_energy(q, differentiated)
        tape.backward(loss=differentiated)
        np.testing.assert_allclose(q.grad.numpy(), gradient, rtol=2e-6, atol=2e-8)
        direction = np.random.default_rng(32).normal(size=positions.shape).astype(np.float32)
        epsilon = 2e-4
        candidates = [np.asarray(positions + sign * epsilon * direction, dtype=np.float32) for sign in (-1, 1)]
        energies = [
            self.evaluate(contact, wp.array(candidate, dtype=wp.vec3, device=DEVICE))[0] for candidate in candidates
        ]
        actual_direction = (candidates[1].astype(np.float64) - candidates[0]) / (2 * epsilon)
        self.assertAlmostEqual(
            (energies[1] - energies[0]) / (2 * epsilon), float(np.sum(gradient * actual_direction)), delta=2e-7
        )

    def test_a_node_at_minus_infinity_reaches_the_gradient_and_the_forces(self):
        contact = self.contact()
        positions = self.q.numpy()
        positions[:, 2] -= 0.2
        nodes = contact.nodes.numpy()
        faulty = int(nodes[0, 0])
        positions[faulty, 2] = -np.inf
        q = wp.array(positions, dtype=wp.vec3, device=DEVICE)
        # Every sample that reads the faulty node has an infinite gap, and none of its four nodes a finite push.
        reached = np.zeros(len(positions), dtype=bool)
        reached[nodes[(nodes == faulty).any(axis=1)]] = True
        self.assertFalse(reached.all())
        forces = wp.zeros_like(q)
        contact.add_forces(q, forces)
        for name, result in (("gradient", self.evaluate(contact, q)[1]), ("forces", forces.numpy())):
            with self.subTest(result=name):
                self.assertFalse(np.isfinite(result[reached, 2]).any())
                self.assertTrue(np.isfinite(result[~reached]).all())
                self.assertFalse(result[:, :2].any())

    def test_actual_cut_coupling_and_conservative_diagonal(self):
        contact = self.contact()
        positions = self.q.numpy()
        positions[:, 2] -= 0.2
        q = wp.array(positions, dtype=wp.vec3, device=DEVICE)
        binding = self.dense_binding(contact)
        hessian = binding.T @ np.diag(contact.sample_stiffness.numpy()) @ binding
        self.assertGreater(np.linalg.norm(hessian - np.diag(np.diag(hessian))), 1e-3)
        diagonal = wp.zeros(contact.particle_count, dtype=float, device=DEVICE)
        contact.add_diagonal(diagonal, q)
        np.testing.assert_allclose(diagonal.numpy(), np.abs(hessian).sum(axis=1), rtol=2e-6, atol=2e-7)
        self.assertGreaterEqual(float(np.linalg.eigvalsh(np.diag(diagonal.numpy()) - hessian).min()), -3e-7)
        node = int(np.argmax(np.abs(hessian).sum(axis=1)))
        gradients, coordinates = [], []
        for sign in (-1, 1):
            candidate = positions.copy()
            # All samples remain penetrating, so this branch is exactly
            # quadratic. A wider difference avoids amplifying float32 atomic
            # accumulation noise without introducing truncation error.
            candidate[node, 2] += sign * 2e-3
            coordinates.append(float(candidate[node, 2]))
            gradients.append(self.evaluate(contact, wp.array(candidate, dtype=wp.vec3, device=DEVICE))[1][:, 2])
        np.testing.assert_allclose(
            (gradients[1] - gradients[0]) / (coordinates[1] - coordinates[0]), hessian[:, node], rtol=2e-4, atol=2e-5
        )
        positions[:, 2] += 1
        q.assign(positions)
        diagonal.zero_()
        contact.add_diagonal(diagonal, q)
        np.testing.assert_array_equal(diagonal.numpy(), 0)
        energy, gradient = self.evaluate(contact, q)
        self.assertEqual(energy, 0)
        np.testing.assert_array_equal(gradient, 0)

    def test_floor_uses_retained_surface_not_virtual_parent_corners(self):
        contact = self.contact(height=0.02)
        binding = self.dense_binding(contact)
        embedded = binding @ self.q.numpy()
        triangle_fragments = self.cutter.surface.fragments.numpy()[: contact.sample_count // 3]
        sample_fragments = np.repeat(triangle_fragments, 3)
        minima = [embedded[sample_fragments == fragment, 2].min() for fragment in range(2)]
        upper = int(np.argmax(minima))
        upper_nodes = self.model.tet_indices.numpy()[upper]
        self.assertGreater(minima[upper], contact.height)
        self.assertLess(self.q.numpy()[upper_nodes, 2].min(), contact.height)
        _, gradient = self.evaluate(contact, self.q)
        np.testing.assert_array_equal(gradient[upper_nodes], 0)
        self.assertGreater(np.linalg.norm(gradient), 1e-5)
        inactive = self.model.cut_physical_mass.numpy() == 0
        np.testing.assert_array_equal(gradient[inactive], 0)

    def test_disconnected_fragment_contact_does_not_move_other_fragment(self):
        contact = self.contact()
        nodes = self.model.tet_indices.numpy()[:2]
        self.assertFalse(set(nodes[0]) & set(nodes[1]))
        positions = self.q.numpy()
        positions[:, 2] += 1
        positions[nodes[0], 2] -= 2
        _, gradient = self.evaluate(contact, wp.array(positions, dtype=wp.vec3, device=DEVICE))
        self.assertGreater(np.linalg.norm(gradient[nodes[0]]), 1e-5)
        np.testing.assert_array_equal(gradient[nodes[1]], 0)

    def test_snapshot_is_frozen_and_model_revision_requires_explicit_rebuild(self):
        contact = self.contact(height=0.02)
        before = self.evaluate(contact, self.q)
        saved_weights = self.cutter.surface.weights.numpy().copy()
        self.cutter.surface.weights.zero_()
        after = self.evaluate(contact, self.q)
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        contact.check_topology(self.model)
        self.cutter.surface.weights.assign(saved_weights)
        self.factory.update(
            self.model,
            self.cutter.geometry.parent,
            self.cutter.geometry.nodeindices,
            self.cutter.volume_fractions,
            self.cutter.mass_integrals,
            self.model.cut_fragment_count,
        )
        with self.assertRaisesRegex(ValueError, "stale"):
            contact.check_topology(self.model)
        fresh = self.contact(height=0.02)
        fresh.check_topology(self.model)
        rebuilt = self.evaluate(fresh, self.q)
        self.assertEqual(before[0], rebuilt[0])
        np.testing.assert_array_equal(before[1], rebuilt[1])

    def test_invalid_or_unbound_cut_mapping_is_rejected(self):
        unbound = EmbeddedPlaneContact(self.model.particle_q, self.cutter.surface)
        with self.assertRaisesRegex(ValueError, "model="):
            unbound.check_topology(self.model)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            self.contact(stiffness=-1)
        saved = self.cutter.surface.vertex_nodes.numpy().copy()
        modified = saved.copy()
        modified[:3] = modified[:3, ::-1]
        self.cutter.surface.vertex_nodes.assign(modified)
        with self.assertRaisesRegex(ValueError, "mechanical basis"):
            self.contact()
        self.cutter.surface.vertex_nodes.assign(saved)
        weights = self.cutter.surface.weights.numpy()[: 3 * int(self.cutter.surface.count.numpy()[0])]
        active_slot = np.argwhere(weights != 0)[0]
        node = saved[tuple(active_slot)]
        mass = self.model.cut_physical_mass.numpy()
        mass[node] = 0
        self.model.cut_physical_mass.assign(mass)
        with self.assertRaisesRegex(ValueError, "inactive cut particles"):
            self.contact()

    def test_empty_surface_and_disabled_penalty_are_no_ops(self):
        empty = LinearCutSurface.allocate(0, DEVICE)
        contacts = (EmbeddedPlaneContact(self.model.particle_q, empty), self.contact(stiffness=0))
        for contact in contacts:
            with self.subTest(samples=contact.sample_count):
                energy = wp.full(1, 2.0, dtype=wp.float64, device=DEVICE)
                gradient = wp.full(self.q.size, wp.vec3(1, 2, 3), dtype=wp.vec3, device=DEVICE)
                diagonal = wp.full(self.q.size, 4.0, dtype=float, device=DEVICE)
                contact.add_energy_gradient(self.q, energy, gradient)
                contact.add_diagonal(diagonal, self.q)
                np.testing.assert_array_equal(energy.numpy(), [2])
                np.testing.assert_array_equal(gradient.numpy(), np.tile([1, 2, 3], (self.q.size, 1)))
                np.testing.assert_array_equal(diagonal.numpy(), 4)


if __name__ == "__main__":
    unittest.main()
