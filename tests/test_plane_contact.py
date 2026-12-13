# SPDX-License-Identifier: Apache-2.0
"""The shared floor has a conservative gradient and an implicit classic response."""

import os
import unittest

import newton
import numpy as np
import warp as wp

from newton_solver_fem import PlaneContact, SolverFEM

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")


class TestPlaneContact(unittest.TestCase):
    def model(self):
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        for point in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0.2, 0.2, 0.1)):
            builder.add_particle(pos=point, vel=(0, 0, 0), mass=0.1)
        return builder.finalize(device=DEVICE)

    def contact(self, model):
        return PlaneContact(model.particle_q, np.array([[0, 1, 2]], dtype=np.int32), stiffness=12.0)

    def test_area_lumping_and_energy_gradient_match_tape(self):
        model = self.model()
        contact = self.contact(model)
        np.testing.assert_allclose(contact.areas.numpy(), [1 / 6, 1 / 6, 1 / 6, 0], atol=1e-8)
        np.testing.assert_allclose(contact.stiffness.numpy(), [2, 2, 2, 0])
        values = model.particle_q.numpy().copy()
        values[:, 2] = [-0.02, 0.03, -0.01, -0.5]
        q = wp.array(values, dtype=wp.vec3, device=DEVICE, requires_grad=True)
        energy = wp.zeros(1, dtype=wp.float64, device=DEVICE, requires_grad=True)
        with wp.Tape() as tape:
            contact.add_energy(q, energy)
        tape.backward(loss=energy)
        manual_energy = wp.zeros(1, dtype=wp.float64, device=DEVICE)
        gradient = wp.zeros(4, dtype=wp.vec3, device=DEVICE)
        contact.add_energy_gradient(q, manual_energy, gradient)
        self.assertAlmostEqual(float(energy.numpy()[0]), 0.0005, delta=1e-10)
        np.testing.assert_allclose(energy.numpy(), manual_energy.numpy())
        np.testing.assert_allclose(gradient.numpy(), tape.gradients[q].numpy(), atol=1e-9)
        np.testing.assert_allclose(gradient.numpy()[:, 2], [-0.04, 0.0, -0.02, 0.0], atol=1e-8)
        diagonal = wp.ones(4, dtype=float, device=DEVICE)
        contact.add_diagonal(diagonal, q)
        np.testing.assert_array_equal(diagonal.numpy(), [3, 1, 3, 1])

    def test_active_matrix_replaces_prior_contact_and_implicit_motion_matches_dense(self):
        model = self.model()
        contact = self.contact(model)
        dt = 0.1
        solver = SolverFEM(
            model,
            dt=dt,
            solver_type="cg",
            preconditioner_type="block_diag",
            self_contact_ke=0,
            linear_solver_maxiter=20,
            linear_solver_tolerance=1e-6,
        )
        current, following = model.state(), model.state()
        q = current.particle_q.numpy().copy()
        q[:, 2] = [-0.02, 0.03, 0.01, 0.1]
        velocity = np.tile([0.3, -0.2, -0.03], (4, 1)).astype(np.float32)
        current.particle_q.assign(q)
        current.particle_qd.assign(velocity)
        original = solver.A_bsr.values.numpy().copy()
        contact.reset_matrix()
        contact.add_matrix(solver, current.particle_q, dt)
        once = solver.A_bsr.values.numpy().copy()
        contact.add_matrix(solver, current.particle_q, dt)
        np.testing.assert_array_equal(solver.A_bsr.values.numpy(), once)
        forces = wp.zeros(4, dtype=wp.vec3, device=DEVICE)
        contact.add_forces(current.particle_q, current.particle_qd, forces, dt)
        solver.step(current, following, None, None, dt, external_forces=forces)
        expected = velocity.copy()
        expected[0, 2] = (0.1 * velocity[0, 2] - dt * 2.0 * q[0, 2]) / (0.1 + dt * dt * 2.0)
        np.testing.assert_allclose(following.particle_qd.numpy(), expected, atol=2e-6)
        np.testing.assert_allclose(following.particle_q.numpy(), q + dt * expected, atol=2e-7)
        q[:, 2] = 0.1
        current.particle_q.assign(q)
        contact.add_matrix(solver, current.particle_q, dt)
        np.testing.assert_allclose(solver.A_bsr.values.numpy(), original, atol=1e-8)

    def test_invalid_surface_or_penalty_is_rejected(self):
        model = self.model()
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            PlaneContact(model.particle_q, [[0, 1, 2]], stiffness=-1)
        with self.assertRaisesRegex(ValueError, "distinct"):
            PlaneContact(model.particle_q, [[0, 1, 2], [2, 1, 0]])
        with self.assertRaisesRegex(ValueError, "valid boundary"):
            PlaneContact(model.particle_q, [[0, 1, 4]])


if __name__ == "__main__":
    unittest.main()
