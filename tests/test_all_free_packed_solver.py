# SPDX-License-Identifier: Apache-2.0
"""Free-body CG agrees with the dense physical system as the tangent changes."""

import os
import unittest

import newton
import numpy as np
import warp as wp
from test_fixed_particles import dense

from newton_solver_fem import SolverFEM


class TestAllFreeSolver(unittest.TestCase):
    def fixture(self, *, requires_grad=False, fixed=()):
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        for point in ((0, 0, 0), (0.125, 0, 0), (0, 0.125, 0), (0, 0, 0.125)):
            builder.add_particle(pos=point, vel=(0, 0, 0), mass=0.001)
        builder.add_tetrahedron(0, 1, 2, 3, k_mu=5000, k_lambda=10000, k_damp=0)
        model = builder.finalize(device=os.environ.get("NEWTON_TEST_DEVICE", "cpu"), requires_grad=requires_grad)
        solver = SolverFEM(
            model,
            dt=0.002,
            fixed_particle_indices=fixed,
            solver_type="cg",
            preconditioner_type="block_diag",
            linear_solver_maxiter=80,
            linear_solver_tolerance=1e-6,
            self_contact_ke=0,
            min_stretch=-1,
            max_stretch=-1,
        )
        current, following = model.state(), model.state()
        loads = wp.array(np.linspace(-0.03, 0.04, 12).reshape(4, 3), dtype=wp.vec3, device=model.device)
        return model, solver, current, following, loads

    def check_solution(self, solver, current, following):
        matrix = dense(solver.A_bsr).astype(np.float64)
        rhs = current.particle_f.numpy().ravel().astype(np.float64)
        increment = solver.velocity_increment.numpy().ravel().astype(np.float64)
        self.assertLess(np.linalg.norm(matrix @ increment - rhs), 4e-6 * np.linalg.norm(rhs))
        np.testing.assert_allclose(increment, np.linalg.solve(matrix, rhs), rtol=2e-5, atol=2e-7)
        q, v = current.particle_q.numpy(), current.particle_qd.numpy()
        np.testing.assert_allclose(following.particle_q.numpy(), q + 0.002 * (v + increment.reshape(4, 3)), atol=2e-8)
        np.testing.assert_allclose(following.particle_qd.numpy(), v + increment.reshape(4, 3), atol=2e-7)

    def test_free_solve_matches_dense_and_reuses_workspace(self):
        _, solver, current, following, loads = self.fixture()
        current.particle_qd.assign(np.linspace(-0.02, 0.03, 12).reshape(4, 3))
        solver.refresh_tangent(current.particle_q)
        before = dense(solver.A_bsr).copy()
        solver.step(current, following, None, None, 0.002, external_forces=loads)
        self.check_solution(solver, current, following)
        workspace = solver._lin_solver
        solver.step(current, following, None, None, 0.002, external_forces=loads)
        self.assertIs(solver._lin_solver, workspace)
        self.assertIsNone(solver._fixed_particles)
        self.assertEqual(solver.linear_solver_maxiter, 80)
        self.assertEqual(solver.linear_solver_tolerance, 1e-6)
        np.testing.assert_array_equal(dense(solver.A_bsr), before)

    def test_gradient_storage_preserves_the_dense_solution(self):
        _, solver, current, following, loads = self.fixture(requires_grad=True)
        solver.step(current, following, None, None, 0.002, external_forces=loads)
        self.check_solution(solver, current, following)

    def test_live_tangent_matches_dense(self):
        model, solver, current, following, loads = self.fixture()
        rest = model.particle_q.numpy()
        for scale in (1.0, -0.5, 2.0):
            q = rest.copy()
            q[2] += scale * np.array((0.002, -0.001, 0.001), dtype=np.float32)
            velocity = scale * np.linspace(-0.02, 0.03, 12).reshape(4, 3)
            force = scale * np.linspace(-0.03, 0.04, 12).reshape(4, 3)
            current.particle_q.assign(q)
            current.particle_qd.assign(velocity)
            loads.assign(force)
            solver.velocity_increment.zero_()
            solver.refresh_tangent(current.particle_q)
            solver.step(current, following, None, None, 0.002, external_forces=loads)
            self.check_solution(solver, current, following)


if __name__ == "__main__":
    unittest.main()
