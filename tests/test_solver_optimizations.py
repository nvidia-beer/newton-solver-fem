# SPDX-License-Identifier: Apache-2.0
"""Optimized solves retain the physical system and reuse only compatible scratch."""

import os
import unittest
from unittest.mock import patch

import numpy as np
import warp as wp
from test_fixed_particles import dense

from newton_solver_fem import SolverFEM


class SolverOptimizationTests(unittest.TestCase):
    def fixture(self):
        import newton

        device = os.environ.get("NEWTON_TEST_DEVICE", "cpu")
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        for point in ((0, 0, 0), (0.125, 0, 0), (0, 0.125, 0), (0, 0, 0.125)):
            builder.add_particle(pos=point, vel=(0, 0, 0), mass=0.001)
        builder.add_tetrahedron(0, 1, 2, 3, k_mu=5000, k_lambda=10000, k_damp=0)
        model = builder.finalize(device=device)
        solver = SolverFEM(
            model,
            dt=0.002,
            fixed_particle_indices=(0, 1),
            self_contact_ke=0,
            solver_type="cg",
            preconditioner_type="block_diag",
            linear_solver_maxiter=80,
            linear_solver_tolerance=1e-5,
        )
        return model, solver

    def test_revisited_tolerances_reuse_scratch_and_explicit_invalidation_discards_it(self):
        model, solver = self.fixture()
        current, following = model.state(), model.state()
        loads = wp.array(np.arange(12).reshape(4, 3) * 0.001, dtype=wp.vec3, device=model.device)
        with patch.object(solver, "_make_linear_solver", wraps=solver._make_linear_solver) as construct:
            seen = {}
            for tolerance in (1e-4, 1e-5, 1e-4, 1e-5):
                solver.linear_solver_tolerance = tolerance
                solver.step(current, following, None, None, 0.002, external_forces=loads)
                if tolerance in seen:
                    self.assertIs(solver._lin_solver, seen[tolerance])
                seen[tolerance] = solver._lin_solver
            self.assertEqual(construct.call_count, 2)
            solver._lin_solver = None
            solver.step(current, following, None, None, 0.002, external_forces=loads)
            self.assertEqual(construct.call_count, 3)
            self.assertIsNot(solver._lin_solver, seen[1e-5])
        for tolerance in np.geomspace(1e-3, 1e-5, 12):
            solver.linear_solver_tolerance = float(tolerance)
            solver.step(current, following, None, None, 0.002, external_forces=loads)
        self.assertLessEqual(len(solver._linear_workspaces), 8)

    def test_captured_compact_fsai_step_uses_refreshed_tangent_and_live_loads(self):
        model, solver = self.fixture()
        if not model.device.is_cuda or not wp.is_conditional_graph_supported():
            self.skipTest("Requires conditional CUDA graphs")
        solver.linear_solver_chebyshev_degree = 4
        current, following = model.state(), model.state()
        loads = wp.zeros(4, dtype=wp.vec3, device=model.device)
        solver.refresh_tangent(current.particle_q)
        solver.step(current, following, None, None, 0.002, external_forces=loads)
        self.assertIsNotNone(solver._fsai)
        with wp.ScopedCapture(device=model.device) as capture:
            solver.step(current, following, None, None, 0.002, external_forces=loads)
        rest = model.particle_q.numpy()
        for scale in (1.0, -0.5, 2.0):
            q = rest.copy()
            q[2] += scale * np.array((0.002, -0.001, 0.001), dtype=np.float32)
            current.particle_q.assign(q)
            loads.assign(scale * np.linspace(-0.03, 0.04, 12, dtype=np.float32).reshape(4, 3))
            solver.refresh_tangent(current.particle_q)
            wp.capture_launch(capture.graph)
            matrix = dense(solver.A_bsr)[6:, 6:]
            rhs = current.particle_f.numpy().ravel()[6:]
            actual = solver.velocity_increment.numpy().ravel()[6:]
            self.assertLess(np.linalg.norm(matrix @ actual - rhs), 1.1e-5 * np.linalg.norm(rhs))
            np.testing.assert_array_equal(following.particle_q.numpy()[:2], rest[:2])

    def test_compact_polynomial_and_fsai_solves_match_reduced_dense_physics(self):
        model, solver = self.fixture()
        if not model.device.is_cuda or not wp.is_conditional_graph_supported():
            self.skipTest("Compact and polynomial solve dispatch requires conditional CUDA graphs")
        current, following = model.state(), model.state()
        force = np.linspace(-0.03, 0.04, 12, dtype=np.float32).reshape(4, 3)
        loads = wp.array(force, dtype=wp.vec3, device=model.device)
        elastic = solver.eval_tetrahedral_forces(model, model.control(), current).numpy().copy()
        matrix = dense(solver.A_bsr)
        rhs = 0.002 * (force + elastic).ravel()[6:]
        expected = np.linalg.solve(matrix[6:, 6:], rhs)
        for compact, degree in ((False, 0), (False, 4), (True, 0), (True, 4)):
            with self.subTest(compact=compact, degree=degree):
                solver.linear_solver_compact = compact
                solver.linear_solver_chebyshev_degree = degree
                solver.velocity_increment.zero_()
                solver.step(current, following, None, None, 0.002, external_forces=loads)
                actual = solver.velocity_increment.numpy().ravel()
                np.testing.assert_allclose(actual[6:], expected, rtol=5e-5, atol=1e-7)
                self.assertLess(np.linalg.norm(matrix[6:, 6:] @ actual[6:] - rhs), 1.1e-5 * np.linalg.norm(rhs))
                np.testing.assert_array_equal(actual[:6], 0)
                np.testing.assert_array_equal(dense(solver.A_bsr), matrix)
                self.assertEqual(solver._lin_solver.compact_solve, compact)


if __name__ == "__main__":
    unittest.main()
