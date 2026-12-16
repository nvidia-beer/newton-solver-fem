# SPDX-License-Identifier: Apache-2.0
"""Optimized solves retain the physical system and reuse only compatible scratch."""

import os
import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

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


if __name__ == "__main__":
    unittest.main()
