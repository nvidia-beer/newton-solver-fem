# SPDX-License-Identifier: Apache-2.0
"""The legacy solver switch leaves CPU convergence checks unchanged."""

import os
import unittest
from contextlib import contextmanager
from unittest.mock import patch

import newton

from newton_solver_fem import SolverFEM
from newton_solver_fem._src.solvers.fem import solver as solver_module


class Observed(list):
    """The public result of the last solve; ``request`` holds the public keywords its functor was made with."""

    request = None


@contextmanager
def observe_result(solver_type):
    """Retain the public Warp solver result without synchronizing the solve."""
    factory = getattr(solver_module, solver_type)
    result = Observed()

    def make_solver(*args, **request):
        solve = factory(*args, **request)

        def run(*args, **kwargs):
            result[:] = solve(*args, **kwargs)
            result.request = request
            return tuple(result)

        return run

    with patch.object(solver_module, solver_type, side_effect=make_solver):
        yield result


class TestLinearSolveOptions(unittest.TestCase):
    device = os.environ.get("NEWTON_TEST_DEVICE", "cpu")
    dt = 0.002

    def model(self, *, device=None, elastic=False):
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        for point in ((0, 0, 0), (0.1, 0, 0), (0, 0.1, 0), (0, 0, 0.1)):
            builder.add_particle(pos=point, vel=(0, 0, 0), mass=0.001)
        if elastic:
            builder.add_tetrahedron(0, 1, 2, 3, k_mu=5000, k_lambda=10000, k_damp=0)
        return builder.finalize(device=device or self.device)

    def solver(self, model, **kwargs):
        options = dict(
            dt=self.dt,
            fixed_particle_indices=(0, 1),
            self_contact_ke=0,
            preconditioner_type="block_diag",
            solver_type="cg",
            linear_solver_maxiter=80,
            linear_solver_tolerance=1e-5,
        )
        options.update(kwargs)
        return SolverFEM(model, **options)

    def test_flag_preserves_eager_steps_and_host_checks(self):
        model = self.model(device="cpu")
        self.assertTrue(self.solver(model).linear_solver_use_cuda_graph)
        for enabled in (False, True):
            solver = self.solver(model, linear_solver_use_cuda_graph=enabled)
            self.assertIs(solver.linear_solver_use_cuda_graph, enabled)
            current, following = model.state(), model.state()
            with observe_result("cg") as result:
                solver.step(current, following, None, None, self.dt)
                self.assertIs(result.request["use_graph"], False)
                self.assertEqual(result.request["check_every"], 0)
                self.assertEqual(int(result[0].numpy()[0]), 0)
                initial_request = result.request
                solver.linear_solver_check_every = 1
                solver.step(current, following, None, None, self.dt)
                self.assertIsNot(result.request, initial_request)
                self.assertIs(result.request["use_graph"], False)
                self.assertEqual(result.request["check_every"], 1)
                self.assertEqual(result[0], 0)
            self.assertEqual(solver.last_cg_iters, 0)


if __name__ == "__main__":
    unittest.main()
