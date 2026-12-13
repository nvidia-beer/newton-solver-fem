# SPDX-License-Identifier: Apache-2.0
"""Free-body CG uses the same physical matrix through its packed CUDA product."""

import os
import unittest
from unittest.mock import patch

import newton
import numpy as np
import warp as wp
from test_fixed_particles import dense
from warp.optim.linear import aslinearoperator

from newton_solver_fem import SolverFEM
from newton_solver_fem._src.solvers.fem import solver as solver_module


class TestAllFreePackedSolver(unittest.TestCase):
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

    def test_free_solve_matches_dense_without_compact_storage(self):
        model, solver, current, following, loads = self.fixture()
        current.particle_qd.assign(np.linspace(-0.02, 0.03, 12).reshape(4, 3))
        solver.refresh_tangent(current.particle_q)
        before = dense(solver.A_bsr).copy()
        with patch.object(
            solver_module, "packed_aslinearoperator", wraps=solver_module.packed_aslinearoperator
        ) as wrap:
            solver.step(current, following, None, None, 0.002, external_forces=loads)
            self.assertEqual(wrap.call_count, int(model.device.is_cuda))
            self.check_solution(solver, current, following)
            workspace = solver._lin_solver
            solver.step(current, following, None, None, 0.002, external_forces=loads)
            self.assertIs(solver._lin_solver, workspace)
            self.assertEqual(wrap.call_count, int(model.device.is_cuda))
        self.assertIsNone(solver._fixed_particles)
        self.assertFalse(solver._lin_solver.compact_solve)
        self.assertEqual(solver.linear_solver_maxiter, 80)
        self.assertEqual(solver.linear_solver_tolerance, 1e-6)
        np.testing.assert_array_equal(dense(solver.A_bsr), before)

    def test_gradient_storage_does_not_use_full_matrix_packed_dispatch(self):
        _, solver, current, following, loads = self.fixture(requires_grad=True)
        with patch.object(
            solver_module, "packed_aslinearoperator", wraps=solver_module.packed_aslinearoperator
        ) as wrap:
            solver.step(current, following, None, None, 0.002, external_forces=loads)
            wrap.assert_not_called()
        self.check_solution(solver, current, following)

    def test_captured_live_tangent_matches_native_and_dense(self):
        model, packed, current, following, loads = self.fixture()
        if not model.device.is_cuda:
            self.skipTest("Requires CUDA graph replay")
        _, native, native_current, native_following, native_loads = self.fixture()
        packed.refresh_tangent(current.particle_q)
        native.refresh_tangent(native_current.particle_q)
        packed.step(current, following, None, None, 0.002, external_forces=loads)
        with patch.object(solver_module, "packed_aslinearoperator", side_effect=aslinearoperator):
            native.step(native_current, native_following, None, None, 0.002, external_forces=native_loads)
        with wp.ScopedCapture(device=model.device) as packed_capture:
            packed.refresh_tangent(current.particle_q)
            packed.step(current, following, None, None, 0.002, external_forces=loads)
        with wp.ScopedCapture(device=model.device) as native_capture:
            native.refresh_tangent(native_current.particle_q)
            native.step(native_current, native_following, None, None, 0.002, external_forces=native_loads)
        rest = model.particle_q.numpy()
        for scale in (1.0, -0.5, 2.0):
            q = rest.copy()
            q[2] += scale * np.array((0.002, -0.001, 0.001), dtype=np.float32)
            velocity = scale * np.linspace(-0.02, 0.03, 12).reshape(4, 3)
            force = scale * np.linspace(-0.03, 0.04, 12).reshape(4, 3)
            for state in (current, native_current):
                state.particle_q.assign(q)
                state.particle_qd.assign(velocity)
            for load in (loads, native_loads):
                load.assign(force)
            packed.velocity_increment.zero_()
            native.velocity_increment.zero_()
            wp.capture_launch(packed_capture.graph)
            wp.capture_launch(native_capture.graph)
            self.check_solution(packed, current, following)
            self.check_solution(native, native_current, native_following)
            np.testing.assert_array_equal(dense(packed.A_bsr), dense(native.A_bsr))
            np.testing.assert_allclose(following.particle_q.numpy(), native_following.particle_q.numpy(), atol=2e-8)
            np.testing.assert_allclose(following.particle_qd.numpy(), native_following.particle_qd.numpy(), atol=3e-7)


if __name__ == "__main__":
    unittest.main()
