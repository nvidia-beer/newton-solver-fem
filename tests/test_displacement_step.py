# SPDX-License-Identifier: Apache-2.0
"""Displacement corrections preserve the original velocity equation and warm starts."""

import os
import unittest

import numpy as np
import warp as wp
from test_solver_timestep import dense

from newton_solver_fem import FEMBuilder, SolverFEM


class TestDisplacementStep(unittest.TestCase):
    device = os.environ.get("NEWTON_TEST_DEVICE", "cpu")

    def fixture(self, dt, *, mixed=True, maxiter=80):
        builder = FEMBuilder(gravity=(0.0, 0.0, 0.0))
        corners = np.array(((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)))
        for point in 0.1 * corners:
            builder.add_particle(pos=wp.vec3(*point), vel=wp.vec3(0.0), mass=0.001)
        builder.add_tetrahedron(0, 1, 3, 4, k_mu=500, k_lambda=1000, k_damp=0.03)
        if mixed:
            builder.add_soft_hex_mesh(np.arange(8).reshape(1, 8), k_mu=500, k_lambda=1000, k_damp=0.02)
            builder.add_spring(2, 6, ke=40, kd=0.2, control=0)
        model = builder.finalize(device=self.device)
        solver = SolverFEM(
            model,
            dt=dt,
            solver_type="cg",
            preconditioner_type="block_diag",
            linear_solver_maxiter=maxiter,
            linear_solver_tolerance=1e-6,
            self_contact_ke=0,
            min_stretch=-1,
            fixed_particle_indices=(0, 1),
        )
        current, following = model.state(), model.state()
        q = model.particle_q.numpy()
        q[4] += (0.002, -0.001, 0.003)
        q[6] += (-0.001, 0.002, -0.002)
        velocity = np.linspace(-0.025, 0.035, 24, dtype=np.float32).reshape(8, 3)
        velocity[:2] = 0
        current.particle_q.assign(q)
        current.particle_qd.assign(velocity)
        solver.refresh_tangent(current.particle_q)
        force = np.linspace(-0.013, 0.027, 24, dtype=np.float32).reshape(8, 3)
        external = wp.array(force, dtype=wp.vec3, device=self.device)
        return model, solver, current, following, external

    def velocity_equation(self, model, solver, current, external, dt):
        """Build the pre-refactor A*dv=b equation independently on the host."""
        matrix = dense(solver.A_bsr)
        force = external.numpy().astype(np.float64)
        force += solver.eval_tetrahedral_forces(model, model.control(), current).numpy()
        force += solver.eval_hexahedral_forces(model, model.control(), current).numpy()
        force += solver.eval_spring_forces(model, current).numpy()
        damping = np.zeros_like(matrix)
        springs = model.spring_indices.numpy().reshape(-1, 2)
        for (a, b), coefficient in zip(springs, model.spring_damping.numpy(), strict=True):
            for i, j, sign in ((a, a, 1), (b, b, 1), (a, b, -1), (b, a, -1)):
                damping[3 * i : 3 * i + 3, 3 * j : 3 * j + 3] += sign * coefficient * np.eye(3)
        mass = np.diag(np.repeat(model.particle_mass.numpy(), 3))
        stiffness_dt2 = matrix - mass - dt * damping
        rhs = dt * force.ravel() - stiffness_dt2 @ current.particle_qd.numpy().ravel()
        rhs[:6] = 0
        return matrix, rhs

    def test_displacement_matches_dense_velocity_equation_across_timesteps(self):
        for dt in (0.0005, 0.002, 0.008):
            with self.subTest(dt=dt):
                model, solver, current, following, external = self.fixture(dt)
                matrix, rhs = self.velocity_equation(model, solver, current, external, dt)
                expected_dv = np.zeros(24)
                expected_dv[6:] = np.linalg.solve(matrix[6:, 6:], rhs[6:])
                expected_dv = expected_dv.reshape(8, 3)
                q, velocity = current.particle_q.numpy(), current.particle_qd.numpy()
                solver.step(current, following, None, None, dt, external_forces=external)
                np.testing.assert_allclose(solver.velocity_increment.numpy(), expected_dv, rtol=3e-5, atol=3e-7)
                np.testing.assert_allclose(
                    solver.displacement_increment.numpy(), dt * expected_dv, rtol=3e-5, atol=dt * 3e-7
                )
                np.testing.assert_allclose(
                    following.particle_q.numpy(), q + dt * (velocity + expected_dv), rtol=2e-6, atol=2e-8
                )
                np.testing.assert_allclose(following.particle_qd.numpy(), velocity + expected_dv, rtol=3e-5, atol=3e-7)
                # Public impulse telemetry retains its velocity-equation units.
                np.testing.assert_allclose(current.particle_f.numpy().ravel(), rhs, rtol=3e-5, atol=2e-9)
                np.testing.assert_array_equal(solver.displacement_increment.numpy()[:2], np.zeros((2, 3)))
                np.testing.assert_array_equal(following.particle_q.numpy()[:2], model.particle_q.numpy()[:2])
                np.testing.assert_array_equal(following.particle_qd.numpy()[:2], np.zeros((2, 3)))

    def test_one_iteration_retains_velocity_warm_start(self):
        dt = 0.003
        model, solver, current, following, external = self.fixture(dt, maxiter=1)
        matrix, rhs = self.velocity_equation(model, solver, current, external, dt)
        reduced = matrix[6:, 6:]
        warm = np.linspace(-0.011, 0.019, 24, dtype=np.float32).reshape(8, 3)
        # Even caller-provided guesses must obey stationary supports after
        # projection, including the compact CUDA gather/scatter path.
        warm[:2] = 0.7
        solver.velocity_increment.assign(warm)
        # Deliberately stale displacement telemetry must not replace the public
        # velocity warm start used by example capture and snapshot helpers.
        solver.displacement_increment.fill_(wp.vec3(5.0))
        residual = rhs[6:] - reduced @ warm.ravel()[6:]
        direction = np.concatenate(
            [np.linalg.solve(reduced[i : i + 3, i : i + 3], residual[i : i + 3]) for i in range(0, 18, 3)]
        )
        alpha = residual @ direction / (direction @ reduced @ direction)
        expected = warm.ravel()[6:] + alpha * direction
        solver.step(current, following, None, None, dt, external_forces=external)
        np.testing.assert_allclose(solver.velocity_increment.numpy().ravel()[6:], expected, rtol=3e-5, atol=3e-7)
        np.testing.assert_allclose(
            solver.displacement_increment.numpy().ravel()[6:], dt * expected, rtol=3e-5, atol=dt * 3e-7
        )
        np.testing.assert_array_equal(solver.displacement_increment.numpy()[:2], np.zeros((2, 3)))
        np.testing.assert_array_equal(solver.velocity_increment.numpy()[:2], np.zeros((2, 3)))

    def particle_fixture(self):
        dt, mass = 1.0 / 240.0, 1e-25
        builder = FEMBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_particle(pos=(0.0, 0.0, 1.0), vel=(0.1, -0.2, 0.3), mass=mass)
        model = builder.finalize(device=self.device)
        solver = SolverFEM(model, dt=dt, solver_type="cg", preconditioner_type="block_diag", self_contact_ke=0)
        return model, solver, dt, mass

    def test_tiny_mass_displacement_and_zero_rhs(self):
        model, solver, dt, mass = self.particle_fixture()
        current, following = model.state(), model.state()
        acceleration = np.array(((0.3, -0.7, -9.81),), dtype=np.float32)
        external = wp.array(mass * acceleration, dtype=wp.vec3, device=self.device)
        for scale in (1.0, -0.5, 0.0):
            with self.subTest(scale=scale):
                external.assign(scale * mass * acceleration)
                solver.step(current, following, None, None, dt, external_forces=external)
                np.testing.assert_allclose(
                    solver.displacement_increment.numpy(), scale * dt**2 * acceleration, rtol=2e-6, atol=0
                )
                np.testing.assert_allclose(
                    solver.velocity_increment.numpy(), scale * dt * acceleration, rtol=2e-6, atol=0
                )
                np.testing.assert_allclose(
                    following.particle_qd.numpy(), current.particle_qd.numpy() + scale * dt * acceleration, atol=1e-7
                )

    def test_reset_and_timestep_refresh_clear_both_increments(self):
        dt = 0.002
        model, solver, current, following, external = self.fixture(dt)
        before = current.particle_q.numpy().copy()
        for operation in (lambda: solver.reset(current), lambda: solver.refresh_tangent(current.particle_q, dt / 2)):
            solver.step(current, following, None, None, dt, external_forces=external)
            self.assertGreater(np.linalg.norm(solver.displacement_increment.numpy()), 0)
            operation()
            np.testing.assert_array_equal(solver.velocity_increment.numpy(), np.zeros((model.particle_count, 3)))
            np.testing.assert_array_equal(solver.displacement_increment.numpy(), np.zeros((model.particle_count, 3)))
            np.testing.assert_array_equal(current.particle_q.numpy(), before)

    def test_capture_replays_live_displacement_and_velocity_increments(self):
        if not wp.get_device(self.device).is_cuda:
            self.skipTest("Requires CUDA graph capture")
        model, solver, dt, mass = self.particle_fixture()
        current, following = model.state(), model.state()
        external = wp.zeros(1, dtype=wp.vec3, device=self.device)
        solver.step(current, following, None, None, dt, external_forces=external)
        pointers = solver.velocity_increment.ptr, solver.displacement_increment.ptr
        with wp.ScopedCapture(device=self.device) as capture:
            solver.step(current, following, None, None, dt, external_forces=external)
        for scale in (1.0, -2.0, 0.0):
            acceleration = scale * np.array(((0.3, -0.7, -9.81),), dtype=np.float32)
            external.assign(mass * acceleration)
            solver.velocity_increment.fill_(wp.vec3(0.5))
            wp.capture_launch(capture.graph)
            np.testing.assert_allclose(solver.velocity_increment.numpy(), dt * acceleration, rtol=2e-5, atol=1e-7)
            np.testing.assert_allclose(
                solver.displacement_increment.numpy(), dt**2 * acceleration, rtol=2e-5, atol=dt * 1e-7
            )
            self.assertEqual(pointers, (solver.velocity_increment.ptr, solver.displacement_increment.ptr))


if __name__ == "__main__":
    unittest.main()
