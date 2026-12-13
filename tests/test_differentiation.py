# SPDX-License-Identifier: Apache-2.0
"""Displacement solves preserve timestep factors and checked adjoint units."""

import unittest
from unittest.mock import patch

import newton
import numpy as np
import warp as wp
from test_solver import DEVICE, make_solver
from warp.optim.linear import cg

from newton_solver_fem._src.solvers.fem import differentiation
from newton_solver_fem._src.solvers.fem.differentiation import record_residual


@wp.kernel
def state_loss(q: wp.array[wp.vec3], v: wp.array[wp.vec3], loss: wp.array[float]):
    loss[0] = wp.dot(q[0], wp.vec3(0.3, -0.7, 1.1)) + wp.dot(v[0], wp.vec3(-0.4, 0.2, 0.9))


class TestDisplacementDifferentiation(unittest.TestCase):
    def test_force_and_state_derivatives_keep_their_timestep_factors(self):
        mass = 2.0
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_particle(pos=(0.0, 0.0, 1.0), vel=(0.1, -0.2, 0.3), mass=mass)
        model = builder.finalize(device=DEVICE)
        q_weight = np.array((0.3, -0.7, 1.1))
        v_weight = np.array((-0.4, 0.2, 0.9))
        load = np.array(((2.0, -3.0, 5.0),), dtype=np.float32)
        for dt in (0.002, 0.00001):
            with self.subTest(dt=dt):
                solver = make_solver(model, dt=dt)
                initial, final = [model.state(requires_grad=True) for _ in range(2)]
                external = wp.array(load, dtype=wp.vec3, device=DEVICE, requires_grad=True)
                loss = wp.zeros(1, dtype=float, device=DEVICE, requires_grad=True)
                with wp.Tape() as tape:
                    solver.step(initial, final, None, None, dt, external_forces=external)
                    wp.launch(
                        state_loss, 1, inputs=[final.particle_q, final.particle_qd], outputs=[loss], device=DEVICE
                    )
                tape.backward(loss)
                np.testing.assert_allclose(solver.displacement_increment.numpy(), dt**2 * load / mass, rtol=2e-6)
                np.testing.assert_allclose(solver.velocity_increment.numpy(), dt * load / mass, rtol=2e-6)
                np.testing.assert_allclose(initial.particle_q.grad.numpy()[0], q_weight, rtol=2e-6)
                np.testing.assert_allclose(initial.particle_qd.grad.numpy()[0], dt * q_weight + v_weight, rtol=2e-6)
                np.testing.assert_allclose(
                    external.grad.numpy()[0], (dt**2 * q_weight + dt * v_weight) / mass, rtol=2e-6
                )

    def test_absolute_residual_budget_is_invariant_under_displacement_units(self):
        # A residual twice the original 1e-10 absolute budget must still fail,
        # even when a small timestep makes its displacement value much smaller.
        dt = 0.00001
        for kind, factor in ((0, 1.0 / dt), (1, dt)):
            with self.subTest(transpose=bool(kind)):
                residual = 2.0e-10 / factor
                norms = wp.array((residual**2, 0.0), dtype=wp.float64, device=DEVICE)
                stats = wp.zeros(4, dtype=wp.float64, device=DEVICE)
                wp.launch(record_residual, 1, inputs=[norms, factor, kind, stats], device=DEVICE)
                self.assertAlmostEqual(stats.numpy()[kind + 2], 2.0, delta=1e-6)

    def test_recorded_solves_ask_warp_for_the_graph_by_its_current_keyword(self):
        # Warp 1.20 renamed use_cuda_graph to use_graph; the old name warns and leaves with Warp 1.24. The
        # value stays: the conditional graph on CUDA, none on the CPU, where True would capture one as well.
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_particle(pos=(0.0, 0.0, 1.0), vel=(0.1, -0.2, 0.3), mass=2.0)
        model = builder.finalize(device=DEVICE)
        solver = make_solver(model, dt=0.002)
        initial, final = [model.state(requires_grad=True) for _ in range(2)]
        requests = []

        def observed(*arguments, **request):
            requests.append(request)
            return cg(*arguments, **request)

        with patch.object(differentiation, "cg", side_effect=observed), wp.Tape():
            solver.step(initial, final, None, None, 0.002)
        # One functor for the recorded matrix and one for its transpose.
        self.assertEqual(len(requests), 2)
        expected = wp.get_device(DEVICE).is_cuda and wp.is_conditional_graph_supported()
        for request in requests:
            self.assertNotIn("use_cuda_graph", request)
            self.assertIs(request["use_graph"], expected)
            self.assertEqual(request["check_every"], 0)


if __name__ == "__main__":
    unittest.main()
