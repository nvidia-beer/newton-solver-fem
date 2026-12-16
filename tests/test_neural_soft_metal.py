# SPDX-License-Identifier: Apache-2.0
"""Check the optional Apple GPU backend against CPU inference and the live cut workflow."""

import importlib.util
import sys
import unittest
from unittest import mock

import numpy as np
import warp as wp
from test_cut_example_neural import FLOOR_CUBE, _cube_example, _grab_from_above, _vertical_blade
from test_neural_soft_network import assign, buffers, grid_episode, outputs, reference, with_entry

from newton_solver_fem._src.solvers.neural_soft_optimizer import solver as solver_module
from newton_solver_fem._src.solvers.neural_soft_optimizer.inference.network import ReferenceNetwork
from newton_solver_fem._src.solvers.neural_soft_optimizer.weights import MIN_LOG_SCALE, load_weights
from newton_solver_fem.examples import example_soft_baymax_neural as baymax


class TestMetalSelection(unittest.TestCase):
    def test_auto_stays_on_the_cpu_and_metal_is_rejected_on_unsupported_hosts(self):
        weights = reference.random_weights(np.random.default_rng(8), 96, 1)
        device = wp.get_device("cpu")
        with mock.patch.object(solver_module.sys, "platform", "linux"):
            self.assertIs(solver_module._network_class(device, weights), ReferenceNetwork)
            with self.assertRaisesRegex(ValueError, "Apple Silicon macOS"):
                solver_module._network_class(device, weights, "metal")

    def test_explicit_gpu_physics_rejects_incompatible_modes(self):
        for options in (("--no-self-collision",), ("--network", "float32")):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "--metal-physics requires"):
                with _cube_example("--device", "cpu", "--metal-physics", *options):
                    self.fail("An unsupported GPU step must not fall back silently.")


@unittest.skipUnless(
    sys.platform == "darwin" and importlib.util.find_spec("mlx") is not None,
    "Install the metal extra on Apple Silicon to run Metal tests.",
)
class TestMetalNetwork(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mlx.core as mx

        if not mx.metal.is_available():
            raise unittest.SkipTest("No Metal GPU is available.")
        from newton_solver_fem._src.solvers.neural_soft_optimizer.inference.metal_network import MetalNetwork

        cls.network_class = MetalNetwork
        cls.weights = load_weights(baymax.WEIGHTS)

    def run_network(self, network, episode, arrays):
        assign(arrays, episode)
        network.evaluate()
        return outputs(arrays)

    def test_the_baymax_weights_match_cpu_inference_on_small_and_large_graphs(self):
        rng = np.random.default_rng(18)
        for cells in ((3, 2, 1), (20, 20, 20)):
            with self.subTest(cells=cells):
                episode = grid_episode(rng, cells, fixed_count=3)
                inputs = episode.edges, episode.fixed
                arrays = buffers(len(episode.fixed), "cpu")
                cpu = ReferenceNetwork(self.weights, *inputs, device="cpu")
                gpu = self.network_class(self.weights, *inputs, device="cpu")
                cpu.bind(**arrays)
                gpu.bind(**arrays)
                # The large graph takes the custom two-pass reduction path.
                # Changing input on the same buffers checks that nothing remains stale on the GPU.
                free = int(np.flatnonzero(~episode.fixed)[0])
                large = with_entry(episode, "gradient", (free, 0), np.finfo(np.float32).max)
                for trial in (episode, large):
                    cpu_update, cpu_scale = self.run_network(cpu, trial, arrays)
                    gpu_update, gpu_scale = self.run_network(gpu, trial, arrays)
                    np.testing.assert_array_equal(gpu_update[episode.fixed], 0.0)
                    # Compare normalized directions, so the small step scale does not hide an inference error.
                    # On M5, the largest differences were 5.8e-5 in log scale and 3.8e-3 in direction.
                    np.testing.assert_allclose(gpu_scale, cpu_scale, atol=4e-4, rtol=0.0)
                    np.testing.assert_allclose(
                        gpu_update / np.exp(gpu_scale), cpu_update / np.exp(cpu_scale), atol=0.008, rtol=0.0
                    )

    def test_fixed_nonfinite_values_are_ignored_and_free_nonfinite_gradients_propagate(self):
        episode = grid_episode(np.random.default_rng(7), (1, 1, 1), fixed_count=2)
        arrays = buffers(len(episode.fixed), "cpu")
        gpu = self.network_class(self.weights, episode.edges, episode.fixed, device="cpu")
        gpu.bind(**arrays)
        fixed, free = int(np.flatnonzero(episode.fixed)[0]), int(np.flatnonzero(~episode.fixed)[0])
        expected = self.run_network(gpu, episode, arrays)
        for value in (np.nan, np.inf):
            update, log_scale = self.run_network(gpu, with_entry(episode, "gradient", (fixed, 0), value), arrays)
            np.testing.assert_array_equal(update, expected[0])
            np.testing.assert_array_equal(log_scale, expected[1])
            update, log_scale = self.run_network(gpu, with_entry(episode, "gradient", (free, 0), value), arrays)
            np.testing.assert_array_equal(update[episode.fixed], 0.0)
            self.assertTrue(np.isnan(update[~episode.fixed]).all())
            self.assertTrue(np.isnan(log_scale).all())

    def test_the_log_scale_floor_and_fixed_vertices_survive_metal_inference(self):
        episode = grid_episode(np.random.default_rng(7), (1, 1, 1), fixed_count=8)
        arrays = buffers(len(episode.fixed), "cpu")
        gpu = self.network_class(self.weights, episode.edges, episode.fixed, device="cpu")
        gpu.bind(**arrays)
        episode.log_scale[:] = -100.0
        episode.gradient[:] = np.nan
        update, log_scale = self.run_network(gpu, episode, arrays)
        np.testing.assert_array_equal(log_scale, MIN_LOG_SCALE)
        np.testing.assert_array_equal(update, 0.0)

    def test_metal_refuses_networks_with_another_architecture(self):
        weights = reference.random_weights(np.random.default_rng(9), 32, 1)
        with self.assertRaisesRegex(ValueError, "width 96, depth 1"):
            self.network_class(weights, np.array([[0, 1]]), np.zeros(2, dtype=bool), device="cpu")

    def test_cut_rebuilds_the_metal_network_and_can_step_the_new_topology(self):
        with _cube_example("--device", "cpu", "--network", "metal", "--no-self-collision") as example:
            previous = example.solver
            example.step()
            self.assertTrue(example.cut(_vertical_blade()), example.cut_error)
            self.assertIsNot(example.solver, previous)
            self.assertEqual(example.solver.network, "metal")
            example.step()
            example.test_final()

    def test_metal_physics_steps_resets_and_rebuilds_without_cpu_iterations(self):
        with _cube_example("--device", "cpu", "--metal-physics") as example:
            solver = example.solver
            self.assertEqual(solver.network, "metal")
            initial = example.state_0.particle_q.numpy().copy()
            with (
                mock.patch.object(solver.potential, "gradient", side_effect=AssertionError("CPU FEM")),
                mock.patch.object(solver.truncation, "project", side_effect=AssertionError("CPU projection")),
                mock.patch.object(solver.contact, "add_gradient", side_effect=AssertionError("CPU contact")),
                mock.patch.object(solver._network, "evaluate", side_effect=AssertionError("Warp network bridge")),
            ):
                example.step()
                self.assertTrue(np.isfinite(solver.residual()))
            self.assertLess(example.state_0.particle_q.numpy()[:, 2].mean(), initial[:, 2].mean())
            solver.reset(example.state_0)
            np.testing.assert_array_equal(solver._last_gradient.numpy(), 0.0)
            np.testing.assert_array_equal(solver.truncation._travel.numpy(), 0.0)
            example.step()
            self.assertTrue(example.cut(_vertical_blade()), example.cut_error)
            self.assertIsNot(example.solver, solver)
            self.assertIsNotNone(example.solver._metal_step)
            example.step()
            self.assertTrue(np.isfinite(example.solver.residual()))
            example.test_final()

    def test_metal_physics_separate_output_preserves_the_inactive_pool(self):
        with _cube_example("--device", "cpu", "--metal-physics") as example:
            solver, state = example.solver, example.state_0
            inactive = np.ones(example.model.particle_count, dtype=bool)
            inactive[solver.potential._host_particles] = False
            self.assertTrue(inactive.any())
            state.particle_q.numpy()[inactive] = 0.375
            state.particle_qd.numpy()[inactive] = -0.5
            q, v = state.particle_q.numpy().copy(), state.particle_qd.numpy().copy()
            out = example.model.state()
            solver.step(state, out, None, None, example.sim_dt)
            np.testing.assert_array_equal(state.particle_q.numpy(), q)
            np.testing.assert_array_equal(state.particle_qd.numpy(), v)
            np.testing.assert_array_equal(out.particle_q.numpy()[inactive], q[inactive])
            np.testing.assert_array_equal(out.particle_qd.numpy()[inactive], v[inactive])
            self.assertLess(out.particle_qd.numpy()[~inactive, 2].mean(), 0.0)

    def test_metal_in_place_and_separate_steps_preserve_the_same_history(self):
        with _cube_example("--device", "cpu", "--metal-physics") as example:
            solver = example.solver

            def advance(in_place):
                current = example.model.state()
                current.assign(example.state_0)
                following = current if in_place else example.model.state()
                solver.reset(current)
                # Exercise a single corrected iteration, then reuse its history at the normal budget.
                for iterations in (1, 5):
                    solver.iterations = iterations
                    solver.step(current, following, None, None, example.sim_dt)
                    current, following = following, current
                return [
                    array.numpy().copy()
                    for array in (
                        current.particle_q,
                        current.particle_qd,
                        solver._previous_qd,
                        solver._last_gradient,
                        solver._last_update,
                        solver._log_scale,
                        solver.truncation._travel,
                    )
                ]

            for in_place, separate in zip(advance(True), advance(False), strict=True):
                np.testing.assert_array_equal(in_place, separate)

    def test_metal_floor_and_grip_force_follow_the_warp_step(self):
        results = []
        for args in (("--network", "metal"), ("--metal-physics",)):
            with _cube_example("--device", "cpu", *FLOOR_CUBE, *args) as example:
                point = _grab_from_above(example, 0.01, 0.005)
                self.assertIsNotNone(point)
                example._move_pick(np.asarray(point) - np.float32((0.0, 0.0, 0.1)))
                example.step()
                results.append((example.holds.driven.numpy().copy(), example.state_0.particle_q.numpy().copy()))
                example.test_final()
        np.testing.assert_allclose(results[1][0], results[0][0], atol=2e-6, rtol=0)
        np.testing.assert_allclose(results[1][1], results[0][1], atol=2e-5, rtol=0)
