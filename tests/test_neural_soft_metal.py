# SPDX-License-Identifier: Apache-2.0
"""Check the optional Apple GPU backend against CPU inference and the live cut workflow."""

import importlib.util
import sys
import unittest
from unittest import mock

import numpy as np
import warp as wp
from test_cut_example_neural import _cube_example, _vertical_blade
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
