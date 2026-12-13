# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""The training network evaluates the reference network and returns its parameter gradients, bit for bit repeatably."""

import dataclasses
import importlib.util
import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np
import warp as wp

from newton_solver_fem._src.solvers.neural_soft_optimizer import training_network
from newton_solver_fem._src.solvers.neural_soft_optimizer.declaration import bundled
from newton_solver_fem._src.solvers.neural_soft_optimizer.network import ReferenceNetwork
from newton_solver_fem._src.solvers.neural_soft_optimizer.training_network import ParameterLayout, TrainingNetwork
from newton_solver_fem._src.solvers.neural_soft_optimizer.weights import (
    INITIAL_LOG_SCALE,
    LAYER_NORM_EPSILON,
)

# The float64 reference is loaded by its path, so that this module runs under discovery from the tests folder and
# as tests.<module> from the repository root alike.
_SPEC = importlib.util.spec_from_file_location(
    "neural_soft_reference", Path(__file__).with_name("neural_soft_reference.py")
)
reference = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = reference
_SPEC.loader.exec_module(reference)

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")


def pool_arrays(network, episodes, upstream=None):
    """Pool-wide host arrays of ``episodes``, one per slot of ``network``; padding vertices are fixed and zero.

    Returns the gradient, the last gradient, the last update and the upstream gradient of the update, float32 of
    shape (N, 3), the fixed flags, int32 of shape (N,), and the logarithms of the step scales, float32 of shape
    (P, 3). ``upstream`` lists one array per episode; without it the upstream gradient is zero.
    """
    count = network.vertex_count
    vectors = [np.zeros((count, 3), dtype=np.float32) for _ in range(4)]
    fixed = np.ones(count, dtype=np.int32)
    log_scale = np.zeros((len(episodes), 3), dtype=np.float32)
    for slot, episode in enumerate(episodes):
        rows = network.rows(slot)
        vectors[0][rows] = episode.gradient
        vectors[1][rows] = episode.last_gradient
        vectors[2][rows] = episode.last_update
        if upstream is not None:
            vectors[3][rows] = upstream[slot]
        fixed[rows] = episode.fixed
        log_scale[slot] = episode.log_scale
    return (*vectors, fixed, log_scale)


class Evaluation:
    """One forward and backward pass of a :class:`TrainingNetwork` on ``episodes``, of which ``active`` take part.

    ``upstream`` lists per episode the gradient of a loss with respect to its update, shape (V, 3). The results
    are host copies: ``update`` (N, 3) and ``new_log_scale`` (P, 3) of the pool and ``gradients`` by name.
    """

    def __init__(self, weights, episodes, upstream, *, active=None, device=DEVICE, network=None):
        meshes = [(episode.edges, len(episode.fixed)) for episode in episodes]
        self.network = network or TrainingNetwork(weights, meshes, device=device)
        self.active = list(range(len(episodes))) if active is None else list(active)
        gradient, last_gradient, last_update, upstream, fixed, log_scale = pool_arrays(self.network, episodes, upstream)
        flags = np.zeros(len(episodes), dtype=np.int32)
        flags[self.active] = 1
        self.network.active.assign(flags)

        def vectors(values):
            return wp.array(values, dtype=wp.vec3, device=device)

        fixed = wp.array(fixed, dtype=wp.int32, device=device)
        log_scale = vectors(log_scale)
        self.network.forward(vectors(gradient), vectors(last_gradient), vectors(last_update), log_scale, fixed)
        self.network.backward(vectors(upstream), log_scale, fixed)
        self.update = self.network.update.numpy()
        self.new_log_scale = self.network.new_log_scale.numpy()
        self.gradients = self.network.parameter_gradients()

    def rows(self):
        """Pool rows of the vertices of the active episodes, in the order of a packed batch."""
        return np.concatenate([np.arange(self.network.vertex_count)[self.network.rows(slot)] for slot in self.active])


def inference(weights, episode, device=DEVICE):
    """Update, shape (V, 3), and new logarithm of the step scale, shape (3,), of the inference network."""
    network = ReferenceNetwork(weights, episode.edges, episode.fixed, device=device)

    def vectors(values):
        return wp.array(values, dtype=wp.vec3, device=device)

    update = wp.zeros(len(episode.fixed), dtype=wp.vec3, device=device)
    new_log_scale = wp.zeros(3, dtype=wp.float32, device=device)
    network.bind(
        gradient=vectors(episode.gradient),
        last_gradient=vectors(episode.last_gradient),
        last_update=vectors(episode.last_update),
        log_scale=wp.array(episode.log_scale, dtype=wp.float32, device=device),
        update=update,
        new_log_scale=new_log_scale,
    )
    network.evaluate()
    return update.numpy(), new_log_scale.numpy()


def cases(rng):
    """Named lists of episodes on small grids that together reach every branch of the network.

    Each entry is the list of episodes of a pool and the slots that take part.
    """
    small, medium = reference.grid_tetrahedra((1, 1, 2)), reference.grid_tetrahedra((1, 2, 2))
    floor = reference.random_episode(rng, medium, fixed_count=1)
    # The increments lie in (-3, 1): two axes end below the floor of -20 and one above it.
    floor = dataclasses.replace(floor, log_scale=np.array((-25.0, INITIAL_LOG_SCALE, -30.0), dtype=np.float32))
    return {
        "one episode": ([reference.random_episode(rng, medium)], None),
        "fixed rows and no history": (
            [
                reference.random_episode(rng, small, fixed_count=3),
                reference.random_episode(rng, medium, fixed_count=5, history=False),
            ],
            None,
        ),
        # Gradients fifty times their root mean square scale drive the soft clip into saturation.
        "clip and floor": ([reference.random_episode(rng, small, gradient_scale=50.0), floor], None),
        "inactive slots": (
            [
                reference.random_episode(rng, small, fixed_count=2),
                reference.random_episode(rng, medium, gradient_scale=50.0),
                reference.random_episode(rng, small),
                floor,
                reference.random_episode(rng, medium, fixed_count=4),
            ],
            [1, 3, 4],
        ),
    }


def upstream_of(rng, episodes):
    """A random gradient of the update per episode, of the size of an energy gradient [N]; shape (V, 3) each."""
    return [rng.standard_normal((len(episode.fixed), 3)).astype(np.float32) for episode in episodes]


class TestParameterLayout(unittest.TestCase):
    def test_every_parameter_has_one_place_and_the_padding_stays_zero(self):
        for width, depth in ((8, 1), (16, 2), (96, 1)):
            with self.subTest(width=width, depth=depth):
                layout = ParameterLayout(width, depth)
                shapes = bundled(width, depth).shapes
                self.assertEqual(layout.shapes, shapes)
                self.assertEqual(layout.count, sum(math.prod(shape) for shape in shapes.values()))
                self.assertEqual(len(np.unique(layout.index)), layout.count)
                self.assertLess(int(layout.index.max()), layout.size)
                rng = np.random.default_rng(width + depth)
                arrays = {name: rng.standard_normal(shape).astype(np.float32) for name, shape in shapes.items()}
                buffer = layout.buffer(arrays)
                self.assertEqual(buffer.shape, (layout.size,))
                restored = layout.arrays(buffer)
                for name, array in arrays.items():
                    np.testing.assert_array_equal(restored[name], array)
                padding = np.ones(layout.size, dtype=bool)
                padding[layout.index] = False
                self.assertTrue(np.all(buffer[padding] == 0.0))
                # 9 inputs are padded to 12 and 3 outputs to 4, twice each: the two heads.
                self.assertEqual(int(padding.sum()), 3 * width + 2 * width + 2)
        self.assertEqual(ParameterLayout(96, 1).count, 113_574)

    def test_a_weight_lies_in_blocks_of_four_outputs_by_four_inputs(self):
        layout = ParameterLayout(8, 1)
        arrays = {name: np.zeros(shape, dtype=np.float32) for name, shape in layout.shapes.items()}
        weight = np.arange(8 * 9, dtype=np.float32).reshape(8, 9) + 1.0
        arrays["input_encoder.0.weight"] = weight
        self.assertEqual(layout.block_shape("input_encoder.0.weight"), (2, 3))
        self.assertEqual(layout.block_shape("input_encoder.0.bias"), (2,))
        views = layout.views(wp.array(layout.buffer(arrays), dtype=wp.float32, device="cpu"))
        blocks = views["input_encoder.0.weight"].numpy()
        self.assertEqual(blocks.shape, (2, 3, 4, 4))
        padded = np.zeros((8, 12), dtype=np.float32)
        padded[:, :9] = weight
        for ob in range(2):
            for kb in range(3):
                np.testing.assert_array_equal(blocks[ob, kb], padded[4 * ob : 4 * ob + 4, 4 * kb : 4 * kb + 4])

    def test_a_size_the_kernels_do_not_handle_is_refused(self):
        for width, depth in ((12, 1), (4, 1), (0, 1), (16, 0)):
            with self.subTest(width=width, depth=depth), self.assertRaisesRegex(ValueError, "multiple of 8"):
                ParameterLayout(width, depth)


class TestTrainingNetwork(unittest.TestCase):
    def test_update_and_step_scale_are_those_of_the_reference_on_the_active_slots(self):
        rng = np.random.default_rng(20261210)
        for width, depth in ((8, 1), (16, 1), (8, 2), (16, 3)):
            weights = reference.random_weights(rng, width, depth)
            for name, (episodes, active) in cases(rng).items():
                with self.subTest(width=width, depth=depth, case=name):
                    result = Evaluation(weights, episodes, None, active=active)
                    packed = reference.pack([episodes[slot] for slot in result.active])
                    update, new_log_scale = reference.forward(weights.arrays, *dataclasses.astuple(packed))
                    scale = np.exp(new_log_scale)[reference.episode_index(packed.episode_sizes)]
                    # In units of the step scale a direction is of order one. FP32 arithmetic leaves 3e-7 there
                    # and 5e-7 in the logarithm of the step scale, measured over these cases on the CPU and on
                    # CUDA; the bounds are ten times that.
                    self.assertLess(np.abs((result.update[result.rows()] - update) / scale).max(), 5.0e-6)
                    self.assertLess(np.abs(result.new_log_scale[result.active] - new_log_scale).max(), 5.0e-6)
                    self.assertTrue(np.all(result.update[result.rows()][packed.fixed] == 0.0))

    def test_update_and_step_scale_are_those_of_the_inference_network(self):
        rng = np.random.default_rng(12)
        for width, depth in ((96, 1), (16, 2)):
            weights = reference.random_weights(rng, width, depth)
            for name, (episodes, active) in cases(rng).items():
                result = Evaluation(weights, episodes, None, active=active)
                for slot in result.active:
                    with self.subTest(width=width, depth=depth, case=name, slot=slot):
                        update, new_log_scale = inference(weights, episodes[slot])
                        rows = result.network.rows(slot)
                        # Both are FP32 and add in different orders: 5e-7 of a direction of order one and 1e-6
                        # of the logarithm of the step scale were measured on the CPU and on CUDA.
                        difference = np.abs((result.update[rows] - update) / np.exp(new_log_scale)).max()
                        self.assertLess(difference, 1.0e-5)
                        self.assertLess(np.abs(result.new_log_scale[slot] - new_log_scale).max(), 1.0e-5)

    def test_parameter_gradients_are_those_of_the_reference_backward_pass(self):
        rng = np.random.default_rng(1210)
        for width, depth in ((8, 1), (8, 2)):
            weights = reference.random_weights(rng, width, depth)
            for name, (episodes, active) in cases(rng).items():
                with self.subTest(width=width, depth=depth, case=name):
                    upstream = upstream_of(rng, episodes)
                    result = Evaluation(weights, episodes, upstream, active=active)
                    packed = reference.pack([episodes[slot] for slot in result.active])
                    expected = reference.expected_parameter_gradient(
                        weights.arrays,
                        *dataclasses.astuple(packed),
                        np.concatenate([upstream[slot] for slot in result.active]),
                        np.zeros((len(result.active), 3)),
                    )
                    self.assertEqual(set(result.gradients), set(expected))
                    for parameter, gradient in expected.items():
                        largest = np.abs(gradient).max()
                        self.assertGreater(largest, 0.0, parameter)
                        # FP32 sums leave up to 3e-6 of the largest entry of an array, measured over these cases
                        # on the CPU and on CUDA; a missing term or a wrong sign is of the size of the entry.
                        difference = np.abs(result.gradients[parameter] - gradient).max()
                        self.assertLess(difference, 3.0e-5 * largest, parameter)

    def test_sums_over_several_chunks_and_groups_are_those_of_the_reference(self):
        # The pools of the tests above fit in one chunk of block rows and each of their slots in one group of
        # vertices, where a sum over chunks or groups has a single term. Every pool of a training run is longer.
        # Here the slots have one, two and three groups, the pool has two chunks, and the slot that is left out
        # lies inside the first of them.
        rng = np.random.default_rng(840)
        weights = reference.random_weights(rng, 8, 1)
        cube, small, slab = (reference.grid_tetrahedra(cells) for cells in ((5, 5, 5), (2, 3, 3), (5, 5, 9)))
        episodes = [
            reference.random_episode(rng, cube, fixed_count=9),
            reference.random_episode(rng, cube, gradient_scale=50.0),
            reference.random_episode(rng, small),
            reference.random_episode(rng, slab, fixed_count=4),
        ]
        active = [0, 2, 3]
        upstream = upstream_of(rng, episodes)
        result = Evaluation(weights, episodes, upstream, active=active)
        network = result.network
        groups = [-(-int(size) // training_network.GROUP) for size in network.slot_size]
        self.assertEqual(groups, [2, 2, 1, 3])
        self.assertEqual(-(-network.vertex_count // (4 * training_network.CHUNK)), 2)
        # The last slot crosses the border of the two chunks, so both hold rows that count.
        self.assertLess(int(network.slot_first[3]), 4 * training_network.CHUNK)

        packed = reference.pack([episodes[slot] for slot in active])
        arguments = dataclasses.astuple(packed)
        update, new_log_scale = reference.forward(weights.arrays, *arguments)
        scale = np.exp(new_log_scale)[reference.episode_index(packed.episode_sizes)]
        # The bounds are those of the small pools. Measured here, on the CPU and on CUDA: 2.5e-7 of the step
        # scale, 4.7e-7 in its logarithm and 4.2e-7 of the largest entry of a gradient array. With one of the
        # five sums over chunks or groups cut after its first term, a gradient array was wrong by 7e-2 to 8e-1 of
        # its largest entry.
        self.assertLess(np.abs((result.update[result.rows()] - update) / scale).max(), 5.0e-6)
        self.assertLess(np.abs(result.new_log_scale[active] - new_log_scale).max(), 5.0e-6)
        expected = reference.expected_parameter_gradient(
            weights.arrays,
            *arguments,
            np.concatenate([upstream[slot] for slot in active]),
            np.zeros((len(active), 3)),
        )
        self.assertEqual(set(result.gradients), set(expected))
        for parameter, gradient in expected.items():
            largest = np.abs(gradient).max()
            self.assertGreater(largest, 0.0, parameter)
            difference = np.abs(result.gradients[parameter] - gradient).max()
            self.assertLess(difference, 3.0e-5 * largest, parameter)

    def test_a_step_scale_exactly_at_its_floor_passes_its_gradient(self):
        rng = np.random.default_rng(20)
        weights = reference.random_weights(rng, 8, 1)
        arrays = dict(weights.arrays)
        # A zero last layer of the scale head returns the logit 0, whose increment 2 tanh(0) - 1 is -1 without
        # rounding: the scale of the first axis lands on its floor of -20, that of the second below it and that
        # of the third above it.
        arrays["scale_head.2.weight"] = np.zeros_like(arrays["scale_head.2.weight"])
        arrays["scale_head.2.bias"] = np.zeros_like(arrays["scale_head.2.bias"])
        weights = type(weights)(weights.declaration, arrays)
        episode = reference.random_episode(rng, reference.grid_tetrahedra((1, 2, 2)), fixed_count=1)
        episode = dataclasses.replace(episode, log_scale=np.array((-19.0, -25.0, -18.0), dtype=np.float32))
        upstream = upstream_of(rng, [episode])
        result = Evaluation(weights, [episode], upstream)
        np.testing.assert_array_equal(result.new_log_scale[0], (-20.0, -20.0, -19.0))

        # The gradient at the increment is the sum of upstream times update over the free vertices per axis, zero
        # where the floor holds the scale, at unit length over the axes. The logit 0 has the slope
        # 1 - tanh(0)^2 = 1, so the bias of the last layer receives that gradient as it is.
        free = ~episode.fixed
        update = result.update[result.rows()]
        at_increment = np.sum(upstream[0][free].astype(np.float64) * update[free], axis=0)
        at_increment[1] = 0.0
        expected = reference.unit_length(at_increment)
        # The axis at the floor carries a share that a rule which held it would leave out.
        self.assertGreater(abs(expected[0]), 0.1)
        # FP32 products added in float64 leave 8e-8, measured over six seeds on the CPU and on CUDA.
        np.testing.assert_allclose(result.gradients["scale_head.2.bias"], expected, rtol=0.0, atol=1.0e-6)

    def test_a_new_network_passes_a_gradient_to_its_last_layers_only(self):
        rng = np.random.default_rng(3)
        weights = reference.random_weights(rng, 8, 1)
        arrays = dict(weights.arrays)
        # The last layers of a new network: a zero direction and an increment of zero.
        arrays["direction_head.2.weight"] = np.zeros_like(arrays["direction_head.2.weight"])
        arrays["direction_head.2.bias"] = np.zeros_like(arrays["direction_head.2.bias"])
        arrays["scale_head.2.weight"] = np.zeros_like(arrays["scale_head.2.weight"])
        arrays["scale_head.2.bias"] = np.full_like(arrays["scale_head.2.bias"], math.log(3.0))
        weights = type(weights)(weights.declaration, arrays)
        episodes = [reference.random_episode(rng, reference.grid_tetrahedra((1, 1, 2)), fixed_count=2)]
        result = Evaluation(weights, episodes, upstream_of(rng, episodes))
        self.assertTrue(np.all(result.update == 0.0))
        np.testing.assert_allclose(result.new_log_scale[0], episodes[0].log_scale, atol=1.0e-6)
        for name, gradient in result.gradients.items():
            # A zero update leaves the increment without a gradient, and the zero weights hide the layers before.
            reached = name in ("direction_head.2.weight", "direction_head.2.bias")
            with self.subTest(parameter=name):
                self.assertEqual(bool(np.abs(gradient).max() > 0.0), reached)

    def test_two_passes_give_the_same_bits(self):
        rng = np.random.default_rng(5)
        weights = reference.random_weights(rng, 16, 2)
        episodes, active = cases(rng)["inactive slots"]
        upstream = upstream_of(rng, episodes)
        first = Evaluation(weights, episodes, upstream, active=active)
        again = Evaluation(weights, episodes, upstream, active=active, network=first.network)
        other = Evaluation(weights, episodes, upstream, active=active)
        for result in (again, other):
            np.testing.assert_array_equal(result.update[result.rows()], first.update[first.rows()])
            np.testing.assert_array_equal(result.new_log_scale[active], first.new_log_scale[active])
            for name, gradient in first.gradients.items():
                np.testing.assert_array_equal(result.gradients[name], gradient, err_msg=name)

    def test_fixed_rows_padding_and_inactive_slots_contribute_nothing(self):
        rng = np.random.default_rng(7)
        weights = reference.random_weights(rng, 8, 2)
        episodes, active = cases(rng)["inactive slots"]
        upstream = upstream_of(rng, episodes)
        clean = Evaluation(weights, episodes, upstream, active=active)

        # Whatever the vectors of a fixed vertex and all arrays of an inactive slot hold, numbers that are not
        # finite included, the active slots get the same bits.
        spoiled, spoiled_upstream = [], []
        for slot, (episode, gradient) in enumerate(zip(episodes, upstream, strict=True)):
            mask = episode.fixed[:, None] if slot in active else np.ones((len(episode.fixed), 1), dtype=bool)
            spoiled.append(
                dataclasses.replace(
                    episode,
                    gradient=np.where(mask, np.float32(math.nan), episode.gradient),
                    last_gradient=np.where(mask, np.float32(math.inf), episode.last_gradient),
                    last_update=np.where(mask, np.float32(1.0e30), episode.last_update),
                    log_scale=episode.log_scale if slot in active else np.full(3, math.nan, dtype=np.float32),
                )
            )
            spoiled_upstream.append(np.where(mask, np.float32(math.nan), gradient))
        self.assertTrue(any(episodes[slot].fixed.any() for slot in active))
        result = Evaluation(weights, spoiled, spoiled_upstream, active=active)
        np.testing.assert_array_equal(result.update[result.rows()], clean.update[clean.rows()])
        np.testing.assert_array_equal(result.new_log_scale[active], clean.new_log_scale[active])
        for name, gradient in clean.gradients.items():
            self.assertTrue(np.isfinite(gradient).all(), name)
            np.testing.assert_array_equal(result.gradients[name], gradient, err_msg=name)

        # The outputs of the inactive slots are not written.
        inactive = [slot for slot in range(len(episodes)) if slot not in active]
        for slot in inactive:
            self.assertTrue(np.all(result.update[result.network.rows(slot)] == 0.0))
            self.assertTrue(np.all(result.new_log_scale[slot] == 0.0))
        # Padding vertices get no update.
        padding = np.ones(result.network.vertex_count, dtype=bool)
        for slot in range(len(episodes)):
            padding[result.network.rows(slot)] = False
        self.assertGreater(int(padding.sum()), 0)
        self.assertTrue(np.all(result.update[padding] == 0.0))

    def test_weights_are_returned_as_they_were_set(self):
        rng = np.random.default_rng(9)
        weights = reference.random_weights(rng, 16, 2)
        episode = reference.random_episode(rng, reference.grid_tetrahedra((1, 1, 2)))
        network = TrainingNetwork(weights, [(episode.edges, len(episode.fixed))], device=DEVICE)
        self.assertEqual((network.width, network.depth, network.slot_count), (16, 2, 1))
        self.assertEqual((network.vertex_count, network.rows(0)), (16, slice(0, 12)))
        returned = network.weights()
        for name, array in weights.arrays.items():
            np.testing.assert_array_equal(returned.arrays[name], array)
        other = reference.random_weights(rng, 16, 2)
        network.set_weights(other)
        for name, array in other.arrays.items():
            np.testing.assert_array_equal(network.weights().arrays[name], array)
        with self.assertRaisesRegex(ValueError, "width 16 and depth 2"):
            network.set_weights(reference.random_weights(rng, 16, 1))
        with self.assertRaisesRegex(ValueError, "multiple of 8"):
            TrainingNetwork(reference.random_weights(rng, 12, 1), [(episode.edges, 12)], device=DEVICE)


class TestLayerNormKernels(unittest.TestCase):
    """The LayerNorm kernels alone, against float64 NumPy: the forward pass and, by central differences, the
    backward pass. A LayerNorm adds its sums in loops and uses them nonlinearly, where a taped backward pass of
    one kernel was found wrong; the hand-written one is checked on its own."""

    ROWS, WIDTH = 8, 16

    @staticmethod
    def blocks(values):
        """Host array (rows, width) as blocks of four rows by four channels, shape (rows / 4, width / 4, 4, 4)."""
        rows, width = values.shape
        return np.ascontiguousarray(values.reshape(rows // 4, 4, width // 4, 4).transpose(0, 2, 1, 3))

    @staticmethod
    def rows_of(blocks):
        count, width = blocks.shape[0] * 4, blocks.shape[1] * 4
        return blocks.transpose(0, 2, 1, 3).reshape(count, width)

    def run_kernels(self, x, gamma, beta, gy, residual):
        device = DEVICE
        rows, width = x.shape

        def hidden(values):
            return wp.array(self.blocks(values.astype(np.float32)), dtype=wp.mat44, device=device)

        def vector(values):
            return wp.array(values.astype(np.float32).reshape(-1, 4), dtype=wp.vec4, device=device)

        def zeros(shape, dtype):
            return wp.zeros(shape, dtype=dtype, device=device)

        blocks = rows // 4
        x_d, gy_d, gamma_d, beta_d = hidden(x), hidden(gy), vector(gamma), vector(beta)
        active = wp.array(np.ones(blocks, dtype=np.int32), dtype=wp.int32, device=device)
        mean, inverse = zeros(blocks, wp.vec4), zeros(blocks, wp.vec4)
        y, dx = zeros((blocks, width // 4), wp.mat44), zeros((blocks, width // 4), wp.mat44)
        mean_a, mean_b = zeros(blocks, wp.vec4), zeros(blocks, wp.vec4)
        partial_gamma, partial_beta = zeros((width // 4, 1), wp.vec4), zeros((width // 4, 1), wp.vec4)
        d_gamma, d_beta = zeros(width // 4, wp.vec4), zeros(width // 4, wp.vec4)

        def launch(kernel, dim, inputs, outputs):
            wp.launch(kernel, dim, inputs, outputs, device=device)

        shape = (blocks, width // 4)
        launch(training_network._layer_norm_moments, blocks, [x_d, active], [mean, inverse])
        launch(training_network._layer_norm, shape, [x_d, gamma_d, beta_d, mean, inverse, active], [y])
        launch(
            training_network._layer_norm_partial,
            (1, width // 4),
            [gy_d, x_d, mean, inverse, active],
            [partial_gamma, partial_beta],
        )
        launch(training_network._reduce_vectors, width // 4, [partial_gamma, 1], [d_gamma])
        launch(training_network._reduce_vectors, width // 4, [partial_beta, 1], [d_beta])
        launch(
            training_network._layer_norm_adjoint_means,
            blocks,
            [gy_d, x_d, gamma_d, mean, inverse, active],
            [mean_a, mean_b],
        )
        launch(
            training_network._layer_norm_adjoint,
            shape,
            [
                gy_d,
                x_d,
                gamma_d,
                mean,
                inverse,
                mean_a,
                mean_b,
                gy_d if residual is None else hidden(residual),
                0 if residual is None else 1,
                active,
            ],
            [dx],
        )
        return self.rows_of(y.numpy()), self.rows_of(dx.numpy()), d_gamma.numpy().ravel(), d_beta.numpy().ravel()

    @staticmethod
    def layer_norm(x, gamma, beta):
        centred = x - x.mean(axis=1, keepdims=True)
        return gamma * centred / np.sqrt(np.square(centred).mean(axis=1, keepdims=True) + LAYER_NORM_EPSILON) + beta

    def test_layer_norm_and_its_backward_pass_are_those_of_the_float64_formula(self):
        rng = np.random.default_rng(11)
        rows, width = self.ROWS, self.WIDTH
        # Rows of a small deviation lean on the epsilon in the root: 1e-3 squared is a tenth of it. They get no
        # offset, under which FP32 would hold too few digits of the deviation.
        for scale, offset, with_residual in (
            (1.0, 1.0, False),
            (1.0, 1.0, True),
            (30.0, 1.0, True),
            (1.0e-3, 0.0, False),
        ):
            x = scale * rng.standard_normal((rows, width)) + offset * rng.standard_normal((rows, 1))
            gamma = rng.uniform(0.5, 1.5, width)
            beta = rng.normal(0.0, 0.2, width)
            gy = rng.standard_normal((rows, width))
            residual = rng.standard_normal((rows, width)) if with_residual else None
            # The kernels read FP32 numbers; the formula gets the same ones.
            x, gamma, beta, gy = (values.astype(np.float32).astype(np.float64) for values in (x, gamma, beta, gy))
            y, dx, d_gamma, d_beta = self.run_kernels(x, gamma, beta, gy, residual)

            def loss(x_trial, gamma_trial, beta_trial, gy=gy):
                return float(np.vdot(gy, self.layer_norm(x_trial, gamma_trial, beta_trial)))

            def differences(point, function):
                step = 1.0e-6 * max(1.0, float(np.abs(point).max()))
                gradient = np.empty_like(point)
                trial = point.copy()
                for index in np.ndindex(point.shape):
                    trial[index] = point[index] + step
                    above = function(trial)
                    trial[index] = point[index] - step
                    gradient[index] = (above - function(trial)) / (2.0 * step)
                    trial[index] = point[index]
                return gradient

            expected_dx = differences(x, lambda trial, gamma=gamma, beta=beta: loss(trial, gamma, beta))
            if residual is not None:
                expected_dx += residual.astype(np.float32)
            expected_gamma = differences(gamma, lambda trial, x=x, beta=beta: loss(x, trial, beta))
            expected_beta = differences(beta, lambda trial, x=x, gamma=gamma: loss(x, gamma, trial))
            with self.subTest(scale=scale, offset=offset, residual=with_residual):
                # FP32 against float64: up to 1.5e-7 of the largest entry of an array was measured on the CPU
                # and on CUDA.
                expected_y = self.layer_norm(x, gamma, beta)
                for name, result, expected in (
                    ("output", y, expected_y),
                    ("input gradient", dx, expected_dx),
                    ("gain gradient", d_gamma, expected_gamma),
                    ("offset gradient", d_beta, expected_beta),
                ):
                    np.testing.assert_allclose(
                        result, expected, rtol=0.0, atol=2.0e-6 * np.abs(expected).max(), err_msg=name
                    )


if __name__ == "__main__":
    unittest.main()
