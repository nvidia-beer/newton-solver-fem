# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""The optimizer kernels take the steps of AdamW and of Muon with its bfloat16 iteration, written here in NumPy."""

import math
import os
import unittest

import numpy as np
import warp as wp

from newton_solver_fem._src.solvers.neural_soft_optimizer.training_network import ParameterLayout
from newton_solver_fem._src.solvers.neural_soft_optimizer.training_optimizers import (
    Optimizers,
    hidden_matrix_names,
    round_bfloat16,
)

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")

F = np.float32

# The constants of torch.optim.Muon and torch.optim.AdamW in torch 2.10, written out here: a reference that took
# them from the module under test would follow a change of them.
MUON_MOMENTUM = 0.95
MUON_EPSILON = 1.0e-7
MUON_COEFFICIENTS = (3.4445, -4.7750, 2.0315)
MUON_STEPS = 5
ADAM_BETAS = (0.9, 0.999)
ADAM_EPSILON = 1.0e-8

# Bounds on the difference between a step of the kernels and the reference below, as a share of the largest
# move of the parameter array in that step. Measured on the CPU and on CUDA: 8.2e-7 for AdamW; for Muon 2.2e-5
# at the widths 8 and 16 and 7.1e-3 at width 96, where the BLAS of NumPy adds the products of the iteration in
# another order and the rounding to bfloat16 turns a different last bit into a different ninth bit.
ADAM_BOUND = 1.0e-5
NARROW_MUON_BOUND = 2.0e-4
WIDE_MUON_BOUND = 3.0e-2


def nearest_bfloat16(values: np.ndarray) -> np.ndarray:
    """The nearest FP32 numbers whose lower sixteen bits are zero; of two equally near the one with an even upper
    half. Written by distances in float64, without the bit arithmetic of the kernel. For magnitudes below 1e30."""
    values = np.ascontiguousarray(values, dtype=np.float32)
    bits = values.view(np.uint32)
    below = bits & np.uint32(0xFFFF0000)
    # The magnitude of a float grows with its bit pattern, so the next pattern is the next number away from zero.
    above = below + np.uint32(0x10000)
    exact = values.astype(np.float64)
    to_below = np.abs(exact - below.view(np.float32).astype(np.float64))
    to_above = np.abs(above.view(np.float32).astype(np.float64) - exact)
    even_below = (below >> np.uint32(16)) & np.uint32(1) == 0
    return np.where((to_below < to_above) | ((to_below == to_above) & even_below), below, above).view(np.float32)


def orthogonalised(matrix: np.ndarray) -> np.ndarray:
    """Five Newton-Schulz steps in bfloat16 on an FP32 matrix; one with more rows than columns as its transpose."""
    a, b, c = (F(value) for value in MUON_COEFFICIENTS)
    tall = matrix.shape[0] > matrix.shape[1]
    x = nearest_bfloat16(matrix.T if tall else matrix)
    norm = nearest_bfloat16(F(math.sqrt(float(np.sum(np.square(x.astype(np.float64)))))))
    x = nearest_bfloat16(x / np.maximum(norm, F(MUON_EPSILON)))
    for _ in range(MUON_STEPS):
        gram = nearest_bfloat16(x @ x.T)
        polynomial = nearest_bfloat16(b * gram + c * (gram @ gram))
        x = nearest_bfloat16(a * x + polynomial @ x)
    return np.ascontiguousarray(x.T) if tall else x


def muon_step(parameter, gradient, momentum, *, rate, weight_decay):
    """One Muon step on FP32 matrices; returns the new parameter and the new momentum."""
    momentum = momentum + F(1.0 - MUON_MOMENTUM) * (gradient - momentum)
    start = momentum - (momentum - gradient) * (F(1.0) - F(MUON_MOMENTUM))
    factor = F(rate * 0.2 * math.sqrt(max(parameter.shape)))
    return parameter * F(1.0 - rate * weight_decay) - factor * orthogonalised(start), momentum


def adamw_step(parameter, gradient, first, second, *, step, rate, weight_decay):
    """Step number ``step`` of AdamW on FP32 arrays; returns the new parameter and the two new moments."""
    beta1, beta2 = ADAM_BETAS
    first = first + F(1.0 - beta1) * (gradient - first)
    second = second * F(beta2) + F(1.0 - beta2) * gradient * gradient
    denominator = np.sqrt(second) / F(math.sqrt(1.0 - beta2**step)) + F(ADAM_EPSILON)
    return (
        parameter * F(1.0 - rate * weight_decay) - F(rate / (1.0 - beta1**step)) * (first / denominator),
        first,
        second,
    )


class Case:
    """Random parameters, gradients and optimizer state of a network, on the device and for the reference.

    ``arrays``, ``gradient``, ``momentum``, ``first`` and ``second`` map parameter names to FP32 host arrays;
    ``gradient`` is the sum over ``batch_size`` episodes. ``steps`` steps were taken before.
    """

    def __init__(self, width, depth, seed, *, steps, batch_size=4, weight_decay=0.5, device=DEVICE):
        rng = np.random.default_rng(seed)
        self.layout = layout = ParameterLayout(width, depth)
        self.steps = steps
        self.batch_size = batch_size
        self.weight_decay = weight_decay

        def random(scale):
            return {name: (scale * rng.standard_normal(shape)).astype(F) for name, shape in layout.shapes.items()}

        self.arrays = random(1.0)
        self.gradient = random(3.0)
        muon = hidden_matrix_names(layout.shapes)
        if steps == 0:
            self.momentum, self.first, self.second = ({name: np.zeros_like(a) for name, a in self.arrays.items()},) * 3
        else:
            self.momentum = {name: a * (name in muon) for name, a in random(0.5).items()}
            self.first = {name: a * (name not in muon) for name, a in random(0.5).items()}
            self.second = {name: np.square(a) * (name not in muon) for name, a in random(0.7).items()}
        self.parameters = wp.array(layout.buffer(self.arrays), dtype=wp.float32, device=device)
        self.gradients = wp.array(layout.buffer(self.gradient), dtype=wp.float32, device=device)
        self.optimizers = Optimizers(
            layout, self.parameters, self.gradients, batch_size=batch_size, weight_decay=weight_decay
        )
        if steps:
            self.optimizers.load_state(
                {
                    "steps": np.int64(steps),
                    "muon.momentum": self.vector(self.momentum),
                    "adamw.first": self.vector(self.first),
                    "adamw.second": self.vector(self.second),
                }
            )

    def vector(self, arrays):
        """The arrays one after the other, in the order of ``layout.index``."""
        return np.concatenate([arrays[name].ravel() for name in self.layout.shapes])

    def named(self, vector):
        return {name: vector[self.layout.slices[name]].reshape(shape) for name, shape in self.layout.shapes.items()}

    def expected(self, rate):
        """Parameters and state after the next step of the reference: four dictionaries by name."""
        parameters, momentum, first, second = {}, dict(self.momentum), dict(self.first), dict(self.second)
        for name, parameter in self.arrays.items():
            gradient = self.gradient[name] * F(1.0 / self.batch_size)
            if name in self.optimizers.muon_names:
                parameters[name], momentum[name] = muon_step(
                    parameter, gradient, self.momentum[name], rate=rate, weight_decay=self.weight_decay
                )
            else:
                parameters[name], first[name], second[name] = adamw_step(
                    parameter,
                    gradient,
                    self.first[name],
                    self.second[name],
                    step=self.steps + 1,
                    rate=rate,
                    weight_decay=self.weight_decay,
                )
        return parameters, momentum, first, second


class TestRoundBfloat16(unittest.TestCase):
    def test_the_kernel_rounds_to_the_nearest_bfloat16_with_ties_to_even_bit_for_bit(self):
        rng = np.random.default_rng(16)
        # Every exponent below 2^99, both signs, with random lower halves, exact halves and halves next to them.
        upper = rng.integers(0, 0x7100, 40_000, dtype=np.uint32) | (rng.integers(0, 2, 40_000, dtype=np.uint32) << 15)
        lower = rng.integers(0, 0x10000, 40_000, dtype=np.uint32)
        lower[:6000] = np.repeat(np.array([0x8000, 0x7FFF, 0x8001, 0x0000, 0x0001, 0xFFFF], dtype=np.uint32), 1000)
        special = np.array([0.0, -0.0, 1.0, -1.0, 1.0e-45, 1.1754942e-38, 1.17549435e-38, 3.0e-39], dtype=np.float32)
        values = np.concatenate((((upper << 16) | lower).view(np.float32), special))
        self.assertTrue(np.all(np.abs(values) < 1.0e30))

        buffer = wp.array(values, dtype=wp.float32, device=DEVICE)
        bits = buffer.view(wp.uint32)
        wp.launch(round_bfloat16, bits.shape[0], [bits], device=DEVICE)
        rounded = buffer.numpy()
        expected = nearest_bfloat16(values)
        np.testing.assert_array_equal(rounded.view(np.uint32), expected.view(np.uint32))
        # Half of the exact halves went up and half down, to the even neighbour.
        ties = lower[:1000] == 0x8000
        went_up = np.abs(rounded[:1000][ties]) > np.abs(values[:1000][ties])
        self.assertTrue(0.4 < went_up.mean() < 0.6)
        self.assertTrue(np.all((rounded.view(np.uint32) & 0xFFFF) == 0))
        self.assertTrue(np.all((rounded[:1000].view(np.uint32) >> 16) & 1 == 0))


class TestOptimizers(unittest.TestCase):
    def test_muon_trains_the_hidden_matrices_and_adamw_the_rest(self):
        case = Case(16, 2, 1, steps=0)
        last = {"direction_head.2.weight", "scale_head.2.weight"}
        expected = [name for name, shape in case.layout.shapes.items() if len(shape) == 2 and name not in last]
        self.assertEqual(case.optimizers.muon_names, expected)
        self.assertEqual(len(expected), 2 + 3 * 2 + 2)
        self.assertEqual(sorted(case.optimizers.muon_names + case.optimizers.adam_names), sorted(case.layout.shapes))

    def check_step(self, case, rate):
        muon_bound = NARROW_MUON_BOUND if case.layout.width <= 16 else WIDE_MUON_BOUND
        expected, momentum, first, second = case.expected(rate)
        case.optimizers.step(rate)
        self.assertEqual(case.optimizers.steps, case.steps + 1)
        buffer = case.parameters.numpy()
        result = case.layout.arrays(buffer)
        for name, array in expected.items():
            move = np.abs(array - case.arrays[name]).max()
            self.assertGreater(move, 0.0)
            bound = muon_bound if name in case.optimizers.muon_names else ADAM_BOUND
            with self.subTest(parameter=name):
                self.assertLess(np.abs(result[name] - array).max(), bound * move)
        # The padding of the buffer stays zero.
        padding = np.ones(case.layout.size, dtype=bool)
        padding[case.layout.index] = False
        self.assertTrue(np.all(buffer[padding] == 0.0))

        state = case.optimizers.state()
        self.assertEqual(int(state["steps"]), case.steps + 1)
        for key, arrays in (("muon.momentum", momentum), ("adamw.first", first), ("adamw.second", second)):
            reference = case.vector(arrays)
            self.assertEqual(state[key].shape, (case.layout.count,))
            # 1e-7 of the largest entry was measured.
            np.testing.assert_allclose(state[key], reference, rtol=0.0, atol=2.0e-6 * np.abs(reference).max())

    def test_the_first_step_is_that_of_the_reference(self):
        for width, depth in ((16, 2), (96, 1)):
            with self.subTest(width=width, depth=depth):
                self.check_step(Case(width, depth, 2, steps=0), 1.0e-2)

    def test_a_step_from_a_loaded_state_is_that_of_the_reference(self):
        for width, depth in ((8, 1), (16, 2), (96, 1)):
            with self.subTest(width=width, depth=depth):
                self.check_step(Case(width, depth, 3, steps=4), 1.0e-2)

    def test_the_rounding_of_the_iteration_is_part_of_the_step(self):
        # The same step with an iteration in float64 lies further from the reference than the bound the kernels
        # are held to at this width: 4.0e-3 of the move and more was measured, 3.2e-3 at width 8. The tests above
        # therefore notice a kernel that does not round.
        case = Case(16, 2, 2, steps=0)
        rate = 1.0e-2
        expected = case.expected(rate)[0]
        a, b, c = MUON_COEFFICIENTS
        for name in case.optimizers.muon_names:
            gradient = case.gradient[name] * F(1.0 / case.batch_size)
            tall = gradient.shape[0] > gradient.shape[1]
            x = (gradient.T if tall else gradient).astype(np.float64)
            x /= np.sqrt(np.sum(np.square(x)))
            for _ in range(MUON_STEPS):
                gram = x @ x.T
                x = a * x + (b * gram + c * gram @ gram) @ x
            factor = rate * 0.2 * math.sqrt(max(gradient.shape))
            unrounded = case.arrays[name] * (1.0 - rate * case.weight_decay) - factor * (x.T if tall else x)
            move = np.abs(expected[name] - case.arrays[name]).max()
            self.assertGreater(np.abs(unrounded - expected[name]).max(), 10.0 * NARROW_MUON_BOUND * move, name)

    def test_the_decay_of_the_default_schedule_is_below_the_resolution_of_fp32(self):
        # Without a gradient only the decay could move a parameter. At the largest rate of the default schedule,
        # 1e-4, the decay 1e-6 gives the factor 1 - 1e-10, which is 1 in FP32; the factor differs from 1 once
        # rate times decay exceeds 2^-25, here at a rate of 0.05.
        for rate, decays in ((1.0e-4, False), (5.0e-2, True)):
            with self.subTest(rate=rate):
                case = Case(16, 1, 4, steps=0, weight_decay=1.0e-6)
                case.gradients.zero_()
                for _ in range(20):
                    case.optimizers.step(rate)
                after = case.layout.arrays(case.parameters.numpy())
                changed = [name for name, array in case.arrays.items() if not np.array_equal(after[name], array)]
                self.assertEqual(changed, list(case.arrays) if decays else [])

    def test_a_step_repeats_bit_for_bit(self):
        first, second = Case(16, 2, 5, steps=4), Case(16, 2, 5, steps=4)
        for _ in range(3):
            first.optimizers.step(3.0e-3)
            second.optimizers.step(3.0e-3)
        np.testing.assert_array_equal(first.parameters.numpy(), second.parameters.numpy())
        for key, value in first.optimizers.state().items():
            np.testing.assert_array_equal(second.optimizers.state()[key], value, err_msg=key)

    def test_a_restored_state_continues_like_the_run_it_was_taken_from(self):
        whole, resumed = Case(16, 1, 6, steps=0), Case(16, 1, 6, steps=0)
        gradients = [
            whole.layout.buffer({name: array * F(scale) for name, array in whole.gradient.items()})
            for scale in (1.0, -0.5, 2.0, 0.25)
        ]
        for gradient in gradients[:2]:
            whole.gradients.assign(gradient)
            whole.optimizers.step(1.0e-3)
        resumed.parameters.assign(whole.parameters.numpy())
        resumed.optimizers.load_state(whole.optimizers.state())
        for gradient in gradients[2:]:
            for case in (whole, resumed):
                case.gradients.assign(gradient)
                case.optimizers.step(1.0e-3)
        np.testing.assert_array_equal(resumed.parameters.numpy(), whole.parameters.numpy())
        self.assertEqual(resumed.optimizers.steps, 4)

    def test_a_state_that_allows_no_next_step_is_refused_and_changes_nothing(self):
        # The refused states are made from that of another run, so that a part taken from one of them would show.
        case, other = Case(16, 1, 6, steps=3), Case(16, 1, 7, steps=5)
        good, before = other.optimizers.state(), case.optimizers.state()
        self.assertFalse(np.array_equal(good["muon.momentum"], before["muon.momentum"]))

        def changed(name, value):
            vector = good[name].copy()
            # An entry of the optimizer that the vector belongs to: the others hold zeros.
            names = case.optimizers.muon_names if name == "muon.momentum" else case.optimizers.adam_names
            vector[case.layout.slices[names[-1]].start] = value
            return {name: vector}

        for changes, message in (
            ({"steps": np.int64(-1)}, "counts -1 steps"),
            ({"adamw.first": good["adamw.first"][:-1]}, "'adamw.first' needs shape"),
            (changed("muon.momentum", math.nan), "'muon.momentum' holds numbers that are not finite"),
            (changed("muon.momentum", math.inf), "'muon.momentum' holds numbers that are not finite"),
            (changed("adamw.first", -math.inf), "'adamw.first' holds numbers that are not finite"),
            (changed("adamw.second", -1.0e-3), "'adamw.second' holds numbers that are negative or not numbers"),
            (changed("adamw.second", math.nan), "'adamw.second' holds numbers that are negative or not numbers"),
        ):
            with self.subTest(message=message, entries=list(changes)):
                with self.assertRaisesRegex(ValueError, message):
                    case.optimizers.load_state({**good, **changes})
                after = case.optimizers.state()
                for key, value in before.items():
                    np.testing.assert_array_equal(after[key], value, err_msg=key)
        case.optimizers.load_state(good)
        self.assertEqual(case.optimizers.steps, 5)

    def test_an_infinite_second_moment_is_restored_and_rests_its_parameter(self):
        # The square of a gradient beyond the root of the FP32 range leaves such a moment in a run.
        case = Case(16, 1, 8, steps=2, weight_decay=0.0)
        name = "output_norm.bias"
        self.assertIn(name, case.optimizers.adam_names)
        entry = case.layout.slices[name].start + 3
        state = case.optimizers.state()
        state["adamw.second"][entry] = math.inf
        case.optimizers.load_state(state)
        case.optimizers.step(1.0e-2)
        moved = case.layout.arrays(case.parameters.numpy())[name] != case.arrays[name]
        np.testing.assert_array_equal(moved, np.arange(16) != 3)
        self.assertTrue(np.isfinite(case.parameters.numpy()).all())
        self.assertEqual(case.optimizers.state()["adamw.second"][entry], math.inf)


if __name__ == "__main__":
    unittest.main()
