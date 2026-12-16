# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""CPU perceptron validation against a float64 reference."""

import math
import os
import subprocess
import sys
import tempfile
import unittest
import warnings

import numpy as np
import warp as wp

from newton_solver_fem import Float32MLP, TensorCoreMLP
from newton_solver_fem._src import tensor_cores
from newton_solver_fem._src.tensor_cores import mlp as mlp_module

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")
ACTIVATIONS = ("silu", "gelu", "relu", "tanh")

# Layer sizes from the inputs to the outputs: one to four layers, sizes that are multiples of 16, sizes that are
# not, and sizes of one.
ARCHITECTURES = (
    (1, 1),
    (5, 3),
    (16, 16),
    (6, 64, 3),
    (9, 7, 2),
    (6, 64, 64, 3),
    (33, 17, 100, 1),
    (16, 128, 128, 128, 16),
    (3, 20, 50, 130, 7),
)

FLOAT32_TOLERANCE = 2.4e-5

# Entries before and behind every array of the memory tests that must keep their fill; rows for an array of rows.
GUARD = 2048

ERF = np.vectorize(math.erf)
FUNCTIONS = {
    "silu": lambda u: u / (1.0 + np.exp(-u)),
    "gelu": lambda u: 0.5 * u * (1.0 + ERF(u / math.sqrt(2.0))),
    "relu": lambda u: np.maximum(u, 0.0),
    "tanh": np.tanh,
}


def reference(layers, activation: str, x: np.ndarray) -> np.ndarray:
    """The perceptron in float64: ``layers`` applied to the rows ``x``, ``activation`` between them."""
    hidden = np.asarray(x, dtype=np.float64)
    # exp(-u) of a large negative u is infinite, and the SiLU of it the zero it should be.
    with np.errstate(over="ignore"):
        for index, (weight, bias) in enumerate(layers):
            hidden = hidden @ np.asarray(weight, dtype=np.float64).T + bias
            if index < len(layers) - 1:
                hidden = FUNCTIONS[activation](hidden)
    return hidden


def random_layers(rng: np.random.Generator, sizes) -> list[tuple[np.ndarray, np.ndarray]]:
    """Layers of ``sizes`` whose activations stay of order one for inputs of order one."""
    return [
        (rng.standard_normal((outputs, inputs)) * math.sqrt(2.0 / inputs), 0.1 * rng.standard_normal(outputs))
        for inputs, outputs in zip(sizes[:-1], sizes[1:], strict=True)
    ]


def random_rows(rng: np.random.Generator, rows: int, columns: int) -> np.ndarray:
    return rng.standard_normal((rows, columns)).astype(np.float32)


def evaluate(mlp, x: np.ndarray) -> np.ndarray:
    """Outputs of ``mlp`` for the rows ``x``; they start at 7, so an entry that is not written shows."""
    inputs = wp.array(x, dtype=wp.float32, device=mlp.device)
    outputs = wp.full((len(x), mlp.sizes[-1]), 7.0, dtype=wp.float32, device=mlp.device)
    mlp.evaluate(inputs, outputs)
    return outputs.numpy()


def root_mean_square(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def difference(outputs: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """``outputs - expected`` in units of the size of the outputs: the larger of one and their root mean square."""
    return (outputs - expected) / max(1.0, root_mean_square(expected))


class GuardedArrays:
    """Makes Warp arrays inside larger allocations whose bytes before and behind the array hold one value."""

    def __init__(self, fill: int):
        self.fill = fill
        self.allocations = []

    def make(self, values: np.ndarray, dtype, device=DEVICE) -> wp.array:
        """``values`` as a Warp array of ``dtype`` with ``GUARD`` entries of the fill on either side of it."""
        values = np.ascontiguousarray(values, dtype=wp.dtype_to_numpy(dtype))
        whole = np.empty((len(values) + 2 * GUARD, *values.shape[1:]), dtype=values.dtype)
        whole.view(np.uint8)[:] = self.fill
        whole[GUARD : GUARD + len(values)] = values
        array = wp.array(whole, dtype=dtype, device=device)
        self.allocations.append((array, len(values)))
        return array[GUARD : GUARD + len(values)]

    def damaged(self) -> list[int]:
        """Indices, in the order of their making, of the arrays with a changed byte before or behind them."""
        found = []
        for index, (array, count) in enumerate(self.allocations):
            content = array.numpy().reshape(len(array), -1).view(np.uint8)
            if (content[:GUARD] != self.fill).any() or (content[GUARD + count :] != self.fill).any():
                found.append(index)
        return found


class TestSupport(unittest.TestCase):
    def test_unavailable_implementation_preserves_selection_api(self):
        self.assertFalse(TensorCoreMLP.is_available())
        self.assertFalse(TensorCoreMLP.is_available("cpu"))
        self.assertFalse(tensor_cores.is_available(wp.get_device("cpu")))
        layers = random_layers(np.random.default_rng(1), (6, 32, 3))
        with self.assertRaisesRegex(ValueError, "TensorCoreMLP.*unavailable.*Use Float32MLP"):
            TensorCoreMLP(layers, "silu", device="cpu")

    def test_import_and_availability_check_compile_no_kernels(self):
        program = """
from pathlib import Path
import warp as wp
from newton_solver_fem import Float32MLP, TensorCoreMLP

wp.init()
assert not TensorCoreMLP.is_available("cpu")
assert not list(Path(wp.config.kernel_cache_dir).glob("*"))
"""
        with tempfile.TemporaryDirectory() as cache:
            result = subprocess.run(
                [sys.executable, "-c", program],
                capture_output=True,
                text=True,
                timeout=600,
                env=dict(os.environ, WARP_CACHE_PATH=cache),
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class TestArguments(unittest.TestCase):
    """What both classes refuse before they touch a device; ``Float32MLP`` stands for the two."""

    def test_layers_that_are_no_pairs_do_not_chain_or_are_not_finite_are_refused(self):
        rng = np.random.default_rng(3)
        good = random_layers(rng, (4, 8, 2))
        cases = (
            ([], "at least one layer"),
            ([good[0], good[1][0]], r"layers\[1\] must be a pair of a weight and a bias"),
            ([(np.zeros(8), np.zeros(8))], r"layers\[0\] needs a weight of shape \(outputs, inputs\)"),
            ([(np.zeros((8, 4)), np.zeros(7))], r"layers\[0\] needs .* got \(8, 4\) and \(7,\)"),
            ([(np.zeros((0, 4)), np.zeros(0))], r"layers\[0\] needs .* got \(0, 4\) and \(0,\)"),
            ([good[0], (np.zeros((2, 9)), np.zeros(2))], r"layers\[1\] takes 9 inputs, but layers\[0\] gives 8"),
            ([good[0], (np.full((2, 8), np.nan), np.zeros(2))], r"layers\[1\] has a weight or a bias that is not"),
            ([(np.zeros((8, 4)), np.full(8, np.inf)), good[1]], r"layers\[0\] has a weight or a bias that is not"),
            # Finite in float64 and infinite as the float32 that sums and biases are.
            ([(np.full((8, 4), 1.0e39), np.zeros(8))], r"layers\[0\] has a weight or a bias beyond the float32"),
            ([good[0], (good[1][0], np.array([0.0, -1.0e39]))], r"layers\[1\] has a weight or a bias beyond the"),
        )
        for layers, message in cases:
            for network_class in (Float32MLP, TensorCoreMLP):
                # The refusal comes before NumPy's overflow warning.
                with self.subTest(message=message, network=network_class.__name__), warnings.catch_warnings():
                    warnings.simplefilter("error")
                    with self.assertRaisesRegex(ValueError, message):
                        network_class(layers, device=DEVICE)
        # The largest float32 value is taken.
        largest = float(np.finfo(np.float32).max)
        Float32MLP([(np.zeros((8, 4)), np.full(8, largest))], device=DEVICE)

    def test_an_unknown_activation_is_refused_with_the_known_ones(self):
        layers = random_layers(np.random.default_rng(4), (4, 8, 2))
        self.assertEqual(mlp_module.ACTIVATIONS, ACTIVATIONS)
        for name in ("SiLU", "sigmoid", None, 0):
            for network_class in (Float32MLP, TensorCoreMLP):
                message = f"one of 'silu', 'gelu', 'relu', 'tanh', got {name!r}"
                with self.subTest(activation=name, network=network_class.__name__):
                    with self.assertRaisesRegex(ValueError, message):
                        network_class(layers, name, device=DEVICE)

    def test_the_layers_are_copied_and_the_sizes_kept(self):
        rng = np.random.default_rng(5)
        layers = random_layers(rng, (4, 8, 2))
        x = random_rows(rng, 9, 4)
        mlp = Float32MLP(layers, "tanh", device=DEVICE)
        self.assertEqual((mlp.sizes, mlp.activation, mlp.device), ((4, 8, 2), "tanh", wp.get_device(DEVICE)))
        expected = reference(layers, "tanh", x)
        for weight, bias in layers:
            weight[:] = 0.0
            bias[:] = 0.0
        self.assertLess(np.abs(difference(evaluate(mlp, x), expected)).max(), FLOAT32_TOLERANCE)

    def test_arrays_of_another_type_shape_or_device_are_refused(self):
        rng = np.random.default_rng(6)
        mlp = Float32MLP(random_layers(rng, (4, 8, 4)), device=DEVICE)

        def array(shape, dtype=wp.float32, device=DEVICE):
            return wp.zeros(shape, dtype=dtype, device=device)

        inputs, outputs = array((9, 4)), array((9, 4))
        wide = array((9, 8))
        cases = [
            ((inputs.numpy(), outputs), "'inputs' must be a two-dimensional Warp array of float32"),
            ((array((9, 4), wp.float64), outputs), "'inputs' must be a two-dimensional Warp array of float32"),
            ((inputs, array(36)), "'outputs' must be a two-dimensional Warp array of float32"),
            ((array((9, 5)), outputs), r"'inputs' must have the shape \(rows, 4\) .* got \(9, 5\)"),
            ((array((0, 4)), array((0, 4))), r"'inputs' must have the shape \(rows, 4\) with at least one row"),
            ((inputs, array((8, 4))), "The outputs need the 9 rows of the inputs, got 8"),
            ((inputs, inputs), "buffer of their own"),
            ((wide[:, ::2], outputs), f"'inputs' must be contiguous and live on {DEVICE}"),
        ]
        for arrays, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                mlp.evaluate(*arrays)
        mlp.evaluate(inputs, outputs)

    def test_rows_of_one_buffer_are_refused_where_they_overlap_and_evaluated_where_they_are_neighbours(self):
        rng = np.random.default_rng(25)
        layers = random_layers(rng, (4, 8, 4))
        x = random_rows(rng, 9, 4)
        mlp = Float32MLP(layers, device=DEVICE)
        expected = evaluate(mlp, x)
        buffer = wp.zeros((30, 4), dtype=wp.float32, device=DEVICE)
        # Rows 8 to 16 share row 8 with rows 0 to 8, in either role.
        for inputs, outputs in ((buffer[0:9], buffer[8:17]), (buffer[8:17], buffer[0:9])):
            with self.subTest(network=Float32MLP.__name__), self.assertRaisesRegex(ValueError, "of their own"):
                mlp.evaluate(inputs, outputs)
        # Rows 9 to 17 start where rows 0 to 8 end.
        for inputs, outputs in ((buffer[0:9], buffer[9:18]), (buffer[9:18], buffer[0:9])):
            inputs.assign(x)
            mlp.evaluate(inputs, outputs)
            np.testing.assert_array_equal(outputs.numpy(), expected)


class TestFloat32MLP(unittest.TestCase):
    def test_vec3_views_supply_input_and_output_rows_without_copying(self):
        rng = np.random.default_rng(11)
        layers = random_layers(rng, (3, 32, 3))
        x = random_rows(rng, 17, 3)
        inputs = wp.array(x, dtype=wp.vec3, device=DEVICE)
        outputs = wp.zeros(len(x), dtype=wp.vec3, device=DEVICE)
        rows, result = inputs.view(wp.float32), outputs.view(wp.float32)
        self.assertEqual((rows.ptr, result.ptr), (inputs.ptr, outputs.ptr))
        Float32MLP(layers, device=DEVICE).evaluate(rows, result)
        expected = reference(layers, "silu", x)
        self.assertLess(np.abs(difference(outputs.numpy(), expected)).max(), FLOAT32_TOLERANCE)

    def test_the_outputs_equal_the_float64_reference_for_these_sizes_activations_and_row_counts(self):
        rng = np.random.default_rng(7)
        worst = 0.0
        for sizes in ARCHITECTURES:
            for activation in ACTIVATIONS:
                layers = random_layers(rng, sizes)
                mlp = Float32MLP(layers, activation, device=DEVICE)
                for rows in (1, 17, 2051):
                    with self.subTest(sizes=sizes, activation=activation, rows=rows):
                        x = random_rows(rng, rows, sizes[0])
                        outputs = evaluate(mlp, x)
                        self.assertEqual(outputs.shape, (rows, sizes[-1]))
                        expected = reference(layers, activation, x)
                        worst = max(worst, float(np.abs(outputs - expected).max()))
                        self.assertLess(np.abs(difference(outputs, expected)).max(), FLOAT32_TOLERANCE)
                        # A zero output would compare nothing.
                        self.assertGreater(np.abs(expected).max(), 0.01)
        self.assertGreater(worst, 0.0)

    def test_values_beyond_the_float16_range_are_evaluated_and_a_nan_stays_in_its_row(self):
        rng = np.random.default_rng(8)
        for activation in ACTIVATIONS:
            with self.subTest(activation=activation):
                layers = random_layers(rng, (5, 12, 3))
                x = random_rows(rng, 9, 5)
                x[2, 1] = 1.0e5
                x[4, 3] = np.nan
                outputs = evaluate(Float32MLP(layers, activation, device=DEVICE), x)
                expected = reference(layers, activation, np.delete(x, 4, axis=0))
                np.testing.assert_allclose(np.delete(outputs, 4, axis=0), expected, rtol=1.0e-5, atol=1.0e-5)
                self.assertTrue(np.isnan(outputs[4]).all())

    def test_another_number_of_rows_is_evaluated_after_the_first(self):
        rng = np.random.default_rng(9)
        layers = random_layers(rng, (6, 20, 20, 3))
        mlp = Float32MLP(layers, "gelu", device=DEVICE)
        for rows in (5, 300, 5, 1):
            with self.subTest(rows=rows):
                x = random_rows(rng, rows, 6)
                expected = reference(layers, "gelu", x)
                self.assertLess(np.abs(difference(evaluate(mlp, x), expected)).max(), FLOAT32_TOLERANCE)

    def test_evaluations_stay_inside_their_arrays_and_repeat_bit_for_bit(self):
        rng = np.random.default_rng(10)
        for sizes in ((5, 3), (33, 17, 100, 1)):
            layers = random_layers(rng, sizes)
            for rows in (1, 33):
                with self.subTest(sizes=sizes, rows=rows):
                    x = random_rows(rng, rows, sizes[0])
                    plain = evaluate(Float32MLP(layers, "silu", device=DEVICE), x)
                    for fill in (0, 255):
                        guarded = GuardedArrays(fill)
                        inputs = guarded.make(x, wp.float32)
                        outputs = guarded.make(np.full((rows, sizes[-1]), 7.0), wp.float32)
                        # The arrays of the object lie between guards as well. Those of the hidden activations
                        # start as the fill, a NaN where it is 255: an entry read before it is written would show.
                        mlp = Float32MLP(layers, "silu", device=DEVICE)
                        mlp._layers = [
                            (guarded.make(weight.numpy(), wp.float32), guarded.make(bias.numpy(), wp.float32))
                            for weight, bias in mlp._layers
                        ]
                        unwritten = np.full(4, fill, dtype=np.uint8).view(np.float32)[0]
                        mlp._hidden[rows] = [
                            guarded.make(np.full((rows, units), unwritten), wp.float32) for units in sizes[1:-1]
                        ]
                        for _ in range(3):
                            outputs.fill_(7.0)
                            mlp.evaluate(inputs, outputs)
                            np.testing.assert_array_equal(outputs.numpy(), plain, err_msg=f"fill {fill}")
                        # The evaluations kept those arrays.
                        self.assertEqual(list(mlp._hidden), [rows])
                        self.assertEqual(guarded.damaged(), [], f"fill {fill}")


if __name__ == "__main__":
    unittest.main()
