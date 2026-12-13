# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Every kind of step of a stage on tensor cores follows its float64 definition, at two sizes each.

The networks here are declared as ``tensor_cores/stage.py`` describes and are neither the perceptron nor the
optimizer network: the worked example of the documents (linear, GELU, linear, LayerNorm, residual), a graph
network of two stages with stored rows, neighbour means and a mean over all rows, a layer wider than the registers
and a stage whose inputs a Warp kernel computes, with the reductions over a warp such a kernel can use. Also here:
the bits that the order of an addition right behind a layer decides, what the guard of the float16 range does at
each place where a value is rounded, and what the generator, ``Stage`` and ``Stage.bind`` refuse.
"""

import itertools
import math
import os
import unittest
import warnings
from unittest import mock

import numpy as np
import warp as wp

from newton_solver_fem._src import tensor_cores
from newton_solver_fem._src.tensor_cores import stage

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")
AVAILABLE = tensor_cores.is_available(DEVICE)
NEEDS_TENSOR_CORES = "The tensor-core kernels need a CUDA device for which Warp compiles sm_80 or newer."

# Bounds in units of the size of the outputs (``difference``): about four times the largest difference and three
# times the largest root mean square that the cases of this file showed against float64 on an NVIDIA GB10 with
# Warp 1.20.0, which were 3.3e-3 and 9.8e-4. The differences are float16 rounding of weights and operands.
PEAK_TOLERANCE = 1.4e-2
RMS_TOLERANCE = 3.2e-3

ERF = np.vectorize(math.erf)
FUNCTIONS = {
    "silu": lambda u: u / (1.0 + np.exp(-u)),
    "gelu": lambda u: 0.5 * u * (1.0 + ERF(u / math.sqrt(2.0))),
    "relu": lambda u: np.maximum(u, 0.0),
    "tanh": np.tanh,
}

# The worked example of docs/method.md and of the docstring of stage.py: per row
# y = h + norm(W2 gelu(W1 h + b1) + b2) with h = W0 x + b0 and a LayerNorm with gain and offset.
EXAMPLE_STEPS = (
    ("input", 12),
    ("linear", "embed"),
    ("keep",),
    ("linear", "hidden"),
    ("gelu",),
    ("linear", "back"),
    ("layer_norm", "norm"),
    ("add",),
    ("output", 32),
)


def float64_stages(stages, parameters, x, sources=None, epsilon=stage.LAYER_NORM_EPSILON) -> dict:
    """The stages in float64 NumPy, one after the other: ``outputs``, the mean ``pooled`` and the slots ``stored``.

    ``sources[i]`` lists the rows whose mean a ``"neighbour_mean"`` step gives row ``i``; an empty list gives zero.
    """
    result = {"stored": {}}
    for steps in stages:
        value = kept = None
        for step in steps:
            kind, *arguments = (step,) if isinstance(step, str) else step
            if kind in ("input", "lanes"):
                value = np.asarray(x, dtype=np.float64)
            elif kind == "neighbour_mean":
                rows = result["stored"][arguments[0]]
                value = np.stack([rows[list(s)].mean(axis=0) if len(s) else 0.0 * rows[0] for s in sources])
            elif kind == "linear":
                weight = np.asarray(parameters[f"{arguments[0]}.weight"], dtype=np.float64)
                value = value @ weight.T + parameters[f"{arguments[0]}.bias"]
            elif kind in FUNCTIONS:
                value = FUNCTIONS[kind](value)
            elif kind == "layer_norm":
                value = value - value.mean(axis=1, keepdims=True)
                value = value / np.sqrt(np.square(value).mean(axis=1, keepdims=True) + epsilon)
                if arguments:
                    value = value * parameters[f"{arguments[0]}.weight"] + parameters[f"{arguments[0]}.bias"]
            elif kind == "keep":
                kept = value
            elif kind == "add":
                value = value + (result["stored"][arguments[0]] if arguments else kept)
            elif kind == "store":
                result["stored"][arguments[0]] = value
            elif kind == "pool":
                result["pooled"] = value.mean(axis=0)
            elif kind == "output":
                result["outputs"] = value[:, : arguments[0]]
            else:
                raise ValueError(kind)
    return result


def layer(rng, parameters: dict, name: str, inputs: int, outputs: int) -> None:
    """A layer whose outputs stay of order one for inputs of order one."""
    parameters[f"{name}.weight"] = rng.standard_normal((outputs, inputs)) * math.sqrt(1.0 / inputs)
    parameters[f"{name}.bias"] = 0.1 * rng.standard_normal(outputs)


def norm(rng, parameters: dict, name: str, columns: int) -> None:
    parameters[f"{name}.weight"] = rng.uniform(0.5, 1.5, columns)
    parameters[f"{name}.bias"] = 0.2 * rng.standard_normal(columns)


def example_parameters(rng, inputs: int = 12, width: int = 32, hidden: int = 48) -> dict:
    parameters = {}
    layer(rng, parameters, "embed", inputs, width)
    layer(rng, parameters, "hidden", width, hidden)
    layer(rng, parameters, "back", hidden, width)
    norm(rng, parameters, "norm", width)
    return parameters


def rows_of(rng, rows: int, columns: int) -> np.ndarray:
    return rng.standard_normal((rows, columns)).astype(np.float32)


def run(steps, parameters, x: np.ndarray, **options) -> np.ndarray:
    """The outputs of one stage that reads ``x``; they start at 7, so an entry that is not written shows."""
    network = tensor_cores.Stage(steps, parameters, device=DEVICE, **options)
    columns = next(step[1] for step in steps if step[0] == "output")
    outputs = wp.full((len(x), columns), 7.0, dtype=wp.float32, device=DEVICE)
    network.bind(len(x), inputs=wp.array(x, dtype=wp.float32, device=DEVICE), outputs=outputs)
    network.launch()
    return outputs.numpy()


def difference(outputs: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """``outputs - expected`` in units of the size of the outputs: the larger of one and their root mean square."""
    return (outputs - expected) / max(1.0, float(np.sqrt(np.mean(np.square(expected)))))


@wp.kernel(enable_backward=False)
def _pooled_means(pool: wp.array[wp.int64], rows: int, means: wp.array[wp.float32]):
    column = wp.tid()
    means[column] = tensor_cores.pooled_mean(pool, column, rows)


@wp.kernel(enable_backward=False)
def _warp_reductions(x: wp.array[wp.float32], sums: wp.array[wp.float32], largest: wp.array[wp.float32]):
    tid = wp.tid()
    sums[tid] = tensor_cores.warp_sum(x[tid])
    largest[tid] = tensor_cores.warp_max(x[tid])


def hand_over(x: wp.array2d[wp.float32], arrays: tensor_cores.StageArrays):
    """Body of a kernel that computes the inputs of a ``"lanes"`` step: here it only reads them from ``x``."""
    tid = wp.tid()
    values = tensor_cores.vec8()
    for i in range(8):
        row = tensor_cores.lane_row(tid, i)
        column = tensor_cores.lane_column(tid, i)
        if row < x.shape[0] and column < x.shape[1]:
            values[i] = x[row, column]
    tensor_cores.run_lanes(values, arrays, tid)


def hand_over_filled(x: wp.array2d[wp.float32], beside: float, below: float, arrays: tensor_cores.StageArrays):
    """Like ``hand_over``, with ``beside`` in the columns the step does not have and ``below`` in the rows past the last."""
    tid = wp.tid()
    values = tensor_cores.vec8()
    for i in range(8):
        row = tensor_cores.lane_row(tid, i)
        column = tensor_cores.lane_column(tid, i)
        values[i] = beside
        if row >= x.shape[0]:
            values[i] = below
        elif column < x.shape[1]:
            values[i] = x[row, column]
    tensor_cores.run_lanes(values, arrays, tid)


class TestWarpReductionsOnTheCPU(unittest.TestCase):
    def test_a_launch_without_warps_gets_its_own_value(self):
        values = np.arange(1.0, 65.0, dtype=np.float32)
        x = wp.array(values, dtype=wp.float32, device="cpu")
        sums, largest = (wp.zeros(len(values), dtype=wp.float32, device="cpu") for _ in range(2))
        wp.launch(_warp_reductions, len(values), [x, sums, largest], device="cpu")
        np.testing.assert_array_equal(sums.numpy(), values)
        np.testing.assert_array_equal(largest.numpy(), values)


@unittest.skipUnless(AVAILABLE, NEEDS_TENSOR_CORES)
class TestSteps(unittest.TestCase):
    def assert_follows(self, outputs: np.ndarray, expected: np.ndarray, label: str = "") -> None:
        self.assertEqual(outputs.shape, expected.shape, label)
        self.assertLess(np.abs(difference(outputs, expected)).max(), PEAK_TOLERANCE, label)
        self.assertLess(float(np.sqrt(np.mean(np.square(difference(outputs, expected))))), RMS_TOLERANCE, label)
        # Outputs of zero would not pass the first bound.
        self.assertGreater(np.abs(expected).max(), PEAK_TOLERANCE, label)

    def test_linear_layers_with_each_activation_follow_float64_at_two_sizes(self):
        rng = np.random.default_rng(1)
        for (inputs, units, outputs), activation in ((s, a) for s in ((5, 24, 3), (40, 112, 16)) for a in FUNCTIONS):
            steps = (("input", inputs), ("linear", "first"), (activation,), ("linear", "last"), ("output", outputs))
            parameters = {}
            layer(rng, parameters, "first", inputs, units)
            layer(rng, parameters, "last", units, outputs)
            for rows in (1, 17, 1000):
                with self.subTest(sizes=(inputs, units, outputs), activation=activation, rows=rows):
                    x = rows_of(rng, rows, inputs)
                    expected = float64_stages([steps], parameters, x)["outputs"]
                    self.assert_follows(run(steps, parameters, x), expected)
        # A bare string names an activation as well, and an activation can stand before the first layer.
        steps = (("input", 5), "tanh", ("linear", "first"), "silu", ("linear", "last"), ("output", 3))
        parameters = {}
        layer(rng, parameters, "first", 5, 24)
        layer(rng, parameters, "last", 24, 3)
        x = 2.0 * rows_of(rng, 100, 5)
        self.assert_follows(run(steps, parameters, x), float64_stages([steps], parameters, x)["outputs"])

    def test_a_layer_norm_with_and_without_gain_follows_float64_at_two_sizes(self):
        rng = np.random.default_rng(2)
        for width, named in ((w, n) for w in (16, 48) for n in (False, True)):
            normalise = ("layer_norm", "norm") if named else ("layer_norm",)
            steps = (("input", 7), ("linear", "first"), normalise, ("linear", "last"), ("output", 5))
            parameters = {}
            layer(rng, parameters, "first", 7, width)
            layer(rng, parameters, "last", width, 5)
            norm(rng, parameters, "norm", width)
            for rows in (1, 16, 333):
                with self.subTest(width=width, named=named, rows=rows):
                    x = rows_of(rng, rows, 7)
                    expected = float64_stages([steps], parameters, x)["outputs"]
                    self.assert_follows(run(steps, parameters, x), expected)
            # The gain and the offset are part of the function, and so is the epsilon of the variance.
            if named:
                plain = dict(parameters)
                plain["norm.weight"], plain["norm.bias"] = np.ones(width), np.zeros(width)
                changed = float64_stages([steps], plain, x)["outputs"]
                self.assertGreater(np.abs(changed - expected).max(), 0.1)
        # The variance offset is the one given: rows of variance 1e-4 with an offset of 1e-2 and with the usual 1e-5.
        small = dict(parameters)
        small["first.weight"], small["first.bias"] = 0.0 * parameters["first.weight"], 1.0e-2 * rng.standard_normal(48)
        expected = float64_stages([steps], small, x, epsilon=1.0e-2)["outputs"]
        self.assert_follows(run(steps, small, x, epsilon=1.0e-2), expected)
        usual = float64_stages([steps], small, x)["outputs"]
        self.assertGreater(np.abs(usual - expected).max(), 0.1)
        self.assert_follows(run(steps, small, x), usual)

    def test_the_worked_example_with_a_residual_follows_float64_at_two_sizes(self):
        rng = np.random.default_rng(3)
        for inputs, width, hidden in ((12, 32, 48), (20, 64, 80)):
            steps = (("input", inputs), *EXAMPLE_STEPS[1:-1], ("output", width))
            parameters = example_parameters(rng, inputs, width, hidden)
            for rows in (1, 15, 16, 17, 1000, 8965):
                with self.subTest(sizes=(inputs, width, hidden), rows=rows):
                    x = rows_of(rng, rows, inputs)
                    outputs = run(steps, parameters, x)
                    self.assert_follows(outputs, float64_stages([steps], parameters, x)["outputs"])
                    # The same rows again give the same bits.
                    np.testing.assert_array_equal(run(steps, parameters, x), outputs)
        # A NaN in one row makes that row NaN and no other; so does a value beyond the float16 range.
        for value in (np.nan, np.inf, 7.0e4):
            x[5, 3] = value
            changed = run(steps, parameters, x)
            self.assertTrue(np.isnan(changed[5]).all(), value)
            np.testing.assert_array_equal(np.delete(changed, 5, axis=0), np.delete(outputs, 5, axis=0))

    def test_a_kept_value_is_added_behind_a_layer_and_is_the_float32_input_behind_the_input(self):
        rng = np.random.default_rng(4)
        for inputs, width in ((9, 32), (30, 80)):
            steps = (
                ("input", inputs),
                ("linear", "embed"),
                "keep",
                "silu",
                ("linear", "square"),
                "add",
                ("output", width),
            )
            parameters = {}
            layer(rng, parameters, "embed", inputs, width)
            layer(rng, parameters, "square", width, width)
            x = rows_of(rng, 500, inputs)
            with self.subTest(sizes=(inputs, width)):
                self.assert_follows(run(steps, parameters, x), float64_stages([steps], parameters, x)["outputs"])
        # Kept behind "input", the value is the float32 input and not its float16 rounding: with a layer of
        # zeros the outputs are the inputs, bit for bit.
        steps = (("input", 16), ("keep",), ("linear", "zero"), ("add",), ("output", 16))
        x = rows_of(rng, 100, 16)
        self.assertTrue((x != x.astype(np.float16).astype(np.float32)).any())
        outputs = run(steps, {"zero.weight": np.zeros((16, 16)), "zero.bias": np.zeros(16)}, x)
        np.testing.assert_array_equal(outputs, x)

    def test_a_layer_wider_than_the_registers_follows_float64_with_each_activation_at_two_sizes(self):
        rng = np.random.default_rng(5)
        for units, activation in itertools.product((300, 512), FUNCTIONS):
            self.assertGreater(units, stage.MAX_WIDTH)
            steps = (("input", 16), ("linear", "wide"), (activation,), ("linear", "narrow"), ("output", 16))
            parameters = {}
            layer(rng, parameters, "wide", 16, units)
            layer(rng, parameters, "narrow", units, 16)
            x = rows_of(rng, 700, 16)
            with self.subTest(units=units, activation=activation):
                expected = float64_stages([steps], parameters, x)["outputs"]
                self.assert_follows(run(steps, parameters, x), expected)
                # The activation is part of the function: another one would not pass the bounds.
                for other in set(FUNCTIONS) - {activation}:
                    changed = float64_stages([(*steps[:2], (other,), *steps[3:])], parameters, x)["outputs"]
                    self.assertGreater(np.abs(difference(changed, expected)).max(), 4.0 * PEAK_TOLERANCE, other)
        # The rows of an "input" can be wider than the registers hold a layer: only its operand is that wide.
        steps = (("input", 300), ("linear", "first"), ("gelu",), ("linear", "last"), ("output", 8))
        parameters = {}
        layer(rng, parameters, "first", 300, 48)
        layer(rng, parameters, "last", 48, 8)
        x = rows_of(rng, 333, 300)
        self.assert_follows(run(steps, parameters, x), float64_stages([steps], parameters, x)["outputs"])

    def test_a_wide_layer_in_chunks_gives_the_bits_of_the_layer_kept_in_registers(self):
        rng = np.random.default_rng(15)
        steps = (("input", 16), ("linear", "wide"), ("gelu",), ("linear", "narrow"), ("output", 16))
        parameters = {}
        layer(rng, parameters, "wide", 16, 300)
        layer(rng, parameters, "narrow", 300, 16)
        shapes = {name: array.shape for name, array in parameters.items()}
        x = rows_of(rng, 700, 16)
        self.assertIn("chunk", stage.native_source(steps, shapes))
        chunked = run(steps, parameters, x)
        # With a larger bound the generator keeps the 300 units in registers, as it keeps a layer of up to 256.
        with mock.patch.object(stage, "MAX_WIDTH", 304):
            self.assertNotIn("chunk", stage.native_source(steps, shapes))
            whole = run(steps, parameters, x)
        np.testing.assert_array_equal(chunked, whole)
        self.assertGreater(np.abs(whole).max(), PEAK_TOLERANCE)

    def test_an_addition_right_behind_a_layer_starts_the_sums_of_that_layer(self):
        """ "Order of an addition" of ``stage.py``, on rows for which the other order gives other bits.

        Column 0 has the weight 2^15 and column 16, which the second matrix instruction takes, -2^15, and both
        hold the same value: the two products cancel. The added value ``1 + (4 j + 1) 2^-10`` is exact in float16.
        Added before the products it stands beside a sum of about 2^15, whose float32 neighbours lie 2^-8 apart,
        and loses its last 2^-10, a quarter of that distance, by rounding to nearest and by truncation alike;
        added behind the products, which cancel to zero, it would come out whole.
        """
        rng = np.random.default_rng(11)
        x = (1.0 + (4 * rng.integers(0, 255, (50, 32)) + 1) * 2.0**-10).astype(np.float32)
        x[:, 16] = x[:, 0]
        np.testing.assert_array_equal(x, x.astype(np.float16).astype(np.float32))
        weight = np.zeros((32, 32))
        weight[:, 0], weight[:, 16] = 2.0**15, -(2.0**15)
        parameters = {"w.weight": weight, "w.bias": np.zeros(32), "one.weight": np.eye(32), "one.bias": np.zeros(32)}
        before_the_products = x - np.float32(2.0**-10)
        # The kept value.
        steps = (("input", 32), ("keep",), ("linear", "w"), ("add",), ("output", 32))
        np.testing.assert_array_equal(run(steps, parameters, x), before_the_products)
        # The row of a slot, which a stage before stored as it was given: the layer of ones changes nothing.
        stages = [
            tensor_cores.Stage(steps, parameters, device=DEVICE)
            for steps in (
                (("input", 32), ("linear", "one"), ("store", 0)),
                (("input", 32), ("linear", "w"), ("add", 0), ("output", 32)),
            )
        ]
        inputs = wp.array(x, dtype=wp.float32, device=DEVICE)
        stored = tensor_cores.stored_rows(len(x), 32, 1, DEVICE)
        outputs = wp.full(x.shape, 7.0, dtype=wp.float32, device=DEVICE)
        stages[0].bind(len(x), inputs=inputs, stored=stored)
        stages[1].bind(len(x), inputs=inputs, stored=stored, outputs=outputs)
        for network in stages:
            network.launch()
        np.testing.assert_array_equal(outputs.numpy(), before_the_products)
        # An addition that does not stand right behind the layer is taken where it stands: behind the products.
        steps = (("input", 32), ("keep",), ("linear", "w"), ("relu",), ("add",), ("output", 32))
        np.testing.assert_array_equal(run(steps, parameters, x), x)

    def test_a_value_beyond_the_float16_range_is_nan_with_the_guard_and_an_infinity_without(self):
        """Every place where a value becomes the operand of a layer, with weights of one sign.

        An infinite operand then gives sums of one infinity, which no weight of the other sign turns into NaN:
        only the guard does, and a guard that was left out at one of the places would show.
        """
        # The first, the second and the third 16 columns of the rows of an "input".
        parameters = {"a.weight": np.full((8, 40), 2.0**-4), "a.bias": np.zeros(8)}
        steps = (("input", 40), ("linear", "a"), ("output", 8))
        x = np.ones((20, 40), dtype=np.float32)
        # The largest float32 below 65520 still rounds to 65504, the largest float16.
        below = float(np.nextafter(np.float32(65520.0), np.float32(0.0)))
        for guard, column in itertools.product((True, False), (3, 17, 35)):
            for value in (7.0e4, 65520.0, -7.0e4, below):
                faulty = x.copy()
                faulty[5, column] = value
                outputs = run(steps, parameters, faulty, guard=guard)
                with self.subTest(guard=guard, column=column, value=value):
                    np.testing.assert_array_equal(np.delete(outputs, 5, axis=0), 2.5)
                    if value == below:
                        np.testing.assert_array_equal(outputs[5], (65504.0 + 39.0) / 16.0)
                    elif guard:
                        self.assertTrue(np.isnan(outputs[5]).all())
                    else:
                        np.testing.assert_array_equal(outputs[5], math.copysign(math.inf, value))
        # A hidden value, in column 20 of 32, and a unit of a layer wider than the registers, in three of its chunks.
        x = np.ones((20, 16), dtype=np.float32)
        x[5, 2] = 300.0
        steps = (("input", 16), ("linear", "up"), ("relu",), ("linear", "down"), ("output", 4))
        for units, unit in ((32, 20), (300, 5), (300, 70), (300, 299)):
            up = np.full((units, 16), 2.0**-6)
            up[unit, 2] = 300.0
            parameters = {
                "up.weight": up,
                "up.bias": np.zeros(units),
                "down.weight": np.full((4, units), 2.0**-6),
                "down.bias": np.zeros(4),
            }
            guarded, plain = (run(steps, parameters, x, guard=guard) for guard in (True, False))
            with self.subTest(units=units, unit=unit):
                self.assertTrue(np.isnan(guarded[5]).all())
                np.testing.assert_array_equal(plain[5], np.inf)
                np.testing.assert_array_equal(np.delete(guarded, 5, axis=0), np.delete(plain, 5, axis=0))
                self.assertTrue(np.isfinite(np.delete(plain, 5, axis=0)).all())

    def test_a_store_rounds_what_it_writes_and_leaves_the_value_as_it_is(self):
        # Unit c is input c % 16 plus a bias below the float16 spacing; unit 20 is 300 times input 4 instead.
        up = np.zeros((32, 16))
        up[np.arange(32), np.arange(32) % 16] = 1.0
        up[20, 4] = 300.0
        bias = (np.arange(32) + 1.0) * 2.0**-14
        parameters = {"up.weight": up, "up.bias": bias, "zero.weight": np.zeros((32, 1)), "zero.bias": np.zeros(32)}
        first = (("input", 16), ("linear", "up"), ("store", 0), ("output", 32))
        # The layer of zeros adds nothing to the row of the slot.
        second = (("input", 1), ("linear", "zero"), ("add", 0), ("output", 32))
        x = np.ones((20, 16), dtype=np.float32)
        x[5, 4] = 300.0
        # Every sum is exact in float32 but the one of 90,000, which is beyond the float16 range.
        value = (x.astype(np.float64) @ up.T + bias).astype(np.float32)
        self.assertEqual(value[5, 20], 90000.0)
        for guard in (True, False):
            stages = [tensor_cores.Stage(steps, parameters, device=DEVICE, guard=guard) for steps in (first, second)]
            stored = tensor_cores.stored_rows(20, 32, 1, DEVICE)
            behind, read = (wp.full((20, 32), 7.0, dtype=wp.float32, device=DEVICE) for _ in range(2))
            stages[0].bind(20, inputs=wp.array(x, dtype=wp.float32, device=DEVICE), stored=stored, outputs=behind)
            stages[1].bind(20, inputs=wp.zeros((20, 1), dtype=wp.float32, device=DEVICE), stored=stored, outputs=read)
            for network in stages:
                network.launch()
            with self.subTest(guard=guard):
                # Behind the store the value goes on in float32, unrounded, the large one included.
                np.testing.assert_array_equal(behind.numpy(), value)
                # The slot holds the float16 rounding, which differs; the large one is NaN there with the guard.
                with np.errstate(over="ignore"):
                    rounded = value.astype(np.float16).astype(np.float32)
                self.assertGreater(np.count_nonzero(rounded != value), 300)
                self.assertEqual(rounded[5, 20], np.inf)
                if guard:
                    rounded[5, 20] = np.nan
                np.testing.assert_array_equal(read.numpy(), rounded)

    def test_a_pool_adds_to_its_sums_until_they_are_set_to_zero(self):
        rng = np.random.default_rng(12)
        steps = (("input", 5), ("linear", "a"), ("layer_norm",), ("pool",), ("linear", "c"), ("output", 2))
        parameters = {}
        layer(rng, parameters, "a", 5, 32)
        layer(rng, parameters, "c", 32, 2)
        network = tensor_cores.Stage(steps, parameters, device=DEVICE)
        rows = 100
        x = rows_of(rng, rows, 5)
        pool = tensor_cores.pool_sums(32, DEVICE)
        outputs = wp.zeros((rows, 2), dtype=wp.float32, device=DEVICE)
        network.bind(rows, inputs=wp.array(x, dtype=wp.float32, device=DEVICE), outputs=outputs, pool=pool)
        means = wp.zeros(32, dtype=wp.float32, device=DEVICE)

        def launched() -> np.ndarray:
            network.launch()
            wp.launch(_pooled_means, len(means), [pool, rows, means], device=DEVICE)
            return means.numpy()

        once = launched()
        self.assertLess(np.abs(once - float64_stages([steps], parameters, x)["pooled"]).max(), RMS_TOLERANCE)
        self.assertGreater(np.abs(once).max(), 10.0 * RMS_TOLERANCE)
        # The stage only adds: launched again, the sums hold the rows twice and the mean is doubled, bit for bit.
        np.testing.assert_array_equal(launched(), 2.0 * once)
        # Whoever launches the stage clears them before.
        pool.zero_()
        np.testing.assert_array_equal(launched(), once)

    def test_what_a_lanes_kernel_leaves_beside_its_columns_and_below_its_rows(self):
        """Five rows of four columns: a lane also holds columns 4 to 15 and the eleven rows that fill the warp."""
        rng = np.random.default_rng(13)
        steps = (("lanes", 4), ("linear", "a"), ("layer_norm",), ("pool",), ("linear", "c"), ("output", 3))
        parameters = {}
        layer(rng, parameters, "a", 4, 32)
        layer(rng, parameters, "c", 32, 3)
        network = tensor_cores.Stage(steps, parameters, device=DEVICE, kernel=hand_over_filled)
        rows = 5
        inputs = wp.array(rows_of(rng, rows, 4), dtype=wp.float32, device=DEVICE)
        outputs = wp.zeros((rows, 3), dtype=wp.float32, device=DEVICE)
        pool = tensor_cores.pool_sums(32, DEVICE)
        network.bind(rows, outputs=outputs, pool=pool)
        means = wp.zeros(32, dtype=wp.float32, device=DEVICE)

        def launched(beside: float, below: float) -> tuple[np.ndarray, np.ndarray]:
            pool.zero_()
            outputs.fill_(7.0)
            arguments = [inputs, beside, below, network.arrays]
            wp.launch(network.kernel, network.threads(rows), arguments, device=DEVICE, block_dim=network.block_dim)
            wp.launch(_pooled_means, len(means), [pool, rows, means], device=DEVICE)
            return outputs.numpy(), means.numpy()

        result, pooled = launched(0.0, 0.0)
        self.assertTrue(np.isfinite(result).all() and np.isfinite(pooled).all())
        self.assertGreater(np.abs(result).max(), PEAK_TOLERANCE)
        # A number within the float16 range in either place reaches no output and no sum.
        for beside, below in ((1000.0, 0.0), (0.0, 1000.0), (-65504.0, 65504.0)):
            with self.subTest(beside=beside, below=below):
                filled, filled_pool = launched(beside, below)
                np.testing.assert_array_equal(filled, result)
                np.testing.assert_array_equal(filled_pool, pooled)
        # A NaN, an infinity or a larger number beside the columns makes every row NaN, and with them the means.
        for beside in (np.nan, np.inf, 7.0e4):
            with self.subTest(beside=beside):
                filled, filled_pool = launched(beside, 0.0)
                self.assertTrue(np.isnan(filled).all() and np.isnan(filled_pool).all())
        # Below the rows it reaches no output, and makes every mean NaN: the sums take the whole warp.
        for below in (np.nan, np.inf, 7.0e4):
            with self.subTest(below=below):
                filled, filled_pool = launched(0.0, below)
                np.testing.assert_array_equal(filled, result)
                self.assertTrue(np.isnan(filled_pool).all())

    def test_two_stages_with_stored_rows_neighbours_and_a_pool_follow_float64_at_two_widths(self):
        rng = np.random.default_rng(6)
        for width in (32, 64):
            # Slot 0 stays unused: a step that took it for its own slot would read zeros.
            first = (("input", 5), ("linear", "a"), ("silu",), ("store", 2), ("layer_norm",), ("store", 1))
            second = (
                ("neighbour_mean", 1, width),
                ("linear", "b"),
                ("add", 2),
                ("relu",),
                ("layer_norm",),
                ("pool",),
                ("linear", "c"),
                ("output", 2),
            )
            parameters = {}
            layer(rng, parameters, "a", 5, width)
            layer(rng, parameters, "b", width, width)
            layer(rng, parameters, "c", width, 2)
            stages = [tensor_cores.Stage(steps, parameters, device=DEVICE) for steps in (first, second)]
            for rows in (1, 16, 17, 100, 1000):
                with self.subTest(width=width, rows=rows):
                    # Lists of zero to seven rows, of odd and of even length.
                    sources = [rng.integers(0, rows, size=rng.integers(0, 8)) for _ in range(rows)]
                    offsets = np.concatenate(([0], np.cumsum([len(s) for s in sources])))
                    x = rows_of(rng, rows, 5)
                    stored = tensor_cores.stored_rows(rows, width, 3, DEVICE)
                    pool = tensor_cores.pool_sums(width, DEVICE)
                    lists = tensor_cores.neighbour_lists(offsets, np.concatenate(sources), DEVICE)
                    outputs = wp.full((rows, 2), 7.0, dtype=wp.float32, device=DEVICE)
                    inputs = wp.array(x, dtype=wp.float32, device=DEVICE)
                    stages[0].bind(rows, inputs=inputs, stored=stored)
                    stages[1].bind(rows, stored=stored, neighbours=lists, pool=pool, outputs=outputs)
                    means = wp.zeros(width, dtype=wp.float32, device=DEVICE)

                    def evaluate(stages=stages, pool=pool, rows=rows, means=means, outputs=outputs):
                        pool.zero_()
                        stages[0].launch()
                        stages[1].launch()
                        wp.launch(_pooled_means, len(means), [pool, rows, means], device=DEVICE)
                        return outputs.numpy(), means.numpy()

                    result, pooled = evaluate()
                    expected = float64_stages([first, second], parameters, x, sources)
                    self.assert_follows(result, expected["outputs"])
                    # A mean over normalised rows: its entries are of order one or below.
                    self.assertLess(np.abs(pooled - expected["pooled"]).max(), RMS_TOLERANCE)
                    self.assertLessEqual(np.abs(pooled).max(), math.sqrt(width))
                    # The sums start from zero: the same launches again give the same bits.
                    again, pooled_again = evaluate()
                    np.testing.assert_array_equal(again, result)
                    np.testing.assert_array_equal(pooled_again, pooled)
                    # A NaN, an infinity and a value beyond the float16 range, in a column that is not the
                    # first, make the row NaN, and the mean over all rows NaN in every column.
                    for value in (np.nan, -np.inf, 3.0e9):
                        faulty = x.copy()
                        faulty[rows // 2, 3] = value
                        inputs.assign(faulty)
                        result, pooled = evaluate()
                        self.assertTrue(np.isnan(result[rows // 2]).all(), value)
                        self.assertTrue(np.isnan(pooled).all(), value)
                    inputs.assign(x)
                    np.testing.assert_array_equal(evaluate()[0], again)

    def test_a_clear_pool_step_of_an_earlier_stage_sets_the_sums_to_zero(self):
        rng = np.random.default_rng(15)
        clearing = (("input", 5), ("clear_pool", 32), ("linear", "a"), ("output", 32))
        pooling = (("input", 5), ("linear", "a"), ("layer_norm",), ("pool",), ("linear", "c"), ("output", 2))
        parameters = {}
        layer(rng, parameters, "a", 5, 32)
        layer(rng, parameters, "c", 32, 2)
        first, second = (tensor_cores.Stage(steps, parameters, device=DEVICE) for steps in (clearing, pooling))
        means = wp.zeros(32, dtype=wp.float32, device=DEVICE)

        def means_after(*launched, pool, rows) -> np.ndarray:
            for one in launched:
                one.launch()
            wp.launch(_pooled_means, len(means), [pool, rows, means], device=DEVICE)
            return means.numpy()

        # The 513 entries are shared among the threads: 32 threads for one row and for 16, 224 for 100 rows, 800
        # for 400.
        for rows in (1, 16, 100, 400):
            with self.subTest(rows=rows):
                x = wp.array(rows_of(rng, rows, 5), dtype=wp.float32, device=DEVICE)
                pool = tensor_cores.pool_sums(32, DEVICE)
                passed, outputs = (wp.zeros((rows, columns), dtype=wp.float32, device=DEVICE) for columns in (32, 2))
                with self.assertRaisesRegex(ValueError, "The steps of this stage need 'pool'"):
                    first.bind(rows, inputs=x, outputs=passed)
                with self.assertRaisesRegex(ValueError, r"'pool' must be .* of shape \(513,\)"):
                    first.bind(rows, inputs=x, outputs=passed, pool=tensor_cores.pool_sums(64, DEVICE))
                first.bind(rows, inputs=x, outputs=passed, pool=pool)
                second.bind(rows, inputs=x, outputs=outputs, pool=pool)
                once = means_after(second, pool=pool, rows=rows)
                self.assertGreater(np.abs(once).max(), 10.0 * RMS_TOLERANCE)
                # Every sum and the count of warps with a NaN behind them hold something else before the step.
                pool.fill_(123456789)
                np.testing.assert_array_equal(means_after(first, second, pool=pool, rows=rows), once)
                # Without the step the sums hold the rows twice.
                np.testing.assert_array_equal(means_after(second, pool=pool, rows=rows), 2.0 * once)

    def test_the_reductions_over_a_warp_give_every_lane_the_sum_and_the_largest_value(self):
        rng = np.random.default_rng(16)
        values = (rng.standard_normal((9, 32)) * 10.0 ** rng.uniform(-3.0, 3.0, (9, 32))).astype(np.float32)
        values[2, 5:9] = np.nan
        values[4] = np.nan
        x = wp.array(values.ravel(), dtype=wp.float32, device=DEVICE)
        # The lanes add in pairs: lane l and lane l ^ 16, then l ^ 8, and so on, which gives every lane the same bits.
        expected = values.copy()
        for mask in (16, 8, 4, 2, 1):
            expected = expected + expected[:, np.arange(32) ^ mask]
        self.assertTrue((expected[0] == expected[0, 0]).all())
        self.assertLess(
            abs(float(expected[0, 0]) - values[0].astype(np.float64).sum()), 1.0e-5 * np.abs(values[0]).sum()
        )
        for block_dim in (32, 96, 256):
            with self.subTest(block_dim=block_dim):
                sums, largest = (wp.full(x.shape, 7.0, dtype=wp.float32, device=DEVICE) for _ in range(2))
                wp.launch(_warp_reductions, len(x), [x, sums, largest], device=DEVICE, block_dim=block_dim)
                np.testing.assert_array_equal(sums.numpy().reshape(9, 32), expected)
                # A NaN is passed over by the largest value, which is NaN only where every lane holds one.
                highest = np.fmax.reduce(values, axis=1)
                self.assertTrue(np.isnan(highest[4]) and not np.isnan(np.delete(highest, 4)).any())
                np.testing.assert_array_equal(largest.numpy().reshape(9, 32), np.repeat(highest[:, None], 32, axis=1))
        # A block size that splits a warp is refused when the kernel is compiled; the compiler prints the reason.
        with self.assertRaisesRegex(Exception, "build failed"):
            wp.launch(_warp_reductions, len(x), [x, sums, largest], device=DEVICE, block_dim=48)

    def test_lanes_that_a_warp_kernel_computes_give_the_bits_of_the_input_step(self):
        rng = np.random.default_rng(7)
        for columns, width in ((9, 32), (16, 48)):
            parameters = {}
            layer(rng, parameters, "first", columns, width)
            layer(rng, parameters, "last", width, 4)
            rest = (("linear", "first"), ("gelu",), ("linear", "last"), ("output", 4))
            lanes = tensor_cores.Stage((("lanes", columns), *rest), parameters, device=DEVICE, kernel=hand_over)
            for rows in (1, 16, 17, 333):
                with self.subTest(columns=columns, rows=rows):
                    x = rows_of(rng, rows, columns)
                    outputs = wp.full((rows, 4), 7.0, dtype=wp.float32, device=DEVICE)
                    lanes.bind(rows, outputs=outputs)
                    inputs = wp.array(x, dtype=wp.float32, device=DEVICE)
                    wp.launch(
                        lanes.kernel,
                        lanes.threads(rows),
                        [inputs, lanes.arrays],
                        device=DEVICE,
                        block_dim=lanes.block_dim,
                    )
                    np.testing.assert_array_equal(outputs.numpy(), run((("input", columns), *rest), parameters, x))
            with self.assertRaisesRegex(RuntimeError, "launched by the kernel that computes them"):
                lanes.launch()

    def test_two_stages_of_the_same_steps_run_the_lanes_kernel_each_was_given(self):
        """Equal steps, parameters, label and kernel name: one source and one Warp module, which holds both kernels."""
        parameters = example_parameters(np.random.default_rng(17))
        rest = (("linear", "embed"), ("output", 4))
        outputs = wp.full((40, 4), 7.0, dtype=wp.float32, device=DEVICE)

        def stage_of(number: float) -> tensor_cores.Stage:
            def hand_over_number(arrays: tensor_cores.StageArrays):
                tensor_cores.run_lanes(tensor_cores.vec8(number), arrays, wp.tid())

            network = tensor_cores.Stage((("lanes", 12), *rest), parameters, device=DEVICE, kernel=hand_over_number)
            network.bind(40, outputs=outputs)
            return network

        def launch(network) -> None:
            outputs.fill_(7.0)
            wp.launch(network.kernel, network.threads(40), [network.arrays], device=DEVICE, block_dim=network.block_dim)

        one, two = (run((("input", 12), *rest), parameters, np.full((40, 12), n, np.float32)) for n in (1.0, 2.0))
        first = stage_of(1.0)
        with wp.ScopedCapture(device=DEVICE) as capture:
            launch(first)
        second = stage_of(2.0)
        launch(second)
        np.testing.assert_array_equal(outputs.numpy(), two)
        # The first stage still runs its own kernel, from the graph recorded before the second was made and launched.
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(outputs.numpy(), one)
        launch(first)
        np.testing.assert_array_equal(outputs.numpy(), one)

    def test_a_recorded_stage_replays_with_new_inputs_like_the_eager_one(self):
        rng = np.random.default_rng(8)
        parameters = example_parameters(rng)
        network = tensor_cores.Stage(EXAMPLE_STEPS, parameters, device=DEVICE)
        inputs = wp.array(rows_of(rng, 1000, 12), dtype=wp.float32, device=DEVICE)
        outputs = wp.zeros((1000, 32), dtype=wp.float32, device=DEVICE)
        network.bind(1000, inputs=inputs, outputs=outputs)
        with wp.ScopedCapture(device=DEVICE) as capture:
            network.launch()
        for _ in range(2):
            x = rows_of(rng, 1000, 12)
            inputs.assign(x)
            outputs.zero_()
            wp.capture_launch(capture.graph)
            np.testing.assert_array_equal(outputs.numpy(), run(EXAMPLE_STEPS, parameters, x))


class TestRefusals(unittest.TestCase):
    SHAPES = {
        "a.weight": (32, 5),
        "a.bias": (32,),
        "b.weight": (32, 32),
        "b.bias": (32,),
        "odd.weight": (24, 5),
        "odd.bias": (24,),
        "wide.weight": (300, 32),
        "wide.bias": (300,),
        "narrow.weight": (32, 300),
        "narrow.bias": (32,),
        "norm.weight": (32,),
        "norm.bias": (32,),
        "short.weight": (32, 5),
        "short.bias": (31,),
        "grow.weight": (64, 32),
        "grow.bias": (64,),
        "a40.weight": (40, 5),
        "a40.bias": (40,),
        "b48.weight": (48, 40),
        "b48.bias": (48,),
        "flat.weight": (32,),
        "flat.bias": (32,),
        "empty.weight": (0, 32),
        "empty.bias": (0,),
    }

    def test_steps_that_do_not_fit_are_refused_with_the_reason(self):
        start = (("input", 5), ("linear", "a"))
        cases = (
            ((("linear", "a"), ("output", 32)), 'begins with "input", "lanes" or "neighbour_mean", got \'linear\''),
            ((("input", 0), ("linear", "a"), ("output", 1)), "needs at least one column, got 0"),
            ((("lanes", 17), ("linear", "a"), ("output", 1)), 'A "lanes" step hands over at most 16 columns, got 17'),
            ((*start, ("input", 5), ("output", 32)), 'The step "input" can only be the first of a stage'),
            ((*start, ("lanes", 5), ("output", 32)), 'The step "lanes" can only be the first of a stage'),
            ((*start, ("linear", "missing"), ("output", 32)), "names the parameter 'missing.weight'"),
            ((("input", 6), ("linear", "a"), ("output", 32)), "The layer 'a' takes 5 columns .* it is given 6 columns"),
            ((("input", 5), ("linear", "short"), ("output", 32)), r"The layer 'short' .* bias of shape \(31,\)"),
            ((("input", 5), ("linear", "odd"), ("layer_norm",), ("output", 24)), "multiple of 16, got 24"),
            ((*start, ("layer_norm", "odd"), ("output", 32)), r"gain and the offset of 'odd' need the shape \(32,\)"),
            ((*start, ("add",), ("output", 32)), 'An "add" needs a "keep" before it .*, here 32; there is none'),
            (
                (("input", 5), ("keep",), ("linear", "a"), ("silu",), ("add",), ("output", 32)),
                'An "add" needs a "keep"',
            ),
            ((("input", 5), ("linear", "odd"), ("store", 0)), "multiple of 32, got 24"),
            ((*start, ("store", -1)), "A slot is named by a number from zero on, got -1"),
            ((*start, ("store", "hidden")), "A slot is named by a number from zero on, got 'hidden'"),
            ((("neighbour_mean", 0, 32), ("linear", "b"), ("store", 0)), r"cannot store to the slots it reads, \[0\]"),
            ((*start, ("add", 1), ("store", 1)), r"cannot store to the slots it reads, \[1\]"),
            ((*start, ("linear", "wide"), ("output", 300)), "'wide' has 300 units, more than the 256"),
            ((*start, ("linear", "wide"), ("silu",), ("output", 300)), "'wide' has 300 units, more than the 256"),
            ((*start, ("linear", "wide"), ("silu",), ("linear", "b"), ("output", 32)), "'b' does not take the units"),
            ((("neighbour_mean", 0, 32), ("linear", "grow"), ("add", 1), ("store", 2)), "got 32 and 64 columns"),
            ((*start, ("pool",), ("output", 32)), 'A "pool" needs a "layer_norm" without a name right before it'),
            ((*start, ("layer_norm", "norm"), ("pool",)), 'A "pool" needs a "layer_norm" without a name right before'),
            ((*start, ("layer_norm",), ("silu",), ("pool",)), 'A "pool" needs a "layer_norm" without a name right'),
            ((*start, ("layer_norm",), ("pool",), ("layer_norm",), ("pool",)), 'got a second "pool"'),
            ((*start, ("clear_pool", 32), ("layer_norm",), ("pool",)), 'got a second "pool" or "clear_pool"'),
            ((*start, ("layer_norm",), ("pool",), ("clear_pool", 32), ("output", 3)), 'got a second "pool" or "clear'),
            ((("clear_pool", 32), ("linear", "b"), ("output", 3)), 'begins with "input", "lanes" or "neighbour_mean"'),
            ((*start, ("clear_pool", 32)), r"ends with a step that leaves it, .* here \('clear_pool', 32\)"),
            ((*start, ("clear_pool", 0), ("output", 3)), 'A "clear_pool" names the columns .*, 1 or more, got 0'),
            ((*start, ("output", 33)), 'one "output" step, of 1 to 32 columns here, got 33'),
            ((*start, ("output", 0)), 'one "output" step, of 1 to 32 columns here, got 0'),
            ((*start, ("output", 3), ("output", 3)), 'one "output" step'),
            ((("input", 5), ("output", 5)), "needs a first step and at least one linear layer"),
            ((), "needs a first step and at least one linear layer"),
            ((*start, ("silu",)), r'ends with a step that leaves it, "output", "store" or "pool": .* here \(.silu.,\)'),
            # What stands behind the last step that leaves the stage would be computed and never used.
            ((*start, ("output", 3), ("silu",)), r"is computed and never used, here \('silu',\)"),
            ((*start, ("store", 0), ("linear", "b")), r"is computed and never used, here \('linear', 'b'\)"),
            ((*start, ("layer_norm",), ("pool",), ("keep",)), r"is computed and never used, here \('keep',\)"),
            # A kept value of another width, whose padded size is the same 48: right behind the layer and later.
            (
                (("input", 5), ("linear", "a40"), ("keep",), ("linear", "b48"), ("add",), ("output", 48)),
                'An "add" needs a "keep" before it of as many columns as it is added to, here 48; the kept value has 40',
            ),
            (
                (("input", 5), ("linear", "a40"), ("keep",), ("linear", "b48"), ("tanh",), ("add",), ("output", 48)),
                "here 48; the kept value has 40",
            ),
            ((("input", 32), ("linear", "flat"), ("output", 3)), r"weight of the layer 'flat' needs .* got \(32,\)"),
            ((*start, ("linear", "empty"), ("output", 1)), r"weight of the layer 'empty' needs .* got \(0, 32\)"),
        )
        for steps, message in cases:
            with self.subTest(steps=steps), self.assertRaisesRegex(ValueError, message):
                stage.native_source(steps, self.SHAPES)
        # What the refused lists were built from is taken.
        for steps in (
            (*start, ("output", 32)),
            (*start, ("linear", "wide"), ("silu",), ("linear", "narrow"), ("output", 32)),
            (*start, ("layer_norm",), ("pool",)),
            (*start, ("store", 3)),
        ):
            self.assertIn("void stage(", stage.native_source(steps, self.SHAPES))

    def test_what_is_no_step_and_a_step_with_other_arguments_than_it_takes_are_refused_by_name(self):
        start = (("input", 5), ("linear", "a"))
        end = (("output", 3),)
        known = (
            'a step is a tuple that begins with one of "input", "lanes", "neighbour_mean", "linear", "silu", "gelu", '
            '"relu", "tanh", "layer_norm", "keep", "add", "store", "pool", "clear_pool", "output"\\.$'
        )
        cases = (
            # No step of that name; the names that exist are listed.
            ((*start, ("softmax",), *end), r"A stage has no step \('softmax',\): " + known),
            ((*start, "SiLU", *end), r"A stage has no step \('SiLU',\): " + known),
            ((*start, None, *end), "A stage has no step None: " + known),
            ((*start, (), *end), r"A stage has no step \(\): " + known),
            ((*start, (3, "silu"), *end), r"A stage has no step \(3, 'silu'\): " + known),
            ((*start, 7, *end), "A stage has no step 7: " + known),
            # An argument is missing.
            ((("input",), ("linear", "a"), *end), r'The step "input" takes 1 argument\(s\) .*, got \(.input.,\)'),
            ((("lanes",), ("linear", "a"), *end), r'The step "lanes" takes 1 argument\(s\)'),
            ((("input", 5), ("linear",), *end), r'The step "linear" takes 1 argument\(s\) .*, got \(.linear.,\)'),
            ((*start, ("output",)), r'The step "output" takes 1 argument\(s\)'),
            ((*start, ("store",)), r'The step "store" takes 1 argument\(s\)'),
            ((("neighbour_mean", 64), ("linear", "a"), *end), r'The step "neighbour_mean" takes 2 argument\(s\)'),
            # An argument too many, which would be ignored: the third of this "layer_norm" reads like its epsilon.
            ((*start, ("silu", 0.2), *end), r'The step "silu" takes 0 argument\(s\) .*, got \(.silu., 0\.2\)'),
            ((*start, ("keep", 3), *end), r'The step "keep" takes 0 argument\(s\)'),
            ((*start, ("layer_norm", "n", 1.0e-3), *end), r'The step "layer_norm" takes 0 or 1 argument\(s\)'),
            ((("input", 5), ("linear", "a", "b"), *end), r'The step "linear" takes 1 argument\(s\)'),
            ((*start, ("output", 3, 4)), r'The step "output" takes 1 argument\(s\)'),
            ((("input", 12, 3), ("linear", "a"), *end), r'The step "input" takes 1 argument\(s\)'),
            ((*start, ("add", 0, 1), *end), r'The step "add" takes 0 or 1 argument\(s\)'),
            ((*start, ("store", 0, 1)), r'The step "store" takes 1 argument\(s\)'),
            ((*start, ("layer_norm",), ("pool", 0)), r'The step "pool" takes 0 argument\(s\) .*, got \(.pool., 0\)'),
            ((*start, ("clear_pool",), *end), r'The step "clear_pool" takes 1 argument\(s\) .*, got \(.clear_pool.,\)'),
            # A number of columns that is no whole number.
            ((("input", 5.7), ("linear", "a"), *end), r'The number of columns of "input" is a whole number, got 5\.7'),
            ((("input", 5.0), ("linear", "a"), *end), r'The number of columns of "input" is a whole number, got 5\.0'),
            ((("lanes", True), ("linear", "a"), *end), 'The number of columns of "lanes" is a whole number, got True'),
            ((("neighbour_mean", 0, 32.0), ("linear", "b"), *end), '"neighbour_mean" is a whole number, got 32.0'),
            ((*start, ("output", 2.5)), r'The number of columns of "output" is a whole number, got 2\.5'),
            ((*start, ("clear_pool", 32.0), *end), r'columns of "clear_pool" is a whole number, got 32\.0'),
            ((*start, ("output", "3")), "The number of columns of \"output\" is a whole number, got '3'"),
        )
        for steps, message in cases:
            with self.subTest(steps=steps), self.assertRaisesRegex(ValueError, message):
                stage.native_source(steps, self.SHAPES)
        # A list as a step and NumPy integers as numbers are taken.
        steps = (["input", np.int64(5)], ["linear", "a"], ["output", np.int32(3)])
        self.assertIn("void stage(", stage.native_source(steps, self.SHAPES))

    def test_lists_of_neighbours_that_name_no_row_are_refused(self):
        for offsets, sources, message in (
            ([0, 2, 1], [0, 1], "must rise from zero to the number of sources"),
            ([1, 2], [0, 0], "must rise from zero to the number of sources"),
            ([0, 1], [0, 0], "must rise from zero to the number of sources"),
            ([0], [], "must rise from zero to the number of sources"),
            ([0, 2, 1, 3], [0, 1, 2], "must rise from zero to the number of sources"),
            ([0, 1, 2], [0, 2], "must name rows from 0 to 1"),
            ([0, 1, 2], [-1, 0], "must name rows from 0 to 1"),
        ):
            with self.subTest(offsets=offsets, sources=sources), self.assertRaisesRegex(ValueError, message):
                tensor_cores.neighbour_lists(np.array(offsets), np.array(sources, dtype=np.int64), DEVICE)
        with self.assertRaisesRegex(ValueError, "multiple of 32 columns in fewer than 2\\^31 words, got 5 rows of 40"):
            tensor_cores.stored_rows(5, 40, 1, DEVICE)
        with self.assertRaisesRegex(ValueError, "fewer than 2\\^31 words, got 50000000 rows of 96 columns"):
            tensor_cores.stored_rows(50_000_000, 96, 1, DEVICE)

    def test_a_device_without_the_instruction_is_refused(self):
        parameters = {"a.weight": np.zeros((32, 5)), "a.bias": np.zeros(32)}
        with self.assertRaisesRegex(ValueError, "A stage needs a CUDA device .* sm_80 or newer, got cpu"):
            tensor_cores.Stage((("input", 5), ("linear", "a"), ("output", 32)), parameters, device="cpu")

    @unittest.skipUnless(AVAILABLE, NEEDS_TENSOR_CORES)
    def test_a_stage_refuses_what_its_kernel_cannot_take(self):
        rng = np.random.default_rng(9)
        parameters = example_parameters(rng)
        with self.assertRaisesRegex(ValueError, "threads per block must be a multiple of 32, got 100"):
            tensor_cores.Stage(EXAMPLE_STEPS, parameters, device=DEVICE, block_dim=100)
        with self.assertRaisesRegex(ValueError, 'begins with "lanes" needs the kernel that computes them'):
            tensor_cores.Stage((("lanes", 12), *EXAMPLE_STEPS[1:]), parameters, device=DEVICE)
        with self.assertRaisesRegex(ValueError, "needs the kernel that computes them, and no other does"):
            tensor_cores.Stage(EXAMPLE_STEPS, parameters, device=DEVICE, kernel=hand_over)

    @unittest.skipUnless(AVAILABLE, NEEDS_TENSOR_CORES)
    def test_a_stage_refuses_parameters_that_its_kernel_cannot_hold_with_their_names(self):
        rng = np.random.default_rng(14)
        parameters = example_parameters(rng)

        def changed(name: str, value: float) -> dict:
            arrays = {key: array.copy() for key, array in parameters.items()}
            arrays[name][3] = value
            return arrays

        # A weight is held as float16: an entry beyond its range, or one that is no number, has a text and a name.
        message = (
            "The weight 'hidden.weight' has an entry that is not finite or lies beyond the float16 range, whose "
            r"largest finite value is 65504\.$"
        )
        for value in (7.0e4, 65520.0, -1.0e6, np.nan, np.inf):
            with self.subTest(weight=value), self.assertRaisesRegex(OverflowError, message) as refused:
                tensor_cores.Stage(EXAMPLE_STEPS, changed("hidden.weight", value), device=DEVICE)
            self.assertEqual(refused.exception.parameter, "hidden.weight")
        # A bias, a gain and an offset are added in float32: what is not finite there is refused before NumPy
        # warns of the overflow, after which every output would be NaN or infinite.
        for name, value in itertools.product(("embed.bias", "norm.weight", "norm.bias"), (np.nan, -np.inf, 1.0e39)):
            message = f"The parameter {name!r} has an entry that is not finite in float32, in which the kernel adds it"
            with self.subTest(name=name, value=value), warnings.catch_warnings():
                warnings.simplefilter("error")
                with self.assertRaisesRegex(ValueError, message):
                    tensor_cores.Stage(EXAMPLE_STEPS, changed(name, value), device=DEVICE)
        # The largest values of both ranges are taken.
        tensor_cores.Stage(EXAMPLE_STEPS, changed("hidden.weight", -65504.0), device=DEVICE)
        tensor_cores.Stage(EXAMPLE_STEPS, changed("embed.bias", 3.0e38), device=DEVICE)

    @unittest.skipUnless(AVAILABLE, NEEDS_TENSOR_CORES)
    def test_bind_refuses_rows_and_arrays_that_do_not_fit_and_launch_needs_them(self):
        rng = np.random.default_rng(10)
        network = tensor_cores.Stage(EXAMPLE_STEPS, example_parameters(rng), device=DEVICE)
        with self.assertRaisesRegex(RuntimeError, "no rows and arrays yet; call bind before launch"):
            network.launch()

        def array(shape, dtype=wp.float32, device=DEVICE):
            return wp.zeros(shape, dtype=dtype, device=device)

        inputs, outputs = array((40, 12)), array((40, 32))
        # One buffer of the inputs and, right behind them, the outputs; and outputs that begin inside the inputs.
        both = array(40 * 12 + 40 * 32)
        behind, inside = both[480:].reshape((40, 32)), both[240:1520].reshape((40, 32))
        pool = tensor_cores.pool_sums(32, DEVICE)
        cases = (
            (dict(rows=40, inputs=inputs), "need 'outputs'"),
            (dict(rows=40, outputs=outputs), "need 'inputs'"),
            (dict(rows=40, inputs=inputs, outputs=outputs, pool=pool), "have no use for 'pool'"),
            (dict(rows=0, inputs=array((0, 12)), outputs=array((0, 32))), "runs on 1 to 1073741808 rows, got 0"),
            (dict(rows=40.0, inputs=inputs, outputs=outputs), r"runs on 1 to 1073741808 rows, got 40\.0"),
            (dict(rows=2**30, inputs=inputs, outputs=outputs), "runs on 1 to 1073741808 rows, got 1073741824"),
            (dict(rows=41, inputs=inputs, outputs=outputs), r"'inputs' must be .* of shape \(41, 12\), got float32 of"),
            (dict(rows=40, inputs=array((40, 13)), outputs=outputs), r"'inputs' must be .* of shape \(40, 12\)"),
            (dict(rows=40, inputs=inputs, outputs=array((40, 3))), r"'outputs' must be .* of shape \(40, 32\)"),
            (dict(rows=40, inputs=inputs, outputs=array((39, 32))), r"'outputs' must be .* of shape \(40, 32\)"),
            (dict(rows=40, inputs=array(480), outputs=outputs), r"'inputs' must be .* of shape \(40, 12\)"),
            (
                dict(rows=40, inputs=np.zeros((40, 12), dtype=np.float32), outputs=outputs),
                r"^The array 'inputs' must be a Warp array of float32 of shape \(40, 12\), got <class 'numpy.ndarray'>\.$",
            ),
            (dict(rows=40, inputs=None, outputs=outputs), "need 'inputs'"),
            (dict(rows=40, inputs=[[0.0] * 12] * 40, outputs=outputs), r"of shape \(40, 12\), got <class 'list'>\.$"),
            (dict(rows=40, inputs=array((40, 12), wp.float64), outputs=outputs), "got float64 of shape"),
            (dict(rows=40, inputs=array((40, 12), device="cpu"), outputs=outputs), "'inputs' must be contiguous and"),
            (dict(rows=40, inputs=array((80, 12))[::2], outputs=outputs), "'inputs' must be contiguous and live on"),
            (dict(rows=40, inputs=both[:480].reshape((40, 12)), outputs=inside), "share memory with 'inputs'"),
            (dict(rows=40, inputs=both[:480].reshape((40, 12)), outputs=behind), None),
        )
        for arguments, message in cases:
            rows = arguments.pop("rows")
            with self.subTest(message=message):
                if message is None:
                    network.bind(rows, **arguments)
                    continue
                with self.assertRaisesRegex(ValueError, message):
                    network.bind(rows, **arguments)
        # A refused bind leaves the stage as it was: the rows and arrays of the last good one.
        network.bind(40, inputs=inputs, outputs=outputs)
        with self.assertRaisesRegex(ValueError, r"'outputs' must be .* of shape \(24, 32\)"):
            network.bind(24, inputs=array((24, 12)), outputs=array((24, 31)))
        self.assertEqual(network.arrays.rows, 40)
        inputs.fill_(1.0)
        network.launch()
        self.assertTrue((outputs.numpy() != 0.0).all())

        graph = (
            ("neighbour_mean", 1, 32),
            ("linear", "b"),
            ("add", 0),
            ("layer_norm",),
            ("pool",),
            ("linear", "b"),
            ("store", 2),
        )
        parameters = {"b.weight": np.zeros((32, 32)), "b.bias": np.zeros(32)}
        network = tensor_cores.Stage(graph, parameters, device=DEVICE)
        rows = 20
        stored = tensor_cores.stored_rows(rows, 32, 3, DEVICE)
        lists = tensor_cores.neighbour_lists(np.arange(rows + 1), np.arange(rows)[::-1].copy(), DEVICE)
        good = dict(stored=stored, neighbours=lists, pool=pool)
        network.bind(rows, **good)
        for changed, message in (
            (dict(stored=tensor_cores.stored_rows(rows, 32, 2, DEVICE)), "'stored' must hold at least the 3 slots"),
            (dict(stored=tensor_cores.stored_rows(rows + 16, 32, 3, DEVICE)), "'stored' must hold at least the 3"),
            # Rows of another width: three slots of 64 columns have the size of six slots of 32.
            (
                dict(stored=tensor_cores.stored_rows(rows, 64, 3, DEVICE)),
                r"for 20 rows of 32 columns, 528 words each, as stored_rows makes it; it holds rows of 64 columns\.$",
            ),
            (dict(stored=array(3 * 528, wp.uint32)), "as stored_rows makes it; it holds rows of 0 columns"),
            (dict(stored=[0] * 1584), "as stored_rows makes it; it holds rows of 0 columns"),
            (dict(pool=tensor_cores.pool_sums(64, DEVICE)), r"'pool' must be .* of shape \(513,\)"),
            (dict(neighbours=tensor_cores.neighbour_lists(np.arange(41), np.arange(40), DEVICE)), "'neighbours' must"),
            (dict(neighbours=(lists[0], lists[1], array(31), lists[3])), r"'inverse_degree' must be .* \(32,\)"),
            (dict(neighbours=(lists[0], array(3, wp.int32), lists[2], lists[3])), r"'trips' must be .* \(2,\)"),
            # Anything but the four values of neighbour_lists, the last of them an even number of entries per row.
            (dict(neighbours=lists[0]), "The 'neighbours' of a stage are the four values that neighbour_lists returns"),
            (dict(neighbours=lists[:3]), "are the four values that neighbour_lists returns: the table, the trips"),
            (dict(neighbours=(*lists, lists[0])), "are the four values that neighbour_lists returns"),
            (dict(neighbours=(*lists[:3], 3)), "and the even number of entries per row"),
            (dict(neighbours=(*lists[:3], -2)), "and the even number of entries per row"),
            (dict(neighbours=(*lists[:3], 2.0)), "and the even number of entries per row"),
            (dict(neighbours=(*lists[:3], True)), "and the even number of entries per row"),
            (dict(neighbours=list(lists)), None),
        ):
            with self.subTest(message=message, changed=list(changed)):
                if message is None:
                    # A list of the four values is taken like the tuple.
                    network.bind(rows, **(good | changed))
                    continue
                with self.assertRaisesRegex(ValueError, message):
                    network.bind(rows, **(good | changed))

    @unittest.skipUnless(AVAILABLE, NEEDS_TENSOR_CORES)
    def test_bind_refuses_the_rows_whose_pooled_sum_could_leave_its_integer(self):
        """The sums are integers of 2^-32 that hold a sum below 2^31; a normalised entry is below sqrt(columns).

        Shown before the refusal, on 150,000,000 rows of 256 columns that normalise to 15.948 in one column: the
        mean read -12.685 without a flag. The rows are refused from the numbers alone, before any array is looked at.
        """
        for columns, most in ((256, 134_217_727), (32, 379_625_062)):
            self.assertLess(most * math.sqrt(columns), 2.0**31)
            self.assertGreaterEqual((most + 1) * math.sqrt(columns), 2.0**31)
            steps = (("input", 1), ("linear", "a"), ("layer_norm",), ("pool",))
            parameters = {"a.weight": np.zeros((columns, 1)), "a.bias": np.zeros(columns)}
            network = tensor_cores.Stage(steps, parameters, device=DEVICE)
            small = wp.zeros((16, 1), dtype=wp.float32, device=DEVICE)
            pool = tensor_cores.pool_sums(columns, DEVICE)
            for rows in (most + 1, 150_000_000 if columns == 256 else 2**30 - 16):
                message = (
                    rf'A "pool" adds the rows as integers of 2\^-32, which hold a sum below 2\^31: {rows} rows of '
                    rf"{columns} normalised columns, each at most sqrt\({columns}\) in size, could reach it\. This "
                    rf"width takes at most {most} rows in one launch\.$"
                )
                with self.subTest(columns=columns, rows=rows), self.assertRaisesRegex(ValueError, message):
                    network.bind(rows, inputs=small, pool=pool)
            # The largest number of rows passes this check and meets the next one, of the array given.
            with self.assertRaisesRegex(ValueError, rf"'inputs' must be .* of shape \({most}, 1\), got float32 of"):
                network.bind(most, inputs=small, pool=pool)
            network.bind(16, inputs=small, pool=pool)


if __name__ == "__main__":
    unittest.main()
