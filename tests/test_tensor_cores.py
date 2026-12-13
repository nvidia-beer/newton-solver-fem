# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""The perceptron on tensor cores follows its float64 definition within float16 rounding, the float32 one closely.

Also here: where the tensor-core kernels apply and what they refuse, that they stay inside their arrays, record
and replay, the parts of the ``tensor_cores`` package they are made of, and the sizes that the pieces of the native
header refuse when they are compiled. ``test_tensor_core_stages.py`` takes the steps of a network one kind at a
time, on networks that are no perceptron.
"""

import math
import os
import re
import subprocess
import sys
import tempfile
import unittest
import warnings
from unittest import mock

import numpy as np
import warp as wp

from newton_solver_fem import Float32MLP, TensorCoreMLP
from newton_solver_fem._src import tensor_cores
from newton_solver_fem._src.tensor_cores import mlp as mlp_module
from newton_solver_fem._src.tensor_cores import native, stage

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")
ON_CUDA = wp.get_device(DEVICE).is_cuda
AVAILABLE = tensor_cores.is_available(DEVICE)
NEEDS_TENSOR_CORES = "The tensor-core kernels need a CUDA device for which Warp compiles sm_80 or newer."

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

# Rows around the 16 of a warp, and a count that ends inside a warp after 6,250 of them.
ROW_COUNTS = (1, 15, 16, 17, 33, 100003)

# Float16 keeps 11 bits: one rounding moves a value by up to 2^-11 = 4.9e-4 of its size, and an output passes the
# rounded inputs, the rounded weights of every layer and the rounded activations between them. Differences are taken in
# units of the size of the outputs, the larger of one and their root mean square (``difference``). Measured on
# cuda:0 (NVIDIA GB10) against the float64 reference over every case of this file that uses these bounds: largest
# difference 7.1e-3, largest root mean square over the outputs of a case 8.1e-4. The bounds are four times that.
TENSOR_CORE_PEAK_TOLERANCE = 2.8e-2
TENSOR_CORE_RMS_TOLERANCE = 3.2e-3
# The float32 kernels against the same reference in the same units: largest difference 6.0e-6 on cuda:0 and
# 2.9e-6 on the CPU of that machine. The bound is four times the larger.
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


@wp.func_native(
    """
#ifdef TENSOR_CORES_AVAILABLE
    out.data[0] = test_value();
#endif
"""
)
def _test_value(out: wp.array[wp.int32]): ...


def _test_value_body(out: wp.array[wp.int32]):
    _test_value(out)


def _reporter_body(architecture: wp.array[wp.int32]):
    native.compiled_architecture(architecture)


def mlp_kernels(sizes, activation: str):
    """The kernel and the reporter of the stage of a perceptron, as ``TensorCoreMLP`` makes them."""
    shapes = {}
    for index, (inputs, outputs) in enumerate(zip(sizes[:-1], sizes[1:], strict=True)):
        shapes[f"{index}.weight"], shapes[f"{index}.bias"] = (outputs, inputs), (outputs,)
    source = stage.native_source(mlp_module.steps(sizes, activation), shapes)
    return stage.kernels(source, None, f"{activation}_{len(sizes) - 1}")


# Native code that uses one part of the header with a number of fragments, for the test of the sizes the parts
# refuse when they are compiled.
FRAGMENTS_SOURCE = """
#ifdef TENSOR_CORES_AVAILABLE
namespace fragments_test {
using namespace tensor_cores;
__device__ void use(float* a, const u32* x, const uint4* stream, const float4* table) { %s; }
}  // namespace fragments_test
#endif
"""


# A program for a new interpreter in which Warp compiles CUDA code for sm_75, which lacks the matrix instruction.
OLDER_COMPILE_TARGET = """
import sys

import numpy as np
import warp as wp

# Warp writes cubin for the device itself, and ignores the PTX target, where its toolkit is newer than the driver.
wp.config.cuda_output = "ptx"
wp.config.ptx_target_arch = 75

from newton_solver_fem import Float32MLP, TensorCoreMLP
from newton_solver_fem._src.tensor_cores import mlp, native, stage

device = wp.get_device(sys.argv[1])
layers = [(np.ones((3, 2)), np.zeros(3))]
assert device.get_cuda_compile_arch() == 75
assert not TensorCoreMLP.is_available(device)
try:
    TensorCoreMLP(layers, device=device)
except ValueError as error:
    print("construction:", error)
# The native code is empty for this target: the module still builds, and loading it for use reports why not.
try:
    source = stage.native_source(mlp.steps((2, 3), "silu"), {"0.weight": (3, 2), "0.bias": (3,)})
    native.load_kernels(stage.kernels(source)[1], device)
except RuntimeError as error:
    print("loading:", error)
# The float32 kernels take the same layers there.
inputs = wp.array(np.ones((5, 2), dtype=np.float32), dtype=wp.float32, device=device)
outputs = wp.zeros((5, 3), dtype=wp.float32, device=device)
Float32MLP(layers, device=device).evaluate(inputs, outputs)
print("float32:", outputs.numpy()[4].tolist())
"""

# A program for a new interpreter in which Warp compiles CUDA code for sm_80, the oldest target with the instruction.
OLDEST_COMPILE_TARGET = """
import sys

import numpy as np
import warp as wp

# Warp writes cubin for the device itself, and ignores the PTX target, where its toolkit is newer than the driver.
wp.config.cuda_output = "ptx"
wp.config.ptx_target_arch = 80

from newton_solver_fem import TensorCoreMLP

device = wp.get_device(sys.argv[1])
assert device.get_cuda_compile_arch() == 80
print("available:", TensorCoreMLP.is_available(device))
# Weights, biases and inputs that float16 holds: the outputs are exact.
layers = [(np.array([[1.0, 2.0], [0.5, -1.0], [0.25, 4.0]]), np.array([1.0, 2.0, 3.0]))]
inputs = wp.array(np.array([[1.0, 2.0]] * 5, dtype=np.float32), dtype=wp.float32, device=device)
outputs = wp.zeros((5, 3), dtype=wp.float32, device=device)
TensorCoreMLP(layers, device=device).evaluate(inputs, outputs)
print("tensor cores:", outputs.numpy()[4].tolist())
"""

# A program for a new interpreter without CUDA devices and with a kernel cache of its own.
IMPORT_WITHOUT_CUDA = """
import os

import warp as wp

import newton_solver_fem
from newton_solver_fem import Float32MLP, TensorCoreMLP

wp.init()
compiled = os.listdir(wp.config.kernel_cache_dir) if os.path.isdir(wp.config.kernel_cache_dir) else []
print("devices:", [device.alias for device in wp.get_devices()])
print("compiled:", compiled)
print("available:", TensorCoreMLP.is_available("cpu"))
"""


class TestSupport(unittest.TestCase):
    def test_the_cpu_is_refused_with_the_reason_and_the_class_that_runs_there(self):
        rng = np.random.default_rng(0)
        layers = random_layers(rng, (6, 64, 3))
        self.assertFalse(tensor_cores.is_available("cpu"))
        self.assertFalse(TensorCoreMLP.is_available("cpu"))
        self.assertEqual(TensorCoreMLP.is_available(DEVICE), AVAILABLE)
        with self.assertRaisesRegex(ValueError, r"sm_80 or newer, got cpu\. Float32MLP runs on every device\.$"):
            TensorCoreMLP(layers, device="cpu")
        # The class that the message names does evaluate these layers on the CPU.
        x = random_rows(rng, 17, 6)
        outputs = evaluate(Float32MLP(layers, device="cpu"), x)
        self.assertLess(np.abs(difference(outputs, reference(layers, "silu", x))).max(), FLOAT32_TOLERANCE)

    def test_the_kernel_of_an_architecture_builds_on_the_cpu_as_one_that_does_nothing(self):
        # Warp builds a module for the device that asks for one of its kernels, the CPU included, for instance
        # when all modules are loaded ahead of a capture; the native code is empty there.
        kernel, reporter = mlp_kernels((2, 3), "silu")
        architecture = wp.full(1, -1, dtype=wp.int32, device="cpu")
        wp.launch(reporter, 1, [architecture], device="cpu")
        self.assertEqual(int(architecture.numpy()[0]), -1)
        outputs = wp.full((16, 3), 7.0, dtype=wp.float32, device="cpu")
        arrays = tensor_cores.StageArrays()
        arrays.inputs = wp.zeros((16, 2), dtype=wp.float32, device="cpu")
        arrays.weights = wp.zeros(1, dtype=wp.uint32, device="cpu")
        arrays.biases = wp.zeros(1, dtype=wp.float32, device="cpu")
        arrays.outputs = outputs
        arrays.rows = 16
        wp.launch(kernel, 32, [arrays], device="cpu")
        np.testing.assert_array_equal(outputs.numpy(), 7.0)
        # Loading it for use there reports why not, without a compile target that the CPU does not have.
        message = r"instruction on cpu: the native code reports architecture 0, and it is no CUDA device\. This code"
        with self.assertRaisesRegex(RuntimeError, message):
            native.load_kernels(reporter, "cpu")

    def test_importing_the_package_without_cuda_compiles_nothing(self):
        with tempfile.TemporaryDirectory() as cache:
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", WARP_CACHE_PATH=cache)
            finished = subprocess.run(
                [sys.executable, "-c", IMPORT_WITHOUT_CUDA],
                capture_output=True,
                text=True,
                timeout=600,
                env=environment,
            )
        self.assertEqual(finished.returncode, 0, finished.stderr)
        self.assertIn("devices: ['cpu']", finished.stdout)
        self.assertIn("compiled: []", finished.stdout)
        self.assertIn("available: False", finished.stdout)

    @unittest.skipUnless(ON_CUDA, "The compile target is one of CUDA code.")
    def test_a_compile_target_older_than_sm_80_is_refused_and_takes_the_float32_kernels(self):
        finished = subprocess.run(
            [sys.executable, "-c", OLDER_COMPILE_TARGET, DEVICE], capture_output=True, text=True, timeout=600
        )
        self.assertEqual(finished.returncode, 0, finished.stderr)
        self.assertIn(
            f"construction: TensorCoreMLP needs a CUDA device for which Warp compiles sm_80 or newer, got {DEVICE}.",
            finished.stdout,
        )
        self.assertIn(
            f"loading: The tensor-core kernels were compiled without their matrix instruction on {DEVICE}: the "
            "native code reports architecture 0, Warp 750.",
            finished.stdout,
        )
        self.assertIn("float32: [2.0, 2.0, 2.0]", finished.stdout)

    @unittest.skipUnless(AVAILABLE, NEEDS_TENSOR_CORES)
    def test_code_compiled_for_sm_80_is_available_and_multiplies(self):
        finished = subprocess.run(
            [sys.executable, "-c", OLDEST_COMPILE_TARGET, DEVICE], capture_output=True, text=True, timeout=600
        )
        self.assertEqual(finished.returncode, 0, finished.stderr)
        self.assertIn("available: True", finished.stdout)
        self.assertIn("tensor cores: [6.0, 0.5, 11.25]", finished.stdout)


class TestNativeSource(unittest.TestCase):
    def test_the_preamble_holds_the_constants_then_the_header_then_the_source_of_the_caller(self):
        header = (native.Path(native.__file__).with_name("tensor_cores.cuh")).read_text(encoding="utf-8")
        self.assertIn("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32", header)
        preamble = native.cuda_preamble({"FIRST": "1.5e+00f", "SECOND": "7"}, "// one\n")
        self.assertEqual(preamble, "#define FIRST 1.5e+00f\n#define SECOND 7\n" + header + "// one\n")
        self.assertEqual(native.cuda_preamble({}, ""), header)

    def test_the_source_of_an_architecture_names_its_padded_sizes_and_the_records_of_its_layers(self):
        steps = mlp_module.steps((6, 64, 40, 3), "gelu")
        self.assertEqual(
            steps,
            (("input", 6), ("linear", "0"), ("gelu",), ("linear", "1"), ("gelu",), ("linear", "2"), ("output", 3)),
        )
        shapes = {"0.weight": (64, 6), "0.bias": (64,), "1.weight": (40, 64), "1.bias": (40,)}
        shapes.update({"2.weight": (3, 40), "2.bias": (3,)})
        source = stage.native_source(steps, shapes)
        # Six inputs are one step of 16; 64 units are eight fragments and four steps; 40 units are padded to 48,
        # six fragments and three steps; three outputs are two fragments. The weights of the layers take 4, 12 and
        # 3 records per lane, their biases 4, 3 and 1 per lane position. What is rounded to float16 for a product
        # passes the guard first.
        for line in (
            "// Written by stage.py from the steps: input 6 > linear 0 > gelu > linear 1 > gelu > linear 2 > output 3",
            "    load_input<2>(v0, inputs, 6, rows, tid);",
            "    float16_or_nan<8>(v0);",
            "    to_operand<1>(x2, v0);",
            "    load_bias<8>(v5, b + 0);",
            "    linear<1, 8>(v5, x2, w + 0);",
            "    activate<GELU, 32>(v5);",
            "    float16_or_nan<32>(v5);",
            "    to_operand<4>(x9, v5);",
            "    load_bias<6>(v12, b + 16);",
            "    linear<4, 6>(v12, x9, w + 128);",
            "    activate<GELU, 24>(v12);",
            "    to_operand<3>(x16, v12);",
            "    load_bias<2>(v19, b + 28);",
            "    linear<3, 2>(v19, x16, w + 512);",
            "    store_output<2>(outputs, 3, rows, tid, v19);",
        ):
            self.assertIn(line + "\n", source)
        self.assertEqual(source.count("linear<"), 3)
        # Without the guard no value is compared with the float16 range.
        self.assertNotIn("float16_or_nan", stage.native_source(steps, shapes, guard=False))

    @unittest.skipUnless(AVAILABLE, NEEDS_TENSOR_CORES)
    def test_a_change_of_the_native_source_is_compiled_anew_and_not_taken_from_the_kernel_cache(self):
        # Warp names a compiled module by a hash of its kernels and options. If the text of the preamble were not
        # part of it, the second launch would load the code of the first from the cache, and an edit of a native
        # file would not show.
        module = wp.get_module("tests.test_tensor_cores.changing_native_source")
        out = wp.zeros(1, dtype=wp.int32, device=DEVICE)
        hashes = []
        for value, comment in ((1, "first"), (2, "first"), (2, "second"), (1, "first")):
            source = f"// {comment}\n__device__ inline int test_value() {{ return {value}; }}\n"
            build = wp.ModuleBuildOptions(extra_cuda_preamble=native.cuda_preamble({}, source))
            wp.set_module_options({"enable_backward": False, "extra_build_options": build}, module=module)
            kernel = wp.kernel(_test_value_body, module=module)
            out.zero_()
            wp.launch(kernel, 1, [out], device=DEVICE)
            self.assertEqual(int(out.numpy()[0]), value)
            hashes.append(module.get_module_hash())
        # A changed value and a changed comment alone each give another module; the first text gives the first.
        self.assertEqual(len(set(hashes[:3])), 3)
        self.assertEqual(hashes[3], hashes[0])


class TestLoading(unittest.TestCase):
    @unittest.skipUnless(AVAILABLE, NEEDS_TENSOR_CORES)
    def test_the_kernels_of_an_architecture_compile_and_report_the_architecture_warp_names(self):
        device = wp.get_device(DEVICE)
        kernel, reporter = mlp_kernels((6, 64, 64, 3), "silu")
        self.assertIs(kernel.module, reporter.module)
        # Warp puts the name into file names: it holds a digest of the source, not every size.
        self.assertRegex(kernel.module.name, r"^newton_solver_fem\._src\.tensor_cores\.stage\.silu_3_[0-9a-f]{16}$")
        deep = mlp_kernels((16,) * 61, "silu")[0].module.name
        self.assertEqual(len(deep), len(kernel.module.name) + 1)
        try:
            native.load_kernels(reporter, device)
        except RuntimeError as error:
            self.fail(f"With Warp {wp.__version__} on {device} ({device.name}, sm_{device.arch}): {error}")
        architecture = wp.zeros(1, dtype=wp.int32, device=device)
        wp.launch(reporter, 1, [architecture], device=device)
        self.assertEqual(int(architecture.numpy()[0]), 10 * device.get_cuda_compile_arch())
        # A second request gives the same kernels and leaves the module as it is.
        self.assertIs(mlp_kernels((6, 64, 64, 3), "silu")[0], kernel)
        self.assertIsNot(mlp_kernels((6, 64, 64, 3), "gelu")[0].module, kernel.module)

    @unittest.skipUnless(AVAILABLE, NEEDS_TENSOR_CORES)
    def test_a_failed_build_and_code_without_the_instruction_are_reported(self):
        rng = np.random.default_rng(1)
        layers = random_layers(rng, (6, 64, 3))
        relies = (
            "This code relies on experimental and internal features of Warp as found in 1.17.0 and 1.20.0, this is "
            f"{wp.__version__}; see the docstring of newton_solver_fem._src.tensor_cores.native."
        )
        message = f"did not compile or load on {DEVICE}: NVRTC refused the preamble {re.escape(relies)}$"
        with mock.patch.object(wp, "load_module", side_effect=Exception("NVRTC refused the preamble")):
            with self.assertRaisesRegex(RuntimeError, message) as refused:
                TensorCoreMLP(layers, device=DEVICE)
        self.assertEqual(str(refused.exception.__cause__), "NVRTC refused the preamble")
        # No architecture reaches sm_999: the same check refuses code that was compiled for one below sm_80.
        compiled = 10 * wp.get_device(DEVICE).get_cuda_compile_arch()
        message = f"without their matrix instruction on {DEVICE}: the native code reports architecture {compiled}, "
        with mock.patch.object(native, "MINIMUM_ARCHITECTURE", 999):
            with self.assertRaisesRegex(RuntimeError, message):
                native.load_kernels(mlp_kernels((6, 64, 3), "silu")[1], DEVICE)

    @unittest.skipUnless(AVAILABLE, NEEDS_TENSOR_CORES)
    def test_the_module_is_loaded_for_every_block_size_it_is_given(self):
        layers = random_layers(np.random.default_rng(1), (6, 64, 3))
        reporter = mlp_kernels((6, 64, 3), "silu")[1]
        with mock.patch.object(wp, "load_module", wraps=wp.load_module) as load:
            native.load_kernels(reporter, DEVICE, (64, 256))
        self.assertEqual(
            [(call.args[0], call.kwargs["block_dim"]) for call in load.call_args_list],
            [(reporter.module, 64), (reporter.module, 256)],
        )
        # The perceptron launches with Warp's block of 256 threads only.
        with mock.patch.object(wp, "load_module", wraps=wp.load_module) as load:
            TensorCoreMLP(layers, device=DEVICE)
        self.assertEqual([call.kwargs["block_dim"] for call in load.call_args_list], [256])

    @unittest.skipUnless(AVAILABLE, NEEDS_TENSOR_CORES)
    def test_the_reporter_writes_the_one_entry_it_is_given(self):
        reporter = mlp_kernels((6, 64, 3), "silu")[1]
        for fill in (0, 255):
            guarded = GuardedArrays(fill)
            architecture = guarded.make(np.zeros(1), wp.int32)
            wp.launch(reporter, 1, [architecture], device=DEVICE)
            self.assertEqual(int(architecture.numpy()[0]), 10 * wp.get_device(DEVICE).get_cuda_compile_arch())
            self.assertEqual(guarded.damaged(), [], f"fill {fill}")


class TestPacking(unittest.TestCase):
    def test_float16_pads_with_zeros_rounds_once_and_refuses_what_leaves_the_range(self):
        # Halfway between two float16 values plus a little: rounded once it goes up; through float32, which
        # drops the little, it would go down to the even neighbour.
        above_half = 1.0 + 2.0**-11 + 2.0**-30
        self.assertEqual(float(np.float16(np.float32(above_half))), 1.0)
        matrix = np.array([[above_half, -2.5, 65504.0], [0.1, 65519.0, -65519.0]])
        rounded = native.float16(matrix, 4, 5)
        self.assertEqual((rounded.dtype, rounded.shape), (np.float16, (4, 5)))
        np.testing.assert_array_equal(rounded[0, :3], (1.0 + 2.0**-10, -2.5, 65504.0))
        np.testing.assert_array_equal(rounded[1, :3], (np.float16(0.1), 65504.0, -65504.0))
        np.testing.assert_array_equal(rounded[2:], 0.0)
        np.testing.assert_array_equal(rounded[:, 3:], 0.0)
        for value in (65520.0, -1.0e5):
            # The refusal replaces NumPy's overflow warning.
            with self.subTest(value=value), warnings.catch_warnings():
                warnings.simplefilter("error")
                with self.assertRaises(OverflowError):
                    native.float16(np.array([[0.0, value]]), 16, 16)

    def test_weight_records_hold_the_share_of_every_lane_in_every_product(self):
        rng = np.random.default_rng(2)
        # 80 inputs and 48 outputs; the layer takes the inputs from 16 on in three steps and the outputs from
        # 8 on in four fragments.
        weights = rng.standard_normal((48, 80)).astype(np.float16)
        records = native.weight_records(weights, 3, 4, first_input=16, first_output=8)
        self.assertEqual((records.dtype, records.shape), (np.uint32, (6, 32, 4)))
        halves = np.ascontiguousarray(records).view(np.float16).reshape(6, 32, 4, 2)
        for k in range(3):
            for n in range(4):
                for lane in range(32):
                    g, t = lane >> 2, lane & 3
                    output, column = 8 + 8 * n + g, 16 + 16 * k + 2 * t
                    expected = weights[output, [column, column + 1, column + 8, column + 9]]
                    words = halves[k * 2 + n // 2, lane, 2 * (n % 2) : 2 * (n % 2) + 2]
                    np.testing.assert_array_equal(words.ravel(), expected, err_msg=f"product {(k, n)}, lane {lane}")

    def test_column_records_hold_the_share_of_every_lane_position_and_pad_with_zeros(self):
        values = np.arange(1.0, 38.0)
        records = native.column_records(values, 6)
        self.assertEqual((records.dtype, records.shape), (np.float32, (3, 4, 4)))
        padded = np.zeros(48)
        padded[:37] = values
        for j in range(3):
            for t in range(4):
                column = 16 * j + 2 * t
                np.testing.assert_array_equal(records[j, t], padded[[column, column + 1, column + 8, column + 9]])

    def test_an_odd_number_of_fragments_is_refused_with_the_reason(self):
        # The native code takes fragments in pairs: the ninth of nine would be left out.
        message = "output_fragments must be even, got 9: .* sizes are padded to multiples of 16"
        with self.assertRaisesRegex(ValueError, message):
            native.weight_records(np.zeros((72, 16), dtype=np.float16), 1, 9)
        with self.assertRaisesRegex(ValueError, message):
            native.column_records(np.zeros(72), 9)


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
        if ON_CUDA:
            cases.append(((inputs, array((9, 4), device="cpu")), f"'outputs' must be contiguous and live on {DEVICE}"))
        for arrays, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                mlp.evaluate(*arrays)
        mlp.evaluate(inputs, outputs)

    def test_rows_of_one_buffer_are_refused_where_they_overlap_and_evaluated_where_they_are_neighbours(self):
        rng = np.random.default_rng(25)
        layers = random_layers(rng, (4, 8, 4))
        x = random_rows(rng, 9, 4)
        classes = [Float32MLP, TensorCoreMLP] if AVAILABLE else [Float32MLP]
        for network_class in classes:
            mlp = network_class(layers, device=DEVICE)
            expected = evaluate(mlp, x)
            buffer = wp.zeros((30, 4), dtype=wp.float32, device=DEVICE)
            # Rows 8 to 16 share row 8 with rows 0 to 8, in either role.
            for inputs, outputs in ((buffer[0:9], buffer[8:17]), (buffer[8:17], buffer[0:9])):
                with self.subTest(network=network_class.__name__), self.assertRaisesRegex(ValueError, "of their own"):
                    mlp.evaluate(inputs, outputs)
            # Rows 9 to 17 start where rows 0 to 8 end.
            for inputs, outputs in ((buffer[0:9], buffer[9:18]), (buffer[9:18], buffer[0:9])):
                inputs.assign(x)
                mlp.evaluate(inputs, outputs)
                np.testing.assert_array_equal(outputs.numpy(), expected)


class TestFloat32MLP(unittest.TestCase):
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

    @unittest.skipUnless(
        ON_CUDA, "A graph of the CPU replays the launches in C++; the tests of graphs are those of CUDA."
    )
    def test_a_first_evaluation_inside_a_recording_is_refused_and_a_later_one_replays_like_the_eager_one(self):
        rng = np.random.default_rng(11)
        layers = random_layers(rng, (6, 64, 64, 3))
        mlp = Float32MLP(layers, "silu", device=DEVICE)
        # 300,000 rows of 64 hidden activations are 77 MB per layer.
        rows = 300000
        inputs = wp.array(random_rows(rng, rows, 6), dtype=wp.float32, device=DEVICE)
        outputs = wp.full((rows, 3), 7.0, dtype=wp.float32, device=DEVICE)
        # The first evaluation of a number of rows allocates the hidden activations. Memory allocated inside a
        # recording exists only once the graph has run, so an eager evaluation before that would fault.
        message = f"here {rows}, and memory allocated while a CUDA graph is recorded .* Evaluate {rows} rows once"
        with self.assertRaisesRegex(RuntimeError, message):
            with wp.ScopedCapture(device=DEVICE):
                mlp.evaluate(inputs, outputs)
        self.assertEqual(mlp._hidden, {})
        self.assertFalse(wp.get_device(DEVICE).is_capturing)
        # One layer has no hidden activations: its first evaluation records.
        single = Float32MLP(layers[:1], device=DEVICE)
        wide = wp.zeros((rows, 64), dtype=wp.float32, device=DEVICE)
        with wp.ScopedCapture(device=DEVICE) as capture:
            single.evaluate(inputs, wide)
        wp.capture_launch(capture.graph)
        expected = reference(layers[:1], "silu", inputs.numpy())
        self.assertLess(np.abs(difference(wide.numpy(), expected)).max(), FLOAT32_TOLERANCE)
        # After one eager evaluation the recording holds launches alone.
        mlp.evaluate(inputs, outputs)
        outputs.fill_(7.0)
        with wp.ScopedCapture(device=DEVICE) as capture:
            mlp.evaluate(inputs, outputs)
        np.testing.assert_array_equal(outputs.numpy(), 7.0)
        for _ in range(2):
            x = random_rows(rng, rows, 6)
            inputs.assign(x)
            wp.capture_launch(capture.graph)
            replayed = outputs.numpy().copy()
            self.assertLess(np.abs(difference(replayed, reference(layers, "silu", x))).max(), FLOAT32_TOLERANCE)
            outputs.zero_()
            mlp.evaluate(inputs, outputs)
            np.testing.assert_array_equal(outputs.numpy(), replayed)

    @unittest.skipUnless(
        ON_CUDA, "A graph of the CPU replays the launches in C++; the tests of graphs are those of CUDA."
    )
    def test_a_graph_stays_valid_when_another_number_of_rows_is_evaluated(self):
        rng = np.random.default_rng(26)
        layers = random_layers(rng, (6, 64, 64, 3))
        mlp = Float32MLP(layers, "silu", device=DEVICE)
        inputs = wp.array(random_rows(rng, 1000, 6), dtype=wp.float32, device=DEVICE)
        outputs = wp.full((1000, 3), 7.0, dtype=wp.float32, device=DEVICE)
        mlp.evaluate(inputs, outputs)
        with wp.ScopedCapture(device=DEVICE) as capture:
            mlp.evaluate(inputs, outputs)
        recorded = [array.ptr for array in mlp._hidden[1000]]
        # Another number of rows, then arrays of the size of the recorded hidden activations: were those given
        # back, the new arrays would take their memory and the replay would write into them.
        fewer = random_rows(rng, 500, 6)
        self.assertLess(
            np.abs(difference(evaluate(mlp, fewer), reference(layers, "silu", fewer))).max(), FLOAT32_TOLERANCE
        )
        others = [wp.full((1000, 64), 7.0, dtype=wp.float32, device=DEVICE) for _ in range(4)]
        self.assertEqual([array.ptr for array in mlp._hidden[1000]], recorded)
        x = random_rows(rng, 1000, 6)
        inputs.assign(x)
        wp.capture_launch(capture.graph)
        self.assertLess(np.abs(difference(outputs.numpy(), reference(layers, "silu", x))).max(), FLOAT32_TOLERANCE)
        for other in others:
            np.testing.assert_array_equal(other.numpy(), 7.0)


@unittest.skipUnless(AVAILABLE, NEEDS_TENSOR_CORES)
class TestTensorCoreMLP(unittest.TestCase):
    def assert_follows(self, layers, activation, x, outputs):
        """Compare ``outputs`` of the rows ``x`` with the float64 reference and return that reference."""
        expected = reference(layers, activation, x)
        self.assertEqual(outputs.shape, expected.shape)
        self.assertTrue(np.isfinite(outputs).all())
        self.assertLess(np.abs(difference(outputs, expected)).max(), TENSOR_CORE_PEAK_TOLERANCE)
        self.assertLess(root_mean_square(difference(outputs, expected)), TENSOR_CORE_RMS_TOLERANCE)
        return expected

    def test_the_outputs_follow_the_float64_reference_for_these_sizes_depths_and_row_counts(self):
        rng = np.random.default_rng(12)
        for sizes in ARCHITECTURES:
            layers = random_layers(rng, sizes)
            mlp = TensorCoreMLP(layers, device=DEVICE)
            self.assertEqual((mlp.sizes, mlp.activation, mlp.device), (sizes, "silu", wp.get_device(DEVICE)))
            for rows in ROW_COUNTS:
                with self.subTest(sizes=sizes, rows=rows):
                    x = random_rows(rng, rows, sizes[0])
                    expected = self.assert_follows(layers, "silu", x, evaluate(mlp, x))
                    # A zero output would compare nothing.
                    self.assertGreater(np.abs(expected).max(), 0.01)

    def test_the_outputs_follow_the_float64_reference_for_each_activation(self):
        rng = np.random.default_rng(13)
        for sizes in ((6, 64, 64, 3), (33, 17, 100, 1), (16, 128, 128, 128, 16)):
            for activation in ACTIVATIONS:
                layers = random_layers(rng, sizes)
                mlp = TensorCoreMLP(layers, activation, device=DEVICE)
                for rows in (33, 20011):
                    with self.subTest(sizes=sizes, activation=activation, rows=rows):
                        x = random_rows(rng, rows, sizes[0])
                        # Inputs of several units reach the linear and the flat ends of the activations.
                        x[::3] *= 4.0
                        outputs = evaluate(mlp, x)
                        expected = self.assert_follows(layers, activation, x, outputs)
                        self.assertGreater(root_mean_square(expected), 0.1)
                        # The float32 kernels are the same function.
                        float32 = evaluate(Float32MLP(layers, activation, device=DEVICE), x)
                        self.assertLess(np.abs(difference(float32, expected)).max(), FLOAT32_TOLERANCE)

    def test_layers_of_the_largest_size_and_wider_hidden_layers_follow_the_reference(self):
        rng = np.random.default_rng(14)
        self.assertEqual(stage.MAX_WIDTH, 256)
        # A warp keeps 256 units in its registers. A wider hidden layer between two layers of at most 256 units is
        # computed 64 units at a time, with each activation and with a last chunk that is not full; the inputs
        # can be wider as well, and two wide layers can stand in one perceptron with a narrow one between them.
        cases = [((256, 256), "gelu"), ((7, 256, 255, 2), "gelu"), ((257, 4), "silu"), ((300, 64, 5), "silu")]
        cases += [((12, units, 3), activation) for units in (257, 512) for activation in ACTIVATIONS]
        cases += [((6, 40, 300, 40, 2), "tanh"), ((6, 300, 16, 290, 4), "relu")]
        for sizes, activation in cases:
            with self.subTest(sizes=sizes, activation=activation):
                layers = random_layers(rng, sizes)
                x = random_rows(rng, 1000, sizes[0])
                outputs = evaluate(TensorCoreMLP(layers, activation, device=DEVICE), x)
                expected = self.assert_follows(layers, activation, x, outputs)
                self.assertGreater(root_mean_square(expected), 0.1)
                # The float32 kernels are the same function at these sizes.
                float32 = evaluate(Float32MLP(layers, activation, device=DEVICE), x)
                self.assertLess(np.abs(difference(float32, expected)).max(), FLOAT32_TOLERANCE)

    def test_sizes_that_the_stage_does_not_take_are_refused_with_its_reason(self):
        rng = np.random.default_rng(31)
        for sizes, message in (
            # Outputs wider than the registers, and a wide layer that feeds another wide one.
            ((4, 8, 300), r"The layer '1' has 300 units, more than the 256 a warp keeps in its registers"),
            ((4, 257), r"The layer '0' has 257 units, more than the 256 a warp keeps in its registers"),
            ((4, 300, 300, 2), r"The layer '1' does not take the units of '0' into 256 columns"),
        ):
            layers = random_layers(rng, sizes)
            with self.subTest(sizes=sizes), self.assertRaisesRegex(ValueError, message):
                TensorCoreMLP(layers, device=DEVICE)
            # Float32MLP evaluates them.
            x = random_rows(rng, 5, sizes[0])
            float32 = evaluate(Float32MLP(layers, device=DEVICE), x)
            self.assertLess(np.abs(difference(float32, reference(layers, "silu", x))).max(), FLOAT32_TOLERANCE)

    def test_repeated_evaluations_give_the_same_bits(self):
        rng = np.random.default_rng(15)
        layers = random_layers(rng, (16, 128, 128, 128, 16))
        mlp = TensorCoreMLP(layers, "gelu", device=DEVICE)
        inputs = wp.array(random_rows(rng, 100003, 16), dtype=wp.float32, device=DEVICE)
        outputs = wp.zeros((100003, 16), dtype=wp.float32, device=DEVICE)
        mlp.evaluate(inputs, outputs)
        first = outputs.numpy().copy()
        self.assertGreater(np.abs(first).max(), 0.1)
        for _ in range(10):
            outputs.zero_()
            mlp.evaluate(inputs, outputs)
            np.testing.assert_array_equal(outputs.numpy(), first)

    def test_two_architectures_evaluate_side_by_side(self):
        rng = np.random.default_rng(16)
        cases = []
        for sizes, activation in (
            ((6, 64, 64, 3), "silu"),
            ((16, 128, 128, 128, 16), "gelu"),
            ((6, 64, 64, 3), "tanh"),
        ):
            layers = random_layers(rng, sizes)
            x = random_rows(rng, 333, sizes[0])
            alone = evaluate(TensorCoreMLP(layers, activation, device=DEVICE), x)
            self.assert_follows(layers, activation, x, alone)
            cases.append((TensorCoreMLP(layers, activation, device=DEVICE), x, alone))
        self.assertEqual(len({id(mlp._stage.kernel) for mlp, _, _ in cases}), 3)
        # All are alive and take turns: each keeps the kernel and the weights of its own.
        for _ in range(3):
            for mlp, x, alone in cases:
                np.testing.assert_array_equal(evaluate(mlp, x), alone)

    def test_the_same_architecture_with_other_weights_shares_the_kernel_and_keeps_its_weights(self):
        rng = np.random.default_rng(17)
        sizes = (9, 40, 24, 5)
        x = random_rows(rng, 333, 9)
        first_layers, second_layers = random_layers(rng, sizes), random_layers(rng, sizes)
        first = TensorCoreMLP(first_layers, "relu", device=DEVICE)
        alone = evaluate(first, x)
        second = TensorCoreMLP(second_layers, "relu", device=DEVICE)
        self.assertIs(second._stage.kernel, first._stage.kernel)
        for _ in range(2):
            np.testing.assert_array_equal(evaluate(first, x), alone)
            self.assert_follows(first_layers, "relu", x, evaluate(first, x))
            self.assert_follows(second_layers, "relu", x, evaluate(second, x))
        self.assertGreater(np.abs(evaluate(second, x) - alone).max(), 0.1)

    def test_a_row_with_an_input_beyond_the_float16_range_gets_nan_and_the_other_rows_keep_their_bits(self):
        rng = np.random.default_rng(18)
        # Row 3 shares its warp with 15 others, row 40 lies in the third and last warp.
        faults = {
            "1e5": 1.0e5,
            "-7e4": -7.0e4,
            "the first value that rounds to infinity": 65520.0,
            "infinity": np.inf,
            "minus infinity": -np.inf,
            "NaN": np.nan,
        }
        for sizes in ((6, 64, 64, 3), (5, 17, 3), (16, 16)):
            for activation in ACTIVATIONS:
                layers = random_layers(rng, sizes)
                mlp = TensorCoreMLP(layers, activation, device=DEVICE)
                x = random_rows(rng, 41, sizes[0])
                finite = evaluate(mlp, x)
                self.assert_follows(layers, activation, x, finite)
                for label, value in faults.items():
                    with self.subTest(sizes=sizes, activation=activation, fault=label):
                        faulty = x.copy()
                        faulty[3, sizes[0] - 1] = value
                        faulty[40, 0] = value
                        outputs = evaluate(mlp, faulty)
                        self.assertTrue(np.isnan(outputs[[3, 40]]).all())
                        np.testing.assert_array_equal(
                            np.delete(outputs, [3, 40], axis=0), np.delete(finite, [3, 40], axis=0)
                        )
                # The next evaluation starts anew: finite inputs give the bits they gave before.
                np.testing.assert_array_equal(evaluate(mlp, x), finite)

    def test_inputs_and_hidden_activations_are_rounded_to_the_nearest_float16(self):
        rng = np.random.default_rng(27)
        identity = (np.eye(16), np.zeros(16))
        # Values of every size float16 holds, among them ties, which go to the even neighbour: 1 + 2^-11 down to
        # 1, 1 + 3 * 2^-11 up to 1 + 2^-9, and a little above and below a tie.
        x = (rng.standard_normal((64, 16)) * np.exp(rng.uniform(-12.0, 9.0, (64, 16)))).astype(np.float32)
        x[0, :6] = (1.0 + 2.0**-11, 1.0 + 3.0 * 2.0**-11, -1.0 - 2.0**-11, 1.0 + 2.0**-11 + 2.0**-20, 3.0e-8, 0.1)
        x[1, :2] = (1.0 + 2.0**-11 - 2.0**-20, 65519.0)
        self.assertGreater(np.abs(x).max(), 1000.0)
        self.assertLess(np.abs(x).max(), 65520.0)
        # A layer of ones on the diagonal returns its inputs as the operand held them.
        outputs = evaluate(TensorCoreMLP([identity], device=DEVICE), x)
        np.testing.assert_array_equal(outputs, x.astype(np.float16).astype(np.float32))
        np.testing.assert_array_equal(outputs[0, :4], (1.0, 1.0 + 2.0**-9, -1.0, 1.0 + 2.0**-10))
        # Hidden activations: float16 values of 1 to 2 plus a float32 bias below their spacing of 2^-10, a sum
        # that float32 holds exactly, through relu and a second layer of ones on the diagonal.
        steps = rng.integers(0, 1024, (64, 16))
        steps[0] = 0
        x = (1.0 + steps * 2.0**-10).astype(np.float32)
        bias = rng.integers(1, 1024, 16) * 2.0**-20
        bias[:4] = (2.0**-11, 2.0**-11 + 2.0**-20, 2.0**-11 - 2.0**-20, 0.0)
        outputs = evaluate(TensorCoreMLP([(np.eye(16), bias), identity], "relu", device=DEVICE), x)
        expected = (x + bias.astype(np.float32)).astype(np.float16).astype(np.float32)
        np.testing.assert_array_equal(outputs, expected)
        np.testing.assert_array_equal(outputs[0, :4], (1.0, 1.0 + 2.0**-10, 1.0, 1.0))

    def test_a_hidden_unit_is_its_activation_function_to_within_half_a_float16_spacing(self):
        # Inputs that float16 holds, every 1/256 from -8 to 8, pass a layer of ones on the diagonal, the
        # activation, the rounding to float16 and a second such layer: the output is the rounded function value.
        x = np.zeros((257, 16), dtype=np.float32)
        x.ravel()[:4097] = np.arange(-2048, 2049) / 256.0
        identity = (np.eye(16), np.zeros(16))
        for activation in ACTIVATIONS:
            with self.subTest(activation=activation):
                outputs = evaluate(TensorCoreMLP([identity, identity], activation, device=DEVICE), x)
                expected = FUNCTIONS[activation](x.astype(np.float64))
                # Half the distance of neighbouring float16 values at the output, and 2e-6 of the larger of one and
                # the value for the function in float32. Measured on cuda:0 (NVIDIA GB10): GELU, whose series
                # is 3e-7 off, went 4.9e-7 beyond the half distance, the other three less than 1e-8.
                allowed = 0.5 * np.spacing(np.abs(outputs).astype(np.float16)).astype(np.float64)
                allowed += 2.0e-6 * np.maximum(1.0, np.abs(expected))
                excess = np.abs(outputs - expected) - allowed
                self.assertLessEqual(excess.max(), 0.0, f"at x = {x.ravel()[np.argmax(excess)]}")
                self.assertGreater(np.abs(expected).max(), 0.99)

    def test_sixty_layers_build_and_each_reads_its_own_records(self):
        # Every layer permutes its 16 units in a way of its own and adds 0, 1/64 or 2/64 to each. Inputs that
        # are multiples of 1/64 below 8 stay multiples of 1/64 below 32, which float16 holds: the outputs are
        # exact, and a layer that read the records of another would give other ones.
        rng = np.random.default_rng(28)
        layers = [(np.eye(16)[rng.permutation(16)], rng.integers(0, 3, 16) / 64.0) for _ in range(60)]
        x = rng.integers(0, 512, (50, 16)).astype(np.float32) / 64.0
        outputs = evaluate(TensorCoreMLP(layers, "relu", device=DEVICE), x)
        np.testing.assert_array_equal(outputs, reference(layers, "relu", x))
        self.assertGreater(outputs.max(), 8.0)

    def test_the_largest_values_that_float16_holds_are_evaluated(self):
        # One weight of 2^-10: the output is the rounded input times that, and both are exact in float32.
        mlp = TensorCoreMLP([(np.array([[2.0**-10]]), np.zeros(1))], device=DEVICE)
        x = np.array([[65504.0], [-65504.0], [65519.0], [-65519.0], [65520.0], [1.0e-8]], dtype=np.float32)
        outputs = evaluate(mlp, x)[:, 0]
        # 65519 rounds to 65504, the largest float16 value; 65520 would round to infinity.
        np.testing.assert_array_equal(outputs[:4], np.array([65504.0, -65504.0, 65504.0, -65504.0]) * 2.0**-10)
        self.assertTrue(np.isnan(outputs[4]))
        # A value below the smallest float16 value, 6.0e-8, rounds to zero.
        self.assertEqual(outputs[5], 0.0)

    def test_a_hidden_activation_beyond_the_float16_range_makes_its_row_nan(self):
        # One hidden unit of 100 x and one output of half that unit, exact in float16 up to 60000.
        layers = [(np.array([[100.0]]), np.zeros(1)), (np.array([[0.5]]), np.zeros(1))]
        x = np.array([[600.0], [700.0], [1.0], [-700.0]], dtype=np.float32)
        expected = {
            # 70000 leaves the range; relu(-70000) is zero and tanh stays within one.
            "relu": (30000.0, np.nan, 50.0, 0.0),
            "silu": (30000.0, np.nan, 50.0, 0.0),
            "gelu": (30000.0, np.nan, 50.0, 0.0),
            "tanh": (0.5, 0.5, 0.5, -0.5),
        }
        for activation, values in expected.items():
            with self.subTest(activation=activation):
                outputs = evaluate(TensorCoreMLP(layers, activation, device=DEVICE), x)[:, 0]
                np.testing.assert_allclose(outputs, values, rtol=1.0e-6, atol=1.0e-30)

    def test_weights_beyond_the_float16_range_are_refused_with_their_layer(self):
        rng = np.random.default_rng(19)
        layers = random_layers(rng, (6, 20, 20, 3))
        beyond = [(weight.copy(), bias.copy()) for weight, bias in layers]
        beyond[1][0][7, 2] = -1.0e5
        # The refusal replaces NumPy's overflow warning, after which every output would be NaN.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            message = r"weight of layers\[1\] as float16, .* 65504; it has an entry of size 100000\. Float32MLP"
            with self.assertRaisesRegex(ValueError, message):
                TensorCoreMLP(beyond, device=DEVICE)
        # The largest value of the range is stored as it is, and a bias, which stays float32, may be larger.
        largest = [(weight.copy(), bias.copy()) for weight, bias in layers]
        largest[1][0][7, 2] = 65504.0
        largest[2][1][0] = 1.0e6
        x = random_rows(rng, 20, 6)
        outputs = evaluate(TensorCoreMLP(largest, "tanh", device=DEVICE), x)
        np.testing.assert_allclose(outputs, reference(largest, "tanh", x), rtol=1.0e-6, atol=TENSOR_CORE_PEAK_TOLERANCE)
        # The class the message names does evaluate the refused weights.
        float32 = evaluate(Float32MLP(beyond, "tanh", device=DEVICE), x)
        np.testing.assert_allclose(float32, reference(beyond, "tanh", x), rtol=1.0e-5, atol=1.0e-5)

    def test_more_rows_than_one_launch_holds_are_refused(self):
        rng = np.random.default_rng(20)
        mlp = TensorCoreMLP(random_layers(rng, (6, 64, 3)), device=DEVICE)
        # Two threads per row in whole warps have to stay below 2^31 threads.
        self.assertEqual(32 * -(-mlp_module.MAX_ROWS // 16), 2**31 - 32)
        inputs = wp.zeros((33, 6), dtype=wp.float32, device=DEVICE)
        outputs = wp.zeros((33, 3), dtype=wp.float32, device=DEVICE)
        with mock.patch.object(mlp_module, "MAX_ROWS", 32):
            with self.assertRaisesRegex(ValueError, "at most 32 rows at a time, got 33"):
                mlp.evaluate(inputs, outputs)
            # The bound itself is evaluated.
            mlp.evaluate(inputs[:32], outputs[:32])
        mlp.evaluate(inputs, outputs)

    def test_arrays_of_another_shape_are_refused(self):
        rng = np.random.default_rng(21)
        mlp = TensorCoreMLP(random_layers(rng, (6, 64, 3)), device=DEVICE)
        inputs = wp.zeros((33, 6), dtype=wp.float32, device=DEVICE)
        with self.assertRaisesRegex(ValueError, r"'outputs' must have the shape \(rows, 3\) .* got \(33, 4\)"):
            mlp.evaluate(inputs, wp.zeros((33, 4), dtype=wp.float32, device=DEVICE))
        with self.assertRaisesRegex(ValueError, f"'inputs' must be contiguous and live on {DEVICE}"):
            mlp.evaluate(wp.zeros((33, 6), dtype=wp.float32, device="cpu"), inputs)


@unittest.skipUnless(AVAILABLE, NEEDS_TENSOR_CORES)
class TestRecordedTensorCoreMLP(unittest.TestCase):
    def setUp(self):
        rng = self.rng = np.random.default_rng(22)
        self.layers = random_layers(rng, (6, 64, 64, 3))
        self.mlp = TensorCoreMLP(self.layers, "silu", device=DEVICE)
        self.inputs = wp.array(random_rows(rng, 1000, 6), dtype=wp.float32, device=DEVICE)
        self.outputs = wp.full((1000, 3), 7.0, dtype=wp.float32, device=DEVICE)

    def replays_like_the_eager_evaluation(self, graph):
        for _ in range(2):
            x = random_rows(self.rng, 1000, 6)
            self.inputs.assign(x)
            wp.capture_launch(graph)
            replayed = self.outputs.numpy().copy()
            expected = reference(self.layers, "silu", x)
            self.assertLess(np.abs(difference(replayed, expected)).max(), TENSOR_CORE_PEAK_TOLERANCE)
            self.outputs.zero_()
            self.mlp.evaluate(self.inputs, self.outputs)
            np.testing.assert_array_equal(self.outputs.numpy(), replayed)

    def test_a_recorded_evaluation_replays_with_new_inputs_like_the_eager_one(self):
        # The recorded evaluation is the first one: the construction has compiled the kernel already.
        with wp.ScopedCapture(device=DEVICE) as capture:
            self.mlp.evaluate(self.inputs, self.outputs)
        # Recording runs nothing.
        np.testing.assert_array_equal(self.outputs.numpy(), 7.0)
        self.replays_like_the_eager_evaluation(capture.graph)

    def test_a_graph_of_one_architecture_replays_after_another_architecture_is_built(self):
        with wp.ScopedCapture(device=DEVICE) as capture:
            self.mlp.evaluate(self.inputs, self.outputs)
        # Sizes that no other test of this file names: their kernel is made and loaded here.
        sizes = (11, 23, 4)
        made = len(stage._KERNELS)
        layers = random_layers(self.rng, sizes)
        x = random_rows(self.rng, 50, 11)
        other = evaluate(TensorCoreMLP(layers, "relu", device=DEVICE), x)
        self.assertEqual(len(stage._KERNELS), made + 1)
        self.assertLess(np.abs(difference(other, reference(layers, "relu", x))).max(), TENSOR_CORE_PEAK_TOLERANCE)
        self.replays_like_the_eager_evaluation(capture.graph)

    def test_two_evaluations_in_one_graph_feed_one_another(self):
        # The outputs of the first are the inputs of a second perceptron of another architecture.
        second_layers = random_layers(self.rng, (3, 40, 2))
        second = TensorCoreMLP(second_layers, "tanh", device=DEVICE)
        final = wp.zeros((1000, 2), dtype=wp.float32, device=DEVICE)
        with wp.ScopedCapture(device=DEVICE) as capture:
            self.mlp.evaluate(self.inputs, self.outputs)
            second.evaluate(self.outputs, final)
        x = random_rows(self.rng, 1000, 6)
        self.inputs.assign(x)
        wp.capture_launch(capture.graph)
        middle = self.outputs.numpy()
        expected = reference(self.layers, "silu", x)
        self.assertLess(np.abs(difference(middle, expected)).max(), TENSOR_CORE_PEAK_TOLERANCE)
        expected = reference(second_layers, "tanh", middle)
        self.assertLess(np.abs(difference(final.numpy(), expected)).max(), TENSOR_CORE_PEAK_TOLERANCE)
        self.assertGreater(root_mean_square(expected), 0.1)


@unittest.skipUnless(AVAILABLE, NEEDS_TENSOR_CORES)
class TestMemory(unittest.TestCase):
    def test_evaluations_stay_inside_their_arrays_for_these_row_counts_and_sizes(self):
        """The two arrays of a perceptron and its inputs and outputs lie between guards; two fills, the same bits.

        A write past an array changes a guard. A read past an array meets zeros in one run and, in the other, bytes
        of 255, a NaN as a float and as a float16. The outputs of both runs have to equal those of a perceptron on
        ordinary allocations bit for bit.

        What this cannot show: a read that reaches no output. The rows that fill the last warp read the last row
        of the inputs instead of the memory behind them, and nothing computed from them is stored.
        """
        rng = np.random.default_rng(23)
        # Around the 16 rows of a warp and the 256 threads of a block, which hold 128 rows.
        counts = (1, 2, 15, 16, 17, 31, 32, 33, 47, 127, 128, 129, 255, 257, 513)
        for sizes in ((1, 1), (5, 3), (6, 64, 64, 3), (33, 17, 100, 1), (3, 20, 50, 130, 7)):
            layers = random_layers(rng, sizes)
            for rows in counts:
                with self.subTest(sizes=sizes, rows=rows):
                    x = random_rows(rng, rows, sizes[0])
                    plain = evaluate(TensorCoreMLP(layers, "silu", device=DEVICE), x)
                    self.assertTrue(np.isfinite(plain).all())
                    for fill in (0, 255):
                        guarded = GuardedArrays(fill)
                        # The stream of weights and the table of biases, which the stage makes.
                        with mock.patch.object(stage, "_on_device", guarded.make):
                            mlp = TensorCoreMLP(layers, "silu", device=DEVICE)
                        self.assertEqual(len(guarded.allocations), 2)
                        inputs = guarded.make(x, wp.float32)
                        outputs = guarded.make(np.full((rows, sizes[-1]), 7.0), wp.float32)
                        for _ in range(2):
                            mlp.evaluate(inputs, outputs)
                        np.testing.assert_array_equal(outputs.numpy(), plain, err_msg=f"fill {fill}")
                        self.assertEqual(guarded.damaged(), [], f"fill {fill}")
                        # NaN inputs take the other side of every selection.
                        inputs.fill_(np.nan)
                        mlp.evaluate(inputs, outputs)
                        self.assertTrue(np.isnan(outputs.numpy()).all())
                        self.assertEqual(guarded.damaged(), [], f"fill {fill}, NaN inputs")


@unittest.skipUnless(AVAILABLE, NEEDS_TENSOR_CORES)
class TestHeaderSizes(unittest.TestCase):
    def test_native_code_with_an_odd_number_of_fragments_does_not_compile(self):
        # The parts take the fragments of 8 columns in pairs: with a size padded to 8 and not to 16 they would
        # leave the last fragment out without a word. The header refuses such a size when the code is compiled;
        # the compiler prints its three refusals among the output of the tests.
        calls = ("load_bias<{}>(a, table)", "affine<{}>(a, table, table)", "linear<1, {}>(a, x, stream)")
        for index, call in enumerate(calls):
            for fragments in (8, 9):
                module = wp.get_module(f"tests.test_tensor_cores.fragments_{index}_{fragments}")
                source = FRAGMENTS_SOURCE % call.format(fragments)
                build = wp.ModuleBuildOptions(extra_cuda_preamble=native.cuda_preamble({}, source))
                wp.set_module_options({"enable_backward": False, "extra_build_options": build}, module=module)
                reporter = wp.kernel(_reporter_body, module=module)
                with self.subTest(call=call, fragments=fragments):
                    if fragments % 2 == 0:
                        tensor_cores.load_kernels(reporter, DEVICE)
                    else:
                        with self.assertRaisesRegex(RuntimeError, f"did not compile or load on {DEVICE}"):
                            tensor_cores.load_kernels(reporter, DEVICE)


class TestVectorArrays(unittest.TestCase):
    def test_arrays_of_vec3_are_the_rows_of_a_perceptron_through_their_float32_views_without_a_copy(self):
        """The particle arrays of a Newton state are ``wp.vec3``: ``array.view(wp.float32)`` has the shape (n, 3)."""
        rng = np.random.default_rng(24)
        layers = random_layers(rng, (3, 32, 3))
        x = random_rows(rng, 1000, 3)
        expected = reference(layers, "tanh", x)
        classes = [(Float32MLP, FLOAT32_TOLERANCE)]
        if AVAILABLE:
            classes.append((TensorCoreMLP, TENSOR_CORE_PEAK_TOLERANCE))
        for cls, tolerance in classes:
            with self.subTest(cls=cls.__name__):
                positions = wp.array(x, dtype=wp.vec3, device=DEVICE)
                forces = wp.zeros(1000, dtype=wp.vec3, device=DEVICE)
                inputs, outputs = positions.view(wp.float32), forces.view(wp.float32)
                self.assertEqual((inputs.shape, inputs.ptr, outputs.ptr), ((1000, 3), positions.ptr, forces.ptr))
                cls(layers, "tanh", device=DEVICE).evaluate(inputs, outputs)
                self.assertLess(np.abs(difference(forces.numpy(), expected)).max(), tolerance)
                self.assertGreater(root_mean_square(forces.numpy()), 0.1)


if __name__ == "__main__":
    unittest.main()
