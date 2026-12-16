# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""The tensor-core kernels follow the float32 network within float16 rounding, stay inside their arrays and replay.

Also here: which declarations the kernels take and how their LayerNorms are folded, the bits of the two stages of
the bundled network on pinned inputs, the activation functions of the kernels against float64, and what the solver
does with its ``network`` argument and with native code that does not build.
"""

import dataclasses
import hashlib
import importlib.util
import itertools
import os
import re
import subprocess
import sys
import tempfile
import tracemalloc
import unittest
import warnings
from pathlib import Path
from unittest import mock

import newton
import numpy as np
import warp as wp

import newton_solver_fem
from newton_solver_fem import SolverNeuralSoftOptimizer
from newton_solver_fem._src import tensor_cores
from newton_solver_fem._src.solvers.neural_soft_optimizer import solver as solver_module
from newton_solver_fem._src.solvers.neural_soft_optimizer.declaration import NetworkDeclaration
from newton_solver_fem._src.solvers.neural_soft_optimizer.inference import tensor_core_network
from newton_solver_fem._src.solvers.neural_soft_optimizer.inference.network import ReferenceNetwork, mesh_neighbours
from newton_solver_fem._src.solvers.neural_soft_optimizer.inference.tensor_core_network import TensorCoreNetwork
from newton_solver_fem._src.solvers.neural_soft_optimizer.weights import (
    INITIAL_LOG_SCALE,
    MIN_LOG_SCALE,
    NetworkWeights,
)
from newton_solver_fem._src.tensor_cores import native as tensor_cores_native

# The native header of the stages is compiled into the Warp module of this file as well, so that a kernel here can
# call its functions one by one.
wp.set_module_options(
    {"extra_build_options": wp.ModuleBuildOptions(extra_cuda_preamble=tensor_cores_native.cuda_preamble({}, ""))}
)

# The float64 reference, whose random weights and grids this file uses, is loaded by its path, so that this module
# runs under discovery from the tests folder and as tests.<module> from the repository root alike.
_SPEC = importlib.util.spec_from_file_location(
    "neural_soft_reference", Path(__file__).with_name("neural_soft_reference.py")
)
reference = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = reference
_SPEC.loader.exec_module(reference)

bundled = NetworkDeclaration.bundled
DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")
ON_CUDA = wp.get_device(DEVICE).is_cuda
AVAILABLE = tensor_core_network.is_available(DEVICE)
NEEDS_TENSOR_CORES = "The tensor-core kernels need a CUDA device for which Warp compiles sm_80 or newer."
ASSETS = Path(newton_solver_fem.__file__).parent / "examples/assets"
NAMES = ("gradient", "last_gradient", "last_update", "log_scale", "update", "new_log_scale")

# Float16 keeps 11 bits: one rounding moves a value of order one by up to 2.4e-4, and a direction passes about ten
# rounded activations and seven layers of rounded weights. The differences are those of the direction, the update
# divided by the step scale exp(new_log_scale) of the float32 network, and of the new logarithm of the step scale.
# Measured on cuda:0 (NVIDIA GB10) against the float32 network over every case of this file that uses these bounds,
# with random weights: largest direction difference 5.4e-4, largest root mean square over the free rows of a case
# 1.5e-4, largest difference of the logarithm 1.4e-4. The bounds are four to five times that.
DIRECTION_PEAK_TOLERANCE = 2.5e-3
DIRECTION_RMS_TOLERANCE = 6.0e-4
LOG_SCALE_TOLERANCE = 6.0e-4
# With the bundled weights on the Baymax mesh and the inputs of that test the same three differences were 2.8e-3,
# 4.3e-4 and 5.7e-6; the bounds of the first two are three and a half and four times that.
BUNDLED_PEAK_TOLERANCE = 1.0e-2
BUNDLED_RMS_TOLERANCE = 1.7e-3
# Other declarations with drawn weights: the bundled family at widths 64 and 256, the second declaration of the
# repository, one that holds every kind of step and drawn ones of one to three stages. Over those of that test and
# of two more seeds the same three differences were 2.0e-3, 4.1e-4 and 1.4e-4; the bounds of the first two are four
# and three and a half times that.
OTHER_PEAK_TOLERANCE = 8.0e-3
OTHER_RMS_TOLERANCE = 1.5e-3

# The activation functions of the native code against their float64 definitions, as the error divided by the
# larger of one and the size of the value. Measured on cuda:0 (NVIDIA GB10) over the two grids of that test: GELU,
# whose error function is a polynomial approximation, 4.9e-7; the SiLU of the tensor-core layers, built on an
# approximate reciprocal and exponential, 1.6e-7; the SiLU of the scale head 1.2e-7; the soft clip 2.4e-7. The
# bounds are four times the largest of each group.
GELU_TOLERANCE = 2.0e-6
ACTIVATION_TOLERANCE = 1.0e-6

# Vertices before and behind every array of the memory test that must keep their fill.
GUARD = 8192

# Step size [s] of the solvers built here.
DT = 1.0 / 240.0


def grid_edges(cells) -> np.ndarray:
    """Edges of the grid of ``cells`` cubes split into tetrahedra, shape (M, 2)."""
    return reference.tetrahedron_edges(reference.grid_tetrahedra(cells))


def fixed_rows(rng: np.random.Generator, vertex_count: int) -> np.ndarray:
    """A mask that holds about one vertex in twenty, among them the first and the last."""
    fixed = rng.random(vertex_count) < 0.05
    fixed[[0, vertex_count - 1]] = True
    return fixed


def draw_episode(rng, edges, fixed, *, gradient_scale=1.0, history=True):
    """Inputs as a solver iteration produces them on the mesh of ``edges``, as an ``Episode`` of the reference.

    The rows of the gradient span several orders of magnitude, the last update is of the size of the step scale
    and the step scale differs per axis. Without ``history`` the last gradient and the last update are zero, as in
    the first iteration of a time step. Fixed rows carry reaction forces of 1e6 that the network has to ignore.
    """
    count = len(fixed)
    gradient = gradient_scale * rng.standard_normal((count, 3)) * np.exp(rng.standard_normal((count, 1)))
    last_gradient = 0.6 * gradient + 0.4 * gradient_scale * rng.standard_normal((count, 3))
    log_scale = INITIAL_LOG_SCALE + rng.uniform(-1.0, 1.0, 3)
    last_update = 2.0 * np.exp(log_scale) * rng.standard_normal((count, 3))
    if not history:
        last_gradient[:] = 0.0
        last_update[:] = 0.0
    for vector in (gradient, last_gradient, last_update):
        vector[fixed] = 1.0e6
    values = (gradient, last_gradient, last_update, log_scale)
    return reference.Episode(edges, fixed, *(value.astype(np.float32) for value in values))


def buffers(vertex_count: int) -> dict[str, wp.array]:
    """The six Warp arrays one network binds; the two outputs start at 7, so an entry that is not written shows."""
    arrays = {
        name: wp.zeros(3, dtype=wp.float32, device=DEVICE)
        if "log_scale" in name
        else wp.zeros(vertex_count, dtype=wp.vec3, device=DEVICE)
        for name in NAMES
    }
    arrays["update"].fill_(wp.vec3(7.0))
    arrays["new_log_scale"].fill_(7.0)
    return arrays


def assign(arrays: dict[str, wp.array], episode) -> None:
    """Copy the four inputs of ``episode`` into ``arrays``."""
    for name in NAMES[:4]:
        arrays[name].assign(getattr(episode, name))


def outputs(arrays: dict[str, wp.array]) -> tuple[np.ndarray, np.ndarray]:
    """Host copies of the update, shape (N, 3), and of the new logarithm of the step scale, shape (3,)."""
    return arrays["update"].numpy().copy(), arrays["new_log_scale"].numpy().copy()


def bound(network_class, weights, episode):
    """A network of ``network_class`` for the mesh of ``episode`` and the buffers it is bound to, still unassigned."""
    network = network_class(weights, episode.edges, episode.fixed, device=DEVICE)
    arrays = buffers(len(episode.fixed))
    network.bind(**arrays)
    return network, arrays


def evaluate(network_class, weights, episode) -> tuple[np.ndarray, np.ndarray]:
    """Outputs of a new network of ``network_class`` for the mesh and the inputs of ``episode``."""
    network, arrays = bound(network_class, weights, episode)
    assign(arrays, episode)
    network.evaluate()
    return outputs(arrays)


def root_mean_square(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def with_entry(episode, name: str, index, value: float):
    """Copy of ``episode`` whose input ``name`` holds ``value`` at ``index``."""
    values = getattr(episode, name).copy()
    values[index] = value
    return dataclasses.replace(episode, **{name: values})


def two_tetrahedra(device):
    """A model of two tetrahedra with edges of 0.1 m that share a face; every particle weighs 10 g."""
    builder = newton.ModelBuilder()
    for point in ((0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, 0.0, 0.1), (0.1, 0.1, 0.1)):
        builder.add_particle(pos=point, vel=(0.0, 0.0, 0.0), mass=0.01, radius=0.0)
    for tetrahedron in ((0, 1, 2, 3), (1, 2, 3, 4)):
        builder.add_tetrahedron(*tetrahedron, k_mu=1.0e4, k_lambda=1.0e4, k_damp=0.0)
    return builder.finalize(device=device)


@wp.func_native(
    """
#ifdef TENSOR_CORES_AVAILABLE
    float values[32];
    for (int i = 0; i < 32; ++i)
        values[i] = x.data[32 * tid + i];
    tensor_cores::gelu<32>(values);
    for (int i = 0; i < 32; ++i) {
        gelu.data[32 * tid + i] = values[i];
        silu.data[32 * tid + i] = tensor_cores::silu(x.data[32 * tid + i]);
    }
#endif
"""
)
def _activations_native(
    x: wp.array[wp.float32],
    gelu: wp.array[wp.float32],
    silu: wp.array[wp.float32],
    tid: int,
): ...


@wp.kernel(enable_backward=False)
def _activations(
    x: wp.array[wp.float32],
    gelu: wp.array[wp.float32],
    silu: wp.array[wp.float32],
    scale_head_silu: wp.array[wp.float32],
    soft_clip: wp.array[wp.float32],
):
    tid = wp.tid()
    _activations_native(x, gelu, silu, tid)
    for i in range(32):
        scale_head_silu[32 * tid + i] = tensor_core_network.activate(x[32 * tid + i], 0)
        soft_clip[32 * tid + i] = tensor_core_network._soft_clip(x[32 * tid + i])


def kernel_activations(x: np.ndarray) -> dict[str, np.ndarray]:
    """What the kernels compute for the float32 values ``x``, whose number is a multiple of 32.

    ``gelu`` is the native function of the wide perceptron, taken 32 values at a time as a stage takes them, and
    ``silu`` the native one of the encoder and of the direction head; ``scale_head_silu`` is the Warp function of
    the scale head and ``soft_clip`` the Warp function that bounds the features. Each entry has the shape of ``x``.
    """
    names = ("gelu", "silu", "scale_head_silu", "soft_clip")
    results = [wp.zeros(len(x), dtype=wp.float32, device=DEVICE) for _ in names]
    wp.launch(_activations, len(x) // 32, [wp.array(x, dtype=wp.float32, device=DEVICE), *results], device=DEVICE)
    return {name: result.numpy() for name, result in zip(names, results, strict=True)}


def scattered_edges(rng, vertex_count: int, hub: bool) -> np.ndarray:
    """Random edges among the first half of the vertices, which leave the second half without any.

    With ``hub`` the last vertex is joined to every other one, so its list holds all vertices.
    """
    edges = rng.integers(0, max(vertex_count // 2, 1), size=(vertex_count, 2))
    if hub:
        others = np.arange(vertex_count - 1)
        edges = np.concatenate((edges, np.stack((others, np.full_like(others, vertex_count - 1)), axis=1)))
    return edges.astype(np.int32)


class GuardedArrays:
    """Makes Warp arrays inside larger allocations whose bytes before and behind the array hold one value."""

    def __init__(self, fill: int):
        self.fill = fill
        self.allocations = []

    def make(self, values: np.ndarray, dtype, device=DEVICE) -> wp.array:
        """``values`` as a Warp array of ``dtype`` with ``GUARD`` entries of the fill on either side of it.

        An entry is a number, a vector or, of an array of two dimensions, a row.
        """
        scalar = np.float32 if dtype in (wp.vec2, wp.vec3) else wp.dtype_to_numpy(dtype)
        values = np.ascontiguousarray(values, dtype=scalar)
        whole = np.empty((len(values) + 2 * GUARD, *values.shape[1:]), dtype=scalar)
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


@wp.kernel(enable_backward=False)
def _feed_back(
    update: wp.array[wp.vec3],
    new_log_scale: wp.array[wp.float32],
    limit: int,
    gradient: wp.array[wp.vec3],
    last_gradient: wp.array[wp.vec3],
    last_update: wp.array[wp.vec3],
    log_scale: wp.array[wp.float32],
    count: wp.array[wp.int32],
    proceed: wp.array[wp.int32],
):
    """Stand-in for a solver iteration: the proposal changes the next inputs and a counter ends the loop."""
    vertex = wp.tid()
    last_gradient[vertex] = gradient[vertex]
    last_update[vertex] = update[vertex]
    gradient[vertex] = 0.5 * gradient[vertex] + 1.0e3 * update[vertex]
    if vertex < 3:
        log_scale[vertex] = new_log_scale[vertex]
    if vertex == 0:
        count[0] = count[0] + 1
        proceed[0] = wp.where(count[0] < limit, 1, 0)


# A program for a new interpreter in which Warp compiles CUDA code for sm_75, which lacks the matrix instruction.
OLDER_COMPILE_TARGET = """
import sys

import numpy as np
import warp as wp

# Warp writes cubin for the device itself, and ignores the PTX target, where its toolkit is newer than the driver.
wp.config.cuda_output = "ptx"
wp.config.ptx_target_arch = 75

from newton_solver_fem._src.solvers.neural_soft_optimizer import solver
from newton_solver_fem._src.solvers.neural_soft_optimizer.inference import tensor_core_network
from newton_solver_fem._src.solvers.neural_soft_optimizer.inference.network import ReferenceNetwork
from newton_solver_fem import NetworkDeclaration
from newton_solver_fem._src.solvers.neural_soft_optimizer.weights import NetworkWeights

device = wp.get_device(sys.argv[1])
declaration = NetworkDeclaration.bundled()
weights = NetworkWeights(declaration, {name: np.zeros(shape, dtype=np.float32) for name, shape in declaration.shapes.items()})
assert device.get_cuda_compile_arch() == 75
try:
    tensor_core_network.check_support(device, weights)
except ValueError as error:
    print("support:", error)
assert solver._network_class(device, weights) is ReferenceNetwork
try:
    tensor_core_network.TensorCoreNetwork(weights, np.array([[0, 1]]), np.zeros(2, dtype=bool), device=device)
except ValueError as error:
    print("construction:", error)
# The native code is empty for this target: the module still builds, and loading it for use reports why not.
try:
    tensor_core_network.load_kernels(device, weights)
except RuntimeError as error:
    print("loading:", error)
"""


BUNDLED = reference.random_weights(np.random.default_rng(96), 96, 1)
"""Weights of the bundled family at the width and depth of the bundled file, whose stages the tests load."""


class TestSupport(unittest.TestCase):
    def test_declarations_beyond_the_limits_of_the_kernels_and_the_cpu_are_refused_with_the_reason(self):
        rng = np.random.default_rng(0)
        edges, fixed = grid_edges((1, 1, 1)), np.zeros(8, dtype=bool)
        pooled_and_stored = [("input", 9), ("linear", "a"), ("layer_norm", "n"), ("pool",), ("store", 0)]
        direction = [("neighbour_mean", 0, 32), ("linear", "d"), ("tanh",), ("output", 3)]
        narrow = [("input", 9), ("linear", "a"), ("layer_norm",), ("pool",), ("linear", "d"), ("tanh",), ("output", 3)]
        refused = {
            "rows of a slot need a number of columns that is a multiple of 32, got 16": bundled(16, 2),
            "rows of a slot need a number of columns that is a multiple of 32, got 48": bundled(48, 1),
            "'input_encoder.2' does not take the units of 'input_encoder.0' into 256 columns": bundled(288, 1),
            "at most 1024; the layer 'scale_head.0' has 1028 units": NetworkDeclaration(
                bundled().stages, bundled().units | {"scale_head.0": 1028}
            ),
            # A LayerNorm with a name stays where no layer behind it takes its gain and offset.
            'A "pool" needs a "layer_norm" without a name right before it': NetworkDeclaration(
                [pooled_and_stored, direction], {"a": 32, "d": 3, "scale_head.0": 32}
            ),
            '"layer_norm" needs a number of columns that is a multiple of 16, got 8': NetworkDeclaration(
                [narrow], {"a": 8, "d": 3, "scale_head.0": 8}
            ),
        }
        for message, declaration in refused.items():
            weights = reference.drawn_weights(rng, declaration)
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                tensor_core_network.check_support(DEVICE, weights)
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                TensorCoreNetwork(weights, edges, fixed, device=DEVICE)
        self.assertFalse(tensor_core_network.is_available("cpu"))
        with self.assertRaisesRegex(ValueError, "Warp compiles sm_80 or newer, got cpu"):
            tensor_core_network.check_support("cpu", BUNDLED)
        with self.assertRaisesRegex(ValueError, "Warp compiles sm_80 or newer, got cpu"):
            TensorCoreNetwork(BUNDLED, edges, fixed, device="cpu")

    def test_the_bundled_family_at_widths_of_32_to_256_and_the_second_declaration_are_taken(self):
        rng = np.random.default_rng(1)
        taken = [bundled(width, depth) for width in range(32, 257, 32) for depth in (1, 3)]
        for declaration in (*taken, reference.VARIANT, reference.EVERY_STEP):
            weights = reference.drawn_weights(rng, declaration)
            with self.subTest(units=declaration.units):
                # One module per stage, written and not compiled here.
                self.assertEqual(len(tensor_core_network.reporters(weights)), len(declaration.stages))
                if AVAILABLE:
                    tensor_core_network.check_support(DEVICE, weights)
                else:
                    with self.assertRaisesRegex(ValueError, NEEDS_TENSOR_CORES[:-1]):
                        tensor_core_network.check_support(DEVICE, weights)

    def test_the_folded_stages_compute_the_declared_network_in_float64(self):
        rng = np.random.default_rng(4)
        episode = reference.random_episode(rng, reference.grid_tetrahedra((2, 2, 2)), fixed_count=2)
        drawn = [reference.drawn_declaration(rng) for _ in range(8)]
        for declaration in (bundled(16, 2), reference.VARIANT, reference.EVERY_STEP, *drawn):
            weights = reference.drawn_weights(rng, declaration)
            stages, folded = tensor_core_network._stages(weights)
            self.assertTrue(all(array.dtype == np.float64 for array in folded.values()))
            update, log_scale = reference.expected(weights, episode)
            folded_update, folded_log_scale = reference.declared_forward(stages, folded, episode)
            self.assertGreater(np.abs(update).max(), 1.0e-6)
            # Folding reorders float64 products and sums; relative to the step scale that is rounding of order
            # 1e-16 per operation, far below this bound, while a wrong fold changes the direction by order one.
            with self.subTest(stages=declaration.stages):
                np.testing.assert_allclose(
                    folded_update / np.exp(log_scale), update / np.exp(log_scale), rtol=0.0, atol=1.0e-12
                )
                np.testing.assert_allclose(folded_log_scale, log_scale, rtol=0.0, atol=1.0e-12)

    def test_a_layer_norm_is_folded_where_one_layer_alone_reads_it(self):
        def named_norms(declaration):
            stages, _ = tensor_core_network._stages(reference.drawn_weights(np.random.default_rng(5), declaration))
            return stages, [step[1] for steps in stages for step in steps if step[0] == "layer_norm" and step[1:]]

        # The bundled family: the first norm of a block feeds the neighbour mean and a slot, the others one layer.
        stages, names = named_norms(bundled(32, 2))
        self.assertEqual(names, ["blocks.0.norm1", "blocks.1.norm1"])
        self.assertEqual(stages[0][:2], (("lanes", 9), ("clear_pool", 32)))
        self.assertEqual(sum(step == ("layer_norm",) for steps in stages for step in steps), 3)
        self.assertEqual(named_norms(reference.VARIANT)[1], [])
        # A norm in front of a layer that two steps name stays, and so does one whose value is kept.
        steps = [("input", 9), ("linear", "a"), ("layer_norm", "first"), ("linear", "s"), ("layer_norm", "second")]
        steps += [("linear", "s"), ("layer_norm", "kept"), ("keep",), ("linear", "b"), ("add",), ("layer_norm", "last")]
        steps += [("pool",), ("linear", "d"), ("tanh",), ("output", 3)]
        units = {"a": 32, "s": 32, "b": 32, "d": 3, "scale_head.0": 32}
        stages, names = named_norms(NetworkDeclaration([steps], units))
        self.assertEqual(names, ["first", "second", "kept"])
        # The stage of the "pool" is the first one: nothing clears its sums in a launch.
        self.assertEqual(stages[0][:2], (("lanes", 9), ("linear", "a")))

    def test_the_solver_takes_the_kernels_only_where_they_apply(self):
        rng = np.random.default_rng(1)
        device = wp.get_device(DEVICE)
        weights = {size: reference.random_weights(rng, *size) for size in ((96, 1), (96, 2), (16, 1))}
        self.assertIs(solver_module._network_class(wp.get_device("cpu"), weights[96, 1]), ReferenceNetwork)
        self.assertIs(solver_module._network_class(device, weights[16, 1]), ReferenceNetwork)
        expected = TensorCoreNetwork if AVAILABLE else ReferenceNetwork
        self.assertIs(solver_module._network_class(device, weights[96, 1]), expected)
        self.assertIs(solver_module._network_class(device, weights[96, 2]), expected)

    def test_the_module_builds_on_the_cpu_as_kernels_that_do_nothing(self):
        # Warp builds every kernel of a module for the device that asks for one of them, the CPU included; the
        # native code is empty there.
        reporters = tensor_core_network.reporters(BUNDLED)
        self.assertEqual(len(reporters), 2)
        for reporter in reporters:
            architecture = wp.full(1, -1, dtype=wp.int32, device="cpu")
            wp.launch(reporter, 1, [architecture], device="cpu")
            self.assertEqual(int(architecture.numpy()[0]), -1)

    @unittest.skipUnless(ON_CUDA, "The compile target is one of CUDA code.")
    def test_a_compile_target_older_than_sm_80_gets_the_float32_network(self):
        finished = subprocess.run(
            [sys.executable, "-c", OLDER_COMPILE_TARGET, DEVICE], capture_output=True, text=True, timeout=600
        )
        self.assertEqual(finished.returncode, 0, finished.stderr)
        for refusal in ("support", "construction"):
            self.assertIn(f"{refusal}: {NEEDS_TENSOR_CORES[:-1]}, got {DEVICE}.", finished.stdout)
        self.assertIn(
            f"loading: The tensor-core kernels were compiled without their matrix instruction on {DEVICE}: the "
            "native code reports architecture 0, Warp 750.",
            finished.stdout,
        )


@unittest.skipUnless(AVAILABLE, NEEDS_TENSOR_CORES)
class TestLoading(unittest.TestCase):
    def test_the_kernels_of_both_stages_compile_and_load_on_this_device_for_their_block_size(self):
        device = wp.get_device(DEVICE)
        with mock.patch.object(wp, "load_module", wraps=wp.load_module) as load:
            try:
                tensor_core_network.load_kernels(device, BUNDLED)
            except RuntimeError as error:
                self.fail(f"With Warp {wp.__version__} on {device} ({device.name}, sm_{device.arch}): {error}")
        # Each stage is a Warp module of its own, loaded for the ROW_BLOCK threads per block of its launch; the
        # other kernels of an evaluation are Warp kernels of the module of the network.
        blocks = [call.kwargs["block_dim"] for call in load.call_args_list]
        self.assertEqual(blocks, [tensor_core_network.ROW_BLOCK, tensor_core_network.ROW_BLOCK])
        modules = [call.args[0] for call in load.call_args_list]
        self.assertIsNot(modules[0], modules[1])
        # A profile shows each of them under the name of its stage, and they are the modules of the reporters.
        self.assertRegex(modules[0].name, r"\.optimizer_encode_[0-9a-f]{16}$")
        self.assertRegex(modules[1].name, r"\.optimizer_update_[0-9a-f]{16}$")
        self.assertEqual([reporter.module for reporter in tensor_core_network.reporters(BUNDLED)], modules)
        # The native code was compiled for the architecture that Warp names, and reports it in one entry.
        for reporter, fill in itertools.product(tensor_core_network.reporters(BUNDLED), (0, 255)):
            guarded = GuardedArrays(fill)
            architecture = guarded.make(np.zeros(1), wp.int32)
            wp.launch(reporter, 1, [architecture], device=device, block_dim=tensor_core_network.ROW_BLOCK)
            self.assertEqual(int(architecture.numpy()[0]), 10 * device.get_cuda_compile_arch())
            self.assertEqual(guarded.damaged(), [], f"fill {fill}")

    def test_a_failed_build_and_code_without_the_instruction_are_reported(self):
        relies = (
            "This code relies on experimental and internal features of Warp as found in 1.20.1, this is "
            f"{wp.__version__}; see the docstring of newton_solver_fem._src.tensor_cores.native."
        )
        message = f"did not compile or load on {DEVICE}: NVRTC refused the preamble {re.escape(relies)}$"
        with mock.patch.object(wp, "load_module", side_effect=Exception("NVRTC refused the preamble")):
            with self.assertRaisesRegex(RuntimeError, message) as refused:
                tensor_core_network.load_kernels(DEVICE, BUNDLED)
        self.assertEqual(str(refused.exception.__cause__), "NVRTC refused the preamble")
        # No architecture reaches sm_999: the same check refuses code that was compiled for one below sm_80.
        compiled = 10 * wp.get_device(DEVICE).get_cuda_compile_arch()
        message = f"without their matrix instruction on {DEVICE}: the native code reports architecture {compiled}, "
        with mock.patch.object(tensor_cores_native, "MINIMUM_ARCHITECTURE", 999):
            with self.assertRaisesRegex(RuntimeError, message):
                tensor_core_network.load_kernels(DEVICE, BUNDLED)


class TestSolverChoice(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(15)
        self.model = two_tetrahedra(DEVICE)
        self.weights = reference.random_weights(self.rng, 96, 1)

    def stepped(self, **options):
        """A solver of the two tetrahedra that has taken one step and moved them."""
        solver = SolverNeuralSoftOptimizer(self.model, self.weights, dt=DT, iterations=2, **options)
        state = self.model.state()
        solver.step(state, state, None, None, DT)
        moved = state.particle_q.numpy() - self.model.particle_q.numpy()
        self.assertTrue(np.isfinite(moved).all())
        self.assertGreater(np.abs(moved).max(), 0.0)
        return solver

    def test_the_solver_names_the_kernels_it_chose(self):
        solver = self.stepped()
        self.assertEqual(solver.network, "tensor_core" if AVAILABLE else "float32")
        self.assertIsInstance(solver._network, TensorCoreNetwork if AVAILABLE else ReferenceNetwork)
        other = SolverNeuralSoftOptimizer(self.model, reference.random_weights(self.rng, 16, 2), dt=DT)
        self.assertEqual(other.network, "float32")
        self.assertIsInstance(other._network, ReferenceNetwork)

    def test_a_file_of_the_second_declaration_steps_the_body_on_every_set_of_kernels(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "variant.npz"
            newton_solver_fem.save_weights(path, reference.drawn_weights(self.rng, reference.VARIANT))
            self.weights = newton_solver_fem.load_weights(path)
        self.assertEqual(self.weights.declaration.stages, reference.VARIANT.stages)
        for network in ("auto", "float32", "tensor_core")[: 3 if AVAILABLE else 2]:
            with self.subTest(network=network):
                solver = self.stepped(network=network)
                self.assertEqual(solver.network, "tensor_core" if AVAILABLE and network != "float32" else "float32")

    def test_the_float32_kernels_are_taken_on_request_without_loading_the_native_code(self):
        with mock.patch.object(tensor_core_network, "load_kernels") as load_kernels:
            solver = self.stepped(network="float32")
        load_kernels.assert_not_called()
        self.assertEqual(solver.network, "float32")
        self.assertIsInstance(solver._network, ReferenceNetwork)

    def test_the_tensor_core_kernels_on_request_are_refused_where_they_do_not_apply(self):
        with self.assertRaisesRegex(ValueError, "Warp compiles sm_80 or newer, got cpu"):
            SolverNeuralSoftOptimizer(two_tetrahedra("cpu"), self.weights, dt=DT, network="tensor_core")
        other = reference.random_weights(self.rng, 16, 2)
        with self.assertRaisesRegex(ValueError, "rows of a slot need a number of columns that is a multiple of 32"):
            SolverNeuralSoftOptimizer(self.model, other, dt=DT, network="tensor_core")
        for name in ("fp32", "Auto", None, 32):
            message = f"one of 'auto', 'tensor_core', 'float32', 'metal', got {name!r}"
            with self.subTest(network=name), self.assertRaisesRegex(ValueError, message):
                SolverNeuralSoftOptimizer(self.model, self.weights, dt=DT, network=name)

    @unittest.skipUnless(AVAILABLE, NEEDS_TENSOR_CORES)
    def test_the_tensor_core_kernels_are_taken_on_request(self):
        solver = self.stepped(network="tensor_core")
        self.assertEqual(solver.network, "tensor_core")
        self.assertIsInstance(solver._network, TensorCoreNetwork)

    @unittest.skipUnless(AVAILABLE, NEEDS_TENSOR_CORES)
    def test_native_code_that_does_not_build_gives_a_warning_and_the_float32_kernels(self):
        failure = RuntimeError(f"The tensor-core kernels did not compile or load on {DEVICE}: NVRTC said no.")
        expected = r"NVRTC said no\. The solver evaluates the network with its float32 kernels instead"
        with mock.patch.object(tensor_core_network, "load_kernels", side_effect=failure):
            with self.assertWarnsRegex(RuntimeWarning, expected) as warned:
                solver = self.stepped()
            # The warning names the line that built the solver.
            self.assertEqual(Path(warned.filename).resolve(), Path(__file__).resolve())
            self.assertEqual(solver.network, "float32")
            self.assertIsInstance(solver._network, ReferenceNetwork)
            # The class the solver takes without the warning's stack, as the tests of the step compose it.
            with self.assertWarnsRegex(RuntimeWarning, expected):
                chosen = solver_module._network_class(wp.get_device(DEVICE), self.weights)
            self.assertIs(chosen, ReferenceNetwork)
            # Asked for by name, the kernels are not replaced, and nothing of the solver is built before.
            with mock.patch.object(solver_module, "IncrementalPotential") as potential:
                with self.assertRaisesRegex(RuntimeError, "NVRTC said no"):
                    SolverNeuralSoftOptimizer(self.model, self.weights, dt=DT, network="tensor_core")
            potential.assert_not_called()


@unittest.skipUnless(AVAILABLE, NEEDS_TENSOR_CORES)
class TestActivationFunctions(unittest.TestCase):
    def test_the_activation_functions_equal_their_definitions(self):
        definitions = {
            "gelu": (reference.gelu, GELU_TOLERANCE),
            "silu": (reference.silu, ACTIVATION_TOLERANCE),
            "scale_head_silu": (reference.silu, ACTIVATION_TOLERANCE),
            "soft_clip": (reference.soft_clip, ACTIVATION_TOLERANCE),
        }
        # A fine grid where the functions bend, and a wide one that reaches their linear and constant ends.
        for bound in (12.0, 200.0):
            x = np.linspace(-bound, bound, 32 * 4096, dtype=np.float32)
            computed = kernel_activations(x)
            for name, (definition, tolerance) in definitions.items():
                with self.subTest(function=name, bound=bound):
                    expected = definition(x.astype(np.float64))
                    error = np.abs(computed[name] - expected) / np.maximum(np.abs(expected), 1.0)
                    self.assertLess(error.max(), tolerance, f"at x = {x[np.argmax(error)]}")

    def test_the_activation_functions_keep_a_nan_and_the_soft_clip_bounds_an_infinity(self):
        x = np.zeros(32, dtype=np.float32)
        x[:5] = (np.nan, np.inf, -np.inf, 1.0e30, -1.0e30)
        computed = kernel_activations(x)
        # A NaN among the inputs has to reach the outputs through every function between them.
        for name, values in computed.items():
            self.assertTrue(np.isnan(values[0]), name)
        np.testing.assert_array_equal(computed["soft_clip"][1:5], (10.0, -10.0, 10.0, -10.0))
        np.testing.assert_array_equal(computed["soft_clip"][5:], 0.0)


@unittest.skipUnless(AVAILABLE, NEEDS_TENSOR_CORES)
class TestTensorCoreNetwork(unittest.TestCase):
    def networks(self, weights, episode):
        """The kernels and the float32 network for the mesh of ``episode``, each with its bound buffers."""
        return bound(TensorCoreNetwork, weights, episode), bound(ReferenceNetwork, weights, episode)

    def assert_follows(self, networks, episode, peak=DIRECTION_PEAK_TOLERANCE, rms=DIRECTION_RMS_TOLERANCE):
        """Evaluate both networks on ``episode``, compare the outputs and return the direction of the float32 one."""
        for network, arrays in networks:
            assign(arrays, episode)
            network.evaluate()
        (_, ours), (_, theirs) = networks
        fixed = episode.fixed
        expected_log_scale = theirs["new_log_scale"].numpy()
        step = np.exp(expected_log_scale)
        expected = theirs["update"].numpy() / step
        direction = ours["update"].numpy() / step
        self.assertTrue(np.isfinite(direction).all())
        np.testing.assert_array_equal(ours["update"].numpy()[fixed], 0.0)
        difference = (direction - expected)[~fixed]
        self.assertLess(np.abs(difference).max(), peak)
        self.assertLess(root_mean_square(difference), rms)
        np.testing.assert_allclose(
            ours["new_log_scale"].numpy(), expected_log_scale, rtol=0.0, atol=LOG_SCALE_TOLERANCE
        )
        for name in NAMES[:4]:
            np.testing.assert_array_equal(ours[name].numpy(), getattr(episode, name), err_msg=name)
        return expected

    def test_the_kernels_follow_the_float32_network_on_grids_with_fixed_rows(self):
        rng = np.random.default_rng(2)
        # Eight vertices fill half a warp, 100 end inside the seventh, 729 inside the third block of 256 and 9,261
        # run 579 warps that add to the pooled sum at the same time.
        for cells in ((1, 1, 1), (4, 4, 3), (8, 8, 8), (20, 20, 20)):
            edges = grid_edges(cells)
            fixed = fixed_rows(rng, int(edges.max()) + 1)
            weights = reference.random_weights(rng, 96, 1)
            networks = self.networks(weights, draw_episode(rng, edges, fixed))
            # Gradients of a soft, a medium and a stiff problem: the normalisation has to absorb the scale.
            for gradient_scale, history in itertools.product((1.0e-3, 1.0, 1.0e3), (True, False)):
                with self.subTest(cells=cells, gradient_scale=gradient_scale, history=history):
                    episode = draw_episode(rng, edges, fixed, gradient_scale=gradient_scale, history=history)
                    expected = self.assert_follows(networks, episode)
                    # A zero output would compare nothing.
                    self.assertGreater(root_mean_square(expected[~fixed]), 0.03)

    def test_the_kernels_follow_the_float32_network_around_a_vertex_joined_to_all_others(self):
        rng = np.random.default_rng(3)
        # The neighbour table has as many slots as the longest list, here 601 rounded up to 602.
        for vertex_count in (600, 601):
            with self.subTest(vertex_count=vertex_count):
                edges = scattered_edges(rng, vertex_count, hub=True)
                fixed = fixed_rows(rng, vertex_count)
                fixed[-1] = False
                weights = reference.random_weights(rng, 96, 1)
                episode = draw_episode(rng, edges, fixed)
                networks = self.networks(weights, episode)
                self.assertEqual(networks[0][0]._stages[1].arrays.slots, 2 * ((vertex_count + 1) // 2))
                self.assert_follows(networks, episode)

    @unittest.skipUnless(importlib.util.find_spec("pxr") is not None, "Install the examples extra for USD assets")
    def test_the_kernels_follow_the_float32_network_with_the_bundled_weights_on_the_baymax_mesh(self):
        rng = np.random.default_rng(8965)
        mesh = newton_solver_fem.load_mesh(ASSETS / "tet_baymax.usda")[0]
        self.assertEqual((len(mesh.vertices), len(mesh.indices)), (8965, 38730))
        weights = newton_solver_fem.load_weights(ASSETS / "neural_soft_optimizer.npz")
        edges = reference.tetrahedron_edges(mesh.indices)
        fixed = fixed_rows(rng, len(mesh.vertices))
        networks = self.networks(weights, draw_episode(rng, edges, fixed))
        for gradient_scale in (1.0e-3, 1.0, 1.0e3):
            with self.subTest(gradient_scale=gradient_scale):
                episode = draw_episode(rng, edges, fixed, gradient_scale=gradient_scale)
                self.assert_follows(networks, episode, BUNDLED_PEAK_TOLERANCE, BUNDLED_RMS_TOLERANCE)

    def test_the_kernels_follow_the_float32_network_for_other_declarations_eagerly_and_recorded(self):
        rng = np.random.default_rng(32)
        edges = grid_edges((8, 8, 8))
        fixed = fixed_rows(rng, 729)
        # One draw of each number of stages. A network of one stage adds to the sums that the evaluation clears.
        drawn = {len(declaration.stages): declaration for declaration in map(reference.drawn_declaration, [rng] * 12)}
        self.assertEqual(set(drawn), {1, 2, 3})
        for declaration in (bundled(64, 2), bundled(256, 1), reference.VARIANT, reference.EVERY_STEP, *drawn.values()):
            weights = reference.drawn_weights(rng, declaration)
            with self.subTest(stages=declaration.stages):
                networks = self.networks(weights, draw_episode(rng, edges, fixed))
                for gradient_scale in (1.0, 1.0e3):
                    episode = draw_episode(rng, edges, fixed, gradient_scale=gradient_scale)
                    expected = self.assert_follows(networks, episode, OTHER_PEAK_TOLERANCE, OTHER_RMS_TOLERANCE)
                    self.assertGreater(root_mean_square(expected[~fixed]), 0.01)
                network, arrays = networks[0]
                eager = outputs(arrays)
                with wp.ScopedCapture(device=DEVICE) as capture:
                    network.evaluate()
                for _ in range(2):
                    arrays["update"].zero_()
                    wp.capture_launch(capture.graph)
                    for recorded, ours in zip(outputs(arrays), eager, strict=True):
                        np.testing.assert_array_equal(recorded, ours)

    def test_a_zero_gradient_gives_the_update_of_the_float32_network(self):
        rng = np.random.default_rng(5)
        edges = grid_edges((8, 8, 8))
        fixed = fixed_rows(rng, 729)
        episode = draw_episode(rng, edges, fixed)
        networks = self.networks(reference.random_weights(rng, 96, 1), episode)
        zero = np.zeros((729, 3), dtype=np.float32)
        # A body at rest without load, the first input of a static scene, and an iterate that reached the minimum
        # exactly. The root mean square of the gradient is zero in both; its lower bound keeps 0 / 0 out of the
        # features, and the last gradient of the second case saturates them.
        rest = dataclasses.replace(
            episode,
            gradient=zero,
            last_gradient=zero,
            last_update=zero,
            log_scale=np.full(3, INITIAL_LOG_SCALE, dtype=np.float32),
        )
        for name, inputs in (("rest", rest), ("converged", dataclasses.replace(episode, gradient=zero))):
            with self.subTest(case=name):
                expected = self.assert_follows(networks, inputs)
                # Biases alone drive this direction; a zero output would compare nothing.
                self.assertGreater(root_mean_square(expected[~fixed]), 0.05)

    def test_each_of_the_three_norms_adds_its_epsilon_to_the_variance(self):
        rng = np.random.default_rng(31)
        edges = grid_edges((4, 4, 3))
        fixed = fixed_rows(rng, 100)
        weights = reference.random_weights(rng, 96, 1)
        # The layer that writes into the stream in front of each norm is made 256 times smaller, a power of two
        # that float16 keeps. Every norm then reads rows whose variance is about its epsilon of 1e-5 at most and a
        # tenth of it in the median.
        arrays = dict(weights.arrays)
        for layer in ("input_encoder.2", "blocks.0.projection", "blocks.0.mlp.2"):
            for kind in ("weight", "bias"):
                arrays[f"{layer}.{kind}"] = arrays[f"{layer}.{kind}"] / np.float32(256.0)
        weights = NetworkWeights(bundled(), arrays)
        episode = draw_episode(rng, edges, fixed)
        self.assert_follows(self.networks(weights, episode), episode)

        # In float64, any one of the norms without its epsilon gives another direction: measured 0.12, 0.061 and
        # 0.29 for the three, against the bound below of 0.05.
        layer_norm = reference.layer_norm

        def update(without_epsilon=None):
            def one_without(parameters, name, x):
                with mock.patch.object(
                    reference, "LAYER_NORM_EPSILON", 0.0 if name == without_epsilon else reference.LAYER_NORM_EPSILON
                ):
                    return layer_norm(parameters, name, x)

            with mock.patch.object(reference, "layer_norm", one_without):
                return reference.forward(weights.arrays, episode)

        expected, log_scale = update()
        for name in ("blocks.0.norm1", "blocks.0.norm2", "output_norm"):
            with self.subTest(norm=name):
                difference = (update(name)[0] - expected) / np.exp(log_scale)
                self.assertGreater(np.abs(difference[~fixed]).max(), 20.0 * DIRECTION_PEAK_TOLERANCE)

    def test_the_logarithm_of_the_step_scale_is_bounded_below(self):
        rng = np.random.default_rng(6)
        edges = grid_edges((8, 8, 8))
        fixed = fixed_rows(rng, 729)
        episode = draw_episode(rng, edges, fixed)
        # Every second row has a last update of zero.
        last_update = episode.last_update.copy()
        last_update[::2] = 0.0
        self.assertTrue(last_update[1::2].all())
        episode = dataclasses.replace(episode, last_update=last_update)
        networks = self.networks(reference.random_weights(rng, 96, 1), episode)
        # The increment is below one, so from five below the bound the clamp alone decides the new scale. exp(-200)
        # is zero in float32: the lower bound of the step scale turns a last update of zero into a feature of zero,
        # where 0 / 0 would be NaN, and any other one into the bound of the soft clip.
        for start in (MIN_LOG_SCALE - 5.0, -200.0):
            with self.subTest(log_scale=start):
                inputs = dataclasses.replace(episode, log_scale=np.full(3, start, dtype=np.float32))
                expected = self.assert_follows(networks, inputs)
                self.assertGreater(root_mean_square(expected[~fixed]), 0.1)
                np.testing.assert_array_equal(networks[0][1]["new_log_scale"].numpy(), np.float32(MIN_LOG_SCALE))

    def test_a_non_finite_input_of_a_free_row_reaches_the_outputs_as_in_the_float32_network(self):
        rng = np.random.default_rng(16)
        weights = reference.random_weights(rng, 96, 1)
        # Eight vertices share their warp with eight rows past the mesh; 729 vertices fill 45 warps and nine rows
        # of one more, and every copy of the pooled sum is added to.
        for cells in ((1, 1, 1), (8, 8, 8)):
            edges = grid_edges(cells)
            fixed = fixed_rows(rng, int(edges.max()) + 1)
            episode = draw_episode(rng, edges, fixed)
            networks = self.networks(weights, episode)
            (tensor_core, ours), _ = networks
            self.assert_follows(networks, episode)
            finite = outputs(ours)
            free_rows = np.flatnonzero(~fixed)
            # The first free row lies in the first warp, the last one in the last.
            for row in (int(free_rows[0]), int(free_rows[-1])):
                # Each of these makes the mean over all vertices NaN, and with it the step scale of every axis.
                spreading = {
                    "NaN in the gradient": with_entry(episode, "gradient", (row, 1), np.nan),
                    "infinity in the gradient": with_entry(episode, "gradient", (row, 1), np.inf),
                    "minus infinity in the gradient": with_entry(episode, "gradient", (row, 0), -np.inf),
                    "NaN in the last gradient": with_entry(episode, "last_gradient", (row, 2), np.nan),
                    "NaN in the last update": with_entry(episode, "last_update", (row, 0), np.nan),
                    "NaN in the step scale of x": with_entry(episode, "log_scale", 0, np.nan),
                    "NaN in the step scale of y": with_entry(episode, "log_scale", 1, np.nan),
                    "NaN in the step scale of z": with_entry(episode, "log_scale", 2, np.nan),
                }
                for label, inputs in spreading.items():
                    with self.subTest(cells=cells, row=row, case=label):
                        for network, arrays in networks:
                            assign(arrays, inputs)
                            network.evaluate()
                            update, new_log_scale = outputs(arrays)
                            name = type(network).__name__
                            self.assertTrue(np.isnan(new_log_scale).all(), f"{name}: {new_log_scale}")
                            self.assertTrue(np.isnan(update[~fixed]).all(), name)
                            np.testing.assert_array_equal(update[fixed], 0.0, err_msg=name)
                        # The next evaluation starts anew: finite inputs give the bits they gave before.
                        assign(ours, episode)
                        tensor_core.evaluate()
                        for again, before in zip(outputs(ours), finite, strict=True):
                            np.testing.assert_array_equal(again, before)
                # An infinite last gradient or last update saturates the soft clip of its feature, and a step
                # scale of exp(-inf) = 0 is bounded like one that underflows: the outputs stay finite.
                saturating = {
                    "infinity in the last gradient": with_entry(episode, "last_gradient", (row, 2), np.inf),
                    "minus infinity in the last update": with_entry(episode, "last_update", (row, 0), -np.inf),
                    "minus infinity in the step scale": with_entry(episode, "log_scale", 1, -np.inf),
                }
                for label, inputs in saturating.items():
                    with self.subTest(cells=cells, row=row, case=label):
                        self.assert_follows(networks, inputs)
            # With every vertex fixed no feature reads the step scale: its NaN stays on its own axis, and the other
            # axes get the bits they get beside a finite one.
            held = dataclasses.replace(episode, fixed=np.ones_like(fixed))
            with self.subTest(cells=cells, case="NaN in the step scale, every vertex fixed"):
                _, finite_log_scale = evaluate(TensorCoreNetwork, weights, held)
                update, new_log_scale = evaluate(TensorCoreNetwork, weights, with_entry(held, "log_scale", 1, np.nan))
                _, expected_log_scale = evaluate(ReferenceNetwork, weights, with_entry(held, "log_scale", 1, np.nan))
                np.testing.assert_array_equal(np.isnan(expected_log_scale), (False, True, False))
                np.testing.assert_array_equal(np.isnan(new_log_scale), (False, True, False))
                np.testing.assert_array_equal(new_log_scale[[0, 2]], finite_log_scale[[0, 2]])
                np.testing.assert_allclose(
                    new_log_scale[[0, 2]], expected_log_scale[[0, 2]], rtol=0.0, atol=LOG_SCALE_TOLERANCE
                )
                np.testing.assert_array_equal(update, 0.0)

    def test_the_update_does_not_depend_on_the_scale_of_the_gradient(self):
        rng = np.random.default_rng(7)
        edges = grid_edges((8, 8, 8))
        fixed = fixed_rows(rng, 729)
        episode = draw_episode(rng, edges, fixed)
        network, arrays = bound(TensorCoreNetwork, reference.random_weights(rng, 96, 1), episode)
        assign(arrays, episode)
        network.evaluate()
        update, log_scale = outputs(arrays)
        direction = update / np.exp(log_scale)
        self.assertGreater(root_mean_square(direction[~fixed]), 0.1)
        # The squares of 1e-25 and 1e25 leave the float32 range; only the division by the peak keeps them finite.
        for factor in (1.0e-25, 1.0e25):
            with self.subTest(factor=factor):
                scaled = {name: getattr(episode, name) * np.float32(factor) for name in ("gradient", "last_gradient")}
                # The scaled entries themselves are inside the float32 range: none is infinite or zero.
                self.assertTrue(all(np.isfinite(value).all() and value.all() for value in scaled.values()))
                assign(arrays, dataclasses.replace(episode, **scaled))
                network.evaluate()
                # The features change by float32 rounding only, which can turn the rounding of a float16
                # activation; a network reading the raw gradient would change its direction by order one.
                rescaled = arrays["update"].numpy() / np.exp(log_scale)
                self.assertLess(np.abs(rescaled - direction).max(), DIRECTION_PEAK_TOLERANCE)
                np.testing.assert_allclose(
                    arrays["new_log_scale"].numpy(), log_scale, rtol=0.0, atol=LOG_SCALE_TOLERANCE
                )

    def test_one_gradient_component_decades_above_the_rest_is_normalised_wherever_it_sits(self):
        rng = np.random.default_rng(17)
        # 9,261 vertices are 37 blocks of the gradient statistics, so five lanes of the encoder read a second block.
        edges = grid_edges((20, 20, 20))
        fixed = fixed_rows(rng, 9261)
        # A vertex in the second warp of its block, and one in block 32, the second block of its lane.
        vertices = (40, 8200)
        fixed[list(vertices)] = False
        episode = draw_episode(rng, edges, fixed, gradient_scale=1.0e-3)
        networks = self.networks(reference.random_weights(rng, 96, 1), episode)
        for vertex in vertices:
            with self.subTest(vertex=vertex):
                # Over a peak that missed this component its square leaves the float32 range, the root mean square
                # is infinite and every feature of the gradient zero.
                self.assert_follows(networks, with_entry(episode, "gradient", (vertex, 1), 1.0e30))

    def test_the_threads_past_the_last_vertex_add_nothing_to_the_statistics_of_the_gradient(self):
        """The launch is whole blocks of threads; behind these 300 vertices lie free ones with a gradient of 1e30."""
        rng = np.random.default_rng(18)
        episode = draw_episode(rng, grid_edges((4, 4, 11)), np.zeros(300, dtype=bool))
        network, _ = bound(TensorCoreNetwork, reference.random_weights(rng, 96, 1), episode)
        kernel, threads, (_, _, statistics), block = network._launches[0]
        self.assertEqual(threads, 2 * block)
        values = np.full((threads, 3), 1.0e30, dtype=np.float32)
        values[:300] = episode.gradient
        gradient = wp.array(values, dtype=wp.vec3, device=DEVICE)[:300]
        free = wp.zeros(threads, dtype=wp.int32, device=DEVICE)[:300]
        wp.launch(kernel, threads, [gradient, free, statistics], device=DEVICE, block_dim=block)
        for index, (peak, squares) in enumerate(statistics.numpy()):
            part = values[:300][block * index : block * (index + 1)].astype(np.float64)
            self.assertEqual(peak, np.abs(part).max())
            self.assertAlmostEqual(squares / np.square(part / peak).sum(), 1.0, places=5)

    def test_repeated_evaluations_give_the_same_bits(self):
        rng = np.random.default_rng(8)
        # About the size of the Baymax mesh: 579 warps add to the pooled sum at the same time.
        edges = grid_edges((20, 20, 20))
        episode = draw_episode(rng, edges, fixed_rows(rng, 9261))
        network, arrays = bound(TensorCoreNetwork, reference.random_weights(rng, 96, 1), episode)
        assign(arrays, episode)
        network.evaluate()
        first = outputs(arrays)
        self.assertGreater(np.abs(first[0]).max(), 1.0e-6)
        for _ in range(10):
            arrays["update"].zero_()
            arrays["new_log_scale"].zero_()
            network.evaluate()
            for ours, theirs in zip(outputs(arrays), first, strict=True):
                np.testing.assert_array_equal(ours, theirs)

    def test_two_networks_of_two_meshes_evaluate_side_by_side(self):
        rng = np.random.default_rng(9)
        cases = []
        for cells in ((4, 4, 3), (8, 8, 8)):
            edges = grid_edges(cells)
            episode = draw_episode(rng, edges, fixed_rows(rng, int(edges.max()) + 1))
            weights = reference.random_weights(rng, 96, 1)
            cases.append((weights, episode, evaluate(TensorCoreNetwork, weights, episode)))
        pairs = [bound(TensorCoreNetwork, weights, episode) for weights, episode, _ in cases]
        for (_, arrays), (_, episode, _) in zip(pairs, cases, strict=True):
            assign(arrays, episode)
        # Both networks are alive and take turns: each keeps the weights, the mesh and the buffers of its own.
        for _ in range(3):
            for (network, arrays), (_, _, alone) in zip(pairs, cases, strict=True):
                arrays["update"].zero_()
                network.evaluate()
                for ours, theirs in zip(outputs(arrays), alone, strict=True):
                    np.testing.assert_array_equal(ours, theirs)

    def test_evaluation_needs_bound_buffers_and_a_separate_new_scale(self):
        rng = np.random.default_rng(10)
        edges, fixed = grid_edges((1, 1, 1)), np.zeros(8, dtype=bool)
        network = TensorCoreNetwork(reference.random_weights(rng, 96, 1), edges, fixed, device=DEVICE)
        with self.assertRaisesRegex(RuntimeError, "call bind before evaluate"):
            network.evaluate()
        arrays = buffers(8)
        with self.assertRaisesRegex(ValueError, "buffer of its own"):
            network.bind(**dict(arrays, new_log_scale=arrays["log_scale"]))
        with self.assertRaisesRegex(ValueError, "'last_update'"):
            network.bind(**dict(arrays, last_update=wp.zeros(9, dtype=wp.vec3, device=DEVICE)))
        with self.assertRaisesRegex(ValueError, f"'gradient' must be contiguous and live on {DEVICE}"):
            network.bind(**dict(arrays, gradient=wp.zeros(8, dtype=wp.vec3, device="cpu")))

    def test_weights_beyond_the_float16_range_are_refused_with_their_name(self):
        rng = np.random.default_rng(11)
        edges, fixed = grid_edges((2, 2, 2)), np.zeros(27, dtype=bool)
        weights = reference.random_weights(rng, 96, 1)

        def changed(entries):
            arrays = {name: array.copy() for name, array in weights.arrays.items()}
            for name, index, value in entries:
                arrays[name][index] = value
            return NetworkWeights(bundled(), arrays)

        # Float16 ends at 65504. The second set is inside that range as it stands: only the product with the
        # LayerNorm weight that the kernels fold into the layer behind it leaves the range.
        beyond = changed([("blocks.0.mlp.2.weight", (0, 0), 1.0e5)])
        folded = changed([("output_norm.weight", 3, 1.0e3), ("direction_head.0.weight", (5, 3), -1.0e2)])
        cases = (
            (beyond, r"'blocks\.0\.mlp\.2\.weight' as float16.* 65504; .* 100000\. ReferenceNetwork"),
            (folded, r"'direction_head\.0\.weight' as float16.* 65504; .* 100000\. ReferenceNetwork"),
        )
        for large, message in cases:
            # The refusal replaces NumPy's overflow warning, after which every output would be NaN.
            with self.subTest(message=message), warnings.catch_warnings():
                warnings.simplefilter("error")
                with self.assertRaisesRegex(ValueError, message):
                    TensorCoreNetwork(large, edges, fixed, device=DEVICE)
        # The largest value of the range is stored as it is.
        TensorCoreNetwork(changed([("blocks.0.mlp.2.weight", (0, 0), 65504.0)]), edges, fixed, device=DEVICE)
        # The network the message names does evaluate the refused weights.
        update, new_log_scale = evaluate(ReferenceNetwork, beyond, draw_episode(rng, edges, fixed))
        self.assertGreater(np.abs(update).max(), 1.0e-6)
        self.assertTrue(np.isfinite(update).all() and np.isfinite(new_log_scale).all())
        # The solver passes the refusal on with the argument that takes that network, and steps when given it.
        model = two_tetrahedra(DEVICE)
        with self.assertRaisesRegex(ValueError, r'float32; the solver takes it with network="float32"\.$'):
            SolverNeuralSoftOptimizer(model, beyond, dt=DT)
        solver = SolverNeuralSoftOptimizer(model, beyond, dt=DT, network="float32")
        state = model.state()
        solver.step(state, state, None, None, DT)
        self.assertEqual(solver.network, "float32")
        self.assertTrue(np.isfinite(state.particle_q.numpy()).all())

    def test_a_scale_head_of_large_weights_is_evaluated_like_that_of_the_float32_network(self):
        rng = np.random.default_rng(13)
        edges, fixed = grid_edges((2, 2, 2)), np.zeros(27, dtype=bool)
        weights = reference.random_weights(rng, 96, 1)
        # The scale head is added in float32 as in ReferenceNetwork. Weights a billion times the drawn ones, about
        # 1e8, saturate the change of the step scale at its two ends and stay finite. The two networks agree while
        # no product of the head leaves the float32 range: from weights of about 1e19 on the sum over a block meets
        # infinities of both signs and is NaN, where the fused additions of ReferenceNetwork stay finite.
        arrays = {key: array.copy() for key, array in weights.arrays.items()}
        arrays["scale_head.0.weight"] *= 1.0e9
        arrays["scale_head.2.weight"] *= 1.0e9
        large = NetworkWeights(bundled(), arrays)
        episode = draw_episode(rng, edges, fixed)
        (update, new_log_scale), (_, expected) = (
            evaluate(cls, large, episode) for cls in (TensorCoreNetwork, ReferenceNetwork)
        )
        self.assertTrue(np.isfinite(update).all())
        np.testing.assert_array_equal(new_log_scale, expected)
        change = new_log_scale.astype(np.float64) - episode.log_scale
        self.assertTrue(np.isin(np.round(change, 4), (-3.0, 1.0)).all(), change)

    def test_a_mesh_beyond_the_32_bit_indices_is_refused_before_its_table_is_built(self):
        rng = np.random.default_rng(12)
        weights = reference.random_weights(rng, 96, 1)
        # A vertex joined to all 46,399 others: 46,400 rows of 46,400 entries are 2.15e9, past 2^31, and the
        # table would take 8.6 GB. The neighbour lists of the stages refuse it before they build the table, and
        # the network asks for them first: no array is on the device by then and the host has not held a gigabyte.
        vertex_count = 46400
        others = np.arange(vertex_count - 1)
        edges = np.stack((others, np.full_like(others, vertex_count - 1)), axis=1)
        message = r"indexed with 32 bits: 46400 rows times 46400 entries must stay below 2\^31"
        tracemalloc.start()
        try:
            with (
                mock.patch.object(tensor_core_network, "_on_device") as of_the_network,
                mock.patch.object(tensor_cores.stage, "_on_device") as of_the_stages,
                self.assertRaisesRegex(ValueError, message),
            ):
                TensorCoreNetwork(weights, edges, np.zeros(vertex_count, dtype=bool), device=DEVICE)
            largest = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        of_the_network.assert_not_called()
        of_the_stages.assert_not_called()
        self.assertLess(largest, 2**30)


def whole_numbers(count: int, seed: int, low: int, high: int) -> np.ndarray:
    """``count`` whole numbers from ``low`` to ``high`` out of 64-bit integer arithmetic alone (SplitMix64).

    The pinned bits below need the same numbers with every NumPy, which a random generator does not promise.
    """
    z = (np.arange(1, count + 1, dtype=np.uint64) + np.uint64(seed << 32)) * np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return (z % np.uint64(high - low + 1)).astype(np.int64) + low


def pinned_weights() -> NetworkWeights:
    """Weights that are whole numbers over powers of two: folding the LayerNorms is then exact in any order.

    A linear layer has entries within 1/4, 1/8 or 1/16 for 9, 96 or 384 inputs, a LayerNorm gains from 0.5 to 1.5
    and offsets within 0.25.
    """
    shapes = bundled().shapes
    arrays = {}
    for index, (name, shape) in enumerate(shapes.items()):
        layer, kind = name.rsplit(".", 1)
        count = int(np.prod(shape))
        if "norm" in layer:
            whole = whole_numbers(count, index, -16, 16)
            values = (32 + whole) / 32.0 if kind == "weight" else whole / 64.0
        else:
            inputs = shapes[f"{layer}.weight"][1]
            values = whole_numbers(count, index, -32, 32) / {9: 128.0, 96: 256.0, 384: 512.0}[inputs]
        arrays[name] = values.reshape(shape).astype(np.float32)
    return NetworkWeights(bundled(), arrays)


def pinned_episode(name: str):
    """A mesh and inputs of whole numbers over powers of two, as an ``Episode`` of the reference.

    ``"grid"`` has the 60 vertices of 4 x 3 x 2 cubes. ``"scattered"`` has 300: random edges among the first
    half, a second half without any, and the last vertex joined to every third. The gradient has entries 0 and
    +-2^-3 .. 2^-6: its largest size is a power of two, and its squares relative to that add without rounding in
    any order, so the root mean square is the same however it is summed. Three rows are fixed and hold 4096.
    """
    if name == "grid":
        edges = grid_edges((4, 3, 2))
        count = int(edges.max()) + 1
    else:
        count = 300
        others = np.arange(0, count - 1, 3)
        hub = np.stack((others, np.full_like(others, count - 1)), axis=1)
        edges = np.concatenate((whole_numbers(900, 100, 0, count // 2 - 1).reshape(-1, 2), hub)).astype(np.int32)
    seed = 200 if name == "grid" else 300
    fixed = np.zeros(count, dtype=bool)
    fixed[[0, 7, count - 1]] = True
    exponent = whole_numbers(3 * count, seed, 3, 7)
    sign = 2 * whole_numbers(3 * count, seed + 1, 0, 1) - 1
    gradient = np.where(exponent == 7, 0.0, sign * np.ldexp(1.0, -exponent.astype(np.int32))).reshape(count, 3)
    last_gradient = whole_numbers(3 * count, seed + 2, -256, 256).reshape(count, 3) / 1024.0
    last_update = whole_numbers(3 * count, seed + 3, -256, 256).reshape(count, 3) * 2.0**-21
    for vector in (gradient, last_gradient, last_update):
        vector[fixed] = 4096.0
    log_scale = np.array((-9.5, -9.0, -8.75))
    values = (gradient, last_gradient, last_update, log_scale)
    return reference.Episode(edges, fixed, *(value.astype(np.float32) for value in values))


def stage_digests(network: TensorCoreNetwork) -> dict[str, str]:
    """SHA-256 of what the two stages of ``network`` left: the rows of both slots, the direction, the pooled sums."""
    arrays = {"stored": network._stages[0].arrays.stored, "direction": network._direction, "pool": network._pool}
    return {name: hashlib.sha256(array.numpy().tobytes()).hexdigest() for name, array in arrays.items()}


# What the hand-written native kernels that the two stages replaced left for the pinned weights and episodes: the
# words their encoder stored in the layout of the two slots, their direction and their pooled sums. Recorded on an
# NVIDIA GB10 (sm_121) with Warp 1.17.0 and with Warp 1.20.0, which gave the same; those kernels are not in the
# repository.
STAGE_DIGESTS = {
    "grid": {
        "stored": "f0f330f668c848dc08f447ee13d7b0f28a3dc4c1a1ec17c89dd263762a2aa9e1",
        "direction": "da198cc1f24fa12fb0b96fe1d7461fb14e6e999a64229176a58e93437aecf30c",
        "pool": "35b4be99d04e0a86b4e4f91b78b4ff4054ef952b4ba982aa63cce803129ccde9",
    },
    "scattered": {
        "stored": "e52cf349b13e4a05d19fe5e32c1c0c438ff555af8c81f86d1c6553913d725824",
        "direction": "03822b8013af81086885589fbfce848062fe93095735af50518b4126283b36a4",
        "pool": "3b34b42473e0f5c4a9e29babdb4b30c0035ca45de5e79b0a39804b72e8ef68e4",
    },
}


@unittest.skipUnless(AVAILABLE, NEEDS_TENSOR_CORES)
class TestStageBits(unittest.TestCase):
    def test_the_two_stages_give_the_recorded_bits_on_pinned_inputs(self):
        """The two stages of the bundled network repeat, bit for bit, what was recorded for them; see ``STAGE_DIGESTS``.

        A change that keeps the function and rounds another way fails here and nowhere else: an addition taken
        behind the products of its layer instead of before them ("Order of an addition" in ``stage.py``), another
        order of the layers' sums, another rounding of a stored row. The function itself is the business of the
        other tests of this file.
        """
        device = wp.get_device(DEVICE)
        if device.arch != 121:
            self.skipTest(
                f"The digests were recorded on sm_121; {device.name} is sm_{device.arch}, whose matrix "
                "instruction is not known to round its sums the same way."
            )
        weights = pinned_weights()
        for name, recorded in STAGE_DIGESTS.items():
            episode = pinned_episode(name)
            network, arrays = bound(TensorCoreNetwork, weights, episode)
            assign(arrays, episode)
            network.evaluate()
            with self.subTest(episode=name):
                # The evaluation is an ordinary one: finite, no row counted as NaN, and directions that differ.
                update, new_log_scale = outputs(arrays)
                self.assertTrue(np.isfinite(update).all() and np.isfinite(new_log_scale).all())
                self.assertEqual(int(network._pool.numpy()[-1]), 0)
                direction = network._direction.numpy()[~episode.fixed]
                self.assertGreater(len(np.unique(direction)), 2 * len(direction))
                self.assertGreater(np.abs(direction).max(), 0.05)
                self.assertEqual(stage_digests(network), recorded)
                # Evaluated again, the same.
                network.evaluate()
                self.assertEqual(stage_digests(network), recorded)


@unittest.skipUnless(AVAILABLE, NEEDS_TENSOR_CORES)
class TestRecordedTensorCoreNetwork(unittest.TestCase):
    def setUp(self):
        rng = self.rng = np.random.default_rng(13)
        self.edges = grid_edges((8, 8, 8))
        self.fixed = fixed_rows(rng, 729)
        self.episode = draw_episode(rng, self.edges, self.fixed)
        self.network, self.arrays = bound(TensorCoreNetwork, reference.random_weights(rng, 96, 1), self.episode)

    def test_a_recorded_evaluation_replays_with_new_inputs_like_the_eager_one(self):
        network, arrays = self.network, self.arrays
        # The recorded evaluation is the first one: the construction has compiled the kernels already.
        with wp.ScopedCapture(device=DEVICE) as capture:
            network.evaluate()
        # Recording runs nothing.
        np.testing.assert_array_equal(arrays["update"].numpy(), 7.0)
        for gradient_scale in (1.0, 30.0):
            with self.subTest(gradient_scale=gradient_scale):
                assign(arrays, draw_episode(self.rng, self.edges, self.fixed, gradient_scale=gradient_scale))
                wp.capture_launch(capture.graph)
                replayed = outputs(arrays)
                self.assertGreater(np.abs(replayed[0]).max(), 1.0e-6)
                arrays["update"].zero_()
                arrays["new_log_scale"].zero_()
                network.evaluate()
                for eager, recorded in zip(outputs(arrays), replayed, strict=True):
                    np.testing.assert_array_equal(eager, recorded)

    def test_recording_on_another_warp_stream_replays_like_the_eager_evaluation(self):
        network, arrays = self.network, self.arrays
        other = wp.Stream(DEVICE)
        with wp.ScopedStream(other), wp.ScopedCapture(device=DEVICE) as capture:
            network.evaluate()
        assign(arrays, self.episode)
        wp.capture_launch(capture.graph)
        replayed = outputs(arrays)
        self.assertGreater(np.abs(replayed[0]).max(), 1.0e-6)
        arrays["update"].zero_()
        # Leaving the scope waits for the other stream, on which the kernels ran.
        with wp.ScopedStream(other, sync_exit=True):
            network.evaluate()
        on_other_stream = outputs(arrays)
        arrays["update"].zero_()
        network.evaluate()
        for eager in (on_other_stream, outputs(arrays)):
            np.testing.assert_array_equal(eager[0], replayed[0])
            np.testing.assert_array_equal(eager[1], replayed[1])

    def test_evaluations_in_a_captured_loop_equal_the_eager_loop(self):
        network, arrays, episode, limit = self.network, self.arrays, self.episode, 5
        count = wp.zeros(1, dtype=wp.int32, device=DEVICE)
        proceed = wp.zeros(1, dtype=wp.int32, device=DEVICE)
        state = [arrays[name] for name in NAMES[:4]]

        def iteration():
            network.evaluate()
            inputs = [arrays["update"], arrays["new_log_scale"], limit]
            wp.launch(_feed_back, len(self.fixed), inputs, [*state, count, proceed], device=DEVICE)

        def restart():
            assign(arrays, episode)
            count.zero_()
            proceed.fill_(1)

        restart()
        for _ in range(limit):
            iteration()
        eager = {name: array.numpy().copy() for name, array in arrays.items()}
        self.assertGreater(np.abs(eager["gradient"] - episode.gradient)[~self.fixed].max(), 1.0e-3)
        # The loop runs as a conditional node of the graph: the device decides after each pass whether to go on.
        with wp.ScopedCapture(device=DEVICE) as capture:
            wp.capture_while(proceed, iteration)
        restart()
        wp.capture_launch(capture.graph)
        self.assertEqual(int(count.numpy()[0]), limit)
        for name, array in arrays.items():
            np.testing.assert_array_equal(array.numpy(), eager[name], err_msg=name)


@unittest.skipUnless(AVAILABLE, NEEDS_TENSOR_CORES)
class TestMemory(unittest.TestCase):
    def test_evaluations_stay_inside_their_arrays_for_these_vertex_counts_and_neighbour_lists(self):
        """Every array of a network and its six buffers lie between guards; two fills must give the same bits.

        A write past an array changes a guard. A read past an array meets zeros in one run and, in the other, bytes
        of 255: a NaN as a float, a fixed vertex as a flag and the row before the table as a neighbour. The outputs
        of both runs have to equal those of a network on ordinary allocations bit for bit.
        """
        rng = np.random.default_rng(14)
        weights = reference.random_weights(rng, 96, 1)
        # Around the 16 rows of a warp, the 128 threads of a block of the stages and the 256 of the other kernels.
        counts = (1, 2, 15, 16, 17, 31, 32, 33, 47, 63, 64, 65, 127, 128, 129, 255, 256, 257, 300, 511, 513)
        longest = set()
        for vertex_count, hub in itertools.product(counts, (False, True)):
            with self.subTest(vertex_count=vertex_count, hub=hub):
                edges = scattered_edges(rng, vertex_count, hub)
                episode = draw_episode(rng, edges, rng.random(vertex_count) < 0.2)
                longest.add(int(np.diff(mesh_neighbours(edges, vertex_count)[1]).max()) % 2)
                plain = evaluate(TensorCoreNetwork, weights, episode)
                self.assertTrue(np.isfinite(plain[0]).all() and np.isfinite(plain[1]).all())
                for fill in (0, 255):
                    guarded = GuardedArrays(fill)
                    with (
                        mock.patch.object(tensor_core_network, "_on_device", guarded.make),
                        mock.patch.object(tensor_cores.stage, "_on_device", guarded.make),
                    ):
                        network = TensorCoreNetwork(weights, edges, episode.fixed, device=DEVICE)
                    made_by_the_network = len(guarded.allocations)
                    arrays = {
                        name: guarded.make(getattr(episode, name), wp.float32 if name == "log_scale" else wp.vec3)
                        for name in NAMES[:4]
                    }
                    arrays["update"] = guarded.make(np.full((vertex_count, 3), 7.0), wp.vec3)
                    arrays["new_log_scale"] = guarded.make(np.full(3, 7.0), wp.float32)
                    network.bind(**arrays)
                    for _ in range(2):
                        network.evaluate()
                    for ours, theirs in zip(outputs(arrays), plain, strict=True):
                        np.testing.assert_array_equal(ours, theirs, err_msg=f"fill {fill}")
                    self.assertEqual(guarded.damaged(), [], f"fill {fill}")
                    # Of the stages: weights and tables (4), the stored rows, the pooled sums and the three
                    # neighbour arrays. Of the network: the fixed mask, the peak and squares per block, the scale
                    # head (3), its hidden units and the direction.
                    self.assertEqual(made_by_the_network, 16)
                    # A NaN among the inputs takes the one path that finite inputs leave out: the warps of the
                    # free rows count themselves behind the pooled sums.
                    arrays["gradient"].fill_(wp.vec3(np.nan))
                    network.evaluate()
                    self.assertEqual(bool(np.isnan(arrays["new_log_scale"].numpy()).all()), not episode.fixed.all())
                    self.assertEqual(guarded.damaged(), [], f"fill {fill}, NaN gradient")
        # Lists of odd and of even length both occurred: the table rounds its slots up to an even number.
        self.assertEqual(longest, {0, 1})


if __name__ == "__main__":
    unittest.main()
