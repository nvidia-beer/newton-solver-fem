# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""A declaration fits the frame or is refused, the weights keep their values and their declaration in a file, and
the float32 Warp network computes the function of the float64 reference for any declaration.

That holds for the non-finite inputs tested below as well: with a free vertex a NaN reaches the outputs as it does
in the reference. With every vertex fixed a NaN step scale stays on its own axis, where the reference has three.
"""

import dataclasses
import importlib.util
import itertools
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import warp as wp

import newton_solver_fem
from newton_solver_fem._src.solvers.neural_soft_optimizer import declaration as declaration_module
from newton_solver_fem._src.solvers.neural_soft_optimizer.declaration import NetworkDeclaration
from newton_solver_fem._src.solvers.neural_soft_optimizer.inference.network import (
    SUM_BLOCK,
    MeshNeighbours,
    ReferenceNetwork,
    fixed_mask,
)
from newton_solver_fem._src.solvers.neural_soft_optimizer.weights import (
    FORMAT_VERSION,
    MIN_LOG_SCALE,
    NetworkWeights,
    load_weights,
    save_weights,
)

# The float64 reference is loaded by its path, so that this module runs under discovery from the tests folder and
# as tests.<module> from the repository root alike.
_SPEC = importlib.util.spec_from_file_location(
    "neural_soft_reference", Path(__file__).with_name("neural_soft_reference.py")
)
reference = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = reference
_SPEC.loader.exec_module(reference)

bundled = NetworkDeclaration.bundled
DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")
ON_CUDA = wp.get_device(DEVICE).is_cuda
NAMES = ("gradient", "last_gradient", "last_update", "log_scale", "update", "new_log_scale")

# A triangle 0-1-2 with a tail 2-3, a repeated and a reversed edge, a self edge and the isolated vertex 5.
TINY_EDGES = np.array([[0, 1], [1, 2], [2, 0], [2, 3], [3, 2], [0, 1], [4, 4]], dtype=np.int32)
TINY_ROWS = ([0, 1, 2], [0, 1, 2], [0, 1, 2, 3], [2, 3], [4], [5])

# The kernels work in float32, the reference in float64 on the same float32 inputs and weights. The difference of
# the update is taken in units of the step scale of its axis, exp(new_log_scale), in which a direction is of order
# one; the difference of the logarithm of the step scale as it is. Measured on cuda:0 (NVIDIA GB10) and on the CPU
# (aarch64) over every case of this file that uses these bounds, the largest differences were 5.2e-7 of the update
# and 5.8e-7 of the logarithm; float32 numbers of the size of that logarithm, about -9, are 9.5e-7 apart. The
# bounds are three and a half times the measured differences.
UPDATE_TOLERANCE = 2.0e-6
LOG_SCALE_TOLERANCE = 2.0e-6


def buffers(vertex_count: int, device=DEVICE) -> dict[str, wp.array]:
    """The six Warp arrays one network binds; the two outputs start at 7, so an entry that is not written shows."""
    arrays = {
        name: wp.zeros(3, dtype=wp.float32, device=device)
        if "log_scale" in name
        else wp.zeros(vertex_count, dtype=wp.vec3, device=device)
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


def evaluate(weights: NetworkWeights, episode, device=DEVICE) -> tuple[np.ndarray, np.ndarray]:
    """Outputs of a new ``ReferenceNetwork`` for the mesh and the inputs of ``episode``."""
    network = ReferenceNetwork(weights, episode.edges, episode.fixed, device=device)
    arrays = buffers(len(episode.fixed), device)
    assign(arrays, episode)
    network.bind(**arrays)
    network.evaluate()
    return outputs(arrays)


def with_entry(episode, name: str, index, value: float):
    """Copy of ``episode`` whose input ``name`` holds ``value`` at ``index``."""
    values = getattr(episode, name).copy()
    values[index] = value
    return dataclasses.replace(episode, **{name: values})


def grid_episode(rng, cells, **options):
    """A random episode on the grid of ``cells`` cubes; see ``random_episode`` of the reference for the options."""
    return reference.random_episode(rng, reference.grid_tetrahedra(cells), **options)


def comparison_cases():
    """Yield a label, weights and an episode per case of the comparison with the reference.

    Widths 16 and 96 at depths 1 and 2 on grids of 8, 27 and 210 vertices: a whole number of tiles, a last tile of
    three vertices, and two blocks of the sums over vertices with a last tile of two. Each with and without
    history, without and with three fixed rows, and with gradients of scale 1e-3, 1 and 50.
    """
    rng = np.random.default_rng(7)
    sizes = ((16, 1), (16, 2), (96, 1), (96, 2))
    for (width, depth), cells in itertools.product(sizes, ((1, 1, 1), (2, 2, 2), (6, 5, 4))):
        weights = reference.random_weights(rng, width, depth)
        for history, fixed_count, gradient_scale in itertools.product((True, False), (0, 3), (1.0e-3, 1.0, 50.0)):
            episode = grid_episode(rng, cells, fixed_count=fixed_count, gradient_scale=gradient_scale, history=history)
            label = f"width {width}, depth {depth}, cells {cells}, history {history}, fixed {fixed_count}"
            yield f"{label}, gradient scale {gradient_scale}", weights, episode


def scale_head_adding(weights: NetworkWeights, increment: float) -> NetworkWeights:
    """Copy of ``weights`` whose scale head ignores its input and adds ``increment``, in (-3, 1), on every axis."""
    arrays = {name: array.copy() for name, array in weights.arrays.items()}
    arrays["scale_head.2.weight"][:] = 0.0
    # The increment is 2 tanh(z / 2) - 1 for the output z of the scale head.
    arrays["scale_head.2.bias"][:] = 2.0 * math.atanh(0.5 * (increment + 1.0))
    return NetworkWeights(weights.declaration, arrays)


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


def refused_declarations():
    """Yield the message, the stages and the units of declarations that do not fit the frame, one fault each."""
    first = [("input", 9), ("linear", "a"), ("silu",), ("layer_norm",), ("pool",), ("store", 0)]
    second = [("neighbour_mean", 0, 8), ("linear", "d"), ("tanh",), ("output", 3)]
    units = {"a": 8, "d": 3, "scale_head.0": 4}
    yield "has no step .*'swish'", [[*first[:2], ("swish",), *first[3:]], second], units
    yield "has no step .*'lanes'", [[("lanes", 9), *first[1:]], second], units
    yield "has no step .*'clear_pool'", [[first[0], ("clear_pool", 8), *first[1:]], second], units
    yield "has no step .*'store'", [[*first[:-1], ("store",)], second], units
    # A slot is a whole number from zero on and a layer has a name, as the weights file and every reader hold them.
    for slot in (0.0, "h", -1, True):
        yield "whole numbers from zero on", [[*first[:-1], ("store", slot)], second], units
    for name in (7, "", "a..b", ".a", ("a",)):
        yield 'The name of a "linear" is a str', [[first[0], ("linear", name), *first[2:]], second], units | {name: 8}
    yield 'The name of a "layer_norm" is a str', [[*first[:3], ("layer_norm", 7), *first[4:]], second], units
    # The two layers of the scale head belong to the frame, and no layer's name begins another's.
    for name in ("scale_head.0", "scale_head.2"):
        yield "are the scale head of the frame", [[first[0], ("linear", name), *first[2:]], second], units | {name: 8}
        yield "are the scale head of the frame", [[*first[:3], ("layer_norm", name), *first[4:]], second], units
    named = [[*first[:3], ("layer_norm", "a.norm"), *first[4:]], second]
    yield r"\['a'\] begin the names of other layers", named, units
    yield r'begins with \("input", 9\)', [[("input", 12), *first[1:]], second], units
    yield 'every later stage with a "neighbour_mean"', [first, [("input", 9), *second[1:]]], units
    yield 'every later stage with a "neighbour_mean"', [first, []], units
    yield '"neighbour_mean" can only be the first', [[*first, ("neighbour_mean", 0, 8)], second], units
    # What reads a slot finds the rows it expects there, and an "add" without a slot a remembered row of its size.
    mean, add = '"neighbour_mean" of stage 1 reads rows of', '"add" of stage 1 reads rows of'
    yield f"{mean} 8 columns from slot 1, which no step", [first, [("neighbour_mean", 1, 8), *second[1:]]], units
    yield (
        f"{mean} 16 columns from slot 0, which holds rows of 8",
        [first, [("neighbour_mean", 0, 16), *second[1:]]],
        units,
    )
    yield f"{add} 3 columns from slot 0, which holds rows of 8", [first, [*second[:2], ("add", 0), *second[2:]]], units
    yield f"{add} 8 columns from slot 5, which no step before", [first, [second[0], ("add", 5), *second[1:]]], units
    adds = 'An "add" of stage 0 adds what a "keep" before it remembered to a row of 8 columns'
    yield f"{adds}; the stage has no such step", [[*first[:2], ("add",), *first[2:]], second], units
    yield f"{adds}; the remembered row has 9", [[first[0], ("keep",), first[1], ("add",), *first[2:]], second], units
    yield 'One step of the stages is "pool".*; 0 are', [[*first[:4], first[5]], second], units
    yield 'One step of the stages is "pool".*; 2 are', [first, [second[0], ("pool",), *second[1:]]], units
    yield "The last stage ends with", [first, second[:-1]], units
    yield "The last stage ends with", [first, [*second[:2], ("silu",), second[3]]], units
    yield "The last stage ends with", [first, [*second[:3], ("output", 2)]], units
    yield "The last stage ends with", [], units
    yield "the layer 'd' has 4 units", [first, second], units | {"d": 4}
    yield 'the stages hold 2 "output" steps', [[*first[:3], ("output", 3), *first[3:]], second], units
    yield "The layer 'a' needs its number of units", [first, second], {"d": 3, "scale_head.0": 4}
    yield "The layer 'scale_head.0' needs its number of units", [first, second], {"a": 8, "d": 3}
    for wrong in (0, -4, 8.0, True, "8", np.int64(8)):
        yield "The layer 'a' needs its number of units", [first, second], units | {"a": wrong}
    yield r"names \['b'\], which no step", [first, second], units | {"b": 8}
    yield (
        r"'a.weight' is named for the shapes \(8, 9\) and \(8, 8\)",
        [[*first[:3], first[1], *first[3:]], second],
        units,
    )


class TestDeclaration(unittest.TestCase):
    def test_the_bundled_family_holds_113574_parameters_at_width_96_and_depth_1(self):
        shapes = bundled().shapes
        self.assertEqual(sum(math.prod(shape) for shape in shapes.values()), 113574)
        self.assertEqual(reference.random_weights(np.random.default_rng(0), 96, 1).parameter_count, 113574)
        self.assertEqual(bundled().stages, bundled(96, 1).stages)

    def test_the_shapes_follow_the_steps_and_end_with_the_scale_head(self):
        self.assertEqual(
            reference.VARIANT.shapes,
            {
                "encoder.weight": (64, 9),
                "encoder.bias": (64,),
                "rounds.0.weight": (64, 64),
                "rounds.0.bias": (64,),
                "rounds.1.weight": (64, 64),
                "rounds.1.bias": (64,),
                "norm.weight": (64,),
                "norm.bias": (64,),
                "direction.0.weight": (32, 64),
                "direction.0.bias": (32,),
                "direction.1.weight": (3, 32),
                "direction.1.bias": (3,),
                "scale_head.0.weight": (32, 64),
                "scale_head.0.bias": (32,),
                "scale_head.2.weight": (3, 32),
                "scale_head.2.bias": (3,),
            },
        )
        scale_head = [name for name in bundled(8, 3).shapes if "scale_head" in name]
        self.assertEqual(list(reference.VARIANT.shapes)[-4:], scale_head)
        # A name at two steps is one set of parameters, and a step may be given as a list or as its name alone.
        shared = NetworkDeclaration(
            [
                [["input", 9], ["linear", "a"], "silu", ["linear", "b"], ["linear", "b"], "layer_norm", "pool"]
                + [["linear", "d"], "tanh", ["output", 3]]
            ],
            {"a": 8, "b": 8, "d": 3, "scale_head.0": 4},
        )
        self.assertEqual(shared.shapes["b.weight"], (8, 8))
        self.assertEqual(len(shared.shapes), 10)
        self.assertEqual(shared.stages[0][2:4], (("silu",), ("linear", "b")))

    def test_what_does_not_fit_the_frame_is_refused_with_the_reason(self):
        for message, stages, units in refused_declarations():
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                NetworkDeclaration(stages, units)

    def test_width_and_depth_of_the_bundled_family_are_positive_integers(self):
        declaration = bundled(np.int64(8), np.int32(2))
        self.assertEqual(declaration.stages, bundled(8, 2).stages)
        self.assertTrue(all(type(units) is int for units in declaration.units.values()))
        for width, depth in ((8.0, 2), (8, 2.0), ("8", 2), (0, 2), (8, 0), (np.float32(8.0), 2)):
            with self.subTest(width=width, depth=depth), self.assertRaisesRegex(ValueError, "positive integers"):
                bundled(width, depth)


def header(declaration: NetworkDeclaration) -> dict:
    """The entries that ``save_weights`` writes in front of the arrays of ``declaration``."""
    text = json.dumps({"stages": declaration.stages, "units": declaration.units})
    return {"format_version": np.int64(FORMAT_VERSION), "declaration": np.array(text)}


OLD_HEADER = {"format_version": np.int64(1), "width": np.int64(8), "depth": np.int64(1)}
"""The entries of a file of format version 1, which held the bundled family at a width and a depth."""


class TestNetworkWeights(unittest.TestCase):
    def test_saved_weights_load_back_bit_for_bit_with_their_declaration(self):
        rng = np.random.default_rng(1)
        for declaration in (
            bundled(24, 2),
            bundled(np.int64(8), np.int32(1)),
            reference.VARIANT,
            reference.drawn_declaration(rng),
        ):
            weights = reference.drawn_weights(rng, declaration)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "weights.bin"
                save_weights(path, weights)
                # The file keeps the given name instead of gaining a suffix.
                self.assertEqual([entry.name for entry in Path(directory).iterdir()], ["weights.bin"])
                loaded = load_weights(path)
            self.assertEqual(loaded.declaration.stages, declaration.stages)
            self.assertEqual(loaded.declaration.units, declaration.units)
            self.assertEqual(list(loaded.arrays), list(weights.arrays))
            for name, array in weights.arrays.items():
                self.assertEqual(loaded.arrays[name].dtype, np.float32)
                np.testing.assert_array_equal(loaded.arrays[name], array)

    def test_a_file_of_format_version_1_loads_as_the_bundled_family(self):
        weights = reference.random_weights(np.random.default_rng(5), 8, 3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old.npz"
            np.savez(path, **dict(OLD_HEADER, depth=np.int64(3)), **weights.arrays)
            loaded = load_weights(path)
        self.assertEqual(loaded.declaration.stages, bundled(8, 3).stages)
        self.assertEqual(loaded.declaration.units, bundled(8, 3).units)
        for name, array in weights.arrays.items():
            np.testing.assert_array_equal(loaded.arrays[name], array)
        # The weights the package brings are such a file.
        asset = Path(newton_solver_fem.__file__).parent / "examples" / "assets" / "neural_soft_optimizer.npz"
        with np.load(asset) as file:
            self.assertEqual({name: int(file[name]) for name in OLD_HEADER}, dict(OLD_HEADER, width=96))
        self.assertEqual(load_weights(asset).declaration.stages, bundled().stages)

    def test_loading_rejects_a_missing_an_extra_and_a_wrongly_shaped_array(self):
        weights = reference.random_weights(np.random.default_rng(2), 8, 1)
        missing = {name: array for name, array in weights.arrays.items() if name != "output_norm.bias"}
        extra = dict(weights.arrays, stray=np.zeros(3, dtype=np.float32))
        reshaped = dict(weights.arrays)
        reshaped["scale_head.2.weight"] = np.zeros((3, 9), dtype=np.float32)
        retyped = dict(weights.arrays)
        retyped["input_encoder.0.bias"] = np.zeros(8, dtype=np.float64)
        cases = {
            "missing arrays .*'output_norm.bias'": missing,
            "unexpected arrays .*'stray'": extra,
            r"array 'scale_head.2.weight' of shape \(3, 9\) instead of \(3, 8\)": reshaped,
            "array 'input_encoder.0.bias' of type float64": retyped,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case.npz"
            for (message, arrays), entries in itertools.product(cases.items(), (OLD_HEADER, header(bundled(8, 1)))):
                np.savez(path, **entries, **arrays)
                with self.subTest(message=message, entries=list(entries)), self.assertRaisesRegex(ValueError, message):
                    load_weights(path)
            for version in (0, FORMAT_VERSION + 1):
                np.savez(path, **dict(header(bundled(8, 1)), format_version=np.int64(version)), **weights.arrays)
                with self.assertRaisesRegex(ValueError, f"format version .*{version}.*reads 1 and {FORMAT_VERSION}"):
                    load_weights(path)
            np.savez(path, **weights.arrays)
            with self.assertRaisesRegex(ValueError, "header entry 'format_version'"):
                load_weights(path)
            # Each version has its own header: the width and the depth, or the declaration.
            np.savez(path, **dict(OLD_HEADER, format_version=np.int64(FORMAT_VERSION)), **weights.arrays)
            with self.assertRaisesRegex(ValueError, r"lacks the header entries \['declaration'\]"):
                load_weights(path)
            np.savez(path, format_version=np.int64(1), width=np.int64(8), **weights.arrays)
            with self.assertRaisesRegex(ValueError, r"lacks the header entries \['depth'\]"):
                load_weights(path)

    def test_loading_rejects_a_single_array_a_damaged_file_and_a_header_of_another_kind(self):
        weights = reference.random_weights(np.random.default_rng(18), 8, 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "array.npy"
            np.save(path, weights.arrays["output_norm.weight"])
            with self.assertRaisesRegex(ValueError, "single array"):
                load_weights(path)
            # A file that is still being written, was cut short or has a flipped byte, and an empty one.
            path = Path(directory) / "whole.npz"
            save_weights(path, weights)
            content = path.read_bytes()
            flipped = bytearray(content)
            flipped[len(content) // 2] ^= 0xFF
            for label, damaged in (("cut", content[:-30]), ("flipped", bytes(flipped)), ("empty", b"")):
                path = Path(directory) / f"{label}.npz"
                path.write_bytes(damaged)
                with self.subTest(file=label), self.assertRaisesRegex(ValueError, "cut short or damaged"):
                    load_weights(path)
            # A width of 8.7 must not load as 8, nor a list of widths as its first entry.
            entries = {
                "fraction": np.float64(8.7),
                "whole float": np.float64(8.0),
                "list": np.array([8, 8]),
                "boolean": np.True_,
            }
            path = Path(directory) / "case.npz"
            for label, width in entries.items():
                np.savez(path, **dict(OLD_HEADER, width=width), **weights.arrays)
                with self.subTest(width=label), self.assertRaisesRegex(ValueError, "integer scalars"):
                    load_weights(path)
            for label, version in {"fraction": np.float64(2.0), "list": np.array([2]), "text": np.array("2")}.items():
                np.savez(path, **dict(header(bundled(8, 1)), format_version=version), **weights.arrays)
                with self.subTest(version=label), self.assertRaisesRegex(ValueError, "format version"):
                    load_weights(path)
            # The declaration is one text, which declares a network that fits the frame.
            declared = json.loads(str(header(bundled(8, 1))["declaration"]))
            texts = {
                "a text as its header entries": np.int64(3),
                "a text as its header entries .": np.array(["{}", "{}"]),
                "declaration that cannot be read: Expecting": np.array("{"),
                "declaration that cannot be read: .*argument after": np.array("[1, 2]"),
                "declaration that cannot be read: .*missing 1 required": np.array(json.dumps({"stages": []})),
                "declaration that cannot be read: .*unexpected keyword": np.array(json.dumps(dict(declared, width=8))),
                "declaration that cannot be read: The last stage ends": np.array(
                    json.dumps(dict(declared, stages=[*declared["stages"][:-1], declared["stages"][-1][:-1]]))
                ),
                'declaration that cannot be read: The name of a "linear" is a str': np.array(
                    json.dumps(dict(declared, stages=[[["input", 9], ["linear", ["a"]]]]))
                ),
            }
            for message, text in texts.items():
                np.savez(path, **dict(header(bundled(8, 1)), declaration=text), **weights.arrays)
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    load_weights(path)

    def test_a_file_with_one_byte_lost_inserted_or_changed_is_refused_as_damaged(self):
        weights = reference.random_weights(np.random.default_rng(19), 8, 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "whole.npz"
            save_weights(path, weights)
            content = path.read_bytes()
            # The directory at the end of the archive: its first entry holds the version needed at byte 6 and
            # the flags at byte 8.
            entry = content.index(b"PK\x01\x02")

            def changed(offset, value):
                return content[:offset] + bytes([value]) + content[offset + 1 :]

            # What zipfile raises for each: OSError, OSError, RuntimeError and NotImplementedError.
            damaged = {
                "a byte lost near the start": content[:4] + content[5:],
                "a zero byte inserted near the end": content[:-8] + b"\0" + content[-8:],
                "a member flagged as encrypted": changed(entry + 8, content[entry + 8] | 1),
                "a format version that zipfile does not read": changed(entry + 6, 109),
            }
            for index, (damage, broken) in enumerate(damaged.items()):
                path = Path(directory) / f"damaged{index}.npz"
                path.write_bytes(broken)
                with self.subTest(damage=damage), self.assertRaisesRegex(ValueError, "cut short or damaged"):
                    load_weights(path)
            # A file that is not there is not a damaged one.
            with self.assertRaises(FileNotFoundError):
                load_weights(Path(directory) / "absent.npz")

    def test_non_finite_weights_are_rejected(self):
        arrays = dict(reference.random_weights(np.random.default_rng(3), 8, 1).arrays)
        arrays["direction_head.0.weight"] = arrays["direction_head.0.weight"].copy()
        arrays["direction_head.0.weight"][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "'direction_head.0.weight' with non-finite"):
            NetworkWeights(bundled(8, 1), arrays)


class TestMeshNeighbours(unittest.TestCase):
    def test_each_list_holds_the_vertex_and_its_edge_neighbours_in_ascending_order(self):
        neighbours = MeshNeighbours.from_edges(TINY_EDGES, 6)
        np.testing.assert_array_equal(neighbours.degree, [len(row) for row in TINY_ROWS])
        np.testing.assert_array_equal(neighbours.offsets, np.cumsum([0] + [len(row) for row in TINY_ROWS]))
        np.testing.assert_array_equal(neighbours.sources, np.concatenate(TINY_ROWS))
        for name in ("sources", "offsets", "degree"):
            self.assertEqual(getattr(neighbours, name).dtype, np.int32, name)

    def test_the_table_fills_unused_slots_and_rows_past_the_mesh_with_the_given_entry(self):
        neighbours = MeshNeighbours.from_edges(TINY_EDGES, 6)
        table = neighbours.table(8, 5, 9)
        self.assertEqual((table.shape, table.dtype), ((8, 5), np.int32))
        for vertex, row in enumerate(TINY_ROWS):
            np.testing.assert_array_equal(table[vertex], row + [9] * (5 - len(row)))
        np.testing.assert_array_equal(table[6:], 9)
        # The smallest table: as many rows as vertices and as many slots as the longest list.
        np.testing.assert_array_equal(neighbours.table(6, 4, -1), table[:6, :4] - 10 * (table[:6, :4] == 9))

    def test_invalid_edges_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "index the 3 vertices"):
            MeshNeighbours.from_edges(np.array([[0, 3]]), 3)
        with self.assertRaisesRegex(ValueError, "index the 3 vertices"):
            MeshNeighbours.from_edges(np.array([[-1, 2]]), 3)
        with self.assertRaisesRegex(ValueError, "shape"):
            MeshNeighbours.from_edges(np.array([0, 1, 2]), 3)
        with self.assertRaisesRegex(ValueError, "integer"):
            MeshNeighbours.from_edges(np.array([[0.0, 1.0]]), 3)
        with self.assertRaisesRegex(ValueError, "positive"):
            MeshNeighbours.from_edges(np.empty((0, 2), dtype=np.int32), 0)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            MeshNeighbours.from_edges(TINY_EDGES, 6.0)

    def test_vertex_count_may_be_a_numpy_integer(self):
        # The usual way to count the vertices of an edge list.
        count = TINY_EDGES.max() + 1
        self.assertIsInstance(count, np.integer)
        neighbours = MeshNeighbours.from_edges(TINY_EDGES, count)
        counted = MeshNeighbours.from_edges(TINY_EDGES, 5)
        for name in ("sources", "offsets", "degree"):
            np.testing.assert_array_equal(getattr(neighbours, name), getattr(counted, name), err_msg=name)

    def test_instances_compare_and_hash_by_identity(self):
        first = MeshNeighbours.from_edges(TINY_EDGES, 6)
        second = MeshNeighbours.from_edges(TINY_EDGES, 6)
        # A comparison field by field would ask arrays for one truth value and raise.
        self.assertTrue(first == first)
        self.assertFalse(first == second)
        self.assertTrue(first != second)
        self.assertEqual(len({first, second, first}), 2)

    def test_the_fixed_mask_is_a_non_empty_boolean_vector(self):
        mask = np.array([True, False, False])
        self.assertIs(fixed_mask(mask), mask)
        for wrong in (np.zeros(3, dtype=np.int32), np.zeros((3, 1), dtype=bool), np.zeros(0, dtype=bool), [0, 1]):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, "non-empty boolean array"):
                fixed_mask(wrong)


class TestReferenceNetwork(unittest.TestCase):
    def assert_equals_the_reference(self, weights, episode, message=None):
        """Evaluate ``episode`` and compare both outputs with the float64 reference; return the two outputs."""
        update, new_log_scale = evaluate(weights, episode)
        expected_update, expected_log_scale = reference.expected(weights, episode)
        step = np.exp(expected_log_scale)
        np.testing.assert_allclose(
            update / step, expected_update / step, rtol=0.0, atol=UPDATE_TOLERANCE, err_msg=message
        )
        np.testing.assert_allclose(
            new_log_scale, expected_log_scale, rtol=0.0, atol=LOG_SCALE_TOLERANCE, err_msg=message
        )
        np.testing.assert_array_equal(update[episode.fixed], 0.0, err_msg=message)
        return update, new_log_scale

    def test_outputs_equal_the_reference_for_both_widths_and_depths(self):
        largest = 0.0
        for label, weights, episode in comparison_cases():
            with self.subTest(case=label):
                update, new_log_scale = self.assert_equals_the_reference(weights, episode, label)
                largest = max(largest, float(np.abs(update / np.exp(new_log_scale)).max()))
        # The cases exercise the direction head: some direction comes close to its bound of one.
        self.assertGreater(largest, 0.5)

    def test_the_declared_bundled_family_is_the_network_written_out_in_the_reference(self):
        rng = np.random.default_rng(30)
        episode = grid_episode(rng, (6, 5, 4), fixed_count=3)
        for width, depth in ((16, 2), (96, 1)):
            weights = reference.random_weights(rng, width, depth)
            update, new_log_scale = reference.forward(weights.arrays, episode)
            declared_update, declared_log_scale = reference.expected(weights, episode)
            self.assertGreater(np.abs(update).max(), 1.0e-6)
            # Both are float64; they differ by the order of a few sums, rounding of order 1e-16 per operation.
            step = np.exp(new_log_scale)
            np.testing.assert_allclose(declared_update / step, update / step, rtol=0.0, atol=1.0e-12)
            np.testing.assert_allclose(declared_log_scale, new_log_scale, rtol=0.0, atol=1.0e-12)

    def test_every_kind_of_step_is_in_the_declaration_that_every_reader_is_compared_on(self):
        # A new kind of step gets its lines in every reader and its place in that declaration, which the test
        # below and those of the tensor-core kernels and of the torch module compare with the reference.
        kinds = {step[0] for steps in reference.EVERY_STEP.stages for step in steps}
        self.assertEqual(kinds, set(declaration_module.STEPS))

    def test_a_step_without_lines_in_a_reader_is_refused_and_not_passed_over(self):
        rng = np.random.default_rng(32)
        weights = reference.drawn_weights(rng, reference.EVERY_STEP)
        episode = grid_episode(rng, (2, 2, 2))
        first, *later = reference.EVERY_STEP.stages
        stages = ((*first[:3], ("square",), *first[3:]), *later)
        with mock.patch.dict(declaration_module.STEPS, {"square": (0,)}):
            with self.assertRaisesRegex(ValueError, 'does not say what the step "square" does'):
                NetworkDeclaration(stages, reference.EVERY_STEP.units)
        # The kernels are handed the step behind the back of the constructor.
        with mock.patch.object(weights.declaration, "stages", stages):
            with self.assertRaisesRegex(ValueError, 'no launch for the step "square"'):
                ReferenceNetwork(weights, episode.edges, episode.fixed, device=DEVICE)

    def test_outputs_equal_the_reference_for_the_second_declaration_and_for_drawn_ones(self):
        rng = np.random.default_rng(31)
        declarations = [reference.VARIANT, reference.EVERY_STEP, *(reference.drawn_declaration(rng) for _ in range(8))]
        # The draws hold one, two and three stages, and a "pool" in the first and in the last of them.
        self.assertEqual({len(declaration.stages) for declaration in declarations}, {1, 2, 3})
        for declaration, cells in itertools.product(declarations, ((2, 2, 2), (6, 5, 4))):
            weights = reference.drawn_weights(rng, declaration)
            episode = grid_episode(rng, cells, fixed_count=3)
            with self.subTest(stages=declaration.stages, cells=cells):
                update, _ = self.assert_equals_the_reference(weights, episode)
                self.assertGreater(np.abs(update).max(), 0.0)

    def test_a_zero_gradient_gives_the_finite_update_of_the_reference(self):
        rng = np.random.default_rng(11)
        for width, depth in ((16, 2), (96, 1)):
            weights = reference.random_weights(rng, width, depth)
            for history in (True, False):
                with self.subTest(width=width, depth=depth, history=history):
                    episode = grid_episode(rng, (6, 5, 4), fixed_count=3, gradient_scale=0.0, history=history)
                    self.assertFalse(episode.gradient.any())
                    update, _ = self.assert_equals_the_reference(weights, episode)
                    self.assertGreater(np.abs(update).max(), 0.0)

    def test_gradients_whose_squares_leave_single_precision_are_normalised(self):
        rng = np.random.default_rng(12)
        weights = reference.random_weights(rng, 16, 1)
        # The squares of these gradients overflow or vanish in float32, where the kernels would divide by infinity
        # or by the smallest normal number; the sums over vertices are taken in float64.
        for gradient_scale in (1.0e25, 1.0e-25):
            with self.subTest(gradient_scale=gradient_scale):
                episode = grid_episode(rng, (6, 5, 4), fixed_count=3, gradient_scale=gradient_scale)
                with np.errstate(over="ignore", under="ignore"):
                    squares = np.square(episode.gradient)
                self.assertTrue(np.isinf(squares).any() or not squares.any())
                self.assert_equals_the_reference(weights, episode)

    def test_the_update_does_not_depend_on_the_scale_of_the_gradient(self):
        rng = np.random.default_rng(13)
        weights = reference.random_weights(rng, 16, 2)
        episode = grid_episode(rng, (6, 5, 4), fixed_count=3)
        plain = evaluate(weights, episode)
        # A power of two scales the gradients, their squares and the root of the sum of the squares exactly, so
        # the features and with them every output keep their bits.
        for factor in (2.0**20, 2.0**-30):
            with self.subTest(factor=factor):
                gradients = {
                    name: (factor * getattr(episode, name)).astype(np.float32) for name in ("gradient", "last_gradient")
                }
                scaled = evaluate(weights, dataclasses.replace(episode, **gradients))
                np.testing.assert_array_equal(scaled[0], plain[0])
                np.testing.assert_array_equal(scaled[1], plain[1])

    def test_fixed_rows_get_a_zero_update_and_their_inputs_change_nothing(self):
        rng = np.random.default_rng(14)
        weights = reference.random_weights(rng, 16, 2)
        episode = grid_episode(rng, (6, 5, 4), fixed_count=20)
        plain = evaluate(weights, episode)
        np.testing.assert_array_equal(plain[0][episode.fixed], 0.0)
        self.assertGreater(np.abs(plain[0][~episode.fixed]).min(), 0.0)
        for value in (0.0, 1.0e6, np.inf, np.nan):
            with self.subTest(value=value):
                vectors = [
                    np.where(episode.fixed[:, None], np.float32(value), vector)
                    for vector in (episode.gradient, episode.last_gradient, episode.last_update)
                ]
                held = reference.Episode(episode.edges, episode.fixed, *vectors, episode.log_scale)
                other = evaluate(weights, held)
                np.testing.assert_array_equal(other[0], plain[0])
                np.testing.assert_array_equal(other[1], plain[1])

    def test_every_vertex_fixed_gives_a_zero_update_and_the_scale_of_the_reference(self):
        rng = np.random.default_rng(15)
        weights = reference.random_weights(rng, 16, 1)
        episode = grid_episode(rng, (2, 2, 2), fixed_count=27)
        update, _ = self.assert_equals_the_reference(weights, episode)
        np.testing.assert_array_equal(update, 0.0)

    def test_an_isolated_vertex_and_a_mesh_of_one_vertex_are_evaluated(self):
        rng = np.random.default_rng(16)
        weights = reference.random_weights(rng, 16, 2)
        for count, edges in ((6, TINY_EDGES), (1, np.zeros((0, 2), dtype=np.int32))):
            with self.subTest(vertices=count):
                gradient = rng.standard_normal((count, 3)).astype(np.float32)
                episode = reference.Episode(
                    edges,
                    np.zeros(count, dtype=bool),
                    gradient,
                    (0.5 * gradient).astype(np.float32),
                    (1.0e-4 * rng.standard_normal((count, 3))).astype(np.float32),
                    np.full(3, math.log(1.0e-4), dtype=np.float32),
                )
                update, _ = self.assert_equals_the_reference(weights, episode)
                self.assertGreater(np.abs(update).min(), 0.0)

    def test_the_logarithm_of_the_step_scale_is_bounded_below(self):
        rng = np.random.default_rng(17)
        weights = scale_head_adding(reference.random_weights(rng, 16, 1), -2.5)
        log_scale = np.array([MIN_LOG_SCALE + 1.0, MIN_LOG_SCALE, -5.0], dtype=np.float32)
        episode = dataclasses.replace(grid_episode(rng, (2, 2, 2)), log_scale=log_scale)
        update, new_log_scale = self.assert_equals_the_reference(weights, episode)
        np.testing.assert_array_equal(new_log_scale[:2], np.float32(MIN_LOG_SCALE))
        self.assertAlmostEqual(float(new_log_scale[2]), -7.5, delta=LOG_SCALE_TOLERANCE)
        # At the bound the step is exp(-20) m, about 2.06e-9 m, and the update is that times a direction in
        # (-1, 1); the factor allows the float32 rounding of the exponential.
        self.assertGreater(np.abs(update[:, :2]).max(), 0.0)
        self.assertLessEqual(np.abs(update[:, :2]).max(), math.exp(MIN_LOG_SCALE) * (1.0 + 1.0e-6))

    def test_a_step_scale_that_underflows_is_bounded_before_it_divides_the_last_update(self):
        rng = np.random.default_rng(23)
        weights = reference.random_weights(rng, 16, 2)
        episode = grid_episode(rng, (6, 5, 4), fixed_count=3)
        # Every second row has a last update of zero. exp(-200) is zero in float32 and exp(-88) lies below the
        # smallest normal number: the bound of the divisor turns a last update of zero into a feature of zero,
        # where 0 / 0 would be NaN, and any other one into the bound of the soft clip.
        last_update = episode.last_update.copy()
        last_update[::2] = 0.0
        self.assertTrue(last_update[1::2].all())
        self.assertEqual(float(np.exp(np.float32(-200.0))), 0.0)
        self.assertLess(float(np.exp(np.float32(-88.0))), float(np.finfo(np.float32).tiny))
        for log_scale in ((-200.0, -200.0, -200.0), (-200.0, -9.0, -88.0)):
            with self.subTest(log_scale=log_scale):
                inputs = dataclasses.replace(
                    episode, last_update=last_update, log_scale=np.array(log_scale, dtype=np.float32)
                )
                update, new_log_scale = self.assert_equals_the_reference(weights, inputs)
                self.assertTrue(np.isfinite(update).all())
                self.assertGreater(np.abs(update[~episode.fixed]).min(), 0.0)
                np.testing.assert_array_equal(new_log_scale[[0, 2]], np.float32(MIN_LOG_SCALE))

    def test_a_non_finite_input_of_a_free_row_reaches_the_outputs_as_in_the_reference(self):
        rng = np.random.default_rng(24)
        for width, depth in ((16, 2), (96, 1)):
            weights = reference.random_weights(rng, width, depth)
            episode = grid_episode(rng, (6, 5, 4), fixed_count=5)
            fixed = episode.fixed
            free_rows = np.flatnonzero(~fixed)
            row = int(free_rows[len(free_rows) // 2])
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
                with self.subTest(width=width, case=label):
                    expected_update, expected_log_scale = reference.expected(weights, inputs)
                    self.assertTrue(np.isnan(expected_log_scale).all())
                    self.assertTrue(np.isnan(expected_update[~fixed]).all())
                    update, new_log_scale = evaluate(weights, inputs)
                    self.assertTrue(np.isnan(new_log_scale).all(), new_log_scale)
                    self.assertTrue(np.isnan(update[~fixed]).all())
                    np.testing.assert_array_equal(update[fixed], 0.0)
            # With every vertex fixed no feature reads the step scale: its NaN stays on its own axis, and the other
            # axes get the bits they get beside a finite one. The reference is not asked here: it divides the zero
            # it puts in a fixed row by the step scale, and its three axes are NaN.
            held = dataclasses.replace(episode, fixed=np.ones_like(fixed))
            with self.subTest(width=width, case="NaN in the step scale, every vertex fixed"):
                _, finite_log_scale = self.assert_equals_the_reference(weights, held)
                update, new_log_scale = evaluate(weights, with_entry(held, "log_scale", 1, np.nan))
                np.testing.assert_array_equal(np.isnan(new_log_scale), (False, True, False))
                np.testing.assert_array_equal(new_log_scale[[0, 2]], finite_log_scale[[0, 2]])
                np.testing.assert_array_equal(update, 0.0)
            # An infinite last gradient or last update saturates the soft clip of its feature, and a step scale of
            # exp(-inf) = 0 is bounded like one that underflows: the outputs stay finite.
            saturating = {
                "infinity in the last gradient": with_entry(episode, "last_gradient", (row, 2), np.inf),
                "minus infinity in the last update": with_entry(episode, "last_update", (row, 0), -np.inf),
                "minus infinity in the step scale": with_entry(episode, "log_scale", 1, -np.inf),
            }
            for label, inputs in saturating.items():
                with self.subTest(width=width, case=label):
                    update, new_log_scale = self.assert_equals_the_reference(weights, inputs)
                    self.assertTrue(np.isfinite(update).all() and np.isfinite(new_log_scale).all())

    def test_the_width_is_a_multiple_of_four(self):
        rng = np.random.default_rng(18)
        episode = grid_episode(rng, (2, 2, 2), fixed_count=2)
        for width in (4, 8):
            with self.subTest(width=width):
                self.assert_equals_the_reference(reference.random_weights(rng, width, 2), episode)
        for width in (6, 10, 97):
            with self.subTest(width=width), self.assertRaisesRegex(ValueError, f"multiple of 4 units, got {width}"):
                ReferenceNetwork(reference.random_weights(rng, width, 1), episode.edges, episode.fixed, device=DEVICE)

    def test_evaluation_leaves_the_inputs_and_repeats_its_bits(self):
        rng = np.random.default_rng(19)
        weights = reference.random_weights(rng, 96, 1)
        episode = grid_episode(rng, (6, 5, 4), fixed_count=3)
        network = ReferenceNetwork(weights, episode.edges, episode.fixed, device=DEVICE)
        arrays = buffers(len(episode.fixed))
        assign(arrays, episode)
        network.bind(**arrays)
        network.evaluate()
        first = outputs(arrays)
        self.assertGreater(np.abs(first[0]).max(), 1.0e-6)
        for _ in range(5):
            arrays["update"].zero_()
            arrays["new_log_scale"].zero_()
            network.evaluate()
            for ours, theirs in zip(outputs(arrays), first, strict=True):
                np.testing.assert_array_equal(ours, theirs)
        for name in NAMES[:4]:
            np.testing.assert_array_equal(arrays[name].numpy(), getattr(episode, name), err_msg=name)

    def test_binding_again_moves_the_evaluation_to_the_new_buffers(self):
        rng = np.random.default_rng(20)
        weights = reference.random_weights(rng, 16, 2)
        episodes = [grid_episode(rng, (2, 2, 2), fixed_count=2) for _ in range(2)]
        episodes[1] = dataclasses.replace(episodes[1], fixed=episodes[0].fixed)
        network = ReferenceNetwork(weights, episodes[0].edges, episodes[0].fixed, device=DEVICE)
        bound = []
        for episode in episodes:
            arrays = buffers(27)
            assign(arrays, episode)
            network.bind(**arrays)
            network.evaluate()
            bound.append((arrays, outputs(arrays)))
        for (arrays, written), episode in zip(bound, episodes, strict=True):
            # The second evaluation left the buffers of the first alone, and each equals a network of its own.
            for ours, written_then, alone in zip(outputs(arrays), written, evaluate(weights, episode), strict=True):
                np.testing.assert_array_equal(ours, written_then)
                np.testing.assert_array_equal(ours, alone)

    def test_binding_rejects_wrong_arrays_and_evaluation_needs_a_binding(self):
        rng = np.random.default_rng(21)
        episode = grid_episode(rng, (1, 1, 1))
        network = ReferenceNetwork(reference.random_weights(rng, 16, 1), episode.edges, episode.fixed, device=DEVICE)
        arrays = buffers(8)
        wrong = {
            r"'last_update' must be a Warp array of vec3f with shape \(8,\)": {
                "last_update": wp.zeros(9, dtype=wp.vec3, device=DEVICE)
            },
            "'gradient' must be a Warp array of vec3f": {"gradient": wp.zeros((8, 3), dtype=wp.float32, device=DEVICE)},
            "'update' must be a Warp array": {"update": np.zeros((8, 3), dtype=np.float32)},
            r"'log_scale' must be a Warp array of float32 with shape \(3,\)": {
                "log_scale": wp.zeros(3, dtype=wp.float64, device=DEVICE)
            },
            "'last_gradient' must be contiguous": {"last_gradient": wp.zeros(16, dtype=wp.vec3, device=DEVICE)[::2]},
            "buffer of its own": {"new_log_scale": arrays["log_scale"]},
        }
        if ON_CUDA:
            wrong[f"'update' must be contiguous and live on {DEVICE}"] = {
                "update": wp.zeros(8, dtype=wp.vec3, device="cpu")
            }
        for message, replaced in wrong.items():
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                network.bind(**dict(arrays, **replaced))
        # A refused binding binds nothing.
        with self.assertRaisesRegex(RuntimeError, "call bind before evaluate"):
            network.evaluate()
        assign(arrays, episode)
        network.bind(**arrays)
        network.evaluate()
        self.assertTrue(all(np.isfinite(array).all() for array in outputs(arrays)))


@unittest.skipUnless(ON_CUDA, "Evaluations are recorded in a CUDA graph.")
class TestRecordedReferenceNetwork(unittest.TestCase):
    def setUp(self):
        rng = self.rng = np.random.default_rng(22)
        # Width 96 and depth 1 are the weights the tensor-core kernels take over in the solver; width 16 and depth
        # 2 are evaluated by this network on every device.
        self.cases = [(reference.random_weights(rng, *size), (6, 5, 4)) for size in ((96, 1), (16, 2))]

    def network(self, weights, cells):
        episode = grid_episode(self.rng, cells, fixed_count=3)
        network = ReferenceNetwork(weights, episode.edges, episode.fixed, device=DEVICE)
        arrays = buffers(len(episode.fixed))
        network.bind(**arrays)
        return network, arrays, episode

    def test_a_recorded_evaluation_replays_with_new_inputs_like_the_eager_one(self):
        for weights, cells in self.cases:
            network, arrays, episode = self.network(weights, cells)
            # The recorded evaluation is the first one of this network.
            with wp.ScopedCapture(device=DEVICE) as capture:
                network.evaluate()
            # Recording runs nothing.
            np.testing.assert_array_equal(arrays["update"].numpy(), 7.0)
            for gradient_scale in (1.0, 30.0):
                with self.subTest(parameters=weights.parameter_count, gradient_scale=gradient_scale):
                    assign(arrays, grid_episode(self.rng, cells, gradient_scale=gradient_scale))
                    wp.capture_launch(capture.graph)
                    replayed = outputs(arrays)
                    self.assertGreater(np.abs(replayed[0]).max(), 1.0e-6)
                    arrays["update"].zero_()
                    arrays["new_log_scale"].zero_()
                    network.evaluate()
                    for eager, recorded in zip(outputs(arrays), replayed, strict=True):
                        np.testing.assert_array_equal(eager, recorded)
                    np.testing.assert_array_equal(replayed[0][episode.fixed], 0.0)

    def test_recording_on_another_warp_stream_replays_like_the_eager_evaluation(self):
        weights, cells = self.cases[0]
        network, arrays, episode = self.network(weights, cells)
        other = wp.Stream(DEVICE)
        with wp.ScopedStream(other), wp.ScopedCapture(device=DEVICE) as capture:
            network.evaluate()
        assign(arrays, episode)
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

    def captured_loop(self, weights, cells):
        limit = 5
        network, arrays, episode = self.network(weights, cells)
        vertex_count = len(episode.fixed)
        # More than one block of the sums over vertices.
        self.assertGreater(vertex_count, SUM_BLOCK)
        count = wp.zeros(1, dtype=wp.int32, device=DEVICE)
        proceed = wp.zeros(1, dtype=wp.int32, device=DEVICE)
        state = [arrays[name] for name in NAMES[:4]]

        def iteration():
            network.evaluate()
            inputs = [arrays["update"], arrays["new_log_scale"], limit]
            wp.launch(_feed_back, vertex_count, inputs, [*state, count, proceed], device=DEVICE)

        def restart():
            assign(arrays, episode)
            count.zero_()
            proceed.fill_(1)

        restart()
        for _ in range(limit):
            iteration()
        eager = {name: array.numpy().copy() for name, array in arrays.items()}
        self.assertGreater(np.abs(eager["gradient"] - episode.gradient)[~episode.fixed].max(), 1.0e-3)
        # The loop runs as a conditional node of the graph: the device decides after each pass whether to go on.
        with wp.ScopedCapture(device=DEVICE) as capture:
            wp.capture_while(proceed, iteration)
        restart()
        wp.capture_launch(capture.graph)
        self.assertEqual(int(count.numpy()[0]), limit)
        for name, array in arrays.items():
            np.testing.assert_array_equal(array.numpy(), eager[name], err_msg=name)

    def test_evaluations_in_a_captured_loop_equal_the_eager_loop(self):
        for weights, cells in self.cases:
            with self.subTest(parameters=weights.parameter_count):
                self.captured_loop(weights, cells)


if __name__ == "__main__":
    unittest.main()
