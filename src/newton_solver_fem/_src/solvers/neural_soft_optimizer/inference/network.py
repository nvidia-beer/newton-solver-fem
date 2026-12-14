# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from NeDO (https://github.com/zhojyu/nedo), Apache-2.0.
"""Optimizer network as Warp kernels in single precision: any declaration, on the CPU and on CUDA.

The function is the one of ``declaration.py``: the frame written there around the stages of the declaration. One
launch per step computes the stages; a ``"linear"`` takes the activation or the ``"add"`` behind it into its
launch. SiLU is ``x / (1 + exp(-x))``, GELU ``x / 2 * (1 + erf(x / sqrt(2)))`` and a LayerNorm ``gamma * (x - m) /
sqrt(v + LAYER_NORM_EPSILON) + beta`` with the mean ``m`` of the row and the mean ``v`` of its squared deviations.

Layout of the kernels. The vertices are taken four at a time: tile ``t`` holds the vertices ``4 t`` to ``4 t + 3``.
An activation array has shape (tiles, features, 4) of float32; entry ``[t, k, r]`` is feature ``k`` of vertex
``4 t + r``. The kernels that work per vertex read and write single entries. A linear layer reads the same memory
as an array of shape (tiles, features) of ``wp.vec4``: one thread computes four outputs for the four vertices of a
tile, so per input it loads one vector of activations and one of weights for sixteen multiply-adds; that is why the
number of units of a layer has to be a multiple of four. The weights are stored by input, ``[k, c]`` holding the
weights from input ``k`` to the outputs ``4 c`` to ``4 c + 3``, so that the threads of neighbouring outputs read
neighbouring memory. The rows that fill the last tile are no vertices: the kernels that work per vertex never
write them, the kernels that work per tile compute them like any row, no neighbour list names them and the mean
over all vertices passes them over.

Sums over vertices, the squares of the gradient and the mean over all vertices, are taken per block of consecutive
vertices in float64 and the blocks added in index order by one thread: the result repeats bit for bit, does not
overflow for any float32 gradient, and equal rows do not accumulate the rounding of a long float32 sum.

Non-finite inputs. A fault in the inputs reaches the outputs instead of ending as a step at the floor of the
scale. With at least one free vertex, a NaN in the gradient, the last gradient or the last update of a free
vertex or in ``log_scale``, and an infinite entry in the gradient of a free vertex, make ``new_log_scale`` NaN on
every axis and the update of every free vertex NaN: the features of a row are then NaN, and with them the mean
over all vertices. For that the bound ``tiny`` of ``s`` and the floor ``MIN_LOG_SCALE`` let a NaN pass
(:func:`_at_least`); ``r`` needs no such care, because a NaN entry of the gradient stays NaN under any divisor
and an infinite one makes ``r`` infinite, which it is then divided by. With every vertex fixed, a NaN in
``log_scale`` makes ``new_log_scale`` NaN on its own axis. An infinite entry of the last gradient or of the last
update saturates its feature at ``SOFT_CLIP`` and leaves the outputs finite, and so does a ``log_scale`` of minus
infinity, which is bounded like one that underflows. The update of a fixed vertex is zero in every case.
"""

import dataclasses
import itertools
import numbers

import numpy as np
import warp as wp

from ....tensor_cores.mlp import activate
from ....tensor_cores.stage import ACTIVATIONS, SLOT_READERS
from ..declaration import FEATURE_COUNT
from ..weights import LAYER_NORM_EPSILON, MIN_LOG_SCALE, NetworkWeights

SOFT_CLIP = 10.0
"""Bound of every input feature: a feature ``u`` enters the network as ``SOFT_CLIP * tanh(u / SOFT_CLIP)``."""

TINY = float(np.finfo(np.float32).tiny)
"""Lower bound of the two divisors of the input features: the smallest normal float32 number, about 1.18e-38."""

TILE = 4
"""Vertices per tile, and outputs per thread of a linear layer; the units of a layer are a multiple of it."""

SUM_BLOCK = 128
"""Vertices per partial sum of the two sums over vertices; a multiple of ``TILE``."""


@dataclasses.dataclass(frozen=True, eq=False)
class MeshNeighbours:
    """Neighbour lists of one mesh as NumPy arrays (int32).

    Vertex ``i`` has the neighbours ``sources[offsets[i]:offsets[i + 1]]``: itself and every vertex it shares an
    edge with, in ascending order. The lists are symmetric: ``j`` is in the list of ``i`` exactly when ``i`` is in
    the list of ``j``. ``from_edges`` ensures that, and so must whoever fills the fields directly.

    Two instances are equal only if they are the same object: the fields are arrays, which have no single truth
    value to compare by.
    """

    sources: np.ndarray
    """The lists one after the other, shape (sum of degree,)."""
    offsets: np.ndarray
    """Start of each list in ``sources`` and the total length, shape (N + 1,)."""
    degree: np.ndarray
    """Number of neighbours of each vertex, itself included, shape (N,)."""

    @classmethod
    def from_edges(cls, edges: np.ndarray, vertex_count: int) -> "MeshNeighbours":
        """Build the lists of one mesh from undirected ``edges`` of shape (M, 2).

        Each edge may appear once or several times and in either direction. Every vertex becomes its own neighbour,
        so the mean over a list includes the vertex, and a vertex without an edge has itself as its only neighbour.
        ``vertex_count`` is a positive integer of Python or of NumPy.
        """
        edges = np.asarray(edges)
        if not isinstance(vertex_count, numbers.Integral) or vertex_count < 1:
            raise ValueError(f"The vertex count must be a positive integer, got {vertex_count!r}.")
        vertex_count = int(vertex_count)
        if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer):
            raise ValueError(f"Edges must be an integer array of shape (M, 2), got {edges.dtype} {edges.shape}.")
        if edges.size and (edges.min() < 0 or edges.max() >= vertex_count):
            raise ValueError(f"Edges must index the {vertex_count} vertices of the mesh.")
        # A key ``row * vertex_count + column`` holds two vertices in one integer of 64 bits: it is below
        # vertex_count^2, which passes 32 bits from 65,536 vertices on and stays below 2^62 for int32 indices.
        kind = np.int64
        scale = kind(vertex_count)
        # One key per edge with its lower vertex first: sorted, the repeats of an edge are neighbours, whichever
        # way they point. The tetrahedra of a solid name an inner edge about five times, so this sort is the
        # long one and the lists are then built from a fifth of the keys.
        first, second = edges[:, 0].astype(kind), edges[:, 1].astype(kind)
        keys = np.minimum(first, second)
        keys *= scale
        keys += np.maximum(first, second)
        keys.sort()
        if len(keys):
            fresh = np.empty(len(keys), dtype=np.bool_)
            fresh[0] = True
            np.not_equal(keys[1:], keys[:-1], out=fresh[1:])
            keys = keys[fresh]
        low, high = np.divmod(keys, scale)
        # An edge from a vertex to itself adds nothing: every vertex is its own neighbour.
        apart = low != high
        if not apart.all():
            low, high = low[apart], high[apart]
        degree = np.bincount(low, minlength=vertex_count)
        degree += np.bincount(high, minlength=vertex_count)
        degree += 1
        # One key per directed pair, each once: sorted, they order the lists by vertex and each list by neighbour.
        vertices = np.arange(vertex_count, dtype=kind)
        keys = np.concatenate((low * scale + high, high * scale + low, vertices * kind(vertex_count + 1)))
        keys.sort()
        # The row of every sorted key is known from the degrees, which leaves its column.
        keys -= np.repeat(vertices * scale, degree)
        offsets = np.zeros(vertex_count + 1, dtype=np.int32)
        np.cumsum(degree, out=offsets[1:])
        return cls(keys.astype(np.int32, copy=False), offsets, degree.astype(np.int32))

    def table(self, rows: int, slots: int, unused: int) -> np.ndarray:
        """The lists as a table, int32 of shape (rows, slots).

        Row ``i`` starts with the neighbours of vertex ``i``; its other entries, and every row past the mesh, hold
        ``unused``. ``rows`` is at least the vertex count and ``slots`` at least the largest degree.
        """
        table = np.full((rows, slots), unused, dtype=np.int32)
        vertex = np.repeat(np.arange(len(self.degree)), self.degree)
        table[vertex, np.arange(len(self.sources)) - self.offsets[vertex]] = self.sources
        return table


def fixed_mask(fixed: np.ndarray) -> np.ndarray:
    """Check the fixed-vertex mask of a mesh and return it as a boolean array of shape (N,)."""
    fixed = np.asarray(fixed)
    if fixed.ndim != 1 or fixed.dtype != np.bool_ or len(fixed) == 0:
        raise ValueError(
            f"The fixed mask must be a non-empty boolean array of shape (N,), got {fixed.dtype} {fixed.shape}."
        )
    return fixed


def check_buffers(
    device, vertex_count: int, *, gradient, last_gradient, last_update, log_scale, update, new_log_scale
) -> None:
    """Check the Warp arrays of one evaluation on ``device`` for a mesh of ``vertex_count`` vertices.

    ``gradient`` [N], ``last_gradient`` [N], ``last_update`` [m] and ``update`` [m] are ``wp.vec3`` arrays of shape
    (N,); ``log_scale`` and ``new_log_scale`` are ``wp.float32`` arrays of shape (3,) and must be two buffers,
    because the new scale is written while the old one is still read. All are contiguous.
    """
    vectors = {"gradient": gradient, "last_gradient": last_gradient, "last_update": last_update, "update": update}
    scales = {"log_scale": log_scale, "new_log_scale": new_log_scale}
    for group, dtype, shape in ((vectors, wp.vec3, (vertex_count,)), (scales, wp.float32, (3,))):
        for name, array in group.items():
            if not isinstance(array, wp.array) or array.dtype != dtype or array.shape != shape:
                raise ValueError(f"The array {name!r} must be a Warp array of {dtype.__name__} with shape {shape}.")
            if array.device != device or not array.is_contiguous:
                raise ValueError(f"The array {name!r} must be contiguous and live on {device}.")
    if new_log_scale.ptr == log_scale.ptr:
        raise ValueError("The new step scale needs a buffer of its own; it cannot be written into 'log_scale'.")


@wp.func
def _activated(x: wp.vec4, activation: int):
    """The function ``ACTIVATIONS[activation]`` of the four entries of ``x``; -1 keeps them."""
    return wp.vec4(
        activate(x[0], activation), activate(x[1], activation), activate(x[2], activation), activate(x[3], activation)
    )


@wp.func
def _soft_clip(x: float):
    return SOFT_CLIP * wp.tanh(x / SOFT_CLIP)


@wp.func
def _at_least(x: float, bound: float):
    """``max(x, bound)`` that returns a NaN ``x`` as it is; ``wp.max`` returns ``bound`` for it."""
    return wp.where(x < bound, bound, x)


@wp.func
def _tile_products(x: wp.array2d[wp.vec4], weight: wp.array2d[wp.vec4], bias: wp.array[wp.vec4], tile: int, chunk: int):
    """Outputs ``4 chunk`` to ``4 chunk + 3`` of a linear layer for the four vertices of ``tile``.

    Row ``c`` of the result holds output ``4 chunk + c`` of the four vertices: its bias plus, over the inputs
    ``k``, ``weight[k, chunk][c] * x[tile, k]``. The four rows are separate vectors while they are summed; as one
    matrix the same sums took 1.6 times as long on the CPU.
    """
    b = bias[chunk]
    total_0 = wp.vec4(b[0])
    total_1 = wp.vec4(b[1])
    total_2 = wp.vec4(b[2])
    total_3 = wp.vec4(b[3])
    for k in range(weight.shape[0]):
        inputs = x[tile, k]
        weights = weight[k, chunk]
        total_0 += weights[0] * inputs
        total_1 += weights[1] * inputs
        total_2 += weights[2] * inputs
        total_3 += weights[3] * inputs
    return wp.matrix_from_rows(total_0, total_1, total_2, total_3)


def _linear_kernel(activation: int):
    """The kernel ``y = activation(W x + b)`` of a ``"linear"`` and the activation behind it, -1 for none.

    The activation is a constant of the kernel, so the compiler keeps the one function it names.
    """

    def linear(x: wp.array2d[wp.vec4], weight: wp.array2d[wp.vec4], bias: wp.array[wp.vec4], y: wp.array2d[wp.vec4]):
        tile, chunk = wp.tid()
        total = _tile_products(x, weight, bias, tile, chunk)
        for c in range(4):
            y[tile, 4 * chunk + c] = _activated(total[c], activation)

    return wp.kernel(linear, enable_backward=False)


_LINEAR = {name: _linear_kernel(index) for index, name in enumerate(ACTIVATIONS)}
"""The kernel of a ``"linear"`` by the activation behind it; ``_LINEAR.get(kind, _linear)`` is the one behind ``kind``."""

_linear = _linear_kernel(-1)


@wp.kernel(enable_backward=False)
def _linear_add(
    x: wp.array2d[wp.vec4],
    weight: wp.array2d[wp.vec4],
    bias: wp.array[wp.vec4],
    other: wp.array2d[wp.vec4],
    y: wp.array2d[wp.vec4],
):
    """``y = other + W x + b``: a ``"linear"`` and the ``"add"`` behind it."""
    tile, chunk = wp.tid()
    total = _tile_products(x, weight, bias, tile, chunk)
    for c in range(4):
        y[tile, 4 * chunk + c] = other[tile, 4 * chunk + c] + total[c]


@wp.kernel(enable_backward=False)
def _activation(x: wp.array2d[wp.vec4], activation: int, y: wp.array2d[wp.vec4]):
    """``y = activation(x)``: an activation that stands behind no ``"linear"``."""
    tile, k = wp.tid()
    y[tile, k] = _activated(x[tile, k], activation)


@wp.kernel(enable_backward=False)
def _add(x: wp.array2d[wp.vec4], other: wp.array2d[wp.vec4], y: wp.array2d[wp.vec4]):
    """``y = other + x``: an ``"add"`` that stands behind no ``"linear"``."""
    tile, k = wp.tid()
    y[tile, k] = other[tile, k] + x[tile, k]


@wp.kernel(enable_backward=False)
def _gradient_squares(gradient: wp.array[wp.vec3], fixed: wp.array[wp.int32], partial: wp.array[wp.vec2d]):
    """Per block of ``SUM_BLOCK`` vertices: the sum of the squared gradient over its free vertices and their number.

    The squares of float32 values lie inside the float64 range, so nothing is scaled first.
    """
    block = wp.tid()
    squares = wp.float64(0.0)
    free = wp.float64(0.0)
    for i in range(block * SUM_BLOCK, wp.min((block + 1) * SUM_BLOCK, gradient.shape[0])):
        if fixed[i] == 0:
            g = wp.vec3d(gradient[i])
            squares += wp.dot(g, g)
            free += wp.float64(1.0)
    partial[block] = wp.vec2d(squares, free)


@wp.kernel(enable_backward=False)
def _gradient_rms(partial: wp.array[wp.vec2d], rms: wp.array[float]):
    """Root mean square of the gradient over the free components [N], at least ``TINY``; one thread."""
    total = wp.vec2d()
    for block in range(partial.shape[0]):
        total += partial[block]
    mean_square = total[0] / wp.max(wp.float64(3.0) * total[1], wp.float64(1.0))
    rms[0] = wp.max(wp.float32(wp.sqrt(mean_square)), TINY)


@wp.kernel(enable_backward=False)
def _features(
    gradient: wp.array[wp.vec3],
    last_gradient: wp.array[wp.vec3],
    last_update: wp.array[wp.vec3],
    log_scale: wp.array[float],
    fixed: wp.array[wp.int32],
    rms: wp.array[float],
    features: wp.array3d[float],
):
    """The nine soft-clipped inputs of one vertex; zero for a fixed one."""
    i = wp.tid()
    tile = i // TILE
    r = i % TILE
    scaled_gradient = wp.vec3(0.0)
    scaled_last_gradient = wp.vec3(0.0)
    scaled_last_update = wp.vec3(0.0)
    if fixed[i] == 0:
        for axis in range(3):
            step = _at_least(wp.exp(log_scale[axis]), TINY)
            scaled_gradient[axis] = gradient[i][axis] / rms[0]
            scaled_last_gradient[axis] = last_gradient[i][axis] / rms[0]
            scaled_last_update[axis] = last_update[i][axis] / step
    for axis in range(3):
        features[tile, axis, r] = _soft_clip(scaled_gradient[axis])
        features[tile, 3 + axis, r] = _soft_clip(scaled_last_gradient[axis])
        features[tile, 6 + axis, r] = _soft_clip(scaled_last_update[axis])


@wp.kernel(enable_backward=False)
def _layer_norm(x: wp.array3d[float], gain: wp.array[float], offset: wp.array[float], y: wp.array3d[float]):
    """LayerNorm over the features of one vertex, with its gain and offset."""
    i = wp.tid()
    tile = i // TILE
    r = i % TILE
    width = x.shape[1]
    total = float(0.0)
    for k in range(width):
        total += x[tile, k, r]
    mean = total / float(width)
    squares = float(0.0)
    for k in range(width):
        deviation = x[tile, k, r] - mean
        squares += deviation * deviation
    deviation_scale = wp.sqrt(squares / float(width) + LAYER_NORM_EPSILON)
    for k in range(width):
        y[tile, k, r] = gain[k] * ((x[tile, k, r] - mean) / deviation_scale) + offset[k]


@wp.kernel(enable_backward=False)
def _neighbour_mean(
    x: wp.array3d[float], offsets: wp.array[wp.int32], sources: wp.array[wp.int32], y: wp.array3d[float]
):
    """Mean of feature ``k`` over the neighbours of vertex ``i``, the vertex included."""
    i, k = wp.tid()
    total = float(0.0)
    for slot in range(offsets[i], offsets[i + 1]):
        source = sources[slot]
        total += x[source // TILE, k, source % TILE]
    y[i // TILE, k, i % TILE] = total / float(offsets[i + 1] - offsets[i])


@wp.kernel(enable_backward=False)
def _pool_blocks(x: wp.array2d[wp.vec4], count: int, partial: wp.array2d[wp.float64]):
    """Sum of feature ``k`` over the vertices of a block of ``SUM_BLOCK``; the rows past the ``count`` vertices add nothing."""
    block, k = wp.tid()
    total = wp.float64(0.0)
    tiles_per_block = SUM_BLOCK // TILE
    whole = count // TILE
    for tile in range(block * tiles_per_block, wp.min((block + 1) * tiles_per_block, whole)):
        entries = x[tile, k]
        total += wp.float64(entries[0] + entries[1] + entries[2] + entries[3])
    if whole // tiles_per_block == block and whole < x.shape[0]:
        # The last tile holds one to three vertices.
        entries = x[whole, k]
        rest = float(0.0)
        for r in range(count - TILE * whole):
            rest += entries[r]
        total += wp.float64(rest)
    partial[block, k] = total


@wp.kernel(enable_backward=False)
def _pool_mean(partial: wp.array2d[wp.float64], count: int, pooled: wp.array[float]):
    """Mean of feature ``k`` over all vertices: the block sums added in index order."""
    k = wp.tid()
    total = wp.float64(0.0)
    for block in range(partial.shape[0]):
        total += partial[block, k]
    pooled[k] = wp.float32(total / wp.float64(count))


@wp.kernel(enable_backward=False)
def _scale_hidden(pooled: wp.array[float], weight: wp.array2d[float], bias: wp.array[float], y: wp.array[float]):
    """First layer of the scale head and its SiLU; ``weight[k, n]`` leads from input ``k`` to unit ``n``."""
    n = wp.tid()
    total = bias[n]
    for k in range(weight.shape[0]):
        total += weight[k, n] * pooled[k]
    y[n] = total / (1.0 + wp.exp(-total))


@wp.kernel(enable_backward=False)
def _step_scale(
    hidden: wp.array[float],
    weight: wp.array2d[float],
    bias: wp.array[float],
    log_scale: wp.array[float],
    new_log_scale: wp.array[float],
):
    """``new_log_scale = max(log_scale + 2 tanh(z / 2) - 1, MIN_LOG_SCALE)`` with ``z`` of the scale head's last layer."""
    axis = wp.tid()
    z = bias[axis]
    for k in range(weight.shape[0]):
        z += weight[k, axis] * hidden[k]
    new_log_scale[axis] = _at_least(log_scale[axis] + 2.0 * wp.tanh(0.5 * z) - 1.0, MIN_LOG_SCALE)


@wp.kernel(enable_backward=False)
def _update(
    x: wp.array3d[float],
    weight: wp.array[wp.vec3],
    bias: wp.array[wp.vec3],
    new_log_scale: wp.array[float],
    fixed: wp.array[wp.int32],
    update: wp.array[wp.vec3],
):
    """Last layer of the direction head, its tanh and the update [m] of one vertex; zero for a fixed one.

    ``weight[k]`` holds the weights from input ``k`` to the three axes.
    """
    i = wp.tid()
    result = wp.vec3(0.0)
    if fixed[i] == 0:
        tile = i // TILE
        r = i % TILE
        total = bias[0]
        for k in range(x.shape[1]):
            total += x[tile, k, r] * weight[k]
        for axis in range(3):
            result[axis] = wp.exp(new_log_scale[axis]) * wp.tanh(total[axis])
    update[i] = result


def _tiled(weight: np.ndarray) -> np.ndarray:
    """Weight (outputs, inputs) stored by input: entry ``[k, c, j]`` leads from input ``k`` to output ``4 c + j``."""
    return np.ascontiguousarray(weight.T).reshape(weight.shape[1], weight.shape[0] // TILE, TILE)


class ReferenceNetwork:
    """Evaluates the optimizer network on Warp buffers of one mesh in single precision; any declaration, CPU or CUDA.

    This is the reference that the tensor-core kernels are tested against and the inference where they do not
    apply. Every linear layer but the last, the direction, needs a multiple of four units, see the module
    docstring. ``evaluate`` only launches kernels on arrays made at construction: it allocates nothing and reads
    nothing back, so on CUDA it can be recorded in a ``wp.ScopedCapture`` graph and replayed, and repeated
    evaluations of the same inputs give the same bits. A recorded graph refers to the buffers of this object,
    which therefore has to live as long as the graph is replayed. The fixed mask is copied at construction;
    another set of held vertices needs a new object.
    """

    def __init__(self, weights: NetworkWeights, edges: np.ndarray, fixed: np.ndarray, *, device):
        """
        Args:
            weights: Parameters of the network and its declaration.
            edges: Undirected edges of the mesh, shape (M, 2); for a tetrahedral mesh all six edges of every element.
            fixed: True where a vertex is held, shape (N,).
            device: Warp device of the buffers given to ``bind``.
        """
        self.device = device = wp.get_device(device)
        fixed = fixed_mask(fixed)
        self.vertex_count = count = len(fixed)
        neighbours = MeshNeighbours.from_edges(edges, count)
        arrays = weights.arrays
        tiles = -(-count // TILE)
        blocks = -(-count // SUM_BLOCK)

        def linear(name: str) -> tuple[wp.array, wp.array]:
            weight, bias = arrays[f"{name}.weight"], arrays[f"{name}.bias"]
            if len(bias) % TILE != 0:
                raise ValueError(
                    f"The float32 kernels compute {TILE} units of a layer per thread, so the layer {name!r} needs a "
                    f"multiple of {TILE} units, got {len(bias)}."
                )
            return (
                wp.array(_tiled(weight), dtype=wp.vec4, device=device),
                wp.array(bias.reshape(-1, TILE), dtype=wp.vec4, device=device),
            )

        def by_input(name: str, dtype) -> tuple[wp.array, wp.array]:
            weight, bias = arrays[f"{name}.weight"], arrays[f"{name}.bias"]
            if dtype is wp.vec3:
                bias = bias[None]
            return (
                wp.array(np.ascontiguousarray(weight.T), dtype=dtype, device=device),
                wp.array(bias, dtype=dtype, device=device),
            )

        self._offsets = wp.array(neighbours.offsets, dtype=wp.int32, device=device)
        self._sources = wp.array(neighbours.sources, dtype=wp.int32, device=device)
        self._fixed = wp.array(fixed.astype(np.int32), dtype=wp.int32, device=device)
        self._squares = wp.zeros(blocks, dtype=wp.vec2d, device=device)
        self._rms = wp.zeros(1, dtype=wp.float32, device=device)
        self._features = wp.zeros((tiles, FEATURE_COUNT, TILE), dtype=wp.float32, device=device)
        scale_0, self._scale_2 = by_input("scale_head.0", wp.float32), by_input("scale_head.2", wp.float32)
        pooled_columns, units = scale_0[0].shape
        partial = wp.zeros((blocks, pooled_columns), dtype=wp.float64, device=device)
        pooled = wp.zeros(pooled_columns, dtype=wp.float32, device=device)
        self._scale_hidden = wp.zeros(units, dtype=wp.float32, device=device)

        # The launches of the stages. An activation array has the shape (tiles, features, 4) for the kernels that
        # work per vertex, and is viewed as vectors of shape (tiles, features) by those that work per tile.
        stages = [list(steps) for steps in weights.declaration.stages]
        launches, buffers, slots = [], [], {}

        def read_later(holder) -> bool:
            """Whether a step still to come reads the slot ``holder``, or for ``None`` the kept value, as it is now."""
            reads = [("add",)] if holder is None else [(kind, holder) for kind in SLOT_READERS]
            for step in steps if holder is None else itertools.chain(steps, *later):
                if step[:2] in reads:
                    return True
                if step == (("keep",) if holder is None else ("store", holder)):
                    return False
            return False

        def fresh(columns: int, *preferred) -> wp.array:
            """A buffer of ``columns`` features that holds neither the value nor what a step still to come reads."""
            held = [value, *(buffer for holder, buffer in ((None, kept), *slots.items()) if read_later(holder))]
            for buffer in (*preferred, *buffers):
                if buffer.shape[1] == columns and not any(buffer is other for other in held):
                    return buffer
            buffers.append(wp.zeros((tiles, columns, TILE), dtype=wp.float32, device=device))
            return buffers[-1]

        for number, steps in enumerate(stages):
            later = stages[number + 1 :]
            value = kept = None
            while steps:
                kind, *arguments = steps.pop(0)
                behind = steps[0] if steps else ("",)
                if kind == "input":
                    value = self._features
                elif kind == "neighbour_mean":
                    # The rows it reads are the value until the launch: a row reads others, so it has its own buffer.
                    source = value = slots[arguments[0]]
                    value = fresh(arguments[1])
                    inputs = [source, self._offsets, self._sources]
                    launches.append((_neighbour_mean, (count, arguments[1]), inputs, [value]))
                elif kind == "linear" and steps == [("tanh",), ("output", 3)]:
                    # The direction: its last layer and its tanh are the launch of the update in ``bind``.
                    self._direction = value, *by_input(arguments[0], wp.vec3)
                    break
                elif kind == "linear":
                    x, layer = value.view(wp.vec4), linear(arguments[0])
                    dim, outputs = (tiles, len(layer[1])), TILE * len(layer[1])
                    if behind[0] == "add" or behind[0] in ACTIVATIONS:
                        steps.pop(0)
                    if behind[0] == "add":
                        # The sum is written over the row it adds where no step still to come reads that row.
                        other = slots[behind[1]] if len(behind) > 1 else kept
                        value = fresh(outputs, other)
                        launches.append((_linear_add, dim, [x, *layer, other.view(wp.vec4)], [value.view(wp.vec4)]))
                    else:
                        value = fresh(outputs)
                        launches.append((_LINEAR.get(behind[0], _linear), dim, [x, *layer], [value.view(wp.vec4)]))
                elif kind in ACTIVATIONS:
                    x, value = value.view(wp.vec4), fresh(value.shape[1])
                    launches.append((_activation, x.shape, [x, ACTIVATIONS.index(kind)], [value.view(wp.vec4)]))
                elif kind == "layer_norm":
                    columns = value.shape[1]
                    gain = arrays[f"{arguments[0]}.weight"] if arguments else np.ones(columns, dtype=np.float32)
                    offset = arrays[f"{arguments[0]}.bias"] if arguments else np.zeros(columns, dtype=np.float32)
                    x, value = value, fresh(columns)
                    inputs = [x, *(wp.array(part, dtype=wp.float32, device=device) for part in (gain, offset))]
                    launches.append((_layer_norm, count, inputs, [value]))
                elif kind == "keep":
                    kept = value
                elif kind == "add":
                    other = slots[arguments[0]] if arguments else kept
                    x, value = value.view(wp.vec4), fresh(value.shape[1])
                    launches.append((_add, x.shape, [x, other.view(wp.vec4)], [value.view(wp.vec4)]))
                elif kind == "store":
                    slots[arguments[0]] = value
                elif kind == "pool":
                    launches += [
                        (_pool_blocks, partial.shape, [value.view(wp.vec4), count], [partial]),
                        (_pool_mean, pooled_columns, [partial, count], [pooled]),
                        (_scale_hidden, units, [pooled, *scale_0], [self._scale_hidden]),
                    ]
                else:
                    raise ValueError(f'The float32 kernels have no launch for the step "{kind}".')
        self._stages = launches
        self._launches = None

    def bind(self, *, gradient, last_gradient, last_update, log_scale, update, new_log_scale) -> None:
        """Set the Warp arrays ``evaluate`` reads and writes; see :func:`check_buffers` for types and shapes."""
        check_buffers(
            self.device,
            self.vertex_count,
            gradient=gradient,
            last_gradient=last_gradient,
            last_update=last_update,
            log_scale=log_scale,
            update=update,
            new_log_scale=new_log_scale,
        )
        count, fixed = self.vertex_count, self._fixed
        inputs = [gradient, last_gradient, last_update, log_scale, fixed, self._rms]
        self._launches = [
            (_gradient_squares, self._squares.shape[0], [gradient, fixed], [self._squares]),
            (_gradient_rms, 1, [self._squares], [self._rms]),
            (_features, count, inputs, [self._features]),
            *self._stages,
            (_step_scale, 3, [self._scale_hidden, *self._scale_2, log_scale], [new_log_scale]),
            (_update, count, [*self._direction, new_log_scale, fixed], [update]),
        ]

    def evaluate(self) -> None:
        """Read the bound inputs and write the update [m] and the new logarithm of the step scale."""
        if self._launches is None:
            raise RuntimeError("The network has no buffers yet; call bind before evaluate.")
        for kernel, dim, inputs, outputs in self._launches:
            wp.launch(kernel, dim, inputs, outputs, device=self.device)
