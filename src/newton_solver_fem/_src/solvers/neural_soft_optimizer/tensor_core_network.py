# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# The network and its split into fused float16 kernels are adapted from NeDO (https://github.com/zhojyu/nedo),
# Apache-2.0.
"""Optimizer network at width 96 and depth 1 on tensor cores: two stages declared as steps, the rest in Warp.

The function is the one of ``network.py``. Its layers per vertex are the two lists of steps below, ``ENCODE`` and
``UPDATE``, from which the ``tensor_cores`` package writes one fused kernel each (``tensor_cores/stage.py``);
weights and stored activations are float16, sums and biases float32. ``norm2`` and the output LayerNorm are folded
into the layers behind them (:func:`~.weights.fold_layer_norms`). What is no layer per vertex is written here as
Warp kernels in float32: the root mean square of the gradient, the nine features, the scale head on the mean over
all vertices, the new step scale and the update. This module holds no native code. One evaluation is five
launches:

1. ``_gradient_statistics``: per block of vertices, the peak of the gradient and the sum of its squares.
2. ``_encode``: the root mean square from those blocks and the nine features of the rows of a lane, in Warp, then
   the stage ``ENCODE`` on them: it sets the sums of ``UPDATE`` to zero and runs the input encoder and the first
   LayerNorm.
3. the stage ``UPDATE``: the neighbour mean, the projection, the wide perceptron, the output LayerNorm, the sum
   over all vertices and the direction head.
4. ``_scale_hidden``: the first layer of the scale head on the mean over all vertices, and its SiLU.
5. ``_step``: the last layer of the scale head, the new logarithm of the step scale and the update.

Sums. A sum over the threads of a block is a Warp tile: ``wp.tile_sum(wp.tile(x))[0]`` is the sum of ``x`` over
the block, the same in every thread and added in the same order in every run. Nothing of this module is added
atomically or has to be cleared; the stage ``UPDATE`` adds its rows atomically, to sums that the step
``"clear_pool"`` of ``ENCODE`` has set to zero. The forms below were measured per evaluation on an NVIDIA GB10:

* one thread per term and a tile, not a loop over the terms in one thread: a loop costs 40 to 50 ns per term, 4 to 5 us
  for a layer of the scale head;
* in ``_gradient_rms``, ``tensor_cores.warp_max`` and ``warp_sum`` over the lanes of a warp, not tiles: the launch
  of a stage is whole warps, and a tile of its last block, which need not be a whole one, would miss terms;
* the scale head in two launches: its last layer needs every unit of the first, and a block of one launch cannot
  read what the other blocks of that launch add.

Two more forms are avoided because each was measured to cost about 1 us per evaluation: a local vector indexed
by a variable, which the compiler keeps in memory (so ``_encode`` takes the vertex arrays as (N, 3) floats), and
a branch that the lanes of one warp take differently (so ``_feature`` selects its source).

Every sum is over all vertices. Sums per connected piece of a cut body are not built: they need the vertices
visited piece by piece, through an index array that puts every block inside one piece, one launch that reduces
the blocks of a piece and the last layer of the scale head in a launch over the pieces.
"""

import numpy as np
import warp as wp

from ... import tensor_cores
from ...tensor_cores import is_available
from .network import SOFT_CLIP, TINY, MeshNeighbours, _at_least, check_buffers, fixed_mask
from .weights import (
    FEATURE_COUNT,
    LAYER_NORM_EPSILON,
    MIN_LOG_SCALE,
    NetworkWeights,
    fold_layer_norms,
    parameter_shapes,
)

WIDTH = 96
"""Width the two stages are declared for."""

DEPTH = 1
"""Number of graph blocks the two stages are declared for."""

ROW_BLOCK = 128
"""Threads per block of the two stages, which work per warp of 16 rows."""

HIDDEN, NORMED = 0, 1
"""Slots of the rows kept between the stages: the residual stream, and its first LayerNorm for the neighbours."""

ENCODE = (
    ("lanes", FEATURE_COUNT),
    ("clear_pool", WIDTH),
    ("linear", "input_encoder.0"),
    ("silu",),
    ("linear", "input_encoder.2"),
    ("store", HIDDEN),
    ("layer_norm", "blocks.0.norm1"),
    ("store", NORMED),
)
"""The input encoder on the features that ``_encode`` computes, and the first LayerNorm.

Its second step sets the sums to zero to which the ``"pool"`` of ``UPDATE`` adds the rows of this evaluation."""

UPDATE = (
    ("neighbour_mean", NORMED, WIDTH),
    ("linear", "blocks.0.projection"),
    ("add", HIDDEN),
    ("keep",),
    ("layer_norm",),
    ("linear", "blocks.0.mlp.0"),
    ("gelu",),
    ("linear", "blocks.0.mlp.2"),
    ("add",),
    ("layer_norm",),
    ("pool",),
    ("linear", "direction_head.0"),
    ("silu",),
    ("linear", "direction_head.2"),
    ("tanh",),
    ("output", 3),
)
"""The graph block, the output LayerNorm, the sum over all vertices and the direction head."""

VERTEX_BLOCK = 256
"""Threads per block of ``_gradient_statistics``, one vertex each.

Measured on Baymax, 8,965 vertices: with 128, 256 and 512 an evaluation takes the same time within 0.2 us (larger
blocks cost in this launch what fewer blocks save in ``_gradient_rms``), with 1024 this launch 0.5 us more."""

_Floats = wp.array[wp.float32]
_Ints = wp.array[wp.int32]
_Vectors = wp.array[wp.vec3]
_Rows = wp.array2d[wp.float32]
_Pairs = wp.array[wp.vec2]


@wp.func
def _soft_clip(x: float):
    return SOFT_CLIP * wp.tanh(x * (1.0 / SOFT_CLIP))


@wp.func
def _silu(x: float):
    return x / (1.0 + wp.exp(-x))


@wp.kernel(enable_backward=False)
def _gradient_statistics(gradient: _Vectors, fixed: _Ints, statistics: _Pairs):
    """Per block of ``VERTEX_BLOCK`` vertices: the peak of the gradient [N] and the sum of its squares over that peak.

    The peak is the largest size of a component of the free vertices of the block; relative to it no component
    exceeds one, whatever float32 the gradient holds. A NaN component is passed over by the peak and makes the
    sum NaN, an infinite one makes the peak infinite and the sum NaN. The launch is whole blocks, which a tile
    needs: a thread past the last vertex adds zero.
    """
    i = wp.tid()
    g = wp.vec3(0.0)
    if i < fixed.shape[0]:
        g = wp.where(fixed[i] == 0, gradient[i], g)
    peak = wp.tile_max(wp.tile(wp.max(wp.abs(g))))[0]
    g = g / wp.where(peak > 0.0, peak, 1.0)
    squares = wp.tile_sum(wp.tile(wp.dot(g, g)))[0]
    if i % VERTEX_BLOCK == 0:
        statistics[i / VERTEX_BLOCK] = wp.vec2(peak, squares)


@wp.func
def _gradient_rms(statistics: _Pairs, components: float, lane: int):
    """Root mean square of the gradient over the ``components`` of the free vertices [N], at least ``TINY``.

    Lane ``lane`` of a warp takes every 32nd block of ``_gradient_statistics`` and the warp reduces them: the
    largest peak, then the squares relative to it. The lower bound of the mean square keeps an infinite peak
    from being multiplied by a NaN.
    """
    peak = float(0.0)
    for block in range(lane, statistics.shape[0], 32):
        peak = wp.max(peak, statistics[block][0])
    peak = tensor_cores.warp_max(peak)
    divisor = wp.where(peak > 0.0, peak, 1.0)
    squares = float(0.0)
    for block in range(lane, statistics.shape[0], 32):
        ratio = statistics[block][0] / divisor
        squares += statistics[block][1] * ratio * ratio
    mean_square = tensor_cores.warp_sum(squares) / components
    return wp.max(peak * wp.sqrt(wp.max(mean_square, TINY)), TINY)


@wp.func
def _feature(
    gradient: _Rows,
    last_gradient: _Rows,
    last_update: _Rows,
    log_scale: _Floats,
    fixed: _Ints,
    rms: float,
    row: int,
    column: int,
):
    """Input ``column`` of ``row``, soft-clipped: zero for a fixed vertex, past the mesh and past the nine features.

    Columns 0 to 2 are the gradient and 3 to 5 the last gradient, both over the root mean square of the gradient;
    6 to 8 are the last update [m] over the step scale of its axis. The three arrays are given as (N, 3) floats.
    Which of the three it is, is selected and not branched on: the lanes of a warp hold different columns, and a
    warp whose lanes take three paths runs them one after the other.
    """
    value = float(0.0)
    if column < FEATURE_COUNT and row < fixed.shape[0]:
        if fixed[row] == 0:
            axis = column % 3
            history = wp.where(column < 6, last_gradient[row, axis], last_update[row, axis])
            divisor = wp.where(column < 6, rms, _at_least(wp.exp(log_scale[axis]), TINY))
            value = _soft_clip(wp.where(column < 3, gradient[row, axis], history) * (1.0 / divisor))
    return value


def _encode(
    gradient: _Rows,
    last_gradient: _Rows,
    last_update: _Rows,
    log_scale: _Floats,
    fixed: _Ints,
    statistics: _Pairs,
    components: float,
    arrays: tensor_cores.StageArrays,
):
    """The features of the rows of a lane, then the stage ``ENCODE`` on them; the kernel of that stage."""
    tid = wp.tid()
    rms = _gradient_rms(statistics, components, tid & 31)
    values = tensor_cores.vec8()
    for i in range(8):
        row = tensor_cores.lane_row(tid, i)
        column = tensor_cores.lane_column(tid, i)
        values[i] = _feature(gradient, last_gradient, last_update, log_scale, fixed, rms, row, column)
    tensor_cores.run_lanes(values, arrays, tid)


@wp.kernel(enable_backward=False)
def _scale_hidden(pool: wp.array[wp.int64], rows: int, weight: _Rows, bias: _Floats, hidden: _Floats):
    """First layer of the scale head and its SiLU: one unit per block of ``WIDTH`` threads, one product each.

    Thread ``k`` of block ``unit`` multiplies ``weight[unit, k]`` by the mean of column ``k`` over all ``rows``
    vertices that the stage ``UPDATE`` pooled. With a NaN row every mean is NaN, and so is every unit.
    """
    unit, k = wp.tid()
    total = wp.tile_sum(wp.tile(weight[unit, k] * tensor_cores.pooled_mean(pool, k, rows)))[0]
    if k == 0:
        hidden[unit] = _silu(bias[unit] + total)


@wp.kernel(enable_backward=False)
def _step(
    hidden: _Floats,
    weight: _Vectors,
    bias: wp.vec3,
    log_scale: _Floats,
    fixed: _Ints,
    direction: _Vectors,
    update: _Vectors,
    new_log_scale: _Floats,
):
    """The new logarithm of the step scale per axis and the update [m] of one vertex, zero for a fixed one.

    Every block of ``WIDTH`` threads takes the last layer of the scale head, one unit per thread with its three
    weights: ``new_log_scale = max(log_scale + 2 tanh(z / 2) - 1, MIN_LOG_SCALE)`` with ``z`` of that layer, and
    ``update = exp(new_log_scale) * direction`` per axis. A NaN passes the bound, and a NaN row makes all three
    NaN. Thread ``axis`` writes the scale of its axis; a thread past the last vertex writes no update.
    """
    i = wp.tid()
    z = bias + wp.tile_sum(wp.tile(weight[i % WIDTH] * hidden[i % WIDTH], preserve_type=True))[0]
    step = wp.vec3()
    for axis in range(3):
        scale = _at_least(log_scale[axis] + 2.0 * wp.tanh(0.5 * z[axis]) - 1.0, MIN_LOG_SCALE)
        if i == axis:
            new_log_scale[axis] = scale
        step[axis] = wp.exp(scale)
    if i < update.shape[0]:
        update[i] = wp.where(fixed[i] == 0, wp.cw_mul(step, direction[i]), wp.vec3(0.0))


def supports(device, weights: NetworkWeights) -> bool:
    """Whether :class:`TensorCoreNetwork` evaluates ``weights`` on ``device``: its width and depth where it runs."""
    return (weights.width, weights.depth) == (WIDTH, DEPTH) and is_available(device)


def check_support(device, weights: NetworkWeights) -> None:
    """Raise ``ValueError`` with the reason where :func:`supports` is false."""
    if (weights.width, weights.depth) != (WIDTH, DEPTH):
        raise ValueError(
            f"The tensor-core stages are declared for one graph block of twelve fragments of eight columns, so "
            f"they need width {WIDTH} and depth {DEPTH}, got width {weights.width} and depth {weights.depth}."
        )
    if not is_available(device):
        raise ValueError(
            f"The tensor-core kernels need a CUDA device for which Warp compiles "
            f"sm_{tensor_cores.native.MINIMUM_ARCHITECTURE} or newer, got {wp.get_device(device)}."
        )


_STAGES = ((ENCODE, _encode, "optimizer_encode"), (UPDATE, None, "optimizer_update"))
"""The two stages: the steps, the kernel that computes the lanes of the first, and the label of the Warp module."""


def _stage_options() -> dict:
    """What the two stages are built with, apart from their steps, kernels and labels.

    ``guard=False`` saves the comparisons of the guard: the features are bounded by the soft clip and the weights
    by float16, and a non-finite input arrives as a NaN feature. A value that leaves the float16 range all the
    same rounds to an infinity; with the guard it would become NaN.
    """
    return {"block_dim": ROW_BLOCK, "epsilon": LAYER_NORM_EPSILON, "guard": False}


def reporters() -> list:
    """The reporter kernels of the Warp modules of the two stages, which hold their native code."""
    shapes = parameter_shapes(WIDTH, DEPTH)
    sources = [tensor_cores.stage.native_source(steps, shapes, **_stage_options()) for steps, _, _ in _STAGES]
    return [
        tensor_cores.stage.kernels(source, kernel, label)[1]
        for source, (_, kernel, label) in zip(sources, _STAGES, strict=True)
    ]


def load_kernels(device) -> None:
    """Compile and load the kernels of the two stages on ``device`` and check that they hold the instruction.

    Raises ``RuntimeError`` if Warp cannot build or load the native code, and if the code was compiled for an
    architecture without the instruction, in which case the kernels would do nothing.
    """
    for reporter in reporters():
        tensor_cores.load_kernels(reporter, device, (ROW_BLOCK,))


def _on_device(values: np.ndarray, dtype, device) -> wp.array:
    """``values`` as a Warp array of ``dtype`` on ``device``; every array this module makes is made here."""
    return wp.array(values, dtype=dtype, device=device)


class TensorCoreNetwork:
    """Evaluates the optimizer network on Warp buffers of one mesh with two stages on tensor cores.

    The stages are declared for width 96 and depth 1 and run on CUDA devices of sm_80 or newer; see
    :func:`supports`. ``evaluate`` only launches kernels on arrays made at construction: it allocates nothing and
    reads nothing back, so it can be recorded in a ``wp.ScopedCapture`` graph and replayed, and repeated
    evaluations of the same inputs give the same bits. The kernels are compiled at construction. A recorded graph
    refers to the buffers of this object, which therefore has to live as long as the graph is replayed. The fixed
    mask is copied at construction; another set of held vertices needs a new object and a new recording.

    The neighbour lists are stored as a table of the largest degree, rounded up to an even number, per row, and the
    kernels index their arrays with 32-bit integers: the number of rows times the larger of 48 and that degree
    has to stay below 2^31. Weights that leave the float16 range once the LayerNorms are folded in are refused.
    ``ReferenceNetwork`` has neither limit. The scale head is added in float32; where a product of its last layer
    leaves that range, with weights of about 1e19 in both layers, the new step scale is NaN and that of
    ``ReferenceNetwork`` finite.

    Accuracy. The outputs differ from those of ``ReferenceNetwork`` by float16 rounding. Measured on an NVIDIA
    GB10 with Warp 1.20.0 over the 6,000 evaluations of the first 600 frames of the Baymax drop example (bundled
    weights, 8,965 vertices, 2 substeps of 5 iterations), both networks reading the same inputs: the direction,
    which is the update divided by its step scale, differed by 1.4e-4 to 1.7e-3 in the root mean square over its
    entries (median 1.6e-4) and by at most 1.3e-2 at its worst entry, the new logarithm of the step scale by at
    most 9.6e-3 (median 6.3e-4) and the update by 0.09 % to 1.2 % of its Euclidean norm (median 0.32 %). The sums
    of the Warp kernels are float32 sums per block.

    Non-finite inputs are treated as by ``ReferenceNetwork``, but for the sign of an infinite update where
    ``log_scale`` is +inf. With at least one free vertex, a NaN in the gradient, the last gradient or the last
    update of a free vertex or in ``log_scale``, and an infinite entry in the gradient of a free vertex, make
    ``new_log_scale`` NaN on every axis and the update of every free vertex NaN. An infinite entry of the last
    gradient or of the last update saturates its feature and leaves the outputs finite. The update of a fixed
    vertex is zero in every case.
    """

    def __init__(self, weights: NetworkWeights, edges: np.ndarray, fixed: np.ndarray, *, device):
        """
        Args:
            weights: Parameters of a network of width 96 and depth 1.
            edges: Undirected edges of the mesh, shape (M, 2); for a tetrahedral mesh all six edges of every element.
            fixed: True where a vertex is held, shape (N,).
            device: Warp CUDA device of the buffers given to ``bind``.
        """
        check_support(device, weights)
        self.device = device = wp.get_device(device)
        fixed = fixed_mask(fixed)
        self.vertex_count = count = len(fixed)
        neighbours = MeshNeighbours.from_edges(edges, count)
        # The two refuse a mesh whose rows the kernels could not index with 32 bits, before they build anything.
        lists = tensor_cores.neighbour_lists(neighbours.offsets, neighbours.sources, device)
        stored = tensor_cores.stored_rows(count, WIDTH, 2, device)
        folded = fold_layer_norms(weights)
        try:
            self._encode, self._update = (
                tensor_cores.Stage(steps, folded, device=device, kernel=kernel, label=label, **_stage_options())
                for steps, kernel, label in _STAGES
            )
        except OverflowError as error:
            raise ValueError(
                f"The tensor-core kernels hold {error.parameter!r} as float16, whose largest finite value is "
                f"{float(np.finfo(np.float16).max):g}; with the LayerNorms folded in it has an entry of size "
                f"{np.abs(folded[error.parameter]).max():g}. ReferenceNetwork evaluates such weights in float32; "
                f'the solver takes it with network="float32".'
            ) from None

        self._fixed = _on_device(fixed.astype(np.int32), wp.int32, device)
        self._components = float(max(3 * np.count_nonzero(~fixed), 1))
        self._statistics = _on_device(np.zeros((-(-count // VERTEX_BLOCK), 2), dtype=np.float32), wp.vec2, device)
        # The scale head in float32: the first layer as (units, inputs) and its bias, the last layer as the three
        # weights of every unit and its bias as one vector.
        self._head_first = _on_device(folded["scale_head.0.weight"], wp.float32, device)
        self._head_first_bias = _on_device(folded["scale_head.0.bias"], wp.float32, device)
        self._head_last = _on_device(folded["scale_head.2.weight"].T, wp.vec3, device)
        self._head_last_bias = wp.vec3(*folded["scale_head.2.bias"])
        self._hidden = _on_device(np.zeros(WIDTH, dtype=np.float32), wp.float32, device)
        self._direction = _on_device(np.zeros((count, 3), dtype=np.float32), wp.vec3, device)
        self._pool = tensor_cores.pool_sums(WIDTH, device)
        self._encode.bind(count, stored=stored, pool=self._pool)
        self._update.bind(
            count, stored=stored, neighbours=lists, pool=self._pool, outputs=self._direction.view(wp.float32)
        )
        self._launches = None

    def bind(self, *, gradient, last_gradient, last_update, log_scale, update, new_log_scale) -> None:
        """Set the Warp arrays ``evaluate`` reads and writes; see :func:`~.network.check_buffers`."""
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
        count, fixed, statistics, hidden = self.vertex_count, self._fixed, self._statistics, self._hidden
        threads = self._encode.threads(count)
        rows = [array.view(wp.float32) for array in (gradient, last_gradient, last_update)]
        encode = [*rows, log_scale, fixed, statistics, self._components, self._encode.arrays]
        hidden_layer = [self._pool, count, self._head_first, self._head_first_bias, hidden]
        step = [hidden, self._head_last, self._head_last_bias, log_scale, fixed, self._direction, update, new_log_scale]
        self._launches = (
            (_gradient_statistics, VERTEX_BLOCK * len(statistics), [gradient, fixed, statistics], VERTEX_BLOCK),
            (self._encode.kernel, threads, encode, ROW_BLOCK),
            (self._update.kernel, threads, [self._update.arrays], ROW_BLOCK),
            (_scale_hidden, (WIDTH, WIDTH), hidden_layer, WIDTH),
            (_step, WIDTH * -(-count // WIDTH), step, WIDTH),
        )

    def evaluate(self) -> None:
        """Read the bound inputs and write the update [m] and the new logarithm of the step scale."""
        if self._launches is None:
            raise RuntimeError("The network has no buffers yet; call bind before evaluate.")
        for kernel, dim, inputs, block_dim in self._launches:
            wp.launch(kernel, dim, inputs, device=self.device, block_dim=block_dim)
