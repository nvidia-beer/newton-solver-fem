# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# The network, its split into fused float16 kernels and the LayerNorm folding are adapted and modified from NeDO
# (https://github.com/zhojyu/nedo), Apache-2.0.
"""Optimizer network on tensor cores: every stage of the declaration one fused kernel, the frame in Warp.

The function is the one of ``declaration.py``. From each stage of the declaration the ``tensor_cores`` package
writes one fused kernel (``tensor_cores/stage.py``); weights and stored activations are float16, sums and biases
float32. :func:`_stages` gives the stages as those kernels run them: a LayerNorm that feeds a linear layer is
folded into that layer, the features arrive in the registers of the lanes, and the first stage clears the sums
of the ``"pool"``. The frame is written here as Warp kernels in float32: the root mean square of the gradient,
the nine features, the scale head on the mean over all vertices, the new step scale and the update. This module
holds no native code. One evaluation of the bundled network, of two stages, is five launches:

1. ``_gradient_statistics``: per block of vertices, the peak of the gradient and the sum of its squares.
2. ``_encode``: the root mean square from those blocks and the nine features of the rows of a lane, in Warp, then
   the first stage on them: the input encoder and the first LayerNorm.
3. the second stage: the neighbour mean, the projection, the wide perceptron, the output LayerNorm, the sum
   over all vertices and the direction head. A network of more graph blocks has one such launch per block.
4. ``_scale_hidden``: the first layer of the scale head on the mean over all vertices, and its SiLU.
5. ``_step``: the last layer of the scale head, the new logarithm of the step scale and the update.

What the kernels take. A declaration within the limits of ``tensor_cores/stage.py``: rows of a multiple of 32
columns in the slots and of a multiple of 16 at a LayerNorm, a layer of more than 256 units only between two
others with an activation, a ``"pool"`` right behind a LayerNorm that is folded or has no name. Every stage
holds a ``"linear"`` and ends with ``"store"``, ``"pool"`` or ``"output"``, stores to no slot that it reads, and
finds rows of one size in all slots it reads and stores. The slots are one array indexed by their number, so
the largest number sets its size. The bundled family fits at widths 32 to 256 in steps of 32 and at any depth.
The scale head takes up to ``MAX_BLOCK`` units. :func:`check_support` gives the reason for a declaration that
does not fit, and the float32 kernels of ``network.py`` evaluate it.

Sums. A sum over the threads of a block is a Warp tile: ``wp.tile_sum(wp.tile(x))[0]`` is the sum of ``x`` over
the block, the same in every thread and added in the same order in every run. Nothing of this module is added
atomically or has to be cleared; the stage with the ``"pool"`` adds its rows atomically, to sums that the step
``"clear_pool"`` of the first stage has set to zero. The forms below were measured per evaluation on an NVIDIA GB10:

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
from .declaration import FEATURE_COUNT
from .network import SOFT_CLIP, TINY, MeshNeighbours, _at_least, check_buffers, fixed_mask
from .weights import LAYER_NORM_EPSILON, MIN_LOG_SCALE, NetworkWeights

ROW_BLOCK = 128
"""Threads per block of the stages, which work per warp of 16 rows."""

MAX_BLOCK = 1024
"""Largest number of threads of a block on a CUDA device: the scale head sums one block per unit."""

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
    """The features of the rows of a lane, then the first stage on them; the kernel of that stage."""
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
    """First layer of the scale head and its SiLU: one unit per block of threads, one product per thread.

    Thread ``k`` of block ``unit`` multiplies ``weight[unit, k]`` by the mean of column ``k`` over all ``rows``
    vertices that the ``"pool"`` of the stages added. With a NaN row every mean is NaN, and so is every unit.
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

    Every block of threads takes the last layer of the scale head, one unit per thread with its three weights:
    ``new_log_scale = max(log_scale + 2 tanh(z / 2) - 1, MIN_LOG_SCALE)`` with ``z`` of that layer, and
    ``update = exp(new_log_scale) * direction`` per axis. A NaN passes the bound, and a NaN row makes all three
    NaN. Thread ``axis`` writes the scale of its axis; a thread past the last vertex writes no update.
    """
    i = wp.tid()
    unit = i % hidden.shape[0]
    z = bias + wp.tile_sum(wp.tile(weight[unit] * hidden[unit], preserve_type=True))[0]
    step = wp.vec3()
    for axis in range(3):
        scale = _at_least(log_scale[axis] + 2.0 * wp.tanh(0.5 * z[axis]) - 1.0, MIN_LOG_SCALE)
        if i == axis:
            new_log_scale[axis] = scale
        step[axis] = wp.exp(scale)
    if i < update.shape[0]:
        update[i] = wp.where(fixed[i] == 0, wp.cw_mul(step, direction[i]), wp.vec3(0.0))


def _stages(weights: NetworkWeights) -> tuple[list[tuple], dict[str, np.ndarray]]:
    """The stages of ``weights`` as their kernels run them, and the parameters in float64 they run them with.

    * A LayerNorm ``gamma * n(x) + beta``, where ``n`` shifts and scales to zero mean and unit variance, is
      reduced to ``n`` where its value goes to one linear layer and nowhere else: ``W, b`` behind it then equal
      ``W diag(gamma)`` and ``b + W beta`` applied to ``n(x)``. With a ``"pool"`` between the two, the first layer
      of the scale head takes the same change: the mean of the rows is then that of ``n(x)``. A LayerNorm that
      feeds a neighbour mean, a kept value or a slot stays as it is, and so does one in front of a layer that
      another step names as well.
    * ``("input", 9)`` becomes ``("lanes", 9)``: ``_encode`` computes the features in the registers of the lanes.
    * The first stage sets the sums of the ``"pool"`` of a later stage to zero, which costs no launch.
    """
    folded = {name: array.astype(np.float64) for name, array in weights.arrays.items()}
    stages = [list(steps) for steps in weights.declaration.stages]
    layers = [step[1] for steps in stages for step in steps if step[0] == "linear"]
    for steps in stages:
        for index, step in enumerate(steps):
            pooled = steps[index + 1 : index + 2] == [("pool",)]
            behind = steps[index + 1 + pooled] if index + 1 + pooled < len(steps) else ("",)
            if step[0] != "layer_norm" or len(step) == 1 or behind[0] != "linear" or layers.count(behind[1]) > 1:
                continue
            gamma, beta = folded[f"{step[1]}.weight"], folded[f"{step[1]}.bias"]
            for layer in (behind[1], "scale_head.0")[: 1 + pooled]:
                weight = folded[f"{layer}.weight"]
                folded[f"{layer}.bias"] = folded[f"{layer}.bias"] + weight @ beta
                folded[f"{layer}.weight"] = weight * gamma
            steps[index] = ("layer_norm",)
    stages[0][0] = ("lanes", FEATURE_COUNT)
    if not any(step == ("pool",) for step in stages[0]):
        stages[0].insert(1, ("clear_pool", folded["scale_head.0.weight"].shape[1]))
    return [tuple(steps) for steps in stages], folded


def _stage_options() -> dict:
    """What the stages are built with, apart from their steps, kernels and labels.

    ``guard=False`` saves the comparisons of the guard: the features are bounded by the soft clip and the weights
    by float16, and a non-finite input arrives as a NaN feature. A value that leaves the float16 range all the
    same rounds to an infinity; with the guard it would become NaN.
    """
    return {"block_dim": ROW_BLOCK, "epsilon": LAYER_NORM_EPSILON, "guard": False}


def _kernels(index: int) -> dict:
    """The kernel that computes the lanes of stage ``index``, if it has one, and the label of its Warp module."""
    return {"kernel": None if index else _encode, "label": "optimizer_update" if index else "optimizer_encode"}


def reporters(weights: NetworkWeights) -> list:
    """The reporter kernels of the Warp modules of the stages of ``weights``, which hold their native code.

    Raises the ``ValueError`` of ``tensor_cores/stage.py`` for steps beyond its limits.
    """
    stages, folded = _stages(weights)
    shapes = {name: array.shape for name, array in folded.items()}
    sources = [tensor_cores.stage.native_source(steps, shapes, **_stage_options()) for steps in stages]
    return [tensor_cores.stage.kernels(source, **_kernels(index))[1] for index, source in enumerate(sources)]


def check_support(device, weights: NetworkWeights) -> None:
    """Raise ``ValueError`` with the reason where :class:`TensorCoreNetwork` does not evaluate ``weights`` on ``device``."""
    units = len(weights.arrays["scale_head.0.bias"])
    if units > MAX_BLOCK:
        raise ValueError(
            f"The tensor-core kernels sum the scale head in one block of threads per unit, at most {MAX_BLOCK}; "
            f"the layer 'scale_head.0' has {units} units."
        )
    reporters(weights)
    if not is_available(device):
        raise ValueError(
            f"The tensor-core kernels need a CUDA device for which Warp compiles "
            f"sm_{tensor_cores.native.MINIMUM_ARCHITECTURE} or newer, got {wp.get_device(device)}."
        )


def supports(device, weights: NetworkWeights) -> bool:
    """Whether :class:`TensorCoreNetwork` evaluates ``weights`` on ``device``; :func:`check_support` says why not."""
    try:
        check_support(device, weights)
    except ValueError:
        return False
    return True


def load_kernels(device, weights: NetworkWeights) -> None:
    """Compile and load the kernels of the stages of ``weights`` on ``device`` and check that they hold the instruction.

    Raises ``RuntimeError`` if Warp cannot build or load the native code, and if the code was compiled for an
    architecture without the instruction, in which case the kernels would do nothing.
    """
    for reporter in reporters(weights):
        tensor_cores.load_kernels(reporter, device, (ROW_BLOCK,))


def _on_device(values: np.ndarray, dtype, device) -> wp.array:
    """``values`` as a Warp array of ``dtype`` on ``device``; every array this module makes is made here."""
    return wp.array(values, dtype=dtype, device=device)


class TensorCoreNetwork:
    """Evaluates the optimizer network on Warp buffers of one mesh with its stages on tensor cores.

    The stages run on CUDA devices of sm_80 or newer and take the declarations that the module docstring names;
    see :func:`check_support`. ``evaluate`` only launches kernels on arrays made at construction: it allocates nothing and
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
            weights: Parameters of a network and its declaration, which :func:`check_support` accepts.
            edges: Undirected edges of the mesh, shape (M, 2); for a tetrahedral mesh all six edges of every element.
            fixed: True where a vertex is held, shape (N,).
            device: Warp CUDA device of the buffers given to ``bind``.
        """
        check_support(device, weights)
        self.device = device = wp.get_device(device)
        fixed = fixed_mask(fixed)
        self.vertex_count = count = len(fixed)
        stages, folded = _stages(weights)
        given = {}
        if len(stages) > 1:
            # The lists refuse a mesh whose rows the kernels could not index with 32 bits, before anything is built.
            neighbours = MeshNeighbours.from_edges(edges, count)
            given["neighbours"] = tensor_cores.neighbour_lists(neighbours.offsets, neighbours.sources, device)
        try:
            self._stages = [
                tensor_cores.Stage(steps, folded, device=device, **_kernels(index), **_stage_options())
                for index, steps in enumerate(stages)
            ]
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
        units, columns = self._head_first.shape
        self._hidden = _on_device(np.zeros(units, dtype=np.float32), wp.float32, device)
        self._direction = _on_device(np.zeros((count, 3), dtype=np.float32), wp.vec3, device)
        self._pool = given["pool"] = tensor_cores.pool_sums(columns, device)
        given["outputs"] = self._direction.view(wp.float32)
        # The stages that pass rows on share one array of slots, whose rows have one size in all of them.
        stored = [stage.needs["stored"] for stage in self._stages if "stored" in stage.needs]
        if stored:
            given["stored"] = tensor_cores.stored_rows(count, stored[0][1], max(slots for slots, _ in stored), device)
        for stage in self._stages:
            stage.bind(count, **{name: array for name, array in given.items() if name in stage.needs})
        # No stage is launched before the first: where that one holds the "pool", ``evaluate`` clears its sums.
        self._clears_pool = ("pool",) in stages[0]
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
        encode, *later = self._stages
        threads = encode.threads(count)
        units, columns = self._head_first.shape
        rows = [array.view(wp.float32) for array in (gradient, last_gradient, last_update)]
        features = [*rows, log_scale, fixed, statistics, self._components, encode.arrays]
        hidden_layer = [self._pool, count, self._head_first, self._head_first_bias, hidden]
        step = [hidden, self._head_last, self._head_last_bias, log_scale, fixed, self._direction, update, new_log_scale]
        self._launches = (
            (_gradient_statistics, VERTEX_BLOCK * len(statistics), [gradient, fixed, statistics], VERTEX_BLOCK),
            (encode.kernel, threads, features, ROW_BLOCK),
            *((stage.kernel, threads, [stage.arrays], ROW_BLOCK) for stage in later),
            (_scale_hidden, (units, columns), hidden_layer, columns),
            # Whole blocks of one thread per unit that cover the vertices and the three axes.
            (_step, units * -(-max(count, 3) // units), step, units),
        )

    def evaluate(self) -> None:
        """Read the bound inputs and write the update [m] and the new logarithm of the step scale."""
        if self._launches is None:
            raise RuntimeError("The network has no buffers yet; call bind before evaluate.")
        if self._clears_pool:
            self._pool.zero_()
        for kernel, dim, inputs, block_dim in self._launches:
            wp.launch(kernel, dim, inputs, device=self.device, block_dim=block_dim)
