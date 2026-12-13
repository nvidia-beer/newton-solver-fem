# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# The network is adapted and modified from NeDO (https://github.com/zhojyu/nedo), Apache-2.0.
"""The optimizer network with a hand-written backward pass in FP32 Warp kernels, on a pool of episodes.

This is the form of the network that is trained. It evaluates the same function as the inference network, see
``docs/method.md``, and keeps every activation that its backward pass needs.

Layout. The vertices of the pool slots lie one after the other in pool-wide arrays. Every slot starts at a multiple
of eight and is padded to a multiple of eight with vertices that are fixed, have no neighbours and carry no
gradient. A hidden array is a ``wp.array2d[wp.mat44]`` of shape (vertices / 4, width / 4): entry ``[ib, kb]`` holds
the vertices ``4 ib .. 4 ib + 3`` in its rows and the channels ``4 kb .. 4 kb + 3`` in its columns. A weight matrix
is stored the same way, entry ``[ob, kb]`` holding the outputs ``4 ob ..`` and the inputs ``4 kb ..``; the nine
inputs of the first layer are padded to twelve and the three outputs of a head to four with zeros. One thread of a
dense product between hidden arrays handles two block rows and two block columns, which is why the width must be a
multiple of eight.

``active[e]`` selects the slots of a batch. The blocks of the other slots are skipped, so the launch dimensions do
not depend on the batch and the two passes can each be recorded in one CUDA graph.

Repeatability. Every sum over vertices runs in a fixed order: one thread adds a chunk of consecutive rows, and one
thread adds the chunks. Nothing is added atomically and nothing is accumulated between launches, so the outputs
and the parameter gradients repeat bit for bit for the same inputs on a device.

Backward pass. With the upstream gradient ``g_i = dL/d update_i`` of a loss ``L``, slot by slot:

* the gradient that reaches the direction is ``a_i = exp(new_log_scale) g_i`` on free vertices and zero on fixed
  ones, divided by its Euclidean norm over the slot;
* the gradient that reaches the increment of the logarithm of the step scale is ``b = sum_i g_i update_i`` per axis,
  zero on an axis whose scale lies below its floor, divided by its Euclidean norm over the three axes;
* from there on it is the derivative of the layers, with the adjoint ``A D^-1`` of the neighbour mean ``D^-1 A``
  written as a second gather, which equals the transpose because the neighbour table is symmetric.

A gradient that is zero stays zero under the two normalisations. No gradient is computed for the inputs.
"""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import warp as wp

from .declaration import FEATURE_COUNT, bundled
from .network import SOFT_CLIP, TINY, MeshNeighbours
from .weights import LAYER_NORM_EPSILON, MIN_LOG_SCALE, NetworkWeights

CHUNK = 128
"""Blocks of four vertices per partial sum of a parameter gradient."""

GROUP = 128
"""Vertices per partial sum over a slot; a multiple of four."""

_SQRT_HALF = 0.7071067811865476
_INVERSE_SQRT_TWO_PI = 0.3989422804014327


def _blocks_of(count: int) -> int:
    """Number of blocks of four that hold ``count`` entries."""
    return (count + 3) // 4


class ParameterLayout:
    """Position of every parameter in one flat FP32 buffer that holds weight matrices in 4x4 blocks.

    A weight of shape (outputs, inputs) takes ``ceil(outputs / 4) * ceil(inputs / 4)`` blocks of sixteen numbers;
    block ``(ob, kb)`` holds the outputs ``4 ob .. 4 ob + 3`` in its rows and the inputs ``4 kb .. 4 kb + 3`` in
    its columns. A vector of ``n`` entries takes ``ceil(n / 4)`` blocks of four. Entries beyond a shape, the
    padding of 9 inputs to 12 and of 3 outputs to 4, are never indexed and stay zero in every buffer.

    Args:
        width: Width of the network, a positive multiple of eight.
        depth: Number of graph blocks, at least one.

    Attributes:
        width: Width of the network.
        depth: Number of graph blocks.
        shapes: Name and shape of every parameter array, in the order of the declaration ``bundled``.
        size: Length of the buffer.
        count: Number of parameters, 113,574 at width 96 and depth 1.
        index: Position in the buffer of every parameter, the arrays in the order of ``shapes`` and each of them
            row-major, int64 of shape (count,): ``buffer[index]`` is the vector of all parameters.
        slices: Range of each array in that vector.
    """

    def __init__(self, width: int, depth: int):
        if width < 8 or width % 8 != 0 or depth < 1:
            raise ValueError(
                f"The training kernels need a width that is a positive multiple of 8 and a depth of at least 1, "
                f"got {width} and {depth}."
            )
        self.width = width
        self.depth = depth
        self.shapes = bundled(width, depth).shapes
        self.slices = {}
        self._offsets = {}
        parts = []
        offset = 0
        start = 0
        for name, shape in self.shapes.items():
            if len(shape) == 2:
                outputs, inputs = shape
                o, k = np.meshgrid(np.arange(outputs), np.arange(inputs), indexing="ij")
                parts.append(offset + (((o // 4) * _blocks_of(inputs) + k // 4) * 4 + o % 4) * 4 + k % 4)
                size = 16 * _blocks_of(outputs) * _blocks_of(inputs)
            else:
                parts.append(offset + np.arange(shape[0]))
                size = 4 * _blocks_of(shape[0])
            count = int(np.prod(shape))
            self._offsets[name] = offset
            self.slices[name] = slice(start, start + count)
            start += count
            offset += size
        self.size = offset
        self.count = start
        self.index = np.concatenate([part.ravel() for part in parts]).astype(np.int64)

    def block_shape(self, name: str) -> tuple[int, ...]:
        """Number of blocks of the array ``name``: (output blocks, input blocks) of a weight, (blocks,) of a vector."""
        return tuple(_blocks_of(extent) for extent in self.shapes[name])

    def buffer(self, arrays: dict[str, np.ndarray]) -> np.ndarray:
        """The host buffer, FP32 of shape (size,), that holds ``arrays``, one array per entry of ``shapes``."""
        buffer = np.zeros(self.size, dtype=np.float32)
        buffer[self.index] = np.concatenate(
            [np.asarray(arrays[name], dtype=np.float32).ravel() for name in self.shapes]
        )
        return buffer

    def arrays(self, buffer: np.ndarray) -> dict[str, np.ndarray]:
        """The arrays that the host ``buffer`` of shape (size,) holds, by name and in their shapes; copies."""
        vector = buffer[self.index]
        return {name: vector[self.slices[name]].reshape(shape) for name, shape in self.shapes.items()}

    def views(self, buffer: wp.array) -> dict[str, wp.array]:
        """Typed views of a device buffer of shape (size,): ``wp.mat44`` blocks of shape (output blocks, input
        blocks) for a weight and ``wp.vec4`` blocks for a vector, on the memory of ``buffer``."""
        views = {}
        for name in self.shapes:
            offset = self._offsets[name]
            blocks = self.block_shape(name)
            if len(blocks) == 2:
                part = buffer[offset : offset + 16 * blocks[0] * blocks[1]]
                views[name] = part.reshape((blocks[0], blocks[1], 4, 4)).view(wp.mat44)
            else:
                views[name] = buffer[offset : offset + 4 * blocks[0]].reshape((blocks[0], 4)).view(wp.vec4)
        return views


@wp.func
def _spread(v: wp.vec4):
    """Matrix whose row ``r`` repeats ``v[r]``."""
    return wp.outer(v, wp.vec4(1.0))


@wp.func
def _repeat(v: wp.vec4):
    """Matrix whose four rows are ``v``."""
    return wp.matrix_from_rows(v, v, v, v)


@wp.func
def _scale_rows(m: wp.mat44, v: wp.vec4):
    return wp.matrix_from_rows(m[0] * v[0], m[1] * v[1], m[2] * v[2], m[3] * v[3])


@wp.func
def _scale_columns(m: wp.mat44, v: wp.vec4):
    return wp.matrix_from_rows(wp.cw_mul(m[0], v), wp.cw_mul(m[1], v), wp.cw_mul(m[2], v), wp.cw_mul(m[3], v))


@wp.func
def _silu(z: wp.mat44):
    """SiLU ``v s(v)`` of every entry, ``s`` the logistic function, and its slope ``s (1 + v (1 - s))``."""
    y = wp.mat44(0.0)
    d = wp.mat44(0.0)
    for r in range(4):
        for c in range(4):
            v = z[r, c]
            s = 1.0 / (1.0 + wp.exp(-v))
            y[r, c] = v * s
            d[r, c] = s * (1.0 + v * (1.0 - s))
    return y, d


@wp.func
def _gelu(z: wp.mat44):
    """GELU ``v Phi(v)`` of every entry, ``Phi`` the normal distribution function, and its slope
    ``Phi(v) + v phi(v)``."""
    y = wp.mat44(0.0)
    d = wp.mat44(0.0)
    for r in range(4):
        for c in range(4):
            v = z[r, c]
            cdf = 0.5 * (1.0 + wp.erf(v * _SQRT_HALF))
            y[r, c] = v * cdf
            d[r, c] = cdf + v * _INVERSE_SQRT_TWO_PI * wp.exp(-0.5 * v * v)
    return y, d


@wp.func
def _soft_clip(value: float):
    return SOFT_CLIP * wp.tanh(value / SOFT_CLIP)


@wp.func
def _raised(log_scale: float, logit: float):
    """The logarithm of the step scale plus its increment ``2 tanh(z / 2) - 1``, before the floor."""
    return log_scale + 2.0 * wp.tanh(0.5 * logit) - 1.0


@wp.func
def _product8(x: wp.array2d[wp.mat44], weight: wp.array2d[wp.mat44], rows: int, pair: int):
    """``x W^T`` for the block rows ``2 rows, 2 rows + 1`` and the output blocks ``2 pair, 2 pair + 1``."""
    s00 = wp.mat44(0.0)
    s01 = wp.mat44(0.0)
    s10 = wp.mat44(0.0)
    s11 = wp.mat44(0.0)
    for kb in range(weight.shape[1]):
        v0 = x[2 * rows, kb]
        v1 = x[2 * rows + 1, kb]
        w0 = wp.transpose(weight[2 * pair, kb])
        w1 = wp.transpose(weight[2 * pair + 1, kb])
        s00 += v0 * w0
        s01 += v0 * w1
        s10 += v1 * w0
        s11 += v1 * w1
    return s00, s01, s10, s11


@wp.func
def _transposed_product8(g: wp.array2d[wp.mat44], weight: wp.array2d[wp.mat44], rows: int, pair: int):
    """``g W`` for the block rows ``2 rows, 2 rows + 1`` and the input blocks ``2 pair, 2 pair + 1``."""
    s00 = wp.mat44(0.0)
    s01 = wp.mat44(0.0)
    s10 = wp.mat44(0.0)
    s11 = wp.mat44(0.0)
    for ob in range(weight.shape[0]):
        g0 = g[2 * rows, ob]
        g1 = g[2 * rows + 1, ob]
        w0 = weight[ob, 2 * pair]
        w1 = weight[ob, 2 * pair + 1]
        s00 += g0 * w0
        s01 += g0 * w1
        s10 += g1 * w0
        s11 += g1 * w1
    return s00, s01, s10, s11


# ---------------------------------------------------------------------------------------------------------------
# Forward pass


@wp.kernel(enable_backward=False)
def _flag_blocks(block_slot: wp.array[wp.int32], active: wp.array[wp.int32], block_active: wp.array[wp.int32]):
    ib = wp.tid()
    block_active[ib] = active[block_slot[ib]]


@wp.kernel(enable_backward=False)
def _gradient_groups(
    gradient: wp.array[wp.vec3],
    fixed: wp.array[wp.int32],
    first: wp.array[wp.int32],
    size: wp.array[wp.int32],
    active: wp.array[wp.int32],
    sums: wp.array2d[wp.vec2d],
):
    # Sum of the squares of the gradient and number of free vertices over one group of vertices of a slot. The
    # squares are added in double precision, which no FP32 gradient overflows.
    e, j = wp.tid()
    if active[e] == 0:
        return
    begin = first[e] + j * GROUP
    end = wp.min(begin + GROUP, first[e] + size[e])
    squares = wp.float64(0.0)
    free = int(0)
    for i in range(begin, end):
        if fixed[i] == 0:
            free += 1
            g = gradient[i]
            squares += wp.float64(g[0]) * wp.float64(g[0])
            squares += wp.float64(g[1]) * wp.float64(g[1])
            squares += wp.float64(g[2]) * wp.float64(g[2])
    sums[e, j] = wp.vec2d(squares, wp.float64(free))


@wp.kernel(enable_backward=False)
def _feature_scales(
    sums: wp.array2d[wp.vec2d],
    size: wp.array[wp.int32],
    active: wp.array[wp.int32],
    log_scale: wp.array[wp.vec3],
    rms: wp.array[float],
    step_scale: wp.array[wp.vec3],
):
    # The two divisors of the features of a slot: the root mean square of the gradient over its free components
    # and the step scale per axis, both at least TINY.
    e = wp.tid()
    if active[e] == 0:
        return
    total = wp.vec2d(wp.float64(0.0), wp.float64(0.0))
    for j in range((size[e] + GROUP - 1) // GROUP):
        total += sums[e, j]
    components = wp.max(wp.float64(3.0) * total[1], wp.float64(1.0))
    rms[e] = wp.max(float(wp.sqrt(total[0] / components)), TINY)
    s = log_scale[e]
    step_scale[e] = wp.vec3(wp.max(wp.exp(s[0]), TINY), wp.max(wp.exp(s[1]), TINY), wp.max(wp.exp(s[2]), TINY))


@wp.kernel(enable_backward=False)
def _features(
    gradient: wp.array[wp.vec3],
    last_gradient: wp.array[wp.vec3],
    last_update: wp.array[wp.vec3],
    fixed: wp.array[wp.int32],
    block_slot: wp.array[wp.int32],
    block_active: wp.array[wp.int32],
    rms: wp.array[float],
    step_scale: wp.array[wp.vec3],
    out: wp.array2d[wp.mat44],
):
    # Nine soft-clipped features per vertex in three blocks of four channels; the last three channels and the
    # rows of fixed vertices are zero.
    ib = wp.tid()
    if block_active[ib] == 0:
        return
    e = block_slot[ib]
    m0 = wp.mat44(0.0)
    m1 = wp.mat44(0.0)
    m2 = wp.mat44(0.0)
    for r in range(4):
        i = 4 * ib + r
        if fixed[i] == 0:
            g = gradient[i] / rms[e]
            h = last_gradient[i] / rms[e]
            u = wp.cw_div(last_update[i], step_scale[e])
            m0[r] = wp.vec4(_soft_clip(g[0]), _soft_clip(g[1]), _soft_clip(g[2]), _soft_clip(h[0]))
            m1[r] = wp.vec4(_soft_clip(h[1]), _soft_clip(h[2]), _soft_clip(u[0]), _soft_clip(u[1]))
            m2[r] = wp.vec4(_soft_clip(u[2]), 0.0, 0.0, 0.0)
    out[ib, 0] = m0
    out[ib, 1] = m1
    out[ib, 2] = m2


@wp.kernel(enable_backward=False)
def _linear4(
    x: wp.array2d[wp.mat44],
    weight: wp.array2d[wp.mat44],
    bias: wp.array[wp.vec4],
    row_active: wp.array[wp.int32],
    y: wp.array2d[wp.mat44],
):
    # y = x W^T + b for four rows and four outputs.
    ib, ob = wp.tid()
    if row_active[ib] == 0:
        return
    s = _repeat(bias[ob])
    for kb in range(weight.shape[1]):
        s += x[ib, kb] * wp.transpose(weight[ob, kb])
    y[ib, ob] = s


@wp.kernel(enable_backward=False)
def _linear4_silu(
    x: wp.array2d[wp.mat44],
    weight: wp.array2d[wp.mat44],
    bias: wp.array[wp.vec4],
    row_active: wp.array[wp.int32],
    y: wp.array2d[wp.mat44],
    slope: wp.array2d[wp.mat44],
):
    # y = silu(x W^T + b) for four rows and four outputs, and the slope of the SiLU there.
    ib, ob = wp.tid()
    if row_active[ib] == 0:
        return
    s = _repeat(bias[ob])
    for kb in range(weight.shape[1]):
        s += x[ib, kb] * wp.transpose(weight[ob, kb])
    value, derivative = _silu(s)
    y[ib, ob] = value
    slope[ib, ob] = derivative


@wp.kernel(enable_backward=False)
def _linear8(
    x: wp.array2d[wp.mat44],
    weight: wp.array2d[wp.mat44],
    bias: wp.array[wp.vec4],
    block_active: wp.array[wp.int32],
    y: wp.array2d[wp.mat44],
):
    # y = x W^T + b for eight rows and eight outputs.
    rows, pair = wp.tid()
    if block_active[2 * rows] == 0:
        return
    s00, s01, s10, s11 = _product8(x, weight, rows, pair)
    b0 = _repeat(bias[2 * pair])
    b1 = _repeat(bias[2 * pair + 1])
    y[2 * rows, 2 * pair] = s00 + b0
    y[2 * rows, 2 * pair + 1] = s01 + b1
    y[2 * rows + 1, 2 * pair] = s10 + b0
    y[2 * rows + 1, 2 * pair + 1] = s11 + b1


@wp.kernel(enable_backward=False)
def _linear8_residual(
    h: wp.array2d[wp.mat44],
    x: wp.array2d[wp.mat44],
    weight: wp.array2d[wp.mat44],
    bias: wp.array[wp.vec4],
    block_active: wp.array[wp.int32],
    y: wp.array2d[wp.mat44],
):
    # y = h + x W^T + b for eight rows and eight outputs.
    rows, pair = wp.tid()
    if block_active[2 * rows] == 0:
        return
    s00, s01, s10, s11 = _product8(x, weight, rows, pair)
    b0 = _repeat(bias[2 * pair])
    b1 = _repeat(bias[2 * pair + 1])
    y[2 * rows, 2 * pair] = h[2 * rows, 2 * pair] + s00 + b0
    y[2 * rows, 2 * pair + 1] = h[2 * rows, 2 * pair + 1] + s01 + b1
    y[2 * rows + 1, 2 * pair] = h[2 * rows + 1, 2 * pair] + s10 + b0
    y[2 * rows + 1, 2 * pair + 1] = h[2 * rows + 1, 2 * pair + 1] + s11 + b1


@wp.kernel(enable_backward=False)
def _linear8_silu(
    x: wp.array2d[wp.mat44],
    weight: wp.array2d[wp.mat44],
    bias: wp.array[wp.vec4],
    block_active: wp.array[wp.int32],
    y: wp.array2d[wp.mat44],
    slope: wp.array2d[wp.mat44],
):
    # y = silu(x W^T + b) for eight rows and eight outputs, and the slope of the SiLU there.
    rows, pair = wp.tid()
    if block_active[2 * rows] == 0:
        return
    s00, s01, s10, s11 = _product8(x, weight, rows, pair)
    b0 = _repeat(bias[2 * pair])
    b1 = _repeat(bias[2 * pair + 1])
    v00, d00 = _silu(s00 + b0)
    v01, d01 = _silu(s01 + b1)
    v10, d10 = _silu(s10 + b0)
    v11, d11 = _silu(s11 + b1)
    y[2 * rows, 2 * pair] = v00
    y[2 * rows, 2 * pair + 1] = v01
    y[2 * rows + 1, 2 * pair] = v10
    y[2 * rows + 1, 2 * pair + 1] = v11
    slope[2 * rows, 2 * pair] = d00
    slope[2 * rows, 2 * pair + 1] = d01
    slope[2 * rows + 1, 2 * pair] = d10
    slope[2 * rows + 1, 2 * pair + 1] = d11


@wp.kernel(enable_backward=False)
def _linear8_gelu(
    x: wp.array2d[wp.mat44],
    weight: wp.array2d[wp.mat44],
    bias: wp.array[wp.vec4],
    block_active: wp.array[wp.int32],
    y: wp.array2d[wp.mat44],
    slope: wp.array2d[wp.mat44],
):
    # y = gelu(x W^T + b) for eight rows and eight outputs, and the slope of the GELU there.
    rows, pair = wp.tid()
    if block_active[2 * rows] == 0:
        return
    s00, s01, s10, s11 = _product8(x, weight, rows, pair)
    b0 = _repeat(bias[2 * pair])
    b1 = _repeat(bias[2 * pair + 1])
    v00, d00 = _gelu(s00 + b0)
    v01, d01 = _gelu(s01 + b1)
    v10, d10 = _gelu(s10 + b0)
    v11, d11 = _gelu(s11 + b1)
    y[2 * rows, 2 * pair] = v00
    y[2 * rows, 2 * pair + 1] = v01
    y[2 * rows + 1, 2 * pair] = v10
    y[2 * rows + 1, 2 * pair + 1] = v11
    slope[2 * rows, 2 * pair] = d00
    slope[2 * rows, 2 * pair + 1] = d01
    slope[2 * rows + 1, 2 * pair] = d10
    slope[2 * rows + 1, 2 * pair + 1] = d11


@wp.kernel(enable_backward=False)
def _layer_norm_moments(
    x: wp.array2d[wp.mat44], block_active: wp.array[wp.int32], mean: wp.array[wp.vec4], inverse: wp.array[wp.vec4]
):
    # Of each of the four rows of a block row: its mean m and 1 / sqrt(v + epsilon), v being the mean of its
    # squared deviations from m.
    ib = wp.tid()
    if block_active[ib] == 0:
        return
    blocks = x.shape[1]
    ones = wp.vec4(1.0)
    total = wp.vec4(0.0)
    for kb in range(blocks):
        total += x[ib, kb] * ones
    m = total / float(4 * blocks)
    squares = wp.vec4(0.0)
    for kb in range(blocks):
        d = x[ib, kb] - _spread(m)
        squares += wp.cw_mul(d, d) * ones
    variance = squares / float(4 * blocks)
    mean[ib] = m
    inverse[ib] = wp.vec4(
        1.0 / wp.sqrt(variance[0] + LAYER_NORM_EPSILON),
        1.0 / wp.sqrt(variance[1] + LAYER_NORM_EPSILON),
        1.0 / wp.sqrt(variance[2] + LAYER_NORM_EPSILON),
        1.0 / wp.sqrt(variance[3] + LAYER_NORM_EPSILON),
    )


@wp.kernel(enable_backward=False)
def _layer_norm(
    x: wp.array2d[wp.mat44],
    gamma: wp.array[wp.vec4],
    beta: wp.array[wp.vec4],
    mean: wp.array[wp.vec4],
    inverse: wp.array[wp.vec4],
    block_active: wp.array[wp.int32],
    y: wp.array2d[wp.mat44],
):
    # y = gamma (x - m) / sqrt(v + epsilon) + beta
    ib, kb = wp.tid()
    if block_active[ib] == 0:
        return
    n = _scale_rows(x[ib, kb] - _spread(mean[ib]), inverse[ib])
    y[ib, kb] = _scale_columns(n, gamma[kb]) + _repeat(beta[kb])


@wp.kernel(enable_backward=False)
def _layer_norm_rows(
    x: wp.array2d[wp.mat44],
    gamma: wp.array[wp.vec4],
    beta: wp.array[wp.vec4],
    mean: wp.array[wp.vec4],
    inverse: wp.array[wp.vec4],
    block_active: wp.array[wp.int32],
    y: wp.array2d[wp.vec4],
):
    # The same LayerNorm written one row per vertex, which the neighbour mean gathers.
    ib, kb = wp.tid()
    if block_active[ib] == 0:
        return
    n = _scale_rows(x[ib, kb] - _spread(mean[ib]), inverse[ib])
    g = gamma[kb]
    b = beta[kb]
    for r in range(4):
        y[4 * ib + r, kb] = wp.cw_mul(n[r], g) + b


@wp.kernel(enable_backward=False)
def _neighbour_mean(
    x: wp.array2d[wp.vec4],
    sources: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    inverse_degree: wp.array[float],
    block_active: wp.array[wp.int32],
    y: wp.array2d[wp.mat44],
):
    # y_i = sum over the row of i of x_j, divided by the length of the row; zero for a padding vertex.
    ib, kb = wp.tid()
    if block_active[ib] == 0:
        return
    out = wp.mat44(0.0)
    for r in range(4):
        i = 4 * ib + r
        s = wp.vec4(0.0)
        for entry in range(offsets[i], offsets[i + 1]):
            s += x[sources[entry], kb]
        out[r] = s * inverse_degree[i]
    y[ib, kb] = out


@wp.kernel(enable_backward=False)
def _pool_groups(
    x: wp.array2d[wp.mat44],
    first: wp.array[wp.int32],
    size: wp.array[wp.int32],
    active: wp.array[wp.int32],
    sums: wp.array3d[wp.vec4],
):
    # Sum of the rows of one group of vertices of a slot; padding vertices are left out.
    e, j, kb = wp.tid()
    if active[e] == 0:
        return
    begin = first[e] + j * GROUP
    end = wp.min(begin + GROUP, first[e] + size[e])
    s = wp.vec4(0.0)
    for ib in range(begin // 4, (end + 3) // 4):
        m = x[ib, kb]
        for q in range(4):
            if 4 * ib + q < end:
                s += m[q]
    sums[e, j, kb] = s


@wp.kernel(enable_backward=False)
def _pool_mean(
    sums: wp.array3d[wp.vec4],
    size: wp.array[wp.int32],
    active: wp.array[wp.int32],
    y: wp.array2d[wp.mat44],
):
    # Mean of the rows of each slot over all its vertices, fixed ones included; four slots per block row.
    pb, kb = wp.tid()
    out = wp.mat44(0.0)
    for r in range(4):
        e = 4 * pb + r
        if e < size.shape[0]:
            if active[e] != 0:
                s = wp.vec4(0.0)
                for j in range((size[e] + GROUP - 1) // GROUP):
                    s += sums[e, j, kb]
                out[r] = s / float(size[e])
    y[pb, kb] = out


@wp.kernel(enable_backward=False)
def _new_log_scale(
    scale_logits: wp.array2d[wp.mat44],
    log_scale: wp.array[wp.vec3],
    active: wp.array[wp.int32],
    new_log_scale: wp.array[wp.vec3],
):
    # new log scale = max(log scale + 2 tanh(z / 2) - 1, floor)
    e = wp.tid()
    if active[e] == 0:
        return
    z = scale_logits[e // 4, 0][e % 4]
    s = log_scale[e]
    new_log_scale[e] = wp.vec3(
        wp.max(_raised(s[0], z[0]), MIN_LOG_SCALE),
        wp.max(_raised(s[1], z[1]), MIN_LOG_SCALE),
        wp.max(_raised(s[2], z[2]), MIN_LOG_SCALE),
    )


@wp.kernel(enable_backward=False)
def _compose(
    direction_logits: wp.array2d[wp.mat44],
    new_log_scale: wp.array[wp.vec3],
    fixed: wp.array[wp.int32],
    block_slot: wp.array[wp.int32],
    block_active: wp.array[wp.int32],
    direction: wp.array[wp.vec3],
    update: wp.array[wp.vec3],
):
    # direction = tanh(logits); update = exp(new log scale) * direction, zero on fixed rows.
    ib = wp.tid()
    if block_active[ib] == 0:
        return
    s = new_log_scale[block_slot[ib]]
    scale = wp.vec3(wp.exp(s[0]), wp.exp(s[1]), wp.exp(s[2]))
    logits = direction_logits[ib, 0]
    for r in range(4):
        i = 4 * ib + r
        d = wp.vec3(wp.tanh(logits[r, 0]), wp.tanh(logits[r, 1]), wp.tanh(logits[r, 2]))
        direction[i] = d
        if fixed[i] != 0:
            update[i] = wp.vec3(0.0)
        else:
            update[i] = wp.cw_mul(scale, d)


# ---------------------------------------------------------------------------------------------------------------
# Backward pass


@wp.kernel(enable_backward=False)
def _head_groups(
    upstream: wp.array[wp.vec3],
    direction: wp.array[wp.vec3],
    fixed: wp.array[wp.int32],
    first: wp.array[wp.int32],
    size: wp.array[wp.int32],
    active: wp.array[wp.int32],
    new_log_scale: wp.array[wp.vec3],
    sums: wp.array2d[wp.vec4d],
):
    # Over the free vertices of one group of a slot: the sum of the squares of a = exp(new log scale) * upstream,
    # the gradient that reaches the direction, and the three sums of a * direction = upstream * update, the
    # gradient that reaches the new log scale because d update / d new log scale = update.
    e, j = wp.tid()
    if active[e] == 0:
        return
    s = new_log_scale[e]
    scale = wp.vec3(wp.exp(s[0]), wp.exp(s[1]), wp.exp(s[2]))
    begin = first[e] + j * GROUP
    end = wp.min(begin + GROUP, first[e] + size[e])
    squares = wp.float64(0.0)
    sx = wp.float64(0.0)
    sy = wp.float64(0.0)
    sz = wp.float64(0.0)
    for i in range(begin, end):
        if fixed[i] == 0:
            a = wp.cw_mul(upstream[i], scale)
            squares += wp.float64(a[0]) * wp.float64(a[0])
            squares += wp.float64(a[1]) * wp.float64(a[1])
            squares += wp.float64(a[2]) * wp.float64(a[2])
            t = wp.cw_mul(a, direction[i])
            sx += wp.float64(t[0])
            sy += wp.float64(t[1])
            sz += wp.float64(t[2])
    sums[e, j] = wp.vec4d(squares, sx, sy, sz)


@wp.kernel(enable_backward=False)
def _head_gradients(
    sums: wp.array2d[wp.vec4d],
    size: wp.array[wp.int32],
    active: wp.array[wp.int32],
    log_scale: wp.array[wp.vec3],
    new_log_scale: wp.array[wp.vec3],
    scale_logits: wp.array2d[wp.mat44],
    factor: wp.array[wp.vec3],
    logit_gradient: wp.array[wp.vec4],
):
    # Per slot: the factor on the upstream gradient that gives the gradient at the direction unit length, and
    # the gradient of the scale logits.
    e = wp.tid()
    if active[e] == 0:
        logit_gradient[e] = wp.vec4(0.0)
        return
    total = wp.vec4d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    for j in range((size[e] + GROUP - 1) // GROUP):
        total += sums[e, j]
    norm = float(wp.sqrt(total[0]))
    if norm <= 0.0:
        norm = 1.0
    s = new_log_scale[e]
    factor[e] = wp.vec3(wp.exp(s[0]) / norm, wp.exp(s[1]) / norm, wp.exp(s[2]) / norm)

    # The floor passes the gradient of an axis whose raised scale lies at or above it.
    z = scale_logits[e // 4, 0][e % 4]
    old = log_scale[e]
    g = wp.vec3(float(total[1]), float(total[2]), float(total[3]))
    for c in range(3):
        if _raised(old[c], z[c]) < MIN_LOG_SCALE:
            g[c] = 0.0
    # Unit length over the three axes; the largest entry is divided out first so that the squares stay in range.
    top = wp.max(wp.abs(g[0]), wp.max(wp.abs(g[1]), wp.abs(g[2])))
    if top > 0.0:
        g = g / top
    length = wp.length(g)
    if length > 0.0:
        g = g / length
    # d (2 tanh(z / 2) - 1) / dz = 1 - tanh(z / 2)^2
    t0 = wp.tanh(0.5 * z[0])
    t1 = wp.tanh(0.5 * z[1])
    t2 = wp.tanh(0.5 * z[2])
    logit_gradient[e] = wp.vec4(g[0] * (1.0 - t0 * t0), g[1] * (1.0 - t1 * t1), g[2] * (1.0 - t2 * t2), 0.0)


@wp.kernel(enable_backward=False)
def _pack_rows(rows: wp.array[wp.vec4], out: wp.array2d[wp.mat44]):
    # One row per slot into block rows of four slots.
    pb = wp.tid()
    m = wp.mat44(0.0)
    for r in range(4):
        e = 4 * pb + r
        if e < rows.shape[0]:
            m[r] = rows[e]
    out[pb, 0] = m


@wp.kernel(enable_backward=False)
def _direction_gradient(
    upstream: wp.array[wp.vec3],
    direction: wp.array[wp.vec3],
    fixed: wp.array[wp.int32],
    block_slot: wp.array[wp.int32],
    block_active: wp.array[wp.int32],
    factor: wp.array[wp.vec3],
    out: wp.array2d[wp.mat44],
):
    # Gradient of the direction logits: the normalised gradient at the direction through d tanh = 1 - tanh^2.
    ib = wp.tid()
    if block_active[ib] == 0:
        return
    f = factor[block_slot[ib]]
    m = wp.mat44(0.0)
    for r in range(4):
        i = 4 * ib + r
        if fixed[i] == 0:
            d = direction[i]
            a = wp.cw_mul(upstream[i], f)
            m[r] = wp.vec4(a[0] * (1.0 - d[0] * d[0]), a[1] * (1.0 - d[1] * d[1]), a[2] * (1.0 - d[2] * d[2]), 0.0)
    out[ib, 0] = m


@wp.kernel(enable_backward=False)
def _weight_partial4(
    g: wp.array2d[wp.mat44],
    x: wp.array2d[wp.mat44],
    row_active: wp.array[wp.int32],
    partial: wp.array3d[wp.mat44],
):
    # Sum of g^T x over one chunk of block rows, for four outputs and four inputs.
    c, ob, kb = wp.tid()
    s = wp.mat44(0.0)
    for ib in range(c * CHUNK, wp.min((c + 1) * CHUNK, g.shape[0])):
        if row_active[ib] != 0:
            s += wp.transpose(g[ib, ob]) * x[ib, kb]
    partial[ob, kb, c] = s


@wp.kernel(enable_backward=False)
def _weight_partial8(
    g: wp.array2d[wp.mat44],
    x: wp.array2d[wp.mat44],
    row_active: wp.array[wp.int32],
    partial: wp.array3d[wp.mat44],
):
    # Sum of g^T x over one chunk of block rows, for eight outputs and eight inputs.
    c, op, kp = wp.tid()
    s00 = wp.mat44(0.0)
    s01 = wp.mat44(0.0)
    s10 = wp.mat44(0.0)
    s11 = wp.mat44(0.0)
    for ib in range(c * CHUNK, wp.min((c + 1) * CHUNK, g.shape[0])):
        if row_active[ib] != 0:
            g0 = wp.transpose(g[ib, 2 * op])
            g1 = wp.transpose(g[ib, 2 * op + 1])
            x0 = x[ib, 2 * kp]
            x1 = x[ib, 2 * kp + 1]
            s00 += g0 * x0
            s01 += g0 * x1
            s10 += g1 * x0
            s11 += g1 * x1
    partial[2 * op, 2 * kp, c] = s00
    partial[2 * op, 2 * kp + 1, c] = s01
    partial[2 * op + 1, 2 * kp, c] = s10
    partial[2 * op + 1, 2 * kp + 1, c] = s11


@wp.kernel(enable_backward=False)
def _bias_partial(g: wp.array2d[wp.mat44], row_active: wp.array[wp.int32], partial: wp.array2d[wp.vec4]):
    # Sum of the rows of g over one chunk of block rows.
    c, ob = wp.tid()
    s = wp.vec4(0.0)
    ones = wp.vec4(1.0)
    for ib in range(c * CHUNK, wp.min((c + 1) * CHUNK, g.shape[0])):
        if row_active[ib] != 0:
            s += ones * g[ib, ob]
    partial[ob, c] = s


@wp.kernel(enable_backward=False)
def _reduce_blocks(partial: wp.array3d[wp.mat44], chunks: int, out: wp.array2d[wp.mat44]):
    ob, kb = wp.tid()
    s = wp.mat44(0.0)
    for c in range(chunks):
        s += partial[ob, kb, c]
    out[ob, kb] = s


@wp.kernel(enable_backward=False)
def _reduce_vectors(partial: wp.array2d[wp.vec4], chunks: int, out: wp.array[wp.vec4]):
    ob = wp.tid()
    s = wp.vec4(0.0)
    for c in range(chunks):
        s += partial[ob, c]
    out[ob] = s


@wp.kernel(enable_backward=False)
def _input_gradient4(
    g: wp.array2d[wp.mat44], weight: wp.array2d[wp.mat44], row_active: wp.array[wp.int32], dx: wp.array2d[wp.mat44]
):
    # dx = g W for four rows and four inputs.
    ib, kb = wp.tid()
    if row_active[ib] == 0:
        return
    s = wp.mat44(0.0)
    for ob in range(weight.shape[0]):
        s += g[ib, ob] * weight[ob, kb]
    dx[ib, kb] = s


@wp.kernel(enable_backward=False)
def _input_gradient4_slope(
    g: wp.array2d[wp.mat44],
    weight: wp.array2d[wp.mat44],
    slope: wp.array2d[wp.mat44],
    row_active: wp.array[wp.int32],
    dx: wp.array2d[wp.mat44],
):
    # dx = (g W) * slope: through the activation that produced the input of the layer.
    ib, kb = wp.tid()
    if row_active[ib] == 0:
        return
    s = wp.mat44(0.0)
    for ob in range(weight.shape[0]):
        s += g[ib, ob] * weight[ob, kb]
    dx[ib, kb] = wp.cw_mul(s, slope[ib, kb])


@wp.kernel(enable_backward=False)
def _input_gradient8(
    g: wp.array2d[wp.mat44], weight: wp.array2d[wp.mat44], block_active: wp.array[wp.int32], dx: wp.array2d[wp.mat44]
):
    # dx = g W for eight rows and eight inputs.
    rows, pair = wp.tid()
    if block_active[2 * rows] == 0:
        return
    s00, s01, s10, s11 = _transposed_product8(g, weight, rows, pair)
    dx[2 * rows, 2 * pair] = s00
    dx[2 * rows, 2 * pair + 1] = s01
    dx[2 * rows + 1, 2 * pair] = s10
    dx[2 * rows + 1, 2 * pair + 1] = s11


@wp.kernel(enable_backward=False)
def _input_gradient8_slope(
    g: wp.array2d[wp.mat44],
    weight: wp.array2d[wp.mat44],
    slope: wp.array2d[wp.mat44],
    block_active: wp.array[wp.int32],
    dx: wp.array2d[wp.mat44],
):
    # dx = (g W) * slope: through the activation that produced the input of the layer.
    rows, pair = wp.tid()
    if block_active[2 * rows] == 0:
        return
    s00, s01, s10, s11 = _transposed_product8(g, weight, rows, pair)
    dx[2 * rows, 2 * pair] = wp.cw_mul(s00, slope[2 * rows, 2 * pair])
    dx[2 * rows, 2 * pair + 1] = wp.cw_mul(s01, slope[2 * rows, 2 * pair + 1])
    dx[2 * rows + 1, 2 * pair] = wp.cw_mul(s10, slope[2 * rows + 1, 2 * pair])
    dx[2 * rows + 1, 2 * pair + 1] = wp.cw_mul(s11, slope[2 * rows + 1, 2 * pair + 1])


@wp.kernel(enable_backward=False)
def _input_gradient8_rows(
    g: wp.array2d[wp.mat44],
    weight: wp.array2d[wp.mat44],
    inverse_degree: wp.array[float],
    block_active: wp.array[wp.int32],
    dx: wp.array2d[wp.vec4],
):
    # dx = (g W) / degree, one row per vertex: what the adjoint of the neighbour mean gathers.
    rows, pair = wp.tid()
    if block_active[2 * rows] == 0:
        return
    s00, s01, s10, s11 = _transposed_product8(g, weight, rows, pair)
    for r in range(4):
        i = 8 * rows + r
        dx[i, 2 * pair] = s00[r] * inverse_degree[i]
        dx[i, 2 * pair + 1] = s01[r] * inverse_degree[i]
        dx[i + 4, 2 * pair] = s10[r] * inverse_degree[i + 4]
        dx[i + 4, 2 * pair + 1] = s11[r] * inverse_degree[i + 4]


@wp.kernel(enable_backward=False)
def _neighbour_mean_adjoint(
    g: wp.array2d[wp.vec4],
    sources: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    block_active: wp.array[wp.int32],
    out: wp.array2d[wp.mat44],
):
    # out_i = sum over the row of i of g_j, with g already divided by the degree of its own vertex.
    ib, kb = wp.tid()
    if block_active[ib] == 0:
        return
    m = wp.mat44(0.0)
    for r in range(4):
        i = 4 * ib + r
        s = wp.vec4(0.0)
        for entry in range(offsets[i], offsets[i + 1]):
            s += g[sources[entry], kb]
        m[r] = s
    out[ib, kb] = m


@wp.kernel(enable_backward=False)
def _add_pool_gradient(
    pooled_gradient: wp.array2d[wp.mat44],
    first: wp.array[wp.int32],
    size: wp.array[wp.int32],
    block_slot: wp.array[wp.int32],
    block_active: wp.array[wp.int32],
    g: wp.array2d[wp.mat44],
):
    # Adjoint of the mean over the vertices of a slot: every vertex of the slot receives the gradient of the mean
    # divided by the number of vertices.
    ib, kb = wp.tid()
    if block_active[ib] == 0:
        return
    e = block_slot[ib]
    term = pooled_gradient[e // 4, kb][e % 4] / float(size[e])
    end = first[e] + size[e]
    m = g[ib, kb]
    for r in range(4):
        if 4 * ib + r < end:
            m[r] = m[r] + term
    g[ib, kb] = m


@wp.kernel(enable_backward=False)
def _layer_norm_adjoint_means(
    gy: wp.array2d[wp.mat44],
    x: wp.array2d[wp.mat44],
    gamma: wp.array[wp.vec4],
    mean: wp.array[wp.vec4],
    inverse: wp.array[wp.vec4],
    block_active: wp.array[wp.int32],
    mean_a: wp.array[wp.vec4],
    mean_b: wp.array[wp.vec4],
):
    # Per row, with q = gy * gamma and the normalised input n: the mean of q and the mean of q * n.
    ib = wp.tid()
    if block_active[ib] == 0:
        return
    blocks = x.shape[1]
    m = mean[ib]
    inv = inverse[ib]
    ones = wp.vec4(1.0)
    a = wp.vec4(0.0)
    b = wp.vec4(0.0)
    for kb in range(blocks):
        n = _scale_rows(x[ib, kb] - _spread(m), inv)
        q = _scale_columns(gy[ib, kb], gamma[kb])
        a += q * ones
        b += wp.cw_mul(q, n) * ones
    mean_a[ib] = a / float(4 * blocks)
    mean_b[ib] = b / float(4 * blocks)


@wp.kernel(enable_backward=False)
def _layer_norm_adjoint(
    gy: wp.array2d[wp.mat44],
    x: wp.array2d[wp.mat44],
    gamma: wp.array[wp.vec4],
    mean: wp.array[wp.vec4],
    inverse: wp.array[wp.vec4],
    mean_a: wp.array[wp.vec4],
    mean_b: wp.array[wp.vec4],
    residual: wp.array2d[wp.mat44],
    has_residual: int,
    block_active: wp.array[wp.int32],
    dx: wp.array2d[wp.mat44],
):
    # dx = (q - mean(q) - n mean(q n)) / sqrt(v + epsilon), plus the gradient that reaches the input of the
    # LayerNorm directly along a residual connection.
    ib, kb = wp.tid()
    if block_active[ib] == 0:
        return
    inv = inverse[ib]
    n = _scale_rows(x[ib, kb] - _spread(mean[ib]), inv)
    q = _scale_columns(gy[ib, kb], gamma[kb])
    d = _scale_rows(q - _spread(mean_a[ib]) - _scale_rows(n, mean_b[ib]), inv)
    if has_residual != 0:
        d += residual[ib, kb]
    dx[ib, kb] = d


@wp.kernel(enable_backward=False)
def _layer_norm_partial(
    gy: wp.array2d[wp.mat44],
    x: wp.array2d[wp.mat44],
    mean: wp.array[wp.vec4],
    inverse: wp.array[wp.vec4],
    block_active: wp.array[wp.int32],
    gamma_partial: wp.array2d[wp.vec4],
    beta_partial: wp.array2d[wp.vec4],
):
    # d gamma = sum over the rows of gy * n and d beta = sum over the rows of gy, over one chunk of block rows.
    c, kb = wp.tid()
    ones = wp.vec4(1.0)
    sg = wp.vec4(0.0)
    sb = wp.vec4(0.0)
    for ib in range(c * CHUNK, wp.min((c + 1) * CHUNK, gy.shape[0])):
        if block_active[ib] != 0:
            g = gy[ib, kb]
            n = _scale_rows(x[ib, kb] - _spread(mean[ib]), inverse[ib])
            sg += ones * wp.cw_mul(g, n)
            sb += ones * g
    gamma_partial[kb, c] = sg
    beta_partial[kb, c] = sb


class _GraphBlock(NamedTuple):
    """Activations of one graph block that the backward pass reads; hidden arrays of the pool."""

    mean: wp.array
    """Neighbour mean of the first LayerNorm of the block's input: the input of the projection."""
    projected: wp.array
    """The block's input plus the projection."""
    normed: wp.array
    """Second LayerNorm of ``projected``: the input of the perceptron."""
    wide: wp.array
    """GELU of the first layer of the perceptron, four times the width."""
    wide_slope: wp.array
    """Slope of that GELU."""
    output: wp.array
    """``projected`` plus the second layer of the perceptron: the input of the next block."""


def bundled_size(weights: NetworkWeights) -> tuple[int, int]:
    """Width and depth of ``weights`` of the bundled family, the networks this module trains; ``ValueError`` for others."""
    width = len(weights.arrays.get("input_encoder.0.bias", ()))
    depth = sum(name.endswith(".projection.bias") for name in weights.arrays)
    family = bundled(width, depth) if width and depth else None
    if family is None or (family.stages, family.units) != (weights.declaration.stages, weights.declaration.units):
        raise ValueError("The training network holds the bundled family; the weights given declare another network.")
    return width, depth


class TrainingNetwork:
    """The optimizer network on a pool of slots, with forward and backward pass; any depth, widths of 8, 16, 24, ...

    A slot holds one mesh. ``forward`` and ``backward`` act on the slots whose ``active`` flag is set and leave the
    arrays of the others as they are. All arrays of pool vertices given to the two methods have ``vertex_count``
    rows, of which ``rows(slot)`` are the vertices of a slot; the rows between two slots are padding.

    Args:
        weights: Parameters the network starts with; its width must be a multiple of eight.
        meshes: Per slot the undirected edges of its mesh, integers of shape (M, 2), and its number of vertices;
            the neighbours of a vertex are those of :class:`MeshNeighbours`. Slots given the same edge array
            share the work of building them.
        device: Warp device of every buffer.

    Attributes:
        device: Warp device.
        width: Width of the network.
        depth: Number of graph blocks.
        layout: Position of the parameters in ``parameters`` and of their gradients in ``gradients``.
        slot_count: Number of slots P.
        slot_first: First pool vertex of each slot, a multiple of eight, NumPy int32 of shape (P,).
        slot_size: Number of vertices of each slot, NumPy int32 of shape (P,).
        vertex_count: Number of pool vertices N with the padding, a multiple of eight.
        active: 1 for the slots of the batch and 0 for the others, int32 of shape (P,); all 1 at first.
        update: Proposed update [m] of the last ``forward``, ``wp.vec3`` of shape (N,); zero on fixed rows.
        new_log_scale: New logarithm of the step scale [m] of the last ``forward``, ``wp.vec3`` of shape (P,).
        parameters: Every parameter in one FP32 device buffer of shape (layout.size,).
        gradients: The parameter gradients of the last ``backward`` in a buffer of the same layout, summed over
            the active slots.
    """

    def __init__(self, weights: NetworkWeights, meshes: Sequence[tuple[np.ndarray, int]], *, device):
        self.device = device = wp.get_device(device)
        self.width, self.depth = width, depth = bundled_size(weights)
        self.layout = layout = ParameterLayout(width, depth)
        if len(meshes) == 0:
            raise ValueError("The training network needs at least one slot.")

        neighbours = {}
        for edges, count in meshes:
            if id(edges) not in neighbours:
                neighbours[id(edges)] = MeshNeighbours.from_edges(edges, count)
        sizes = np.array([count for _, count in meshes], dtype=np.int32)
        padded = 8 * ((sizes + 7) // 8)
        self.slot_count = slots = len(meshes)
        self.slot_size = sizes
        self.slot_first = np.concatenate(([0], np.cumsum(padded)[:-1])).astype(np.int32)
        self.vertex_count = vertices = int(padded.sum())
        self._block_rows = blocks = vertices // 4
        self._slot_blocks = slot_blocks = _blocks_of(slots)

        sources = []
        offsets = np.zeros(vertices + 1, dtype=np.int32)
        inverse_degree = np.zeros(vertices, dtype=np.float32)
        entries = 0
        for slot, (edges, count) in enumerate(meshes):
            mesh = neighbours[id(edges)]
            mesh_sources, mesh_offsets = mesh.sources, mesh.offsets
            first = self.slot_first[slot]
            sources.append(mesh_sources + first)
            offsets[first + 1 : first + count + 1] = entries + mesh_offsets[1:]
            # A padding vertex keeps an empty row.
            offsets[first + count + 1 : first + padded[slot] + 1] = entries + mesh_offsets[-1]
            inverse_degree[first : first + count] = 1.0 / mesh.degree
            entries += len(mesh_sources)

        def array(values, dtype):
            return wp.array(values, dtype=dtype, device=device)

        def zeros(shape, dtype):
            return wp.zeros(shape, dtype=dtype, device=device)

        def hidden(rows, columns):
            return zeros((rows, columns), wp.mat44)

        self._sources = array(np.concatenate(sources), wp.int32)
        self._offsets = array(offsets, wp.int32)
        self._inverse_degree = array(inverse_degree, wp.float32)
        self._first = array(self.slot_first, wp.int32)
        self._size = array(sizes, wp.int32)
        self._block_slot = array(np.repeat(np.arange(slots), padded // 4), wp.int32)
        self.active = array(np.ones(slots, dtype=np.int32), wp.int32)
        self._block_active = zeros(blocks, wp.int32)
        # The rows of the scale head hold four slots each; an inactive slot has a zero row there.
        self._slot_rows_active = array(np.ones(slot_blocks, dtype=np.int32), wp.int32)

        self.parameters = zeros(layout.size, wp.float32)
        self.gradients = zeros(layout.size, wp.float32)
        self._weights = layout.views(self.parameters)
        self._weight_gradients = layout.views(self.gradients)
        self.set_weights(weights)

        wb = width // 4
        feature_blocks = _blocks_of(FEATURE_COUNT)
        self._rms = zeros(slots, float)
        self._step_scale = zeros(slots, wp.vec3)
        self._features = hidden(blocks, feature_blocks)
        self._encoder_hidden, self._encoder_slope = hidden(blocks, wb), hidden(blocks, wb)
        self._encoded = hidden(blocks, wb)
        self._normed_rows = zeros((vertices, wb), wp.vec4)
        self._graph_blocks = [
            _GraphBlock(
                mean=hidden(blocks, wb),
                projected=hidden(blocks, wb),
                normed=hidden(blocks, wb),
                wide=hidden(blocks, 4 * wb),
                wide_slope=hidden(blocks, 4 * wb),
                output=hidden(blocks, wb),
            )
            for _ in range(self.depth)
        ]
        self._output = hidden(blocks, wb)
        self._direction_hidden, self._direction_slope = hidden(blocks, wb), hidden(blocks, wb)
        self._direction_logits = hidden(blocks, 1)
        self._pooled = hidden(slot_blocks, wb)
        self._scale_hidden, self._scale_slope = hidden(slot_blocks, wb), hidden(slot_blocks, wb)
        self._scale_logits = hidden(slot_blocks, 1)
        # Mean and inverse deviation of every LayerNorm, per vertex.
        self._moments = {
            name.removesuffix(".weight"): (zeros(blocks, wp.vec4), zeros(blocks, wp.vec4))
            for name in layout.shapes
            if "norm" in name and name.endswith(".weight")
        }
        self._direction = zeros(vertices, wp.vec3)
        self.update = zeros(vertices, wp.vec3)
        self.new_log_scale = zeros(slots, wp.vec3)

        # Backward buffers: three of the hidden width that take turns, one of the wide layer, small ones.
        self._g_a, self._g_b, self._g_c = hidden(blocks, wb), hidden(blocks, wb), hidden(blocks, wb)
        self._g_wide = hidden(blocks, 4 * wb)
        self._g_rows = zeros((vertices, wb), wp.vec4)
        self._g_direction_logits = hidden(blocks, 1)
        self._g_scale_logits = hidden(slot_blocks, 1)
        self._g_scale_hidden, self._g_pooled = hidden(slot_blocks, wb), hidden(slot_blocks, wb)
        self._factor = zeros(slots, wp.vec3)
        self._logit_gradient = zeros(slots, wp.vec4)
        self._chunks = chunks = (blocks + CHUNK - 1) // CHUNK
        # One buffer for the partial sums of every weight, seen as (4 wb, wb) and as (wb, 4 wb) blocks per chunk.
        self._partial = zeros((4 * wb, wb, chunks), wp.mat44)
        self._partial_wide = self._partial.reshape((wb, 4 * wb, chunks))
        self._partial_bias = zeros((4 * wb, chunks), wp.vec4)
        self._partial_gamma = zeros((wb, chunks), wp.vec4)
        self._partial_beta = zeros((wb, chunks), wp.vec4)
        self._mean_a = zeros(blocks, wp.vec4)
        self._mean_b = zeros(blocks, wp.vec4)
        self._groups = groups = (int(sizes.max()) + GROUP - 1) // GROUP
        self._gradient_sums = zeros((slots, groups), wp.vec2d)
        self._head_sums = zeros((slots, groups), wp.vec4d)
        self._pool_sums = zeros((slots, groups, wb), wp.vec4)

    def rows(self, slot: int) -> slice:
        """Rows of the vertices of ``slot`` in the arrays of pool vertices."""
        first = int(self.slot_first[slot])
        return slice(first, first + int(self.slot_size[slot]))

    def set_weights(self, weights: NetworkWeights) -> None:
        """Replace every parameter by those of ``weights``, which must have the width and depth of the network."""
        width, depth = bundled_size(weights)
        if (width, depth) != (self.width, self.depth):
            raise ValueError(
                f"The network has width {self.width} and depth {self.depth}; the weights given have "
                f"{width} and {depth}."
            )
        self.parameters.assign(self.layout.buffer(weights.arrays))

    def weights(self) -> NetworkWeights:
        """Return a copy of the parameters on the host."""
        return NetworkWeights(bundled(self.width, self.depth), self.layout.arrays(self.parameters.numpy()))

    def parameter_gradients(self) -> dict[str, np.ndarray]:
        """Return the parameter gradients of the last ``backward`` by name, FP32 arrays of the parameter shapes."""
        return self.layout.arrays(self.gradients.numpy())

    def _launch(self, kernel, dim, inputs, outputs) -> None:
        wp.launch(kernel, dim, inputs, outputs, device=self.device)

    def _layer(self, name: str) -> tuple[wp.array, wp.array]:
        return self._weights[f"{name}.weight"], self._weights[f"{name}.bias"]

    def _norm(self, name: str, kernel, x: wp.array, y: wp.array) -> None:
        """LayerNorm ``name`` of ``x`` into ``y``; ``kernel`` writes blocks or single rows."""
        moments = self._moments[name]
        flags = self._block_active
        self._launch(_layer_norm_moments, self._block_rows, [x, flags], [*moments])
        self._launch(kernel, (self._block_rows, self.width // 4), [x, *self._layer(name), *moments, flags], [y])

    def forward(
        self,
        gradient: wp.array[wp.vec3],
        last_gradient: wp.array[wp.vec3],
        last_update: wp.array[wp.vec3],
        log_scale: wp.array[wp.vec3],
        fixed: wp.array[wp.int32],
    ) -> None:
        """Write ``update`` and ``new_log_scale`` of the active slots.

        Args:
            gradient: Gradient of the incremental potential at the current iterate [N], shape (N,).
            last_gradient: Gradient at the iterate before [N], shape (N,); zero in the first iteration.
            last_update: Update of the iteration before [m], shape (N,); zero in the first iteration.
            log_scale: Logarithm of the step scale [m] per slot and axis, shape (P,).
            fixed: Nonzero for a vertex that is held and for every padding vertex, shape (N,). The three vectors
                of such a vertex are not read.
        """
        slots, blocks, slot_blocks, wb = self.slot_count, self._block_rows, self._slot_blocks, self.width // 4
        half, pairs = blocks // 2, wb // 2
        launch, layer = self._launch, self._layer
        flags, slot_flags = self._block_active, self._slot_rows_active
        first, size, active = self._first, self._size, self.active

        launch(_flag_blocks, blocks, [self._block_slot, active], [flags])
        launch(_gradient_groups, (slots, self._groups), [gradient, fixed, first, size, active], [self._gradient_sums])
        launch(_feature_scales, slots, [self._gradient_sums, size, active, log_scale], [self._rms, self._step_scale])
        launch(
            _features,
            blocks,
            [gradient, last_gradient, last_update, fixed, self._block_slot, flags, self._rms, self._step_scale],
            [self._features],
        )
        launch(
            _linear8_silu,
            (half, pairs),
            [self._features, *layer("input_encoder.0"), flags],
            [self._encoder_hidden, self._encoder_slope],
        )
        launch(_linear8, (half, pairs), [self._encoder_hidden, *layer("input_encoder.2"), flags], [self._encoded])

        hidden = self._encoded
        for index, block in enumerate(self._graph_blocks):
            prefix = f"blocks.{index}"
            self._norm(f"{prefix}.norm1", _layer_norm_rows, hidden, self._normed_rows)
            launch(
                _neighbour_mean,
                (blocks, wb),
                [self._normed_rows, self._sources, self._offsets, self._inverse_degree, flags],
                [block.mean],
            )
            launch(
                _linear8_residual,
                (half, pairs),
                [hidden, block.mean, *layer(f"{prefix}.projection"), flags],
                [block.projected],
            )
            self._norm(f"{prefix}.norm2", _layer_norm, block.projected, block.normed)
            launch(
                _linear8_gelu,
                (half, 4 * pairs),
                [block.normed, *layer(f"{prefix}.mlp.0"), flags],
                [block.wide, block.wide_slope],
            )
            launch(
                _linear8_residual,
                (half, pairs),
                [block.projected, block.wide, *layer(f"{prefix}.mlp.2"), flags],
                [block.output],
            )
            hidden = block.output
        self._norm("output_norm", _layer_norm, hidden, self._output)

        launch(
            _linear8_silu,
            (half, pairs),
            [self._output, *layer("direction_head.0"), flags],
            [self._direction_hidden, self._direction_slope],
        )
        launch(
            _linear4, (blocks, 1), [self._direction_hidden, *layer("direction_head.2"), flags], [self._direction_logits]
        )
        launch(_pool_groups, (slots, self._groups, wb), [self._output, first, size, active], [self._pool_sums])
        launch(_pool_mean, (slot_blocks, wb), [self._pool_sums, size, active], [self._pooled])
        launch(
            _linear4_silu,
            (slot_blocks, wb),
            [self._pooled, *layer("scale_head.0"), slot_flags],
            [self._scale_hidden, self._scale_slope],
        )
        launch(
            _linear4, (slot_blocks, 1), [self._scale_hidden, *layer("scale_head.2"), slot_flags], [self._scale_logits]
        )
        launch(_new_log_scale, slots, [self._scale_logits, log_scale, active], [self.new_log_scale])
        launch(
            _compose,
            blocks,
            [self._direction_logits, self.new_log_scale, fixed, self._block_slot, flags],
            [self._direction, self.update],
        )

    def _linear_gradients(self, name: str, g: wp.array, x: wp.array, row_active: wp.array) -> None:
        """Gradients of weight and bias of the linear layer ``name`` from its input ``x`` and the gradient ``g``
        of its output: ``dW = g^T x`` and ``db`` the sum of the rows of ``g``."""
        launch, gradients = self._launch, self._weight_gradients
        rows = g.shape[0]
        chunks = (rows + CHUNK - 1) // CHUNK
        ob, kb = self.layout.block_shape(f"{name}.weight")
        partial = self._partial_wide if kb > self.width // 4 else self._partial
        if ob % 2 == 0 and kb % 2 == 0:
            launch(_weight_partial8, (chunks, ob // 2, kb // 2), [g, x, row_active], [partial])
        else:
            launch(_weight_partial4, (chunks, ob, kb), [g, x, row_active], [partial])
        launch(_reduce_blocks, (ob, kb), [partial, chunks], [gradients[f"{name}.weight"]])
        launch(_bias_partial, (chunks, ob), [g, row_active], [self._partial_bias])
        launch(_reduce_vectors, ob, [self._partial_bias, chunks], [gradients[f"{name}.bias"]])

    def _norm_gradients(self, name: str, gy: wp.array, x: wp.array, residual: wp.array | None, dx: wp.array) -> None:
        """Backward pass of the LayerNorm ``name`` with input ``x`` and the gradient ``gy`` of its output: the
        gradients of its gain and offset, and into ``dx`` the gradient of ``x``, to which ``residual`` is added."""
        launch, gradients = self._launch, self._weight_gradients
        blocks, wb, chunks, flags = self._block_rows, self.width // 4, self._chunks, self._block_active
        mean, inverse = self._moments[name]
        gamma = self._weights[f"{name}.weight"]
        launch(
            _layer_norm_partial,
            (chunks, wb),
            [gy, x, mean, inverse, flags],
            [self._partial_gamma, self._partial_beta],
        )
        launch(_reduce_vectors, wb, [self._partial_gamma, chunks], [gradients[f"{name}.weight"]])
        launch(_reduce_vectors, wb, [self._partial_beta, chunks], [gradients[f"{name}.bias"]])
        launch(_layer_norm_adjoint_means, blocks, [gy, x, gamma, mean, inverse, flags], [self._mean_a, self._mean_b])
        # Without a residual the kernel reads no entry of the array it is handed in its place.
        launch(
            _layer_norm_adjoint,
            (blocks, wb),
            [
                gy,
                x,
                gamma,
                mean,
                inverse,
                self._mean_a,
                self._mean_b,
                gy if residual is None else residual,
                0 if residual is None else 1,
                flags,
            ],
            [dx],
        )

    def backward(
        self, update_gradient: wp.array[wp.vec3], log_scale: wp.array[wp.vec3], fixed: wp.array[wp.int32]
    ) -> None:
        """Write to ``gradients`` the parameter gradients of a loss, summed over the active slots.

        The pass belongs to the last ``forward``, whose activations it reads, and follows the rules of the module
        docstring: the gradient of each slot is normalised where it reaches the direction and where it reaches
        the increment of the step scale.

        Args:
            update_gradient: Gradient of the loss with respect to ``update`` [J/m for a potential], shape (N,).
            log_scale: The array given to ``forward``.
            fixed: The array given to ``forward``.
        """
        slots, blocks, slot_blocks, wb = self.slot_count, self._block_rows, self._slot_blocks, self.width // 4
        half, pairs = blocks // 2, wb // 2
        launch, weights = self._launch, self._weights
        flags, slot_flags = self._block_active, self._slot_rows_active
        first, size, active = self._first, self._size, self.active
        g_a, g_b, g_c = self._g_a, self._g_b, self._g_c

        launch(
            _head_groups,
            (slots, self._groups),
            [update_gradient, self._direction, fixed, first, size, active, self.new_log_scale],
            [self._head_sums],
        )
        launch(
            _head_gradients,
            slots,
            [self._head_sums, size, active, log_scale, self.new_log_scale, self._scale_logits],
            [self._factor, self._logit_gradient],
        )

        # Scale head, down to the gradient of the pooled features.
        launch(_pack_rows, slot_blocks, [self._logit_gradient], [self._g_scale_logits])
        self._linear_gradients("scale_head.2", self._g_scale_logits, self._scale_hidden, slot_flags)
        launch(
            _input_gradient4_slope,
            (slot_blocks, wb),
            [self._g_scale_logits, weights["scale_head.2.weight"], self._scale_slope, slot_flags],
            [self._g_scale_hidden],
        )
        self._linear_gradients("scale_head.0", self._g_scale_hidden, self._pooled, slot_flags)
        launch(
            _input_gradient4,
            (slot_blocks, wb),
            [self._g_scale_hidden, weights["scale_head.0.weight"], slot_flags],
            [self._g_pooled],
        )

        # Direction head; g_b becomes the gradient of the output LayerNorm's result, from both heads.
        launch(
            _direction_gradient,
            blocks,
            [update_gradient, self._direction, fixed, self._block_slot, flags, self._factor],
            [self._g_direction_logits],
        )
        self._linear_gradients("direction_head.2", self._g_direction_logits, self._direction_hidden, flags)
        launch(
            _input_gradient8_slope,
            (half, pairs),
            [self._g_direction_logits, weights["direction_head.2.weight"], self._direction_slope, flags],
            [g_a],
        )
        self._linear_gradients("direction_head.0", g_a, self._output, flags)
        launch(_input_gradient8, (half, pairs), [g_a, weights["direction_head.0.weight"], flags], [g_b])
        launch(_add_pool_gradient, (blocks, wb), [self._g_pooled, first, size, self._block_slot, flags], [g_b])

        # g_a becomes the gradient of the last block's output, and after each block that of the block's input.
        self._norm_gradients("output_norm", g_b, self._graph_blocks[-1].output, None, g_a)
        for index in reversed(range(self.depth)):
            block = self._graph_blocks[index]
            block_input = self._graph_blocks[index - 1].output if index > 0 else self._encoded
            prefix = f"blocks.{index}"
            self._linear_gradients(f"{prefix}.mlp.2", g_a, block.wide, flags)
            launch(
                _input_gradient8_slope,
                (half, 4 * pairs),
                [g_a, weights[f"{prefix}.mlp.2.weight"], block.wide_slope, flags],
                [self._g_wide],
            )
            self._linear_gradients(f"{prefix}.mlp.0", self._g_wide, block.normed, flags)
            launch(_input_gradient8, (half, pairs), [self._g_wide, weights[f"{prefix}.mlp.0.weight"], flags], [g_b])
            # g_b is the gradient of the second LayerNorm's result; g_a also reaches its input directly.
            self._norm_gradients(f"{prefix}.norm2", g_b, block.projected, g_a, g_c)
            self._linear_gradients(f"{prefix}.projection", g_c, block.mean, flags)
            launch(
                _input_gradient8_rows,
                (half, pairs),
                [g_c, weights[f"{prefix}.projection.weight"], self._inverse_degree, flags],
                [self._g_rows],
            )
            launch(_neighbour_mean_adjoint, (blocks, wb), [self._g_rows, self._sources, self._offsets, flags], [g_b])
            # g_b is the gradient of the first LayerNorm's result; g_c also reaches the block's input directly.
            self._norm_gradients(f"{prefix}.norm1", g_b, block_input, g_c, g_a)

        self._linear_gradients("input_encoder.2", g_a, self._encoder_hidden, flags)
        launch(
            _input_gradient8_slope,
            (half, pairs),
            [g_a, weights["input_encoder.2.weight"], self._encoder_slope, flags],
            [g_b],
        )
        self._linear_gradients("input_encoder.0", g_b, self._features, flags)
