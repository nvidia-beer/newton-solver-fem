# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Block FSAI preconditioner of the compact tissue matrix: ``M^-1 = G^T G``.

``G`` is block lower triangular on the lower pattern ``P_i = {j <= i : A_ij stored}`` of ``A``
(the factorized sparse approximate inverse of Kolotilina and Yeremin). Row ``i`` of ``G`` is the
last block row of ``chol(A_PP)^-1``: with ``A_PP = L L^T`` it is ``Z^T``, ``Z = L^-T E``, ``E`` the
last three columns of the identity, so that ``G_i A_PP G_i^T = I``. ``G^T G`` is SPD for every
non-singular ``G``; ``G`` is stored rounded to half precision as ``G_ij S_j``, ``S`` the scale of
:class:`HalfMatrix`, and the block ``(j, i)`` holds the transpose of the rounded ``(i, j)``, so the
preconditioner stays exactly symmetric. Applying it is two products, ``G`` then ``G^T``, over
about half of the blocks of ``A`` each.

The dense ``A_PP`` of a row, padded by the identity to a tile size, is factored in shared memory
by one block of 32 threads. The holds change only diagonal blocks (node_holds.py):
:meth:`BlockFSAI.update` rebuilds the rows whose pattern holds a diagonal block that changed
since the last build.
"""

import functools

import numpy as np
import warp as wp
from warp.optim.linear import LinearOperator

from .packed_bsr import BLOCK_DIM, _shuffle_down, _solves

# Tile sizes of the dense A_PP (3 x pattern size, padded); each has its own kernel.
TILE_SIZES = (16, 24, 32, 48, 64)
# Threads of a row in the products: the lower pattern holds 6.6 blocks on average.
LANES = wp.constant(8)


@wp.func
def _find(offsets: wp.array(dtype=int), columns: wp.array(dtype=int), row: int, column: int) -> int:
    low = int(offsets[row])
    high = int(offsets[row + 1])
    while low < high:
        middle = (low + high) // 2
        if columns[middle] < column:
            low = middle + 1
        else:
            high = middle
    if low < offsets[row + 1] and columns[low] == column:
        return low
    return -1


@wp.kernel(enable_backward=False)
def _mark(
    offsets: wp.array(dtype=int),
    columns: wp.array(dtype=int),
    values: wp.array(dtype=wp.mat33),
    diagonal: wp.array(dtype=int),
    everything: int,
    built: wp.array(dtype=wp.mat33),
    stale: wp.array(dtype=int),
):
    # Row i and the rows above it in the pattern (the columns j > i of row i) read A_ii.
    i = wp.tid()
    block = values[diagonal[i]]
    if everything == 0:
        previous = built[i]
        same = True
        for u in range(3):
            for v in range(3):
                if block[u, v] != previous[u, v]:
                    same = False
        if same:
            return
    built[i] = block
    stale[i] = 1
    for entry in range(diagonal[i] + 1, offsets[i + 1]):
        stale[columns[entry]] = 1


@functools.cache
def _factor(size: int):
    """Z of the stale rows whose 3 |P_i| is at most ``size``."""

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(
        rows: wp.array(dtype=int),
        stale: wp.array(dtype=int),
        offsets: wp.array(dtype=int),
        columns: wp.array(dtype=int),
        values: wp.array(dtype=wp.mat33),
        diagonal: wp.array(dtype=int),
        solution: wp.array3d(dtype=float),
    ):
        t, lane = wp.tid()
        i = rows[t]
        if stale[i] == 0:
            return
        first = offsets[i]
        m = diagonal[i] - first + 1
        n = 3 * m
        dense = wp.tile_zeros(shape=(size, size), dtype=float, storage="shared")
        # Every write to the tile synchronizes the 32 threads, so each thread writes in every pass:
        # the threads past the last block pair repeat its writes.
        for start in range(0, m * m, 32):
            pair = wp.min(start + lane, m * m - 1)
            a = pair // m
            b = pair - a * m
            value = wp.mat33(0.0)
            block = _find(offsets, columns, columns[first + a], columns[first + b])
            if block >= 0:
                value = values[block]
            for u in range(3):
                for v in range(3):
                    dense[3 * a + u, 3 * b + v] = value[u, v]
        for start in range(n, size, 32):
            padding = wp.min(start + lane, size - 1)
            dense[padding, padding] = 1.0
        wp.tile_cholesky_inplace(dense)
        for q in range(3):
            unit = wp.tile_zeros(shape=size, dtype=float, storage="shared")
            unit[n - 3 + q] = 1.0
            wp.tile_store(solution[t, q], wp.tile_upper_solve(wp.tile_transpose(dense), unit))

    return kernel


@wp.kernel(enable_backward=False)
def _write_rows(
    offsets: wp.array(dtype=int),
    columns: wp.array(dtype=int),
    diagonal: wp.array(dtype=int),
    mirror: wp.array(dtype=int),
    row_base: wp.array(dtype=int),
    row_width: wp.array(dtype=int),
    solution: wp.array(dtype=float),
    scale: wp.array(dtype=float),
    stale: wp.array(dtype=int),
    values: wp.array(dtype=wp.mat33h),
    own: wp.array(dtype=wp.mat33h),
):
    # G_i = Z^T: its block a from the rows 3a..3a+2 of the three columns of Z.
    i = wp.tid()
    if stale[i] == 0:
        return
    stale[i] = 0
    first = offsets[i]
    m = diagonal[i] - first + 1
    base = row_base[i]
    width = row_width[i]
    for a in range(m):
        G = wp.mat33(0.0)
        for u in range(3):
            for v in range(3):
                G[u, v] = solution[base + u * width + 3 * a + v]
        if a == m - 1:
            own[i] = wp.mat33h(G * scale[i])
        else:
            rounded = wp.mat33h(G * scale[columns[first + a]])
            values[first + a] = rounded
            values[mirror[first + a]] = wp.transpose(rounded)


@wp.kernel(enable_backward=False)
def _inverse(scale: wp.array(dtype=float), inverse: wp.array(dtype=float)):
    i = wp.tid()
    inverse[i] = 1.0 / scale[i]


@wp.func
def _reduce(value: wp.vec3):
    total = value
    for level in range(3):
        delta = LANES >> (level + 1)
        total += wp.vec3(
            _shuffle_down(total[0], delta, LANES),
            _shuffle_down(total[1], delta, LANES),
            _shuffle_down(total[2], delta, LANES),
        )
    return total


@wp.kernel(enable_backward=False, grid_stride=False)
def _lower_product(
    count: int,
    first: int,
    offsets: wp.array(dtype=int),
    columns: wp.array(dtype=int),
    diagonal: wp.array(dtype=int),
    values: wp.array(dtype=wp.mat33h),
    own: wp.array(dtype=wp.mat33h),
    inverse_scale: wp.array(dtype=float),
    x: wp.array(dtype=wp.vec3),
    t: wp.array(dtype=wp.vec3),
    row_world: wp.array(dtype=int),
    solving: wp.array(dtype=wp.bool),
    residual: wp.array(dtype=float),
    tolerance: wp.array(dtype=float),
    first_world: int,
):
    # t = G x on the rows [first, first + count), the vectors local to them.
    tid = wp.tid()
    row = tid // LANES
    lane = tid % LANES
    total = wp.vec3(0.0)
    solves = False
    if row < count:
        solves = _solves(row_world, solving, residual, tolerance, first_world, first + row)
        if solves:
            for block in range(offsets[first + row] + lane, diagonal[first + row], LANES):
                column = columns[block]
                total += wp.mat33(values[block]) * (inverse_scale[column] * x[column - first])
    total = _reduce(total)
    if row < count and lane == 0:
        if solves:
            t[row] = total + wp.mat33(own[first + row]) * (inverse_scale[first + row] * x[row])
        else:
            t[row] = wp.vec3(0.0)


@wp.kernel(enable_backward=False, grid_stride=False)
def _upper_product(
    count: int,
    first: int,
    offsets: wp.array(dtype=int),
    columns: wp.array(dtype=int),
    diagonal: wp.array(dtype=int),
    values: wp.array(dtype=wp.mat33h),
    own: wp.array(dtype=wp.mat33h),
    inverse_scale: wp.array(dtype=float),
    t: wp.array(dtype=wp.vec3),
    z: wp.array(dtype=wp.vec3),
    row_world: wp.array(dtype=int),
    solving: wp.array(dtype=wp.bool),
    residual: wp.array(dtype=float),
    tolerance: wp.array(dtype=float),
    first_world: int,
):
    # z = G^T t; the block (j, i) above the diagonal holds G_ij^T.
    tid = wp.tid()
    row = tid // LANES
    lane = tid % LANES
    total = wp.vec3(0.0)
    solves = False
    if row < count:
        solves = _solves(row_world, solving, residual, tolerance, first_world, first + row)
        if solves:
            for block in range(diagonal[first + row] + 1 + lane, offsets[first + row + 1], LANES):
                total += wp.mat33(values[block]) * t[columns[block] - first]
    total = _reduce(total)
    if row < count and lane == 0:
        if solves:
            z[row] = inverse_scale[first + row] * (total + wp.transpose(wp.mat33(own[first + row])) * t[row])
        else:
            z[row] = wp.vec3(0.0)


class BlockFSAI:
    """The FSAI preconditioner of a compact BSR3x3 matrix with sorted columns and a symmetric structure.

    ``half`` is the :class:`HalfMatrix` of the matrix, whose scale ``S`` its owner writes with the
    values; ``row_world`` and ``solving`` are those of :func:`packed_bsr.packed_rows_operator`.
    :attr:`preconditioner` applies every row, :meth:`rows` a block of whole worlds for the
    grouped CG. The constructor builds ``G`` from the current values.
    """

    compact = True

    def __init__(self, matrix, half, row_world, solving):
        n = matrix.nrow
        offsets = matrix.offsets.numpy()[: n + 1].astype(np.int64)
        columns = matrix.columns.numpy()[: offsets[-1]].astype(np.int64)
        rows = np.repeat(np.arange(n), np.diff(offsets))
        diagonal = np.flatnonzero(columns == rows)
        if diagonal.size != n:
            raise ValueError("Every row of the FSAI matrix needs its diagonal block")
        keys = rows * n + columns
        mirror = np.minimum(np.searchsorted(keys, columns * n + rows), keys.size - 1)
        if not np.array_equal(keys[mirror], columns * n + rows):
            raise ValueError("The FSAI matrix needs a symmetric structure with sorted columns")
        dense = 3 * (diagonal - offsets[:-1] + 1)
        if dense.max() > TILE_SIZES[-1]:
            raise ValueError(f"A lower pattern of {dense.max() // 3} blocks exceeds the largest FSAI tile")
        width = np.asarray(TILE_SIZES)[np.searchsorted(TILE_SIZES, dense)]
        device = matrix.device
        self.matrix, self.half, self.device, self.count = matrix, half, device, n
        self.row_world, self.solving = row_world, solving
        self.diagonal = wp.array(diagonal.astype(np.int32), dtype=int, device=device)
        self.mirror = wp.array(mirror.astype(np.int32), dtype=int, device=device)
        self.values = wp.zeros(columns.size, dtype=wp.mat33h, device=device)
        self.own = wp.zeros(n, dtype=wp.mat33h, device=device)
        self.inverse_scale = wp.zeros(n, dtype=float, device=device)
        self.built = wp.zeros(n, dtype=wp.mat33, device=device)
        self.stale = wp.zeros(n, dtype=int, device=device)
        self.t = wp.zeros(n, dtype=wp.vec3, device=device)
        # Z of every row, the rows of one tile size after one another.
        self.solution = wp.zeros(int(3 * width.sum()), dtype=float, device=device)
        row_base = np.zeros(n, dtype=np.int64)
        self.buckets, offset = [], 0
        for size in TILE_SIZES:
            members = np.flatnonzero(width == size)
            if members.size == 0:
                continue
            row_base[members] = offset + 3 * size * np.arange(members.size)
            view = self.solution[offset : offset + 3 * size * members.size].reshape((members.size, 3, size))
            self.buckets.append((size, wp.array(members.astype(np.int32), dtype=int, device=device), view))
            offset += 3 * size * members.size
        self.row_base = wp.array(row_base.astype(np.int32), dtype=int, device=device)
        self.row_width = wp.array(width.astype(np.int32), dtype=int, device=device)
        self.preconditioner = self.rows(0, n)
        self.build()

    def build(self):
        """``G`` of every row from the current values and scale; launches only, capturable."""
        wp.launch(_inverse, self.count, [self.half.scale, self.inverse_scale], device=self.device)
        self._refresh(1)

    def update(self):
        """Rebuild the rows next to a diagonal block that changed since the last build; launches only."""
        self._refresh(0)

    def _refresh(self, everything):
        A = self.matrix
        wp.launch(
            _mark,
            self.count,
            [A.offsets, A.columns, A.values, self.diagonal, everything, self.built, self.stale],
            device=self.device,
        )
        for size, rows, solution in self.buckets:
            wp.launch_tiled(
                _factor(size),
                dim=[rows.shape[0]],
                inputs=[rows, self.stale, A.offsets, A.columns, A.values, self.diagonal, solution],
                block_dim=32,
                device=self.device,
            )
        wp.launch(
            _write_rows,
            self.count,
            [
                A.offsets,
                A.columns,
                self.diagonal,
                self.mirror,
                self.row_base,
                self.row_width,
                self.solution,
                self.half.scale,
                self.stale,
                self.values,
                self.own,
            ],
            device=self.device,
        )

    def rows(self, first, count, converged=None):
        """The preconditioner of the rows ``[first, first + count)``, whole worlds of the matrix.

        ``converged`` is that of :func:`packed_bsr.packed_rows_operator`: the products then leave
        out the worlds whose residual has met their tolerance.
        """
        dim = ((count * LANES + BLOCK_DIM - 1) // BLOCK_DIM) * BLOCK_DIM
        A, t = self.matrix, self.t[first : first + count]

        def matvec(x, y, z, alpha, beta):
            if alpha != 1.0 or beta != 0.0 or z.ptr == x.ptr:
                raise ValueError("The FSAI preconditioner applies z = M(r) only")
            extra = converged[0] if converged else (None, None, 0)
            common = [count, first, A.offsets, A.columns, self.diagonal, self.values, self.own, self.inverse_scale]
            tail = [self.row_world, self.solving, *extra]
            wp.launch(_lower_product, dim, block_dim=BLOCK_DIM, inputs=[*common, x, t, *tail], device=self.device)
            wp.launch(_upper_product, dim, block_dim=BLOCK_DIM, inputs=[*common, t, z, *tail], device=self.device)

        return LinearOperator((count, count), wp.vec3, self.device, matvec)
