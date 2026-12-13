# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Compact packed SpMV/Chebyshev recurrence with guarded fallback.

Bound/coefficient generation and the first step use the original implementation.
The products of the later steps read the half-precision copy of :class:`HalfMatrix`.
Input/output iterate buffers alternate so
no row overwrites a value another row still needs within one CUDA launch.
"""

import numpy as np
import warp as wp
from warp.optim.linear import LinearOperator

from .chebyshev import ChebyshevJacobi, _first_step
from .packed_bsr import BLOCK_DIM, _overlap, _shuffle_down, _solves, packed_supported

GROUP_SIZE = 16


@wp.kernel(enable_backward=False)
def _diagonal_scale(diagonal: wp.array(dtype=int), values: wp.array(dtype=wp.mat33), scale: wp.array(dtype=float)):
    row = wp.tid()
    block = values[diagonal[row]]
    largest = float(0.0)
    for i in range(3):
        for j in range(3):
            largest = wp.max(largest, wp.abs(block[i, j]))
    scale[row] = wp.sqrt(largest)


@wp.kernel(enable_backward=False)
def _half_values(
    rows: wp.array(dtype=int),
    columns: wp.array(dtype=int),
    values: wp.array(dtype=wp.mat33),
    scale: wp.array(dtype=float),
    half: wp.array(dtype=wp.mat33h),
):
    block = wp.tid()
    # One float for both scales, so the blocks (i, j) and (j, i) divide by the same number.
    half[block] = wp.mat33h(values[block] / (scale[rows[block]] * scale[columns[block]]))


class HalfMatrix:
    """``A = S H S`` of a compact BSR3x3 matrix ``A``, the copy that the preconditioner's products read.

    ``scale`` holds ``S``: per row, the square root of the largest magnitude in its diagonal block.
    ``values`` holds ``H``: per stored block, ``A_ij / (S_i S_j)`` rounded to ``wp.mat33h``. Rounding
    commutes with the transpose, so ``H`` is as symmetric as ``A``. The structure is read once, on
    the host; :meth:`write` follows the values of ``A`` in it.
    """

    def __init__(self, matrix):
        if matrix.row_counts is not None:
            raise ValueError("The half-precision copy needs a compact matrix")
        offsets = matrix.offsets.numpy()[: matrix.nrow + 1]
        rows = np.repeat(np.arange(matrix.nrow, dtype=np.int32), np.diff(offsets))
        diagonal = np.flatnonzero(matrix.columns.numpy()[: rows.size] == rows)
        if diagonal.size != matrix.nrow:
            raise ValueError("Every row of the half-precision copy needs its diagonal block")
        device = matrix.device
        self.matrix = matrix
        self.rows = wp.array(rows, dtype=int, device=device)
        self.diagonal = wp.array(diagonal, dtype=int, device=device)
        self.scale = wp.empty(matrix.nrow, dtype=float, device=device)
        self.values = wp.empty(rows.size, dtype=wp.mat33h, device=device)

    def write(self):
        """Write ``S`` and ``H`` from the current values of the matrix; two launches, capturable."""
        matrix = self.matrix
        wp.launch(_diagonal_scale, matrix.nrow, [self.diagonal, matrix.values, self.scale], device=matrix.device)
        wp.launch(
            _half_values,
            self.values.shape[0],
            [self.rows, matrix.columns, matrix.values, self.scale, self.values],
            device=matrix.device,
        )


@wp.kernel(enable_backward=False, grid_stride=False)
def _packed_next_step(
    nrow: int,
    first: int,
    offsets: wp.array(dtype=int),
    columns: wp.array(dtype=int),
    half: wp.array(dtype=wp.mat33h),
    scale: wp.array(dtype=float),
    inverse_diagonal: wp.array(dtype=wp.mat33),
    r: wp.array(dtype=wp.vec3),
    coefficients: wp.array(dtype=float),
    k: int,
    direction: wp.array(dtype=wp.vec3),
    current: wp.array(dtype=wp.vec3),
    following: wp.array(dtype=wp.vec3),
    row_world: wp.array(dtype=int),
    solving: wp.array(dtype=wp.bool),
    residual: wp.array(dtype=float),
    tolerance: wp.array(dtype=float),
    first_world: int,
):
    # The vectors span the diagonal block of nrow rows that begins at row and column ``first``;
    # the matrix and its scale are those of every row.
    tid = wp.tid()
    row = tid // GROUP_SIZE
    lane = tid % GROUP_SIZE
    total = wp.vec3(0.0)
    if row < nrow:
        if _solves(row_world, solving, residual, tolerance, first_world, first + row):
            for block in range(offsets[first + row] + lane, offsets[first + row + 1], GROUP_SIZE):
                column = columns[block]
                total += wp.mat33(half[block]) * (scale[column] * current[column - first])
    for level in range(4):
        delta = GROUP_SIZE >> (level + 1)
        total += wp.vec3(
            _shuffle_down(total[0], delta, GROUP_SIZE),
            _shuffle_down(total[1], delta, GROUP_SIZE),
            _shuffle_down(total[2], delta, GROUP_SIZE),
        )
    if row < nrow and lane == 0:
        # The update of _next_step, with the product S H S x accumulated in float32.
        preconditioned = inverse_diagonal[row] * (r[row] - scale[first + row] * total)
        step = coefficients[2 * k] * direction[row] + coefficients[2 * k + 1] * preconditioned
        direction[row] = step
        following[row] = current[row] + step


class FusedPackedChebyshev(ChebyshevJacobi):
    """Optional compact adapter; false/unknown eligibility uses original matvec.

    ``half`` is the :class:`HalfMatrix` of the compact matrix, written by its owner with the values.
    """

    def __init__(
        self,
        operator,
        inverse_diagonal,
        *,
        half,
        compact=False,
        degree,
        ratio,
        device,
        bound_source=None,
        row_world=None,
        solving=None,
    ):
        super().__init__(operator, inverse_diagonal, degree=degree, ratio=ratio, device=device)
        self.matrix = matrix = half.matrix
        self.half = half
        self.compact = compact is True
        # The world of each row and the worlds whose products are computed (packed_bsr.packed_bsr_mv).
        self.row_world, self.solving = row_world, solving
        # Optional identities from SolverFEM's proven free-node construction.
        # They permit the unchanged full-indexed bound refresh while applying
        # the identical free-free blocks. Arbitrary full/projected operators
        # never receive this compact adapter from SolverFEM.
        self._bound_source = bound_source
        self._refresh_is_compact = False
        self.capture_owners = (
            matrix,
            matrix.offsets,
            matrix.columns,
            half.values,
            half.scale,
            self.Az,
            self.direction,
        )

    def refresh(self, matrix, *, fixed=None, bound_diagonal=None):
        super().refresh(matrix, fixed=fixed, bound_diagonal=bound_diagonal)
        direct = matrix is self.matrix and fixed is None and bound_diagonal is None
        source = self._bound_source
        mapped = (
            source is not None
            and matrix is source[0]
            and fixed is source[1]
            and bound_diagonal is source[2]
            and not matrix.values.requires_grad
            and not bound_diagonal.requires_grad
        )
        self._refresh_is_compact = direct or mapped

    def can_fuse(self, x, z):
        if (
            not self.compact
            or not self._refresh_is_compact
            or self.count == 0
            or self.matrix.nrow != self.count
            or self.matrix.ncol != self.count
            or not packed_supported(self.matrix, x, z)
        ):
            return False
        arrays = (self.inverse_diagonal, self.coefficients, self.direction, self.Az)
        if any(a.requires_grad or not a.is_contiguous or a.device != self.matrix.values.device for a in arrays):
            return False
        return (
            self.inverse_diagonal.shape == (self.count,)
            and self.inverse_diagonal.dtype == wp.mat33
            and not _overlap(x, z)
            and not _overlap(self.Az, z)
            and not _overlap(self.Az, x)
            and not _overlap(self.direction, z)
            and not _overlap(self.direction, x)
        )

    def matvec(self, x, y, z, alpha, beta):
        # Preserve the exact original preconditioner call contract.
        if alpha != 1.0 or beta != 0.0 or z.ptr == x.ptr:
            raise ValueError("ChebyshevJacobi supports the CG preconditioner form z = M(r) only")
        if not self.can_fuse(x, z):
            return super().matvec(x, y, z, alpha, beta)
        self._apply(x, z, 0, self.inverse_diagonal, self.direction, self.Az)

    def rows(self, first, count, converged=None):
        """The preconditioner of the rows ``[first, first + count)``, whole worlds of the compact matrix.

        The worlds do not couple, so a row of it is that row of :meth:`matvec`, bit for bit.
        ``converged`` is that of :func:`packed_bsr.packed_rows_operator`.
        """
        rows = slice(first, first + count)
        inverse_diagonal, direction, Az = self.inverse_diagonal[rows], self.direction[rows], self.Az[rows]

        def matvec(x, y, z, alpha, beta):
            if alpha != 1.0 or beta != 0.0 or not (self.compact and self._refresh_is_compact):
                raise ValueError("The rows of the preconditioner apply z = M(r) of the compact matrix only")
            self._apply(x, z, first, inverse_diagonal, direction, Az, converged[0] if converged else (None, None, 0))

        return LinearOperator((count, count), wp.vec3, self.device, matvec)

    def _apply(self, x, z, first, inverse_diagonal, direction, Az, converged=(None, None, 0)):
        count = inverse_diagonal.shape[0]
        # degree-1 swaps: choose first destination so the final one is z.
        current = z if self.degree % 2 else Az
        wp.launch(
            _first_step,
            count,
            [inverse_diagonal, x, self.coefficients, direction, current],
            device=self.device,
        )
        dim = ((count * GROUP_SIZE + BLOCK_DIM - 1) // BLOCK_DIM) * BLOCK_DIM
        matrix = self.matrix
        for k in range(1, self.degree):
            following = Az if current is z else z
            wp.launch(
                _packed_next_step,
                dim,
                block_dim=BLOCK_DIM,
                inputs=[
                    count,
                    first,
                    matrix.offsets,
                    matrix.columns,
                    self.half.values,
                    self.half.scale,
                    inverse_diagonal,
                    x,
                    self.coefficients,
                    k,
                    direction,
                    current,
                    following,
                    self.row_world,
                    self.solving,
                    *converged,
                ],
                device=self.device,
            )
            current = following
        assert current is z
