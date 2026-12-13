# SPDX-License-Identifier: Apache-2.0

"""Stationary Dirichlet boundaries without changing the physical stiffness."""

import numpy as np
import warp as wp
from warp.optim.linear import LinearOperator
from warp.sparse import bsr_copy, bsr_set_from_triplets, bsr_zeros

from .fused_chebyshev import HalfMatrix
from .packed_bsr import packed_aslinearoperator


@wp.kernel(enable_backward=False)
def _restore(indices: wp.array[int], reference: wp.array[wp.vec3], q: wp.array[wp.vec3], v: wp.array[wp.vec3]):
    node = indices[wp.tid()]
    q[node] = reference[node]
    v[node] = wp.vec3(0.0)


@wp.kernel(enable_backward=False)
def _gather_compact_values(
    slots: wp.array[int],
    values: wp.array[wp.mat33f],
    compact: wp.array[wp.mat33f],
):
    i = wp.tid()
    compact[i] = values[slots[i]]


@wp.kernel(enable_backward=False)
def _gather_free(free: wp.array[int], source: wp.array[wp.vec3], compact: wp.array[wp.vec3]):
    i = wp.tid()
    compact[i] = source[free[i]]


@wp.kernel(enable_backward=False)
def _gather_free_blocks(free: wp.array[int], source: wp.array[wp.mat33f], compact: wp.array[wp.mat33f]):
    i = wp.tid()
    compact[i] = source[free[i]]


@wp.kernel(enable_backward=False)
def _scatter_free(free: wp.array[int], compact: wp.array[wp.vec3], destination: wp.array[wp.vec3]):
    i = wp.tid()
    destination[free[i]] = compact[i]


@wp.kernel(enable_backward=False)
def _restore_positions(indices: wp.array[int], reference: wp.array[wp.vec3], q: wp.array[wp.vec3]):
    node = indices[wp.tid()]
    q[node] = reference[node]


@wp.kernel(enable_backward=False)
def _zero_fixed(indices: wp.array[int], values: wp.array[wp.vec3]):
    values[indices[wp.tid()]] = wp.vec3(0.0)


@wp.kernel(enable_backward=False)
def _projected_matvec(
    fixed: wp.array[int],
    offsets: wp.array[int],
    columns: wp.array[int],
    values: wp.array[wp.mat33],
    x: wp.array[wp.vec3],
    y: wp.array[wp.vec3],
    z: wp.array[wp.vec3],
    alpha: float,
    beta: float,
):
    row = wp.tid()
    result = wp.vec3(0.0)
    if fixed[row] != 0:
        result = x[row]
    else:
        for block in range(offsets[row], offsets[row + 1]):
            column = columns[block]
            if fixed[column] == 0:
                result += values[block] * x[column]
    result *= alpha
    if beta != 0.0:
        result += beta * y[row]
    z[row] = result


@wp.kernel(enable_backward=False)
def _project_values(
    fixed: wp.array[int],
    offsets: wp.array[int],
    columns: wp.array[int],
    values: wp.array[wp.mat33],
    projected: wp.array[wp.mat33],
):
    row = wp.tid()
    for block in range(offsets[row], offsets[row + 1]):
        column = columns[block]
        value = wp.mat33(0.0)
        if fixed[row] != 0:
            if row == column:
                value = wp.identity(n=3, dtype=float)
        elif fixed[column] == 0:
            value = values[block]
        projected[block] = value


class FixedParticles:
    """Solve (P A P + I-P) dv = P b, retaining A for the elastic predictor.

    P is the diagonal projector onto free nodes. The original matrix must keep
    its constrained columns: the predictor's block-row differences need them
    even when the prescribed boundary velocity is zero.

    ``layout``, the model's :class:`WorldLayout`, gives the world of each node; without it
    the nodes are those of one world.
    """

    def __init__(self, model, matrix, indices, layout=None):
        self.device = model.device
        self.indices = wp.array(indices, dtype=int, device=self.device)
        mask = np.zeros(model.particle_count, dtype=np.int32)
        mask[indices] = 1
        self.mask = wp.array(mask, dtype=int, device=self.device)
        self.reference = wp.clone(model.particle_q)

        def matvec(x, y, z, alpha, beta):
            wp.launch(
                _projected_matvec,
                model.particle_count,
                inputs=[self.mask, matrix.offsets, matrix.columns, matrix.values, x, y, z, alpha, beta],
                device=self.device,
            )

        self.operator = LinearOperator((model.particle_count, model.particle_count), wp.vec3, self.device, matvec)
        self._masked_operator = self.operator
        self._projected = None
        self._projected_key = None
        # Optional exact reduction to the free-free subblock. The Krylov
        # iteration then runs on free nodes only, with gathers/scatters at the
        # solve boundaries; fixed rows carry exact zeros in both formulations.
        # The free nodes, on the host as well: their readers on the host need no device read.
        self.free_host = np.flatnonzero(mask == 0).astype(np.int32)
        self.free = wp.array(self.free_host, dtype=int, device=self.device)
        # The world of each free node and the worlds whose rows the compact operator multiplies:
        # all of them, except during a solve that leaves worlds out (SolverFEM.implicit_integration).
        starts = [0, model.particle_count] if layout is None else layout.particle_start
        world = np.searchsorted(starts, self.free_host, side="right") - 1
        self.free_world = wp.array(world, dtype=int, device=self.device)
        # The first compact row of each world and, last, their count; with the compact matrix, its first stored blocks.
        self.world_rows = np.searchsorted(self.free_host, starts)
        self.world_blocks = None
        self.solving = wp.full(len(starts) - 1, True, dtype=wp.bool, device=self.device)
        self.compact_matrix = None
        self.compact_operator = None
        # The half-precision copy of the compact matrix that the Chebyshev products read.
        self.compact_half = None
        self._compact_slots = None

    def _prepare_compact(self, matrix, offsets, columns):
        """Build the free-free block structure and its source-slot gather map."""
        free = self.free_host
        renumber = np.full(self.mask.shape[0], -1, dtype=np.int64)
        renumber[free] = np.arange(free.size)
        # Storage has reserve capacity; only the first nrow+1 offsets and the
        # blocks they reference are live.
        offsets = np.asarray(offsets[: matrix.nrow + 1], dtype=np.int64)
        columns = np.asarray(columns[: offsets[-1]], dtype=np.int64)
        rows = np.repeat(np.arange(renumber.size), np.diff(offsets))
        keep = (renumber[rows] >= 0) & (renumber[columns] >= 0)
        if free.size == 0 or not np.any(keep):
            self.compact_matrix = self.compact_operator = self.compact_half = None
            return
        compact_rows = renumber[rows[keep]].astype(np.int32)
        compact_columns = renumber[columns[keep]].astype(np.int32)
        compact = bsr_zeros(free.size, free.size, wp.mat33f, device=self.device)
        bsr_set_from_triplets(
            compact,
            wp.array(compact_rows, dtype=wp.int32, device=self.device),
            wp.array(compact_columns, dtype=wp.int32, device=self.device),
            # Placeholder values define the retained structure; pruning would
            # discard it before the first numerical gather.
            wp.array(np.zeros((compact_rows.size, 3, 3), np.float32), dtype=wp.mat33f, device=self.device),
            prune_numerical_zeros=False,
        )
        # The kept blocks keep their order: rows and columns are renumbered in order, and the columns
        # of a source row are sorted. So the compact block i is the i-th kept block of the source.
        source_slots = np.flatnonzero(keep)
        compact_offsets = compact.offsets.numpy()[: compact.nrow + 1].astype(np.int64)
        if not np.array_equal(compact.columns.numpy()[: compact_offsets[-1]], compact_columns):
            raise RuntimeError("Compact structure does not match the source matrix")
        self.compact_matrix = compact
        self.world_blocks = compact_offsets[self.world_rows]
        self.compact_half = HalfMatrix(compact)
        self._compact_slots = wp.array(source_slots, dtype=int, device=self.device)
        self.compact_operator = packed_aslinearoperator(compact, row_world=self.free_world, solving=self.solving)
        self.compact_rhs = wp.zeros(free.size, dtype=wp.vec3, device=self.device)
        self.compact_increment = wp.zeros(free.size, dtype=wp.vec3, device=self.device)
        self.compact_diagonal = wp.zeros(free.size, dtype=wp.mat33f, device=self.device)
        # The solver's block Jacobi of the free nodes, kept here, applies the diagonal it was made with.
        self.compact_preconditioner = None

    def gather_solve_operands(self, rhs, increment):
        wp.launch(_gather_free, self.free.size, [self.free, rhs, self.compact_rhs], device=self.device)
        wp.launch(_gather_free, self.free.size, [self.free, increment, self.compact_increment], device=self.device)

    def scatter_increment(self, increment):
        wp.launch(_scatter_free, self.free.size, [self.free, self.compact_increment, increment], device=self.device)

    def gather_diagonal(self, inverse_diagonal):
        if self.compact_matrix is not None:
            wp.launch(
                _gather_free_blocks,
                self.free.size,
                [self.free, inverse_diagonal, self.compact_diagonal],
                device=self.device,
            )

    def prepare(self, matrix):
        """Follow the structure and storage of ``matrix`` with the derived operator; retain the predictor's A.

        A host comparison while they are unchanged. A changed structure or storage
        rebuilds the derived operator, outside capture, and projects the values of
        ``matrix`` into it. Values written into an unchanged structure are projected
        by :meth:`project`, which whoever writes them issues.

        Returns:
            True if the derived operator was rebuilt.
        """
        if not self.device.is_cuda:
            return False
        key = (
            matrix.nrow,
            matrix.ncol,
            matrix.nnz,
            matrix.offsets.ptr,
            matrix.columns.ptr,
            matrix.values.ptr,
            matrix.values.shape,
            None if matrix.row_counts is None else matrix.row_counts.ptr,
        )
        changed = key != self._projected_key
        if changed:
            if self.device.is_capturing:
                raise RuntimeError("Prepare the fixed-particle operator before CUDA graph capture")
            # A diagonal is needed to represent the constrained identity using
            # the same sparse structure. Unusual empty rows retain the old path.
            offsets, columns = matrix.offsets.numpy(), matrix.columns.numpy()
            indices = self.indices.numpy()
            supported = matrix.row_counts is None and all(
                np.any(columns[offsets[row] : offsets[row + 1]] == row) for row in indices
            )
            self._projected = bsr_copy(matrix, structure_only=True) if supported else None
            if self._projected is not None:
                # Retain source capacity for in-place topology updates.
                self._projected.values = wp.empty_like(matrix.values)
                # Share topology so in-place connectivity changes remain visible.
                self._projected.offsets = matrix.offsets
                self._projected.columns = matrix.columns
                self._projected.nnz_sync()
                self.operator = packed_aslinearoperator(self._projected)
                self._prepare_compact(matrix, offsets, columns)
            else:
                self.operator = self._masked_operator
                self.compact_matrix = self.compact_operator = self.compact_half = None
            self._projected_key = key
            self.project(matrix)
        return changed

    def project(self, matrix):
        """Write the values of the derived operator from the assembled values of ``matrix``.

        Launches and nothing else, so a captured body that writes the matrix can
        issue them: the projected values, and the compact values with their
        half-precision copy. Nothing where the solve reads ``matrix`` through the
        mask (the CPU, a structure without the diagonal).
        """
        if self._projected is None:
            return
        wp.launch(
            _project_values,
            matrix.nrow,
            [self.mask, matrix.offsets, matrix.columns, matrix.values, self._projected.values],
            device=self.device,
        )
        if self.compact_matrix is not None:
            wp.launch(
                _gather_compact_values,
                self._compact_slots.size,
                [self._compact_slots, matrix.values, self.compact_matrix.values],
                device=self.device,
            )
            self.compact_half.write()

    def restore(self, state):
        wp.launch(
            _restore,
            self.indices.size,
            inputs=[self.indices, self.reference, state.particle_q, state.particle_qd],
            device=self.device,
        )

    def project_rhs(self, rhs):
        wp.launch(_zero_fixed, self.indices.size, inputs=[self.indices, rhs], device=self.device)

    def restore_positions(self, positions):
        wp.launch(
            _restore_positions,
            self.indices.size,
            inputs=[self.indices, self.reference, positions],
            device=self.device,
        )
