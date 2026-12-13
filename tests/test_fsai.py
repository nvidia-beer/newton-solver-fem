# SPDX-License-Identifier: Apache-2.0
"""Block FSAI of a compact matrix against its dense float64 construction."""

import itertools
import os
import unittest

import numpy as np
import warp as wp
from test_packed_bsr import make_matrix

from newton_solver_fem._src.solvers.fem.fsai import BlockFSAI
from newton_solver_fem._src.solvers.fem.fused_chebyshev import HalfMatrix

# The rounding of G to half precision, 2^-11 relative per entry, through the two products.
RELATIVE = 2e-3


def grid_blocks(rng, shape, worlds):
    """Blocks of a block diagonally dominant (SPD) matrix of 27-neighbour grids, one per world."""
    nodes = np.arange(np.prod(shape)).reshape(shape)
    count = nodes.size
    blocks = {}
    for x, y, z in itertools.product(*(range(s) for s in shape)):
        for step in itertools.product((-1, 0, 1), repeat=3):
            other = np.add((x, y, z), step)
            if np.all(other >= 0) and np.all(other < shape) and nodes[x, y, z] < nodes[tuple(other)]:
                i, j = nodes[x, y, z], nodes[tuple(other)]
                for world in range(worlds):
                    block = rng.normal(size=(3, 3))
                    blocks[world * count + i, world * count + j] = block
                    blocks[world * count + j, world * count + i] = block.T
    for row in range(worlds * count):
        bound = sum(np.abs(block).sum(axis=1).max() for (i, _), block in blocks.items() if i == row)
        spread = rng.normal(size=(3, 3))
        blocks[row, row] = (1.1 * bound + 1.0) * np.eye(3) + 0.1 * spread @ spread.T
    return blocks


def dense_fsai(offsets, columns, values):
    """``G^T G`` in float64: row i of G is the last block row of chol(A_PP)^-1 on its lower pattern P."""
    n = offsets.size - 1
    A = np.zeros((3 * n, 3 * n))
    for row in range(n):
        for block in range(offsets[row], offsets[row + 1]):
            A[3 * row : 3 * row + 3, 3 * columns[block] : 3 * columns[block] + 3] = values[block]
    G = np.zeros_like(A)
    for row in range(n):
        pattern = columns[offsets[row] : offsets[row + 1]]
        index = np.concatenate([np.arange(3 * column, 3 * column + 3) for column in pattern[pattern <= row]])
        unit = np.zeros((index.size, 3))
        unit[-3:] = np.eye(3)
        G[3 * row : 3 * row + 3, index] = np.linalg.solve(np.linalg.cholesky(A[np.ix_(index, index)]).T, unit).T
    return G.T @ G


class BlockFSAITests(unittest.TestCase):
    def setUp(self):
        wp.init()
        self.device = wp.get_device(os.environ.get("NEWTON_TEST_DEVICE", "cpu"))
        if not self.device.is_cuda:
            self.skipTest("CUDA tiles")
        self.rng = np.random.default_rng(5)
        blocks = grid_blocks(self.rng, (4, 3, 3), 2)
        keys = sorted(blocks)
        self.n = 2 * 36
        self.offsets = np.searchsorted([row for row, _ in keys], np.arange(self.n + 1))
        self.columns = np.array([column for _, column in keys])
        values = np.array([blocks[key] for key in keys])
        self.matrix = make_matrix(self.offsets, self.columns, values, self.n, self.device)
        self.half = HalfMatrix(self.matrix)
        self.half.write()
        self.row_world = wp.array(np.repeat([0, 1], 36), dtype=int, device=self.device)
        self.solving = wp.full(2, True, dtype=wp.bool, device=self.device)
        self.x = self.rng.normal(size=(self.n, 3))

    def fsai(self):
        return BlockFSAI(self.matrix, self.half, self.row_world, self.solving)

    def apply(self, fsai):
        x = wp.array(self.x, dtype=wp.vec3, device=self.device)
        z = wp.zeros_like(x)
        fsai.preconditioner.matvec(x, None, z, 1.0, 0.0)
        return z.numpy()

    def assert_dense(self, z):
        values = self.matrix.values.numpy().astype(np.float64)
        expected = (dense_fsai(self.offsets, self.columns, values) @ self.x.ravel()).reshape(-1, 3)
        self.assertLess(np.linalg.norm(z - expected) / np.linalg.norm(expected), RELATIVE)

    def test_products_match_dense_fsai_and_stored_blocks_are_symmetric(self):
        fsai = self.fsai()
        self.assert_dense(self.apply(fsai))
        stored = fsai.values.numpy().view(np.uint16)
        mirror = fsai.mirror.numpy()
        rows = np.repeat(np.arange(self.n), np.diff(self.offsets))
        off = rows != self.columns
        np.testing.assert_array_equal(stored[off], stored[mirror[off]].transpose(0, 2, 1))

    def test_update_after_held_diagonal_blocks_gives_a_new_build(self):
        fsai = self.fsai()
        values = self.matrix.values.numpy()
        diagonal = fsai.diagonal.numpy()
        for row in self.rng.choice(self.n, 8, replace=False):
            block = values[diagonal[row]]
            values[diagonal[row]] = block + 4096.0 * np.trace(block) / 3.0 * np.eye(3)
        self.matrix.values.assign(values)
        fsai.update()
        updated = self.apply(fsai)
        np.testing.assert_array_equal(updated.view(np.uint32), self.apply(self.fsai()).view(np.uint32))
        self.assert_dense(updated)

    def test_a_world_left_out_gets_zeros_and_the_other_its_bits(self):
        fsai = self.fsai()
        full = self.apply(fsai)
        self.solving.assign([True, False])
        skipped = self.apply(fsai)
        np.testing.assert_array_equal(skipped[36:], 0.0)
        np.testing.assert_array_equal(skipped[:36].view(np.uint32), full[:36].view(np.uint32))

    def test_rejections(self):
        with self.assertRaisesRegex(ValueError, "symmetric structure"):
            matrix = make_matrix([0, 2, 3], [0, 1, 1], np.ones((3, 3, 3)), 2, self.device)
            BlockFSAI(matrix, None, self.row_world, self.solving)
        with self.assertRaisesRegex(ValueError, "largest FSAI tile"):
            n = 22
            matrix = make_matrix(np.arange(n + 1) * n, np.tile(np.arange(n), n), np.ones((n * n, 3, 3)), n, self.device)
            BlockFSAI(matrix, None, self.row_world, self.solving)


if __name__ == "__main__":
    unittest.main()
