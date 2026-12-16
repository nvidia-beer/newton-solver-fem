# SPDX-License-Identifier: Apache-2.0
"""CPU sparse product contract used by the streaming FEM operator."""

import unittest

import numpy as np
import warp as wp
from warp.sparse import bsr_mv, bsr_zeros


def make_matrix(offsets, columns, values, ncol, counts=None):
    offsets = np.asarray(offsets, dtype=np.int32)
    columns = np.asarray(columns, dtype=np.int32)
    values = np.asarray(values, dtype=np.float32).reshape((-1, 3, 3))
    A = bsr_zeros(len(offsets) - 1, ncol, wp.mat33, device="cpu", nnz_capacity=len(columns))
    A.offsets.assign(offsets)
    A.columns.assign(columns)
    A.values.assign(values)
    A.row_counts = None if counts is None else wp.array(np.asarray(counts, np.int32), device="cpu")
    A.nnz = len(columns)
    return A


def reference(offsets, columns, values, x, y, alpha, beta, counts=None):
    """Float64 oracle and an absolute forward-error scale, including cancellation."""
    expected = np.zeros_like(y, dtype=np.float64)
    magnitude = np.zeros_like(expected)
    max_terms = 0
    for row in range(len(offsets) - 1):
        start = offsets[row]
        end = offsets[row + 1] if counts is None else start + counts[row]
        if alpha != 0:
            a = values[start:end].astype(np.float64)
            b = x[columns[start:end]].astype(np.float64)
            expected[row] = alpha * np.einsum("kij,kj->i", a, b)
            magnitude[row] = abs(alpha) * np.einsum("kij,kj->i", abs(a), abs(b))
            max_terms = max(max_terms, 3 * (end - start))
        if beta != 0:
            expected[row] += beta * y[row].astype(np.float64)
            magnitude[row] += abs(beta) * abs(y[row].astype(np.float64))
    operations = 2 * max_terms + 20
    unit_roundoff = np.finfo(np.float32).eps / 2
    gamma = operations * unit_roundoff / (1 - operations * unit_roundoff)
    return expected, gamma * magnitude + np.finfo(np.float32).tiny


def assert_reference(case, result, expected, bound):
    error = abs(result.astype(np.float64) - expected)
    case.assertTrue(np.all(np.isfinite(result)))
    case.assertTrue(np.all(error <= bound), f"max error {error.max()}, max bound {bound.max()}")


class SparseProductTests(unittest.TestCase):
    def test_identity_with_and_without_tape(self):
        A = make_matrix([0, 1], [0], np.eye(3)[None], 1)
        x = wp.array([[1.0, 2.0, 3.0]], dtype=wp.vec3, device="cpu")
        y = wp.empty_like(x)
        self.assertIs(bsr_mv(A, x, y, tile_size=-1), y)
        np.testing.assert_array_equal(y.numpy(), x.numpy())
        x.requires_grad = True
        with wp.Tape():
            self.assertIs(bsr_mv(A, x, y, tile_size=-1), y)
        np.testing.assert_array_equal(y.numpy(), x.numpy())

    def test_tail_empty_long_rows_and_nonzero_beta(self):
        rng = np.random.default_rng(41)
        lengths = np.resize([0, 1, 2, 3, 7, 17, 67, 129], 67)
        offsets = np.r_[0, np.cumsum(lengths)].astype(np.int32)
        columns = rng.integers(0, 19, size=offsets[-1], dtype=np.int32)
        values = rng.normal(size=(len(columns), 3, 3)).astype(np.float32)
        x_np = rng.normal(size=(19, 3)).astype(np.float32)
        y_np = rng.normal(size=(67, 3)).astype(np.float32)
        A = make_matrix(offsets, columns, values, 19)
        x = wp.array(x_np, dtype=wp.vec3, device="cpu")
        for alpha, beta in ((1.0, 0.0), (-0.5, 0.25), (2.0, -1.5)):
            with self.subTest(alpha=alpha, beta=beta):
                y = wp.array(y_np, dtype=wp.vec3, device="cpu")
                bsr_mv(A, x, y, alpha=alpha, beta=beta, tile_size=-1)
                expected, bound = reference(offsets, columns, values, x_np, y_np, alpha, beta)
                assert_reference(self, y.numpy(), expected, bound)

    def test_padded_sparse_capacity_uses_row_counts(self):
        offsets = np.array([0, 4, 7, 11], np.int32)
        counts = np.array([1, 0, 2], np.int32)
        columns = np.full(11, -100, np.int32)  # Invalid unused capacity must not be read.
        values = np.full((11, 3, 3), np.nan, np.float32)
        columns[[0, 7, 8]] = [0, 2, 1]
        values[[0, 7, 8]] = [np.eye(3), 2 * np.eye(3), -3 * np.eye(3)]
        x_np = np.arange(9, dtype=np.float32).reshape(3, 3)
        y_np = np.ones((3, 3), np.float32)
        A = make_matrix(offsets, columns, values, 3, counts)
        x = wp.array(x_np, dtype=wp.vec3, device="cpu")
        y = wp.array(y_np, dtype=wp.vec3, device="cpu")
        bsr_mv(A, x, y, alpha=-0.5, beta=0.25, tile_size=-1)
        expected, bound = reference(offsets, columns, values, x_np, y_np, -0.5, 0.25, counts)
        assert_reference(self, y.numpy(), expected, bound)

    def test_zero_alpha_and_zero_beta_do_not_read_nan_operands(self):
        A = make_matrix([0, 1], [0], np.eye(3)[None], 1)
        x = wp.array([[np.nan] * 3], dtype=wp.vec3, device="cpu")
        y = wp.array([[1.0, 2.0, 3.0]], dtype=wp.vec3, device="cpu")
        bsr_mv(A, x, y, alpha=0.0, beta=-2.0, tile_size=-1)
        np.testing.assert_array_equal(y.numpy(), [[-2.0, -4.0, -6.0]])
        y.fill_(wp.vec3(np.nan))
        bsr_mv(A, x, y, alpha=0.0, beta=0.0, tile_size=-1)
        np.testing.assert_array_equal(y.numpy(), [[0.0] * 3])

    def test_aliased_vectors_use_snapshot(self):
        offsets = np.array([0, 2, 4], np.int32)
        columns = np.array([0, 1, 0, 1], np.int32)
        values = np.arange(36, dtype=np.float32).reshape(4, 3, 3) / 8
        x_np = np.array([[1, -2, 4], [-3, 5, 2]], np.float32)
        A = make_matrix(offsets, columns, values, 2)
        x = wp.array(x_np, dtype=wp.vec3, device="cpu")
        bsr_mv(A, x, x, alpha=-0.5, beta=0.25, work_buffer=wp.empty_like(x), tile_size=-1)
        expected, bound = reference(offsets, columns, values, x_np, x_np, -0.5, 0.25)
        assert_reference(self, x.numpy(), expected, bound)


if __name__ == "__main__":
    unittest.main()
