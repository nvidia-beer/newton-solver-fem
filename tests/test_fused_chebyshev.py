# SPDX-License-Identifier: Apache-2.0
"""Polynomial, parity, capture and fallback checks for compact packed fusion."""

import os
import unittest
from unittest.mock import patch

import numpy as np
import warp as wp
from test_packed_bsr import make_matrix

from newton_solver_fem._src.solvers.fem.chebyshev import ChebyshevJacobi
from newton_solver_fem._src.solvers.fem.fused_chebyshev import FusedPackedChebyshev, HalfMatrix, _packed_next_step
from newton_solver_fem._src.solvers.fem.packed_bsr import packed_aslinearoperator

# Rounding to half precision: 2^-11 relative in its normal range, 2^-25 absolute below it (spacing 2^-24).
# The float32 scaling before it adds at most 2^-21 relative.
HALF_RELATIVE, HALF_ABSOLUTE = 2.0**-11 + 2.0**-21, 2.0**-25
# Float32 tolerances of the original recurrence against its float64 oracle.
RTOL, ATOL = 2e-5, 2e-6


def dense(matrix, blocks=None):
    """The float64 dense form of ``matrix``, or of ``blocks`` in its structure."""
    offsets, columns = matrix.offsets.numpy(), matrix.columns.numpy()
    blocks = matrix.values.numpy() if blocks is None else blocks
    result = np.zeros((3 * matrix.nrow, 3 * matrix.ncol))
    for row in range(matrix.nrow):
        for block in range(offsets[row], offsets[row + 1]):
            column = columns[block]
            result[3 * row : 3 * row + 3, 3 * column : 3 * column + 3] += blocks[block]
    return result


def half_rounding(A):
    """Bound of |S H S - A| per entry: ``S`` from the diagonal blocks of the dense matrix ``A``."""
    n = A.shape[0] // 3
    diagonal = A.reshape(n, 3, n, 3)[np.arange(n), :, np.arange(n), :]
    scale = np.repeat(np.sqrt(np.abs(diagonal).reshape(n, 9).max(axis=1)), 3)
    return HALF_RELATIVE * np.abs(A) + HALF_ABSOLUTE * np.outer(scale, scale)


def assert_half_copy(half, scaled=None):
    """``half`` holds the rounded blocks of the current values of its matrix, in the scale of ``scaled``.

    ``scaled`` are the blocks whose diagonal gives the scale, by default the current values.
    """
    matrix = half.matrix
    rows = half.rows.numpy()
    columns = matrix.columns.numpy()[: rows.size]
    values = matrix.values.numpy()[: rows.size].astype(np.float64)
    source = values if scaled is None else np.asarray(scaled, dtype=np.float64)[: rows.size]
    scale = np.sqrt(np.abs(source[rows == columns]).reshape(-1, 9).max(axis=1))
    np.testing.assert_allclose(half.scale.numpy(), scale, rtol=2.0**-23)
    exact = values / (scale[rows] * scale[columns])[:, None, None]
    error = np.abs(half.values.numpy().astype(np.float64) - exact)
    np.testing.assert_array_equal(error <= HALF_RELATIVE * np.abs(exact) + HALF_ABSOLUTE, True)


def chebyshev_oracle(A, inverse, coefficients, rhs, degree):
    """The recurrence of ChebyshevJacobi in float64 for the dense matrix ``A``."""
    inverse = inverse.astype(np.float64)
    c = coefficients.astype(np.float64)
    rhs = rhs.astype(np.float64)
    direction = c[0] * np.einsum("nij,nj->ni", inverse, rhs)
    result = direction.copy()
    for k in range(1, degree):
        Az = (A @ result.ravel()).reshape(-1, 3)
        direction = c[2 * k] * direction + c[2 * k + 1] * np.einsum("nij,nj->ni", inverse, rhs - Az)
        result = result + direction
    return result


def assert_half_parity(fused, fusing, rhs, actual, expected):
    """``actual`` of ``fused`` and ``expected`` of the original recurrence are those of the matrices they multiply.

    Each is within the float32 tolerances of the float64 recurrence of its matrix: ``S H S`` when
    ``fusing``, else ``A``; ``S H S`` is within the half rounding of ``A`` in every entry.
    """
    A = dense(fused.matrix)
    inverse, coefficients = fused.inverse_diagonal.numpy(), fused.coefficients.numpy()
    multiplied = A
    if fusing:
        half = fused.half
        rows, columns = half.rows.numpy(), fused.matrix.columns.numpy()[: half.rows.size]
        scale = half.scale.numpy().astype(np.float64)
        multiplied = dense(
            fused.matrix, half.values.numpy().astype(np.float64) * (scale[rows] * scale[columns])[:, None, None]
        )
        np.testing.assert_array_equal(np.abs(multiplied - A) <= half_rounding(A), True)
    own = chebyshev_oracle(multiplied, inverse, coefficients, rhs, fused.degree)
    np.testing.assert_allclose(actual, own, rtol=RTOL, atol=ATOL)
    original = chebyshev_oracle(A, inverse, coefficients, rhs, fused.degree)
    np.testing.assert_allclose(expected, original, rtol=RTOL, atol=ATOL)


class FusedChebyshevTests(unittest.TestCase):
    def setUp(self):
        wp.init()
        self.device = wp.get_device(os.environ.get("NEWTON_TEST_DEVICE", "cpu"))
        self.rng = np.random.default_rng(819)
        self.n = 19
        raw = self.rng.normal(size=(3 * self.n, 3 * self.n))
        spd = raw.T @ raw + 10 * np.eye(3 * self.n)
        spd = (0.5 * (spd + spd.T)).astype(np.float32)
        blocks = spd.reshape(self.n, 3, self.n, 3).transpose(0, 2, 1, 3).copy()
        self.matrix = make_matrix(
            np.arange(self.n + 1) * self.n,
            np.tile(np.arange(self.n), self.n),
            blocks.reshape(-1, 3, 3),
            self.n,
            self.device,
        )
        self.half = HalfMatrix(self.matrix)
        self.half.write()
        self.inverse = wp.array(
            np.linalg.inv(blocks[np.arange(self.n), np.arange(self.n)]).astype(np.float32),
            dtype=wp.mat33,
            device=self.device,
        )

    def pair(self, degree, compact=True):
        operator = packed_aslinearoperator(self.matrix)
        reference = ChebyshevJacobi(operator, self.inverse, degree=degree, ratio=256.0, device=self.device)
        fused = FusedPackedChebyshev(
            operator, self.inverse, half=self.half, compact=compact, degree=degree, ratio=256.0, device=self.device
        )
        for obj in (reference, fused):
            obj.refresh(self.matrix)
        np.testing.assert_array_equal(reference.coefficients.numpy(), fused.coefficients.numpy())
        return reference, fused

    def test_half_copy_is_exactly_symmetric_and_within_half_rounding(self):
        assert_half_copy(self.half)
        half = self.half.values.numpy().reshape(self.n, self.n, 3, 3)
        np.testing.assert_array_equal(half.view(np.uint16), half.transpose(1, 0, 3, 2).view(np.uint16))
        with self.assertRaisesRegex(ValueError, "diagonal block"):
            HalfMatrix(make_matrix([0, 1, 2], [1, 0], np.ones((2, 3, 3)), 2, self.device))

    def test_even_odd_degrees_match_packed_unfused_and_float64_polynomial(self):
        wp.load_module(module=_packed_next_step.module, device="cpu")
        rhs = self.rng.normal(size=(self.n, 3)).astype(np.float32)
        r = wp.array(rhs, dtype=wp.vec3, device=self.device)
        expected, actual = wp.empty_like(r), wp.empty_like(r)
        for degree in (2, 3, 4, 5, 8):
            reference, fused = self.pair(degree)
            fusing = fused.can_fuse(r, actual)
            self.assertEqual(fusing, self.device.is_cuda)
            reference.matvec(r, expected, expected, 1.0, 0.0)
            fused.matvec(r, actual, actual, 1.0, 0.0)
            with self.subTest(degree=degree):
                assert_half_parity(fused, fusing, rhs, actual.numpy(), expected.numpy())
                self.assertGreater(float(np.sum(rhs.astype(np.float64) * actual.numpy())), 0.0)
            r.zero_()
            fused.matvec(r, actual, actual, 1.0, 0.0)
            np.testing.assert_array_equal(actual.numpy(), 0)
            r.assign(rhs)

    def test_original_affine_and_alias_rejections_are_unchanged(self):
        _, fused = self.pair(4)
        r = wp.ones(self.n, dtype=wp.vec3, device=self.device)
        out = wp.empty_like(r)
        for alpha, beta, z in ((0.5, 0, out), (1, 0.5, out), (1, 0, r)):
            with self.subTest(alpha=alpha, beta=beta), self.assertRaisesRegex(ValueError, "preconditioner form"):
                fused.matvec(r, out, z, alpha, beta)

    def test_cpu_unknown_full_and_gradient_fallbacks(self):
        r = wp.ones(self.n, dtype=wp.vec3, device=self.device)
        out = wp.empty_like(r)
        for compact in (False, True):
            reference, fused = self.pair(4, compact)
            if compact and self.device.is_cuda:
                r.requires_grad = True
            with patch.object(ChebyshevJacobi, "matvec", autospec=True, side_effect=ChebyshevJacobi.matvec) as fallback:
                fused.matvec(r, out, out, 1.0, 0.0)
                fallback.assert_called_once()
            r.requires_grad = False
            expected = wp.empty_like(r)
            reference.matvec(r, expected, expected, 1.0, 0.0)
            np.testing.assert_array_equal(out.numpy(), expected.numpy())
        _, fused = self.pair(4)
        fixed = wp.zeros(self.n, dtype=int, device=self.device)
        fused.refresh(self.matrix, fixed=fixed)
        self.assertFalse(fused.can_fuse(r, out))
        fused.refresh(self.matrix)
        with wp.Tape():
            self.assertFalse(fused.can_fuse(r, out))

    def test_rows_of_a_world_left_out_skip_their_products(self):
        if not self.device.is_cuda:
            self.skipTest("CUDA packed fusion")
        world = (np.arange(self.n) >= 10).astype(np.int32)
        # Rows of two worlds: no block couples them.
        values = self.matrix.values.numpy().reshape(self.n, self.n, 3, 3)
        values[world[:, None] != world[None, :]] = 0.0
        self.matrix.values.assign(values.reshape(-1, 3, 3))
        self.half.write()
        rhs = self.rng.normal(size=(self.n, 3)).astype(np.float32)
        rhs[world == 1] = 0.0
        r = wp.array(rhs, dtype=wp.vec3, device=self.device)
        row_world = wp.array(world, dtype=int, device=self.device)
        solving = wp.array([True, False], dtype=wp.bool, device=self.device)
        options = {"half": self.half, "compact": True, "ratio": 256.0, "device": self.device}
        for degree in (2, 5):
            full = FusedPackedChebyshev(packed_aslinearoperator(self.matrix), self.inverse, degree=degree, **options)
            skipping = FusedPackedChebyshev(
                packed_aslinearoperator(self.matrix, row_world=row_world, solving=solving),
                self.inverse,
                degree=degree,
                row_world=row_world,
                solving=solving,
                **options,
            )
            expected, actual = wp.empty_like(r), wp.empty_like(r)
            for preconditioner, result in ((full, expected), (skipping, actual)):
                preconditioner.refresh(self.matrix)
                self.assertTrue(preconditioner.can_fuse(r, result))
                preconditioner.matvec(r, result, result, 1.0, 0.0)
            with self.subTest(degree=degree):
                np.testing.assert_array_equal(actual.numpy().view(np.uint32), expected.numpy().view(np.uint32))

    def test_capture_replays_live_rhs_values_and_coefficients(self):
        if not self.device.is_cuda:
            self.skipTest("CUDA graph replay")
        r = wp.array(self.rng.normal(size=(self.n, 3)), dtype=wp.vec3, device=self.device)
        actual, expected = wp.empty_like(r), wp.empty_like(r)
        values, inverse = self.matrix.values.numpy(), self.inverse.numpy()
        for degree in (3, 4):
            reference, fused = self.pair(degree)
            fused.matvec(r, actual, actual, 1.0, 0.0)
            with wp.ScopedCapture(device=self.device) as capture:
                self.half.write()
                fused.refresh(self.matrix)
                fused.matvec(r, actual, actual, 1.0, 0.0)
            for scale in (1.0, 0.7, 2.0):
                self.matrix.values.assign(scale * values)
                self.inverse.assign(inverse / scale)
                rhs = self.rng.normal(size=(self.n, 3)).astype(np.float32)
                r.assign(rhs)
                reference.refresh(self.matrix)
                reference.matvec(r, expected, expected, 1.0, 0.0)
                wp.capture_launch(capture.graph)
                np.testing.assert_array_equal(reference.coefficients.numpy(), fused.coefficients.numpy())
                assert_half_copy(self.half)
                assert_half_parity(fused, True, rhs, actual.numpy(), expected.numpy())


if __name__ == "__main__":
    unittest.main()
