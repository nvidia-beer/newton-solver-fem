# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Compare Metal contact rows, compact pairs and overflow with serial Warp."""

import importlib.util
import sys
import unittest

import numpy as np
import warp as wp

from newton_solver_fem._src.solvers.neural_soft_optimizer.contact.detection import SurfaceContactDetector
from newton_solver_fem._src.solvers.neural_soft_optimizer.contact.surface import ContactSurface
from tests.test_dat_cut_surface import CutBody, _block, _quad
from tests.test_dat_detection import _rows, _sheet, _two_blocks


@unittest.skipUnless(
    sys.platform == "darwin" and importlib.util.find_spec("mlx") is not None,
    "Install the metal extra on Apple Silicon to run Metal tests.",
)
class TestMetalDetection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mlx.core as mx

        if not mx.metal.is_available():
            raise unittest.SkipTest("No Metal GPU is available.")
        from newton_solver_fem._src.solvers.neural_soft_optimizer.metal.detection import MetalDetector

        cls.mx = mx
        cls.metal = MetalDetector

    def check_sequence(self, surface, radius, positions, **capacities):
        serial = SurfaceContactDetector(surface, radius, **capacities)
        actual = SurfaceContactDetector(surface, radius, **capacities)
        gpu = self.metal(actual)
        sizes = []
        for x in positions:
            x = np.asarray(x, dtype=np.float32)
            serial.detect(wp.array(x, dtype=wp.vec3, device="cpu"))
            count = int(serial.pair_count.numpy()[0])
            sizes.append(count)
            expected = serial.pairs.numpy()[:count]
            if serial.overflow.numpy().any() or count > serial.pair_capacity:
                with self.assertRaisesRegex(RuntimeError, "overflow"):
                    gpu.detect(self.mx.array(x))
            else:
                result = gpu.detect(self.mx.array(x))
                self.assertEqual(result.dtype, self.mx.int32)
                self.assertEqual(result.shape, (count, 2))
                np.testing.assert_array_equal(np.asarray(result), expected)
                gpu.publish()
            # Overflow publishes before raising; a second publish must be harmless.
            gpu.publish()
            for field in ("reference", "vt_count", "ee_count", "pair_count", "overflow", "list_overflow"):
                np.testing.assert_array_equal(getattr(actual, field).numpy(), getattr(serial, field).numpy())
            np.testing.assert_array_equal(actual.pairs.numpy()[:count], expected)
            for kind in ("vt", "ee"):
                ids, counts = f"{kind}_pairs", f"{kind}_count"
                ref = _rows(getattr(serial, ids), getattr(serial, counts))
                got = _rows(getattr(actual, ids), getattr(actual, counts))
                for row, reference in zip(got, ref, strict=True):
                    np.testing.assert_array_equal(row, reference)
        return sizes

    def test_refit_across_folds_empty_frames_and_large_translations(self):
        rest, folded, tets = _sheet()
        surface = ContactSurface(tets, rest, device="cpu")
        sizes = self.check_sequence(surface, 0.008, [folded, rest, folded + [100.0, -70.0, 40.0], folded])
        self.assertEqual(sizes[1], 0)
        self.assertGreater(min(sizes[0], sizes[2]), 800)
        self.assertEqual(sizes[0], sizes[3])

    def test_dense_rows_are_neither_nearest_k_nor_limited_to_a_box_buffer(self):
        x, tets = _two_blocks()
        surface = ContactSurface(tets, x, device="cpu")
        sizes = self.check_sequence(surface, 0.12, [x], vt_capacity=256, ee_capacity=320)
        self.assertGreater(sizes[0], 60000)

    def test_overflow_keeps_lowest_ids_counts_exactly_and_fails_before_use(self):
        rest, folded, tets = _sheet()
        surface = ContactSurface(tets, rest, device="cpu")
        for vt, ee, capacity in ((2, 3, None), (128, 128, 17), (2, 3, 17)):
            with self.subTest(vt=vt, ee=ee, capacity=capacity):
                self.check_sequence(
                    surface, 0.016, [folded, folded], vt_capacity=vt, ee_capacity=ee, pair_capacity=capacity
                )

    def test_cut_proxy_surface_with_material_and_rest_filters(self):
        surface = CutBody(*_block()).cut(_quad(2, 0.073)).surface(rest_exclusion_radius=0.0005)
        x = surface.rest_positions.numpy()
        sizes = self.check_sequence(surface, 0.01, [x, x * 0.8], vt_capacity=384, ee_capacity=576)
        self.assertGreater(min(sizes), 0)

    def test_degenerate_primitives_and_strict_radius(self):
        x, tets = _two_blocks()
        surface = ContactSurface(tets, x, device="cpu")
        # Collapse each disconnected block to one point, separated by exactly
        # the radius or one FP32 step less. Every cross-block pair switches.
        x = np.zeros_like(x, dtype=np.float32)
        x[len(x) // 2 :, 0] = 0.125
        sizes = self.check_sequence(surface, 0.125, [x, np.nextafter(x, 0.0)], vt_capacity=256, ee_capacity=320)
        self.assertGreater(sizes[1], sizes[0] + 30000)


if __name__ == "__main__":
    unittest.main()
