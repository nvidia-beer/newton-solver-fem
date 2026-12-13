# SPDX-License-Identifier: Apache-2.0
"""Moving contact planes preserve common rotation and bound entire trajectories."""

import os
import unittest

import numpy as np
import warp as wp

from newton_solver_fem._src.cutting.contact_planes import (
    moving_edge_edge_fraction,
    moving_triangle_point_fraction,
    moving_triangle_point_fraction_with_clearance,
    moving_triangle_point_fraction_with_overlap,
)

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")


@wp.kernel
def evaluate_plane(
    points: wp.array[wp.vec3],
    motion: wp.array[wp.vec3],
    sign: float,
    tolerance: float,
    overlap: float,
    clearance: float,
    result: wp.array[float],
):
    valid, fraction = moving_triangle_point_fraction(
        points[0], motion[0], points[1], motion[1], points[2], motion[2], points[3], motion[3], sign, tolerance
    )
    if overlap >= 0.0:
        valid, fraction = moving_triangle_point_fraction_with_overlap(
            points[0],
            motion[0],
            points[1],
            motion[1],
            points[2],
            motion[2],
            points[3],
            motion[3],
            sign,
            tolerance,
            overlap,
        )
    if clearance >= 0.0:
        valid, fraction = moving_triangle_point_fraction_with_clearance(
            points[0],
            motion[0],
            points[1],
            motion[1],
            points[2],
            motion[2],
            points[3],
            motion[3],
            sign,
            tolerance,
            clearance,
        )
    result[0] = float(valid)
    result[1] = fraction


@wp.kernel
def evaluate_edges(
    points: wp.array[wp.vec3],
    motion: wp.array[wp.vec3],
    sign: float,
    tolerance: float,
    overlap: float,
    result: wp.array[float],
):
    valid, fraction = moving_edge_edge_fraction(
        points[0],
        motion[0],
        points[1],
        motion[1],
        points[2],
        motion[2],
        points[3],
        motion[3],
        sign,
        tolerance,
        overlap,
    )
    result[0] = float(valid)
    result[1] = fraction


class TestMovingContactPlane(unittest.TestCase):
    @staticmethod
    def points():
        return np.array([(0.5, 0.5, 0), (0, 0, 0), (1, 0, 0), (0, 1, 0)], dtype=np.float32)

    def fraction(self, points, motion, *, sign=1.0, tolerance=0.0, overlap=-1.0, clearance=-1.0):
        result = wp.zeros(2, dtype=float, device=DEVICE)
        wp.launch(
            evaluate_plane,
            1,
            inputs=[
                wp.array(points, dtype=wp.vec3, device=DEVICE),
                wp.array(motion, dtype=wp.vec3, device=DEVICE),
                sign,
                tolerance,
                overlap,
                clearance,
                result,
            ],
            device=DEVICE,
        )
        valid, fraction = result.numpy()
        return int(valid), float(fraction)

    def test_common_rotation_of_touching_point_is_unrestricted(self):
        points = self.points()
        angle = 0.5
        rotation = np.array(
            [(1, 0, 0), (0, np.cos(angle), -np.sin(angle)), (0, np.sin(angle), np.cos(angle))], dtype=np.float32
        )
        motion = points @ rotation.T - points
        for sign in (1.0, -1.0):
            with self.subTest(sign=sign):
                self.assertEqual(self.fraction(points, motion, sign=sign), (1, 1.0))

    def test_common_affine_shear_and_translation_is_unrestricted(self):
        points = self.points()
        motion = np.zeros_like(points)
        motion[:, 2] = 0.25 * points[:, 0] + 0.5 * points[:, 1]
        motion += np.array((0.125, -0.25, 0.5), dtype=np.float32)
        self.assertEqual(self.fraction(points, motion), (1, 1.0))

    def test_area_collapse_is_limited_before_degeneracy(self):
        points = self.points()
        motion = np.zeros_like(points)
        motion[:, 0] = -2.0 * points[:, 0]
        valid, fraction = self.fraction(points, motion)
        self.assertEqual(valid, 1)
        self.assertAlmostEqual(fraction, 0.9 * (1.0 - 1.0e-4) / 2.0, delta=2.0e-7)
        self.assertGreater(1.0 - 2.0 * fraction, 1.0e-4)

    def test_positive_endpoint_does_not_hide_interior_crossing(self):
        points = self.points()
        points[0] = (0, 0, 0.16)
        motion = np.zeros_like(points)
        motion[0] = (0, -1, -1)
        motion[3] = (0, 0, 1)
        # Signed volume is t^2 - t + 0.16: positive at both endpoints,
        # negative between its roots 0.2 and 0.8.
        valid, fraction = self.fraction(points, motion)
        self.assertEqual(valid, 1)
        self.assertAlmostEqual(fraction, 0.18, delta=2.0e-7)

    def test_inward_motion_is_bounded_by_distance_not_velocity_tolerance(self):
        points = self.points()
        motion = np.zeros_like(points)
        motion[0, 2] = -1.0e-4
        self.assertEqual(self.fraction(points, motion), (1, 0.0))
        valid, fraction = self.fraction(points, motion, tolerance=1.0e-6)
        self.assertEqual(valid, 1)
        self.assertEqual(fraction, 0.0)

    def test_tiny_positive_gap_cannot_spend_initial_geometry_tolerance(self):
        points = self.points()
        points[0, 2] = 1.0e-8
        motion = np.zeros_like(points)
        motion[0, 2] = -2.0e-8
        valid, fraction = self.fraction(points, motion, tolerance=1.0e-6)
        self.assertEqual(valid, 1)
        self.assertAlmostEqual(fraction, 0.45, delta=2.0e-7)
        self.assertGreater(float(points[0, 2] + fraction * motion[0, 2]), 0.0)

    def test_existing_overlap_cannot_accumulate_across_calls(self):
        points = self.points()
        points[0, 2] = -2.5e-7
        motion = np.zeros_like(points)
        motion[0, 2] = -2.5e-7
        for _ in range(4):
            valid, fraction = self.fraction(points, motion, tolerance=1.0e-6)
            self.assertEqual((valid, fraction), (1, 0.0))
            points += fraction * motion

    def test_absolute_overlap_budget_is_not_renewed_across_calls(self):
        points = self.points()
        motion = np.zeros_like(points)
        budget = float(np.float32(2.5e-7))
        motion[0, 2] = -0.75 * budget
        for _ in range(24):
            valid, fraction = self.fraction(points, motion, tolerance=1.0e-6, overlap=budget)
            self.assertEqual(valid, 1)
            points += fraction * motion
            self.assertGreaterEqual(float(points[0, 2]), -budget)
        self.assertLess(fraction, 1.0e-5)

    def test_absolute_budget_admits_float32_common_rotation_with_translation(self):
        angle = 0.08
        rotation = np.array(
            [(1, 0, 0), (0, np.cos(angle), -np.sin(angle)), (0, np.sin(angle), np.cos(angle))], dtype=np.float32
        )
        for gap in (0.0, 1.0e-8):
            points = self.points()
            points[0, 2] = gap
            motion = points @ rotation.T + np.array((0.02, 0.01, 0.03), dtype=np.float32) - points
            # Rounded positions and motion introduce ~2.4 nm of actual closing
            # at gap=0. A stable oriented plane bounds this drift absolutely.
            for sign in (1.0, -1.0):
                with self.subTest(gap=gap, sign=sign):
                    self.assertEqual(
                        self.fraction(points, motion, sign=sign, tolerance=4.8e-7, overlap=1.2e-7), (1, 1.0)
                    )

    def test_absolute_budget_remains_a_distance_bound_during_area_shrink(self):
        points = self.points()
        motion = np.zeros_like(points)
        motion[:, 0] = -0.5 * points[:, 0]
        motion[0, 2] = -2.0e-6
        valid, fraction = self.fraction(points, motion, tolerance=4.0e-6, overlap=1.0e-6)
        self.assertEqual(valid, 1)
        self.assertAlmostEqual(fraction, 0.45, delta=2.0e-7)
        for time in np.linspace(0.0, fraction, 101):
            p, a, b, c = points.astype(np.float64) + time * motion
            normal = np.cross(b - a, c - a)
            self.assertGreaterEqual(float(np.dot(normal, p - a) / np.linalg.norm(normal)), -1.0e-6)

    def test_absolute_budget_does_not_hide_initial_excess_overlap(self):
        points = self.points()
        points[0, 2] = -5.0e-7
        self.assertEqual(self.fraction(points, np.zeros_like(points), tolerance=1.0e-6, overlap=2.5e-7), (1, 0.0))
        self.assertEqual(self.fraction(points, np.zeros_like(points), tolerance=1.0e-6, overlap=2.0e-6), (0, 0.0))

    def test_positive_clearance_stops_before_width_collapse(self):
        points = self.points()
        points[0, 2] = 1.0
        motion = np.zeros_like(points)
        motion[0, 2] = -2.0
        valid, fraction = self.fraction(points, motion, clearance=0.2)
        self.assertEqual(valid, 1)
        self.assertAlmostEqual(fraction, 0.36, delta=2.0e-7)
        self.assertGreater(float(points[0, 2] + fraction * motion[0, 2]), 0.2)

    def test_positive_clearance_accounts_for_normal_growth(self):
        points = self.points()
        points[0] = (0.0, 0.0, 1.0)
        motion = np.zeros_like(points)
        motion[3, 2] = 10.0
        # Signed volume and projected normal area both remain 1, but the
        # actual distance is 1/sqrt(1+100*t^2). A lower normal bound would
        # incorrectly certify the full step against clearance=0.5.
        valid, fraction = self.fraction(points, motion, clearance=0.5)
        self.assertEqual(valid, 1)
        self.assertAlmostEqual(fraction, 0.09, delta=2.0e-7)
        for time in np.linspace(0.0, fraction, 101):
            p, a, b, c = points.astype(np.float64) + time * motion
            normal = np.cross(b - a, c - a)
            self.assertGreater(float(np.dot(normal, p - a) / np.linalg.norm(normal)), 0.5)

    def test_large_width_witness_permits_common_rotation(self):
        points = self.points()
        points[0, 2] = 0.01
        angle = 0.08
        rotation = np.array(
            [(1, 0, 0), (0, np.cos(angle), -np.sin(angle)), (0, np.sin(angle), np.cos(angle))], dtype=np.float32
        )
        motion = points @ rotation.T - points
        self.assertEqual(self.fraction(points, motion, tolerance=1.0e-6, clearance=2.0e-6), (1, 1.0))

    def test_positive_clearance_requires_an_initial_width_margin(self):
        points = self.points()
        points[0, 2] = 0.2
        self.assertEqual(self.fraction(points, np.zeros_like(points), clearance=0.2), (0, 0.0))
        self.assertEqual(self.fraction(points, np.zeros_like(points), clearance=0.3), (0, 0.0))

    def test_rotation_with_small_actual_closing_is_not_certified_as_common_motion(self):
        points = self.points()
        motion = np.zeros_like(points)
        motion[:, 2] = 0.25 * points[:, 1]
        motion[0, 2] -= 1.0e-5
        valid, fraction = self.fraction(points, motion, tolerance=1.0e-7)
        self.assertEqual(valid, 1)
        self.assertEqual(fraction, 0.0)

    def test_distance_tolerance_remains_bounded_when_triangle_area_shrinks(self):
        points = self.points()
        points[0, 2] = -5.0e-7
        motion = np.zeros_like(points)
        motion[:, 0] = -0.5 * points[:, 0]
        valid, fraction = self.fraction(points, motion, tolerance=1.0e-6)
        self.assertEqual(valid, 1)
        self.assertEqual(fraction, 1.0)
        for time in np.linspace(0.0, fraction, 101):
            p, a, b, c = points.astype(np.float64) + time * motion
            normal = np.cross(b - a, c - a)
            distance = np.dot(normal, p - a) / np.linalg.norm(normal)
            self.assertGreaterEqual(distance, float(points[0, 2]))

    def test_invalid_initial_side_or_degenerate_triangle_fails_closed(self):
        points = self.points()
        points[0, 2] = -2.0e-6
        self.assertEqual(self.fraction(points, np.zeros_like(points), tolerance=1.0e-6), (0, 0.0))
        points = self.points()
        points[3] = points[2]
        self.assertEqual(self.fraction(points, np.zeros_like(points)), (0, 0.0))

    def test_nonfinite_motion_fails_closed(self):
        points = self.points()
        motion = np.zeros_like(points)
        motion[0, 0] = np.nan
        self.assertEqual(self.fraction(points, motion), (0, 0.0))


class TestMovingEdgePlane(unittest.TestCase):
    @staticmethod
    def points(gap=0.1):
        return np.array([(-1, 0, gap / 2), (1, 0, gap / 2), (0, -1, -gap / 2), (0, 1, -gap / 2)], dtype=np.float32)

    def fraction(self, points, motion, *, sign=1.0, tolerance=0.0, overlap=0.0):
        result = wp.zeros(2, dtype=float, device=DEVICE)
        wp.launch(
            evaluate_edges,
            1,
            inputs=[
                wp.array(points, dtype=wp.vec3, device=DEVICE),
                wp.array(motion, dtype=wp.vec3, device=DEVICE),
                sign,
                tolerance,
                overlap,
                result,
            ],
            device=DEVICE,
        )
        valid, fraction = result.numpy()
        return int(valid), float(fraction)

    def test_common_rotation_preserves_a_positive_edge_gap(self):
        points = self.points()
        angle = 0.4
        rotation = np.array(
            [(1, 0, 0), (0, np.cos(angle), -np.sin(angle)), (0, np.sin(angle), np.cos(angle))], dtype=np.float32
        )
        motion = points @ rotation.T + np.array((0.02, -0.01, 0.03), dtype=np.float32) - points
        self.assertEqual(self.fraction(points, motion), (1, 1.0))

    def test_crossing_edges_stop_at_the_initial_signed_gap(self):
        points = self.points()
        motion = np.zeros_like(points)
        motion[:2, 2], motion[2:, 2] = -0.1, 0.1
        valid, fraction = self.fraction(points, motion)
        self.assertEqual(valid, 1)
        self.assertAlmostEqual(fraction, 0.45, delta=2.0e-7)
        self.assertEqual(self.fraction(points, motion, sign=-1.0), (0, 0.0))

    def test_positive_final_gap_does_not_hide_interior_edge_crossing(self):
        points = np.array([(-0.5, 0.5, 0.16), (0.5, 0.5, 0.16), (0, 0, 0), (0, 1, 0)], dtype=np.float32)
        motion = np.array([(0, -1, -0.5), (0, -1, -0.5), (0, 0, 0), (0, 0, 1)], dtype=np.float32)
        # Cross-normal signed volume is t^2-t+0.16. At its first root,
        # t=0.2, the intersection lies inside BOTH finite edges.
        valid, fraction = self.fraction(points, motion)
        self.assertEqual(valid, 1)
        self.assertAlmostEqual(fraction, 0.18, delta=2.0e-7)

    def test_cross_normal_collapse_fails_before_parallel_edges(self):
        points = self.points()
        motion = np.zeros_like(points)
        motion[3, 1] = -4.0
        valid, fraction = self.fraction(points, motion)
        self.assertEqual(valid, 1)
        self.assertAlmostEqual(fraction, 0.9 * (1.0 - 1.0e-4) / 2.0, delta=2.0e-7)

    def test_explicit_orientation_prevents_renewing_overlap_after_crossing(self):
        points = self.points(gap=0.0)
        motion = np.zeros_like(points)
        motion[:2, 2], motion[2:, 2] = -1.0e-6, 1.0e-6
        for _ in range(8):
            valid, fraction = self.fraction(points, motion, tolerance=4.0e-6, overlap=1.0e-6)
            self.assertEqual(valid, 1)
            points += fraction * motion
            self.assertGreaterEqual(float(points[0, 2] - points[2, 2]), -1.000001e-6)
        self.assertLess(fraction, 1.0e-5)

    def test_parallel_edges_require_a_different_certificate(self):
        points = self.points()
        points[3] = points[2] + np.array((1.0, 0.0, 0.0), dtype=np.float32)
        self.assertEqual(self.fraction(points, np.zeros_like(points)), (0, 0.0))


if __name__ == "__main__":
    unittest.main()
