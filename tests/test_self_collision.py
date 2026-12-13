# SPDX-License-Identifier: Apache-2.0
"""Embedded collision guards preserve shared motion and prevent crossings."""

import os
import unittest
from types import SimpleNamespace

import numpy as np
import warp as wp

from newton_solver_fem._src.cutting.self_collision import CutSelfCollision, closest_segment_parameters

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")


@wp.kernel
def segment_parameters(points: wp.array[wp.vec3], result: wp.array[wp.vec2]):
    result[0] = closest_segment_parameters(points[0], points[1], points[2], points[3])


def make_guard(
    points,
    *,
    radius=1.0,
    inverse_mass=None,
    bindings=None,
    active=None,
    node_components=None,
    translation_axes=(True, True, True),
):
    q = wp.array(np.asarray(points, dtype=np.float32), dtype=wp.vec3, device=DEVICE)
    vertex_count = len(points) if bindings is None else len(bindings)
    nodes = np.zeros((vertex_count, 4), dtype=np.int32)
    weights = np.zeros((vertex_count, 4), dtype=np.float32)
    if bindings is None:
        nodes[:, 0] = np.arange(vertex_count)
        weights[:, 0] = 1.0
    else:
        for vertex, row in enumerate(bindings):
            for index, (node, weight) in enumerate(row):
                nodes[vertex, index], weights[vertex, index] = node, weight
    capacity = vertex_count // 3
    surface = SimpleNamespace(
        vertex_nodes=wp.array(nodes, dtype=int, device=DEVICE),
        weights=wp.array(weights, dtype=wp.vec4, device=DEVICE),
        components=wp.zeros(capacity, dtype=int, device=DEVICE),
        count=wp.array([capacity if active is None else active], dtype=int, device=DEVICE),
    )
    ids = wp.array(np.arange(vertex_count), dtype=int, device=DEVICE)
    inverse = wp.array(np.ones(len(points)) if inverse_mass is None else inverse_mass, dtype=float, device=DEVICE)
    components = None if node_components is None else wp.array(node_components, dtype=int, device=DEVICE)
    return CutSelfCollision(
        surface, ids, inverse, radius, particle_q=q, node_components=components, translation_axes=translation_axes
    ), q


def opposing_triangles(gap):
    return np.array(
        [(0, 0, gap / 2), (0, 1, gap / 2), (1, 0, gap / 2), (0, 0, -gap / 2), (1, 0, -gap / 2), (0, 1, -gap / 2)],
        dtype=np.float32,
    )


def trial(guard, previous, delta, dt=0.01):
    candidate = wp.array(previous.numpy() + delta, dtype=wp.vec3, device=DEVICE)
    velocity = wp.full(len(previous), value=wp.vec3(123.0), dtype=wp.vec3, device=DEVICE)
    guard.truncate(previous, candidate, velocity, dt)
    return candidate.numpy(), velocity.numpy(), float(guard.alpha.numpy()[0])


class TestCutSelfCollision(unittest.TestCase):
    def test_disjoint_swept_boxes_skip_safe_parallel_motion(self):
        points = opposing_triangles(0.01)
        guard, previous = make_guard(points, radius=0.03)
        motion = np.tile(np.array([10.0, 0.0, 0.0], dtype=np.float32), (6, 1))
        motion[:3, 1], motion[3:, 1] = 0.005, -0.005
        accepted, _, alpha = trial(guard, previous, motion)
        self.assertEqual(alpha, 1.0)
        np.testing.assert_allclose(accepted, points + motion, atol=1e-6)
        # The old BVH query still includes this pair. Its complete relative
        # trajectories are separated in z, so no VT/EE checks are needed.
        np.testing.assert_array_equal(guard.counters.numpy(), 0)

    def test_swept_boxes_retain_crossing_with_separate_endpoints(self):
        points = opposing_triangles(0.01)
        guard, previous = make_guard(points, radius=0.03)
        motion = np.zeros_like(points)
        motion[:3, 2], motion[3:, 2] = -0.008, 0.008
        # Each endpoint configuration is disjoint, but the faces cross
        # halfway through the full proposed trajectories.
        accepted, _, alpha = trial(guard, previous, motion)
        self.assertAlmostEqual(alpha, 0.5625, delta=1e-6)
        self.assertGreater(accepted[:3, 2].min(), accepted[3:, 2].max())
        self.assertGreater(guard.counters.numpy()[0], 0)
        self.assertEqual(guard.counters.numpy()[2], 0)

    def test_swept_boxes_keep_reference_and_sub_epsilon_contacts(self):
        for gap in (0.0, 1e-7):
            with self.subTest(gap=gap):
                points = opposing_triangles(gap)
                guard, previous = make_guard(points, radius=0.03)
                motion = np.zeros_like(points)
                motion[:3, 0], motion[3:, 0] = 0.001, -0.001
                accepted, _, alpha = trial(guard, previous, motion)
                self.assertEqual(alpha, 1.0)
                np.testing.assert_allclose(accepted, points + motion, atol=1e-7)
                self.assertGreater(guard.counters.numpy()[0], 0)
                self.assertEqual(guard.counters.numpy()[2], 0)

    def test_swept_pruning_cannot_bypass_nonfinite_preflight(self):
        points = opposing_triangles(0.01)
        guard, previous = make_guard(points, radius=0.03)
        motion = np.zeros_like(points)
        motion[0, 0] = np.nan
        accepted, velocity, alpha = trial(guard, previous, motion)
        self.assertEqual(alpha, 0.0)
        np.testing.assert_array_equal(accepted, points)
        np.testing.assert_array_equal(velocity, 0.0)
        self.assertGreater(guard.counters.numpy()[2], 0)

    def test_internal_contact_preserves_mass_weighted_translation(self):
        points = opposing_triangles(0.01)
        inverse = np.array([1.0] * 3 + [0.5] * 3, dtype=np.float32)
        guard, previous = make_guard(points, inverse_mass=inverse)
        motion = np.tile(np.array([0.03, -0.02, 0.01], dtype=np.float32), (6, 1))
        motion[:3, 2] -= 0.05
        motion[3:, 2] += 0.05
        accepted, velocity, alpha = trial(guard, previous, motion)
        mass = 1.0 / inverse
        common = mass @ motion / mass.sum()
        self.assertLess(alpha, 1.0)
        self.assertGreater(accepted[:3, 2].min(), accepted[3:, 2].max())
        np.testing.assert_allclose(mass @ (accepted - points) / mass.sum(), common, atol=1e-7)
        np.testing.assert_allclose(velocity, (accepted - points) / 0.01, atol=1e-6)

    def test_fixed_interior_veto_and_unused_reserve_translation(self):
        points = np.vstack((opposing_triangles(0.01), [[2, 2, 2]])).astype(np.float32)
        bindings = [[(index, 1.0)] for index in range(6)]
        inverse = np.array([1.0] * 6 + [0.0], dtype=np.float32)
        motion = np.tile(np.array([0.03, 0, 0], dtype=np.float32), (7, 1))
        motion[:3, 2], motion[3:6, 2] = -0.05, 0.05
        for labels, preserves in ((None, False), ([0] * 7, False), ([0] * 6 + [-1], True)):
            with self.subTest(labels=labels):
                guard, previous = make_guard(points, inverse_mass=inverse, bindings=bindings, node_components=labels)
                accepted, velocity, alpha = trial(guard, previous, motion)
                self.assertLess(alpha, 1.0)
                expected = 0.03 if preserves else 0.03 * alpha
                np.testing.assert_allclose(accepted[:6, 0] - points[:6, 0], expected, atol=1e-7)
                np.testing.assert_array_equal(accepted[6], points[6])
                np.testing.assert_array_equal(velocity[6], 0.0)

    def test_external_plane_axis_mask_preserves_only_tangential_translation(self):
        points = opposing_triangles(0.01)
        guard, previous = make_guard(points, translation_axes=(True, True, False))
        motion = np.tile(np.array([0.03, -0.02, -0.01], dtype=np.float32), (6, 1))
        motion[:3, 2] -= 0.05
        motion[3:, 2] += 0.05
        accepted, _, alpha = trial(guard, previous, motion)
        expected = motion.mean(axis=0)
        expected[2] *= alpha
        np.testing.assert_allclose((accepted - points).mean(axis=0), expected, atol=1e-7)
        self.assertGreater(accepted[:3, 2].min(), accepted[3:, 2].max())

    def test_unqueried_motion_cap_applies_to_relative_motion(self):
        points = opposing_triangles(1.0)
        guard, previous = make_guard(points, radius=0.03)
        motion = np.tile(np.array([10.0, 0, 0], dtype=np.float32), (6, 1))
        motion[:3, 1], motion[3:, 1] = 0.1, -0.1
        accepted, _, alpha = trial(guard, previous, motion)
        self.assertAlmostEqual(alpha, 0.135, delta=1e-6)
        np.testing.assert_allclose((accepted - points).mean(axis=0), [10, 0, 0], atol=1e-7)
        relative = accepted - points - np.array([10, 0, 0])
        self.assertLessEqual(np.linalg.norm(relative, axis=1).max(), 0.0135001)
        self.assertEqual(guard.counters.numpy()[2], 0)

    def test_no_surface_overflow_fails_closed(self):
        points = np.array([[3e38, 0, 0]], dtype=np.float32)
        guard, previous = make_guard(points, bindings=[])
        candidate = wp.array([[-3e38, 0, 0]], dtype=wp.vec3, device=DEVICE)
        velocity = wp.zeros(1, dtype=wp.vec3, device=DEVICE)
        guard.truncate(previous, candidate, velocity, 0.01)
        np.testing.assert_array_equal(candidate.numpy(), points)
        np.testing.assert_array_equal(velocity.numpy(), 0.0)
        self.assertEqual(float(guard.alpha.numpy()[0]), 0.0)
        self.assertGreater(guard.counters.numpy()[2], 0)

    def test_nearly_parallel_segments_retain_exact_endpoint_contact(self):
        # Full-resolution cut-face edges produced an artificial 7.8e-7 gap
        # from the interior formula even though both segments share endpoint 1.
        for points in (
            [
                (4.2915458e-6, -0.019498335, 0.48490205),
                (4.2915326e-6, -0.052519109, 0.48975819),
                (4.2915394e-6, -0.017919455, 0.48442414),
                (4.2915326e-6, -0.052519109, 0.48975819),
            ],
            [
                (4.2915121e-6, 0.096323393, 0.27800259),
                (4.2915794e-6, 0.10330573, 0.25613388),
                (4.2915344e-6, 0.096284874, 0.27834204),
                (4.2915794e-6, 0.10330573, 0.25613388),
            ],
        ):
            with self.subTest(points=points):
                positions = wp.array(points, dtype=wp.vec3, device=DEVICE)
                result = wp.zeros(1, dtype=wp.vec2, device=DEVICE)
                wp.launch(segment_parameters, 1, inputs=[positions, result], device=DEVICE)
                np.testing.assert_array_equal(result.numpy()[0], [1.0, 1.0])

    def test_separated_faces_stop_before_crossing(self):
        guard, previous = make_guard(opposing_triangles(0.1))
        delta = np.zeros((6, 3), dtype=np.float32)
        delta[:3, 2], delta[3:, 2] = -0.1, 0.1
        accepted, velocity, alpha = trial(guard, previous, delta)
        self.assertAlmostEqual(alpha, 0.45, delta=1e-5)
        self.assertGreater(accepted[:3, 2].min(), accepted[3:, 2].max())
        np.testing.assert_allclose(velocity, alpha * delta / 0.01, atol=1e-6)
        self.assertEqual(guard.counters.numpy()[2], 0)

    def test_fresh_cut_lips_translate_and_open_but_cannot_close(self):
        for opening in (0.0, 0.01, -0.01):
            with self.subTest(opening=opening):
                guard, previous = make_guard(opposing_triangles(0.0))
                delta = np.tile(np.array((0.02, 0.03, 0.04), dtype=np.float32), (6, 1))
                delta[:3, 2] += opening
                delta[3:, 2] -= opening
                accepted, _, alpha = trial(guard, previous, delta)
                if opening >= 0.0:
                    self.assertEqual(alpha, 1.0)
                else:
                    self.assertLess(alpha, 1.0e-4)
                    self.assertGreaterEqual(accepted[:3, 2].min() - accepted[3:, 2].max(), -1.0e-6)
                center = delta.mean(axis=0)
                np.testing.assert_allclose(accepted, previous.numpy() + center + alpha * (delta - center), atol=1e-7)
                self.assertEqual(guard.counters.numpy()[2], 0)

    def test_repeated_sub_tolerance_closing_cannot_accumulate_penetration(self):
        for gap in (0.0, 1.0e-7):
            with self.subTest(gap=gap):
                guard, previous = make_guard(opposing_triangles(gap), radius=0.03)
                motion = np.zeros((6, 3), dtype=np.float32)
                motion[:3, 2], motion[3:, 2] = -1.8e-7, 1.8e-7
                for _ in range(24):
                    accepted, _, _ = trial(guard, previous, motion)
                    signed_gap = accepted[:3, 2].min() - accepted[3:, 2].max()
                    self.assertGreaterEqual(signed_gap, -1.20001e-7)
                    self.assertEqual(guard.counters.numpy()[2], 0)
                    previous = wp.array(accepted, dtype=wp.vec3, device=DEVICE)

    def test_differently_triangulated_touching_lips_accept_common_rotation(self):
        points = np.array(
            [[0.4, 0.3, 0], [0.4, 0.4, 0], [0.5, 0.3, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32
        )
        angle = 0.08
        rotation = np.array(
            [[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]], dtype=np.float32
        )
        destination = points @ rotation.T + np.array([0.02, 0.01, 0.03], dtype=np.float32)
        guard, previous = make_guard(points)
        accepted, _, alpha = trial(guard, previous, destination - points)
        self.assertEqual(alpha, 1.0)
        self.assertEqual(guard.counters.numpy()[2], 0)
        np.testing.assert_allclose(accepted, destination, atol=1.0e-7)

    def test_tolerated_perpendicular_seam_overlap_remains_admissible(self):
        points = np.array(
            [[0, -0.25, -1], [0, 0.25, -1], [0, 0, 1], [0, -1, 0], [1, 0, 0], [0, 1, 0]],
            dtype=np.float32,
        )
        guard, previous = make_guard(points, radius=0.03)
        motion = np.zeros_like(points)
        motion[:3, 0] = 6e-8
        accepted, _, alpha = trial(guard, previous, motion)
        self.assertEqual(alpha, 1.0)
        previous = wp.array(accepted, dtype=wp.vec3, device=DEVICE)
        stationary, _, alpha = trial(guard, previous, np.zeros_like(points))
        self.assertEqual(alpha, 1.0)
        np.testing.assert_array_equal(stationary, accepted)
        # Face-depth can be large here, but separating-plane penetration is
        # bounded by the same absolute 120nm budget on every accepted call,
        # apart from storage roundoff in the common translation.
        for _ in range(24):
            accepted, _, _ = trial(guard, previous, motion)
            self.assertLessEqual(accepted[:3, 0].max() - accepted[3, 0], 1.20001e-7)
            self.assertEqual(guard.counters.numpy()[2], 0)
            previous = wp.array(accepted, dtype=wp.vec3, device=DEVICE)
        invalid = points.copy()
        invalid[:3, 0] = 2e-6
        previous = wp.array(invalid, dtype=wp.vec3, device=DEVICE)
        _, _, alpha = trial(guard, previous, np.zeros_like(points))
        self.assertEqual(alpha, 0.0)
        self.assertGreater(guard.counters.numpy()[2], 0)

    def test_initial_seam_roundoff_above_new_overlap_budget_cannot_worsen(self):
        reference = np.array(
            [[0, -0.25, -1], [0, 0.25, -1], [0, 0, 1], [0, -1, 0], [1, 0, 0], [0, 1, 0]],
            dtype=np.float32,
        )
        guard, _ = make_guard(reference, radius=0.03)
        points = reference.copy()
        # Initial overlap is inside the 480nm classification band, but above
        # the 120nm budget for new closing. It cannot acquire another budget.
        points[:3, 0] = 3e-7
        previous = wp.array(points, dtype=wp.vec3, device=DEVICE)
        for displacement, expected_alpha in ((0.0, 1.0), (-1e-7, 1.0), (1e-7, 0.0)):
            with self.subTest(displacement=displacement):
                motion = np.zeros_like(points)
                motion[:3, 0] = displacement
                accepted, _, alpha = trial(guard, previous, motion)
                self.assertEqual(alpha, expected_alpha)
                self.assertEqual(guard.counters.numpy()[2], 0)
                self.assertLessEqual(float(accepted[:3, 0].max() - accepted[3, 0]), 3.000001e-7)
        points[:3, 0] = 2e-6
        previous = wp.array(points, dtype=wp.vec3, device=DEVICE)
        _, _, alpha = trial(guard, previous, np.zeros_like(points))
        self.assertEqual(alpha, 0.0)
        self.assertGreater(guard.counters.numpy()[2], 0)

    def test_cut_lip_edges_use_their_actual_moving_cross_plane(self):
        # Two cut-face edges move apart even though a fixed supporting plane
        # limits the whole step. The actual edge coplanarity cubic has no
        # positive root in this trajectory.
        points = np.array(
            [
                [4.992211415810743e-06, 0.13409753143787384, 0.49284088611602783],
                [4.991891273675719e-06, 0.14863121509552002, 0.492646723985672],
                [4.9918903641810175e-06, 0.15066349506378174, 0.48972946405410767],
                [4.991863988834666e-06, 0.14863121509552002, 0.492646723985672],
                [4.991848072677385e-06, 0.15054135024547577, 0.4922652840614319],
                [4.991873083781684e-06, 0.150533989071846, 0.4932931661605835],
            ],
            dtype=np.float32,
        )
        motion = np.array(
            [
                [1.699055064818822e-05, 5.834607691213023e-06, -0.0047322348691523075],
                [4.854625217376451e-07, 1.0531624866416678e-05, -0.004732411354780197],
                [3.446899299319739e-08, 1.068208621290978e-05, -0.004732370376586914],
                [-5.222846084507182e-07, 5.476819751493167e-06, -0.004732707515358925],
                [6.280965862970334e-07, 5.588739441009238e-06, -0.004732699133455753],
                [2.0642363551814924e-07, 5.634148692479357e-06, -0.004732718225568533],
            ],
            dtype=np.float32,
        )
        guard, previous = make_guard(points, radius=0.03)
        accepted, _, alpha = trial(guard, previous, motion)
        self.assertEqual(alpha, 1.0)
        self.assertEqual(guard.counters.numpy()[2], 0)
        np.testing.assert_allclose(accepted, points + motion, atol=1e-7)

    def test_bent_reference_lip_seam_keeps_its_outward_opening_plane(self):
        # A world-space cut through already deformed FEM cells becomes mildly
        # bent when its embeddings are evaluated in canonical rest positions.
        # Reference adjacency and opposing winding still identify its sides.
        reference = np.array(
            [[-8e-7, -1, 0], [0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 0, 0], [0, 0, 1]],
            dtype=np.float32,
        )
        guard, _ = make_guard(reference, radius=0.03)
        points = reference.copy()
        points[:, 0] = 0.0
        previous = wp.array(points, dtype=wp.vec3, device=DEVICE)
        guard.rebuild(previous)
        motion = np.tile(np.array([0, 0, -0.004], dtype=np.float32), (6, 1))
        motion[:3, 0], motion[3:, 0] = -2e-5, 2e-5
        accepted, _, alpha = trial(guard, previous, motion)
        self.assertEqual(alpha, 1.0)
        self.assertEqual(guard.counters.numpy()[2], 0)
        np.testing.assert_allclose(accepted, points + motion, atol=1e-7)

    def test_material_side_survives_bending_and_topology_rebuild(self):
        points = np.array(
            [[0.4, 0.3, 0], [0.4, 0.4, 0], [0.5, 0.3, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32
        )
        guard, previous = make_guard(points, radius=0.03)
        # Spend part of the bounded allowance, then leave the current-pose
        # near-coplanarity classification by opening two source vertices.
        motion = np.zeros_like(points)
        motion[:3, 2] = -6.0e-8
        accepted, _, alpha = trial(guard, previous, motion)
        self.assertEqual(alpha, 1.0)
        previous = wp.array(accepted, dtype=wp.vec3, device=DEVICE)
        motion.fill(0.0)
        motion[1:3, 2] = 1.0e-4
        accepted, _, alpha = trial(guard, previous, motion)
        self.assertEqual(alpha, 1.0)
        previous = wp.array(accepted, dtype=wp.vec3, device=DEVICE)
        guard.update_topology(particle_q=previous)
        for _ in range(24):
            motion.fill(0.0)
            motion[0, 2] = -1.8e-7
            accepted, _, _ = trial(guard, previous, motion)
            self.assertGreaterEqual(accepted[0, 2] - accepted[3:, 2].mean(), -1.20001e-7)
            self.assertEqual(guard.counters.numpy()[2], 0)
            previous = wp.array(accepted, dtype=wp.vec3, device=DEVICE)

    def test_opposing_fresh_lips_permit_common_rigid_rotation(self):
        for gap in (0.0, 1.0e-8):
            with self.subTest(gap=gap):
                points = opposing_triangles(gap)
                guard, previous = make_guard(points)
                angle = 0.08
                rotation = np.array(
                    [(1, 0, 0), (0, np.cos(angle), -np.sin(angle)), (0, np.sin(angle), np.cos(angle))],
                    dtype=np.float32,
                )
                destination = points @ rotation.T + np.array((0.02, 0.01, 0.03), dtype=np.float32)
                accepted, _, alpha = trial(guard, previous, destination - points)
                self.assertEqual(alpha, 1.0)
                self.assertEqual(guard.counters.numpy()[2], 0)
                np.testing.assert_allclose(accepted, destination, atol=1e-7)

    def test_separated_opposing_faces_keep_the_moving_plane_certificate(self):
        # The near edge has a 10 um plane gap, while outside vertices and edges
        # have much larger Euclidean clearances. All must share the same valid
        # moving-face certificate during rotation and further separation.
        points = opposing_triangles(1.0e-5)
        points[:3, 1] += 0.15
        angle = 0.08
        rotation = np.array(
            [(1, 0, 0), (0, np.cos(angle), -np.sin(angle)), (0, np.sin(angle), np.cos(angle))],
            dtype=np.float32,
        )
        destination = points @ rotation.T + np.array((0.02, 0.01, 0.03), dtype=np.float32)
        destination[:3] += rotation[:, 2] * 2.0e-5
        destination[3:] -= rotation[:, 2] * 2.0e-5
        guard, previous = make_guard(points)
        accepted, _, alpha = trial(guard, previous, destination - points)
        self.assertEqual(alpha, 1.0)
        self.assertEqual(guard.counters.numpy()[2], 0)
        np.testing.assert_allclose(accepted, destination, atol=1e-7)

    def test_opening_cut_faces_accept_a_positive_gap_supporting_plane(self):
        # Six embedded corners from the full-resolution cut regression: about
        # 9 um initial gap, then another 40 um opening during common fall.
        points = np.array(
            [
                [8.298474313050974e-06, -0.038045771420001984, 0.5981683731079102],
                [8.453984264633618e-06, -0.02516910433769226, 0.6008004546165466],
                [8.232678737840615e-06, -0.039605654776096344, 0.5914624333381653],
                [-6.433292583096772e-07, -0.042359668761491776, 0.6187888979911804],
                [-6.76104832564306e-07, -0.03968391939997673, 0.6068440675735474],
                [-5.050141567153332e-07, -0.02516869455575943, 0.6008001565933228],
            ],
            dtype=np.float32,
        )
        motion = np.array(
            [
                [2.0444434994715266e-05, -3.956638011004543e-06, -0.00480210455134511],
                [2.1209358237683773e-05, -2.7611674795480212e-06, -0.004802575334906578],
                [2.00583253899822e-05, -3.808686642514658e-06, -0.004802469629794359],
                [-1.6063084331108257e-05, -4.096470092918025e-06, -0.004802424926310778],
                [-1.6831307220854796e-05, -3.3873814118123846e-06, -0.0048031616024672985],
                [-2.046901499852538e-05, -2.326906951566343e-06, -0.004803395830094814],
            ],
            dtype=np.float32,
        )
        guard, previous = make_guard(points, radius=0.03)
        accepted, _, alpha = trial(guard, previous, motion)
        self.assertEqual(alpha, 1.0)
        self.assertEqual(guard.counters.numpy()[2], 0)
        np.testing.assert_allclose(accepted, previous.numpy() + motion, atol=1e-7)

    def test_edge_crossing_is_limited_when_no_vertex_targets_triangle_interior(self):
        # Two narrow triangles have crossing long edges in projection. Their
        # vertices all lie outside the opposite triangle's projected interior.
        points = np.array(
            [(-1, 0, 0.05), (1, 0, 0.05), (-1, -0.01, 0.05), (0, -1, -0.05), (0, 1, -0.05), (0.01, -1, -0.05)],
            dtype=np.float32,
        )
        guard, previous = make_guard(points)
        delta = np.zeros_like(points)
        delta[:3, 2], delta[3:, 2] = -0.1, 0.1
        accepted, _, alpha = trial(guard, previous, delta)
        self.assertGreater(alpha, 0.0)
        self.assertLess(alpha, 0.5)
        self.assertGreater(accepted[:3, 2].min(), accepted[3:, 2].max())

    def test_near_contact_edges_use_the_independent_cross_axis_certificate(self):
        # A full-resolution impact has a 0.754 um edge gap. Float32 closest
        # points produce a valid but almost tangent plane and a 1e-7 fraction;
        # the edge cross axis independently certifies about 5% of this motion.
        points = np.array(
            [
                [-0.00274643116, 0.0309683308, 0.0197149422],
                [-0.00121446140, 0.0200806912, 0.0183062330],
                [-0.00348007865, 0.0242714249, 0.00991417374],
                [-0.00121446140, 0.0200806912, 0.0183062330],
                [-0.00159988005, 0.0263675060, 0.0179246571],
                [-0.00190544082, 0.0192823242, 0.0153527623],
            ],
            dtype=np.float32,
        )
        motion = np.array(
            [
                [-7.74627551e-7, 2.45589763e-5, 2.21934170e-5],
                [1.31782144e-7, 2.62595713e-5, 1.84681267e-5],
                [2.52481550e-6, 3.26931477e-5, 2.06027180e-5],
                [1.31782144e-7, 2.62595713e-5, 1.84681267e-5],
                [-9.56384156e-6, 1.21204694e-5, 2.00722770e-5],
                [-1.11331465e-5, 2.08728015e-5, 1.64145604e-5],
            ],
            dtype=np.float32,
        )
        bindings = [[(index, 1.0)] for index in (0, 1, 2, 1, 4, 5)]
        guard, previous = make_guard(points, bindings=bindings, radius=0.03)
        accepted, _, alpha = trial(guard, previous, motion)
        self.assertGreater(alpha, 0.04)
        self.assertLess(alpha, 0.1)
        self.assertEqual(guard.counters.numpy()[2], 0)
        axis = np.cross(points[2].astype(float) - points[1], points[5].astype(float) - points[4])
        axis /= np.linalg.norm(axis)
        if np.dot(axis, points[1] - points[4]) < 0.0:
            axis = -axis
        # The moving edge plane can certify a larger safe prefix than the
        # original fixed axis. Check the actual accepted edge plane against
        # the absolute reference-seam overlap allowance.
        moved_axis = np.cross(accepted[2].astype(float) - accepted[1], accepted[5].astype(float) - accepted[4])
        moved_axis /= np.linalg.norm(moved_axis)
        if np.dot(moved_axis, axis) < 0.0:
            moved_axis = -moved_axis
        gaps = (accepted[[1, 2], None] - accepted[None, [4, 5]]) @ moved_axis
        self.assertGreaterEqual(gaps.min(), -1.20001e-7)

    def test_coplanar_exterior_seams_translate_and_open_but_cannot_overlap(self):
        points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 0), (0, -1, 0), (1, 0, 0)]
        for opening in (0.0, 0.01, -0.01):
            with self.subTest(opening=opening):
                guard, previous = make_guard(points)
                delta = np.tile(np.array((0.02, 0.03, 0.04), dtype=np.float32), (6, 1))
                delta[:3, 1] += opening
                delta[3:, 1] -= opening
                _, _, alpha = trial(guard, previous, delta)
                if opening >= 0.0:
                    self.assertEqual(alpha, 1.0)
                else:
                    self.assertLess(alpha, 2.0e-5)
                self.assertEqual(guard.counters.numpy()[2], 0)

    def test_repeated_coplanar_seam_closing_cannot_flip_its_separating_axis(self):
        points = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 0), (0, -1, 0), (1, 0, 0)], dtype=np.float32)
        guard, previous = make_guard(points, radius=0.03)
        motion = np.zeros_like(points)
        motion[:3, 1], motion[3:, 1] = -1.8e-7, 1.8e-7
        for _ in range(24):
            accepted, _, _ = trial(guard, previous, motion)
            gap = accepted[:3, 1].min() - accepted[3:, 1].max()
            self.assertGreaterEqual(gap, -1.20001e-7)
            self.assertEqual(guard.counters.numpy()[2], 0)
            previous = wp.array(accepted, dtype=wp.vec3, device=DEVICE)

    def test_coplanar_seam_roundoff_under_common_rotation_is_bounded(self):
        points = np.array(
            [
                [-0.0077915522, 0.084038712, 0.71099001],
                [4.9918858e-6, 0.087857336, 0.70682657],
                [4.9921041e-6, 0.090942651, 0.70304942],
                [4.9918858e-6, 0.087857336, 0.70682657],
                [0.0044504064, 0.090034634, 0.70445275],
                [4.9921041e-6, 0.090942651, 0.70304942],
            ],
            dtype=np.float32,
        )
        angle = 0.02
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]], dtype=np.float32
        )
        destination = points @ rotation.T + np.array([0.001, -0.001, -0.004], dtype=np.float32)
        guard, previous = make_guard(points, radius=0.03)
        accepted, _, alpha = trial(guard, previous, destination - points)
        self.assertEqual(alpha, 1.0)
        self.assertEqual(guard.counters.numpy()[2], 0)
        np.testing.assert_allclose(accepted, destination, atol=1.0e-7)

    def test_curved_exterior_seams_with_distinct_bindings_translate_and_open(self):
        # Independent material vertices meet at a cut seam; their exterior
        # normals need not be parallel. A whole-triangle edge-cross separator
        # certifies this contact even when individual outward normals do not.
        for tilt in (0.2, 0.7, 1.0):
            for opening in (0.0, 0.02):
                with self.subTest(tilt=tilt, opening=opening):
                    points = np.array(
                        [(-1, 0, 0), (0, 0, 0), (-1, 1, 0), (0, 0, 0), (1, 1, tilt), (1, 0, tilt)], dtype=np.float32
                    )
                    guard, previous = make_guard(points)
                    delta = np.tile(np.array((0.02, 0.03, 0.04), dtype=np.float32), (6, 1))
                    delta[:3, 0] -= opening
                    delta[3:, 0] += opening
                    accepted, _, alpha = trial(guard, previous, delta)
                    self.assertEqual(alpha, 1.0)
                    self.assertEqual(guard.counters.numpy()[2], 0)
                    np.testing.assert_allclose(accepted, previous.numpy() + delta, atol=1e-7)

    def test_curved_exterior_seam_permits_common_rotation(self):
        points = np.array(
            [(-1, 0, 0), (0, 0, 0), (-1, 1, 0), (0, 0, 0), (1, 1, 0.7), (1, 0, 0.7)],
            dtype=np.float32,
        )
        axis = np.ones(3) / np.sqrt(3.0)
        x, y, z = axis
        cross = np.array([(0, -z, y), (z, 0, -x), (-y, x, 0)])
        angle = 0.08
        rotation = np.eye(3) + np.sin(angle) * cross + (1.0 - np.cos(angle)) * cross @ cross
        destination = (points @ rotation.T + np.array((0.02, 0.01, 0.03))).astype(np.float32)
        guard, previous = make_guard(points)
        accepted, _, alpha = trial(guard, previous, destination - points)
        self.assertEqual(alpha, 1.0)
        self.assertEqual(guard.counters.numpy()[2], 0)
        np.testing.assert_allclose(accepted, destination, atol=1e-7)

    def test_cooriented_coplanar_area_overlap_is_unresolved(self):
        points = opposing_triangles(0.0)
        points[[1, 2]] = points[[2, 1]]
        guard, previous = make_guard(points)
        _, _, alpha = trial(guard, previous, np.full((6, 3), 0.01, dtype=np.float32))
        self.assertEqual(alpha, 0.0)
        self.assertGreater(guard.counters.numpy()[2], 0)

    def test_positive_gap_below_geometry_tolerance_keeps_its_separating_axis(self):
        points = opposing_triangles(1.0e-8)
        points[[1, 2]] = points[[2, 1]]  # Co-oriented, with overlapping projections.
        guard, previous = make_guard(points)
        delta = np.zeros((6, 3), dtype=np.float32)
        delta[:3, 2], delta[3:, 2] = -1.0e-5, 1.0e-5
        accepted, _, alpha = trial(guard, previous, delta)
        self.assertGreater(alpha, 0.0)
        self.assertLess(alpha, 0.001)
        self.assertGreater(accepted[:3, 2].min(), accepted[3:, 2].max())
        self.assertEqual(guard.counters.numpy()[2], 0)

    def test_small_positive_gap_permits_safe_sideways_sliding(self):
        # XY projections initially meet at a seam, but a positive z gap keeps
        # both triangles separated while their projections slide past it.
        gap = 1.0e-8
        points = [(0, 0, gap), (1, 0, gap), (0, 1, gap), (0, 0, 0), (0, -1, 0), (1, 0, 0)]
        guard, previous = make_guard(points)
        delta = np.zeros((6, 3), dtype=np.float32)
        delta[:3, 1], delta[3:, 1] = -0.01, 0.01
        accepted, _, alpha = trial(guard, previous, delta)
        self.assertEqual(alpha, 1.0)
        self.assertGreater(accepted[:3, 2].min(), accepted[3:, 2].max())
        self.assertEqual(guard.counters.numpy()[2], 0)
        np.testing.assert_allclose(accepted, previous.numpy() + delta, atol=1e-7)

    def test_transverse_plane_crossing_outside_triangle_is_not_an_intersection(self):
        # The vertical edge crosses the XY plane just outside its target face.
        # Inflating the triangle by the geometry tolerance falsely rejects it.
        # Exact boundary touching also belongs to the EE support-plane checks.
        for gap in (1.0e-7, 0.0):
            with self.subTest(gap=gap):
                points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (-gap, 0.25, -0.1), (-gap, 0.25, 0.1), (-gap, 0.5, 0.1)]
                guard, previous = make_guard(points)
                delta = np.tile(np.array((0.02, 0.03, 0.04), dtype=np.float32), (6, 1))
                accepted, _, alpha = trial(guard, previous, delta)
                self.assertEqual(alpha, 1.0)
                self.assertEqual(guard.counters.numpy()[2], 0)
                np.testing.assert_allclose(accepted, previous.numpy() + delta, atol=1e-7)

    def test_existing_transverse_face_intersection_is_reported(self):
        points = [(-1, -1, 0), (1, -1, 0), (0, 1, 0), (0, -0.5, -1), (0, -0.5, 1), (0, 0.5, 0)]
        guard, previous = make_guard(points)
        accepted, _, alpha = trial(guard, previous, np.full((6, 3), 0.01, dtype=np.float32))
        self.assertEqual(alpha, 0.0)
        self.assertGreater(guard.counters.numpy()[2], 0)
        np.testing.assert_array_equal(accepted, previous.numpy())

    def test_material_incidence_at_nonconforming_boundaries_does_not_freeze(self):
        points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        bindings = [
            [(0, 1.0)],
            [(1, 1.0)],
            [(2, 1.0)],
            [(0, 0.5), (1, 0.5)],
            [(1, 1.0)],
            [(2, 1.0)],
        ]
        guard, previous = make_guard(points, bindings=bindings)
        delta = np.array([(0, 0, 0.01), (0, 0, 0.02), (0, 0, 0.03)], dtype=np.float32)
        accepted, _, alpha = trial(guard, previous, delta)
        self.assertEqual(alpha, 1.0)
        self.assertEqual(guard.counters.numpy()[2], 0)
        np.testing.assert_allclose(accepted, previous.numpy() + delta, atol=1e-7)

    def test_full_motion_cap_and_fixed_nodes_preserve_velocity_consistency(self):
        guard, previous = make_guard([(0, 0, 0), (1, 0, 0), (0, 1, 0)], radius=0.1, inverse_mass=[0, 1, 1])
        delta = np.tile(np.array((0.0, 0.0, 0.1), dtype=np.float32), (3, 1))
        accepted, velocity, alpha = trial(guard, previous, delta)
        self.assertAlmostEqual(alpha, 0.45, delta=1e-6)
        np.testing.assert_array_equal(accepted[0], previous.numpy()[0])
        np.testing.assert_array_equal(velocity[0], 0.0)
        np.testing.assert_allclose(accepted[1:, 2], 0.045, atol=1e-7)
        np.testing.assert_allclose(velocity, (accepted - previous.numpy()) / 0.01, atol=1e-6)

    def test_nonfinite_trial_fails_closed(self):
        guard, previous = make_guard([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
        delta = np.zeros((3, 3), dtype=np.float32)
        delta[1, 0] = np.nan
        accepted, velocity, alpha = trial(guard, previous, delta)
        self.assertEqual(alpha, 0.0)
        self.assertGreater(guard.counters.numpy()[2], 0)
        np.testing.assert_array_equal(accepted, previous.numpy())
        np.testing.assert_array_equal(velocity, 0.0)

    def test_nonfinite_interior_trial_also_fails_closed(self):
        guard, previous = make_guard(
            [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0.25, 0.25, -0.25)],
            bindings=[[(0, 1.0)], [(1, 1.0)], [(2, 1.0)]],
        )
        delta = np.zeros((4, 3), dtype=np.float32)
        delta[3, 2] = np.nan
        accepted, velocity, alpha = trial(guard, previous, delta)
        self.assertEqual(alpha, 0.0)
        self.assertGreater(guard.counters.numpy()[2], 0)
        np.testing.assert_array_equal(accepted, previous.numpy())
        np.testing.assert_array_equal(velocity, 0.0)

    def test_inactive_reserve_is_ignored_and_cleared(self):
        guard, previous = make_guard(opposing_triangles(0.0), active=1)
        delta = np.full((6, 3), 0.01, dtype=np.float32)
        _, _, alpha = trial(guard, previous, delta)
        self.assertEqual(alpha, 1.0)
        np.testing.assert_array_equal(guard.old_points.numpy()[3:], 0.0)
        np.testing.assert_array_equal(guard.displacements.numpy()[3:], 0.0)


if __name__ == "__main__":
    unittest.main()
