# SPDX-License-Identifier: Apache-2.0

"""Contact displacement response obeys mass and embedded-binding contracts."""

import os
import unittest

import numpy as np
import warp as wp
from test_cut_surface_contact import make_surface

from newton_solver_fem import CutSurfaceContact
from newton_solver_fem._src.cutting.contact_projection import CutContactProjection

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")


def make_projection(rows, inverse_mass, *, gaps=None, enabled=None, row_offset=0, iterations=32, normals=None):
    count = len(rows)
    indices = np.zeros((count, 24), dtype=np.int32)
    coefficients = np.zeros((count, 24), dtype=np.float32)
    for row, entries in enumerate(rows):
        for slot, (node, weight) in enumerate(entries):
            indices[row, slot], coefficients[row, slot] = node, weight
    return CutContactProjection(
        wp.array(indices, dtype=int, device=DEVICE),
        wp.array(coefficients, dtype=float, device=DEVICE),
        wp.array(np.tile((0.0, 0.0, 1.0), (count, 1)) if normals is None else normals, dtype=wp.vec3, device=DEVICE),
        wp.array(np.full(count, 0.1) if gaps is None else gaps, dtype=float, device=DEVICE),
        wp.array(np.ones(count) if enabled is None else enabled, dtype=float, device=DEVICE),
        wp.array(inverse_mass, dtype=float, device=DEVICE),
        row_offset=row_offset,
        iterations=iterations,
    )


def project(projection, previous, displacement, dt=0.01):
    previous = np.asarray(previous, dtype=np.float32)
    proposed = previous + np.asarray(displacement, dtype=np.float32)
    old = wp.array(previous, dtype=wp.vec3, device=DEVICE)
    trial = wp.array(proposed, dtype=wp.vec3, device=DEVICE)
    velocity = wp.full(len(previous), wp.vec3(123.0), dtype=wp.vec3, device=DEVICE)
    projection.project(old, trial, velocity, dt)
    return proposed, trial.numpy(), velocity.numpy()


class TestContactProjection(unittest.TestCase):
    pair = [[(0, 1.0), (1, -1.0)]]
    previous = np.array([(0, 0, 0.05), (0, 0, -0.05)], dtype=np.float32)
    closing = np.array([(0.3, 0.1, -0.12), (-0.1, 0.25, 0.02)], dtype=np.float32)

    def test_unequal_mass_response_preserves_momentum_and_tangential_motion(self):
        projection = make_projection(self.pair, [0.25, 1.0])
        proposed, corrected, velocity = project(projection, self.previous, self.closing)
        correction = corrected - proposed
        # The 0.04 m violation produces lambda=0.04/(0.25+1).
        np.testing.assert_allclose(correction[:, 2], [0.008, -0.032], rtol=2.0e-5, atol=2.0e-7)
        np.testing.assert_allclose(np.array([4.0, 1.0]) @ correction, 0.0, atol=2.0e-7)
        np.testing.assert_array_equal(corrected[:, :2], proposed[:, :2])
        np.testing.assert_allclose(velocity, (corrected - self.previous) / 0.01, rtol=1.0e-6, atol=1.0e-6)
        self.assertGreaterEqual(float(corrected[0, 2] - corrected[1, 2]), -2.0e-7)

    def test_fixed_side_receives_no_correction(self):
        projection = make_projection(self.pair, [0.0, 1.0])
        displacement = np.array([(0, 0, 0), (0.1, 0.2, 0.2)], dtype=np.float32)
        proposed, corrected, _ = project(projection, self.previous, displacement)
        np.testing.assert_array_equal(corrected[0], self.previous[0])
        np.testing.assert_array_equal(corrected[1, :2], proposed[1, :2])
        self.assertAlmostEqual(float(corrected[1, 2]), float(self.previous[0, 2]), delta=2.0e-7)

    def test_repeated_binding_nodes_match_aggregated_coefficients(self):
        ordinary = make_projection(self.pair, [0.25, 1.0])
        repeated = make_projection([[(0, 0.25), (0, 0.75), (1, -0.6), (1, -0.4)]], [0.25, 1.0])
        _, expected, expected_velocity = project(ordinary, self.previous, self.closing)
        _, actual, actual_velocity = project(repeated, self.previous, self.closing)
        np.testing.assert_allclose(actual, expected, rtol=1.0e-6, atol=2.0e-7)
        np.testing.assert_allclose(actual_velocity, expected_velocity, rtol=2.0e-6, atol=2.0e-6)

    def test_packed_bindings_keep_first_occurrence_and_remove_cancelled_nodes(self):
        # A zero first coefficient still determines a node's aggregation order.
        # Repeated weights cancel node 2, while node 0 is also the padding ID.
        rows = [[(1, 0.0), (2, 0.25), (0, 0.25), (1, -0.75), (2, -0.25), (0, 0.5)]]
        projection = make_projection(rows, [0.25, 1.0, 2.0], iterations=128)
        ordinary = make_projection([[(1, -0.75), (0, 0.75)]], [0.25, 1.0, 2.0], iterations=128)
        previous = np.vstack((self.previous, [0.0, 0.0, 0.0]))
        displacement = np.vstack((self.closing, [0.2, -0.3, 0.4]))
        _, expected, expected_velocity = project(ordinary, previous, displacement)
        _, actual, actual_velocity = project(projection, previous, displacement)
        np.testing.assert_array_equal(projection.row_counts.numpy(), [2])
        np.testing.assert_array_equal(projection.packed_indices.numpy()[0, :2], [1, 0])
        np.testing.assert_array_equal(projection.combined.numpy()[0, :2], [-0.75, 0.75])
        np.testing.assert_array_equal(projection.combined.numpy()[0, 2:], 0.0)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(actual_velocity, expected_velocity)

    def test_repacking_changed_rows_clears_removed_and_inactive_bindings(self):
        projection = make_projection([[(0, 0.25), (1, 0.75), (2, -0.5), (3, -0.5)]], [1.0] * 4)
        previous = np.repeat(self.previous, 2, axis=0)
        displacement = np.repeat(self.closing, 2, axis=0)
        project(projection, previous, displacement)
        np.testing.assert_array_equal(projection.row_counts.numpy(), [4])
        indices = np.zeros((1, 24), dtype=np.int32)
        coefficients = np.zeros((1, 24), dtype=np.float32)
        indices[0, :2], coefficients[0, :2] = [1, 3], [1.0, -1.0]
        projection.indices.assign(indices)
        projection.coefficients.assign(coefficients)
        expected_projection = make_projection([[(1, 1.0), (3, -1.0)]], [1.0] * 4)
        _, expected, _ = project(expected_projection, previous, displacement)
        _, actual, _ = project(projection, previous, displacement)
        np.testing.assert_array_equal(projection.row_counts.numpy(), [2])
        np.testing.assert_array_equal(projection.packed_indices.numpy()[0, :2], [1, 3])
        np.testing.assert_array_equal(projection.combined.numpy()[0, 2:], 0.0)
        np.testing.assert_array_equal(actual, expected)
        projection.sample_stiffness.zero_()
        proposed, actual, _ = project(projection, previous, displacement)
        np.testing.assert_array_equal(projection.row_counts.numpy(), [0])
        np.testing.assert_array_equal(projection.combined.numpy(), 0.0)
        np.testing.assert_array_equal(actual, proposed)

    def test_affine_binding_response_uses_mass_weighted_transpose(self):
        coefficients = np.array([0.25, 0.75, -0.5, -0.5], dtype=np.float64)
        inverse_mass = np.array([1.0, 0.5, 2.0, 1.0], dtype=np.float64)
        projection = make_projection([list(enumerate(coefficients))], inverse_mass)
        previous = np.repeat(self.previous, 2, axis=0)
        displacement = np.repeat(self.closing, 2, axis=0)
        proposed, corrected, _ = project(projection, previous, displacement)
        correction = corrected - proposed
        multiplier = 0.04 / np.dot(inverse_mass, coefficients**2)
        np.testing.assert_allclose(correction[:, 2], inverse_mass * coefficients * multiplier, atol=3.0e-7)
        np.testing.assert_allclose((1.0 / inverse_mass) @ correction, 0.0, atol=3.0e-7)
        np.testing.assert_array_equal(corrected[:, :2], proposed[:, :2])

    def test_duplicate_contact_rows_do_not_amplify_response(self):
        single = make_projection(self.pair, [0.25, 1.0])
        duplicated = make_projection(self.pair * 8, [0.25, 1.0])
        _, expected, _ = project(single, self.previous, self.closing)
        _, actual, _ = project(duplicated, self.previous, self.closing)
        np.testing.assert_allclose(actual, expected, rtol=2.0e-6, atol=3.0e-7)

    def test_inactive_and_floor_rows_are_excluded(self):
        baseline = make_projection(self.pair, [0.25, 1.0])
        # The floor row before row_offset is handled by the existing ground
        # response. The last reserved row has no active contact sample.
        padded = make_projection(
            [[(0, 1.0)], *self.pair, [(0, -1.0), (1, 1.0)]],
            [0.25, 1.0],
            gaps=[-10.0, 0.1, 0.0],
            enabled=[1.0, 1.0, 0.0],
            row_offset=1,
        )
        _, expected, _ = project(baseline, self.previous, self.closing)
        _, actual, _ = project(padded, self.previous, self.closing)
        np.testing.assert_allclose(actual, expected, rtol=1.0e-6, atol=2.0e-7)

    def test_opening_motion_resets_previous_contact_impulses(self):
        projection = make_projection(self.pair, [0.25, 1.0])
        project(projection, self.previous, self.closing)
        opening = np.array([(0.1, -0.2, 0.03), (0.3, 0.2, -0.02)], dtype=np.float32)
        proposed, corrected, velocity = project(projection, self.previous, opening)
        np.testing.assert_array_equal(corrected, proposed)
        np.testing.assert_allclose(velocity, opening / 0.01, rtol=1.0e-6, atol=1.0e-6)

    def test_fresh_skin_overlap_is_not_forcibly_opened(self):
        projection = make_projection(self.pair, [1.0, 1.0], gaps=[-0.0005])
        shared = np.tile(np.array((0.1, 0.2, -0.02), dtype=np.float32), (2, 1))
        proposed, corrected, _ = project(projection, self.previous, shared)
        np.testing.assert_allclose(corrected, proposed, rtol=0.0, atol=2.0e-8)

    def test_rows_without_movable_dofs_remain_finite(self):
        projection = make_projection(self.pair, [0.0, 0.0])
        _, corrected, velocity = project(projection, self.previous, self.closing)
        self.assertTrue(np.isfinite(corrected).all())
        self.assertTrue(np.isfinite(velocity).all())
        np.testing.assert_array_equal(corrected, self.previous)
        np.testing.assert_array_equal(velocity, 0.0)

    def test_coupled_contact_chain_converges_to_mass_weighted_projection(self):
        count = 12
        mass = np.linspace(1.0, 2.0, count)
        rows = [[(node, 1.0), (node + 1, -1.0)] for node in range(count - 1)]
        projection = make_projection(rows, 1.0 / mass, gaps=np.zeros(count - 1), iterations=128)
        previous = np.zeros((count, 3), dtype=np.float32)
        displacement = np.column_stack(
            (np.linspace(0.01, 0.02, count), np.full(count, -0.01), np.linspace(-0.02, 0.02, count))
        )
        proposed, corrected, _ = project(projection, previous, displacement)
        # Every ordered contact is active: the exact minimum mass-norm response
        # pools the increasing trial heights at their mass-weighted mean.
        expected_height = np.average(proposed[:, 2], weights=mass)
        np.testing.assert_allclose(corrected[:, 2], expected_height, atol=2.0e-6)
        np.testing.assert_array_equal(corrected[:, :2], proposed[:, :2])
        np.testing.assert_allclose(mass @ (corrected - proposed), 0.0, atol=2.0e-7)
        self.assertLess(float(projection.maximum_violation.numpy()[0]), 1.0e-6)

        # The published accepted multipliers, rather than an extrapolated
        # iterate, must reconstruct the actual final correction.
        multipliers = projection.multipliers.numpy()
        self.assertGreaterEqual(float(multipliers.min()), 0.0)
        impulse = np.zeros(count)
        impulse[:-1] += multipliers
        impulse[1:] -= multipliers
        np.testing.assert_allclose(corrected[:, 2] - proposed[:, 2], impulse / mass, atol=2.0e-7)
        np.testing.assert_array_equal(projection.extrapolated.numpy(), multipliers)

    def test_componentwise_majorizer_bounds_coupled_operator(self):
        rows = [[(0, 0.25), (0, 0.75), (1, -1.0)], [(1, 0.4), (2, 0.6), (3, -1.0)], [(0, 1.0), (3, -1.0)]]
        normals = np.array([(0.6, 0.8, 0.0), (0.0, 0.6, 0.8), (-0.8, 0.0, 0.6)])
        inverse_mass = np.array([0.1, 1.0, 3.0, 0.0])
        projection = make_projection(rows, inverse_mass, normals=normals)
        project(projection, np.zeros((4, 3)), np.zeros((4, 3)))
        jacobian = np.zeros((3, 4, 3))
        for row, entries in enumerate(rows):
            for node, weight in entries:
                jacobian[row, node] += weight * normals[row]
        weighted = jacobian.reshape(3, -1) * np.sqrt(np.repeat(inverse_mass, 3))
        operator = weighted @ weighted.T
        remainder = np.diag(projection.denominator.numpy()) - operator
        self.assertGreaterEqual(float(np.linalg.eigvalsh(remainder).min()), -1.0e-6)

    def test_repeated_calls_reset_work_buffers_and_preserve_storage(self):
        projection = make_projection(self.pair, [0.25, 1.0], iterations=128)
        buffers = (
            "combined",
            "packed_indices",
            "row_counts",
            "node_row_sum",
            "denominator",
            "base_constraint",
            "multipliers",
            "extrapolated",
            "multiplier_increment",
            "restart_criterion",
            "acceleration",
            "correction",
            "free_displacement",
            "maximum_violation",
        )
        pointers = {name: getattr(projection, name).ptr for name in buffers}
        _, expected, _ = project(projection, self.previous, self.closing)
        for _ in range(3):
            project(projection, self.previous, -self.closing)
            _, corrected, _ = project(projection, self.previous, self.closing)
            np.testing.assert_allclose(corrected, expected, atol=2.0e-7)
            self.assertEqual(pointers, {name: getattr(projection, name).ptr for name in buffers})

    def test_cuda_capture_replays_accepted_projection(self):
        if not wp.get_device(DEVICE).is_cuda:
            self.skipTest("CUDA graph capture requires a CUDA device")
        projection = make_projection(self.pair, [0.25, 1.0], iterations=128)
        previous = wp.array(self.previous, dtype=wp.vec3, device=DEVICE)
        proposal = wp.array(self.previous + self.closing, dtype=wp.vec3, device=DEVICE)
        trial = wp.clone(proposal)
        velocity = wp.zeros_like(previous)
        projection.project(previous, trial, velocity, 0.01)
        expected = trial.numpy()
        with wp.ScopedCapture(device=DEVICE) as capture:
            wp.copy(trial, proposal)
            projection.project(previous, trial, velocity, 0.01)
        for _ in range(3):
            wp.capture_launch(capture.graph)
            np.testing.assert_allclose(trial.numpy(), expected, atol=2.0e-7)
            np.testing.assert_array_equal(projection.extrapolated.numpy(), projection.multipliers.numpy())

    def test_later_closing_proposal_uses_samples_disabled_by_force_prediction(self):
        positions = np.array(
            [(0, 0, 0.002), (1, 0, 0.002), (0, 1, 0.002), (0, 0, -0.002), (0, 1, -0.002), (1, 0, -0.002)],
            dtype=np.float32,
        )
        nodes = np.zeros((6, 4), dtype=np.int32)
        nodes[:, 0] = np.arange(6)
        weights = np.zeros((6, 4), dtype=np.float32)
        weights[:, 0] = 1.0
        surface = make_surface(nodes, weights, DEVICE)
        previous = wp.array(positions, dtype=wp.vec3, device=DEVICE)
        velocity = wp.zeros_like(previous)
        contact = CutSurfaceContact(
            surface,
            previous,
            wp.ones(6, dtype=float, device=DEVICE),
            ground_stiffness=0.0,
            contact_thickness=0.001,
        )
        dt = 0.01
        np.testing.assert_array_equal(contact.evaluate(previous, velocity, dt).numpy(), 0.0)
        np.testing.assert_array_equal(contact.stiffness.numpy(), 0.0)
        self.assertGreater(float(contact.sample_stiffness.numpy().max()), 0.0)
        displacement = np.tile(np.array((0.003, -0.002, 0.0), dtype=np.float32), (6, 1))
        displacement[:3, 2], displacement[3:, 2] = -0.003, 0.003
        proposed = positions + displacement
        trial = wp.array(proposed, dtype=wp.vec3, device=DEVICE)
        contact.project(previous, trial, velocity, dt)
        corrected = trial.numpy()
        self.assertGreater(float(corrected[:3, 2].min() - corrected[3:, 2].max()), 0.00095)
        np.testing.assert_array_equal(corrected[:, :2], proposed[:, :2])
        np.testing.assert_allclose((corrected - proposed).sum(axis=0), 0.0, atol=2.0e-7)
        contact.truncate(previous, trial, velocity, dt)
        self.assertGreater(float(contact.collision_alpha.numpy()[0]), 0.99)
        np.testing.assert_allclose(trial.numpy(), corrected, rtol=0.0, atol=2.0e-7)

    def test_coplanar_cut_seam_response_preserves_tangential_motion_and_opening(self):
        positions = np.array([(-1, -1, 0), (0, -1, 0), (0, 1, 0), (0, -1, 0), (1, -1, 0), (0, 1, 0)], dtype=np.float32)
        nodes = np.zeros((6, 4), dtype=np.int32)
        nodes[:, 0] = np.arange(6)
        weights = np.zeros((6, 4), dtype=np.float32)
        weights[:, 0] = 1.0
        previous = wp.array(positions, dtype=wp.vec3, device=DEVICE)
        velocity = wp.zeros_like(previous)
        contact = CutSurfaceContact(
            make_surface(nodes, weights, DEVICE),
            previous,
            wp.ones(6, dtype=float, device=DEVICE),
            ground_stiffness=0.0,
        )
        contact.evaluate(previous, velocity, 0.01)
        self.assertGreater(float(contact.sample_stiffness.numpy().max()), 0.0)
        for opening in (False, True):
            with self.subTest(opening=opening):
                displacement = np.tile(np.array((0, 0.002, 0.003), dtype=np.float32), (6, 1))
                displacement[:3, 0], displacement[3:, 0] = (0.01, -0.01) if not opening else (-0.01, 0.01)
                proposed = positions + displacement
                trial = wp.array(proposed, dtype=wp.vec3, device=DEVICE)
                contact.project(previous, trial, velocity, 0.01)
                corrected = trial.numpy()
                np.testing.assert_array_equal(corrected[:, 1:], proposed[:, 1:])
                np.testing.assert_allclose((corrected - proposed).sum(axis=0), 0.0, atol=2.0e-7)
                if opening:
                    np.testing.assert_allclose(corrected, proposed, rtol=0.0, atol=2.0e-7)
                else:
                    self.assertLessEqual(float(corrected[[1, 2], 0].max() - corrected[[3, 5], 0].min()), 2.0e-7)
                contact.truncate(previous, trial, velocity, 0.01)
                self.assertGreater(float(contact.collision_alpha.numpy()[0]), 0.99)
                np.testing.assert_allclose(trial.numpy(), corrected, rtol=0.0, atol=2.0e-7)


if __name__ == "__main__":
    unittest.main()
