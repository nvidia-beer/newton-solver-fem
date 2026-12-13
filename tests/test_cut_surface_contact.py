# SPDX-License-Identifier: Apache-2.0

"""Surface contact covers nonincident vertices and edges through cut bindings."""

import os
import unittest

import numpy as np
import warp as wp
from test_cut_pipeline import _blade, _example

from newton_solver_fem import CutSurfaceContact
from newton_solver_fem._src.cutting.tetrahedral_cut import LinearCutSurface


def make_surface(nodes, weights, device, *, capacity=None):
    count = len(nodes) // 3
    capacity = count if capacity is None else capacity
    surface = LinearCutSurface.allocate(capacity, device, consistent_mass=True)
    all_nodes = np.zeros((3 * capacity, 4), dtype=np.int32)
    all_weights = np.zeros((3 * capacity, 4), dtype=np.float32)
    all_nodes[: 3 * count] = nodes
    all_weights[: 3 * count] = weights
    surface.vertex_nodes.assign(all_nodes)
    surface.weights.assign(all_weights)
    surface.reference_weights.assign(all_weights.astype(np.float64))
    surface.indices.assign(np.arange(3 * capacity, dtype=np.int32))
    surface.components.zero_()
    surface.fragments.assign(np.arange(capacity, dtype=np.int32) + 7)
    surface.interfaces.assign(-np.arange(capacity, dtype=np.int64) - 71)
    surface.reference_area.fill_(0.25)
    surface.count.fill_(count)
    return surface


class TestCutSurfaceContact(unittest.TestCase):
    device = os.environ.get("NEWTON_TEST_DEVICE", "cpu")
    dt = 0.001
    thickness = 0.001

    @staticmethod
    def parallel_triangles():
        return np.array(
            [(-1, -1, 0), (1, -1, 0), (0, 1, 0), (-0.1, -0.1, 0.0002), (0.1, -0.1, 0.0002), (0, 0.1, 0.0002)],
            dtype=np.float32,
        )

    def contact(self, points, *, triangles=None, nodes=None, weights=None):
        if nodes is None:
            triangles = np.arange(len(points), dtype=np.int32) if triangles is None else np.asarray(triangles).ravel()
            nodes = np.zeros((len(triangles), 4), dtype=np.int32)
            nodes[:, 0] = triangles
            weights = np.zeros_like(nodes, dtype=np.float32)
            weights[:, 0] = 1.0
        surface = make_surface(nodes, weights, self.device)
        q = wp.array(points, dtype=wp.vec3, device=self.device)
        qd = wp.zeros_like(q)
        inverse_mass = wp.ones(len(points), dtype=float, device=self.device)
        contact = CutSurfaceContact(
            surface,
            q,
            inverse_mass,
            ground_stiffness=0.0,
            piece_stiffness=1.0e4,
            damping_ratio=0.0,
            contact_thickness=self.thickness,
        )
        return contact, q, qd

    def assert_balanced_response(self, forces):
        self.assertTrue(np.isfinite(forces).all())
        magnitude = np.linalg.norm(forces, axis=1).sum()
        self.assertGreater(magnitude, 1.0e-8)
        np.testing.assert_allclose(forces.sum(axis=0), 0.0, rtol=0.0, atol=max(1.0e-10, 2.0e-6 * magnitude))

    def test_same_component_faces_repel_with_equal_and_opposite_forces(self):
        contact, q, qd = self.contact(self.parallel_triangles())
        self.assertEqual(len(np.unique(contact.surface.components.numpy())), 1)
        forces = contact.evaluate(q, qd, self.dt).numpy()
        self.assert_balanced_response(forces)
        self.assertGreater(forces[3:, 2].sum(), 0.0)
        self.assertLess(forces[:3, 2].sum(), 0.0)
        self.assertGreater(contact.active_rows.numpy()[1], 0)
        np.testing.assert_array_equal(contact.evaluate(q, qd, self.dt, piece_contact=False).numpy(), 0.0)

    def test_disabling_piece_contact_disables_the_complete_step_and_can_be_reenabled(self):
        contact, q, qd = self.contact(self.parallel_triangles())
        positions = q.numpy().copy()
        positions[3:, 2] -= 0.002
        candidate = wp.array(positions, dtype=wp.vec3, device=self.device)
        contact.evaluate(q, qd, self.dt, piece_contact=False)
        contact.project(q, candidate, qd, self.dt)
        contact.truncate(q, candidate, qd, self.dt)
        np.testing.assert_array_equal(candidate.numpy(), positions)
        self.assertEqual(float(contact.collision_alpha.numpy()[0]), 1.0)
        np.testing.assert_array_equal(contact.collision_counters.numpy(), 0)

        contact.evaluate(q, qd, self.dt, piece_contact=True)
        contact.project(q, candidate, qd, self.dt)
        contact.truncate(q, candidate, qd, self.dt)
        after = candidate.numpy()
        self.assertGreater(after[3:, 2].min(), after[:3, 2].max())

    def test_enabling_ground_keeps_collision_truncation_on_its_vertical_path(self):
        contact, q, qd = self.contact(self.parallel_triangles())
        contact.ground_stiffness = 1.0e4
        contact.evaluate(q, qd, self.dt)
        positions = q.numpy().copy()
        positions[3:, 2] -= 0.002
        candidate = wp.array(positions, dtype=wp.vec3, device=self.device)
        contact.truncate(q, candidate, qd, self.dt)
        self.assertLess(float(contact.collision_alpha.numpy()[0]), 1.0)
        np.testing.assert_array_equal(candidate.numpy()[:3, 2], 0.0)
        self.assertGreater(candidate.numpy()[3:, 2].min(), 0.0)

    def test_vertex_tip_contacts_when_source_centroid_is_outside_search_radius(self):
        points = np.array(
            [(0, -0.01, 0), (0.02, -0.01, 0), (0.01, 0.01, 0), (0.01, 0, 0.0002), (0.4, 0.3, 0.2), (0.4, -0.3, 0.2)],
            dtype=np.float32,
        )
        contact, q, qd = self.contact(points)
        self.assertGreater(np.linalg.norm(points[3:].mean(axis=0) - points[:3].mean(axis=0)), contact.search_radius)
        forces = contact.evaluate(q, qd, self.dt).numpy()
        self.assert_balanced_response(forces)
        self.assertGreater(np.linalg.norm(forces[3]), 1.0e-8)

    def test_edge_edge_contact_without_nearby_vertex_triangle_samples(self):
        # Horizontal and vertical edges cross in projection. Every endpoint is
        # more than 0.04 m from the opposite triangle; the search radius is 0.03.
        points = np.array(
            [(-0.1, 0, 0), (0.1, 0, 0), (-0.1, -0.1, 0), (0, -0.1, 0.0002), (0, 0.1, 0.0002), (0.1, 0.1, 0.0002)],
            dtype=np.float32,
        )
        contact, q, qd = self.contact(points)
        forces = contact.evaluate(q, qd, self.dt).numpy()
        self.assert_balanced_response(forces)
        self.assertLess(forces[:3, 2].sum(), 0.0)
        self.assertGreater(forces[3:, 2].sum(), 0.0)

    def coincident_triangles(self, *, opposed):
        """Two triangles of separate nodes on the same three places, built apart so that the material
        reference does not make them lips. Returns the contact with its rows evaluated at zero gap."""
        first = np.array([(0, 0, 0), (0.1, 0, 0), (0, 0.1, 0)], dtype=np.float32)
        second = first[[0, 2, 1]] if opposed else first.copy()
        apart = np.concatenate((first, second + np.array((0, 0, 0.3), dtype=np.float32)))
        contact, q, qd = self.contact(apart)
        q.assign(np.concatenate((first, second)))
        forces = contact.evaluate(q, qd, self.dt).numpy()
        rows = slice(3 * contact.capacity, 3 * contact.capacity + 12)
        written = contact.sample_stiffness.numpy()[rows] > 0.0
        return contact, forces, rows, written

    def test_touching_faces_of_opposite_winding_take_the_other_face_normal(self):
        # At zero distance the closest points give no direction. The reference keeps the two faces apart and
        # the triangles cover each other, so neither the material lips nor a separating axis supply one:
        # the vertex/face and the edge/edge samples then take the outward normal of the face they touch.
        contact, forces, rows, written = self.coincident_triangles(opposed=True)
        np.testing.assert_array_equal(contact.normals.numpy()[:2], [(0, 0, 1), (0, 0, -1)])
        # Three vertex and three edge samples per triangle, all with a row.
        np.testing.assert_array_equal(written, True)
        normals = contact.contact_normals.numpy()[rows].reshape(2, 6, 3)
        np.testing.assert_array_equal(normals[0], np.tile(np.float32((0, 0, -1)), (6, 1)))
        np.testing.assert_array_equal(normals[1], np.tile(np.float32((0, 0, 1)), (6, 1)))
        np.testing.assert_allclose(contact.gaps.numpy()[rows], -self.thickness, rtol=0.0, atol=1.0e-9)
        self.assertEqual(int(contact.active_rows.numpy()[1]), 12)
        # Each face is pushed back into its own material, away from the other.
        self.assert_balanced_response(forces)
        self.assertLess(forces[:3, 2].max(), 0.0)
        self.assertGreater(forces[3:, 2].min(), 0.0)
        np.testing.assert_allclose(forces[:, :2], 0.0, rtol=0.0, atol=1.0e-6 * np.abs(forces).max())

    def test_touching_faces_of_equal_winding_have_no_normal_and_no_row(self):
        # Equal winding, zero distance, no lips, no separating axis: no direction is known, and neither the
        # vertex/face nor the edge/edge samples may invent one.
        contact, forces, rows, written = self.coincident_triangles(opposed=False)
        np.testing.assert_array_equal(contact.normals.numpy()[:2], [(0, 0, 1), (0, 0, 1)])
        np.testing.assert_array_equal(written, False)
        np.testing.assert_array_equal(forces, 0.0)
        self.assertEqual(int(contact.active_rows.numpy()[1]), 0)

    def test_incident_triangles_have_no_artificial_self_contact(self):
        points = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], dtype=np.float32)
        contact, q, qd = self.contact(points, triangles=[[0, 1, 2], [0, 2, 3]])
        np.testing.assert_array_equal(contact.evaluate(q, qd, self.dt).numpy(), 0.0)
        self.assertEqual(contact.active_rows.numpy()[1], 0)

    def test_embedded_forces_follow_transpose_of_barycentric_binding(self):
        points = np.repeat(self.parallel_triangles(), 2, axis=0)
        nodes = np.zeros((6, 4), dtype=np.int32)
        nodes[:, :2] = np.arange(12).reshape(6, 2)
        weights = np.tile(np.array([0.25, 0.75, 0, 0], dtype=np.float32), (6, 1))
        contact, q, qd = self.contact(points, nodes=nodes, weights=weights)
        forces = contact.evaluate(q, qd, self.dt).numpy()
        self.assert_balanced_response(forces)
        np.testing.assert_allclose(forces[1::2], 3.0 * forces[::2], rtol=2.0e-6, atol=1.0e-10)

    def test_embedded_t_junction_does_not_collide_with_its_own_interpolation(self):
        points = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0.25, 0.25, 1), (0.35, 0.25, 1)], dtype=np.float32)
        nodes = np.zeros((6, 4), dtype=np.int32)
        nodes[:, 0] = [0, 1, 2, 0, 3, 4]
        weights = np.zeros((6, 4), dtype=np.float32)
        weights[:, 0] = 1.0
        nodes[3] = [0, 1, 2, 0]
        weights[3] = [0.5, 0.25, 0.25, 0.0]
        contact, q, qd = self.contact(points, nodes=nodes, weights=weights)
        np.testing.assert_array_equal(contact.evaluate(q, qd, self.dt).numpy(), 0.0)

    def test_translated_t_junction_tolerates_affine_roundoff(self):
        points = np.array([(0, 0, 0), (1, 0, 1), (0, 1, 1), (1 / 3, 1 / 3, 2), (0.45, 1 / 3, 2)], dtype=np.float32)
        points += np.array((10, 3, 1), dtype=np.float32)
        nodes = np.zeros((6, 4), dtype=np.int32)
        nodes[:, 0] = [0, 1, 2, 0, 3, 4]
        weights = np.zeros((6, 4), dtype=np.float32)
        weights[:, 0] = 1.0
        nodes[3] = [0, 1, 2, 0]
        weights[3] = [1 / 3, 1 / 3, 1 / 3, 0]
        contact, q, qd = self.contact(points, nodes=nodes, weights=weights)
        forces = contact.evaluate(q, qd, self.dt).numpy()
        surface_points = contact.points.numpy().astype(np.float64)
        a, b, c = surface_points[:3]
        normal = np.cross(b - a, c - a)
        normal /= np.linalg.norm(normal)
        # It is the identical material point despite float32 affine mapping
        # placing it farther from the face than the former fixed epsilon.
        self.assertGreater(abs((surface_points[3] - a) @ normal), 1.0e-7)
        np.testing.assert_array_equal(forces, 0.0)

    def test_topology_update_preserves_buffers_provenance_and_endpoint_filters(self):
        contact, q, qd = self.contact(self.parallel_triangles())
        source = contact.surface
        reserved = CutSurfaceContact.reserve_surface(source, 2, 3)
        contact = CutSurfaceContact(
            reserved, q, contact.inverse_mass, ground_stiffness=0.0, contact_thickness=self.thickness
        )
        buffers = (
            contact.vertex_ids,
            contact.forces,
            contact.collision_alpha,
            contact.collision_counters,
            reserved.vertex_nodes,
            reserved.reference_weights,
        )
        pointers = tuple(array.ptr for array in buffers)
        np.testing.assert_array_equal(reserved.fragments.numpy()[:2], source.fragments.numpy())
        np.testing.assert_array_equal(reserved.interfaces.numpy()[:2], source.interfaces.numpy())
        np.testing.assert_array_equal(reserved.reference_weights.numpy()[:6], source.reference_weights.numpy())
        nodes = source.vertex_nodes.numpy()
        nodes[3:] = nodes[:3]
        # Accepted active rows fit even when the staging reserve is larger
        # than the persistent destination reserve.
        replacement = make_surface(nodes, source.weights.numpy(), self.device, capacity=5)
        contact.update_topology(replacement, 2, q)
        self.assertEqual(tuple(array.ptr for array in buffers), pointers)
        ids = contact.vertex_ids.numpy()
        np.testing.assert_array_equal(ids[:3], ids[3:6])
        np.testing.assert_array_equal(ids[6:], -1)
        np.testing.assert_array_equal(contact.evaluate(q, qd, self.dt).numpy(), 0.0)
        before = [array.numpy().copy() for array in (reserved.vertex_nodes, reserved.weights, contact.vertex_ids)]
        invalid = replacement.weights.numpy()
        invalid[0] = 0.0
        replacement.weights.assign(invalid)
        with self.assertRaisesRegex(ValueError, "weights"):
            contact.update_topology(replacement, 2, q)
        for array, expected in zip((reserved.vertex_nodes, reserved.weights, contact.vertex_ids), before, strict=True):
            np.testing.assert_array_equal(array.numpy(), expected)

    def assert_cut_retains_free_translation(self, ymax, component_count):
        with _example(device=self.device) as example:
            example.model.gravity.fill_(wp.vec3(0.0))
            translation = np.array((0.02, -0.01, 0.03), dtype=np.float32)
            example.state_0.particle_qd.fill_(wp.vec3(*translation))
            self.assertTrue(example.cut(_blade(ymax=ymax)), example.cut_error)
            triangle_count = int(example.surface.count.numpy()[0])
            components = example.surface.components.numpy()[:triangle_count]
            self.assertEqual(len(np.unique(components)), component_count)
            example.contact.piece_stiffness = 2.0e7
            if example.device.is_cuda:
                example.graph = example._capture_physics_graph()
            mass = example.model.cut_physical_mass.numpy()
            initial_center = mass @ example.state_0.particle_q.numpy() / mass.sum()
            before = example.sim_time
            example.step()
            q, qd = example.state_0.particle_q.numpy(), example.state_0.particle_qd.numpy()
            self.assertTrue(np.isfinite(q).all())
            self.assertTrue(np.isfinite(qd).all())
            duration = example.sim_time - before
            displacement = mass @ q / mass.sum() - initial_center
            np.testing.assert_allclose(
                displacement,
                duration * translation,
                rtol=0.03,
                atol=2.0e-5,
                err_msg=f"alpha={example.contact.collision_alpha.numpy()}, counters={example.contact.collision_counters.numpy()}",
            )
            self.assertGreater(np.linalg.norm(displacement), 0.5 * duration * np.linalg.norm(translation))
            self.assertGreater(float(example.contact.collision_alpha.numpy()[0]), 0.0)
            example.test_final()

    def test_cut_example_with_contact_enabled_retains_free_translation(self):
        self.assert_cut_retains_free_translation(ymax=0.2, component_count=2)

    def test_partially_sliced_connected_cube_retains_free_translation(self):
        self.assert_cut_retains_free_translation(ymax=0.0, component_count=1)

    def test_cut_pieces_collide_without_losing_shared_tangential_motion(self):
        with _example(device=self.device) as example:
            example.model.gravity.fill_(wp.vec3(0.0))
            self.assertTrue(example.cut(_blade()), example.cut_error)
            labels = example.cutter.candidate.material_components.numpy()[: example.fragment_count]
            elements = example.model.tet_indices.numpy()[: example.fragment_count]
            components = [np.unique(elements[labels == label]) for label in np.unique(labels)]
            mass = example.model.cut_physical_mass.numpy()
            positions = example.state_0.particle_q.numpy()
            components.sort(key=lambda ids: float(mass[ids] @ positions[ids, 0] / mass[ids].sum()))
            self.assertEqual(len(components), 2)
            component_mass = [mass[ids].sum() for ids in components]
            tangent = np.array((0.0, 0.03, 0.02), dtype=np.float32)
            velocity = np.tile(tangent, (len(positions), 1))
            impulse = 0.1 * min(component_mass)
            for side, ids in enumerate(components):
                positions[ids, 0] += -0.002 if side == 0 else 0.002
                velocity[ids, 0] = (1.0 if side == 0 else -1.0) * impulse / component_mass[side]
            example.state_0.particle_q.assign(positions)
            example.state_0.particle_qd.assign(velocity)
            # Keep penalty forces weak so the trial must rely on displacement
            # response to stop an actual approaching collision.
            example.contact.piece_stiffness = 1000.0
            example.contact.damping_ratio = 0.0
            if example.device.is_cuda:
                example.graph = example._capture_physics_graph()
            initial_center = mass @ positions / mass.sum()
            initial_time = example.sim_time
            initial_relative_speed = velocity[components[1][0], 0] - velocity[components[0][0], 0]
            for _ in range(6):
                example.step()
                self.assertEqual(int(example.contact.collision_counters.numpy()[2]), 0)
            after = example.state_0.particle_q.numpy()
            after_velocity = example.state_0.particle_qd.numpy()
            duration = example.sim_time - initial_time
            np.testing.assert_allclose(
                (mass @ after / mass.sum() - initial_center)[1:], duration * tangent[1:], rtol=0.1, atol=2.0e-5
            )
            normal_speeds = [
                mass[ids] @ after_velocity[ids, 0] / component_mass[side] for side, ids in enumerate(components)
            ]
            self.assertGreater(normal_speeds[1] - normal_speeds[0], 0.5 * initial_relative_speed)
            example.test_final()


if __name__ == "__main__":
    unittest.main()
