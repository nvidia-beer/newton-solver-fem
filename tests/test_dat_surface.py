# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""The contact surface lists the boundary of a tetrahedral mesh and exactly the pairs its filter rule excludes."""

import os
import unittest
from pathlib import Path

import numpy as np

from newton_solver_fem import load_mesh
from newton_solver_fem._src.solvers.neural_soft_optimizer.surface import ContactSurface

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")
BOX = Path(__file__).parents[1] / "src/newton_solver_fem/examples/assets/tet_box.usda"

# Rest distances are compared in FP32 by the detector and in float64 here. The test coordinates stay below
# 0.7 m, where FP32 numbers are 6e-8 m apart, and a distance combines a handful of them.
DISTANCE_TOLERANCE = 1.0e-6


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _point_segment_distance(p, a, b):
    side = b - a
    t = np.clip(_dot(p - a, side) / _dot(side, side), 0.0, 1.0)
    return np.linalg.norm(p - a - t[..., None] * side, axis=-1)


def _point_triangle_distance(p, a, b, c):
    """Float64 distance: the height above the plane where the foot lies inside the triangle, else the nearest side."""
    normal = np.cross(b - a, c - a)
    area = _dot(normal, normal)
    u = _dot(np.cross(b - p, c - p), normal) / area
    v = _dot(np.cross(c - p, a - p), normal) / area
    height = np.abs(_dot(p - a, normal)) / np.sqrt(area)
    sides = np.minimum(
        np.minimum(_point_segment_distance(p, a, b), _point_segment_distance(p, b, c)),
        _point_segment_distance(p, c, a),
    )
    return np.where((u >= 0.0) & (v >= 0.0) & (u + v <= 1.0), np.minimum(height, sides), sides)


def _segment_segment_distance(a0, a1, b0, b1):
    """Float64 distance: the distance of the lines where both feet lie inside the segments, else the nearest end."""
    da, db, r = a1 - a0, b1 - b0, a0 - b0
    normal = np.cross(da, db)
    area = _dot(normal, normal)
    skew = area > 1.0e-12 * _dot(da, da) * _dot(db, db)
    safe = np.where(skew, area, 1.0)
    s = -_dot(np.cross(r, db), normal) / safe
    t = -_dot(np.cross(r, da), normal) / safe
    lines = np.abs(_dot(r, normal)) / np.sqrt(safe)
    ends = np.minimum(
        np.minimum(_point_segment_distance(a0, b0, b1), _point_segment_distance(a1, b0, b1)),
        np.minimum(_point_segment_distance(b0, a0, a1), _point_segment_distance(b1, a0, a1)),
    )
    return np.where(skew & (s >= 0.0) & (s <= 1.0) & (t >= 0.0) & (t <= 1.0), np.minimum(lines, ends), ends)


def _rows(offsets, entries):
    """Return the compressed rows as a list of arrays."""
    offsets, entries = offsets.numpy(), entries.numpy()
    return [entries[offsets[row] : offsets[row + 1]] for row in range(len(offsets) - 1)]


def _hops(elements, vertex_count, limit, links=None):
    """Return dense hop distances up to ``limit`` on an edge graph, by default the six edges of every tetrahedron."""
    linked = np.eye(vertex_count, dtype=np.int64)
    if links is None:
        links = np.concatenate([elements[:, [a, b]] for a in range(4) for b in range(a + 1, 4)])
    linked[links[:, 0], links[:, 1]] = 1
    linked[links[:, 1], links[:, 0]] = 1
    hops = np.full((vertex_count, vertex_count), limit + 1)
    reached = np.eye(vertex_count, dtype=np.int64)
    hops[reached > 0] = 0
    for distance in range(1, limit + 1):
        grown = (reached @ linked > 0).astype(np.int64)
        hops[(grown > 0) & (reached == 0)] = distance
        reached = grown
    return hops


def _ring_filters(surface, hops, rings):
    """Return the dense (S, F) and (E, E) exclusion matrices of the ring rule from hop distances."""
    faces, edges, vertices = surface.faces.numpy(), surface.edges.numpy(), surface.vertices.numpy()
    near = hops <= rings - 1
    vt = near[vertices][:, faces].any(axis=2)
    near_edge = near[edges[:, 0]] | near[edges[:, 1]]
    ee = np.triu(near_edge[:, edges[:, 0]] | near_edge[:, edges[:, 1]], k=1)
    return vt, ee


def _assert_filters_equal(test, surface, vt, ee):
    """Assert that the compressed filter rows hold exactly the nonzero columns of the dense matrices."""
    for row, entries in enumerate(_rows(surface.vt_filter_offsets, surface.vt_filter)):
        np.testing.assert_array_equal(entries, np.nonzero(vt[row])[0])
    for row, entries in enumerate(_rows(surface.ee_filter_offsets, surface.ee_filter)):
        np.testing.assert_array_equal(entries, np.nonzero(ee[row])[0])
    test.assertEqual(surface.vt_filter.shape[0], int(vt.sum()))
    test.assertEqual(surface.ee_filter.shape[0], int(ee.sum()))


def _enclosed_volume(positions, faces):
    """Return the volume enclosed by oriented triangles; it is positive for outward normals."""
    corners = positions[faces]
    return _dot(corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum() / 6.0


def _tet_volume(positions, elements):
    corners = positions[elements]
    return np.linalg.det(corners[:, 1:] - corners[:, :1]).sum() / 6.0


def _two_boxes(gap):
    """Return the box asset twice, the copy turned a little and set ``gap`` [m] beside the original."""
    mesh = load_mesh(BOX)[0]
    count = len(mesh.vertices)
    angle = 0.05
    turn = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
    turned = mesh.vertices @ turn.T
    turned[:, 0] += mesh.vertices[:, 0].max() - turned[:, 0].min() + gap
    return np.concatenate((mesh.vertices, turned)), np.concatenate((mesh.indices, mesh.indices + count))


class TestContactSurfaceTopology(unittest.TestCase):
    def assert_closed_outward_surface(self, surface, positions, elements):
        faces, edges, vertices = surface.faces.numpy(), surface.edges.numpy(), surface.vertices.numpy()
        sides = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
        unique, uses = np.unique(sides, axis=0, return_counts=True)
        # np.unique sorts rows lexicographically, the order the contract asks of the edges.
        np.testing.assert_array_equal(edges, unique)
        self.assertTrue(np.all(edges[:, 0] < edges[:, 1]))
        np.testing.assert_array_equal(uses, 2)
        np.testing.assert_array_equal(vertices, np.unique(faces))
        flags = np.zeros(len(positions), dtype=np.int32)
        flags[vertices] = 1
        np.testing.assert_array_equal(surface.is_surface.numpy(), flags)
        self.assertEqual(surface.vertex_count, len(positions))
        self.assertAlmostEqual(_enclosed_volume(positions, faces), _tet_volume(positions, elements), places=12)

    def test_single_tetrahedron_has_four_faces_six_edges_and_four_vertices(self):
        positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        elements = np.array([[0, 1, 2, 3]])
        surface = ContactSurface(elements, positions, device=DEVICE)
        self.assert_closed_outward_surface(surface, positions, elements)
        self.assertEqual(
            {tuple(sorted(face)) for face in surface.faces.numpy()}, {(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)}
        )
        np.testing.assert_array_equal(surface.edges.numpy(), [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
        np.testing.assert_array_equal(surface.vertices.numpy(), [0, 1, 2, 3])

    def test_two_tetrahedra_sharing_a_face_expose_six_faces_and_nine_edges(self):
        positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.3, 0.3, -1.0]])
        elements = np.array([[0, 1, 2, 3], [0, 2, 1, 4]])
        surface = ContactSurface(elements, positions, device=DEVICE)
        self.assert_closed_outward_surface(surface, positions, elements)
        triangles = {tuple(sorted(face)) for face in surface.faces.numpy()}
        self.assertEqual(len(triangles), 6)
        self.assertNotIn((0, 1, 2), triangles)
        self.assertEqual(surface.edges.shape[0], 9)
        self.assertEqual(surface.vertices.shape[0] - surface.edges.shape[0] + surface.faces.shape[0], 2)

    def test_box_surface_is_closed_with_euler_characteristic_two(self):
        mesh = load_mesh(BOX)[0]
        surface = ContactSurface(mesh.indices, mesh.vertices, device=DEVICE)
        self.assert_closed_outward_surface(surface, mesh.vertices, mesh.indices)
        counts = (surface.vertices.shape[0], surface.edges.shape[0], surface.faces.shape[0])
        # A 5 x 5 x 5 block of cubes: 6^3 - 4^3 boundary vertices and two triangles on each of 150 squares.
        self.assertEqual(counts, (152, 450, 300))
        self.assertEqual(counts[0] - counts[1] + counts[2], 2)
        self.assertEqual(int(surface.is_surface.numpy().sum()), 152)

    def test_invalid_input_is_rejected(self):
        positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        elements = np.array([[0, 1, 2, 3]])
        bad = positions.copy()
        bad[0, 0] = np.nan
        for arguments, options in (
            ((np.array([[0, 1, 2]]), positions), {}),
            ((np.empty((0, 4), dtype=np.int32), positions), {}),
            ((elements, bad), {}),
            ((elements, positions[:3]), {}),
            ((elements, positions), {"filter_rings": 0}),
            ((elements, positions), {"filter_rings": 1.5}),
            ((elements, positions), {"filter_rings": True}),
            ((elements, positions), {"filter_rings": np.float64(2.0)}),
            ((elements, positions), {"filter_rings": np.int64(0)}),
            ((elements, positions), {"rest_exclusion_radius": -1.0}),
            ((elements, positions), {"rest_exclusion_radius": np.inf}),
        ):
            with self.assertRaises(ValueError):
                ContactSurface(*arguments, device=DEVICE, **options)


class TestContactSurfaceFilters(unittest.TestCase):
    def test_one_ring_excludes_only_incident_pairs(self):
        positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.3, 0.3, -1.0]])
        surface = ContactSurface(np.array([[0, 1, 2, 3], [0, 2, 1, 4]]), positions, filter_rings=1, device=DEVICE)
        faces, edges = surface.faces.numpy(), surface.edges.numpy()
        for vertex, row in zip(
            surface.vertices.numpy(), _rows(surface.vt_filter_offsets, surface.vt_filter), strict=True
        ):
            np.testing.assert_array_equal(row, np.nonzero((faces == vertex).any(axis=1))[0])
        for edge, row in enumerate(_rows(surface.ee_filter_offsets, surface.ee_filter)):
            sharing = np.nonzero(np.isin(edges, edges[edge]).any(axis=1))[0]
            np.testing.assert_array_equal(row, sharing[sharing > edge])
        # Each apex stays testable against the three triangles of the other tetrahedron.
        for apex in (3, 4):
            self.assertEqual(len(faces) - len(_rows(surface.vt_filter_offsets, surface.vt_filter)[apex]), 3)

    def test_filters_match_a_dense_construction_for_one_two_and_three_rings(self):
        mesh = load_mesh(BOX)[0]
        hops = _hops(mesh.indices, len(mesh.vertices), limit=2)
        for rings in (1, 2, 3):
            surface = ContactSurface(mesh.indices, mesh.vertices, filter_rings=rings, device=DEVICE)
            _assert_filters_equal(self, surface, *_ring_filters(surface, hops, rings))

    def test_numpy_integers_are_accepted_as_filter_rings(self):
        mesh = load_mesh(BOX)[0]
        plain = ContactSurface(mesh.indices, mesh.vertices, filter_rings=2, device=DEVICE)
        one_ring = ContactSurface(mesh.indices, mesh.vertices, filter_rings=1, device=DEVICE)
        self.assertGreater(plain.vt_filter.shape[0], one_ring.vt_filter.shape[0])
        for integer in (np.int32, np.int64, np.uint8):
            surface = ContactSurface(mesh.indices, mesh.vertices, filter_rings=integer(2), device=DEVICE)
            self.assertIs(type(surface.filter_rings), int)
            self.assertEqual(surface.filter_rings, 2)
            for name in ("vt_filter_offsets", "vt_filter", "ee_filter_offsets", "ee_filter"):
                np.testing.assert_array_equal(getattr(surface, name).numpy(), getattr(plain, name).numpy())

    def test_hops_run_through_the_interior_of_the_mesh(self):
        mesh = load_mesh(BOX)[0]
        surface = ContactSurface(mesh.indices, mesh.vertices, filter_rings=2, device=DEVICE)
        whole = _ring_filters(surface, _hops(mesh.indices, len(mesh.vertices), limit=1), rings=2)
        boundary_links = surface.edges.numpy()
        boundary = _ring_filters(
            surface, _hops(mesh.indices, len(mesh.vertices), limit=1, links=boundary_links), rings=2
        )
        # The box has interior edges that join two boundary vertices, so the two graphs give different filters;
        # the surface must follow the graph of the whole mesh.
        self.assertGreater(int(whole[0].sum()), int(boundary[0].sum()))
        self.assertGreater(int(whole[1].sum()), int(boundary[1].sum()))
        _assert_filters_equal(self, surface, *whole)

    def test_rest_exclusion_adds_exactly_the_pairs_below_the_radius(self):
        positions, elements = _two_boxes(gap=0.004)
        ring_only = ContactSurface(elements, positions, filter_rings=2, device=DEVICE)
        faces, edges, vertices = ring_only.faces.numpy(), ring_only.edges.numpy(), ring_only.vertices.numpy()
        rest = positions.astype(np.float32).astype(np.float64)
        corners = rest[faces]
        vt_distance = _point_triangle_distance(
            rest[vertices][:, None], corners[None, :, 0], corners[None, :, 1], corners[None, :, 2]
        )
        ends = rest[edges]
        ee_distance = _segment_segment_distance(ends[:, None, 0], ends[:, None, 1], ends[None, :, 0], ends[None, :, 1])
        upper = np.triu(np.ones_like(ee_distance, dtype=bool), k=1)
        vt_ring, ee_ring = _ring_filters(ring_only, _hops(elements, len(positions), limit=1), rings=2)
        _assert_filters_equal(self, ring_only, vt_ring, ee_ring)
        # 0.03 m reaches across the gap only; 0.2 m fills rows beyond the first capacity of the rest detection
        # (32), so the capacity must have grown for the second radius to pass.
        for radius, least_row in ((0.03, 1), (0.2, 33)):
            surface = ContactSurface(elements, positions, filter_rings=2, rest_exclusion_radius=radius, device=DEVICE)
            vt_close = vt_distance < radius
            ee_close = (ee_distance < radius) & upper
            self.assertGreaterEqual(int((vt_close & ~vt_ring).sum(axis=1).max()), least_row)
            self.assertGreaterEqual(int((ee_close & ~ee_ring).sum(axis=1).max()), least_row)
            # Pairs whose distance lies within the FP32 tolerance of the radius may fall on either side.
            vt_open = (np.abs(vt_distance - radius) < DISTANCE_TOLERANCE) & ~vt_ring
            ee_open = (np.abs(ee_distance - radius) < DISTANCE_TOLERANCE) & upper & ~ee_ring
            vt_stored = np.zeros_like(vt_ring)
            for row, entries in enumerate(_rows(surface.vt_filter_offsets, surface.vt_filter)):
                self.assertTrue(np.all(np.diff(entries) > 0))
                vt_stored[row, entries] = True
            ee_stored = np.zeros_like(ee_ring)
            for row, entries in enumerate(_rows(surface.ee_filter_offsets, surface.ee_filter)):
                self.assertTrue(np.all(np.diff(entries) > 0))
                ee_stored[row, entries] = True
            np.testing.assert_array_equal(vt_stored | vt_open, vt_ring | vt_close | vt_open)
            np.testing.assert_array_equal(ee_stored | ee_open, ee_ring | ee_close | ee_open)
            self.assertLess(int(vt_open.sum() + ee_open.sum()), 10)


if __name__ == "__main__":
    unittest.main()
