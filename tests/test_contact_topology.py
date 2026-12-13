# SPDX-License-Identifier: Apache-2.0

"""Boundary endpoint identity follows mechanical bindings, including cut sides."""

import unittest
from types import SimpleNamespace

import numpy as np

from newton_solver_fem._src.cutting.contact_topology import build_surface_vertex_ids


class HostArray:
    """Only the host-read interface needed for topology preparation."""

    def __init__(self, values):
        self.values = np.asarray(values)
        self.shape = self.values.shape

    def numpy(self):
        return self.values


def surface(nodes, weights, *, capacity=None):
    capacity = len(nodes) // 3 if capacity is None else capacity
    reserved_nodes = np.zeros((3 * capacity, 4), dtype=np.int32)
    reserved_weights = np.full((3 * capacity, 4), np.nan, dtype=np.float32)
    if len(nodes):
        reserved_nodes[: len(nodes)] = nodes
    if len(weights):
        reserved_weights[: len(weights)] = weights
    return SimpleNamespace(
        components=HostArray(np.zeros(capacity, dtype=np.int32)),
        vertex_nodes=HostArray(reserved_nodes),
        weights=HostArray(reserved_weights),
    )


class TestContactTopology(unittest.TestCase):
    def test_shared_bindings_match_across_parent_faces_and_repeated_nodes(self):
        mesh = surface(
            [[2, 5, 7, 8], [5, 2, 19, 20], [2, 2, 5, 77]],
            [[0.25, 0.75, 0, 0], [0.75, 0.25, 0, 0], [0.125, 0.125, 0.75, 0]],
            capacity=2,
        )
        ids = build_surface_vertex_ids(mesh, 1)
        np.testing.assert_array_equal(ids, [0, 0, 0, -1, -1, -1])
        self.assertEqual(ids.dtype, np.int32)

    def test_cut_side_nodes_and_distinct_points_on_same_support_stay_separate(self):
        mesh = surface(
            [[2, 5, 7, 8], [102, 105, 107, 108], [2, 5, 7, 8]],
            [[0.25, 0.75, 0, 0], [0.25, 0.75, 0, 0], [0.5, 0.5, 0, 0]],
        )
        np.testing.assert_array_equal(build_surface_vertex_ids(mesh, 1), [0, 1, 2])

    def test_weight_rounding_across_bin_boundary_and_tiny_zero_coefficients(self):
        mesh = surface(
            [[2, 5, 7, 8], [2, 5, 19, 20], [2, 5, 21, 22]],
            [[0.2500009, 0.7499991, 0, 0], [0.2500011, 0.7499989, 0, 0], [0.250001, 0.7499985, 0.0000005, 0]],
        )
        np.testing.assert_array_equal(build_surface_vertex_ids(mesh, 1), [0, 0, 0])

    def test_repeated_tiny_coefficients_combine_before_zero_filtering(self):
        mesh = surface(
            [[2, 5, 5, 8], [2, 5, 19, 20], [2, 6, 21, 22]],
            [[0.9999982, 0.0000009, 0.0000009, 0], [0.9999982, 0.0000018, 0, 0], [0.9999982, 0.0000018, 0, 0]],
        )
        np.testing.assert_array_equal(build_surface_vertex_ids(mesh, 1), [0, 0, 1])

    def test_empty_surface_does_not_read_uninitialized_binding_rows(self):
        mesh = surface([], [], capacity=2)
        np.testing.assert_array_equal(build_surface_vertex_ids(mesh, 0), np.full(6, -1, dtype=np.int32))

    def test_invalid_count_and_invalid_active_bindings_fail(self):
        mesh = surface([[1, 2, 3, 4]] * 3, [[0.25, 0.25, 0.25, 0.25]] * 3)
        for count in (-1, 2, 0.5):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "count"):
                build_surface_vertex_ids(mesh, count)
        for bad in ((np.nan, 0, 0, 1), (-0.1, 0, 0, 1.1), (0.1, 0.1, 0.1, 0.1)):
            mesh.weights.values[0] = bad
            with self.subTest(weights=bad), self.assertRaisesRegex(ValueError, "weights"):
                build_surface_vertex_ids(mesh, 1)


if __name__ == "__main__":
    unittest.main()
