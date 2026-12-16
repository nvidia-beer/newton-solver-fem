# SPDX-License-Identifier: Apache-2.0
"""Surface groups depend on connectivity, including coincident or isolated vertices."""

import unittest

import numpy as np

from newton_solver_fem._src.geometry.collision_groups import vertex_groups


class TestCollisionGroups(unittest.TestCase):
    def test_empty_and_isolated_vertices(self):
        self.assertEqual(vertex_groups(0, []).shape, (0,))
        np.testing.assert_array_equal(vertex_groups(5, []), np.arange(5))

    def test_shuffled_repeated_and_reversed_edges_preserve_components(self):
        edges = np.array([[5, 2], [2, 8], [3, 1], [1, 6], [6, 3], [9, 9]], dtype=np.int32)
        expected = np.array([0, 1, 2, 1, 3, 2, 1, 4, 2, 5], dtype=np.int32)
        np.testing.assert_array_equal(vertex_groups(10, edges), expected)
        repeated = np.concatenate((edges, edges[:, ::-1], edges))
        np.testing.assert_array_equal(vertex_groups(10, np.random.default_rng(7).permutation(repeated)), expected)

    def test_long_connected_path_has_one_group(self):
        edges = np.column_stack((np.arange(4095), np.arange(1, 4096)))
        np.testing.assert_array_equal(vertex_groups(4096, edges[::-1]), 0)


if __name__ == "__main__":
    unittest.main()
