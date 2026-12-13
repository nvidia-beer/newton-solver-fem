# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""The interpenetration measurement of the cut body gives the known answer on states built by hand."""

import importlib.util
import os
import sys
import unittest
from pathlib import Path

import numpy as np
import warp as wp
from newton.viewer import ViewerNull

from newton_solver_fem.examples import example_soft_baymax_cg as cg
from newton_solver_fem.examples import example_soft_baymax_neural as neural

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")


def _load(path):
    """Load a module of the repository by its path, so that this file runs under discovery and as tests.<module>."""
    name = path.stem
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


interpenetration = _load(Path(__file__).parent / "cut_interpenetration.py")
# The cube of edge 0.1 m in six tetrahedra around one diagonal, 1 m above the floor, and its blade at x = 3 mm.
cube = _load(Path(__file__).parent / "test_cut_example_neural.py")

NO_VERTEX = {
    "cut_face_vertex_in_other_piece": 0,
    "cut_face_vertex_in_own_piece": 0,
    "exterior_vertex_in_other_piece": 0,
    "exterior_vertex_in_own_piece": 0,
}


def _overlap(measured):
    """The two counts that are zero when nothing has passed through anything."""
    return measured["material"]["vertices_deeper_than_0.001_mm"], measured["piercing"]["edge_triangle_crossings"]


def _halves(example):
    """The particles of the two pieces of a body cut once across x, the piece at lower x first.

    Every fragment keeps the four nodes of its tetrahedron, also those on the far side of the cut, so the
    pieces are told apart by where their surface is.
    """
    count, fragments = example._surface_count, example.fragment_count
    nodes = example.surface.vertex_nodes.numpy()[: 3 * count]
    weights = example.surface.weights.numpy()[: 3 * count]
    x = np.einsum("vk,vk->v", weights, example.state_0.particle_q.numpy()[nodes][:, :, 0])
    surface_labels = np.repeat(example.surface.components.numpy()[:count], 3)
    labels = example.cutter.material_components.numpy()[:fragments]
    elements = example.model.tet_indices.numpy()[:fragments]
    pieces = np.unique(labels)
    order = np.argsort([float(x[surface_labels == label].mean()) for label in pieces])
    return [np.unique(elements[labels == pieces[index]]) for index in order]


class TestCutInterpenetration(unittest.TestCase):
    def check_known_states(self, module):
        """Slice the resting Baymax in two and move one half by hand: the measurement returns the motion."""
        with wp.ScopedDevice(DEVICE):
            viewer = ViewerNull()
            example = module.Example(viewer, module.Example.create_parser().parse_args(["--gravity", "0"]))
            self.addCleanup(viewer.close)
            cache = interpenetration.FragmentGeometry()

            intact = interpenetration.measure(example, cache)
            self.assertEqual(_overlap(intact), (0, 0))
            self.assertEqual((intact["fragments"], intact["pieces"]), (len(example.reference_elements), 1))
            self.assertEqual(intact["material"]["cut_face_vertices"], 0)
            # The body starts at its drop height above the floor.
            self.assertAlmostEqual(intact["floor"]["lowest_surface_point_mm"], 1.0e3 * example.args.drop_height, 3)

            rest = example.reference_positions
            middle = float(0.5 * (rest[:, 0].min() + rest[:, 0].max()))
            blade = np.asarray(
                ((middle, -10.0, -10.0), (middle, 10.0, -10.0), (middle, 10.0, 10.0), (middle, -10.0, 10.0))
            )
            self.assertTrue(example.cut(blade[np.asarray(((0, 1, 2), (0, 2, 3)))]), example.cut_error)
            sliced = interpenetration.measure(example, cache)
            # The two faces of the cut coincide: that is no overlap.
            self.assertEqual(_overlap(sliced), (0, 0))
            self.assertEqual((sliced["fragments"], sliced["pieces"]), (example.fragment_count, 2))
            cut_face_vertices = sliced["material"]["cut_face_vertices"]
            self.assertGreater(cut_face_vertices, 100)
            self.assertEqual(interpenetration.measure(example, cache), sliced)

            count = example.fragment_count
            labels = example.cutter.material_components.numpy()[:count]
            elements = example.model.tet_indices.numpy()[:count]
            q = example.state_0.particle_q.numpy().copy()
            halves = sorted(
                (np.unique(elements[labels == label]) for label in np.unique(labels)),
                key=lambda nodes: float(q[nodes, 0].mean()),
            )
            low = halves[0]

            def moved_low_half(positions):
                state = q.copy()
                state[low] = positions
                example.state_0.particle_q.assign(state)
                return interpenetration.measure(example, cache)

            for shift in (0.0005, 0.005):
                with self.subTest(pushed_m=shift):
                    material = moved_low_half(q[low] + (shift, 0.0, 0.0))["material"]
                    self.assertEqual(material["cut_face_vertices"], cut_face_vertices)
                    self.assertGreater(material["vertices_deeper_than_0.01_mm"], 0.5 * cut_face_vertices)
                    for depth in ("reference_depth", "world_depth"):
                        self.assertLess(abs(material[depth]["max_mm"] - 1.0e3 * shift), 20.0 * shift + 0.002)
                    classes = material["classes_deeper_than_0.01_mm"]
                    self.assertGreater(classes["cut_face_vertex_in_other_piece"], 0.25 * cut_face_vertices)
                    self.assertEqual(classes["cut_face_vertex_in_own_piece"], 0)
                    self.assertEqual(classes["exterior_vertex_in_own_piece"], 0)

            with self.subTest("pulled apart"):
                self.assertEqual(_overlap(moved_low_half(q[low] - (0.005, 0.0, 0.0))), (0, 0))

            with self.subTest("turned"):
                # A turn about the vertical axis in the cut plane puts half of the cut face into the other half
                # of the body, and edges of its rim through the other cut face.
                angle, centre = 0.05, np.array((middle, float(q[:, 1].mean()), 0.0), dtype=np.float32)
                cosine, sine = np.float32(np.cos(angle)), np.float32(np.sin(angle))
                turn = np.array(((cosine, -sine, 0.0), (sine, cosine, 0.0), (0.0, 0.0, 1.0)), dtype=np.float32)
                turned = moved_low_half((q[low] - centre) @ turn.T + centre)
                self.assertGreater(turned["material"]["vertices_deeper_than_0.01_mm"], 0)
                self.assertGreater(turned["piercing"]["edge_triangle_crossings"], 0)
                self.assertGreater(turned["piercing"]["between_pieces"], 0)
                self.assertFalse(turned["piercing"]["buffer_overflow"])

    def test_known_states_of_the_body_of_solverfem(self):
        self.check_known_states(cg)

    def test_known_states_of_the_body_of_the_neural_solver(self):
        self.check_known_states(neural)

    def check_known_states_of_the_cube(self, module):
        """Cut the cube at x = 3 mm and set states by hand whose depths and classes are known in closed form."""
        with cube._cube_example("--gravity", "0", module=module) as example:
            cache = interpenetration.FragmentGeometry()
            self.assertTrue(example.cut(cube._vertical_blade()), example.cut_error)
            q = example.state_0.particle_q.numpy().copy()
            low, high = _halves(example)
            self.assertEqual(len(np.intersect1d(low, high)), 0)

            def measured(change):
                state = q.copy()
                change(state)
                example.state_0.particle_q.assign(state)
                return interpenetration.measure(example, cache)

            sliced = measured(lambda state: None)
            self.assertEqual(_overlap(sliced), (0, 0))
            self.assertEqual(sliced["pieces"], 2)
            # The plane meets nine edges of the tetrahedra: four edges of the cube, four diagonals of its faces
            # and the diagonal of the cube. Each cut face has those nine vertices; the cube has eight corners.
            self.assertEqual(sliced["material"]["cut_face_vertices"], 18)
            self.assertEqual(sliced["material"]["surface_vertices"], 26)

            def stretch_and_move(state):
                state[high, 0] = 0.003 + 2.0 * (state[high, 0] - 0.003)
                state[low] += (0.004, 0.006, 0.008)

            with self.subTest("one half stretched, the other moved into it"):
                # The high half is twice as long along x and keeps its cut face; the low half is moved 4 mm
                # along x into it and 6 mm and 8 mm along the cut. Four vertices of each cut face are then 4 mm
                # behind the other cut face, and nearer to it than to any other skin. For the four in the
                # stretched half those 4 mm are 2 mm of its reference.
                material = measured(stretch_and_move)["material"]
                self.assertEqual(material["vertices_deeper_than_1_mm"], 8)
                reference, world = material["reference_depth"], material["world_depth"]
                self.assertEqual((reference["count"], world["count"]), (8, 8))
                self.assertAlmostEqual(reference["max_mm"], 4.0, delta=1.0e-3)
                self.assertAlmostEqual(reference["median_mm"], 3.0, delta=1.0e-3)
                self.assertAlmostEqual(world["max_mm"], 4.0, delta=1.0e-3)
                self.assertAlmostEqual(world["median_mm"], 4.0, delta=1.0e-3)
                self.assertEqual(
                    material["classes_deeper_than_0.01_mm"], {**NO_VERTEX, "cut_face_vertex_in_other_piece": 8}
                )

            def fold(state):
                state[low, 0] -= 0.05
                # The corner (0.05, -0.05, 0) of the cube belongs to two tetrahedra. The point is inside a
                # third one, at the weights (0.1, 0.1, 0.4, 0.4) of its corners, 10 mm under the face y = 0.05.
                corner = high[np.abs(state[high] - np.float32((0.05, -0.05, 1.0))).max(axis=1) < 1.0e-6]
                self.assertEqual(len(corner), 1)
                state[corner] = (0.03, 0.04, 1.04)

            with self.subTest("a corner folded into its own piece"):
                folded = measured(fold)
                material = folded["material"]
                self.assertEqual(material["vertices_deeper_than_1_mm"], 1)
                for depth in ("reference_depth", "world_depth"):
                    self.assertEqual(material[depth]["count"], 1)
                    self.assertAlmostEqual(material[depth]["max_mm"], 10.0, delta=1.0e-3)
                self.assertEqual(
                    material["classes_deeper_than_0.01_mm"], {**NO_VERTEX, "exterior_vertex_in_own_piece": 1}
                )
                # The edges at the folded corner pass through the skin of their own piece.
                self.assertGreater(folded["piercing"]["within_one_piece"], 0)
                self.assertEqual(folded["piercing"]["between_pieces"], 0)

            def push(state):
                state[low, 0] += 0.004

            with self.subTest("one half pushed along the normal of the cut"):
                # Eight vertices of each cut face stay on the skin of the other half. The ninth, on the
                # diagonal of the cube, is 4 mm inside the other half, on the face between two of its
                # fragments: it is inside neither, so the vertex count misses it, and the edges show it.
                pushed = measured(push)
                self.assertEqual(pushed["material"]["vertices_deeper_than_0.001_mm"], 0)
                self.assertEqual(pushed["piercing"]["between_pieces"], 4)
                self.assertEqual(pushed["piercing"]["within_one_piece"], 0)

    def test_known_states_of_the_cube_of_solverfem(self):
        self.check_known_states_of_the_cube(cg)

    def test_known_states_of_the_cube_of_the_neural_solver(self):
        self.check_known_states_of_the_cube(neural)


if __name__ == "__main__":
    unittest.main()
