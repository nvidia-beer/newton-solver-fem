# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""The cutting example gives the neural soft optimizer self-contact on the cut body unless ``--no-self-collision``.

The body is a cube of six tetrahedra in place of the Baymax of the example, so the checks run on any device;
the hold on the sliced Baymax itself runs on CUDA.
"""

import dataclasses
import os
import unittest
from contextlib import contextmanager
from itertools import permutations
from unittest.mock import patch

import newton
import numpy as np
import warp as wp
from newton.viewer import ViewerNull

from newton_solver_fem import EmbeddedContactSurface
from newton_solver_fem.examples import _soft_baymax
from newton_solver_fem.examples import example_soft_baymax_neural as cutting

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")
ON_CUDA = wp.get_device(DEVICE).is_cuda
SETTINGS = cutting.SELF_CONTACT
# The cube starts with its lower face this far above the floor [m].
DROP = 0.01


def cube():
    """A cube of edge 0.1 m in six tetrahedra around one diagonal: nodes [m], shape (8, 3), and elements (6, 4)."""
    points = np.asarray([(x, y, z) for x in (-0.05, 0.05) for y in (-0.05, 0.05) for z in (0.0, 0.1)])
    elements = []
    for first, second, _ in permutations(range(3)):
        nodes = [0, 1 << first, (1 << first) | (1 << second), 7]
        corners = points[nodes]
        if np.linalg.det((corners[1:] - corners[0]).T) < 0:
            nodes[1], nodes[2] = nodes[2], nodes[1]
        elements.append(nodes)
    return points, np.asarray(elements, dtype=np.int32)


@contextmanager
def cube_example(*arguments, settings=SETTINGS):
    """Yield the example on the cube with the neural solver; ``settings`` replace its self-contact settings."""
    args = cutting.Example.create_parser().parse_args(
        ["--drop_height", str(DROP), "--fragment_capacity", "64", *arguments]
    )
    with (
        wp.ScopedDevice(DEVICE),
        patch.object(_soft_baymax, "load_baymax", side_effect=cube),
        patch.object(cutting, "SELF_CONTACT", settings),
    ):
        viewer = ViewerNull()
        try:
            yield cutting.Example(viewer, args)
        finally:
            viewer.close()


def horizontal_blade(height, reach=0.2):
    """The two triangles of a square blade in the plane z = ``height`` [m], shape (2, 3, 3).

    The square is centred above the origin with edges of ``2 reach`` [m]: 0.2 m passes through the whole cube.
    """
    corners = np.asarray(
        ((-reach, -reach, height), (reach, -reach, height), (reach, reach, height), (-reach, reach, height))
    )
    return corners[np.asarray(((0, 1, 2), (0, 2, 3)))]


class Panel:
    """Collects the lines that the example writes to its side panel; no control is used."""

    def __init__(self):
        self.lines = []

    def text(self, line):
        self.lines.append(line)

    text_wrapped = text

    def button(self, label):
        return False

    def combo(self, label, index, items):
        return False, index

    def checkbox(self, label, value):
        return False, value

    def slider_float(self, label, value, *limits):
        return False, value


def panel_lines(example):
    panel = Panel()
    example.gui(panel)
    return panel.lines


def audit(example):
    return example.solver.contact_surface.audit(example.state_0.particle_q, radius=1.2 * SETTINGS.contact_radius)


class TestNeuralCutSelfContact(unittest.TestCase):
    def test_with_no_self_collision_cut_surfaces_pass_and_the_panel_says_so(self):
        with cube_example("--no-self-collision") as example:
            self.assertIsNone(example.solver.contact)
            self.assertIsNone(example.solver.contact_surface)
            self.assertTrue(example.cut(horizontal_blade(DROP + 0.052)))
            self.assertIsNone(example.solver.contact_surface)
            self.assertTrue(any(line.startswith("No self-contact") for line in panel_lines(example)))

    def test_every_accepted_cut_builds_the_contact_surface_of_the_body_from_the_one_before(self):
        # Self-contact is the default of the example.
        with cube_example() as example:
            first = example.solver.contact_surface
            self.assertIsInstance(first, EmbeddedContactSurface)
            self.assertEqual(
                (first.contact_radius, first.filter_rings, first.rest_exclusion_radius),
                (SETTINGS.contact_radius, SETTINGS.filter_rings, SETTINGS.rest_exclusion_radius),
            )
            # The uncut cube has its twelve boundary triangles and no proxy below a cut face.
            self.assertEqual(first.faces.shape[0], 12)
            self.assertFalse(first.proxy_depths.any())
            self.assertIs(example.solver.contact.detector.surface, first)

            # A stroke that meets no material keeps the solver and its surface.
            self.assertFalse(example.cut(horizontal_blade(DROP + 0.5)))
            self.assertIs(example.solver.contact_surface, first)

            self.assertTrue(example.cut(horizontal_blade(DROP + 0.052)))
            second = example.solver.contact_surface
            self.assertIsNot(second, first)
            self.assertIs(example.solver.contact.detector.surface, second)
            recessed = second.proxy_depths > 0.0
            self.assertTrue(recessed.any())
            self.assertLessEqual(second.proxy_depths.max(), 0.5 * SETTINGS.contact_radius * (1.0 + 1.0e-6))
            self.assertFalse(second.carried.any())

            # The second cut keeps the points under the faces of the first as the material points they were.
            self.assertTrue(example.cut(horizontal_blade(DROP + 0.027)))
            third = example.solver.contact_surface
            self.assertIsNot(third, second)
            self.assertTrue(third.carried.any())
            self.assertGreater(np.count_nonzero(third.proxy_depths > 0.0), np.count_nonzero(recessed))
            self.assertFalse(any("self-contact" in line.lower() for line in panel_lines(example)))

    def slice_and_step(self, example, frames, after_frame=None):
        """Slice the cube 48 mm under its top and step ``frames`` frames, calling ``after_frame`` after each.

        Returns the smallest height [m] of the centre of mass of the upper piece over that of the lower one.
        """
        self.assertTrue(example.cut(horizontal_blade(float(example.state_0.particle_q.numpy()[:8, 2].max()) - 0.048)))
        labels = example.cutter.material_components.numpy()[: example.fragment_count]
        nodes = example.model.tet_indices.numpy()[: example.fragment_count]
        pieces = [np.unique(nodes[labels == label]) for label in np.unique(labels)]
        self.assertEqual(len(pieces), 2)
        mass = example.model.cut_physical_mass.numpy().astype(np.float64)
        smallest = np.inf
        for _ in range(frames):
            example.step()
            q = example.state_0.particle_q.numpy().astype(np.float64)
            lower, upper = sorted(float(mass[piece] @ q[piece, 2] / mass[piece].sum()) for piece in pieces)
            smallest = min(smallest, upper - lower)
            if after_frame is not None:
                after_frame()
        return smallest

    def test_the_piece_cut_off_stays_on_the_other_with_the_surface_apart(self):
        # The centre of the upper piece starts 50 mm above the centre of the lower one and falls to it within a
        # tenth of a second where nothing holds it. With self-contact the momentum balance holds the common
        # centre of the pieces only, and the floor and the contact have no friction. Measured on the CPU: after
        # the landing the pieces slide apart at 0.12 m/s, and the upper one leaves the lower one after 27
        # frames. The check therefore ends after 20.
        with cube_example("--self-collision") as example:
            audits = []
            height = self.slice_and_step(example, 20, lambda: audits.append(audit(example)))
            self.assertEqual(sum(measured.crossings + measured.enclosed_vertices for measured in audits), 0)
            self.assertGreater(height, 0.04)
            self.assertEqual(example.solver.contact_overflow(), (0, 0))
            example.test_final()
            self.assertEqual(example.dropped_pairs, (0, 0))
        with cube_example("--no-self-collision") as example:
            self.assertLess(self.slice_and_step(example, 20), 0.02)

    def test_pairs_dropped_from_full_rows_reach_the_panel_and_fail_the_final_check(self):
        short = dataclasses.replace(SETTINGS, vt_capacity=1, ee_capacity=1)
        with cube_example("--self-collision", settings=short) as example:
            self.assertTrue(example.cut(horizontal_blade(DROP + 0.052)))
            example.step()
            lines = [line for line in panel_lines(example) if line.startswith("Self-contact dropped")]
            self.assertEqual(len(lines), 1)
            vertex_triangle, edge_edge = example.dropped_pairs
            self.assertGreater(vertex_triangle + edge_edge, 0)
            self.assertIn(f"{vertex_triangle} vertex-triangle and {edge_edge} edge-edge pairs", lines[0])
            with self.assertRaisesRegex(AssertionError, "overflowed"):
                example.test_final()

    def test_the_final_check_fails_when_the_body_has_left_the_scene(self):
        with cube_example("--self-collision") as example:
            start = example.state_0.particle_q.numpy().copy()
            active = (example.model.particle_flags.numpy() & int(newton.ParticleFlags.ACTIVE)) != 0
            self.assertTrue(active.any() and not active.all())
            # Rows of the pool that hold no material are not part of the body, wherever they are.
            moved = start.copy()
            moved[~active] += (0.0, 0.0, 2.0 * _soft_baymax.SCENE_RADIUS)
            example.state_0.particle_q.assign(moved)
            example.test_final()
            # The cube as it is, moved as a whole: nothing but its distance from the origin has changed.
            moved = start.copy()
            moved[active] += (0.0, 0.0, _soft_baymax.SCENE_RADIUS)
            example.state_0.particle_q.assign(moved)
            with self.assertRaisesRegex(AssertionError, "left the scene"):
                example.test_final()


@unittest.skipUnless(ON_CUDA, "Baymax takes seconds per frame on the CPU")
class TestHoldOnSlicedBaymax(unittest.TestCase):
    """A hold lifts the piece of a sliced Baymax that it grips; the other piece stays on the floor."""

    # Frames in which Baymax comes to rest on the floor, between the hold and the slice, and after the lift.
    REST, HELD, LIFTED = 150, 10, 40
    # The target of the hold jumps up by this much [m].
    LIFT = 0.15

    def test_a_lifted_hold_leaves_the_piece_it_does_not_grip_on_the_floor(self):
        args = cutting.Example.create_parser().parse_args(["--self-collision"])
        with wp.ScopedDevice(DEVICE):
            viewer = ViewerNull()
            try:
                example = cutting.Example(viewer, args)
                for _ in range(self.REST):
                    example.step()
                count = len(example.reference_positions)
                mass = example.model.cut_physical_mass.numpy().astype(np.float64)
                q = example.state_0.particle_q.numpy().astype(np.float64)
                centre = mass[:count] @ q[:count] / mass[:count].sum()
                top = float(q[:count, 2].max())
                origin = np.array((centre[0], centre[1], top + 1.0), dtype=np.float32)
                point = example._begin_pick(origin, np.array((0.0, 0.0, -1.0), dtype=np.float32))
                self.assertIsNotNone(point)
                for _ in range(self.HELD):
                    example.step()
                self.assertTrue(example.cut(horizontal_blade(float(centre[2]), reach=1.0)))
                labels = example.cutter.material_components.numpy()[: example.fragment_count]
                nodes = example.model.tet_indices.numpy()[: example.fragment_count]
                pieces = [np.unique(nodes[labels == label]) for label in np.unique(labels)]
                self.assertEqual(len(pieces), 2)
                anchors = np.unique(example.holds.nodes.numpy()[example.holds.enabled.numpy() != 0])
                held = [piece for piece in pieces if np.isin(anchors, piece).all()]
                free = [piece for piece in pieces if not np.isin(anchors, piece).any()]
                self.assertEqual((len(held), len(free)), (1, 1))
                held, free = held[0], free[0]
                example.step()
                start = example.state_0.particle_q.numpy().astype(np.float64)
                target = np.asarray(point, dtype=np.float32) + np.array((0.0, 0.0, self.LIFT), dtype=np.float32)
                example._move_pick(target)
                rises, highest = [], []
                for _ in range(self.LIFTED):
                    example.step()
                    q = example.state_0.particle_q.numpy().astype(np.float64)
                    rises.append(float(np.median(q[free, 2] - start[free, 2])))
                    highest.append(float(q[np.concatenate((held, free)), 2].max()))
                mass = example.model.cut_physical_mass.numpy().astype(np.float64)
                lifted = float(mass[held] @ (q[held, 2] - start[held, 2]) / mass[held].sum())
                # Measured in 48 runs of 2 s with holds that jump, are dragged or stay: the nodes of the piece
                # without a hold rise by at most 1.9 mm in the median, and the highest node of the body reaches
                # 0.455 m. Without the rest exclusion of the example, in 13 such runs with this jump, the body
                # left the scene in 5, 20 to 92 m up, and the same nodes rose by 17 to 113 mm in the other 8.
                self.assertLess(max(rises), 0.005)
                self.assertLess(max(highest), top + self.LIFT + 0.05)
                # The held piece follows its hold: measured, its centre has risen 125 mm by then.
                self.assertGreater(lifted, 0.1)
                example.test_final()
            finally:
                viewer.close()


if __name__ == "__main__":
    unittest.main()
