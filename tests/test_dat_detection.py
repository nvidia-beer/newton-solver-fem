# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""The surface contact detector records exactly the unfiltered pairs closer than its query radius."""

import importlib.util
import itertools
import math
import os
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import warp as wp

from newton_solver_fem._src.geometry.collision_groups import vertex_groups
from newton_solver_fem._src.solvers.neural_soft_optimizer.contact import detection
from newton_solver_fem._src.solvers.neural_soft_optimizer.contact.detection import (
    _BOX_BUFFER,
    _PAIR_CAPACITY,
    _PAIR_THREADS,
    SurfaceContactDetector,
    _morton_order,
    pair_threads,
)
from newton_solver_fem._src.solvers.neural_soft_optimizer.contact.surface import ContactSurface

_SPEC = importlib.util.spec_from_file_location("dat_fixture", Path(__file__).with_name("dat_fixture.py"))
fixture = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fixture)
_point_triangle_distance, _segment_segment_distance = fixture.point_triangle_distance, fixture.segment_segment_distance
_block, _folded, SPACING = fixture.block, fixture.folded, fixture.SPACING

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")

# The detector measures in FP32 and the reference in float64, both at the same FP32 positions. The detector
# forms a distance from coordinate differences inside a pair, so its rounding scales with the size of the pair
# (a few 1e-9 m for edges of 0.02 m) and not with the distance from the origin; a pair this close to the radius
# may fall on either side.
DISTANCE_TOLERANCE = 5.0e-7


def _sheet():
    """Return (rest, folded, tetrahedra) of a 12 x 4 x 1 sheet; the fold is perturbed so that no pair is special."""
    rest, tetrahedra = _block((12, 4, 1))
    noise = np.random.default_rng(7).uniform(-0.0008, 0.0008, rest.shape)
    return rest, _folded(rest, fold_at=4 * SPACING) + noise, tetrahedra


def _two_blocks():
    """Return (rest, tetrahedra) of two 3 x 3 x 3 blocks, the second tilted with a corner close to the first."""
    block, tetrahedra = _block((3, 3, 3))
    axis = np.array([1.0, 2.0, 0.5]) / np.linalg.norm([1.0, 2.0, 0.5])
    angle = 0.2
    cross = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    turn = np.eye(3) + np.sin(angle) * cross + (1.0 - np.cos(angle)) * cross @ cross
    other = block @ turn.T
    other[:, 0] += block[:, 0].max() - other[:, 0].min() + 0.003
    noise = np.random.default_rng(11).uniform(-0.0005, 0.0005, (2 * len(block), 3))
    return np.concatenate((block, other)) + noise, np.concatenate((tetrahedra, tetrahedra + len(block)))


def _filter_matrix(offsets, entries, columns):
    offsets, entries = offsets.numpy(), entries.numpy()
    dense = np.zeros((len(offsets) - 1, columns), dtype=bool)
    dense[np.repeat(np.arange(len(offsets) - 1), np.diff(offsets)), entries] = True
    return dense


def _reference_distances(surface, x):
    """Return the float64 distances of all (S, F) vertex-triangle and (E, E) edge-edge pairs and their filters."""
    faces, edges, vertices = surface.faces.numpy(), surface.edges.numpy(), surface.vertices.numpy()
    x = x.astype(np.float64)
    corners, ends = x[faces], x[edges]
    vt = _point_triangle_distance(x[vertices][:, None], corners[None, :, 0], corners[None, :, 1], corners[None, :, 2])
    ee = _segment_segment_distance(ends[:, None, 0], ends[:, None, 1], ends[None, :, 0], ends[None, :, 1])
    vt_filtered = _filter_matrix(surface.vt_filter_offsets, surface.vt_filter, len(faces))
    # Edge rows hold the pairs j > i only; everything at or below the diagonal counts as filtered.
    ee_filtered = _filter_matrix(surface.ee_filter_offsets, surface.ee_filter, len(edges)) | np.tri(
        len(edges), dtype=bool
    )
    return vt, vt_filtered, ee, ee_filtered


def _recorded(pairs, count, columns):
    """Return the dense matrix of the valid row entries after checking that rows are ascending and within capacity."""
    pairs, count = pairs.numpy(), count.numpy()
    assert count.min() >= 0 and count.max() <= pairs.shape[1]
    dense = np.zeros((len(count), columns), dtype=bool)
    for row in range(len(count)):
        entries = pairs[row, : count[row]]
        assert np.all(np.diff(entries) > 0)
        dense[row, entries] = True
    return dense


def _rows(pairs, count):
    """Return the valid entries of every row as a list of arrays."""
    pairs, count = pairs.numpy(), count.numpy()
    return [pairs[row, : count[row]].copy() for row in range(len(count))]


def _listed(detector):
    """Return the pairs of the rows as the pair list writes them, row after row: (v, f), then (-1 - i, j)."""
    vertices = detector.surface.vertices.numpy()
    listed = [
        (vertices[row], face) for row, faces in enumerate(_rows(detector.vt_pairs, detector.vt_count)) for face in faces
    ]
    listed += [
        (-1 - row, other) for row, others in enumerate(_rows(detector.ee_pairs, detector.ee_count)) for other in others
    ]
    return np.array(listed, dtype=np.int32).reshape(-1, 2)


def _in_order(pairs):
    """Return the pairs (n, 2) sorted by their first and then their second entry."""
    return pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]


def _other_device():
    """Return a Warp device other than DEVICE, or None where Warp has only one."""
    if wp.get_device(DEVICE).is_cuda:
        return "cpu"
    return "cuda:0" if wp.is_cuda_available() else None


class TestSurfaceContactDetector(unittest.TestCase):
    def test_grouped_trees_keep_cross_component_contacts_after_refit(self):
        rest, tetrahedra = _two_blocks()
        surface = ContactSurface(tetrahedra, rest, filter_rings=2, device=DEVICE)
        groups = vertex_groups(surface.vertex_count, surface.edges.numpy())
        active_groups = np.unique(groups[surface.vertices.numpy()])
        self.assertEqual(len(active_groups), 2)
        for primitive in (surface.faces.numpy(), surface.edges.numpy()):
            np.testing.assert_array_equal(groups[primitive], np.repeat(groups[primitive[:, :1]], primitive.shape[1], 1))
        x = wp.array(rest.astype(np.float32), dtype=wp.vec3, device=DEVICE)
        for constructor in ("sah", "median", "lbvh"):
            for capacity in (3, 128):
                with self.subTest(constructor=constructor, capacity=capacity):
                    options = dict(vt_capacity=capacity, ee_capacity=capacity, bvh_constructor=constructor)
                    grouped = SurfaceContactDetector(surface, 0.016, **options)
                    with mock.patch.object(detection, "vertex_groups", return_value=np.zeros_like(groups)):
                        reference = SurfaceContactDetector(surface, 0.016, **options)
                    np.testing.assert_array_equal(grouped._face_groups.numpy(), groups[surface.faces.numpy()[:, 0]])
                    np.testing.assert_array_equal(grouped._edge_groups.numpy(), groups[surface.edges.numpy()[:, 0]])
                    grouped.detect(x)
                    graph = None
                    if wp.get_device(DEVICE).is_cuda:
                        with wp.ScopedCapture(device=DEVICE) as capture:
                            grouped.detect(x)
                        graph = capture.graph
                    # A component leaves its original subtree's location, then returns through the other body.
                    for offset in (0.0, 1.0, -0.05, 0.0):
                        positions = rest.astype(np.float32).copy()
                        positions[groups == active_groups[1], 0] += offset
                        x.assign(positions)
                        grouped.overflow.zero_()
                        reference.overflow.zero_()
                        if graph is None:
                            grouped.detect(x)
                        else:
                            wp.capture_launch(graph)
                        reference.detect(x)
                        self.assert_same_rows(grouped, reference)
                        np.testing.assert_array_equal(grouped.overflow.numpy(), reference.overflow.numpy())
                        self.assert_list_holds_the_rows(grouped)
                        listed = _listed(grouped)
                        vt = listed[listed[:, 0] >= 0]
                        cross = groups[vt[:, 0]] != groups[surface.faces.numpy()[vt[:, 1], 0]]
                        if offset == 0.0:
                            self.assertGreater(np.count_nonzero(cross), 0)
                        if offset == 1.0:
                            self.assertEqual(np.count_nonzero(cross), 0)

    def assert_pairs_match_reference(self, surface, x, radius, least_pairs, capacities=(128, 128)):
        """Check a detection at ``x`` against the float64 distances of all pairs; returns its detector."""
        detector = SurfaceContactDetector(surface, radius, vt_capacity=capacities[0], ee_capacity=capacities[1])
        detector.detect(wp.array(x, dtype=wp.vec3, device=DEVICE))
        np.testing.assert_array_equal(detector.overflow.numpy(), 0)
        np.testing.assert_array_equal(detector.reference.numpy(), x)
        self.assert_list_holds_the_rows(detector)
        self.assertEqual(int(detector.list_overflow.numpy()[0]), 0)
        vt, vt_filtered, ee, ee_filtered = _reference_distances(surface, x)
        for distance, filtered, pairs, count in (
            (vt, vt_filtered, detector.vt_pairs, detector.vt_count),
            (ee, ee_filtered, detector.ee_pairs, detector.ee_count),
        ):
            recorded = _recorded(pairs, count, distance.shape[1])
            required = (distance < radius - DISTANCE_TOLERANCE) & ~filtered
            allowed = (distance < radius + DISTANCE_TOLERANCE) & ~filtered
            self.assertGreaterEqual(int(required.sum()), least_pairs)
            self.assertFalse(np.any(required & ~recorded), "a pair closer than the radius is missing")
            self.assertFalse(np.any(recorded & ~allowed), "a filtered or distant pair was recorded")
            self.assertLess(int((allowed & ~required).sum()), 10)
        return detector

    def assert_list_holds_the_rows(self, detector):
        """Check a complete pair list against the rows; returns the number of pairs."""
        reference = _listed(detector)
        self.assertEqual(int(detector.pair_count.numpy()[0]), len(reference))
        self.assertLessEqual(len(reference), detector.pair_capacity)
        listed = detector.pairs.numpy()[: len(reference)]
        # Every pair once. The rows claim their part of the list in the order of the thread schedule.
        np.testing.assert_array_equal(_in_order(listed), _in_order(reference))
        if not wp.get_device(DEVICE).is_cuda:
            # The threads of the CPU run one after the other, in the order of the rows.
            np.testing.assert_array_equal(listed, reference)
        return len(reference)

    def assert_same_rows(self, first, second):
        for a, b in zip(_rows(first.vt_pairs, first.vt_count), _rows(second.vt_pairs, second.vt_count), strict=True):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(_rows(first.ee_pairs, first.ee_count), _rows(second.ee_pairs, second.ee_count), strict=True):
            np.testing.assert_array_equal(a, b)

    def test_pairs_of_a_folded_sheet_match_the_exhaustive_float64_reference(self):
        rest, folded, tetrahedra = _sheet()
        surface = ContactSurface(tetrahedra, rest, filter_rings=2, device=DEVICE)
        # The flaps face each other at 5 mm +- 1.6 mm: 4 mm reaches some pairs, 8 mm all facing ones and 16 mm
        # also the neighbours beyond two rings on the inside of the turn.
        for radius, least_pairs in ((0.004, 40), (0.008, 150), (0.016, 500)):
            self.assert_pairs_match_reference(surface, folded.astype(np.float32), radius, least_pairs)

    def test_pairs_between_two_blocks_match_the_exhaustive_float64_reference(self):
        rest, tetrahedra = _two_blocks()
        surface = ContactSurface(tetrahedra, rest, filter_rings=2, device=DEVICE)
        # The blocks meet corner to face at 3 mm; with cubes of 20 mm, 45 mm also reaches unfiltered pairs
        # within one block. There a query meets up to 166 boxes, more than a row keeps before it tests them.
        for radius, least_pairs in ((0.006, 30), (0.02, 200), (0.045, 3000)):
            self.assert_pairs_match_reference(surface, rest.astype(np.float32), radius, least_pairs)

    def test_pairs_far_from_the_origin_match_the_exhaustive_float64_reference(self):
        rest, folded, tetrahedra = _sheet()
        # At 100 m FP32 coordinates are 7.6e-6 m apart, fifteen times the tolerance. The folded sheet is rounded
        # to that grid before either side measures it, so the reference sees the same solid, and the tolerance
        # stays that of the origin: neither the distances nor the query boxes of the hierarchies may lose
        # accuracy with the coordinates.
        for offset in (1.0, 100.0):
            shift = offset * np.array([1.0, -0.7, 0.4])
            x = (folded + shift).astype(np.float32)
            self.assertGreater(np.abs(x.astype(np.float64) - (folded + shift)).max(), 2.0e-8 * offset)
            surface = ContactSurface(tetrahedra, rest + shift, filter_rings=2, device=DEVICE)
            for radius, least_pairs in ((0.004, 40), (0.008, 150), (0.016, 500)):
                with self.subTest(offset=offset, radius=radius):
                    self.assert_pairs_match_reference(surface, x, radius, least_pairs)

    def test_rest_excluded_pairs_are_not_recorded(self):
        rest, folded, tetrahedra = _sheet()
        plain = ContactSurface(tetrahedra, folded, filter_rings=2, device=DEVICE)
        excluding = ContactSurface(tetrahedra, folded, filter_rings=2, rest_exclusion_radius=0.006, device=DEVICE)
        x = wp.array(folded.astype(np.float32), dtype=wp.vec3, device=DEVICE)
        counts = []
        for surface in (plain, excluding):
            detector = SurfaceContactDetector(surface, 0.006, vt_capacity=64, ee_capacity=64)
            detector.detect(x)
            counts.append(int(detector.vt_count.numpy().sum() + detector.ee_count.numpy().sum()))
        self.assertGreater(counts[0], 50)
        self.assertEqual(counts[1], 0)

    def test_full_rows_keep_their_lowest_ids_and_count_the_dropped_pairs(self):
        rest, folded, tetrahedra = _sheet()
        surface = ContactSurface(tetrahedra, rest, filter_rings=2, device=DEVICE)
        x = wp.array(folded.astype(np.float32), dtype=wp.vec3, device=DEVICE)
        complete = SurfaceContactDetector(surface, 0.016, vt_capacity=128, ee_capacity=128)
        complete.detect(x)
        np.testing.assert_array_equal(complete.overflow.numpy(), 0)
        capacities = (2, 3)
        tight = SurfaceContactDetector(surface, 0.016, vt_capacity=capacities[0], ee_capacity=capacities[1])
        tight.detect(x)
        dropped = []
        for capacity, full, pairs, count in (
            (capacities[0], _rows(complete.vt_pairs, complete.vt_count), tight.vt_pairs, tight.vt_count),
            (capacities[1], _rows(complete.ee_pairs, complete.ee_count), tight.ee_pairs, tight.ee_count),
        ):
            self.assertEqual(pairs.shape[1], capacity)
            self.assertLessEqual(int(count.numpy().max()), capacity)
            for kept, row in zip(_rows(pairs, count), full, strict=True):
                np.testing.assert_array_equal(kept, row[:capacity])
            dropped.append(sum(max(len(row) - capacity, 0) for row in full))
        self.assertGreater(min(dropped), 100)
        np.testing.assert_array_equal(tight.overflow.numpy(), dropped)
        # The list holds what the rows hold, not the dropped pairs.
        self.assertGreater(self.assert_list_holds_the_rows(tight), 400)
        tight.detect(x)
        np.testing.assert_array_equal(tight.overflow.numpy(), np.multiply(dropped, 2))
        tight.overflow.zero_()
        np.testing.assert_array_equal(tight.overflow.numpy(), 0)

    def test_rows_depend_on_the_positions_and_not_on_earlier_detections(self):
        rest, folded, tetrahedra = _sheet()
        surface = ContactSurface(tetrahedra, rest, filter_rings=2, device=DEVICE)
        flat = wp.array(rest.astype(np.float32), dtype=wp.vec3, device=DEVICE)
        x = wp.array(folded.astype(np.float32), dtype=wp.vec3, device=DEVICE)
        fresh = SurfaceContactDetector(surface, 0.008)
        fresh.detect(x)
        used = SurfaceContactDetector(surface, 0.008)
        used.detect(x)
        used.detect(flat)
        self.assertEqual(int(used.vt_count.numpy().sum() + used.ee_count.numpy().sum()), 0)
        self.assertEqual(self.assert_list_holds_the_rows(used), 0)
        used.detect(x)
        self.assertGreater(int(fresh.vt_count.numpy().sum()), 50)
        self.assert_same_rows(fresh, used)
        # The list starts anew with every detection: it holds the pairs of the last one, once.
        self.assertGreater(self.assert_list_holds_the_rows(used), 800)

    def test_a_recorded_detection_follows_the_positions_at_replay(self):
        if not wp.get_device(DEVICE).is_cuda:
            self.skipTest("CUDA graph capture requires a CUDA device.")
        rest, folded, tetrahedra = _sheet()
        surface = ContactSurface(tetrahedra, rest, filter_rings=2, device=DEVICE)
        x = wp.array(rest.astype(np.float32), dtype=wp.vec3, device=DEVICE)
        recorded = SurfaceContactDetector(surface, 0.008)
        recorded.detect(x)
        with wp.ScopedCapture(device=DEVICE) as capture:
            recorded.detect(x)
        self.assertEqual(int(recorded.vt_count.numpy().sum() + recorded.ee_count.numpy().sum()), 0)
        # Replay after the sheet has folded: the boxes, both hierarchies and the rows must follow the new
        # positions although nothing but the graph runs.
        x.assign(folded.astype(np.float32))
        wp.capture_launch(capture.graph)
        eager = SurfaceContactDetector(surface, 0.008)
        eager.detect(x)
        self.assertGreater(int(eager.vt_count.numpy().sum()), 50)
        self.assertGreater(int(eager.ee_count.numpy().sum()), 50)
        np.testing.assert_array_equal(recorded.reference.numpy(), folded.astype(np.float32))
        np.testing.assert_array_equal(recorded.overflow.numpy(), eager.overflow.numpy())
        self.assert_same_rows(recorded, eager)
        self.assertGreater(self.assert_list_holds_the_rows(recorded), 800)

    def test_invalid_input_is_rejected(self):
        rest, _folded_sheet, tetrahedra = _sheet()
        surface = ContactSurface(tetrahedra, rest, device=DEVICE)
        for radius, options in (
            (0.0, {}),
            (-0.01, {}),
            (float("nan"), {}),
            (0.01, {"vt_capacity": 0}),
            (0.01, {"ee_capacity": 2.5}),
            (0.01, {"vt_capacity": True}),
            (0.01, {"ee_capacity": np.float32(4.0)}),
            (0.01, {"vt_capacity": np.int64(-1)}),
            (0.01, {"pair_capacity": 0}),
            (0.01, {"pair_capacity": 2.5}),
            (0.01, {"pair_capacity": True}),
            (0.01, {"bvh_constructor": "grid"}),
            (0.01, {"bvh_constructor": None}),
            # More row entries than the int32 pair counter can count; refused before anything is allocated.
            (0.01, {"vt_capacity": 2**31}),
        ):
            with self.assertRaises(ValueError):
                SurfaceContactDetector(surface, radius, **options)
        detector = SurfaceContactDetector(surface, 0.01)
        with self.assertRaises(ValueError):
            detector.detect(wp.zeros(len(rest) - 1, dtype=wp.vec3, device=DEVICE))
        with self.assertRaises(ValueError):
            detector.detect(wp.zeros(len(rest), dtype=wp.vec3d, device=DEVICE))

    def test_positions_on_another_device_are_rejected(self):
        other = _other_device()
        if other is None:
            self.skipTest("Warp has no second device on this machine.")
        rest, folded, tetrahedra = _sheet()
        surface = ContactSurface(tetrahedra, rest, filter_rings=2, device=DEVICE)
        detector = SurfaceContactDetector(surface, 0.008)
        detector.detect(wp.array(folded.astype(np.float32), dtype=wp.vec3, device=DEVICE))
        reference = detector.reference.numpy()
        rows = _rows(detector.vt_pairs, detector.vt_count)
        self.assertGreater(sum(len(row) for row in rows), 50)
        # Without the check a CPU detector reads the CUDA pointer as host memory and the process dies.
        with self.assertRaises(ValueError):
            detector.detect(wp.array(rest.astype(np.float32), dtype=wp.vec3, device=other))
        # The refused call wrote nothing: the reference and the rows are those of the folded sheet.
        np.testing.assert_array_equal(detector.reference.numpy(), reference)
        for kept, row in zip(_rows(detector.vt_pairs, detector.vt_count), rows, strict=True):
            np.testing.assert_array_equal(kept, row)

    def test_pair_list_names_mesh_vertices_and_both_kinds_of_pairs(self):
        rest, tetrahedra = _two_blocks()
        surface = ContactSurface(tetrahedra, rest, filter_rings=2, device=DEVICE)
        vertices = surface.vertices.numpy()
        # The blocks have interior vertices, so the row of a surface vertex is not its id in the mesh.
        self.assertFalse(np.array_equal(vertices, np.arange(len(vertices))))
        detector = SurfaceContactDetector(surface, 0.02, vt_capacity=64, ee_capacity=64)
        self.assertEqual(detector.pair_capacity, (len(vertices) + surface.edges.shape[0]) * 64)
        self.assertEqual(detector.pairs.shape, (detector.pair_capacity,))
        detector.detect(wp.array(rest.astype(np.float32), dtype=wp.vec3, device=DEVICE))
        self.assertEqual(self.assert_list_holds_the_rows(detector), 1035)
        listed = detector.pairs.numpy()[:1035]
        self.assertEqual(int(np.count_nonzero(listed[:, 0] >= 0)), 276)
        self.assertTrue(np.all(np.isin(listed[listed[:, 0] >= 0, 0], vertices)))
        edge_pairs = listed[listed[:, 0] < 0]
        lower, higher = -1 - edge_pairs[:, 0], edge_pairs[:, 1]
        self.assertTrue(np.all((lower >= 0) & (lower < higher) & (higher < surface.edges.shape[0])))

    def test_a_pair_list_that_is_too_short_is_counted_and_leaves_the_rows_complete(self):
        rest, folded, tetrahedra = _sheet()
        surface = ContactSurface(tetrahedra, rest, filter_rings=2, device=DEVICE)
        x = wp.array(folded.astype(np.float32), dtype=wp.vec3, device=DEVICE)
        options = {"vt_capacity": 128, "ee_capacity": 128}
        complete = SurfaceContactDetector(surface, 0.016, **options)
        complete.detect(x)
        total = self.assert_list_holds_the_rows(complete)
        self.assertEqual(total, 2400)
        pairs = {tuple(pair) for pair in _listed(complete)}
        for capacity, overflows in ((total + 1, 0), (total, 0), (total - 1, 1), (total // 3, 1), (1, 1)):
            with self.subTest(capacity=capacity):
                short = SurfaceContactDetector(surface, 0.016, pair_capacity=capacity, **options)
                self.assertEqual(short.pair_capacity, capacity)
                self.assertEqual(short.pairs.shape, (capacity,))
                for detections in (1, 2):
                    short.detect(x)
                    # The rows and their own overflow know nothing of the list.
                    self.assert_same_rows(short, complete)
                    np.testing.assert_array_equal(short.overflow.numpy(), 0)
                    # The count is that of the rows also where the list ends before it, and it starts anew
                    # with every detection; the overflows add up.
                    self.assertEqual(int(short.pair_count.numpy()[0]), total)
                    self.assertEqual(int(short.list_overflow.numpy()[0]), detections * overflows)
                    # What the list does hold are pairs of the rows, none twice.
                    listed = [tuple(pair) for pair in short.pairs.numpy()[:total]]
                    self.assertEqual(len(set(listed)), len(listed))
                    self.assertLessEqual(set(listed), pairs)
                    self.assertEqual(len(listed), min(capacity, total))
                short.overflow.zero_()
                self.assertEqual(int(short.list_overflow.numpy()[0]), 2 * overflows)
        # Whichever row comes to stand across the end of the list or to start right behind it, one row counts
        # the overflow: the rows hold 1 to 33 pairs, so some of these lists end exactly with a row.
        for capacity in range(1, 41):
            short = SurfaceContactDetector(surface, 0.016, pair_capacity=capacity, **options)
            short.detect(x)
            self.assertEqual(int(short.list_overflow.numpy()[0]), 1, f"capacity {capacity}")

    def test_rows_that_meet_more_boxes_than_they_keep_are_the_same_rows(self):
        rest, tetrahedra = _two_blocks()
        surface = ContactSurface(tetrahedra, rest, filter_rings=2, device=DEVICE)
        x = wp.array(rest.astype(np.float32), dtype=wp.vec3, device=DEVICE)
        for capacities, dropped in (((128, 128), False), ((2, 3), True)):
            options = {"vt_capacity": capacities[0], "ee_capacity": capacities[1]}
            whole = SurfaceContactDetector(surface, 0.045, **options)
            self.assertEqual(whole._box_limit, _BOX_BUFFER)
            whole.detect(x)
            if not dropped:
                # Rows longer than the limits below: such a row met more boxes than it was let keep.
                self.assertGreater(int(whole.vt_count.numpy().max()), 64)
                self.assertGreater(int(whole.ee_count.numpy().max()), 64)
            self.assertEqual(bool(whole.overflow.numpy().min() > 0), dropped)
            # No box kept, so that every row with a box traverses twice; one; a few; and a number that only
            # the longer rows exceed.
            for limit in (0, 1, 7, 64):
                with self.subTest(capacities=capacities, limit=limit):
                    limited = SurfaceContactDetector(surface, 0.045, **options)
                    limited._box_limit = limit
                    limited.detect(x)
                    self.assert_same_rows(limited, whole)
                    np.testing.assert_array_equal(limited.overflow.numpy(), whole.overflow.numpy())
                    self.assertGreater(self.assert_list_holds_the_rows(limited), 1000)

    def test_rows_that_meet_more_boxes_than_the_buffer_holds_match_the_exhaustive_float64_reference(self):
        # At this radius edge rows record more pairs than a row keeps boxes, so they met more boxes still: the
        # detection sends them through the second traversal by its own limit.
        rest, tetrahedra = _two_blocks()
        surface = ContactSurface(tetrahedra, rest, filter_rings=2, device=DEVICE)
        x = rest.astype(np.float32)
        detector = self.assert_pairs_match_reference(surface, x, 0.12, 10000, capacities=(256, 320))
        self.assertEqual(detector._box_limit, _BOX_BUFFER)
        self.assertGreater(int((detector.ee_count.numpy() > _BOX_BUFFER).sum()), 5)
        # A limit above the buffer keeps no more boxes than the buffer holds.
        beyond = SurfaceContactDetector(surface, 0.12, vt_capacity=256, ee_capacity=320)
        beyond._box_limit = _BOX_BUFFER + 1000
        beyond.detect(wp.array(x, dtype=wp.vec3, device=DEVICE))
        self.assert_same_rows(beyond, detector)
        self.assert_list_holds_the_rows(beyond)

    def test_keeping_boxes_takes_less_time_than_testing_them_in_a_traversal(self):
        # What the shape of the detection kernel is for: rows that keep the boxes of their traversal and test
        # them afterwards stay in step within a warp, and rows that test inside a traversal do not. Compiled by
        # Warp 1.20.0, the kernel that tested the boxes beyond its buffer inside the same traversal lost that
        # for every row: the two detections below took the same time (0.93 to 1.00 of each other on three
        # sheets, 0.61 to 0.79 with the kernel as it is). Minima of detections taken in turn.
        if not wp.get_device(DEVICE).is_cuda:
            self.skipTest("the threads of the CPU run one after the other")
        flat, tetrahedra = _block((40, 24, 1))
        noise = np.random.default_rng(7).uniform(-0.0008, 0.0008, flat.shape)
        surface = ContactSurface(tetrahedra, flat, filter_rings=2, device=DEVICE)
        folded = _folded(flat, fold_at=14 * SPACING) + noise
        x = wp.array(folded.astype(np.float32), dtype=wp.vec3, device=DEVICE)
        kept = SurfaceContactDetector(surface, 0.016, vt_capacity=128, ee_capacity=128)
        tested = SurfaceContactDetector(surface, 0.016, vt_capacity=128, ee_capacity=128)
        tested._box_limit = 0
        least = [math.inf, math.inf]
        for _ in range(5):
            for which, detector in enumerate((kept, tested)):
                for _ in range(20):
                    wp.synchronize_device(DEVICE)
                    start = time.perf_counter()
                    detector.detect(x)
                    wp.synchronize_device(DEVICE)
                    least[which] = min(least[which], time.perf_counter() - start)
        self.assert_same_rows(kept, tested)
        np.testing.assert_array_equal(kept.overflow.numpy(), 0)
        self.assertGreater(self.assert_list_holds_the_rows(kept), 10000)
        self.assertLess(least[0], 0.8 * least[1])

    def test_rows_do_not_depend_on_the_constructor_of_the_hierarchies(self):
        rest, folded, tetrahedra = _sheet()
        surface = ContactSurface(tetrahedra, rest, filter_rings=2, device=DEVICE)
        # The hierarchies are built at rest and refitted to the folded sheet.
        x = wp.array(folded.astype(np.float32), dtype=wp.vec3, device=DEVICE)
        default = SurfaceContactDetector(surface, 0.016)
        self.assertEqual(default.bvh_constructor, "sah")
        default.detect(x)
        self.assertGreater(self.assert_list_holds_the_rows(default), 100)
        for constructor in ("sah", "median", "lbvh"):
            with self.subTest(constructor=constructor), mock.patch.object(wp, "Bvh", wraps=wp.Bvh) as build:
                detector = SurfaceContactDetector(surface, 0.016, bvh_constructor=constructor)
                self.assertEqual(detector.bvh_constructor, constructor)
                # Both hierarchies are built as asked; on the CPU, where Warp has no "lbvh", with the heuristic.
                built = constructor if wp.get_device(DEVICE).is_cuda or constructor != "lbvh" else "sah"
                self.assertEqual([call.kwargs["constructor"] for call in build.call_args_list], [built, built])
                detector.detect(x)
                self.assert_same_rows(detector, default)
                np.testing.assert_array_equal(detector.overflow.numpy(), default.overflow.numpy())
                self.assert_list_holds_the_rows(detector)

    def test_every_row_is_detected_by_exactly_one_thread(self):
        rest, tetrahedra = _two_blocks()
        surface = ContactSurface(tetrahedra, rest, filter_rings=2, device=DEVICE)
        detector = SurfaceContactDetector(surface, 0.02)
        vertex_rows, edge_rows = surface.vertices.shape[0], surface.edges.shape[0]
        order = detector._row_order.numpy()
        np.testing.assert_array_equal(np.sort(order), np.arange(vertex_rows + edge_rows))
        # Vertex rows before edge rows.
        self.assertLess(int(order[:vertex_rows].max()), vertex_rows)
        if not wp.get_device(DEVICE).is_cuda:
            np.testing.assert_array_equal(order, np.arange(vertex_rows + edge_rows))

    def test_launches_over_the_pair_list_have_a_thread_per_entry_up_to_a_limit(self):
        cuda, cpu = types.SimpleNamespace(is_cuda=True), types.SimpleNamespace(is_cuda=False)
        # A longer list is still read whole: thread k takes the entries k, k + threads, ...
        self.assertLess(_PAIR_THREADS, _PAIR_CAPACITY)
        for entries, threads in (
            (0, 1),
            (1, 1),
            (5, 5),
            (_PAIR_THREADS, _PAIR_THREADS),
            (_PAIR_CAPACITY, _PAIR_THREADS),
        ):
            self.assertEqual(pair_threads(entries, cuda), threads)
            self.assertEqual(pair_threads(entries, cpu), 1)
        self.assertIs(type(pair_threads(np.int64(5), cuda)), int)

    def test_morton_order_sorts_by_interleaved_cell_coordinates(self):
        rng = np.random.default_rng(13)
        # Cells of the 1024^3 grid: all 512 in one corner, where only the low bits tell them apart, 400 anywhere
        # and 100 of those once more. The points are the cell centres, with two more that bound the unit cube.
        corner = np.stack(np.meshgrid(*[np.arange(8)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
        anywhere = rng.integers(0, 1024, (400, 3))
        cells = rng.permutation(np.concatenate((corner, anywhere, anywhere[:100])))
        points = np.concatenate(((cells + 0.5) / 1024.0, [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])) * 0.37 - 0.2
        cells = np.concatenate((cells, [[0, 0, 0], [1023, 1023, 1023]]))
        codes = np.zeros(len(cells), dtype=np.int64)
        for bit, axis in itertools.product(range(10), range(3)):
            codes |= ((cells[:, axis] >> bit) & 1) << (3 * bit + axis)
        order = _morton_order(points)
        np.testing.assert_array_equal(order, np.argsort(codes, kind="stable"))
        # Points of one cell keep their order, also when all points are one; no point gives no row.
        np.testing.assert_array_equal(_morton_order(np.tile(points[:1], (5, 1))), np.arange(5))
        self.assertEqual(_morton_order(np.zeros((0, 3))).shape, (0,))

    def test_numpy_integers_are_accepted_as_capacities(self):
        rest, folded, tetrahedra = _sheet()
        surface = ContactSurface(tetrahedra, rest, filter_rings=2, device=DEVICE)
        x = wp.array(folded.astype(np.float32), dtype=wp.vec3, device=DEVICE)
        plain = SurfaceContactDetector(surface, 0.016, vt_capacity=4, ee_capacity=5)
        plain.detect(x)
        for integer in (np.int32, np.int64, np.uint8):
            detector = SurfaceContactDetector(surface, 0.016, vt_capacity=integer(4), ee_capacity=integer(5))
            self.assertIs(type(detector.vt_capacity), int)
            self.assertIs(type(detector.ee_capacity), int)
            self.assertEqual((detector.vt_capacity, detector.ee_capacity), (4, 5))
            self.assertEqual((detector.vt_pairs.shape[1], detector.ee_pairs.shape[1]), (4, 5))
            detector.detect(x)
            self.assert_same_rows(detector, plain)
            np.testing.assert_array_equal(detector.overflow.numpy(), plain.overflow.numpy())
        self.assertGreater(int(plain.overflow.numpy().min()), 100)


if __name__ == "__main__":
    unittest.main()
