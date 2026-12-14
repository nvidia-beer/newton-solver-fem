# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# The ring filter and the rest exclusion are adapted and modified from NeDO (https://github.com/zhojyu/nedo).
"""Boundary triangles, edges and vertices of one tetrahedral mesh, with the pairs that self-contact ignores."""

import math

import numpy as np
import warp as wp

from ....geometry import boundary_faces
from .detection import SurfaceContactDetector, positive_integer

_TET_EDGES = np.array(((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)))

# First row capacity of the detections run by _detect; it doubles until no pair is dropped.
_ROW_CAPACITY = 32


def _unique_pairs(rows, columns, width):
    """Return the distinct (row, column) pairs in lexicographic order; every column is below ``width``."""
    keys = np.unique(rows.astype(np.int64) * width + columns)
    return keys // width, keys % width


def _row_offsets(rows, row_count):
    """Return the compressed-row offsets, shape (row_count + 1,), of ascending row ids."""
    return np.searchsorted(rows, np.arange(row_count + 1))


def _follow(rows, columns, offsets, targets):
    """Return every pair (rows[k], t) with t in the compressed row ``columns[k]`` of ``targets``, grouped by k."""
    counts = offsets[columns + 1] - offsets[columns]
    shift = np.repeat(offsets[columns] - (np.cumsum(counts) - counts), counts)
    return np.repeat(rows, counts), targets[shift + np.arange(counts.sum())]


def _recorded_pairs(pairs, count):
    """Return (row, entry) of the valid entries of detector rows, in row order.

    ``pairs`` (R, K) and ``count`` (R,) are the device arrays of a detector; the rows are read back only when
    one of them holds an entry.
    """
    count = count.numpy()
    if not count.any():
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    pairs = pairs.numpy()
    valid = np.arange(pairs.shape[1]) < count[:, None]
    return np.nonzero(valid)[0], pairs[valid]


def _detect(surface, positions, radius, detector=None):
    """Return a detector of ``surface`` that holds every unfiltered pair closer than ``radius`` [m] at ``positions``.

    ``detector`` is the one an earlier call returned for the surface: it reads the filters that the surface has
    now and takes the new radius, so one detector serves several detections; a new one with rows twice as long
    takes its place when a row was full. The hierarchies are built by "lbvh", the fastest to build; the recorded
    rows do not depend on the constructor.
    """
    capacity = _ROW_CAPACITY
    while True:
        if detector is None:
            detector = SurfaceContactDetector(
                surface, radius, vt_capacity=capacity, ee_capacity=capacity, bvh_constructor="lbvh"
            )
        detector.query_radius = float(radius)
        detector.detect(positions)
        if not detector.overflow.numpy().any():
            return detector
        detector, capacity = None, 2 * detector.vt_capacity


class ContactSurface:
    """The boundary of a tetrahedral mesh as the primitives and pair filters of self-contact.

    Built once on the host. Contact is tested between boundary vertices and
    boundary triangles and between pairs of boundary edges; the filters list
    the pairs that are never tested.

    A vertex-triangle pair (v, f) is excluded when v belongs to f, when a
    vertex within ``filter_rings - 1`` hops of v belongs to f, or when the pair
    is closer than ``rest_exclusion_radius`` at rest. An edge-edge pair (i, j)
    is excluded when the edges share a vertex, when a vertex of i is within
    ``filter_rings - 1`` hops of a vertex of j, or when the pair is closer than
    ``rest_exclusion_radius`` at rest. Hops are counted on the edge graph of
    the whole mesh, all six edges of every tetrahedron, so two boundary
    vertices joined through the interior are neighbours. ``filter_rings = 1``
    keeps incidence only.

    The rest exclusion is one run of :class:`SurfaceContactDetector` at the
    rest positions, so it uses the detector's FP32 distances.

    Args:
        tet_indices: Vertex ids of positively oriented tetrahedra, host integer array of shape (T, 4).
        rest_positions: Rest positions [m], host array of shape (V, 3).
        filter_rings: Topological distance, in vertex rings, below which a pair is excluded; an integer of at
            least 1.
        rest_exclusion_radius: Rest distance [m] below which a pair is excluded; 0 disables the test.
        device: Warp device of the arrays; the current default when None.

    Attributes:
        vertex_count: Number V of mesh vertices.
        rest_positions: Rest positions [m], shape (V,).
        faces: Outward boundary triangles as mesh vertex ids, shape (F,).
        edges: Boundary edges as mesh vertex ids, lower id first, in lexicographic order, shape (E,).
        vertices: Mesh ids of the boundary vertices, ascending, shape (S,).
        is_surface: 1 for boundary vertices and 0 for interior ones, shape (V,).
        vt_filter_offsets: Compressed-row offsets over the rows of ``vertices``, shape (S + 1,).
        vt_filter: Triangle ids excluded for each boundary-vertex row, ascending in a row.
        ee_filter_offsets: Compressed-row offsets over the rows of ``edges``, shape (E + 1,).
        ee_filter: Edge ids j > i excluded for each edge row i, ascending in a row.
    """

    def __init__(
        self, tet_indices, rest_positions, *, filter_rings: int = 2, rest_exclusion_radius: float = 0.0, device=None
    ):
        elements = np.asarray(tet_indices)
        positions = np.asarray(rest_positions, dtype=np.float64)
        if elements.ndim != 2 or elements.shape[1] != 4 or len(elements) == 0:
            raise ValueError("A contact surface requires tetrahedra as a nonempty integer array of shape (T, 4).")
        if positions.ndim != 2 or positions.shape[1] != 3 or not np.isfinite(positions).all():
            raise ValueError("A contact surface requires finite rest positions of shape (V, 3).")
        filter_rings = positive_integer(
            filter_rings, "The number of filter rings of a contact surface must be an integer of at least 1."
        )
        if not math.isfinite(rest_exclusion_radius) or rest_exclusion_radius < 0.0:
            raise ValueError("The rest exclusion radius of a contact surface must be finite and nonnegative.")
        faces = boundary_faces(elements)[0]
        if elements.max() >= len(positions):
            raise ValueError("A tetrahedron of the contact surface references a missing vertex.")

        vertex_count = len(positions)
        sides = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
        edges = np.unique(sides, axis=0)
        vertices = np.unique(faces)
        is_surface = np.zeros(vertex_count, dtype=np.int32)
        is_surface[vertices] = 1

        self.device = wp.get_device(device)
        self.filter_rings = filter_rings
        self.rest_exclusion_radius = float(rest_exclusion_radius)
        self.vertex_count = vertex_count
        self.rest_positions = wp.array(positions, dtype=wp.vec3, device=self.device)
        self.faces = wp.array(faces, dtype=wp.vec3i, device=self.device)
        self.edges = wp.array(edges, dtype=wp.vec2i, device=self.device)
        self.vertices = wp.array(vertices, dtype=wp.int32, device=self.device)
        self.is_surface = wp.array(is_surface, dtype=wp.int32, device=self.device)

        # Vertices within filter_rings - 1 hops of each boundary vertex, itself included, as (row, vertex) pairs.
        links = elements[:, _TET_EDGES].reshape(-1, 2)
        sources, neighbours = _unique_pairs(
            np.concatenate((links[:, 0], links[:, 1])), np.concatenate((links[:, 1], links[:, 0])), vertex_count
        )
        neighbour_offsets = _row_offsets(sources, vertex_count)
        near_rows, near = np.arange(len(vertices)), vertices.astype(np.int64)
        for _ in range(filter_rings - 1):
            ring_rows, ring = _follow(near_rows, near, neighbour_offsets, neighbours)
            near_rows, near = _unique_pairs(
                np.concatenate((near_rows, ring_rows)), np.concatenate((near, ring)), vertex_count
            )

        face_vertices, face_ids = _unique_pairs(faces.ravel(), np.repeat(np.arange(len(faces)), 3), len(faces))
        vt_rows, vt_faces = _unique_pairs(
            *_follow(near_rows, near, _row_offsets(face_vertices, vertex_count), face_ids), len(faces)
        )

        edge_vertices, edge_ids = _unique_pairs(edges.ravel(), np.repeat(np.arange(len(edges)), 2), len(edges))
        end_rows = np.searchsorted(vertices, edges).ravel()
        ee_rows, ee_near = _follow(
            np.repeat(np.arange(len(edges)), 2), end_rows, _row_offsets(near_rows, len(vertices)), near
        )
        ee_rows, ee_edges = _unique_pairs(
            *_follow(ee_rows, ee_near, _row_offsets(edge_vertices, vertex_count), edge_ids), len(edges)
        )
        above = ee_edges > ee_rows
        ee_rows, ee_edges = ee_rows[above], ee_edges[above]
        self._set_filters(vt_rows, vt_faces, ee_rows, ee_edges)

        if rest_exclusion_radius > 0.0:
            detector = _detect(self, self.rest_positions, self.rest_exclusion_radius)
            close_rows, close_faces = _recorded_pairs(detector.vt_pairs, detector.vt_count)
            vt_rows, vt_faces = _unique_pairs(
                np.concatenate((vt_rows, close_rows)), np.concatenate((vt_faces, close_faces)), len(faces)
            )
            close_rows, close_edges = _recorded_pairs(detector.ee_pairs, detector.ee_count)
            ee_rows, ee_edges = _unique_pairs(
                np.concatenate((ee_rows, close_rows)), np.concatenate((ee_edges, close_edges)), len(edges)
            )
            self._set_filters(vt_rows, vt_faces, ee_rows, ee_edges)

    def _set_filters(self, vt_rows, vt_faces, ee_rows, ee_edges):
        """Store pairs sorted by (row, entry) as the compressed filter rows."""
        on = {"dtype": wp.int32, "device": self.device}
        self.vt_filter_offsets = wp.array(_row_offsets(vt_rows, self.vertices.shape[0]), **on)
        self.vt_filter = wp.array(vt_faces, **on)
        self.ee_filter_offsets = wp.array(_row_offsets(ee_rows, self.edges.shape[0]), **on)
        self.ee_filter = wp.array(ee_edges, **on)
