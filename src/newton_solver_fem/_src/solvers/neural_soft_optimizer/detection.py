# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from Newton (https://github.com/newton-physics/newton).
"""Discrete vertex-triangle and edge-edge proximity detection on the boundary of one tetrahedral mesh."""

import math
import operator
from typing import TYPE_CHECKING

import numpy as np
import warp as wp

if TYPE_CHECKING:
    from .surface import ContactSurface

# An edge whose squared length [m²] is at most this value is a point for wp.closest_point_edge_edge.
_EDGE_DEGENERACY = wp.constant(1.0e-18)

# Spacing of FP32 numbers near one.
_FLOAT_EPSILON = wp.constant(1.1920929e-7)

# Longest pair list that is allocated when the caller names no capacity, 8 MB. The detections of the uncut Baymax
# drop record up to 9,195 pairs, those of a Baymax squashed flat under noise 303,024.
_PAIR_CAPACITY = 1048576

# Most threads of a launch over the pair list; see pair_threads. A CUDA launch whose threads find no entry costs
# the same up to this number, 4 to 5 us, and more beyond it: 16 us for 1,048,576 threads and 85 us for 4,194,304
# (measured on one device).
_PAIR_THREADS = 262144

# The row arrays and the pair counter are indexed with int32.
_INT32_MAX = 2**31 - 1

# Constructors of the two hierarchies that a detector accepts, and the one it takes when the caller names none.
# A hierarchy is built once and refitted ever after. On CUDA the surface-area heuristic builds both hierarchies of
# the uncut Baymax in 8 ms, on the host, and "lbvh" in 0.5 ms on the device; a detection is then 8 to 11 % shorter
# with "sah" along the whole drop of 600 frames, the body toppled and at rest included, which pays for the build
# after some 300 detections. On the CPU, where Warp has no "lbvh", both names build with the heuristic, in 12 ms.
# "median" builds in 6 ms on CUDA and detected no faster than "sah".
_BVH_CONSTRUCTORS = ("sah", "median", "lbvh")
_BVH_CONSTRUCTOR = "sah"

# Boxes that a row keeps from its traversal before it tests them; see _detect. The rows of the uncut Baymax drop
# meet up to 61 at a query radius of 10 mm, those of the Baymax cut three times up to 207. The detector holds
# this many box ids, 1 KiB, for every row.
_BOX_BUFFER = 256


def _morton_order(points):
    """Return the permutation that sorts points [m], host array of shape (N, 3), along a Morton curve.

    The curve has 10 bits per axis over the bounding cube of the points; points of one cell keep their order.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(points) == 0:
        return np.zeros(0, dtype=np.int64)
    low = points.min(axis=0)
    size = max(float((points.max(axis=0) - low).max()), np.finfo(np.float64).tiny)
    cells = np.minimum((points - low) / size * 1024.0, 1023.0).astype(np.uint64)
    # Spread the 10 bits of each coordinate to every third bit.
    for shift, mask in ((16, 0x030000FF), (8, 0x0300F00F), (4, 0x030C30C3), (2, 0x09249249)):
        cells = (cells | (cells << np.uint64(shift))) & np.uint64(mask)
    codes = cells[:, 0] | (cells[:, 1] << np.uint64(1)) | (cells[:, 2] << np.uint64(2))
    return np.argsort(codes, kind="stable")


def pair_threads(entries: int, device) -> int:
    """Return the launch dimension of a kernel whose thread k takes the entries k, k + dimension, ... of a list.

    On CUDA every entry gets a thread of its own up to ``_PAIR_THREADS`` entries, and a list without entries
    still gets one thread. On the CPU, where the threads of a launch run one after the other, a single thread
    takes all entries in their order.
    """
    if device.is_cuda:
        return max(min(int(entries), _PAIR_THREADS), 1)
    return 1


def positive_integer(value, message: str) -> int:
    """Return ``value`` as an ``int`` if it is an integer of at least 1; raise ``ValueError(message)`` otherwise.

    ``operator.index`` accepts every integer type, those of NumPy included, and no float. A bool is an integer
    to Python but not a count, so it is refused.
    """
    if isinstance(value, bool):
        raise ValueError(message)
    try:
        number = operator.index(value)
    except TypeError:
        raise ValueError(message) from None
    if number < 1:
        raise ValueError(message)
    return number


@wp.func
def _segment_parameter(p: wp.vec3, a: wp.vec3, b: wp.vec3) -> float:
    """Return t in [0, 1] of the point a + t (b - a) nearest to p; a segment without length gives 0."""
    side = b - a
    length = wp.length_sq(side)
    if length > 0.0:
        return wp.clamp(wp.dot(p - a, side) / length, 0.0, 1.0)
    return 0.0


@wp.func
def vertex_triangle_separation(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3):
    """Return (p - q, weights) for the point q = weights . (a, b, c) of the triangle nearest to p.

    The plane projection of p is nearest when its barycentric coordinates are
    all nonnegative; otherwise q lies on one of the three sides. A triangle
    without area is handled by its sides. The separation [m] is assembled from
    differences to ``a`` so that its rounding error scales with the size of the
    pair, not with the distance from the origin.

    ``separators.triangle_closest_point`` finds the same point by another
    sequence of FP32 operations and returns it in coordinates. The two stay
    separate because each fixes the bits of a result that is relied on: this
    one the set of pairs a detection records and the contact gradient, which
    needs the weights, the other one the division planes, with which the
    rounding margins of the truncation were measured.
    """
    ab = b - a
    ac = c - a
    ap = p - a
    normal = wp.cross(ab, ac)
    area = wp.length_sq(normal)
    weights = wp.vec3(1.0, 0.0, 0.0)
    inside = bool(False)
    if area > 0.0:
        v = wp.dot(wp.cross(ap, ac), normal) / area
        w = wp.dot(wp.cross(ab, ap), normal) / area
        u = 1.0 - v - w
        if u >= 0.0 and v >= 0.0 and w >= 0.0:
            weights = wp.vec3(u, v, w)
            inside = True
    if not inside:
        t_ab = _segment_parameter(p, a, b)
        t_bc = _segment_parameter(p, b, c)
        t_ca = _segment_parameter(p, c, a)
        d_ab = wp.length_sq(ap - t_ab * ab)
        d_bc = wp.length_sq(p - b - t_bc * (c - b))
        d_ca = wp.length_sq(p - c - t_ca * (a - c))
        if d_ab <= d_bc and d_ab <= d_ca:
            weights = wp.vec3(1.0 - t_ab, t_ab, 0.0)
        elif d_bc <= d_ca:
            weights = wp.vec3(0.0, 1.0 - t_bc, t_bc)
        else:
            weights = wp.vec3(t_ca, 0.0, 1.0 - t_ca)
    return ap - weights[1] * ab - weights[2] * ac, weights


@wp.func
def edge_edge_separation(a0: wp.vec3, a1: wp.vec3, b0: wp.vec3, b1: wp.vec3):
    """Return (a(s) - b(t), s, t) for the nearest points a(s) = a0 + s (a1 - a0) and b(t) = b0 + t (b1 - b0)."""
    parameters = wp.closest_point_edge_edge(a0, a1, b0, b1, _EDGE_DEGENERACY)
    s = parameters[0]
    t = parameters[1]
    return (a0 - b0) + s * (a1 - a0) - t * (b1 - b0), s, t


@wp.func
def _box_reach(radius: float, lower: wp.vec3, upper: wp.vec3) -> float:
    """Return the half-width [m] that keeps a rounded query box at least ``radius`` beyond its source box."""
    extent = wp.max(wp.max(wp.abs(lower)), wp.max(wp.abs(upper))) + radius
    return radius + 4.0 * _FLOAT_EPSILON * extent


@wp.func
def _row_contains(offsets: wp.array[wp.int32], entries: wp.array[wp.int32], row: int, value: int) -> bool:
    """Return whether the ascending compressed row holds ``value``."""
    last = offsets[row + 1]
    slot = wp.lower_bound(entries, offsets[row], last, value)
    if slot < last:
        return entries[slot] == value
    return False


@wp.func
def _record(pairs: wp.array2d[wp.int32], row: int, found: int, value: int):
    """Store the ``found``-th hit of a row; in a full row ``value`` replaces the largest id if that one is larger."""
    capacity = pairs.shape[1]
    if found < capacity:
        pairs[row, found] = value
    else:
        largest = int(0)
        for slot in range(1, capacity):
            if pairs[row, slot] > pairs[row, largest]:
                largest = slot
        if value < pairs[row, largest]:
            pairs[row, largest] = value


@wp.func
def _sort_ascending(pairs: wp.array2d[wp.int32], row: int, count: int):
    """Sort the first ``count`` entries of a row by insertion."""
    for end in range(1, count):
        value = pairs[row, end]
        slot = end
        while slot > 0:
            previous = pairs[row, slot - 1]
            if previous < value:
                break
            pairs[row, slot] = previous
            slot -= 1
        pairs[row, slot] = value


@wp.func
def _list_row(
    first: int,
    row_pairs: wp.array2d[wp.int32],
    row: int,
    stored: int,
    pairs: wp.array[wp.vec2i],
    pair_count: wp.array[wp.int32],
    list_overflow: wp.array[wp.int32],
):
    """Append the ``stored`` entries e of a row to the pair list as (``first``, e).

    The rows claim consecutive ranges of the list from one atomic counter, so the order of the rows in the list
    is that of the thread schedule. The counter also takes the pairs that find no room; of all rows exactly one
    then claims a range that holds the index ``capacity``, and that row counts the overflow.
    """
    if stored > 0:
        capacity = pairs.shape[0]
        start = wp.atomic_add(pair_count, 0, stored)
        for slot in range(stored):
            if start + slot < capacity:
                pairs[start + slot] = wp.vec2i(first, row_pairs[row, slot])
        if start <= capacity and start + stored > capacity:
            wp.atomic_add(list_overflow, 0, 1)


@wp.kernel(enable_backward=False)
def _face_bounds(
    x: wp.array[wp.vec3],
    faces: wp.array[wp.vec3i],
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
):
    face = wp.tid()
    corners = faces[face]
    a = x[corners[0]]
    b = x[corners[1]]
    c = x[corners[2]]
    lower[face] = wp.min(a, wp.min(b, c))
    upper[face] = wp.max(a, wp.max(b, c))


@wp.kernel(enable_backward=False)
def _edge_bounds(
    x: wp.array[wp.vec3],
    edges: wp.array[wp.vec2i],
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
):
    edge = wp.tid()
    ends = edges[edge]
    a = x[ends[0]]
    b = x[ends[1]]
    lower[edge] = wp.min(a, b)
    upper[edge] = wp.max(a, b)


@wp.func
def _record_triangle(
    p: wp.vec3,
    face: int,
    x: wp.array[wp.vec3],
    faces: wp.array[wp.vec3i],
    radius: float,
    pairs: wp.array2d[wp.int32],
    row: int,
    found: int,
) -> int:
    """Record ``face`` in the row if it is closer than ``radius`` to ``p``; return the hits of the row so far."""
    corners = faces[face]
    separation, _weights = vertex_triangle_separation(p, x[corners[0]], x[corners[1]], x[corners[2]])
    if wp.length(separation) < radius:
        _record(pairs, row, found, face)
        return found + 1
    return found


@wp.func
def _record_edge(
    a0: wp.vec3,
    a1: wp.vec3,
    other: int,
    x: wp.array[wp.vec3],
    edges: wp.array[wp.vec2i],
    radius: float,
    pairs: wp.array2d[wp.int32],
    row: int,
    found: int,
) -> int:
    """Record the edge ``other`` in the row if it is closer than ``radius`` to (a0, a1); return the hits so far."""
    ends = edges[other]
    separation, _s, _t = edge_edge_separation(a0, a1, x[ends[0]], x[ends[1]])
    if wp.length(separation) < radius:
        _record(pairs, row, found, other)
        return found + 1
    return found


@wp.func
def _detect_vertex_row(
    row: int,
    x: wp.array[wp.vec3],
    vertices: wp.array[wp.int32],
    faces: wp.array[wp.vec3i],
    filter_offsets: wp.array[wp.int32],
    filter_faces: wp.array[wp.int32],
    face_bvh: wp.uint64,
    radius: float,
    boxes: wp.array2d[wp.int32],
    box_limit: int,
    pairs: wp.array2d[wp.int32],
    count: wp.array[wp.int32],
    overflow: wp.array[wp.int32],
    pair_list: wp.array[wp.vec2i],
    pair_count: wp.array[wp.int32],
    list_overflow: wp.array[wp.int32],
):
    """Record the triangles closer than ``radius`` to the boundary vertex of ``row``.

    The row keeps the boxes it meets in ``boxes[row]``, at most ``box_limit``; see ``_detect``.
    """
    vertex = vertices[row]
    p = x[vertex]
    reach = wp.vec3(_box_reach(radius, p, p))
    query = wp.bvh_query_aabb(face_bvh, p - reach, p + reach)
    held = int(0)
    beyond = int(0)
    face = int(0)
    found = int(0)
    while wp.bvh_query_next(query, face):
        if held < box_limit:
            boxes[row, held] = face
            held += 1
        else:
            beyond += 1
    if beyond > 0:
        # More boxes than the row keeps: it traverses again and tests every box where it meets it.
        again = wp.bvh_query_aabb(face_bvh, p - reach, p + reach)
        while wp.bvh_query_next(again, face):
            if not _row_contains(filter_offsets, filter_faces, row, face):
                found = _record_triangle(p, face, x, faces, radius, pairs, row, found)
    else:
        for k in range(held):
            if not _row_contains(filter_offsets, filter_faces, row, boxes[row, k]):
                found = _record_triangle(p, boxes[row, k], x, faces, radius, pairs, row, found)
    # Sorting after the tests keeps the threads of a warp in step; inserting in order during them does not.
    stored = wp.min(found, pairs.shape[1])
    _sort_ascending(pairs, row, stored)
    count[row] = stored
    if found > stored:
        wp.atomic_add(overflow, 0, found - stored)
    _list_row(vertex, pairs, row, stored, pair_list, pair_count, list_overflow)


@wp.func
def _detect_edge_row(
    row: int,
    x: wp.array[wp.vec3],
    edges: wp.array[wp.vec2i],
    filter_offsets: wp.array[wp.int32],
    filter_edges: wp.array[wp.int32],
    edge_bvh: wp.uint64,
    radius: float,
    boxes: wp.array2d[wp.int32],
    box_limit: int,
    pairs: wp.array2d[wp.int32],
    count: wp.array[wp.int32],
    overflow: wp.array[wp.int32],
    pair_list: wp.array[wp.vec2i],
    pair_count: wp.array[wp.int32],
    list_overflow: wp.array[wp.int32],
):
    """Record the edges of higher id closer than ``radius`` to the edge of ``row``.

    The row keeps the boxes it meets in ``boxes[row]``, at most ``box_limit``; see ``_detect``.
    """
    ends = edges[row]
    a0 = x[ends[0]]
    a1 = x[ends[1]]
    lower = wp.min(a0, a1)
    upper = wp.max(a0, a1)
    reach = wp.vec3(_box_reach(radius, lower, upper))
    query = wp.bvh_query_aabb(edge_bvh, lower - reach, upper + reach)
    held = int(0)
    beyond = int(0)
    other = int(0)
    found = int(0)
    while wp.bvh_query_next(query, other):
        # Each unordered pair belongs to the row of its lower edge id.
        if other <= row:
            continue
        if held < box_limit:
            boxes[row, held] = other
            held += 1
        else:
            beyond += 1
    if beyond > 0:
        # More boxes than the row keeps: it traverses again and tests every box where it meets it.
        again = wp.bvh_query_aabb(edge_bvh, lower - reach, upper + reach)
        while wp.bvh_query_next(again, other):
            if other > row:
                if not _row_contains(filter_offsets, filter_edges, row, other):
                    found = _record_edge(a0, a1, other, x, edges, radius, pairs, row, found)
    else:
        for k in range(held):
            if not _row_contains(filter_offsets, filter_edges, row, boxes[row, k]):
                found = _record_edge(a0, a1, boxes[row, k], x, edges, radius, pairs, row, found)
    stored = wp.min(found, pairs.shape[1])
    _sort_ascending(pairs, row, stored)
    count[row] = stored
    if found > stored:
        wp.atomic_add(overflow, 1, found - stored)
    _list_row(-1 - row, pairs, row, stored, pair_list, pair_count, list_overflow)


@wp.kernel(enable_backward=False)
def _detect(
    x: wp.array[wp.vec3],
    vertices: wp.array[wp.int32],
    faces: wp.array[wp.vec3i],
    edges: wp.array[wp.vec2i],
    vt_filter_offsets: wp.array[wp.int32],
    vt_filter: wp.array[wp.int32],
    ee_filter_offsets: wp.array[wp.int32],
    ee_filter: wp.array[wp.int32],
    face_bvh: wp.uint64,
    edge_bvh: wp.uint64,
    radius: float,
    row_order: wp.array[wp.int32],
    box_limit: int,
    vt_boxes: wp.array2d[wp.int32],
    ee_boxes: wp.array2d[wp.int32],
    vt_pairs: wp.array2d[wp.int32],
    vt_count: wp.array[wp.int32],
    ee_pairs: wp.array2d[wp.int32],
    ee_count: wp.array[wp.int32],
    overflow: wp.array[wp.int32],
    pairs: wp.array[wp.vec2i],
    pair_count: wp.array[wp.int32],
    list_overflow: wp.array[wp.int32],
):
    # A traversal is a long chain of dependent reads, and the threads of a warp wait for each other. A launch is
    # therefore bound by its slowest rows and by how far the threads of a warp stay in step, not by the number
    # of rows: vertex rows and edge rows in one launch cost the slower kind, not the sum of both. Three things
    # follow; the times are those of a detection on the Baymax drop with Warp 1.20.0. The traversal loop only
    # keeps the boxes it meets, in the row's part of ``vt_boxes`` or ``ee_boxes``, and the filter and distance
    # tests run in a loop of their own after it. The traversal loop must hold nothing else: with a distance test
    # in a branch of it, even one that no row takes, the threads of a warp run one after the other, and a
    # detection takes 0.89 instead of 0.27 ms uncut and 4.6 instead of 1.1 ms after three cuts. So a row that
    # meets more than ``box_limit`` boxes traverses a second time and tests every box where it meets it; its hits
    # are the same set and the sorted row is the same row. Such a row costs two traversals: after three cuts
    # 1,300 rows meet more than 64 boxes and none more than 256, and with 64 kept the detection takes 1.9 ms.
    # The boxes are kept in device memory and not in a vector of the thread, which is cleared for every row:
    # 0.46 instead of 0.24 ms uncut with vectors of 256 ids. And thread k takes the row ``row_order[k]``, which
    # puts rows that are neighbours in space, and so traverse alike, into one warp: another 5 to 15 % less.
    row = row_order[wp.tid()]
    vertex_rows = vertices.shape[0]
    if row < vertex_rows:
        _detect_vertex_row(
            row,
            x,
            vertices,
            faces,
            vt_filter_offsets,
            vt_filter,
            face_bvh,
            radius,
            vt_boxes,
            box_limit,
            vt_pairs,
            vt_count,
            overflow,
            pairs,
            pair_count,
            list_overflow,
        )
    else:
        _detect_edge_row(
            row - vertex_rows,
            x,
            edges,
            ee_filter_offsets,
            ee_filter,
            edge_bvh,
            radius,
            ee_boxes,
            box_limit,
            ee_pairs,
            ee_count,
            overflow,
            pairs,
            pair_count,
            list_overflow,
        )


class SurfaceContactDetector:
    """Pairs of one contact surface that are closer than a query radius.

    A vertex-triangle pair (surface vertex, boundary triangle) or an edge-edge
    pair (two boundary edges, lower id first) is recorded exactly when the
    surface's filters do not exclude it and its FP32 distance at the detected
    positions, point to triangle or segment to segment, is below
    ``query_radius``. Each row is ascending, so the result depends on the
    positions alone and not on the traversal of the hierarchies. A row holds at
    most its capacity; of a longer row the lowest ids are kept and the others
    are counted in ``overflow``, which no detection resets.

    The recorded pairs are also kept as one list, ``pairs``: (v, f) for the
    mesh vertex v and the triangle f of a vertex-triangle pair, (-1 - i, j)
    for the edges i < j of an edge-edge pair. A launch over the list runs one
    short thread per pair, where a launch over the rows waits for its longest
    row. The list has a capacity and the rows do not depend on it:
    ``pair_count`` is the number of pairs in the rows after the last detection,
    whether the list had room for them or not. While it is at most
    ``pair_capacity`` the first ``pair_count`` entries of the list are exactly
    those pairs, in an order that the thread schedule decides. Above it the
    list is incomplete and must not be read; the rows still hold every
    recorded pair. ``list_overflow`` counts the detections that ended so.

    Two ``wp.Bvh`` hold the triangle and edge boxes. Their topology is built
    once at ``surface.rest_positions``, by ``bvh_constructor`` on every
    device, and every detection refits the boxes:
    a refit is one counter reset and one kernel, it allocates nothing, and a
    hierarchy grouped by material neighbourhood stays tight while the solid
    deforms. An in-place rebuild also replays correctly but costs more per
    detection without shortening the queries. All buffers are allocated here,
    so ``detect`` can be recorded in a CUDA graph and replayed; among them are
    256 box ids, 1 KiB, for every row, which a detection uses as scratch.

    Args:
        surface: The contact surface whose pairs are detected.
        query_radius: Distance [m] below which a pair is recorded.
        vt_capacity: Largest number of triangles recorded per surface vertex.
        ee_capacity: Largest number of edges recorded per edge.
        pair_capacity: Length of the pair list; ``None`` takes the sum of the row capacities, at most 1,048,576.
        bvh_constructor: Constructor of the two hierarchies: "sah", "median" or "lbvh". The rows do not depend
            on it. The surface-area heuristic gives the shortest detections; "lbvh" builds much faster on CUDA
            and suits a detector that is replaced after few detections, see ``_BVH_CONSTRUCTOR``. On the CPU
            "lbvh" builds with the heuristic.

    Attributes:
        surface: The contact surface the pairs refer to.
        device: Warp device of the surface's arrays, on which all buffers live.
        query_radius: Distance [m] below which a pair is recorded.
        vt_capacity: Largest number of triangles recorded per surface vertex.
        ee_capacity: Largest number of edges recorded per edge.
        reference: Positions [m] of the last detection, shape (V,).
        vt_pairs: Triangle ids of surface-vertex row s, shape (S, vt_capacity), ascending in a row.
        vt_count: Valid entries of each ``vt_pairs`` row, shape (S,).
        ee_pairs: Edge ids j > i of edge row i, shape (E, ee_capacity), ascending in a row.
        ee_count: Valid entries of each ``ee_pairs`` row, shape (E,).
        overflow: Vertex-triangle and edge-edge pairs dropped from full rows since the last
            ``clear_overflow``, shape (2,).
        pair_capacity: Length of the pair list.
        pairs: The recorded pairs as (v, f) or (-1 - i, j), shape (pair_capacity,); valid as described above.
        pair_count: Number of pairs in the rows after the last detection, shape (1,).
        list_overflow: Detections since construction whose pairs exceeded ``pair_capacity``, shape (1,).
        bvh_constructor: Constructor of the two hierarchies, as it was asked for.
    """

    def __init__(
        self,
        surface: "ContactSurface",
        query_radius: float,
        *,
        vt_capacity: int = 32,
        ee_capacity: int = 32,
        pair_capacity: int | None = None,
        bvh_constructor: str = _BVH_CONSTRUCTOR,
    ):
        if not math.isfinite(query_radius) or query_radius <= 0.0:
            raise ValueError("The query radius of contact detection must be finite and positive.")
        if bvh_constructor not in _BVH_CONSTRUCTORS:
            raise ValueError(f"The hierarchies of contact detection are built by one of {_BVH_CONSTRUCTORS}.")
        capacity_message = "The row capacities of contact detection must be positive integers."
        self.surface = surface
        self.device = surface.faces.device
        self.query_radius = float(query_radius)
        self.vt_capacity = positive_integer(vt_capacity, capacity_message)
        self.ee_capacity = positive_integer(ee_capacity, capacity_message)

        vertex_rows = surface.vertices.shape[0]
        face_count = surface.faces.shape[0]
        edge_count = surface.edges.shape[0]
        # The largest value that ``pair_count`` can reach: every row full.
        row_entries = vertex_rows * self.vt_capacity + edge_count * self.ee_capacity
        if row_entries > _INT32_MAX:
            raise ValueError("The rows of contact detection must hold fewer than 2^31 pairs in total.")
        if pair_capacity is None:
            self.pair_capacity = max(min(row_entries, _PAIR_CAPACITY), 1)
        else:
            self.pair_capacity = positive_integer(
                pair_capacity, "The capacity of the pair list of contact detection must be a positive integer."
            )
        self.reference = wp.zeros(surface.vertex_count, dtype=wp.vec3, device=self.device)
        self.vt_pairs = wp.zeros((vertex_rows, self.vt_capacity), dtype=wp.int32, device=self.device)
        self.vt_count = wp.zeros(vertex_rows, dtype=wp.int32, device=self.device)
        self.ee_pairs = wp.zeros((edge_count, self.ee_capacity), dtype=wp.int32, device=self.device)
        self.ee_count = wp.zeros(edge_count, dtype=wp.int32, device=self.device)
        self.overflow = wp.zeros(2, dtype=wp.int32, device=self.device)
        self.pairs = wp.zeros(self.pair_capacity, dtype=wp.vec2i, device=self.device)
        self.pair_count = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.list_overflow = wp.zeros(1, dtype=wp.int32, device=self.device)

        self._face_lower = wp.zeros(face_count, dtype=wp.vec3, device=self.device)
        self._face_upper = wp.zeros(face_count, dtype=wp.vec3, device=self.device)
        self._edge_lower = wp.zeros(edge_count, dtype=wp.vec3, device=self.device)
        self._edge_upper = wp.zeros(edge_count, dtype=wp.vec3, device=self.device)
        self._update_bounds(surface.rest_positions)
        # Scratch of a detection: the boxes that each row keeps from its traversal. Written before it is read.
        self._vt_boxes = wp.empty((vertex_rows, _BOX_BUFFER), dtype=wp.int32, device=self.device)
        self._ee_boxes = wp.empty((edge_count, _BOX_BUFFER), dtype=wp.int32, device=self.device)
        self.bvh_constructor = bvh_constructor
        # Warp has no "lbvh" on the CPU: it would warn and build with the surface-area heuristic.
        constructor = bvh_constructor if self.device.is_cuda or bvh_constructor != "lbvh" else "sah"
        self._face_bvh = wp.Bvh(self._face_lower, self._face_upper, constructor=constructor)
        self._edge_bvh = wp.Bvh(self._edge_lower, self._edge_upper, constructor=constructor)

        # The row that each thread of the detection takes, vertex rows before edge rows so that only one warp
        # holds both kinds. On CUDA each kind follows a Morton curve through the rest positions; on the CPU,
        # where threads run one after the other, the rows keep their order and the pair list follows it.
        if self.device.is_cuda:
            rest = surface.rest_positions.numpy()
            vertex_order = _morton_order(rest[surface.vertices.numpy()])
            edge_order = vertex_rows + _morton_order(rest[surface.edges.numpy()].mean(axis=1))
            order = np.concatenate((vertex_order, edge_order))
        else:
            order = np.arange(vertex_rows + edge_count)
        self._row_order = wp.array(order, dtype=wp.int32, device=self.device)
        # Private: the tests lower it to send rows through the second traversal with its tests.
        self._box_limit = _BOX_BUFFER

    def _update_bounds(self, x):
        surface = self.surface
        wp.launch(
            _face_bounds,
            surface.faces.shape[0],
            [x, surface.faces, self._face_lower, self._face_upper],
            device=self.device,
        )
        wp.launch(
            _edge_bounds,
            surface.edges.shape[0],
            [x, surface.edges, self._edge_lower, self._edge_upper],
            device=self.device,
        )

    def detect(self, x: wp.array[wp.vec3]) -> None:
        """Record the pairs closer than ``query_radius`` at positions ``x`` [m], shape (V,), on ``device``.

        ``x`` is copied to ``reference``. The call allocates nothing and reads nothing back, so it may be
        recorded in a CUDA graph. An array of another type, shape or device raises ``ValueError`` before
        anything is written.
        """
        if x.dtype != wp.vec3 or x.shape != self.reference.shape:
            raise ValueError("Contact detection requires one vec3 position for every vertex of the mesh.")
        # A launch with an array of another device is not always refused: a CUDA array on the CPU crashes.
        if x.device != self.device:
            raise ValueError("Contact detection requires positions on the device of its contact surface.")
        surface = self.surface
        wp.copy(self.reference, x)
        self._update_bounds(x)
        self._face_bvh.refit()
        self._edge_bvh.refit()
        self.pair_count.zero_()
        wp.launch(
            _detect,
            surface.vertices.shape[0] + surface.edges.shape[0],
            [
                x,
                surface.vertices,
                surface.faces,
                surface.edges,
                surface.vt_filter_offsets,
                surface.vt_filter,
                surface.ee_filter_offsets,
                surface.ee_filter,
                self._face_bvh.id,
                self._edge_bvh.id,
                self.query_radius,
                self._row_order,
                # A row keeps no more boxes than its part of the scratch holds.
                min(self._box_limit, _BOX_BUFFER),
                self._vt_boxes,
                self._ee_boxes,
                self.vt_pairs,
                self.vt_count,
                self.ee_pairs,
                self.ee_count,
                self.overflow,
                self.pairs,
                self.pair_count,
                self.list_overflow,
            ],
            device=self.device,
        )

    def clear_overflow(self) -> None:
        """Reset the dropped-pair counters."""
        self.overflow.zero_()
