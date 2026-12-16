# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from Newton (https://github.com/newton-physics/newton).
"""Discrete vertex-triangle and edge-edge proximity detection on the boundary of one tetrahedral mesh."""

import math
import operator

import numpy as np
import warp as wp

from . import parallel
from .separators import _FP32_EPS

# An edge whose squared length [m²] is at most this value is a point for wp.closest_point_edge_edge.
_EDGE_DEGENERACY = wp.constant(1.0e-18)

# Longest pair list that is allocated when the caller names no capacity, 8 MB.
_PAIR_CAPACITY = 1048576

# Most threads of a launch over the pair list, see pair_threads: beyond it a CUDA launch that finds no entry costs more.
_PAIR_THREADS = 262144

# The row arrays and the pair counter are indexed with int32.
_INT32_MAX = 2**31 - 1

# Constructors of the two hierarchies that a detector accepts, and the one it takes when the caller names none: a
# hierarchy is built once and refitted ever after, and none gave shorter detections than "sah" (docs/method.md).
_BVH_CONSTRUCTORS = ("sah", "median", "lbvh")
_BVH_CONSTRUCTOR = "sah"

# Boxes that a row keeps from its traversal before it tests them; see _detect. The detector holds this many box
# ids, 1 KiB, for every row.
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
    return radius + 4.0 * _FP32_EPS * extent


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
def _face_bounds(x: wp.array[wp.vec3], faces: wp.array[wp.vec3i], lower: wp.array[wp.vec3], upper: wp.array[wp.vec3]):
    face = wp.tid()
    corners = faces[face]
    a = x[corners[0]]
    b = x[corners[1]]
    c = x[corners[2]]
    lower[face] = wp.min(a, wp.min(b, c))
    upper[face] = wp.max(a, wp.max(b, c))


@wp.kernel(enable_backward=False)
def _edge_bounds(x: wp.array[wp.vec3], edges: wp.array[wp.vec2i], lower: wp.array[wp.vec3], upper: wp.array[wp.vec3]):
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
    # The threads of a warp wait for each other, so a launch is bound by its slowest rows and by how far a warp
    # stays in step; docs/method.md has the times. The traversal loop only keeps the boxes it meets, in the row's
    # part of ``vt_boxes`` or ``ee_boxes``, and must hold nothing else: the filter and distance tests run in a loop
    # of their own. A row that meets more than ``box_limit`` boxes traverses again and tests every box where it
    # meets it, which gives the same sorted row. Thread k takes the row ``row_order[k]``: rows of a warp traverse alike.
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


@wp.kernel(enable_backward=False)
def _detect_cpu(
    x: wp.array[wp.vec3],
    vertices: wp.array[wp.int32],
    faces: wp.array[wp.vec3i],
    edges: wp.array[wp.vec2i],
    vt_offsets: wp.array[wp.int32],
    vt_filter: wp.array[wp.int32],
    ee_offsets: wp.array[wp.int32],
    ee_filter: wp.array[wp.int32],
    face_bvh: wp.uint64,
    edge_bvh: wp.uint64,
    radius: float,
    order: wp.array[wp.int32],
    excluded: wp.array[wp.int32],
    vt_pairs: wp.array2d[wp.int32],
    vt_count: wp.array[wp.int32],
    ee_pairs: wp.array2d[wp.int32],
    ee_count: wp.array[wp.int32],
    dropped: wp.array[wp.int32],
):
    # One serial CPU loop per worker. Stamp the excluded ids with the current slot instead of
    # binary-searching the same filter for every box. Every slot is unique until the next clear.
    for i in range(excluded.shape[0]):
        excluded[i] = -1
    for slot in range(order.shape[0]):
        row = order[slot]
        found = int(0)
        other = int(0)
        if row < vertices.shape[0]:
            for k in range(vt_offsets[row], vt_offsets[row + 1]):
                excluded[vt_filter[k]] = slot
            p = x[vertices[row]]
            reach = wp.vec3(_box_reach(radius, p, p))
            query = wp.bvh_query_aabb(face_bvh, p - reach, p + reach)
            while wp.bvh_query_next(query, other):
                if excluded[other] != slot:
                    found = _record_triangle(p, other, x, faces, radius, vt_pairs, row, found)
            stored = wp.min(found, vt_pairs.shape[1])
            _sort_ascending(vt_pairs, row, stored)
            vt_count[row] = stored
            dropped[0] += found - stored
        else:
            edge = row - vertices.shape[0]
            for k in range(ee_offsets[edge], ee_offsets[edge + 1]):
                excluded[ee_filter[k]] = slot
            ends = edges[edge]
            a, b = x[ends[0]], x[ends[1]]
            lower, upper = wp.min(a, b), wp.max(a, b)
            reach = wp.vec3(_box_reach(radius, lower, upper))
            query = wp.bvh_query_aabb(edge_bvh, lower - reach, upper + reach)
            while wp.bvh_query_next(query, other):
                if other > edge and excluded[other] != slot:
                    found = _record_edge(a, b, other, x, edges, radius, ee_pairs, edge, found)
            stored = wp.min(found, ee_pairs.shape[1])
            _sort_ascending(ee_pairs, edge, stored)
            ee_count[edge] = stored
            dropped[1] += found - stored


@wp.kernel(enable_backward=False)
def _pack_rows(
    vertices: wp.array[wp.int32],
    vt_pairs: wp.array2d[wp.int32],
    vt_count: wp.array[wp.int32],
    ee_pairs: wp.array2d[wp.int32],
    ee_count: wp.array[wp.int32],
    pairs: wp.array[wp.vec2i],
    pair_count: wp.array[wp.int32],
    list_overflow: wp.array[wp.int32],
    dropped: wp.array2d[wp.int32],
    overflow: wp.array[wp.int32],
):
    """One CPU thread concatenates completed rows in the serial detector's order."""
    for worker in range(dropped.shape[0]):
        for kind in range(2):
            overflow[kind] += dropped[worker, kind]
            dropped[worker, kind] = 0
    for row in range(vt_count.shape[0]):
        _list_row(vertices[row], vt_pairs, row, vt_count[row], pairs, pair_count, list_overflow)
    for edge in range(ee_count.shape[0]):
        _list_row(-1 - edge, ee_pairs, edge, ee_count[edge], pairs, pair_count, list_overflow)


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

    The recorded pairs are also kept as one list, ``pairs``: (v, f) for the mesh vertex v and the triangle f of a
    vertex-triangle pair, (-1 - i, j) for the edges i < j of an edge-edge pair. While ``pair_count`` is at most
    ``pair_capacity``, the first ``pair_count`` entries of the list are exactly the pairs of the rows, in an order
    that the thread schedule decides. Above it the list is incomplete and must not be read; the rows hold every pair.

    Two ``wp.Bvh`` hold the triangle and edge boxes. Their topology is built
    once at ``surface.rest_positions`` and every detection refits the boxes:
    a refit is one counter reset and one kernel, it allocates nothing, and a
    hierarchy grouped by material neighbourhood stays tight while the solid
    deforms. CUDA uses 256 box ids, 1 KiB, of scratch per row. The threaded
    CPU path tests boxes on the fly and keeps a filter stamp per primitive
    per worker instead.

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
        parallel_cpu: Split CPU queries among workers and pack the results in serial row order.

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
        overflow: Vertex-triangle and edge-edge pairs dropped from full rows since it was last zeroed, shape (2,).
        pair_capacity: Length of the pair list.
        pairs: The recorded pairs as (v, f) or (-1 - i, j), shape (pair_capacity,); valid as described above.
        pair_count: Number of pairs in the rows after the last detection, shape (1,).
        list_overflow: Detections since construction whose pairs exceeded ``pair_capacity``, shape (1,).
        bvh_constructor: Constructor of the two hierarchies, as it was asked for.
    """

    def __init__(
        self,
        surface,
        query_radius: float,
        *,
        vt_capacity: int = 32,
        ee_capacity: int = 32,
        pair_capacity: int | None = None,
        bvh_constructor: str = _BVH_CONSTRUCTOR,
        parallel_cpu: bool = False,
    ):
        if not math.isfinite(query_radius) or query_radius <= 0.0:
            raise ValueError("The query radius of contact detection must be finite and positive.")
        if bvh_constructor not in _BVH_CONSTRUCTORS:
            raise ValueError(f"The hierarchies of contact detection are built by one of {_BVH_CONSTRUCTORS}.")
        capacity_message = "The row capacities of contact detection must be positive integers."
        self.surface = surface
        self.device = surface.faces.device
        if parallel_cpu and not self.device.is_cpu:
            raise ValueError("Parallel CPU contact search requires a CPU detector.")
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
        self.bvh_constructor = bvh_constructor
        # Warp has no "lbvh" on the CPU: it would warn and build with the surface-area heuristic.
        constructor = bvh_constructor if self.device.is_cuda or bvh_constructor != "lbvh" else "sah"
        self._face_bvh = wp.Bvh(self._face_lower, self._face_upper, constructor=constructor)
        self._edge_bvh = wp.Bvh(self._edge_lower, self._edge_upper, constructor=constructor)

        self.cpu_workers = min(vertex_rows + edge_count, parallel.WORKERS) if parallel_cpu else 1
        if self.cpu_workers > 1:
            self._parallel = self._record_cpu_queries()
            return

        # The boxes that each row keeps from its traversal. Written before they are read.
        self._vt_boxes = wp.empty((vertex_rows, _BOX_BUFFER), dtype=wp.int32, device=self.device)
        self._ee_boxes = wp.empty((edge_count, _BOX_BUFFER), dtype=wp.int32, device=self.device)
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

    def _query_inputs(self, x):
        surface = self.surface
        inputs = [x, surface.vertices, surface.faces, surface.edges, surface.vt_filter_offsets, surface.vt_filter]
        inputs += [surface.ee_filter_offsets, surface.ee_filter, self._face_bvh.id, self._edge_bvh.id]
        return [*inputs, self.query_radius]

    def _record_cpu_queries(self):
        """Partition queries by row, sharing only read-only inputs and the refitted trees."""
        surface = self.surface
        rows = len(surface.vertices) + len(surface.edges)
        workers = self.cpu_workers
        dropped = wp.zeros((workers, 2), dtype=wp.int32, device=self.device)
        excluded = wp.empty((workers, max(len(surface.faces), len(surface.edges))), dtype=wp.int32, device=self.device)
        inputs = self._query_inputs(self.reference)
        outputs = [self.vt_pairs, self.vt_count, self.ee_pairs, self.ee_count]
        # Cuts produce clusters of expensive rows. Stripe short contiguous blocks across workers.
        order = np.arange(rows, dtype=np.int32)
        owner = order // min(64, rows // workers) % workers
        commands = []
        for i in range(workers):
            chunk = wp.array(order[owner == i], dtype=wp.int32, device=self.device)
            args = [*inputs, chunk, excluded[i], *outputs, dropped[i]]
            commands.append(wp.launch(_detect_cpu, 1, args, device=self.device, record_cmd=True))
        pack = [surface.vertices, *outputs]
        pack += [self.pairs, self.pair_count, self.list_overflow, dropped, self.overflow]
        return commands, wp.launch(_pack_rows, 1, pack, device=self.device, record_cmd=True)

    def parallel_pairs(self, minimum: int) -> bool:
        """Use CPU partitions only for complete lists long enough to amortize a reduction."""
        return self.cpu_workers > 1 and minimum <= self.pair_count.numpy()[0] <= self.pair_capacity

    def _update_bounds(self, x):
        surface, on = self.surface, {"device": self.device}
        wp.launch(_face_bounds, surface.faces.shape[0], [x, surface.faces], [self._face_lower, self._face_upper], **on)
        wp.launch(_edge_bounds, surface.edges.shape[0], [x, surface.edges], [self._edge_lower, self._edge_upper], **on)

    def detect(self, x: wp.array[wp.vec3]) -> None:
        """Record the pairs closer than ``query_radius`` at positions ``x`` [m], shape (V,), on ``device``.

        ``x`` is copied to ``reference``. On CUDA the call allocates nothing and reads nothing back, so it may be
        recorded in a CUDA graph. An array of another type, shape or device raises ``ValueError`` before
        anything is written.
        """
        if x.dtype != wp.vec3 or x.shape != self.reference.shape:
            raise ValueError("Contact detection requires one vec3 position for every vertex of the mesh.")
        # A launch with an array of another device is not always refused: a CUDA array on the CPU crashes.
        if x.device != self.device:
            raise ValueError("Contact detection requires positions on the device of its contact surface.")
        wp.copy(self.reference, x)
        self._update_bounds(x)
        self._face_bvh.refit()
        self._edge_bvh.refit()
        self.pair_count.zero_()
        if self.cpu_workers > 1:
            parallel.run(*self._parallel)
        else:
            inputs = [*self._query_inputs(x), self._row_order, min(self._box_limit, _BOX_BUFFER)]
            outputs = [self._vt_boxes, self._ee_boxes, self.vt_pairs, self.vt_count, self.ee_pairs, self.ee_count]
            outputs += [self.overflow, self.pairs, self.pair_count, self.list_overflow]
            wp.launch(_detect, len(self._row_order), inputs, outputs, device=self.device)
