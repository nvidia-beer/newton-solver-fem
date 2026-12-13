# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Contact surface of a cut tetrahedral body: welded embedded surface, contact proxy and pair filters.

A cut publishes its boundary as a triangle soup of dependent points ``s = sum_k w_k q_k``, each bound to the four
nodes of one fragment. The two lips of a zero-width cut coincide when it is published, so Divide and Truncate has
no gap to divide between them. This module turns the soup into the surface that the contact modules read:

1. Triangle corners with one binding (the same nodes and weights) are welded into one surface vertex.
2. Every vertex that carries a cut face is replaced, for contact only, by a material point a small depth inside
   its own side: the contact proxy. The proxy is fixed in rest coordinates when it is created and is bound to four
   nodes with nonnegative weights, so it is a convex combination of node positions in every configuration.
3. The pair filters list the vertex-triangle and edge-edge pairs that are never tested.

Everything is built on the host with array code; the detections of touching primitives and the test of the rest
state of the proxies for crossings run on the device.
"""

import dataclasses
import math
import time
import types

import numpy as np
import warp as wp

from .detection import SurfaceContactDetector, edge_edge_separation, positive_integer, vertex_triangle_separation
from .separators import ee_division_plane, vt_division_plane

# Weights within this distance are one binding, as in the cutting code (cutting/contact_topology.py).
_WELD_TOLERANCE = 1.0e-6

# Fixed direction on which bindings of one support are sorted before neighbours are compared.
_WELD_PROJECTION = np.array((0.6180339887498949, 0.7548776662466927, 0.8191725133961645, 0.8566748838545029))

_TET_EDGES = np.array(((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)))

# Kind of a published triangle that lies on a cut face; original boundary triangles have kind 0.
_CUT_KIND = 2

# A triangle whose rest height [m] over its longest side is at most this value has no usable normal: rest
# coordinates carry the FP32 rounding of the published weights, about 1e-9 m.
_NEEDLE_HEIGHT = 1.0e-7

# A cut face enters the active set of a step when the step is short of the asked depth behind it by more than this
# fraction of that depth; an original boundary face enters when the step leaves through it by more than _PLANE_SLACK.
_ACTIVE_TOLERANCE = 0.02

# Constraints of a step are solved together when the sine of the angle between two of them, or the triple product
# of three unit ones, exceeds this value: a step of 4 depths of 0.75 mm along a nearly parallel boundary face that
# is left out leaves through it by less than _PLANE_SLACK.
_INDEPENDENT = 3.0e-6

# A cut face that passes a cut-face vertex at the rest distance s behind its plane asks for the step
# depth - _WALL_SHARE s along its inward normal, so that the proxy ends depth + (1 - _WALL_SHARE) s behind that
# plane, unless its normal has a cosine below _WALL_COSINE with the normal of a cut face at the vertex. The step
# -depth n from one face at the vertex misses what a face with the normal m asks while
# s < depth (1 - n . m) / _WALL_SHARE; _WALL_REACH is that bound, in depths, at _WALL_COSINE.
_WALL_SHARE = 0.5
_WALL_COSINE = -0.7
_WALL_REACH = (1.0 - _WALL_COSINE) / _WALL_SHARE

# Longest step of a proxy from its vertex, in units of the asked depth.
_STEP_CAP = 4.0

# Times the step of a proxy that tangles the surface at rest is halved before the proxy goes back to its vertex.
_UNTANGLE_ROUNDS = 4

# A proxy goes at most the fraction 1 / _ROOM of the way through its own material.
_ROOM = 3.0

# Slack of the tests that keep a proxy inside a fragment: barycentric weights, rest distance to a plane [m] and
# fraction of the step. A step that leaves an original boundary face by _PLANE_SLACK stays within _WEIGHT_SLACK of
# a tetrahedron higher than 3 mm for the _ROOM steps over which its material is measured.
_WEIGHT_SLACK = 1.0e-5
_PLANE_SLACK = 1.0e-8
_FRACTION_SLACK = 1.0e-6

# Rest distance [m] below which two primitives touch; rest positions in FP32 are 6e-8 m apart near 1 m. Two cut
# faces at one vertex with opposed normals are the lips of one zero-width cut when every corner of each lies
# within this distance of the plane of the other: coincident lips measured up to 1e-7 m, the two faces of a wedge
# of material leave it where they reach 1e-6 m / sin(angle) from the vertex (19 micrometres at 3 degrees).
_TOUCHING = 1.0e-6

# Rest distance [m] below which the proxies of two primitives coincide: twice what the FP32 rounding of two equal
# points gives near 1 m. Proxies folded over each other in one plane measured 3.4e-9 m at most on a 0.2 m block;
# the closest pair that is no fold, at the rim of a cylinder cut of Baymax, 6.5e-7 m.
_COINCIDING = 2.0e-7

# A carried proxy must keep this share of the depth it had when it was created.
_CARRIED_DEPTH = 0.999

# First row capacity of the detections run here; it doubles until no pair is dropped.
_ROW_CAPACITY = 32

# Distance [m] that the ends of an edge must keep from the plane of a triangle, and the point where the edge meets
# that plane from the three sides of the triangle, for the pair to count as a crossing in an audit. Proxy positions
# in FP32 differ by 1.5e-8 m between the rest state and an embedding of it (measured on a 0.2 m block), so an edge
# that meets a triangle exactly on a side is no crossing in either. The construction tests its rest state with
# _REST_CROSSING_DISTANCE, half of it: what an audit of the rest state counts, the construction has seen.
_CROSSING_DISTANCE = 5.0e-7
_REST_CROSSING_DISTANCE = 0.5 * _CROSSING_DISTANCE

# A vertex is enclosed when the winding number of the triangles that do not hold it exceeds 1 by this margin. A
# crack-front vertex lies inside the body, in the plane of the closed part of its cut, where that number is 1; it
# is enclosed when the number exceeds _FRONT_WINDING.
_WINDING_MARGIN = 1.0e-6
_FRONT_WINDING = 1.5

VERTEX_EXTERIOR = 0
"""Class of a vertex that carries no cut face; its proxy is the vertex."""
VERTEX_RECESSED = 1
"""Class of a cut-face vertex whose proxy lies at the asked depth, within ``_ACTIVE_TOLERANCE`` of it."""
VERTEX_SHALLOW = 2
"""Class of a cut-face vertex whose proxy lies inside its side, but at less than the asked depth."""
VERTEX_FRONT = 3
"""Class of a vertex that carries both lips of a zero-width cut, next to a crack front; it stays in the cut."""
VERTEX_UNRECESSED = 4
"""Class of a cut-face vertex of one lip for which no step into its own material was found; its proxy is the vertex."""


def _host(array, count, dtype):
    """Return the first ``count`` rows of a Warp or host array as a host array of ``dtype``."""
    if isinstance(array, wp.array):
        array = array[:count].numpy()
    return np.asarray(array)[:count].astype(dtype, copy=False)


def _sorted_unique(keys):
    """Return the distinct values of a nonnegative int64 array in ascending order."""
    if len(keys) == 0:
        return keys
    # Keys that fit 32 bits sort in less than half the time.
    narrow = keys.max() <= np.iinfo(np.int32).max
    keys = keys.astype(np.int32) if narrow else keys.copy()
    keys.sort()
    keep = np.empty(len(keys), dtype=bool)
    keep[0] = True
    np.not_equal(keys[1:], keys[:-1], out=keep[1:])
    return keys[keep].astype(np.int64)


def _merged(keys, more):
    """Return ascending distinct keys with the keys ``more`` added, none of which is among them."""
    more = np.sort(more)
    return np.insert(keys, np.searchsorted(keys, more), more)


def _among(keys, members):
    """Return whether each key is one of the ascending distinct ``members``."""
    if len(members) == 0:
        return np.zeros(len(keys), dtype=bool)
    slot = np.minimum(np.searchsorted(members, keys), len(members) - 1)
    return members[slot] == keys


def _row_offsets(rows, row_count):
    """Return the compressed-row offsets, shape (row_count + 1,), of ascending row ids."""
    return np.searchsorted(rows, np.arange(row_count + 1))


def _relation(sources, targets, width, row_count):
    """Return the distinct (source, target) pairs as compressed rows: offsets (row_count + 1,) and targets.

    Every target is below ``width``; the targets of a row are ascending.
    """
    keys = _sorted_unique(sources * width + targets)
    offsets = np.searchsorted(keys, np.arange(row_count + 1) * width)
    rows = np.repeat(np.arange(row_count), np.diff(offsets))
    return offsets, keys - rows * width


def _follow(rows, columns, offsets, targets):
    """Return every pair (rows[k], t) with t in the compressed row ``columns[k]`` of ``targets``, grouped by k."""
    counts = offsets[columns + 1] - offsets[columns]
    shift = np.repeat(offsets[columns] - (np.cumsum(counts) - counts), counts)
    return np.repeat(rows, counts), targets[shift + np.arange(counts.sum())]


def _runs(sorted_values):
    """Return the start of every run of equal values of an ascending array and the run index of every entry."""
    starts = np.concatenate(([0], np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1))
    run = np.zeros(len(sorted_values), dtype=np.int64)
    run[starts[1:]] = 1
    return starts, np.cumsum(run)


def _first_largest(values, starts, run):
    """Return the index of the first largest value of every run."""
    hits = np.flatnonzero(values == np.maximum.reduceat(values, starts)[run])
    return hits[np.concatenate(([True], run[hits][1:] != run[hits][:-1]))]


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


def canonical_bindings(nodes, weights):
    """Return bindings with their nodes ascending, repeated nodes combined and weights up to 1e-6 dropped.

    Args:
        nodes: Node ids of every binding, host integer array of shape (N, 4).
        weights: Weights of every binding, host array of shape (N, 4); every row sums to one within 4e-6.

    Returns:
        Nodes, int64 of shape (N, 4), ascending in a row with -1 in the unused leading entries, and weights,
        float64 of shape (N, 4), zero in the unused entries and summing to one in every row.
    """
    nodes = np.array(nodes, dtype=np.int64)
    weights = np.array(weights, dtype=np.float64)
    if nodes.ndim != 2 or nodes.shape[1] != 4 or weights.shape != nodes.shape:
        raise ValueError("Surface bindings need four nodes and four weights per vertex.")
    if not np.isfinite(weights).all() or (weights < -_WELD_TOLERANCE).any():
        raise ValueError("Surface binding weights must be finite and nonnegative.")
    if ((nodes < 0) & (np.abs(weights) > _WELD_TOLERANCE)).any():
        raise ValueError("A surface binding with a weight needs a nonnegative node id.")
    order = np.argsort(nodes, axis=1, kind="stable")
    nodes = np.take_along_axis(nodes, order, axis=1)
    weights = np.take_along_axis(weights, order, axis=1)
    for k in range(3):
        same = nodes[:, k] == nodes[:, k + 1]
        weights[same, k + 1] += weights[same, k]
        weights[same, k] = 0.0
    used = (weights > _WELD_TOLERANCE) & (nodes >= 0)
    nodes = np.where(used, nodes, -1)
    weights = np.where(used, weights, 0.0)
    total = weights.sum(axis=1)
    if not used.any(axis=1).all() or (np.abs(total - 1.0) > 4.0 * _WELD_TOLERANCE).any():
        raise ValueError("Surface binding weights must sum to one.")
    weights /= total[:, None]
    order = np.argsort(nodes, axis=1, kind="stable")
    return np.take_along_axis(nodes, order, axis=1), np.take_along_axis(weights, order, axis=1)


def weld_bindings(nodes, weights):
    """Number canonical bindings so that two rows get one id exactly when they are one binding.

    Two rows are one binding when they have the same nodes and their weights differ by at most 1e-6, or when a
    chain of such rows joins them. The ids follow the order of (nodes, weights), so they do not depend on the
    order of the rows: bindings to a single node come first, in the order of their nodes.

    This is the partition of ``cutting.contact_topology.build_surface_vertex_ids`` whenever the bindings of one
    support are either within 1e-6 of each other or further apart than 2e-6, which the published surfaces of the
    cutter satisfy; that function assigns a row to the first earlier binding within 1e-6 and follows no chain.

    Args:
        nodes: Canonical nodes from :func:`canonical_bindings`, int64 of shape (N, 4).
        weights: Canonical weights from :func:`canonical_bindings`, float64 of shape (N, 4).

    Returns:
        The id of every row, int64 of shape (N,), and for every id the index of one of its rows, shape (S,).
    """
    count = len(nodes)
    shifted = nodes + 1
    base = int(shifted.max()) + 1
    projection = (weights * _WELD_PROJECTION).sum(axis=1)
    if base**4 < 2**62:
        support = ((shifted[:, 0] * base + shifted[:, 1]) * base + shifted[:, 2]) * base + shifted[:, 3]
        order = np.lexsort((projection, support))
    else:
        order = np.lexsort((projection, shifted[:, 3], shifted[:, 2], shifted[:, 1], shifted[:, 0]))
    sorted_nodes, sorted_weights, sorted_projection = nodes[order], weights[order], projection[order]
    # Two rows of one binding differ by at most this much along the projection.
    reach = _WELD_TOLERANCE * _WELD_PROJECTION.sum()
    labels = np.arange(count)
    offset = 1
    while offset < count:
        near = (sorted_nodes[offset:] == sorted_nodes[:-offset]).all(axis=1)
        near &= sorted_projection[offset:] - sorted_projection[:-offset] <= reach
        if not near.any():
            break
        first = np.flatnonzero(near)
        joined = np.abs(sorted_weights[first + offset] - sorted_weights[first]).max(axis=1) <= _WELD_TOLERANCE
        first = first[joined]
        if offset == 1 and joined.all():
            # No other binding lies between the rows of one binding: the runs of joined neighbours are the ids.
            start = np.ones(count, dtype=bool)
            start[first + 1] = False
            labels = np.cumsum(start) - 1
            break
        # Rows of several bindings interleave along the projection: join the pairs and take the least label.
        # Every row holds the label of its chain here: that label is a row that points to itself. Only such a
        # label is lowered, to the lesser label of a pair, and never the label of one row of a chain alone: the
        # rows joined to either row at a smaller offset follow when the labels are jumped to their chain's.
        while True:
            one, other = labels[first], labels[first + offset]
            if (one == other).all():
                break
            np.minimum.at(labels, np.maximum(one, other), np.minimum(one, other))
            while True:
                jumped = labels[labels]
                if (jumped == labels).all():
                    break
                labels = jumped
        offset += 1
    representatives = _sorted_unique(labels) if offset > 1 else np.flatnonzero(np.diff(labels, prepend=-1))
    ids = np.empty(count, dtype=np.int64)
    ids[order] = np.searchsorted(representatives, labels) if offset > 1 else labels
    return ids, order[representatives]


def _tetrahedron_weights(corners, points, steps):
    """Return the barycentric weights (N, 4) of ``points`` in tetrahedra and their change per unit of ``steps``.

    ``corners`` are the rest positions [m] of the four nodes, shape (N, 4, 3); ``points`` [m] and ``steps`` [m]
    have shape (N, 3).
    """
    e1, e2, e3 = (corners[:, k] - corners[:, 0] for k in (1, 2, 3))
    gradients = np.stack((np.cross(e2, e3), np.cross(e3, e1), np.cross(e1, e2)), axis=1)
    gradients /= np.einsum("ni,ni->n", e1, gradients[:, 0])[:, None, None]
    weights = np.empty((len(corners), 4))
    weights[:, 1:] = np.einsum("nki,ni->nk", gradients, points - corners[:, 0])
    weights[:, 0] = 1.0 - weights[:, 1:].sum(axis=1)
    rates = np.empty((len(corners), 4))
    rates[:, 1:] = np.einsum("nki,ni->nk", gradients, steps)
    rates[:, 0] = -rates[:, 1:].sum(axis=1)
    return weights, rates


def _interval(value, rate, slack):
    """Return the bounds (low, high) of the t with ``value + t rate >= -slack``; an empty set gives low = inf."""
    with np.errstate(divide="ignore", invalid="ignore"):
        bound = (-slack - value) / rate
    low = np.where(rate > 0.0, bound, np.where((rate == 0.0) & (value < -slack), np.inf, -np.inf))
    high = np.where(rate < 0.0, bound, np.inf)
    return low, high


def _node_vectors(nodes, weights):
    """Return bindings as dense coefficient vectors over the node slots of their group.

    ``nodes`` and ``weights`` have shape (N, B, 4): B bindings per group. The result has shape (N, B, 4 B); entry
    j is the weight that the binding gives to the node in slot j of the group, so equal nodes get equal entries.
    """
    count, bindings = nodes.shape[:2]
    slots = nodes.reshape(count, 1, 1, 4 * bindings)
    same = (nodes[:, :, :, None] == slots) & (nodes[:, :, :, None] >= 0)
    return np.einsum("nbk,nbkj->nbj", weights, same)


def _point_on_segment(point, first, second):
    """Return whether node vectors ``point`` (N, J) lie on the segments between ``first`` and ``second``."""
    side = second - first
    length = np.einsum("nj,nj->n", side, side)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(length > 0.0, np.einsum("nj,nj->n", point - first, side) / length, 0.0)
    residual = np.abs(first + t[:, None] * side - point).max(axis=1)
    return (residual <= _WELD_TOLERANCE) & (t >= -_WELD_TOLERANCE) & (t <= 1.0 + _WELD_TOLERANCE)


def same_material_vt(nodes, weights):
    """Return whether a vertex is a material point of a triangle, for bindings of shape (N, 4, 4).

    Binding 0 of a group is the vertex, bindings 1 to 3 are the corners of the triangle. The answer is True when
    a convex combination of the corner bindings equals the binding of the vertex to 1e-6 in every weight; the two
    are then one point in every configuration of the nodes.
    """
    vectors = _node_vectors(nodes, weights)
    sides = np.stack((vectors[:, 2] - vectors[:, 1], vectors[:, 3] - vectors[:, 1]), axis=2)
    target = vectors[:, 0] - vectors[:, 1]
    solution = np.einsum("nkj,nj->nk", np.linalg.pinv(sides), target)
    residual = np.abs(np.einsum("njk,nk->nj", sides, solution) - target).max(axis=1)
    inside = (solution >= -_WELD_TOLERANCE).all(axis=1) & (solution.sum(axis=1) <= 1.0 + _WELD_TOLERANCE)
    result = (residual <= _WELD_TOLERANCE) & inside
    # A triangle whose corner bindings are collinear has no unique solution; the vertex may lie on a side.
    for a, b in ((1, 2), (2, 3), (3, 1)):
        result |= _point_on_segment(vectors[:, 0], vectors[:, a], vectors[:, b])
    return result


def same_material_ee(nodes, weights):
    """Return whether two edges share a material point, for bindings of shape (N, 4, 4).

    Bindings 0 and 1 of a group are the ends of the first edge, bindings 2 and 3 those of the second. The answer
    is True when a point of the first edge and a point of the second have bindings equal to 1e-6 in every weight.
    """
    vectors = _node_vectors(nodes, weights)
    sides = np.stack((vectors[:, 1] - vectors[:, 0], vectors[:, 2] - vectors[:, 3]), axis=2)
    target = vectors[:, 2] - vectors[:, 0]
    solution = np.einsum("nkj,nj->nk", np.linalg.pinv(sides), target)
    residual = np.abs(np.einsum("njk,nk->nj", sides, solution) - target).max(axis=1)
    inside = ((solution >= -_WELD_TOLERANCE) & (solution <= 1.0 + _WELD_TOLERANCE)).all(axis=1)
    result = (residual <= _WELD_TOLERANCE) & inside
    # Edges that overlap along one line have no unique solution; an end of one then lies on the other.
    for point, a, b in ((0, 2, 3), (1, 2, 3), (2, 0, 1), (3, 0, 1)):
        result |= _point_on_segment(vectors[:, point], vectors[:, a], vectors[:, b])
    return result


@wp.func
def _row_holds(offsets: wp.array[wp.int32], entries: wp.array[wp.int32], row: int, value: int) -> bool:
    """Return whether the ascending compressed row holds ``value``."""
    last = offsets[row + 1]
    slot = wp.lower_bound(entries, offsets[row], last, value)
    if slot < last:
        return entries[slot] == value
    return False


@wp.kernel(enable_backward=False)
def _embed(
    q: wp.array[wp.vec3],
    nodes: wp.array2d[wp.int32],
    weights: wp.array[wp.vec4],
    x: wp.array[wp.vec3],
):
    vertex = wp.tid()
    weight = weights[vertex]
    point = wp.vec3(0.0)
    for k in range(4):
        point += weight[k] * q[nodes[vertex, k]]
    x[vertex] = point


@wp.kernel(enable_backward=False)
def _audit_pairs(
    x: wp.array[wp.vec3],
    published: wp.array[wp.vec3],
    rest: wp.array[wp.vec3],
    faces: wp.array[wp.vec3i],
    edges: wp.array[wp.vec2i],
    vt_pairs: wp.array2d[wp.int32],
    vt_count: wp.array[wp.int32],
    ee_pairs: wp.array2d[wp.int32],
    ee_count: wp.array[wp.int32],
    touching: float,
    counts: wp.array[wp.int32],
    distances: wp.array[float],
):
    # counts: pairs, pairs without a division plane, lip pairs, lip pairs without one; vertex-triangle in the
    # entries 0 to 3 and edge-edge in 4 to 7; entry 8 counts the vertex-triangle lip pairs with the vertex behind
    # the triangle. distances: the smallest of all pairs and of the lip pairs.
    row = wp.tid()
    zero = wp.vec3(0.0)
    vertex_rows = vt_count.shape[0]
    if row < vertex_rows:
        p = x[row]
        for k in range(vt_count[row]):
            f = faces[vt_pairs[row, k]]
            a, b, c = x[f[0]], x[f[1]], x[f[2]]
            separation, foot = vertex_triangle_separation(p, a, b, c)
            distance = wp.length(separation)
            valid, _n, _point, _eps = vt_division_plane(p, zero, a, zero, b, zero, c, zero)
            at_rest, _wr = vertex_triangle_separation(rest[row], rest[f[0]], rest[f[1]], rest[f[2]])
            lip = wp.length(at_rest) < touching
            wp.atomic_add(counts, 0, 1)
            wp.atomic_min(distances, 0, distance)
            if not valid:
                wp.atomic_add(counts, 1, 1)
            if lip:
                wp.atomic_add(counts, 2, 1)
                wp.atomic_min(distances, 1, distance)
                if not valid:
                    wp.atomic_add(counts, 3, 1)
                outward = wp.cross(published[f[1]] - published[f[0]], published[f[2]] - published[f[0]])
                if wp.min(foot) > 0.0 and wp.dot(separation, outward) < 0.0:
                    wp.atomic_add(counts, 8, 1)
    else:
        row -= vertex_rows
        e = edges[row]
        a0, a1 = x[e[0]], x[e[1]]
        for k in range(ee_count[row]):
            o = edges[ee_pairs[row, k]]
            b0, b1 = x[o[0]], x[o[1]]
            separation, _s, _t = edge_edge_separation(a0, a1, b0, b1)
            distance = wp.length(separation)
            valid, _n, _point, _eps = ee_division_plane(a0, zero, a1, zero, b0, zero, b1, zero)
            at_rest, _sr, _tr = edge_edge_separation(rest[e[0]], rest[e[1]], rest[o[0]], rest[o[1]])
            lip = wp.length(at_rest) < touching
            wp.atomic_add(counts, 4, 1)
            wp.atomic_min(distances, 0, distance)
            if not valid:
                wp.atomic_add(counts, 5, 1)
            if lip:
                wp.atomic_add(counts, 6, 1)
                wp.atomic_min(distances, 1, distance)
                if not valid:
                    wp.atomic_add(counts, 7, 1)


@wp.func
def _volume(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d) -> wp.float64:
    """Six times the signed volume [m^3] of the tetrahedron (a, b, c, d)."""
    return wp.dot(wp.cross(b - a, c - a), d - a)


@wp.kernel(enable_backward=False)
def _audit_crossings(
    x: wp.array[wp.vec3],
    faces: wp.array[wp.vec3i],
    edges: wp.array[wp.vec2i],
    vt_filter_offsets: wp.array[wp.int32],
    vt_filter: wp.array[wp.int32],
    face_bvh: wp.uint64,
    distance: wp.float64,
    counts: wp.array[wp.int32],
    crossed: wp.array[wp.int32],
):
    # distance [m]: what the ends keep from the plane of the triangle and the crossing point from its sides.
    # counts: crossings of an edge whose ends are both unfiltered against the triangle, and the other crossings.
    # crossed: one for the two ends and the three corners of every crossing of the first kind.
    row = wp.tid()
    ends = edges[row]
    p = wp.vec3d(x[ends[0]])
    q = wp.vec3d(x[ends[1]])
    query = wp.bvh_query_aabb(face_bvh, wp.min(x[ends[0]], x[ends[1]]), wp.max(x[ends[0]], x[ends[1]]))
    face = int(0)
    while wp.bvh_query_next(query, face):
        corners = faces[face]
        shared = bool(False)
        for k in range(3):
            if corners[k] == ends[0] or corners[k] == ends[1]:
                shared = True
        if shared:
            continue
        a = wp.vec3d(x[corners[0]])
        b = wp.vec3d(x[corners[1]])
        c = wp.vec3d(x[corners[2]])
        normal = wp.cross(b - a, c - a)
        area = wp.length(normal)
        if area <= wp.float64(0.0):
            continue
        height_p = wp.dot(normal, p - a) / area
        height_q = wp.dot(normal, q - a) / area
        # The ends lie on opposite sides of the plane, each further from it than the tolerance.
        if not ((height_p > distance and height_q < -distance) or (height_p < -distance and height_q > distance)):
            continue
        # Barycentric coordinates of the point where the edge meets the plane, as ratios of signed volumes; one
        # times the height of its corner, twice the area over the opposite side, is the distance from that side.
        u = _volume(p, q, b, c)
        v = _volume(p, q, c, a)
        w = _volume(p, q, a, b)
        total = u + v + w
        if total == wp.float64(0.0):
            continue
        if (
            u / total * area > distance * wp.length(c - b)
            and v / total * area > distance * wp.length(a - c)
            and w / total * area > distance * wp.length(b - a)
        ):
            if _row_holds(vt_filter_offsets, vt_filter, ends[0], face) or _row_holds(
                vt_filter_offsets, vt_filter, ends[1], face
            ):
                wp.atomic_add(counts, 1, 1)
            else:
                wp.atomic_add(counts, 0, 1)
                wp.atomic_max(crossed, ends[0], 1)
                wp.atomic_max(crossed, ends[1], 1)
                for k in range(3):
                    wp.atomic_max(crossed, corners[k], 1)


@wp.kernel(enable_backward=False)
def _audit_winding(
    x: wp.array[wp.vec3],
    faces: wp.array[wp.vec3i],
    touching: wp.float64,
    winding: wp.array[wp.float64],
):
    vertex = wp.tid()
    p = wp.vec3d(x[vertex])
    total = wp.float64(0.0)
    for face in range(faces.shape[0]):
        corners = faces[face]
        if corners[0] == vertex or corners[1] == vertex or corners[2] == vertex:
            continue
        a = wp.vec3d(x[corners[0]]) - p
        b = wp.vec3d(x[corners[1]]) - p
        c = wp.vec3d(x[corners[2]]) - p
        la, lb, lc = wp.length(a), wp.length(b), wp.length(c)
        # Solid angle of the triangle seen from the vertex (Van Oosterom and Strackee), positive from inside. A
        # triangle whose plane holds the vertex is seen under no angle, or under half the sphere of either sign
        # when the vertex lies on it; it is left out like the triangles of the vertex.
        numerator = wp.dot(a, wp.cross(b, c))
        if wp.abs(numerator) <= touching * wp.length(wp.cross(b - a, c - a)):
            continue
        denominator = la * lb * lc + wp.dot(a, b) * lc + wp.dot(a, c) * lb + wp.dot(b, c) * la
        total += wp.float64(2.0) * wp.atan2(numerator, denominator)
    winding[vertex] = total / wp.float64(4.0 * math.pi)


@dataclasses.dataclass(frozen=True)
class SurfaceAudit:
    """What one configuration of the contact proxy holds, from :meth:`EmbeddedContactSurface.audit`.

    A pair is a vertex-triangle or edge-edge pair that no filter excludes and whose FP32 distance is below the
    audit radius. A lip pair is a pair whose two primitives are closer than 1e-6 m on the published surface at
    rest: the opposite lips of a zero-width cut.

    Attributes:
        crossings: Edge-triangle pairs in which the edge passes through the triangle, counted when the filters
            exclude neither end of the edge against the triangle.
        neighbour_crossings: Such crossings in which a filter excludes an end of the edge against the triangle;
            Divide and Truncate does not track these.
        enclosed_vertices: Proxy vertices inside the solid that the proxy surface bounds: the winding number of
            the triangles that do not contain the vertex and whose plane lies further than 1e-6 m from it exceeds
            one, and 1.5 for a ``VERTEX_FRONT`` vertex.
        distance: Smallest distance [m] of a pair; infinite when there is no pair.
        vt_pairs: Number of vertex-triangle pairs.
        ee_pairs: Number of edge-edge pairs.
        vt_unseparated: Vertex-triangle pairs for which ``separators.vt_division_plane`` certifies no plane.
        ee_unseparated: Edge-edge pairs for which ``separators.ee_division_plane`` certifies no plane.
        lip_distance: Smallest distance [m] of a lip pair; infinite when there is none.
        lip_vt_pairs: Number of vertex-triangle lip pairs.
        lip_ee_pairs: Number of edge-edge lip pairs.
        lip_vt_unseparated: Vertex-triangle lip pairs without a certified plane.
        lip_ee_unseparated: Edge-edge lip pairs without a certified plane.
        lip_vt_behind: Vertex-triangle lip pairs in which the vertex lies behind the triangle: the nearest point
            of the proxy triangle is interior, and the proxy vertex lies on the side of it that the normal of the
            published triangle points away from.
        lip_vt_filtered: Vertex-triangle pairs that touch on the published surface at rest without a common
            vertex or material point and that a filter excludes: opposite lips that Divide and Truncate does
            not keep apart, and neighbours within the rings at a place where the cutter left vertices within two
            micrometres of each other (measured on Baymax: 20 at one such place on the rim of a cylinder cut, 4
            at one where two cuts meet under 8 degrees). It does not depend on the configuration and is not
            among the lip pairs above.
        lip_ee_filtered: Such edge-edge pairs (59 and 10 at those places).
    """

    crossings: int
    neighbour_crossings: int
    enclosed_vertices: int
    distance: float
    vt_pairs: int
    ee_pairs: int
    vt_unseparated: int
    ee_unseparated: int
    lip_distance: float
    lip_vt_pairs: int
    lip_ee_pairs: int
    lip_vt_unseparated: int
    lip_ee_unseparated: int
    lip_vt_behind: int
    lip_vt_filtered: int
    lip_ee_filtered: int


class EmbeddedContactSurface:
    """The surface of a cut body as the primitives, pair filters and node embedding of self-contact.

    The contact modules work on an array of surface-vertex positions. This class offers them what they read from
    ``ContactSurface``, with one difference: every vertex is a surface vertex, so ``vertices`` is the identity and
    the positions they take have shape (S,), filled by :meth:`embed` from the node positions.

    **Welding.** Corners of the published triangles are one vertex when they have one binding, see
    :func:`weld_bindings`. The two lips of a cut have different node copies and stay apart; where they share all
    nodes, next to a crack front, they are welded. Vertices, triangles and edges are numbered from the bindings,
    not from the order of the published triangles, so the same cut body gives the same surface.

    **Proxy.** A vertex that carries no cut face is its own proxy. A vertex that carries cut faces of one lip
    gets the proxy ``x + t u`` in rest coordinates, where ``x`` is the vertex:

    - ``u`` is built from rest planes: those of the faces at the vertex, where a cut face asks the point
      ``x + u`` to lie ``proxy_depth`` behind it and an original boundary face asks it not to lie in front, and
      those of the cut faces of the vertex's own side that pass it closely without holding it, see
      :meth:`_nearby_walls`. Up to three planes are chosen, each the one that the step so far violates most, a
      cut face by more than 2 % of the depth and a boundary face by more than 1e-8 m, and ``u`` is the shortest
      step that meets the chosen planes with equality: on a flat lip the inward normal times the depth, on the
      rim under a sharp angle a slide along the boundary, on the line where two cuts meet a step behind both.
      A fourth plane is not kept. A cut face at the vertex may then be short of its depth, which
      ``proxy_depths`` reports, and the point may lie in front of the plane of an original boundary face at the
      vertex (measured in one of 46 cuts: one proxy of the test block cut while pulled up, by 0.039 mm); the
      next rule still keeps it in material.
      ``u`` is at most ``4 proxy_depth`` long; a longer one is shortened and the depth is lost.
    - ``t = min(1, T / 3)``: ``T`` is how far the ray ``x + t u`` stays inside the material of the fragments that
      share a node with the vertex. A proxy therefore lies inside the clipped material of a fragment of its own
      side and at most a third of the way through it, so the two faces of a thin flap keep a third of its
      thickness between their proxies.
    - The proxy is bound to the four nodes of the fragment whose material holds it, with its barycentric weights
      there, which are nonnegative and sum to one.
    - The rest state of all proxies is then tested with the filters by identity, material point and rings: for
      an edge that passes through a triangle while no filter excludes an end of the edge against the triangle,
      and for a pair that no filter excludes whose proxies are closer than 2e-7 m while its primitives do not
      touch on the published surface. The proxies of the vertices involved get half their step, and what
      :meth:`_locate` allows of it, in up to four rounds; those that still take part afterwards go back to their
      vertices. ``shortened`` marks them.

    A vertex is a crack-front vertex (class ``VERTEX_FRONT``) when it carries both lips of a zero-width cut: two
    cut faces with opposed rest normals, every corner of each within 1e-6 m of the rest plane of the other. It is
    one material point of both sides and cannot be recessed into either. It keeps its place in the cut; if it
    also carries a face of another cut it is recessed from that one within the plane of the first. The two faces
    of a wedge of material between two cuts that meet under an angle are no lips: at 3 degrees they leave each
    other's plane by 1e-6 m within 19 micrometres of the vertex, and the tip of the wedge is recessed as far as
    its material allows. Only faces that stay within 1e-6 m of one plane over their whole extent are taken for
    lips, which for faces of 30 mm is an angle below 0.002 degrees.

    What is guaranteed, in exact arithmetic and for rest coordinates: weights are nonnegative and sum to one; a
    proxy lies in the closure of the material of a fragment that shares a node with its vertex, on the inner
    side of every cut face of that fragment whose normal is usable; a proxy of class ``VERTEX_RECESSED`` or
    ``VERTEX_SHALLOW`` lies strictly behind every cut face at its vertex. For the rest state in FP32: no proxy
    that left its vertex is an end of an edge or a corner of a triangle that cross with 2.5e-7 m to spare (see
    :meth:`audit`) without a filter between them, nor a vertex of an unfiltered pair closer than 2e-7 m that
    does not touch on the published surface. What is not guaranteed: the asked depth (``proxy_depths`` and
    ``vertex_classes`` say what was reached; a vertex gets less where the ray leaves the material of its side
    within three steps, next to a rim under a sharp angle, where a cut passes a boundary node closely or where
    the proxy was shortened); the distance to cut faces that neither meet the vertex nor pass it within 3.4
    depths, beyond the third of the thickness above; that a proxy triangle keeps its orientation
    (``flipped_faces`` counts those that do not: a rim vertex slides along the boundary past a neighbour that
    lies closer to the cut than the slide is long, and a vertex on the line of two cuts moves sideways past its
    neighbours on one lip; a vertex behind such a triangle of its own neighbourhood is enclosed for an audit,
    measured for one vertex at rest on Baymax cut while pulled up by 30 mm, between triangles 0.03 mm wide one
    hop from the crack front); that an edge does not meet a triangle exactly on its side where a filter excludes
    the pair of the edge and that side (a vertex that lies on an edge of the next fragment and carries a face
    of a second cut is recessed sideways along the triangles of that fragment; measured on the block: one such
    place after a slice and a sphere, one after two strokes of a sphere); anything for faces without a usable
    normal, and for the rest state of proxies that stayed at their vertices, which is the published surface.

    **Proxies across cuts.** With ``previous``, a vertex whose binding existed on the previous surface keeps its
    proxy as a material point: the rest position of the old proxy is located again in the fragments of the
    vertex's side, and where a fragment with the old four nodes holds it, the old nodes and weights are kept
    unchanged. A proxy is created anew only if the vertex was not recessed before, if the old position lies
    behind the cut faces now at the vertex at less than 0.999 of its depth when it was created, if it lies off
    the plane of a cut whose two lips the vertex now carries, if it misses what a cut face that now passes the
    vertex asks by 2 % of the depth more than when it was created, or if the material of the vertex's side no
    longer continues for three times the old step, the rule ``T / 3`` above. A kept proxy that the test of the
    rest state then shortens is no longer the old material point, and ``carried`` is cleared for it.
    ``clone_sources`` maps the node copies made since ``previous`` to their sources, so that a vertex whose
    nodes were copied is recognised.

    **Filters.** A vertex-triangle pair (v, f) is excluded when v is a vertex of f (identity by welded vertex),
    when v and f share a material point, or when a vertex of f is within ``filter_rings - 1`` hops of v. An
    edge-edge pair is excluded when the edges share a welded vertex or a material point, or when a vertex of one
    is within ``filter_rings - 1`` hops of a vertex of the other. Hops are counted on the six edges of every
    unclipped fragment (volume fraction one), on the edges of the welded surface, and through the material of
    clipped fragments: between two nodes that lie in the material of one fragment, and between a surface vertex
    bound to several nodes and those of them that lie in the material of the fragment of one of its triangles.
    A node lies in the material of a clipped fragment when its rest position is behind the plane of every usable
    cut face of the fragment; a clipped fragment without such a face counts its four nodes. In the measured cuts
    these are the pieces, beyond the end of an incision, of a tetrahedron whose pieces all keep its four nodes,
    so the cut cannot open inside it. At a ``VERTEX_FRONT`` vertex the triangles are split by the side of the
    cut they lie on, and a hop along a triangle reaches that vertex only for triangles of the same side; a hop
    along a tetrahedron edge does not reach it. A lip of the cut at the vertex, a face that has a coincident
    opposed face there, lies on the side its rest normal points away from; the normal is compared by its sign
    along that of the largest lip at the vertex. Any other triangle at the vertex belongs to the side its
    centroid lies on. The sign is right while two faces of one lip at the vertex are kinked against each other
    by less than a right angle at rest; a cut made in a deformed state is kinked there, by up to 43 degrees in
    the measured cuts (Baymax, cut while pulled up by 30 mm). Next to a crack front the opposite lips are then
    pairs, while neighbours on one lip are not: measured on incisions cut flat, bent and pulled, on the test
    block and on Baymax, the filters of two rings exclude no vertex-triangle pair of opposite lips. The hops
    through a tetrahedron in which the cut ends exclude the pair of opposite lip edges that start at two of
    its nodes: 2 of 693 edge-edge lip pairs of the flat incision of the test block, which ends twice, and 1
    where a blade ends once. With three rings the lips within two hops of a crack-front vertex are excluded as
    well; :attr:`SurfaceAudit.lip_vt_filtered` and ``lip_ee_filtered`` count what a surface excludes. An edge
    between two crack-front vertices belongs to both lips, and the rings exclude its pairs with the edges of
    either lip around it. An edge of one lip, one hop from the front, can therefore pass that front edge and cut
    the triangle of the other lip that hangs on it, while the vertex-triangle pairs between the two are kept:
    measured once, with one lip pushed 12 mm into the other under Divide and Truncate on Baymax cut while pulled
    up by 30 mm, where two edges of 0.08 and 0.09 mm ended through one such triangle, 0.02 mm inside its front
    edge; not on the test block cut flat, bent or pulled. Pairs that share a material point are found among the
    pairs closer than 1e-6 m on the published surface at rest. On a body without cut faces the filters are those
    of ``ContactSurface`` for the same rings and rest exclusion.

    The rest exclusion is one detection at the rest positions of the proxies; without cut faces these are the
    vertices, and the excluded pairs are those of ``ContactSurface``. With cut faces the radius must stay below
    ``proxy_depth``: across a flat cut the proxies of two closed lips then lie further apart than the radius
    wherever the vertices of one of the two primitives are recessed by more than the radius, and such a lip pair
    is kept. A lip pair of two ``VERTEX_SHALLOW`` proxies can be closer and is then excluded with the pairs of
    one side that the exclusion is meant for; ``rest_excluded`` counts all of them.

    Args:
        vertex_nodes: Node ids (pool rows) of every published triangle corner, Warp or host integer array of
            shape (3 T', 4) with ``T' >= triangle_count``; corner c of triangle t is row ``3 t + c``.
        vertex_weights: Weights of every published triangle corner, shape (3 T', 4) or (3 T',) of ``wp.vec4``.
        triangle_kinds: Kind of every published triangle, shape (T',): 2 for a cut face, 0 for the original
            boundary.
        triangle_fragments: Fragment that owns every published triangle, shape (T',).
        triangle_count: Number T of published triangles.
        fragment_nodes: Node ids of every fragment, shape (C', 4) with ``C' >= fragment_count``.
        fragment_fractions: Volume fraction of every fragment in its parent tetrahedron, shape (C',).
        fragment_count: Number C of fragments.
        rest_positions: Rest positions [m] of all pool rows, shape (P, 3); a node copy has the rest position of
            its source.
        contact_radius: Contact radius [m] of the penalty the surface is used with.
        proxy_depth: Depth [m] of the proxy below a cut face; half the contact radius when None, so that the
            proxies of two closed lips are one contact radius apart.
        filter_rings: Topological distance, in vertex rings, below which a pair is excluded; at least 1.
        rest_exclusion_radius: Rest distance [m] of the proxies below which a pair is excluded; 0 disables the
            test, and a surface with cut faces accepts only a radius below ``proxy_depth``.
        previous: The surface before the last cut, whose proxies are carried, or None.
        clone_sources: (target, source) pool rows of the node copies made since ``previous``, shape (K, 2), or
            None when no node was copied.
        device: Warp device of the arrays; the current default when None.

    Attributes:
        device: Warp device of the arrays.
        contact_radius: Contact radius [m].
        proxy_depth: Asked depth [m] of the proxy.
        filter_rings: Number of filter rings.
        rest_exclusion_radius: Rest exclusion radius [m].
        vertex_count: Number S of surface vertices.
        rest_positions: Rest positions [m] of the proxies, ``wp.vec3`` of shape (S,).
        faces: Outward triangles as surface vertex ids, ``wp.vec3i`` of shape (F,), least id first, in
            lexicographic order.
        edges: Edges as surface vertex ids, ``wp.vec2i`` of shape (E,), lower id first, in lexicographic order.
        vertices: The ids 0 to S - 1, ``wp.int32`` of shape (S,).
        is_surface: Ones, ``wp.int32`` of shape (S,).
        vt_filter_offsets: Compressed-row offsets over the vertices, ``wp.int32`` of shape (S + 1,).
        vt_filter: Triangle ids excluded for each vertex, ``wp.int32``, ascending in a row.
        ee_filter_offsets: Compressed-row offsets over the edges, ``wp.int32`` of shape (E + 1,).
        ee_filter: Edge ids j > i excluded for each edge i, ``wp.int32``, ascending in a row.
        proxy_nodes: Pool rows of the four nodes of every proxy, ``wp.int32`` of shape (S, 4).
        proxy_weights: Weights of every proxy, ``wp.vec4`` of shape (S,), nonnegative, summing to one; an unused
            entry has weight zero and repeats a used node.
        surface_nodes: Pool rows of the binding of every published vertex, ``wp.int32`` of shape (S, 4).
        surface_weights: Weights of the binding of every published vertex, ``wp.vec4`` of shape (S,).
        surface_rest_positions: Rest positions [m] of the published vertices, ``wp.vec3`` of shape (S,).
        vertex_ids: Surface vertex of every published triangle corner, host int32 of shape (3 T,).
        face_triangles: Published triangle of every face, host int32 of shape (F,); a published triangle with two
            equal vertices is no face.
        face_kinds: Kind of every face, host int32 of shape (F,).
        face_fragments: Fragment of every face, host int32 of shape (F,).
        vertex_classes: Class of every vertex, host int8 of shape (S,): ``VERTEX_EXTERIOR``,
            ``VERTEX_RECESSED``, ``VERTEX_SHALLOW``, ``VERTEX_FRONT`` or ``VERTEX_UNRECESSED``.
        proxy_depths: Rest distance [m] of every proxy behind the nearest plane of a cut face at its vertex, host
            float64 of shape (S,); zero for a vertex that is its own proxy.
        carried: True for a proxy taken from ``previous``, host bool of shape (S,).
        shortened: True for a proxy whose step was shortened, or taken back to its vertex, because it took part
            in a crossing or a coincidence of the rest state, host bool of shape (S,).
        flipped_faces: Number of faces whose proxy triangle at rest has a normal opposed to that of the published
            triangle; faces without a usable normal are not counted.
        material_pairs: Numbers (vertex-triangle, edge-edge) of pairs excluded only because they share a material
            point.
        rest_excluded: Numbers (vertex-triangle, edge-edge) of pairs excluded only by the rest exclusion.
        build_seconds: Host wall time [s] of the construction by part: ``"welding"`` (reading the arrays,
            welding, triangles and edges), ``"proxy"``, ``"rings"`` (hops and the ring filter), ``"filters"``
            (touching pairs, rest exclusion and the device arrays), ``"untangling"`` (the test of the rest state
            of the proxies, one crossing test and one detection on the device per round, and the shortening).
    """

    def __init__(
        self,
        vertex_nodes,
        vertex_weights,
        triangle_kinds,
        triangle_fragments,
        triangle_count: int,
        fragment_nodes,
        fragment_fractions,
        fragment_count: int,
        rest_positions,
        *,
        contact_radius: float,
        proxy_depth: float | None = None,
        filter_rings: int = 2,
        rest_exclusion_radius: float = 0.0,
        previous: "EmbeddedContactSurface | None" = None,
        clone_sources=None,
        device=None,
    ):
        started = time.perf_counter()
        triangle_count = positive_integer(triangle_count, "An embedded contact surface needs at least one triangle.")
        fragment_count = positive_integer(fragment_count, "An embedded contact surface needs at least one fragment.")
        filter_rings = positive_integer(
            filter_rings, "The number of filter rings of a contact surface must be an integer of at least 1."
        )
        if not math.isfinite(contact_radius) or contact_radius <= 0.0:
            raise ValueError("The contact radius of an embedded contact surface must be finite and positive.")
        if proxy_depth is None:
            proxy_depth = 0.5 * contact_radius
        if not math.isfinite(proxy_depth) or proxy_depth <= 0.0:
            raise ValueError("The proxy depth of an embedded contact surface must be finite and positive.")
        if not math.isfinite(rest_exclusion_radius) or rest_exclusion_radius < 0.0:
            raise ValueError("The rest exclusion radius of a contact surface must be finite and nonnegative.")

        corner_nodes = _host(vertex_nodes, 3 * triangle_count, np.int64)
        corner_weights = _host(vertex_weights, 3 * triangle_count, np.float64)
        kinds = _host(triangle_kinds, triangle_count, np.int32)
        owners = _host(triangle_fragments, triangle_count, np.int64)
        tets = _host(fragment_nodes, fragment_count, np.int64)
        fractions = _host(fragment_fractions, fragment_count, np.float64)
        rest = _host(rest_positions, len(rest_positions), np.float64)
        if corner_nodes.shape != (3 * triangle_count, 4) or corner_weights.shape != (3 * triangle_count, 4):
            raise ValueError("The published surface needs four nodes and four weights for three corners per triangle.")
        if kinds.shape != (triangle_count,) or owners.shape != (triangle_count,):
            raise ValueError("The published surface needs one kind and one fragment per triangle.")
        if tets.shape != (fragment_count, 4) or fractions.shape != (fragment_count,):
            raise ValueError("An embedded contact surface needs four nodes and one volume fraction per fragment.")
        if rest.ndim != 2 or rest.shape[1] != 3 or not np.isfinite(rest).all():
            raise ValueError("An embedded contact surface requires finite rest positions of shape (P, 3).")
        pool = len(rest)
        if tets.min() < 0 or tets.max() >= pool or corner_nodes.max() >= pool:
            raise ValueError("A fragment or a surface binding references a missing node.")
        if owners.min() < 0 or owners.max() >= fragment_count:
            raise ValueError("A published triangle references a missing fragment.")

        self.device = wp.get_device(device)
        self.contact_radius = float(contact_radius)
        self.proxy_depth = float(proxy_depth)
        self.filter_rings = filter_rings
        self.rest_exclusion_radius = float(rest_exclusion_radius)

        # Welded vertices, triangles and edges.
        key_nodes, key_weights = canonical_bindings(corner_nodes, corner_weights)
        ids, representatives = weld_bindings(key_nodes, key_weights)
        key_nodes, key_weights = key_nodes[representatives], key_weights[representatives]
        count = len(representatives)
        corners = ids.reshape(triangle_count, 3)
        whole = (corners[:, 0] != corners[:, 1]) & (corners[:, 1] != corners[:, 2]) & (corners[:, 2] != corners[:, 0])
        triangles = np.flatnonzero(whole)
        turn = (np.argmin(corners[triangles], axis=1)[:, None] + np.arange(3)) % 3
        faces = np.take_along_axis(corners[triangles], turn, axis=1)
        order = np.argsort((faces[:, 0] * count + faces[:, 1]) * count + faces[:, 2], kind="stable")
        faces, triangles = faces[order], triangles[order]
        if len(faces) == 0:
            raise ValueError("The published surface has no triangle with three different vertices.")
        sides = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
        edge_keys = _sorted_unique(sides.min(axis=1) * count + sides.max(axis=1))
        edges = np.stack((edge_keys // count, edge_keys % count), axis=1)
        face_kinds, face_fragments = kinds[triangles], owners[triangles]
        cut_face = face_kinds == _CUT_KIND
        if rest_exclusion_radius >= proxy_depth and cut_face.any():
            raise ValueError("The rest exclusion radius of a surface with cut faces must stay below the proxy depth.")

        self.vertex_count = count
        self.vertex_ids = ids.astype(np.int32)
        self.face_triangles = triangles.astype(np.int32)
        self.face_kinds = face_kinds
        self.face_fragments = face_fragments.astype(np.int32)
        self._key_nodes, self._key_weights = key_nodes, key_weights
        self._faces, self._edges, self._edge_keys = faces, edges, edge_keys
        self._rest, self._tets = rest, tets
        welded = time.perf_counter()

        # Rest geometry of the published surface.
        true_rest = np.einsum("nk,nki->ni", key_weights, rest[np.maximum(key_nodes, 0)])
        triangle = true_rest[faces]
        normals = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
        twice_area = np.linalg.norm(normals, axis=1)
        longest = np.linalg.norm(triangle - np.roll(triangle, 1, axis=1), axis=2).max(axis=1)
        usable = twice_area > _NEEDLE_HEIGHT * longest
        unit = np.where(usable[:, None], normals / np.where(usable, twice_area, 1.0)[:, None], 0.0)
        self._true_rest, self._unit, self._usable, self._twice_area, self._cut_face = (
            true_rest,
            unit,
            usable,
            twice_area,
            cut_face,
        )
        self._recess(previous, clone_sources)
        proxied = time.perf_counter()

        vt_keys, ee_keys = self._ring_filter(fractions)
        ringed = time.perf_counter()

        # Device arrays and the pairs found by a detection at rest.
        on = {"device": self.device}
        self.rest_positions = wp.array(self._proxy_rest, dtype=wp.vec3, **on)
        self.faces = wp.array(faces, dtype=wp.vec3i, **on)
        self.edges = wp.array(edges, dtype=wp.vec2i, **on)
        self.vertices = wp.array(np.arange(count), dtype=wp.int32, **on)
        self.is_surface = wp.array(np.ones(count), dtype=wp.int32, **on)
        self.proxy_nodes = wp.array(self._proxy_nodes, dtype=wp.int32, **on)
        self.proxy_weights = wp.array(self._proxy_weights, dtype=wp.vec4, **on)
        used = np.where(key_nodes >= 0, key_nodes, key_nodes[:, 3:])
        self.surface_nodes = wp.array(used, dtype=wp.int32, **on)
        self.surface_weights = wp.array(key_weights, dtype=wp.vec4, **on)
        self.surface_rest_positions = wp.array(true_rest, dtype=wp.vec3, **on)

        self._set_filters(vt_keys, ee_keys)
        vt_touching, ee_touching = self._close_pairs(self.surface_rest_positions, _TOUCHING)
        vt_same, ee_same = self._same_material_vt(vt_touching), self._same_material_ee(ee_touching)
        vt_material, ee_material = vt_touching[vt_same], ee_touching[ee_same]
        self.material_pairs = (len(vt_material), len(ee_material))
        if len(vt_material) or len(ee_material):
            vt_keys, ee_keys = _merged(vt_keys, vt_material), _merged(ee_keys, ee_material)
            self._set_filters(vt_keys, ee_keys)
        if self.device.is_cuda:
            wp.synchronize_device(self.device)
        filtered = time.perf_counter()

        self._untangle(vt_touching[~vt_same], ee_touching[~ee_same])
        self._classify()
        if self.device.is_cuda:
            wp.synchronize_device(self.device)
        untangled = time.perf_counter()

        self._lip_pairs_filtered = None
        self.rest_excluded = (0, 0)
        if rest_exclusion_radius > 0.0:
            vt_close, ee_close = self._close_pairs(self.rest_positions, rest_exclusion_radius)
            self.rest_excluded = (len(vt_close), len(ee_close))
            self._set_filters(_merged(vt_keys, vt_close), _merged(ee_keys, ee_close))
        if self.device.is_cuda:
            wp.synchronize_device(self.device)
        finished = time.perf_counter()
        self.build_seconds = {
            "welding": welded - started,
            "proxy": proxied - welded,
            "rings": ringed - proxied,
            "filters": filtered - ringed + finished - untangled,
            "untangling": untangled - filtered,
        }

    def _constraints(self):
        """Collect the planes at every cut-face vertex and find the vertices that carry both lips of a cut.

        Sets the crack-front flag and the unit rest normal of the cut there, and stores the rows of the recess
        constraints ``g . u >= h`` sorted by vertex: ``g`` is minus the unit rest normal of a face at the vertex,
        ``h`` the asked depth for a cut face and zero for an original boundary face. Two cut faces at a vertex
        are the lips of one cut when their rest normals are opposed and every corner of each lies within
        ``_TOUCHING`` of the rest plane of the other. At a crack-front vertex the faces of the two lips give no
        row and the other rows keep only their part in the plane of the cut. The rows of the cut faces that pass
        a vertex without holding it follow those of its own faces, see :meth:`_nearby_walls`.
        """
        count, faces, unit = self.vertex_count, self._faces, self._unit
        on_cut = np.zeros(count, dtype=bool)
        on_cut[faces[self._cut_face]] = True
        rows, columns = faces.ravel(), np.repeat(np.arange(len(faces)), 3)
        corners = np.tile(np.arange(3), len(faces))
        keep = on_cut[rows] & self._usable[columns]
        rows, columns, corners = rows[keep], columns[keep], corners[keep]
        order = np.argsort(rows, kind="stable")
        rows, columns, corners = rows[order], columns[order], corners[order]
        front = np.zeros(count, dtype=bool)
        slit_normal = np.zeros((count, 3))
        self._on_cut, self._front, self._slit_normal = on_cut, front, slit_normal
        self._slit_corner = np.zeros(faces.shape, dtype=bool)
        if len(rows) == 0:
            self._rows = None
            return
        starts, run = _runs(rows)
        normal, is_cut = unit[columns], self._cut_face[columns]

        # Two cut faces at one vertex are the two lips of one cut when they face each other in one rest plane.
        entries = np.flatnonzero(is_cut)
        entry_starts, entry_run = _runs(run[entries])
        offsets = np.append(entry_starts, len(entries))
        first, second = _follow(np.arange(len(entries)), entry_run, offsets, np.arange(len(entries)))
        first, second = entries[first], entries[second]
        opposed = np.einsum("ni,ni->n", normal[first], normal[second]) < 0.0
        first, second = first[opposed], second[opposed]
        ours = self._true_rest[faces[columns[first]]] - self._true_rest[rows[first]][:, None]
        theirs = self._true_rest[faces[columns[second]]] - self._true_rest[rows[second]][:, None]
        apart = np.maximum(
            np.abs(np.einsum("nci,ni->nc", theirs, normal[first])).max(axis=1),
            np.abs(np.einsum("nci,ni->nc", ours, normal[second])).max(axis=1),
        )
        slit = np.zeros(len(rows), dtype=bool)
        slit[first[apart <= _TOUCHING]] = True
        self._slit_corner[columns[slit], corners[slit]] = True
        front[rows[slit]] = True
        largest = _first_largest(np.where(slit, self._twice_area[columns], -1.0), starts, run)
        slit_normal[rows[largest]] = np.where(slit[largest][:, None], normal[largest], 0.0)

        direction = -normal
        along = np.einsum("ni,ni->n", direction, slit_normal[rows])
        direction = direction - along[:, None] * slit_normal[rows]
        eligible = ~slit & (np.linalg.norm(direction, axis=1) >= 0.1)
        depth = np.where(is_cut, self.proxy_depth, 0.0)
        tolerance = np.where(is_cut, _ACTIVE_TOLERANCE * self.proxy_depth, _PLANE_SLACK)

        # The cut faces that pass a vertex without holding it give rows of their own.
        self._candidates()
        cut_entries = np.flatnonzero(is_cut)
        runs, walls, behind = self._nearby_walls(
            rows[starts], np.searchsorted(run[cut_entries], np.arange(len(starts) + 1)), normal[cut_entries]
        )
        own = len(rows)
        rows = np.concatenate((rows, rows[starts][runs]))
        order = np.argsort(rows, kind="stable")
        starts, run = _runs(rows[order])
        self._rows = types.SimpleNamespace(
            vertices=rows[order][starts],
            starts=starts,
            run=run,
            direction=np.concatenate((direction, -unit[walls]))[order],
            depth=np.concatenate((depth, self.proxy_depth - _WALL_SHARE * behind))[order],
            tolerance=np.concatenate((tolerance, np.full(len(walls), _ACTIVE_TOLERANCE * self.proxy_depth)))[order],
            eligible=np.concatenate((eligible, np.ones(len(walls), dtype=bool)))[order],
            cut=np.concatenate((eligible & is_cut, np.zeros(len(walls), dtype=bool)))[order],
            wall=(np.arange(len(rows)) >= own)[order],
        )

    def _nearby_walls(self, vertices, cut_offsets, cut_normals):
        """Find the cut faces of its own side that pass a cut-face vertex closely without holding it.

        Recessed from the faces at its vertex alone, a proxy next to a convex edge of two cut faces keeps the
        distance its vertex has from the other face, while the proxies of that face go the whole depth: the two
        sheets of proxies pass through each other along the edge. A face ``W`` therefore gives the vertex ``x``
        the row ``g . u >= h`` with ``g`` minus the unit rest normal of ``W`` and ``h = depth - s / 2``, where
        ``s`` is the rest distance of ``x`` behind the plane of ``W``: the proxy ends ``depth + s / 2`` behind
        that plane, which grows with ``s`` from the depth of a vertex on the edge, so the proxies of one face keep
        their order towards the edge.

        ``W`` is a usable cut face of a fragment that holds a node of the binding of ``x``, with ``x`` on or
        behind its plane by less than ``_WALL_REACH`` depths and no further than that from ``W`` along the plane,
        measured from each side of ``W``. Its normal has a cosine of at least ``_WALL_COSINE`` with the normal of
        every cut face at ``x``: a face that looks against one of them is the far side of a thin piece of
        material or the other lip of a cut whose nodes are shared, and the rule ``T / _ROOM`` of
        :meth:`_locate` keeps the proxy from it. Crack-front vertices get no such row.

        Args:
            vertices: Surface vertex of every constraint run, shape (R,).
            cut_offsets: Compressed-row offsets, shape (R + 1,), of the cut faces at the vertex of every run.
            cut_normals: Unit rest normals of those cut faces, shape (sum, 3).

        Returns:
            The run (K,), the face ``W`` (K,) and the distance ``s`` [m] (K,) of every row.
        """
        faces, unit, rest = self._faces, self._unit, self._true_rest
        reach = _WALL_REACH * self.proxy_depth
        chosen = np.flatnonzero(~self._front[vertices] & (np.diff(cut_offsets) > 0))
        pair_run, pair_fragment = self._fragments_of(vertices[chosen])
        pair, wall = _follow(np.arange(len(pair_run)), pair_fragment, self._wall_offsets, self._walls)
        run = chosen[pair_run[pair]]
        point = rest[vertices[run]]
        corners = rest[faces[wall]]
        behind = -np.einsum("ni,ni->n", point - corners[:, 0], unit[wall])
        keep = (faces[wall] != vertices[run][:, None]).all(axis=1) & (behind >= -_PLANE_SLACK) & (behind < reach)
        run, wall, behind, point, corners = run[keep], wall[keep], behind[keep], point[keep], corners[keep]
        beside = np.full(len(run), -np.inf)
        for corner in range(3):
            side = corners[:, (corner + 1) % 3] - corners[:, corner]
            outward = np.cross(side, unit[wall])
            outside = np.einsum("ni,ni->n", point - corners[:, corner], outward)
            beside = np.maximum(beside, outside / np.linalg.norm(side, axis=1))
        keep = beside < reach
        run, wall, behind = run[keep], wall[keep], behind[keep]
        row, own = _follow(np.arange(len(run)), run, cut_offsets, np.arange(len(cut_normals)))
        against = np.einsum("ni,ni->n", unit[wall[row]], cut_normals[own]) < _WALL_COSINE
        keep = np.ones(len(run), dtype=bool)
        keep[row[against]] = False
        return run[keep], wall[keep], behind[keep]

    def _wall_shortfall(self, steps):
        """Return for every constraint run by how much [m] the step ``u`` misses the rows of the nearby walls.

        ``steps`` [m] has one row per run, shape (R, 3); a run that meets these rows, or has none, gets zero.
        """
        rows = self._rows
        short = rows.depth - np.einsum("ni,ni->n", rows.direction, steps[rows.run])
        return np.maximum.reduceat(np.where(rows.wall, np.maximum(short, 0.0), 0.0), rows.starts)

    def _least_depth(self, steps):
        """Return for every constraint run the least ``g . u`` over its cut-face rows; infinite without such a row.

        ``steps`` [m] has one row per run, shape (R, 3).
        """
        rows = self._rows
        behind = np.einsum("ni,ni->n", rows.direction, steps[rows.run])
        return np.minimum.reduceat(np.where(rows.cut, behind, np.inf), rows.starts)

    def _steps(self):
        """Return for every constraint run the step ``u`` [m], shape (R, 3), and the depth [m] it reaches.

        The step solves up to three constraints with equality, each added where it is violated most, and is the
        shortest vector that does; it is then stretched until every cut face at the vertex has its depth and
        shortened to ``_STEP_CAP`` depths. A run without a step into the back of all its cut faces gets zero.
        """
        rows = self._rows
        direction, depth, eligible, starts, run = rows.direction, rows.depth, rows.eligible, rows.starts, rows.run
        steps = np.zeros((len(starts), 3))
        active = np.zeros((len(starts), 3), dtype=np.int64)
        open_runs = np.ones(len(starts), dtype=bool)
        for stage in range(3):
            short = depth - np.einsum("ni,ni->n", direction, steps[run]) - rows.tolerance
            violation = np.where(eligible, short, -np.inf)
            worst = _first_largest(violation, starts, run)
            open_runs &= violation[worst] > 0.0
            chosen = np.flatnonzero(open_runs)
            if len(chosen) == 0:
                break
            active[chosen, stage] = worst[chosen]
            g = direction[active[chosen, : stage + 1]]
            h = depth[active[chosen, : stage + 1]]
            if stage == 0:
                solved = np.ones(len(chosen), dtype=bool)
                solution = g[:, 0] * (h[:, 0] / np.einsum("ni,ni->n", g[:, 0], g[:, 0]))[:, None]
            elif stage == 1:
                aa, ab, bb = (np.einsum("ni,ni->n", g[:, i], g[:, j]) for i, j in ((0, 0), (0, 1), (1, 1)))
                determinant = aa * bb - ab * ab
                solved = determinant > _INDEPENDENT**2 * aa * bb
                safe = np.where(solved, determinant, 1.0)
                solution = ((bb * h[:, 0] - ab * h[:, 1]) / safe)[:, None] * g[:, 0]
                solution += ((aa * h[:, 1] - ab * h[:, 0]) / safe)[:, None] * g[:, 1]
            else:
                cross = np.stack([np.cross(g[:, (k + 1) % 3], g[:, (k + 2) % 3]) for k in range(3)], axis=1)
                determinant = np.einsum("ni,ni->n", g[:, 0], cross[:, 0])
                solved = np.abs(determinant) > _INDEPENDENT * np.prod(np.linalg.norm(g, axis=2), axis=1)
                solution = np.einsum("nk,nki->ni", h, cross) / np.where(solved, determinant, 1.0)[:, None]
            steps[chosen[solved]] = solution[solved]
            # A constraint that is nearly parallel to the active ones cannot be met with equality; stop there.
            open_runs[chosen[~solved]] = False
        least = self._least_depth(steps)
        inward = np.isfinite(least) & (least > 0.0)
        least = np.where(inward, least, 1.0)
        stretch = np.where(inward, np.maximum(1.0, self.proxy_depth / least), 0.0)
        length = np.linalg.norm(steps, axis=1) * stretch
        stretch *= np.minimum(1.0, _STEP_CAP * self.proxy_depth / np.maximum(length, np.finfo(float).tiny))
        steps *= stretch[:, None]
        return steps, np.where(inward, least * stretch, 0.0)

    def _candidates(self):
        """Index the fragments by the nodes of the cut-face vertices and the usable cut faces by fragment."""
        pool, tets = len(self._rest), self._tets
        support = self._key_nodes[self._on_cut]
        needed = np.zeros(pool, dtype=bool)
        needed[support[support >= 0]] = True
        fragment, corner = np.nonzero(needed[tets])
        node = tets[fragment, corner]
        order = np.argsort(node, kind="stable")
        self._node_offsets, self._node_fragments = _row_offsets(node[order], pool), fragment[order]
        walls = np.flatnonzero(self._cut_face & self._usable)
        order = np.argsort(self.face_fragments[walls], kind="stable")
        self._wall_offsets = _row_offsets(self.face_fragments[walls][order], len(tets))
        self._walls = walls[order]

    def _fragments_of(self, vertices):
        """Return the pairs (index into ``vertices``, fragment) of the fragments that hold a node of a binding.

        The pairs are distinct and ascending by index, then by fragment.
        """
        capacity = len(self._tets)
        support = self._key_nodes[vertices]
        row, slot = np.nonzero(support >= 0)
        row, fragment = _follow(row, support[row, slot], self._node_offsets, self._node_fragments)
        keys = _sorted_unique(row * capacity + fragment)
        row = keys // capacity
        return row, keys - row * capacity

    def _locate(self, vertices, steps, preferred=None):
        """Find how far the rays ``x + t u`` of vertices may go into the material of their own side.

        The candidates of a vertex are the fragments that hold a node of its binding. A point is inside the
        material of a fragment when its barycentric weights there are nonnegative and it lies behind the plane of
        every usable cut face of the fragment. The ray stays in such material without a gap for ``t`` in
        ``[0, T]``, measured up to ``T = _ROOM``, and the point taken is the one at ``t = min(1, T / _ROOM)``.

        Args:
            vertices: Surface vertices, shape (R,).
            steps: Steps ``u`` [m], shape (R, 3).
            preferred: Node rows, shape (R, 4), of the fragment to take when it holds the point, or None.

        Returns:
            ``t`` (R,), zero where no material was found, the node rows (R, 4) of the fragment that holds
            ``x + t u`` and the weights (R, 4) of that point there.
        """
        count = len(vertices)
        fraction = np.zeros(count)
        nodes = np.zeros((count, 4), dtype=np.int64)
        weights = np.zeros((count, 4))
        if count == 0:
            return fraction, nodes, weights
        tets = self._tets
        pair_row, pair_fragment = self._fragments_of(vertices)
        origin, step = self._true_rest[vertices][pair_row], steps[pair_row]
        start, rate = _tetrahedron_weights(self._rest[tets[pair_fragment]], origin, step)
        low, high = _interval(start, rate, _WEIGHT_SLACK)
        low, high = low.max(axis=1), high.min(axis=1)

        pair, wall = _follow(np.arange(len(pair_row)), pair_fragment, self._wall_offsets, self._walls)
        if len(pair):
            normal = self._unit[wall]
            above = np.einsum("ni,ni->n", origin[pair] - self._true_rest[self._faces[wall, 0]], normal)
            wall_low, wall_high = _interval(-above, -np.einsum("ni,ni->n", step[pair], normal), _PLANE_SLACK)
            starts, _run = _runs(pair)
            low[pair[starts]] = np.maximum(low[pair[starts]], np.maximum.reduceat(wall_low, starts))
            high[pair[starts]] = np.minimum(high[pair[starts]], np.minimum.reduceat(wall_high, starts))
        low = np.maximum(low, 0.0)
        high = np.minimum(high, _ROOM)

        inside = np.flatnonzero(low <= high)
        if len(inside):
            # Intervals of one ray in the order of their start: the ray is inside while they overlap.
            order = inside[np.argsort(pair_row[inside] + low[inside] / (2.0 * _ROOM), kind="stable")]
            starts, run = _runs(pair_row[order])
            lift = 2.0 * _ROOM * run
            reach = np.maximum.accumulate(high[order] + lift) - lift
            before = np.concatenate(([0.0], reach[:-1]))
            before[starts] = 0.0
            gap = np.where(low[order] > before + _FRACTION_SLACK, np.arange(len(order)), len(order))
            first_gap = np.minimum.reduceat(gap, starts)
            ends = np.append(starts[1:], len(order))
            closed = first_gap < ends
            thickness = np.where(closed, before[np.minimum(first_gap, len(order) - 1)], reach[ends - 1])
            # A ray that keeps _ROOM steps of material to rounding takes its whole step.
            whole = thickness >= _ROOM * (1.0 - _FRACTION_SLACK)
            fraction[pair_row[order[starts]]] = np.where(whole, 1.0, thickness / _ROOM)

        # The fragment that holds the point most centrally binds it.
        at = fraction[pair_row]
        holds = (at > 0.0) & (low <= at + _FRACTION_SLACK) & (at <= high + _FRACTION_SLACK)
        point = start + at[:, None] * rate
        score = np.where(holds, point.min(axis=1), -np.inf)
        if preferred is not None:
            score += np.where(holds & (tets[pair_fragment] == preferred[pair_row]).all(axis=1), 2.0, 0.0)
        starts, run = _runs(pair_row)
        best = _first_largest(score, starts, run)
        best = best[holds[best]]
        found = pair_row[best]
        fraction[np.setdiff1d(np.arange(count), found)] = 0.0
        nodes[found] = tets[pair_fragment[best]]
        clipped = np.maximum(point[best], 0.0)
        weights[found] = clipped / clipped.sum(axis=1, keepdims=True)
        return fraction, nodes, weights

    def _ancestors(self, previous, clone_sources):
        """Return for every vertex the vertex of ``previous`` with its binding, or -1.

        A node copied since ``previous`` stands for its source, so a vertex whose nodes were copied finds the
        vertex it was.
        """
        ancestor = np.arange(len(self._rest))
        if clone_sources is not None:
            clones = _host(clone_sources, len(clone_sources), np.int64)
            if clones.ndim != 2 or clones.shape[1] != 2:
                raise ValueError("The clone sources of a contact surface need a target and a source per row.")
            ancestor[clones[:, 0]] = clones[:, 1]
        nodes = np.where(self._key_nodes >= 0, ancestor[np.maximum(self._key_nodes, 0)], -1)
        nodes, weights = canonical_bindings(nodes, self._key_weights)
        ids, _representatives = weld_bindings(
            np.concatenate((previous._key_nodes, nodes)), np.concatenate((previous._key_weights, weights))
        )
        lookup = np.full(int(ids.max()) + 1, -1, dtype=np.int64)
        lookup[ids[: previous.vertex_count]] = np.arange(previous.vertex_count)
        return lookup[ids[previous.vertex_count :]]

    def _recess(self, previous, clone_sources):
        """Bind every vertex to its proxy: carried from ``previous`` where it still holds, else created."""
        count = self.vertex_count
        key_nodes, key_weights = self._key_nodes, self._key_weights
        self._proxy_nodes = np.where(key_nodes >= 0, key_nodes, key_nodes[:, 3:])
        self._proxy_weights = key_weights.copy()
        self.proxy_depths = np.zeros(count)
        self.carried = np.zeros(count, dtype=bool)
        # By how much [m] a proxy missed the rows of the walls near its vertex when it was created.
        self._wall_shortfalls = np.zeros(count)
        self._constraints()
        rows = self._rows
        if rows is None:
            self._proxy_rest = np.einsum("nk,nki->ni", self._proxy_weights, self._rest[self._proxy_nodes])
            return
        fresh = np.ones(len(rows.vertices), dtype=bool)
        if previous is not None:
            if not isinstance(previous, EmbeddedContactSurface) or len(previous._rest) != len(self._rest):
                raise ValueError("The previous contact surface must be an embedded contact surface of this pool.")
            origin = self._ancestors(previous, clone_sources)[rows.vertices]
            known = np.flatnonzero((origin >= 0) & (previous.proxy_depths[np.maximum(origin, 0)] > 0.0))
            old = origin[known]
            steps = np.zeros((len(rows.vertices), 3))
            steps[known] = previous._proxy_rest[old] - self._true_rest[rows.vertices[known]]
            # The old proxy must lie as deep behind the cut faces now at the vertex as when it was created, in
            # the plane of a cut whose two lips the vertex now carries, no nearer to the walls that now pass
            # the vertex than it was allowed then, and no further into the material of its side than a new
            # proxy would go.
            depth = self._least_depth(steps)[known]
            keeps = np.isfinite(depth) & (depth >= _CARRIED_DEPTH * previous.proxy_depths[old])
            off_plane = np.einsum("ni,ni->n", steps[known], self._slit_normal[rows.vertices[known]])
            keeps &= np.abs(off_plane) <= _PLANE_SLACK
            allowed = previous._wall_shortfalls[old] + _ACTIVE_TOLERANCE * self.proxy_depth
            keeps &= self._wall_shortfall(steps)[known] <= allowed
            known, old, depth = known[keeps], old[keeps], depth[keeps]
            located, nodes, weights = self._locate(rows.vertices[known], steps[known], previous._proxy_nodes[old])
            held = located == 1.0
            known, old, depth = known[held], old[held], depth[held]
            vertices = rows.vertices[known]
            same = (nodes[held] == previous._proxy_nodes[old]).all(axis=1)
            self._proxy_nodes[vertices] = nodes[held]
            self._proxy_weights[vertices] = np.where(same[:, None], previous._proxy_weights[old], weights[held])
            self.proxy_depths[vertices] = depth
            self._wall_shortfalls[vertices] = previous._wall_shortfalls[old]
            self.carried[vertices] = True
            fresh[known] = False

        steps, target = self._steps()
        create = np.flatnonzero(fresh & (target > 0.0))
        fraction, nodes, weights = self._locate(rows.vertices[create], steps[create])
        held = fraction > 0.0
        vertices = rows.vertices[create[held]]
        self._proxy_nodes[vertices] = nodes[held]
        self._proxy_weights[vertices] = weights[held]
        self.proxy_depths[vertices] = fraction[held] * target[create[held]]
        taken = np.zeros_like(steps)
        taken[create] = fraction[:, None] * steps[create]
        self._wall_shortfalls[vertices] = self._wall_shortfall(taken)[create[held]]
        self._proxy_rest = np.einsum("nk,nki->ni", self._proxy_weights, self._rest[self._proxy_nodes])

    def _rest_tangles(self, vt_lips, ee_lips):
        """Return for every vertex whether it takes part in a tangle of the proxy at rest, shape (S,).

        A tangle is an edge through a triangle that no filter excludes, by the test of :meth:`audit` with
        ``_REST_CROSSING_DISTANCE``, or a pair that no filter excludes whose proxies at rest are closer than
        ``_COINCIDING`` and that is not a lip pair: ``vt_lips`` and ``ee_lips`` hold the ascending keys of the
        pairs that touch on the published surface.
        """
        tangled = self._crossings(self.rest_positions, _REST_CROSSING_DISTANCE)[1].numpy().astype(bool)
        vt_close, ee_close = self._close_pairs(self.rest_positions, _COINCIDING)
        vt_close = vt_close[~_among(vt_close, vt_lips)]
        ee_close = ee_close[~_among(ee_close, ee_lips)]
        face_count, edge_count = len(self._faces), len(self._edges)
        tangled[vt_close // face_count] = True
        tangled[self._faces[vt_close % face_count]] = True
        tangled[self._edges[ee_close // edge_count]] = True
        tangled[self._edges[ee_close % edge_count]] = True
        return tangled

    def _shorten(self, vertices, factor):
        """Scale the steps of the proxies of ``vertices`` by ``factor`` and bind them again.

        A proxy for which :meth:`_locate` finds no material on the shorter step, and every proxy when ``factor``
        is zero, goes back to its vertex.
        """
        rows = self._rows
        dropped = vertices
        if factor > 0.0:
            steps = factor * (self._proxy_rest[vertices] - self._true_rest[vertices])
            fraction, nodes, weights = self._locate(vertices, steps)
            held = fraction > 0.0
            kept, dropped = vertices[held], vertices[~held]
            self._proxy_nodes[kept] = nodes[held]
            self._proxy_weights[kept] = weights[held]
            self.proxy_depths[kept] *= factor * fraction[held]
        key_nodes = self._key_nodes[dropped]
        self._proxy_nodes[dropped] = np.where(key_nodes >= 0, key_nodes, key_nodes[:, 3:])
        self._proxy_weights[dropped] = self._key_weights[dropped]
        self.proxy_depths[dropped] = 0.0
        self.carried[vertices] = False
        self.shortened[vertices] = True
        proxy_rest = np.einsum("nk,nki->ni", self._proxy_weights[vertices], self._rest[self._proxy_nodes[vertices]])
        self._proxy_rest[vertices] = proxy_rest
        run = np.searchsorted(rows.vertices, vertices)
        taken = np.zeros((len(rows.vertices), 3))
        taken[run] = proxy_rest - self._true_rest[vertices]
        self._wall_shortfalls[vertices] = self._wall_shortfall(taken)[run]

    def _untangle(self, vt_lips, ee_lips):
        """Shorten the steps of the proxies until the recess tangles nothing at rest.

        The proxies that take part in a tangle, see :meth:`_rest_tangles`, get half their step, up to
        ``_UNTANGLE_ROUNDS`` times; after that they go back to their vertices, a round at a time, until no proxy
        that left its vertex takes part in a tangle. Every round puts at least one proxy back or ends the loop.
        """
        self.shortened = np.zeros(self.vertex_count, dtype=bool)
        if self._rows is None:
            return
        halvings = 0
        while True:
            moved = self.proxy_depths > 0.0
            tangled = np.flatnonzero(self._rest_tangles(vt_lips, ee_lips) & moved)
            if len(tangled) == 0:
                return
            self._shorten(tangled, 0.5 if halvings < _UNTANGLE_ROUNDS else 0.0)
            halvings += 1
            self.rest_positions.assign(self._proxy_rest)
            self.proxy_nodes.assign(self._proxy_nodes)
            self.proxy_weights.assign(self._proxy_weights)

    def _classify(self):
        """Set the class of every vertex from the depth of its proxy and count the proxy triangles turned over."""
        reached = self.proxy_depths >= (1.0 - _ACTIVE_TOLERANCE) * self.proxy_depth
        recessed = (self.proxy_depths > 0.0) & ~self._front
        classes = np.where(self._front, VERTEX_FRONT, np.where(self._on_cut, VERTEX_UNRECESSED, VERTEX_EXTERIOR))
        classes[recessed & reached] = VERTEX_RECESSED
        classes[recessed & ~reached] = VERTEX_SHALLOW
        self.vertex_classes = classes.astype(np.int8)
        proxy = self._proxy_rest[self._faces]
        proxy_normals = np.cross(proxy[:, 1] - proxy[:, 0], proxy[:, 2] - proxy[:, 0])
        self.flipped_faces = int((self._usable & (np.einsum("ni,ni->n", proxy_normals, self._unit) < 0.0)).sum())

    def _material_links(self, fractions, face_hops, node_hops):
        """Return the hops, shape (K, 2), that run through the material of clipped fragments.

        A node of a clipped fragment is in its material when its rest position lies behind the plane of every
        usable cut face of the fragment. Two such nodes are joined by an edge that the cut left whole, and a
        surface vertex of the fragment that is bound to several nodes is joined to those of them in the material:
        it lies on the part of a tetrahedron edge or face that ends there. A clipped fragment without a usable
        cut face joins its four nodes. Where it is the piece of a tetrahedron beyond the end of a cut, all pieces
        of that tetrahedron keep the four nodes and the cut cannot open inside it.
        """
        clipped = np.flatnonzero(fractions < 1.0)
        if self._rows is None or len(clipped) == 0:
            return np.empty((0, 2), dtype=np.int64)
        tets, faces = self._tets, self._faces
        inside = np.ones((len(clipped), 4), dtype=bool)
        row, wall = _follow(np.arange(len(clipped)), clipped, self._wall_offsets, self._walls)
        if len(row):
            offsets = self._rest[tets[clipped[row]]] - self._true_rest[faces[wall, 0]][:, None]
            above = np.einsum("nki,ni->nk", offsets, self._unit[wall])
            starts, _run = _runs(row)
            inside[row[starts]] = np.maximum.reduceat(above, starts) <= _PLANE_SLACK
        whole = inside[:, _TET_EDGES].all(axis=2)
        links = [node_hops[tets[clipped][:, _TET_EDGES][whole]]]
        local = np.full(len(tets), -1, dtype=np.int64)
        local[clipped] = np.arange(len(clipped))
        owned = np.flatnonzero(local[self.face_fragments] >= 0)
        fragment = local[self.face_fragments[owned]]
        for corner in range(3):
            vertex = faces[owned, corner]
            for slot in range(4):
                node = self._key_nodes[vertex, slot]
                held = (self._key_nodes[vertex, 2] >= 0) & (node >= 0)
                held &= ((tets[clipped[fragment]] == node[:, None]) & inside[fragment]).any(axis=1)
                links.append(np.stack((face_hops[owned[held], corner], node_hops[node[held]]), axis=1))
        return np.concatenate(links)

    def _ring_filter(self, fractions):
        """Return the keys of the pairs excluded by identity and by rings.

        A key is ``v F + f`` for the vertex v and the triangle f, or ``i E + j`` for the edges i < j; both arrays
        are ascending.
        """
        count, faces, edges = self.vertex_count, self._faces, self._edges
        face_count, edge_count = len(faces), len(edges)
        front = self._front
        # Hop ids: a surface vertex, a second id for the far side of every crack-front vertex, then the nodes.
        sides = int(front.sum())
        far = np.full(count, -1, dtype=np.int64)
        far[front] = count + np.arange(sides)
        hops = count + sides + len(self._rest)
        face_hops = faces.copy()
        centre = self._true_rest[faces].mean(axis=1)
        for corner in range(3):
            vertex = faces[:, corner]
            at_front = np.flatnonzero(front[vertex])
            normal = self._slit_normal[vertex[at_front]]
            turned = np.einsum("ni,ni->n", self._unit[at_front], normal)
            lip = self._slit_corner[at_front, corner]
            beyond = np.einsum("ni,ni->n", centre[at_front] - self._true_rest[vertex[at_front]], normal)
            # The material of a lip of the cut lies behind it, whatever the angle its rest plane makes with the
            # largest lip at the vertex (a cut made in a deformed state is kinked at rest); another triangle
            # belongs to the side it lies on.
            minus = np.where(lip, turned > 0.0, beyond < 0.0)
            face_hops[at_front[minus], corner] = far[vertex[at_front[minus]]]

        # Surface vertices bound to one node stand for that node in the hops along tetrahedron edges.
        single = np.flatnonzero((self._key_nodes[:, 2] < 0) & ~front)
        node_hops = count + sides + np.arange(len(self._rest))
        node_hops[self._key_nodes[single, 3]] = single
        whole = self._tets[fractions >= 1.0]
        links = np.concatenate(
            (
                node_hops[whole[:, _TET_EDGES].reshape(-1, 2)],
                face_hops[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2),
                self._material_links(fractions, face_hops, node_hops),
            )
        )
        # Only a hop that ends on the surface counts in the last ring, and with two rings it starts there too.
        surface_hops = count + sides
        if self.filter_rings > 2:
            sources = np.concatenate((links[:, 0], links[:, 1]))
            targets = np.concatenate((links[:, 1], links[:, 0]))
            everywhere = _relation(sources, targets, hops, hops)
            landing = targets < surface_hops
            to_surface = _relation(sources[landing], targets[landing], hops, hops)
        else:
            links = links[(links < surface_hops).all(axis=1)]
            to_surface = _relation(
                np.concatenate((links[:, 0], links[:, 1])), np.concatenate((links[:, 1], links[:, 0])), hops, hops
            )

        def near(rows, ids):
            """Return (row, hop id) for every hop id within ``filter_rings - 1`` hops of a row's own."""
            for ring in range(self.filter_rings - 1):
                offsets, targets = to_surface if ring == self.filter_rings - 2 else everywhere
                more_rows, more = _follow(rows, ids, offsets, targets)
                keys = _sorted_unique(np.concatenate((rows, more_rows)) * hops + np.concatenate((ids, more)))
                rows = keys // hops
                ids = keys - rows * hops
            return rows, ids

        # Vertex-triangle pairs: the triangles that hold a hop id near the vertex.
        hop_faces = _relation(face_hops.ravel(), np.repeat(np.arange(face_count), 3), face_count, hops)
        rows = np.concatenate((np.arange(count), np.flatnonzero(front)))
        rows, ids = near(rows, np.concatenate((np.arange(count), far[front])))
        vt_rows, vt_faces = _follow(rows, ids, *hop_faces)
        vt_keys = _sorted_unique(vt_rows * face_count + vt_faces)

        # Edge-edge pairs: the edges that hold a hop id near one of the edge. An edge at a crack-front vertex has
        # the hop ids of the triangles it bounds.
        ends = face_hops[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
        side = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
        edge = np.searchsorted(self._edge_keys, side.min(axis=1) * count + side.max(axis=1))
        edge_hops = _sorted_unique(np.concatenate((edge, edge)) * hops + np.concatenate((ends[:, 0], ends[:, 1])))
        rows = edge_hops // hops
        ids = edge_hops - rows * hops
        hop_edges = _relation(ids, rows, edge_count, hops)
        rows, ids = near(rows, ids)
        ee_rows, ee_edges = _follow(rows, ids, *hop_edges)
        above = ee_edges > ee_rows
        ee_keys = ee_rows[above] * edge_count + ee_edges[above]
        # Edges of the two sides of a crack-front vertex share that vertex without sharing a hop id.
        at_front = np.flatnonzero(front[edges].any(axis=1))
        if len(at_front):
            ends = edges[at_front]
            vertex = np.concatenate((ends[:, 0], ends[:, 1]))
            both = np.concatenate((at_front, at_front))
            keep = front[vertex]
            vertex_edges = _relation(vertex[keep], both[keep], edge_count, count)
            first, second = _follow(both[keep], vertex[keep], *vertex_edges)
            above = second > first
            ee_keys = np.concatenate((ee_keys, first[above] * edge_count + second[above]))
        return vt_keys, _sorted_unique(ee_keys)

    def _filter_rows(self, vt_keys, ee_keys):
        """Return ascending pair keys as compressed filter rows on the device.

        The result holds the vertex-triangle offsets and entries, then the edge-edge offsets and entries.
        """
        face_count, edge_count = len(self._faces), len(self._edges)
        vt_offsets = np.searchsorted(vt_keys, np.arange(self.vertex_count + 1) * face_count)
        vt_rows = np.repeat(np.arange(self.vertex_count), np.diff(vt_offsets))
        ee_offsets = np.searchsorted(ee_keys, np.arange(edge_count + 1) * edge_count)
        ee_rows = np.repeat(np.arange(edge_count), np.diff(ee_offsets))
        return (
            wp.array(vt_offsets, dtype=wp.int32, device=self.device),
            wp.array(vt_keys - vt_rows * face_count, dtype=wp.int32, device=self.device),
            wp.array(ee_offsets, dtype=wp.int32, device=self.device),
            wp.array(ee_keys - ee_rows * edge_count, dtype=wp.int32, device=self.device),
        )

    def _set_filters(self, vt_keys, ee_keys):
        """Store ascending pair keys as the compressed filter rows on the device."""
        self.vt_filter_offsets, self.vt_filter, self.ee_filter_offsets, self.ee_filter = self._filter_rows(
            vt_keys, ee_keys
        )

    def _filter_keys(self):
        """Return the ascending keys of the pairs that the filters exclude, vertex-triangle and edge-edge."""
        vt_offsets, ee_offsets = self.vt_filter_offsets.numpy(), self.ee_filter_offsets.numpy()
        vt_rows = np.repeat(np.arange(self.vertex_count, dtype=np.int64), np.diff(vt_offsets))
        ee_rows = np.repeat(np.arange(len(self._edges), dtype=np.int64), np.diff(ee_offsets))
        return (
            vt_rows * len(self._faces) + self.vt_filter.numpy(),
            ee_rows * len(self._edges) + self.ee_filter.numpy(),
        )

    def _detector(self, positions, radius, filters=None):
        """Return a detector that holds every unfiltered pair closer than ``radius`` [m] at ``positions`` (S,).

        ``filters`` are the rows of :meth:`_filter_rows` to use in place of the filters of the surface. The
        detector serves this one detection, so its hierarchies are built by "lbvh", the fastest to build; the
        recorded rows do not depend on the constructor.
        """
        capacity = _ROW_CAPACITY
        if filters is None:
            filters = (self.vt_filter_offsets, self.vt_filter, self.ee_filter_offsets, self.ee_filter)
        surface = types.SimpleNamespace(
            vertex_count=self.vertex_count,
            rest_positions=positions,
            faces=self.faces,
            edges=self.edges,
            vertices=self.vertices,
            vt_filter_offsets=filters[0],
            vt_filter=filters[1],
            ee_filter_offsets=filters[2],
            ee_filter=filters[3],
        )
        while True:
            detector = SurfaceContactDetector(
                surface, radius, vt_capacity=capacity, ee_capacity=capacity, bvh_constructor="lbvh"
            )
            detector.detect(positions)
            if not detector.overflow.numpy().any():
                return detector
            capacity *= 2

    def _close_pairs(self, positions, radius, filters=None):
        """Return the keys of the unfiltered pairs closer than ``radius`` [m] at ``positions`` (S,), ascending.

        ``filters`` are the rows of :meth:`_filter_rows` to use in place of the filters of the surface.
        """
        detector = self._detector(positions, radius, filters)
        vt_rows, vt_faces = _recorded_pairs(detector.vt_pairs, detector.vt_count)
        ee_rows, ee_edges = _recorded_pairs(detector.ee_pairs, detector.ee_count)
        return vt_rows * len(self._faces) + vt_faces, ee_rows * len(self._edges) + ee_edges

    def _crossings(self, x, distance):
        """Find the edges that pass through triangles at the proxy positions ``x`` [m], shape (S,).

        ``distance`` [m] is what the ends of an edge keep from the plane of the triangle and the crossing point
        from its sides. Returns two device arrays: the counts (2,) of the crossings that no filter excludes and
        of the others, and an array (S,) that is one at the two ends and the three corners of every crossing of
        the first kind.
        """
        on = {"device": self.device}
        lower = wp.zeros(self.faces.shape[0], dtype=wp.vec3, **on)
        upper = wp.zeros(self.faces.shape[0], dtype=wp.vec3, **on)
        corners = x.numpy()[self._faces]
        lower.assign(corners.min(axis=1))
        upper.assign(corners.max(axis=1))
        bvh = wp.Bvh(lower, upper)
        counts = wp.zeros(2, dtype=wp.int32, **on)
        crossed = wp.zeros(self.vertex_count, dtype=wp.int32, **on)
        wp.launch(
            _audit_crossings,
            self.edges.shape[0],
            [
                x,
                self.faces,
                self.edges,
                self.vt_filter_offsets,
                self.vt_filter,
                bvh.id,
                wp.float64(distance),
            ],
            [counts, crossed],
            **on,
        )
        return counts, crossed

    def _filtered_lip_pairs(self):
        """Return the numbers (vertex-triangle, edge-edge) of the lip pairs that the filters exclude.

        The lip pairs are found by a detection on the published surface at rest that excludes only the pairs
        with a common vertex, and compared with the filter rows.
        """
        count, faces, edges = self.vertex_count, self._faces, self._edges
        face_count, edge_count = len(faces), len(edges)
        vt_incident = _sorted_unique(faces.ravel() * face_count + np.repeat(np.arange(face_count), 3))
        of_edge = np.repeat(np.arange(edge_count), 2)
        first, second = _follow(of_edge, edges.ravel(), *_relation(edges.ravel(), of_edge, edge_count, count))
        above = second > first
        ee_incident = _sorted_unique(first[above] * edge_count + second[above])
        incident = self._filter_rows(vt_incident, ee_incident)
        vt_touching, ee_touching = self._close_pairs(self.surface_rest_positions, _TOUCHING, incident)
        vt_lips = vt_touching[~self._same_material_vt(vt_touching)]
        ee_lips = ee_touching[~self._same_material_ee(ee_touching)]
        vt_keys, ee_keys = self._filter_keys()
        return int(_among(vt_lips, vt_keys).sum()), int(_among(ee_lips, ee_keys).sum())

    def _same_material_vt(self, keys):
        """Return whether the vertex of each vertex-triangle key is a material point of the triangle."""
        vertex, face = keys // len(self._faces), keys % len(self._faces)
        members = np.concatenate((vertex[:, None], self._faces[face]), axis=1)
        nodes, weights = self._key_nodes[members], self._key_weights[members]
        # Only a vertex whose nodes all occur at the corners can be a point of the triangle.
        occurs = (nodes[:, 0, :, None] == nodes[:, 1:].reshape(-1, 1, 12)).any(axis=2) | (nodes[:, 0] < 0)
        result = occurs.all(axis=1)
        result[result] = same_material_vt(nodes[result], weights[result])
        return result

    def _same_material_ee(self, keys):
        """Return whether the two edges of each edge-edge key share a material point."""
        first, second = keys // len(self._edges), keys % len(self._edges)
        members = np.concatenate((self._edges[first], self._edges[second]), axis=1)
        nodes, weights = self._key_nodes[members], self._key_weights[members]
        ours, theirs = nodes[:, :2].reshape(-1, 8, 1), nodes[:, 2:].reshape(-1, 1, 8)
        result = ((ours == theirs) & (ours >= 0)).any(axis=(1, 2))
        result[result] = same_material_ee(nodes[result], weights[result])
        return result

    def embed(self, q: wp.array[wp.vec3], x: wp.array[wp.vec3]) -> None:
        """Write the proxy positions ``x`` [m], shape (S,), for the node positions ``q`` [m], shape (P,).

        One launch that allocates nothing, so it may be recorded in a CUDA graph.
        """
        if x.shape != (self.vertex_count,) or q.shape != (len(self._rest),):
            raise ValueError("Embedding needs one position per pool row and writes one per surface vertex.")
        wp.launch(_embed, self.vertex_count, [q, self.proxy_nodes, self.proxy_weights], [x], device=self.device)

    def audit(self, q: wp.array[wp.vec3], *, radius: float) -> SurfaceAudit:
        """Measure the contact proxy at the node positions ``q`` [m], shape (P,).

        Pairs are the unfiltered pairs closer than ``radius`` [m]. Edge-triangle crossings are tested between
        every edge and every triangle that share no vertex, in float64 on the FP32 proxy positions: the ends of
        the edge lie further than 5e-7 m from the plane of the triangle on opposite sides, and the edge meets
        the plane inside the triangle, further than 5e-7 m from its three sides. An edge that meets a triangle
        on a side or at a corner is therefore no crossing, whatever the rounding of the positions; the pair of
        that edge and that side shows in ``distance`` unless a filter excludes it. A crossing counts as a
        neighbour crossing when the vertex-triangle filter excludes an end of the edge against the triangle.

        A vertex is enclosed when the winding number of the triangles that do not contain it exceeds one, by
        1e-6; a vertex on a surface that does not cross itself sees them under less than the full solid angle.
        A triangle whose plane passes within 1e-6 m of the vertex is left out: its solid angle is zero or, for a
        vertex on a side of a triangle it is no corner of, undetermined. A ``VERTEX_FRONT`` vertex lies inside
        the body in the plane of the closed part of its cut, where the number is one; it is enclosed above 1.5.
        The winding number is exact for a closed surface, which the proxy surface is up to the slits it leaves
        where a vertex lies on the side of a triangle it is no corner of. It costs one solid angle per vertex
        and triangle.

        The audit allocates and reads back; it is a measurement, not a part of a step.
        """
        if not math.isfinite(radius) or radius <= 0.0:
            raise ValueError("The radius of an audit must be finite and positive.")
        on = {"device": self.device}
        x = wp.zeros(self.vertex_count, dtype=wp.vec3, **on)
        self.embed(q, x)
        published = wp.zeros(self.vertex_count, dtype=wp.vec3, **on)
        wp.launch(_embed, self.vertex_count, [q, self.surface_nodes, self.surface_weights], [published], **on)
        detector = self._detector(x, radius)
        counts = wp.zeros(9, dtype=wp.int32, **on)
        distances = wp.array([np.inf, np.inf], dtype=float, **on)
        wp.launch(
            _audit_pairs,
            self.vertex_count + self.edges.shape[0],
            [
                x,
                published,
                self.surface_rest_positions,
                self.faces,
                self.edges,
                detector.vt_pairs,
                detector.vt_count,
                detector.ee_pairs,
                detector.ee_count,
                _TOUCHING,
            ],
            [counts, distances],
            **on,
        )
        crossings = self._crossings(x, _CROSSING_DISTANCE)[0].numpy()
        winding = wp.zeros(self.vertex_count, dtype=wp.float64, **on)
        wp.launch(_audit_winding, self.vertex_count, [x, self.faces, wp.float64(_TOUCHING)], [winding], **on)
        enclosed = winding.numpy() > np.where(self._front, _FRONT_WINDING, 1.0 + _WINDING_MARGIN)
        counts, distances = counts.numpy(), distances.numpy()
        if self._lip_pairs_filtered is None:
            self._lip_pairs_filtered = self._filtered_lip_pairs()
        return SurfaceAudit(
            crossings=int(crossings[0]),
            neighbour_crossings=int(crossings[1]),
            enclosed_vertices=int(enclosed.sum()),
            distance=float(distances[0]),
            vt_pairs=int(counts[0]),
            ee_pairs=int(counts[4]),
            vt_unseparated=int(counts[1]),
            ee_unseparated=int(counts[5]),
            lip_distance=float(distances[1]),
            lip_vt_pairs=int(counts[2]),
            lip_ee_pairs=int(counts[6]),
            lip_vt_unseparated=int(counts[3]),
            lip_ee_unseparated=int(counts[7]),
            lip_vt_behind=int(counts[8]),
            lip_vt_filtered=self._lip_pairs_filtered[0],
            lip_ee_filtered=self._lip_pairs_filtered[1],
        )
