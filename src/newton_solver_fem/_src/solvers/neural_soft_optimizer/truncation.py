# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from Newton (https://github.com/newton-physics/newton) by way of NeDO (https://github.com/zhojyu/nedo).
"""Divide and Truncate: shortens proposed vertex updates so that listed surface pairs and tetrahedra stay separated."""

import itertools
import math

import numpy as np
import warp as wp

from .detection import pair_threads
from .separators import (
    MIN_PLANE_SHARE,
    ee_division_plane,
    pair_separation_eps,
    plane_truncation_t,
    vt_division_plane,
)

_FP32_EPS = wp.constant(1.1920929e-7)

# Terms that one thread adds at each level of the mean displacement.
_MEAN_FAN_IN = 10

# A vertex whose travel reaches this fraction of the travel radius asks for a new detection.
_REFRESH_FRACTION = 1.0 - 1.0e-6

# Early-out of the tetrahedron rule: the seven planes of a tetrahedron are left out when
#     2 m < c (D - k eps - K L (eps + ulp(L)) / D),
# with m the largest |r| of its four vertices, D the smallest of its four heights 3 V / A_i and of the three
# distances 6 V / |e x e'| between the lines of opposite edges, L its longest edge and eps its separation distance.
#
# Exact arithmetic. Let g be the certified gap of one pair and lo = MIN_PLANE_SHARE. The plane leaves a side the
# room share * g - eps, where share is that side's part a / (a+ + a-) of the two approaches, limited to
# [lo, 1 - lo], and plane_truncation_t returns 1 unless a vertex approaches by more than its room. Approaches obey
# a <= m and a+ + a- <= 2 m. If 2 m <= c (g - k eps) with c <= 1 and c k >= 1 / lo, then g >= eps / lo, so lo is
# not raised to eps / g, and
#     share not limited:    room - a  = share (g - a+ - a-) - eps  >= lo (g - 2 m) - eps,
#     share raised to lo:   room - a  > lo g - eps - lo (a+ + a-)  >= lo (g - 2 m) - eps,
#     share cut to 1 - lo:  room - a >= (1 - lo) g - eps - m       >= (1 / 2 - lo) g,
# where lo (g - 2 m) - eps >= lo (1 - c) g + (lo c k - 1) eps >= 0. No vertex of the pair is truncated. Every g is
# at least D, because the closest-point axis certifies the distance of two primitives, which is no smaller than
# the distance of the plane or lines they lie in. So in exact arithmetic the rule above with K = 0 leaves out only
# planes that truncate nothing, and c = 1, k = 1 / lo = 20 would do.
#
# FP32. c = 0.9 and k = 1.6 / lo = 32 keep 0.005 g + 0.44 eps of the binding inequality in hand. Placing and
# evaluating a plane costs at most about 2^-20 L (projections of vectors up to L) plus eps / 4 (the stored plane
# point), and the K term keeps D above 1.9e-3 L, so that reserve is ten times the rounding. The K term itself
# covers what rounding takes from g and adds to D: the rounded closest points tilt the axis, which costs the
# certified gap the tilt times L, and the cancellation in V overestimates D by up to 3 ulp(L) L / D. Over 2.4
# million flattened and stretched tetrahedra at offsets of 0, 1 and 10 m the largest loss of g was
# 4 L (eps + ulp(L)) / D, and over 13.5 million the fractions with and without the early-out differed for K = 0
# (1519 tetrahedra) and never for K >= 1. K = 32 is therefore a measured bound with a margin, not a proof.
#
# Independently of the planes, a tetrahedron that is left out cannot invert: its vertices move less than D / 2
# each, so no vertex reaches its opposite face and no edge its opposite edge, and four points become coplanar
# only by one of those seven contacts.
_SKIP_FRACTION = wp.constant(0.9)
_SKIP_EPS = wp.constant(1.6 / MIN_PLANE_SHARE)
_SKIP_ROUNDING = wp.constant(32.0)


@wp.kernel(enable_backward=False)
def _sum_blocks(
    current: wp.array[wp.vec3],
    proposed: wp.array[wp.vec3],
    block_size: int,
    sums: wp.array[wp.vec3d],
):
    block = wp.tid()
    first = block * block_size
    last = wp.min(first + block_size, current.shape[0])
    total = wp.vec3d(wp.float64(0.0))
    for i in range(first, last):
        total += wp.vec3d(proposed[i] - current[i])
    sums[block] = total


@wp.kernel(enable_backward=False)
def _sum_sums(sums: wp.array[wp.vec3d], block_size: int, out: wp.array[wp.vec3d]):
    block = wp.tid()
    first = block * block_size
    last = wp.min(first + block_size, sums.shape[0])
    total = wp.vec3d(wp.float64(0.0))
    for i in range(first, last):
        total += sums[i]
    out[block] = total


@wp.kernel(enable_backward=False)
def _mean_displacement(sums: wp.array[wp.vec3d], vertex_count: int, mean: wp.array[wp.vec3]):
    total = wp.vec3d(wp.float64(0.0))
    for block in range(sums.shape[0]):
        total += sums[block]
    mean[0] = wp.vec3(total / wp.float64(vertex_count))


@wp.kernel(enable_backward=False)
def _relative_displacement(
    current: wp.array[wp.vec3],
    proposed: wp.array[wp.vec3],
    fixed: wp.array[wp.int32],
    mean: wp.array[wp.vec3],
    relative: wp.array[wp.vec3],
    fraction: wp.array[float],
):
    i = wp.tid()
    r = wp.vec3(0.0)
    if fixed[i] == 0:
        r = proposed[i] - current[i] - mean[0]
    relative[i] = r
    fraction[i] = 1.0


@wp.func
def _limit(
    vertex: int,
    x: wp.vec3,
    r: wp.vec3,
    normal: wp.vec3,
    point: wp.vec3,
    eps: float,
    gamma: float,
    fraction: wp.array[float],
):
    t = plane_truncation_t(x, r, normal, point, gamma, eps)
    if t < 1.0:
        wp.atomic_min(fraction, vertex, t)


@wp.func
def _divide_vertex_triangle(
    v: int,
    xv: wp.vec3,
    rv: wp.vec3,
    a: int,
    xa: wp.vec3,
    ra: wp.vec3,
    b: int,
    xb: wp.vec3,
    rb: wp.vec3,
    c: int,
    xc: wp.vec3,
    rc: wp.vec3,
    gamma: float,
    fraction: wp.array[float],
):
    valid, normal, point, eps = vt_division_plane(xv, rv, xa, ra, xb, rb, xc, rc)
    if valid:
        _limit(v, xv, rv, normal, point, eps, gamma, fraction)
        _limit(a, xa, ra, -normal, point, eps, gamma, fraction)
        _limit(b, xb, rb, -normal, point, eps, gamma, fraction)
        _limit(c, xc, rc, -normal, point, eps, gamma, fraction)


@wp.func
def _divide_edge_edge(
    a0: int,
    xa0: wp.vec3,
    ra0: wp.vec3,
    a1: int,
    xa1: wp.vec3,
    ra1: wp.vec3,
    b0: int,
    xb0: wp.vec3,
    rb0: wp.vec3,
    b1: int,
    xb1: wp.vec3,
    rb1: wp.vec3,
    gamma: float,
    fraction: wp.array[float],
):
    valid, normal, point, eps = ee_division_plane(xa0, ra0, xa1, ra1, xb0, rb0, xb1, rb1)
    if valid:
        _limit(a0, xa0, ra0, normal, point, eps, gamma, fraction)
        _limit(a1, xa1, ra1, normal, point, eps, gamma, fraction)
        _limit(b0, xb0, rb0, -normal, point, eps, gamma, fraction)
        _limit(b1, xb1, rb1, -normal, point, eps, gamma, fraction)


@wp.func
def _truncate_vertex_triangle(
    v: int,
    face: wp.vec3i,
    current: wp.array[wp.vec3],
    relative: wp.array[wp.vec3],
    gamma: float,
    fraction: wp.array[float],
):
    a, b, c = face[0], face[1], face[2]
    xv, xa, xb, xc = current[v], current[a], current[b], current[c]
    rv, ra, rb, rc = relative[v], relative[a], relative[b], relative[c]
    _divide_vertex_triangle(v, xv, rv, a, xa, ra, b, xb, rb, c, xc, rc, gamma, fraction)


@wp.func
def _truncate_edge_edge(
    first: wp.vec2i,
    second: wp.vec2i,
    current: wp.array[wp.vec3],
    relative: wp.array[wp.vec3],
    gamma: float,
    fraction: wp.array[float],
):
    a0, a1, b0, b1 = first[0], first[1], second[0], second[1]
    xa0, xa1, xb0, xb1 = current[a0], current[a1], current[b0], current[b1]
    ra0, ra1, rb0, rb1 = relative[a0], relative[a1], relative[b0], relative[b1]
    _divide_edge_edge(a0, xa0, ra0, a1, xa1, ra1, b0, xb0, rb0, b1, xb1, rb1, gamma, fraction)


@wp.kernel(enable_backward=False)
def _truncate_pairs(
    current: wp.array[wp.vec3],
    relative: wp.array[wp.vec3],
    vertices: wp.array[wp.int32],
    faces: wp.array[wp.vec3i],
    edges: wp.array[wp.vec2i],
    vt_pairs: wp.array2d[wp.int32],
    vt_count: wp.array[wp.int32],
    ee_pairs: wp.array2d[wp.int32],
    ee_count: wp.array[wp.int32],
    pairs: wp.array[wp.vec2i],
    pair_count: wp.array[wp.int32],
    threads: int,
    gamma: float,
    fraction: wp.array[float],
):
    # The launch has ``threads`` threads, see detection.pair_threads. Thread k takes the entries k, k + threads,
    # ... of the pair list: one pair at most on CUDA while the list holds no more pairs than the launch has
    # threads, and the whole list in the single thread of the CPU. Every fraction is a minimum over the planes
    # of its vertex, which no order of the pairs changes.
    thread = wp.tid()
    listed = pair_count[0]
    if listed <= pairs.shape[0]:
        for slot in range(thread, listed, threads):
            pair = pairs[slot]
            if pair[0] >= 0:
                _truncate_vertex_triangle(pair[0], faces[pair[1]], current, relative, gamma, fraction)
            else:
                _truncate_edge_edge(edges[-1 - pair[0]], edges[pair[1]], current, relative, gamma, fraction)
        return

    # The list is incomplete, or the detector keeps none: the rows hold every pair. Thread k takes the rows
    # k, k + threads, ..., the vertex rows before the edge rows.
    vertex_rows = vertices.shape[0]
    for row in range(thread, vertex_rows + edges.shape[0], threads):
        if row < vertex_rows:
            v = vertices[row]
            for k in range(wp.min(vt_count[row], vt_pairs.shape[1])):
                _truncate_vertex_triangle(v, faces[vt_pairs[row, k]], current, relative, gamma, fraction)
        else:
            edge = row - vertex_rows
            for k in range(wp.min(ee_count[edge], ee_pairs.shape[1])):
                _truncate_edge_edge(edges[edge], edges[ee_pairs[edge, k]], current, relative, gamma, fraction)


@wp.kernel(enable_backward=False)
def _truncate_tetrahedra(
    current: wp.array[wp.vec3],
    relative: wp.array[wp.vec3],
    tets: wp.array2d[wp.int32],
    gamma: float,
    early_out: int,
    fraction: wp.array[float],
):
    tet = wp.tid()
    i0, i1, i2, i3 = tets[tet, 0], tets[tet, 1], tets[tet, 2], tets[tet, 3]
    x0, x1, x2, x3 = current[i0], current[i1], current[i2], current[i3]
    r0, r1, r2, r3 = relative[i0], relative[i1], relative[i2], relative[i3]

    if early_out != 0:
        e01, e02, e03 = x1 - x0, x2 - x0, x3 - x0
        e12, e13, e23 = x2 - x1, x3 - x1, x3 - x2
        volume6 = wp.dot(e01, wp.cross(e02, e03))
        if volume6 > 0.0:
            # 3 V / A_i = 6 V / |n_i| with the face normals n_i, and 6 V / |e x e'| for the opposite edges.
            widest = wp.max(wp.length_sq(wp.cross(e12, e13)), wp.length_sq(wp.cross(e02, e03)))
            widest = wp.max(widest, wp.length_sq(wp.cross(e01, e03)))
            widest = wp.max(widest, wp.length_sq(wp.cross(e01, e02)))
            widest = wp.max(widest, wp.length_sq(wp.cross(e01, e23)))
            widest = wp.max(widest, wp.length_sq(wp.cross(e02, e13)))
            widest = wp.max(widest, wp.length_sq(wp.cross(e03, e12)))
            distance = volume6 / wp.sqrt(widest)
            longest = wp.max(wp.length_sq(e01), wp.length_sq(e02))
            longest = wp.max(longest, wp.length_sq(e03))
            longest = wp.max(longest, wp.length_sq(e12))
            longest = wp.max(longest, wp.length_sq(e13))
            longest = wp.sqrt(wp.max(longest, wp.length_sq(e23)))
            eps = pair_separation_eps(x0, x1, x2, x3)
            lost = _SKIP_EPS * eps + _SKIP_ROUNDING * longest * (eps + _FP32_EPS * longest) / distance
            reach = wp.max(wp.length_sq(r0), wp.length_sq(r1))
            reach = wp.max(reach, wp.max(wp.length_sq(r2), wp.length_sq(r3)))
            if 2.0 * wp.sqrt(reach) < _SKIP_FRACTION * (distance - lost):
                return

    # Four coplanar points have one inside the triangle of the others or two crossing segments (Radon), so the
    # four vertex-face pairs alone let a tetrahedron invert through its opposite edges.
    _divide_vertex_triangle(i0, x0, r0, i1, x1, r1, i2, x2, r2, i3, x3, r3, gamma, fraction)
    _divide_vertex_triangle(i1, x1, r1, i0, x0, r0, i2, x2, r2, i3, x3, r3, gamma, fraction)
    _divide_vertex_triangle(i2, x2, r2, i0, x0, r0, i1, x1, r1, i3, x3, r3, gamma, fraction)
    _divide_vertex_triangle(i3, x3, r3, i0, x0, r0, i1, x1, r1, i2, x2, r2, gamma, fraction)
    _divide_edge_edge(i0, x0, r0, i1, x1, r1, i2, x2, r2, i3, x3, r3, gamma, fraction)
    _divide_edge_edge(i0, x0, r0, i2, x2, r2, i1, x1, r1, i3, x3, r3, gamma, fraction)
    _divide_edge_edge(i0, x0, r0, i3, x3, r3, i1, x1, r1, i2, x2, r2, gamma, fraction)


@wp.kernel(enable_backward=False)
def _apply(
    current: wp.array[wp.vec3],
    relative: wp.array[wp.vec3],
    fraction: wp.array[float],
    fixed: wp.array[wp.int32],
    is_surface: wp.array[wp.int32],
    mean: wp.array[wp.vec3],
    radius: float,
    travel: wp.array[wp.vec3],
    out: wp.array[wp.vec3],
    refresh: wp.array[wp.int32],
):
    i = wp.tid()
    if fixed[i] != 0:
        # Copied, not summed with a zero step: a fixed vertex keeps its position bit for bit.
        out[i] = current[i]
        return
    step = fraction[i] * relative[i]
    if is_surface[i] != 0:
        # Largest part of the step that stays in the ball |travel| <= radius around the detected position.
        offset = travel[i]
        a = wp.dot(step, step)
        b = 2.0 * wp.dot(offset, step)
        c = wp.dot(offset, offset) - radius * radius
        budget = float(1.0)
        if wp.length(offset + step) > radius and a > 0.0:
            disc = wp.sqrt(wp.max(b * b - 4.0 * a * c, 0.0))
            # The root that does not cancel for a small outward step.
            root = float(0.0)
            if b >= 0.0:
                root = -2.0 * c / wp.max(b + disc, 1.0e-30)
            else:
                root = (-b + disc) / wp.max(2.0 * a, 1.0e-30)
            budget = wp.clamp(root, 0.0, 1.0)
        step = budget * step
        moved = offset + step
        travel[i] = moved
        if budget < 1.0 or wp.length(moved) >= _REFRESH_FRACTION * radius:
            wp.atomic_max(refresh, 0, 1)
    # The small terms are added first so that the common translation costs one rounding of the position.
    out[i] = current[i] + (mean[0] + step)


class DivideAndTruncate:
    """Divide and Truncate (DAT): the largest part of each vertex update that is certain to keep the solid valid.

    ``project`` takes positions ``current`` and ``proposed`` and writes ``out = current + a + tau t r`` per vertex:

    1. ``a`` is the mean of ``proposed - current`` over all vertices, or zero if a vertex is fixed, and
       ``r = proposed - current - a`` is the displacement relative to that common translation. A translation
       changes no distance inside the solid, so only ``r`` can cause self-contact or inversion. Without this
       frame a solid in free fall would spend its travel budget on the fall and ask for a detection every step.
    2. Every vertex-triangle and edge-edge pair of the detector's rows gets a division plane at ``current``; a
       vertex keeps the smallest fraction ``t`` over its pairs that leaves it ``eps`` in front of each plane.
    3. With ``prevent_inversion`` every tetrahedron adds seven pairs that are always active: each vertex against
       its opposite face and the three pairs of opposite edges.
    4. A surface vertex additionally keeps only the part ``tau`` of ``t r`` that leaves its travel, the relative
       displacement summed since the last ``detect``, inside a ball of radius ``travel_radius``. Interior
       vertices take part in no surface pair and are not bounded. ``refresh`` is raised when a surface vertex
       is shortened by the ball or ends within 1e-6 of its radius.

    Guarantees for an update that starts free of penetration and of inverted tetrahedra:

    - A pair listed in the detector's rows ends with both primitives at least ``eps`` from its division plane,
      on opposite sides. ``eps`` is 1e-6 m, or four ulps of the pair's largest coordinate above about 2 m. A
      pair that is already closer than ``2 eps`` may only move apart.
    - A pair that is not listed was at least ``query_radius`` apart at detection. Since then every surface
      vertex has moved at most ``travel_radius = gamma * query_radius / 2`` relative to the common frame, so the
      pair is still at least ``(1 - gamma) * query_radius`` apart.
    - Every tetrahedron keeps the sign of its volume.

    These hold in exact arithmetic. FP32 places and evaluates a plane with an error of about 2^-20 of the extent
    of the pair plus one ulp of its coordinates, and every output coordinate is rounded once; for primitives up
    to decimetres at coordinates up to metres this stays below ``eps / 2``. Not covered are a pair that the
    surface's filters exclude, a pair dropped from a row that overflowed, and a pair for which no axis certifies
    a positive gap, which is left unconstrained. Momentum and energy are not preserved.

    Both methods allocate nothing and read nothing back, so they may be recorded in a CUDA graph.

    Args:
        surface: Contact surface with ``vertex_count`` (V), ``faces`` (F,) vec3i, ``edges`` (E,) vec2i,
            ``vertices`` (S,) int32 and ``is_surface`` (V,) int32.
        detector: Pair detector with ``query_radius`` [m], ``vt_pairs`` (S, capacity) and ``vt_count`` (S,) of
            triangle ids per surface-vertex row, ``ee_pairs`` (E, capacity) and ``ee_count`` (E,) of edge ids
            per edge row, and ``detect(x)``. If it also keeps ``pairs`` and ``pair_count`` as
            :class:`SurfaceContactDetector` does, the planes are placed from that list while it is complete
            and from the rows otherwise; the fractions are the same either way.
        tet_indices: Vertex ids of positively oriented tetrahedra, NumPy or Warp integer array of shape (T, 4).
        gamma: Fraction of the room in front of a plane, and of half the query radius, that may be used; in (0, 1).
        prevent_inversion: Add the seven pairs of every tetrahedron.
        fixed: Optional mask of shape (V,), NumPy or Warp; a nonzero entry marks a vertex that never moves.

    Attributes:
        device: Warp device of the surface's arrays, on which all buffers live.
        gamma: The truncation factor.
        prevent_inversion: Whether the seven pairs of every tetrahedron are active.
        travel_radius: Largest relative displacement [m] of a surface vertex between two detections.
        refresh: 1 once a surface vertex has used its travel budget, until ``detect`` clears it; shape (1,).
        mean: Common translation [m] applied by the last ``project``; shape (1,).
    """

    def __init__(
        self,
        surface,
        detector,
        tet_indices,
        *,
        gamma: float = 0.85,
        prevent_inversion: bool = True,
        fixed=None,
        _tet_early_out: bool = True,
    ):
        if not math.isfinite(gamma) or not 0.0 < gamma < 1.0:
            raise ValueError("The truncation factor gamma must lie strictly between 0 and 1.")
        if not math.isfinite(detector.query_radius) or detector.query_radius <= 0.0:
            raise ValueError("Truncation requires a detector with a finite positive query radius.")
        vertex_count = int(surface.vertex_count)
        if vertex_count < 1 or surface.is_surface.shape[0] != vertex_count:
            raise ValueError("Truncation requires a contact surface with one surface flag for every vertex.")
        if (
            detector.vt_pairs.shape[0] != surface.vertices.shape[0]
            or detector.vt_count.shape[0] != surface.vertices.shape[0]
            or detector.ee_pairs.shape[0] != surface.edges.shape[0]
            or detector.ee_count.shape[0] != surface.edges.shape[0]
        ):
            raise ValueError("The detector must hold one row for every surface vertex and one for every surface edge.")
        # Checked here because a launch with an array of another device is not always refused: it can crash.
        device = surface.faces.device
        shared = (surface.edges, surface.vertices, surface.is_surface)
        rows = (detector.vt_pairs, detector.vt_count, detector.ee_pairs, detector.ee_count)
        listed = hasattr(detector, "pairs")
        lists = (detector.pairs, detector.pair_count) if listed else ()
        if any(array.device != device for array in shared + rows + lists):
            raise ValueError("The contact surface and the detector of the truncation must live on one device.")
        tets = np.asarray(tet_indices.numpy() if isinstance(tet_indices, wp.array) else tet_indices)
        if tets.ndim != 2 or tets.shape[1] != 4 or not np.issubdtype(tets.dtype, np.integer):
            raise ValueError("Truncation requires tetrahedra as an integer array of shape (T, 4).")
        if tets.size and (tets.min() < 0 or tets.max() >= vertex_count):
            raise ValueError("A tetrahedron of the truncation references a missing vertex.")
        if fixed is None:
            mask = np.zeros(vertex_count, dtype=np.int32)
        else:
            mask = np.asarray(fixed.numpy() if isinstance(fixed, wp.array) else fixed)
            if mask.shape != (vertex_count,):
                raise ValueError("The fixed mask of the truncation must have one entry for every vertex.")
            mask = (mask != 0).astype(np.int32)

        self.device = device
        self.gamma = float(gamma)
        self.prevent_inversion = bool(prevent_inversion)
        self.travel_radius = self.gamma * float(detector.query_radius) / 2.0
        self._surface = surface
        self._detector = detector
        self._vertex_count = vertex_count
        self._has_fixed = bool(mask.any())
        # Private: the tests turn the early-out off to show that it never changes a result.
        self._tet_early_out = int(bool(_tet_early_out))
        self._tets = wp.array(tets, dtype=wp.int32, device=self.device)
        self._fixed = wp.array(mask, dtype=wp.int32, device=self.device)

        # The pairs are read from the detector's list where it keeps one, and from its rows otherwise or when the
        # list is incomplete; _truncate_pairs tells by a count above the length of the list. A detector without
        # a list therefore gets an empty one with the count 1.
        if listed:
            self._pairs, self._pair_count = detector.pairs, detector.pair_count
        else:
            self._pairs = wp.zeros(0, dtype=wp.vec2i, device=self.device)
            self._pair_count = wp.ones(1, dtype=wp.int32, device=self.device)
        # Launch dimension of _truncate_pairs: for the entries of the list or for the rows, whichever are more,
        # because the rows are read whenever the list had no room for the pairs of a detection. A surface without
        # primitives has no pair, and a launch of no thread is none.
        rows = surface.vertices.shape[0] + surface.edges.shape[0]
        self._pair_threads = pair_threads(max(self._pairs.shape[0], rows), self.device) if rows > 0 else 0

        # The mean is reduced in float64 in levels of _MEAN_FAN_IN terms, in a fixed order: blocks of consecutive
        # vertices, then blocks of consecutive sums until at most _MEAN_FAN_IN are left for one thread. A thread
        # adds its terms one after the other, and a launch lasts as long as its longest thread, so many short
        # levels cost less than two long ones. One atomic FP32 sum would depend on the thread schedule.
        sizes = [-(-vertex_count // _MEAN_FAN_IN)]
        while sizes[-1] > _MEAN_FAN_IN:
            sizes.append(-(-sizes[-1] // _MEAN_FAN_IN))
        self._sums = [wp.zeros(size, dtype=wp.vec3d, device=self.device) for size in sizes]
        self.mean = wp.zeros(1, dtype=wp.vec3, device=self.device)
        self.refresh = wp.zeros(1, dtype=wp.int32, device=self.device)
        self._relative = wp.zeros(vertex_count, dtype=wp.vec3, device=self.device)
        self._fraction = wp.zeros(vertex_count, dtype=float, device=self.device)
        self._travel = wp.zeros(vertex_count, dtype=wp.vec3, device=self.device)

    def detect(self, x: wp.array[wp.vec3]) -> None:
        """Detect the surface pairs at positions ``x`` [m], shape (V,), and restart the travel budget there."""
        self._detector.detect(x)
        self._travel.zero_()
        self.refresh.zero_()

    def project(self, current: wp.array[wp.vec3], proposed: wp.array[wp.vec3], out: wp.array[wp.vec3]) -> None:
        """Write to ``out`` the truncated update from ``current`` towards ``proposed``; positions [m], shape (V,).

        ``out`` may be the array ``proposed`` but not the array ``current``. All three live on ``device``.
        """
        for positions in (current, proposed, out):
            if positions.dtype != wp.vec3 or positions.shape != (self._vertex_count,):
                raise ValueError("Truncation requires one vec3 position for every vertex of the mesh.")
            if positions.device != self.device:
                raise ValueError("Truncation requires positions on the device of its contact surface.")
        if out.ptr == current.ptr:
            raise ValueError("The truncated positions must not overwrite the current positions.")
        device = self.device

        if not self._has_fixed:
            sums = self._sums
            wp.launch(_sum_blocks, sums[0].shape[0], [current, proposed, _MEAN_FAN_IN, sums[0]], device=device)
            for terms, totals in itertools.pairwise(sums):
                wp.launch(_sum_sums, totals.shape[0], [terms, _MEAN_FAN_IN, totals], device=device)
            wp.launch(_mean_displacement, 1, [sums[-1], self._vertex_count, self.mean], device=device)
        wp.launch(
            _relative_displacement,
            self._vertex_count,
            [current, proposed, self._fixed, self.mean, self._relative, self._fraction],
            device=device,
        )
        self._truncate_surface_pairs(current)
        if self.prevent_inversion:
            wp.launch(
                _truncate_tetrahedra,
                self._tets.shape[0],
                [current, self._relative, self._tets, self.gamma, self._tet_early_out, self._fraction],
                device=device,
            )
        wp.launch(
            _apply,
            self._vertex_count,
            [
                current,
                self._relative,
                self._fraction,
                self._fixed,
                self._surface.is_surface,
                self.mean,
                self.travel_radius,
                self._travel,
                out,
                self.refresh,
            ],
            device=device,
        )

    def _truncate_surface_pairs(self, current: wp.array[wp.vec3]) -> None:
        """Lower ``_fraction`` by the planes of the detector's pairs at ``current``, for the relative displacements.

        Called by ``project`` once ``_relative`` and ``_fraction`` are set. A subclass whose surface points are
        not the vertices of ``project`` replaces it; a fraction is only ever lowered.
        """
        surface, detector = self._surface, self._detector
        wp.launch(
            _truncate_pairs,
            self._pair_threads,
            [
                current,
                self._relative,
                surface.vertices,
                surface.faces,
                surface.edges,
                detector.vt_pairs,
                detector.vt_count,
                detector.ee_pairs,
                detector.ee_count,
                self._pairs,
                self._pair_count,
                self._pair_threads,
                self.gamma,
                self._fraction,
            ],
            device=self.device,
        )
