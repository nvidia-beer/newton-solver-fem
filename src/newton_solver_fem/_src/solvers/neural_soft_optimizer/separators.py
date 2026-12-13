# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from Newton (https://github.com/newton-physics/newton) by way of NeDO (https://github.com/zhojyu/nedo).
"""Division planes of Divide and Truncate for vertex-triangle and edge-edge pairs, as Warp functions in FP32."""

import warp as wp

_SMALL_LENGTH = wp.constant(1.0e-9)
_SEPARATION_EPS = wp.constant(1.0e-6)
_FP32_EPS = wp.constant(1.1920929e-7)
_ULP_FACTOR = wp.constant(4.0)

# Squared sine of the angle, 1e-4 rad, below which two directions have no common normal that can be trusted.
_PARALLEL_SINE_SQ = wp.constant(1.0e-8)
# Squared sine of a triangle corner above which the cross product of the corner's edges serves as the face normal.
# The angle then lies between 5.7 and 174.3 degrees and the rounding of the product tilts the normal by at most ten
# times what it does at a right angle, about 1e-6 rad.
_CORNER_SINE_SQ = wp.constant(1.0e-2)

MIN_PLANE_SHARE = wp.constant(0.05)
"""Smallest fraction of a certified gap that the division plane leaves to either side."""


@wp.func
def separation_eps(scale: float):
    """Distance [m] every vertex keeps from its division plane: 1e-6, or four FP32 ulps of ``scale`` [m] if larger."""
    return wp.max(_SEPARATION_EPS, _ULP_FACTOR * _FP32_EPS * scale)


@wp.func
def triangle_closest_point(a: wp.vec3, b: wp.vec3, c: wp.vec3, p: wp.vec3):
    """Closest point [m] of the triangle ``(a, b, c)`` to ``p``.

    ``detection.vertex_triangle_separation`` finds the same point by another sequence of FP32 operations. The two
    stay separate because each fixes the bits of a result that is relied on: this one the closest-point axis of
    every vertex-triangle division plane, with which the rounding margin of the tetrahedron early-out in
    ``truncation.py`` was measured, the other one the set of pairs a detection records and the contact gradient.
    """
    ab = b - a
    ac = c - a
    normal = wp.cross(ab, ac)
    area_sq = wp.length_sq(normal)
    if area_sq > 0.0:
        v = wp.dot(wp.cross(p - a, ac), normal) / area_sq
        w = wp.dot(wp.cross(ab, p - a), normal) / area_sq
        if wp.min(wp.vec3(1.0 - v - w, v, w)) >= 0.0:
            return a + v * ab + w * ac

    # The projection falls outside (or the triangle is degenerate): the closest point lies on an edge.
    vertices = wp.matrix_from_rows(a, b, c)
    closest = a
    best = wp.length_sq(p - a)
    for i in range(3):
        j = (i + 1) % 3
        edge = vertices[j] - vertices[i]
        length_sq = wp.length_sq(edge)
        if length_sq > 0.0:
            t = wp.clamp(wp.dot(p - vertices[i], edge) / length_sq, 0.0, 1.0)
            point = vertices[i] + t * edge
            distance = wp.length_sq(p - point)
            if distance < best:
                best = distance
                closest = point
    return closest


@wp.func
def _closest_on_segment(p: wp.vec3, a: wp.vec3, b: wp.vec3):
    d = b - a
    d2 = wp.length_sq(d)
    if d2 <= _SMALL_LENGTH * _SMALL_LENGTH:
        return a
    # Measure from the nearer end so that the rounding of the parameter does not grow with the segment length.
    if wp.length_sq(p - a) <= wp.length_sq(p - b):
        t = wp.clamp(wp.dot(p - a, d) / d2, 0.0, 1.0)
        return a + t * d
    t = wp.clamp(wp.dot(p - b, -d) / d2, 0.0, 1.0)
    return b - t * d


@wp.func
def _certify_separator(raw_n: wp.vec3, pos_verts: wp.mat33, pos_n: int, neg_verts: wp.mat33, neg_n: int):
    """Gap [m] that the axis ``raw_n`` certifies between two vertex sets, with the unit axis and the negative support.

    The rows ``pos_verts[:pos_n]`` must lie further along the axis than the rows ``neg_verts[:neg_n]``. The gap
    is evaluated from the vertices in FP32, so a positive gap is a certificate that holds for the rounded axis and
    not only for the exact closest points.
    """
    length = wp.length(raw_n)
    if length <= _SMALL_LENGTH:
        return False, wp.vec3(0.0), neg_verts[0], float(0.0)
    n = raw_n / length

    origin = neg_verts[0]
    pos_min = wp.dot(n, pos_verts[0] - origin)
    for i in range(1, pos_n):
        proj = wp.dot(n, pos_verts[i] - origin)
        if proj < pos_min:
            pos_min = proj

    neg_support = neg_verts[0]
    neg_max = float(0.0)
    for i in range(1, neg_n):
        v = neg_verts[i]
        proj = wp.dot(n, v - origin)
        if proj > neg_max:
            neg_max = proj
            neg_support = v

    gap = pos_min - neg_max
    return gap > 0.0, n, neg_support, gap


@wp.func
def _certify_unoriented(axis: wp.vec3, pos_verts: wp.mat33, pos_n: int, neg_verts: wp.mat33, neg_n: int):
    valid, n, support, gap = _certify_separator(axis, pos_verts, pos_n, neg_verts, neg_n)
    if valid:
        return valid, n, support, gap
    return _certify_separator(-axis, pos_verts, pos_n, neg_verts, neg_n)


@wp.func
def _unit_cross(u: wp.vec3, v: wp.vec3, sine_sq: float):
    """Unit vector along ``u x v``; zero if one is at most 1e-9 m long or sin^2 of their angle is at most ``sine_sq``."""
    u2 = wp.length_sq(u)
    v2 = wp.length_sq(v)
    if u2 <= _SMALL_LENGTH * _SMALL_LENGTH or v2 <= _SMALL_LENGTH * _SMALL_LENGTH:
        return wp.vec3(0.0)
    c = wp.cross(u, v)
    c2 = wp.length_sq(c)
    if c2 <= sine_sq * u2 * v2:
        return wp.vec3(0.0)
    return c / wp.sqrt(c2)


@wp.func
def _feature_cross(u: wp.vec3, v: wp.vec3):
    """Unit vector along ``u x v``, or zero when the two directions are degenerate or closer than 1e-4 rad."""
    return _unit_cross(u, v, _PARALLEL_SINE_SQ)


@wp.func
def _needle_normal(p: wp.vec3, q: wp.vec3, o: wp.vec3):
    """Unit normal of the triangle with the longest edge ``(p, q)`` and the third corner ``o``, or zero.

    The cross product of two edges of a needle cancels, and the rounding left over tilts the normal in every
    direction, also along the needle, where the triangle is long: by 1e-4 rad two corners 30 mm apart differ by
    3 um along the normal. Here the shorter edge at ``o`` first loses its part along the longest edge. What rounding
    leaves of that part drops out of the product with the longest edge, so the normal is perpendicular to the
    longest edge to FP32 accuracy at any height; the remaining error turns it about that edge, across which the
    triangle is only as wide as its height. Zero is returned when the longest edge or the height that is left is
    at most 1e-9 m, or when what is left lies within 1e-4 rad of the longest edge and is therefore rounding.
    """
    edge = q - p
    edge_sq = wp.length_sq(edge)
    if edge_sq <= _SMALL_LENGTH * _SMALL_LENGTH:
        return wp.vec3(0.0)
    side = o - p
    if wp.length_sq(o - q) < wp.length_sq(side):
        side = o - q
    return _feature_cross(edge, side - (wp.dot(side, edge) / edge_sq) * edge)


@wp.func
def _segment_axis(v: wp.vec3, p: wp.vec3, q: wp.vec3):
    """Vector [m] to ``v`` from its closest point on the segment ``(p, q)``.

    It is measured from the nearer end. A closest point inside the segment has the part along the segment
    removed twice: the first pass leaves a rounding error in proportion to the distance from that end, the second
    one in proportion to the result. The vector is then perpendicular to the segment to FP32 accuracy however
    close ``v`` is, which a closest point stored in rounded coordinates does not give.
    """
    origin = p
    edge = q - p
    if wp.length_sq(v - q) < wp.length_sq(v - p):
        origin = q
        edge = p - q
    axis = v - origin
    edge_sq = wp.length_sq(edge)
    if edge_sq > _SMALL_LENGTH * _SMALL_LENGTH:
        along = wp.dot(axis, edge) / edge_sq
        if along > 0.0:
            axis = axis - along * edge
            axis = axis - (wp.dot(axis, edge) / edge_sq) * edge
    return axis


@wp.func
def _needle_separator(pv: wp.mat33, tri: wp.mat33, best_n: wp.vec3, best_support: wp.vec3, best_gap: float):
    """Widest gap [m] among the given one and those of the axes built on the longest edge; as :func:`_vt_separator`.

    ``pv[0]`` is the vertex, the rows of ``tri`` are the corners and ``best_n``, ``best_support`` and ``best_gap``
    are what the closest-point axis certified. Only the longest edge of a needle has a direction that rounding
    leaves alone. The face normal is therefore built on it (:func:`_needle_normal`), and to it and the three edge
    normals in the face comes the axis from that edge to the vertex (:func:`_segment_axis`), which separates the
    vertex from a triangle that has no height left.
    """
    a, b, c = tri[0], tri[1], tri[2]
    # The longest edge (p, q) and the corner o opposite to it.
    p, q, o = b, c, a
    longest = wp.length_sq(c - b)
    other = wp.length_sq(a - c)
    if other > longest:
        p, q, o = c, a, b
        longest = other
    if wp.length_sq(b - a) > longest:
        p, q, o = a, b, c
    face_n = _needle_normal(p, q, o)
    for i in range(5):
        axis = face_n
        if i == 1:
            axis = wp.cross(face_n, b - a)
        elif i == 2:
            axis = wp.cross(face_n, c - a)
        elif i == 3:
            axis = wp.cross(face_n, c - b)
        elif i == 4:
            axis = _segment_axis(pv[0], p, q)
        valid, n, support, gap = _certify_unoriented(axis, pv, 1, tri, 3)
        if valid and gap > best_gap:
            best_n, best_support, best_gap = n, support, gap
    return best_n, best_support, best_gap


@wp.func
def _vt_separator(v: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3, eps: float):
    """Unit axis from the triangle ``(a, b, c)`` to the vertex ``v``, the triangle's support vertex and the gap [m].

    The closest-point axis is returned if it certifies ``2 eps``. Otherwise the widest gap among it and the
    feature axes of the triangle is returned: the face normal and the three edge normals in the face. The face
    normal is the cross product of the edges at ``a`` where that corner conditions it (``_CORNER_SINE_SQ``); a
    triangle whose first corner is sharper or flatter goes to :func:`_needle_separator`, whatever its shape. A gap
    of zero says that no axis separates the pair.
    """
    pv = wp.mat33(0.0)
    pv[0] = v
    tri = wp.mat33(0.0)
    tri[0] = a
    tri[1] = b
    tri[2] = c

    axis0 = v - triangle_closest_point(a, b, c, v)
    valid, best_n, best_support, best_gap = _certify_unoriented(axis0, pv, 1, tri, 3)
    if valid and best_gap >= 2.0 * eps:
        return best_n, best_support, best_gap
    if not valid:
        best_n, best_support, best_gap = wp.vec3(0.0), a, float(0.0)

    # The closest-point axis is lost to rounding at small distances and against needles; the feature axes are not.
    face_n = _unit_cross(b - a, c - a, _CORNER_SINE_SQ)
    if wp.length_sq(face_n) == 0.0:
        return _needle_separator(pv, tri, best_n, best_support, best_gap)
    # These four axes stay apart from the five of a needle: in one common loop they compile to other FP32 operations
    # on CUDA, which changes the last bits of the planes of well-shaped triangles (measured).
    for i in range(4):
        axis = face_n
        if i == 1:
            axis = wp.cross(face_n, b - a)
        elif i == 2:
            axis = wp.cross(face_n, c - a)
        elif i == 3:
            axis = wp.cross(face_n, c - b)
        valid, n, support, gap = _certify_unoriented(axis, pv, 1, tri, 3)
        if valid and gap > best_gap:
            best_n, best_support, best_gap = n, support, gap
    return best_n, best_support, best_gap


@wp.func
def _ee_separator(a0: wp.vec3, a1: wp.vec3, b0: wp.vec3, b1: wp.vec3, eps: float):
    """Unit axis from the edge ``(b0, b1)`` to the edge ``(a0, a1)``, the support vertex of ``b`` and the gap [m]."""
    ea = wp.mat33(0.0)
    ea[0] = a0
    ea[1] = a1
    eb = wp.mat33(0.0)
    eb[0] = b0
    eb[1] = b1

    da, db = a1 - a0, b1 - b0
    st = wp.closest_point_edge_edge(a0, a1, b0, b1, _SMALL_LENGTH * _SMALL_LENGTH)
    axis0 = a0 + st[0] * da - b0 - st[1] * db

    best_valid, best_n, best_support, best_gap = _certify_unoriented(axis0, ea, 2, eb, 2)
    if best_valid and best_gap >= 2.0 * eps:
        return best_n, best_support, best_gap
    if not best_valid:
        best_gap = float(0.0)

    da2, db2 = wp.length_sq(da), wp.length_sq(db)
    cross_axis = _feature_cross(db, da)

    # Fallback axes: the common normal, each end against the other edge, and the closest-point axis made
    # perpendicular to either edge.
    for i in range(1, 8):
        axis = cross_axis
        if i == 2:
            axis = a0 - _closest_on_segment(a0, b0, b1)
        elif i == 3:
            axis = a1 - _closest_on_segment(a1, b0, b1)
        elif i == 4:
            axis = _closest_on_segment(b0, a0, a1) - b0
        elif i == 5:
            axis = _closest_on_segment(b1, a0, a1) - b1
        elif i == 6:
            axis = wp.vec3(0.0)
            if da2 > _SMALL_LENGTH * _SMALL_LENGTH:
                axis = axis0 - wp.dot(axis0, da) / da2 * da
        elif i == 7:
            axis = wp.vec3(0.0)
            if db2 > _SMALL_LENGTH * _SMALL_LENGTH:
                axis = axis0 - wp.dot(axis0, db) / db2 * db

        valid, n, support, gap = _certify_unoriented(axis, ea, 2, eb, 2)
        if valid and gap > best_gap:
            best_n, best_support, best_gap = n, support, gap

    return best_n, best_support, best_gap


@wp.func
def _division_point(n: wp.vec3, neg_support: wp.vec3, gap: float, pos_approach: float, neg_approach: float, eps: float):
    """Point [m] of the division plane: the gap is shared in proportion to each side's own approach.

    The share of the negative side is ``neg_approach / (pos_approach + neg_approach)``, limited to
    ``[lo, 1 - lo]`` with ``lo = max(MIN_PLANE_SHARE, eps / gap)`` so that each side keeps at least ``eps``;
    a gap below ``2 eps`` is halved. This is the rule of the Newton and NeDO code, which measures the share from
    the negative side, not the formula printed as Eq. 5-12 of the paper.
    """
    share = float(0.5)
    if gap >= 2.0 * eps:
        total = pos_approach + neg_approach
        if total > 0.0:
            share = neg_approach / total
        lo = wp.max(MIN_PLANE_SHARE, eps / gap)
        share = wp.clamp(share, lo, 1.0 - lo)
    return neg_support + (share * gap) * n


@wp.func
def pair_separation_eps(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3):
    """Separation distance [m] of a pair with the four vertices ``a`` to ``d`` [m], from their largest coordinate."""
    first = wp.max(wp.max(wp.abs(a)), wp.max(wp.abs(b)))
    second = wp.max(wp.max(wp.abs(c)), wp.max(wp.abs(d)))
    return separation_eps(wp.max(1.0, wp.max(first, second)))


@wp.func
def vt_division_plane(
    v: wp.vec3,
    dv: wp.vec3,
    t0: wp.vec3,
    dt0: wp.vec3,
    t1: wp.vec3,
    dt1: wp.vec3,
    t2: wp.vec3,
    dt2: wp.vec3,
):
    """Division plane between the vertex ``v`` and the triangle ``(t0, t1, t2)`` [m] for the displacements ``d*`` [m].

    Returns ``(valid, n, point, eps)``: the unit normal ``n`` points from the triangle to the vertex, ``point``
    lies on the plane and ``eps`` [m] is the distance both sides must keep from it. ``valid`` is False when no
    axis certifies a positive gap; such a pair is left unconstrained.

    A needle triangle is certified like any other, in every order of its corners and down to corners that are
    collinear or coincide. This is measured, not proven: of 25 million pairs at ``4 eps`` or more from needles
    with edges of 1 mm, 30 mm and 1 m, heights from a tenth of the edge to zero and coordinates up to 11 m,
    every one was certified. Not promised are a pair closer than ``4 eps``, and the width of the certified gap:
    the closest-point axis is taken as soon as it certifies ``2 eps``, which against a needle or a triangle of
    metre size can be a small part of the distance. The plane is then nearer to one side than it had to be.
    """
    eps = pair_separation_eps(v, t0, t1, t2)
    n, support, gap = _vt_separator(v, t0, t1, t2, eps)
    if gap <= 0.0:
        return False, wp.vec3(0.0), v, eps
    v_approach = wp.max(-wp.dot(n, dv), 0.0)
    t_approach = wp.max(wp.vec4(wp.dot(n, dt0), wp.dot(n, dt1), wp.dot(n, dt2), 0.0))
    return True, n, _division_point(n, support, gap, v_approach, t_approach, eps), eps


@wp.func
def ee_division_plane(
    a0: wp.vec3,
    da0: wp.vec3,
    a1: wp.vec3,
    da1: wp.vec3,
    b0: wp.vec3,
    db0: wp.vec3,
    b1: wp.vec3,
    db1: wp.vec3,
):
    """Division plane between the edges ``(a0, a1)`` and ``(b0, b1)`` [m] for the displacements ``d*`` [m].

    Returns ``(valid, n, point, eps)`` as :func:`vt_division_plane`; the unit normal ``n`` points from edge
    ``b`` to edge ``a``. The common normal of two edges within 1e-4 rad of parallel is not trusted, so such edges
    that cross in projection are certified only when they are further apart than about 1e-4 of their length.
    """
    eps = pair_separation_eps(a0, a1, b0, b1)
    n, support, gap = _ee_separator(a0, a1, b0, b1, eps)
    if gap <= 0.0:
        return False, wp.vec3(0.0), a0, eps
    a_approach = wp.max(wp.vec3(-wp.dot(n, da0), -wp.dot(n, da1), 0.0))
    b_approach = wp.max(wp.vec3(wp.dot(n, db0), wp.dot(n, db1), 0.0))
    return True, n, _division_point(n, support, gap, a_approach, b_approach, eps), eps


@wp.func
def plane_truncation_t(v: wp.vec3, dv: wp.vec3, n: wp.vec3, d: wp.vec3, gamma: float, min_dist: float):
    """Fraction of the displacement ``dv`` [m] that keeps ``v`` at least ``min_dist`` [m] in front of a plane.

    The plane passes through ``d`` with unit normal ``n`` pointing to the side of ``v``. A displacement that
    would cross the offset plane keeps the fraction ``gamma`` of the way to it; a vertex already closer than
    ``min_dist`` may only move away.
    """
    s0 = wp.dot(n, v - d) - min_dist
    s1 = s0 + wp.dot(n, dv)
    if s0 < 0.0:
        if s1 >= s0:
            return 1.0
        return 0.0
    if s1 >= 0.0:
        return 1.0
    return wp.clamp(s0 / (s0 - s1) * gamma, 0.0, 1.0)
