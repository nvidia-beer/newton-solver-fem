# SPDX-License-Identifier: Apache-2.0
"""Continuous side bounds for a point and a linearly moving triangle plane.

This is a narrow fallback for an already validated supporting contact plane.
It neither discovers contacts nor establishes the material side of coincident
surfaces. The caller must retain its incidence and invalid-input checks.
"""

import warp as wp

from .volume_guard import _minimum_on_segment


@wp.func
def _safe_prefix(side: wp.vec4d, area: wp.vec4d, end: wp.float64, tolerance: wp.float64):
    projected_area = _minimum_on_segment(area, end)
    # Positive projection onto the initial normal certifies a nonzero moving
    # normal. It is sufficient, although conservative for large rotations.
    safe = bool(False)
    if projected_area >= wp.float64(1.0e-4):
        # |N(t)| / |N(0)| >= area(t) > 0. Certify side(t) +
        # tolerance * area(t) >= 0 at the SAME time, rather than combining
        # unrelated minima. This bounds negative signed distance even when
        # an initially touching triangle shrinks during the proposed motion.
        safe = _minimum_on_segment(side + tolerance * area, end) >= wp.float64(0.0)
    return safe


@wp.func
def _safe_clearance_prefix(
    side: wp.vec4d, area: wp.vec4d, normal_growth: wp.vec2d, end: wp.float64, clearance: wp.float64
):
    # N(t)=N0+t*N1+t^2*N2. The triangle inequality gives one upper
    # bound for |N(t)|/|N0| over this entire prefix. Positive clearance
    # requires an UPPER normal bound; the overlap test uses a lower bound.
    upper_normal = wp.float64(1.0) + end * normal_growth[0] + end * end * normal_growth[1]
    return (
        _minimum_on_segment(area, end) >= wp.float64(1.0e-4)
        and _minimum_on_segment(side, end) > clearance * upper_normal
    )


@wp.func
def _moving_triangle_point_fraction(
    p: wp.vec3,
    dp: wp.vec3,
    a: wp.vec3,
    da: wp.vec3,
    b: wp.vec3,
    db: wp.vec3,
    c: wp.vec3,
    dc: wp.vec3,
    side_sign: float,
    geometric_tolerance: float,
    allowed_overlap: float,
    preserve_initial_floor: bool,
    clearance: float,
):
    """Shared cubic trajectory certificate for strict or absolute overlap bounds."""
    valid, fraction = int(0), float(0.0)
    if (
        wp.isfinite(geometric_tolerance)
        and geometric_tolerance >= 0.0
        and wp.isfinite(allowed_overlap)
        and allowed_overlap >= 0.0
        and allowed_overlap <= geometric_tolerance
        and wp.isfinite(clearance)
        and clearance >= 0.0
        and (side_sign == 1.0 or side_sign == -1.0)
    ):
        e1, e2 = wp.vec3d(b) - wp.vec3d(a), wp.vec3d(c) - wp.vec3d(a)
        d1, d2 = wp.vec3d(db) - wp.vec3d(da), wp.vec3d(dc) - wp.vec3d(da)
        offset, motion = wp.vec3d(p) - wp.vec3d(a), wp.vec3d(dp) - wp.vec3d(da)
        n0 = wp.cross(e1, e2)
        n1 = wp.cross(d1, e2) + wp.cross(e1, d2)
        n2 = wp.cross(d1, d2)
        magnitude = wp.length(n0)
        if wp.isfinite(magnitude) and magnitude > wp.float64(1.0e-30):
            area = wp.vec4d(
                wp.float64(1.0),
                wp.dot(n0, n1) / (magnitude * magnitude),
                wp.dot(n0, n2) / (magnitude * magnitude),
                wp.float64(0.0),
            )
            side = wp.vec4d(
                wp.dot(n0, offset),
                wp.dot(n1, offset) + wp.dot(n0, motion),
                wp.dot(n2, offset) + wp.dot(n1, motion),
                wp.dot(n2, motion),
            ) * (wp.float64(side_sign) / magnitude)
            finite = bool(True)
            for coefficient in range(4):
                if not wp.isfinite(area[coefficient]) or not wp.isfinite(side[coefficient]):
                    finite = False
            tolerance = wp.float64(geometric_tolerance)
            normal_growth = wp.vec2d(wp.float64(0.0))
            if clearance > 0.0:
                normal_growth = wp.vec2d(wp.length(n1) / magnitude, wp.length(n2) / magnitude)
                finite = finite and wp.isfinite(normal_growth[0]) and wp.isfinite(normal_growth[1])
            admissible = side[0] >= -tolerance
            if clearance > 0.0:
                admissible = side[0] > wp.float64(clearance)
            if finite and admissible:
                valid = 1
                overlap = wp.float64(allowed_overlap)
                if preserve_initial_floor:
                    overlap = wp.max(-side[0], wp.float64(0.0))
                full_safe = _safe_prefix(side, area, wp.float64(1.0), overlap)
                if clearance > 0.0:
                    full_safe = _safe_clearance_prefix(
                        side, area, normal_growth, wp.float64(1.0), wp.float64(clearance)
                    )
                if full_safe:
                    fraction = 1.0
                else:
                    lower, upper = wp.float64(0.0), wp.float64(1.0)
                    for _iteration in range(24):
                        middle = (lower + upper) * wp.float64(0.5)
                        prefix_safe = _safe_prefix(side, area, middle, overlap)
                        if clearance > 0.0:
                            prefix_safe = _safe_clearance_prefix(
                                side, area, normal_growth, middle, wp.float64(clearance)
                            )
                        if prefix_safe:
                            lower = middle
                        else:
                            upper = middle
                    fraction = float(wp.float64(0.9) * lower)
    return valid, fraction


@wp.func
def moving_triangle_point_fraction(
    p: wp.vec3,
    dp: wp.vec3,
    a: wp.vec3,
    da: wp.vec3,
    b: wp.vec3,
    db: wp.vec3,
    c: wp.vec3,
    dc: wp.vec3,
    side_sign: float,
    geometric_tolerance: float,
):
    """Certify a trajectory without introducing or worsening signed overlap.

    Points follow x(t)=x+t*dx. The initial oriented distance may be negative
    by geometric_tolerance; its floor is then preserved rather than renewed.
    The signed volume is cubic and the projected normal area is quadratic.
    Their whole-prefix bounds are checked in double precision. The projected
    area ratio stays above 1e-4; failed full steps use 24 bisections and a 0.9
    margin. A valid result with zero fraction denotes a blocked contact.

    The caller establishes the material side and incidence exclusions. Edges
    require both endpoints; co-oriented seams still need in-plane separation.
    """
    return _moving_triangle_point_fraction(p, dp, a, da, b, db, c, dc, side_sign, geometric_tolerance, 0.0, True, 0.0)


@wp.func
def moving_triangle_point_fraction_with_overlap(
    p: wp.vec3,
    dp: wp.vec3,
    a: wp.vec3,
    da: wp.vec3,
    b: wp.vec3,
    db: wp.vec3,
    c: wp.vec3,
    dc: wp.vec3,
    side_sign: float,
    geometric_tolerance: float,
    allowed_overlap: float,
):
    """Certify a trajectory against a fixed absolute signed-distance budget.

    The accepted distance stays >= -allowed_overlap throughout the trajectory.
    The budget must lie in [0, geometric_tolerance] and is never added to the
    initial overlap. Initially exceeding it yields no positive prefix.

    Use only with a caller-certified, stable material-side orientation. Letting
    the caller reverse that orientation after a tiny crossing would invalidate
    the budget across timesteps. This variant tolerates the small closing drift
    produced by float32 coordinates in otherwise common affine motion.
    """
    return _moving_triangle_point_fraction(
        p, dp, a, da, b, db, c, dc, side_sign, geometric_tolerance, allowed_overlap, False, 0.0
    )


@wp.func
def moving_triangle_point_fraction_with_clearance(
    p: wp.vec3,
    dp: wp.vec3,
    a: wp.vec3,
    da: wp.vec3,
    b: wp.vec3,
    db: wp.vec3,
    c: wp.vec3,
    dc: wp.vec3,
    side_sign: float,
    geometric_tolerance: float,
    clearance: float,
):
    """Certify strictly positive signed distance throughout a moving prefix.

    For positive clearance, the initial distance must exceed it. The whole
    prefix uses a conservative upper bound on the moving normal magnitude;
    a projected-area lower bound alone cannot certify positive distance.
    This can guard an oriented width witness for moving seam planes. Its
    distance must be measured along the same plane normal as the pair gaps.
    Zero clearance uses the nonnegative-side certificate without overlap.
    """
    return _moving_triangle_point_fraction(
        p, dp, a, da, b, db, c, dc, side_sign, geometric_tolerance, 0.0, False, clearance
    )


@wp.func
def moving_edge_edge_fraction(
    a: wp.vec3,
    da: wp.vec3,
    b: wp.vec3,
    db: wp.vec3,
    c: wp.vec3,
    dc: wp.vec3,
    d: wp.vec3,
    dd: wp.vec3,
    side_sign: float,
    geometric_tolerance: float,
    allowed_overlap: float = 0.0,
):
    """Certify two moving edges against their continuously moving cross plane.

    The oriented normal is side_sign * ((b-a) cross (d-c)). Every endpoint
    pair has the same projection on this normal, so one relative-point
    trajectory certifies all four pairs. The cross normal must remain
    nondegenerate; parallel edges need a different certificate.

    Zero allowed_overlap preserves the initial nonpositive signed-distance
    floor. A positive value selects a fixed absolute overlap budget instead.
    The caller supplies a stable sign and qualifies any bounded allowance;
    this function never chooses or reverses a material-side orientation.
    """
    valid, fraction = int(0), float(0.0)
    if wp.isfinite(allowed_overlap) and allowed_overlap >= 0.0:
        relative, relative_motion = a - c, da - dc
        first, first_motion = b - a, db - da
        second, second_motion = d - c, dd - dc
        if allowed_overlap > 0.0:
            valid, fraction = moving_triangle_point_fraction_with_overlap(
                relative,
                relative_motion,
                wp.vec3(0.0),
                wp.vec3(0.0),
                first,
                first_motion,
                second,
                second_motion,
                side_sign,
                geometric_tolerance,
                allowed_overlap,
            )
        else:
            valid, fraction = moving_triangle_point_fraction(
                relative,
                relative_motion,
                wp.vec3(0.0),
                wp.vec3(0.0),
                first,
                first_motion,
                second,
                second_motion,
                side_sign,
                geometric_tolerance,
            )
    return valid, fraction
