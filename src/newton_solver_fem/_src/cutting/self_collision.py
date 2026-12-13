# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Conservative displacement limits for the embedded boundary of cut FEM.

Each BVH query is consumed directly, without a fixed contact-pair buffer. A
single accepted fraction multiplies relative FEM displacement. One common
mass-weighted translation is retained on permitted axes when all active nodes
are free. This preserves internal-contact momentum while every relative
boundary trajectory follows the same interpolation as its basis nodes.
Separating planes translate with the primitive pair; an actual moving-face
certificate also allows opposing touching lips to rotate together or open. Existing
transverse intersections and pairs without a supported plane fail closed and
are counted explicitly. The guard does not repair an intersecting input mesh.
Geometry comparisons allow four float32 spacings at the world-coordinate
scale (at least one metre). Ordinary planes preserve their initial signed gap
floor. Touching material lips and exterior seams identified in reference
geometry use an absolute quarter-tolerance overlap budget, including during
rotation. Lip orientation follows its material side; seam certificates retain
a positive combined-width witness throughout the accepted trajectory. The
budget cannot accumulate per step or be renewed by reversing a closest axis.
"""

import math

import warp as wp

from .contact_planes import (
    moving_edge_edge_fraction,
    moving_triangle_point_fraction,
    moving_triangle_point_fraction_with_clearance,
    moving_triangle_point_fraction_with_overlap,
)


@wp.func
def closest_segment_parameters(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3):
    """Return parameters of the closest points on the two closed segments."""
    u, v, r = b - a, d - c, a - c
    uu, vv = wp.dot(u, u), wp.dot(v, v)
    s, t = float(0.0), float(0.0)
    if uu <= 1.0e-30:
        if vv > 1.0e-30:
            t = wp.clamp(wp.dot(v, r) / vv, 0.0, 1.0)
    elif vv <= 1.0e-30:
        s = wp.clamp(-wp.dot(u, r) / uu, 0.0, 1.0)
    else:
        uv, ur, vr = wp.dot(u, v), wp.dot(u, r), wp.dot(v, r)
        denominator = uu * vv - uv * uv
        if denominator > 1.0e-12 * uu * vv:
            s = wp.clamp((uv * vr - ur * vv) / denominator, 0.0, 1.0)
        t = (uv * s + vr) / vv
        if t < 0.0:
            t = 0.0
            s = wp.clamp(-ur / uu, 0.0, 1.0)
        elif t > 1.0:
            t = 1.0
            s = wp.clamp((uv - ur) / uu, 0.0, 1.0)
    # The interior formula subtracts nearly equal products for almost
    # parallel edges. Compare its actual distance with every boundary
    # minimizer, retaining exact shared-endpoint contacts despite that error.
    residual = a + s * u - (c + t * v)
    best = wp.dot(residual, residual)
    for boundary in range(8):
        candidate_s, candidate_t = float(0.0), float(0.0)
        if boundary < 2:
            candidate_s = float(boundary)
            if vv > 1.0e-30:
                candidate_t = wp.clamp(wp.dot(v, a + candidate_s * u - c) / vv, 0.0, 1.0)
        elif boundary < 4:
            candidate_t = float(boundary - 2)
            if uu > 1.0e-30:
                candidate_s = wp.clamp(wp.dot(u, c + candidate_t * v - a) / uu, 0.0, 1.0)
        else:
            candidate_s = float((boundary - 4) // 2)
            candidate_t = float((boundary - 4) % 2)
        candidate_source = a + candidate_s * u
        candidate_target = c + candidate_t * v
        if candidate_s == 0.0:
            candidate_source = a
        elif candidate_s == 1.0:
            candidate_source = b
        if candidate_t == 0.0:
            candidate_target = c
        elif candidate_t == 1.0:
            candidate_target = d
        candidate_residual = candidate_source - candidate_target
        distance_squared = wp.dot(candidate_residual, candidate_residual)
        if distance_squared < best or (boundary >= 4 and distance_squared == best):
            s, t, best = candidate_s, candidate_t, distance_squared
    return wp.vec2(s, t)


@wp.func
def _point_segment_parameter(p: wp.vec3, a: wp.vec3, b: wp.vec3):
    edge = b - a
    length_squared = wp.dot(edge, edge)
    t = float(0.0)
    if length_squared > 1.0e-30:
        t = wp.clamp(wp.dot(p - a, edge) / length_squared, 0.0, 1.0)
    return t


@wp.func
def closest_triangle_barycentric(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3):
    """Closest triangle barycentrics, including collapsed edge/point cases."""
    ab, ac, ap = b - a, c - a, p - a
    cross = wp.cross(ab, ac)
    if wp.dot(cross, cross) <= 1.0e-12 * wp.dot(ab, ab) * wp.dot(ac, ac):
        tab = _point_segment_parameter(p, a, b)
        tbc = _point_segment_parameter(p, b, c)
        tca = _point_segment_parameter(p, c, a)
        rab, rbc, rca = p - (a + tab * ab), p - (b + tbc * (c - b)), p - (c + tca * (a - c))
        result, best = wp.vec3(1.0 - tab, tab, 0.0), wp.dot(rab, rab)
        if wp.dot(rbc, rbc) < best:
            result, best = wp.vec3(0.0, 1.0 - tbc, tbc), wp.dot(rbc, rbc)
        if wp.dot(rca, rca) < best:
            result = wp.vec3(tca, 0.0, 1.0 - tca)
        return result
    d1, d2 = wp.dot(ab, ap), wp.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return wp.vec3(1.0, 0.0, 0.0)
    bp = p - b
    d3, d4 = wp.dot(ab, bp), wp.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return wp.vec3(0.0, 1.0, 0.0)
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        t = d1 / (d1 - d3)
        return wp.vec3(1.0 - t, t, 0.0)
    cp = p - c
    d5, d6 = wp.dot(ab, cp), wp.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return wp.vec3(0.0, 0.0, 1.0)
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        t = d2 / (d2 - d6)
        return wp.vec3(1.0 - t, 0.0, t)
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and d4 >= d3 and d5 >= d6:
        t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return wp.vec3(0.0, 1.0 - t, t)
    inverse = 1.0 / (va + vb + vc)
    return wp.vec3(1.0 - (vb + vc) * inverse, vb * inverse, vc * inverse)


@wp.func
def _embedded_coefficient(node: int, vertex: int, nodes: wp.array2d[int], weights: wp.array[wp.vec4]):
    coefficient = float(0.0)
    for k in range(4):
        if nodes[vertex, k] == node:
            coefficient += weights[vertex][k]
    return coefficient


@wp.func
def embedded_vt_incident(
    vertex: int,
    triangle: int,
    bary: wp.vec3,
    nodes: wp.array2d[int],
    weights: wp.array[wp.vec4],
):
    """Whether both closest points have the same FEM interpolation row.

    This recognizes material incidence at nonconforming surface T junctions:
    the two representations cannot move independently under any nodal state.
    Opposite cut lips with different FEM nodes remain collision candidates.
    """
    equal = bool(True)
    for entry in range(16):
        candidate = vertex
        if entry >= 4:
            candidate = 3 * triangle + (entry - 4) // 4
        node = int(nodes[candidate, entry % 4])
        difference = _embedded_coefficient(node, vertex, nodes, weights)
        for corner in range(3):
            difference -= bary[corner] * _embedded_coefficient(node, 3 * triangle + corner, nodes, weights)
        if wp.abs(difference) > 1.0e-6:
            equal = False
    return equal


@wp.func
def embedded_ee_incident(
    a: int,
    b: int,
    c: int,
    d: int,
    parameters: wp.vec2,
    nodes: wp.array2d[int],
    weights: wp.array[wp.vec4],
):
    """Whether the closest edge points share one aggregated FEM binding."""
    vertices = wp.vec4i(a, b, c, d)
    coefficients = wp.vec4(1.0 - parameters[0], parameters[0], -(1.0 - parameters[1]), -parameters[1])
    equal = bool(True)
    for entry in range(16):
        node = int(nodes[vertices[entry // 4], entry % 4])
        difference = float(0.0)
        for corner in range(4):
            difference += coefficients[corner] * _embedded_coefficient(node, vertices[corner], nodes, weights)
        if wp.abs(difference) > 1.0e-6:
            equal = False
    return equal


@wp.func
def _embedded_et_incident(
    a: int,
    b: int,
    parameter: float,
    triangle: int,
    bary: wp.vec3,
    nodes: wp.array2d[int],
    weights: wp.array[wp.vec4],
):
    equal = bool(True)
    for entry in range(20):
        candidate = a
        if entry >= 8:
            candidate = 3 * triangle + (entry - 8) // 4
        elif entry >= 4:
            candidate = b
        node = int(nodes[candidate, entry % 4])
        difference = (1.0 - parameter) * _embedded_coefficient(node, a, nodes, weights)
        difference += parameter * _embedded_coefficient(node, b, nodes, weights)
        for corner in range(3):
            difference -= bary[corner] * _embedded_coefficient(node, 3 * triangle + corner, nodes, weights)
        if wp.abs(difference) > 1.0e-6:
            equal = False
    return equal


@wp.func
def surface_pair_epsilon(points: wp.array[wp.vec3], source: int, target: int, radius: float):
    """Float32 geometry tolerance shared by force and displacement decisions."""
    coordinate_scale = float(1.0)
    for corner in range(3):
        coordinate_scale = wp.max(coordinate_scale, wp.max(wp.abs(points[3 * source + corner])))
        coordinate_scale = wp.max(coordinate_scale, wp.max(wp.abs(points[3 * target + corner])))
    return wp.max(radius * 1.0e-6, 4.8e-7 * coordinate_scale)


@wp.func
def _reference_bounds_overlap(points: wp.array[wp.vec3], source: int, target: int, epsilon: float):
    low_a, high_a = wp.vec3(points[3 * source]), wp.vec3(points[3 * source])
    low_b, high_b = wp.vec3(points[3 * target]), wp.vec3(points[3 * target])
    for corner in range(1, 3):
        low_a = wp.min(low_a, points[3 * source + corner])
        high_a = wp.max(high_a, points[3 * source + corner])
        low_b = wp.min(low_b, points[3 * target + corner])
        high_b = wp.max(high_b, points[3 * target + corner])
    overlap = bool(True)
    for axis in range(3):
        if low_a[axis] > high_b[axis] + epsilon or low_b[axis] > high_a[axis] + epsilon:
            overlap = False
    return overlap


@wp.func
def reference_opposing_lips(
    points: wp.array[wp.vec3], normals: wp.array[wp.vec3], source: int, target: int, epsilon: float
):
    """Material-side lock from immutable canonical rest-node coordinates.

    Opposite winding, near coplanarity and overlapping projected triangles
    identify touching lips; bent opposing reference seams also qualify.
    The canonical reference geometry keeps this decision stable
    after bending; a current-position predicate could unlock a tiny crossed
    point and accidentally accept the reversed closest-point direction.
    """
    eligible = (
        _reference_bounds_overlap(points, source, target, epsilon) and wp.dot(normals[source], normals[target]) < -0.999
    )
    origin_a, origin_b = wp.vec3(points[3 * source]), wp.vec3(points[3 * target])
    if eligible:
        for corner in range(3):
            if wp.abs(wp.dot(normals[target], points[3 * source + corner] - origin_b)) > epsilon:
                eligible = False
            if wp.abs(wp.dot(normals[source], points[3 * target + corner] - origin_a)) > epsilon:
                eligible = False
    if eligible:
        # Coplanar SAT distinguishes nearby separate patches from overlapping
        # lips. Boundary touching is admitted within the classification error.
        for face in range(2):
            triangle = source
            if face == 1:
                triangle = target
            for edge in range(3):
                axis = wp.cross(points[3 * triangle + (edge + 1) % 3] - points[3 * triangle + edge], normals[target])
                magnitude = wp.length(axis)
                if magnitude > 1.0e-20:
                    axis /= magnitude
                    low_a, low_b = float(1.0e30), float(1.0e30)
                    high_a, high_b = float(-1.0e30), float(-1.0e30)
                    for corner in range(3):
                        value_a = wp.dot(axis, points[3 * source + corner] - origin_a)
                        value_b = wp.dot(axis, points[3 * target + corner] - origin_a)
                        low_a, high_a = wp.min(low_a, value_a), wp.max(high_a, value_a)
                        low_b, high_b = wp.min(low_b, value_b), wp.max(high_b, value_b)
                    if wp.min(high_a, high_b) - wp.max(low_a, low_b) < -epsilon:
                        eligible = False
    if not eligible and wp.dot(normals[source], normals[target]) < -0.999:
        # A cut made in a deformed configuration can be mildly bent when
        # mapped back into canonical rest geometry. Its touching reference
        # seam and opposing winding still establish a stable outward side.
        eligible = reference_surface_seam(points, normals, source, target, epsilon)
    return eligible


@wp.func
def _material_lip_point_fraction(
    points: wp.array[wp.vec3], displacement: wp.array[wp.vec3], vertex: int, triangle: int, epsilon: float
):
    """Use the outward material plane with an absolute, nonaccumulating budget."""
    a, b, c = wp.vec3(points[3 * triangle]), wp.vec3(points[3 * triangle + 1]), wp.vec3(points[3 * triangle + 2])
    da, db, dc = (
        wp.vec3(displacement[3 * triangle]),
        wp.vec3(displacement[3 * triangle + 1]),
        wp.vec3(displacement[3 * triangle + 2]),
    )
    p, dp = wp.vec3(points[vertex]), wp.vec3(displacement[vertex])
    strict_valid, strict_fraction = moving_triangle_point_fraction(p, dp, a, da, b, db, c, dc, 1.0, epsilon)
    if strict_valid != 0 and strict_fraction == 1.0:
        return strict_valid, strict_fraction
    bounded_valid, bounded_fraction = moving_triangle_point_fraction_with_overlap(
        p, dp, a, da, b, db, c, dc, 1.0, epsilon, 0.25 * epsilon
    )
    return wp.max(strict_valid, bounded_valid), wp.max(strict_fraction, bounded_fraction)


@wp.func
def _material_lip_edge_fraction(
    points: wp.array[wp.vec3], displacement: wp.array[wp.vec3], first: int, second: int, triangle: int, epsilon: float
):
    valid_a, fraction_a = _material_lip_point_fraction(points, displacement, first, triangle, epsilon)
    valid_b, fraction_b = _material_lip_point_fraction(points, displacement, second, triangle, epsilon)
    return valid_a * valid_b, wp.min(fraction_a, fraction_b)


@wp.func
def _material_edge_cross_fraction(
    points: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    reference_points: wp.array[wp.vec3],
    reference_normals: wp.array[wp.vec3],
    a: int,
    b: int,
    c: int,
    d: int,
    target: int,
    epsilon: float,
):
    """Orient the actual moving edge-cross plane by fixed material winding."""
    reference_axis = wp.cross(reference_points[b] - reference_points[a], reference_points[d] - reference_points[c])
    orientation = wp.dot(reference_axis, reference_normals[target])
    valid, fraction = int(0), float(0.0)
    if wp.abs(orientation) > 1.0e-20:
        sign = float(1.0)
        if orientation < 0.0:
            sign = -1.0
        strict_valid, strict_fraction = moving_edge_edge_fraction(
            points[a],
            displacement[a],
            points[b],
            displacement[b],
            points[c],
            displacement[c],
            points[d],
            displacement[d],
            sign,
            epsilon,
            0.0,
        )
        if strict_valid != 0 and strict_fraction == 1.0:
            return strict_valid, strict_fraction
        bounded_valid, bounded_fraction = moving_edge_edge_fraction(
            points[a],
            displacement[a],
            points[b],
            displacement[b],
            points[c],
            displacement[c],
            points[d],
            displacement[d],
            sign,
            epsilon,
            0.25 * epsilon,
        )
        valid = wp.max(strict_valid, bounded_valid)
        fraction = wp.max(strict_fraction, bounded_fraction)
    return valid, fraction


@wp.func
def _reference_plane_side(points: wp.array[wp.vec3], normals: wp.array[wp.vec3], source: int, target: int):
    """Keep a genuinely positive rest-plane gap usable below roundoff scale."""
    normal, anchor = wp.vec3(normals[target]), wp.vec3(points[3 * target])
    source_min, target_min = float(1.0e30), float(1.0e30)
    source_max, target_max = float(-1.0e30), float(-1.0e30)
    for corner in range(3):
        a = wp.dot(normal, points[3 * source + corner] - anchor)
        b = wp.dot(normal, points[3 * target + corner] - anchor)
        source_min, source_max = wp.min(source_min, a), wp.max(source_max, a)
        target_min, target_max = wp.min(target_min, b), wp.max(target_max, b)
    side = float(0.0)
    if source_min > target_max:
        side = 1.0
    elif source_max < target_min:
        side = -1.0
    return side


@wp.func
def _ordered_plane_point_fraction(
    points: wp.array[wp.vec3], displacement: wp.array[wp.vec3], vertex: int, triangle: int, side: float, epsilon: float
):
    valid, fraction = int(0), float(0.0)
    if side != 0.0:
        valid, fraction = moving_triangle_point_fraction(
            points[vertex],
            displacement[vertex],
            points[3 * triangle],
            displacement[3 * triangle],
            points[3 * triangle + 1],
            displacement[3 * triangle + 1],
            points[3 * triangle + 2],
            displacement[3 * triangle + 2],
            side,
            epsilon,
        )
    return valid, fraction


@wp.func
def _plane_fraction(gap: float, closing: float, epsilon: float, overlap: float = 0.0):
    # Each projected vertex-pair gap follows one affine trajectory. Apply
    # this bound to that pair's own gap and closing displacement; combining
    # unrelated support gaps and extreme velocities can freeze safe rotation.
    # Classification tolerance is not an extra closing allowance each step:
    # positive gaps cannot cross, and tolerated negative gaps cannot worsen.
    # Keeping the old signed floor also prevents a tiny accepted crossing
    # from reversing the closest-point axis on the following call.
    fraction = float(1.0)
    budget = wp.max(gap + overlap, 0.0)
    if closing > 0.0 and closing > budget:
        fraction = wp.clamp(0.9 * budget / closing, 0.0, 1.0)
    return fraction


@wp.func
def touching_triangle_separator(
    points: wp.array[wp.vec3], normals: wp.array[wp.vec3], source: int, target: int, epsilon: float
):
    """Return a supported, nontrivial normal for a zero-gap sample.

    Canonical candidate order makes reversed rows choose opposite normals.
    Among valid axes, prefer a large projection span over nearly tangent face
    planes, whose tiny roundoff-scale slopes make poor contact directions.
    """
    first, second = wp.min(source, target), wp.max(source, target)
    anchor = wp.vec3(points[3 * first])
    found, result, best_score = bool(False), wp.vec3(0.0), float(-1.0)
    for candidate in range(17):
        axis = wp.vec3(0.0)
        if candidate < 2:
            triangle = first
            if candidate == 1:
                triangle = second
            axis = wp.vec3(normals[triangle])
        elif candidate < 11:
            edge_a, edge_b = (candidate - 2) // 3, (candidate - 2) % 3
            axis = wp.cross(
                points[3 * first + (edge_a + 1) % 3] - points[3 * first + edge_a],
                points[3 * second + (edge_b + 1) % 3] - points[3 * second + edge_b],
            )
        else:
            triangle = first
            if candidate >= 14:
                triangle = second
            edge = (candidate - 11) % 3
            axis = wp.cross(points[3 * triangle + (edge + 1) % 3] - points[3 * triangle + edge], normals[triangle])
        magnitude = wp.length(axis)
        if magnitude > 1.0e-20:
            axis /= magnitude
            for orientation in range(2):
                normal = axis
                if orientation == 1:
                    normal = -axis
                source_min, source_max = float(1.0e30), float(-1.0e30)
                target_min, target_max = float(1.0e30), float(-1.0e30)
                for corner in range(3):
                    value_a = wp.dot(normal, points[3 * source + corner] - anchor)
                    value_b = wp.dot(normal, points[3 * target + corner] - anchor)
                    source_min, source_max = wp.min(source_min, value_a), wp.max(source_max, value_a)
                    target_min, target_max = wp.min(target_min, value_b), wp.max(target_max, value_b)
                source_span, target_span = source_max - source_min, target_max - target_min
                gap = source_min - target_max
                score = wp.min(source_span, target_span) + 0.01 * (source_span + target_span)
                if gap >= -epsilon and wp.max(source_span, target_span) > epsilon and score > best_score:
                    found, result, best_score = True, normal, score
    return found, result


@wp.func
def reference_surface_seam(
    points: wp.array[wp.vec3], normals: wp.array[wp.vec3], source: int, target: int, epsilon: float
):
    """Identify touching patches separated by their material interiors."""
    found, axis = bool(False), wp.vec3(0.0)
    if _reference_bounds_overlap(points, source, target, epsilon):
        found, axis = touching_triangle_separator(points, normals, source, target, epsilon)
    eligible = bool(False)
    if found:
        anchor = wp.vec3(points[3 * source])
        low_a, low_b = float(1.0e30), float(1.0e30)
        high_a, high_b = float(-1.0e30), float(-1.0e30)
        for corner in range(3):
            value_a = wp.dot(axis, points[3 * source + corner] - anchor)
            value_b = wp.dot(axis, points[3 * target + corner] - anchor)
            low_a, high_a = wp.min(low_a, value_a), wp.max(high_a, value_a)
            low_b, high_b = wp.min(low_b, value_b), wp.max(high_b, value_b)
        gap = low_a - high_b
        eligible = wp.abs(gap) <= epsilon and high_a - low_a + high_b - low_b > 2.0 * epsilon
    return eligible


@wp.func
def _moving_seam_fraction(
    points: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    source: int,
    target: int,
    epsilon: float,
    minimum_gap: float = -1.0e30,
):
    """Certify reference seams against a plane following their moving edges.

    A virtual triangle supplies a continuously rotating separator. Its edges
    interpolate actual endpoint edge vectors and endpoint face normals; the
    resulting plane is only a witness, and every real relative vertex path is
    certified against it. Nine gap bounds share one absolute overlap budget.
    A positive width witness keeps the selected orientation nondegenerate.
    """
    found, fraction = bool(False), float(0.0)
    for candidate in range(15):
        if fraction >= 1.0:
            break
        first, second = source, target
        first_edge, second_edge = candidate // 3, candidate % 3
        if candidate >= 9:
            first = source
            if candidate >= 12:
                first = target
            first_edge = (candidate - 9) % 3
        first_a, first_b = 3 * first + first_edge, 3 * first + (first_edge + 1) % 3
        e1 = points[first_b] - points[first_a]
        de1 = displacement[first_b] - displacement[first_a]
        e2, de2 = wp.vec3(0.0), wp.vec3(0.0)
        if candidate < 9:
            second_a, second_b = 3 * second + second_edge, 3 * second + (second_edge + 1) % 3
            e2 = points[second_b] - points[second_a]
            de2 = displacement[second_b] - displacement[second_a]
        else:
            e2 = wp.vec3(normals[first])
            endpoint_a = points[3 * first] + displacement[3 * first]
            endpoint_b = points[3 * first + 1] + displacement[3 * first + 1]
            endpoint_c = points[3 * first + 2] + displacement[3 * first + 2]
            endpoint_normal = wp.cross(endpoint_b - endpoint_a, endpoint_c - endpoint_a)
            endpoint_length = wp.length(endpoint_normal)
            if endpoint_length > 1.0e-20:
                de2 = endpoint_normal / endpoint_length - e2
        axis = wp.cross(e1, e2)
        magnitude = wp.length(axis)
        if magnitude > 1.0e-20:
            axis /= magnitude
            for orientation in range(2):
                sign = float(1.0)
                if orientation == 1:
                    sign = -1.0
                oriented = sign * axis
                anchor = wp.vec3(points[3 * source])
                low_a, low_b, high_a, high_b = float(1.0e30), float(1.0e30), float(-1.0e30), float(-1.0e30)
                a_lo, a_hi, b_lo, b_hi = int(0), int(0), int(0), int(0)
                for corner in range(3):
                    value_a = wp.dot(oriented, points[3 * source + corner] - anchor)
                    value_b = wp.dot(oriented, points[3 * target + corner] - anchor)
                    if value_a < low_a:
                        a_lo = corner
                    if value_a > high_a:
                        a_hi = corner
                    if value_b < low_b:
                        b_lo = corner
                    if value_b > high_b:
                        b_hi = corner
                    low_a, high_a = wp.min(low_a, value_a), wp.max(high_a, value_a)
                    low_b, high_b = wp.min(low_b, value_b), wp.max(high_b, value_b)
                if (
                    low_a - high_b >= minimum_gap
                    and low_a - high_b >= -epsilon
                    and high_a - low_a + high_b - low_b > 2.0 * epsilon
                ):
                    width = (
                        points[3 * source + a_hi]
                        - points[3 * source + a_lo]
                        + points[3 * target + b_hi]
                        - points[3 * target + b_lo]
                    )
                    width_motion = (
                        displacement[3 * source + a_hi]
                        - displacement[3 * source + a_lo]
                        + displacement[3 * target + b_hi]
                        - displacement[3 * target + b_lo]
                    )
                    width_valid, width_fraction = moving_triangle_point_fraction_with_clearance(
                        width,
                        width_motion,
                        wp.vec3(0.0),
                        wp.vec3(0.0),
                        e1,
                        de1,
                        e2,
                        de2,
                        sign,
                        epsilon,
                        2.0 * epsilon,
                    )
                    if width_valid != 0:
                        plane_valid, plane_fraction = bool(True), width_fraction
                        for source_corner in range(3):
                            for target_corner in range(3):
                                source_index, target_index = 3 * source + source_corner, 3 * target + target_corner
                                gap = points[source_index] - points[target_index]
                                motion = displacement[source_index] - displacement[target_index]
                                gap_valid, gap_fraction = moving_triangle_point_fraction_with_overlap(
                                    gap,
                                    motion,
                                    wp.vec3(0.0),
                                    wp.vec3(0.0),
                                    e1,
                                    de1,
                                    e2,
                                    de2,
                                    sign,
                                    epsilon,
                                    0.25 * epsilon,
                                )
                                if gap_valid == 0:
                                    plane_valid = False
                                plane_fraction = wp.min(plane_fraction, gap_fraction)
                        if plane_valid:
                            found = True
                            fraction = wp.max(fraction, plane_fraction)
    return found, fraction


@wp.func
def _touching_triangle_fraction(
    points: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    source: int,
    target: int,
    epsilon: float,
    minimum_gap: float = -1.0e30,
    bounded_seam: bool = False,
):
    """Choose the least restrictive certified whole-triangle separating plane.

    Face normals, all nine edge cross products, and the six in-plane edge
    normals cover both curved exterior seams and coplanar boundary touching.
    A plane containing both complete triangles cannot certify their separation;
    parallel planes with a positive gap beyond roundoff are valid certificates.
    """
    found, fraction = bool(False), float(0.0)
    anchor = wp.vec3(points[3 * target])
    for candidate in range(17):
        if fraction >= 1.0:
            break
        axis = wp.vec3(0.0)
        if candidate < 2:
            triangle = source
            if candidate == 1:
                triangle = target
            axis = wp.vec3(normals[triangle])
        elif candidate < 11:
            edge_a, edge_b = (candidate - 2) // 3, (candidate - 2) % 3
            axis = wp.cross(
                points[3 * source + (edge_a + 1) % 3] - points[3 * source + edge_a],
                points[3 * target + (edge_b + 1) % 3] - points[3 * target + edge_b],
            )
        else:
            triangle = source
            if candidate >= 14:
                triangle = target
            edge = (candidate - 11) % 3
            axis = wp.cross(points[3 * triangle + (edge + 1) % 3] - points[3 * triangle + edge], normals[triangle])
        length = wp.length(axis)
        if length > 1.0e-20:
            axis /= length
            for orientation in range(2):
                oriented = axis
                if orientation == 1:
                    oriented = -axis
                source_min, source_max = float(1.0e30), float(-1.0e30)
                target_min, target_max = float(1.0e30), float(-1.0e30)
                source_low, source_high, target_low, target_high = int(0), int(0), int(0), int(0)
                for corner in range(3):
                    source_projection = wp.dot(oriented, points[3 * source + corner] - anchor)
                    target_projection = wp.dot(oriented, points[3 * target + corner] - anchor)
                    if source_projection < source_min:
                        source_low = corner
                    if source_projection > source_max:
                        source_high = corner
                    if target_projection < target_min:
                        target_low = corner
                    if target_projection > target_max:
                        target_high = corner
                    source_min = wp.min(source_min, source_projection)
                    source_max = wp.max(source_max, source_projection)
                    target_min = wp.min(target_min, target_projection)
                    target_max = wp.max(target_max, target_projection)
                gap = source_min - target_max
                spread = wp.max(source_max - source_min, target_max - target_min)
                span = source_max - source_min + target_max - target_min
                supported = spread > epsilon or gap > epsilon
                if bounded_seam:
                    supported = span > 2.0 * epsilon or gap > epsilon
                if (gap > minimum_gap or (bounded_seam and gap == minimum_gap)) and gap >= -epsilon and supported:
                    found = True
                    axis_fraction = float(1.0)
                    overlap = float(0.0)
                    if bounded_seam and span > 2.0 * epsilon:
                        overlap = 0.25 * epsilon
                        # Fixed extremal vertices give an affine lower bound
                        # on combined width throughout the accepted path.
                        # Maintaining it prevents an orientation reversal.
                        span_closing = wp.dot(
                            oriented,
                            displacement[3 * source + source_low]
                            - displacement[3 * source + source_high]
                            + displacement[3 * target + target_low]
                            - displacement[3 * target + target_high],
                        )
                        axis_fraction = _plane_fraction(span - 2.0 * epsilon, span_closing, epsilon)
                    for source_corner in range(3):
                        for target_corner in range(3):
                            source_index = 3 * source + source_corner
                            target_index = 3 * target + target_corner
                            vertex_gap = wp.dot(oriented, points[source_index] - points[target_index])
                            vertex_closing = wp.dot(oriented, displacement[target_index] - displacement[source_index])
                            axis_fraction = wp.min(
                                axis_fraction, _plane_fraction(vertex_gap, vertex_closing, epsilon, overlap)
                            )
                    fraction = wp.max(fraction, axis_fraction)
    if bounded_seam and fraction < 1.0:
        moving_valid, moving_fraction = _moving_seam_fraction(
            points, displacement, normals, source, target, epsilon, minimum_gap
        )
        found = found or moving_valid
        fraction = wp.max(fraction, moving_fraction)
    return found, fraction


@wp.func
def _vt_plane(
    normal: wp.vec3,
    p: wp.vec3,
    dp: wp.vec3,
    a: wp.vec3,
    da: wp.vec3,
    b: wp.vec3,
    db: wp.vec3,
    c: wp.vec3,
    dc: wp.vec3,
    epsilon: float,
    strict: bool,
    minimum_gap: float = -1.0e30,
):
    n_length = wp.length(normal)
    valid, fraction, touching = int(0), float(0.0), int(0)
    if n_length > 1.0e-20:
        n = normal / n_length
        target_support = wp.max(0.0, wp.max(wp.dot(n, b - a), wp.dot(n, c - a)))
        gap = wp.dot(n, p - a) - target_support
        if gap > minimum_gap and ((strict and gap > 0.0) or (not strict and gap >= -epsilon)):
            valid = 1
            fraction = wp.min(
                _plane_fraction(wp.dot(n, p - a), wp.dot(n, da - dp), epsilon),
                wp.min(
                    _plane_fraction(wp.dot(n, p - b), wp.dot(n, db - dp), epsilon),
                    _plane_fraction(wp.dot(n, p - c), wp.dot(n, dc - dp), epsilon),
                ),
            )
            if gap <= epsilon:
                touching = 1
    return valid, fraction, touching


@wp.func
def _ee_plane(
    normal: wp.vec3,
    a: wp.vec3,
    da: wp.vec3,
    b: wp.vec3,
    db: wp.vec3,
    c: wp.vec3,
    dc: wp.vec3,
    d: wp.vec3,
    dd: wp.vec3,
    epsilon: float,
    strict: bool,
    minimum_gap: float = -1.0e30,
):
    n_length = wp.length(normal)
    valid, fraction, touching = int(0), float(0.0), int(0)
    if n_length > 1.0e-20:
        n = normal / n_length
        gap = wp.min(wp.dot(n, a - c), wp.dot(n, b - c)) - wp.max(0.0, wp.dot(n, d - c))
        if gap > minimum_gap and ((strict and gap > 0.0) or (not strict and gap >= -epsilon)):
            valid = 1
            fraction = wp.min(
                wp.min(
                    _plane_fraction(wp.dot(n, a - c), wp.dot(n, dc - da), epsilon),
                    _plane_fraction(wp.dot(n, a - d), wp.dot(n, dd - da), epsilon),
                ),
                wp.min(
                    _plane_fraction(wp.dot(n, b - c), wp.dot(n, dc - db), epsilon),
                    _plane_fraction(wp.dot(n, b - d), wp.dot(n, dd - db), epsilon),
                ),
            )
            if gap <= epsilon:
                touching = 1
    return valid, fraction, touching


@wp.func
def _moving_edge_plane_fraction(
    points: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    first: int,
    second: int,
    triangle: int,
    epsilon: float,
):
    a, b, c = wp.vec3(points[3 * triangle]), wp.vec3(points[3 * triangle + 1]), wp.vec3(points[3 * triangle + 2])
    da = wp.vec3(displacement[3 * triangle])
    db = wp.vec3(displacement[3 * triangle + 1])
    dc = wp.vec3(displacement[3 * triangle + 2])
    first_valid, first_fraction = moving_triangle_point_fraction(
        points[first], displacement[first], a, da, b, db, c, dc, 1.0, epsilon
    )
    second_valid, second_fraction = moving_triangle_point_fraction(
        points[second], displacement[second], a, da, b, db, c, dc, 1.0, epsilon
    )
    return first_valid * second_valid, wp.min(first_fraction, second_fraction)


@wp.func
def _segment_pierces_triangle(p: wp.vec3, q: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3, epsilon: float):
    """Detect an actual transverse interior hit; EE handles face boundaries.

    Unclamped double-precision barycentrics distinguish an interior crossing
    from a positive sub-epsilon gap beside an edge. A distance to the clamped
    closest point would incorrectly inflate the face and reject that gap.
    """
    result = False
    bary, parameter = wp.vec3(0.0), float(0.0)
    ab, ac = wp.vec3d(b) - wp.vec3d(a), wp.vec3d(c) - wp.vec3d(a)
    normal = wp.cross(ab, ac)
    magnitude = wp.length(normal)
    if magnitude > wp.float64(1.0e-30):
        start = wp.dot(normal, wp.vec3d(p) - wp.vec3d(a)) / magnitude
        end = wp.dot(normal, wp.vec3d(q) - wp.vec3d(a)) / magnitude
        tolerance = wp.float64(epsilon)
        if (start > tolerance and end < -tolerance) or (start < -tolerance and end > tolerance):
            fraction = start / (start - end)
            offset = wp.vec3d(p) + fraction * (wp.vec3d(q) - wp.vec3d(p)) - wp.vec3d(a)
            denominator = magnitude * magnitude
            second = wp.dot(wp.cross(offset, ac), normal) / denominator
            third = wp.dot(wp.cross(ab, offset), normal) / denominator
            first = wp.float64(1.0) - second - third
            bary = wp.vec3(float(first), float(second), float(third))
            parameter = float(fraction)
            result = first > wp.float64(0.0) and second > wp.float64(0.0) and third > wp.float64(0.0)
    return result, bary, parameter


@wp.kernel(enable_backward=False)
def _check_motion(
    previous: wp.array[wp.vec3],
    trial: wp.array[wp.vec3],
    inverse_mass: wp.array[float],
    node_components: wp.array[int],
    alpha: wp.array[float],
    counters: wp.array[int],
):
    node = wp.tid()
    if node_components[node] >= 0:
        valid = wp.isfinite(inverse_mass[node]) and inverse_mass[node] >= 0.0
        for axis in range(3):
            if (
                not wp.isfinite(previous[node][axis])
                or not wp.isfinite(trial[node][axis])
                or not wp.isfinite(trial[node][axis] - previous[node][axis])
            ):
                valid = False
        if not valid:
            wp.atomic_min(alpha, 0, 0.0)
            wp.atomic_add(counters, 2, 1)


@wp.kernel(enable_backward=False)
def _motion_moments(
    previous: wp.array[wp.vec3],
    trial: wp.array[wp.vec3],
    inverse_mass: wp.array[float],
    node_components: wp.array[int],
    moments: wp.array[wp.vec4d],
    fixed: wp.array[int],
):
    node = wp.tid()
    if node_components[node] >= 0:
        inverse = inverse_mass[node]
        if inverse <= 0.0:
            wp.atomic_max(fixed, 0, 1)
        else:
            mass = wp.float64(1.0) / wp.float64(inverse)
            delta = wp.vec3d(trial[node]) - wp.vec3d(previous[node])
            wp.atomic_add(moments, 0, wp.vec4d(mass * delta[0], mass * delta[1], mass * delta[2], mass))


@wp.kernel(enable_backward=False)
def _common_translation(
    moments: wp.array[wp.vec4d],
    fixed: wp.array[int],
    counters: wp.array[int],
    axes: wp.vec3,
    translation: wp.array[wp.vec3],
    alpha: wp.array[float],
):
    result = wp.vec3(0.0)
    total = moments[0]
    finite = bool(True)
    for component in range(4):
        if not wp.isfinite(total[component]):
            finite = False
    if fixed[0] == 0 and counters[2] == 0 and finite and total[3] > wp.float64(0.0):
        result = wp.cw_mul(
            wp.vec3(float(total[0] / total[3]), float(total[1] / total[3]), float(total[2] / total[3])), axes
        )
        for axis in range(3):
            if not wp.isfinite(result[axis]):
                finite = False
    if not finite:
        wp.atomic_add(counters, 2, 1)
        alpha[0] = 0.0
        result = wp.vec3(0.0)
    translation[0] = result


@wp.kernel(enable_backward=False)
def _map_motion(
    previous: wp.array[wp.vec3],
    trial: wp.array[wp.vec3],
    inverse_mass: wp.array[float],
    nodes: wp.array2d[int],
    weights: wp.array[wp.vec4],
    count: wp.array[int],
    maximum_motion: float,
    translation: wp.array[wp.vec3],
    old_points: wp.array[wp.vec3],
    displacements: wp.array[wp.vec3],
    alpha: wp.array[float],
    counters: wp.array[int],
):
    vertex = wp.tid()
    old, delta = wp.vec3(0.0), wp.vec3(0.0)
    if vertex < 3 * count[0]:
        for k in range(4):
            node, weight = int(nodes[vertex, k]), float(weights[vertex][k])
            old += weight * previous[node]
            if inverse_mass[node] > 0.0:
                delta += weight * (trial[node] - previous[node])
        delta -= translation[0]
        length = wp.length(delta)
        if not wp.isfinite(length):
            wp.atomic_min(alpha, 0, 0.0)
            wp.atomic_add(counters, 2, 1)
        elif length > maximum_motion:
            wp.atomic_min(alpha, 0, maximum_motion / length)
    old_points[vertex] = old
    displacements[vertex] = delta


@wp.kernel(enable_backward=False)
def _triangle_bounds(
    points: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    count: wp.array[int],
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    swept_lower: wp.array[wp.vec3d],
    swept_upper: wp.array[wp.vec3d],
    normals: wp.array[wp.vec3],
    groups: wp.array[int],
):
    triangle = wp.tid()
    lower[triangle] = wp.vec3(1.0e10)
    upper[triangle] = wp.vec3(-1.0e10)
    swept_lower[triangle] = wp.vec3d(wp.float64(1.0))
    swept_upper[triangle] = wp.vec3d(wp.float64(-1.0))
    normals[triangle] = wp.vec3(0.0)
    groups[triangle] = triangle + 1
    if triangle < count[0]:
        groups[triangle] = 0
        a, b, c = wp.vec3(points[3 * triangle]), wp.vec3(points[3 * triangle + 1]), wp.vec3(points[3 * triangle + 2])
        lower[triangle] = wp.min(a, wp.min(b, c))
        upper[triangle] = wp.max(a, wp.max(b, c))
        # A linearly moving triangle is contained in the box of its six
        # old/full-trial corners for every accepted fraction in [0, 1].
        # Form endpoints in double precision to avoid an extra float32
        # rounding of old position plus relative displacement.
        sweep_low, sweep_high = wp.vec3d(lower[triangle]), wp.vec3d(upper[triangle])
        sweep_finite = bool(True)
        for corner in range(3):
            old = wp.vec3d(points[3 * triangle + corner])
            endpoint = old + wp.vec3d(displacement[3 * triangle + corner])
            for axis in range(3):
                if not wp.isfinite(old[axis]) or not wp.isfinite(endpoint[axis]):
                    sweep_finite = False
            sweep_low = wp.min(sweep_low, endpoint)
            sweep_high = wp.max(sweep_high, endpoint)
        if sweep_finite:
            swept_lower[triangle] = sweep_low
            swept_upper[triangle] = sweep_high
        n = wp.cross(b - a, c - a)
        if wp.length(n) > 1.0e-20:
            normals[triangle] = wp.normalize(n)


@wp.func
def _swept_bounds_disjoint(low_a: wp.vec3d, high_a: wp.vec3d, low_b: wp.vec3d, high_b: wp.vec3d, epsilon: float):
    """Certify full-path separation; invalid bounds never permit rejection."""
    valid, disjoint = bool(True), bool(False)
    padding = wp.float64(epsilon)
    for axis in range(3):
        if (
            not wp.isfinite(low_a[axis])
            or not wp.isfinite(high_a[axis])
            or not wp.isfinite(low_b[axis])
            or not wp.isfinite(high_b[axis])
            or low_a[axis] > high_a[axis]
            or low_b[axis] > high_b[axis]
        ):
            valid = False
        if low_a[axis] - padding > high_b[axis] + padding or low_b[axis] - padding > high_a[axis] + padding:
            disjoint = True
    return valid and disjoint


@wp.func
def _record_bound(valid: int, fraction: float, touching: int, source_fraction: float, source_counts: wp.vec3i):
    source_counts[0] += 1
    source_counts[1] += touching
    if valid == 0:
        source_counts[2] += 1
        source_fraction = 0.0
    else:
        source_fraction = wp.min(source_fraction, fraction)
    return source_fraction, source_counts


@wp.kernel(enable_backward=False)
def _guard_pairs(
    bvh: wp.uint64,
    points: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    reference_points: wp.array[wp.vec3],
    reference_normals: wp.array[wp.vec3],
    vertex_ids: wp.array[int],
    nodes: wp.array2d[int],
    weights: wp.array[wp.vec4],
    count: wp.array[int],
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    swept_lower: wp.array[wp.vec3d],
    swept_upper: wp.array[wp.vec3d],
    radius: float,
    alpha: wp.array[float],
    counters: wp.array[int],
):
    source = wp.tid()
    if source >= count[0]:
        return
    # No pair decision reads the evolving global reduction. Accumulate its
    # minimum and exact integer diagnostics locally, then publish once per
    # source triangle rather than contending on four addresses per feature.
    source_fraction = float(1.0)
    source_counts = wp.vec3i(0)
    source_swept_lower, source_swept_upper = wp.vec3d(swept_lower[source]), wp.vec3d(swept_upper[source])
    query = wp.bvh_query_aabb(bvh, lower[source] - wp.vec3(radius), upper[source] + wp.vec3(radius))
    target = int(0)
    while wp.bvh_query_next(query, target):
        if target <= source or target >= count[0]:
            continue
        pair_epsilon = surface_pair_epsilon(points, source, target, radius)
        if _swept_bounds_disjoint(
            source_swept_lower, source_swept_upper, swept_lower[target], swept_upper[target], pair_epsilon
        ):
            continue
        cooriented = wp.dot(normals[source], normals[target]) > 0.999
        opposing = wp.dot(normals[source], normals[target]) < -0.999
        separator_ready, separator_valid = bool(False), bool(False)
        separator_fraction = float(0.0)
        reference_epsilon = surface_pair_epsilon(reference_points, source, target, radius)
        material_lips = reference_opposing_lips(reference_points, reference_normals, source, target, reference_epsilon)
        reference_contact = material_lips or reference_surface_seam(
            reference_points, reference_normals, source, target, reference_epsilon
        )
        # A transverse edge/face intersection can exist even when all six VT
        # and all nine EE distances are positive. Detect it explicitly.
        intersecting = bool(False)
        for direction in range(2):
            first, second = source, target
            if direction == 1:
                first, second = target, source
            a, b, c = wp.vec3(points[3 * second]), wp.vec3(points[3 * second + 1]), wp.vec3(points[3 * second + 2])
            for edge in range(3):
                p_index, q_index = 3 * first + edge, 3 * first + (edge + 1) % 3
                crosses, bary, parameter = _segment_pierces_triangle(
                    points[p_index], points[q_index], a, b, c, pair_epsilon
                )
                if crosses:
                    if not _embedded_et_incident(p_index, q_index, parameter, second, bary, nodes, weights):
                        intersecting = True
        if intersecting:
            # A tolerance-scale seam overlap can cut a nearly perpendicular
            # face deeply while remaining inside the absolute separating-plane
            # budget. Only a complete, width-preserving pair certificate may
            # accept that state; individual feature alternatives cannot bypass
            # this stronger whole-trajectory restriction. Admit initial
            # roundoff within epsilon, but keep the quarter-epsilon trajectory
            # budget: larger initial overlap may only stay fixed or improve.
            bounded_valid, bounded_fraction = bool(False), float(0.0)
            if reference_contact:
                bounded_valid, bounded_fraction = _touching_triangle_fraction(
                    points, displacement, normals, source, target, pair_epsilon, -pair_epsilon, True
                )
            if bounded_valid:
                source_fraction, source_counts = _record_bound(1, bounded_fraction, 1, source_fraction, source_counts)
            else:
                source_counts[2] += 1
                source_fraction = 0.0
            continue
        ordered_forward, ordered_reverse = float(0.0), float(0.0)
        if reference_contact and not material_lips:
            ordered_forward = _reference_plane_side(reference_points, reference_normals, source, target)
            ordered_reverse = _reference_plane_side(reference_points, reference_normals, target, source)
        minimum_gap = float(-1.0e30)
        if reference_contact:
            # A reversed closest-point axis after a tolerated crossing has
            # only a sub-epsilon positive gap. Unoriented alternatives must
            # instead prove a real clearance beyond the classification band.
            minimum_gap = pair_epsilon
        # Both directed VT families; topology IDs exclude only true incidence.
        for direction in range(2):
            first, second = source, target
            if direction == 1:
                first, second = target, source
            a, b, c = wp.vec3(points[3 * second]), wp.vec3(points[3 * second + 1]), wp.vec3(points[3 * second + 2])
            da = wp.vec3(displacement[3 * second])
            db = wp.vec3(displacement[3 * second + 1])
            dc = wp.vec3(displacement[3 * second + 2])
            for corner in range(3):
                vertex = 3 * first + corner
                identity = int(vertex_ids[vertex])
                if (
                    identity == vertex_ids[3 * second]
                    or identity == vertex_ids[3 * second + 1]
                    or identity == vertex_ids[3 * second + 2]
                ):
                    continue
                p, dp = wp.vec3(points[vertex]), wp.vec3(displacement[vertex])
                bary = closest_triangle_barycentric(p, a, b, c)
                separation = p - (bary[0] * a + bary[1] * b + bary[2] * c)
                distance = wp.length(separation)
                if distance < radius:
                    if distance <= pair_epsilon and embedded_vt_incident(vertex, second, bary, nodes, weights):
                        continue
                    # A certified positive gap keeps its closest-point axis,
                    # even if the distance is below the touching tolerance.
                    valid, fraction, touching = _vt_plane(
                        separation, p, dp, a, da, b, db, c, dc, pair_epsilon, True, minimum_gap
                    )
                    if valid == 0 or fraction < 1.0:
                        if not separator_ready:
                            separator_valid, separator_fraction = _touching_triangle_fraction(
                                points, displacement, normals, source, target, pair_epsilon, -1.0e30, reference_contact
                            )
                            separator_ready = True
                        if separator_valid:
                            valid = 1
                            fraction = wp.max(fraction, separator_fraction)
                            touching = 1
                    if (valid == 0 or fraction < 1.0) and (not cooriented or distance > pair_epsilon):
                        face_valid, face_fraction, face_touching = _vt_plane(
                            normals[second],
                            p,
                            dp,
                            a,
                            da,
                            b,
                            db,
                            c,
                            dc,
                            pair_epsilon,
                            distance > pair_epsilon,
                            minimum_gap,
                        )
                        if face_valid != 0:
                            valid = 1
                            fraction = wp.max(fraction, face_fraction)
                            touching = wp.max(touching, face_touching)
                    if (valid == 0 or fraction < 1.0) and distance > pair_epsilon:
                        face_valid, face_fraction, face_touching = _vt_plane(
                            -normals[second], p, dp, a, da, b, db, c, dc, pair_epsilon, True, minimum_gap
                        )
                        if face_valid != 0:
                            valid = 1
                            fraction = wp.max(fraction, face_fraction)
                            touching = wp.max(touching, face_touching)
                    if opposing and not reference_contact and (valid == 0 or fraction < 1.0):
                        moving_valid, moving_fraction = moving_triangle_point_fraction(
                            p, dp, a, da, b, db, c, dc, 1.0, pair_epsilon
                        )
                        if moving_valid != 0:
                            valid = 1
                            fraction = wp.max(fraction, moving_fraction)
                            touching = 1
                    # Once motion and the touching diagnostic are complete,
                    # additional max-of-certificates alternatives cannot
                    # change either the accepted fraction or the counters.
                    if material_lips and (valid == 0 or fraction < 1.0 or touching == 0):
                        material_valid, material_fraction = _material_lip_point_fraction(
                            points, displacement, vertex, second, pair_epsilon
                        )
                        if material_valid != 0:
                            valid = 1
                            fraction = wp.max(fraction, material_fraction)
                            touching = 1
                    elif not material_lips and reference_contact and (valid == 0 or fraction < 1.0 or touching == 0):
                        side = ordered_forward
                        if direction == 1:
                            side = ordered_reverse
                        ordered_valid, ordered_fraction = _ordered_plane_point_fraction(
                            points, displacement, vertex, second, side, pair_epsilon
                        )
                        if ordered_valid != 0:
                            valid = 1
                            fraction = wp.max(fraction, ordered_fraction)
                            touching = 1
                    source_fraction, source_counts = _record_bound(
                        valid, fraction, touching, source_fraction, source_counts
                    )
        for first_edge in range(3):
            a_index, b_index = 3 * source + first_edge, 3 * source + (first_edge + 1) % 3
            a, b = wp.vec3(points[a_index]), wp.vec3(points[b_index])
            da, db = wp.vec3(displacement[a_index]), wp.vec3(displacement[b_index])
            for second_edge in range(3):
                c_index, d_index = 3 * target + second_edge, 3 * target + (second_edge + 1) % 3
                if (
                    vertex_ids[a_index] == vertex_ids[c_index]
                    or vertex_ids[a_index] == vertex_ids[d_index]
                    or vertex_ids[b_index] == vertex_ids[c_index]
                    or vertex_ids[b_index] == vertex_ids[d_index]
                ):
                    continue
                c, d = wp.vec3(points[c_index]), wp.vec3(points[d_index])
                dc, dd = wp.vec3(displacement[c_index]), wp.vec3(displacement[d_index])
                parameters = closest_segment_parameters(a, b, c, d)
                separation = a + parameters[0] * (b - a) - (c + parameters[1] * (d - c))
                distance = wp.length(separation)
                if distance < radius:
                    if distance <= pair_epsilon and embedded_ee_incident(
                        a_index, b_index, c_index, d_index, parameters, nodes, weights
                    ):
                        continue
                    valid, fraction, touching = _ee_plane(
                        separation, a, da, b, db, c, dc, d, dd, pair_epsilon, True, minimum_gap
                    )
                    if valid == 0 or fraction < 1.0:
                        if not separator_ready:
                            separator_valid, separator_fraction = _touching_triangle_fraction(
                                points, displacement, normals, source, target, pair_epsilon, -1.0e30, reference_contact
                            )
                            separator_ready = True
                        if separator_valid:
                            valid = 1
                            fraction = wp.max(fraction, separator_fraction)
                            touching = 1
                    if (valid == 0 or fraction < 1.0) and not cooriented:
                        face_valid, face_fraction, face_touching = _ee_plane(
                            normals[target],
                            a,
                            da,
                            b,
                            db,
                            c,
                            dc,
                            d,
                            dd,
                            pair_epsilon,
                            distance > pair_epsilon,
                            minimum_gap,
                        )
                        if face_valid != 0:
                            valid = 1
                            fraction = wp.max(fraction, face_fraction)
                            touching = wp.max(touching, face_touching)
                        if valid == 0 or fraction < 1.0:
                            face_valid, face_fraction, face_touching = _ee_plane(
                                -normals[source],
                                a,
                                da,
                                b,
                                db,
                                c,
                                dc,
                                d,
                                dd,
                                pair_epsilon,
                                distance > pair_epsilon,
                                minimum_gap,
                            )
                            if face_valid != 0:
                                valid = 1
                                fraction = wp.max(fraction, face_fraction)
                                touching = wp.max(touching, face_touching)
                    if (valid == 0 or fraction < 1.0) and distance > pair_epsilon:
                        # A rounded closest-point axis can leave an almost
                        # zero projected gap even when the true edge gap is
                        # positive. The edge cross axis is an independent
                        # certificate, including when the first was valid.
                        axis = wp.cross(b - a, d - c)
                        if wp.dot(axis, a - c) < 0.0:
                            axis = -axis
                        edge_valid, edge_fraction, edge_touching = _ee_plane(
                            axis, a, da, b, db, c, dc, d, dd, pair_epsilon, True, minimum_gap
                        )
                        if edge_valid != 0:
                            valid = 1
                            fraction = wp.max(fraction, edge_fraction)
                            touching = wp.max(touching, edge_touching)
                    if (valid == 0 or fraction < 1.0) and distance > pair_epsilon:
                        for face in range(2):
                            face_normal = wp.vec3(normals[target])
                            if face == 1:
                                face_normal = wp.vec3(normals[source])
                            for orientation in range(2):
                                axis = face_normal
                                if orientation == 1:
                                    axis = -axis
                                face_valid, face_fraction, face_touching = _ee_plane(
                                    axis, a, da, b, db, c, dc, d, dd, pair_epsilon, True, minimum_gap
                                )
                                if face_valid != 0:
                                    valid = 1
                                    fraction = wp.max(fraction, face_fraction)
                                    touching = wp.max(touching, face_touching)
                    if opposing and not reference_contact and (valid == 0 or fraction < 1.0):
                        moving_valid, moving_fraction = _moving_edge_plane_fraction(
                            points, displacement, a_index, b_index, target, pair_epsilon
                        )
                        reverse_valid, reverse_fraction = _moving_edge_plane_fraction(
                            points, displacement, c_index, d_index, source, pair_epsilon
                        )
                        if moving_valid != 0:
                            valid = 1
                            fraction = wp.max(fraction, moving_fraction)
                            touching = 1
                        if reverse_valid != 0:
                            valid = 1
                            fraction = wp.max(fraction, reverse_fraction)
                            touching = 1
                    if material_lips and (valid == 0 or fraction < 1.0 or touching == 0):
                        if valid == 0 or fraction < 1.0:
                            cross_valid, cross_fraction = _material_edge_cross_fraction(
                                points,
                                displacement,
                                reference_points,
                                reference_normals,
                                a_index,
                                b_index,
                                c_index,
                                d_index,
                                target,
                                pair_epsilon,
                            )
                            if cross_valid != 0:
                                valid = 1
                                fraction = wp.max(fraction, cross_fraction)
                                touching = 1
                        if valid == 0 or fraction < 1.0 or touching == 0:
                            material_valid, material_fraction = _material_lip_edge_fraction(
                                points, displacement, a_index, b_index, target, pair_epsilon
                            )
                            if material_valid != 0:
                                valid = 1
                                fraction = wp.max(fraction, material_fraction)
                                touching = 1
                        if valid == 0 or fraction < 1.0 or touching == 0:
                            reverse_valid, reverse_fraction = _material_lip_edge_fraction(
                                points, displacement, c_index, d_index, source, pair_epsilon
                            )
                            if reverse_valid != 0:
                                valid = 1
                                fraction = wp.max(fraction, reverse_fraction)
                                touching = 1
                    elif not material_lips and reference_contact and (valid == 0 or fraction < 1.0 or touching == 0):
                        valid_a, fraction_a = _ordered_plane_point_fraction(
                            points, displacement, a_index, target, ordered_forward, pair_epsilon
                        )
                        valid_b, fraction_b = _ordered_plane_point_fraction(
                            points, displacement, b_index, target, ordered_forward, pair_epsilon
                        )
                        if valid_a * valid_b != 0:
                            valid = 1
                            fraction = wp.max(fraction, wp.min(fraction_a, fraction_b))
                            touching = 1
                        if valid == 0 or fraction < 1.0 or touching == 0:
                            valid_c, fraction_c = _ordered_plane_point_fraction(
                                points, displacement, c_index, source, ordered_reverse, pair_epsilon
                            )
                            valid_d, fraction_d = _ordered_plane_point_fraction(
                                points, displacement, d_index, source, ordered_reverse, pair_epsilon
                            )
                            if valid_c * valid_d != 0:
                                valid = 1
                                fraction = wp.max(fraction, wp.min(fraction_c, fraction_d))
                                touching = 1
                    source_fraction, source_counts = _record_bound(
                        valid, fraction, touching, source_fraction, source_counts
                    )
    wp.atomic_add(counters, 0, source_counts[0])
    wp.atomic_add(counters, 1, source_counts[1])
    wp.atomic_add(counters, 2, source_counts[2])
    wp.atomic_min(alpha, 0, source_fraction)


@wp.kernel(enable_backward=False)
def _apply_fraction(
    previous: wp.array[wp.vec3],
    inverse_mass: wp.array[float],
    node_components: wp.array[int],
    translation: wp.array[wp.vec3],
    alpha: wp.array[float],
    counters: wp.array[int],
    dt: float,
    trial: wp.array[wp.vec3],
    velocity: wp.array[wp.vec3],
):
    node = wp.tid()
    delta = wp.vec3(0.0)
    if node_components[node] >= 0 and inverse_mass[node] > 0.0 and counters[2] == 0:
        common = wp.vec3(translation[0])
        delta = common + alpha[0] * (trial[node] - previous[node] - common)
    trial[node] = previous[node] + delta
    velocity[node] = (trial[node] - previous[node]) / dt


class CutSelfCollision:
    """Limit FEM trial motion against the current embedded surface topology.

    ``alpha[0]`` scales relative motion about one common mass-weighted
    translation. An active fixed node disables that translation; optional
    axis restrictions preserve compatibility with external fixed obstacles.
    ``counters`` stores
    tested VT/EE pairs, touching pairs, and unresolved/intersecting pairs.
    Pairs certified separate by their complete swept bounds need no feature
    tests and do not contribute to those diagnostic counts.
    No host readback or allocation occurs in :meth:`truncate`.
    """

    def __init__(
        self,
        surface,
        vertex_ids: wp.array,
        inverse_mass: wp.array,
        search_radius: float = 0.03,
        *,
        particle_q=None,
        reference_q=None,
        node_components=None,
        translation_axes=(True, True, True),
    ):
        if not math.isfinite(search_radius) or search_radius <= 0.0:
            raise ValueError("self-collision search_radius must be finite and positive")
        self.surface = surface
        self.vertex_ids = vertex_ids
        self.inverse_mass = inverse_mass
        self.search_radius = float(search_radius)
        self.device = surface.vertex_nodes.device
        self.capacity = surface.components.shape[0]
        self._validate_topology(surface, vertex_ids, inverse_mass)
        self.node_components = node_components
        if self.node_components is None:
            self.node_components = wp.zeros(inverse_mass.shape[0], dtype=int, device=self.device)
        self._validate_components(self.node_components)
        if len(translation_axes) != 3 or any(not isinstance(axis, bool) for axis in translation_axes):
            raise ValueError("translation_axes must contain three booleans")
        self.translation_axes = wp.vec3(*(float(axis) for axis in translation_axes))
        self.translation = wp.zeros(1, dtype=wp.vec3, device=self.device)
        self.mass_displacement = wp.zeros(1, dtype=wp.vec4d, device=self.device)
        self.active_fixed = wp.zeros(1, dtype=int, device=self.device)
        self.reference_q = reference_q
        if self.reference_q is None and particle_q is not None:
            self.reference_q = wp.clone(particle_q)
        if self.reference_q is not None:
            self._validate_reference(self.reference_q)
        self.old_points = wp.zeros(3 * self.capacity, dtype=wp.vec3, device=self.device)
        self.displacements = wp.zeros_like(self.old_points)
        self.lower = wp.zeros(self.capacity, dtype=wp.vec3, device=self.device)
        self.upper = wp.zeros_like(self.lower)
        self.swept_lower = wp.zeros(self.capacity, dtype=wp.vec3d, device=self.device)
        self.swept_upper = wp.zeros_like(self.swept_lower)
        self.normals = wp.zeros_like(self.lower)
        self.reference_points = wp.zeros_like(self.old_points)
        self.reference_normals = wp.zeros_like(self.normals)
        self.groups = wp.array(list(range(1, self.capacity + 1)), dtype=int, device=self.device)
        self.alpha = wp.ones(1, dtype=float, device=self.device)
        self.counters = wp.zeros(3, dtype=int, device=self.device)
        self.bvh = None
        if particle_q is not None:
            self.rebuild(particle_q)
        elif self.capacity:
            self.bvh = wp.Bvh(self.lower, self.upper, groups=self.groups)

    def _validate_topology(self, surface, vertex_ids, inverse_mass):
        if surface.components.shape[0] != self.capacity:
            raise ValueError("Changed surface capacity requires a new CutSelfCollision")
        if vertex_ids.shape != (3 * self.capacity,) or vertex_ids.dtype != wp.int32:
            raise ValueError("vertex_ids must contain one int32 material identity per reserved surface corner")
        if (
            surface.vertex_nodes.device != self.device
            or vertex_ids.device != self.device
            or inverse_mass.device != self.device
        ):
            raise ValueError("self-collision arrays must use the surface device")
        if inverse_mass.dtype != wp.float32 or inverse_mass.ndim != 1:
            raise ValueError("inverse_mass must be a one-dimensional float32 array")

    def _validate_components(self, node_components):
        if (
            node_components.shape != self.inverse_mass.shape
            or node_components.dtype != wp.int32
            or node_components.device != self.device
        ):
            raise ValueError("node_components must label every basis node on the same device; -1 denotes unused nodes")

    def _validate_reference(self, reference_q):
        if (
            reference_q.shape != self.inverse_mass.shape
            or reference_q.dtype != wp.vec3
            or reference_q.device != self.device
        ):
            raise ValueError("material reference positions must match the basis nodes and device")

    def update_topology(
        self,
        surface=None,
        vertex_ids=None,
        inverse_mass=None,
        *,
        particle_q=None,
        reference_q=None,
        node_components=None,
    ):
        """Rebind same-capacity topology; the next truncate refits live geometry.

        In-place surface/count/identity updates require no rebinding. Replacing
        array storage requires recapturing an existing CUDA graph.
        """
        surface = self.surface if surface is None else surface
        vertex_ids = self.vertex_ids if vertex_ids is None else vertex_ids
        inverse_mass = self.inverse_mass if inverse_mass is None else inverse_mass
        self._validate_topology(surface, vertex_ids, inverse_mass)
        self.surface, self.vertex_ids, self.inverse_mass = surface, vertex_ids, inverse_mass
        if node_components is not None:
            self._validate_components(node_components)
            self.node_components = node_components
        if reference_q is not None:
            self._validate_reference(reference_q)
            self.reference_q = reference_q
        if particle_q is not None:
            self.rebuild(particle_q)

    def rebuild(self, particle_q):
        """Rebuild BVH quality and group membership after initialization/cuts.

        Call outside graph capture with the current nodal positions. Inactive
        reserve slots have distinct groups, keeping them out of the active
        surface's spatial tree.
        """
        if self.device.is_capturing:
            raise RuntimeError("Rebuild self-collision topology before CUDA graph capture")
        self.translation.zero_()
        if self.capacity:
            if self.reference_q is None:
                self.reference_q = wp.clone(particle_q)
            self._map_geometry(self.reference_q, self.reference_q)
            wp.copy(self.reference_points, self.old_points)
            wp.copy(self.reference_normals, self.normals)
            self._map_geometry(particle_q, particle_q)
            if self.bvh is None:
                self.bvh = wp.Bvh(self.lower, self.upper, groups=self.groups)
            else:
                self.bvh.rebuild()

    def _map_geometry(self, previous_q, trial_q):
        wp.launch(
            _map_motion,
            3 * self.capacity,
            inputs=[
                previous_q,
                trial_q,
                self.inverse_mass,
                self.surface.vertex_nodes,
                self.surface.weights,
                self.surface.count,
                0.45 * self.search_radius,
                self.translation,
                self.old_points,
                self.displacements,
                self.alpha,
                self.counters,
            ],
            device=self.device,
        )
        wp.launch(
            _triangle_bounds,
            self.capacity,
            inputs=[
                self.old_points,
                self.displacements,
                self.surface.count,
                self.lower,
                self.upper,
                self.swept_lower,
                self.swept_upper,
                self.normals,
                self.groups,
            ],
            device=self.device,
        )

    def truncate(self, previous_q, trial_q, trial_qd, dt):
        """Limit relative motion while preserving eligible common translation."""
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("self-collision timestep must be finite and positive")
        if previous_q.ptr == trial_q.ptr:
            raise ValueError("self-collision requires distinct previous and trial positions")
        self.alpha.fill_(1.0)
        self.counters.zero_()
        wp.launch(
            _check_motion,
            previous_q.shape[0],
            inputs=[previous_q, trial_q, self.inverse_mass, self.node_components, self.alpha, self.counters],
            device=self.device,
        )
        self.mass_displacement.zero_()
        self.active_fixed.zero_()
        wp.launch(
            _motion_moments,
            previous_q.shape[0],
            inputs=[
                previous_q,
                trial_q,
                self.inverse_mass,
                self.node_components,
                self.mass_displacement,
                self.active_fixed,
            ],
            device=self.device,
        )
        wp.launch(
            _common_translation,
            1,
            inputs=[
                self.mass_displacement,
                self.active_fixed,
                self.counters,
                self.translation_axes,
                self.translation,
                self.alpha,
            ],
            device=self.device,
        )
        if self.capacity:
            self._map_geometry(previous_q, trial_q)
            self.bvh.refit()
            wp.launch(
                _guard_pairs,
                self.capacity,
                inputs=[
                    self.bvh.id,
                    self.old_points,
                    self.displacements,
                    self.normals,
                    self.reference_points,
                    self.reference_normals,
                    self.vertex_ids,
                    self.surface.vertex_nodes,
                    self.surface.weights,
                    self.surface.count,
                    self.lower,
                    self.upper,
                    self.swept_lower,
                    self.swept_upper,
                    self.search_radius,
                    self.alpha,
                    self.counters,
                ],
                device=self.device,
            )
        wp.launch(
            _apply_fraction,
            previous_q.shape[0],
            inputs=[
                previous_q,
                self.inverse_mass,
                self.node_components,
                self.translation,
                self.alpha,
                self.counters,
                dt,
                trial_q,
                trial_qd,
            ],
            device=self.device,
        )
        return self.alpha
