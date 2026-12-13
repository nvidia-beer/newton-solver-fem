# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Embedded vertex/face and edge/edge penalty samples for cut surfaces.

Each triangle contributes three vertex and three edge quadrature samples.
The nearest eligible feature supplies each force row. The separate displacement
guard visits every nearby primitive pair; force sampling is not its safety test.
"""

import warp as wp

from .self_collision import (
    closest_segment_parameters,
    closest_triangle_barycentric,
    embedded_ee_incident,
    embedded_vt_incident,
    reference_opposing_lips,
    surface_pair_epsilon,
    touching_triangle_separator,
)


@wp.kernel(enable_backward=False)
def surface_contact_rows(
    bvh: wp.uint64,
    nodes: wp.array2d[int],
    weights: wp.array[wp.vec4],
    vertex_ids: wp.array[int],
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    reference_points: wp.array[wp.vec3],
    reference_normals: wp.array[wp.vec3],
    areas: wp.array[float],
    count: wp.array[int],
    row_offset: int,
    radius: float,
    thickness: float,
    density: float,
    indices: wp.array2d[int],
    coefficients: wp.array2d[float],
    contact_normals: wp.array[wp.vec3],
    gaps: wp.array[float],
    stiffness: wp.array[float],
):
    sample = wp.tid()
    source, feature = sample // 6, sample % 6
    if source >= count[0] or areas[source] <= 0.0:
        return
    source_a = 3 * source + feature % 3
    source_b = 3 * source + (feature + 1) % 3
    p = wp.vec3(points[source_a])
    q = wp.vec3(points[source_a])
    if feature >= 3:
        q = wp.vec3(points[source_b])
    query = wp.bvh_query_aabb(bvh, wp.min(p, q) - wp.vec3(radius), wp.max(p, q) + wp.vec3(radius))
    candidate, target, target_edge = int(0), int(-1), int(0)
    best = radius * radius
    barycentric = wp.vec3(0.0)
    parameters = wp.vec2(0.0)
    normal_best = wp.vec3(0.0)
    while wp.bvh_query_next(query, candidate):
        if candidate >= count[0] or candidate == source or areas[candidate] <= 0.0:
            continue
        epsilon = surface_pair_epsilon(points, source, candidate, radius)
        material_ready, material_lips = bool(False), bool(False)
        separator_ready, separator_valid = bool(False), bool(False)
        separator_normal = wp.vec3(0.0)
        if feature < 3:
            incident = False
            for corner in range(3):
                if vertex_ids[source_a] == vertex_ids[3 * candidate + corner]:
                    incident = True
            if not incident:
                # One name per statement: a tuple assignment binds a pointer to the array element, and Warp
                # cannot merge two such pointers held by one name (the edge branch below reuses a and b).
                a = points[3 * candidate]
                b = points[3 * candidate + 1]
                c = points[3 * candidate + 2]
                bary = closest_triangle_barycentric(p, a, b, c)
                delta = p - (bary[0] * a + bary[1] * b + bary[2] * c)
                distance = wp.dot(delta, delta)
                if distance >= best:
                    continue
                contact_normal = wp.vec3(0.0)
                if distance <= epsilon * epsilon:
                    if embedded_vt_incident(source_a, candidate, bary, nodes, weights):
                        continue
                    reference_epsilon = surface_pair_epsilon(reference_points, source, candidate, radius)
                    material_lips = reference_opposing_lips(
                        reference_points, reference_normals, source, candidate, reference_epsilon
                    )
                    if material_lips:
                        contact_normal = wp.vec3(normals[candidate])
                    else:
                        separator_valid, separator_normal = touching_triangle_separator(
                            points, normals, source, candidate, epsilon
                        )
                    if not material_lips and separator_valid:
                        contact_normal = separator_normal
                    elif not material_lips and wp.dot(normals[source], normals[candidate]) < -0.999:
                        contact_normal = wp.vec3(normals[candidate])
                    elif not material_lips:
                        continue
                else:
                    contact_normal = delta / wp.sqrt(distance)
                if distance < best:
                    target, best, barycentric, normal_best = candidate, distance, bary, contact_normal
        else:
            for edge in range(3):
                target_a, target_b = 3 * candidate + edge, 3 * candidate + (edge + 1) % 3
                incident = (
                    vertex_ids[source_a] == vertex_ids[target_a]
                    or vertex_ids[source_a] == vertex_ids[target_b]
                    or vertex_ids[source_b] == vertex_ids[target_a]
                    or vertex_ids[source_b] == vertex_ids[target_b]
                )
                if not incident:
                    a = points[target_a]
                    b = points[target_b]
                    uv = closest_segment_parameters(p, q, a, b)
                    delta = p + uv[0] * (q - p) - a - uv[1] * (b - a)
                    distance = wp.dot(delta, delta)
                    if distance >= best:
                        continue
                    contact_normal = wp.vec3(0.0)
                    if distance <= epsilon * epsilon:
                        if embedded_ee_incident(source_a, source_b, target_a, target_b, uv, nodes, weights):
                            continue
                        if not material_ready:
                            reference_epsilon = surface_pair_epsilon(reference_points, source, candidate, radius)
                            material_lips = reference_opposing_lips(
                                reference_points, reference_normals, source, candidate, reference_epsilon
                            )
                            material_ready = True
                        if material_lips:
                            contact_normal = wp.vec3(normals[candidate])
                        elif not separator_ready:
                            separator_valid, separator_normal = touching_triangle_separator(
                                points, normals, source, candidate, epsilon
                            )
                            separator_ready = True
                        if not material_lips and separator_valid:
                            contact_normal = separator_normal
                        elif not material_lips and wp.dot(normals[source], normals[candidate]) < -0.999:
                            contact_normal = wp.vec3(normals[candidate])
                        elif not material_lips:
                            continue
                    else:
                        contact_normal = delta / wp.sqrt(distance)
                    if distance < best:
                        target, target_edge, best = candidate, edge, distance
                        parameters, normal_best = uv, contact_normal
    if target < 0:
        return
    row = row_offset + sample
    for slot in range(24):
        indices[row, slot] = 0
        coefficients[row, slot] = 0.0
    if feature < 3:
        for k in range(4):
            indices[row, k] = nodes[source_a, k]
            coefficients[row, k] = weights[source_a][k]
        for corner in range(3):
            for k in range(4):
                slot = 4 + 4 * corner + k
                indices[row, slot] = nodes[3 * target + corner, k]
                coefficients[row, slot] = -barycentric[corner] * weights[3 * target + corner][k]
    else:
        for endpoint in range(2):
            source_vertex = 3 * source + (feature + endpoint) % 3
            target_vertex = 3 * target + (target_edge + endpoint) % 3
            wa, wb = 1.0 - parameters[0], 1.0 - parameters[1]
            if endpoint == 1:
                wa, wb = parameters[0], parameters[1]
            for k in range(4):
                indices[row, 4 * endpoint + k] = nodes[source_vertex, k]
                coefficients[row, 4 * endpoint + k] = wa * weights[source_vertex][k]
                indices[row, 8 + 4 * endpoint + k] = nodes[target_vertex, k]
                coefficients[row, 8 + 4 * endpoint + k] = -wb * weights[target_vertex][k]
    distance = wp.sqrt(best)
    contact_normals[row] = normal_best
    gaps[row] = distance - thickness
    # Six samples per face, with the opposite side also contributing samples.
    stiffness[row] = density * areas[source] / 12.0
