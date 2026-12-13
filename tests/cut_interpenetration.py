# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Measure how far the cut body of ``example_linear_fem_baymax_cut`` has passed through itself.

``measure(example, cache)`` downloads the state of an ``Example``, stepped by either of its solvers, and
measures three things on the host in float64:

``material``
    Surface vertices that lie inside a fragment of material they are not part of. The cut model keeps one
    clipped convex fragment per piece of a tetrahedron. A surface vertex at the world point ``p`` is mapped
    through the affine field of every fragment whose world box holds ``p`` to reference coordinates ``X`` of
    that fragment, and it counts when ``X`` is inside that one fragment by more than ``cell_tolerance``. A
    vertex within ``cell_tolerance`` of a face, an edge or a corner that fragments share is inside none of
    them by that margin and is not counted, although it is inside the material: the count is a lower bound,
    and the edges of such a vertex show under ``piercing``. Its depth is the distance
    in the reference configuration from ``X`` to the nearest boundary triangle of the body, exterior or cut
    face: how far under its own skin the material is that the vertex has reached. The two faces of a cut
    coincide in the reference, so no face has to be chosen. ``world_depth`` is the length of that reference
    offset after the deformation gradient of the fragment, the same depth in the current configuration. A
    vertex of an intact body sits on the boundary of every fragment that holds it, at depth zero, so no list
    of incident fragments is needed.

``piercing``
    Surface edges that pass through a surface triangle with which they share no material vertex: both ends
    farther than ``side_tolerance`` from the plane of the triangle, on opposite sides, and the crossing
    strictly inside the triangle. Crossings in which edge and triangle interpolate the same material point,
    with equal summed node weights to 1e-6, are left out. ``near_end_depth`` is the distance of the nearer
    edge end to the plane.

``floor``
    The lowest surface point, negative below the floor at z = 0.

Surface vertices are identified as the cutting code identifies them, by equal node bindings
(``build_surface_vertex_ids``), so the two faces of a cut stay distinct. That identification is a host loop
of some tenths of a second per topology and is kept in the cache until the next accepted cut.
"""

import numpy as np
import warp as wp

from newton_solver_fem._src.cutting.contact_topology import build_surface_vertex_ids

# Depths [mm] above which the surface vertices inside foreign material are counted.
DEPTH_THRESHOLDS_MM = (0.001, 0.01, 0.1, 1.0)
# A vertex counts for the depth statistics and the classes when it is deeper than this [mm].
REPORTED_DEPTH_MM = 0.01
# Search radius of the closest boundary triangle in the reference configuration [m], beyond any body here.
_REFERENCE_SEARCH_RADIUS = 10.0
# Padding of the triangle boxes of the piercing search [m].
_BOX_PADDING = 1.0e-5


@wp.kernel(enable_backward=False)
def _closest_boundary(
    mesh: wp.uint64,
    queries: wp.array[wp.vec3],
    radius: float,
    reference_distance: wp.array[float],
    closest_point: wp.array[wp.vec3],
):
    i = wp.tid()
    reference_distance[i] = -1.0
    closest_point[i] = queries[i]
    result = wp.mesh_query_point_no_sign(mesh, queries[i], radius)
    if result.result:
        closest = wp.mesh_eval_position(mesh, result.face, result.u, result.v)
        reference_distance[i] = wp.length(queries[i] - closest)
        closest_point[i] = closest


@wp.kernel(enable_backward=False)
def _edge_triangle_piercings(
    bvh: wp.uint64,
    points: wp.array[wp.vec3d],
    vertex_ids: wp.array[int],
    edge_a: wp.array[int],
    edge_b: wp.array[int],
    triangle_count: int,
    tolerance: wp.float64,
    padding: float,
    capacity: int,
    hit_count: wp.array[int],
    hit_index: wp.array2d[int],
    hit_value: wp.array2d[wp.float64],
):
    edge = wp.tid()
    ia, ib = edge_a[edge], edge_b[edge]
    p, q = points[ia], points[ib]
    lower = wp.vec3(wp.min(p, q)) - wp.vec3(padding)
    upper = wp.vec3(wp.max(p, q)) + wp.vec3(padding)
    query = wp.bvh_query_aabb(bvh, lower, upper)
    triangle = int(0)
    while wp.bvh_query_next(query, triangle):
        if triangle >= triangle_count:
            continue
        shared = bool(False)
        for corner in range(3):
            identity = vertex_ids[3 * triangle + corner]
            if identity == vertex_ids[ia] or identity == vertex_ids[ib]:
                shared = True
        if shared:
            continue
        a, b, c = points[3 * triangle], points[3 * triangle + 1], points[3 * triangle + 2]
        ab, ac = b - a, c - a
        normal = wp.cross(ab, ac)
        magnitude = wp.length(normal)
        if magnitude <= wp.float64(1.0e-30):
            continue
        start = wp.dot(normal, p - a) / magnitude
        end = wp.dot(normal, q - a) / magnitude
        if (start > tolerance and end < -tolerance) or (start < -tolerance and end > tolerance):
            fraction = start / (start - end)
            offset = p + fraction * (q - p) - a
            denominator = magnitude * magnitude
            second = wp.dot(wp.cross(offset, ac), normal) / denominator
            third = wp.dot(wp.cross(ab, offset), normal) / denominator
            first = wp.float64(1.0) - second - third
            if first > wp.float64(0.0) and second > wp.float64(0.0) and third > wp.float64(0.0):
                slot = wp.atomic_add(hit_count, 0, 1)
                if slot < capacity:
                    hit_index[slot, 0] = edge
                    hit_index[slot, 1] = triangle
                    hit_value[slot, 0] = fraction
                    hit_value[slot, 1] = first
                    hit_value[slot, 2] = second
                    hit_value[slot, 3] = third
                    hit_value[slot, 4] = start
                    hit_value[slot, 5] = end


class FragmentGeometry:
    """What ``measure`` needs of the topology of an example, downloaded once per accepted cut.

    For the ``n`` fragments in use: the barycentric coordinates of their corners in their tetrahedron, the rest
    corners of that tetrahedron [m], the outward reference planes of their faces and their material piece; for
    the surface, the identity of every triangle corner. One object serves one run of an example: after
    ``Example.reset`` take a new one.
    """

    def __init__(self):
        self.key = None

    def refresh(self, example):
        """Download the topology of ``example`` unless it is the one already held."""
        key = (example.cut_revision, example.fragment_count)
        if key == self.key:
            return
        self.key = key
        n = example.fragment_count
        geometry = example.cutter.geometry
        self.parent = geometry.parent.numpy()[:n].copy()
        vertex_count = geometry.vertex_count.numpy()[:n]
        face_count = geometry.face_count.numpy()[:n]
        max_vertices, max_faces = int(vertex_count.max()), int(face_count.max())
        # Barycentric coordinates of the corners of every fragment in its tetrahedron, shape (n, V, 4).
        self.bary = geometry.vertices.numpy()[:n, :max_vertices].astype(np.float64)
        face_size = geometry.face_size.numpy()[:n, :max_faces]
        max_size = int(face_size.max())
        faces = geometry.faces.numpy()[:n, :max_faces, :max_size]
        self.vertex_mask = np.arange(max_vertices)[None, :] < vertex_count[:, None]
        rest = np.asarray(example.reference_positions, dtype=np.float64)
        elements = np.asarray(example.reference_elements)
        # Rest corners [m] of the tetrahedron of every fragment, shape (n, 4, 3).
        self.rest_corners = rest[elements[self.parent]]
        reference = np.einsum("nvk,nkc->nvc", self.bary, self.rest_corners)
        polygon = reference[np.arange(n)[:, None, None], faces]
        in_polygon = np.arange(max_size)[None, None, :] < face_size[:, :, None]
        spokes = polygon - polygon[:, :, :1]
        fan = np.cross(spokes[:, :, 1:-1], spokes[:, :, 2:])
        fan *= in_polygon[:, :, 2:, None]
        normal = fan.sum(axis=2)
        length = np.linalg.norm(normal, axis=2)
        valid = (np.arange(max_faces)[None, :] < face_count[:, None]) & (length > 1.0e-30)
        unit = np.where(valid[..., None], normal / np.where(length > 1.0e-30, length, 1.0)[..., None], 0.0)
        offset = -np.einsum("nfc,nfc->nf", unit, polygon[:, :, 0])
        centroid = (reference * self.vertex_mask[..., None]).sum(axis=1) / vertex_count[:, None]
        flip = np.einsum("nfc,nc->nf", unit, centroid) + offset > 0.0
        unit[flip] *= -1.0
        offset[flip] *= -1.0
        # Outward unit normals and offsets [m] of the face planes in the reference, shapes (n, F, 3) and (n, F).
        # A face that does not exist never excludes a point.
        self.plane_normal = unit
        self.plane_offset = np.where(valid, offset, -np.inf)
        self.components = example.cutter.material_components.numpy()[:n].copy()
        count = example._surface_count
        # One integer per triangle corner, shape (3 T,): equal for corners bound to the same nodes and weights.
        self.vertex_ids = build_surface_vertex_ids(example.surface, count)[: 3 * count]


def _grid_pairs(points, lower, upper):
    """Return the index pairs (point, box) of the points [m] that lie in a box, through a uniform grid."""
    extent = upper - lower
    cell = max(2.0 * float(np.median(extent)), 0.25 * float(extent.max()), 1.0e-4)
    origin = lower.min(axis=0)
    first = np.floor((lower - origin) / cell).astype(np.int64)
    span = np.floor((upper - origin) / cell).astype(np.int64) - first
    shape = tuple((first + span).max(axis=0) + 1)
    keys, owners = [], []
    for step in np.ndindex(*(span.max(axis=0) + 1)):
        touching = np.flatnonzero(np.all(span >= step, axis=1))
        keys.append(np.ravel_multi_index((first[touching] + step).T, shape))
        owners.append(touching)
    keys, owners = np.concatenate(keys), np.concatenate(owners)
    order = np.argsort(keys, kind="stable")
    keys, owners = keys[order], owners[order]
    cells = np.floor((points - origin) / cell).astype(np.int64)
    inside = np.all((cells >= 0) & (cells < np.asarray(shape)), axis=1)
    index = np.flatnonzero(inside)
    point_keys = np.ravel_multi_index(cells[index].T, shape)
    start, stop = np.searchsorted(keys, point_keys, "left"), np.searchsorted(keys, point_keys, "right")
    count = stop - start
    point = np.repeat(index, count)
    box = owners[np.arange(count.sum()) + np.repeat(start - (np.cumsum(count) - count), count)]
    near = np.all((points[point] >= lower[box]) & (points[point] <= upper[box]), axis=1)
    return point[near], box[near]


def _statistics(values_mm):
    values = np.asarray(values_mm, dtype=np.float64)
    if not len(values):
        return {"count": 0, "max_mm": 0.0, "p95_mm": 0.0, "median_mm": 0.0}
    return {
        "count": len(values),
        "max_mm": float(values.max()),
        "p95_mm": float(np.percentile(values, 95)),
        "median_mm": float(np.median(values)),
    }


def measure(example, cache, *, cell_tolerance=1.0e-6, side_tolerance=5.0e-7, hit_capacity=1 << 21):
    """Return the interpenetration of ``example.state_0`` as plain numbers; depths in millimetres.

    Args:
        example: An ``Example`` of ``example_linear_fem_baymax_cut``, with either solver.
        cache: The ``FragmentGeometry`` of this run of the example.
        cell_tolerance: A vertex is inside a fragment when it is this far [m] inside all its faces.
        side_tolerance: The ends of a piercing edge are farther than this [m] from the plane of the triangle.
        hit_capacity: Crossings kept from the search; more set ``piercing["buffer_overflow"]``.

    Returns:
        A dict of ``fragments`` and ``pieces`` (counts), ``material``, ``piercing`` and ``floor`` as the module
        describes them. ``material`` counts the surface vertices deeper than each of ``DEPTH_THRESHOLDS_MM``
        and gives, over those deeper than ``REPORTED_DEPTH_MM``, the statistics of the depth in the reference
        and in the world and the classes cut-face or exterior vertex, in its own or in another piece.
    """
    device = example.device
    cache.refresh(example)
    n, count = example.fragment_count, example._surface_count
    q = example.state_0.particle_q.numpy().astype(np.float64)
    corners = q[example.model.tet_indices.numpy()[:n]]
    world = np.einsum("nvk,nkc->nvc", cache.bary, corners)
    lower = np.where(cache.vertex_mask[..., None], world, np.inf).min(axis=1)
    upper = np.where(cache.vertex_mask[..., None], world, -np.inf).max(axis=1)

    surface = example.surface
    nodes = surface.vertex_nodes.numpy()[: 3 * count]
    weights = surface.weights.numpy()[: 3 * count].astype(np.float64)
    points = np.einsum("vk,vkc->vc", weights, q[nodes])
    ids = cache.vertex_ids
    kinds = surface.kind.numpy()[:count]
    triangle_components = surface.components.numpy()[:count]
    owners = surface.fragments.numpy()[:count]
    _, first, inverse = np.unique(ids, return_index=True, return_inverse=True)
    vertices = points[first]
    vertex_cut = np.zeros(len(first), dtype=bool)
    np.logical_or.at(vertex_cut, inverse.reshape(-1), np.repeat(kinds == 2, 3))
    vertex_component = triangle_components[first // 3]

    # Surface vertices inside fragments.
    vertex, fragment = _grid_pairs(vertices, lower, upper)
    hits_vertex, hits_fragment, hits_reference, hits_cell = [], [], [], []
    for begin in range(0, len(vertex), 200_000):
        v, f = vertex[begin : begin + 200_000], fragment[begin : begin + 200_000]
        base = corners[f, 0]
        edges = corners[f, 1:] - base[:, None]
        determinant = np.linalg.det(edges)
        usable = np.abs(determinant) > 1.0e-30
        v, f, base, edges = v[usable], f[usable], base[usable], edges[usable]
        local = np.linalg.solve(edges.transpose(0, 2, 1), (vertices[v] - base)[..., None])[..., 0]
        bary = np.concatenate((1.0 - local.sum(axis=1, keepdims=True), local), axis=1)
        within = bary.min(axis=1) > -1.0e-9
        v, f, bary = v[within], f[within], bary[within]
        reference = np.einsum("nk,nkc->nc", bary, cache.rest_corners[f])
        side = np.einsum("nfc,nc->nf", cache.plane_normal[f], reference) + cache.plane_offset[f]
        depth = -side.max(axis=1)
        inside = depth > cell_tolerance
        hits_vertex.append(v[inside])
        hits_fragment.append(f[inside])
        hits_reference.append(reference[inside])
        hits_cell.append(depth[inside])
    if hits_vertex:
        hits_vertex, hits_fragment = np.concatenate(hits_vertex), np.concatenate(hits_fragment)
        hits_reference, hits_cell = np.concatenate(hits_reference), np.concatenate(hits_cell)

    material = {"surface_vertices": len(first), "pairs": len(hits_vertex)}
    reference_depth = np.zeros(len(first))
    world_depth = np.zeros(len(first))
    other_piece = np.zeros(len(first), dtype=bool)
    if len(hits_vertex):
        usable = np.flatnonzero(surface.reference_area.numpy()[:count] > 0.0)
        rest_points = np.einsum("vk,vkc->vc", weights, cache.rest_corners[np.repeat(owners, 3)])
        corner_index = (3 * usable[:, None] + np.arange(3)).ravel()
        mesh = wp.Mesh(
            points=wp.array(rest_points[corner_index].astype(np.float32), dtype=wp.vec3, device=device),
            indices=wp.array(np.arange(len(corner_index), dtype=np.int32), dtype=int, device=device),
        )
        distance = wp.zeros(len(hits_vertex), dtype=float, device=device)
        closest = wp.zeros(len(hits_vertex), dtype=wp.vec3, device=device)
        queries = hits_reference.astype(np.float32)
        wp.launch(
            _closest_boundary,
            dim=len(hits_vertex),
            inputs=[mesh.id, wp.array(queries, dtype=wp.vec3, device=device), _REFERENCE_SEARCH_RADIUS],
            outputs=[distance, closest],
            device=device,
        )
        distance = distance.numpy().astype(np.float64)
        # The reference offset to the boundary, carried through the affine field of the fragment that holds
        # the vertex.
        offset = queries.astype(np.float64) - closest.numpy().astype(np.float64)
        rest_edges = cache.rest_corners[hits_fragment, 1:] - cache.rest_corners[hits_fragment, :1]
        world_edges = corners[hits_fragment, 1:] - corners[hits_fragment, :1]
        local = np.linalg.solve(rest_edges.transpose(0, 2, 1), offset[..., None])[..., 0]
        image = np.linalg.norm(np.einsum("nk,nkc->nc", local, world_edges), axis=1)
        found = distance >= 0.0
        np.maximum.at(reference_depth, hits_vertex, np.where(found, distance, hits_cell))
        np.maximum.at(world_depth, hits_vertex, np.where(found, image, 0.0))
        np.logical_or.at(other_piece, hits_vertex, cache.components[hits_fragment] != vertex_component[hits_vertex])
    depth_mm = 1000.0 * reference_depth
    for threshold in DEPTH_THRESHOLDS_MM:
        material[f"vertices_deeper_than_{threshold:g}_mm"] = int(np.count_nonzero(depth_mm > threshold))
    selected = depth_mm > REPORTED_DEPTH_MM
    material["reference_depth"] = _statistics(depth_mm[selected])
    material["world_depth"] = _statistics(1000.0 * world_depth[selected])
    material[f"classes_deeper_than_{REPORTED_DEPTH_MM:g}_mm"] = {
        "cut_face_vertex_in_other_piece": int(np.count_nonzero(selected & vertex_cut & other_piece)),
        "cut_face_vertex_in_own_piece": int(np.count_nonzero(selected & vertex_cut & ~other_piece)),
        "exterior_vertex_in_other_piece": int(np.count_nonzero(selected & ~vertex_cut & other_piece)),
        "exterior_vertex_in_own_piece": int(np.count_nonzero(selected & ~vertex_cut & ~other_piece)),
    }
    material["cut_face_vertices"] = int(np.count_nonzero(vertex_cut))

    # Surface edges through surface triangles.
    triangle = np.repeat(np.arange(count), 3)
    edge_a = np.arange(3 * count)
    edge_b = 3 * triangle + (edge_a + 1) % 3
    low_id, high_id = np.minimum(ids[edge_a], ids[edge_b]), np.maximum(ids[edge_a], ids[edge_b])
    _, unique_edges = np.unique(low_id.astype(np.int64) * (int(ids.max()) + 1) + high_id, return_index=True)
    unique_edges = unique_edges[low_id[unique_edges] != high_id[unique_edges]]
    edge_a, edge_b = edge_a[unique_edges], edge_b[unique_edges]
    triangles = points.reshape(count, 3, 3)
    bvh = wp.Bvh(
        wp.array((triangles.min(axis=1) - _BOX_PADDING).astype(np.float32), dtype=wp.vec3, device=device),
        wp.array((triangles.max(axis=1) + _BOX_PADDING).astype(np.float32), dtype=wp.vec3, device=device),
    )
    hit_count = wp.zeros(1, dtype=int, device=device)
    hit_index = wp.zeros((hit_capacity, 2), dtype=int, device=device)
    hit_value = wp.zeros((hit_capacity, 6), dtype=wp.float64, device=device)
    wp.launch(
        _edge_triangle_piercings,
        dim=len(edge_a),
        inputs=[
            bvh.id,
            wp.array(points, dtype=wp.vec3d, device=device),
            wp.array(ids, dtype=int, device=device),
            wp.array(edge_a.astype(np.int32), dtype=int, device=device),
            wp.array(edge_b.astype(np.int32), dtype=int, device=device),
            count,
            wp.float64(side_tolerance),
            _BOX_PADDING,
            hit_capacity,
        ],
        outputs=[hit_count, hit_index, hit_value],
        device=device,
    )
    found = int(hit_count.numpy()[0])
    kept = min(found, hit_capacity)
    index, value = hit_index.numpy()[:kept], hit_value.numpy()[:kept]
    if kept:
        # Leave out the crossings at one material point: edge and triangle interpolate the same nodes there.
        a, b, t = edge_a[index[:, 0]], edge_b[index[:, 0]], index[:, 1]
        slots = np.concatenate([nodes[a], nodes[b], nodes[3 * t], nodes[3 * t + 1], nodes[3 * t + 2]], axis=1)
        signed = np.concatenate(
            [
                (1.0 - value[:, :1]) * weights[a],
                value[:, :1] * weights[b],
                -value[:, 1:2] * weights[3 * t],
                -value[:, 2:3] * weights[3 * t + 1],
                -value[:, 3:4] * weights[3 * t + 2],
            ],
            axis=1,
        )
        incident = np.empty(kept, dtype=bool)
        for begin in range(0, kept, 100_000):
            part = slice(begin, begin + 100_000)
            same = slots[part, :, None] == slots[part, None, :]
            incident[part] = np.abs(np.einsum("njk,nk->nj", same, signed[part])).max(axis=1) <= 1.0e-6
        index, value = index[~incident], value[~incident]
    crossing_edge, crossed = edge_a[index[:, 0]], index[:, 1]
    near = 1000.0 * np.minimum(np.abs(value[:, 4]), np.abs(value[:, 5]))
    far = 1000.0 * np.maximum(np.abs(value[:, 4]), np.abs(value[:, 5]))
    between_pieces = triangle_components[crossing_edge // 3] != triangle_components[crossed]
    piercing = {
        "surface_edges": len(edge_a),
        "surface_triangles": count,
        "edge_triangle_crossings": len(index),
        "between_pieces": int(np.count_nonzero(between_pieces)),
        "within_one_piece": int(len(index) - np.count_nonzero(between_pieces)),
        "pierced_triangles": len(np.unique(crossed)),
        "near_end_depth": _statistics(near),
        "far_end_depth": _statistics(far),
        "buffer_overflow": found > hit_capacity,
    }
    return {
        "fragments": n,
        "pieces": len(np.unique(cache.components)),
        "material": material,
        "piercing": piercing,
        "floor": {"lowest_surface_point_mm": float(1000.0 * points[:, 2].min())},
    }
