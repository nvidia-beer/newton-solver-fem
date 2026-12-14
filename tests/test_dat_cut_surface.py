# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""The embedded contact surface welds a cut surface, recesses its lips into their own material and filters pairs."""

import os
import unittest
from pathlib import Path
from unittest import mock

import newton
import numpy as np
import warp as wp

import newton_solver_fem
from newton_solver_fem import CutModel, LinearTetCut, load_asset
from newton_solver_fem._src.cutting.contact_topology import build_surface_vertex_ids
from newton_solver_fem._src.solvers.neural_soft_optimizer.contact import embedded_surface
from newton_solver_fem._src.solvers.neural_soft_optimizer.contact.detection import SurfaceContactDetector
from newton_solver_fem._src.solvers.neural_soft_optimizer.contact.embedded_surface import (
    VERTEX_EXTERIOR,
    VERTEX_FRONT,
    VERTEX_RECESSED,
    VERTEX_SHALLOW,
    VERTEX_UNRECESSED,
    EmbeddedContactSurface,
    canonical_bindings,
    same_material_ee,
    same_material_vt,
    weld_bindings,
)
from newton_solver_fem._src.solvers.neural_soft_optimizer.contact.surface import ContactSurface

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")
BAYMAX = Path(newton_solver_fem.__file__).parent / "examples/assets/tet_baymax.usda"
NODE_COPIES = 4
CONTACT_RADIUS = 0.0015
DEPTH = 0.5 * CONTACT_RADIUS
FAR = 10.0

# Rest distances are compared in FP32 by the audit and in float64 here; coordinates stay below 0.7 m, where FP32
# numbers are 6e-8 m apart. Primitives of the two lips of a cut coincide to that rounding, the others on the
# small block are micrometres apart at least.
TOUCHING = 1.0e-6


def _block(cells=(4, 3, 3), size=(0.2, 0.15, 0.15), jitter=0.12, seed=3):
    """Return a box of cells of six tetrahedra each, its vertices moved by ``jitter`` cell sizes at random."""
    rng = np.random.default_rng(seed)
    counts = np.asarray(cells)
    grid = np.stack(np.meshgrid(*(np.arange(n + 1) for n in counts), indexing="ij"), axis=-1).reshape(-1, 3)
    points = (grid + jitter * rng.uniform(-1.0, 1.0, grid.shape)) * (np.asarray(size) / counts)
    walks = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
    elements = []
    for cell in np.ndindex(*cells):
        for walk in walks:
            corner = np.array(cell)
            nodes = [np.ravel_multi_index(corner, counts + 1)]
            for axis in walk:
                corner[axis] += 1
                nodes.append(np.ravel_multi_index(corner, counts + 1))
            elements.append(nodes)
    return points, _positive(points, np.asarray(elements, dtype=np.int32))


def _positive(points, elements):
    corners = points[elements]
    negative = np.linalg.det(corners[:, 1:] - corners[:, :1]) < 0.0
    elements[negative, 1], elements[negative, 2] = elements[negative, 2].copy(), elements[negative, 1].copy()
    return elements


def _baymax():
    asset = load_asset(str(BAYMAX))
    points = asset["vertices"].astype(np.float64)[:, (0, 2, 1)] * (1.0, -1.0, 1.0)
    points[:, 2] -= points[:, 2].min()
    return points, _positive(points, asset["tets"].copy())


def _quad(axis, coordinate, lower=(-FAR, -FAR), upper=(FAR, FAR)):
    """Return a rectangular blade in the plane ``x[axis] = coordinate`` between two corners of the other axes."""
    other = [a for a in range(3) if a != axis]
    polygon = np.empty((4, 3))
    polygon[:, axis] = coordinate
    polygon[:, other] = np.asarray((lower, (upper[0], lower[1]), upper, (lower[0], upper[1])))
    return polygon


def _tilted_quad(centre, degrees):
    """Return a blade through ``centre`` whose normal is the z axis turned by ``degrees`` towards the x axis."""
    angle = np.radians(degrees)
    along = np.array((np.cos(angle), 0.0, -np.sin(angle)))
    across = np.array((0.0, 1.0, 0.0))
    return np.array([centre + FAR * (a * along + b * across) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


class CutBody:
    """A tetrahedral body with the cutter and the cut model of the package; node copy c of node v is row v + c N.

    ``copies`` is the number of rows per node, ``NODE_COPIES`` unless given: three cuts through one point leave
    eight parts around it.
    """

    def __init__(self, points, elements, positions=None, copies=None):
        copies = NODE_COPIES if copies is None else copies
        self.points, self.elements = points, elements
        self.rest = np.tile(points, (copies, 1))
        builder = newton.ModelBuilder()
        builder.add_particles(
            self.rest.tolist(),
            np.zeros_like(self.rest).tolist(),
            np.ones(len(self.rest)).tolist(),
            radius=[0.0] * len(self.rest),
        )
        base = builder.finalize(device=DEVICE)
        count = len(elements)
        self.cutter = LinearTetCut(
            points,
            elements,
            fragment_capacity=count + max(4096, (count + 3) // 4),
            node_copies=copies,
            vertex_capacity=32,
            face_capacity=24,
            device=DEVICE,
        )
        self.cutter.prepare(patch_counts=(1,))
        self.cutter.prepare_sphere()
        self.factory = CutModel(
            base, points, elements, density=200.0, young_modulus=25000.0, poisson_ratio=0.3, damping=0.0
        )
        q = wp.array(self.rest if positions is None else np.tile(positions, (copies, 1)), dtype=wp.vec3, device=DEVICE)
        self.model, self.state = self.factory.build(
            self.cutter.geometry.parent,
            self.cutter.geometry.nodeindices,
            self.cutter.volume_fractions,
            self.cutter.mass_integrals,
            count,
            q,
            wp.zeros_like(q),
            capacity=self.cutter.capacity,
        )
        self.clone_sources = np.empty((0, 2), dtype=np.int64)

    def _publish(self, diagnostics):
        for key in ("geometry_error", "connectivity_error", "integration_error", "surface_error"):
            if diagnostics[key]:
                raise RuntimeError(f"The cut was rejected: {diagnostics}")
        clones = int(self.cutter.candidate.clone_count.numpy()[0])
        self.clone_sources = self.cutter.candidate.clone_sources.numpy()[:clones].astype(np.int64)
        positions = self.state.particle_q.numpy()
        positions[self.clone_sources[:, 0]] = positions[self.clone_sources[:, 1]]
        self.state.particle_q.assign(positions)
        self.factory.update(
            self.model,
            self.cutter.pending_geometry.parent,
            self.cutter.candidate.nodes,
            self.cutter.volume_fractions,
            self.cutter.mass_integrals,
            diagnostics["fragment_count"],
        )
        self.cutter.commit()
        return self

    def cut(self, blade):
        return self._publish(self.cutter.propose(self.state.particle_q, [np.asarray(blade, dtype=np.float64)]))

    def cut_sphere(self, start, end, radius):
        return self._publish(self.cutter.propose_sphere(self.state.particle_q, start, end, radius))

    def cut_cylinder(self, start, end, radius):
        return self._publish(self.cutter.propose_cylinder(self.state.particle_q, start, end, radius))

    def surface(self, **options):
        published = self.cutter.surface
        options.setdefault("contact_radius", CONTACT_RADIUS)
        return EmbeddedContactSurface(
            published.vertex_nodes,
            published.weights,
            published.kind,
            published.fragments,
            int(published.count.numpy()[0]),
            self.model.tet_indices,
            self.model.cut_volume_fractions,
            int(self.model.cut_fragment_count),
            self.rest,
            device=DEVICE,
            **options,
        )


def _scenario(name, points, elements, width):
    """Return a body after one of the cuts the audit is asked for; ``width`` is the half width of the incision."""
    lower, upper = points.min(axis=0), points.max(axis=0)
    middle, size = 0.5 * (lower + upper), upper - lower
    radius = 0.08 * size.min()
    body = CutBody(points, elements)
    if name == "slice":
        return body.cut(_quad(2, middle[2] + 0.013 * size[2]))
    if name == "incision":
        span = width * size[0]
        return body.cut(_quad(2, middle[2] + 0.013 * size[2], (middle[0] - span, -FAR), (middle[0] + span, FAR)))
    if name == "crossing":
        body.cut(_quad(2, middle[2] + 0.013 * size[2]))
        return body.cut(_quad(0, middle[0] + 0.017 * size[0]))
    top = np.array((middle[0], middle[1], upper[2]))
    if name == "sphere":
        return body.cut_sphere(top + (0.0, 0.0, radius), top - (0.0, 0.0, 1.5 * radius), radius)
    if name == "cylinder":
        return body.cut_cylinder(top - (0.0, 0.0, size[2] + 0.01), top + (0.0, 0.0, 0.01), radius)
    raise ValueError(name)


SCENARIOS = ("slice", "incision", "crossing", "sphere", "cylinder")


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _point_segment(p, a, b):
    """Return the float64 distance of points to segments and the parameter of the nearest point."""
    side = b - a
    length = _dot(side, side)
    t = np.clip(_dot(p - a, side) / np.where(length > 0.0, length, 1.0), 0.0, 1.0)
    return np.linalg.norm(p - a - t[..., None] * side, axis=-1), t


def _point_triangle(p, a, b, c):
    """Return the float64 distance of points to triangles and the barycentric weights (..., 3) of the nearest point."""
    normal = np.cross(b - a, c - a)
    area = _dot(normal, normal)
    safe = np.where(area > 0.0, area, 1.0)
    v = _dot(np.cross(p - a, c - a), normal) / safe
    w = _dot(np.cross(b - a, p - a), normal) / safe
    inside = (area > 0.0) & (v >= 0.0) & (w >= 0.0) & (v + w <= 1.0)
    distance = np.where(inside, np.abs(_dot(p - a, normal)) / np.sqrt(safe), np.inf)
    weights = np.stack((1.0 - v - w, v, w), axis=-1)
    zero = np.zeros_like(v)
    for (first, second), place in (((a, b), (0, 1)), ((b, c), (1, 2)), ((c, a), (2, 0))):
        d, t = _point_segment(p, first, second)
        on_side = np.stack([zero] * 3, axis=-1)
        on_side[..., place[0]] = 1.0 - t
        on_side[..., place[1]] = t
        closer = d < distance
        distance = np.where(closer, d, distance)
        weights = np.where(closer[..., None], on_side, weights)
    return distance, weights


def _segment_segment(a0, a1, b0, b1):
    """Return the float64 distance of segments and the parameters (s, t) of their nearest points."""
    da, db, r = a1 - a0, b1 - b0, a0 - b0
    normal = np.cross(da, db)
    area = _dot(normal, normal)
    skew = area > 1.0e-12 * _dot(da, da) * _dot(db, db)
    safe = np.where(skew, area, 1.0)
    s = -_dot(np.cross(r, db), normal) / safe
    t = -_dot(np.cross(r, da), normal) / safe
    crossing = skew & (s >= 0.0) & (s <= 1.0) & (t >= 0.0) & (t <= 1.0)
    distance = np.where(crossing, np.abs(_dot(r, normal)) / np.sqrt(safe), np.inf)
    one, zero = np.ones_like(s), np.zeros_like(s)
    for d, u, on_first, fixed in (
        (*_point_segment(a0, b0, b1), False, zero),
        (*_point_segment(a1, b0, b1), False, one),
        (*_point_segment(b0, a0, a1), True, zero),
        (*_point_segment(b1, a0, a1), True, one),
    ):
        closer = d < distance
        distance = np.where(closer, d, distance)
        s = np.where(closer, u if on_first else fixed, s)
        t = np.where(closer, fixed if on_first else u, t)
    return distance, s, t


def _rows(offsets, entries):
    offsets, entries = offsets.numpy(), entries.numpy()
    return [entries[offsets[row] : offsets[row + 1]] for row in range(len(offsets) - 1)]


def _dense_filters(surface):
    """Return the filters as dense boolean matrices (S, F) and (E, E), the latter above the diagonal."""
    vt = np.zeros((surface.vertex_count, surface.faces.shape[0]), dtype=bool)
    for row, entries in enumerate(_rows(surface.vt_filter_offsets, surface.vt_filter)):
        vt[row, entries] = True
    ee = np.zeros((surface.edges.shape[0], surface.edges.shape[0]), dtype=bool)
    for row, entries in enumerate(_rows(surface.ee_filter_offsets, surface.ee_filter)):
        ee[row, entries] = True
    return vt, ee


def _binding_vectors(surface, rows):
    """Return the bindings of the published vertices as dense coefficient vectors over the pool rows, (S, P)."""
    vectors = np.zeros((surface.vertex_count, rows))
    nodes, weights = surface.surface_nodes.numpy(), surface.surface_weights.numpy().astype(np.float64)
    np.add.at(vectors, (np.repeat(np.arange(surface.vertex_count), 4), nodes.ravel()), weights.ravel())
    return vectors


def _lip_pairs(surface, rows):
    """Return the pairs that touch on the published surface at rest without sharing a vertex or a material point.

    The result holds boolean matrices (S, F) and (E, E), the latter above the diagonal. Two primitives share a
    material point when their nearest points have the same binding to the nodes.
    """
    rest = surface.surface_rest_positions.numpy().astype(np.float64)
    faces, edges = surface.faces.numpy(), surface.edges.numpy()
    vectors = _binding_vectors(surface, rows)
    corners = rest[faces]
    distance, weights = _point_triangle(rest[:, None], corners[None, :, 0], corners[None, :, 1], corners[None, :, 2])
    incident = (faces[None] == np.arange(surface.vertex_count)[:, None, None]).any(axis=2)
    vertex, face = np.nonzero((distance < TOUCHING) & ~incident)
    foot = np.einsum("nk,nkp->np", weights[vertex, face], vectors[faces[face]])
    apart = np.abs(foot - vectors[vertex]).max(axis=1) > 1.0e-5
    vt = np.zeros(distance.shape, dtype=bool)
    vt[vertex[apart], face[apart]] = True

    first, second = np.triu_indices(len(edges), k=1)
    shared = (edges[first][:, :, None] == edges[second][:, None, :]).any(axis=(1, 2))
    first, second = first[~shared], second[~shared]
    a, b = rest[edges[first]], rest[edges[second]]
    distance, s, t = _segment_segment(a[:, 0], a[:, 1], b[:, 0], b[:, 1])
    near = distance < TOUCHING
    first, second, s, t = first[near], second[near], s[near], t[near]
    ours = (1.0 - s)[:, None] * vectors[edges[first, 0]] + s[:, None] * vectors[edges[first, 1]]
    theirs = (1.0 - t)[:, None] * vectors[edges[second, 0]] + t[:, None] * vectors[edges[second, 1]]
    apart = np.abs(ours - theirs).max(axis=1) > 1.0e-5
    ee = np.zeros((len(edges), len(edges)), dtype=bool)
    ee[first[apart], second[apart]] = True
    return vt, ee


def _union_reference(nodes, weights, tolerance=1.0e-6):
    """Return ids that join every two rows with equal nodes and weights within the tolerance, by pairwise search."""
    labels = np.arange(len(nodes))
    same = (nodes[:, None] == nodes[None]).all(axis=2) & (
        np.abs(weights[:, None] - weights[None]).max(axis=2) <= tolerance
    )
    while True:
        grown = np.where(same, labels[None], len(nodes)).min(axis=1)
        if (grown == labels).all():
            return labels
        labels = grown


def _same_partition(first, second):
    pairs = np.unique(np.stack((first, second), axis=1), axis=0)
    return len(pairs) == len(np.unique(first)) == len(np.unique(second))


def _components(elements, rows):
    """Return for every pool row the least row joined to it through tetrahedra."""
    labels = np.arange(rows)
    while True:
        least = labels[elements].min(axis=1)
        grown = labels.copy()
        np.minimum.at(grown, elements.ravel(), np.repeat(least, 4))
        grown = grown[grown]
        if (grown == labels).all():
            return labels
        labels = grown


class TestWelding(unittest.TestCase):
    def test_canonical_bindings_combine_sort_and_drop(self):
        nodes = np.array([[7, 3, 7, 5], [2, 2, 2, 2], [4, 9, 1, 6]])
        weights = np.array([[0.25, 0.5, 0.25, 0.0], [0.25, 0.25, 0.25, 0.25], [0.3, 5.0e-7, 0.3, 0.4 - 5.0e-7]])
        canonical, combined = canonical_bindings(nodes, weights)
        np.testing.assert_array_equal(canonical, [[-1, -1, 3, 7], [-1, -1, -1, 2], [-1, 1, 4, 6]])
        np.testing.assert_allclose(combined[:2], [[0.0, 0.0, 0.5, 0.5], [0.0, 0.0, 0.0, 1.0]], atol=1.0e-15)
        np.testing.assert_allclose(combined[2].sum(), 1.0, atol=1.0e-15)
        self.assertEqual(combined[2, 0], 0.0)

    def test_canonical_bindings_reject_bad_weights(self):
        nodes = np.array([[0, 1, 2, 3]])
        for weights in (
            [[0.5, 0.5, 0.5, 0.5]],
            [[1.5, -0.5, 0.0, 0.0]],
            [[np.nan, 1.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0, 0.0]],
        ):
            with self.assertRaises(ValueError):
                canonical_bindings(nodes, np.array(weights))
        with self.assertRaises(ValueError):
            canonical_bindings(np.array([[-1, 1, 2, 3]]), np.array([[0.5, 0.5, 0.0, 0.0]]))

    def test_weld_joins_rows_within_tolerance_and_orders_ids_by_binding(self):
        rng = np.random.default_rng(11)
        bindings_nodes = np.array([[9, 4, 4, 4], [2, 5, 2, 2], [2, 5, 2, 2], [2, 5, 8, 2], [1, 1, 1, 1]])
        bindings_weights = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.3, 0.7, 0.0, 0.0],
                [0.300004, 0.699996, 0.0, 0.0],
                [0.3, 0.3, 0.4, 0.0],
                [1.0, 0, 0, 0],
            ]
        )
        pick = rng.integers(0, len(bindings_nodes), 400)
        noise = rng.uniform(-2.0e-7, 2.0e-7, (400, 4)) * (bindings_weights[pick] > 0.0)
        nodes, weights = canonical_bindings(bindings_nodes[pick], bindings_weights[pick] + noise)
        ids, representatives = weld_bindings(nodes, weights)
        self.assertTrue(_same_partition(ids, pick))
        self.assertEqual(len(representatives), 5)
        np.testing.assert_array_equal(ids[representatives], np.arange(5))
        # Bindings to one node come first, in the order of their nodes; then the supports in ascending order.
        np.testing.assert_array_equal(nodes[representatives][:, 3], [1, 9, 5, 5, 8])
        shuffled = rng.permutation(400)
        again, _ = weld_bindings(nodes[shuffled], weights[shuffled])
        np.testing.assert_array_equal(again, ids[shuffled])

    def test_weld_follows_chains_where_bindings_interleave(self):
        # Rows of one support whose weights step by 0.8e-6 form one chain; a second family 3e-6 away in two
        # weights lies at nearly the same place along the projection and must stay apart.
        steps = np.arange(6) * 0.8e-6
        chain = np.stack((0.2 + steps, 0.3 - steps, np.full(6, 0.25), np.full(6, 0.25)), axis=1)
        other = chain + np.array((0.0, 0.0, 3.0e-6, -3.0e-6))
        nodes = np.tile(np.array([[10, 20, 30, 40]]), (12, 1))
        canonical, weights = canonical_bindings(nodes, np.concatenate((chain, other)))
        ids, representatives = weld_bindings(canonical, weights)
        self.assertTrue(_same_partition(ids, _union_reference(canonical, weights)))
        self.assertEqual(len(representatives), 2)
        np.testing.assert_array_equal(ids[:6], ids[0])
        np.testing.assert_array_equal(ids[6:], ids[6])
        self.assertNotEqual(ids[0], ids[6])

    def test_weld_joins_two_rows_through_a_third_that_lies_between_them(self):
        # Two rows lie within 1e-6 of a third and 1.2e-6 from each other: through the third they are one binding.
        centre = np.array((0.2, 0.3, 0.25, 0.25))
        rows = centre + 1.0e-6 * np.array(((0.9, -0.9, 0.0, 0.0), (0.9, 0.3, -0.9, -0.3), (0.0, 0.0, 0.0, 0.0)))
        self.assertGreater(np.abs(rows[0] - rows[1]).max(), 1.0e-6)
        canonical, weights = canonical_bindings(np.tile(np.array([[10, 20, 30, 40]]), (3, 1)), rows)
        ids, representatives = weld_bindings(canonical, weights)
        np.testing.assert_array_equal(ids, 0)
        self.assertEqual(len(representatives), 1)

    def test_weld_is_the_partition_of_the_pairwise_search_where_rows_crowd_one_support(self):
        rng = np.random.default_rng(5)
        centre = np.array((0.2, 0.3, 0.25, 0.25))
        for trial in range(300):
            count = int(rng.integers(3, 14))
            offsets = rng.uniform(-1.5e-6, 1.5e-6, (count, 4))
            offsets -= offsets.mean(axis=1, keepdims=True)
            canonical, weights = canonical_bindings(np.tile(np.array([[10, 20, 30, 40]]), (count, 1)), centre + offsets)
            ids, representatives = weld_bindings(canonical, weights)
            self.assertTrue(_same_partition(ids, _union_reference(canonical, weights)), f"trial {trial}")
            self.assertEqual(len(representatives), len(np.unique(ids)))

    def test_partition_is_that_of_the_cutting_code_on_cut_blocks(self):
        points, elements = _block()
        for name in SCENARIOS:
            with self.subTest(cut=name):
                body = _scenario(name, points, elements, 0.3)
                published = body.cutter.surface
                count = int(published.count.numpy()[0])
                reference = build_surface_vertex_ids(published, count)[: 3 * count]
                surface = body.surface()
                self.assertTrue(_same_partition(reference, surface.vertex_ids))
                self.assertEqual(surface.vertex_count, len(np.unique(reference)))

    def test_surface_does_not_depend_on_the_order_of_the_published_triangles(self):
        points, elements = _block()
        body = _scenario("crossing", points, elements, 0.3)
        published = body.cutter.surface
        count = int(published.count.numpy()[0])
        order = np.random.default_rng(5).permutation(count)
        corners = (3 * order[:, None] + np.arange(3)).ravel()
        first = body.surface()
        second = EmbeddedContactSurface(
            published.vertex_nodes.numpy()[: 3 * count][corners],
            published.weights.numpy()[: 3 * count][corners],
            published.kind.numpy()[:count][order],
            published.fragments.numpy()[:count][order],
            count,
            body.model.tet_indices,
            body.model.cut_volume_fractions,
            int(body.model.cut_fragment_count),
            body.rest,
            contact_radius=CONTACT_RADIUS,
            device=DEVICE,
        )
        for name in (
            "faces",
            "edges",
            "proxy_nodes",
            "proxy_weights",
            "vt_filter_offsets",
            "vt_filter",
            "ee_filter_offsets",
            "ee_filter",
        ):
            np.testing.assert_array_equal(getattr(first, name).numpy(), getattr(second, name).numpy(), err_msg=name)
        np.testing.assert_array_equal(first.vertex_classes, second.vertex_classes)


def _proxy_rest(surface, body):
    """Return the float64 rest positions [m] of the proxies from their bindings, shape (S, 3)."""
    weights = surface.proxy_weights.numpy().astype(np.float64)
    return np.einsum("nk,nki->ni", weights, body.rest[surface.proxy_nodes.numpy()])


def _published_normals(surface):
    """Return the unit rest normals of the published faces and whether each face has a usable one."""
    corners = surface.surface_rest_positions.numpy().astype(np.float64)[surface.faces.numpy()]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = np.linalg.norm(normals, axis=1)
    longest = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max(axis=1)
    usable = area > 1.0e-6 * longest
    return normals / np.where(usable, area, 1.0)[:, None], usable


def _assert_clean(test, audit):
    """Assert what a contact proxy must hold when it is published."""
    test.assertEqual(audit.crossings, 0)
    test.assertEqual(audit.enclosed_vertices, 0)
    test.assertGreater(audit.distance, 0.0)
    test.assertEqual((audit.vt_unseparated, audit.ee_unseparated), (0, 0))
    test.assertEqual((audit.lip_vt_unseparated, audit.lip_ee_unseparated), (0, 0))
    test.assertEqual(audit.lip_vt_behind, 0)


class TestUncutSurface(unittest.TestCase):
    def assert_equals_contact_surface(self, body, rings, exclusion):
        surface = body.surface(filter_rings=rings, rest_exclusion_radius=exclusion)
        reference = ContactSurface(
            body.elements, body.points, filter_rings=rings, rest_exclusion_radius=exclusion, device=DEVICE
        )
        vertices = reference.vertices.numpy()
        count = len(vertices)
        self.assertEqual(surface.vertex_count, count)
        np.testing.assert_array_equal(surface.vertices.numpy(), np.arange(count))
        np.testing.assert_array_equal(surface.proxy_nodes.numpy(), np.repeat(vertices[:, None], 4, axis=1))
        np.testing.assert_array_equal(surface.surface_nodes.numpy(), surface.proxy_nodes.numpy())
        np.testing.assert_array_equal(surface.proxy_weights.numpy(), np.tile((0.0, 0.0, 0.0, 1.0), (count, 1)))
        np.testing.assert_array_equal(surface.rest_positions.numpy(), reference.rest_positions.numpy()[vertices])
        np.testing.assert_array_equal(surface.vertex_classes, VERTEX_EXTERIOR)
        self.assertEqual(surface.material_pairs, (0, 0))

        faces = vertices[surface.faces.numpy()]
        theirs = reference.faces.numpy()
        turn = (np.argmin(theirs, axis=1)[:, None] + np.arange(3)) % 3
        theirs = np.take_along_axis(theirs, turn, axis=1)
        index = {tuple(face): k for k, face in enumerate(faces)}
        self.assertEqual(len(index), len(faces))
        to_ours = np.array([index[tuple(face)] for face in theirs])
        np.testing.assert_array_equal(np.sort(to_ours), np.arange(len(faces)))
        np.testing.assert_array_equal(vertices[surface.edges.numpy()], reference.edges.numpy())

        np.testing.assert_array_equal(surface.vt_filter_offsets.numpy(), reference.vt_filter_offsets.numpy())
        ours = _rows(surface.vt_filter_offsets, surface.vt_filter)
        for row, entries in enumerate(_rows(reference.vt_filter_offsets, reference.vt_filter)):
            np.testing.assert_array_equal(ours[row], np.sort(to_ours[entries]))
        np.testing.assert_array_equal(surface.ee_filter_offsets.numpy(), reference.ee_filter_offsets.numpy())
        np.testing.assert_array_equal(surface.ee_filter.numpy(), reference.ee_filter.numpy())
        return surface

    def test_block_filters_equal_the_contact_surface(self):
        body = CutBody(*_block())
        for rings, exclusion in ((1, 0.0), (2, 0.0), (3, 0.0), (1, 0.03), (2, 0.07)):
            with self.subTest(rings=rings, exclusion=exclusion):
                surface = self.assert_equals_contact_surface(body, rings, exclusion)
                if exclusion > 0.0:
                    self.assertGreater(min(surface.rest_excluded), 0)
                else:
                    self.assertEqual(surface.rest_excluded, (0, 0))

    @unittest.skipUnless(wp.get_device(DEVICE).is_cuda, "The Baymax counts are measured on a CUDA device.")
    def test_baymax_filters_equal_the_contact_surface(self):
        body = CutBody(*_baymax())
        surface = self.assert_equals_contact_surface(body, 2, 0.0025)
        self.assertEqual((surface.vertex_count, surface.faces.shape[0], surface.edges.shape[0]), (4943, 9882, 14823))
        self.assertEqual((surface.vt_filter.shape[0], surface.ee_filter.shape[0]), (120023, 301980))
        # The rest exclusion of the solver's default adds nothing to two rings here, so a cut gives up nothing.
        self.assertEqual(surface.rest_excluded, (0, 0))

    def test_arguments_are_checked(self):
        body = CutBody(*_block())
        for options in (
            {"contact_radius": 0.0},
            {"proxy_depth": -1.0e-3},
            {"filter_rings": 0},
            {"rest_exclusion_radius": -1.0},
            {"proxy_depth": float("nan")},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                body.surface(**options)
        surface = body.surface()
        with self.assertRaises(ValueError):
            surface.audit(body.state.particle_q, radius=0.0)
        with self.assertRaises(ValueError):
            surface.embed(body.state.particle_q, wp.zeros(surface.vertex_count + 1, dtype=wp.vec3, device=DEVICE))


class TestProxy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        points, elements = _block()
        cls.bodies = {name: _scenario(name, points, elements, 0.3) for name in SCENARIOS}
        cls.surfaces = {name: body.surface() for name, body in cls.bodies.items()}

    @classmethod
    def tearDownClass(cls):
        del cls.bodies, cls.surfaces

    def test_weights_are_convex_and_classes_follow_the_cut_faces(self):
        for name, surface in self.surfaces.items():
            with self.subTest(cut=name):
                weights = surface.proxy_weights.numpy()
                self.assertGreaterEqual(weights.min(), 0.0)
                np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=2.0e-7)
                on_cut = np.zeros(surface.vertex_count, dtype=bool)
                on_cut[surface.faces.numpy()[surface.face_kinds == 2]] = True
                np.testing.assert_array_equal(surface.vertex_classes != VERTEX_EXTERIOR, on_cut)
                self.assertEqual(surface.proxy_depth, DEPTH)
                recessed = np.isin(surface.vertex_classes, (VERTEX_RECESSED, VERTEX_SHALLOW))
                self.assertTrue((surface.proxy_depths[recessed] > 0.0).all())
                self.assertTrue((surface.proxy_depths[surface.vertex_classes == VERTEX_RECESSED] >= 0.98 * DEPTH).all())
                self.assertTrue((surface.proxy_depths[surface.vertex_classes == VERTEX_SHALLOW] < 0.98 * DEPTH).all())
                unmoved = np.isin(surface.vertex_classes, (VERTEX_EXTERIOR, VERTEX_UNRECESSED))
                np.testing.assert_array_equal(surface.proxy_depths[unmoved], 0.0)
                np.testing.assert_array_equal(
                    surface.rest_positions.numpy()[unmoved], surface.surface_rest_positions.numpy()[unmoved]
                )

    def test_measured_classes_of_the_block(self):
        counts = {
            name: np.bincount(surface.vertex_classes, minlength=5).tolist() for name, surface in self.surfaces.items()
        }
        self.assertEqual(counts["slice"], [68, 126, 0, 0, 0])
        self.assertEqual(counts["incision"], [76, 42, 0, 34, 0])
        self.assertEqual(counts["crossing"], [68, 279, 1, 0, 0])
        self.assertEqual(counts["sphere"], [74, 35, 0, 0, 0])
        self.assertEqual(counts["cylinder"], [100, 176, 0, 0, 0])
        # Proxy triangles turned over against their published ones, as measured; no proxy of these cuts had to be
        # shortened to untangle the surface.
        flipped = {name: surface.flipped_faces for name, surface in self.surfaces.items()}
        self.assertEqual(flipped, {"slice": 0, "incision": 0, "crossing": 3, "sphere": 0, "cylinder": 3})
        for name, surface in self.surfaces.items():
            self.assertEqual(int(surface.shortened.sum()), 0, name)

    def test_proxies_lie_behind_the_faces_at_their_vertex(self):
        for name, surface in self.surfaces.items():
            with self.subTest(cut=name):
                body = self.bodies[name]
                faces = surface.faces.numpy()
                normals, usable = _published_normals(surface)
                published = surface.surface_rest_positions.numpy().astype(np.float64)
                proxies = _proxy_rest(surface, body)
                front = surface.vertex_classes == VERTEX_FRONT
                for corner in range(3):
                    vertex = faces[:, corner]
                    behind = -_dot(proxies[vertex] - published[vertex], normals)
                    cut = usable & (surface.face_kinds == 2) & ~front[vertex]
                    # The depth of a proxy is its distance behind the nearest plane of a cut face at its vertex.
                    # The normals here come from FP32 positions; on the smallest faces they are 3e-4 off.
                    self.assertTrue((behind[cut] >= surface.proxy_depths[vertex[cut]] - 1.0e-6).all())
                    # No proxy leaves the body through an original boundary face at its vertex.
                    exterior = usable & (surface.face_kinds == 0)
                    self.assertGreaterEqual(behind[exterior].min(), -1.0e-6)

    def test_proxies_lie_in_the_material_of_a_fragment_of_their_side(self):
        for name, surface in self.surfaces.items():
            with self.subTest(cut=name):
                body = self.bodies[name]
                count = int(body.model.cut_fragment_count)
                tets = body.model.tet_indices.numpy()[:count]
                faces = surface.faces.numpy()
                normals, usable = _published_normals(surface)
                published = surface.surface_rest_positions.numpy().astype(np.float64)
                proxies = _proxy_rest(surface, body)
                nodes = surface.proxy_nodes.numpy()
                walls = np.flatnonzero(usable & (surface.face_kinds == 2))
                for vertex in np.flatnonzero(surface.proxy_depths > 0.0):
                    held = False
                    for fragment in np.flatnonzero((tets == nodes[vertex]).all(axis=1)):
                        own = walls[surface.face_fragments[walls] == fragment]
                        above = _dot(proxies[vertex] - published[faces[own, 0]], normals[own])
                        held |= bool((above <= 1.0e-7).all())
                    self.assertTrue(held, f"The proxy of vertex {vertex} is in no fragment's material.")

    def test_crack_front_vertices_carry_both_lips_and_stay(self):
        surface = self.surfaces["incision"]
        faces = surface.faces.numpy()
        normals, usable = _published_normals(surface)
        front = np.flatnonzero(surface.vertex_classes == VERTEX_FRONT)
        self.assertGreater(len(front), 0)
        for vertex in front:
            at = np.flatnonzero((faces == vertex).any(axis=1) & usable & (surface.face_kinds == 2))
            self.assertLess((normals[at] @ normals[at].T).min(), -0.99)
        np.testing.assert_array_equal(
            surface.rest_positions.numpy()[front], surface.surface_rest_positions.numpy()[front]
        )
        np.testing.assert_array_equal(surface.proxy_nodes.numpy()[front], surface.surface_nodes.numpy()[front])
        # A vertex of one lip only never sees opposed cut faces.
        for vertex in np.flatnonzero(surface.vertex_classes == VERTEX_RECESSED):
            at = np.flatnonzero((faces == vertex).any(axis=1) & usable & (surface.face_kinds == 2))
            self.assertGreater((normals[at] @ normals[at].T).min(), -0.99)

    def test_closed_lips_are_two_depths_apart(self):
        body = self.bodies["slice"]
        for depth in (None, 0.0003):
            with self.subTest(depth=depth):
                surface = self.surfaces["slice"] if depth is None else body.surface(proxy_depth=depth)
                audit = surface.audit(body.state.particle_q, radius=0.004)
                self.assertAlmostEqual(audit.lip_distance, 2.0 * surface.proxy_depth, delta=1.0e-6)
                self.assertAlmostEqual(audit.distance, 2.0 * surface.proxy_depth, delta=1.0e-6)
                np.testing.assert_allclose(
                    surface.proxy_depths[surface.vertex_classes == VERTEX_RECESSED], surface.proxy_depth, rtol=1.0e-9
                )

    def test_embedding_follows_the_nodes(self):
        rng = np.random.default_rng(2)
        for name, surface in self.surfaces.items():
            with self.subTest(cut=name):
                body = self.bodies[name]
                x = wp.zeros(surface.vertex_count, dtype=wp.vec3, device=DEVICE)
                surface.embed(wp.array(body.rest, dtype=wp.vec3, device=DEVICE), x)
                np.testing.assert_allclose(x.numpy(), surface.rest_positions.numpy(), atol=2.0e-7)
                np.testing.assert_allclose(x.numpy(), _proxy_rest(surface, body), atol=2.0e-7)
                # A proxy is a convex combination of nodes, so an affine map of the nodes maps it the same way.
                matrix = np.eye(3) + 0.2 * rng.uniform(-1.0, 1.0, (3, 3))
                offset = rng.uniform(-0.1, 0.1, 3)
                surface.embed(wp.array(body.rest @ matrix.T + offset, dtype=wp.vec3, device=DEVICE), x)
                np.testing.assert_allclose(x.numpy(), _proxy_rest(surface, body) @ matrix.T + offset, atol=1.0e-6)

    def test_lips_cut_in_a_bent_state_are_recessed_along_their_kinks(self):
        points, elements = _block()
        lower, upper = points.min(axis=0), points.max(axis=0)
        middle, size = 0.5 * (lower + upper), upper - lower
        bent = points.copy()
        bent[:, 2] += 1.5 * (points[:, 0] - middle[0]) ** 2
        body = CutBody(points, elements, positions=bent).cut(_quad(2, middle[2] + 0.013 * size[2]))
        surface = body.surface()
        normals, usable = _published_normals(surface)
        cut = usable & (surface.face_kinds == 2)
        # The lips are flat in the bent state and kinked at rest: their rest normals differ by degrees.
        self.assertLess(np.abs(normals[cut] @ normals[cut][0]).min(), 0.99)
        classes = np.bincount(surface.vertex_classes, minlength=5)
        self.assertEqual(classes[VERTEX_FRONT] + classes[VERTEX_UNRECESSED], 0)
        self.assertGreater(classes[VERTEX_RECESSED], 100)
        audit = surface.audit(body.state.particle_q, radius=1.2 * CONTACT_RADIUS)
        _assert_clean(self, audit)
        self.assertGreater(audit.lip_vt_pairs, 100)
        self.assertGreater(audit.lip_distance, 1.5 * DEPTH)


class TestProxiesAcrossCuts(unittest.TestCase):
    def setUp(self):
        self.points, self.elements = _block()
        self.lower, self.upper = self.points.min(axis=0), self.points.max(axis=0)
        self.middle, self.size = 0.5 * (self.lower + self.upper), self.upper - self.lower

    def ancestors(self, body, before, after):
        """Return for every vertex of ``after`` the vertex of ``before`` with its binding, or -1."""
        source = np.arange(len(body.rest))
        source[body.clone_sources[:, 0]] = body.clone_sources[:, 1]
        nodes = np.concatenate((before.surface_nodes.numpy(), source[after.surface_nodes.numpy()]))
        weights = np.concatenate((before.surface_weights.numpy(), after.surface_weights.numpy()))
        ids, _ = weld_bindings(*canonical_bindings(nodes, weights))
        lookup = np.full(ids.max() + 1, -1)
        lookup[ids[: before.vertex_count]] = np.arange(before.vertex_count)
        return lookup[ids[before.vertex_count :]]

    def test_a_cut_far_away_keeps_every_proxy_bit_for_bit(self):
        height = self.middle[2] + 0.013 * self.size[2]
        left = self.lower[0] + 0.3 * self.size[0]
        right = self.lower[0] + 0.7 * self.size[0]
        body = CutBody(self.points, self.elements).cut(_quad(2, height, (-FAR, -FAR), (left, FAR)))
        before = body.surface()
        body.cut(_quad(2, height - 0.02, (right, -FAR), (FAR, FAR)))
        after = body.surface(previous=before, clone_sources=body.clone_sources)
        origin = self.ancestors(body, before, after)
        recessed = np.flatnonzero(before.proxy_depths > 0.0)
        self.assertGreater(len(recessed), 20)
        # Every vertex of the first cut is still there and keeps its proxy: the same nodes, the same weights.
        kept = np.flatnonzero((origin >= 0) & (before.proxy_depths[np.maximum(origin, 0)] > 0.0))
        np.testing.assert_array_equal(np.sort(origin[kept]), recessed)
        np.testing.assert_array_equal(np.flatnonzero(after.carried), kept)
        np.testing.assert_array_equal(after.proxy_nodes.numpy()[kept], before.proxy_nodes.numpy()[origin[kept]])
        np.testing.assert_array_equal(after.proxy_weights.numpy()[kept], before.proxy_weights.numpy()[origin[kept]])
        np.testing.assert_allclose(after.proxy_depths[kept], before.proxy_depths[origin[kept]], rtol=1.0e-9)
        # The vertices of the second cut get proxies of their own.
        created = np.flatnonzero((after.proxy_depths > 0.0) & ~after.carried)
        self.assertGreater(len(created), 20)
        self.assertTrue((origin[created] < 0).all())
        _assert_clean(self, after.audit(body.state.particle_q, radius=1.2 * CONTACT_RADIUS))
        # Without the previous surface the same proxies are built again: a proxy does not depend on the order
        # of the fragments, which the second cut renumbered.
        again = body.surface()
        np.testing.assert_allclose(_proxy_rest(again, body), _proxy_rest(after, body), atol=1.0e-9)

    def test_a_crossing_cut_keeps_the_proxies_of_the_first_as_material_points(self):
        body = CutBody(self.points, self.elements).cut(_quad(2, self.middle[2] + 0.013 * self.size[2]))
        before = body.surface()
        body.cut(_quad(0, self.middle[0] + 0.017 * self.size[0]))
        after = body.surface(previous=before, clone_sources=body.clone_sources)
        origin = self.ancestors(body, before, after)
        carried = np.flatnonzero(after.carried)
        self.assertEqual(len(carried), 126)
        self.assertTrue((origin[carried] >= 0).all())
        # A carried proxy is the rest point it was, also where the second cut gave its fragment copied nodes.
        np.testing.assert_allclose(
            _proxy_rest(after, body)[carried], _proxy_rest(before, body)[origin[carried]], atol=1.0e-9
        )
        renamed = (after.proxy_nodes.numpy()[carried] != before.proxy_nodes.numpy()[origin[carried]]).any(axis=1)
        self.assertGreater(renamed.sum(), 0)
        self.assertLess(renamed.sum(), len(carried))
        # The vertices on the line where the cuts meet are new; they are recessed from both cuts.
        created = np.flatnonzero((after.proxy_depths > 0.0) & ~after.carried)
        self.assertGreater(len(created), 100)
        audit = after.audit(body.state.particle_q, radius=1.2 * CONTACT_RADIUS)
        _assert_clean(self, audit)
        self.assertGreater(audit.lip_vt_pairs, 1000)

    def test_a_proxy_is_made_anew_where_a_second_cut_leaves_too_little_material(self):
        height = self.middle[2] + 0.013 * self.size[2]
        body = CutBody(self.points, self.elements).cut(_quad(2, height))
        before = body.surface()
        slab = 0.001
        body.cut(_quad(2, height - slab))
        after = body.surface(previous=before, clone_sources=body.clone_sources)
        origin = self.ancestors(body, before, after)
        known = np.flatnonzero((origin >= 0) & (before.proxy_depths[np.maximum(origin, 0)] > 0.0))
        below = (_proxy_rest(before, body) - before.surface_rest_positions.numpy())[origin[known], 2] < 0.0
        # The lip above the first cut is untouched; the lip below it now bounds a slab of 1 mm, a third of
        # which is less than the depth its proxies had.
        self.assertTrue(after.carried[known[~below]].all())
        self.assertFalse(after.carried[known[below]].any())
        self.assertGreater(below.sum(), 20)
        depths = after.proxy_depths[known[below]]
        self.assertTrue((depths > 0.0).all())
        self.assertLessEqual(depths.max(), slab / 3.0 + 1.0e-8)
        audit = after.audit(body.state.particle_q, radius=1.2 * CONTACT_RADIUS)
        self.assertEqual((audit.crossings, audit.enclosed_vertices, audit.lip_vt_behind), (0, 0, 0))
        self.assertGreater(audit.distance, 0.0)

    def test_previous_surface_must_fit(self):
        body = CutBody(self.points, self.elements).cut(_quad(2, self.middle[2]))
        with self.assertRaises(ValueError):
            body.surface(previous=object())
        with self.assertRaises(ValueError):
            body.surface(previous=body.surface(), clone_sources=np.zeros((2, 3), dtype=np.int64))


def _most_opposed(surface, vertices):
    """Return the least cosine between the rest normals of two usable cut faces at one of ``vertices``."""
    faces = surface.faces.numpy()
    normals, usable = _published_normals(surface)
    lips = usable & (surface.face_kinds == 2)
    least = 1.0
    for vertex in vertices:
        at = np.flatnonzero((faces == vertex).any(axis=1) & lips)
        if len(at):
            least = min(least, float((normals[at] @ normals[at].T).min()))
    return least


class TestIncisionsCutInDeformedStates(unittest.TestCase):
    """A blade that ends inside a bent or pulled body leaves lips that are kinked at rest, also at the front."""

    @classmethod
    def setUpClass(cls):
        points, elements = _block()
        lower, upper = points.min(axis=0), points.max(axis=0)
        middle, size = 0.5 * (lower + upper), upper - lower
        # Bent about the y axis.
        bent = points.copy()
        bent[:, 2] += 1.5 * (points[:, 0] - middle[0]) ** 2
        low, high = bent.min(axis=0), bent.max(axis=0)
        mid, extent = 0.5 * (low + high), high - low
        blade = _quad(2, mid[2] + 0.013 * extent[2], (-FAR, -FAR), (mid[0] + 0.12 * extent[0], FAR))
        cls.bodies = {"bent": CutBody(points, elements, positions=bent).cut(blade)}
        # Pulled up by 20 mm in a bump 40 mm wide around the place where the blade ends.
        end = np.array((middle[0] + 0.12 * size[0], middle[1], middle[2] + 0.013 * size[2]))
        pulled = points.copy()
        pulled[:, 2] += 0.02 * np.exp(-((points - end) ** 2).sum(axis=1) / (2.0 * 0.04**2))
        blade = _quad(2, end[2] + 0.006, (-FAR, -FAR), (end[0], FAR))
        cls.bodies["pulled"] = CutBody(points, elements, positions=pulled).cut(blade)
        cls.surfaces = {name: body.surface() for name, body in cls.bodies.items()}

    @classmethod
    def tearDownClass(cls):
        del cls.bodies, cls.surfaces

    def test_the_lips_at_the_crack_front_are_kinked_at_rest(self):
        for name, surface in self.surfaces.items():
            with self.subTest(state=name):
                front = np.flatnonzero(surface.vertex_classes == VERTEX_FRONT)
                self.assertGreater(len(front), 10)
                # A front vertex carries a face of either lip in one plane, their normals opposed. Two faces of one
                # lip there differ by more than 8 degrees: a pair of faces under a cosine between -0.99 and 0.99.
                faces = surface.faces.numpy()
                normals, usable = _published_normals(surface)
                lips = usable & (surface.face_kinds == 2)
                kink = 1.0
                for vertex in front:
                    at = np.flatnonzero((faces == vertex).any(axis=1) & lips)
                    kink = min(kink, float(np.abs(normals[at] @ normals[at].T).min()))
                    self.assertLess(_most_opposed(surface, [vertex]), -0.999)
                self.assertLess(kink, 0.99)

    def test_no_vertex_triangle_pair_of_opposite_lips_is_excluded(self):
        for name, surface in self.surfaces.items():
            with self.subTest(state=name):
                body = self.bodies[name]
                lip_vt, lip_ee = _lip_pairs(surface, len(body.rest))
                vt, ee = _dense_filters(surface)
                self.assertGreater(lip_vt.sum(), 300)
                self.assertGreater(lip_ee.sum(), 800)
                self.assertEqual((lip_vt & vt).sum(), 0)
                # As on a flat incision, the ring rule excludes the pair of edges that start at the nodes of the
                # tetrahedron in which the cut ends; this blade ends once.
                self.assertEqual((lip_ee & ee).sum(), 1)
                audit = surface.audit(body.state.particle_q, radius=1.2 * CONTACT_RADIUS)
                self.assertEqual((audit.lip_vt_filtered, audit.lip_ee_filtered), (0, 1))
                # The audit runs in the state of the cut, where the lips are flat and closed.
                _assert_clean(self, audit)
                self.assertGreater(audit.lip_vt_pairs, 200)

    def test_a_crack_front_vertex_joins_neighbours_of_one_side_only(self):
        for name, surface in self.surfaces.items():
            with self.subTest(state=name):
                faces = surface.faces.numpy()
                normals, usable = _published_normals(surface)
                vt, _ = _dense_filters(surface)
                front = surface.vertex_classes == VERTEX_FRONT
                lips = usable & (surface.face_kinds == 2)
                same_side = opposite = kinked = 0
                for vertex in np.flatnonzero(front):
                    at = np.flatnonzero((faces == vertex).any(axis=1) & lips)
                    for first in at:
                        others = faces[first][~front[faces[first]]]
                        for second in at[at != first]:
                            # The kinks stay far below a right angle: two faces of one lip look the same way.
                            alike = normals[first] @ normals[second]
                            kinked += len(others) * int(abs(alike) < 0.99)
                            if alike > 0.0:
                                # A neighbour of the vertex on one lip is within one hop of it on that lip.
                                self.assertTrue(vt[others, second].all())
                                same_side += len(others)
                            else:
                                # The same neighbour stays a partner of the triangles of the other lip there.
                                self.assertFalse(vt[others, second].any())
                                opposite += len(others)
                self.assertGreater(same_side, 50)
                self.assertGreater(opposite, 50)
                # Pairs of faces that the cosine 0.99 would call neither one lip nor two.
                self.assertGreater(kinked, 10)

    def test_a_proxy_can_lie_in_front_of_the_plane_of_a_boundary_face_at_its_vertex(self):
        # A step meets three planes. On the pulled body one vertex of the rim carries more planes than that,
        # kinked against each other: its proxy ends 0.039 mm in front of the plane of one original boundary face
        # there. It is bound with convex weights to a fragment that shares a node with the vertex.
        for name, measured in (("bent", 0.0), ("pulled", 3.87e-5)):
            with self.subTest(state=name):
                body, surface = self.bodies[name], self.surfaces[name]
                faces = surface.faces.numpy()
                normals, usable = _published_normals(surface)
                step = _proxy_rest(surface, body) - surface.surface_rest_positions.numpy().astype(np.float64)
                exterior = np.flatnonzero(usable & (surface.face_kinds == 0))
                ahead = np.zeros(surface.vertex_count)
                for corner in range(3):
                    vertex = faces[exterior, corner]
                    np.maximum.at(ahead, vertex, _dot(step[vertex], normals[exterior]))
                self.assertEqual(int((ahead > 1.0e-6).sum()), int(measured > 0.0))
                self.assertAlmostEqual(ahead.max(), measured, delta=2.0e-6)
                outside = np.flatnonzero(ahead > 1.0e-6)
                np.testing.assert_array_equal(surface.vertex_classes[outside], VERTEX_RECESSED)
                weights, nodes = surface.proxy_weights.numpy(), surface.proxy_nodes.numpy()
                self.assertGreaterEqual(weights.min(), 0.0)
                tets = body.model.tet_indices.numpy()[: int(body.model.cut_fragment_count)]
                binding = surface.surface_nodes.numpy()
                for vertex in outside:
                    held = (tets == nodes[vertex]).all(axis=1)
                    self.assertTrue(held.any())
                    self.assertTrue(np.isin(tets[held], binding[vertex]).any())


class TestCutsThatMeet(unittest.TestCase):
    """Two or three cuts that meet: wedges of material, tool holes through lips, three cuts through a point."""

    def setUp(self):
        self.points, self.elements = _block()
        self.lower, self.upper = self.points.min(axis=0), self.points.max(axis=0)
        self.middle, self.size = 0.5 * (self.lower + self.upper), self.upper - self.lower
        self.height = self.middle[2] + 0.013 * self.size[2]
        self.centre = np.array((self.middle[0] + 0.017 * self.size[0], self.middle[1], self.height))
        self.radius = 0.08 * self.size.min()
        self.top = np.array((self.middle[0], self.middle[1], self.upper[2]))

    def wedge(self, degrees):
        """Return the block after two cuts through one line that make the angle ``degrees``."""
        body = CutBody(self.points, self.elements).cut(_tilted_quad(self.centre, 0.0))
        return body.cut(_tilted_quad(self.centre, degrees))

    def audit(self, body, surface):
        return surface.audit(body.state.particle_q, radius=1.2 * CONTACT_RADIUS)

    def test_cuts_that_meet_under_a_small_angle_leave_no_crack_front(self):
        for degrees in (3.0, 5.0, 8.0, 30.0):
            with self.subTest(degrees=degrees):
                body = self.wedge(degrees)
                surface = body.surface()
                # At the tip of the wedge of material between the cuts its two faces look against each other,
                # under a cosine below -0.99 up to 8.1 degrees. They are no lips of one cut: they do not coincide.
                opposed = _most_opposed(surface, range(surface.vertex_count))
                self.assertAlmostEqual(opposed, -np.cos(np.radians(degrees)), delta=1.0e-3)
                classes = np.bincount(surface.vertex_classes, minlength=5)
                self.assertEqual(classes[VERTEX_FRONT], 0)
                audit = self.audit(body, surface)
                _assert_clean(self, audit)
                self.assertGreater(audit.lip_vt_pairs, 1500)
                self.assertGreater(audit.lip_distance, DEPTH)
                self.assertEqual((audit.lip_vt_filtered, audit.lip_ee_filtered), (0, 0))

    def test_a_step_is_at_most_four_depths_long(self):
        body = self.wedge(20.0)
        surface = body.surface()
        published = surface.surface_rest_positions.numpy().astype(np.float64)
        length = np.linalg.norm(_proxy_rest(surface, body) - published, axis=1)
        # At the tip of a wedge of 20 degrees the point one depth behind both faces lies 1 / sin(10 degrees),
        # 5.8 depths, from the vertex. The step ends after four of them, 0.69 depths behind the faces.
        tip = np.flatnonzero(length > 3.9 * DEPTH)
        self.assertGreater(len(tip), 10)
        self.assertLess(length.max(), 4.0 * DEPTH * (1.0 + 1.0e-5))
        self.assertAlmostEqual(
            np.median(surface.proxy_depths[tip]), 4.0 * np.sin(np.radians(10.0)) * DEPTH, delta=1.0e-4 * DEPTH
        )
        np.testing.assert_array_equal(surface.vertex_classes[tip], VERTEX_SHALLOW)
        _assert_clean(self, self.audit(body, surface))

    def tool_cuts(self):
        """Yield the name, the body and the measured (shortened proxies, flipped faces) of cuts through a lip."""
        sheet = _quad(2, self.height)
        size, radius, top = self.size, self.radius, self.top
        body = CutBody(self.points, self.elements).cut(sheet)
        start = np.array((self.middle[0], self.lower[1] - radius, self.height + 0.3 * radius))
        yield "slice, sphere along the lip", body.cut_sphere(start, start + (0.0, 4.0 * radius, 0.0), radius), (5, 3)
        below, above = top - (0.0, 0.0, size[2] + 0.01), top + (0.0, 0.0, 0.01)
        body = CutBody(self.points, self.elements).cut(sheet)
        yield "slice, cylinder", body.cut_cylinder(below, above, radius), (6, 3)
        body = CutBody(self.points, self.elements).cut_cylinder(below, above, radius)
        yield "cylinder, slice", body.cut(sheet), (0, 3)
        # Two strokes of a sphere half a radius deep in the top face, the second turned by 40 degrees.
        step = 1.6 * radius
        first = top + (-1.5 * step, 0.0, -0.5 * radius)
        second = first + (step, 0.0, 0.0)
        third = second + step * np.array((np.cos(np.radians(40.0)), np.sin(np.radians(40.0)), 0.0))
        body = CutBody(self.points, self.elements).cut_sphere(first, second, radius)
        yield "two strokes of a sphere", body.cut_sphere(second, third, radius), (0, 6)

    def test_a_tool_cut_and_a_plane_cut_leave_a_proxy_that_does_not_cross_itself(self):
        for name, body, measured in self.tool_cuts():
            with self.subTest(cut=name):
                surface = body.surface()
                _assert_clean(self, self.audit(body, surface))
                self.assertEqual((int(surface.shortened.sum()), surface.flipped_faces), measured)
                # A shortened proxy keeps a part of its step; it is counted as shallow.
                shortened = np.flatnonzero(surface.shortened)
                self.assertTrue((surface.proxy_depths[shortened] > 0.0).all())
                np.testing.assert_array_equal(surface.vertex_classes[shortened], VERTEX_SHALLOW)
                self.assertFalse(surface.carried[shortened].any())

    def test_the_test_of_the_rest_state_removes_the_crossings_that_the_nearby_walls_prevent(self):
        # Without the planes of the cut faces that pass a vertex closely, a proxy next to the line of two cuts
        # is recessed through the other cut: measured, two crossings after a slice and a cylinder and three after
        # a cylinder and a slice when the rest state is not tested for crossings either. The test finds them, and
        # the proxies it shortens leave none.
        with mock.patch.object(embedded_surface, "_WALL_REACH", 0.0):
            for (name, body, _), shortened in zip(self.tool_cuts(), (7, 12, 7, 0), strict=True):
                with self.subTest(cut=name):
                    surface = body.surface()
                    _assert_clean(self, self.audit(body, surface))
                    self.assertEqual(int(surface.shortened.sum()), shortened)

    def test_a_carried_proxy_that_is_shortened_is_no_longer_carried(self):
        body = CutBody(self.points, self.elements).cut(_quad(2, self.height))
        before = body.surface()
        below, above = self.top - (0.0, 0.0, self.size[2] + 0.01), self.top + (0.0, 0.0, 0.01)
        body.cut_cylinder(below, above, self.radius)
        after = body.surface(previous=before, clone_sources=body.clone_sources)
        _assert_clean(self, self.audit(body, after))
        # Six proxies at the rim of the hole are shortened. Two of them belong to vertices of the slice whose
        # proxies were kept across the cut until then; of the 123 kept proxies 121 stay carried.
        shortened = after.surface_rest_positions.numpy()[after.shortened]
        old = before.surface_rest_positions.numpy()[before.proxy_depths > 0.0]
        self.assertEqual(len(shortened), 6)
        self.assertEqual(int((np.abs(shortened[:, None] - old[None]).max(axis=2) < TOUCHING).any(axis=1).sum()), 2)
        self.assertEqual(int(after.carried.sum()), 121)
        self.assertFalse((after.carried & after.shortened).any())

    def test_three_cuts_through_one_point(self):
        body = CutBody(self.points, self.elements, copies=8).cut(_quad(2, self.height))
        body.cut(_quad(0, self.middle[0] + 0.017 * self.size[0]))
        body.cut(_quad(1, self.middle[1] + 0.011 * self.size[1]))
        surface = body.surface()
        audit = self.audit(body, surface)
        _assert_clean(self, audit)
        self.assertGreater(audit.lip_vt_pairs, 3000)
        self.assertEqual(np.bincount(surface.vertex_classes, minlength=5).tolist(), [68, 512, 2, 0, 0])
        # Next to the lines where two cuts meet the proxies keep their depth from both: none had to be shortened.
        self.assertEqual((int(surface.shortened.sum()), surface.flipped_faces), (0, 3))

    def test_a_crack_front_vertex_is_recessed_from_a_second_cut_within_the_plane_of_the_first(self):
        # An incision in a plane z, then a cut through the whole block whose normal is the y axis turned by 30
        # degrees towards z. The front of the incision meets the second cut at four points; the vertex there, one
        # on either side of the second cut, carries both lips of the incision and a face of the second cut.
        span = 0.3 * self.size[0]
        body = CutBody(self.points, self.elements)
        body.cut(_quad(2, self.height, (self.middle[0] - span, -FAR), (self.middle[0] + span, FAR)))
        angle = np.radians(30.0)
        normal = np.array((0.0, np.cos(angle), np.sin(angle)))
        along, across = np.array((1.0, 0.0, 0.0)), np.array((0.0, -np.sin(angle), np.cos(angle)))
        centre = np.array((self.middle[0], self.middle[1] + 0.017 * self.size[1], self.height))
        body.cut(np.array([centre + FAR * (a * along + b * across) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]))
        surface = body.surface()
        step = _proxy_rest(surface, body) - surface.surface_rest_positions.numpy().astype(np.float64)
        front = np.flatnonzero(surface.vertex_classes == VERTEX_FRONT)
        moved = front[surface.proxy_depths[front] > 0.0]
        self.assertEqual((len(front), len(moved)), (42, 8))
        np.testing.assert_allclose(step[front[surface.proxy_depths[front] == 0.0]], 0.0, atol=1.0e-7)
        # Their proxies stay in the plane of the incision and lie one depth behind the second cut, 1 / cos(30
        # degrees) depths from the vertex.
        np.testing.assert_allclose(step[moved, 2], 0.0, atol=1.0e-7)
        np.testing.assert_allclose(np.abs(step[moved] @ normal), DEPTH, rtol=1.0e-3)
        np.testing.assert_allclose(surface.proxy_depths[moved], DEPTH, rtol=1.0e-3)
        _assert_clean(self, self.audit(body, surface))

    def test_a_proxy_keeps_its_depth_from_a_cut_that_passes_its_vertex(self):
        body = CutBody(self.points, self.elements).cut(_quad(2, self.height))
        before = body.surface()
        rest = before.surface_rest_positions.numpy().astype(np.float64)
        # A vertex in the interior of the lips, and a second cut whose plane passes half a millimetre beside it.
        inner = np.ones(before.vertex_count, dtype=bool)
        inner[before.faces.numpy()[before.face_kinds == 0]] = False
        inner = np.flatnonzero(inner)
        chosen = rest[inner[np.argmin(np.linalg.norm(rest[inner, :2] - self.middle[:2], axis=1))]]
        beside = 0.0005
        body.cut(_quad(0, chosen[0] + beside))
        after = body.surface(previous=before, clone_sources=body.clone_sources)
        fresh = body.surface()
        published = after.surface_rest_positions.numpy().astype(np.float64)
        proxies = _proxy_rest(after, body)
        here = np.flatnonzero(np.abs(published - chosen).max(axis=1) < TOUCHING)
        # The vertex is there once on either lip. Straight behind its lip, its old proxy would lie half a
        # millimetre behind the new cut face, in front of the proxies of that face, a depth behind it. The new
        # proxy ends a depth and half the distance of the vertex behind the new face.
        self.assertEqual(len(here), 2)
        self.assertFalse(after.carried[here].any())
        step = proxies[here] - published[here]
        np.testing.assert_allclose(-step[:, 0], DEPTH - 0.5 * beside, rtol=0.03)
        np.testing.assert_allclose(np.abs(step[:, 2]), DEPTH, rtol=0.03)
        np.testing.assert_array_equal(after.vertex_classes[here], VERTEX_RECESSED)
        # An old proxy has no step towards the new face, which asks for the depth less half the distance s of
        # the vertex, to 2 % of the depth: the proxies of the first cut are kept from s = 1.96 depths on. A build
        # without the previous surface gives the same proxies.
        plane = chosen[0] + beside
        old = np.flatnonzero(
            (np.abs(published[:, 2] - self.height) < TOUCHING) & (np.abs(published[:, 0] - plane) > TOUCHING)
        )
        self.assertEqual(len(old), int((before.proxy_depths > 0.0).sum()))
        near = np.abs(published[old, 0] - plane) < 1.96 * DEPTH
        self.assertGreater(near.sum(), 2)
        np.testing.assert_array_equal(after.carried[old], ~near)
        self.assertEqual(int(after.carried.sum()), int((~near).sum()))
        np.testing.assert_allclose(proxies, _proxy_rest(fresh, body), atol=1.0e-8)
        np.testing.assert_array_equal(after.vertex_classes, fresh.vertex_classes)
        _assert_clean(self, self.audit(body, after))
        self.assertEqual(int(after.shortened.sum()), 0)


class TestFilters(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        points, elements = _block()
        cls.bodies = {name: _scenario(name, points, elements, 0.3) for name in SCENARIOS}
        cls.surfaces = {name: body.surface() for name, body in cls.bodies.items()}

    @classmethod
    def tearDownClass(cls):
        del cls.bodies, cls.surfaces

    def test_incident_pairs_are_excluded(self):
        for name, surface in self.surfaces.items():
            with self.subTest(cut=name):
                faces, edges = surface.faces.numpy(), surface.edges.numpy()
                vt, ee = _dense_filters(surface)
                self.assertTrue(vt[faces.ravel(), np.repeat(np.arange(len(faces)), 3)].all())
                first, second = np.triu_indices(len(edges), k=1)
                shared = (edges[first][:, :, None] == edges[second][:, None, :]).any(axis=(1, 2))
                self.assertTrue(ee[first[shared], second[shared]].all())
                for row in _rows(surface.vt_filter_offsets, surface.vt_filter):
                    self.assertTrue((np.diff(row) > 0).all())
                for index, row in enumerate(_rows(surface.ee_filter_offsets, surface.ee_filter)):
                    self.assertTrue((np.diff(row) > 0).all() and (row > index).all())

    def test_no_pair_of_opposite_lips_is_excluded(self):
        for name in ("slice", "incision", "crossing"):
            with self.subTest(cut=name):
                surface, body = self.surfaces[name], self.bodies[name]
                lip_vt, lip_ee = _lip_pairs(surface, len(body.rest))
                vt, ee = _dense_filters(surface)
                self.assertGreater(lip_vt.sum(), 200)
                self.assertGreater(lip_ee.sum(), 600)
                self.assertEqual((lip_vt & vt).sum(), 0)
                # A tetrahedron in which an incision ends is left in three pieces that keep its four nodes, so the
                # cut cannot open inside it and the ring rule joins its nodes. Beside each end of the incision an
                # edge of either lip starts at such a node; the rule excludes that pair of edges.
                excluded = np.argwhere(lip_ee & ee)
                self.assertEqual(len(excluded), 2 if name == "incision" else 0)
                count = int(body.model.cut_fragment_count)
                fragments = body.model.tet_indices.numpy()[:count]
                clipped = np.sort(fragments[body.model.cut_volume_fractions.numpy()[:count] < 1.0], axis=1)
                nodes, edges = surface.surface_nodes.numpy(), surface.edges.numpy()
                single = (nodes == nodes[:, :1]).all(axis=1)
                for pair in excluded:
                    ends = [edges[edge][single[edges[edge]]] for edge in pair]
                    self.assertEqual([len(end) for end in ends], [1, 1])
                    first, second = (nodes[end[0], 0] for end in ends)
                    holding = clipped[(clipped == first).any(axis=1) & (clipped == second).any(axis=1)]
                    _, pieces = np.unique(holding, axis=0, return_counts=True)
                    self.assertEqual(pieces.max(), 3)
                # The audit finds exactly the other pairs as lip pairs, every one with a division plane.
                audit = surface.audit(body.state.particle_q, radius=0.008)
                self.assertEqual(audit.lip_vt_pairs, lip_vt.sum())
                self.assertEqual(audit.lip_ee_pairs, lip_ee.sum() - len(excluded))
                self.assertEqual((audit.lip_vt_unseparated, audit.lip_ee_unseparated), (0, 0))
                # The audit counts the excluded lip pairs itself, by a detection on the published surface.
                self.assertEqual((audit.lip_vt_filtered, audit.lip_ee_filtered), (0, len(excluded)))

    def test_three_rings_exclude_the_lips_next_to_a_crack_front(self):
        # With three rings a lip within two hops of a crack-front vertex is a neighbour of the other lip there:
        # 8 vertex-triangle and 26 edge-edge pairs of opposite lips of the incision, of 246 and 693. A cut
        # through the whole block has no front and loses none.
        for name, measured in (("slice", (0, 0)), ("incision", (8, 26)), ("crossing", (0, 0))):
            with self.subTest(cut=name):
                body = self.bodies[name]
                surface = body.surface(filter_rings=3)
                lip_vt, lip_ee = _lip_pairs(surface, len(body.rest))
                vt, ee = _dense_filters(surface)
                self.assertEqual(((lip_vt & vt).sum(), (lip_ee & ee).sum()), measured)
                audit = surface.audit(body.state.particle_q, radius=1.2 * CONTACT_RADIUS)
                self.assertEqual((audit.lip_vt_filtered, audit.lip_ee_filtered), measured)

    def test_pairs_that_share_a_material_point_are_excluded(self):
        for name in SCENARIOS:
            with self.subTest(cut=name):
                surface, body = self.surfaces[name], self.bodies[name]
                rest = surface.surface_rest_positions.numpy().astype(np.float64)
                faces, edges = surface.faces.numpy(), surface.edges.numpy()
                lip_vt, lip_ee = _lip_pairs(surface, len(body.rest))
                vt, ee = _dense_filters(surface)
                corners = rest[faces]
                distance, _ = _point_triangle(
                    rest[:, None], corners[None, :, 0], corners[None, :, 1], corners[None, :, 2]
                )
                self.assertTrue(vt[(distance < TOUCHING) & ~lip_vt].all())
                first, second = np.triu_indices(len(edges), k=1)
                a, b = rest[edges[first]], rest[edges[second]]
                distance, _, _ = _segment_segment(a[:, 0], a[:, 1], b[:, 0], b[:, 1])
                touching = distance < TOUCHING
                self.assertTrue(ee[first[touching], second[touching]][~lip_ee[first[touching], second[touching]]].all())
        # Where the lips of an incision share their nodes, the diagonals of their triangulations cross; a
        # cylinder leaves vertices on the sides of the triangles of the next fragment.
        # The counts are those of the pairs that only this rule excludes: two edges at one crack-front vertex,
        # one on either lip, share that vertex and are excluded by identity, not counted here.
        self.assertEqual(self.surfaces["slice"].material_pairs, (0, 0))
        self.assertEqual(self.surfaces["incision"].material_pairs, (0, 12))
        self.assertEqual(self.surfaces["cylinder"].material_pairs, (10, 27))

    def test_same_material_tests_tell_a_shared_point_from_a_near_one(self):
        nodes = np.array([[[-1, -1, 2, 5], [-1, -1, -1, 2], [-1, -1, -1, 5], [-1, -1, -1, 9]]])
        weights = np.array([[[0, 0, 0.4, 0.6], [0, 0, 0, 1.0], [0, 0, 0, 1.0], [0, 0, 0, 1.0]]])
        self.assertTrue(same_material_vt(nodes, weights)[0])
        moved = weights.copy()
        moved[0, 0, 2:] = (0.4 + 3.0e-6, 0.6 - 3.0e-6)
        self.assertTrue(same_material_vt(nodes, moved)[0])
        other = nodes.copy()
        other[0, 0, 2] = 7
        self.assertFalse(same_material_vt(other, weights)[0])
        # Two edges that cross as the diagonals of the quadrilateral of the nodes 1, 2, 3, 4 with the bindings
        # of its corners share its centre only if the corners are bound alike.
        corners = np.array([[[-1, -1, 1, 2], [-1, -1, 3, 4], [-1, -1, 1, 3], [-1, -1, 2, 4]]])
        halves = np.array([[[0, 0, 0.5, 0.5]] * 4])
        self.assertTrue(same_material_ee(corners, halves)[0])
        skewed = halves.copy()
        skewed[0, 0, 2:] = (0.3, 0.7)
        self.assertFalse(same_material_ee(corners, skewed)[0])
        apart = corners.copy()
        apart[0, 3] = (-1, -1, 2, 6)
        self.assertFalse(same_material_ee(apart, halves)[0])

    def test_a_crack_front_vertex_joins_neighbours_of_one_side_only(self):
        surface = self.surfaces["incision"]
        faces = surface.faces.numpy()
        normals, usable = _published_normals(surface)
        vt, _ = _dense_filters(surface)
        front = surface.vertex_classes == VERTEX_FRONT
        lips = usable & (surface.face_kinds == 2)
        same_side = opposite = 0
        for vertex in np.flatnonzero(front):
            at = np.flatnonzero((faces == vertex).any(axis=1) & lips)
            for first in at:
                for second in at:
                    alike = normals[first] @ normals[second]
                    others = faces[first][~front[faces[first]]]
                    if abs(alike) < 0.99 or len(others) == 0 or first == second:
                        continue
                    if alike > 0.0:
                        # A neighbour of the vertex on one lip is within one hop of it on that lip.
                        self.assertTrue(vt[others, second].all())
                        same_side += len(others)
                    else:
                        # The same neighbour stays a partner of the triangles of the other lip at the vertex.
                        self.assertFalse(vt[others, second].any())
                        opposite += len(others)
        self.assertGreater(same_side, 50)
        self.assertGreater(opposite, 50)

    def test_hops_through_the_material_of_clipped_fragments(self):
        # A cut 20 micrometres below the highest node of the block leaves a cap of that height. Its cut face
        # and its original faces are no partners: they are joined through the node, which is in the cap.
        points, elements = _block()
        top = int(np.argmax(points[:, 2]))
        body = CutBody(points, elements).cut(_quad(2, points[top, 2] - 2.0e-5))
        surface = body.surface()
        nodes, weights = surface.surface_nodes.numpy(), surface.surface_weights.numpy()
        faces = surface.faces.numpy()
        vt, _ = _dense_filters(surface)
        # The node of the cap is the top node or the copy the cut made of it; the other one is left to the part
        # below, where no surface vertex is bound to it alone.
        apex = np.flatnonzero((nodes % len(points) == top).all(axis=1) & (nodes == nodes[:, :1]).all(axis=1))
        self.assertEqual(len(apex), 1)
        row = nodes[apex[0], 0]
        cap = np.flatnonzero(
            ((nodes == row) & (weights > 0.99)).any(axis=1) & (surface.vertex_classes != VERTEX_EXTERIOR)
        )
        self.assertGreater(len(cap), 3)
        roof = np.flatnonzero((faces == apex[0]).any(axis=1))
        self.assertTrue(vt[np.ix_(cap, roof)].all())
        floor = np.flatnonzero(np.isin(faces, cap).any(axis=1) & (surface.face_kinds == 2))
        self.assertTrue(vt[apex[0], floor].all())
        audit = surface.audit(body.state.particle_q, radius=1.2 * CONTACT_RADIUS)
        _assert_clean(self, audit)
        # The proxies of the cap go a third of the way into its 20 micrometres, those below it the whole depth.
        self.assertTrue((surface.proxy_depths[cap] < 1.0e-5).all())
        self.assertGreater(audit.lip_distance, DEPTH)
        self.assertGreater(audit.lip_vt_pairs, 0)
        # The small cut face leaves vertices of one lip 25 micrometres from triangles of the same lip, two
        # hops away. A rest exclusion below the proxy depth takes these pairs and keeps the lips.
        self.assertLess(audit.distance, 1.0e-4)
        excluding = body.surface(rest_exclusion_radius=0.5 * DEPTH)
        excluded = excluding.audit(body.state.particle_q, radius=1.2 * CONTACT_RADIUS)
        _assert_clean(self, excluded)
        self.assertGreater(excluded.distance, 0.5 * DEPTH)
        self.assertEqual((excluded.lip_vt_pairs, excluded.lip_ee_pairs), (audit.lip_vt_pairs, audit.lip_ee_pairs))

    def test_rest_exclusion_below_the_proxy_depth_keeps_the_lips(self):
        for name in ("slice", "incision", "crossing"):
            with self.subTest(cut=name):
                body, plain = self.bodies[name], self.surfaces[name]
                surface = body.surface(rest_exclusion_radius=0.5 * DEPTH)
                before = plain.audit(body.state.particle_q, radius=0.004)
                after = surface.audit(body.state.particle_q, radius=0.004)
                self.assertEqual((after.lip_vt_pairs, after.lip_ee_pairs), (before.lip_vt_pairs, before.lip_ee_pairs))
                self.assertEqual(after.vt_pairs, before.vt_pairs - surface.rest_excluded[0])
                self.assertEqual(after.ee_pairs, before.ee_pairs - surface.rest_excluded[1])
                self.assertGreaterEqual(after.distance, 0.5 * DEPTH)
        self.assertGreater(min(self.bodies["crossing"].surface(rest_exclusion_radius=0.5 * DEPTH).rest_excluded), 0)
        with self.assertRaises(ValueError):
            self.bodies["slice"].surface(rest_exclusion_radius=DEPTH)


class TestAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        points, elements = _block()
        cls.bodies = {name: _scenario(name, points, elements, 0.3) for name in SCENARIOS}
        cls.surfaces = {name: body.surface() for name, body in cls.bodies.items()}

    @classmethod
    def tearDownClass(cls):
        del cls.bodies, cls.surfaces

    def test_published_cuts_are_clean(self):
        for name, surface in self.surfaces.items():
            with self.subTest(cut=name):
                audit = surface.audit(self.bodies[name].state.particle_q, radius=1.2 * CONTACT_RADIUS)
                _assert_clean(self, audit)
                if name in ("slice", "incision", "crossing"):
                    self.assertGreater(audit.lip_vt_pairs, 200)
                    self.assertGreater(audit.lip_distance, 0.9 * DEPTH)
                else:
                    self.assertEqual((audit.lip_vt_pairs, audit.lip_ee_pairs), (0, 0))

    def test_the_contact_detector_takes_the_surface_with_the_embedded_positions(self):
        for name, surface in self.surfaces.items():
            with self.subTest(cut=name):
                q = self.bodies[name].state.particle_q
                x = wp.zeros(surface.vertex_count, dtype=wp.vec3, device=DEVICE)
                surface.embed(q, x)
                detector = SurfaceContactDetector(surface, 1.2 * CONTACT_RADIUS, vt_capacity=64, ee_capacity=64)
                detector.detect(x)
                self.assertFalse(detector.overflow.numpy().any())
                audit = surface.audit(q, radius=1.2 * CONTACT_RADIUS)
                self.assertEqual(int(detector.vt_count.numpy().sum()), audit.vt_pairs)
                self.assertEqual(int(detector.ee_count.numpy().sum()), audit.ee_pairs)

    def moved(self, body, move):
        """Return the node positions with the part above the slice moved by ``move``, a map of positions."""
        count = int(body.model.cut_fragment_count)
        parts = _components(body.model.tet_indices.numpy()[:count], len(body.rest))
        used = np.zeros(len(body.rest), dtype=bool)
        used[body.model.tet_indices.numpy()[:count]] = True
        self.assertEqual(len(np.unique(parts[used])), 2)
        upper = used & (parts == parts[int(np.argmax(np.where(used, body.rest[:, 2], -np.inf)))])
        positions = body.rest.copy()
        positions[upper] = move(positions[upper])
        return wp.array(positions, dtype=wp.vec3, device=DEVICE)

    def test_lips_pushed_through_each_other_are_found(self):
        body, surface = self.bodies["slice"], self.surfaces["slice"]
        apart = surface.audit(self.moved(body, lambda p: p + (0.0, 0.0, 0.001)), radius=0.004)
        _assert_clean(self, apart)
        self.assertAlmostEqual(apart.lip_distance, 2.0 * DEPTH + 0.001, delta=2.0e-6)
        # Lowered by two depths, the proxies of the two lips coincide to the FP32 rounding: no plane divides a
        # pair that touches. Ten micrometres higher every pair has its plane again.
        closed = surface.audit(self.moved(body, lambda p: p - (0.0, 0.0, 2.0 * DEPTH)), radius=0.004)
        self.assertLess(closed.lip_distance, 1.0e-7)
        self.assertGreater(closed.lip_vt_unseparated, 50)
        self.assertGreater(closed.lip_ee_unseparated, 200)
        self.assertEqual(
            (closed.vt_unseparated, closed.ee_unseparated), (closed.lip_vt_unseparated, closed.lip_ee_unseparated)
        )
        near = surface.audit(self.moved(body, lambda p: p - (0.0, 0.0, 2.0 * DEPTH - 1.0e-5)), radius=0.004)
        self.assertAlmostEqual(near.lip_distance, 1.0e-5, delta=1.0e-6)
        self.assertEqual((near.vt_unseparated, near.ee_unseparated), (0, 0))
        self.assertEqual((near.lip_vt_unseparated, near.lip_ee_unseparated), (0, 0))
        # Lowered by 2 mm, the upper proxies lie 0.5 mm inside the lower part: the lip vertices are behind the
        # other lip and inside the other part, and the side walls of the two parts pass through each other.
        sunk = surface.audit(self.moved(body, lambda p: p - (0.0, 0.0, 0.002)), radius=0.004)
        self.assertGreater(sunk.crossings, 0)
        self.assertGreater(sunk.lip_vt_behind, 50)
        self.assertGreater(sunk.enclosed_vertices, 50)
        # The flat lips are 0.5 mm apart again, now on the wrong side; the crossing walls come closer.
        self.assertLess(sunk.lip_distance, 0.002 - 2.0 * DEPTH + 2.0e-6)
        # Tilted about a line in the cut, the upper sheet passes through the lower one.
        pivot = body.rest[: len(body.points)].mean(axis=0)
        angle = 0.05
        turn = np.array([[np.cos(angle), 0.0, np.sin(angle)], [0.0, 1.0, 0.0], [-np.sin(angle), 0.0, np.cos(angle)]])
        tilted = surface.audit(self.moved(body, lambda p: (p - pivot) @ turn.T + pivot), radius=0.004)
        self.assertGreater(tilted.crossings, 0)
        self.assertGreater(tilted.enclosed_vertices, 0)

    def test_vertices_inside_another_part_are_enclosed(self):
        # A cube of 3 mm, a second part of the mesh, is moved onto the crack-front vertex that lies deepest in
        # the block. Its eight corners then lie in the material of the block, 1.5 mm from the plane of the cut,
        # and see the rest of the cube under an eighth of the full solid angle: winding number 1.125. The front
        # vertex in the centre of the cube sees the block under nearly the full angle and the cube under the
        # full one: measured 1.990. No other vertex of the block lies within 15 mm.
        half = 0.0015
        points, elements = _block()
        cube, cube_elements = _block((1, 1, 1), (2.0 * half,) * 3, jitter=0.0)
        away = np.array((0.4, 0.3, 0.3))
        lower, upper = points.min(axis=0), points.max(axis=0)
        middle, size = 0.5 * (lower + upper), upper - lower
        body = CutBody(
            np.concatenate((points, cube - half + away)), np.concatenate((elements, cube_elements + len(points)))
        )
        span = 0.3 * size[0]
        body.cut(_quad(2, middle[2] + 0.013 * size[2], (middle[0] - span, -FAR), (middle[0] + span, FAR)))
        surface = body.surface()
        self.assertEqual(surface.audit(body.state.particle_q, radius=1.2 * CONTACT_RADIUS).enclosed_vertices, 0)
        rest = surface.rest_positions.numpy().astype(np.float64)
        of_block = np.abs(rest - away).max(axis=1) > 2.0 * half
        self.assertEqual(int((~of_block).sum()), 8)
        front = np.flatnonzero(surface.vertex_classes == VERTEX_FRONT)
        centre = rest[front[np.argmax(np.minimum(rest[front] - lower, upper - rest[front]).min(axis=1))]]
        self.assertEqual(int((np.abs(rest[of_block] - centre).max(axis=1) < 0.015).sum()), 1)
        positions = body.rest.copy()
        positions[np.arange(len(positions)) % len(body.points) >= len(points)] += centre - away
        audit = surface.audit(wp.array(positions, dtype=wp.vec3, device=DEVICE), radius=1.2 * CONTACT_RADIUS)
        self.assertEqual(audit.enclosed_vertices, 9)
        self.assertGreater(audit.crossings, 0)


@unittest.skipUnless(wp.get_device(DEVICE).is_cuda, "The Baymax counts are measured on a CUDA device.")
class TestBaymax(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.points, cls.elements = _baymax()

    def published(self, name):
        body = _scenario(name, self.points, self.elements, 0.12)
        surface = body.surface()
        audit = surface.audit(body.state.particle_q, radius=1.2 * CONTACT_RADIUS)
        _assert_clean(self, audit)
        classes = np.bincount(surface.vertex_classes, minlength=5)
        cut = surface.vertex_count - classes[VERTEX_EXTERIOR]
        # Every vertex of one lip is recessed; a few percent get less than the asked depth, where the material
        # behind the cut is thinner than three depths.
        self.assertEqual(classes[VERTEX_UNRECESSED], 0)
        self.assertLess(classes[VERTEX_SHALLOW], 0.03 * cut)
        return body, surface, audit, classes

    def test_full_slice(self):
        body, surface, audit, classes = self.published("slice")
        self.assertEqual(classes.tolist(), [4943, 1655, 15, 0, 0])
        self.assertEqual((audit.lip_vt_pairs, audit.lip_ee_pairs), (9850, 28147))
        self.assertGreater(audit.lip_distance, 0.9 * DEPTH)
        published = body.cutter.surface
        count = int(published.count.numpy()[0])
        self.assertTrue(_same_partition(build_surface_vertex_ids(published, count)[: 3 * count], surface.vertex_ids))

    def test_partial_incision(self):
        _, surface, audit, classes = self.published("incision")
        self.assertEqual(classes.tolist(), [4951, 1069, 7, 127, 0])
        self.assertGreater(audit.lip_vt_pairs, 6000)
        self.assertGreater(audit.lip_distance, 0.8 * DEPTH)
        self.assertGreater(surface.material_pairs[1], 0)

    def test_two_crossing_cuts(self):
        _, _, audit, classes = self.published("crossing")
        self.assertEqual(classes.tolist(), [4943, 4909, 73, 0, 0])
        self.assertGreater(audit.lip_vt_pairs, 29000)
        self.assertGreater(audit.lip_distance, 0.4 * DEPTH)

    def test_sphere_cut(self):
        _, _, _, classes = self.published("sphere")
        self.assertEqual(classes.tolist(), [4941, 253, 2, 0, 0])

    def test_cylinder_cut(self):
        _, _, _, classes = self.published("cylinder")
        self.assertEqual(classes.tolist(), [4924, 2608, 22, 0, 0])

    def test_two_cuts_that_meet_under_five_degrees(self):
        lower, upper = self.points.min(axis=0), self.points.max(axis=0)
        middle, size = 0.5 * (lower + upper), upper - lower
        centre = np.array((middle[0] + 0.017 * size[0], middle[1], middle[2] + 0.013 * size[2]))
        body = CutBody(self.points, self.elements).cut(_tilted_quad(centre, 0.0))
        surface = body.cut(_tilted_quad(centre, 5.0)).surface()
        audit = surface.audit(body.state.particle_q, radius=1.2 * CONTACT_RADIUS)
        _assert_clean(self, audit)
        # The two faces of the wedge of material between the cuts are no lips, however small they are at its
        # tip: no vertex is a crack front. A tenth of the cut vertices, at the tip, get less than the depth.
        self.assertEqual(np.bincount(surface.vertex_classes, minlength=5).tolist(), [4943, 3191, 351, 0, 0])
        self.assertGreater(audit.lip_vt_pairs, 20000)
        self.assertGreater(audit.lip_distance, 0.5 * DEPTH)
        self.assertEqual((audit.lip_vt_filtered, audit.lip_ee_filtered), (0, 0))

    def test_proxies_are_carried_over_the_benchmark_strokes(self):
        body = CutBody(self.points, self.elements)
        strokes = (
            _quad(2, 0.3, (-0.12, -1.0), (0.12, 1.0)),
            _quad(0, -0.3, (-1.0, -0.05), (1.0, 1.0)),
            _quad(0, 0.3, (-1.0, -0.05), (1.0, 1.0)),
        )
        surface = None
        for stroke in strokes:
            body.cut(stroke)
            recessed = 0 if surface is None else int((surface.proxy_depths > 0.0).sum())
            surface = body.surface(previous=surface, clone_sources=body.clone_sources)
            # The strokes lie far from each other: every proxy of the earlier ones is kept.
            self.assertEqual(int(surface.carried.sum()), recessed)
        self.assertEqual(np.bincount(surface.vertex_classes, minlength=5).tolist(), [4951, 1992, 46, 140, 0])
        _assert_clean(self, surface.audit(body.state.particle_q, radius=1.2 * CONTACT_RADIUS))


if __name__ == "__main__":
    unittest.main()
