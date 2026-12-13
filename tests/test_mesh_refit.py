# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Independent deforming-bound/query/conditional-capture parity for refits.

The helper is compared with ``Mesh.refit`` of the installed Warp as bits, with bounds
computed from the points alone, and its native assumptions with the installed sources.
"""

import os
import re
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp

from newton_solver_fem._src.geometry import mesh_refit
from newton_solver_fem._src.geometry.mesh_refit import GraphMeshRefit

NATIVE = Path(wp.__file__).parent / "native"


@wp.func_native("""
const wp::Mesh& m=*(const wp::Mesh*)id;
if(index<m.num_tris){lower.data[index]=m.lowers[index];upper.data[index]=m.uppers[index];}
if(index==0)mean.data[0]=m.average_edge_length;
""")
def _read_bounds(
    id: wp.uint64, index: int, lower: wp.array[wp.vec3], upper: wp.array[wp.vec3], mean: wp.array[float]
): ...


@wp.kernel(enable_backward=False)
def read_bounds(id: wp.uint64, lower: wp.array[wp.vec3], upper: wp.array[wp.vec3], mean: wp.array[float]):
    _read_bounds(id, wp.tid(), lower, upper, mean)


@wp.func_native("""
const wp::BVH& b = ((const wp::Mesh*)id)->bvh;
if(index<b.max_nodes){
    const wp::BVHPackedNodeHalf& a=b.node_lowers[index];
    const wp::BVHPackedNodeHalf& c=b.node_uppers[index];
    lower.data[index]=wp::vec3(a.x,a.y,a.z);
    upper.data[index]=wp::vec3(c.x,c.y,c.z);
    links.data[index]=wp::vec4i(a.i,c.i,a.b,b.node_parents[index]);
    counts.data[index]=b.node_counts[index];
}
if(index<b.num_items) primitives.data[index]=b.primitive_indices[index];
if(index==0){
    root.data[0]=*b.root;
    root.data[1]=b.num_items;
    root.data[2]=(b.item_lowers==((const wp::Mesh*)id)->lowers)&&(b.item_uppers==((const wp::Mesh*)id)->uppers);
    root.data[3]=b.num_leaf_nodes;
    root.data[4]=b.max_nodes;
}
""")
def _read_tree(
    id: wp.uint64,
    index: int,
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    links: wp.array[wp.vec4i],
    counts: wp.array[int],
    primitives: wp.array[int],
    root: wp.array[int],
): ...


@wp.kernel(enable_backward=False)
def read_tree(
    id: wp.uint64,
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    links: wp.array[wp.vec4i],
    counts: wp.array[int],
    primitives: wp.array[int],
    root: wp.array[int],
):
    _read_tree(id, wp.tid(), lower, upper, links, counts, primitives, root)


def read_nodes(mesh, nodes, triangles):
    """Every node slot of the mesh's BVH: bounds, (first, second, leaf flag, parent), child counter; then the
    primitive order, the root and the number of threads Warp starts for a refit (``num_leaf_nodes``).

    ``nodes`` must be the BVH's ``max_nodes`` and its item bounds the mesh's triangle bounds."""
    low = wp.empty(nodes, dtype=wp.vec3, device=mesh.device)
    high = wp.empty_like(low)
    links = wp.empty(nodes, dtype=wp.vec4i, device=mesh.device)
    counts = wp.empty(nodes, dtype=int, device=mesh.device)
    primitives = wp.full(triangles, -1, dtype=int, device=mesh.device)
    root = wp.empty(5, dtype=int, device=mesh.device)
    launch = [mesh.id, low, high, links, counts, primitives, root]
    wp.launch(read_tree, max(nodes, triangles), launch, device=mesh.device)
    root = root.numpy()
    assert root[1] == triangles and root[2] == 1 and root[4] == nodes, (root, triangles, nodes)
    return low.numpy(), high.numpy(), links.numpy(), counts.numpy(), primitives.numpy(), int(root[0]), int(root[3])


def tree_bounds(mesh, nodes, triangles):
    """The nodes reached from the root, in the order of the walk."""
    low, high, links, _, _, root, _ = read_nodes(mesh, nodes, triangles)
    pending = [root]
    live = []
    while pending:
        index = pending.pop()
        assert index not in live and 0 <= index < nodes, (index, links)
        live.append(index)
        if not links[index, 2]:
            pending.extend(links[index, :2])
    return np.asarray(live), low[live], high[live], links[live]


def bits(values):
    """The float32 values as their bit patterns, so that signed zeros and NaN payloads count."""
    return np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)


def expected_from_points(corners, links, primitives, root):
    """Bounds of every node reached from the root, from the triangle corners and Warp's node conventions alone.

    A leaf holds the primitives ``primitives[first:second]``; any other node the children ``first`` and
    ``second``. Returns {node: (lower, upper)} and the primitives in the order the leaves hold them.
    """
    low, high = corners.min(axis=1), corners.max(axis=1)
    bounds, held = {}, []

    def visit(index):
        first, second, leaf, _ = (int(value) for value in links[index])
        if leaf:
            items = primitives[first:second]
            assert len(items) > 0, (index, first, second)
            held.extend(int(item) for item in items)
            bounds[index] = low[items].min(axis=0), high[items].max(axis=0)
        else:
            a, b = visit(first), visit(second)
            bounds[index] = np.minimum(a[0], b[0]), np.maximum(a[1], b[1])
        return bounds[index]

    visit(root)
    return bounds, held


def exact_edge_sums(corners):
    """Per triangle the sum of its three edge lengths, from the float32 corners in float64."""
    corners = corners.astype(np.float64)
    return sum(np.linalg.norm(corners[:, i] - corners[:, j], axis=1) for i, j in ((0, 1), (0, 2), (1, 2)))


def documented_mean(edges):
    """The mean as the helper documents it: the float32 edge sums added in float64, in chunks of 256 and then
    over the chunks, divided by the number of edges and rounded to float32 once."""
    total = 0.0
    for start in range(0, len(edges), 256):
        chunk = 0.0
        for value in edges[start : start + 256]:
            chunk += float(value)
        total += chunk
    return np.float32(total / (3 * len(edges)))


@wp.kernel(enable_backward=False)
def query(mesh: wp.uint64, points: wp.array[wp.vec3], values: wp.array[wp.vec4], faces: wp.array[int]):
    i = wp.tid()
    hit = wp.mesh_query_point_sign_normal(mesh, points[i], 1.0)
    faces[i] = hit.face if hit.result else -1
    closest = wp.mesh_eval_position(mesh, hit.face, hit.u, hit.v)
    values[i] = wp.vec4(hit.sign, closest[0], closest[1], closest[2])


@wp.kernel(enable_backward=False)
def decrement(value: wp.array[int]):
    value[0] -= 1


def cube(n):
    positions = []
    indices = []
    lookup = {}
    planes = [
        ((1, -1, -1), (0, 2, 0), (0, 0, 2)),
        ((-1, -1, -1), (0, 0, 2), (0, 2, 0)),
        ((-1, 1, -1), (0, 0, 2), (2, 0, 0)),
        ((-1, -1, -1), (2, 0, 0), (0, 0, 2)),
        ((-1, -1, 1), (2, 0, 0), (0, 2, 0)),
        ((-1, -1, -1), (0, 2, 0), (2, 0, 0)),
    ]
    for base, u, v in planes:
        local = {}
        for i in range(n + 1):
            for j in range(n + 1):
                p = tuple(np.array(base) + np.array(u) * i / n + np.array(v) * j / n)
                if p not in lookup:
                    lookup[p] = len(positions)
                    positions.append(p)
                local[i, j] = lookup[p]
        for i in range(n):
            for j in range(n):
                a, b, c, d = local[i, j], local[i + 1, j], local[i + 1, j + 1], local[i, j + 1]
                indices.extend(((a, b, c), (a, c, d)))
    return np.asarray(positions, np.float32), np.asarray(indices, np.int32)


def measurements(mesh, count, points):
    low = wp.empty(count, dtype=wp.vec3, device=mesh.device)
    high = wp.empty_like(low)
    mean = wp.empty(1, dtype=float, device=mesh.device)
    wp.launch(read_bounds, count, [mesh.id, low, high, mean], device=mesh.device)
    values = wp.empty(len(points), dtype=wp.vec4, device=mesh.device)
    faces = wp.empty(len(points), dtype=int, device=mesh.device)
    wp.launch(query, len(points), [mesh.id, points, values, faces], device=mesh.device)
    return low.numpy(), high.numpy(), mean.numpy(), values.numpy(), faces.numpy()


def padding_sizes(gap, largest=1 << 30):
    """Byte counts of arrays that together hold more than ``gap`` bytes, none above ``largest``.

    One Warp array dimension holds at most 2**31 - 1 elements, and the gap between the use of a device pool
    and its high-water mark grows past that when other tests ran in the process before.
    """
    sizes, remaining = [], gap + 1
    while remaining > 0:
        sizes.append(min(remaining, largest))
        remaining -= sizes[-1]
    return sizes


def pad_pool_to_high_mark(device):
    """Raise the use of the device pool to its high-water mark; the returned arrays hold it there.

    Afterwards any allocation moves the mark, also one that is freed again. This allocates the whole gap.
    """
    wp.synchronize_device(device)
    gap = wp.get_mempool_used_mem_high(device) - wp.get_mempool_used_mem_current(device)
    return [wp.empty(size, dtype=wp.uint8, device=device) for size in padding_sizes(gap)]


def code(text):
    """C++ text without comments, every run of whitespace one blank."""
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return " ".join(re.sub(r"//[^\n]*", " ", text).split())


def block(text, opening):
    """The text from ``opening`` to the brace that closes its first ``{``."""
    start = text.index(opening)
    depth = 0
    for position in range(text.index("{", start), len(text)):
        depth += {"{": 1, "}": -1}.get(text[position], 0)
        if depth == 0:
            return text[start : position + 1]
    raise ValueError(opening)


def members(header, name):
    """The data members of a native struct of the installed Warp, in the order of their declaration."""
    body = block(code((NATIVE / header).read_text(encoding="utf-8")), f"struct {name} {{")
    found, depth, statement = [], 0, ""
    for char in body[body.index("{") :]:
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            statement = ""
        elif depth == 1 and char == ";":
            found.append(statement.strip())
            statement = ""
        elif depth == 1:
            statement += char
    return [item for item in found if item and "(" not in item]


class RefitTests(unittest.TestCase):
    def setUp(self):
        self.device = wp.get_device(os.environ.get("NEWTON_TEST_DEVICE", "cpu"))
        if not self.device.is_cuda:
            self.skipTest("CUDA-only mesh refit")

    def assert_helper_state_equals_native(self, mesh, refit, probes, *, mean_bits):
        """What the helper left in ``mesh`` against what ``Mesh.refit`` leaves for the same points.

        Returns the helper's and Warp's mean edge length. ``mesh`` ends refitted by Warp.
        """
        triangles = refit.count
        custom = measurements(mesh, triangles, probes), read_nodes(mesh, refit.nodes, triangles)
        mesh.refit()
        native = measurements(mesh, triangles, probes), read_nodes(mesh, refit.nodes, triangles)
        (low, high, mean, values, faces), (node_low, node_high, links, counts, primitives, root, _) = custom
        np.testing.assert_array_equal(bits(native[0][0]), bits(low))
        np.testing.assert_array_equal(bits(native[0][1]), bits(high))
        np.testing.assert_array_equal(bits(native[0][3]), bits(values))
        np.testing.assert_array_equal(native[0][4], faces)
        # Every node slot, reached from the root or not, and the child counters of the bottom-up pass.
        np.testing.assert_array_equal(bits(native[1][0]), bits(node_low))
        np.testing.assert_array_equal(bits(native[1][1]), bits(node_high))
        np.testing.assert_array_equal(native[1][2], links)
        np.testing.assert_array_equal(native[1][3], counts)
        np.testing.assert_array_equal(native[1][4], primitives)
        self.assertEqual(native[1][5], root)
        # The helper starts the threads Warp starts, and its mean is the one sum its docstring describes.
        self.assertEqual(native[1][6], refit.leaves)
        np.testing.assert_array_equal(bits(documented_mean(refit.edges.numpy())), bits(mean))
        if mean_bits:
            np.testing.assert_array_equal(bits(native[0][2]), bits(mean))
        else:
            np.testing.assert_allclose(mean, native[0][2], rtol=2e-6, atol=0)
        return float(mean[0]), float(native[0][2][0])

    def test_deformed_bounds_mean_closest_points_and_edge_signs(self):
        rng = np.random.default_rng(1211)
        device = os.environ.get("NEWTON_TEST_DEVICE", "cuda:0")
        for n in (1, 4, 16):
            base, triangles = cube(n)
            initial = (base * 0.01 + [0.03, -0.04, 0.006]).astype(np.float32)
            points_a = wp.array(initial, dtype=wp.vec3, device=device)
            points_b = wp.array(initial, dtype=wp.vec3, device=device)
            ids = wp.array(triangles.reshape(-1), dtype=int, device=device)
            a = wp.Mesh(points_a, ids)
            b = wp.Mesh(points_b, ids)
            refit = GraphMeshRefit(b)
            condition = wp.ones(1, dtype=int, device=device)

            def body(refit=refit, condition=condition):
                refit.refit()
                wp.launch(decrement, 1, [condition], device=device)

            refit.refit()
            with wp.ScopedCapture(device=device) as cap:
                condition.fill_(2)
                wp.capture_while(condition, body)
            for step in range(5):
                q = base.astype(float)
                q[:, 0] += 0.07 * np.sin(q[:, 1] + step * 0.2) * q[:, 2]
                q[:, 1] += 0.04 * q[:, 0] ** 2
                current = (q * 0.01 + [0.03, -0.04, 0.006]).astype(np.float32)
                points_a.assign(current)
                points_b.assign(current)
                a.refit()
                wp.capture_launch(cap.graph)
                # Random volume samples plus exact faces, edge midpoints,
                # vertices and nanometre offsets on either side of edges.
                corners = current[triangles]
                mid = (corners[:, 0] + corners[:, 1]) * 0.5
                query_points = np.concatenate(
                    (
                        rng.uniform(initial.min(0) - 0.003, initial.max(0) + 0.003, (2000, 3)),
                        current,
                        mid,
                        mid + [0, 0, 1e-9],
                        mid - [0, 0, 1e-9],
                        mid + [1e-7, 0, 0],
                        mid - [1e-7, 0, 0],
                    )
                )
                probes = wp.array(query_points, dtype=wp.vec3, device=device)
                x, y = measurements(a, len(triangles), probes), measurements(b, len(triangles), probes)
                np.testing.assert_array_equal(bits(x[0]), bits(y[0]))
                np.testing.assert_array_equal(bits(x[1]), bits(y[1]))
                np.testing.assert_allclose(x[2], y[2], rtol=2e-6, atol=0)
                np.testing.assert_array_equal(x[3], y[3])
                np.testing.assert_array_equal(x[4], y[4])
                self.assertEqual(condition.numpy()[0], 0)
                custom_tree = tree_bounds(b, refit.nodes, len(triangles))
                self.assert_helper_state_equals_native(b, refit, probes, mean_bits=False)
                native_tree = tree_bounds(b, refit.nodes, len(triangles))
                for expected, actual in zip(native_tree, custom_tree, strict=True):
                    np.testing.assert_array_equal(expected, actual)

    def test_one_and_two_leaf_trees_update_bounds_and_mean(self):
        for count in (1, 2):
            # Separate triangles and leaf_size=1 exercise both a single root
            # leaf and the last-child parent handoff without a large tree.
            q = np.array([[j + x, y, 0] for j in range(count) for x, y in ((0, 0), (0.5, 0), (0, 0.5))], np.float32)
            mesh = wp.Mesh(
                wp.array(q, dtype=wp.vec3, device=self.device),
                wp.array(np.arange(3 * count), dtype=int, device=self.device),
                bvh_leaf_size=1,
            )
            refit = GraphMeshRefit(mesh)
            self.assertEqual(refit.leaves, count)
            probes = wp.array([[0.1, 0.1, 0.03]], dtype=wp.vec3, device=self.device)
            previous_mean = None
            for scale in (1.0, 2.0, 0.25):
                mesh.points.assign(q * scale)
                refit.refit()
                custom_tree = tree_bounds(mesh, refit.nodes, count)
                mean, _ = self.assert_helper_state_equals_native(mesh, refit, probes, mean_bits=True)
                native_tree = tree_bounds(mesh, refit.nodes, count)
                for expected, actual in zip(native_tree, custom_tree, strict=True):
                    np.testing.assert_array_equal(expected, actual)
                if previous_mean is not None:
                    self.assertNotEqual(mean, previous_mean)
                previous_mean = mean

    def test_every_builder_and_leaf_size_matches_native_bits_and_the_points(self):
        # The trees of Warp's four builders differ in which slots hold leaves, in how many threads the
        # bottom-up pass starts (cuBQL: one per node) and in whether packed leaves keep muted children.
        rng = np.random.default_rng(2012)
        base, triangles = cube(6)
        ids = wp.array(triangles.reshape(-1), dtype=int, device=self.device)
        probes = wp.array(rng.uniform(-1.6, 1.6, (400, 3)), dtype=wp.vec3, device=self.device)
        started = {}
        for builder in ("lbvh", "sah", "median", "cubql"):
            for leaf_size in (1, 4, 8):
                with self.subTest(builder=builder, leaf_size=leaf_size):
                    points = wp.array(base, dtype=wp.vec3, device=self.device)
                    mesh = wp.Mesh(points, ids, bvh_constructor=builder, bvh_leaf_size=leaf_size)
                    refit = GraphMeshRefit(mesh)
                    started[builder, leaf_size] = refit.leaves
                    for step in range(3):
                        moved = (base * (1.0 + 0.3 * np.sin(step + base[:, ::-1]))).astype(np.float32)
                        # Zeros of either sign meet in one triangle and must come out as Warp writes them.
                        moved[:2] = ((-0.0, 0.0, -1.0), (0.0, -0.0, 1.0))
                        points.assign(moved)
                        refit.refit()
                        corners = moved[triangles]
                        low, high, links, _, primitives, root, _ = read_nodes(mesh, refit.nodes, len(triangles))
                        expected, held = expected_from_points(corners, links, primitives, root)
                        self.assertEqual(sorted(held), list(range(len(triangles))))
                        for node, (lower, upper) in expected.items():
                            np.testing.assert_array_equal(low[node], lower)
                            np.testing.assert_array_equal(high[node], upper)
                        mean, native_mean = self.assert_helper_state_equals_native(mesh, refit, probes, mean_bits=False)
                        # Each float32 edge sum is the exact one to a few roundings. Their float64 sum stays
                        # within that of the exact mean; Warp's float32 prefix scan adds its rounding on top.
                        sums = exact_edge_sums(corners)
                        np.testing.assert_allclose(refit.edges.numpy(), sums, rtol=1e-6, atol=0)
                        exact = float(sums.sum() / (3 * len(sums)))
                        ulp = float(np.spacing(np.float32(exact)))
                        self.assertLessEqual(abs(mean - exact), 2 * ulp)
                        self.assertLessEqual(abs(native_mean - exact), 16 * ulp)
        # One thread per triangle for LBVH and for single-triangle leaves, fewer for packed host trees.
        self.assertEqual(started["lbvh", 4], len(triangles))
        self.assertEqual(started["sah", 1], len(triangles))
        self.assertLess(started["sah", 8], started["sah", 4])
        self.assertLess(started["median", 8], started["median", 4])
        self.assertLess(started["cubql", 8], started["cubql", 4])

    def test_cubql_tree_with_more_refit_threads_than_triangles(self):
        # cuBQL starts one thread per node. With one triangle per leaf that is more threads than triangles,
        # and a pass over the triangle count would leave the leaves beyond it, and their ancestors, stale.
        # The triangles of cube(n) pair up in equal boxes that cuBQL keeps together, so this grid is jittered.
        rng = np.random.default_rng(31)
        nx, ny = 12, 18
        xs, ys = np.meshgrid(np.linspace(0, 1, nx + 1), np.linspace(0, 1, ny + 1), indexing="ij")
        base = np.stack((xs, ys, 0.1 * np.sin(7 * xs) * np.cos(5 * ys)), axis=-1).reshape(-1, 3)
        base = (base + rng.normal(size=base.shape) * 0.01).astype(np.float32)
        corner = np.arange((nx + 1) * (ny + 1)).reshape(nx + 1, ny + 1)
        a, b, c, d = corner[:-1, :-1], corner[1:, :-1], corner[1:, 1:], corner[:-1, 1:]
        triangles = np.concatenate((np.stack((a, b, c), -1).reshape(-1, 3), np.stack((a, c, d), -1).reshape(-1, 3)))
        triangles = triangles.astype(np.int32)
        points = wp.array(base, dtype=wp.vec3, device=self.device)
        ids = wp.array(triangles.reshape(-1), dtype=int, device=self.device)
        mesh = wp.Mesh(points, ids, bvh_constructor="cubql", bvh_leaf_size=1)
        refit = GraphMeshRefit(mesh)
        self.assertGreater(refit.leaves, len(triangles))
        probes = wp.array(rng.uniform(-0.2, 1.2, (200, 3)), dtype=wp.vec3, device=self.device)
        for step in range(3):
            moved = (base * (1.0 + 0.3 * np.sin(step + 1 + base[:, ::-1])) + [0.1 * step, 0, 0]).astype(np.float32)
            points.assign(moved)
            refit.refit()
            low, high, links, _, primitives, root, _ = read_nodes(mesh, refit.nodes, len(triangles))
            expected, held = expected_from_points(moved[triangles], links, primitives, root)
            self.assertEqual(sorted(held), list(range(len(triangles))))
            stale = [
                node
                for node, (lower, upper) in expected.items()
                if not (np.array_equal(low[node], lower) and np.array_equal(high[node], upper))
            ]
            self.assertEqual(
                stale, [], f"step {step}: {len(stale)} of {len(expected)} reachable nodes hold stale bounds"
            )
            self.assert_helper_state_equals_native(mesh, refit, probes, mean_bits=False)

    def test_mean_of_equal_triangles_is_exact_where_the_native_scan_drifts(self):
        # Every edge sum of 2000 copies of one triangle is the same float32 value, so the exact mean is that
        # of the one triangle. The helper's float64 sum gives it. Warp's float32 prefix scan rounds at every
        # addition; how far that carries its mean away is stated in the helper's docstring.
        q = np.array([[0.1, 0.2, 0.3], [0.7, 0.2, 0.3], [0.1, 0.9, 0.3]], np.float32)
        low, high = wp.empty(1, dtype=wp.vec3, device=self.device), wp.empty(1, dtype=wp.vec3, device=self.device)
        mean = wp.empty(1, dtype=float, device=self.device)

        def mean_of(mesh, update):
            update()
            wp.launch(read_bounds, 1, [mesh.id, low, high, mean], device=self.device)
            return mean.numpy()[0]

        def mesh_of(copies):
            ids = wp.array(np.tile(np.arange(3, dtype=np.int32), copies), dtype=int, device=self.device)
            return wp.Mesh(wp.array(q, dtype=wp.vec3, device=self.device), ids)

        one = mesh_of(1)
        single = mean_of(one, one.refit)
        many = mesh_of(2000)
        helper = mean_of(many, GraphMeshRefit(many).refit)
        native = mean_of(many, many.refit)
        np.testing.assert_array_equal(bits(helper), bits(single))
        np.testing.assert_allclose(native, helper, rtol=2e-6, atol=0)
        steps = abs(int(bits(native)[0]) - int(bits(helper)[0]))
        documented = re.search(
            r"up to (\d+) (?:float32 steps|units in the last place)", " ".join(mesh_refit.__doc__.split())
        )
        self.assertIsNotNone(documented, "the docstring states how far the two means were seen apart")
        self.assertLessEqual(
            steps,
            int(documented.group(1)),
            "Mesh.refit's mean lies further from the helper's than the docstring of mesh_refit.py states",
        )

    def test_one_triangle_mean_is_the_native_float32_edge_sum(self):
        # With one triangle the scan adds nothing: the mean is the float32 edge sum over three, in Warp's
        # precompiled kernel and in the helper's runtime-compiled one. Equal bits are equal edge sums.
        rng = np.random.default_rng(7)
        q = rng.normal(size=(3, 3)).astype(np.float32)
        mesh = wp.Mesh(
            wp.array(q, dtype=wp.vec3, device=self.device), wp.array([0, 1, 2], dtype=int, device=self.device)
        )
        refit = GraphMeshRefit(mesh)
        low, high = wp.empty(1, dtype=wp.vec3, device=self.device), wp.empty(1, dtype=wp.vec3, device=self.device)
        mean = wp.empty(1, dtype=float, device=self.device)
        means = []
        for _ in range(300):
            scale = 10.0 ** rng.uniform(-4, 3)
            offset = rng.normal(size=3) * scale * rng.uniform(0, 30)
            mesh.points.assign((rng.normal(size=(3, 3)) * scale + offset).astype(np.float32))
            pair = []
            for update in (refit.refit, mesh.refit):
                update()
                wp.launch(read_bounds, 1, [mesh.id, low, high, mean], device=self.device)
                pair.append(mean.numpy()[0])
            means.append(pair)
        means = np.asarray(means, dtype=np.float32)
        self.assertEqual(len(np.unique(means[:, 0])), 300)
        np.testing.assert_array_equal(bits(means[:, 1]), bits(means[:, 0]))

    def test_refit_allocates_nothing_from_the_device_pool(self):
        if not wp.is_mempool_enabled(self.device):
            self.skipTest("the measure is the memory pool of the device")
        base, triangles = cube(16)
        mesh = wp.Mesh(
            wp.array(base, dtype=wp.vec3, device=self.device),
            wp.array(triangles.reshape(-1), dtype=int, device=self.device),
        )
        refit = GraphMeshRefit(mesh)
        refit.refit()
        mesh.refit()

        def pool():
            wp.synchronize_device(self.device)
            return wp.get_mempool_used_mem_current(self.device), wp.get_mempool_used_mem_high(self.device)

        # Raise the use of the pool to its high-water mark, so that any allocation moves the mark, also one
        # that is freed again. After other tests the gap is gigabytes: more than one array holds.
        padding = pad_pool_to_high_mark(self.device)
        marks = pool()
        self.assertEqual(marks[0], marks[1])
        for _ in range(5):
            refit.refit()
        self.assertEqual(pool(), marks)
        # The measure sees the scan scratch of Warp's own refit, which is why this helper exists.
        mesh.refit()
        self.assertGreater(pool()[1], marks[1])
        del padding

    def test_winding_mesh_rejected_without_mutation(self):
        q, triangles = cube(1)
        device = os.environ.get("NEWTON_TEST_DEVICE", "cuda:0")
        points = wp.array(q, dtype=wp.vec3, device=device)
        indices = wp.array(triangles.reshape(-1), dtype=int, device=device)
        mesh = wp.Mesh(points, indices, support_winding_number=True)
        # Warp 1.20.0 states in public what the helper reads from the native solid-angle pointer.
        self.assertTrue(mesh.support_winding_number)
        probes = wp.array([[0.1, 0.2, 0.3], [1.5, 0.0, 0.0]], dtype=wp.vec3, device=device)
        nodes = 2 * len(triangles) - 1

        def state():
            return (*measurements(mesh, len(triangles), probes), *read_nodes(mesh, nodes, len(triangles))[:5])

        before = state()
        with self.assertRaisesRegex(ValueError, "winding"):
            GraphMeshRefit(mesh)
        for expected, actual in zip(before, state(), strict=True):
            np.testing.assert_array_equal(expected.view(np.uint32), actual.view(np.uint32))
        plain = wp.Mesh(points, indices)
        self.assertFalse(plain.support_winding_number)
        GraphMeshRefit(plain)

    def test_unsupported_version_and_replaced_storage_are_rejected(self):
        q, triangles = cube(1)
        mesh = wp.Mesh(
            wp.array(q, dtype=wp.vec3, device=self.device),
            wp.array(triangles.reshape(-1), dtype=int, device=self.device),
        )
        # One version is supported, the installed one; the pin before it is refused like any other.
        self.assertEqual(mesh_refit.SUPPORTED_WARP, "1.20.0")
        for version in ("future", "1.17.0", "1.20.1", "1.20.0.dev0"):
            with self.subTest(version=version), patch.object(wp, "__version__", version):
                with self.assertRaisesRegex(ValueError, rf"validated Warp 1\.20\.0 native .* got Warp {version}$"):
                    GraphMeshRefit(mesh)
        refit = GraphMeshRefit(mesh)
        mesh.points = wp.clone(mesh.points)
        with self.assertRaisesRegex(ValueError, "replacing mesh storage"):
            refit.refit()
        # The index storage alone, with the points the helper was built on.
        refit = GraphMeshRefit(mesh)
        refit.refit()
        mesh.indices = wp.clone(mesh.indices)
        self.assertIs(mesh.points, refit.points)
        with self.assertRaisesRegex(ValueError, "replacing mesh storage"):
            refit.refit()

    def test_empty_tree_is_rejected(self):
        # Warp builds no CUDA mesh without triangles, so the counts the constructor reads from the native
        # structs are replaced here: triangles, refit threads, node slots.
        q, triangles = cube(1)
        mesh = wp.Mesh(
            wp.array(q, dtype=wp.vec3, device=self.device),
            wp.array(triangles.reshape(-1), dtype=int, device=self.device),
        )
        launch = wp.launch
        for counts in ((0, 1, 1), (12, 0, 23), (12, 12, 0), (-1, 12, 23)):

            def read(kernel, dim, inputs, counts=counts, **options):
                if kernel is not mesh_refit.metadata:
                    return launch(kernel, dim, inputs, **options)
                inputs[1].assign(np.array((*counts, 0), dtype=np.int32))

            with self.subTest(counts=counts), patch.object(wp, "launch", side_effect=read) as launched:
                with self.assertRaisesRegex(ValueError, "nonempty valid BVH"):
                    GraphMeshRefit(mesh)
                self.assertEqual(launched.call_count, 1)
        self.assertEqual(GraphMeshRefit(mesh).count, len(triangles))


class GuardTests(unittest.TestCase):
    """What the constructor refuses before it reads a native struct; no CUDA device is needed."""

    def test_cpu_mesh_is_rejected(self):
        q, triangles = cube(1)
        mesh = wp.Mesh(
            wp.array(q, dtype=wp.vec3, device="cpu"), wp.array(triangles.reshape(-1), dtype=int, device="cpu")
        )
        with patch.object(wp, "launch", side_effect=AssertionError("a kernel was launched for a CPU mesh")):
            with self.assertRaisesRegex(ValueError, "requires a CUDA mesh"):
                GraphMeshRefit(mesh)


class PoolPaddingTests(unittest.TestCase):
    """The padding of the pool test splits a gap that one array cannot hold; no device is needed."""

    def test_padding_holds_a_gap_beyond_one_array_dimension(self):
        # 3144763162 bytes lay between the pool's use and its mark where the whole suite reached the pool test.
        for gap in (0, 1, (1 << 30) - 1, 1 << 30, (1 << 31) - 1, 3144763162, 5 * (1 << 30) + 7):
            with self.subTest(gap=gap):
                sizes = padding_sizes(gap)
                self.assertEqual(sum(sizes), gap + 1)
                self.assertGreater(min(sizes), 0)
                self.assertLessEqual(max(sizes), 1 << 30)


class NativeSourceTests(unittest.TestCase):
    """The native structs and refit steps of the installed Warp are the ones the helper was compared with.

    Results equal to ``Mesh.refit`` do not show a member that a newer refit would also refresh; these do. A
    failure means: compare the named source of the installed Warp with that of Warp 1.20.0 before changing
    the expectation.
    """

    def test_the_structs_hold_the_members_the_helper_reads_and_writes(self):
        self.assertEqual(
            members("mesh.h", "Mesh"),
            [
                "array_t<vec3> points",
                "array_t<vec3> velocities",
                "array_t<int> indices",
                "vec3* lowers",
                "vec3* uppers",
                "SolidAngleProps* solid_angle_props",
                "int num_points",
                "int num_tris",
                "BVH bvh",
                "void* context",
                "float average_edge_length",
            ],
        )
        self.assertEqual(
            members("bvh.h", "BVH"),
            [
                "BVHPackedNodeHalf* node_lowers",
                "BVHPackedNodeHalf* node_uppers",
                "int* node_parents",
                "int* node_counts",
                "int* primitive_indices",
                "int max_depth",
                "int max_nodes",
                "int num_nodes",
                "int num_leaf_nodes",
                "int* root",
                "vec3* item_lowers",
                "vec3* item_uppers",
                "int* item_groups",
                "int num_items",
                "int leaf_size",
                "int constructor_type",
                "void* context",
            ],
        )
        self.assertEqual(
            members("bvh.h", "BVHPackedNodeHalf"),
            ["float x", "float y", "float z", "unsigned int i : 31", "unsigned int b : 1"],
        )

    def test_the_leaf_loop_is_the_refit_kernel_of_the_installed_warp(self):
        source = (NATIVE / "bvh.cu").read_text(encoding="utf-8")
        kernel = block(source, "__global__ void bvh_refit_kernel(")
        snippet = mesh_refit._refit_leaf.native_snippet
        loop = snippet[snippet.index("    if (index < n) {") : snippet.index("#endif")]
        self.assertEqual(code(loop), code(kernel[kernel.index("    if (index < n) {") : kernel.rindex("}")]))
        # The names the loop uses are the kernel's arguments, bound to the same members in the same order.
        launch = code(block(source, "void bvh_refit_device(BVH& bvh)"))
        self.assertIn(
            "(bvh.num_leaf_nodes, bvh.node_parents, bvh.node_counts, bvh.primitive_indices, bvh.node_lowers, "
            "bvh.node_uppers, bvh.item_lowers, bvh.item_uppers)",
            launch,
        )
        for name in ("num_leaf_nodes", "node_parents", "node_counts", "primitive_indices", "node_lowers"):
            self.assertIn(f"=bvh.{name};", snippet.replace(" ", ""))
        for name in ("node_uppers", "item_lowers", "item_uppers"):
            self.assertIn(f"=bvh.{name};", snippet.replace(" ", ""))

    def test_the_refit_steps_of_the_installed_warp_are_the_compared_ones(self):
        # The steps of Mesh.refit on CUDA, comments and layout aside. The helper repeats each of them:
        # per triangle the float32 edge sum and the bounds, the mean over 3 n edges, the cleared child
        # counters over max_nodes and the bottom-up kernel over num_leaf_nodes.
        triangle = (
            "const int tid = blockIdx.x * blockDim.x + threadIdx.x; if (tid < n) { int i = indices[tid * 3 + 0]; "
            "int j = indices[tid * 3 + 1]; int k = indices[tid * 3 + 2]; "
            "vec3 p = points[i]; vec3 q = points[j]; vec3 r = points[k]; "
        )
        compared = {
            "__global__ void compute_triangle_bounds(": (
                "mesh.cu",
                "__global__ void compute_triangle_bounds(int n, const vec3* points, const int* indices, "
                "vec3* lowers, vec3* uppers) { " + triangle + "vec3 lower = min(min(p, q), r); "
                "vec3 upper = max(max(p, q), r); lowers[tid] = lower; uppers[tid] = upper; } }",
            ),
            "__global__ void compute_mesh_edge_lengths(": (
                "mesh.cu",
                "__global__ void compute_mesh_edge_lengths(int n, const vec3* points, const int* indices, "
                "float* edge_lengths) { " + triangle + "edge_lengths[tid] = length(p - q) + length(p - r) + "
                "length(q - r); } }",
            ),
            "__global__ void compute_average_mesh_edge_length(": (
                "mesh.cu",
                "__global__ void compute_average_mesh_edge_length(int n, float* sum_edge_lengths, Mesh* m) "
                "{ m->average_edge_length = sum_edge_lengths[n - 1] / (3 * n); }",
            ),
            "int wp_mesh_refit_device(uint64_t id)": (
                "mesh.cu",
                "int wp_mesh_refit_device(uint64_t id) { wp::Mesh m; if (mesh_get_descriptor(id, m)) { "
                "ContextGuard guard(m.context); float* length_tmp_ptr = (float*)m.lowers; "
                "wp_launch_device( WP_CURRENT_CONTEXT, wp::compute_mesh_edge_lengths, m.num_tris, "
                "(m.num_tris, m.points, m.indices, length_tmp_ptr) ); "
                "scan_device(length_tmp_ptr, length_tmp_ptr, m.num_tris, true); "
                "wp_launch_device( WP_CURRENT_CONTEXT, wp::compute_average_mesh_edge_length, 1, "
                "(m.num_tris, length_tmp_ptr, (wp::Mesh*)id) ); "
                "wp_launch_device( WP_CURRENT_CONTEXT, wp::compute_triangle_bounds, m.num_tris, "
                "(m.num_tris, m.points, m.indices, m.lowers, m.uppers) ); "
                "if (m.solid_angle_props) { bvh_refit_with_solid_angle_device(m.bvh, m); } "
                "else { wp::bvh_refit_device(m.bvh); } return 1; } "
                'wp::set_error_string("Warp error: invalid mesh id"); return 0; }',
            ),
            "void bvh_refit_device(BVH& bvh)": (
                "bvh.cu",
                "void bvh_refit_device(BVH& bvh) { ContextGuard guard(bvh.context); "
                "if (!bvh.node_lowers || !bvh.node_uppers || !bvh.node_parents || !bvh.node_counts || "
                "!bvh.primitive_indices || bvh.num_leaf_nodes <= 0) { return; } "
                "wp_memset_device(WP_CURRENT_CONTEXT, bvh.node_counts, 0, sizeof(int) * bvh.max_nodes); "
                "wp_launch_device( WP_CURRENT_CONTEXT, bvh_refit_kernel, bvh.num_leaf_nodes, "
                "(bvh.num_leaf_nodes, bvh.node_parents, bvh.node_counts, bvh.primitive_indices, "
                "bvh.node_lowers, bvh.node_uppers, bvh.item_lowers, bvh.item_uppers) ); }",
            ),
        }
        for opening, (file, expected) in compared.items():
            with self.subTest(function=opening):
                self.assertEqual(block(code((NATIVE / file).read_text(encoding="utf-8")), opening), expected)
        # The scan of Mesh.refit is CUB's float32 inclusive sum with scratch it allocates per call.
        scan = code((NATIVE / "scan.cu").read_text(encoding="utf-8"))
        self.assertIn("cub::DeviceScan::InclusiveSum(", scan)
        self.assertIn("wp_alloc_device(", scan)


if __name__ == "__main__":
    unittest.main()
