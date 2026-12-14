# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""The host work of a cut frame in its faster forms: each gives what the form before it gave, bit for bit.

A cut replaces the neural solver of the cutting example, and the constructors on that way ran host code that a
faster form reproduces: the neighbour lists of the network, the corner order and the nodes of the cut fragments
of the potential, its soft nodes, the pieces of the momentum balance, the snapshot of the floor term, the
read-back of the cutter's diagnostics, and the detection of the surface pairs, which ran twice. The forms before
are kept in this file, as the references, and the package is compared with them in type, shape and every bit: on
small random meshes and on the cutting example with a small block for its body on any device and, on CUDA, on
the Baymax of the cutting example before its first frame and after each of the three strokes of
``docs/validation.md`` ("Cutting example").

Two of the forms write two indices into one integer, the neighbour lists (``low * N + high``) and the stable
order (``key << bits | position``). Both use 64 bits whatever the size of the mesh, and are compared here on
grids of the size of the body that comes next: more than 65,535 nodes, each with a copy, and 414,720
tetrahedra, where the squared node count and the product of keys and positions pass 2^32.

The rest volumes are left as they were, ``np.linalg.det`` of the rest matrices: no faster form gave its bits.

One result is not that of the form before. A solver built at a state detects its surface pairs once, there,
where the form before detected at the positions of the model and again at the state; the pairs that a
detection drops from full rows are counted, so ``contact_overflow`` and ``pair_list_overflow`` of a solver built
at a state hold its one detection and no longer the discarded one. The counts are fixed here with rows and a
pair list too small for the pairs.
"""

import dataclasses
import importlib.util
import os
import types
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import newton
import numpy as np
import warp as wp
from newton.viewer import ViewerNull

from newton_solver_fem import EmbeddedPlaneContact, IncrementalPotential, SelfContact, SolverNeuralSoftOptimizer
from newton_solver_fem._src.cutting import tetrahedral_cut
from newton_solver_fem._src.cutting.tetrahedral_cut import LinearCutSurface
from newton_solver_fem._src.solvers.neural_soft_optimizer import energy, network
from newton_solver_fem._src.solvers.neural_soft_optimizer import solver as solver_module
from newton_solver_fem.examples import _soft_baymax
from newton_solver_fem.examples import example_soft_baymax_cg as cg
from newton_solver_fem.examples import example_soft_baymax_neural as neural_example

_SPEC = importlib.util.spec_from_file_location("dat_cut_fixture", Path(__file__).with_name("dat_cut_fixture.py"))
fixture = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fixture)

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")
ON_CUDA = wp.get_device(DEVICE).is_cuda
ACTIVE = int(newton.ParticleFlags.ACTIVE)
DT = 1.0 / 120.0


# ---------------------------------------------------------------------------------------------------------------
# The forms before, as the references.


def old_neighbours(edges, vertex_count):
    """``MeshNeighbours.from_edges`` before: one ``np.unique`` over the keys of all directed pairs."""
    vertices = np.arange(vertex_count, dtype=np.int64)
    rows = np.concatenate((edges[:, 0], edges[:, 1], vertices)).astype(np.int64)
    columns = np.concatenate((edges[:, 1], edges[:, 0], vertices)).astype(np.int64)
    keys = np.unique(rows * vertex_count + columns)
    rows, columns = np.divmod(keys, vertex_count)
    degree = np.bincount(rows, minlength=vertex_count)
    offsets = np.concatenate(([0], np.cumsum(degree)))
    return columns.astype(np.int32), offsets.astype(np.int32), degree.astype(np.int32)


def old_pieces(tets, vertex_count):
    """``_pieces`` of the solver before: every edge in every round, the pieces numbered by ``np.unique``."""
    lowest = np.arange(vertex_count)
    first, others = np.repeat(tets[:, 0], 3), tets[:, 1:].reshape(-1)
    while True:
        a, b = lowest[first], lowest[others]
        apart = a != b
        if not apart.any():
            break
        a, b = a[apart], b[apart]
        lowest[np.maximum(a, b)] = np.minimum(a, b)
        while True:
            beyond = lowest[lowest]
            if np.array_equal(beyond, lowest):
                break
            lowest = beyond
    return np.unique(lowest, return_inverse=True)[1]


def old_potential(model):
    """The host arrays of ``IncrementalPotential`` as its constructor computed them before, by name."""
    active = (model.particle_flags.numpy() & ACTIVE) != 0
    rows = slice(None) if active.all() else np.flatnonzero(active).astype(np.int32)
    compact = not isinstance(rows, slice)
    count = len(rows) if compact else int(model.particle_count)
    mass = model.particle_mass.numpy().astype(np.float64)[rows]
    fixed = model.particle_inv_mass.numpy()[rows] == 0.0
    materials = model.tet_materials.numpy().astype(np.float64)
    mu, lam = materials[:, 0], materials[:, 1]
    used = (mu != 0.0) | (lam != 0.0)
    mu, lam = mu[used], lam[used]
    indices = model.tet_indices.numpy().reshape(-1, 4)[used]
    if compact:
        row_of_particle = np.full(model.particle_count, -1, dtype=np.int32)
        row_of_particle[rows] = np.arange(count, dtype=np.int32)
        indices = row_of_particle[indices]
    poses = model.tet_poses.numpy()[used]
    inverse_volume = 6.0 * np.linalg.det(poses.astype(np.float64))
    volume = 1.0 / inverse_volume
    constants = np.stack((volume * mu, volume * lam, 1.0 + 0.75 * mu / lam, inverse_volume / 6.0), axis=1)
    corners = indices.T.reshape(-1)
    offsets = np.zeros(count + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(np.bincount(corners, minlength=count))
    found = {
        "rows": rows if compact else None,
        "mass": mass,
        "fixed": fixed,
        "poses": poses,
        "_tet_indices": indices,
        "constants": constants,
        "_corner_offsets": offsets,
        "_corner_ids": np.argsort(corners, kind="stable").astype(np.int32),
        "_cut_fragments": None,
        "soft_nodes": None,
        # The corners of the tetrahedra without shear stiffness, shape (S, 4).
        "shearless_corners": indices[mu == 0.0],
    }
    fractions = getattr(model, "cut_volume_fractions", None)
    cut = np.zeros(0, dtype=np.int32)
    if fractions is not None and len(indices):
        fraction = fractions.numpy().astype(np.float64)[used]
        cut = np.flatnonzero(fraction < 1.0).astype(np.int32)
    if len(cut):
        cut_corners = indices[cut].T.reshape(-1)
        cut_nodes, node_of_corner = np.unique(cut_corners, return_inverse=True)
        cut_offsets = np.zeros(len(cut_nodes) + 1, dtype=np.int32)
        cut_offsets[1:] = np.cumsum(np.bincount(node_of_corner, minlength=len(cut_nodes)))
        found["_cut_fragments"] = cut
        found["_cut_nodes"] = cut_nodes.astype(np.int32)
        found["_cut_corner_offsets"] = cut_offsets
        found["_cut_corner_ids"] = np.argsort(node_of_corner, kind="stable").astype(np.int32)
        b = poses.astype(np.float64)
        b = np.concatenate((-b.sum(axis=1, keepdims=True), b), axis=1)
        kept = (volume * (mu + lam))[:, None] * (b * b).sum(axis=2)
        flat = indices.reshape(-1)
        node_kept = np.bincount(flat, weights=kept.reshape(-1), minlength=count)
        node_whole = np.bincount(flat, weights=(kept / fraction[:, None]).reshape(-1), minlength=count)
        shearless = np.bincount(flat, weights=np.repeat(mu == 0.0, 4), minlength=count) > 0
        # The free nodes whose fragments keep less than the share of their rest stiffness, shearless or not.
        found["soft_by_share"] = (node_kept < energy._SOFT_NODE_SHARE * node_whole) & ~fixed
        soft = found["soft_by_share"] & ~shearless
        if soft.any():
            together = np.zeros(count)
            np.maximum.at(together, flat, np.repeat(soft[indices].sum(axis=1), 4))
            found["soft_nodes"] = np.flatnonzero(soft).astype(np.int32)
            found["_soft_relaxation"] = (1.0 / together[soft]).astype(np.float32)
    return found


def old_floor(surface, particle_count, stiffness):
    """The snapshot of ``EmbeddedPlaneContact`` as its constructor read and computed it before, by name."""
    count = int(surface.count.numpy()[0])
    nodes = surface.vertex_nodes.numpy()[: 3 * count].copy()
    weights = surface.weights.numpy()[: 3 * count].copy()
    areas = surface.reference_area.numpy()[:count].copy()
    penalties = np.repeat(areas.astype(np.float64) * (stiffness / 3), 3)
    absolute = np.abs(weights.astype(np.float64))
    bounds = penalties[:, None] * absolute * absolute.sum(axis=1, keepdims=True)
    total_bound = np.zeros(particle_count, dtype=np.float64)
    np.add.at(total_bound, nodes.ravel(), bounds.ravel())
    return {
        "nodes": nodes,
        "weights": weights,
        "reference_area": areas,
        "sample_stiffness": penalties,
        "row_sums": weights.sum(axis=1),
        "total_bound": total_bound,
    }


def old_diagnostics(cutter, pending):
    """The diagnostics of ``LinearTetCut.propose`` before: nine read-backs, one array each."""
    return {
        "geometry_error": int(pending.error.numpy()[0]),
        "connectivity_error": int(cutter.candidate.error.numpy()[0]),
        "integration_error": int(cutter.integration_error.numpy()[0]),
        "surface_error": int(cutter.surface.error.numpy()[0]),
        "fragment_count": int(pending.count.numpy()[0]),
        "clone_count": int(cutter.candidate.clone_count.numpy()[0]),
        "triangle_count": int(cutter.surface.count.numpy()[0]),
        "changed_parents": int(np.count_nonzero(cutter.changed.numpy())),
    }


# ---------------------------------------------------------------------------------------------------------------
# Helpers.


def same(first, second):
    """Whether two arrays agree in type, shape and every bit."""
    first, second = np.asarray(first), np.asarray(second)
    return first.dtype == second.dtype and first.shape == second.shape and first.tobytes() == second.tobytes()


_SKIPPED = ("Model", "State", "Control", "NetworkWeights", "Device", "Graph", "Context", "Bvh", "Mesh")


def reachable_arrays(root, out=None, path="solver", seen=None):
    """Every array and number reachable from ``root`` as path -> NumPy array.

    Followed: the attributes of objects of this package and of namespaces, sequences, dicts, the closure of a
    function and the object of a bound method. The model, states, the network weights, graphs and Warp's
    hierarchy, whose nodes Warp does not expose, are recorded by their type alone.
    """
    out = {} if out is None else out
    seen = set() if seen is None else seen
    if root is None or isinstance(root, bool | int | float | str | np.generic):
        out[path] = np.array(repr(root))
    elif isinstance(root, wp.array):
        if id(root) not in seen:
            seen.add(id(root))
            out[path] = root.numpy().copy()
            out[path + "@dtype"] = np.array(f"{root.dtype.__name__}{tuple(root.shape)}")
    elif isinstance(root, np.ndarray):
        out[path] = root.copy()
    elif id(root) in seen:
        pass
    elif isinstance(root, list | tuple):
        seen.add(id(root))
        for index, item in enumerate(root):
            reachable_arrays(item, out, f"{path}[{index}]", seen)
    elif isinstance(root, dict):
        seen.add(id(root))
        for key in sorted(root, key=repr):
            reachable_arrays(root[key], out, f"{path}[{key!r}]", seen)
    elif isinstance(root, types.MethodType):
        seen.add(id(root))
        reachable_arrays(root.__self__, out, f"{path}<self>", seen)
    elif isinstance(root, types.FunctionType):
        seen.add(id(root))
        for name, cell in zip(root.__code__.co_freevars, root.__closure__ or (), strict=True):
            reachable_arrays(cell.cell_contents, out, f"{path}<{name}>", seen)
    else:
        seen.add(id(root))
        name, module = type(root).__name__, type(root).__module__ or ""
        if name in _SKIPPED or not (module.startswith("newton_solver_fem") or isinstance(root, types.SimpleNamespace)):
            out[path] = np.array(list(root)) if isinstance(root, wp.vec3 | wp.vec4) else np.array(f"<{name}>")
        else:
            for attribute in sorted(vars(root)):
                reachable_arrays(getattr(root, attribute), out, f"{path}.{attribute}", seen)
    return out


def defined_part(arrays):
    """``arrays`` of :func:`reachable_arrays` without what a detection leaves undefined.

    A detector fills each row up to its count and lists the tracked pairs in the order its threads arrive: the
    entries of a row behind its count and of the list behind the pair count are never read, and the list is
    compared sorted. The boxes that a row keeps from its traversal are scratch of the detection, allocated without
    a value and written before they are read.
    """
    scratch = ("._vt_boxes", "._ee_boxes")
    out = {k: v for k, v in arrays.items() if not k.endswith(scratch)}
    for key in arrays:
        base = key[: -len(".pair_count")]
        if not key.endswith(".pair_count") or f"{base}.vt_pairs" not in arrays:
            continue
        for rows, counts in (("vt_pairs", "vt_count"), ("ee_pairs", "ee_count")):
            pairs, count = arrays[f"{base}.{rows}"], arrays[f"{base}.{counts}"]
            out[f"{base}.{rows}"] = np.where(np.arange(pairs.shape[1])[None, :] < count[:, None], pairs, -1)
        listed, pair_count = arrays[f"{base}.pairs"], int(arrays[key][0])
        listed = listed[:pair_count] if pair_count <= len(listed) else listed[:0]
        out[f"{base}.pairs"] = listed[np.lexsort(listed.T[::-1])]
    return out


def differences(first, second):
    """The paths at which two results of :func:`defined_part` differ, with the paths that only one has."""
    return sorted(key for key in first.keys() | second.keys() if key not in first or key not in second) + sorted(
        key for key in first.keys() & second.keys() if not same(first[key], second[key])
    )


@contextmanager
def recorded_calls():
    """Record the inputs and the result of every call of the host forms while the block runs, by name."""
    calls = {name: [] for name in ("neighbours", "pieces", "order", "distinct")}

    def recording(name, function):
        def call(*arguments):
            kept = tuple(a.copy() if isinstance(a, np.ndarray) else a for a in arguments)
            result = function(*arguments)
            calls[name].append((kept, result))
            return result

        return call

    from_edges = recording("neighbours", network.MeshNeighbours.from_edges)
    with ExitStack() as stack:
        stack.enter_context(patch.object(network.MeshNeighbours, "from_edges", staticmethod(from_edges)))
        stack.enter_context(patch.object(solver_module, "_pieces", recording("pieces", solver_module._pieces)))
        stack.enter_context(patch.object(energy, "_stable_order", recording("order", energy._stable_order)))
        stack.enter_context(patch.object(energy, "_distinct_nodes", recording("distinct", energy._distinct_nodes)))
        yield calls


@contextmanager
def checked_diagnostics(case):
    """Compare the status that every ``propose`` reads back at once with the nine read-backs before it.

    Yields the list of the diagnostics seen, one dict per proposed edit, accepted or rejected.
    """
    seen = []
    original = tetrahedral_cut.LinearTetCut._diagnostics

    def diagnostics(self, pending, status):
        expected = old_diagnostics(self, pending)
        seen.append(expected)
        case.assertEqual(dict(zip(tetrahedral_cut._STATUS, status, strict=True)), expected)
        case.assertTrue(all(type(value) is int for value in status))
        return original(self, pending, status)

    with patch.object(tetrahedral_cut.LinearTetCut, "_diagnostics", diagnostics):
        yield seen


def random_cut_model(seed, *, whole=0.5, shearless=0.0):
    """A jittered block whose tetrahedra keep random volume fractions, as a cut leaves them; all particles active.

    The share ``whole`` of the tetrahedra keeps all of its volume, the others between a ten-thousandth and all
    of it, and the share ``shearless`` of them has no shear stiffness, ``mu = 0``. Returns the model and the
    fractions, shape (T,).
    """
    rng = np.random.default_rng(seed)
    points, tets = fixture.block(seed=seed)
    points = points.astype(np.float32).astype(np.float64)
    fractions = np.where(rng.random(len(tets)) < whole, 1.0, 10.0 ** rng.uniform(-4.0, 0.0, len(tets)))
    volumes = np.linalg.det(points[tets][:, 1:] - points[tets][:, :1]) / 6.0
    masses = np.zeros(len(points))
    np.add.at(masses, tets.ravel(), np.repeat(fixture.DENSITY * fractions * volumes / 4.0, 4))
    mu = fixture.YOUNG / (2 * (1 + fixture.POISSON))
    lam = fixture.YOUNG * fixture.POISSON / ((1 + fixture.POISSON) * (1 - 2 * fixture.POISSON))
    shear = np.full(len(tets), mu)
    if shearless:
        shear[rng.random(len(tets)) < shearless] = 0.0
    builder = newton.ModelBuilder()
    builder.add_particles(points.tolist(), np.zeros_like(points).tolist(), masses.tolist(), radius=[0.0] * len(points))
    for element, fraction, k_mu in zip(tets.tolist(), fractions.tolist(), shear.tolist(), strict=True):
        builder.add_tetrahedron(*element, k_mu=k_mu * fraction, k_lambda=lam * fraction, k_damp=0.0)
    model = builder.finalize(device=DEVICE)
    model.set_gravity((0.0, 0.0, -9.81))
    model.cut_volume_fractions = wp.array(fractions, dtype=wp.float32, device=DEVICE)
    return model, fractions


def uncut_model():
    """The jittered block of the fixture as it is, every tetrahedron whole and every particle active."""
    points, tets = fixture.block()
    volumes = np.linalg.det(points[tets][:, 1:] - points[tets][:, :1]) / 6.0
    masses = np.zeros(len(points))
    np.add.at(masses, tets.ravel(), np.repeat(fixture.DENSITY * volumes / 4.0, 4))
    mu = fixture.YOUNG / (2 * (1 + fixture.POISSON))
    lam = fixture.YOUNG * fixture.POISSON / ((1 + fixture.POISSON) * (1 - 2 * fixture.POISSON))
    builder = newton.ModelBuilder()
    builder.add_particles(points.tolist(), np.zeros_like(points).tolist(), masses.tolist(), radius=[0.0] * len(points))
    for element in tets.tolist():
        builder.add_tetrahedron(*element, k_mu=mu, k_lambda=lam, k_damp=0.0)
    model = builder.finalize(device=DEVICE)
    model.set_gravity((0.0, 0.0, -9.81))
    return model


def reset_at(solver, state):
    """Reset ``solver``, built without a state, at ``state``, as the form before did; return what it had dropped.

    The form before detected at the positions of the model and again at the state. The pairs that the first
    detection dropped from full rows, vertex-triangle and edge-edge, stay counted through the reset; they are
    read away here, and returned, so that the solver holds the count of the detection at ``state`` alone, as a
    solver built there does.
    """
    dropped = solver.contact_overflow()
    solver.reset(state)
    return dropped


@contextmanager
def checked_adoptions(case):
    """Compare every ``adopt_history`` while the block runs with the rows worked out here, particle by particle.

    A row of the solver takes the last gradient, the last update and the previous velocity of the row that its
    particle had in the solver before, a clone those of its source, and a row with neither keeps what the
    construction gave it; the step scale is that of the solver before, capped. Yields the list of the
    adoptions seen: the rows taken, the clones among them, and whether the solver before had moved.
    """
    seen = []
    original = SolverNeuralSoftOptimizer.adopt_history
    names = ("_last_gradient", "_last_update", "_previous_qd")

    def particles(solver):
        rows = solver.potential.active_particles
        return np.arange(solver.model.particle_count) if rows is None else rows.numpy()

    def adopt_history(self, previous, clone_sources=None):
        given = {name: getattr(self, name).numpy().copy() for name in names}
        original(self, previous, clone_sources)
        clones = np.zeros((0, 2), dtype=np.int64)
        if clone_sources is not None and len(clone_sources):
            clones = np.asarray(clone_sources.numpy() if isinstance(clone_sources, wp.array) else clone_sources)
        # The row in the solver before of every particle of the model, a clone standing for its source.
        before = np.full(self.model.particle_count, -1)
        before[particles(previous)] = np.arange(len(particles(previous)))
        origin = np.arange(self.model.particle_count)
        origin[clones[:, 0]] = clones[:, 1]
        source = before[origin[particles(self)]]
        taken = source >= 0
        for name in names:
            expected = np.where(taken[:, None], getattr(previous, name).numpy()[source], given[name])
            case.assertTrue(same(getattr(self, name).numpy(), expected), f"the rows of {name} after adopt_history")
        cap = np.float32(self._max_log_scale)
        case.assertTrue(same(self._log_scale.numpy(), np.minimum(previous._log_scale.numpy(), cap)))
        cloned = int(np.isin(particles(self), clones[:, 0]).sum())
        seen.append((int(taken.sum()), cloned, bool(previous._last_update.numpy().any())))

    with patch.object(SolverNeuralSoftOptimizer, "adopt_history", adopt_history):
        yield seen


def moved_state(model, state, seed):
    """Move ``state`` away from the positions and the velocities of the model: squeezed, shaken, in motion."""
    rng = np.random.default_rng(seed)
    q = state.particle_q.numpy()
    q[:, 0] *= 0.97
    q += rng.uniform(-5.0e-4, 5.0e-4, q.shape).astype(np.float32)
    state.particle_q.assign(q)
    state.particle_qd.assign(rng.uniform(-0.2, 0.2, q.shape).astype(np.float32))
    return state


def stepped(solver, model, state, frames):
    """Positions [m] and velocities [m/s] after ``frames`` steps of ``solver`` from a copy of ``state``."""
    current, following = model.state(), model.state()
    current.assign(state)
    for _ in range(frames):
        solver.step(current, following, None, None, solver.potential.dt)
        current, following = following, current
    return current.particle_q.numpy().copy(), current.particle_qd.numpy().copy()


def _stroke(axis, coordinate, lower, upper):
    """A line stroke of ``tests/benchmark_cut.py``: two triangles [m], shape (2, 3, 3), in ``x[axis] = coordinate``."""
    other = [a for a in range(3) if a != axis]
    quad = np.empty((4, 3))
    quad[:, axis] = coordinate
    quad[:, other] = np.asarray((lower, (upper[0], lower[1]), upper, (lower[0], upper[1])))
    return quad[[[0, 1, 2], [0, 2, 3]]]


# The strokes of the scenario of docs/validation.md, each before the frame of its key.
STROKES = {
    30: _stroke(2, 0.3, (-0.12, -1.0), (0.12, 1.0)),
    90: _stroke(0, -0.3, (-1.0, -0.05), (1.0, 1.0)),
    150: _stroke(0, 0.3, (-1.0, -0.05), (1.0, 1.0)),
}

# The block that stands for the Baymax where the example runs on any device: cells of 5 cm, 576 tetrahedra.
BLOCK_CELLS, BLOCK_SIZE = (6, 4, 4), (0.3, 0.2, 0.2)
# Its strokes: through the whole block, an incision from one side that leaves the lowest 5 cm, and a stroke
# through the last layer of cells, which changes the last tetrahedron, the corner cell (5, 3, 3) at x from
# 0.25 m to 0.3 m.
BLOCK_STROKES = {
    4: _stroke(0, 0.07, (-1.0, -1.0), (1.0, 1.0)),
    7: _stroke(1, 0.06, (-1.0, 0.05), (0.13, 1.0)),
    10: _stroke(0, 0.275, (-1.0, -1.0), (1.0, 1.0)),
}


def grid_tets(cells):
    """The tetrahedra of a box of ``cells`` cells, six per cell: node indices, shape (T, 4), int32, and the node count.

    Connectivity alone, for the forms that read no positions; node ``(i, j, k)`` has the index
    ``(i (ny + 1) + j) (nz + 1) + k``.
    """
    counts = np.asarray(cells)
    strides = np.asarray(((counts[1] + 1) * (counts[2] + 1), counts[2] + 1, 1))
    cell = np.stack(np.meshgrid(*(np.arange(n) for n in counts), indexing="ij"), axis=-1).reshape(-1, 3)
    first = cell @ strides
    tets = []
    for walk in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        nodes = [first]
        for axis in walk:
            nodes.append(nodes[-1] + strides[axis])
        tets.append(np.stack(nodes, axis=1))
    return np.concatenate(tets).astype(np.int32), int(np.prod(counts + 1))


class HostFormChecks(unittest.TestCase):
    """The comparisons that the small meshes and the Baymax share."""

    def check_recorded(self, calls, *, expect):
        """Compare every recorded call with the form before it and clear the record; return the counts."""
        counts = {name: len(found) for name, found in calls.items()}
        for name in expect:
            self.assertGreater(counts[name], 0, f"no call of {name} was recorded")
        for (edges, vertex_count), lists in calls["neighbours"]:
            sources, offsets, degree = old_neighbours(edges, vertex_count)
            self.assertTrue(same(lists.sources, sources), "the neighbour lists differ")
            self.assertTrue(same(lists.offsets, offsets), "the offsets of the neighbour lists differ")
            self.assertTrue(same(lists.degree, degree), "the degrees differ")
        for (tets, vertex_count), piece in calls["pieces"]:
            self.assertTrue(same(piece, old_pieces(tets, vertex_count)), "the pieces differ")
        for (keys, _), order in calls["order"]:
            self.assertTrue(same(order, np.argsort(keys, kind="stable")), "the stable order differs")
        for (nodes, _), (distinct, index) in calls["distinct"]:
            values, inverse = np.unique(nodes, return_inverse=True)
            self.assertTrue(same(distinct, values), "the distinct nodes differ")
            self.assertTrue(same(index, inverse), "the index of the corners among the distinct nodes differs")
        for found in calls.values():
            found.clear()
        return counts

    def check_potential(self, model, potential):
        """Compare the arrays of ``potential`` with those of the constructor before, bit for bit."""
        before = old_potential(model)
        for name in ("_tet_indices", "_corner_offsets", "_corner_ids"):
            self.assertTrue(same(getattr(potential, name).numpy(), before[name]), name)
        self.assertEqual(potential._cut_fragments is None, before["_cut_fragments"] is None)
        if before["_cut_fragments"] is not None:
            for name in ("_cut_fragments", "_cut_nodes", "_cut_corner_offsets", "_cut_corner_ids"):
                self.assertTrue(same(getattr(potential, name).numpy(), before[name]), name)
        self.assertEqual(potential.soft_nodes is None, before["soft_nodes"] is None)
        if before["soft_nodes"] is not None:
            self.assertTrue(same(potential.soft_nodes.numpy(), before["soft_nodes"]), "soft nodes")
            self.assertTrue(same(potential._soft_relaxation.numpy(), before["_soft_relaxation"]), "soft relaxation")
        # What the solver takes from the potential in place of its own read-backs.
        rows = potential._host_particles
        self.assertEqual(rows is None, before["rows"] is None)
        if rows is not None:
            self.assertTrue(same(rows, before["rows"]))
            self.assertTrue(same(rows, potential.active_particles.numpy()))
        self.assertTrue(same(potential._host_fixed, potential.fixed.numpy() != 0))
        self.assertTrue(same(potential._host_mass.astype(np.float32), model.particle_mass.numpy()[rows].reshape(-1)))
        self.assertTrue(same(potential._host_tets, potential._tet_indices.numpy()))
        # The constants (V mu, V lambda, alpha, 1 / (6 V)): the gradient reads them in single precision, the
        # energy in double precision. The rest volumes are those of np.linalg.det, as before.
        self.assertTrue(same(potential._tet_poses.numpy(), before["poses"]), "rest matrices")
        self.assertTrue(same(potential._tet_constants.numpy(), before["constants"].astype(np.float32)), "constants")
        self.assertTrue(same(potential._tet_constants_double.numpy(), before["constants"]), "double constants")
        self.assertTrue(
            same(potential._inertia_stiffness.numpy(), (before["mass"] / potential.dt**2).astype(np.float32))
        )

    def check_floor(self, floor, surface, q, stiffness):
        """Compare the snapshot of the floor term with the constructor before, and its gradient-only call."""
        before = old_floor(surface, floor.particle_count, stiffness)
        for name in ("nodes", "weights", "reference_area", "sample_stiffness"):
            self.assertTrue(same(getattr(floor, name).numpy(), before[name]), name)
        # The checks of the constructor: the row sums of the weights and the curvature bound of every node.
        weights = before["weights"]
        self.assertTrue(
            same(((weights[:, 0] + weights[:, 1]) + weights[:, 2]) + weights[:, 3], before["row_sums"]),
            "the row sums of the weights differ",
        )
        absolute = np.abs(weights.astype(np.float64))
        row_sum = ((absolute[:, 0] + absolute[:, 1]) + absolute[:, 2]) + absolute[:, 3]
        self.assertTrue(same(row_sum[:, None], absolute.sum(axis=1, keepdims=True)))
        bounds = before["sample_stiffness"][:, None] * absolute * row_sum[:, None]
        total = np.bincount(before["nodes"].ravel(), weights=bounds.ravel(), minlength=floor.particle_count)
        self.assertTrue(same(total, before["total_bound"]), "the curvature bounds of the nodes differ")
        # The gradient alone against energy and gradient: one kernel, so equal up to the order in which the
        # samples of a node are added on the device, and bit for bit where they are added in turn, on the CPU.
        lowered = q.numpy().copy()
        lowered[:, 2] -= lowered[np.unique(before["nodes"]), 2].min() + 0.01
        devices = [floor.device] if floor.device.is_cpu else [floor.device, wp.get_device("cpu")]
        for device in devices:
            twin = floor
            if device != floor.device:
                host = types.SimpleNamespace(
                    vertex_nodes=wp.array(before["nodes"], dtype=wp.int32, device=device),
                    weights=wp.array(before["weights"], dtype=wp.vec4, device=device),
                    reference_area=wp.array(before["reference_area"], dtype=wp.float32, device=device),
                    count=wp.array([len(before["reference_area"])], dtype=wp.int32, device=device),
                )
                twin = EmbeddedPlaneContact(
                    wp.array(lowered, dtype=wp.vec3, device=device), host, height=0.0, stiffness=stiffness
                )
            positions = wp.array(lowered, dtype=wp.vec3, device=device)
            alone = wp.zeros(floor.particle_count, dtype=wp.vec3, device=device)
            together = wp.zeros(floor.particle_count, dtype=wp.vec3, device=device)
            summed = wp.zeros(1, dtype=wp.float64, device=device)
            twin.add_gradient(positions, alone)
            twin.add_energy_gradient(positions, summed, together)
            self.assertGreater(summed.numpy()[0], 0.0)
            self.assertTrue(np.any(alone.numpy() != 0.0))
            if device.is_cpu:
                self.assertTrue(same(alone.numpy(), together.numpy()), "the gradient-only call differs on the CPU")
            else:
                scale = np.abs(together.numpy()).max()
                np.testing.assert_allclose(alone.numpy(), together.numpy(), rtol=1.0e-5, atol=1.0e-6 * scale)


class TestHostFormsOnRandomInputs(HostFormChecks):
    """Each form against the one before it on random integers and matrices; no device."""

    def test_neighbour_lists_of_random_edges(self):
        rng = np.random.default_rng(11)
        # Repeats, both directions, loops, lone vertices; squared counts on both sides of 2^31 and of 2^32, with
        # edges enough that keys beyond 32 bits meet.
        sizes = ((1, 0), (7, 0), (7, 40), (300, 2500), (46340, 9000), (46341, 9000), (65535, 60000), (65536, 60000))
        sizes += ((65537, 60000), (70000, 5), (70000, 300000), (300000, 200000))
        for vertex_count, edge_count in sizes:
            edges = rng.integers(0, vertex_count, size=(edge_count, 2))
            for kind in (np.int32, np.int64):
                lists = network.MeshNeighbours.from_edges(edges.astype(kind), vertex_count)
                sources, offsets, degree = old_neighbours(edges.astype(kind), vertex_count)
                self.assertTrue(same(lists.sources, sources), (vertex_count, edge_count))
                self.assertTrue(same(lists.offsets, offsets), (vertex_count, edge_count))
                self.assertTrue(same(lists.degree, degree), (vertex_count, edge_count))

    def test_neighbour_lists_of_the_edges_of_tetrahedra(self):
        _, tets = fixture.block(cells=(5, 4, 3))
        edges = np.concatenate([tets[:, pair] for pair in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))])
        lists = network.MeshNeighbours.from_edges(edges, int(tets.max()) + 3)
        sources, offsets, degree = old_neighbours(edges, int(tets.max()) + 3)
        self.assertTrue(same(lists.sources, sources) and same(lists.offsets, offsets) and same(lists.degree, degree))

    def test_stable_order_and_distinct_nodes(self):
        rng = np.random.default_rng(12)
        # Key counts on both sides of 2^16, and products of key count and length on both sides of 2^32.
        sizes = ((1, 0), (1, 1), (1, 5), (9, 400), (1 << 16, 30000), ((1 << 16) + 1, 30000), (500000, 2000))
        sizes += ((70000, 70000), (100000, 400000), (3, 70000), (2000000, 3))
        for key_count, count in sizes:
            keys = rng.integers(0, key_count, size=count).astype(np.int32)
            self.assertTrue(same(energy._stable_order(keys, key_count), np.argsort(keys, kind="stable")))
            distinct, index = energy._distinct_nodes(keys, key_count)
            values, inverse = np.unique(keys, return_inverse=True)
            self.assertTrue(same(distinct, values) and same(index, inverse), (key_count, count))

    def test_pieces_of_random_tetrahedra(self):
        rng = np.random.default_rng(13)
        for vertex_count, tet_count in ((5, 0), (4, 1), (60, 12), (400, 150), (3000, 900), (3000, 6000)):
            tets = rng.integers(0, vertex_count, size=(tet_count, 4)).astype(np.int32)
            piece = solver_module._pieces(tets, vertex_count)
            self.assertTrue(same(piece, old_pieces(tets, vertex_count)), (vertex_count, tet_count))
        # Chains, which take the most rounds: tetrahedron t joins the vertices 3 t ... 3 t + 3.
        chain = (3 * np.arange(200)[:, None] + np.arange(4)[None, :]).astype(np.int32)
        for tets in (chain, chain[::-1], chain[rng.permutation(len(chain))], np.concatenate((chain[:90], chain[110:]))):
            self.assertTrue(same(solver_module._pieces(tets, 640), old_pieces(tets, 640)))

    def test_stable_order_of_keys_that_leave_no_room_for_positions(self):
        # A key count that fills 64 bits with the positions: the order is then that of the stable sort itself.
        keys = np.random.default_rng(15).integers(0, 1 << 62, size=300)
        self.assertTrue(same(energy._stable_order(keys, 1 << 62), np.argsort(keys, kind="stable")))
        keys = np.asarray([5, 0, 5, 3, 0], dtype=np.int64) + ((1 << 54) - 6)
        for key_count in ((1 << 54) - 1, 1 << 54, 1 << 60):
            self.assertTrue(same(energy._stable_order(keys, key_count), np.argsort(keys, kind="stable")), key_count)

    def test_the_packed_order_takes_the_last_key_that_fits_and_none_beyond_it(self):
        # Positions of n entries take ``bits`` bits, and a key up to 2^(63 - bits) - 1 fits above them in 63
        # bits. The key 2^(63 - bits) does not: shifted it is the sign bit, and its entries would sort first.
        # Both sides of that limit, for positions of 2, 3, 10 and 17 bits: with the highest key that fits the
        # order comes from the one packed sort, with the next one from the stable sort.
        rng = np.random.default_rng(17)
        for count in (3, 5, 1000, 70000):
            bits = int(count - 1).bit_length()
            limit = 1 << (63 - bits)
            for highest, packed in ((limit - 1, True), (limit, False)):
                # Low keys, keys just below the highest, and the highest in the first, a middle and the last place.
                keys = rng.integers(0, 7, size=count).astype(np.int64)
                keys[rng.random(count) < 0.3] = highest - 1
                keys[[0, count // 2, count - 1]] = highest
                keys[1] = 0
                expected = np.argsort(keys, kind="stable")
                with patch.object(np, "argsort", wraps=np.argsort) as stable_sort:
                    order = energy._stable_order(keys, highest + 1)
                self.assertTrue(same(order, expected), (count, highest))
                self.assertEqual(stable_sort.call_count, 0 if packed else 1, (count, highest))

    def test_packed_keys_at_the_node_counts_of_the_next_body(self):
        # A box of 74,333 nodes and 414,720 tetrahedra, about the phantom pad (97,489 and 413,405), with a
        # second copy of every node as a cut model holds them and part of the tetrahedra on the copies: node
        # counts above 65,535, squared counts and products of keys and positions above 2^32.
        tets, node_count = grid_tets((48, 40, 36))
        self.assertEqual((node_count, len(tets)), (74333, 414720))
        copies = tets[::3] + node_count
        tets = np.concatenate((tets[: len(tets) // 2], copies, tets[len(tets) // 2 :]))
        vertex_count = 2 * node_count + 7
        self.assertGreater(vertex_count * vertex_count, 1 << 32)
        edges = np.concatenate([tets[:, pair] for pair in solver_module._TET_EDGES])
        lists = network.MeshNeighbours.from_edges(edges, vertex_count)
        sources, offsets, degree = old_neighbours(edges, vertex_count)
        self.assertTrue(same(lists.sources, sources), "the neighbour lists differ")
        self.assertTrue(same(lists.offsets, offsets), "the offsets of the neighbour lists differ")
        self.assertTrue(same(lists.degree, degree), "the degrees differ")
        # Keys above 2^32 are among them: an edge between two of the highest vertices.
        self.assertGreater(int(edges.min(axis=1).max()) * vertex_count, 1 << 32)
        corners = tets.T.reshape(-1)
        self.assertGreater(vertex_count * len(corners), 1 << 32)
        self.assertTrue(same(energy._stable_order(corners, vertex_count), np.argsort(corners, kind="stable")))
        chosen = tets[np.random.default_rng(16).random(len(tets)) < 0.02].T.reshape(-1)
        distinct, index = energy._distinct_nodes(chosen, vertex_count)
        values, inverse = np.unique(chosen, return_inverse=True)
        self.assertTrue(same(distinct, values) and same(index, inverse))
        self.assertTrue(same(energy._stable_order(index, len(distinct)), np.argsort(index, kind="stable")))
        piece = solver_module._pieces(tets, vertex_count)
        self.assertTrue(same(piece, old_pieces(tets, vertex_count)), "the pieces differ")
        # The box, the tetrahedra on the copies and the seven lone vertices at the end.
        self.assertGreater(int(piece.max()), 7)


class TestCutFrameOnSmallMeshes(HostFormChecks):
    """The constructors of a cut frame on a jittered block, with the cutter and without it."""

    def test_the_potential_of_random_fractions_is_the_one_before(self):
        soft = 0
        for seed in (3, 4, 5):
            model, _ = random_cut_model(seed)
            with recorded_calls() as calls:
                potential = IncrementalPotential(model, DT, mass_damping=5.0)
                self.check_recorded(calls, expect=("order", "distinct"))
            self.check_potential(model, potential)
            soft += 0 if potential.soft_nodes is None else len(potential.soft_nodes.numpy())
        self.assertGreater(soft, 0, "none of the random models has a soft node")

    def test_a_cut_block_gives_the_arrays_of_the_forms_before(self):
        lift = 0.05
        body = fixture.CutBody(*fixture.block(), lift=lift)
        weights = fixture.random_weights(5)
        with checked_diagnostics(self) as seen, recorded_calls() as calls:
            # The blades cut the body where it is: the second one lies in the lifted block, not under it.
            for stage, blade in enumerate((None, fixture.quad(0, 0.07), fixture.quad(2, lift + 0.052))):
                if blade is not None:
                    body.cut(blade)
                    self.assertEqual(len(seen), stage)
                plane = EmbeddedPlaneContact(
                    body.state.particle_q,
                    body.cutter.surface,
                    height=0.0,
                    stiffness=fixture.FLOOR_STIFFNESS,
                    model=body.model,
                )
                solver = SolverNeuralSoftOptimizer(
                    body.model,
                    weights,
                    dt=DT,
                    iterations=5,
                    mass_damping=5.0,
                    self_contact=None,
                    gradient_terms=(plane.add_gradient,),
                    balance_momentum=True,
                    balance_axes=(True, True, False),
                    state=body.state,
                )
                self.check_recorded(calls, expect=("neighbours", "pieces", "order"))
                self.check_potential(body.model, solver.potential)
                self.check_floor(plane, body.cutter.surface, body.state.particle_q, fixture.FLOOR_STIFFNESS)
        self.assertIsNotNone(solver.potential._cut_fragments)

    def test_an_empty_surface_gives_the_empty_snapshot_of_before(self):
        # No active triangle: a surface without storage, and one with storage, with the cut model and without.
        body = fixture.CutBody(*fixture.block())
        kinds = {"nodes": int, "weights": wp.vec4, "reference_area": float, "sample_stiffness": wp.float64}
        for capacity in (0, 8):
            empty = LinearCutSurface.allocate(capacity, DEVICE)
            for model in (None, body.model):
                floor = EmbeddedPlaneContact(
                    body.state.particle_q, empty, height=0.0, stiffness=fixture.FLOOR_STIFFNESS, model=model
                )
                self.assertEqual(floor.sample_count, 0)
                before = old_floor(empty, floor.particle_count, fixture.FLOOR_STIFFNESS)
                for name, kind in kinds.items():
                    uploaded = wp.array(before[name], dtype=kind, device=DEVICE).numpy()
                    self.assertTrue(same(getattr(floor, name).numpy(), uploaded), (capacity, name))
                gradient = wp.zeros(floor.particle_count, dtype=wp.vec3, device=DEVICE)
                floor.add_gradient(body.state.particle_q, gradient)
                self.assertFalse(gradient.numpy().any())

    def test_the_cutter_reads_its_status_once_and_reports_what_nine_read_backs_did(self):
        size = np.asarray((0.2, 0.15, 0.15))
        top, radius = np.asarray((0.5 * size[0], 0.5 * size[1], size[2])), 0.03
        body = fixture.CutBody(*fixture.block())
        body.cutter.prepare_sphere()
        q = body.state.particle_q
        with checked_diagnostics(self) as seen:
            # A degenerate blade is rejected, with its diagnostics in the message.
            with self.assertRaisesRegex(ValueError, "edit rejected"):
                body.cutter.propose(q, [np.zeros((3, 3))])
            self.assertNotEqual(seen[-1]["geometry_error"], 0)
            reported = body.cutter.propose(q, [fixture.quad(0, 0.07)])
            self.assertEqual(reported, seen[-1])
            self.assertEqual(list(reported), list(tetrahedral_cut._STATUS))
            self.assertGreater(reported["clone_count"], 0)
            self.assertGreater(reported["changed_parents"], 0)
            body.cutter.discard()
            reported = body.cutter.propose_sphere(q, top + (0.0, 0.0, radius), top - (0.0, 0.0, 1.5 * radius), radius)
            self.assertEqual(reported, seen[-1])
            self.assertGreater(reported["changed_parents"], 0)
            body.cutter.discard()
            reported = body.cutter.propose_cylinder(
                q, top - (0.0, 0.0, size[2] + 0.01), top + (0.0, 0.0, 0.01), 0.5 * radius
            )
            self.assertEqual(reported, seen[-1])
            self.assertGreater(reported["changed_parents"], 0)
            body.cutter.discard()
            # A blade through the last layer of cells changes the last tetrahedron: the count of the changed
            # parents reaches the last one.
            reported = body.cutter.propose(q, [fixture.quad(0, 0.175)])
            self.assertEqual(reported, seen[-1])
            self.assertNotEqual(int(body.cutter.changed.numpy()[-1]), 0)
            body.cutter.discard()
            # The edits of a body that is published in between, as the cutting example publishes them.
            body.cut(fixture.quad(0, 0.07))
            body.cut(fixture.quad(2, 0.052))
        self.assertEqual(len(seen), 7)
        # One read-back per edit: the status holds what the nine arrays held.
        fresh = fixture.CutBody(*fixture.block())
        with patch.object(wp.array, "numpy", autospec=True, side_effect=wp.array.numpy) as read_back:
            reported = fresh.cutter.propose(fresh.state.particle_q, [fixture.quad(0, 0.07)])
        self.assertEqual(read_back.call_count, 1)
        self.assertGreater(reported["clone_count"], 0)

    def test_a_stroke_refused_for_want_of_node_copies_reports_what_nine_read_backs_did(self):
        # The refusal that the cutting example names "Material node reserve exhausted": with one row per node
        # the first node that a blade separates has no copy to take.
        points, elements = fixture.block()
        cutter = tetrahedral_cut.LinearTetCut(
            points,
            elements,
            fragment_capacity=len(elements) + 4096,
            node_copies=1,
            vertex_capacity=32,
            face_capacity=24,
            device=DEVICE,
        )
        cutter.prepare(patch_counts=(1,))
        q = wp.array(points, dtype=wp.vec3, device=DEVICE)
        with checked_diagnostics(self) as seen:
            for _ in range(2):
                # The second attempt reads the status of its own edit, not what the first one left.
                with self.assertRaisesRegex(ValueError, "edit rejected"):
                    cutter.propose(q, [fixture.quad(0, 0.07)])
        self.assertEqual(len(seen), 2)
        for diagnostics in seen:
            self.assertEqual((diagnostics["geometry_error"], diagnostics["connectivity_error"]), (0, 2))

    def solver_at(self, body, weights, state, settings=fixture.SETTINGS):
        """A solver of the cut block with self-contact on a contact surface of its own, built at ``state`` or not."""
        body.contact_surface = None
        surface = body.surface(settings)
        plane = EmbeddedPlaneContact(
            body.state.particle_q,
            body.cutter.surface,
            height=0.0,
            stiffness=fixture.FLOOR_STIFFNESS,
            model=body.model,
        )
        options = {} if state is None else {"state": state}
        return SolverNeuralSoftOptimizer(
            body.model,
            weights,
            dt=DT,
            iterations=5,
            mass_damping=5.0,
            self_contact=settings,
            contact_surface=surface,
            gradient_terms=(plane.add_gradient,),
            balance_momentum=True,
            balance_axes=(True, True, False),
            **options,
        )

    def test_a_solver_built_at_a_state_is_the_solver_reset_at_it(self):
        body = fixture.CutBody(*fixture.block(), lift=0.05)
        body.cut(fixture.quad(0, 0.07))
        weights = fixture.random_weights(5)
        moved_state(body.model, body.state, 7)
        before = self.solver_at(body, weights, None)
        self.assertEqual(reset_at(before, body.state), (0, 0))
        built = self.solver_at(body, weights, body.state)
        first, second = defined_part(reachable_arrays(before)), defined_part(reachable_arrays(built))
        self.assertEqual(differences(first, second), [])
        self.assertGreater(len(first), 100)
        detector = built.contact.detector
        self.assertGreater(int(detector.vt_count.numpy().sum()) + int(detector.ee_count.numpy().sum()), 0)
        # The velocities of the previous step are those of the state, not those of the model.
        rows = built.potential.active_particles.numpy()
        self.assertTrue(same(built._previous_qd.numpy(), body.state.particle_qd.numpy()[rows]))
        self.assertTrue(np.any(built._previous_qd.numpy() != 0.0))
        # Both step alike: to the bit where the device adds in a fixed order.
        steps = [stepped(solver, body.model, body.state, 3) for solver in (before, built)]
        for old, new in zip(*steps, strict=True):
            if ON_CUDA:
                np.testing.assert_allclose(new, old, rtol=0.0, atol=1.0e-5)
            else:
                self.assertTrue(same(new, old))

    def test_a_solver_built_without_a_state_starts_at_the_model_as_before(self):
        body = fixture.CutBody(*fixture.block(), lift=0.05)
        body.cut(fixture.quad(0, 0.07))
        weights = fixture.random_weights(5)
        moved_state(body.model, body.state, 8)
        plain = self.solver_at(body, weights, None)
        at_model = body.model.state()
        self.assertTrue(same(at_model.particle_q.numpy(), body.model.particle_q.numpy()))
        named = self.solver_at(body, weights, at_model)
        first, second = defined_part(reachable_arrays(plain)), defined_part(reachable_arrays(named))
        self.assertEqual(differences(first, second), [])
        # It has detected its pairs, at the positions of the model: a caller that steps without reset has them.
        moved = self.solver_at(body, weights, body.state)
        third = defined_part(reachable_arrays(moved))
        self.assertIn("solver._previous_qd", differences(first, third))

    def test_a_solver_of_all_particles_built_at_a_state_is_the_solver_reset_at_it(self):
        model, _ = random_cut_model(9)
        weights = fixture.random_weights(5)
        state = moved_state(model, model.state(), 9)
        settings = dict(dt=DT, iterations=5, mass_damping=5.0, self_contact=None)
        with recorded_calls() as calls:
            before = SolverNeuralSoftOptimizer(model, weights, **settings)
            before.reset(state)
            built = SolverNeuralSoftOptimizer(model, weights, **settings, state=state)
            self.check_recorded(calls, expect=("neighbours", "order"))
        self.assertIsNone(built.potential._host_particles)
        self.assertEqual(differences(defined_part(reachable_arrays(before)), defined_part(reachable_arrays(built))), [])
        self.assertTrue(same(built._previous_qd.numpy(), state.particle_qd.numpy()))
        steps = [stepped(solver, model, state, 3) for solver in (before, built)]
        for old, new in zip(*steps, strict=True):
            if ON_CUDA:
                np.testing.assert_allclose(new, old, rtol=0.0, atol=1.0e-5)
            else:
                self.assertTrue(same(new, old))

    def test_a_solver_built_at_a_state_counts_the_pairs_that_its_one_detection_dropped(self):
        # Rows of two places on the cut block: they are full at the model and at the state, and a detection
        # counts the pairs that find no place. The form before detected twice and kept both counts.
        body = fixture.CutBody(*fixture.block(), lift=0.05)
        body.cut(fixture.quad(0, 0.07))
        weights = fixture.random_weights(5)
        moved_state(body.model, body.state, 7)
        narrow = dataclasses.replace(fixture.SETTINGS, vt_capacity=2, ee_capacity=2)
        # What one detection at the state finds in every row, where the rows have room for it: a row of two
        # places keeps two of them and drops the others.
        ample = self.solver_at(body, weights, body.state)
        self.assertEqual(ample.contact_overflow(), (0, 0))
        detector = ample.contact.detector
        expected = tuple(int(np.maximum(c.numpy() - 2, 0).sum()) for c in (detector.vt_count, detector.ee_count))
        del ample, detector
        self.assertGreater(min(expected), 0)
        built = self.solver_at(body, weights, body.state, narrow)
        before = self.solver_at(body, weights, None, narrow)
        at_model = reset_at(before, body.state)
        self.assertGreater(min(at_model), 0)
        # With the count of the discarded detection read away, the form before is the solver built at the
        # state in every array, the counters among them.
        first, second = defined_part(reachable_arrays(before)), defined_part(reachable_arrays(built))
        self.assertEqual(differences(first, second), [])
        for solver in (built, before):
            self.assertEqual(solver.contact.detector.overflow.numpy().tolist(), list(expected))
            self.assertEqual(solver.contact_overflow(), expected)
            self.assertEqual(solver.contact_overflow(), (0, 0))
            self.assertEqual(solver.pair_list_overflow(), 0)
        del before
        # Without that reading the form before returns the pairs of both detections.
        twice = self.solver_at(body, weights, None, narrow)
        twice.reset(body.state)
        self.assertEqual(twice.contact_overflow(), tuple(a + b for a, b in zip(at_model, expected, strict=True)))

    def test_a_solver_built_at_a_state_counts_its_one_detection_beyond_the_pair_list(self):
        # A pair list of eight places, which the pairs of the cut block exceed at the model and at the state.
        # No pair is dropped then; the detection is counted, and that count is never cleared.
        body = fixture.CutBody(*fixture.block(), lift=0.05)
        body.cut(fixture.quad(0, 0.07))
        weights = fixture.random_weights(5)
        moved_state(body.model, body.state, 7)
        short = dataclasses.replace(fixture.SETTINGS, pair_capacity=8)
        built = self.solver_at(body, weights, body.state, short)
        self.assertGreater(int(built.contact.detector.pair_count.numpy()[0]), 8)
        self.assertEqual((built.pair_list_overflow(), built.pair_list_overflow()), (1, 1))
        self.assertEqual(built.contact_overflow(), (0, 0))
        # The form before counts two: the detection at the model, which a reading before the reset shows.
        before = self.solver_at(body, weights, None, short)
        self.assertEqual(before.pair_list_overflow(), 1)
        self.assertEqual(reset_at(before, body.state), (0, 0))
        self.assertEqual(before.pair_list_overflow(), 2)
        # The rows do not depend on the list: but for that count the two are one solver.
        first, second = defined_part(reachable_arrays(before)), defined_part(reachable_arrays(built))
        differing = differences(first, second)
        self.assertEqual(len(differing), 1, differing)
        self.assertTrue(differing[0].endswith(".list_overflow"), differing)

    def test_a_solver_built_where_no_pair_is_near_counts_nothing(self):
        # The boundary of an uncut block as the contact surface, with rows of two places and a pair list of
        # eight: too small at the positions of the model. Blown up to three times its size the block has no
        # pair within the query radius, and the solver built there has nothing to count. The form before kept
        # what its detection at the model dropped, although no pair of it was in use.
        model = uncut_model()
        weights = fixture.random_weights(5)
        state = model.state()
        state.particle_q.assign(3.0 * model.particle_q.numpy())
        contact = SelfContact(
            rest_exclusion_radius=0.0,
            filter_rings=1,
            query_radius=0.03,
            contact_radius=0.004,
            vt_capacity=2,
            ee_capacity=2,
            pair_capacity=8,
        )
        settings = dict(dt=DT, iterations=5, mass_damping=5.0, self_contact=contact)
        built = SolverNeuralSoftOptimizer(model, weights, **settings, state=state)
        self.assertEqual(int(built.contact.detector.pair_count.numpy()[0]), 0)
        self.assertEqual((built.contact_overflow(), built.pair_list_overflow()), ((0, 0), 0))
        before = SolverNeuralSoftOptimizer(model, weights, **settings)
        at_model = reset_at(before, state)
        self.assertGreater(sum(at_model), 0)
        self.assertEqual((before.contact_overflow(), before.pair_list_overflow()), ((0, 0), 1))
        differing = differences(defined_part(reachable_arrays(before)), defined_part(reachable_arrays(built)))
        self.assertEqual(len(differing), 1, differing)
        self.assertTrue(differing[0].endswith(".list_overflow"), differing)
        del before, built
        # Built at a state that is the model's, the solver counts the one detection there, as without a state.
        for options in ({}, {"state": model.state()}):
            at_rest = SolverNeuralSoftOptimizer(model, weights, **settings, **options)
            self.assertEqual((at_rest.contact_overflow(), at_rest.pair_list_overflow()), (at_model, 1))

    def test_no_node_of_a_fragment_without_shear_stiffness_is_soft_whichever_corner_it_is(self):
        # Thin fragments, a few of them without shear stiffness. A free node whose fragments keep less than
        # the share of their rest stiffness is soft unless one of them is shearless. Among the nodes found
        # here are some that all their shearless fragments hold at the first corner alone, and so for the
        # second, the third and the fourth: a flag left out for one corner would make them soft.
        witnesses = np.zeros(4, dtype=np.int64)
        soft = 0
        for seed in (21, 22, 23, 24):
            model, _ = random_cut_model(seed, whole=0.0, shearless=0.015)
            potential = IncrementalPotential(model, DT, mass_damping=5.0)
            self.check_potential(model, potential)
            before = old_potential(model)
            corners = before["shearless_corners"]
            self.assertGreater(len(corners), 0)
            for corner in range(4):
                alone = np.setdiff1d(corners[:, corner], np.delete(corners, corner, axis=1))
                witnesses[corner] += int(before["soft_by_share"][alone].sum())
            if potential.soft_nodes is not None:
                soft += len(potential.soft_nodes.numpy())
                self.assertFalse(np.isin(potential.soft_nodes.numpy(), corners).any())
        self.assertTrue((witnesses > 0).all(), witnesses)
        self.assertGreater(soft, 0)


class ExampleScenario:
    """The scripted cutting example, on the Baymax or on a block: the scenario, its checks and its tests.

    A class that runs them names the strokes, each before the frame of its key, and builds the example.
    """

    strokes: dict = {}
    # The number, from 0, of the stroke that goes through the last tetrahedron of the body, or None.
    through_last_parent = None

    def example(self, module, *arguments):
        """A context whose value is the example of ``module`` started with ``arguments``."""
        raise NotImplementedError

    def check_stage(self, example, calls, stage):
        """Compare what the solver in use was built from with the forms before."""
        solver, stiffness = example.solver, example.args.ground_stiffness
        # With self-contact all pieces take one translation, and the solver labels none.
        pieces = () if example.args.self_collision else ("pieces",)
        expect = ("neighbours", "order", *pieces) + (("distinct",) if stage else ())
        self.check_recorded(calls, expect=expect)
        self.check_potential(example.model, solver.potential)
        self.assertEqual(solver.potential._cut_fragments is not None, stage > 0)
        floor = solver._gradient_terms[1]
        self.assertIs(floor.__func__, EmbeddedPlaneContact.add_gradient)
        self.check_floor(floor.__self__, example.cutter.surface, example.state_0.particle_q, stiffness)

    def run_scenario(self, module, *arguments, finish=None):
        """Step the example of ``module`` through its strokes with every check on; return the number of cuts.

        ``finish`` is called with the example after the last frame, before the example is let go.
        """
        with ExitStack() as stack:
            seen = stack.enter_context(checked_diagnostics(self))
            adopted = stack.enter_context(checked_adoptions(self))
            calls = stack.enter_context(recorded_calls())
            example = stack.enter_context(self.example(module, *arguments))
            neural = module is neural_example
            stages = 0
            if neural:
                self.check_stage(example, calls, 0)
            for frame in range(max(self.strokes) + 2):
                if frame in self.strokes:
                    self.assertTrue(example.cut(self.strokes[frame]), example.cut_error)
                    if stages == self.through_last_parent:
                        # The count of the changed parents has to reach the last one.
                        self.assertNotEqual(int(example.cutter.changed.numpy()[-1]), 0)
                    stages += 1
                    if neural:
                        self.check_stage(example, calls, stages)
                example.step()
            self.assertTrue(np.isfinite(example.state_0.particle_q.numpy()).all())
            if finish is not None:
                finish(example)
        self.assertEqual(len(seen), len(self.strokes))
        for diagnostics in seen:
            self.assertGreater(diagnostics["clone_count"], 0)
            self.assertGreater(diagnostics["changed_parents"], 0)
        # Every cut of the neural solver hands the history of a solver that has stepped to the one it builds,
        # the rows of the clones among them.
        self.assertEqual(len(adopted), len(self.strokes) if neural else 0)
        for taken, cloned, moved in adopted:
            self.assertGreater(taken, cloned)
            self.assertGreater(cloned, 0)
            self.assertTrue(moved)
        return stages

    def test_every_rebuild_of_the_scenario_gives_the_arrays_of_the_forms_before(self):
        # Without self-contact, where the solver labels the pieces: their form is among those compared.
        self.assertEqual(self.run_scenario(neural_example, "--no-self-collision"), len(self.strokes))

    def test_with_self_contact_the_solver_built_at_the_state_is_the_solver_reset_at_it(self):
        found, pairs, states, resets = [], [], [], []
        reset = SolverNeuralSoftOptimizer.reset

        def counted_reset(solver, *arguments, **options):
            resets.append(1)
            return reset(solver, *arguments, **options)

        def both(*arguments, state, **options):
            # The form before: built at the positions of the model, then reset at the state of the body.
            before = SolverNeuralSoftOptimizer(*arguments, **options)
            reset_at(before, state)
            first = defined_part(reachable_arrays(before))
            del before
            built = SolverNeuralSoftOptimizer(*arguments, state=state, **options)
            second = defined_part(reachable_arrays(built))
            found.append((len(first), differences(first, second)))
            states.append(state)
            detector = built.contact.detector
            pairs.append(int(detector.vt_count.numpy().sum()) + int(detector.ee_count.numpy().sum()))
            return built

        def finish(example):
            # The example builds every solver at the state that it steps.
            for state in states:
                self.assertIs(state, example.state_0)

        with ExitStack() as stack:
            stack.enter_context(patch.object(neural_example, "SolverNeuralSoftOptimizer", both))
            stack.enter_context(patch.object(SolverNeuralSoftOptimizer, "reset", counted_reset))
            self.run_scenario(neural_example, "--self-collision", finish=finish)
        self.assertEqual(len(found), 1 + len(self.strokes))
        for entries, differing in found:
            self.assertGreater(entries, 300)
            self.assertEqual(differing, [])
        # The resets are those of the form before, made here: the example resets no solver that it built, so
        # that each detects its pairs once.
        self.assertEqual(len(resets), len(found))
        # After the first cut the two faces of the incision lie within the query radius of each other.
        self.assertGreater(max(pairs), 0)

    def test_the_cuts_of_the_conjugate_gradient_path_report_what_nine_read_backs_did(self):
        self.assertEqual(self.run_scenario(cg), len(self.strokes))


@unittest.skipUnless(ON_CUDA, "the scripted Baymax scenarios take seconds per frame on the CPU")
class TestCutFrameOnBaymax(ExampleScenario, HostFormChecks):
    """The cutting example with the strokes before the frames 30, 90 and 150 of docs/validation.md."""

    strokes = STROKES

    @contextmanager
    def example(self, module, *arguments):
        args = module.Example.create_parser().parse_args(list(arguments))
        with wp.ScopedDevice(DEVICE):
            viewer = ViewerNull()
            try:
                yield module.Example(viewer, args)
            finally:
                viewer.close()


class TestCutFrameOfTheExampleOnABlock(ExampleScenario, HostFormChecks):
    """The cutting example with a jittered block for its body, on any device: three strokes within ten frames.

    The scenario of the Baymax in small, for a machine without CUDA: 576 tetrahedra, which start 2 cm above the
    floor. The last stroke goes through the last tetrahedron of the block.
    """

    strokes = BLOCK_STROKES
    through_last_parent = 2

    @contextmanager
    def example(self, module, *arguments):
        points, elements = fixture.block(cells=BLOCK_CELLS, size=BLOCK_SIZE)
        points[:, 2] -= points[:, 2].min()
        options = ["--drop_height", "0.02", "--node_copies", "8", *arguments]
        args = module.Example.create_parser().parse_args(options)
        with ExitStack() as stack:
            stack.enter_context(wp.ScopedDevice(DEVICE))
            stack.enter_context(patch.object(_soft_baymax, "load_baymax", lambda: (points.copy(), elements.copy())))
            viewer = ViewerNull()
            try:
                yield module.Example(viewer, args)
            finally:
                viewer.close()


if __name__ == "__main__":
    unittest.main()
