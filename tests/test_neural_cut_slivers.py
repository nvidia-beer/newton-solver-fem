# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""What the incremental potential and the neural soft optimizer do for the nodes and fragments that a cut leaves.

Most tests build a small box of tetrahedra with ``cut_volume_fractions``, as ``CutModel`` gives a cut body: the
materials and the mass of every tetrahedron are those of the solid times its volume fraction. The tetrahedra
around one corner of the box keep a thousandth of their volume, which leaves that corner soft (it keeps 0.1 % of
its rest stiffness) and its neighbours ordinary. The reference of the Newton step is the potential of one node
written in NumPy in float64, differentiated by central differences.

The last test cuts the block of ``dat_cut_fixture`` with the cutter itself: an incision a tenth of a millimetre
above a layer of nodes, which leaves fragments with a hundred-millionth of their tetrahedron.
"""

import importlib.util
import os
import unittest
from itertools import permutations, product
from pathlib import Path

import newton
import numpy as np
import warp as wp

import newton_solver_fem
from newton_solver_fem import IncrementalPotential, SolverNeuralSoftOptimizer, load_weights

_SPEC = importlib.util.spec_from_file_location("dat_cut_fixture", Path(__file__).with_name("dat_cut_fixture.py"))
fixture = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fixture)

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")
ASSETS = Path(newton_solver_fem.__file__).parent / "examples/assets"
YOUNG, POISSON, DENSITY = 25000.0, 0.3, 200.0
MU, LAM = YOUNG / (2 * (1 + POISSON)), YOUNG * POISSON / ((1 + POISSON) * (1 - 2 * POISSON))
ALPHA = 1.0 + 0.75 * MU / LAM
DT = 1.0 / 120.0
SPACING = 0.025
SLIVER = 1.0e-3


def box(cells=(3, 3, 3)):
    """Nodes [m], shape (N, 3), and positively oriented tetrahedra, shape (T, 4), of a box of cubes of six.

    Node 0 is a corner of the box and the last node the opposite one; each is a corner of the six tetrahedra of
    its cube, which share the diagonal of that cube.
    """
    counts = np.asarray(cells) + 1
    grid = np.stack(np.meshgrid(*(np.arange(c) for c in counts), indexing="ij"), axis=-1).reshape(-1, 3)
    points = (SPACING * grid + (0.1, 0.05, 0.02)).astype(np.float32).astype(np.float64)
    tets = []
    for cell in product(*(range(c) for c in cells)):
        for order in permutations(range(3)):
            corner = list(cell)
            path = [np.ravel_multi_index(corner, counts)]
            for axis in order:
                corner[axis] += 1
                path.append(np.ravel_multi_index(corner, counts))
            tets.append(path)
    tets = np.array(tets, dtype=np.int32)
    corners = points[tets]
    mirrored = np.linalg.det(corners[:, 1:] - corners[:, :1]) < 0.0
    tets[mirrored, 2], tets[mirrored, 3] = tets[mirrored, 3].copy(), tets[mirrored, 2].copy()
    return points, tets


def cut_like_model(fractions=None, with_fractions=True):
    """The box with the materials scaled by ``fractions`` (T,), which the model carries as ``cut_volume_fractions``.

    Left out, the tetrahedra at node 0 keep ``SLIVER`` of their volume and the others all of it. Returns the
    model, the nodes, the tetrahedra and the fractions.
    """
    points, tets = box()
    if fractions is None:
        fractions = np.where((tets == 0).any(axis=1), SLIVER, 1.0)
    volumes = np.linalg.det(points[tets][:, 1:] - points[tets][:, :1]) / 6.0
    masses = np.zeros(len(points))
    np.add.at(masses, tets.ravel(), np.repeat(DENSITY * fractions * volumes / 4.0, 4))
    builder = newton.ModelBuilder()
    builder.add_particles(points.tolist(), np.zeros_like(points).tolist(), masses.tolist(), radius=[0.0] * len(points))
    for element, fraction in zip(tets.tolist(), fractions.tolist(), strict=True):
        builder.add_tetrahedron(*element, k_mu=MU * fraction, k_lambda=LAM * fraction, k_damp=0.0)
    model = builder.finalize(device=DEVICE)
    model.set_gravity((0.0, 0.0, -9.81))
    if with_fractions:
        model.cut_volume_fractions = wp.array(fractions, dtype=wp.float32, device=DEVICE)
    return model, points, tets, fractions


def node_gradient(node, y, x, model, target, floor=None):
    """Gradient [N] of the potential in ``node`` at the position ``y`` [m], the other nodes at ``x``; float64.

    ``target`` [m] is the start position of the node plus its inertial displacement and ``floor`` the pair of
    its floor stiffness [N/m] and the floor height [m] along the up axis of the model, or ``None``.
    """
    tets = model.tet_indices.numpy().reshape(-1, 4)
    poses = model.tet_poses.numpy().astype(np.float64)
    materials = model.tet_materials.numpy().astype(np.float64)
    positions = x.copy()
    positions[node] = y
    gradient = model.particle_mass.numpy().astype(np.float64)[node] / DT**2 * (y - target)
    if floor is not None:
        gradient[int(model.up_axis)] += floor[0] * min(y[int(model.up_axis)] - floor[1], 0.0)
    for e, corner in zip(*np.nonzero(tets == node), strict=True):
        corners = positions[tets[e]]
        F = (corners[1:] - corners[0]).T @ poses[e]
        rows = np.concatenate((-poses[e].sum(axis=0, keepdims=True), poses[e]))
        volume = 1.0 / (6.0 * np.linalg.det(poses[e]))
        invariant = (F * F).sum()
        cofactor = np.linalg.det(F) * np.linalg.inv(F).T
        stress = materials[e, 0] * (1.0 - 1.0 / (invariant + 1.0)) * F
        stress = stress + materials[e, 1] * (np.linalg.det(F) - ALPHA) * cofactor
        gradient = gradient + volume * stress @ rows[corner]
    return gradient


def newton_step(node, x, model, target, floor=None):
    """Newton step [m] of the potential in ``node`` alone at ``x`` [m] (N, 3); float64.

    Returns the step, the gradient [N] and the second derivative [N/m], the central difference of
    ``node_gradient`` over 2e-6 m, which the test asserts to be positive definite.
    """
    gradient = node_gradient(node, x[node], x, model, target, floor)
    hessian = np.zeros((3, 3))
    for axis in range(3):
        shift = np.zeros(3)
        shift[axis] = 1.0e-6
        plus = node_gradient(node, x[node] + shift, x, model, target, floor)
        minus = node_gradient(node, x[node] - shift, x, model, target, floor)
        hessian[:, axis] = (plus - minus) / 2.0e-6
    if np.linalg.eigvalsh(0.5 * (hessian + hessian.T)).min() <= 0.0:
        raise AssertionError("The second derivative of the potential in one node is not positive definite.")
    return -np.linalg.solve(hessian, gradient), gradient, hessian


def vectors(values):
    return wp.array(np.asarray(values, dtype=np.float32), dtype=wp.vec3, device=DEVICE)


def determinants(x, tets, poses):
    """det F of the tetrahedra ``tets`` (T, 4) with the inverse rest edge matrices ``poses`` at ``x`` [m]; float64."""
    corners = np.asarray(x, dtype=np.float64)[tets]
    return np.linalg.det((corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1) @ np.asarray(poses, dtype=np.float64))


def squashed_fan():
    """The box with half of every tetrahedron, node 0 moved until its six fragments keep a hundredth of their volume.

    All tetrahedra are cut fragments and no node is soft. Returns the model, the tetrahedra, which of them hold
    node 0, and the positions [m], float32.
    """
    points, tets = box()
    model, _, _, _ = cut_like_model(np.full(len(tets), 0.5))
    squashed = points.copy()
    squashed[0] += 0.99 * SPACING * np.ones(3)
    return model, tets, (tets == 0).any(axis=1), squashed.astype(np.float32)


class TestNeuralCutSlivers(unittest.TestCase):
    def deformed(self, model, points, **floor):
        """A potential after ``begin_step``, positions [m] a few millimetres off the rest shape and the targets."""
        potential = IncrementalPotential(model, DT, mass_damping=5.0, **floor)
        rng = np.random.default_rng(11)
        x = (points + rng.normal(scale=2.0e-3, size=points.shape)).astype(np.float32)
        velocities = rng.normal(scale=0.2, size=points.shape).astype(np.float32)
        potential.begin_step(vectors(points), vectors(velocities))
        targets = (potential.start.numpy() + potential.inertial_displacement.numpy()).astype(np.float64)
        return potential, x, targets

    def test_the_soft_nodes_are_those_that_keep_less_than_a_tenth_of_their_rest_stiffness(self):
        model, points, tets, fractions = cut_like_model()
        potential = IncrementalPotential(model, DT)
        rows = np.concatenate((-model.tet_poses.numpy().sum(axis=1, keepdims=True), model.tet_poses.numpy()), axis=1)
        volumes = np.linalg.det(points[tets][:, 1:] - points[tets][:, :1]) / 6.0
        whole = volumes[:, None] * (rows.astype(np.float64) ** 2).sum(axis=2)
        kept = np.bincount(tets.ravel(), weights=(whole * fractions[:, None]).ravel(), minlength=len(points))
        share = kept / np.bincount(tets.ravel(), weights=whole.ravel(), minlength=len(points))
        self.assertLess(abs(share[0] - SLIVER), 1.0e-9)
        self.assertGreater(np.delete(share, 0).min(), 0.2)
        np.testing.assert_array_equal(potential.soft_nodes.numpy(), [0])
        # Without volume fractions, or with all of them 1, no node is soft.
        self.assertIsNone(IncrementalPotential(cut_like_model(with_fractions=False)[0], DT).soft_nodes)
        self.assertIsNone(IncrementalPotential(cut_like_model(np.ones(len(tets)))[0], DT).soft_nodes)

    def test_the_step_of_a_soft_node_is_the_newton_step_of_the_potential_in_that_node(self):
        model, points, _, _ = cut_like_model()
        for floor in (None, (2.0, float(points[0, 2]) + 0.01)):
            with self.subTest(floor=floor):
                keywords = (
                    {}
                    if floor is None
                    else {"floor_stiffness": np.full(len(points), floor[0]), "floor_height": floor[1]}
                )
                potential, x, targets = self.deformed(model, points, **keywords)
                positions = x.astype(np.float64)
                if floor is not None:
                    self.assertLess(positions[0, 2], floor[1] - 5.0e-3)
                expected, gradient, _ = newton_step(0, positions, model, targets[0], floor)
                kernel = wp.zeros(len(points), dtype=wp.vec3, device=DEVICE)
                potential.gradient(vectors(x), kernel)
                self.assertLess(np.abs(kernel.numpy()[0] - gradient).max(), 1.0e-4 * np.abs(gradient).max())
                update = vectors(np.full(points.shape, 7.0))
                potential.soft_node_steps(vectors(x), update)
                written = update.numpy()
                self.assertGreater(np.linalg.norm(expected), 1.0e-4)
                self.assertLess(np.linalg.norm(written[0] - expected), 1.0e-4 * np.linalg.norm(expected))
                # The other rows are not written.
                np.testing.assert_array_equal(written[1:], np.float32(7.0))

    def test_the_step_is_as_accurate_where_a_node_keeps_almost_none_of_its_stiffness(self):
        # The cutter leaves fractions down to 6e-14 on the block of the last test with the incision 2e-6 m above
        # the nodes. At 1e-18 the determinant of the second derivative is below the smallest single-precision
        # number: an inverse that divides by it returns zero.
        _, tets = box()
        model, points, _, _ = cut_like_model(np.where((tets == 0).any(axis=1), 1.0e-18, 1.0))
        potential, x, targets = self.deformed(model, points)
        np.testing.assert_array_equal(potential.soft_nodes.numpy(), [0])
        expected, _, hessian = newton_step(0, x.astype(np.float64), model, targets[0])
        self.assertEqual(np.float32(np.linalg.det(hessian)), 0.0)
        update = wp.zeros(len(points), dtype=wp.vec3, device=DEVICE)
        potential.soft_node_steps(vectors(x), update)
        self.assertGreater(np.linalg.norm(expected), 1.0e-4)
        self.assertLess(np.linalg.norm(update.numpy()[0] - expected), 1.0e-4 * np.linalg.norm(expected))

    def test_repeated_steps_take_a_soft_node_to_the_minimiser_of_its_own_problem(self):
        model, points, _, _ = cut_like_model()
        potential, x, targets = self.deformed(model, points)
        first = np.linalg.norm(node_gradient(0, x[0].astype(np.float64), x.astype(np.float64), model, targets[0]))
        update = wp.zeros(len(points), dtype=wp.vec3, device=DEVICE)
        for _ in range(6):
            potential.soft_node_steps(vectors(x), update)
            x[0] += update.numpy()[0]
        last = np.linalg.norm(node_gradient(0, x[0].astype(np.float64), x.astype(np.float64), model, targets[0]))
        self.assertLess(last, 1.0e-4 * first)

    def test_soft_nodes_of_one_fragment_take_half_of_their_steps(self):
        # The tetrahedra at an edge of the box are slivers: both ends of the edge are soft and share fragments.
        points, tets = box()
        end = int(np.flatnonzero(np.all(np.isclose(points, points[0] + (SPACING, 0.0, 0.0)), axis=1))[0])
        fractions = np.where(((tets == 0) | (tets == end)).any(axis=1), SLIVER, 1.0)
        model, _, _, _ = cut_like_model(fractions)
        potential, x, targets = self.deformed(model, points)
        np.testing.assert_array_equal(potential.soft_nodes.numpy(), sorted((0, end)))
        update = wp.zeros(len(points), dtype=wp.vec3, device=DEVICE)
        potential.soft_node_steps(vectors(x), update)
        for node in (0, end):
            expected = 0.5 * newton_step(node, x.astype(np.float64), model, targets[node])[0]
            self.assertLess(np.linalg.norm(update.numpy()[node] - expected), 1.0e-4 * np.linalg.norm(expected))

    def test_raise_volumes_brings_collapsing_cut_fragments_back_and_keeps_the_centre_of_mass(self):
        model, tets, fan, squashed = squashed_fan()
        poses = model.tet_poses.numpy()
        potential = IncrementalPotential(model, DT)
        self.assertIsNone(potential.soft_nodes)
        mass = model.particle_mass.numpy().astype(np.float64)
        self.assertLess(abs(determinants(squashed, tets, poses)[fan] - 0.01).max(), 1.0e-4)
        x = vectors(squashed)
        potential.raise_volumes(x)
        # Each of the six asks for the whole way along the normal of another face of the cube, and a row takes
        # a sixth of the sum of its requests: one sweep covers a third of the way to 0.05.
        once = determinants(x.numpy(), tets, poses)
        self.assertLess(abs(once[fan] - (0.01 + 0.04 / 3.0)).max(), 1.0e-3)
        for _ in range(11):
            potential.raise_volumes(x)
        after = x.numpy()
        raised = determinants(after, tets, poses)
        self.assertGreater(raised[fan].min(), 0.049)
        self.assertLess(raised[fan].max(), 0.0501)
        self.assertGreater(raised[~fan].min(), 0.99)
        # The mass-weighted requests of a fragment cancel; what is left is the rounding of the positions.
        moved = after.astype(np.float64) - squashed.astype(np.float64)
        self.assertGreater(np.abs(moved).max(), 5.0e-4)
        self.assertLess(np.abs(mass @ moved).max(), 2.0e-4 * (mass @ np.abs(moved)).max())
        # A fragment above 0.05 asks for nothing, and a tetrahedron that is not cut is never asked.
        model, points, tets, fractions = cut_like_model()
        poses = model.tet_poses.numpy()
        potential = IncrementalPotential(model, DT)
        cut = fractions < 1.0
        rest = vectors(points)
        potential.raise_volumes(rest)
        np.testing.assert_array_equal(rest.numpy(), points.astype(np.float32))
        collapsed = points.copy()
        collapsed[-1] -= 0.99 * SPACING * np.ones(3)
        collapsed = collapsed.astype(np.float32)
        self.assertLess(determinants(collapsed, tets, poses)[~cut].min(), 0.02)
        x = vectors(collapsed)
        potential.raise_volumes(x)
        np.testing.assert_array_equal(x.numpy(), collapsed)

    @staticmethod
    def one_fragment(squeeze, fixed=()):
        """One cut fragment that keeps half of a tetrahedron of edge 50 mm, the particles ``fixed`` without motion.

        Returns its potential, the rest positions [m], float64, and those scaled by ``squeeze`` along the axes,
        float32.
        """
        rest = np.array([(0.0, 0.0, 0.0), (0.05, 0.0, 0.0), (0.0, 0.05, 0.0), (0.0, 0.0, 0.05)])
        builder = newton.ModelBuilder()
        for index, point in enumerate(rest):
            mass = 0.0 if index in fixed else 0.005
            builder.add_particle(pos=tuple(map(float, point)), vel=(0.0, 0.0, 0.0), mass=mass, radius=0.0)
        builder.add_tetrahedron(0, 1, 2, 3, k_mu=0.5 * MU, k_lambda=0.5 * LAM, k_damp=0.0)
        model = builder.finalize(device=DEVICE)
        model.cut_volume_fractions = wp.array([0.5], dtype=wp.float32, device=DEVICE)
        return IncrementalPotential(model, DT), rest, (rest * squeeze).astype(np.float32)

    def test_raise_volumes_moves_no_corner_further_than_a_quarter_of_the_longest_edge(self):
        def longest(points):
            return max(np.linalg.norm(points[a] - points[b]) for a in range(4) for b in range(a))

        # Flattened, the fragment asks for a short step. As a needle its volume changes little with a corner, and
        # the step to det F = 0.05 alone would be many times as long as the fragment: the bound cuts it.
        for squeeze, bounded in (
            ((1.0, 1.0, 0.01), False),
            ((1.0, 1.0e-3, 1.0e-3), True),
            ((1.0, 1.0e-4, 1.0e-4), True),
        ):
            with self.subTest(squeeze=squeeze):
                potential, rest, start = self.one_fragment(squeeze)
                x = vectors(start)
                potential.raise_volumes(x)
                moved = np.linalg.norm(x.numpy().astype(np.float64) - start, axis=1).max()
                bound = 0.25 * min(longest(start.astype(np.float64)), longest(rest))
                self.assertLessEqual(moved, 1.001 * bound)
                if bounded:
                    self.assertGreater(moved, 0.99 * bound)
                else:
                    self.assertGreater(moved, 1.0e-4)
                    self.assertLess(moved, 0.5 * bound)

    def test_raise_volumes_leaves_a_fixed_corner_where_it_is(self):
        potential, _, start = self.one_fragment((1.0, 1.0, 0.01), fixed=(0,))
        x = vectors(start)
        potential.raise_volumes(x)
        moved = np.linalg.norm(x.numpy().astype(np.float64) - start, axis=1)
        self.assertEqual(moved[0], 0.0)
        self.assertGreater(moved[1:].max(), 1.0e-4)

    def test_a_fixed_node_and_a_node_of_a_fragment_without_shear_stiffness_are_not_soft(self):
        points, tets = box((2, 2, 2))
        at_node_0 = (tets == 0).any(axis=1)
        fractions = np.where(at_node_0, 0.05, 1.0)
        volumes = np.linalg.det(points[tets][:, 1:] - points[tets][:, :1]) / 6.0
        masses = np.zeros(len(points))
        np.add.at(masses, tets.ravel(), np.repeat(DENSITY * fractions * volumes / 4.0, 4))
        first = int(np.flatnonzero(at_node_0)[0])
        cases = {
            "node 0 free, its fragments keep a twentieth": (False, False, [0]),
            "node 0 fixed": (True, False, None),
            "one fragment of node 0 without shear stiffness": (False, True, None),
        }
        for name, (fixed, shearless, expected) in cases.items():
            with self.subTest(name):
                builder = newton.ModelBuilder()
                for index, (point, mass) in enumerate(zip(points, masses, strict=True)):
                    mass = 0.0 if fixed and index == 0 else float(mass)
                    builder.add_particle(pos=tuple(map(float, point)), vel=(0.0, 0.0, 0.0), mass=mass, radius=0.0)
                for index, (element, fraction) in enumerate(zip(tets.tolist(), fractions.tolist(), strict=True)):
                    mu = 0.0 if shearless and index == first else MU * fraction
                    builder.add_tetrahedron(*element, k_mu=mu, k_lambda=LAM * fraction, k_damp=0.0)
                model = builder.finalize(device=DEVICE)
                model.cut_volume_fractions = wp.array(fractions, dtype=wp.float32, device=DEVICE)
                soft = IncrementalPotential(model, DT).soft_nodes
                if expected is None:
                    self.assertIsNone(soft)
                else:
                    np.testing.assert_array_equal(soft.numpy(), expected)

    def test_both_steps_repeat_bit_for_bit_also_in_a_recorded_graph(self):
        model, tets, fan, squashed = squashed_fan()
        potential = IncrementalPotential(model, DT)
        first, second = vectors(squashed), vectors(squashed)
        on_cuda = wp.get_device(DEVICE).is_cuda
        if on_cuda:
            with wp.ScopedCapture(device=DEVICE) as capture:
                potential.raise_volumes(second)
            second.assign(squashed)
        for _ in range(12):
            potential.raise_volumes(first)
            if on_cuda:
                wp.capture_launch(capture.graph)
            else:
                potential.raise_volumes(second)
        self.assertGreater(determinants(first.numpy(), tets, model.tet_poses.numpy())[fan].min(), 0.049)
        self.assertEqual(first.numpy().tobytes(), second.numpy().tobytes())

        model, points, _, _ = cut_like_model()
        potential, x, _ = self.deformed(model, points)
        iterate, first, second = vectors(x), vectors(np.zeros_like(points)), vectors(np.zeros_like(points))
        if on_cuda:
            with wp.ScopedCapture(device=DEVICE) as capture:
                potential.soft_node_steps(iterate, second)
            second.zero_()
            wp.capture_launch(capture.graph)
        else:
            potential.soft_node_steps(iterate, second)
        potential.soft_node_steps(iterate, first)
        self.assertGreater(np.abs(first.numpy()[0]).max(), 1.0e-4)
        self.assertEqual(first.numpy().tobytes(), second.numpy().tobytes())

    def test_a_model_whose_volume_fractions_are_all_one_steps_bit_for_bit_like_one_without_them(self):
        weights = load_weights(ASSETS / "neural_soft_optimizer.npz")
        states = []
        for with_fractions in (False, True):
            _, tets = box()
            model, _, _, _ = cut_like_model(np.ones(len(tets)), with_fractions=with_fractions)
            solver = SolverNeuralSoftOptimizer(model, weights, dt=DT, iterations=5, mass_damping=5.0, self_contact=None)
            self.assertIsNone(solver.potential.soft_nodes)
            state = model.state()
            for _ in range(8):
                solver.step(state, state, None, None, DT)
            states.append((state.particle_q.numpy().tobytes(), state.particle_qd.numpy().tobytes()))
        self.assertEqual(states[0], states[1])

    def test_the_solver_returns_a_displaced_soft_node_within_three_steps(self):
        # Without gravity the rest shape is the equilibrium. The soft node starts 5 mm beside its place.
        weights = load_weights(ASSETS / "neural_soft_optimizer.npz")
        model, points, _, _ = cut_like_model()
        model.set_gravity((0.0, 0.0, 0.0))
        solver = SolverNeuralSoftOptimizer(model, weights, dt=DT, iterations=5, mass_damping=5.0, self_contact=None)
        state = model.state()
        displaced = points.astype(np.float32)
        displaced[0, 0] += 5.0e-3
        state.particle_q.assign(displaced)
        solver.reset(state)
        for _ in range(3):
            solver.step(state, state, None, None, DT)
        x = state.particle_q.numpy().astype(np.float64)
        self.assertLess(np.linalg.norm(x[0] - points[0]), 0.1 * 5.0e-3)
        self.assertLess(np.abs(x[1:] - points[1:]).max(), 0.1 * 5.0e-3)

    def test_the_solver_raises_the_volume_of_collapsing_cut_fragments_in_its_last_iteration(self):
        # No node is soft, so what a step with one iteration adds to the network's update is the volume sweep.
        weights = load_weights(ASSETS / "neural_soft_optimizer.npz")
        model, tets, fan, squashed = squashed_fan()
        model.set_gravity((0.0, 0.0, 0.0))
        solver = SolverNeuralSoftOptimizer(model, weights, dt=DT, iterations=1, mass_damping=5.0, self_contact=None)
        self.assertIsNone(solver.potential.soft_nodes)
        state = model.state()
        state.particle_q.assign(squashed)
        solver.reset(state)
        solver.step(state, state, None, None, DT)
        raised = determinants(state.particle_q.numpy(), tets, model.tet_poses.numpy())
        # One sweep covers a third of the way from 0.01 to 0.05; the network's update alone ends at 0.0126.
        self.assertGreater(raised[fan].min(), 0.02)
        self.assertLess(raised[fan].max(), 0.03)

    def test_the_two_steps_of_a_cut_model_are_taken_once_per_step_after_the_last_evaluation_of_the_network(self):
        weights = load_weights(ASSETS / "neural_soft_optimizer.npz")
        model, points, _, _ = cut_like_model()
        solver = SolverNeuralSoftOptimizer(model, weights, dt=DT, iterations=3, mass_damping=5.0, self_contact=None)
        self.assertIsNotNone(solver.potential.soft_nodes)
        events = []

        def recorded(owner, name, label):
            call = getattr(owner, name)

            def record(*arguments):
                events.append(label)
                return call(*arguments)

            setattr(owner, name, record)

        recorded(solver._network, "evaluate", "network")
        recorded(solver.potential, "soft_node_steps", "soft nodes")
        recorded(solver.potential, "raise_volumes", "volumes")
        state = model.state()
        displaced = points.astype(np.float32)
        displaced[0, 0] += 5.0e-3
        state.particle_q.assign(displaced)
        solver.reset(state)
        for step in range(2):
            events.clear()
            solver.step(state, state, None, None, DT)
            self.assertEqual(events, ["network", "network", "network", "soft nodes", "volumes"], f"step {step}")

    def test_the_slivers_of_a_cut_block_keep_their_shape_through_a_drop_on_the_floor(self):
        # The incision lies 1e-4 m above the nodes at z = 0.05 m and reaches 0.12 m into the block of 0.2 m.
        lift = 0.05
        points, elements = fixture.block(jitter=0.0)
        body = fixture.CutBody(points, elements, lift=lift)
        body.cut(fixture.quad(2, 0.0501 + lift, upper=(0.12, fixture.FAR)))
        count = int(body.model.cut_fragment_count)
        fractions = body.model.cut_volume_fractions.numpy()[:count]
        slivers = fractions < 0.01
        self.assertEqual(np.count_nonzero(slivers), 54)
        self.assertLess(fractions.min(), 1.0e-7)
        solver = body.solver(load_weights(ASSETS / "neural_soft_optimizer.npz"), self_contact=None)
        # The copies of the nodes above the incision that the fragments below it hold: slivers alone hold them.
        soft = solver.potential.active_particles.numpy()[solver.potential.soft_nodes.numpy()]
        self.assertEqual(len(soft), 12)
        self.assertTrue(slivers[(body.fragments[:, :, None] == soft).any(axis=(1, 2))].all())
        poses = body.model.tet_poses.numpy()[:count]
        lowest, highest = np.inf, -np.inf
        for _ in range(60):
            solver.step(body.state, body.state, None, None, 1.0 / 120.0)
            det = determinants(body.state.particle_q.numpy(), body.fragments, poses)[slivers]
            lowest, highest = min(lowest, det.min()), max(highest, det.max())
        # The block falls 5 cm and lands within the first 15 steps. Measured: det F of the slivers stays in 0.78
        # to 1.10 over the 60 steps in 8 runs on CUDA and in 0.78 to 1.06 on the CPU. Without the steps of the
        # soft nodes the largest was 1.43 to 3.2 in 9 runs on CUDA and 1.61 on the CPU, the smallest 0.35 to 0.83.
        self.assertGreater(lowest, 0.7)
        self.assertLess(highest, 1.25)


if __name__ == "__main__":
    unittest.main()
