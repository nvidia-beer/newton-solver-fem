# SPDX-License-Identifier: Apache-2.0
"""Particles without the ACTIVE flag are left out of the neural soft optimizer, and its momentum balance has a gate.

A pool model holds a mesh between idle rows and unused tetrahedron slots, as ``CutModel`` builds one. Its active
rows are compared bit for bit with the same mesh as an ordinary model: both solvers then hold the same rows in
the same order, and neither result depends on anything an idle row carries.
"""

import math
import os
import unittest
from itertools import permutations, product
from pathlib import Path
from unittest import mock

import newton
import numpy as np
import warp as wp

import newton_solver_fem
from newton_solver_fem import NetworkDeclaration, boundary_faces, load_weights
from newton_solver_fem._src.solvers.neural_soft_optimizer.energy import IncrementalPotential, area_lumped_stiffness
from newton_solver_fem._src.solvers.neural_soft_optimizer.inference.solver import SelfContact, SolverNeuralSoftOptimizer
from newton_solver_fem._src.solvers.neural_soft_optimizer.weights import (
    INITIAL_LOG_SCALE,
    NetworkWeights,
)

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")
ON_CUDA = wp.get_device(DEVICE).is_cuda
DT = 1.0 / 240.0
GRAVITY = 9.81
DAMPING = 2.0
MU, LAM = 25.0e3 / 2.6, 25.0e3 * 0.3 / (1.3 * 0.4)
# Where the idle rows of a pool model rest [m]: far from the mesh, so that a bounding box that took them in
# would show.
FAR = 100.0
ROW_KERNELS = ("_gather_pair", "_scatter_pair", "_gather")
BUNDLED_WEIGHTS = Path(newton_solver_fem.__file__).parent / "examples/assets/neural_soft_optimizer.npz"


def signed_volumes(x, tets):
    """Six times the signed volume of every tetrahedron, in float64."""
    x = np.asarray(x, dtype=np.float64)
    corner = x[tets[:, 0]]
    return np.einsum("ij,ij->i", x[tets[:, 1]] - corner, np.cross(x[tets[:, 2]] - corner, x[tets[:, 3]] - corner))


def box_mesh(cells, spacing, origin=(0.0, 0.0, 0.0)):
    """Return vertices [m], shape (V, 3), exact in single precision, and positive tetrahedra, shape (T, 4)."""
    counts = np.asarray(cells) + 1
    grid = np.stack(np.meshgrid(*(np.arange(count) for count in counts), indexing="ij"), axis=-1).reshape(-1, 3)
    vertices = (np.asarray(origin) + spacing * grid).astype(np.float32).astype(np.float64)
    tets = []
    for cell in product(*(range(count) for count in cells)):
        for order in permutations(range(3)):
            corner = list(cell)
            path = [np.ravel_multi_index(corner, counts)]
            for axis in order:
                corner[axis] += 1
                path.append(np.ravel_multi_index(corner, counts))
            tets.append(path)
    tets = np.array(tets, dtype=np.int32)
    mirrored = signed_volumes(vertices, tets) < 0.0
    tets[mirrored, 2], tets[mirrored, 3] = tets[mirrored, 3].copy(), tets[mirrored, 2].copy()
    return vertices, tets


def closing_ring(rate, opening):
    """Return a ring of twelve 2 cm cubes that is open by ``opening`` [deg], its tetrahedra and closing velocities.

    The end faces look at each other across the opening, so their pairs are tracked. The velocity [m/s] of a
    vertex points along the ring towards the opening: ``rate`` [m/s per rad] times its angle from the middle.
    """
    straight, tets = box_mesh((12, 1, 2), 0.02)
    radius = 12 * 0.02 / (2.0 * math.pi - math.radians(opening))
    angle = straight[:, 0] / radius + 0.5 * math.radians(opening)
    reach = radius + straight[:, 1] - 0.01
    vertices = np.stack((reach * np.cos(angle), reach * np.sin(angle), straight[:, 2] + 0.05), axis=1)
    vertices = vertices.astype(np.float32).astype(np.float64)
    # The bend mirrors the beam.
    tets[:, 2], tets[:, 3] = tets[:, 3].copy(), tets[:, 2].copy()
    assert signed_volumes(vertices, tets).min() > 0.0
    angle = np.arctan2(vertices[:, 1], vertices[:, 0]) % (2.0 * math.pi)
    tangent = np.stack((-np.sin(angle), np.cos(angle), np.zeros_like(angle)), axis=1)
    return vertices, tets, tangent * ((angle - math.pi) * rate)[:, None]


def random_weights(seed, *, direction_gain=1.0, scale_increment=None):
    """Weights of width 96 and depth 1 in the range of PyTorch's default initialisation.

    ``direction_gain`` multiplies the last layer of the direction head. With ``scale_increment`` the scale head
    adds that constant, in (-3, 1), to the logarithm of the step scale in every iteration.
    """
    rng = np.random.default_rng(seed)
    arrays = {}
    for name, shape in NetworkDeclaration.bundled(96, 1).shapes.items():
        if "norm" in name:
            values = rng.uniform(0.5, 1.5, shape) if name.endswith("weight") else rng.normal(0.0, 0.2, shape)
        else:
            bound = 1.0 / math.sqrt(shape[-1] if len(shape) == 2 else 96)
            values = rng.uniform(-bound, bound, shape)
        arrays[name] = values.astype(np.float32)
    arrays["direction_head.2.weight"] *= np.float32(direction_gain)
    arrays["direction_head.2.bias"] *= np.float32(direction_gain)
    if scale_increment is not None:
        arrays["scale_head.2.weight"][:] = 0.0
        arrays["scale_head.2.bias"][:] = 2.0 * math.atanh(0.5 * (scale_increment + 1.0))
    return NetworkWeights(NetworkDeclaration.bundled(), arrays)


class Pool:
    """A mesh as an ordinary model and as a pool model with idle rows and unused tetrahedron slots.

    The pool holds the particles of the mesh in their order, at the rows ``rows``, between ``idle`` rows without
    the ACTIVE flag: mass 1 kg, half of them with zero inverse mass as ``CutModel`` gives them, resting ``FAR``
    away. Its tetrahedra are those of the mesh in their order between slots without material: copies of the
    first element, as ``CutModel`` fills its unused slots, and elements on four idle rows. The tetrahedra
    ``unused`` of the mesh carry no material in either model.

    Attributes:
        plain: The ordinary model, V particles.
        model: The pool model, P particles.
        rows: Pool row of every particle of the mesh, ascending, shape (V,).
        idle: The idle rows of the pool, ascending, shape (P - V,).
        mass: Masses [kg] of the mesh particles, shape (V,), float64 of the stored single precision.
    """

    def __init__(
        self, vertices, tets, *, velocities=None, fixed=(), gravity=(0.0, 0.0, -GRAVITY), idle=13, seed=0, unused=()
    ):
        rng = np.random.default_rng(seed)
        count = len(vertices)
        size = count + idle
        self.rows = np.sort(rng.choice(size, count, replace=False))
        self.idle = np.setdiff1d(np.arange(size), self.rows)
        velocities = np.zeros_like(vertices) if velocities is None else velocities
        mass = np.zeros(count)
        np.add.at(mass, tets.reshape(-1), np.repeat(200.0 * signed_volumes(vertices, tets) / 24.0, 4))
        mass[list(fixed)] = 0.0

        plain = newton.ModelBuilder()
        pool = newton.ModelBuilder()
        positions = FAR + rng.uniform(-1.0, 1.0, (size, 3))
        # Four idle rows that span a positive tetrahedron, for the slots that lie on idle rows.
        positions[self.idle[:4]] = FAR + np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        positions[self.rows] = vertices
        speeds = rng.normal(size=(size, 3))
        speeds[self.rows] = velocities
        masses = np.ones(size)
        masses[self.rows] = mass
        flags = np.zeros(size, dtype=int)
        flags[self.rows] = int(newton.ParticleFlags.ACTIVE)
        for point, velocity, m in zip(vertices, velocities, mass, strict=True):
            plain.add_particle(tuple(map(float, point)), tuple(map(float, velocity)), float(m), radius=0.0)
        for point, velocity, m, flag in zip(positions, speeds, masses, flags, strict=True):
            pool.add_particle(
                tuple(map(float, point)), tuple(map(float, velocity)), float(m), radius=0.0, flags=int(flag)
            )
        first = tuple(map(int, self.rows[tets[0]]))
        on_idle = tuple(map(int, self.idle[:4]))
        pool.add_tetrahedron(*on_idle, k_mu=0.0, k_lambda=0.0, k_damp=0.0)
        for index, tet in enumerate(tets):
            mu, lam = (0.0, 0.0) if index in unused else (MU, LAM)
            plain.add_tetrahedron(*map(int, tet), k_mu=mu, k_lambda=lam, k_damp=0.0)
            pool.add_tetrahedron(*map(int, self.rows[tet]), k_mu=mu, k_lambda=lam, k_damp=0.0)
            if index % 5 == 2:
                pool.add_tetrahedron(*(first if index % 2 else on_idle), k_mu=0.0, k_lambda=0.0, k_damp=0.0)
        pool.add_tetrahedron(*first, k_mu=0.0, k_lambda=0.0, k_damp=0.0)
        self.plain = plain.finalize(device=DEVICE)
        self.model = pool.finalize(device=DEVICE)
        inverse = self.model.particle_inv_mass.numpy()
        inverse[self.idle[::2]] = 0.0
        self.model.particle_inv_mass.assign(inverse)
        for model in (self.plain, self.model):
            model.set_gravity(gravity)
        self.mass = self.plain.particle_mass.numpy().astype(np.float64)

    def spread(self, values, fill=0.0):
        """Return per-particle values of the mesh, shape (V, ...), at their pool rows, ``fill`` on the idle rows."""
        values = np.asarray(values)
        spread = np.full((self.model.particle_count, *values.shape[1:]), fill, dtype=values.dtype)
        spread[self.rows] = values
        return spread

    def states(self):
        """Return a state of the ordinary model and one of the pool whose idle rows hold what no arithmetic keeps."""
        plain, pool = self.plain.state(), self.model.state()
        for name in ("particle_q", "particle_qd"):
            values = getattr(pool, name).numpy()
            values[self.idle] = np.float32([np.nan, -0.0, np.inf])
            values[self.idle[1]] = np.float32([1.0e-42, -3.5, 7.0e37])
            getattr(pool, name).assign(values)
        return plain, pool


def host(state):
    """Copies of the positions [m] and velocities [m/s] of a state, float32."""
    return state.particle_q.numpy().copy(), state.particle_qd.numpy().copy()


def assert_same_rows(case, pool, pooled, plain, message):
    """The active rows of the pool state equal the ordinary state bit for bit."""
    for name, ours, theirs in zip(("positions", "velocities"), host(pooled), host(plain), strict=True):
        np.testing.assert_array_equal(ours[pool.rows], theirs, err_msg=f"{name}, {message}")


def idle_bytes(pool, state):
    return tuple(values[pool.idle].tobytes() for values in host(state))


@wp.kernel(enable_backward=False)
def _add_forces(forces: wp.array[wp.vec3], gradient: wp.array[wp.vec3]):
    i = wp.tid()
    gradient[i] = gradient[i] + forces[i]


@wp.kernel(enable_backward=False)
def _add_floor(x: wp.array[wp.vec3], stiffness: wp.array[float], height: float, gradient: wp.array[wp.vec3]):
    i = wp.tid()
    gradient[i] = gradient[i] + wp.vec3(0.0, 0.0, stiffness[i] * wp.min(x[i][2] - height, 0.0))


class NodalForces:
    """Gradient term of ``sum_i forces_i . X_i`` [J]; keeps the arrays of every call when ``watch`` is set."""

    def __init__(self, forces, watch=False):
        self.forces = wp.array(np.asarray(forces, dtype=np.float32), dtype=wp.vec3, device=DEVICE)
        self.watch = watch
        self.seen = []

    def __call__(self, x, gradient):
        if self.watch:
            self.seen.append((x.numpy().copy(), gradient.numpy().copy()))
        wp.launch(_add_forces, self.forces.shape[0], [self.forces], [gradient], device=DEVICE)


class NodalFloor:
    """Gradient term of the floor penalty ``1/2 sum_i k_i min(z_i - height, 0)^2`` [J], ``k`` [N/m] per particle."""

    def __init__(self, stiffness, height=0.0):
        self.stiffness = wp.array(np.asarray(stiffness, dtype=np.float32), dtype=float, device=DEVICE)
        self.height = height

    def __call__(self, x, gradient):
        wp.launch(_add_floor, x.shape[0], [x, self.stiffness, self.height], [gradient], device=DEVICE)


def falling_box(cells=(3, 3, 3), **options):
    """A box that touches the floor with random velocities: the pool, its surface and the floor stiffness [N/m]."""
    vertices, tets = box_mesh(cells, 0.025, origin=(0.1, 0.05, 0.0005))
    rng = np.random.default_rng(11)
    velocities = rng.normal(scale=0.3, size=vertices.shape) + (0.4, -0.2, -0.3)
    pool = Pool(vertices, tets, velocities=velocities, **options)
    return pool, area_lumped_stiffness(vertices, boundary_faces(tets)[0], 2.0e7)


def two_boxes(cells=(5, 5, 5), bridge=False):
    """Two boxes that fall on the floor apart from each other, numbered so that their vertices interleave.

    Returns vertices [m], shape (V, 3), tetrahedra, velocities [m/s], the floor stiffness [N/m] per vertex and
    the box of every vertex, 0 or 1. With ``bridge`` one more tetrahedron, the last, joins two vertices of
    each box; it is positively oriented, and the caller decides whether it carries material.
    """
    first, first_tets = box_mesh(cells, 0.02, origin=(0.1, 0.05, 0.0005))
    second, second_tets = box_mesh(cells, 0.02, origin=(-0.3, 0.1, 0.0005))
    rng = np.random.default_rng(17)
    number = rng.permutation(len(first) + len(second))
    vertices = np.empty((len(number), 3))
    vertices[number] = np.concatenate((first, second))
    tets = number[np.concatenate((first_tets, second_tets + len(first)))].astype(np.int32)
    box = np.empty(len(number), dtype=int)
    box[number] = np.repeat((0, 1), (len(first), len(second)))
    velocities = rng.normal(scale=0.3, size=vertices.shape) + np.where(
        box[:, None] == 0, (0.4, -0.2, -0.3), (-0.3, 0.5, -0.2)
    )
    floor = area_lumped_stiffness(vertices, boundary_faces(tets)[0], 2.0e7)
    if bridge:
        joining = np.concatenate((np.flatnonzero(box == 0)[:2], np.flatnonzero(box == 1)[:2])).astype(np.int32)
        if signed_volumes(vertices, joining[None])[0] < 0.0:
            joining[[2, 3]] = joining[[3, 2]]
        assert signed_volumes(vertices, joining[None])[0] > 1.0e-6
        tets = np.concatenate((tets, joining[None]))
    return vertices, tets, velocities, floor, box


def launched(function):
    """Run ``function`` and return the names of the kernels that the solver module launched, in order."""
    with mock.patch.object(wp, "launch", wraps=wp.launch) as launch:
        function()
    return [call.args[0].func.__name__ for call in launch.call_args_list]


class TestInactiveParticles(unittest.TestCase):
    WEIGHTS = random_weights(5, direction_gain=20.0, scale_increment=0.1)

    def solvers(self, pool, plain_options, pool_options=None, **shared):
        """Return the solver of the ordinary model and the solver of the pool model."""
        shared = dict(dt=DT, iterations=3, mass_damping=DAMPING, **shared)
        pool_options = plain_options if pool_options is None else pool_options
        return (
            SolverNeuralSoftOptimizer(pool.plain, self.WEIGHTS, **shared, **plain_options),
            SolverNeuralSoftOptimizer(pool.model, self.WEIGHTS, **shared, **pool_options),
        )

    def follow(self, pool, plain, pooled, steps, message):
        """Step both solvers and compare the active rows, the idle rows, the scale and the residual at every step."""
        states = pool.states()
        idle = idle_bytes(pool, states[1])
        moved = 0.0
        for step in range(steps):
            plain.step(states[0], states[0], None, None, DT)
            pooled.step(states[1], states[1], None, None, DT)
            assert_same_rows(self, pool, states[1], states[0], f"{message}, step {step}")
            self.assertEqual(idle_bytes(pool, states[1]), idle, f"{message}, step {step}")
            np.testing.assert_array_equal(pooled._log_scale.numpy(), plain._log_scale.numpy())
            self.assertEqual(pooled.residual(), plain.residual())
            self.assertEqual(pooled.contact_overflow(), plain.contact_overflow())
            moved = max(moved, np.abs(host(states[0])[0] - pool.plain.particle_q.numpy()).max())
        self.assertTrue(np.isfinite(host(states[0])[0]).all())
        self.assertGreater(moved, 1.0e-4)
        return states

    def test_the_active_rows_step_as_the_mesh_without_the_idle_rows(self):
        pool, floor = falling_box()
        # The floor stiffness has one value per particle of the model; what the idle rows hold is not used.
        pool_floor = pool.spread(floor, fill=1.0e9)
        modes = {
            "updates applied whole": dict(self_contact=None, prevent_inversion=False),
            "tetrahedra guarded": dict(self_contact=None),
            "self-contact": dict(self_contact=SelfContact()),
        }
        for name, mode in modes.items():
            for balance in (False, True):
                with self.subTest(name, balance=balance):
                    mode = dict(mode, balance_momentum=balance)
                    plain, pooled = self.solvers(
                        pool, dict(mode, floor_stiffness=floor), dict(mode, floor_stiffness=pool_floor)
                    )
                    self.assertEqual(pooled.potential.particle_count, pool.plain.particle_count)
                    np.testing.assert_array_equal(pooled.potential.active_particles.numpy(), pool.rows)
                    self.assertIsNone(plain.potential.active_particles)
                    self.assertEqual(pooled._max_log_scale, plain._max_log_scale)
                    self.follow(pool, plain, pooled, 4, name)

    def test_the_floor_stiffness_of_an_idle_row_is_not_read_and_that_of_an_active_row_is_checked(self):
        pool, floor = falling_box()
        mode = dict(self_contact=None)
        for fill in (np.nan, np.inf, -1.0):
            with self.subTest(idle=fill):
                plain, pooled = self.solvers(
                    pool, dict(mode, floor_stiffness=floor), dict(mode, floor_stiffness=pool.spread(floor, fill=fill))
                )
                self.follow(pool, plain, pooled, 2, f"idle rows hold {fill}")
        for bad in (np.nan, np.inf, -1.0):
            values = pool.spread(floor)
            values[pool.rows[3]] = bad
            with self.subTest(active=bad), self.assertRaisesRegex(ValueError, "finite and nonnegative"):
                SolverNeuralSoftOptimizer(pool.model, self.WEIGHTS, dt=DT, floor_stiffness=values, **mode)
        with self.assertRaisesRegex(ValueError, "one value per particle"):
            SolverNeuralSoftOptimizer(pool.model, self.WEIGHTS, dt=DT, floor_stiffness=floor, **mode)

    def test_tracked_surface_pairs_are_those_of_the_mesh_without_the_idle_rows(self):
        # 14 degrees leave 7 to 10 mm between the end faces: pairs are tracked from the start, and the steps
        # stay outside the contact radius, where CUDA scatters nothing.
        vertices, tets, velocities = closing_ring(0.03, opening=14.0)
        pool = Pool(vertices, tets, velocities=velocities, idle=29)
        plain, pooled = self.solvers(pool, dict(self_contact=SelfContact()))
        tracked = int(plain.contact.detector.vt_count.numpy().sum() + plain.contact.detector.ee_count.numpy().sum())
        self.assertGreater(tracked, 0)
        self.follow(pool, plain, pooled, 3, "closing ring")
        for name in ("reference", "vt_count", "vt_pairs", "ee_count", "ee_pairs"):
            ours, theirs = (getattr(solver.contact.detector, name).numpy() for solver in (pooled, plain))
            np.testing.assert_array_equal(ours, theirs, name)
        # The contact surface holds the rows of the solver, not the particles of the model.
        self.assertEqual(pooled.contact.detector.reference.shape[0], len(vertices))

    def test_a_fixed_active_particle_stays_and_the_idle_rows_stay_out(self):
        vertices, tets = box_mesh((2, 2, 2), 0.05, origin=(0.0, 0.0, 0.2))
        fixed = (0, 13)
        pool = Pool(vertices, tets, fixed=fixed, velocities=np.full_like(vertices, 0.1))
        plain, pooled = self.solvers(pool, dict(self_contact=None))
        expected = np.zeros(len(vertices), dtype=np.int32)
        expected[list(fixed)] = 1
        np.testing.assert_array_equal(pooled.potential.fixed.numpy(), expected)
        states = self.follow(pool, plain, pooled, 3, "two fixed vertices")
        q, qd = host(states[1])
        np.testing.assert_array_equal(q[pool.rows[list(fixed)]], vertices[list(fixed)].astype(np.float32))
        np.testing.assert_array_equal(qd[pool.rows[list(fixed)]], 0.0)

    def test_distinct_states_pass_the_idle_rows_from_the_incoming_to_the_outgoing_state(self):
        pool, floor = falling_box()
        plain, pooled = self.solvers(
            pool,
            dict(self_contact=None, floor_stiffness=floor),
            dict(self_contact=None, floor_stiffness=pool.spread(floor)),
        )
        plain_states = [pool.plain.state(), pool.plain.state()]
        incoming, outgoing = pool.states()[1], pool.model.state()
        before = host(incoming)
        for step in range(3):
            plain.step(plain_states[0], plain_states[1], None, None, DT)
            pooled.step(incoming, outgoing, None, None, DT)
            # The incoming state is read only.
            for values, expected in zip(host(incoming), before, strict=True):
                self.assertEqual(values.tobytes(), expected.tobytes())
            self.assertEqual(idle_bytes(pool, outgoing), idle_bytes(pool, incoming))
            assert_same_rows(self, pool, outgoing, plain_states[1], f"step {step}")
            plain_states.reverse()
            incoming, outgoing = outgoing, incoming
            before = host(incoming)

    def test_gradient_terms_take_arrays_indexed_like_the_model_and_their_gradient_is_gathered_once(self):
        pool, floor = falling_box()
        rng = np.random.default_rng(3)
        forces = rng.normal(scale=0.05, size=(2, pool.plain.particle_count, 3))
        plain_terms = [NodalForces(force, watch=True) for force in forces]
        # What a term adds to the rows of idle particles is not read.
        pool_terms = [NodalForces(pool.spread(force, fill=1.0e6), watch=True) for force in forces]
        mode = dict(self_contact=None)
        plain, pooled = self.solvers(
            pool,
            dict(mode, floor_stiffness=floor, gradient_terms=plain_terms),
            dict(mode, floor_stiffness=pool.spread(floor), gradient_terms=pool_terms),
        )
        states = pool.states()
        idle_positions = host(states[1])[0][pool.idle]
        plain.step(states[0], states[0], None, None, DT)
        kernels = launched(lambda: pooled.step(states[1], states[1], None, None, DT))
        assert_same_rows(self, pool, states[1], states[0], "two gradient terms")
        self.assertEqual(pooled.residual(), plain.residual())

        # Three iterations and the residual: every term saw the iterate and the gradient so far, at the rows of
        # the model, with the positions of the incoming state in the idle rows.
        size = pool.model.particle_count
        for ours, theirs in zip(pool_terms, plain_terms, strict=True):
            self.assertEqual(len(ours.seen), 4)
            for (x, gradient), (plain_x, plain_gradient) in zip(ours.seen, theirs.seen, strict=True):
                self.assertEqual((x.shape, gradient.shape), ((size, 3), (size, 3)))
                self.assertEqual(plain_x.shape, (pool.plain.particle_count, 3))
                np.testing.assert_array_equal(x[pool.rows], plain_x)
                np.testing.assert_array_equal(gradient[pool.rows], plain_gradient)
                self.assertEqual(x[pool.idle].tobytes(), idle_positions.tobytes())
        first, third = (pool_terms[0].seen[call][0][pool.rows] for call in (0, 2))
        self.assertGreater(np.abs(third - first).max(), 1.0e-6)

        # One gather and one scatter of the state per step; one scatter of the iterate with its gradient and
        # one gather of the gradient per evaluation, whatever the number of terms.
        self.assertEqual(kernels.count("_gather_pair"), 1)
        self.assertEqual(kernels.count("_scatter_pair"), 3 + 1)
        self.assertEqual(kernels.count("_gather"), 3)

    def test_a_model_without_idle_rows_launches_no_row_kernel(self):
        pool, floor = falling_box()
        term = NodalForces(np.zeros((pool.plain.particle_count, 3)))
        pool_term = NodalForces(np.zeros((pool.model.particle_count, 3)))
        for name, mode in {
            "updates applied whole": dict(self_contact=None, prevent_inversion=False, balance_momentum=True),
            "self-contact": dict(self_contact=SelfContact(), balance_momentum=True),
        }.items():
            with self.subTest(name):
                plain, pooled = self.solvers(
                    pool,
                    dict(mode, floor_stiffness=floor, gradient_terms=(term,)),
                    dict(mode, floor_stiffness=pool.spread(floor), gradient_terms=(pool_term,)),
                )
                states = pool.states()
                ordinary = launched(lambda: plain.step(states[0], states[0], None, None, DT))  # noqa: B023
                rows = launched(lambda: pooled.step(states[1], states[1], None, None, DT))  # noqa: B023
                self.assertFalse(set(ordinary) & set(ROW_KERNELS))
                # The pool launches the kernels of the ordinary model and, beside them, only the row kernels.
                self.assertEqual([kernel for kernel in rows if kernel not in ROW_KERNELS], ordinary)
                self.assertEqual(len(rows) - len(ordinary), 2 + 2 * 3)
                self.assertIsNone(plain._particles)

    def test_a_tetrahedron_with_material_on_an_inactive_particle_is_refused(self):
        vertices, tets = box_mesh((1, 1, 1), 0.05)
        builder = newton.ModelBuilder()
        for index, point in enumerate(vertices):
            flags = 0 if index == 5 else int(newton.ParticleFlags.ACTIVE)
            builder.add_particle(tuple(map(float, point)), (0.0, 0.0, 0.0), 0.01, radius=0.0, flags=flags)
        uses = [5 in tet for tet in tets]
        self.assertTrue(any(uses) and not all(uses))
        for tet, on_idle in zip(tets, uses, strict=True):
            stiffness = (0.0, 0.0) if on_idle else (MU, LAM)
            builder.add_tetrahedron(*map(int, tet), k_mu=stiffness[0], k_lambda=stiffness[1], k_damp=0.0)
        model = builder.finalize(device=DEVICE)
        # Without material the tetrahedra on the idle particle are unused slots.
        potential = IncrementalPotential(model, DT)
        self.assertEqual(potential.particle_count, len(vertices) - 1)
        solver = SolverNeuralSoftOptimizer(model, self.WEIGHTS, dt=DT, self_contact=None)
        self.assertEqual(solver.truncation._tets.shape[0], len(tets) - sum(uses))

        # A pool whose slots are all unused has nothing to solve.
        materials = model.tet_materials.numpy().copy()
        model.tet_materials.assign(np.zeros_like(materials))
        with self.assertRaisesRegex(ValueError, "needs a tetrahedron with material"):
            SolverNeuralSoftOptimizer(model, self.WEIGHTS, dt=DT, self_contact=None)

        materials[np.flatnonzero(uses)[0], :2] = (MU, LAM)
        model.tet_materials.assign(materials)
        with self.assertRaisesRegex(ValueError, "ACTIVE"):
            IncrementalPotential(model, DT)
        with self.assertRaisesRegex(ValueError, "ACTIVE"):
            SolverNeuralSoftOptimizer(model, self.WEIGHTS, dt=DT, self_contact=None)

        flags = model.particle_flags.numpy()
        flags[:] = 0
        model.particle_flags.assign(flags)
        with self.assertRaisesRegex(ValueError, "active particle"):
            IncrementalPotential(model, DT)

    def test_reset_starts_the_active_rows_at_the_given_state(self):
        vertices, tets, velocities = closing_ring(0.03, opening=14.0)
        pool = Pool(vertices, tets, velocities=velocities, idle=29)
        plain, pooled = self.solvers(pool, dict(self_contact=SelfContact()))
        fresh = self.solvers(pool, dict(self_contact=SelfContact()))[1]
        states = pool.states()
        for _ in range(3):
            pooled.step(states[1], states[1], None, None, DT)
        pooled.balance_gate.fill_(0)

        # Elsewhere: shifted and with other velocities, which a solver that kept its own would take for an
        # acceleration along gravity.
        q, qd = host(pool.plain.state())
        q, qd = q + np.float32([0.3, -0.1, 0.2]), -2.0 * qd + np.float32([0.1, 0.0, -0.5])
        for state, spread in ((states[0], lambda values: values), (states[1], pool.spread)):
            state.particle_q.assign(spread(q))
            state.particle_qd.assign(spread(qd))
        elsewhere = host(states[1])
        for solver, state in ((plain, states[0]), (pooled, states[1])):
            solver.reset(state)
        for values, expected in zip(host(states[1]), elsewhere, strict=True):
            self.assertEqual(values.tobytes(), expected.tobytes())
        self.assertEqual(pooled.balance_gate.numpy().tolist(), [1])
        np.testing.assert_array_equal(pooled.contact.detector.reference.numpy(), q)
        np.testing.assert_array_equal(pooled._previous_qd.numpy(), qd)
        np.testing.assert_array_equal(pooled._log_scale.numpy(), np.full(3, INITIAL_LOG_SCALE, dtype=np.float32))
        for step in range(3):
            plain.step(states[0], states[0], None, None, DT)
            pooled.step(states[1], states[1], None, None, DT)
            assert_same_rows(self, pool, states[1], states[0], f"step {step} after reset")

        # A used solver that is reset steps as a new one.
        again = pool.states()[1]
        used = pool.states()[1]
        pooled.reset(used)
        for step in range(3):
            fresh.step(again, again, None, None, DT)
            pooled.step(used, used, None, None, DT)
            for ours, theirs in zip(host(used), host(again), strict=True):
                self.assertEqual(ours.tobytes(), theirs.tobytes(), f"step {step}")

    def test_the_residual_is_taken_over_the_free_active_particles(self):
        vertices, tets = box_mesh((2, 2, 2), 0.05, origin=(0.0, 0.0, 0.2))
        fixed = (3,)
        pool = Pool(vertices, tets, fixed=fixed, velocities=np.full_like(vertices, 0.2))
        forces = np.random.default_rng(5).normal(scale=0.5, size=vertices.shape)
        term = NodalForces(pool.spread(forces, fill=1.0e6))
        _, pooled = self.solvers(pool, dict(self_contact=None), dict(self_contact=None, gradient_terms=(term,)))
        state = pool.states()[1]
        pooled.step(state, state, None, None, DT)
        potential = pooled.potential
        x = wp.array(host(state)[0][pool.rows], dtype=wp.vec3, device=DEVICE)
        gradient = wp.zeros(potential.particle_count, dtype=wp.vec3, device=DEVICE)
        potential.gradient(x, gradient)
        free = np.ones(len(vertices), dtype=bool)
        free[list(fixed)] = False
        expected = (gradient.numpy() + forces.astype(np.float32))[free].astype(np.float64)
        self.assertEqual(pooled.residual(), math.sqrt(np.sum(expected * expected) / free.sum()))
        self.assertGreater(pooled.residual(), 1.0e-3)


class TestBalanceBesideGradientTerms(unittest.TestCase):
    """The momentum balance beside gradient terms: its axes, its gate, and what it then guarantees."""

    WEIGHTS = random_weights(5, direction_gain=50.0)
    # Momentum per mass [m/s] that the rounding of the positions can leave: half an ulp of 0.25 m over the step.
    TOLERANCE = 1.0e-5

    def momentum_errors(self, solver, model, state, mass, rows, steps, gates=None):
        """Step and return per step ``|p_out - exp(-c h) p_in - h m g| / m`` [m/s] by axis over the rows ``rows``."""
        gravity = model.gravity.numpy()[0].astype(np.float64)
        errors = []
        for step in range(steps):
            if gates is not None:
                solver.balance_gate.fill_(int(gates[step]))
            before = mass @ state.particle_qd.numpy()[rows].astype(np.float64)
            solver.step(state, state, None, None, DT)
            after = mass @ state.particle_qd.numpy()[rows].astype(np.float64)
            expected = math.exp(-DAMPING * DT) * before + DT * mass.sum() * gravity
            errors.append(np.abs(after - expected) / mass.sum())
        return np.array(errors)

    def build(self, model, terms, **options):
        options = dict(dict(self_contact=None, prevent_inversion=False), **options)
        return SolverNeuralSoftOptimizer(
            model, self.WEIGHTS, dt=DT, iterations=3, mass_damping=DAMPING, gradient_terms=terms, **options
        )

    def test_the_balance_works_with_idle_rows_and_a_floor_term(self):
        pool, floor = falling_box()
        axes = (True, True, False)
        plain_floor, pool_floor = NodalFloor(floor), NodalFloor(pool.spread(floor, fill=1.0e9))
        for mode in (dict(), dict(prevent_inversion=True), dict(self_contact=SelfContact(), prevent_inversion=True)):
            with self.subTest(mode):
                pooled = self.build(pool.model, (pool_floor,), balance_momentum=True, balance_axes=axes, **mode)
                plain = self.build(pool.plain, (plain_floor,), balance_momentum=True, balance_axes=axes, **mode)
                states = pool.states()
                idle = idle_bytes(pool, states[1])
                balanced = self.momentum_errors(pooled, pool.model, states[1], pool.mass, pool.rows, 6)
                every = np.arange(pool.plain.particle_count)
                self.momentum_errors(plain, pool.plain, states[0], pool.mass, every, 6)
                assert_same_rows(self, pool, states[1], states[0], "floor term and balance")
                self.assertEqual(idle_bytes(pool, states[1]), idle)
                self.assertLess(balanced[:, :2].max(), self.TOLERANCE)
                # The floor term pushes along z, which is not balanced, and the network alone leaves an impulse.
                self.assertGreater(balanced[:, 2].max(), 100.0 * self.TOLERANCE)
                loose = self.build(pool.model, (pool_floor,), **mode)
                unbalanced = self.momentum_errors(loose, pool.model, pool.states()[1], pool.mass, pool.rows, 6)
                self.assertGreater(unbalanced[:, :2].max(), 100.0 * self.TOLERANCE)

    def test_beside_terms_and_without_the_floor_of_the_solver_the_balanced_axes_must_be_named(self):
        pool, floor = falling_box()
        term = NodalFloor(pool.spread(floor))
        # Left to the default, all three axes would be balanced, and the push of the floor term with them.
        with self.assertRaisesRegex(ValueError, "needs balance_axes"):
            self.build(pool.model, (term,), balance_momentum=True)
        # Named so, they are: along every axis the momentum follows the law of a solid that meets no floor.
        solver = self.build(pool.model, (term,), balance_momentum=True, balance_axes=(True, True, True))
        errors = self.momentum_errors(solver, pool.model, pool.states()[1], pool.mass, pool.rows, 6)
        self.assertLess(errors.max(), self.TOLERANCE)
        # Without terms nothing is to be named, and beside floor_stiffness the axes are those of that floor.
        self.build(pool.model, (), balance_momentum=True)
        self.build(pool.model, (term,), balance_momentum=True, floor_stiffness=pool.spread(floor))

    def test_the_balance_cancels_the_net_force_of_a_term_along_a_balanced_axis_unless_the_gate_is_closed(self):
        pool, floor = falling_box()
        # The term adds the gradient +pull, a force of -pull: 0.8 N per particle along +y.
        pull = pool.spread(np.tile([0.0, -0.8, 0.0], (pool.plain.particle_count, 1)))
        options = dict(floor_stiffness=pool.spread(floor), balance_momentum=True)
        held = self.build(pool.model, (NodalForces(pull),), **options)
        # Gate open: the momentum along the floor follows the law without the term, as if nothing pulled.
        open_gate = self.momentum_errors(held, pool.model, pool.states()[1], pool.mass, pool.rows, 4)
        self.assertLess(open_gate[:, :2].max(), self.TOLERANCE)

        # Gate closed: no translation; the step is the one of a solver without the balance, bit for bit.
        closed = self.build(pool.model, (NodalForces(pull),), **options)
        plain = self.build(pool.model, (NodalForces(pull),), floor_stiffness=pool.spread(floor))
        states = pool.states()[1], pool.states()[1]
        self.momentum_errors(closed, pool.model, states[0], pool.mass, pool.rows, 4, gates=[0, 0, 0, 0])
        self.momentum_errors(plain, pool.model, states[1], pool.mass, pool.rows, 4)
        for ours, theirs in zip(host(states[0]), host(states[1]), strict=True):
            self.assertEqual(ours.tobytes(), theirs.tobytes())

    def test_a_pull_along_the_floor_moves_the_solid_only_while_the_gate_is_closed(self):
        # The bundled weights descend the potential, so the force of a term reaches the momentum. A box at rest
        # on the floor is pulled along y with 1 m/s^2 times its mass.
        weights = load_weights(BUNDLED_WEIGHTS)
        vertices, tets = box_mesh((3, 3, 3), 0.025, origin=(0.1, 0.05, 0.0))
        pool = Pool(vertices, tets)
        floor = pool.spread(area_lumped_stiffness(vertices, boundary_faces(tets)[0], 2.0e7))
        pull = pool.spread(-pool.mass[:, None] * np.array([0.0, 1.0, 0.0]))
        step, steps = 1.0 / 120.0, 8
        gained = {}
        for gate in (1, 0):
            solver = SolverNeuralSoftOptimizer(
                pool.model,
                weights,
                dt=step,
                iterations=5,
                floor_stiffness=floor,
                self_contact=None,
                gradient_terms=(NodalForces(pull),),
                balance_momentum=True,
            )
            state = pool.states()[1]
            for _ in range(steps):
                solver.balance_gate.fill_(gate)
                solver.step(state, state, None, None, step)
            # Velocity of the centre of mass along y [m/s] against the 1 m/s^2 of the pull over the steps.
            velocity = pool.mass @ state.particle_qd.numpy()[pool.rows, 1].astype(np.float64) / pool.mass.sum()
            gained[gate] = velocity / (steps * step)
        # Gate open: the balance cancels the pull to the rounding of the positions, up to ulp(0.125 m) / (2 h)
        # per step or 5.4e-5 of the pull over the eight steps (measured 1.1e-5 on CUDA, 3.0e-6 on the CPU).
        self.assertLess(abs(gained[1]), 1.0e-4)
        # Gate closed: five iterations realise most of the pull (measured 0.72 on CUDA, 0.68 on the CPU).
        self.assertGreater(gained[0], 0.4)
        self.assertLess(gained[0], 1.2)

    def test_the_gate_decides_step_by_step(self):
        pool, floor = falling_box()
        options = dict(floor_stiffness=pool.spread(floor), balance_momentum=True)
        solver = self.build(pool.model, (), **options)
        self.assertEqual(solver.balance_gate.numpy().tolist(), [1])
        self.assertEqual((solver.balance_gate.dtype, solver.balance_gate.shape), (wp.int32, (1,)))
        self.assertEqual(solver.balance_gate.device, pool.model.device)
        gates = np.array([1, 0, 0, 1, 1, 0, 7, 0])
        errors = self.momentum_errors(solver, pool.model, pool.states()[1], pool.mass, pool.rows, 8, gates)
        errors = errors[:, :2].max(axis=1)
        # Every step with an open gate is balanced; among those with a closed gate the network leaves an impulse.
        self.assertLess(errors[gates != 0].max(), self.TOLERANCE)
        self.assertGreater(errors[gates == 0].max(), 100.0 * self.TOLERANCE)

    def test_an_open_gate_is_the_step_of_a_solver_that_was_never_gated(self):
        pool, floor = falling_box()
        options = dict(floor_stiffness=floor, balance_momentum=True, prevent_inversion=True)
        gated, plain = self.build(pool.plain, (), **options), self.build(pool.plain, (), **options)
        states = pool.plain.state(), pool.plain.state()
        every = np.arange(pool.plain.particle_count)
        self.momentum_errors(gated, pool.plain, states[0], pool.mass, every, 4, gates=[1, 5, -1, 1])
        self.momentum_errors(plain, pool.plain, states[1], pool.mass, every, 4)
        for ours, theirs in zip(host(states[0]), host(states[1]), strict=True):
            self.assertEqual(ours.tobytes(), theirs.tobytes())

    @unittest.skipUnless(ON_CUDA, "Steps are recorded in a CUDA graph.")
    def test_a_recorded_graph_reads_the_gate_at_every_replay(self):
        pool, floor = falling_box()
        pull = NodalForces(pool.spread(np.tile([0.3, -0.8, 0.0], (pool.plain.particle_count, 1))))
        options = dict(floor_stiffness=pool.spread(floor), balance_momentum=True, prevent_inversion=True)
        recorded, eager = self.build(pool.model, (pull,), **options), self.build(pool.model, (pull,), **options)
        states = pool.states()[1], pool.states()[1]
        start = host(states[0])
        with wp.ScopedCapture(device=DEVICE) as capture:
            recorded.step(states[0], states[0], None, None, DT)
        # Recording runs nothing.
        self.assertEqual(host(states[0])[0].tobytes(), start[0].tobytes())
        gravity = pool.model.gravity.numpy()[0].astype(np.float64)
        gates = np.array([1, 0, 0, 1, 0, 1])
        errors = []
        for replay, gate in enumerate(gates):
            for solver in (recorded, eager):
                solver.balance_gate.fill_(int(gate))
            before = pool.mass @ host(states[0])[1][pool.rows].astype(np.float64)
            wp.capture_launch(capture.graph)
            eager.step(states[1], states[1], None, None, DT)
            for ours, theirs in zip(host(states[0]), host(states[1]), strict=True):
                self.assertEqual(ours.tobytes(), theirs.tobytes(), f"replay {replay}")
            after = pool.mass @ host(states[0])[1][pool.rows].astype(np.float64)
            expected = math.exp(-DAMPING * DT) * before + DT * pool.mass.sum() * gravity
            errors.append(np.abs(after - expected)[:2].max() / pool.mass.sum())
        errors = np.array(errors)
        self.assertLess(errors[gates != 0].max(), self.TOLERANCE)
        self.assertGreater(errors[gates == 0].max(), 100.0 * self.TOLERANCE)

    def test_arguments_of_the_balance_that_cannot_work_are_refused(self):
        pool, floor = falling_box(cells=(1, 1, 1))
        model = pool.plain
        not_three_bools = ((True, True), (1, 1, 0), "xy", (True, True, None), True, np.array(True), np.array([1, 1, 0]))
        for axes in not_three_bools:
            with self.subTest(axes=axes), self.assertRaisesRegex(ValueError, "three bools"):
                self.build(model, (), balance_momentum=True, balance_axes=axes)
        # NumPy bools are bools, in any sequence.
        for axes in (np.array([True, False, True]), [np.True_, False, np.True_]):
            named = self.build(model, (), balance_momentum=True, balance_axes=axes)
            self.assertEqual(tuple(named._balance.directions), (1.0, 0.0, 1.0))
        with self.assertRaisesRegex(ValueError, "at least one"):
            self.build(model, (), balance_momentum=True, balance_axes=(False, False, False))
        with self.assertRaisesRegex(ValueError, "balance_momentum"):
            self.build(model, (), balance_axes=(True, True, False))
        with self.assertRaisesRegex(ValueError, "up axis"):
            self.build(model, (), balance_momentum=True, balance_axes=(True, True, True), floor_stiffness=floor)
        # The floor of the solver and named axes agree where the up axis is left out.
        self.build(model, (), balance_momentum=True, balance_axes=(True, False, False), floor_stiffness=floor)
        vertices, tets = box_mesh((1, 1, 1), 0.05)
        fixed = Pool(vertices, tets, fixed=(0,))
        for built in (fixed.plain, fixed.model):
            with self.assertRaisesRegex(ValueError, "fixed particles"):
                self.build(built, (), balance_momentum=True)
        # Idle rows are not fixed particles, with or without inverse mass.
        self.build(pool.model, (), balance_momentum=True)


class TestBalanceOfPieces(unittest.TestCase):
    """Without self-contact the momentum of every piece is balanced: of every set of rows that tetrahedra connect."""

    WEIGHTS = random_weights(5, direction_gain=50.0)
    # Momentum per mass [m/s] that the rounding of the positions can leave: half an ulp of 0.5 m over the step.
    TOLERANCE = 1.0e-5

    def build(self, model, **options):
        options = dict(dict(dt=DT, iterations=3, mass_damping=DAMPING, self_contact=None), **options)
        return SolverNeuralSoftOptimizer(model, self.WEIGHTS, **options)

    def errors(self, solver, model, state, mass, rows, box, steps):
        """Step and return per step ``|p_out - exp(-c h) p_in - h m g| / m`` [m/s] by axis, shape (steps, 3, 3).

        The momentum ``p`` and the mass ``m`` are those of the first box, of the second box and of both.
        """
        gravity = model.gravity.numpy()[0].astype(np.float64)
        parts = [mass * (box == 0), mass * (box == 1), mass]
        errors = []
        for _ in range(steps):
            before = state.particle_qd.numpy()[rows].astype(np.float64)
            solver.step(state, state, None, None, DT)
            after = state.particle_qd.numpy()[rows].astype(np.float64)
            errors.append(
                [
                    np.abs(part @ after - math.exp(-DAMPING * DT) * (part @ before) - DT * part.sum() * gravity)
                    / part.sum()
                    for part in parts
                ]
            )
        return np.array(errors)

    def test_bodies_that_no_tetrahedron_connects_are_balanced_each_by_itself(self):
        vertices, tets, velocities, floor, box = two_boxes()
        # More vertices per box than one block of the sum, and a last block that is not full.
        self.assertEqual(np.bincount(box).tolist(), [216, 216])
        pool = Pool(vertices, tets, velocities=velocities)
        every = np.arange(len(vertices))
        for name, mode in {"updates applied whole": False, "tetrahedra guarded": True}.items():
            with self.subTest(name):
                options = dict(prevent_inversion=mode, balance_momentum=True)
                plain = self.build(pool.plain, floor_stiffness=floor, **options)
                pooled = self.build(pool.model, floor_stiffness=pool.spread(floor, fill=1.0e9), **options)
                states = pool.states()
                idle = idle_bytes(pool, states[1])
                balanced = self.errors(pooled, pool.model, states[1], pool.mass, pool.rows, box, 6)
                self.errors(plain, pool.plain, states[0], pool.mass, every, box, 6)
                assert_same_rows(self, pool, states[1], states[0], name)
                self.assertEqual(idle_bytes(pool, states[1]), idle)
                self.assertTrue(np.isfinite(host(states[0])[0]).all())
                # Each box by itself, and with them both; the floor pushes along z, which is not balanced.
                self.assertLess(balanced[:, :, :2].max(), self.TOLERANCE)
                self.assertGreater(balanced[:, :2, 2].max(axis=0).min(), 100.0 * self.TOLERANCE)

                # The network alone leaves an impulse along the floor on each box.
                loose = self.build(pool.model, floor_stiffness=pool.spread(floor), prevent_inversion=mode)
                loose_state = pool.states()[1]
                unbalanced = self.errors(loose, pool.model, loose_state, pool.mass, pool.rows, box, 6)
                self.assertGreater(unbalanced[:, :2, :2].max(axis=(0, 2)).min(), 100.0 * self.TOLERANCE)

                # With the gate closed no box is translated: the steps are those of the solver without the balance.
                gated = self.build(pool.model, floor_stiffness=pool.spread(floor), **options)
                gated.balance_gate.fill_(0)
                gated_state = pool.states()[1]
                self.errors(gated, pool.model, gated_state, pool.mass, pool.rows, box, 6)
                for ours, theirs in zip(host(gated_state), host(loose_state), strict=True):
                    self.assertEqual(ours.tobytes(), theirs.tobytes())

    def test_with_self_contact_the_bodies_share_one_translation(self):
        vertices, tets, velocities, floor, box = two_boxes(cells=(3, 3, 3))
        pool = Pool(vertices, tets, velocities=velocities)
        options = dict(floor_stiffness=pool.spread(floor), balance_momentum=True)
        solver = self.build(pool.model, self_contact=SelfContact(), **options)
        state = pool.states()[1]
        start = host(state)[0][pool.rows].astype(np.float64)
        errors = self.errors(solver, pool.model, state, pool.mass, pool.rows, box, 1)
        self.assertEqual(int(solver.contact.detector.vt_count.numpy().sum()), 0)
        # Against the step without the balance every vertex moved by one vector along the floor, up to the
        # rounding of the two sets of positions.
        loose = self.build(pool.model, self_contact=SelfContact(), floor_stiffness=pool.spread(floor))
        loose_state = pool.states()[1]
        loose.step(loose_state, loose_state, None, None, DT)
        moved = host(state)[0][pool.rows].astype(np.float64) - host(loose_state)[0][pool.rows]
        self.assertGreater(np.abs(host(state)[0][pool.rows] - start).max(), 1.0e-4)
        np.testing.assert_array_equal(moved[:, 2], 0.0)
        self.assertGreater(np.abs(moved[0, :2]).max(), 1.0e-6)
        np.testing.assert_allclose(moved[:, :2], np.broadcast_to(moved[0, :2], moved[:, :2].shape), rtol=0, atol=1.0e-7)
        # The boxes are 0.34 m apart and tracked no pair, but pairs could push them: the total is balanced, the
        # momentum of each box is not. The travel radius caps the step scale here, so the network leaves less
        # than without self-contact.
        errors = np.concatenate((errors, self.errors(solver, pool.model, state, pool.mass, pool.rows, box, 5)))
        self.assertLess(errors[:, 2, :2].max(), self.TOLERANCE)
        self.assertGreater(errors[:, :2, :2].max(axis=(0, 2)).min(), 10.0 * self.TOLERANCE)

    def test_a_tetrahedron_of_the_solve_joins_the_bodies_it_connects(self):
        vertices, tets, velocities, floor, box = two_boxes(cells=(3, 3, 3), bridge=True)
        # The last tetrahedron joins the boxes and carries no material. In the ordinary model it is an element of
        # the solve, guarded against inversion: the boxes are one piece. In the pool it is an unused slot.
        pool = Pool(vertices, tets, velocities=velocities, unused=(len(tets) - 1,))
        every = np.arange(len(vertices))
        options = dict(balance_momentum=True, prevent_inversion=True)
        joined = self.build(pool.plain, floor_stiffness=floor, **options)
        apart = self.build(pool.model, floor_stiffness=pool.spread(floor), **options)
        states = pool.states()
        joined_errors = self.errors(joined, pool.plain, states[0], pool.mass, every, box, 6)
        apart_errors = self.errors(apart, pool.model, states[1], pool.mass, pool.rows, box, 6)
        self.assertLess(joined_errors[:, 2, :2].max(), self.TOLERANCE)
        self.assertGreater(joined_errors[:, :2, :2].max(axis=(0, 2)).min(), 100.0 * self.TOLERANCE)
        self.assertLess(apart_errors[:, :, :2].max(), self.TOLERANCE)
        # One translation per step left the joining tetrahedron as the guard left it.
        self.assertGreater(signed_volumes(host(states[0])[0], tets).min(), 0.0)

    @unittest.skipUnless(ON_CUDA, "Steps are recorded in a CUDA graph.")
    def test_a_recorded_graph_balances_the_pieces_as_eager_steps_do(self):
        vertices, tets, velocities, floor, box = two_boxes()
        pool = Pool(vertices, tets, velocities=velocities)
        options = dict(floor_stiffness=pool.spread(floor), balance_momentum=True, prevent_inversion=True)
        recorded, eager = self.build(pool.model, **options), self.build(pool.model, **options)
        states = pool.states()[1], pool.states()[1]
        with wp.ScopedCapture(device=DEVICE) as capture:
            recorded.step(states[0], states[0], None, None, DT)
        errors = self.errors(eager, pool.model, states[1], pool.mass, pool.rows, box, 4)
        self.assertLess(errors[:, :, :2].max(), self.TOLERANCE)
        for _ in range(4):
            wp.capture_launch(capture.graph)
        for ours, theirs in zip(host(states[0]), host(states[1]), strict=True):
            self.assertEqual(ours.tobytes(), theirs.tobytes())


class TestHistoryOfAPreviousSolver(unittest.TestCase):
    WEIGHTS = random_weights(5, direction_gain=20.0, scale_increment=0.1)

    def build(self, model, weights=WEIGHTS, **options):
        options = dict(dict(dt=DT, iterations=3, mass_damping=DAMPING, self_contact=None), **options)
        return SolverNeuralSoftOptimizer(model, weights, **options)

    def test_with_the_history_a_new_solver_continues_as_the_previous_one(self):
        pool, floor = falling_box()
        for name, model in {"ordinary": pool.plain, "pool": pool.model}.items():
            with self.subTest(name):
                stiffness = floor if model is pool.plain else pool.spread(floor)
                options = dict(floor_stiffness=stiffness, balance_momentum=True)
                previous = self.build(model, **options)
                state, twin = model.state(), model.state()
                for _ in range(3):
                    previous.step(state, state, None, None, DT)
                twin.assign(state)
                following, restarted = self.build(model, **options), self.build(model, **options)
                following.reset(twin)
                following.adopt_history(previous)
                restarted_state = model.state()
                restarted_state.assign(state)
                restarted.reset(restarted_state)
                for step in range(3):
                    previous.step(state, state, None, None, DT)
                    following.step(twin, twin, None, None, DT)
                    restarted.step(restarted_state, restarted_state, None, None, DT)
                    for ours, theirs in zip(host(twin), host(state), strict=True):
                        self.assertEqual(ours.tobytes(), theirs.tobytes(), f"step {step}")
                # A reset alone loses the history, the scale and the previous velocities.
                self.assertGreater(np.abs(host(restarted_state)[0] - host(state)[0]).max(), 1.0e-6)

    def test_a_clone_takes_the_history_of_its_source(self):
        vertices, tets = box_mesh((2, 2, 2), 0.05, origin=(0.0, 0.0, 0.2))
        pool = Pool(vertices, tets, velocities=np.random.default_rng(2).normal(scale=0.3, size=vertices.shape))
        previous = self.build(pool.model)
        state = pool.states()[1]
        for _ in range(3):
            previous.step(state, state, None, None, DT)

        # After a cut: the idle row `target` is a clone of the mesh particle `source`, and one more idle row
        # became active without a source.
        source, target, orphan = int(pool.rows[4]), int(pool.idle[5]), int(pool.idle[6])
        cut = Pool(vertices, tets)
        flags, mass = cut.model.particle_flags.numpy(), cut.model.particle_mass.numpy()
        flags[[target, orphan]] = int(newton.ParticleFlags.ACTIVE)
        mass[[target, orphan]] = 0.01
        cut.model.particle_flags.assign(flags)
        cut.model.particle_mass.assign(mass)
        cut.model.particle_inv_mass.assign(np.where(flags != 0, 1.0 / np.maximum(mass, 1.0e-30), 0.0))
        values = [array.numpy() for array in (state.particle_q, state.particle_qd)]
        for array, held in zip((state.particle_q, state.particle_qd), values, strict=True):
            held[target] = held[source]
            held[orphan] = (0.25, 0.5, 0.75)
            array.assign(held)
        following = self.build(cut.model)
        following.reset(state)
        following.adopt_history(previous, np.array([[target, source]]))

        rows = following.potential.active_particles.numpy()
        before = {int(particle): row for row, particle in enumerate(previous.potential.active_particles.numpy())}
        np.testing.assert_array_equal(following._log_scale.numpy(), previous._log_scale.numpy())
        self.assertFalse(np.array_equal(previous._log_scale.numpy(), np.full(3, INITIAL_LOG_SCALE, np.float32)))
        for name in ("_last_gradient", "_last_update", "_previous_qd"):
            ours, theirs = getattr(following, name).numpy(), getattr(previous, name).numpy()
            self.assertGreater(np.abs(theirs).max(), 0.0)
            for row, particle in enumerate(rows):
                particle = int(particle)
                if particle == orphan:
                    # What reset gave: no history, and the velocity of the state as the previous one.
                    expected = np.float32([0.25, 0.5, 0.75]) if name == "_previous_qd" else np.zeros(3, np.float32)
                else:
                    expected = theirs[before[source if particle == target else particle]]
                np.testing.assert_array_equal(ours[row], expected, f"{name}, particle {particle}")

        with self.assertRaisesRegex(ValueError, "did not solve"):
            following.adopt_history(previous, np.array([[source, target]]))
        with self.assertRaisesRegex(ValueError, "integer pairs"):
            following.adopt_history(previous, np.array([[target, source, 0]]))
        with self.assertRaisesRegex(ValueError, "integer pairs"):
            following.adopt_history(previous, np.array([[target, cut.model.particle_count]]))
        with self.assertRaisesRegex(ValueError, "same particles"):
            following.adopt_history(self.build(pool.plain))
        with self.assertRaisesRegex(ValueError, "SolverNeuralSoftOptimizer"):
            following.adopt_history(previous.potential)
        # A copy has one source, and it is a row of the new solver: an idle row is no copy.
        with self.assertRaisesRegex(ValueError, "named once"):
            following.adopt_history(previous, np.array([[target, source], [target, int(pool.rows[5])]]))
        with self.assertRaisesRegex(ValueError, "this solver solves"):
            following.adopt_history(previous, np.array([[int(pool.idle[7]), source]]))
        # The gradients and the velocities of the history are those of one step size.
        with self.assertRaisesRegex(ValueError, "step size"):
            following.adopt_history(self.build(pool.model, dt=2.0 * DT))

        # None and an empty sequence name no copy: the row of the copy keeps what reset gave it.
        row = int(np.flatnonzero(rows == target)[0])
        self.assertGreater(np.abs(following._last_update.numpy()[row]).max(), 0.0)
        for no_clones in (None, [], (), np.zeros((0, 2), dtype=np.int64)):
            following.reset(state)
            following.adopt_history(previous, no_clones)
            np.testing.assert_array_equal(following._last_update.numpy()[row], 0.0)
            np.testing.assert_array_equal(following._log_scale.numpy(), previous._log_scale.numpy())

    def test_a_node_copy_that_the_cut_gave_to_other_material_takes_the_history_of_its_source(self):
        # The cutter gives a node copy whose material an edit removed to other material of the same edit: such
        # a clone is a particle that the previous solver solved. It takes the row of its source like a copy
        # that was idle before, and every other particle keeps its own row.
        vertices, tets = box_mesh((2, 2, 2), 0.05, origin=(0.0, 0.0, 0.2))
        pool = Pool(vertices, tets, velocities=np.random.default_rng(3).normal(scale=0.3, size=vertices.shape))
        previous = self.build(pool.model)
        state = pool.states()[1]
        for _ in range(3):
            previous.step(state, state, None, None, DT)
        reused, source, fresh = int(pool.rows[3]), int(pool.rows[4]), int(pool.idle[5])
        cut = Pool(vertices, tets)
        flags, mass = cut.model.particle_flags.numpy(), cut.model.particle_mass.numpy()
        flags[fresh] = int(newton.ParticleFlags.ACTIVE)
        mass[fresh] = 0.01
        cut.model.particle_flags.assign(flags)
        cut.model.particle_mass.assign(mass)
        cut.model.particle_inv_mass.assign(np.where(flags != 0, 1.0 / np.maximum(mass, 1.0e-30), 0.0))
        following = self.build(cut.model)
        following.reset(state)
        following.adopt_history(previous, np.array([[reused, source], [fresh, int(pool.rows[6])]]))

        rows = following.potential.active_particles.numpy()
        before = {int(particle): row for row, particle in enumerate(previous.potential.active_particles.numpy())}
        taken = {reused: source, fresh: int(pool.rows[6])}
        for name in ("_last_gradient", "_last_update", "_previous_qd"):
            ours, theirs = getattr(following, name).numpy(), getattr(previous, name).numpy()
            self.assertGreater(np.abs(theirs).max(), 0.0)
            # The rows of the copy and of its source differ in the previous solver, so the test tells them apart.
            self.assertFalse(np.array_equal(theirs[before[reused]], theirs[before[source]]), name)
            for row, particle in enumerate(rows):
                particle = int(particle)
                expected = theirs[before[taken.get(particle, particle)]]
                np.testing.assert_array_equal(ours[row], expected, f"{name}, particle {particle}")

        # A source is a particle that the previous solver solved, and no clone of the same cut.
        with self.assertRaisesRegex(ValueError, "did not solve"):
            following.adopt_history(previous, np.array([[reused, fresh]]))
        with self.assertRaisesRegex(ValueError, "not named as a target"):
            following.adopt_history(previous, np.array([[reused, source], [source, int(pool.rows[6])]]))
        with self.assertRaisesRegex(ValueError, "not named as a target"):
            following.adopt_history(previous, np.array([[reused, reused]]))

    def test_the_adopted_step_scale_is_lowered_to_the_cap_of_the_new_solver(self):
        vertices, tets = box_mesh((2, 2, 2), 0.05, origin=(0.0, 0.0, 0.2))
        pool = Pool(vertices, tets)
        # The scale head adds 0.9 to the logarithm of the scale in every iteration: twelve iterations take it
        # from -9.2 to the cap of a solver without self-contact, the logarithm of the diagonal of the box.
        weights = random_weights(5, scale_increment=0.9)
        previous = self.build(pool.model, weights)
        state = pool.states()[1]
        for _ in range(4):
            previous.step(state, state, None, None, DT)
        scale = previous._log_scale.numpy()
        np.testing.assert_array_equal(scale, np.full(3, previous._max_log_scale, dtype=np.float32))

        # With self-contact the cap is the logarithm of the travel radius, far below.
        guarded = self.build(pool.model, weights, self_contact=SelfContact())
        self.assertLess(guarded._max_log_scale, scale.min() - 1.0)
        guarded.reset(state)
        guarded.adopt_history(previous)
        np.testing.assert_array_equal(guarded._log_scale.numpy(), np.full(3, guarded._max_log_scale, dtype=np.float32))
        # A solver with the cap of the previous one takes the scale as it is.
        same = self.build(pool.model, weights)
        same.reset(state)
        same.adopt_history(previous)
        np.testing.assert_array_equal(same._log_scale.numpy(), scale)


if __name__ == "__main__":
    unittest.main()
