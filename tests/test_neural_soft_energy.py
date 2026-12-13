# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""The incremental potential and its gradient agree with a double-precision reference, SolverFEM and PlaneContact."""

import math
import os
import unittest
from itertools import permutations, product

import newton
import numpy as np
import warp as wp

from newton_solver_fem import PlaneContact, SolverFEM, boundary_faces
from newton_solver_fem._src.solvers.neural_soft_optimizer.energy import IncrementalPotential, area_lumped_stiffness

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")
EPS = float(np.finfo(np.float32).eps)
DT = 1.0 / 240.0


def box_mesh(cells, spacing, origin=(0.0, 0.0, 0.0)):
    """Return vertices [m], shape (V, 3), exact in single precision, and positive tetrahedra, shape (T, 4).

    Every cube is split into the six tetrahedra that walk from its low corner
    to its high corner along one ordering of the axes, which conforms between cubes.
    """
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
            # An odd ordering of the axes walks a mirrored path.
            if order in ((0, 2, 1), (1, 0, 2), (2, 1, 0)):
                path[2], path[3] = path[3], path[2]
            tets.append(path)
    tets = np.array(tets, dtype=np.int32)
    assert np.all(np.linalg.det(vertices[tets[:, 1:]] - vertices[tets[:, :1]]) > 0.0)
    return vertices, tets


def build_model(vertices, tets, materials, *, density=200.0, up_axis=newton.Axis.Z, massless=(), inactive=()):
    """Build a stock tetrahedral model with lumped masses [kg] from ``density`` [kg/m^3]."""
    volume = np.linalg.det(vertices[tets[:, 1:]] - vertices[tets[:, :1]]) / 6.0
    mass = np.zeros(len(vertices))
    np.add.at(mass, tets.reshape(-1), np.repeat(density * volume / 4.0, 4))
    builder = newton.ModelBuilder(up_axis=up_axis)
    for index, point in enumerate(vertices):
        builder.add_particle(
            pos=tuple(map(float, point)),
            vel=(0.0, 0.0, 0.0),
            mass=0.0 if index in massless else float(mass[index]),
            radius=0.0,
            flags=0 if index in inactive else int(newton.ParticleFlags.ACTIVE),
        )
    for tet, (mu, lam, damping) in zip(tets, materials, strict=True):
        builder.add_tetrahedron(*map(int, tet), k_mu=float(mu), k_lambda=float(lam), k_damp=float(damping))
    return builder.finalize(device=DEVICE)


def uniform_materials(count, mu=9615.0, lam=14423.0):
    return np.tile([mu, lam, 0.0], (count, 1))


def deformed(vertices, amplitude, seed):
    """Return single-precision positions [m] after a random affine map and nodal noise of relative size ``amplitude``."""
    rng = np.random.default_rng(seed)
    centre = vertices.mean(axis=0)
    spacing = np.abs(np.diff(np.unique(vertices[:, 0]))).min()
    stretch = np.eye(3) + amplitude * rng.uniform(-1.0, 1.0, (3, 3))
    noise = 0.3 * amplitude * spacing * rng.uniform(-1.0, 1.0, vertices.shape)
    return ((vertices - centre) @ stretch.T + centre + noise).astype(np.float32)


def elastic_energy(x, tets, poses, materials):
    """Elastic energy [J] in double precision, written term by term as in the class docstring."""
    mu, lam = materials[:, 0], materials[:, 1]
    used = (mu != 0.0) | (lam != 0.0)
    mu, lam, tets, poses = mu[used], lam[used], tets[used], poses[used]
    F = np.swapaxes(x[tets[:, 1:]] - x[tets[:, :1]], 1, 2) @ poses
    invariant = np.sum(F * F, axis=(1, 2))
    J = np.linalg.det(F)
    alpha = 1.0 + 0.75 * mu / lam
    rest = 0.5 * mu * np.log(4.0) - 0.5 * lam * (1.0 - alpha) ** 2
    density = 0.5 * mu * (invariant - 3.0) - 0.5 * mu * np.log(invariant + 1.0) + 0.5 * lam * (J - alpha) ** 2 + rest
    return float(np.sum(density / (6.0 * np.linalg.det(poses))))


class Reference:
    """Double-precision G(X) [J] from the single-precision inputs that the model and the potential store."""

    def __init__(self, model, potential, *, floor_stiffness=None, floor_axis=2, floor_height=0.0):
        count = model.particle_count
        self.mass = model.particle_mass.numpy().astype(np.float64)
        self.start = potential.start.numpy().astype(np.float64)
        self.displacement = potential.inertial_displacement.numpy().astype(np.float64)
        self.tets = model.tet_indices.numpy().reshape(-1, 4)
        self.poses = model.tet_poses.numpy().astype(np.float64)
        self.materials = model.tet_materials.numpy().astype(np.float64)
        self.floor_stiffness = np.zeros(count) if floor_stiffness is None else np.asarray(floor_stiffness, np.float64)
        # Kernels receive the height as a single-precision scalar.
        self.floor_axis, self.floor_height = floor_axis, float(np.float32(floor_height))

    def energy(self, x):
        offset = x - self.start - self.displacement
        inertia = 0.5 * np.sum(self.mass[:, None] * offset * offset) / DT**2
        gap = np.minimum(x[:, self.floor_axis] - self.floor_height, 0.0)
        floor = 0.5 * np.sum(self.floor_stiffness * gap * gap)
        return inertia + elastic_energy(x, self.tets, self.poses, self.materials) + floor

    def gradient(self, x, step=1.0e-6):
        """Central differences [N]; the step [m] is small against the edges and large against rounding."""
        gradient = np.zeros_like(x)
        for index in np.ndindex(*x.shape):
            shifted = x.copy()
            shifted[index] += step
            plus = self.energy(shifted)
            shifted[index] -= 2.0 * step
            gradient[index] = (plus - self.energy(shifted)) / (2.0 * step)
        return gradient


def vec3_array(values):
    return wp.array(np.asarray(values, dtype=np.float32), dtype=wp.vec3, device=DEVICE)


def evaluate(potential, x):
    """Return (G(x) [J], dG/dX [N]) of the kernels at single-precision positions ``x``."""
    positions = vec3_array(x)
    energy = wp.zeros(1, dtype=wp.float64, device=DEVICE)
    gradient = wp.zeros(potential.particle_count, dtype=wp.vec3, device=DEVICE)
    potential.energy(positions, energy)
    potential.gradient(positions, gradient)
    return float(energy.numpy()[0]), gradient.numpy()


def begin(potential, q, qd=None):
    velocities = np.zeros_like(q) if qd is None else qd
    potential.begin_step(vec3_array(q), vec3_array(velocities))


class TestNeuralSoftEnergy(unittest.TestCase):
    def assert_matches_reference(self, potential, reference, x, free=None):
        """Compare energy and gradient with the reference at positions ``x``, the gradient on the ``free`` rows."""
        energy, gradient = evaluate(potential, x)
        self.assertTrue(np.isfinite(energy) and np.isfinite(gradient).all())
        x64 = x.astype(np.float64)
        expected_energy, expected_gradient = reference.energy(x64), reference.gradient(x64)
        rows = slice(None) if free is None else free
        gradient_error = np.abs(gradient - expected_gradient)[rows].max() / np.abs(expected_gradient[rows]).max()
        energy_error = abs(energy - expected_energy) / abs(expected_energy)
        # The energy kernel works in double precision, so what remains is the
        # single-precision rounding of the nodal weights m/h^2, at most 6e-8;
        # 8e-9 was measured.
        self.assertLess(energy_error, 1.0e-7)
        # The gradient kernel differences positions of size 0.5 m over edges of
        # 0.05 m in single precision: strains carry at most eps 0.5 / 0.05 = 1e-6
        # of noise against the 1e-1 that drives the gradient. The tolerance is
        # that worst case; 2e-7 was measured.
        self.assertLess(gradient_error, 1.0e-5)

    def test_gradient_and_energy_match_a_double_precision_reference_of_the_potential(self):
        vertices, tets = box_mesh((2, 2, 2), 0.05, origin=(0.3, -0.2, 0.0))
        rng = np.random.default_rng(1)
        # Nonzero damping must not enter the potential; one element has no material at all.
        materials = rng.uniform((3.0e3, 5.0e3, 0.0), (3.0e4, 6.0e4, 2.0), (len(tets), 3))
        materials[5, :2] = 0.0
        for up_axis in (newton.Axis.Z, newton.Axis.Y):
            with self.subTest(up_axis=up_axis.name):
                axis = int(up_axis)
                # The box lies on the plane of its first two axes; turn it so that it stands on the floor.
                points = vertices if axis == 2 else vertices[:, [0, 2, 1]]
                elements = tets if axis == 2 else tets[:, [0, 2, 1, 3]]
                model = build_model(points, elements, materials, density=1000.0, up_axis=up_axis)
                stiffness = area_lumped_stiffness(points, boundary_faces(elements)[0], 4.0e5)
                potential = IncrementalPotential(
                    model, DT, mass_damping=3.0, floor_stiffness=stiffness, floor_height=0.02
                )
                q = deformed(points, 0.1, seed=2)
                begin(potential, q, rng.uniform(-0.5, 0.5, q.shape).astype(np.float32))
                reference = Reference(
                    model, potential, floor_stiffness=stiffness.astype(np.float32), floor_axis=axis, floor_height=0.02
                )
                x = deformed(points, 0.15, seed=3)
                self.assertGreater(np.count_nonzero((x[:, axis] < 0.02) & (stiffness > 0.0)), 3)
                self.assert_matches_reference(potential, reference, x)
                # Every term must matter for the comparison above to test it.
                x64 = x.astype(np.float64)
                elastic = elastic_energy(x64, reference.tets, reference.poses, reference.materials)
                bare = Reference(model, potential)
                floor = reference.energy(x64) - bare.energy(x64)
                inertia = bare.energy(x64) - elastic
                self.assertGreater(min(elastic, floor, inertia), 0.1 * reference.energy(x64))

    def test_elastic_gradient_is_the_negative_tetrahedron_force_of_solver_fem(self):
        vertices, tets = box_mesh((2, 2, 2), 0.05, origin=(0.3, -0.2, 0.1))
        model = build_model(vertices, tets, uniform_materials(len(tets)))
        model.set_gravity((0.0, 0.0, 0.0))
        x = deformed(vertices, 0.15, seed=4)
        poses = model.tet_poses.numpy().astype(np.float64)
        F = np.swapaxes(x[tets[:, 1:]].astype(np.float64) - x[tets[:, :1]], 1, 2) @ poses
        stretches = np.linalg.svd(F, compute_uv=False)
        self.assertTrue(stretches.min() > 0.5 and stretches.max() < 2.0 and np.linalg.det(F).min() > 0.5)
        # Without gravity and velocity the inertia term vanishes at the start positions.
        potential = IncrementalPotential(model, DT)
        begin(potential, x)
        _, gradient = evaluate(potential, x)
        state = model.state()
        state.particle_q.assign(x)
        scale = np.abs(gradient).max()
        self.assertGreater(scale, 1.0)
        # SolverFEM.eval_tetrahedral_forces launches the solver's own element
        # kernel on a state and returns -dE/dx [N]. With zero material damping
        # and zero velocity its viscous terms vanish, and the deformation was
        # checked above to lie inside its stretch bounds and above its volume
        # floor. With negative bounds the clamp is skipped and both kernels
        # difference the same single-precision positions: 5e-7 of the largest
        # gradient was measured, 1e-5 is the worst case given in
        # assert_matches_reference. With its default bounds the solver rebuilds F
        # from wp.svd3 even when no stretch is clamped, which costs it 2.3e-4
        # against the double-precision reference.
        for bounds, tolerance in (((-1.0, -1.0), 1.0e-5), ((0.05, 20.0), 1.0e-3)):
            with self.subTest(stretch_bounds=bounds):
                solver = SolverFEM(
                    model,
                    dt=DT,
                    solver_type="cg",
                    preconditioner_type="block_diag",
                    self_contact_ke=0.0,
                    min_stretch=bounds[0],
                    max_stretch=bounds[1],
                )
                force = solver.eval_tetrahedral_forces(model, None, state).numpy()
                self.assertLess(np.abs(gradient + force).max(), tolerance * scale)

    def test_rest_and_rigid_motion_carry_no_elastic_energy_and_only_rounding_noise_in_the_gradient(self):
        spacing = 0.05
        vertices, tets = box_mesh((3, 3, 3), spacing, origin=(0.2, 0.1, 0.3))
        mu, lam = 9615.0, 14423.0
        model = build_model(vertices, tets, uniform_materials(len(tets), mu, lam))
        model.set_gravity((0.0, 0.0, 0.0))
        potential = IncrementalPotential(model, DT)
        axis = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
        skew = np.cross(np.eye(3), axis)
        rotation = np.eye(3) + np.sin(0.7) * skew + (1.0 - np.cos(0.7)) * skew @ skew
        moved = (vertices @ rotation.T + [0.3, -0.2, 0.5]).astype(np.float32)
        stretched = (vertices * [1.0, 1.0, 1.01]).astype(np.float32)
        volume_stiffness = (mu + lam) * (3 * spacing) ** 3
        results = {}
        for name, x in (("rest", vertices.astype(np.float32)), ("moved", moved), ("stretched", stretched)):
            begin(potential, x)
            energy, gradient = evaluate(potential, x)
            reach = np.abs(x).max()
            # Rounding a position of size |x| perturbs the strain of an edge L by
            # eps |x| / L. Up to 24 elements meet at a node, each passing a stress
            # error of (mu + lam) times that strain through a face of area L^2 / 2,
            # which gives 12 eps (mu + lam) |x| L; the factor 4 is the margin.
            # Measured after the rigid motion: 2e-4 N against a bound of 7e-3 N.
            gradient_bound = 48.0 * EPS * (mu + lam) * reach * spacing
            # The energy is second order in the same strain noise.
            energy_bound = volume_stiffness * (8.0 * EPS * reach / spacing) ** 2
            results[name] = (energy, np.abs(gradient).max(), gradient_bound, energy_bound)
        for name in ("rest", "moved"):
            energy, gradient, gradient_bound, energy_bound = results[name]
            self.assertLess(abs(energy), energy_bound)
            self.assertLess(gradient, gradient_bound)
        # A stretch of one percent is far outside both bounds, so they would catch a density that is not objective.
        energy, gradient, gradient_bound, energy_bound = results["stretched"]
        self.assertGreater(energy, 1.0e4 * energy_bound)
        self.assertGreater(gradient, 20.0 * gradient_bound)

    def test_inverted_and_collapsed_tetrahedra_give_finite_energy_and_gradient(self):
        vertices, tets = box_mesh((2, 1, 1), 0.05, origin=(0.1, 0.1, 0.1))
        model = build_model(vertices, tets, uniform_materials(len(tets)))
        potential = IncrementalPotential(model, DT)
        rest = vertices.astype(np.float32)
        begin(potential, rest)
        reference = Reference(model, potential)
        mirrored = rest.copy()
        mirrored[:, 0] = 2.0 * rest[:, 0].mean() - rest[:, 0]
        flat = rest.copy()
        flat[:, 2] = rest[:, 2].min()
        point = np.tile(rest.mean(axis=0), (len(rest), 1))
        pinched = rest.copy()
        pinched[tets[0, 1]] = rest[tets[0, 0]]
        for name, x in (("mirrored", mirrored), ("flat", flat), ("point", point), ("pinched", pinched)):
            with self.subTest(state=name):
                edges = x[tets[:, 1:]].astype(np.float64) - x[tets[:, :1]]
                self.assertLessEqual(np.linalg.det(edges).min(), 1.0e-12)
                # The reference has no clamp either: agreement shows that the
                # kernels follow the smooth density through inversion.
                self.assert_matches_reference(potential, reference, x)

    def test_inertia_gradient_vanishes_at_the_damped_inertial_position_under_gravity(self):
        rng = np.random.default_rng(5)
        count, damping = 40, 4.0
        builder = newton.ModelBuilder()
        masses = rng.uniform(0.01, 0.1, count)
        q = rng.uniform(-1.0, 1.0, (count, 3)).astype(np.float32)
        qd = rng.uniform(-1.0, 1.0, (count, 3)).astype(np.float32)
        for point, mass in zip(q, masses, strict=True):
            builder.add_particle(pos=tuple(map(float, point)), vel=(0.0, 0.0, 0.0), mass=float(mass), radius=0.0)
        model = builder.finalize(device=DEVICE)
        potential = IncrementalPotential(model, DT, mass_damping=damping)
        begin(potential, q, qd)
        gravity = model.gravity.numpy()[0].astype(np.float64)
        self.assertAlmostEqual(gravity[2], -9.81, places=5)
        expected = DT * np.exp(-damping * DT) * qd.astype(np.float64) + DT**2 * gravity
        displacement = potential.inertial_displacement.numpy()
        # Two rounded products of at most h times 1 m/s and their rounded sum.
        # The damping factor changes the displacement by 1.6 percent and
        # gravity by 4 percent of that size, far above this tolerance.
        rounding = 2.0 * EPS * DT
        np.testing.assert_allclose(displacement, expected, rtol=0.0, atol=rounding)
        np.testing.assert_array_equal(potential.start.numpy(), q)
        weight = model.particle_mass.numpy().astype(np.float64)[:, None] / DT**2
        target = q + displacement
        energy, gradient = evaluate(potential, target)
        # Rounding the sum x + d loses at most half a spacing of the largest
        # coordinate in each component; the bounds allow a whole one.
        reach = float(np.abs(target).max())
        self.assertTrue(np.all(np.abs(gradient) <= weight * EPS * reach))
        self.assertLess(energy, 0.5 * np.sum(weight) * 3.0 * (EPS * reach) ** 2)
        # At the start positions the gradient is the rounded product -m/h^2 d.
        energy, gradient = evaluate(potential, q)
        self.assertTrue(np.all(np.linalg.norm(gradient, axis=1) > 100.0 * weight[:, 0] * EPS * reach))
        np.testing.assert_allclose(gradient, -weight * expected, rtol=2.0 * EPS, atol=weight.max() * rounding)
        self.assertAlmostEqual(energy / (0.5 * np.sum(weight * expected**2)), 1.0, delta=1.0e-6)

    def test_gravity_is_read_from_the_model_at_every_step_and_per_world(self):
        rng = np.random.default_rng(14)
        damping = 3.0
        builder = newton.ModelBuilder()
        # One particle of no world, then a world of three: the model holds the gravity of that world and a global one.
        builder.add_particle(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=0.02, radius=0.0)
        builder.begin_world()
        for height in (1.0, 2.0, 3.0):
            builder.add_particle(pos=(0.0, 0.0, height), vel=(0.0, 0.0, 0.0), mass=0.02, radius=0.0)
        builder.end_world()
        model = builder.finalize(device=DEVICE)
        self.assertEqual((model.world_count, model.gravity.shape), (1, (2,)))
        np.testing.assert_array_equal(model.particle_world.numpy(), [-1, 0, 0, 0])
        # The row of model.gravity each particle reads: the last one for the particle of no world.
        row = np.array([1, 0, 0, 0])
        potential = IncrementalPotential(model, DT, mass_damping=damping)
        q = rng.uniform(-1.0, 1.0, (4, 3)).astype(np.float32)
        qd = rng.uniform(-1.0, 1.0, (4, 3)).astype(np.float32)
        # Both sets are written after construction: a copy made there would keep the builder's -9.81 in both rows.
        for gravity in ([[0.0, 0.0, -9.81], [0.0, 0.0, -1.0]], [[1.0, -2.0, 3.0], [-4.0, 5.0, -6.0]]):
            with self.subTest(gravity=gravity):
                model.set_gravity(np.array(gravity))
                begin(potential, q, qd)
                expected = DT * np.exp(-damping * DT) * qd.astype(np.float64) + DT**2 * np.array(gravity)[row]
                # Rounded factors, products and sum of at most 1.04 h times 1 m/s: 2 eps h at worst, half the
                # bound. The other row, or the builder's values, would move a displacement by h^2 times 5 m/s^2
                # or more, 4e4 times the bound.
                np.testing.assert_allclose(
                    potential.inertial_displacement.numpy(), expected, rtol=0.0, atol=4.0 * EPS * DT
                )

    def test_a_row_of_a_pool_reads_the_gravity_of_the_world_of_its_particle(self):
        builder = newton.ModelBuilder()
        corners = np.array([(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, 0.0, 0.1)])

        def add_tetrahedron(offset):
            first = builder.particle_count
            for point in corners + offset:
                builder.add_particle(pos=tuple(map(float, point)), vel=(0.0, 0.0, 0.0), mass=0.01, radius=0.0)
            builder.add_tetrahedron(first, first + 1, first + 2, first + 3, k_mu=1.0e4, k_lambda=1.0e4, k_damp=0.0)

        # Particles of no world: two idle rows, then a tetrahedron. A world: one idle row, then a tetrahedron.
        # So the rows of the potential are not the particles, and the world changes within the rows.
        for _ in range(2):
            builder.add_particle(pos=(9.0, 9.0, 9.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.0, flags=0)
        add_tetrahedron(np.array((0.0, 0.0, 1.0)))
        builder.begin_world()
        builder.add_particle(pos=(9.0, 9.0, 9.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.0, flags=0)
        add_tetrahedron(np.array((1.0, 0.0, 1.0)))
        builder.end_world()
        model = builder.finalize(device=DEVICE)
        model.set_gravity((0.0, 0.0, -9.81))
        model.set_gravity((0.0, -3.0, 0.0), world=0)
        potential = IncrementalPotential(model, DT)
        rows = potential.active_particles.numpy()
        np.testing.assert_array_equal(rows, [2, 3, 4, 5, 7, 8, 9, 10])
        world = model.particle_world.numpy()
        np.testing.assert_array_equal(world[rows], [-1, -1, -1, -1, 0, 0, 0, 0])
        # Particle r, which is not the particle of row r, lies in the other world for two rows.
        self.assertEqual(np.count_nonzero(world[: len(rows)] != world[rows]), 2)
        begin(potential, model.particle_q.numpy()[rows])
        expected = DT**2 * model.gravity.numpy().astype(np.float64)[world[rows]]
        self.assertEqual(np.unique(expected, axis=0).shape, (2, 3))
        np.testing.assert_allclose(potential.inertial_displacement.numpy(), expected, rtol=0.0, atol=4.0 * EPS * DT)

    def test_floor_energy_and_gradient_equal_plane_contact(self):
        vertices, tets = box_mesh((3, 3, 3), 0.05, origin=(0.0, 0.0, 0.0))
        triangles = boundary_faces(tets)[0]
        builder = newton.ModelBuilder()
        for point in vertices:
            builder.add_particle(pos=tuple(map(float, point)), vel=(0.0, 0.0, 0.0), mass=0.01, radius=0.0)
        model = builder.finalize(device=DEVICE)
        model.set_gravity((0.0, 0.0, 0.0))
        height, penalty = 0.04, 2.0e7
        contact = PlaneContact(model.particle_q, triangles, height=height, stiffness=penalty)
        stiffness = area_lumped_stiffness(model.particle_q, triangles, penalty)
        self.assertEqual(stiffness.dtype, np.float64)
        np.testing.assert_array_equal(stiffness.astype(np.float32), contact.stiffness.numpy())
        self.assertEqual(np.count_nonzero(stiffness == 0.0), 8)
        # Positions are used as given. Double-precision ones off the single-precision grid give other areas than
        # their rounded copies: rounding coordinates of up to 0.165 m moves an edge of 0.055 m by 2.7e-7 of its
        # length and an area by twice that at most. Measured: all 56 surface nodes differ, by up to 8e-8.
        scaled = vertices * 1.1
        exact = area_lumped_stiffness(scaled, triangles, penalty)
        rounded = area_lumped_stiffness(scaled.astype(np.float32), triangles, penalty)
        self.assertGreater(np.count_nonzero(exact != rounded), 28)
        np.testing.assert_allclose(rounded, exact, rtol=1.0e-6)
        # The six faces of the box, known to the rounding of its single-precision corners.
        area = 6 * 0.15**2
        self.assertAlmostEqual(stiffness.sum(), penalty * area, delta=1.0e-6 * penalty * area)
        potential = IncrementalPotential(model, DT, floor_stiffness=stiffness, floor_height=height)
        x = deformed(vertices, 0.2, seed=6)
        # Without elements, gravity and velocity, only the floor remains at the start positions.
        begin(potential, x)
        energy, gradient = evaluate(potential, x)
        positions = vec3_array(x)
        expected_energy = wp.zeros(1, dtype=wp.float64, device=DEVICE)
        expected_gradient = wp.zeros(len(x), dtype=wp.vec3, device=DEVICE)
        contact.add_energy_gradient(positions, expected_energy, expected_gradient)
        self.assertGreater(np.count_nonzero(expected_gradient.numpy()[:, 2]), 10)
        # The same single-precision products in both kernels.
        np.testing.assert_array_equal(gradient, expected_gradient.numpy())
        # Both sums are in double precision; only the order of the terms differs.
        self.assertAlmostEqual(energy / float(expected_energy.numpy()[0]), 1.0, delta=1.0e-12)

    def test_energy_adds_to_the_sum_of_the_caller_and_repeats(self):
        vertices, tets = box_mesh((2, 2, 2), 0.05, origin=(0.1, 0.1, 0.1))
        model = build_model(vertices, tets, uniform_materials(len(tets)))
        potential = IncrementalPotential(model, DT)
        begin(potential, vertices.astype(np.float32))
        x = vec3_array(deformed(vertices, 0.15, seed=12))
        total = wp.zeros(1, dtype=wp.float64, device=DEVICE)
        potential.energy(x, total)
        value = float(total.numpy()[0])
        self.assertGreater(value, 0.1)
        total.fill_(5.0)
        # Double-precision sums whose order may differ between launches on a CUDA device.
        for calls in (1, 2, 3):
            potential.energy(x, total)
            self.assertAlmostEqual((float(total.numpy()[0]) - 5.0) / (calls * value), 1.0, delta=1.0e-12)

    def test_fixed_rows_have_zero_gradient_and_zero_velocity(self):
        vertices, tets = box_mesh((2, 2, 2), 0.05, origin=(0.1, 0.1, 0.1))
        massless, inactive = (0, 7, 13, 20), ()
        model = build_model(vertices, tets, uniform_materials(len(tets)), massless=massless, inactive=inactive)
        stiffness = area_lumped_stiffness(vertices, boundary_faces(tets)[0], 2.0e6)
        potential = IncrementalPotential(model, DT, mass_damping=2.0, floor_stiffness=stiffness, floor_height=0.12)
        fixed = np.zeros(len(vertices), dtype=bool)
        fixed[list(massless + inactive)] = True
        np.testing.assert_array_equal(potential.fixed.numpy(), fixed.astype(np.int32))
        rng = np.random.default_rng(7)
        q = deformed(vertices, 0.05, seed=8)
        begin(potential, q, rng.uniform(-0.5, 0.5, q.shape).astype(np.float32))
        # Fixed rows keep their start positions too: a solver holds them there.
        np.testing.assert_array_equal(potential.start.numpy(), q)
        displacement = potential.inertial_displacement.numpy()
        np.testing.assert_array_equal(displacement[fixed], 0.0)
        self.assertGreater(np.abs(displacement[~fixed]).min(), 0.0)
        # Fixed rows are moved as well, so their zeros are not an accident of the state.
        x = deformed(vertices, 0.15, seed=9)
        reference = Reference(model, potential, floor_stiffness=stiffness.astype(np.float32), floor_height=0.12)
        self.assertGreater(np.linalg.norm(reference.gradient(x.astype(np.float64))[fixed], axis=1).min(), 1.0e-2)
        self.assert_matches_reference(potential, reference, x, free=~fixed)
        _, gradient = evaluate(potential, x)
        np.testing.assert_array_equal(gradient[fixed], 0.0)
        velocity = vec3_array(np.ones_like(x))
        potential.finish_step(vec3_array(x), velocity)
        velocity = velocity.numpy()
        np.testing.assert_array_equal(velocity[fixed], 0.0)
        # One rounded difference times the rounded 1/h.
        np.testing.assert_allclose(velocity[~fixed], (x - q)[~fixed].astype(np.float64) / DT, rtol=4.0 * EPS)

    def test_invalid_step_material_and_floor_inputs_are_rejected(self):
        vertices, tets = box_mesh((1, 1, 1), 0.05)
        model = build_model(vertices, tets, uniform_materials(len(tets)))
        triangles = boundary_faces(tets)[0]
        for dt in (0.0, -DT, float("inf"), float("nan")):
            with self.subTest(dt=dt), self.assertRaisesRegex(ValueError, "step size"):
                IncrementalPotential(model, dt)
        for damping in (-1.0, float("inf"), float("nan")):
            with self.subTest(mass_damping=damping), self.assertRaisesRegex(ValueError, "mass damping"):
                IncrementalPotential(model, DT, mass_damping=damping)
        for height in (float("inf"), float("nan")):
            with self.subTest(floor_height=height), self.assertRaisesRegex(ValueError, "floor height"):
                IncrementalPotential(model, DT, floor_height=height)
        not_a_number = np.ones(len(vertices))
        not_a_number[3] = np.nan
        for stiffness in (np.ones(3), np.ones((len(vertices), 1)), -np.ones(len(vertices)), not_a_number):
            with self.subTest(floor_stiffness=stiffness), self.assertRaisesRegex(ValueError, "one value per particle"):
                IncrementalPotential(model, DT, floor_stiffness=stiffness)
        # One element with a wrong material; the other elements keep valid ones.
        for column, value, message in ((1, 0.0, "lambda > 0"), (0, -1.0, "mu >= 0"), (0, np.inf, "finite mu")):
            materials = uniform_materials(len(tets))
            materials[2, column] = value
            with self.subTest(column=column, value=value), self.assertRaisesRegex(ValueError, message):
                IncrementalPotential(build_model(vertices, tets, materials), DT)
        for stiffness in (-1.0, float("inf"), float("nan")):
            with self.subTest(stiffness=stiffness), self.assertRaisesRegex(ValueError, "nonnegative"):
                area_lumped_stiffness(vertices, triangles, stiffness)
        with self.assertRaisesRegex(ValueError, "distinct"):
            area_lumped_stiffness(vertices, np.concatenate((triangles, triangles[:1, ::-1])), 1.0)
        # Vertices 0, 1 and 0 span no area.
        with self.assertRaisesRegex(ValueError, "nondegenerate"):
            area_lumped_stiffness(vertices, [[0, 1, 0]], 1.0)
        for faces in ([[0, 1, len(vertices)]], [[0, 1, -1]], [[0.0, 1.0, 2.0]], [[0, 1, 2, 3]], [0, 1, 2]):
            with self.subTest(faces=faces), self.assertRaisesRegex(ValueError, "inside the mesh"):
                area_lumped_stiffness(vertices, faces, 1.0)
        infinite = vertices.copy()
        infinite[1, 2] = np.inf
        for positions in (vertices[:, :2], vertices.reshape(-1), infinite):
            with self.subTest(shape=positions.shape), self.assertRaisesRegex(ValueError, r"shape \(N, 3\)"):
                area_lumped_stiffness(positions, triangles, 1.0)

    def test_models_the_potential_cannot_represent_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "model with particles"):
            IncrementalPotential(newton.ModelBuilder().finalize(device=DEVICE), DT)
        builder = newton.ModelBuilder()
        for height in (0.0, 1.0):
            builder.begin_world()
            builder.add_particle(pos=(0.0, 0.0, height), vel=(0.0, 0.0, 0.0), mass=0.01, radius=0.0)
            builder.end_world()
        with self.assertRaisesRegex(ValueError, "single world"):
            IncrementalPotential(builder.finalize(device=DEVICE), DT)
        # The stock builder gives every free particle a positive mass and drops an inverted element, so these
        # two states come from arrays of the model that were written afterwards.
        vertices, tets = box_mesh((1, 1, 1), 0.05)
        for mass in (0.0, -1.0, np.nan):
            model = build_model(vertices, tets, uniform_materials(len(tets)))
            masses = model.particle_mass.numpy()
            masses[3] = mass
            model.particle_mass.assign(masses)
            with self.subTest(mass=mass), self.assertRaisesRegex(ValueError, "finite positive mass"):
                IncrementalPotential(model, DT)
        for factor in (-1.0, 0.0):
            model = build_model(vertices, tets, uniform_materials(len(tets)))
            poses = model.tet_poses.numpy()
            poses[4] *= factor
            model.tet_poses.assign(poses)
            with self.subTest(factor=factor), self.assertRaisesRegex(ValueError, "positive volume"):
                IncrementalPotential(model, DT)
        # A particle that is held needs no mass.
        model = build_model(vertices, tets, uniform_materials(len(tets)), massless=(3,))
        self.assertEqual(model.particle_mass.numpy()[3], 0.0)
        self.assertEqual(IncrementalPotential(model, DT).fixed.numpy()[3], 1)

    def test_gradient_is_bitwise_repeatable_and_replays_from_a_captured_graph(self):
        if not wp.get_device(DEVICE).is_cuda:
            self.skipTest("Scheduling order and graph capture exist on CUDA devices only.")
        vertices, tets = box_mesh((12, 12, 12), 0.02, origin=(0.0, 0.0, 0.0))
        model = build_model(vertices, tets, uniform_materials(len(tets)))
        stiffness = area_lumped_stiffness(vertices, boundary_faces(tets)[0], 2.0e7)
        potential = IncrementalPotential(model, DT, mass_damping=2.0, floor_stiffness=stiffness, floor_height=0.01)
        count = len(vertices)
        rng = np.random.default_rng(10)
        q, qd, x = (wp.zeros(count, dtype=wp.vec3, device=DEVICE) for _ in range(3))
        gradient, velocity = (wp.zeros(count, dtype=wp.vec3, device=DEVICE) for _ in range(2))
        energy = wp.zeros(1, dtype=wp.float64, device=DEVICE)

        def assign(seed):
            q.assign(deformed(vertices, 0.05, seed=seed))
            qd.assign(rng.uniform(-0.5, 0.5, (count, 3)).astype(np.float32))
            x.assign(deformed(vertices, 0.1, seed=seed + 1))

        def step():
            potential.begin_step(q, qd)
            potential.gradient(x, gradient)
            potential.energy(x, energy)
            potential.finish_step(x, velocity)

        def clear():
            for values in (gradient, velocity, energy, potential.start, potential.inertial_displacement):
                values.zero_()

        assign(11)
        step()
        with wp.ScopedCapture(device=DEVICE) as capture:
            step()
        # The replay must read the arrays, the gravity of the model among them, not the values they held while
        # recording.
        assign(13)
        gravity = (1.5, -2.5, -7.0)
        model.set_gravity(gravity)
        clear()
        step()
        eager = gradient.numpy(), velocity.numpy(), float(energy.numpy()[0])
        self.assertGreater(np.abs(eager[0]).max(), 1.0)
        # Elements that share a node are spread over many threads: a sum whose
        # order depended on their scheduling would differ between launches.
        for _ in range(8):
            gradient.zero_()
            potential.gradient(x, gradient)
            np.testing.assert_array_equal(gradient.numpy(), eager[0])
        clear()
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(gradient.numpy(), eager[0])
        np.testing.assert_array_equal(velocity.numpy(), eager[1])
        # The energy is an atomic sum in double precision; only its order may differ.
        self.assertAlmostEqual(float(energy.numpy()[0]) / eager[2], 1.0, delta=1.0e-12)
        # The replay wrote the displacement of the new gravity. That of the recorded one differs in every component
        # by h^2 times 1.5 m/s^2 or more, 1e4 times the tolerance.
        expected = DT * math.exp(-2.0 * DT) * qd.numpy().astype(np.float64) + DT**2 * np.array(gravity)
        np.testing.assert_allclose(potential.inertial_displacement.numpy(), expected, rtol=0.0, atol=4.0 * EPS * DT)


if __name__ == "__main__":
    unittest.main()
