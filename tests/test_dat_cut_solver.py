# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""The neural soft optimizer keeps a cut body apart from itself: self-contact on the proxies of its contact surface.

The body is the block of ``dat_cut_fixture`` after one horizontal slice. What is checked of the surface is
checked of the proxy surface, by ``EmbeddedContactSurface.audit``: no edge through a triangle that the filters
leave to the truncation, and no vertex inside the solid that the surface bounds.
"""

import dataclasses
import importlib.util
import math
import types
import unittest
from pathlib import Path

import numpy as np
import warp as wp

import newton_solver_fem
from newton_solver_fem import load_weights
from newton_solver_fem._src.solvers.neural_soft_optimizer.embedded_contact import (
    EmbeddedDivideAndTruncate,
    EmbeddedSelfContactPenalty,
)
from newton_solver_fem._src.solvers.neural_soft_optimizer.surface import ContactSurface

_SPEC = importlib.util.spec_from_file_location("dat_cut_fixture", Path(__file__).with_name("dat_cut_fixture.py"))
fixture = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fixture)

DEVICE = fixture.DEVICE
ON_CUDA = fixture.ON_CUDA
CONTACT_RADIUS = fixture.CONTACT_RADIUS
DT = 1.0 / 120.0
# The weights that the examples step with.
BUNDLED = Path(newton_solver_fem.__file__).parent / "examples/assets/neural_soft_optimizer.npz"
# Radius of the audits: every pair inside the contact radius and a margin.
AUDIT_RADIUS = 1.2 * CONTACT_RADIUS


def sliced_block(**options):
    """Return the test block after a horizontal slice a little above its middle, and the height [m] of the slice.

    ``options`` are those of ``CutBody``; a ``lift`` raises the body and the slice alike.
    """
    points, elements = fixture.block()
    body = fixture.CutBody(points, elements, **options)
    height = 0.5 * (points[:, 2].min() + points[:, 2].max()) + 0.013 * np.ptp(points[:, 2])
    body.cut(fixture.quad(2, height + options.get("lift", 0.0)))
    return body, height


def host(state):
    """Copies of the positions [m] and velocities [m/s] of a state, shape (P, 3) each, in float32."""
    return state.particle_q.numpy().copy(), state.particle_qd.numpy().copy()


def restart(body, start):
    """Put ``body`` back to the state ``start``, positions and velocities as ``host`` returns them."""
    body.state.particle_q.assign(start[0])
    body.state.particle_qd.assign(start[1])


def rows_of(solver):
    """The particle of every row of the solver, shape (R,)."""
    particles = solver.potential.active_particles
    return np.arange(solver.potential.particle_count) if particles is None else particles.numpy()


def row_positions(solver, state):
    """The positions [m] of the rows of the solver at ``state``, a device array of shape (R,)."""
    return wp.array(state.particle_q.numpy()[rows_of(solver)], dtype=wp.vec3, device=DEVICE)


def penalty_gradient(solver, state):
    """The gradient [N] of the self-contact penalty at ``state`` by the rows of the solver, float64 (R, 3)."""
    gradient = wp.zeros(solver.potential.particle_count, dtype=wp.vec3, device=DEVICE)
    solver.contact.add_gradient(row_positions(solver, state), gradient)
    return gradient.numpy().astype(np.float64)


def penalty_energy(solver, state):
    """Energy [J] of the solver's self-contact penalty at ``state`` with the pairs of its last detection."""
    energy = wp.zeros(1, dtype=wp.float64, device=DEVICE)
    solver.contact.add_energy(row_positions(solver, state), energy)
    return float(energy.numpy()[0])


def tracked_pairs(solver):
    detector = solver.contact.detector
    return int(detector.vt_count.numpy().sum()) + int(detector.ee_count.numpy().sum())


def piece_masses(body):
    """The piece of every particle and the physical masses [kg], float64, both of shape (P,)."""
    return body.pieces(), body.model.cut_physical_mass.numpy().astype(np.float64)


class TestConstruction(unittest.TestCase):
    def test_a_cut_body_takes_self_contact_on_its_contact_surface(self):
        body, _ = sliced_block()
        solver = body.solver(fixture.random_weights(1))
        surface = body.contact_surface
        self.assertIs(solver.contact_surface, surface)
        self.assertIsInstance(solver.truncation, EmbeddedDivideAndTruncate)
        self.assertIsInstance(solver.contact, EmbeddedSelfContactPenalty)
        self.assertIs(solver.contact.detector, solver.truncation.detector)
        self.assertIs(solver.contact.detector.surface, surface)
        # The proxies are bound to the rows of their particles, and every row with a proxy is an active particle.
        embedding = solver.contact.embedding
        rows = rows_of(solver)
        np.testing.assert_array_equal(rows, np.flatnonzero(body.active))

        # The embedding lists the nodes of a proxy by descending weight and takes the largest weight as one less
        # the others; as weights per particle it is the surface's to one unit in the last place.
        def bindings(nodes, weights):
            dense = np.zeros((surface.vertex_count, len(body.rest)), dtype=np.float32)
            np.add.at(dense, (np.arange(surface.vertex_count)[:, None], nodes), weights)
            return dense

        np.testing.assert_allclose(
            bindings(rows[embedding.nodes.numpy()], embedding.weights.numpy()),
            bindings(surface.proxy_nodes.numpy(), surface.proxy_weights.numpy()),
            rtol=0.0,
            atol=1.2e-7,
        )
        # The settings reach the pieces.
        settings = fixture.SETTINGS
        self.assertEqual(solver.contact.detector.query_radius, settings.query_radius)
        self.assertEqual(solver.contact.radius, settings.contact_radius)
        self.assertEqual(float(solver.contact.stiffness.numpy()[0]), settings.stiffness)
        self.assertEqual(solver.truncation.gamma, settings.gamma)
        self.assertAlmostEqual(solver.truncation.travel_radius, 0.5 * settings.gamma * settings.query_radius)
        self.assertTrue(solver.truncation.prevent_inversion)
        # Without self-contact there is no contact surface.
        self.assertIsNone(body.solver(fixture.random_weights(1), self_contact=None).contact_surface)

    def test_a_contact_surface_that_does_not_fit_is_refused(self):
        body, _ = sliced_block()
        weights, settings = fixture.random_weights(1), fixture.SETTINGS
        surface = body.surface()
        boundary = ContactSurface(body.elements, body.points, filter_rings=1, rest_exclusion_radius=0.0, device=DEVICE)

        def build(**options):
            return newton_solver_fem.SolverNeuralSoftOptimizer(body.model, weights, dt=DT, **options)

        cases = {
            "cut fragments": dict(self_contact=settings),
            "EmbeddedContactSurface or None": dict(self_contact=settings, contact_surface=boundary),
            "self_contact must not be None": dict(self_contact=None, contact_surface=surface),
            "another contact radius": dict(
                self_contact=dataclasses.replace(settings, contact_radius=0.001), contact_surface=surface
            ),
            "number of filter rings": dict(
                self_contact=dataclasses.replace(settings, filter_rings=3), contact_surface=surface
            ),
            "rest exclusion radius": dict(
                self_contact=dataclasses.replace(settings, rest_exclusion_radius=0.0005), contact_surface=surface
            ),
        }
        for message, options in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                build(**options)
        self.assertIs(build(self_contact=settings, contact_surface=surface).contact_surface, surface)

    def test_a_surface_of_the_body_before_the_cut_is_refused_where_its_particles_are_gone(self):
        # A slice that removes nothing leaves every particle of the uncut body active, so the stale surface of
        # the uncut body has rows; the solver cannot tell that it lacks the cut faces. A surface whose proxies
        # sit on node copies that the model has not activated has no rows and is refused.
        cut, _ = sliced_block()
        surface = cut.surface()
        points, elements = fixture.block()
        whole = fixture.CutBody(points, elements)
        with self.assertRaisesRegex(ValueError, "no row"):
            newton_solver_fem.SolverNeuralSoftOptimizer(
                whole.model, fixture.random_weights(1), dt=DT, self_contact=fixture.SETTINGS, contact_surface=surface
            )


class TestValidity(unittest.TestCase):
    """Runs of ``tests.test_neural_soft_solver.TestValidity`` on the sliced block: these weights and step counts.

    They are no proof for every network, and they are statements about the proxy surface. As on an uncut body,
    the truncation tracks no pair that the filters of the surface exclude, so a network like these can fold the
    surface within the filter rings: a corner of the block is dragged through its own neighbourhood after some
    hundred steps. The audit counts such crossings apart, and a vertex counts as enclosed only while there is
    none, because the winding number of a surface that crosses itself says nothing.
    """

    def torment(self, weights, steps, *, mass_damping, self_contact=fixture.SETTINGS, **options):
        """Step the sliced block without gravity and floor under ``weights``; return what its states were like.

        The mass damping bounds the speed that the common drift of the updates builds up.
        """
        body, _ = sliced_block(gravity=0.0)
        solver = body.solver(
            weights, self_contact=self_contact, floor=False, dt=DT, iterations=4, mass_damping=mass_damping, **options
        )
        surface = body.surface() if self_contact is None else body.contact_surface
        seen = types.SimpleNamespace(
            smallest_volume=np.inf,
            crossings=0,
            enclosed=0,
            unfolded=0,
            tracked=0,
            touching=0,
            detections=0,
            closest=np.inf,
        )
        detected_at = None if solver.contact is None else solver.contact.detector.reference.numpy().copy()
        for step in range(steps):
            solver.step(body.state, body.state, None, None, DT)
            q, qd = host(body.state)
            self.assertTrue(np.isfinite(q).all() and np.isfinite(qd).all(), f"step {step}")
            seen.smallest_volume = min(seen.smallest_volume, body.volumes(q).min())
            audit = surface.audit(body.state.particle_q, radius=AUDIT_RADIUS)
            seen.crossings += audit.crossings
            if audit.neighbour_crossings == 0:
                seen.unfolded += 1
                seen.enclosed += audit.enclosed_vertices
            seen.closest = min(seen.closest, audit.distance)
            if solver.contact is not None:
                seen.tracked += tracked_pairs(solver)
                seen.touching += int(penalty_energy(solver, body.state) > 0.0)
                now = solver.contact.detector.reference.numpy()
                seen.detections += int(not np.array_equal(now, detected_at))
                detected_at = now.copy()
        seen.extent = float(np.abs(host(body.state)[0][body.active]).max())
        if solver.contact is not None:
            self.assertEqual(solver.contact_overflow(), (0, 0))
            self.assertEqual(solver.pair_list_overflow(), 0)
        return seen

    def test_the_proxy_surface_stays_valid_under_a_network_that_ignores_the_gradient(self):
        # A fiftyfold direction head saturates every component of the direction: each node is pushed by the
        # full step scale of 1e-4 m in every iteration, whatever the gradient says.
        seen = self.torment(
            fixture.random_weights(11, direction_gain=50.0, scale_increment=0.0), 300, mass_damping=60.0
        )
        self.assertGreater(seen.smallest_volume, 0.0)
        self.assertEqual((seen.crossings, seen.enclosed), (0, 0))
        # Measured: the surface first folds within its filter rings at step 131.
        self.assertGreater(seen.unfolded, 60)
        # The run did press the lips against each other and moved enough to need new detections.
        self.assertGreater(seen.tracked, 0)
        self.assertGreater(seen.touching, 100)
        self.assertGreater(seen.detections, 10)
        self.assertLess(seen.closest, 0.5 * CONTACT_RADIUS)
        self.assertLess(seen.extent, 2.0)

    def test_the_proxy_surface_stays_valid_under_updates_as_long_as_the_travel_radius(self):
        # The scale grows by 0.3 per iteration until the cap at the travel radius of 4.25 mm.
        seen = self.torment(
            fixture.random_weights(12, direction_gain=50.0, scale_increment=0.3), 120, mass_damping=240.0
        )
        self.assertGreater(seen.smallest_volume, 0.0)
        self.assertEqual((seen.crossings, seen.enclosed), (0, 0))
        self.assertGreater(seen.touching, 50)
        self.assertGreater(seen.detections, 100)

    def test_the_same_network_pushes_the_proxy_surface_through_itself_without_self_contact(self):
        # Guarding the tetrahedra alone keeps the volumes and lets the lips through each other. Measured: the
        # first edge passes through a triangle of the other lip at step 4.
        weights = fixture.random_weights(11, direction_gain=50.0, scale_increment=0.0)
        guarded = self.torment(weights, 40, mass_damping=60.0, self_contact=None, prevent_inversion=True)
        self.assertGreater(guarded.smallest_volume, 0.0)
        self.assertGreater(guarded.crossings, 100)
        self.assertGreater(guarded.enclosed, 0)


class TestRestingPieces(unittest.TestCase):
    """The upper piece of a sliced block rests on the lower one, which rests on the floor."""

    @classmethod
    def setUpClass(cls):
        weights = load_weights(BUNDLED)
        points, elements = fixture.block()
        body = fixture.CutBody(points, elements)
        # The whole block settles on the floor under its weight; the damping of 60 /s ends that within 0.5 s.
        solver = body.solver(weights, self_contact=None, mass_damping=60.0)
        for _ in range(60):
            solver.step(body.state, body.state, None, None, DT)
        height = 0.5 * (points[:, 2].min() + points[:, 2].max()) + 0.013 * np.ptp(points[:, 2])
        clones = body.cut(fixture.quad(2, height))
        previous, solver = solver, body.solver(weights, mass_damping=60.0)
        solver.adopt_history(previous, clones)
        cls.piece, cls.mass = piece_masses(body)
        upper = cls.piece == 0
        cls.start = float(
            cls.mass[upper] @ body.state.particle_q.numpy()[upper, 2].astype(np.float64) / cls.mass[upper].sum()
        )
        cls.heights, cls.speeds, cls.audits = [], [], []
        for _ in range(120):
            solver.step(body.state, body.state, None, None, DT)
            q, qd = host(body.state)
            cls.heights.append(float(cls.mass[upper] @ q[upper, 2].astype(np.float64) / cls.mass[upper].sum()))
            cls.speeds.append(float(cls.mass[upper] @ qd[upper, 2].astype(np.float64) / cls.mass[upper].sum()))
            cls.audits.append(body.contact_surface.audit(body.state.particle_q, radius=AUDIT_RADIUS))
        cls.body, cls.solver = body, solver

    def test_the_upper_piece_stays_within_the_contact_radius_of_its_height_at_the_cut(self):
        heights = np.asarray(self.heights)
        self.assertLess(np.abs(heights - self.start).max(), CONTACT_RADIUS)
        # It has come to rest: over the last quarter second it moves by less than a hundredth of the radius.
        self.assertLess(np.ptp(heights[-30:]), 0.01 * CONTACT_RADIUS)
        self.assertLess(abs(self.speeds[-1]), 1.0e-4)
        self.assertEqual(sum(audit.crossings + audit.enclosed_vertices for audit in self.audits), 0)
        self.assertEqual(self.solver.contact_overflow(), (0, 0))

    def test_the_pair_forces_on_the_upper_piece_carry_its_weight(self):
        body, solver = self.body, self.solver
        rows = rows_of(solver)
        upper = self.piece[rows] == 0
        force = -penalty_gradient(solver, body.state)
        weight = self.mass[self.piece == 0].sum() * fixture.GRAVITY
        # Pair forces are internal: over both pieces they cancel to the rounding of their sum.
        scale = np.abs(force).sum()
        self.assertLess(np.abs(force.sum(axis=0)).max(), 1.0e-5 * scale)
        carried = force[upper].sum(axis=0)
        # The piece is at rest, so the pair forces balance its weight up to what the five iterations of a step
        # leave of the gradient. Measured: 1.0002 of the weight on the CPU and 0.99994 on CUDA, and 0.2 % of it
        # along the floor.
        self.assertAlmostEqual(carried[2] / weight, 1.0, delta=0.03)
        self.assertLess(np.abs(carried[:2]).max(), 0.03 * weight)

    def test_the_residual_of_the_solver_includes_the_penalty(self):
        body, solver = self.body, self.solver
        rows = rows_of(solver)
        x = row_positions(solver, body.state)
        gradient = wp.zeros(len(rows), dtype=wp.vec3, device=DEVICE)
        solver.potential.gradient(x, gradient)
        elastic = gradient.numpy().astype(np.float64)
        penalty = penalty_gradient(solver, body.state)
        # The floor is a gradient term of the fixture, indexed like the model.
        model_x = body.state.particle_q
        model_gradient = wp.zeros(model_x.shape[0], dtype=wp.vec3, device=DEVICE)
        solver._gradient_terms[0](model_x, model_gradient)
        floor = model_gradient.numpy().astype(np.float64)[rows]

        def rms(values):
            return math.sqrt(float(np.sum(values * values)) / len(values))

        residual = solver.residual()
        self.assertAlmostEqual(residual, rms(elastic + penalty + floor), delta=1.0e-5 * rms(penalty))
        # The penalty is what carries the upper piece: without it the gradient is far from the residual.
        self.assertGreater(rms(elastic + floor), 3.0 * residual)


class TestSlidingPieces(unittest.TestCase):
    """The contact has no friction: at a low mass damping the upper piece of a sliced block slides off."""

    def test_at_the_damping_of_the_cutting_example_the_upper_piece_slides_a_bounded_way_in_a_second(self):
        weights = load_weights(BUNDLED)
        points, elements = fixture.block()
        body = fixture.CutBody(points, elements)
        settle = body.solver(weights, self_contact=None, mass_damping=60.0)
        for _ in range(60):
            settle.step(body.state, body.state, None, None, DT)
        height = 0.5 * (points[:, 2].min() + points[:, 2].max()) + 0.013 * np.ptp(points[:, 2])
        clones = body.cut(fixture.quad(2, height))
        # 5 /s is the mass damping of the cutting example.
        solver = body.solver(weights, mass_damping=5.0)
        solver.adopt_history(settle, clones)
        piece, mass = piece_masses(body)
        upper, lower = piece == 0, piece == 1

        def offset():
            q = body.state.particle_q.numpy().astype(np.float64)
            return mass[upper] @ q[upper] / mass[upper].sum() - mass[lower] @ q[lower] / mass[lower].sum()

        start = offset()
        shortened = 0
        for _ in range(120):
            solver.step(body.state, body.state, None, None, DT)
            shortened += int((solver.truncation._fraction.numpy() < 1.0).any())
        moved = offset() - start
        audit = body.contact_surface.audit(body.state.particle_q, radius=AUDIT_RADIUS)
        # Measured on the CPU: the centre of the upper piece is 14.4 mm off that of the lower one along the
        # floor after this second (14.3 and 14.7 mm in two runs on CUDA), at 9.5 mm/s and rising, and has
        # left the lower piece after 2.3 s. The pair forces on it along the floor, 0.1 to 0.5 % of its weight,
        # gave 83 % of the impulse that moved it and the iterations the rest; nothing was shortened and
        # nothing crossed. The bound is twice the way.
        self.assertLess(np.hypot(moved[0], moved[1]), 0.03)
        self.assertLess(abs(moved[2]), CONTACT_RADIUS)
        self.assertEqual(shortened, 0)
        self.assertEqual(audit.crossings + audit.neighbour_crossings + audit.enclosed_vertices, 0)
        self.assertEqual(solver.contact_overflow(), (0, 0))


class TestFallingPieces(unittest.TestCase):
    """A sliced block in free fall: the truncation leaves pieces alone that do not move against each other.

    There is no floor and no momentum balance, which takes all particles as one piece with self-contact and
    every piece for itself without: the solvers that are compared differ in self-contact alone.
    """

    def setUp(self):
        # The runs that are compared step one body: on CUDA the cutter numbers the fragments of two bodies
        # differently, and the sums of floats over them then run in another order.
        self.body, _ = sliced_block(lift=0.05)
        self.start = host(self.body.state)

    def fall(self, self_contact, gap=0.0):
        """Step the falling body eight times; ``gap`` [m] lifts the upper piece off the lower one at the start."""
        positions = self.start[0].copy()
        positions[self.body.pieces() == 0, 2] += gap
        restart(self.body, (positions, self.start[1]))
        solver = self.body.solver(load_weights(BUNDLED), self_contact=self_contact, floor=False)
        frames = []
        for _ in range(8):
            solver.step(self.body.state, self.body.state, None, None, DT)
            energy = 0.0 if solver.contact is None else penalty_energy(solver, self.body.state)
            frames.append((*host(self.body.state), float(solver.truncation._fraction.numpy().min()), energy))
        return solver, frames

    def test_in_free_fall_the_truncation_changes_nothing(self):
        # The lips are 1 mm further apart than the contact radius, so the penalty adds exactly nothing and what
        # is left of self-contact is the truncation in node space, with the pairs of the two lips tracked.
        solver, guarded = self.fall(fixture.SETTINGS, gap=0.001)
        pairs, overflow = tracked_pairs(solver), solver.contact_overflow()
        _, free = self.fall(None, gap=0.001)
        active = self.body.active
        fallen = guarded[-1][0][active, 2] - (self.body.rest[active, 2] + 0.05)
        # The body has fallen by 22 mm.
        self.assertLess(fallen.max(), -0.02)
        self.assertGreater(pairs, 1000)
        self.assertEqual(overflow, (0, 0))
        for (q, qd, fraction, energy), (q_free, qd_free, _, _) in zip(guarded, free, strict=True):
            self.assertEqual((fraction, energy), (1.0, 0.0))
            self.assertEqual(q.tobytes(), q_free.tobytes())
            self.assertEqual(qd.tobytes(), qd_free.tobytes())

    def test_the_penalty_of_the_closed_lips_moves_the_falling_pieces_by_less_than_a_millimetre(self):
        # The proxies of two closed lips rest one contact radius apart, on the edge of the penalty. The updates
        # of the network move them by some hundredths of a millimetre against each other, the penalty answers,
        # and the pieces drift apart. Measured: 0.3 mm after these eight steps, with no update shortened.
        _, pushed = self.fall(fixture.SETTINGS)
        _, free = self.fall(None)
        active = self.body.active
        for (q, _, fraction, _), (q_free, _, _, _) in zip(pushed, free, strict=True):
            self.assertEqual(fraction, 1.0)
            self.assertLess(np.abs(q[active] - q_free[active]).max(), 1.0e-3)
        self.assertGreater(np.abs(pushed[-1][0][active] - free[-1][0][active]).max(), 1.0e-5)


class TestDroppedPieces(unittest.TestCase):
    """The sliced block dropped on the floor with the weights of the examples."""

    def drop(self, self_contact, frames=60):
        body, _ = sliced_block(lift=0.05)
        solver = body.solver(load_weights(BUNDLED), self_contact=self_contact)
        surface = body.surface() if self_contact is None else body.contact_surface
        seen = types.SimpleNamespace(crossings=0, enclosed=0, smallest_volume=np.inf)
        for _ in range(frames):
            for _ in range(2):
                solver.step(body.state, body.state, None, None, DT)
            audit = surface.audit(body.state.particle_q, radius=AUDIT_RADIUS)
            seen.crossings += audit.crossings
            seen.enclosed += audit.enclosed_vertices
            seen.smallest_volume = min(seen.smallest_volume, body.volumes(host(body.state)[0]).min())
        seen.overflow = solver.contact_overflow()
        return seen

    def test_the_proxy_surface_of_the_dropped_pieces_never_passes_through_itself(self):
        seen = self.drop(fixture.SETTINGS)
        self.assertEqual((seen.crossings, seen.enclosed), (0, 0))
        self.assertGreater(seen.smallest_volume, 0.0)
        self.assertEqual(seen.overflow, (0, 0))
        # Without self-contact the upper piece falls into the lower one.
        free = self.drop(None)
        self.assertGreater(free.crossings, 100)
        self.assertGreater(free.enclosed, 100)


class TestCollidingPieces(unittest.TestCase):
    """The upper piece of the sliced block thrown at the lower one, without gravity and floor.

    Every kernel of these steps sums in a fixed order, so runs of one body are compared bit for bit. The floor
    of the other tests, ``EmbeddedPlaneContact``, adds the pushes of its samples on a node as whole numbers.
    """

    SPEED = 0.2

    def setUp(self):
        self.body, _ = sliced_block(gravity=0.0)
        self.piece, self.mass = piece_masses(self.body)
        velocity = np.zeros_like(self.body.rest, dtype=np.float32)
        velocity[self.piece == 0, 2] = -self.SPEED
        self.start = (host(self.body.state)[0], velocity)

    def solver(self):
        restart(self.body, self.start)
        return self.body.solver(load_weights(BUNDLED), floor=False, mass_damping=0.0)

    def collide(self, frames=30):
        solver = self.solver()
        states = []
        for _ in range(frames):
            for _ in range(2):
                solver.step(self.body.state, self.body.state, None, None, DT)
            states.append(host(self.body.state))
        return solver, states

    def test_the_lower_piece_is_pushed_along_and_the_proxy_surface_stays_apart(self):
        solver = self.solver()
        body = self.body
        touching = 0
        for _ in range(20):
            solver.step(body.state, body.state, None, None, DT)
            audit = body.contact_surface.audit(body.state.particle_q, radius=AUDIT_RADIUS)
            self.assertEqual((audit.crossings, audit.enclosed_vertices), (0, 0))
            touching += int(penalty_energy(solver, body.state) > 0.0)
        # The lips start one contact radius apart, so the penalty meets the upper piece in the first step.
        self.assertGreater(touching, 0)
        self.assertEqual(solver.contact_overflow(), (0, 0))
        self.assertGreater(body.volumes(host(body.state)[0]).min(), 0.0)
        velocity = host(body.state)[1].astype(np.float64)
        upper, lower = (
            float(self.mass[self.piece == k] @ velocity[self.piece == k, 2] / self.mass[self.piece == k].sum())
            for k in (0, 1)
        )
        # The pieces have nearly equal masses and no damping. Measured: the upper one ends at 0.42 of its speed
        # and the lower one at 0.72 of it, ahead of the upper one. Their momentum is not that of the start: the
        # truncation keeps none, and this solver balances none.
        self.assertLess(lower, -0.5 * self.SPEED)
        self.assertLess(lower, upper)
        self.assertLess(upper, 0.0)

    def test_two_runs_have_the_same_bits(self):
        _, first = self.collide()
        _, second = self.collide()
        for (q, qd), (q_again, qd_again) in zip(first, second, strict=True):
            self.assertEqual(q.tobytes(), q_again.tobytes())
            self.assertEqual(qd.tobytes(), qd_again.tobytes())

    @unittest.skipUnless(ON_CUDA, "CUDA graph capture requires a CUDA device")
    def test_replays_of_a_recorded_frame_equal_eager_steps_bit_for_bit(self):
        _, eager = self.collide()
        solver = self.solver()
        body = self.body
        with wp.ScopedCapture(device=DEVICE) as capture:
            for _ in range(2):
                solver.step(body.state, body.state, None, None, DT)
        for q, qd in eager:
            wp.capture_launch(capture.graph)
            replayed_q, replayed_qd = host(body.state)
            self.assertEqual(replayed_q.tobytes(), q.tobytes())
            self.assertEqual(replayed_qd.tobytes(), qd.tobytes())
        self.assertEqual(solver.contact_overflow(), (0, 0))


if __name__ == "__main__":
    unittest.main()
