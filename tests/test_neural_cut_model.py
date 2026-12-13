# SPDX-License-Identifier: Apache-2.0
"""The neural soft optimizer steps the pool model of the cutter: Baymax of the cutting example, uncut and cut.

The body is built with the public cutting API as the cutting example builds it: four copies of the nodes, spare
fragment slots, ``LinearTetCut`` and ``CutModel``. The solver runs the example's frame of two substeps with five
iterations, without self-contact; its floor is ``EmbeddedPlaneContact`` on the embedded surface, a gradient term,
and its momentum is balanced along the floor.

The floor adds the pushes of its samples on a node as whole numbers and ``CutModel`` adds the node masses the same
way, so no sum of a step follows the order of the CUDA threads. A recorded graph is compared with eager steps
frame by frame, each from the state and the history of the eager solver, and ends at the same positions; two
solvers of equal bodies and a surface listed in another order are compared bit for bit in
``TestSumsOfManyThreads``. With sums of floats in thread order two runs of one eager solver differed by 4e-7 m
after one frame and by 2 to 8 cm after 60.
"""

import os
import types
import unittest
from pathlib import Path

import newton
import numpy as np
import warp as wp

import newton_solver_fem
from newton_solver_fem import (
    CutModel,
    EmbeddedPlaneContact,
    IncrementalPotential,
    LinearTetCut,
    SelfContact,
    SolverFEM,
    SolverNeuralSoftOptimizer,
    boundary_faces,
    load_asset,
    load_weights,
)

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")
ON_CUDA = wp.get_device(DEVICE).is_cuda
ASSETS = Path(newton_solver_fem.__file__).parent / "examples/assets"
# The body and the frame of the cutting example.
COPIES = 4
YOUNG, POISSON, DENSITY = 25000.0, 0.3, 200.0
GRAVITY = 9.81
FLOOR_STIFFNESS = 2.0e7
DAMPING = 5.0
SUBSTEPS, ITERATIONS = 2, 5
DT = 1.0 / 60.0 / SUBSTEPS
# Frames stepped after a cut: one second on CUDA. The CPU evaluates the network of the 9,300 to 9,500 rows much
# slower and takes the first tenth of a second.
FRAMES = 60 if ON_CUDA else 6
ACTIVE = int(newton.ParticleFlags.ACTIVE)
WEIGHTS = load_weights(ASSETS / "neural_soft_optimizer.npz")


def blade(half_width):
    """A horizontal blade at z = 0.3 m [m], shape (4, 3): through the whole body, or an incision of that half width."""
    return np.array(
        ((-half_width, -1.0, 0.3), (half_width, -1.0, 0.3), (half_width, 1.0, 0.3), (-half_width, 1.0, 0.3))
    )


SLICE, INCISION = blade(1.0), blade(0.12)


def load_baymax():
    """Nodes [m], shape (N, 3), z up with the lowest at z = 0, and positively oriented tetrahedra, shape (T, 4)."""
    asset = load_asset(str(ASSETS / "tet_baymax.usda"))
    points = asset["vertices"].astype(np.float64)[:, (0, 2, 1)] * (1.0, -1.0, 1.0)
    points[:, 2] -= points[:, 2].min()
    elements = asset["tets"].copy()
    corners = points[elements]
    negative = np.linalg.det(corners[:, 1:] - corners[:, :1]) < 0.0
    elements[negative, 1], elements[negative, 2] = elements[negative, 2].copy(), elements[negative, 1].copy()
    return points, elements


class CutBody:
    """Baymax in the pool of the cutting example, with its cutter, its model and its state.

    Args:
        gravity: Magnitude of the gravity along -z [m/s^2].
        drop: Height of the lowest node above the floor at the start [m].
    """

    def __init__(self, *, gravity=GRAVITY, drop=0.0):
        self.points, self.elements = load_baymax()
        tet_count = len(self.elements)
        # Rest positions of all node copies [m]: a copy rests where its node does.
        self.rest = np.tile(self.points, (COPIES, 1))
        builder = newton.ModelBuilder()
        builder.add_particles(
            self.rest.tolist(), np.zeros_like(self.rest).tolist(), [1.0] * len(self.rest), radius=[0.0] * len(self.rest)
        )
        base = builder.finalize(device=DEVICE)
        base.set_gravity((0.0, 0.0, -gravity))
        self.cutter = LinearTetCut(
            self.points,
            self.elements,
            fragment_capacity=tet_count + max(4096, (tet_count + 3) // 4),
            node_copies=COPIES,
            vertex_capacity=32,
            face_capacity=24,
            device=DEVICE,
        )
        self.cutter.prepare(patch_counts=(1,))
        self.factory = CutModel(
            base, self.points, self.elements, density=DENSITY, young_modulus=YOUNG, poisson_ratio=POISSON, damping=0.0
        )
        q = wp.array(self.rest + (0.0, 0.0, drop), dtype=wp.vec3, device=DEVICE)
        self.model, self.state = self.factory.build(
            self.cutter.geometry.parent,
            self.cutter.geometry.nodeindices,
            self.cutter.volume_fractions,
            self.cutter.mass_integrals,
            tet_count,
            q,
            wp.zeros_like(q),
            capacity=self.cutter.capacity,
        )
        self._energy = wp.zeros(1, dtype=wp.float64, device=DEVICE)

    def cut(self, polygon):
        """Cut along a planar polygon [m], shape (4, 3), where the body is now; return the clones.

        The clones are the particles the cut activated, as pairs ``(target, source)``, shape (C, 2). They take
        the position and the velocity of their sources, and the model is updated in place.
        """
        diagnostics = self.cutter.propose(self.state.particle_q, [polygon])
        count = int(self.cutter.candidate.clone_count.numpy()[0])
        clones = self.cutter.candidate.clone_sources.numpy()[:count].copy()
        for array in (self.state.particle_q, self.state.particle_qd):
            values = array.numpy()
            values[clones[:, 0]] = values[clones[:, 1]]
            array.assign(values)
        self.factory.update(
            self.model,
            self.cutter.pending_geometry.parent,
            self.cutter.candidate.nodes,
            self.cutter.volume_fractions,
            self.cutter.mass_integrals,
            diagnostics["fragment_count"],
        )
        self.cutter.commit()
        return clones

    @property
    def active(self):
        """Which particles carry the ACTIVE flag, shape (COPIES N,)."""
        return (self.model.particle_flags.numpy() & ACTIVE) != 0

    def pieces(self):
        """The piece of every active particle, shape (active count,): those that fragments connect, from 0."""
        fragments = self.model.tet_indices.numpy().reshape(-1, 4)[: int(self.model.cut_fragment_count)]
        lowest = list(range(self.model.particle_count))

        def find(particle):
            while lowest[particle] != particle:
                lowest[particle] = lowest[lowest[particle]]
                particle = lowest[particle]
            return particle

        for fragment in fragments.tolist():
            ends = sorted({find(particle) for particle in fragment})
            for end in ends[1:]:
                lowest[end] = ends[0]
        ends = [find(particle) for particle in np.flatnonzero(self.active).tolist()]
        return np.unique(ends, return_inverse=True)[1]

    def floor(self):
        """The floor of the cutting frame, a penalty along z on the embedded surface as the cutter holds it now."""
        return EmbeddedPlaneContact(
            self.state.particle_q, self.cutter.surface, height=0.0, stiffness=FLOOR_STIFFNESS, model=self.model
        )

    def solver(self, **options):
        """The solver of the cutting frame for the model as it is now, with the floor on the embedded surface."""
        floor = self.floor()

        def floor_term(x, gradient):
            floor.add_energy_gradient(x, self._energy, gradient)

        settings = dict(
            dt=DT,
            iterations=ITERATIONS,
            mass_damping=DAMPING,
            self_contact=None,
            gradient_terms=(floor_term,),
            balance_momentum=True,
            balance_axes=(True, True, False),
        )
        return SolverNeuralSoftOptimizer(self.model, WEIGHTS, **dict(settings, **options))

    def deformation_gradients(self, q):
        """det F of every fragment at the positions ``q`` [m], in float64, shape (fragment count,)."""
        count = int(self.model.cut_fragment_count)
        corners = q.astype(np.float64)[self.model.tet_indices.numpy()[:count]]
        edges = (corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1)
        return np.linalg.det(edges @ self.model.tet_poses.numpy()[:count].astype(np.float64))


def frame(solver, state):
    for _ in range(SUBSTEPS):
        solver.step(state, state, None, None, DT)


def host(state):
    """Copies of the positions [m] and velocities [m/s] of a state, float32."""
    return state.particle_q.numpy().copy(), state.particle_qd.numpy().copy()


def copy_of(model, state):
    twin = model.state()
    twin.assign(state)
    return twin


def frames_after_a_cut(polygon):
    """Cut Baymax where it rests on the floor and step ``FRAMES`` frames eagerly; on CUDA replay a graph beside.

    Before every frame the recorded solver takes the state and the history of the eager one, so each replay
    is compared with the eager frame from the same start. Returns the body, the eager solver, its state and a
    floor like its own, the replayed state, what the idle rows held before the first frame, the physical
    masses [kg] of the active particles, shape (R,), their positions [m] before and after, shape (R, 3), and
    for every frame the mass-weighted root mean square of the distance between the replayed and the eager
    positions, divided by that of the travel of the eager frame. On the CPU no graph can be recorded: the
    replayed state is ``None`` and the list is empty. ``slivers`` holds the smallest and the largest ``det F``
    after the eager frames of the fragments that keep less than a hundredth of the volume of their tetrahedron.
    """
    body = CutBody()
    body.cut(polygon)
    eager = body.solver()
    # Built as the solver built its own, while every row of the state still holds a position.
    floor = body.floor()
    recorded = body.solver() if ON_CUDA else None
    state, active = body.state, body.active
    # Values that would show if a step read or wrote an idle row.
    for array, row in ((state.particle_q, (np.nan, -0.0, np.inf)), (state.particle_qd, (1.0e-42, -3.5, 7.0e37))):
        values = array.numpy()
        values[~active] = np.float32(row)
        array.assign(values)
    idle = tuple(values[~active].tobytes() for values in host(state))
    mass = body.model.cut_physical_mass.numpy().astype(np.float64)[active]
    weight = mass / mass.sum()

    def positions(of):
        return of.particle_q.numpy()[active].astype(np.float64)

    eager.reset(state)
    twin = None
    if ON_CUDA:
        twin = body.model.state()
        with wp.ScopedCapture(device=DEVICE) as capture:
            frame(recorded, twin)
    start = positions(state)
    distances = []
    slivers = body.model.cut_volume_fractions.numpy()[: int(body.model.cut_fragment_count)] < 0.01
    smallest, largest = np.inf, -np.inf
    for _ in range(FRAMES):
        before = positions(state)
        if ON_CUDA:
            twin.assign(state)
            recorded.reset(twin)
            recorded.adopt_history(eager)
            wp.capture_launch(capture.graph)
        frame(eager, state)
        determinants = body.deformation_gradients(state.particle_q.numpy())[slivers]
        smallest, largest = min(smallest, determinants.min()), max(largest, determinants.max())
        if ON_CUDA:
            after = positions(state)
            distance = weight @ ((positions(twin) - after) ** 2).sum(axis=1)
            distances.append(np.sqrt(distance / (weight @ ((after - before) ** 2).sum(axis=1))))
    return types.SimpleNamespace(
        body=body,
        solver=eager,
        state=state,
        floor=floor,
        replayed=twin,
        idle=idle,
        mass=mass,
        start=start,
        end=positions(state),
        distances=np.array(distances),
        slivers=(smallest, largest),
    )


class TestNeuralCutModel(unittest.TestCase):
    def test_the_gradient_on_a_cut_snapshot_is_minus_the_elastic_force_of_solver_fem(self):
        for name, polygon in (("incision", INCISION), ("slice", SLICE)):
            with self.subTest(name):
                # Without gravity and velocity the inertia of the potential vanishes at the start positions.
                body = CutBody(gravity=0.0)
                body.cut(polygon)
                model, state = body.model, body.state
                deformed = body.rest @ np.diag((1.15, 0.9, 1.05))
                deformed[:, 0] += 0.2 * body.rest[:, 2] + 0.01 * np.sin(10.0 * body.rest[:, 2])
                deformed[:, 1] += 0.01 * np.cos(12.0 * body.rest[:, 0])
                state.particle_q.assign(deformed.astype(np.float32))
                state.particle_qd.zero_()

                potential = IncrementalPotential(model, DT)
                rows = potential.active_particles.numpy()
                np.testing.assert_array_equal(rows, np.flatnonzero(body.active))
                x = wp.array(state.particle_q.numpy()[rows], dtype=wp.vec3, device=DEVICE)
                gradient = wp.zeros_like(x)
                potential.begin_step(x, wp.zeros_like(x))
                potential.gradient(x, gradient)

                fem = SolverFEM(
                    model,
                    tet_volume_weights=model.cut_volume_fractions,
                    dt=DT,
                    solver_type="cg",
                    preconditioner_type="block_diag",
                    ground_plane=None,
                    self_contact_ke=0.0,
                    self_contact_kd=0.0,
                    min_stretch=-1.0,
                    max_stretch=-1.0,
                )
                force = fem.eval_tetrahedral_forces(model, model.control(), state).numpy().astype(np.float64)
                largest = np.abs(force).max()
                self.assertGreater(largest, 1.0)
                self.assertEqual(np.abs(force[~body.active]).max(), 0.0)
                # Measured: 1.6e-6 on CUDA and 1.9e-6 on the CPU.
                self.assertLess(np.abs(gradient.numpy() + force[rows]).max(), 1.0e-5 * largest)

    def test_the_rows_of_the_potential_move_the_physical_mass(self):
        points, elements = load_baymax()
        corners = points[elements]
        volume = np.linalg.det(corners[:, 1:] - corners[:, :1]).sum() / 6.0
        for name, polygon in (("incision", INCISION), ("slice", SLICE)):
            with self.subTest(name):
                body = CutBody(gravity=0.0)
                body.cut(polygon)
                model, active = body.model, body.active
                physical = model.cut_physical_mass.numpy()
                self.assertGreater(np.count_nonzero(~active), 0)
                # The idle rows carry no physical mass; the mass of an active row in the model is its physical one.
                np.testing.assert_array_equal(physical[~active], 0.0)
                np.testing.assert_array_equal(model.particle_mass.numpy()[active], physical[active])
                self.assertGreater(physical[active].min(), 0.0)
                total = physical.astype(np.float64).sum()
                self.assertLess(abs(total - DENSITY * volume), 1.0e-6 * total)

                # A translation d changes no elastic force, so the gradient changes by m d / h^2 in every row.
                potential = IncrementalPotential(model, DT)
                rows = potential.active_particles.numpy()
                start = body.state.particle_q.numpy()[rows]
                moved = start + np.float32([0.1, 0.0, 0.0])
                gradients = []
                x = wp.array(start, dtype=wp.vec3, device=DEVICE)
                potential.begin_step(x, wp.zeros_like(x))
                for positions in (start, moved):
                    gradient = wp.zeros_like(x)
                    potential.gradient(wp.array(positions, dtype=wp.vec3, device=DEVICE), gradient)
                    gradients.append(gradient.numpy().astype(np.float64))
                d = moved.astype(np.float64) - start
                mass = ((gradients[1] - gradients[0]) * d).sum(axis=1) * DT**2 / (d * d).sum(axis=1)
                # Measured: 2.8e-6 of the largest mass, the rounding of the elastic forces at rest.
                self.assertLess(np.abs(mass - physical[rows]).max(), 1.0e-4 * physical.max())

    def check_frames_after_a_cut(self, polygon, piece_count):
        run = frames_after_a_cut(polygon)
        body, solver, state = run.body, run.solver, run.state
        active = body.active
        self.assertGreater(np.count_nonzero(~active), 0)
        self.assertGreater(body.model.tet_count, int(body.model.cut_fragment_count))
        for name, stepped in (("eager", state), ("replayed", run.replayed)):
            if stepped is not None:
                positions, velocities = host(stepped)
                self.assertTrue(np.isfinite(positions[active]).all() and np.isfinite(velocities[active]).all(), name)
                self.assertGreater(body.deformation_gradients(positions).min(), 0.0, name)
                self.assertEqual((positions[~active].tobytes(), velocities[~active].tobytes()), run.idle, name)
        centre_before, centre_after = (run.mass @ positions / run.mass.sum() for positions in (run.start, run.end))
        self.assertLess(centre_after[2], centre_before[2])
        # The balance keeps the centre of mass of every piece over its place: the floor pushes along z alone.
        # Measured over 60 frames after the slice: 1e-7 to 6e-7 m and at most 1.3e-6 m/s per piece; with one
        # translation for both pieces they moved 9 and 14 mm at up to 0.03 m/s. The body as a whole: at most
        # 5e-7 m in 22 runs, and 0.9 cm after the slice and 5 cm after the incision without the balance.
        pieces = body.pieces()
        self.assertEqual(pieces.max() + 1, piece_count)
        velocities = host(state)[1][active].astype(np.float64)
        for piece in range(piece_count):
            mass = run.mass * (pieces == piece)
            self.assertLess(np.abs(mass @ (run.end - run.start) / mass.sum())[:2].max(), 1.0e-5, piece)
            self.assertLess(np.abs(mass @ velocities / mass.sum())[:2].max(), 1.0e-4, piece)
        self.assertLess(np.abs(centre_after - centre_before)[:2].max(), 1.0e-5)
        if ON_CUDA:
            # The floor holds the body: it ends 0.13 to 0.19 m high, and the damped free fall of one second would
            # take it 1.6 m down. The six frames on the CPU end while it still sinks: 3.6 cm of the 4.2 cm.
            self.assertGreater(centre_after[2], 0.05)
            # The node masses and the pushes of the floor are sums of whole numbers, so no sum of a step follows
            # the order of the threads: the replayed frame ends at the positions of the eager one. Measured in 16
            # runs of each cut: zero in every frame. With the sums of floats the median was 4e-5 to 9e-5 and the
            # largest 8e-3 in twenty runs.
            self.assertEqual(len(run.distances), FRAMES)
            np.testing.assert_array_equal(run.distances, 0.0)
            # The fragments that keep less than a hundredth of their tetrahedron, 299 after the incision and 358
            # after the slice, over the 60 frames. Measured in 28 runs of each cut: det F stays in 0.05 to 1.27
            # after the incision and in 0.73 to 1.28 after the slice. In 8 runs each without the Newton steps of
            # the soft nodes the largest was 7.9 to 22, without the volume sweep the smallest after the incision
            # 4e-4 to 2e-3, and without both the smallest 6e-5 to 2e-3 and the largest 7.9 to 53 (28 runs).
            self.assertGreater(run.slivers[0], 0.02)
            self.assertLess(run.slivers[1], 3.0)

        # The gradient that the network descends holds the potential once and the floor once: its root mean
        # square is that of their sum, formed here from the two. Each part is rounded before the sum, so to rounding.
        rows = solver.potential.active_particles.numpy()
        x = wp.array(state.particle_q.numpy()[rows], dtype=wp.vec3, device=DEVICE)
        of_potential = wp.zeros_like(x)
        solver.potential.gradient(x, of_potential)
        of_floor = wp.zeros(body.model.particle_count, dtype=wp.vec3, device=DEVICE)
        run.floor.add_energy_gradient(state.particle_q, wp.zeros(1, dtype=wp.float64, device=DEVICE), of_floor)
        parts = [of_potential.numpy().astype(np.float64), of_floor.numpy()[rows].astype(np.float64)]
        norms = [float(np.sqrt((part * part).sum() / len(rows))) for part in (*parts, parts[0] + parts[1])]
        # The body lies on the floor: each part alone is larger than what the two leave together.
        self.assertGreater(min(norms[:2]), norms[2])
        self.assertAlmostEqual(solver.residual() / norms[2], 1.0, delta=1.0e-4)

        # One more step: the velocities of the outgoing state are its travel over the step size.
        before = state.particle_q.numpy()[active].astype(np.float64)
        solver.step(state, state, None, None, DT)
        positions, velocities = host(state)
        travel = positions[active] - before
        self.assertGreater(np.abs(travel).max(), 1.0e-5)
        np.testing.assert_allclose(velocities[active], travel / DT, rtol=1.0e-6, atol=0.0)

    def test_frames_after_a_slice_through_the_body(self):
        self.check_frames_after_a_cut(SLICE, piece_count=2)

    def test_frames_after_an_incision(self):
        self.check_frames_after_a_cut(INCISION, piece_count=1)

    def test_the_solver_after_a_cut_takes_the_history_of_the_solver_before_it(self):
        body = CutBody(drop=0.2)
        previous = body.solver()
        previous.reset(body.state)
        for _ in range(8):
            frame(previous, body.state)
        # Still falling: the floor adds nothing, so the steps are the same in every run.
        self.assertGreater(body.state.particle_q.numpy()[body.active][:, 2].min(), 0.05)
        clones = body.cut(INCISION)
        self.assertGreater(len(clones), 0)

        residual = {}
        for carried in (False, True):
            solver = body.solver()
            state = copy_of(body.model, body.state)
            solver.reset(state)
            if carried:
                solver.adopt_history(previous, clones)
                # Every row after the cut was solved before it or is a clone of a row that was.
                origin = np.arange(body.model.particle_count)
                origin[clones[:, 0]] = clones[:, 1]
                row_before = np.full(body.model.particle_count, -1)
                solved = previous.potential.active_particles.numpy()
                row_before[solved] = np.arange(len(solved))
                taken = row_before[origin[solver.potential.active_particles.numpy()]]
                self.assertGreaterEqual(taken.min(), 0)
                self.assertEqual(len(taken), len(solved) + len(clones))
                np.testing.assert_array_equal(solver._log_scale.numpy(), previous._log_scale.numpy())
                for name in ("_last_gradient", "_last_update", "_previous_qd"):
                    theirs = getattr(previous, name).numpy()
                    self.assertGreater(np.abs(theirs).max(), 0.0)
                    np.testing.assert_array_equal(getattr(solver, name).numpy(), theirs[taken], err_msg=name)
            solver.step(state, state, None, None, DT)
            residual[carried] = solver.residual()
        # Measured: 0.45 on CUDA and 0.46 on the CPU.
        self.assertLess(residual[True], 0.75 * residual[False])

    def test_self_contact_takes_the_uncut_pool_and_refuses_a_cut_body(self):
        body = CutBody()
        solver = body.solver(self_contact=SelfContact())
        rows = solver.potential.active_particles.numpy()
        np.testing.assert_array_equal(rows, np.arange(len(body.points)))
        surface = np.sort(rows[solver.contact.detector.surface.faces.numpy()], axis=1)
        expected = np.sort(boundary_faces(body.elements)[0], axis=1)
        self.assertEqual({tuple(face) for face in surface.tolist()}, {tuple(face) for face in expected.tolist()})
        state = copy_of(body.model, body.state)
        frame(solver, state)
        self.assertTrue(np.isfinite(state.particle_q.numpy()).all())
        self.assertEqual(solver.contact_overflow(), (0, 0))

        body.cut(INCISION)
        sliced = CutBody()
        sliced.cut(SLICE)
        for name, cut in (("incision", body), ("slice", sliced)):
            with self.subTest(name), self.assertRaisesRegex(ValueError, "cut fragments"):
                cut.solver(self_contact=SelfContact())


class TestSumsOfManyThreads(unittest.TestCase):
    """What many threads add to one node is the same in every order: equal bodies step to equal bits."""

    def test_the_node_masses_are_the_shares_added_exactly_and_rounded_once(self):
        body = CutBody()
        count = len(body.elements)
        cutter, q = body.cutter, body.state.particle_q
        parents = cutter.geometry.parent.numpy()[:count]
        nodes = cutter.geometry.nodeindices.numpy()[:count]
        fractions = cutter.volume_fractions.numpy()[:count]
        integrals = cutter.mass_integrals.numpy()[:count]

        def masses(rows):
            """The physical and the stored masses [kg] of the body whose fragments are listed in the order ``rows``."""
            model, _ = body.factory.build(
                wp.array(parents[rows], dtype=int, device=DEVICE),
                wp.array(nodes[rows], dtype=int, device=DEVICE),
                wp.array(fractions[rows], dtype=float, device=DEVICE),
                wp.array(integrals[rows], dtype=wp.vec4, device=DEVICE),
                count,
                q,
                wp.zeros_like(q),
            )
            return model.cut_physical_mass.numpy().copy(), model.particle_mass.numpy().copy()

        listed = np.arange(count)
        physical, stored = masses(listed)
        # The share of a corner [kg] in single precision, as the model forms it, added in double precision.
        shares = (np.float32(DENSITY) * integrals.astype(np.float32)).astype(np.float64)
        exact = np.zeros(len(physical))
        np.add.at(exact, nodes.ravel(), shares.ravel())
        used = exact > 0.0
        self.assertGreater(np.bincount(nodes.ravel()).max(), 30)
        # Rounded once: within half a unit in the last place. A sum in single precision in any order is not.
        error = np.abs(physical.astype(np.float64) - exact)[used] / np.spacing(physical[used]).astype(np.float64)
        self.assertLessEqual(error.max(), 0.5 + 1.0e-6)
        for name, rows in {
            "again": listed,
            "reversed": listed[::-1],
            "shuffled": np.random.default_rng(3).permutation(count),
        }.items():
            with self.subTest(order=name):
                again = masses(rows)
                self.assertEqual(again[0].tobytes(), physical.tobytes())
                self.assertEqual(again[1].tobytes(), stored.tobytes())

    def test_a_share_below_half_a_unit_still_gives_its_node_a_mass(self):
        body = CutBody()
        count = len(body.elements)
        cutter, q = body.cutter, body.state.particle_q
        nodes = cutter.geometry.nodeindices.numpy()[:count]
        integrals = cutter.mass_integrals.numpy()[:count]
        # The last fragment becomes a sliver on four node copies that nothing else uses: a share of 1e-27 kg at
        # each, far below half of the unit of the sum.
        sliver = nodes[-1] + len(body.points)
        nodes[-1], integrals[-1] = sliver, 1.0e-30
        model, _ = body.factory.build(
            cutter.geometry.parent,
            wp.array(nodes, dtype=int, device=DEVICE),
            cutter.volume_fractions,
            wp.array(integrals, dtype=wp.vec4, device=DEVICE),
            count,
            q,
            wp.zeros_like(q),
        )
        physical = model.cut_physical_mass.numpy()
        # Each node of the sliver holds the smallest mass there is, one unit, and is a particle of the body.
        self.assertGreater(physical[sliver].min(), 0.0)
        self.assertEqual(physical[sliver].max(), physical[physical > 0.0].min())
        np.testing.assert_array_equal(model.particle_mass.numpy()[sliver], physical[sliver])
        self.assertTrue(np.all(model.particle_flags.numpy()[sliver] & int(newton.ParticleFlags.ACTIVE)))

    def test_the_floor_gradient_does_not_depend_on_the_order_of_the_surface(self):
        body = CutBody()
        surface = body.cutter.surface
        count = int(surface.count.numpy()[0])
        nodes = surface.vertex_nodes.numpy()[: 3 * count].reshape(count, 3, 4)
        weights = surface.weights.numpy()[: 3 * count].reshape(count, 3, 4)
        areas = surface.reference_area.numpy()[:count]
        # The body 20 mm in the floor and tilted, so that the samples of one node lie at different depths.
        positions = body.state.particle_q.numpy()
        positions[:, 2] += 0.05 * positions[:, 0] - 0.02
        q = wp.array(positions, dtype=wp.vec3, device=DEVICE)

        def gradient(rows):
            """The floor gradient [N] of the surface whose triangles are listed in the order ``rows``."""
            listed = types.SimpleNamespace(
                vertex_nodes=wp.array(nodes[rows].reshape(-1, 4), dtype=int, device=DEVICE),
                weights=wp.array(weights[rows].reshape(-1, 4), dtype=wp.vec4, device=DEVICE),
                reference_area=wp.array(areas[rows], dtype=float, device=DEVICE),
                count=wp.array([count], dtype=int, device=DEVICE),
            )
            floor = EmbeddedPlaneContact(q, listed, height=0.0, stiffness=FLOOR_STIFFNESS)
            energy = wp.zeros(1, dtype=wp.float64, device=DEVICE)
            result = wp.zeros_like(q)
            floor.add_energy_gradient(q, energy, result)
            return result.numpy().copy()

        listed = np.arange(count)
        first = gradient(listed)
        self.assertFalse(first[:, :2].any())
        pushed = first[:, 2] != 0.0
        self.assertGreater(np.count_nonzero(pushed), 100)
        # More than two samples push on such a node: the order of a sum in single precision would show.
        under = (weights * positions[nodes, 2]).sum(axis=2) < 0.0
        self.assertGreater(np.bincount(nodes[under].ravel()).max(), 6)
        for name, rows in {
            "again": listed,
            "reversed": listed[::-1],
            "shuffled": np.random.default_rng(3).permutation(count),
        }.items():
            with self.subTest(order=name):
                self.assertEqual(gradient(rows).tobytes(), first.tobytes())

    def test_two_solvers_of_equal_bodies_step_to_equal_bits(self):
        bodies = CutBody(), CutBody()
        for body in bodies:
            self.assertEqual(
                body.model.particle_mass.numpy().tobytes(), bodies[0].model.particle_mass.numpy().tobytes()
            )
        solvers = [body.solver() for body in bodies]
        for body, solver in zip(bodies, solvers, strict=True):
            solver.reset(body.state)
        for step in range(3 * FRAMES // 2):
            for body, solver in zip(bodies, solvers, strict=True):
                solver.step(body.state, body.state, None, None, DT)
            for ours, theirs in zip(host(bodies[0].state), host(bodies[1].state), strict=True):
                self.assertEqual(ours.tobytes(), theirs.tobytes(), f"step {step}")
        self.assertGreater(np.abs(bodies[0].state.particle_q.numpy() - bodies[0].rest).max(), 1.0e-4)


if __name__ == "__main__":
    unittest.main()
