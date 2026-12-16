# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""A soft Baymax stepped by a learned optimizer that can be trained further first; cut it and lift it with the mouse.

The left button cuts with the tool of --cutter_mode, right-drag lifts material and leaves a hold, middle-click
releases it; _soft_baymax.py describes the scene, the tools and the holds.

The neural soft optimizer steps the body. A fixed number of network iterations per substep descends the
incremental potential of the fragments, to which the floor adds a penalty on the actual surface and every hold
its springs. A hold pulls with at most the weight of the uncut body plus the force that accelerates it at
9.81 m/s^2, and while a hold exists the pieces that it does not grip keep their own momentum along the floor
only with --no-self-collision. After an accepted cut a new solver is built for the changed model, takes the
history of the one before and its frame is recorded anew. With --no-self-collision cut surfaces pass through
each other. By default the solver keeps a contact surface apart from itself that lies 0.75 mm under every cut
face, so the drawn faces of a cut may overlap: by up to 1.5 mm where the material at the cut is not stretched,
and by more at single vertices where it is. Pairs of that surface closer than 0.5 mm at rest are not kept
apart, and the contact has no friction: pieces slide off each other and along the floor.

The body starts at once with the network weights of --weights, by default the bundled
assets/neural_soft_optimizer.npz. With --train-steps N those weights are first trained further for N steps,
before the window opens, and the body then runs with the result; --save-weights writes it. See train_further.

Run: python -m newton_solver_fem.examples soft_baymax_neural
     python -m newton_solver_fem.examples soft_baymax_neural --no-self-collision
     python -m newton_solver_fem.examples soft_baymax_neural --train-steps 2000 --save-weights trained.npz
"""

from pathlib import Path
from time import perf_counter

import newton.examples
import numpy as np
import warp as wp

from newton_solver_fem import (
    CutSurfaceContact,
    EmbeddedContactSurface,
    EmbeddedPlaneContact,
    MaterialHolds,
    MetalPhysics,
    SceneDistribution,
    SelfContact,
    SolverNeuralSoftOptimizer,
    Trainer,
    TrainingConfig,
    load_weights,
    save_weights,
)
from newton_solver_fem.examples._cut_skin import CutSkin
from newton_solver_fem.examples._free_piece_balance import FreePieceBalance
from newton_solver_fem.examples._soft_baymax import SoftBaymax, load_baymax

# Asked by the examples menu after this example is chosen there: (question, arguments if yes, arguments if no).
MENU_QUESTIONS = (
    ("With self-collision", [], ["--no-self-collision"]),
    ("With cutting tools", [], ["--cutter_mode", "none"]),
)

WEIGHTS = Path(__file__).parent / "assets/neural_soft_optimizer.npz"

# A hold pulls with at most the weight of the uncut body plus the force that accelerates that body at this
# rate [m/s^2].
HOLD_ACCELERATION = 9.81

# Self-contact, unless --no-self-collision; docs/method.md, "Self-contact of a cut body", gives the measurements.
# Pairs of the contact surface that lie closer than 0.5 mm at rest are not tracked: a cut leaves such pairs
# micrometres apart, and the truncation lets a tracked pair move by no more than its gap per projection, so
# their nodes would stay behind their piece. The radius stays below the depth of the points under a cut face,
# 0.75 mm, so the closed lips of a cut, 1.5 mm apart there, stay tracked. The rows hold twice the 192
# vertex-triangle and 288 edge-edge places that the strokes of tools/video_scenarios.py outgrew. The detector
# of a solver that is built anew at every cut is built with the fast constructor.
SELF_CONTACT = SelfContact(rest_exclusion_radius=5.0e-4, vt_capacity=384, ee_capacity=576, bvh_constructor="lbvh")

# Learning rate at the first step of --train-steps; it falls to 1e-7 along half a cosine. It is below the 1e-4 at
# which a run from initial weights starts, because the weights are trained already; a tenth of it gave bodies that
# the measurements of docs/usage.md do not tell apart from these.
TRAINING_RATE = 3.0e-5


def train_further(weights, args):
    """Train ``weights`` for ``args.train_steps`` steps on episodes of this example's Baymax; return the result.

    The training is the self-supervised one of ``Trainer``: no data and no reference solver. Every episode is
    the Baymax with the material, damping, gravity, floor and substep of the options, thrown or laid on the
    floor in a random pose, every fifth with a spring pulling at a patch of its surface; all have self-contact.
    The schedule is the end of a run: all horizons from the start and the contact stiffness in full. The network
    is the one that ``weights`` declare, trained in PyTorch; ``Trainer`` says what to install where it is missing.
    """
    # The scene of the options alone, without what the example does not have: a material that varies over the
    # body, no gravity, a tilted or missing floor, a fixed patch. Every fifth episode has a spring, as a hold pulls.
    scenes = SceneDistribution(
        time_steps=(1.0 / (60.0 * args.substeps),),
        young_modulus=(args.young_modulus, args.young_modulus),
        poisson_ratio=(0.3, 0.3),
        density=(args.density, args.density),
        mass_damping=(args.linear_damping, args.linear_damping),
        heterogeneous_probability=0.0,
        gravity=args.gravity,
        weightless_probability=0.0,
        tilted_probability=0.0,
        floor_stiffness=(args.ground_stiffness, args.ground_stiffness),
        floorless_probability=0.0,
        spring_probability=0.2,
        fixed_probability=0.0,
    )
    config = TrainingConfig(
        steps=args.train_steps,
        iteration_budgets=(args.solver_iterations,),
        horizon_unlock_steps=1,
        initial_learning_rate=TRAINING_RATE,
        ramp_start=1.0,
    )
    pool = config.pool_size
    trainer = Trainer(
        [load_baymax()] * pool,
        config,
        scenes,
        self_contact=[True] * pool,
        declaration=weights.declaration,
        device=args.device,
    )
    trainer.set_weights(weights)
    print(f"Training {args.weights} further for {args.train_steps} steps on {pool} Baymax episodes.", flush=True)
    start = perf_counter()
    for step in range(1, args.train_steps + 1):
        result = trainer.step()
        if step % max(args.train_steps // 5, 1) == 0 or step == args.train_steps:
            rate = step / (perf_counter() - start)
            print(
                f"  step {step}/{args.train_steps}: {rate:.0f} steps/s, {(args.train_steps - step) / rate:.0f} s left, "
                f"a time step leaves 10^{result[f'convergence_{args.solver_iterations}']:+.2f} of its residual",
                flush=True,
            )
    return trainer.weights()


def network_weights(args):
    """Return the weights that step the body: those of --weights, trained further for --train-steps steps.

    --save-weights writes them in the format that --weights reads; without training those are the loaded ones.
    """
    SoftBaymax.validate(args)
    if args.train_steps < 0:
        raise ValueError("The number of training steps must not be negative")
    if args.save_weights is not None and not args.save_weights.resolve().parent.is_dir():
        raise ValueError(f"--save-weights needs an existing folder for {args.save_weights}")
    weights = load_weights(args.weights)
    if args.train_steps:
        weights = train_further(weights, args)
    if args.save_weights is not None:
        save_weights(args.save_weights, weights)
        trained = f"after {args.train_steps} training steps" if args.train_steps else "as loaded, without training"
        print(f"Wrote the weights {trained} to {args.save_weights}.", flush=True)
    return weights


class Example(SoftBaymax):
    """The soft Baymax stepped by the neural soft optimizer; ``weights`` are those of ``network_weights``."""

    SOLVER, ITERATIONS, SOLVER_PARTS = "neural soft optimizer", "network iterations", ("_free_balance",)

    def __init__(self, viewer, args, weights=None):
        self._weights = network_weights(args) if weights is None else weights
        super().__init__(viewer, args)

    def _self_contact(self, previous=None, clones=None):
        """Self-contact for the body as it is now, as keyword arguments of the solver.

        With --no-self-collision there is none: cut pieces and the two faces of an incision pass through each
        other. Otherwise the contact surface is an ``EmbeddedContactSurface`` of the surface that the cutter
        holds and of the fragments of the model: points bound to the particles, under every cut face by half
        the contact radius. ``previous`` is the contact surface of the solver in use and ``clones`` the node
        copies ``(target, source)`` of the cut since, shape (C, 2); points of older cut faces then stay the
        material points they were.
        """
        if not self.args.self_collision:
            return {"self_contact": None}
        published, settings = self.cutter.surface, SELF_CONTACT
        surface = EmbeddedContactSurface(
            published.vertex_nodes,
            published.weights,
            published.kind,
            published.fragments,
            int(published.count.numpy()[0]),
            self.model.tet_indices,
            self.model.cut_volume_fractions,
            int(self.model.cut_fragment_count),
            np.tile(self.reference_positions, (self.args.node_copies, 1)),
            contact_radius=settings.contact_radius,
            filter_rings=settings.filter_rings,
            rest_exclusion_radius=settings.rest_exclusion_radius,
            previous=previous,
            clone_sources=clones,
            device=self.device,
        )
        return {"self_contact": settings, "contact_surface": surface}

    def _make_solver(self, previous=None, clones=None):
        """Build the neural soft optimizer for the model, the state and the cutter's surface as they are now.

        ``previous`` and ``clones`` are those of :meth:`_self_contact`.

        The floor is ``EmbeddedPlaneContact``, the penalty ``k A/3`` [N/m] per surface vertex with the surface
        stiffness ``k`` [N/m^3] of ``--ground_stiffness``; it copies the surface that the cutter holds and
        therefore belongs to this topology alone. The holds add the energy of their springs. Both are gradient
        terms of the solver, which reads the hold arrays in every step, so a recorded frame follows a hold
        that is made, moved or released later. The floor adds its gradient alone: no step reads its energy,
        and nothing reads the energy [J] that the holds add up beside their gradient.
        The momentum is balanced along the floor, whose normal the floor term pushes along, and along all
        three axes without a floor. The solver is built at ``state_0``: it starts as after a ``reset`` there.
        """
        holds, stiffness = self.holds, self.args.ground_stiffness
        floor = None
        if stiffness:
            floor = EmbeddedPlaneContact(
                self.state_0.particle_q, self.cutter.surface, height=0.0, stiffness=stiffness, model=self.model
            )
        network = self.args.network
        physics = None
        terms = []
        if self.args.metal_physics:
            if network not in ("auto", "metal") or not self.args.self_collision:
                raise ValueError("--metal-physics requires self-collision and a Metal network.")
            network = "metal"
            physics = MetalPhysics(floor=floor, holds=holds)
        else:
            energy = wp.zeros(1, dtype=wp.float64, device=self.device)
            terms.append(lambda x, gradient: holds.add_energy_gradient(x, energy, gradient))
            if floor is not None:
                terms.append(floor.add_gradient)
        return SolverNeuralSoftOptimizer(
            self.model,
            self._weights,
            dt=self.sim_dt,
            iterations=self.args.solver_iterations,
            mass_damping=self.args.linear_damping,
            **self._self_contact(previous, clones),
            gradient_terms=terms,
            balance_momentum=True,
            balance_axes=(True, True, not stiffness),
            network=network,
            metal_physics=physics,
            state=self.state_0,
        )

    def _make_holds(self):
        """Build the holds of the mouse; each pulls with a limited force.

        The limit of each hold is the weight of the uncut body plus the force that accelerates that body at
        ``HOLD_ACCELERATION`` [N]. It bounds the pull at the positions that a substep starts from, see
        :meth:`_frame`, so a request that the material cannot follow pulls or presses with about that force;
        without the limit the springs of a request under the floor threw the body.
        """
        corners = self.reference_positions[self.reference_elements]
        mass = self.args.density * float(np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])).sum()) / 6.0
        return MaterialHolds(self.device, maximum_force=mass * (self.args.gravity + HOLD_ACCELERATION))

    def _make_free_balance(self, solver):
        """Build the momentum balance of the pieces without a hold for ``solver``; ``None`` with self-contact.

        While a hold exists the solver balances no piece, see :meth:`_prepare_frame`. This balance then
        translates every piece that carries no anchor of a hold, along the axes that the solver balances.
        With self-contact the solver gives all pieces one translation, because they push each other, and no
        piece can be translated by itself.
        """
        if self.args.self_collision:
            return None
        return FreePieceBalance(
            self.model,
            solver.balance_gate,
            dt=self.sim_dt,
            mass_damping=self.args.linear_damping,
            axes=(True, True, not self.args.ground_stiffness),
        )

    def _frame(self, solver, free_balance):
        """Advance ``state_0`` by one frame with ``solver``: per substep the hold targets, then a step in place.

        The targets advance at their limited speed and stay within the force limit of the holds at the
        positions that the substep starts from. ``free_balance`` is the balance of the pieces without a hold
        that belongs to ``solver``, or ``None``; it acts around every step.
        """
        q, qd = self.state_0.particle_q, self.state_0.particle_qd
        for _ in range(self.args.substeps):
            if not self.args.metal_physics:
                self.holds.advance_targets(self.sim_dt, q)
            if free_balance is not None:
                free_balance.begin_step(q, qd)
            solver.step(self.state_0, self.state_0, None, None, self.sim_dt)
            if free_balance is not None:
                free_balance.finish_step(q, qd)

    def _record_frame(self, solver, free_balance):
        """Record one frame of ``solver`` as a CUDA graph; ``None`` on the CPU, which steps eagerly.

        A capture records the launches without running them and the solver allocated its buffers at
        construction, so there is nothing to warm and no state to restore.
        """
        if not self.device.is_cuda:
            return None
        with wp.ScopedCapture(device=self.device) as capture:
            self._frame(solver, free_balance)
        return capture.graph

    def _build_solver(self):
        """A skin for drawing and picking, the solver, its balance of the free pieces and its recorded frame."""
        self.skin = CutSkin(self.surface)
        self.solver = self._make_solver()
        self._free_balance = self._make_free_balance(self.solver)
        # Whether the momentum balance of the solver is on; a new solver starts with it on.
        self._balanced = True
        # Surface pairs (vertex-triangle, edge-edge) that the solvers of this body dropped from full contact rows.
        self.dropped_pairs = (0, 0)
        self.graph = self._record_frame(self.solver, self._free_balance)

    def _follow_cut(self, surface_count, clone_count):
        """Build skin, solver and recorded frame for the model that a cut has just published; install nothing.

        The cutter still holds the candidate surface with its ``surface_count`` triangles and the
        ``clone_count`` node copies that the cut activated. The new solver starts from the live state and takes
        the history of the solver in use, a copy that of the node it was copied from. The solver and the graph
        in use are left as they are, so an edit that fails after this point keeps them.
        """
        capacity = self._grown_capacity(surface_count)
        surface = CutSurfaceContact.reserve_surface(self.cutter.surface, surface_count, capacity)
        indices = self._render_indices
        if capacity != self.skin.capacity:
            indices = wp.array(np.arange(surface.indices.size, dtype=np.int32), device=self.device)
        clones = self.cutter.candidate.clone_sources.numpy()[:clone_count]
        solver = self._make_solver(self.solver.contact_surface, clones)
        solver.adopt_history(self.solver, clones)
        free_balance = self._make_free_balance(solver)
        graph = self._record_frame(solver, free_balance)
        self._replacement = surface, CutSkin(surface), indices, solver, free_balance, graph
        self._count_dropped_pairs()

    def _finish_cut(self):
        """Install what :meth:`_follow_cut` built. The graph is replaced first: a solver and its balance of the
        free pieces have to outlive the graph that recorded their steps."""
        self.surface, self.skin, self._render_indices, solver, free_balance, self.graph = self._replacement
        self.solver, self._free_balance, self._balanced, self._replacement = solver, free_balance, True, None

    def _revert_cut(self, surface_count):
        """Drop what :meth:`_follow_cut` built: the solver and the graph in use belong to the model before the edit."""
        self._replacement = None

    def _count_dropped_pairs(self):
        """Add the surface pairs that the solver dropped from full contact rows since the last reading.

        A solver counts from its construction on, and it is built at ``state_0``: the first reading of the
        solver that a cut built holds what its one detection at the state of the cut body dropped.
        """
        vertex_triangle, edge_edge = self.solver.contact_overflow()
        self.dropped_pairs = (self.dropped_pairs[0] + vertex_triangle, self.dropped_pairs[1] + edge_edge)

    def _prepare_frame(self):
        """Switch the momentum balance of the solver off while a hold exists and on without one.

        The balance cancels the net force of the gradient terms on a piece along the floor, which would take
        the pull of a hold away, and the gate of the solver is one switch for all pieces. Steps with a hold
        therefore run without the balance of the solver. The pieces that carry no anchor of a hold are then
        balanced by ``_free_balance``, which is told here which pieces those are. With self-contact there
        is no such balance, and while a hold exists every piece keeps the impulse that the iterations leave.
        """
        balanced = self.holds.count == 0
        if balanced != self._balanced:
            self.solver.balance_gate.fill_(int(balanced))
            self._balanced = balanced
        if not balanced and self._free_balance is not None:
            self._free_balance.mark_held(self.holds)

    def simulate(self):
        self._frame(self.solver, self._free_balance)

    def _gui_solver(self, ui):
        if not self.args.self_collision:
            ui.text_wrapped("No self-contact (--no-self-collision): cut surfaces pass through each other.")
            return
        self._count_dropped_pairs()
        if any(self.dropped_pairs):
            vertex_triangle, edge_edge = self.dropped_pairs
            ui.text_wrapped(
                f"Self-contact dropped {vertex_triangle} vertex-triangle and {edge_edge} edge-edge pairs "
                "from full rows: the surface is not guarded there."
            )

    def _check_solver(self):
        self._count_dropped_pairs()
        if any(self.dropped_pairs):
            raise AssertionError(f"Contact rows overflowed: {self.dropped_pairs} surface pairs were dropped")

    @staticmethod
    def create_parser():
        parser = SoftBaymax.create_parser()
        # Eight copies of a node: a stroke through pieces that still stand crosses the faces of earlier cuts and
        # needs more than the four of the shared default (docs/usage.md).
        parser.set_defaults(substeps=2, solver_iterations=5, self_collision=True, node_copies=8)
        parser.add_argument("--weights", type=Path, default=WEIGHTS, help="Network weights that step the body.")
        parser.add_argument(
            "--network",
            choices=("auto", "float32", "tensor_core", "metal"),
            default="auto",
            help="Inference backend. Metal runs the bundled network architecture on an Apple GPU with CPU physics.",
        )
        parser.add_argument(
            "--metal-physics",
            action="store_true",
            help="Experimental Apple GPU physics and inference. Requires self-collision. Cuts rebuild on the CPU.",
        )
        parser.add_argument(
            "--train-steps",
            type=int,
            default=0,
            help="Train the weights further for this many steps on episodes of this Baymax before the body runs; "
            "about 30 steps per second on an NVIDIA GB10 (default: %(default)s, no training).",
        )
        parser.add_argument(
            "--save-weights", type=Path, help="Write the weights that step the body to this file, for --weights."
        )
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    # Training ends before the viewer is made: its window would stand frozen meanwhile.
    weights = network_weights(parser.parse_args())
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args, weights), args)
