# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Drill holes, slice or carve a soft Baymax; use the mouse to lift, hold and release material.

Baymax falls under gravity and deforms against the floor. Cylinder is the
default cutter: left-click to drill through the body. Select Line and
left-drag, then release to make an incision. Select Sphere and hold the
left button to carve along the initial viewing direction.

Right-drag to lift material. Releasing the mouse leaves a spring hold at
a green marker. Middle-click a marker to release that hold, or use
Clear holds to release them all.

The original tetrahedral asset supplies a position-only elastic field. Cuts
partition its material into convex fragments and duplicate disconnected basis
nodes. Fragment volumes weight the original element energy; barycentric first
moments give the nodal masses. Contact and drawing use the actual material
boundary, including the new incision faces.
Self-collision is disabled by default; pass --self-collision to enable it.

Pass --solver neural to step the same body with the neural soft optimizer in place of SolverFEM with conjugate
gradients; the cutter, the model, the holds, the tools and the drawing are shared. A fixed number of network
iterations per substep descends the incremental potential of the fragments, to which the floor adds a penalty
on the actual surface and every hold its springs. A hold of that pipeline pulls with at most the weight of the
uncut body plus the force that accelerates it at 9.81 m/s^2, and while a hold exists the pieces that it does
not grip keep their own momentum along the floor only without --self-collision. After an accepted cut a new
solver is built for the changed model, takes the history of the one before and its frame is recorded anew.
Without --self-collision cut surfaces pass through each other in that pipeline. With it the solver keeps a
contact surface apart from itself that lies 0.75 mm under every cut face, so the drawn faces of a cut may
overlap: by up to 1.5 mm where the material at the cut is not stretched, and by more at single vertices where
it is. Pairs of that surface closer than 0.5 mm at rest are not kept apart, and the contact has no friction:
pieces slide off each other and along the floor.

Run: python -m newton_solver_fem.examples linear_fem_baymax_cut
     python -m newton_solver_fem.examples linear_fem_baymax_cut --solver neural
"""

import argparse
import gc
from pathlib import Path
from time import perf_counter

import newton
import newton.examples
import numpy as np
import warp as wp

from newton_solver_fem import (
    CutModel,
    CutSurfaceContact,
    CutVolumeGuard,
    EmbeddedContactSurface,
    EmbeddedPlaneContact,
    LinearTetCut,
    MaterialHolds,
    SelfContact,
    SolverFEM,
    SolverNeuralSoftOptimizer,
    TetrahedralTunnelGuide,
    load_asset,
    load_weights,
)
from newton_solver_fem.examples._cut_debug_view import CutDebugView
from newton_solver_fem.examples._cut_diagnostics import rejection_message
from newton_solver_fem.examples._cut_skin import CutSkin
from newton_solver_fem.examples._cylinder_extent import CylinderExtent
from newton_solver_fem.examples._free_piece_balance import FreePieceBalance
from newton_solver_fem.examples._hold_debug import HoldDebug
from newton_solver_fem.examples._screen_cut import ScreenCutTool
from newton_solver_fem.examples._screen_cylinder_cut import ScreenCylinderCutTool
from newton_solver_fem.examples._screen_pick import ScreenPickTool
from newton_solver_fem.examples._screen_sphere_cut import ScreenSphereCutTool
from newton_solver_fem.examples._surface_pick import SurfacePicker

# Substeps per frame and iterations per substep that a solver runs when the caller names none: the cap of
# conjugate gradient iterations for "cg", network iterations for "neural".
DEFAULT_BUDGETS = {"cg": (4, 30), "neural": (2, 5)}

WEIGHTS = Path(__file__).parent / "assets/neural_soft_optimizer.npz"

# A hold of the neural solver pulls with at most the weight of the uncut body plus the force that accelerates
# that body at this rate [m/s^2].
HOLD_ACCELERATION = 9.81

# The final check of a run with the neural solver fails when a particle of the body is farther than this from
# the origin [m]: sixteen times the height of the body at rest, 0.31 m, which starts above the origin.
SCENE_RADIUS = 5.0

# Self-contact of the neural solver with --self-collision. Pairs of the contact surface that lie closer than
# 0.5 mm at rest are not tracked. A cut leaves such pairs micrometres apart, the truncation lets a tracked pair
# move by no more than its gap per projection relative to the mean displacement of all nodes, and their nodes
# then stay behind their piece and travel with that mean: without the exclusion a hold on a sliced Baymax
# threw the body out of the scene or carried the piece without a hold along (docs/method.md, "Self-contact of
# a cut body"). The radius stays below the depth of the points under a cut face, 0.75 mm, so the closed lips
# of a cut, 1.5 mm apart there, stay tracked. The rows have twice the 192 and 288 places that the strokes of
# tools/video_scenarios.py outgrew: in 6 of 8 runs the fullest rows held 68 to 187 vertex-triangle and 101 to
# 272 edge-edge pairs, and in the other 2 the publication of the fifth stroke dropped up to 27 and 78 pairs
# from full rows. The detector of a solver that is built anew at every cut is built with the fast constructor.
NEURAL_SELF_CONTACT = SelfContact(
    rest_exclusion_radius=5.0e-4, vt_capacity=384, ee_capacity=576, bvh_constructor="lbvh"
)


@wp.kernel
def _clone_nodes(
    sources: wp.array2d[int],
    count: wp.array[int],
    q: wp.array[wp.vec3],
    qd: wp.array[wp.vec3],
    copied_q: wp.array[wp.vec3],
    copied_qd: wp.array[wp.vec3],
):
    i = wp.tid()
    if i < count[0]:
        target, source = sources[i, 0], sources[i, 1]
        copied_q[target] = q[source]
        copied_qd[target] = qd[source]


@wp.kernel(enable_backward=False)
def _node_components(
    elements: wp.array2d[int],
    fractions: wp.array[float],
    components: wp.array[int],
    node_components: wp.array[int],
):
    element = wp.tid()
    if fractions[element] > 0.0:
        for corner in range(4):
            wp.atomic_max(node_components, elements[element, corner], components[element])


def load_baymax():
    """Load the original filled Baymax mesh, rotated from Y-up to Z-up [m]."""

    asset = load_asset(str(Path(__file__).parent / "assets/tet_baymax.usda"))
    points = asset["vertices"].astype(np.float64)[:, (0, 2, 1)] * (1.0, -1.0, 1.0)
    points[:, 2] -= points[:, 2].min()
    elements = asset["tets"].copy()
    vertices = points[elements]
    negative = np.linalg.det((vertices[:, 1:] - vertices[:, :1]).transpose(0, 2, 1)) < 0.0
    elements[negative, 1], elements[negative, 2] = elements[negative, 2].copy(), elements[negative, 1].copy()
    return points, elements


class Example:
    def __init__(self, viewer, args=None):
        args = newton.examples.default_args(self.create_parser()) if args is None else args
        if args.solver not in DEFAULT_BUDGETS:
            raise ValueError("The solver must be cg or neural")
        # A budget that the caller did not name is the default of the solver. It is written to the arguments,
        # which the panel and the callers of the example read.
        default_substeps, default_iterations = DEFAULT_BUDGETS[args.solver]
        if args.substeps is None:
            args.substeps = default_substeps
        if args.solver_iterations is None:
            args.solver_iterations = default_iterations
        if min(args.substeps, args.solver_iterations, args.node_copies) < 1:
            raise ValueError("Substeps, solver iterations and node copies must be positive")
        if not np.isfinite([args.young_modulus, args.density, args.drop_height, args.gravity]).all():
            raise ValueError("Material and drop parameters must be finite")
        if args.young_modulus <= 0 or args.density <= 0 or args.drop_height < 0 or args.gravity < 0:
            raise ValueError("Material values must be positive and drop height/gravity nonnegative")
        self.neural = args.solver == "neural"
        self.viewer, self.args = viewer, args
        self.device = wp.get_device()
        if self.neural:
            self._weights = load_weights(args.weights)
            # Energy [J] that the holds add up beside their gradient; nothing reads it.
            self._term_energy = wp.zeros(1, dtype=wp.float64, device=self.device)
        self.frame_dt, self.sim_time = 1.0 / 60.0, 0.0
        self.sim_dt = self.frame_dt / args.substeps
        self.reference_positions, self.reference_elements = load_baymax()
        self._pool_size = len(self.reference_positions) * args.node_copies
        builder = newton.ModelBuilder()
        pool = np.tile(self.reference_positions, (args.node_copies, 1))
        builder.add_particles(
            pool.tolist(), np.zeros_like(pool).tolist(), np.ones(len(pool)).tolist(), radius=[0.0] * len(pool)
        )
        builder.add_ground_plane()
        self._display_model = builder.finalize(device=self.device)
        self._display_model.set_gravity((0.0, 0.0, -args.gravity))
        self._display_state = self._display_model.state()
        self._model_factory = CutModel(
            self._display_model,
            self.reference_positions,
            self.reference_elements,
            density=args.density,
            young_modulus=args.young_modulus,
            poisson_ratio=0.3,
            damping=args.material_damping,
        )
        self.viewer.set_model(self._display_model)
        if hasattr(viewer, "show_particles"):
            viewer.show_particles = False
        self.viewer.set_camera(pos=(1.0, -1.7, 0.95), pitch=-12.0, yaw=120.0)
        self.cutter_mode = args.cutter_mode
        self.screen_cut = ScreenCutTool(
            viewer,
            self._display_model,
            can_start=lambda: self.cutter_mode == "line" and not self.screen_pick.active,
        )
        self.surface_picker = SurfacePicker(self.device)
        self.cylinder_extent = CylinderExtent(self.device)
        self.tunnel_guide = TetrahedralTunnelGuide(self.device)
        self.screen_pick = ScreenPickTool(
            viewer,
            self._display_model,
            begin=self._begin_pick,
            move=self._move_pick,
            finish=self._finish_pick,
            cancel=self._cancel_pick,
            remove=self._remove_pick,
            can_start=lambda: (
                self.screen_cut.start is None and not self.screen_sphere.active and not self.screen_cylinder.active
            ),
        )
        self.screen_sphere = ScreenSphereCutTool(
            viewer,
            self._display_model,
            begin=self._pick_cut_surface,
            finish=self._finish_sphere,
            can_start=lambda: not self.screen_pick.active and self.screen_cut.start is None,
            speed=args.sphere_speed,
            enabled=self.cutter_mode == "sphere",
        )
        self.screen_cylinder = ScreenCylinderCutTool(
            viewer,
            self._display_model,
            begin=self._pick_cut_surface,
            can_start=lambda: not self.screen_pick.active and self.screen_cut.start is None,
            enabled=self.cutter_mode == "cylinder",
            diameter_pixels=args.cylinder_diameter_pixels,
        )
        self.connection_debug = CutDebugView(viewer, self.device, self._debug_topology, kind="linear")
        self._hold_debug = None
        self._hold_debug_revision = None
        self._hold_revision = 0
        self.reset()

    def _debug_topology(self):
        return self.cutter.geometry.arrays, self.cutter.material_components, self.model.tet_indices

    def _make_solver(self, model):
        solver = SolverFEM(
            model,
            tet_volume_weights=model.cut_volume_fractions,
            dt=self.sim_dt,
            preconditioner_type="block_diag",
            solver_type="cg",
            linear_solver_maxiter=self.args.solver_iterations,
            ground_plane=None,
            self_contact_ke=0.0,
            self_contact_kd=0.0,
            linear_damping=self.args.linear_damping,
            min_stretch=0.2,
            max_stretch=5.0,
        )
        if self.args.streaming_topology:
            solver.prepare_tetrahedral_updates(len(self.reference_positions))
        return solver

    def _neural_self_contact(self, previous=None, clones=None):
        """Self-contact of the neural solver for the body as it is now, as keyword arguments of the solver.

        Without --self-collision there is none: cut pieces and the two faces of an incision pass through each
        other. With it the contact surface is an ``EmbeddedContactSurface`` of the surface that the cutter
        holds and of the fragments of the model: points bound to the particles, under every cut face by half
        the contact radius. ``previous`` is the contact surface of the solver in use and ``clones`` the node
        copies ``(target, source)`` of the cut since, shape (C, 2); points of older cut faces then stay the
        material points they were.
        """
        if not self.args.self_collision:
            return {"self_contact": None}
        published, settings = self.cutter.surface, NEURAL_SELF_CONTACT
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

    def _make_neural_solver(self, previous=None, clones=None):
        """Build the neural soft optimizer for the model, the state and the cutter's surface as they are now.

        ``previous`` and ``clones`` are those of :meth:`_neural_self_contact`.

        The floor is ``EmbeddedPlaneContact``, the penalty ``k A/3`` [N/m] per surface vertex with the surface
        stiffness ``k`` [N/m^3] of ``--ground_stiffness``; it copies the surface that the cutter holds and
        therefore belongs to this topology alone. The holds add the energy of their springs. Both are gradient
        terms of the solver, which reads the hold arrays in every step, so a recorded frame follows a hold
        that is made, moved or released later. The floor adds its gradient alone: no step reads its energy.
        The momentum is balanced along the floor, whose normal the floor term pushes along, and along all
        three axes without a floor. The solver is built at ``state_0``: it starts as after a ``reset`` there.
        """
        energy, holds, stiffness = self._term_energy, self.holds, self.args.ground_stiffness
        terms = [lambda x, gradient: holds.add_energy_gradient(x, energy, gradient)]
        if stiffness:
            floor = EmbeddedPlaneContact(
                self.state_0.particle_q, self.cutter.surface, height=0.0, stiffness=stiffness, model=self.model
            )
            terms.append(floor.add_gradient)
        return SolverNeuralSoftOptimizer(
            self.model,
            self._weights,
            dt=self.sim_dt,
            iterations=self.args.solver_iterations,
            mass_damping=self.args.linear_damping,
            **self._neural_self_contact(previous, clones),
            gradient_terms=terms,
            balance_momentum=True,
            balance_axes=(True, True, not stiffness),
            state=self.state_0,
        )

    def _make_holds(self):
        """Build the holds of the example; those of the neural solver pull with a limited force.

        The limit of each hold is the weight of the uncut body plus the force that accelerates that body at
        ``HOLD_ACCELERATION`` [N]. It bounds the pull at the positions that a substep starts from, see
        :meth:`_neural_frame`, so a request that the material cannot follow pulls or presses with about that
        force; without the limit the springs of a request under the floor threw the body of the neural
        solver. ``SolverFEM`` takes the springs into its matrix and keeps its holds without a limit.
        """
        if not self.neural:
            return MaterialHolds(self.device)
        corners = self.reference_positions[self.reference_elements]
        mass = self.args.density * float(np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])).sum()) / 6.0
        return MaterialHolds(self.device, maximum_force=mass * (self.args.gravity + HOLD_ACCELERATION))

    def _make_free_balance(self, solver):
        """Build the momentum balance of the pieces without a hold for ``solver``; ``None`` with --self-collision.

        While a hold exists the solver balances no piece, see :meth:`_gate_balance`. This balance then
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

    def _neural_frame(self, solver, free_balance):
        """Advance ``state_0`` by one frame with ``solver``: per substep the hold targets, then a step in place.

        The targets advance at their limited speed and stay within the force limit of the holds at the
        positions that the substep starts from. ``free_balance`` is the balance of the pieces without a hold
        that belongs to ``solver``, or ``None``; it acts around every step.
        """
        q, qd = self.state_0.particle_q, self.state_0.particle_qd
        for _ in range(self.args.substeps):
            self.holds.advance_targets(self.sim_dt, q)
            if free_balance is not None:
                free_balance.begin_step(q, qd)
            solver.step(self.state_0, self.state_0, None, None, self.sim_dt)
            if free_balance is not None:
                free_balance.finish_step(q, qd)

    def _record_neural_frame(self, solver, free_balance):
        """Record one frame of ``solver`` as a CUDA graph; ``None`` on the CPU, which steps eagerly.

        A capture records the launches without running them and the solver allocated its buffers at
        construction, so there is nothing to warm and no state to restore.
        """
        if not self.device.is_cuda:
            return None
        with wp.ScopedCapture(device=self.device) as capture:
            self._neural_frame(solver, free_balance)
        return capture.graph

    def _install_neural_physics(self, surface):
        """The neural pipeline: a skin for drawing and picking, the solver and its recorded frame."""
        self.contact = None
        self.surface, self.skin = surface, CutSkin(surface)
        self._surface_count = int(surface.count.numpy()[0])
        self._render_indices = wp.array(np.arange(surface.indices.size, dtype=np.int32), device=self.device)
        self.holds.remap(self.cutter.geometry)
        self.solver = self._make_neural_solver()
        self._free_balance = self._make_free_balance(self.solver)
        # Whether the momentum balance of the solver is on; a new solver starts with it on.
        self._balanced = True
        self.graph = self._record_neural_frame(self.solver, self._free_balance)

    def _rebuild_neural_physics(self, surface_count, clone_count):
        """Build skin, solver and recorded frame for the model that a cut has just published; install nothing.

        Called inside an edit, after the live model and state took the cut and before the cutter commits it:
        the cutter still holds the candidate surface with its ``surface_count`` triangles and the
        ``clone_count`` node copies that the cut activated. The new solver starts from the live state and takes
        the history of the solver in use, a copy that of the node it was copied from. The solver and the graph
        in use are left as they are, so an edit that fails after this point keeps them.

        Returns the surface, its skin, the render indices, the solver, the balance of its pieces without a hold
        and its recorded frame.
        """
        capacity = self._grown_capacity(surface_count)
        surface = CutSurfaceContact.reserve_surface(self.cutter.surface, surface_count, capacity)
        indices = self._render_indices
        if capacity != self.skin.capacity:
            indices = wp.array(np.arange(surface.indices.size, dtype=np.int32), device=self.device)
        clones = self.cutter.candidate.clone_sources.numpy()[:clone_count]
        solver = self._make_neural_solver(self.solver.contact_surface, clones)
        solver.adopt_history(self.solver, clones)
        free_balance = self._make_free_balance(solver)
        graph = self._record_neural_frame(solver, free_balance)
        return surface, CutSkin(surface), indices, solver, free_balance, graph

    def _count_dropped_pairs(self):
        """Add the surface pairs that the neural solver dropped from full contact rows since the last reading.

        A solver counts from its construction on, and it is built at ``state_0``: the first reading of the
        solver that a cut built holds what its one detection at the state of the cut body dropped. A solver
        built at ``model.particle_q``, the rest positions of the pool, and then reset also counted the
        detection there.
        """
        vertex_triangle, edge_edge = self.solver.contact_overflow()
        self.dropped_pairs = (self.dropped_pairs[0] + vertex_triangle, self.dropped_pairs[1] + edge_edge)

    def _gate_balance(self):
        """Switch the momentum balance of the neural solver off while a hold exists and on without one.

        The balance cancels the net force of the gradient terms on a piece along the floor, which would take
        the pull of a hold away, and the gate of the solver is one switch for all pieces. Steps with a hold
        therefore run without the balance of the solver. The pieces that carry no anchor of a hold are then
        balanced by ``_free_balance``, which is told here which pieces those are. With --self-collision there
        is no such balance, and while a hold exists every piece keeps the impulse that the iterations leave.
        """
        balanced = self.holds.count == 0
        if balanced != self._balanced:
            self.solver.balance_gate.fill_(int(balanced))
            self._balanced = balanced
        if not balanced and self._free_balance is not None:
            self._free_balance.mark_held(self.holds)

    def _install_physics(self, model, state, surface):
        self.model, self.state_0, self.state_1 = model, state, model.state()
        self.state_1.assign(state)
        self.control = model.control()
        if self.neural:
            self._install_neural_physics(surface)
            return
        self.solver = self._make_solver(model)
        self._mechanical_components = wp.clone(self.cutter.material_components)
        self._node_components = wp.empty(model.particle_count, dtype=int, device=self.device)
        self._update_mechanical_components(self.cutter.material_components)
        self.solver.prepare_component_scaling(self._node_components, model.tet_count)
        self.volume_guard = CutVolumeGuard(model, components=self._mechanical_components)
        self.contact = CutSurfaceContact(
            surface,
            state.particle_q,
            model.particle_inv_mass,
            ground_stiffness=self.args.ground_stiffness,
            piece_stiffness=self.args.piece_contact_stiffness if self.args.self_collision else 0.0,
            contact_thickness=self.args.contact_thickness,
            reference_q=self._display_model.particle_q,
            node_components=self._node_components,
        )
        # Drawing and picking read the surface positions from the skin: here the contact, which places them.
        self.skin = self.contact
        self.surface = surface
        self._surface_count = int(surface.count.numpy()[0])
        # GL uploads indices once. Reserved triangles stay in the draw list;
        # inactive point triples collapse to zero until a cut activates them.
        self._render_indices = wp.array(np.arange(surface.indices.size, dtype=np.int32), device=self.device)
        self.holds.remap(self.cutter.geometry)
        self.solver.refresh_tangent(self.state_0.particle_q, self.sim_dt)
        self.graph = self._capture_physics_graph()

    def _update_mechanical_components(self, components):
        # A growing surface warms the new model before the geometry transaction
        # commits. Its component labels must already match those new elements.
        wp.copy(self._mechanical_components, components)
        self._node_components.fill_(-1)
        wp.launch(
            _node_components,
            dim=self.model.tet_count,
            inputs=[
                self.model.tet_indices,
                self.model.cut_volume_fractions,
                self._mechanical_components,
                self._node_components,
            ],
            device=self.device,
        )

    def _capture_physics_graph(self):
        """Warm and capture the current buffers without advancing physical state."""
        if not self.device.is_cuda:
            return None
        states = (self.state_0, self.state_1)
        saved_states = tuple(self.model.state() for _ in states)
        for saved, state in zip(saved_states, states, strict=True):
            saved.assign(state)
        persistent = (
            self.solver.velocity_increment,
            self.holds.driven,
            self.volume_guard.limited_steps,
            self.contact.collision_alpha,
            self.contact.collision_counters,
            self.contact.collision_guard.translation,
            self.contact.projection.maximum_violation,
        )
        saved_persistent = tuple(wp.clone(array) for array in persistent)
        try:
            self.simulate()
            for state, saved in zip(states, saved_states, strict=True):
                state.assign(saved)
            for array, saved in zip(persistent, saved_persistent, strict=True):
                wp.copy(array, saved)
            with wp.ScopedCapture(device=self.device) as capture:
                self.simulate()
            return capture.graph
        finally:
            for state, saved in zip(states, saved_states, strict=True):
                state.assign(saved)
            for array, saved in zip(persistent, saved_persistent, strict=True):
                wp.copy(array, saved)

    def _grown_capacity(self, triangle_count):
        """Return the triangle reserve that holds ``triangle_count``: the present one, doubled until it does."""
        capacity = max(1, self.skin.capacity)
        while capacity < triangle_count:
            capacity *= 2
        return min(capacity, self.cutter.surface.components.size)

    def _grow_surface(self, triangle_count):
        """Replace contact and drawing storage only when the boundary outgrows it."""
        capacity = self._grown_capacity(triangle_count)
        surface = CutSurfaceContact.reserve_surface(self.cutter.surface, triangle_count, capacity)
        previous = self.contact
        contact = CutSurfaceContact(
            surface,
            self.state_0.particle_q,
            self.model.particle_inv_mass,
            ground_height=previous.ground_height,
            ground_stiffness=previous.ground_stiffness,
            piece_stiffness=previous.piece_stiffness,
            damping_ratio=previous.damping_ratio,
            search_radius=previous.search_radius,
            contact_thickness=previous.contact_thickness,
            reference_q=self._display_model.particle_q,
            node_components=self._node_components,
        )
        indices = wp.array(np.arange(surface.indices.size, dtype=np.int32), device=self.device)
        self.contact, self.skin, self.surface, self._render_indices = contact, contact, surface, indices
        # The FEM model, states, solver and sparse storage retain their addresses.
        # Only the graph's references to surface/contact buffers need replacing.
        self.graph = self._capture_physics_graph()

    def simulate(self):
        if self.neural:
            self._neural_frame(self.solver, self._free_balance)
            return
        self.solver.refresh_tangent(self.state_0.particle_q, self.sim_dt)
        self.holds.add_matrix(self.solver, self.sim_dt)
        for substep in range(self.args.substeps):
            current, following = (self.state_0, self.state_1) if substep % 2 == 0 else (self.state_1, self.state_0)
            forces = self.contact.evaluate(current.particle_q, current.particle_qd, self.sim_dt, piece_contact=True)
            self.holds.add_forces(current.particle_q, current.particle_qd, forces, self.sim_dt)
            self.solver.step(current, following, self.control, None, self.sim_dt, external_forces=forces)
            self.contact.project(current.particle_q, following.particle_q, following.particle_qd, self.sim_dt)
            self.volume_guard.apply(
                following.particle_q, following.particle_qd, self.sim_dt, previous_q=current.particle_q
            )
            self.contact.truncate(current.particle_q, following.particle_q, following.particle_qd, self.sim_dt)
        if self.args.substeps % 2:
            wp.copy(self.state_0.particle_q, self.state_1.particle_q)
            wp.copy(self.state_0.particle_qd, self.state_1.particle_qd)

    def reset(self):
        self.screen_cut.cancel()
        self.screen_sphere.cancel()
        self.screen_cylinder.cancel()
        self._sphere_clock = perf_counter()
        self._sphere_segment_start = None
        self._sphere_gesture = -1
        self.screen_pick.reset()
        self.connection_debug.invalidate()
        if self._hold_debug is not None:
            self._hold_debug.hide(self.viewer)
        self._hold_debug, self._hold_debug_revision = None, None
        self.holds = self._make_holds()
        self.cut_revision = 0
        # Surface pairs (vertex-triangle, edge-edge) that the neural solver dropped from full contact rows.
        self.dropped_pairs = (0, 0)
        self._release_body()
        source_count = len(self.reference_elements)
        self.cutter = LinearTetCut(
            self.reference_positions,
            self.reference_elements,
            fragment_capacity=self.args.fragment_capacity or source_count + max(4096, (source_count + 3) // 4),
            node_copies=self.args.node_copies,
            vertex_capacity=32,
            face_capacity=24,
            device=self.device,
        )
        self.cutter.prepare(patch_counts=(1,))
        self.cutter.prepare_sphere()
        pool = np.tile(self.reference_positions, (self.args.node_copies, 1))
        pool[:, 2] += self.args.drop_height
        q = wp.array(pool, dtype=wp.vec3, device=self.device)
        qd = wp.zeros_like(q)
        self._cut_positions = wp.empty_like(q)
        self.fragment_count = len(self.reference_elements)
        model, state = self._build_model(self.cutter.geometry, self.cutter.geometry.nodeindices, q, qd)
        self._staged_model, self._staged_state = self._build_model(
            self.cutter.geometry, self.cutter.geometry.nodeindices, q, qd
        )
        self._backup_model, self._backup_state = self._build_model(
            self.cutter.geometry, self.cutter.geometry.nodeindices, q, qd
        )
        surface_count = int(self.cutter.surface.count.numpy()[0])
        surface = CutSurfaceContact.reserve_surface(
            self.cutter.surface,
            surface_count,
            self.args.surface_capacity or max(2 * surface_count, surface_count + 256),
        )
        self._install_physics(model, state, surface)
        # Keep the display model bound: rebinding would clear cutting overlays
        # and UI callbacks. The viewer resizes the drawing storage as needed.
        self.sim_time, self.cut_revision = 0.0, 0
        self.last_cut_ms, self.last_geometry_ms, self.last_rebuild_ms = 0.0, 0.0, 0.0
        self.cut_error = ""

    def _release_body(self):
        """Let go of the cutter, the models, the solver and the recorded frame of the body before a reset.

        A reset builds all of them anew. Built while the old ones are still bound, the device held two
        bodies at once: the cutter alone is 3.6 GiB for the Baymax of this example. The recorded frame goes
        first: a solver, its balance and the contact have to outlive the graph that recorded their steps.
        SolverFEM and its model refer to each other, so the collector is run once for what the reference
        counts alone do not free.
        """
        self.graph = None
        for name in (
            "solver",
            "_free_balance",
            "contact",
            "volume_guard",
            "skin",
            "surface",
            "_render_indices",
            "control",
            "model",
            "state_0",
            "state_1",
            "_staged_model",
            "_staged_state",
            "_backup_model",
            "_backup_state",
            "_mechanical_components",
            "_node_components",
            "_cut_positions",
            "cutter",
        ):
            setattr(self, name, None)
        gc.collect()

    def _build_model(self, geometry, nodes, q, qd):
        return self._model_factory.build(
            geometry.parent,
            nodes,
            self.cutter.volume_fractions,
            self.cutter.mass_integrals,
            self.fragment_count,
            q,
            qd,
            capacity=self.cutter.capacity,
        )

    def cut(self, triangles):
        """Apply a finite screen-projected incision; leave a rejected edit unpublished."""
        return self._apply_edit(lambda positions: self.cutter.propose_triangles(positions, triangles))

    def cut_sphere(self, start, end, radius):
        """Remove the spherical tool's swept material; distances are in metres."""
        return self._apply_edit(lambda positions: self.cutter.propose_sphere(positions, start, end, radius))

    def cut_cylinder(self, start, end, radius):
        """Remove one straight, constant-radius cylinder; distances are in metres."""
        return self._apply_edit(lambda positions: self.cutter.propose_cylinder(positions, start, end, radius))

    def cut_cylinder_ray(self, origin, direction, radius):
        """Drill through the current material along a screen ray in one transaction."""
        self.skin.update_surface(self.state_0.particle_q)
        try:
            extent = self.cylinder_extent.query(self.skin.points, self._surface_count, origin, direction, radius)
        except ValueError as error:
            self.cut_error = f"Cut rejected: {error}"
            return False
        if extent is None:
            self.cut_error = ""
            return False
        return self.cut_cylinder(*extent, radius)

    def _consume_cylinder(self):
        request = self.screen_cylinder.consume()
        if request is not None:
            self.cut_cylinder_ray(*request)

    def _apply_edit(self, propose):
        start = perf_counter()
        published = False
        holds_staged = False
        previous_count, previous_surface_count = self.fragment_count, self._surface_count
        previous_surface_buffers = self.contact, self.skin, self.surface, self._render_indices, self.graph
        try:
            wp.copy(self._cut_positions, self.state_0.particle_q)
            diagnostics = propose(self._cut_positions)
            if not diagnostics["changed_parents"]:
                self.cutter.discard()
                self.cut_error = ""
                return False
            if not diagnostics["fragment_count"]:
                # Neither solver steps a body without material, and the neural one cannot be built for it.
                raise ValueError(
                    "the edit would remove all material of the body; use Reset body and cuts to start anew"
                )
            surface_count = diagnostics["triangle_count"]
            self.last_geometry_ms = 1000.0 * (perf_counter() - start)
            self._staged_state.assign(self.state_0)
            wp.launch(
                _clone_nodes,
                dim=self._pool_size,
                inputs=[
                    self.cutter.candidate.clone_sources,
                    self.cutter.candidate.clone_count,
                    self.state_0.particle_q,
                    self.state_0.particle_qd,
                    self._staged_state.particle_q,
                    self._staged_state.particle_qd,
                ],
                device=self.device,
            )
            self._model_factory.update(
                self._staged_model,
                self.cutter.pending_geometry.parent,
                self.cutter.candidate.nodes,
                self.cutter.volume_fractions,
                self.cutter.mass_integrals,
                diagnostics["fragment_count"],
            )
            holds_staged = True
            self.holds.stage_remap(self.cutter.pending_geometry, self.cutter.candidate.nodes, self.cutter.geometry)
            self._model_factory.copy_into(self._backup_model, self.model)
            self._backup_state.assign(self.state_0)
            published = True
            self._model_factory.copy_into(self.model, self._staged_model)
            self.state_0.assign(self._staged_state)
            self.state_1.assign(self._staged_state)
            if self.neural:
                replacement = self._rebuild_neural_physics(surface_count, diagnostics["clone_count"])
                self._count_dropped_pairs()
            else:
                self._update_mechanical_components(self.cutter.candidate.material_components)
                self.solver.refresh_component_scaling()
                self.solver.refresh_topology(
                    self.state_0.particle_q,
                    self.sim_dt,
                    element_sources=self.cutter.pending_geometry.source if self.args.streaming_topology else None,
                )
                if surface_count > self.contact.capacity:
                    self._grow_surface(surface_count)
                else:
                    self.contact.update_topology(self.cutter.surface, surface_count, self.state_0.particle_q)
            if self.device.is_cuda:
                wp.synchronize_device(self.device)
            self.cutter.commit()
            if self.neural:
                # The graph is replaced first: a solver and its balance of the free pieces have to outlive the
                # graph that recorded their steps.
                self.surface, self.skin, self._render_indices, solver, free_balance, self.graph = replacement
                self.solver, self._free_balance, self._balanced = solver, free_balance, True
            self.fragment_count, self._surface_count = diagnostics["fragment_count"], surface_count
            self.cut_revision += 1
        except (MemoryError, ValueError, RuntimeError) as error:
            self.cutter.discard()
            if holds_staged:
                self.holds.restore()
            self.contact, self.skin, self.surface, self._render_indices, self.graph = previous_surface_buffers
            if published:
                self._model_factory.copy_into(self.model, self._backup_model)
                self.state_0.assign(self._backup_state)
                self.state_1.assign(self._backup_state)
                if not self.neural:
                    # The neural solver and its graph were built for the model before the edit and stay in use.
                    self._update_mechanical_components(self.cutter.material_components)
                    self.solver.refresh_component_scaling()
                    self.solver.refresh_topology(self.state_0.particle_q, self.sim_dt)
                    self.contact.update_topology(self.cutter.surface, previous_surface_count, self.state_0.particle_q)
            self.fragment_count, self._surface_count = previous_count, previous_surface_count
            self.cut_error = rejection_message(error, self.cutter.geometry.capacity)
            return False
        self._release_empty_holds()
        self.last_cut_ms = 1000.0 * (perf_counter() - start)
        self.last_rebuild_ms = self.last_cut_ms - self.last_geometry_ms
        self.cut_error = ""
        return True

    def _release_empty_holds(self):
        """Release the holds whose material the accepted cut removed, with their markers.

        The cut disabled the anchors of such a hold. Left in place it would pull on nothing and still be
        counted: it would take a slot, keep its marker, and keep the momentum balance of the neural solver
        switched off, see :meth:`_gate_balance`. A grip that is being dragged ends its drag without a marker.
        A cut without a hold reads nothing back here.
        """
        if not self.holds.count:
            return
        for index in self.holds.release_empty():
            self.screen_pick.release(index)
            self._hold_revision += 1
        if self.screen_pick.active and self.holds.active is None:
            self.screen_pick.cancel()

    def _pick_cut_surface(self, origin, direction):
        self.skin.update_surface(self.state_0.particle_q)
        hit = self.surface_picker.pick(
            origin, direction, [(self.skin.points, self._render_indices, self._surface_count)]
        )
        return None if hit is None else hit[3]

    def _advance_sphere(self):
        now = perf_counter()
        # Avoid a long catch-up sweep after a paused debugger or blocked window.
        dt = min(now - self._sphere_clock, 0.1)
        self._sphere_clock = now
        if not self.screen_sphere.active:
            self._sphere_segment_start = None
            return
        if self._sphere_gesture != self.screen_sphere.gesture_id:
            self._sphere_gesture = self.screen_sphere.gesture_id
            self._sphere_segment_start = self.screen_sphere.center.copy()
            self._next_sphere_boundary()
            dt = 0.0
        segment = self.screen_sphere.advance(dt)
        if segment is not None:
            _, end, radius = segment
            boundary = self.tunnel_guide.distance(
                self.state_0.particle_q, self._sphere_segment_start, self.screen_sphere.direction
            )
            if boundary is None:
                boundary = self._next_sphere_boundary()
            # Existing tetrahedral faces set the update frequency, independent
            # of rendering FPS. Geometry still clips the current swept volume;
            # the guide neither deletes whole cells nor redirects the tunnel.
            if boundary is None or np.linalg.norm(end - self._sphere_segment_start) < boundary:
                return
            self.cut_sphere(self._sphere_segment_start, end, radius)
            self._sphere_segment_start = end.copy()
            if self.cut_error:
                self.screen_sphere.cancel()
            else:
                self._next_sphere_boundary()

    def _next_sphere_boundary(self):
        return self.tunnel_guide.next_boundary(
            self.cutter.geometry,
            self.state_0.particle_q,
            self._sphere_segment_start,
            self.screen_sphere.direction,
        )

    def _finish_sphere(self):
        """Publish the last partial cell at the displayed tip, without advancing."""
        start, end = self._sphere_segment_start, self.screen_sphere.center
        if start is not None and end is not None and np.linalg.norm(end - start) > self.cutter.tolerance:
            self.cut_sphere(start, end, self.screen_sphere.radius)
        self._sphere_segment_start = None

    def set_cutter_mode(self, mode):
        if mode not in ("line", "cylinder", "sphere"):
            raise ValueError("Cutter mode must be line, cylinder or sphere")
        self.screen_cut.cancel()
        self.screen_sphere.cancel()
        self.screen_cylinder.cancel()
        self.cutter_mode = mode
        self.screen_sphere.enabled = mode == "sphere"
        self.screen_cylinder.enabled = mode == "cylinder"
        self._sphere_clock = perf_counter()
        self._sphere_segment_start = None

    def _begin_pick(self, origin, direction):
        self.skin.update_surface(self.state_0.particle_q)
        hit = self.surface_picker.pick(
            origin, direction, [(self.skin.points, self._render_indices, self._surface_count)]
        )
        if hit is None:
            return None
        _, triangle, barycentric, point = hit
        if self.holds.begin(self.surface, self.cutter.geometry, triangle, barycentric, point, self.state_0.particle_q):
            self._hold_revision += 1
            return point
        return None

    def _move_pick(self, point):
        self.holds.move(point)

    def _finish_pick(self):
        self.holds.finish()

    def _remove_pick(self, index):
        removed = self.holds.remove(index)
        if removed:
            self._hold_revision += 1
        return removed

    def _cancel_pick(self):
        if hasattr(self, "holds"):
            self.holds.cancel()

    def clear_holds(self):
        self.screen_pick.reset()
        self.holds.clear()
        self._hold_revision += 1

    def step(self):
        self._consume_cylinder()
        self._advance_sphere()
        triangles = self.screen_cut.consume()
        if len(triangles):
            self.cut(triangles)
        if self.neural:
            self._gate_balance()
        if self.graph is None:
            self.simulate()
        else:
            wp.capture_launch(self.graph)
        self.sim_time += self.frame_dt

    def render(self):
        if self.viewer.is_paused():
            self._consume_cylinder()
            self._advance_sphere()
            if self.screen_cut.pending:
                self.cut(self.screen_cut.consume())
        self.skin.update_surface(self.state_0.particle_q)
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self._display_state)
        self.viewer.log_mesh(
            "baymax_linear_fem_cut",
            self.skin.points,
            self._render_indices,
            color=(0.93, 0.94, 0.97),
            hidden=self.connection_debug.hide_skin,
        )
        self.connection_debug.render(self.state_0.particle_q, self.cut_revision)
        if self.connection_debug.enabled:
            if self._hold_debug is None:
                self._hold_debug = HoldDebug(self.holds, self.device)
            revision = (self.cut_revision, self._hold_revision, self.holds.count)
            if revision != self._hold_debug_revision:
                self._hold_debug.rebuild(self.model.tet_indices, self.cutter.material_components, self.fragment_count)
                self._hold_debug_revision = revision
            self._hold_debug.render(self.viewer, self.state_0.particle_q)
        elif self._hold_debug is not None:
            self._hold_debug.hide(self.viewer)
        self.viewer.end_frame()

    def gui(self, ui):
        ui.text("Baymax: neural soft optimizer cutting" if self.neural else "Baymax: SolverFEM cutting")
        self.connection_debug.gui(ui)
        if self.connection_debug.enabled and self._hold_debug is not None:
            ui.text_wrapped("Green lines: individual grip anchors to their world targets.")
            if self._hold_debug.spanning_grips:
                grips = ", ".join(str(index + 1) for index in self._hold_debug.spanning_grips)
                ui.text_wrapped(
                    f"Holds spanning multiple pieces: {grips}. Release those green markers to free both sides."
                )
        modes = ("line", "cylinder", "sphere")
        changed, mode = ui.combo("Cutter", modes.index(self.cutter_mode), ["Line", "Cylinder", "Sphere"])
        if changed:
            self.set_cutter_mode(modes[mode])
        if self.cutter_mode == "cylinder":
            self.screen_cylinder.gui(ui)
        elif self.cutter_mode == "sphere":
            self.screen_sphere.gui(ui)
        else:
            self.screen_cut.gui(ui)
        self.screen_pick.gui(ui)
        if ui.button("Clear holds"):
            self.clear_holds()
        ui.text(f"Holds: {self.holds.count}/{self.holds.capacity}")
        if ui.button("Reset body and cuts"):
            self.reset()
        ui.text(f"Accepted cuts: {self.cut_revision}")
        iterations = "network iterations" if self.neural else "CG iterations"
        ui.text(f"Physics: {self.args.substeps} substeps, {self.args.solver_iterations} {iterations} each")
        if self.neural:
            if not self.args.self_collision:
                ui.text_wrapped("No self-contact: cut surfaces pass through each other. Start with --self-collision.")
            else:
                self._count_dropped_pairs()
                if any(self.dropped_pairs):
                    vertex_triangle, edge_edge = self.dropped_pairs
                    ui.text_wrapped(
                        f"Self-contact dropped {vertex_triangle} vertex-triangle and {edge_edge} edge-edge pairs "
                        "from full rows: the surface is not guarded there."
                    )
        elif self.contact.piece_stiffness:
            fraction = float(self.contact.collision_alpha.numpy()[0])
            unresolved = int(self.contact.collision_counters.numpy()[2])
            if unresolved:
                ui.text_wrapped(
                    "Self-contact stopped at overlapping or unresolved surfaces. Reset body and cuts to restart."
                )
            elif fraction < 0.999:
                ui.text(f"Contact limited the last step to {100.0 * fraction:.1f}% of its requested movement")
        if self.cut_revision:
            ui.text(f"Last cut: {self.last_cut_ms:.1f} ms")
        if self.cut_error:
            ui.text_wrapped(self.cut_error)

    def test_final(self):
        q, qd = self.state_0.particle_q.numpy(), self.state_0.particle_qd.numpy()
        if not np.isfinite(q).all() or not np.isfinite(qd).all():
            raise AssertionError("Linear FEM Baymax contains non-finite state")
        if self.neural:
            active = (self.model.particle_flags.numpy() & int(newton.ParticleFlags.ACTIVE)) != 0
            farthest = float(np.linalg.norm(q[active], axis=1).max())
            if farthest > SCENE_RADIUS:
                raise AssertionError(
                    f"Linear FEM Baymax left the scene: a particle is {farthest:.2f} m from the origin"
                )
            self._count_dropped_pairs()
            if any(self.dropped_pairs):
                raise AssertionError(
                    f"Contact rows of the neural solver overflowed: {self.dropped_pairs} surface pairs were dropped"
                )
        elif self.contact.piece_stiffness and int(self.contact.collision_counters.numpy()[2]):
            raise AssertionError("Linear FEM Baymax contains unresolved self-contact geometry")
        indices = self.model.tet_indices.numpy()[: self.fragment_count]
        corners = q[indices]
        gradients = (corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1) @ self.model.tet_poses.numpy()[
            : self.fragment_count
        ]
        if self.fragment_count and np.min(np.linalg.det(gradients)) <= 0.0:
            raise AssertionError("Linear FEM Baymax contains inverted material")

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.set_defaults(num_frames=1200)
        parser.add_argument("--cutter_mode", choices=("line", "cylinder", "sphere"), default="cylinder")
        parser.add_argument(
            "--cylinder_diameter_pixels", type=float, default=8.0, help="Cylinder entry diameter [framebuffer pixels]."
        )
        parser.add_argument("--sphere_speed", type=float, default=1.0, help="Held sphere advance [diameters/s].")
        cg, neural = DEFAULT_BUDGETS["cg"], DEFAULT_BUDGETS["neural"]
        parser.add_argument(
            "--solver",
            choices=tuple(DEFAULT_BUDGETS),
            default="cg",
            help="Time stepper of the cut body: SolverFEM with conjugate gradients, or the neural soft optimizer.",
        )
        parser.add_argument(
            "--substeps",
            type=int,
            default=None,
            help=f"Substeps per frame; left out, {cg[0]} for cg and {neural[0]} for neural.",
        )
        parser.add_argument(
            "--solver_iterations",
            type=int,
            default=None,
            help="Cap of CG iterations (cg) or network iterations (neural) per substep; "
            f"left out, {cg[1]} for cg and {neural[1]} for neural.",
        )
        parser.add_argument("--weights", type=Path, default=WEIGHTS, help="Network weights of the neural solver.")
        parser.add_argument(
            "--streaming_topology",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Update cut matrix entries in persistent GPU storage; disable to compare with sparse rebuilding.",
        )
        parser.add_argument("--young_modulus", type=float, default=25000.0, help="Elastic modulus [Pa].")
        parser.add_argument("--density", type=float, default=200.0, help="Material density [kg/m^3].")
        parser.add_argument(
            "--material_damping",
            type=float,
            default=0.1,
            help="Viscous material damping [Pa s]; the neural solver has none and ignores it.",
        )
        parser.add_argument("--linear_damping", type=float, default=5.0, help="Mass-proportional damping [1/s].")
        parser.add_argument("--drop_height", type=float, default=0.2, help="Initial clearance above the floor [m].")
        parser.add_argument("--gravity", type=float, default=9.81, help="Gravity magnitude [m/s^2].")
        parser.add_argument("--ground_stiffness", type=float, default=2.0e7, help="Surface floor penalty [N/m^3].")
        parser.add_argument(
            "--self-collision",
            action=argparse.BooleanOptionalAction,
            default=False,
            help="Enable contact between deformable surfaces and cut pieces (default: disabled). With --solver "
            "neural it is the self-contact of that solver, on a surface 0.75 mm under the cut faces.",
        )
        parser.add_argument(
            "--piece_contact_stiffness",
            type=float,
            default=2.0e7,
            help="Penalty with --self-collision and --solver cg [N/m^3]; zero disables self-contact response "
            "and safeguarding.",
        )
        parser.add_argument(
            "--contact_thickness",
            type=float,
            default=0.0005,
            help="Self-contact separation distance with --solver cg [m].",
        )
        parser.add_argument("--node_copies", type=int, default=4)
        parser.add_argument(
            "--fragment_capacity", type=int, default=0, help="Reserved material fragments; zero selects automatically."
        )
        parser.add_argument(
            "--surface_capacity",
            type=int,
            default=0,
            help="Initial boundary triangle reserve; grows automatically. Zero selects the initial size.",
        )
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    newton.examples.run(Example(viewer, args), args)
