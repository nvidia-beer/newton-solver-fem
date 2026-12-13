# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""A soft Baymax stepped by SolverFEM with conjugate gradients; cut it and lift it with the mouse.

The left button cuts with the tool of --cutter_mode, right-drag lifts material and leaves a hold, middle-click
releases it; _soft_baymax.py describes the scene, the tools and the holds.

SolverFEM takes one linearised step of backward Euler per substep, solved by preconditioned conjugate
gradients. The tangent stiffness of the start of a frame serves all its substeps and takes the springs of the
holds into its matrix. The floor and, with --self-collision, the surfaces of the body and of its cut pieces
are a penalty on the actual surface, followed by a projection and a limit on the step that keeps the surface
from passing through itself. After an accepted cut the matrix entries of the changed elements are updated in
place. Nothing is trained: the solver has no weights.

Run: python -m newton_solver_fem.examples soft_baymax_cg
     python -m newton_solver_fem.examples soft_baymax_cg --self-collision
"""

import argparse

import newton.examples
import numpy as np
import warp as wp

from newton_solver_fem import CutSurfaceContact, CutVolumeGuard, MaterialHolds, SolverFEM
from newton_solver_fem.examples._soft_baymax import SoftBaymax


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


# Asked by the examples menu after this example is chosen there: (question, arguments if yes, arguments if no).
MENU_QUESTIONS = (
    ("With self-collision", ["--self-collision"], []),
    ("With cutting tools", [], ["--cutter_mode", "none"]),
)


class Example(SoftBaymax):
    """The soft Baymax stepped by SolverFEM with conjugate gradients."""

    SOLVER, ITERATIONS = "SolverFEM", "CG iterations"
    SOLVER_PARTS = ("volume_guard", "_mechanical_components", "_node_components")

    def __init__(self, viewer, args):
        super().__init__(viewer, args, material_damping=args.material_damping)

    @property
    def contact(self):
        """The contact of the surface with the floor and with itself; it places the surface and so is the skin."""
        return self.skin

    def _make_holds(self):
        """Build the holds of the mouse; the solver takes their springs into its matrix."""
        return MaterialHolds(self.device)

    def _build_solver(self):
        model = self.model
        self.solver = SolverFEM(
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
            self.solver.prepare_tetrahedral_updates(len(self.reference_positions))
        self._mechanical_components = wp.clone(self.cutter.material_components)
        self._node_components = wp.empty(model.particle_count, dtype=int, device=self.device)
        self._update_mechanical_components(self.cutter.material_components)
        self.solver.prepare_component_scaling(self._node_components, model.tet_count)
        self.volume_guard = CutVolumeGuard(model, components=self._mechanical_components)
        self.skin = CutSurfaceContact(
            self.surface,
            self.state_0.particle_q,
            model.particle_inv_mass,
            ground_stiffness=self.args.ground_stiffness,
            piece_stiffness=self.args.piece_contact_stiffness if self.args.self_collision else 0.0,
            contact_thickness=self.args.contact_thickness,
            reference_q=self._display_model.particle_q,
            node_components=self._node_components,
        )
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

    def _grow_surface(self, triangle_count):
        """Replace contact and drawing storage only when the boundary outgrows it."""
        capacity = self._grown_capacity(triangle_count)
        surface = CutSurfaceContact.reserve_surface(self.cutter.surface, triangle_count, capacity)
        previous = self.contact
        self.skin = CutSurfaceContact(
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
        self.surface = surface
        self._render_indices = wp.array(np.arange(surface.indices.size, dtype=np.int32), device=self.device)
        # The FEM model, states, solver and sparse storage retain their addresses.
        # Only the graph's references to surface/contact buffers need replacing.
        self.graph = self._capture_physics_graph()

    def _follow_cut(self, surface_count, clone_count):
        """Update the labels of the pieces, the matrix and the contact for the model that a cut has published."""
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

    def _revert_cut(self, surface_count):
        """Update the labels, the matrix and the contact again, for the model and surface before the cut."""
        self._update_mechanical_components(self.cutter.material_components)
        self.solver.refresh_component_scaling()
        self.solver.refresh_topology(self.state_0.particle_q, self.sim_dt)
        self.contact.update_topology(self.cutter.surface, surface_count, self.state_0.particle_q)

    def simulate(self):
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

    def _gui_solver(self, ui):
        if not self.contact.piece_stiffness:
            return
        fraction = float(self.contact.collision_alpha.numpy()[0])
        if int(self.contact.collision_counters.numpy()[2]):
            ui.text_wrapped(
                "Self-contact stopped at overlapping or unresolved surfaces. Reset body and cuts to restart."
            )
        elif fraction < 0.999:
            ui.text(f"Contact limited the last step to {100.0 * fraction:.1f}% of its requested movement")

    def _check_solver(self, q):
        if self.contact.piece_stiffness and int(self.contact.collision_counters.numpy()[2]):
            raise AssertionError("Baymax contains unresolved self-contact geometry")

    @staticmethod
    def create_parser():
        parser = SoftBaymax.create_parser()
        parser.set_defaults(substeps=4, solver_iterations=30)
        parser.add_argument(
            "--streaming_topology",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Update cut matrix entries in persistent GPU storage; disable to compare with sparse rebuilding.",
        )
        parser.add_argument("--material_damping", type=float, default=0.1, help="Viscous material damping [Pa s].")
        parser.add_argument(
            "--piece_contact_stiffness",
            type=float,
            default=2.0e7,
            help="Penalty with --self-collision [N/m^3]; zero disables self-contact response and safeguarding.",
        )
        parser.add_argument(
            "--contact_thickness", type=float, default=0.0005, help="Self-contact separation distance [m]."
        )
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    newton.examples.run(Example(viewer, args), args)
