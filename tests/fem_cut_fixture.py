# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Headless SolverFEM fixture for cut topology, contact, volume and rollback tests."""

import numpy as np
import warp as wp
from newton.viewer import ViewerNull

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


class FEMCutFixture(SoftBaymax):
    """Exercise persistent sparse updates on the same cutting model as the neural scene."""

    SOLVER, ITERATIONS = "SolverFEM", "CG iterations"
    SOLVER_PARTS = ("volume_guard", "_mechanical_components", "_node_components")

    def __init__(self, viewer, *, full_resolution=False, fragment_capacity=64, surface_capacity=None):
        if not isinstance(viewer, ViewerNull):
            raise TypeError("FEM cutting tests require a null viewer")
        args = SoftBaymax.create_parser().parse_args([])
        args.substeps, args.solver_iterations = 4, 30
        args.self_collision = full_resolution
        if not full_resolution:
            args.drop_height = 1.0
            args.linear_damping = args.ground_stiffness = 0.0
            args.fragment_capacity = fragment_capacity
            if surface_capacity is not None:
                args.surface_capacity = surface_capacity
        super().__init__(viewer, args, material_damping=0.1 if full_resolution else 0.0)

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
            piece_stiffness=2.0e7 if self.args.self_collision else 0.0,
            contact_thickness=0.0005,
            reference_q=self._display_model.particle_q,
            node_components=self._node_components,
        )
        self.solver.refresh_tangent(self.state_0.particle_q, self.sim_dt)

    def _update_mechanical_components(self, components):
        # Component labels must match the new elements before the geometry transaction commits.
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

    def _follow_cut(self, surface_count, clone_count):
        """Update the labels of the pieces, the matrix and the contact for the model that a cut has published."""
        self._update_mechanical_components(self.cutter.candidate.material_components)
        self.solver.refresh_component_scaling()
        self.solver.refresh_topology(
            self.state_0.particle_q,
            self.sim_dt,
            element_sources=self.cutter.pending_geometry.source,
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
            self.solver.step(current, following, self._control, None, self.sim_dt, external_forces=forces)
            self.contact.project(current.particle_q, following.particle_q, following.particle_qd, self.sim_dt)
            self.volume_guard.apply(
                following.particle_q, following.particle_qd, self.sim_dt, previous_q=current.particle_q
            )
            self.contact.truncate(current.particle_q, following.particle_q, following.particle_qd, self.sim_dt)
        if self.args.substeps % 2:
            wp.copy(self.state_0.particle_q, self.state_1.particle_q)
            wp.copy(self.state_0.particle_qd, self.state_1.particle_qd)

    def _check_solver(self):
        if self.contact.piece_stiffness and int(self.contact.collision_counters.numpy()[2]):
            raise AssertionError("Baymax contains unresolved self-contact geometry")
