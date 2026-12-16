# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The soft Baymax of the examples soft_baymax_neural and soft_baymax_cg: body, cutting tools, holds and panel.

Baymax falls under gravity and deforms against the floor. Cylinder is the
default cutter: left-click to drill through the body. Select Line and
left-drag, then release to make an incision. Select Sphere and hold the
left button to carve along the initial viewing direction. With
--cutter_mode none there is no cutting tool: the left button stays with
the camera and no memory is reserved for cuts.

Right-drag to lift material. Releasing the mouse leaves a spring hold at
a green marker. Middle-click a marker to release that hold, or use
Clear holds to release them all.

The original tetrahedral asset supplies a position-only elastic field. Cuts
partition its material into convex fragments and duplicate disconnected basis
nodes. Fragment volumes weight the original element energy; barycentric first
moments give the nodal masses. Contact and drawing use the actual material
boundary, including the new incision faces.
"""

import argparse
import gc
from pathlib import Path
from time import perf_counter

import newton
import newton.examples
import numpy as np
import warp as wp

from newton_solver_fem import CutModel, CutSurfaceContact, LinearTetCut, TetrahedralTunnelGuide, load_asset
from newton_solver_fem.examples._cut_debug_view import CutDebugView
from newton_solver_fem.examples._cut_diagnostics import rejection_message
from newton_solver_fem.examples._cylinder_extent import CylinderExtent
from newton_solver_fem.examples._hold_debug import HoldDebug
from newton_solver_fem.examples._screen_cut import ScreenCutTool
from newton_solver_fem.examples._screen_cylinder_cut import ScreenCylinderCutTool
from newton_solver_fem.examples._screen_pick import ScreenPickTool
from newton_solver_fem.examples._screen_sphere_cut import ScreenSphereCutTool
from newton_solver_fem.examples._surface_pick import SurfacePicker

# The final check fails when a point of the surface is farther than this from the origin [m]: sixteen times
# the height of the body at rest, 0.31 m, which starts above the origin.
SCENE_RADIUS = 5.0
# The final check fails when a point of the surface is deeper than this under a floor that has a stiffness [m]:
# the body at rest, 0.31 m high, then lies under the floor almost whole. While it lands, SolverFEM lets the body
# sink 0.25 m into the penalty floor at one substep and 74 mm at its default four; the lying one sinks 32 mm.
FLOOR_DEPTH = 0.3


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


def load_baymax():
    """Load the original filled Baymax mesh, rotated from Y-up to Z-up [m]."""

    asset = load_asset(str(Path(__file__).parent / "assets/tet_baymax.usda"))
    points = asset["vertices"].astype(np.float64)[:, (0, 2, 1)] * (1.0, -1.0, 1.0)
    points[:, 2] -= points[:, 2].min()
    return points, asset["tets"]


class SoftBaymax:
    """The body with its cutter, the cutting tools, the holds, the drawing, the panel and the final check.

    An example is a subclass that steps the body with its solver. It defines:

    * ``SOLVER`` and ``ITERATIONS``, the name of the solver and of its iterations in the panel, and
      ``SOLVER_PARTS``, the names of its attributes that are built for one body and let go with it;
    * ``_make_holds()``, which returns the ``MaterialHolds`` of the mouse;
    * ``_build_solver()``, which sets ``solver``, ``skin`` (the surface positions for drawing and picking) and
      ``graph`` (one frame recorded as a CUDA graph, or ``None``) for the model, state and surface in use;
    * ``simulate()``, which advances ``state_0`` by one frame;
    * ``_follow_cut(surface_count, clone_count)``, which makes the solver follow the model that a cut has just
      published, before the cutter commits it, and ``_revert_cut(surface_count)``, which undoes that for the
      model before the cut when the edit fails after all;
    * ``_gui_solver(ui)``, its lines of the panel, and ``_check_solver()``, its part of the final check.

    It may also override ``_finish_cut()``, called once the cutter has committed a cut, and ``_prepare_frame()``,
    called before every frame.

    ``material_damping`` is the viscous damping [Pa s] of the model's material.
    """

    @staticmethod
    def validate(args):
        """Raise ``ValueError`` for options that no body can be built or stepped with."""
        if min(args.substeps, args.solver_iterations, args.node_copies) < 1:
            raise ValueError("Substeps, solver iterations and node copies must be positive")
        nonnegative = args.drop_height, args.gravity, args.linear_damping, args.ground_stiffness
        if not np.isfinite((args.young_modulus, args.density, *nonnegative)).all():
            raise ValueError("Material, drop, damping and floor parameters must be finite")
        if args.young_modulus <= 0 or args.density <= 0 or min(nonnegative) < 0:
            raise ValueError("Material values must be positive and drop height, gravity, damping and floor nonnegative")

    def __init__(self, viewer, args, material_damping=0.0):
        self.validate(args)
        self.viewer, self.args = viewer, args
        self.device = wp.get_device()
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
            damping=material_damping,
        )
        self.viewer.set_model(self._display_model)
        if hasattr(viewer, "show_particles"):
            viewer.show_particles = False
        self.viewer.set_camera(pos=(1.0, -1.7, 0.95), pitch=-12.0, yaw=120.0)
        self.cutter_mode = args.cutter_mode
        # A cutting tool without a viewer takes no input and draws nothing: --cutter_mode none.
        tool_viewer = None if self.cutter_mode == "none" else viewer
        self.screen_cut = ScreenCutTool(
            tool_viewer,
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
            tool_viewer,
            self._display_model,
            begin=self._pick_cut_surface,
            finish=self._finish_sphere,
            can_start=lambda: not self.screen_pick.active and self.screen_cut.start is None,
            enabled=self.cutter_mode == "sphere",
            radius=args.sphere_radius,
        )
        self.screen_cylinder = ScreenCylinderCutTool(
            tool_viewer,
            self._display_model,
            begin=self._pick_cut_surface,
            can_start=lambda: not self.screen_pick.active and self.screen_cut.start is None,
            enabled=self.cutter_mode == "cylinder",
            radius=args.cylinder_radius,
        )
        self.connection_debug = CutDebugView(viewer, self.device, self._debug_topology)
        self._hold_debug = None
        self._hold_debug_revision = None
        self._hold_revision = 0
        self.reset()

    def _debug_topology(self):
        return self.cutter.geometry.arrays, self.cutter.material_components, self.model.tet_indices

    def _install_physics(self, model, state, surface):
        self.model, self.state_0, self.state_1 = model, state, model.state()
        self.state_1.assign(state)
        # Not named control: newton.examples.run hands that attribute to the viewer, which shows another model.
        self._control = model.control()
        self.surface = surface
        self._surface_count = int(surface.count.numpy()[0])
        # GL uploads indices once. Reserved triangles stay in the draw list;
        # inactive point triples collapse to zero until a cut activates them.
        self._render_indices = wp.array(np.arange(surface.indices.size, dtype=np.int32), device=self.device)
        self.holds.remap(self.cutter.geometry)
        self._build_solver()

    def _grown_capacity(self, triangle_count):
        """Return the triangle reserve that holds ``triangle_count``: the present one, doubled until it does."""
        capacity = max(1, self.skin.capacity)
        while capacity < triangle_count:
            capacity *= 2
        return min(capacity, self.cutter.surface.components.size)

    def reset(self):
        """Build the uncut body anew at its drop height, with a new cutter, new holds, models and solver.

        The display model stays bound to the viewer: binding it again would clear the overlays and the panel
        callbacks of the tools.
        """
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
        self._release_body()
        source_count = len(self.reference_elements)
        # Without tools the body keeps no fragments in reserve for cuts, and no edit is prepared.
        tools = self.cutter_mode != "none"
        reserve = max(4096, (source_count + 3) // 4) if tools else 0
        self.cutter = LinearTetCut(
            self.reference_positions,
            self.reference_elements,
            fragment_capacity=self.args.fragment_capacity or source_count + reserve,
            node_copies=self.args.node_copies,
            vertex_capacity=32,
            face_capacity=24,
            device=self.device,
        )
        if tools:
            self.cutter.prepare(patch_counts=(1,))
            self.cutter.prepare_sphere()
        pool = np.tile(self.reference_positions, (self.args.node_copies, 1))
        pool[:, 2] += self.args.drop_height
        q = wp.array(pool, dtype=wp.vec3, device=self.device)
        qd = wp.zeros_like(q)
        self._cut_positions = wp.empty_like(q)
        self.fragment_count = len(self.reference_elements)
        model, state = self._build_model(q, qd)
        self._staged_model, self._staged_state = self._build_model(q, qd)
        self._backup_model, self._backup_state = self._build_model(q, qd)
        surface_count = int(self.cutter.surface.count.numpy()[0])
        surface = CutSurfaceContact.reserve_surface(
            self.cutter.surface,
            surface_count,
            self.args.surface_capacity or max(2 * surface_count, surface_count + 256),
        )
        self._install_physics(model, state, surface)
        self.sim_time, self.cut_revision = 0.0, 0
        self.last_cut_ms, self.last_geometry_ms, self.last_rebuild_ms = 0.0, 0.0, 0.0
        self.cut_error = ""

    def _release_body(self):
        """Let go of the cutter, the models, the solver and the recorded frame of the body before a reset.

        A reset builds all of them anew. Built while the old ones are still bound, the device held two
        bodies at once: the cutter alone is 3.6 GiB for the Baymax of this example. The recorded frame goes
        first: a solver and what steps with it have to outlive the graph that recorded their steps.
        SolverFEM and its model refer to each other, so the collector is run once for what the reference
        counts alone do not free.
        """
        self.graph = None
        for name in (
            "solver",
            *self.SOLVER_PARTS,
            "skin",
            "surface",
            "_render_indices",
            "_control",
            "model",
            "state_0",
            "state_1",
            "_staged_model",
            "_staged_state",
            "_backup_model",
            "_backup_state",
            "_cut_positions",
            "cutter",
        ):
            setattr(self, name, None)
        gc.collect()

    def _build_model(self, q, qd):
        """Return a model and a state of the uncut body at the positions ``q`` [m] and velocities ``qd`` [m/s]."""
        geometry = self.cutter.geometry
        return self._model_factory.build(
            geometry.parent,
            geometry.nodeindices,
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

    def _finish_cut(self):
        """Called once the cutter has committed a cut: an example installs here what ``_follow_cut`` built."""

    def _apply_edit(self, propose):
        """Make the edit that ``propose`` asks of the cutter, or leave the body as it was; return whether it was made.

        ``propose(positions)`` passes the node positions [m] to one of the cutter's ``propose_*`` methods and
        returns its diagnostics. An edit that changes no element is dropped. Otherwise the model and the state
        of the cut body are staged, with the positions and velocities of the node copies, the model in use is
        backed up and the staged one published; then the solver follows (``_follow_cut``), the cutter commits
        and the example finishes (``_finish_cut``). A ``MemoryError``, ``ValueError`` or ``RuntimeError`` on
        the way puts the model, the states, the holds and the surface back, calls ``_revert_cut`` if the staged
        model was published and leaves the reason in ``cut_error``.
        """
        start = perf_counter()
        published = False
        holds_staged = False
        previous_count, previous_surface_count = self.fragment_count, self._surface_count
        previous_surface_buffers = self.skin, self.surface, self._render_indices, self.graph
        try:
            wp.copy(self._cut_positions, self.state_0.particle_q)
            diagnostics = propose(self._cut_positions)
            if not diagnostics["changed_parents"]:
                self.cutter.discard()
                self.cut_error = ""
                return False
            if not diagnostics["fragment_count"]:
                # No solver steps a body without material, and the neural one cannot be built for it.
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
            self._follow_cut(surface_count, diagnostics["clone_count"])
            if self.device.is_cuda:
                wp.synchronize_device(self.device)
            self.cutter.commit()
            self._finish_cut()
            self.fragment_count, self._surface_count = diagnostics["fragment_count"], surface_count
            self.cut_revision += 1
        except (MemoryError, ValueError, RuntimeError) as error:
            self.cutter.discard()
            if holds_staged:
                self.holds.restore()
            self.skin, self.surface, self._render_indices, self.graph = previous_surface_buffers
            if published:
                self._model_factory.copy_into(self.model, self._backup_model)
                self.state_0.assign(self._backup_state)
                self.state_1.assign(self._backup_state)
                self._revert_cut(previous_surface_count)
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
        counted: it would take a slot and keep its marker. A grip that is being dragged ends its drag without
        a marker. A cut without a hold reads nothing back here.
        """
        if not self.holds.count:
            return
        for index in self.holds.release_empty():
            self.screen_pick.release(index)
            self._hold_revision += 1
        if self.screen_pick.active and self.holds.active is None:
            self.screen_pick.cancel()

    def _pick(self, origin, direction):
        """Return (triangle, its weights, world point [m]) where the ray first meets the drawn surface, or None."""
        self.skin.update_surface(self.state_0.particle_q)
        return self.surface_picker.pick(origin, direction, self.skin.points, self._render_indices, self._surface_count)

    def _pick_cut_surface(self, origin, direction):
        hit = self._pick(origin, direction)
        return None if hit is None else hit[2]

    def _advance_sphere(self):
        """Advance a scripted sweep; interactive presses only preview until release."""
        now = perf_counter()
        # Avoid a long catch-up sweep after a paused debugger or blocked window.
        dt = min(now - self._sphere_clock, 0.1)
        self._sphere_clock = now
        if not self.screen_sphere.active or self.screen_sphere.resizing:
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
        """Commit the previewed sphere, or the final partial segment of a scripted sweep."""
        start, end = self._sphere_segment_start, self.screen_sphere.center
        if self.screen_sphere.resizing and end is not None:
            self.cut_sphere(end, end, self.screen_sphere.radius)
        elif start is not None and end is not None and np.linalg.norm(end - start) > self.cutter.tolerance:
            self.cut_sphere(start, end, self.screen_sphere.radius)
        self._sphere_segment_start = None

    def set_cutter_mode(self, mode):
        self.screen_cut.cancel()
        self.screen_sphere.cancel()
        self.screen_cylinder.cancel()
        self.cutter_mode = mode
        self.screen_sphere.enabled = mode == "sphere"
        self.screen_cylinder.enabled = mode == "cylinder"
        self._sphere_clock = perf_counter()
        self._sphere_segment_start = None

    def _begin_pick(self, origin, direction):
        hit = self._pick(origin, direction)
        if hit is None:
            return None
        triangle, barycentric, point = hit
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
        self.holds.cancel()

    def clear_holds(self):
        self.screen_pick.reset()
        self.holds.clear()
        self._hold_revision += 1

    def _apply_tools(self):
        """Make the cuts that the tools asked for since the last call."""
        self._consume_cylinder()
        self._advance_sphere()
        if self.screen_cut.pending:
            self.cut(self.screen_cut.consume())

    def _prepare_frame(self):
        """Called before every frame, after the cuts of the tools: an example sets here what its frame reads."""

    def step(self):
        self._apply_tools()
        self._prepare_frame()
        if self.graph is None:
            self.simulate()
        else:
            wp.capture_launch(self.graph)
        self.sim_time += self.frame_dt

    def render(self):
        if self.viewer.is_paused():
            self._apply_tools()
        self.skin.update_surface(self.state_0.particle_q)
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self._display_state)
        self.viewer.log_mesh(
            "soft_baymax",
            self.skin.points,
            self._render_indices,
            color=(0.93, 0.94, 0.97),
            hidden=self.connection_debug.hide_skin,
        )
        self.connection_debug.render(self.state_0.particle_q, self.cut_revision)
        if self.connection_debug.enabled:
            if self._hold_debug is None:
                self._hold_debug = HoldDebug(self.holds)
            revision = (self.cut_revision, self._hold_revision, self.holds.count)
            if revision != self._hold_debug_revision:
                self._hold_debug.rebuild(self.model.tet_indices, self.cutter.material_components, self.fragment_count)
                self._hold_debug_revision = revision
            self._hold_debug.render(self.viewer, self.state_0.particle_q)
        elif self._hold_debug is not None:
            self._hold_debug.hide(self.viewer)
        self.viewer.end_frame()

    def gui(self, ui):
        ui.text(f"Baymax: {self.SOLVER}")
        self.connection_debug.gui(ui)
        if self.connection_debug.enabled and self._hold_debug is not None:
            ui.text_wrapped("Green lines: individual grip anchors to their world targets.")
            if self._hold_debug.spanning_grips:
                grips = ", ".join(str(index + 1) for index in self._hold_debug.spanning_grips)
                ui.text_wrapped(
                    f"Holds spanning multiple pieces: {grips}. Release those green markers to free both sides."
                )
        if self.cutter_mode != "none":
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
        ui.text(f"Physics: {self.args.substeps} substeps, {self.args.solver_iterations} {self.ITERATIONS} each")
        self._gui_solver(ui)
        if self.cut_revision:
            ui.text(f"Last cut: {self.last_cut_ms:.1f} ms")
        if self.cut_error:
            ui.text_wrapped(self.cut_error)

    def test_final(self):
        q, qd = self.state_0.particle_q.numpy(), self.state_0.particle_qd.numpy()
        if not np.isfinite(q).all() or not np.isfinite(qd).all():
            raise AssertionError("Baymax contains non-finite state")
        surface = self.skin.update_surface(self.state_0.particle_q).numpy()[: 3 * self._surface_count]
        farthest, lowest = float(np.linalg.norm(surface, axis=1).max()), float(surface[:, 2].min())
        if farthest > SCENE_RADIUS:
            raise AssertionError(f"Baymax left the scene: a point of its surface is {farthest:.2f} m from the origin")
        if self.args.ground_stiffness and lowest < -FLOOR_DEPTH:
            raise AssertionError(f"Baymax is under the floor: its lowest point is {-lowest:.3f} m below it")
        self._check_solver()
        indices = self.model.tet_indices.numpy()[: self.fragment_count]
        corners = q[indices]
        gradients = (corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1) @ self.model.tet_poses.numpy()[
            : self.fragment_count
        ]
        if np.min(np.linalg.det(gradients)) <= 0.0:
            raise AssertionError("Baymax contains inverted material")

    @staticmethod
    def create_parser():
        """Return the parser of the options that both examples have; an example adds its own and its budgets."""
        parser = newton.examples.create_parser()
        parser.set_defaults(num_frames=1200)
        parser.add_argument(
            "--cutter_mode",
            choices=("line", "cylinder", "sphere", "none"),
            default="cylinder",
            help="Cutting tool at the start; none leaves the tools and their reserve of memory out.",
        )
        parser.add_argument(
            "--cylinder_radius",
            type=float,
            default=0.004,
            help="Initial cylinder radius [m], independent of camera depth.",
        )
        parser.add_argument("--sphere_radius", type=float, default=0.004, help="Initial sphere radius [m].")
        parser.add_argument("--substeps", type=int, help="Substeps per frame (default: %(default)s).")
        parser.add_argument(
            "--solver_iterations", type=int, help="Iterations of the solver per substep (default: %(default)s)."
        )
        parser.add_argument("--young_modulus", type=float, default=25000.0, help="Elastic modulus [Pa].")
        parser.add_argument("--density", type=float, default=200.0, help="Material density [kg/m^3].")
        parser.add_argument("--linear_damping", type=float, default=5.0, help="Mass-proportional damping [1/s].")
        parser.add_argument("--drop_height", type=float, default=0.2, help="Initial clearance above the floor [m].")
        parser.add_argument("--gravity", type=float, default=9.81, help="Gravity magnitude [m/s^2].")
        parser.add_argument("--ground_stiffness", type=float, default=2.0e7, help="Surface floor penalty [N/m^3].")
        parser.add_argument(
            "--self-collision",
            action=argparse.BooleanOptionalAction,
            default=False,
            help="Enable contact between deformable surfaces and cut pieces.",
        )
        parser.add_argument(
            "--node_copies", type=int, default=4, help="Reserved copies of every node, the original included."
        )
        parser.add_argument(
            "--fragment_capacity", type=int, default=0, help="Reserved material fragments; zero selects automatically."
        )
        parser.add_argument(
            "--surface_capacity",
            type=int,
            default=0,
            help="Initial boundary triangle reserve, which grows when a cut needs more; zero selects automatically.",
        )
        return parser
