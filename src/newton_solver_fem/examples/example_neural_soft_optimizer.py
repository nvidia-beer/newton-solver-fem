# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""A soft Baymax drops onto the floor and topples, stepped by a learned optimizer or by CG; the mouse lifts it.

Right-drag the body to lift it. Releasing the button leaves a spring hold at a green marker. Middle-click a
marker to release that hold, or use Clear holds to release them all.

The neural soft optimizer takes implicit Euler steps. In every step a small graph network proposes a fixed
number of descent updates on the incremental potential, and Divide and Truncate shortens each update so that
the surface does not pass through itself and no tetrahedron inverts. The bundled network weights,
assets/neural_soft_optimizer.npz, were trained by tools/train_neural_soft_optimizer.py.

Pass --solver cg to step the same body with SolverFEM, the reference solver: one linearised Newton step of
backward Euler per substep, solved by preconditioned conjugate gradients, without self-contact. Both solvers
get the same mesh, masses, material, penalty floor and damping coefficient c; over a step h SolverFEM scales
the velocity by 1 - c h and the potential of the neural solver by exp(-c h).

The holds are those of the cutting example, MaterialHolds on the surface, here on a patch of 0.03 m radius
that follows the pointer at no more than 0.5 m/s, with either solver. SolverFEM takes their springs and dampers
into its matrix and its forces. For the neural solver the energy of the springs is one more term of the
potential, and the momentum balance that keeps the free body from drifting along the floor is switched off
while a hold exists.

Three rules limit what a request does that the body cannot follow. In every substep the target of a hold is
drawn back to within reach of the body, so that at the positions the substep starts from the hold pulls with no
more than the weight of the body plus the force that accelerates it at 9.81 m/s^2; at the end of a frame up to
1.4 times that force was measured. A hold lets go when the body has drawn its target more than 0.05 m from its
request. The request of a grab goes down no further than the body is above the floor when it is grabbed. The
patch of a hold does not turn: a body that had turned by about 70 degrees under its hold had tetrahedra there
nearly flat with the neural solver and inverted with SolverFEM. docs/usage.md lists what was measured.

The panel shows the wall time that one frame of physics takes live, measured from the launch of the frame's
CUDA graph to the end of a device synchronisation. It is not the playback rate of a recording. Beside it the
panel shows for either solver how far the frame's last step is from the minimum of the incremental potential,
the springs of the holds included.

Run: python -m newton_solver_fem.examples neural_soft_optimizer
     python -m newton_solver_fem.examples neural_soft_optimizer --solver cg
"""

import argparse
import math
from collections import deque
from pathlib import Path
from time import perf_counter

import newton
import newton.examples
import numpy as np
import warp as wp

from newton_solver_fem import (
    IncrementalPotential,
    MaterialHolds,
    PlaneContact,
    SelfContact,
    SolverFEM,
    SolverNeuralSoftOptimizer,
    area_lumped_stiffness,
    boundary_faces,
    load_weights,
)
from newton_solver_fem.examples._screen_pick import ScreenPickTool
from newton_solver_fem.examples._surface_pick import SurfacePicker
from newton_solver_fem.examples.example_linear_fem_baymax_cut import load_baymax

# Substeps per frame and iterations per substep that a solver runs when the caller names none: network
# iterations for "neural", the cap of conjugate gradient iterations for "cg".
DEFAULT_BUDGETS = {"neural": (2, 5), "cg": (4, 30)}

WEIGHTS = Path(__file__).parent / "assets/neural_soft_optimizer.npz"
FRAME_DT = 1.0 / 60.0
POISSON_RATIO = 0.3

# Surface pairs are tracked within 10 mm and repelled within 1.5 mm; the capacities are the pairs kept per
# surface vertex and per surface edge.
SELF_CONTACT = SelfContact(query_radius=0.010, contact_radius=0.0015, vt_capacity=96, ee_capacity=160)

# Radius [m] of the surface patch that a hold grips; the patch keeps its shape and does not turn. With the
# 0.08 m of the cutting example too much of the head is a rigid cap: lifting the lying body by the head
# inverted tetrahedra with the reference solver, and with 0.04 m still when the request then jumped sideways.
# With 0.03 m the smallest det F of a lift by 0.3 m and a jump of 0.3 m sideways after it, in three directions,
# was 0.20 with the reference solver and 0.09 with the neural one. The targets of these runs followed at 1 m/s.
# det F is the determinant of the deformation gradient of a tetrahedron: 1 at rest, 0 flat, negative inverted.
HOLD_RADIUS = 0.03
# Largest speed [m/s] at which the target of a hold follows the pointer. With the 1 m/s of the cutting example
# a drag of the lying head by 0.125 m along the floor inverted tetrahedra with the reference solver for up to
# 7 frames in three of four directions; with 0.5 m/s the smallest det F of those four drags was 0.30.
HOLD_SPEED = 0.5
# The force limit of a hold is the weight of the body plus the force that accelerates it at this rate [m/s^2].
# The limit acts on the target at the positions a substep starts from, not on the force after the step.
HOLD_ACCELERATION = 9.81
# Distance [m] by which the body may draw the target of a hold away from its request before the hold lets go.
# The force limit lets the target follow a body that the hold cannot keep. A hold pressed on a foot of the
# falling body let go after 14 to 20 frames with the neural solver; without this rule the body left with the
# target in five of six runs, 2.2 to 3.6 m from the request within 300 frames.
HOLD_SLIP = 0.05

# Wall time [s] between two readings of the residual and the overflow counters, which copy from the device.
DIAGNOSTICS_PERIOD = 0.25
# Frames whose physics time is averaged for the panel.
TIMING_WINDOW = 60

# test_final checks the default scene at rest: Baymax has toppled and lies on the floor. Measured on CUDA with
# the reference solver: every vertex is slower than 0.1 m/s from frame 108 on; at frame 180 the fastest moves at
# 0.001 m/s, the lowest is at -0.23 mm and the body is 0.3105 m high (0.6325 m when upright). The neural solver
# gave the same lowest vertex and height in the runs that came to rest.
FLOOR_TOLERANCE = 0.002  # [m]
LYING_HEIGHT = (0.295, 0.326)  # [m]
REST_SPEED = 0.1  # [m/s]
# Frames over which test_final asks for rest, one second: no vertex was faster than REST_SPEED after any of
# them. One frame alone can catch a vertex that swings to and fro at the moment it turns. Measured on CUDA, the
# check passes from frame 167 on with the reference solver, from frame 151 on with the neural solver at its
# defaults and from frame 212 on without self-contact; over frames 121 to 180 the fastest vertex of the first
# two reached 0.030 and 0.027 m/s.
REST_WINDOW = 60
# The floor has no friction and gravity is vertical, so nothing pushes the body sideways, with any arguments.
# The centre of mass of the reference solver is 0.05 mm from its start at frame 180.
SIDEWAYS_TOLERANCE = 0.01  # [m]


@wp.kernel(enable_backward=False)
def _clear_entry(entry: int, values: wp.array[float]):
    values[entry] = 0.0


@wp.kernel(enable_backward=False)
def _largest_speed(qd: wp.array[wp.vec3], entry: int, values: wp.array[float]):
    wp.atomic_max(values, entry, wp.length(qd[wp.tid()]))


class Example:
    """The Baymax drop with either solver; one frame of physics is one CUDA graph, or eager steps on the CPU."""

    def __init__(self, viewer, args=None):
        args = newton.examples.default_args(self.create_parser()) if args is None else args
        if args.solver not in DEFAULT_BUDGETS:
            raise ValueError("The solver must be neural or cg")
        if min(args.substeps, args.iterations) < 0:
            raise ValueError("Substeps and iterations must be positive, or zero for the default of the solver")
        physical = [
            args.young_modulus,
            args.density,
            args.linear_damping,
            args.drop_height,
            args.gravity,
            args.ground_stiffness,
        ]
        if not np.isfinite(physical).all():
            raise ValueError("Material, damping, drop and floor parameters must be finite")
        if args.young_modulus <= 0 or args.density <= 0:
            raise ValueError("Young's modulus and density must be positive")
        if min(args.linear_damping, args.drop_height, args.gravity, args.ground_stiffness) < 0:
            raise ValueError("Damping, drop height, gravity and floor stiffness must be nonnegative")
        self.viewer, self.args = viewer, args
        self.device = wp.get_device()
        self.neural = args.solver == "neural"
        default_substeps, default_iterations = DEFAULT_BUDGETS[args.solver]
        self.substeps = args.substeps or default_substeps
        self.iterations = args.iterations or default_iterations
        self.frame_dt, self.sim_time = FRAME_DT, 0.0
        self.sim_dt = self.frame_dt / self.substeps

        points, elements = load_baymax()
        points[:, 2] += args.drop_height
        # The model stores single precision; masses, rest shapes and floor areas are taken from those positions.
        points = points.astype(np.float32).astype(np.float64)
        corners = points[elements]
        volumes = np.linalg.det(corners[:, 1:] - corners[:, :1]) / 6.0
        masses = np.zeros(len(points))
        np.add.at(masses, elements.ravel(), np.repeat(args.density * volumes / 4.0, 4))
        mu = args.young_modulus / (2.0 * (1.0 + POISSON_RATIO))
        lam = args.young_modulus * POISSON_RATIO / ((1.0 + POISSON_RATIO) * (1.0 - 2.0 * POISSON_RATIO))
        builder = newton.ModelBuilder()
        builder.add_particles(
            points.tolist(), np.zeros_like(points).tolist(), masses.tolist(), radius=[0.0] * len(points)
        )
        for element in elements.tolist():
            builder.add_tetrahedron(*element, k_mu=mu, k_lambda=lam, k_damp=0.0)
        # Drawn by the viewer; neither solver reads the shapes of the model.
        builder.add_ground_plane()
        self.model = builder.finalize(device=self.device)
        self.model.set_gravity((0.0, 0.0, -args.gravity))
        self.state_0 = self.model.state()

        surface = boundary_faces(elements)[0]
        self._surface_indices = wp.array(surface.ravel(), dtype=wp.int32, device=self.device)
        self._surface_count = len(surface)
        floor_stiffness = area_lumped_stiffness(points, surface, args.ground_stiffness)
        # The spring holds that the mouse leaves on the surface, as in the cutting example. The mouse handlers
        # write the arrays of the holds between two frames and the recorded frame reads them, so a grab records
        # nothing anew.
        self.holds = MaterialHolds(
            self.device,
            radius=HOLD_RADIUS,
            maximum_speed=HOLD_SPEED,
            maximum_force=float(masses.sum()) * (args.gravity + HOLD_ACCELERATION),
        )
        self.holds.set_tet_surface(elements, surface)
        # MaterialHolds.add_energy_gradient sums the energy of the holds [J] here; nothing reads it.
        self._hold_energy = wp.zeros(1, dtype=wp.float64, device=self.device)
        if self.neural:
            self.solver = SolverNeuralSoftOptimizer(
                self.model,
                load_weights(args.weights),
                dt=self.sim_dt,
                iterations=self.iterations,
                mass_damping=args.linear_damping,
                floor_stiffness=floor_stiffness,
                self_contact=SELF_CONTACT if args.self_collision else None,
                gradient_terms=(self._add_hold_gradient,),
                # The floor has no friction: without the balance the impulse that the fixed number of
                # iterations leaves along the floor makes the body drift. A hold pulls along the floor, so the
                # balance is gated off while one exists; see _gate_balance.
                balance_momentum=True,
            )
        else:
            self.solver = SolverFEM(
                self.model,
                dt=self.sim_dt,
                preconditioner_type="block_diag",
                solver_type="cg",
                linear_solver_maxiter=self.iterations,
                ground_plane=None,
                self_contact_ke=0.0,
                self_contact_kd=0.0,
                linear_damping=args.linear_damping,
                # The smooth elastic branch, which is the energy of the neural solver.
                min_stretch=-1.0,
                max_stretch=-1.0,
            )
            self.floor = PlaneContact(self.model.particle_q, surface, stiffness=args.ground_stiffness)
            self.floor_forces = wp.zeros(self.model.particle_count, dtype=wp.vec3, device=self.device)
            self.state_1 = self.model.state()
            self.control = self.model.control()
            # The potential that the neural solver descends, here without self-contact and only to report the
            # residual of a CG step in the measure of the neural solver. No step reads it.
            self._potential = IncrementalPotential(
                self.model, self.sim_dt, mass_damping=args.linear_damping, floor_stiffness=floor_stiffness
            )
            self._gradient = wp.zeros(self.model.particle_count, dtype=wp.vec3, device=self.device)

        # Wall time [ms] of the last frame of physics, and of the last frames for the mean in the panel.
        self.physics_ms = 0.0
        self._recent_ms = deque(maxlen=TIMING_WINDOW)
        # Speed [m/s] of the fastest vertex after each of the last REST_WINDOW frames, kept on the device for
        # test_final, and the number of frames stepped so far.
        self._fastest = wp.zeros(REST_WINDOW, dtype=float, device=self.device)
        self._frames = 0
        # Residual [N] at the last reading, and the surface pairs dropped from full detector rows so far.
        self.residual = math.nan
        self.dropped_pairs = (0, 0)
        # Detections so far whose pairs did not fit the detector's pair list; none of their pairs is dropped.
        self.pair_list_overflow = 0
        self._diagnostics_time = -math.inf
        self.graph = self._capture()

        self.viewer.set_model(self.model)
        if hasattr(viewer, "show_particles"):
            viewer.show_particles = False
        self.viewer.set_camera(pos=(1.0, -1.7, 0.95), pitch=-12.0, yaw=120.0)
        # Built after set_model, which drops the overlay callbacks registered before it.
        self.surface_picker = SurfacePicker(self.device)
        self.screen_pick = ScreenPickTool(
            viewer,
            self.model,
            begin=self._begin_pick,
            move=self._move_pick,
            finish=self._finish_pick,
            cancel=self._cancel_pick,
            remove=self._remove_pick,
        )
        # Of the grab in progress: the lowest height [m] that its request may take, see _begin_pick, and the
        # request [m] that the hold was given last.
        self._lowest_request = -math.inf
        self._request = np.zeros(3)
        # Per hold, the largest distance [m] that its target can have from its request unless the force limit
        # has moved it away, and the holds that let go so far. See _supervise_holds.
        self._lag_bound = np.zeros(self.holds.capacity)
        self.released_holds = 0

    def _add_hold_gradient(self, x, gradient):
        """Add the gradient [N] of the energy of the holds at ``x`` [m]: a gradient term of the neural solver."""
        self.holds.add_energy_gradient(x, self._hold_energy, gradient)

    def _gate_balance(self):
        """Let the neural solver balance its momentum along the floor exactly while no hold exists.

        The balance cancels the net force of a hold along the floor, so a held body could not be dragged. The
        gate is one integer on the device that the recorded frame reads; it is written here, between frames.
        """
        if self.neural:
            self.solver.balance_gate.fill_(0 if self.holds.count else 1)

    def _begin_pick(self, origin, direction):
        """Grab the surface where the ray from ``origin`` [m] along ``direction`` meets it.

        Returns the grabbed point [m], or ``None`` if the ray misses the body or all holds are in use. The
        request of the grab may then go down by no more than the lowest vertex is above the floor now, so that
        the body can follow it as a whole and is not pressed into the floor. The clearance is taken here,
        once: a body that turns, stretches or lands under the hold afterwards can still be pressed.
        """
        hit = self.surface_picker.pick(
            origin, direction, [(self.state_0.particle_q, self._surface_indices, self._surface_count)]
        )
        if hit is None:
            return None
        _, triangle, barycentric, point = hit
        began = self.holds.begin_surface(triangle, barycentric, point, self.state_0.particle_q)
        self._gate_balance()
        if not began:
            return None
        clearance = max(float(self.state_0.particle_q.numpy()[:, 2].min()), 0.0)
        self._lowest_request = float(point[2]) - clearance
        # The target of a new hold starts at its request, the grabbed point.
        self._request = np.array(point, dtype=np.float64)
        self._lag_bound[self.holds.active] = 0.0
        return point

    def _move_pick(self, point):
        """Give the grab in progress its request [m]: ``point``, at no less than the lowest height it may take.

        The pick tool calls this only during a grab. The length of the move is added to the bound of
        ``_supervise_holds``.
        """
        request = np.array(point, dtype=np.float64)
        request[2] = max(request[2], self._lowest_request)
        self._lag_bound[self.holds.active] += float(np.linalg.norm(request - self._request))
        self._request = request
        self.holds.move(request)

    def _finish_pick(self):
        # The pick tool takes the marker of the hold from its target after this call: the marker goes where
        # the request was kept, not where the pointer was.
        self.screen_pick.target = self._request.copy()
        self.holds.finish()

    def _cancel_pick(self):
        self.holds.cancel()
        self._gate_balance()

    def _remove_pick(self, index):
        removed = self.holds.remove(index)
        if removed:
            # MaterialHolds moved its last hold into the slot of the removed one.
            self._lag_bound[index] = self._lag_bound[self.holds.count]
        self._gate_balance()
        return removed

    def clear_holds(self):
        """Release every hold and remove its marker."""
        self.screen_pick.reset()
        self.holds.clear()
        self._gate_balance()

    def _supervise_holds(self):
        """Let go of every hold whose target the body has drawn more than ``HOLD_SLIP`` [m] from its request.

        Called after every frame, outside the timed physics. While a hold exists it reads the requests and
        the targets of the holds back from the device, two arrays of ``holds.capacity`` points.

        The force limit keeps the target of a hold within its reach of the grip, so a body that the hold
        cannot keep draws the target after it, away from the request. Nothing else takes a target away from
        its request: the advance of a substep brings it closer, and a move of the request adds at most its
        length. ``_lag_bound`` is therefore the largest distance [m] that the target can have from its
        request unless the limit has moved it away: zero at the press, plus the length of every move of the
        request, and never more than the distance read here. A target that is more than ``HOLD_SLIP`` beyond
        its bound was drawn that far by the body. The hold then lets go: a grab in progress is cancelled, a
        finished hold is removed with its marker, and ``released_holds`` counts it. ``MaterialHolds`` removes
        no finished hold during a grab; such a hold lets go after the frame in which the grab has ended, if
        it is still that far.
        """
        holds = self.holds
        count = holds.count
        if not count:
            return
        lags = holds.driven.numpy()[:count].astype(np.float64) - holds.requested.numpy()[:count]
        lags = np.linalg.norm(lags, axis=1)
        bounds = self._lag_bound[:count]
        overloaded = np.flatnonzero(lags > bounds + HOLD_SLIP)
        np.minimum(bounds, lags, out=bounds)
        # From the last hold down: the grab in progress is the last one, and a removal moves the last hold,
        # which was judged before, into the freed slot.
        for index in overloaded[::-1].tolist():
            if index == holds.active:
                self.screen_pick.cancel()
            elif self._remove_pick(index):
                markers = self.screen_pick.pins
                markers[index] = markers[-1]
                markers.pop()
            else:
                continue
            self.released_holds += 1

    def _capture(self):
        """Record one frame of physics as a CUDA graph without advancing the state; ``None`` on the CPU."""
        if not self.device.is_cuda:
            return None
        if not self.neural:
            # SolverFEM lays out its sparse matrix at the first tangent refresh and allocates the workspace of
            # its linear solver in the first step; a recording may contain neither. The neural solver allocates
            # and compiles everything at construction.
            start = self.model.state()
            start.assign(self.state_0)
            self.simulate()
            self.state_0.assign(start)
            self.solver.reset(self.state_0)
        with wp.ScopedCapture(device=self.device) as capture:
            self.simulate()
        return capture.graph

    def simulate(self):
        """Advance ``state_0`` by one frame: ``substeps`` steps of ``sim_dt`` [s]."""
        if self.neural:
            for _ in range(self.substeps):
                # The targets of the holds follow the mouse at a limited speed and force, once per substep.
                self.holds.advance_targets(self.sim_dt, self.state_0.particle_q)
                self.solver.step(self.state_0, self.state_0, None, None, self.sim_dt)
            return
        # The tangent stiffness at the start of the frame serves all its substeps, as in the cutting example;
        # the floor rows follow the vertices that are below the floor at the start of each substep. The holds
        # add their springs and dampers to the matrix once per frame and their forces in every substep, where
        # their targets advance.
        self.solver.refresh_tangent(self.state_0.particle_q, self.sim_dt)
        self.floor.reset_matrix()
        self.holds.add_matrix(self.solver, self.sim_dt)
        # The substeps alternate between the two states and the last one writes state_0, so that state_1 is
        # left with the state before the last substep, which the residual needs: an odd number starts from a
        # copy in state_1.
        if self.substeps % 2:
            wp.copy(self.state_1.particle_q, self.state_0.particle_q)
            wp.copy(self.state_1.particle_qd, self.state_0.particle_qd)
        for substep in range(self.substeps):
            forward = (self.substeps - substep) % 2 == 0
            current, following = (self.state_0, self.state_1) if forward else (self.state_1, self.state_0)
            self.floor.add_matrix(self.solver, current.particle_q, self.sim_dt)
            self.floor_forces.zero_()
            self.floor.add_forces(current.particle_q, current.particle_qd, self.floor_forces, self.sim_dt)
            self.holds.add_forces(current.particle_q, current.particle_qd, self.floor_forces, self.sim_dt)
            self.solver.step(current, following, self.control, None, self.sim_dt, external_forces=self.floor_forces)

    def step(self):
        # Work that drawing queued on the device is not physics.
        wp.synchronize_device(self.device)
        start = perf_counter()
        if self.graph is None:
            self.simulate()
        else:
            wp.capture_launch(self.graph)
        wp.synchronize_device(self.device)
        self.physics_ms = 1.0e3 * (perf_counter() - start)
        self._recent_ms.append(self.physics_ms)
        self.sim_time += self.frame_dt
        # The speed of the fastest vertex after this frame, for test_final; after the timing and not read back.
        entry = self._frames % REST_WINDOW
        wp.launch(_clear_entry, 1, [entry], [self._fastest], device=self.device)
        inputs = [self.state_0.particle_qd, entry]
        wp.launch(_largest_speed, self.model.particle_count, inputs, [self._fastest], device=self.device)
        self._frames += 1
        self._supervise_holds()

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_mesh("baymax", self.state_0.particle_q, self._surface_indices, color=(0.93, 0.94, 0.97))
        self.viewer.end_frame()

    def _read_diagnostics(self):
        """Read the residual [N] of the last step and count the surface pairs dropped since the last reading.

        For the neural solver the detections whose pairs did not fit the pair list are read as well. The
        residual is the root mean square over the free vertices of ``|dG/dX_i|`` [N], with G the incremental
        potential of the last substep at the state it ended in. The neural solver reports it with its
        self-contact penalty. For cg it is evaluated here on the same potential without self-contact, between
        the states before and after that substep. Its damping factor exp(-c h) is not the 1 - c h of SolverFEM;
        with that, the tolerance of CG and rounding, about 1e-4 N remain in free fall at four substeps. For
        both solvers G includes the energy of the springs of the holds, with their targets where the last
        substep left them; the dampers that the holds have with cg are not part of it.
        """
        if self.neural:
            self.residual = self.solver.residual()
            vertex_triangle, edge_edge = self.solver.contact_overflow()
            self.dropped_pairs = (self.dropped_pairs[0] + vertex_triangle, self.dropped_pairs[1] + edge_edge)
            self.pair_list_overflow = self.solver.pair_list_overflow()
            return
        self._potential.begin_step(self.state_1.particle_q, self.state_1.particle_qd)
        self._potential.gradient(self.state_0.particle_q, self._gradient)
        self._add_hold_gradient(self.state_0.particle_q, self._gradient)
        gradient = self._gradient.numpy()[self._potential.fixed.numpy() == 0].astype(np.float64)
        self.residual = math.sqrt(float(np.sum(gradient * gradient)) / max(len(gradient), 1))

    def sideways_drift(self):
        """Return the horizontal distance [m] of the centre of mass from where the model placed it."""
        mass = self.model.particle_mass.numpy().astype(np.float64)
        moved = self.state_0.particle_q.numpy().astype(np.float64) - self.model.particle_q.numpy()
        return float(np.hypot(*(mass @ moved)[:2])) / float(mass.sum())

    def gui(self, ui):
        if self.neural:
            contact = "with" if self.args.self_collision else "without"
            ui.text(f"Baymax: neural soft optimizer, {contact} self-contact")
            ui.text(f"Physics: {self.substeps} substeps, {self.iterations} network iterations each")
        else:
            ui.text("Baymax: SolverFEM, the reference solver")
            ui.text(f"Physics: {self.substeps} substeps, up to {self.iterations} CG iterations each")
        if self._recent_ms:
            launch = "eager steps" if self.graph is None else "one CUDA graph"
            ui.text(f"Live physics: {np.mean(self._recent_ms):.2f} ms per 1/60 s frame ({launch}, synchronised)")
            now = perf_counter()
            if now - self._diagnostics_time >= DIAGNOSTICS_PERIOD:
                self._diagnostics_time = now
                self._read_diagnostics()
            ui.text(f"Residual of the last step: {self.residual:.2e} N")
        self.screen_pick.gui(ui)
        if ui.button("Clear holds"):
            self.clear_holds()
        ui.text(f"Holds: {self.holds.count}/{self.holds.capacity}")
        if self.released_holds:
            ui.text_wrapped(
                f"Holds that let go: {self.released_holds}. The body drew each more than "
                f"{100.0 * HOLD_SLIP:.0f} cm from its request."
            )
        if any(self.dropped_pairs):
            ui.text_wrapped(
                f"Contact rows overflowed: {self.dropped_pairs[0]} vertex-triangle and {self.dropped_pairs[1]} "
                "edge-edge pairs were dropped; they are neither kept apart nor repelled."
            )
        if self.pair_list_overflow:
            ui.text_wrapped(
                f"Detections beyond the pair list: {self.pair_list_overflow}. No pair is dropped; the contact "
                "kernels read the rows and take longer."
            )

    def test_final(self):
        """Check that the body of the default scene lies at rest on the floor, as it does after 180 frames.

        A finite state, tetrahedra that are not inverted, a centre of mass that did not move sideways and
        contact rows that kept every pair are asked of any scene; rest and the lying height belong to the
        default one. Rest is judged over the last ``REST_WINDOW`` frames that ``step`` advanced: no vertex was
        faster than ``REST_SPEED`` after any of them. Detections whose pairs did not fit the pair list are
        printed and fail nothing: no pair is dropped then.
        """
        q, qd = self.state_0.particle_q.numpy(), self.state_0.particle_qd.numpy()
        if not np.isfinite(q).all() or not np.isfinite(qd).all():
            raise AssertionError("Baymax contains non-finite state")
        corners = q[self.model.tet_indices.numpy()]
        gradients = (corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1) @ self.model.tet_poses.numpy()
        if np.min(np.linalg.det(gradients)) <= 0.0:
            raise AssertionError("Baymax contains an inverted tetrahedron")
        sideways = self.sideways_drift()
        if sideways > SIDEWAYS_TOLERANCE:
            raise AssertionError(f"Baymax travelled {sideways:.3f} m sideways on a floor without friction")
        # The fastest vertex now and after each of the last REST_WINDOW frames, or of all frames of a shorter run.
        speed = max(float(np.linalg.norm(qd, axis=1).max()), float(self._fastest.numpy().max()))
        if speed > REST_SPEED:
            raise AssertionError(
                f"Baymax has not come to rest: its fastest vertex moved at {speed:.3f} m/s in the last "
                f"{min(self._frames, REST_WINDOW)} frames"
            )
        lowest = float(q[:, 2].min())
        if abs(lowest) > FLOOR_TOLERANCE:
            raise AssertionError(f"The lowest vertex of Baymax is {1.0e3 * lowest:+.2f} mm from the floor")
        height = float(q[:, 2].max()) - lowest
        if not LYING_HEIGHT[0] <= height <= LYING_HEIGHT[1]:
            raise AssertionError(f"Baymax lies {height:.4f} m high, outside {LYING_HEIGHT} m")
        if self.neural:
            self._read_diagnostics()
            if any(self.dropped_pairs):
                raise AssertionError(f"Contact rows overflowed: {self.dropped_pairs} surface pairs were dropped")
            if self.pair_list_overflow:
                print(f"Detections beyond the pair list: {self.pair_list_overflow}; no pair was dropped.")

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.set_defaults(num_frames=600)
        neural, cg = DEFAULT_BUDGETS["neural"], DEFAULT_BUDGETS["cg"]
        parser.add_argument(
            "--solver",
            choices=tuple(DEFAULT_BUDGETS),
            default="neural",
            help="Time stepper: the neural soft optimizer, or SolverFEM with conjugate gradients as the reference.",
        )
        parser.add_argument(
            "--substeps",
            type=int,
            default=0,
            help=f"Substeps per frame; zero selects {neural[0]} for neural and {cg[0]} for cg.",
        )
        parser.add_argument(
            "--iterations",
            type=int,
            default=0,
            help="Network iterations (neural) or the cap of CG iterations (cg) per substep; "
            f"zero selects {neural[1]} for neural and {cg[1]} for cg.",
        )
        parser.add_argument(
            "--self-collision",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Keep the surface from passing through itself; neural solver only (default: enabled).",
        )
        parser.add_argument("--weights", type=Path, default=WEIGHTS, help="Network weights of the neural solver.")
        parser.add_argument("--young_modulus", type=float, default=25000.0, help="Elastic modulus [Pa].")
        parser.add_argument("--density", type=float, default=200.0, help="Material density [kg/m^3].")
        parser.add_argument("--linear_damping", type=float, default=5.0, help="Mass-proportional damping [1/s].")
        parser.add_argument("--drop_height", type=float, default=0.2, help="Initial clearance above the floor [m].")
        parser.add_argument("--gravity", type=float, default=9.81, help="Gravity magnitude [m/s^2].")
        parser.add_argument("--ground_stiffness", type=float, default=2.0e7, help="Surface floor penalty [N/m^3].")
        return parser


def main():
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    example = Example(viewer, args)
    newton.examples.run(example, args)


if __name__ == "__main__":
    main()
