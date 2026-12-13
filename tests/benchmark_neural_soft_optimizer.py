# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Measure at which physics time per frame SolverFEM and the neural soft optimizer reach which accuracy.

The scene is the uncut Baymax drop of the cutting example: the tetrahedral Baymax starts 0.2 m above a
frictionless penalty floor, falls, lands and settles during frames of 1/60 s. Every solver integrates the same
equations of motion: the stable Neo-Hookean solid on its smooth branch, lumped masses, gravity,
mass-proportional damping and the area-lumped floor penalty. One difference remains: SolverFEM keeps
J = max(J, 0.01) in its elastic law with the stretch clamp off; measured, it moves its rows by 0.08 mm in
the mean error.

The scene is one the bundled network was trained on: 5 of the 12 mesh slots of its training are this Baymax,
and the ranges of its training scenes are centred on this drop. The table says nothing about a mesh or a
material the network has not seen.

The reference is symplectic Euler on the potential energy with a step well below its stability limit. Before
anything is compared with it, it is checked against a run of twice the step and against the analytic damped
free fall; the benchmark stops if either check fails. The reference has no self-contact and passes through
itself after the landing; the check counts its surface vertices inside a tetrahedron they do not belong to.

A configuration ``<substeps>:<iterations>`` gives the substeps per frame and the iterations per substep.

- ``cg`` is SolverFEM, one linearised step of backward Euler per substep, with at most that many CG
  iterations. Its elastic tangent is refreshed at every substep or once per frame (``--tangent``).
- ``neural`` is the neural soft optimizer, implicit Euler with that many network iterations. Its updates are
  applied whole, truncated against inversion, or truncated against inversion and self-contact (``--modes``).
  Only the mode ``none`` integrates the model of the reference. The modes ``guard`` and ``contact`` forbid
  the inversion and the self-penetration that the reference has: they are runs of another model, their
  distance to the reference is not a solver error alone, and they are left out of the comparison.
- ``neural <substeps>:<iterations> none, solved step`` (``--solved``) is the mode ``none`` with enough
  iterations to solve the implicit Euler step, one row per substep count of the neural rows. Its error is the
  error of the scheme at that step size. A neural row with a smaller error than the solved step of its
  substep count is under-converged, not more accurate: its lag cancels part of the error of the scheme.
- ``cg-shipped`` (``--shipped``) is the physics of the cutting example itself with its defaults. It is another
  model of the same drop: its floor is the projected surface contact of the example, and it has a stretch
  clamp and viscous material damping. Its distance to the reference is therefore not a solver error alone.

One frame of each configuration is recorded in a CUDA graph and replayed. The table lists the distance to the
reference and the wall time of the graph. The comparison is at equal accuracy: for every neural row of the
mode ``none`` and every tangent variant it lists the two cg rows whose mean errors bracket the neural one,
the cg time interpolated between them and the ratio of that time to the neural time.

Run: python tests/benchmark_neural_soft_optimizer.py --output results/neural_soft_optimizer.json
"""

import argparse
import dataclasses
import hashlib
import json
import math
import os
import textwrap
import time
from collections.abc import Callable
from pathlib import Path

import newton
import numpy as np
import warp as wp
from newton.viewer import ViewerNull

from newton_solver_fem import (
    IncrementalPotential,
    NetworkWeights,
    PlaneContact,
    SelfContact,
    SolverFEM,
    SolverNeuralSoftOptimizer,
    area_lumped_stiffness,
    boundary_faces,
    load_asset,
    load_weights,
)
from newton_solver_fem.examples import example_linear_fem_baymax_cut

ASSETS = Path(__file__).resolve().parents[1] / "src/newton_solver_fem/examples/assets"

FRAME_DT = 1.0 / 60.0  # [s]
DROP_HEIGHT = 0.2  # clearance of the lowest vertex above the floor at the start [m]
YOUNG_MODULUS = 25000.0  # [Pa]
POISSON_RATIO = 0.3
DENSITY = 200.0  # [kg/m^3]
GRAVITY = 9.81  # [m/s^2], along -z
MASS_DAMPING = 5.0  # [1/s]
FLOOR_HEIGHT = 0.0  # [m]
FLOOR_STIFFNESS = 2.0e7  # surface penalty [N/m^3]

# Self-contact of the mode "contact". The row capacities are above the largest rows of the drop, which the
# overflow column confirms; the other settings are the defaults of the solver.
SELF_CONTACT = SelfContact(query_radius=0.010, vt_capacity=96, ee_capacity=160)

FREE_FALL_FRAME = 6  # t = 0.1 s; Baymax has fallen 42 mm of the 200 mm to the floor

# Largest accepted difference [mm] between the mean drop of the reference at t = 0.1 s and the analytic damped
# free fall. Symplectic Euler is ahead by about g t h / 2; measured 0.0052 mm at 1600 substeps per frame and
# 0.0101 mm at 800.
FREE_FALL_TOLERANCE = 0.02

# Largest accepted mean over the frames of the RMS vertex distance [mm] between the reference and the run of
# twice its step. The reference is first order, so this distance estimates its own error; measured 0.011 mm
# over 60 frames and 0.008 mm over 180 frames at 1600 against 800 substeps per frame, and 0.019 mm over 120
# frames and 0.014 mm over 180 frames at 800 against 400.
REFERENCE_TOLERANCE = 0.05

# The self-penetration of the reference is counted at every frame that is a multiple of this.
PENETRATION_STRIDE = 2

LEGEND = (
    "Rows are sorted by the mean time. A cg row ends with the refresh of its tangent, a neural row with its "
    "truncation. Error: RMS over the vertices of the distance to the reference; mean and max over the frames, "
    "and the last frame, with an asterisk where the last frame has the largest error of the run: that error is "
    "still growing when the run ends. Height error: mean over the frames of the absolute error of the height of "
    "the centre of mass. Finite: yes, or the first frame with a position that is not finite. Min det F and "
    "inverted tets: smallest determinant of the deformation gradient over all tetrahedra and frames, and the "
    "inverted tetrahedra in the frame that has the most. Residual: median and max over the frame ends of the RMS "
    "nodal gradient of the incremental potential. Overflow: vertex-triangle and edge-edge pairs dropped from "
    "full detector rows."
)
MODELS = (
    "The reference has no self-contact and passes through itself after the landing; the count of its check gives "
    "how far. The neural rows guard and contact forbid that, so they are runs of another model, as cg-shipped is: "
    "their error is not a solver error alone and they are left out of the comparison. A row 'solved step' is the "
    "mode none with enough iterations to solve the implicit Euler step: its error is the error of the scheme at "
    "that substep count, and the comparison repeats it beside every neural row. A neural row below the "
    "solved-step error of its substep count is under-converged, not more accurate: its lag cancels part of the "
    "error of the scheme."
)
TIMING = (
    "Time: wall time of wp.capture_launch of one frame of physics plus wp.synchronize_device, started after the "
    "device has finished all earlier work of this process; mean and median over the frames. Before the timed run "
    "every graph was replayed once and the start state restored, so no frame includes kernel compilation or "
    "graph instantiation. Positions and residuals are read back between the timed parts. With --repeats a row "
    "is run that many times, each with a new model, solver and graph, and the run with the smallest mean time "
    "is the row."
)
COMPARISON = (
    "Comparison at equal accuracy, for every finite neural row of the mode none and every tangent variant of cg: "
    "the two cg rows whose mean errors bracket the mean error of the neural row, the cg time interpolated "
    "between them at that error (linear in the logarithms of error and time) and its ratio to the neural time. "
    "Times are means over the frames: cg leaves its iterations early in free fall, so its median is not its "
    "cost. There is no ratio where the listed cg rows do not bracket the neural row."
)
SHIPPED_TIMING = (
    "cg-shipped: the cutting example ran one frame before it recorded its graph, which compiled its kernels; "
    "its graph is timed from its first replay."
)


@dataclasses.dataclass(frozen=True)
class Scene:
    """Baymax at rest above the floor.

    Attributes:
        positions: Rest positions [m], shape (N, 3), float64 values that single precision holds exactly.
        tets: Tetrahedra of positive volume, node indices, shape (T, 4).
        faces: Boundary triangles, node indices, shape (F, 3).
        mass: Lumped nodal masses [kg], shape (N,): a quarter of the mass of every adjacent tetrahedron.
        volume: Rest volumes of the tetrahedra [m^3], shape (T,).
        builder: Builder of the Newton model with these particles and tetrahedra.
    """

    positions: np.ndarray
    tets: np.ndarray
    faces: np.ndarray
    mass: np.ndarray
    volume: np.ndarray
    builder: newton.ModelBuilder


@dataclasses.dataclass(frozen=True)
class Run:
    """One timed run of a configuration.

    Attributes:
        trajectory: Positions [m] at the start and after every frame, shape (frames + 1, N, 3), float64.
        times: Wall time [ms] of every frame, shape (frames,).
        residuals: Residual [N] of the last substep at every frame end, shape (frames,); neural rows only.
        overflow: Vertex-triangle and edge-edge pairs dropped from full detector rows; mode ``"contact"`` only.
    """

    trajectory: np.ndarray
    times: np.ndarray
    residuals: np.ndarray | None = None
    overflow: tuple[int, int] | None = None


def _signed_volumes(positions: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Return the signed volumes [m^3] of ``tets`` at ``positions`` [m], shape (T,), float64."""
    corners = positions[tets]
    first, second, third = (corners[:, k] - corners[:, 0] for k in (1, 2, 3))
    return np.einsum("ti,ti->t", first, np.cross(second, third)) / 6.0


def load_scene() -> Scene:
    """Load the Baymax of the cutting example, turned from y-up to z-up and lifted above the floor."""
    asset = load_asset(str(ASSETS / "tet_baymax.usda"))
    positions = asset["vertices"].astype(np.float64)[:, (0, 2, 1)] * (1.0, -1.0, 1.0)
    positions[:, 2] += DROP_HEIGHT - positions[:, 2].min()
    # The model holds single precision. Rest shapes and masses are taken from the values it will hold; the
    # builder inverts the rest edge matrices in double precision because it is given Python floats.
    positions = positions.astype(np.float32).astype(np.float64)
    tets = asset["tets"].copy()
    negative = _signed_volumes(positions, tets) < 0.0
    tets[negative, 1], tets[negative, 2] = tets[negative, 2].copy(), tets[negative, 1].copy()
    volume = _signed_volumes(positions, tets)
    mass = np.zeros(len(positions))
    np.add.at(mass, tets.ravel(), np.repeat(DENSITY * volume / 4.0, 4))

    mu = YOUNG_MODULUS / (2.0 * (1.0 + POISSON_RATIO))
    lam = YOUNG_MODULUS * POISSON_RATIO / ((1.0 + POISSON_RATIO) * (1.0 - 2.0 * POISSON_RATIO))
    builder = newton.ModelBuilder()
    count = len(positions)
    builder.add_particles(positions.tolist(), [(0.0, 0.0, 0.0)] * count, mass.tolist(), radius=[0.0] * count)
    for tet in tets.tolist():
        builder.add_tetrahedron(*tet, k_mu=mu, k_lambda=lam, k_damp=0.0)
    return Scene(positions, tets, boundary_faces(tets)[0], mass, volume, builder)


def build_model(scene: Scene, device) -> newton.Model:
    """Return a new model of the scene. Every run builds its own, so no solver sees what another left in one."""
    model = scene.builder.finalize(device=device)
    model.set_gravity((0.0, 0.0, -GRAVITY))
    return model


def replay_frames(
    graph, device, frames: int, positions: wp.array, after_frame: Callable[[], None] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Replay ``graph``, which advances ``positions`` by one frame, ``frames`` times.

    Returns the positions [m] at the start and after every frame, shape (frames + 1, N, 3), float64, and the
    wall time [ms] of every frame, shape (frames,): from the launch of the graph until the device has finished
    it. The positions are read back, and ``after_frame`` is called, outside the timed part.
    """
    trajectory = [positions.numpy().astype(np.float64)]
    times = []
    for _ in range(frames):
        wp.synchronize_device(device)
        start = time.perf_counter()
        wp.capture_launch(graph)
        wp.synchronize_device(device)
        times.append(1.0e3 * (time.perf_counter() - start))
        trajectory.append(positions.numpy().astype(np.float64))
        if after_frame is not None:
            after_frame()
    return np.array(trajectory), np.array(times)


@wp.kernel(enable_backward=False)
def _symplectic_euler(
    gradient: wp.array[wp.vec3],
    inverse_mass: wp.array[float],
    dt: float,
    damping_loss: float,
    q: wp.array[wp.vec3],
    qd: wp.array[wp.vec3],
):
    i = wp.tid()
    # The force is minus the gradient of the potential energy. The damping removes its exact share of the
    # velocity over the step, 1 - exp(-c h). The share is passed and not exp(-c h): single precision rounds
    # that factor to a relative error of the damping rate of 1e-3 at steps of 1e-5 s.
    velocity = qd[i] - damping_loss * qd[i] - dt * inverse_mass[i] * gradient[i]
    qd[i] = velocity
    q[i] = q[i] + dt * velocity


def run_reference(scene: Scene, device, frames: int, substeps: int) -> np.ndarray:
    """Integrate the drop by symplectic Euler with ``substeps`` steps per frame.

    Returns the positions [m] at the start and after every frame, shape (frames + 1, N, 3), float64. The scheme
    has no solver tolerance and no numerical damping; its error is first order in the step.
    """
    model = build_model(scene, device)
    dt = FRAME_DT / substeps
    floor = area_lumped_stiffness(scene.positions, scene.faces, FLOOR_STIFFNESS)
    # With zero start velocities and no damping the inertial displacement of the potential is h^2 g, so its
    # gradient at the start positions is the gradient of the potential energy: elastic + floor - m g.
    potential = IncrementalPotential(model, dt, floor_stiffness=floor, floor_height=FLOOR_HEIGHT)
    q = wp.clone(model.particle_q)
    qd = wp.zeros_like(q)
    at_rest = wp.zeros_like(q)
    gradient = wp.zeros_like(q)
    inputs = [gradient, model.particle_inv_mass, dt, -math.expm1(-MASS_DAMPING * dt)]
    with wp.ScopedCapture(device=device) as capture:
        for _ in range(substeps):
            potential.begin_step(q, at_rest)
            potential.gradient(q, gradient)
            wp.launch(_symplectic_euler, model.particle_count, inputs, [q, qd], device=device)
    return replay_frames(capture.graph, device, frames, q)[0]


def _vertex_distance(trajectory: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Return the RMS over the vertices of the distance [mm] to ``reference`` after every frame, shape (frames,)."""
    return 1.0e3 * np.sqrt(np.mean(np.sum((trajectory[1:] - reference[1:]) ** 2, axis=2), axis=1))


def element_quality(scene: Scene, trajectory: np.ndarray) -> tuple[float, int]:
    """Return the smallest det(F) over all tetrahedra and frames and the most inverted tetrahedra in one frame.

    The determinants of the deformation gradients are evaluated on the host in float64. Tetrahedra with a
    non-finite corner are left out of both numbers.
    """
    determinant = np.array([_signed_volumes(positions, scene.tets) for positions in trajectory]) / scene.volume
    return float(np.nanmin(determinant)), int(np.count_nonzero(determinant <= 0.0, axis=1).max())


def self_penetration(scene: Scene, positions: np.ndarray) -> int:
    """Return how many surface vertices at ``positions`` [m] lie inside a tetrahedron they are no corner of.

    The tetrahedra are listed in every cell of a uniform grid that their bounding boxes touch, and a vertex is
    tested against the tetrahedra of its own cell. It counts when its four barycentric coordinates in one of
    them exceed 1e-9; tetrahedra without volume hold no vertex.
    """
    corners = positions[scene.tets]
    low, high = corners.min(axis=1), corners.max(axis=1)
    # Cells of twice the median box edge; a quarter of the largest edge bounds the cells of one tetrahedron.
    cell = max(2.0 * float(np.median(high - low)), 0.25 * float((high - low).max()))
    origin = low.min(axis=0)
    first = np.floor((low - origin) / cell).astype(np.int64)
    span = np.floor((high - origin) / cell).astype(np.int64) - first
    shape = tuple((first + span).max(axis=0) + 1)
    keys, owners = [], []
    for offset in np.ndindex(*(span.max(axis=0) + 1)):
        touching = np.flatnonzero(np.all(span >= offset, axis=1))
        keys.append(np.ravel_multi_index((first[touching] + offset).T, shape))
        owners.append(touching)
    keys, owners = np.concatenate(keys), np.concatenate(owners)
    order = np.argsort(keys)
    keys, owners = keys[order], owners[order]

    surface = np.unique(scene.faces)
    points = positions[surface]
    point_keys = np.ravel_multi_index(np.floor((points - origin) / cell).astype(np.int64).T, shape)
    start, stop = np.searchsorted(keys, point_keys, "left"), np.searchsorted(keys, point_keys, "right")
    count = stop - start
    vertex = np.repeat(np.arange(len(surface)), count)
    tet = owners[np.arange(count.sum()) + np.repeat(start - (np.cumsum(count) - count), count)]
    point = points[vertex]
    near = np.all((point >= low[tet]) & (point <= high[tet]), axis=1)
    near &= ~np.any(scene.tets[tet] == surface[vertex, None], axis=1)
    vertex, tet, point = vertex[near], tet[near], point[near]

    base = corners[tet, 0]
    first_edge, second_edge, third_edge = (corners[tet, k] - base for k in (1, 2, 3))
    arm = point - base
    opposite = (
        np.cross(second_edge, third_edge),
        np.cross(third_edge, first_edge),
        np.cross(first_edge, second_edge),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        weights = np.stack([np.einsum("ni,ni->n", arm, normal) for normal in opposite], axis=1)
        weights /= np.einsum("ni,ni->n", first_edge, opposite[0])[:, None]
    inside = np.minimum(weights.min(axis=1), 1.0 - weights.sum(axis=1)) > 1.0e-9
    return len(np.unique(vertex[inside]))


def check_reference(scene: Scene, fine: np.ndarray, coarse: np.ndarray, substeps: int) -> dict:
    """Check the reference ``fine`` against ``coarse``, the run of twice its step, and against free fall.

    Prints and returns the measured values, with the largest count of ``self_penetration`` over every
    ``PENETRATION_STRIDE``-th frame. Raises ``RuntimeError`` if the two runs are further apart than
    ``REFERENCE_TOLERANCE`` or the reference misses the analytic free fall by more than ``FREE_FALL_TOLERANCE``.
    """
    distance = _vertex_distance(coarse, fine)
    # With the velocity v' = -g - c v from rest the drop is (g / c) (t - (1 - exp(-c t)) / c).
    t = FREE_FALL_FRAME * FRAME_DT
    analytic = 1.0e3 * GRAVITY / MASS_DAMPING * (t - (1.0 - math.exp(-MASS_DAMPING * t)) / MASS_DAMPING)
    drop, coarse_drop = (1.0e3 * float(np.mean(run[0, :, 2] - run[FREE_FALL_FRAME, :, 2])) for run in (fine, coarse))
    min_det_f, inverted_tets = element_quality(scene, fine)
    checks = {
        "substeps": substeps,
        "coarse_substeps": substeps // 2,
        "distance_to_coarse_mean_mm": float(distance.mean()),
        "distance_to_coarse_max_mm": float(distance.max()),
        "distance_tolerance_mm": REFERENCE_TOLERANCE,
        "free_fall_time_s": t,
        "free_fall_analytic_mm": analytic,
        "free_fall_mm": drop,
        "free_fall_coarse_mm": coarse_drop,
        "free_fall_tolerance_mm": FREE_FALL_TOLERANCE,
        "min_det_f": min_det_f,
        "inverted_tets": inverted_tets,
    }
    print(
        f"reference: symplectic Euler, {substeps} substeps per frame\n"
        f"  RMS vertex distance to the run with {substeps // 2} substeps: mean {distance.mean():.4f} mm, "
        f"max {distance.max():.4f} mm over the frames (accepted mean: {REFERENCE_TOLERANCE} mm)\n"
        f"  mean drop at t = {t:.1f} s: {drop:.4f} mm, with {substeps // 2} substeps {coarse_drop:.4f} mm, "
        f"analytic free fall {analytic:.4f} mm (accepted difference: {FREE_FALL_TOLERANCE} mm)\n"
        f"  min det F {min_det_f:.3f}, inverted tets {inverted_tets}",
        flush=True,
    )
    # Written as "not within": a run that is not finite fails both checks.
    if not distance.mean() <= REFERENCE_TOLERANCE:
        raise RuntimeError(
            f"The reference is not converged: the runs with {substeps} and {substeps // 2} substeps per frame are "
            f"{distance.mean():.4f} mm apart, more than {REFERENCE_TOLERANCE} mm. Raise --reference-substeps."
        )
    if not abs(drop - analytic) <= FREE_FALL_TOLERANCE:
        raise RuntimeError(
            f"The reference misses the analytic free fall: it dropped {drop:.4f} mm in {t:.1f} s, not "
            f"{analytic:.4f} mm, a difference above {FREE_FALL_TOLERANCE} mm. Raise --reference-substeps."
        )
    frames = range(PENETRATION_STRIDE, len(fine), PENETRATION_STRIDE)
    counts = [self_penetration(scene, fine[frame]) for frame in frames]
    worst = int(np.argmax(counts))
    surface = len(np.unique(scene.faces))
    checks["self_penetration"] = {
        "vertices": counts[worst],
        "frame": frames[worst],
        "surface_vertices": surface,
        "frame_stride": PENETRATION_STRIDE,
    }
    print(
        f"  surface vertices inside a tetrahedron they do not belong to, where the reference passes through "
        f"itself: at most {counts[worst]} of {surface}, at frame {frames[worst]} (counted at the frames that are "
        f"multiples of {PENETRATION_STRIDE})",
        flush=True,
    )
    return checks


def run_cg(scene: Scene, device, frames: int, substeps: int, iterations: int, tangent: str) -> Run:
    """Run SolverFEM with the floor of ``PlaneContact``: one linearised step of backward Euler per substep.

    The solver is on its smooth elastic branch (no stretch clamp, no viscous damping) with the block-diagonal
    preconditioner, the CG tolerance and the device-side early exit of the cutting example. It still keeps
    J = max(J, 0.01) in its elastic law. ``tangent`` is ``"substep"`` to refresh the elastic tangent at every
    substep or ``"frame"`` to refresh it once per frame, as the cutting example does; the floor rows of the
    matrix follow the positions at every substep either way.
    """
    model = build_model(scene, device)
    dt = FRAME_DT / substeps
    solver = SolverFEM(
        model,
        dt=dt,
        preconditioner_type="block_diag",
        solver_type="cg",
        linear_solver_maxiter=iterations,
        min_stretch=-1.0,
        max_stretch=-1.0,
        ground_plane=None,
        self_contact_ke=0.0,
        self_contact_kd=0.0,
        linear_damping=MASS_DAMPING,
    )
    plane = PlaneContact(model.particle_q, scene.faces, height=FLOOR_HEIGHT, stiffness=FLOOR_STIFFNESS)
    state_0, state_1, control = model.state(), model.state(), model.control()
    forces = wp.zeros(model.particle_count, dtype=wp.vec3, device=device)

    def simulate():
        for substep in range(substeps):
            current, following = (state_0, state_1) if substep % 2 == 0 else (state_1, state_0)
            if substep == 0 or tangent == "substep":
                solver.refresh_tangent(current.particle_q, dt)
                plane.reset_matrix()
            plane.add_matrix(solver, current.particle_q, dt)
            forces.zero_()
            plane.add_forces(current.particle_q, current.particle_qd, forces, dt)
            solver.step(current, following, control, None, dt, external_forces=forces)
        if substeps % 2:
            wp.copy(state_0.particle_q, state_1.particle_q)
            wp.copy(state_0.particle_qd, state_1.particle_qd)

    # As the cutting example: the sparse structure is prepared and one frame run before the recording, which
    # allocates the CG workspace outside the graph.
    solver.refresh_tangent(state_0.particle_q, dt)
    simulate()
    with wp.ScopedCapture(device=device) as capture:
        simulate()
    wp.capture_launch(capture.graph)
    # Back to the start: the state and the warm start of CG. Every frame rewrites the matrix and the floor rows.
    wp.copy(state_0.particle_q, model.particle_q)
    wp.copy(state_0.particle_qd, model.particle_qd)
    solver.velocity_increment.zero_()
    return Run(*replay_frames(capture.graph, device, frames, state_0.particle_q))


def run_neural(
    scene: Scene, device, frames: int, substeps: int, iterations: int, mode: str, weights: NetworkWeights
) -> Run:
    """Run the neural soft optimizer: ``iterations`` network iterations of implicit Euler per substep.

    ``mode`` is ``"none"`` to apply every update whole, ``"guard"`` to truncate updates against inversion or
    ``"contact"`` to truncate them against inversion and surface self-contact with the settings ``SELF_CONTACT``.
    """
    model = build_model(scene, device)
    dt = FRAME_DT / substeps
    solver = SolverNeuralSoftOptimizer(
        model,
        weights,
        dt=dt,
        iterations=iterations,
        mass_damping=MASS_DAMPING,
        floor_stiffness=area_lumped_stiffness(scene.positions, scene.faces, FLOOR_STIFFNESS),
        floor_height=FLOOR_HEIGHT,
        self_contact=SELF_CONTACT if mode == "contact" else None,
        prevent_inversion=mode != "none",
        balance_momentum=True,
    )
    state = model.state()
    with wp.ScopedCapture(device=device) as capture:
        for _ in range(substeps):
            solver.step(state, state, None, None, dt)
    wp.capture_launch(capture.graph)
    # Back to the start: the state, the history of the solver and its overflow counters.
    wp.copy(state.particle_q, model.particle_q)
    wp.copy(state.particle_qd, model.particle_qd)
    solver.reset(state)
    solver.contact_overflow()
    residuals = []
    trajectory, times = replay_frames(
        capture.graph, device, frames, state.particle_q, lambda: residuals.append(solver.residual())
    )
    return Run(trajectory, times, np.array(residuals), solver.contact_overflow() if mode == "contact" else None)


def run_shipped(scene: Scene, device, frames: int) -> tuple[Run, int, int]:
    """Run the physics of the cutting example itself: uncut, its defaults, self-collision off.

    The example holds several copies of every node for later cuts; the first copies are the nodes of the scene.
    Raises ``RuntimeError`` if the defaults of the example are no longer the drop of this benchmark.

    Returns the run of those nodes and the substeps per frame and CG iterations per substep of the example.
    """
    options = example_linear_fem_baymax_cut.Example.create_parser().parse_args([])
    with wp.ScopedDevice(device):
        example = example_linear_fem_baymax_cut.Example(ViewerNull(), options)
    positions = example.state_0.particle_q[: len(scene.positions)]
    drop = (options.young_modulus, options.density, options.linear_damping, options.gravity, options.ground_stiffness)
    if drop != (YOUNG_MODULUS, DENSITY, MASS_DAMPING, GRAVITY, FLOOR_STIFFNESS) or not np.array_equal(
        positions.numpy(), scene.positions.astype(np.float32)
    ):
        raise RuntimeError("The defaults of the cutting example are not the drop of this benchmark.")
    run = Run(*replay_frames(example.graph, device, frames, positions))
    return run, options.substeps, options.solver_iterations


def measure(
    scene: Scene, reference: np.ndarray, label: tuple[str, int, int, str], runs: list[Run], solved_step: bool = False
) -> dict:
    """Return the table row of one configuration and print its error and time.

    The row is the run with the smallest mean time; the mean times and mean errors of all runs are kept
    beside it.

    Args:
        scene: The scene of the runs.
        reference: Positions of the reference [m], shape (frames + 1, N, 3).
        label: Solver, substeps per frame, iterations per substep and variant of the configuration.
        runs: The repeated runs of the configuration, at least one.
        solved_step: Whether the row stands for the solved implicit Euler step of its substep count.
    """
    means = [float(run.times.mean()) for run in runs]
    run = runs[int(np.argmin(means))]
    distance = _vertex_distance(run.trajectory, reference)
    total = scene.mass.sum()
    height, reference_height = (positions[1:, :, 2] @ scene.mass / total for positions in (run.trajectory, reference))
    min_det_f, inverted_tets = element_quality(scene, run.trajectory)
    finite = np.isfinite(run.trajectory).all(axis=(1, 2))
    solver, substeps, iterations, variant = label
    row = {
        "solver": solver,
        "substeps": substeps,
        "iterations": iterations,
        "variant": variant,
        "solved_step": solved_step,
        # Only these integrate the model of the reference.
        "compared": solver == "cg" or (solver == "neural" and variant == "none"),
        "time_mean_ms": min(means),
        "time_median_ms": float(np.median(run.times)),
        "time_mean_repeats_ms": means,
        "error_mean_mm": float(distance.mean()),
        "error_max_mm": float(distance.max()),
        "error_last_mm": float(distance[-1]),
        "error_growing": bool(finite.all() and np.argmax(distance) == len(distance) - 1),
        "error_mean_repeats_mm": [float(_vertex_distance(other.trajectory, reference).mean()) for other in runs],
        "height_error_mm": 1.0e3 * float(np.mean(np.abs(height - reference_height))),
        "finite": bool(finite.all()),
        "first_non_finite_frame": None if finite.all() else int(np.argmin(finite)),
        "min_det_f": min_det_f,
        "inverted_tets": inverted_tets,
        "residual_median_n": None if run.residuals is None else float(np.median(run.residuals)),
        "residual_max_n": None if run.residuals is None else float(np.max(run.residuals)),
        "contact_overflow": run.overflow,
        "frame_time_ms": run.times.tolist(),
        "frame_error_mm": distance.tolist(),
    }
    print(f"  {_name(row)}: {row['error_mean_mm']:.2f} mm in {row['time_mean_ms']:.2f} ms", flush=True)
    return row


def _name(row: dict) -> str:
    name = f"{row['solver']} {row['substeps']}:{row['iterations']} {row['variant']}"
    return f"{name}, solved step" if row["solved_step"] else name


def print_table(rows: list[dict]) -> None:
    """Print ``rows`` as an aligned table."""
    header = (
        ("solver substeps:iterations", ""),
        ("time mean", "[ms]"),
        ("time median", "[ms]"),
        ("error mean", "[mm]"),
        ("error max", "[mm]"),
        ("error last", "[mm]"),
        ("height error", "[mm]"),
        ("finite", ""),
        ("min det F", ""),
        ("inverted", "tets"),
        ("residual median", "[N]"),
        ("residual max", "[N]"),
        ("overflow", "vt, ee"),
    )
    lines = [[title for title, _ in header], [unit for _, unit in header]]
    for row in rows:
        median, largest, overflow = row["residual_median_n"], row["residual_max_n"], row["contact_overflow"]
        lines.append(
            [
                _name(row),
                f"{row['time_mean_ms']:.2f}",
                f"{row['time_median_ms']:.2f}",
                f"{row['error_mean_mm']:.2f}",
                f"{row['error_max_mm']:.2f}",
                f"{row['error_last_mm']:.2f}{'*' if row['error_growing'] else ' '}",
                f"{row['height_error_mm']:.2f}",
                "yes" if row["finite"] else f"no, frame {row['first_non_finite_frame']}",
                f"{row['min_det_f']:.3g}",
                str(row["inverted_tets"]),
                "-" if median is None else f"{median:.2e}",
                "-" if largest is None else f"{largest:.2e}",
                "-" if overflow is None else f"{overflow[0]}, {overflow[1]}",
            ]
        )
    widths = [max(len(line[column]) for line in lines) for column in range(len(header))]
    for line in lines:
        cells = [line[0].ljust(widths[0])]
        cells += [cell.rjust(width) for cell, width in zip(line[1:], widths[1:], strict=True)]
        print("  ".join(cells).rstrip())


def _summary(row: dict) -> str:
    return (
        f"{_name(row)}: error mean {row['error_mean_mm']:.2f} mm, max {row['error_max_mm']:.2f} mm, "
        f"time {row['time_mean_ms']:.2f} ms"
    )


def compare(rows: list[dict]) -> list[dict]:
    """Print and return the comparison at equal accuracy of the neural rows with the cg rows.

    Per tangent variant of cg and per finite neural row of the mode ``none``: the two cg rows whose mean errors
    bracket the mean error of the neural row, the cg time [ms] at that error, interpolated between the two
    linearly in the logarithms of error and time, and the ratio of that time to the neural time. Times are
    means over the frames. No ratio is given when the neural row is less accurate than every cg row of the
    variant or more accurate than all of them.

    The rows cg-shipped and the neural rows of the modes ``guard`` and ``contact`` are other models of the drop
    than the reference and take no part.
    """
    neural = [row for row in rows if row["solver"] == "neural" and row["compared"]]
    solved = {row["substeps"]: row["error_mean_mm"] for row in neural if row["solved_step"] and row["finite"]}
    finite_cg = [row for row in rows if row["solver"] == "cg" and row["finite"]]
    if not neural or not finite_cg:
        print("No comparison: it needs a finite cg row and a neural row of the mode none.")
        return []
    entries = []
    for tangent in ("substep", "frame"):
        baseline = [row for row in finite_cg if row["variant"] == tangent]
        if not baseline:
            continue
        print(f"cg with the tangent of every {tangent}:")
        for row in neural:
            if not row["finite"]:
                print(f"  {_name(row)}: not finite from frame {row['first_non_finite_frame']}, not compared")
                continue
            error, own_time = row["error_mean_mm"], row["time_mean_ms"]
            note = ""
            if not row["solved_step"] and row["substeps"] in solved:
                note = f"; its solved step has {solved[row['substeps']]:.2f} mm"
                if error < solved[row["substeps"]]:
                    note += ", so this row is under-converged, not more accurate"
            print(f"  {_summary(row)}{note}")
            # The nearest cg row on either side of the neural error.
            better = max((other for other in baseline if other["error_mean_mm"] <= error), key=_error, default=None)
            worse = min((other for other in baseline if other["error_mean_mm"] >= error), key=_error, default=None)
            entry = {
                "neural": _name(row),
                "tangent": tangent,
                "error_mean_mm": error,
                "time_mean_ms": own_time,
                "more_accurate_cg": None if better is None else _name(better),
                "less_accurate_cg": None if worse is None else _name(worse),
                "cg_time_ms": None,
                "ratio": None,
            }
            entries.append(entry)
            if better is None:
                print(
                    f"    more accurate than every listed cg row; the most accurate is {_summary(worse)}. No "
                    "ratio: add cg rows with more substeps."
                )
                continue
            if worse is None:
                print(
                    f"    less accurate than every listed cg row; the least accurate is {_summary(better)}. No "
                    "ratio: add cheaper cg rows, with fewer substeps or iterations."
                )
                continue
            share = 0.0
            if worse["error_mean_mm"] > better["error_mean_mm"]:
                share = math.log(error / better["error_mean_mm"])
                share /= math.log(worse["error_mean_mm"] / better["error_mean_mm"])
            cg_time = better["time_mean_ms"] * (worse["time_mean_ms"] / better["time_mean_ms"]) ** share
            entry["cg_time_ms"], entry["ratio"] = cg_time, cg_time / own_time
            print(
                f"    between {_summary(better)}\n"
                f"        and {_summary(worse)}\n"
                f"    cg at {error:.2f} mm takes {cg_time:.2f} ms, interpolated: {cg_time / own_time:.2f} times "
                "the neural time"
            )
    return entries


def _error(row: dict) -> float:
    return row["error_mean_mm"]


def _configuration(text: str) -> tuple[int, int]:
    """Parse ``<substeps>:<iterations>``, two positive integers."""
    try:
        substeps, iterations = (int(part) for part in text.split(":"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not <substeps>:<iterations>") from None
    if substeps < 1 or iterations < 1:
        raise argparse.ArgumentTypeError(f"{text!r} needs positive substeps and iterations")
    return substeps, iterations


def _json_ready(value):
    """Return ``value`` with every non-finite float replaced by ``None``, which JSON can hold."""
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=int, default=180, help="Frames of 1/60 s.")
    parser.add_argument(
        "--cg",
        type=_configuration,
        nargs="*",
        default=[(1, 30), (2, 30), (4, 30), (8, 30), (16, 30), (32, 60), (64, 60)],
        metavar="SUBSTEPS:ITERATIONS",
        help="SolverFEM configurations: substeps per frame and the largest number of CG iterations per substep.",
    )
    parser.add_argument(
        "--neural",
        type=_configuration,
        nargs="*",
        default=[(1, 20), (2, 10), (4, 5), (4, 10), (4, 20), (8, 5), (8, 10)],
        metavar="SUBSTEPS:ITERATIONS",
        help="Neural soft optimizer configurations: substeps per frame and network iterations per substep.",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("none", "guard", "contact"),
        default=["none", "guard", "contact"],
        help="Truncation of the neural updates: none, against inversion, or against inversion and self-contact. "
        "Only none is the model of the reference and is compared with cg.",
    )
    parser.add_argument(
        "--solved",
        type=int,
        default=80,
        metavar="ITERATIONS",
        help="Add, for every substep count of the neural rows, the row of the mode none with this many "
        "iterations: the solved implicit Euler step, whose error is that of the scheme. 0 adds none.",
    )
    parser.add_argument(
        "--tangent",
        nargs="+",
        choices=("substep", "frame"),
        default=["substep", "frame"],
        help="Refresh of the elastic tangent of SolverFEM: every substep, or once per frame as the example does.",
    )
    parser.add_argument(
        "--shipped",
        action="store_true",
        help="Add the row cg-shipped: the physics of the cutting example itself, another model of the same drop.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Runs of every row, each from a new model, solver and graph; the one with the smallest mean time "
        "is the row.",
    )
    parser.add_argument(
        "--weights", type=Path, default=ASSETS / "neural_soft_optimizer.npz", help="Weights of the network."
    )
    parser.add_argument(
        "--reference-substeps", type=int, default=1600, help="Substeps per frame of the reference; even."
    )
    parser.add_argument("--output", type=Path, help="JSON file for the arguments, the checks and every row.")
    parser.add_argument("--device", default="cuda:0", help="CUDA device.")
    args = parser.parse_args(argv)
    # Everything that can stop the tool is checked here, before the reference runs.
    for name in ("cg", "neural", "modes", "tangent"):
        setattr(args, name, list(dict.fromkeys(getattr(args, name))))
    if args.frames < FREE_FALL_FRAME:
        parser.error(f"--frames must be at least {FREE_FALL_FRAME}: the free-fall check reads that frame")
    if args.reference_substeps < 2 or args.reference_substeps % 2:
        parser.error("--reference-substeps must be even and positive: the check run takes half of them")
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if args.solved < 0:
        parser.error("--solved must be a number of iterations, or 0 for no solved-step rows")
    if not (args.cg or args.neural or args.shipped):
        parser.error("nothing to run: --cg and --neural are both empty")
    device = wp.get_device(args.device)
    if not device.is_cuda:
        parser.error("--device must be a CUDA device: every frame is replayed from a CUDA graph")
    weights = weights_sha256 = None
    if args.neural:
        if not args.weights.is_file():
            parser.error(f"--weights: {args.weights} is not a file")
        weights_sha256 = hashlib.sha256(args.weights.read_bytes()).hexdigest()
        try:
            weights = load_weights(args.weights)
        except ValueError as error:
            parser.error(f"--weights: {args.weights} cannot be read: {error}")
        if hashlib.sha256(args.weights.read_bytes()).hexdigest() != weights_sha256:
            parser.error(f"--weights: {args.weights} changed while it was read; run again")
        print(f"weights: {args.weights}, sha256 {weights_sha256[:12]}", flush=True)
    if args.output is not None:
        try:
            args.output.parent.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            parser.error(f"--output: the folder of {args.output} cannot be created: {error}")
        if args.output.is_dir() or not os.access(args.output.parent, os.W_OK):
            parser.error(f"--output: {args.output} cannot be written")

    # Mode none with --solved iterations is the solved step, whether it was listed or is added here.
    neural = {}
    for substeps, iterations in args.neural:
        for mode in args.modes:
            neural[substeps, iterations, mode] = mode == "none" and iterations == args.solved
    if args.solved:
        for substeps, _ in args.neural:
            neural[substeps, args.solved, "none"] = True

    scene = load_scene()
    reference = run_reference(scene, device, args.frames, args.reference_substeps)
    coarse = run_reference(scene, device, args.frames, args.reference_substeps // 2)
    checks = check_reference(scene, reference, coarse, args.reference_substeps)

    print("runs:", flush=True)
    rows = []
    for substeps, iterations in args.cg:
        for tangent in args.tangent:
            runs = [run_cg(scene, device, args.frames, substeps, iterations, tangent) for _ in range(args.repeats)]
            rows.append(measure(scene, reference, ("cg", substeps, iterations, tangent), runs))
    if args.shipped:
        shipped = [run_shipped(scene, device, args.frames) for _ in range(args.repeats)]
        _, substeps, iterations = shipped[0]
        runs = [run for run, _, _ in shipped]
        rows.append(measure(scene, reference, ("cg-shipped", substeps, iterations, "example"), runs))
    for (substeps, iterations, mode), solved_step in neural.items():
        runs = [
            run_neural(scene, device, args.frames, substeps, iterations, mode, weights) for _ in range(args.repeats)
        ]
        rows.append(measure(scene, reference, ("neural", substeps, iterations, mode), runs, solved_step))
    rows.sort(key=lambda row: row["time_mean_ms"])

    notes = [LEGEND, MODELS, TIMING] + ([SHIPPED_TIMING] if args.shipped else [])
    print(f"\n{device.name}, {len(scene.positions)} vertices, {len(scene.tets)} tetrahedra, {args.frames} frames.")
    print("\n".join(textwrap.fill(note, width=120) for note in notes) + "\n")
    print_table(rows)
    print("\n" + textwrap.fill(COMPARISON, width=120))
    comparison = compare(rows)

    if args.output is not None:
        report = {
            "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            "weights_sha256": weights_sha256,
            "versions": {"warp": wp.__version__, "newton": newton.__version__},
            "device": device.name,
            "vertices": len(scene.positions),
            "tetrahedra": len(scene.tets),
            "notes": [*notes, COMPARISON],
            "reference": checks,
            "rows": rows,
            "comparison": comparison,
        }
        args.output.write_text(json.dumps(_json_ready(report), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
