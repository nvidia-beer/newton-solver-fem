# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Conservative area-lumped contact with a horizontal stationary plane."""

import math

import numpy as np
import warp as wp


@wp.kernel
def _energy(q: wp.array[wp.vec3], stiffness: wp.array[float], height: float, energy: wp.array[wp.float64]):
    node = wp.tid()
    gap = wp.min(wp.float64(q[node][2]) - wp.float64(height), wp.float64(0.0))
    wp.atomic_add(energy, 0, wp.float64(0.5) * wp.float64(stiffness[node]) * gap * gap)


@wp.kernel(enable_backward=False)
def _gradient(q: wp.array[wp.vec3], stiffness: wp.array[float], height: float, gradient: wp.array[wp.vec3]):
    node = wp.tid()
    gradient[node] += wp.vec3(0.0, 0.0, stiffness[node] * wp.min(q[node][2] - height, 0.0))


@wp.kernel(enable_backward=False)
def _diagonal(q: wp.array[wp.vec3], stiffness: wp.array[float], height: float, diagonal: wp.array[float]):
    node = wp.tid()
    if q[node][2] <= height:
        diagonal[node] += stiffness[node]


@wp.kernel(enable_backward=False)
def _forces(
    q: wp.array[wp.vec3],
    qd: wp.array[wp.vec3],
    stiffness: wp.array[float],
    height: float,
    dt: float,
    forces: wp.array[wp.vec3],
):
    node = wp.tid()
    if q[node][2] <= height:
        # The sparse solver's elastic predictor assumes zero stiffness row
        # sums. A world attachment adds this missing -h*K*v contribution.
        force = -stiffness[node] * (q[node][2] - height + dt * qd[node][2])
        forces[node] += wp.vec3(0.0, 0.0, force)


@wp.kernel(enable_backward=False)
def _matrix(
    q: wp.array[wp.vec3],
    stiffness: wp.array[float],
    height: float,
    dt_squared: float,
    offsets: wp.array[int],
    columns: wp.array[int],
    values: wp.array[wp.mat33],
    previous: wp.array[float],
):
    node = wp.tid()
    value = float(0.0)
    if q[node][2] <= height:
        value = dt_squared * stiffness[node]
    change = value - previous[node]
    previous[node] = value
    if change == 0.0:
        return
    first = int(offsets[node])
    last = int(offsets[node + 1])
    while first < last:
        middle = (first + last) // 2
        if columns[middle] < node:
            first = middle + 1
        else:
            last = middle
    if first < offsets[node + 1] and columns[first] == node:
        values[first] += wp.diag(wp.vec3(0.0, 0.0, change))


def _lumped_areas(positions: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Return the rest area [m²] that the boundary triangles give to the nodes, shape (N,), float64.

    Each triangle gives one third of its area to each of its vertices; interior nodes receive zero.
    ``positions`` [m] has the shape (N, 3) and ``triangles`` holds node indices, shape (F, 3).
    """
    if positions.ndim != 2 or positions.shape[1] != 3 or not np.isfinite(positions).all():
        raise ValueError("The rest positions must be finite with shape (N, 3).")
    if (
        triangles.ndim != 2
        or triangles.shape[1] != 3
        or not np.issubdtype(triangles.dtype, np.integer)
        or (triangles.size and (triangles.min() < 0 or triangles.max() >= len(positions)))
    ):
        raise ValueError(
            "The triangles must be valid boundary triangles: integer node indices of shape (F, 3) inside the mesh."
        )
    corners = positions[triangles]
    areas = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2.0
    if np.any(areas <= 0.0) or len(np.unique(np.sort(triangles, axis=1), axis=0)) != len(triangles):
        raise ValueError("The surface triangles must be distinct and nondegenerate.")
    lumped = np.zeros(len(positions), dtype=np.float64)
    np.add.at(lumped, triangles.reshape(-1), np.repeat(areas / 3.0, 3))
    return lumped


class PlaneContact:
    """A frictionless floor using a finite surface penalty [N/m³].

    Each boundary triangle contributes one third of its rest area to its
    vertices. The immutable nodal ``stiffness`` is that area times the surface
    penalty; interior nodes receive zero. The conservative potential is
    ``.5 * sum(stiffness[i] * min(q[i].z - height, 0)**2)`` [J].

    For a classic solve, call ``reset_matrix`` after rebuilding the elastic
    matrix, then ``add_matrix`` and ``add_forces`` at each incoming substep
    position. Matrix updates replace the previous active floor diagonal, so
    repeated contact and release do not accumulate fictitious stiffness.
    """

    def __init__(self, reference_q, surface_triangles, *, height=0.0, stiffness=1.0e8):
        if not math.isfinite(height) or not math.isfinite(stiffness) or stiffness < 0:
            raise ValueError("Plane height must be finite and stiffness finite and nonnegative")
        if reference_q.dtype != wp.vec3 or reference_q.ndim != 1:
            raise ValueError("Plane contact requires a one-dimensional vec3 reference position array")
        if not reference_q.device.is_cpu:
            raise ValueError("Plane contact requires CPU positions")
        self.device = reference_q.device
        self.height, self.surface_stiffness = float(height), float(stiffness)
        lumped = _lumped_areas(reference_q.numpy().astype(np.float64), np.asarray(surface_triangles))
        self.areas = wp.array(lumped, dtype=float, device=self.device)
        self.stiffness = wp.array(lumped * self.surface_stiffness, dtype=float, device=self.device)
        self._matrix_diagonal = wp.zeros(len(lumped), dtype=float, device=self.device)

    def add_energy(self, q, energy):
        """Add floor energy [J], retaining Warp reverse-mode support."""
        wp.launch(_energy, q.size, [q, self.stiffness, self.height, energy], device=self.device)

    def add_energy_gradient(self, q, energy, gradient):
        """Add the same floor energy [J] and its position gradient [N]."""
        self.add_energy(q, energy)
        wp.launch(_gradient, q.size, [q, self.stiffness, self.height, gradient], device=self.device)

    def add_diagonal(self, diagonal, q):
        """Add the active normal curvature as a scalar per-node bound [N/m]."""
        wp.launch(_diagonal, q.size, [q, self.stiffness, self.height, diagonal], device=self.device)

    def reset_matrix(self):
        """Forget floor terms after the caller overwrites the physical matrix."""
        self._matrix_diagonal.zero_()

    def add_matrix(self, solver, q, dt):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Contact timestep must be finite and positive")
        matrix = solver.A_bsr
        wp.launch(
            _matrix,
            q.size,
            [
                q,
                self.stiffness,
                self.height,
                dt * dt,
                matrix.offsets,
                matrix.columns,
                matrix.values,
                self._matrix_diagonal,
            ],
            device=self.device,
        )
        solver.refresh_preconditioner()

    def add_forces(self, q, qd, forces, dt):
        """Add floor forces plus the matching implicit predictor correction [N]."""
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Contact timestep must be finite and positive")
        wp.launch(_forces, q.size, [q, qd, self.stiffness, self.height, dt, forces], device=self.device)
