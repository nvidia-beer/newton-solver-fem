# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Mass-weighted unilateral response for sampled embedded self-contact rows.

The FEM trial remains the unconstrained reference for this contact correction.
For a frozen sample row J and its old gap g, the linear constraint is

    C(q) = max(g, 0) + J (q - q_previous) >= 0.

Thus an existing skin overlap is not increased, and q_previous is feasible.
The accelerated projected dual iteration uses a Gershgorin diagonal majorizer
of J M^-1 J^T. Each extrapolated iterate reconstructs M^-1 J^T lambda from
scratch in a displacement buffer, avoiding repeated additions to world-space
positions. The last iterate uses accepted, nonnegative multipliers.
Duplicate interpolation indices are combined and packed once per call before
constructing that bound; repeated iterations visit only nonzero coefficients.
For absolute componentwise row coefficients B=abs(J), the diagonal is
D_i=sum_k B_ik m_k^-1 sum_j B_jk. Weighted Cauchy-Schwarz gives
J M^-1 J^T <= D, so the scaled projected-gradient step has unit Lipschitz
constant. FISTA extrapolation supplies acceleration in this fixed metric.
The gradient restart criterion (y-lambda_new)^T D (lambda_new-lambda_old)
resets extrapolation when it points uphill, preventing persistent oscillation
on coupled active rows. The restart update also clears the nodal correction
and reduction buffers; the launch structure stays fixed for CUDA graph capture.
Internal rows retain equal-and-opposite impulses and mass-weighted momentum;
fixed nodes supply external reactions. Tangential motion is unconstrained.

This fixed-budget solve covers the caller's sampled rows with frozen geometry.
It is an approximate contact response, not a collision certificate. The final
all-pairs displacement guard must still run after every position correction.
"""

import math

import warp as wp


@wp.kernel(enable_backward=False)
def _combine_rows(
    indices: wp.array2d[int],
    coefficients: wp.array2d[float],
    normals: wp.array[wp.vec3],
    sample_stiffness: wp.array[float],
    row_offset: int,
    combined: wp.array2d[float],
    packed_indices: wp.array2d[int],
    row_counts: wp.array[int],
    node_row_sum: wp.array[wp.vec3],
):
    local_row = wp.tid()
    row = local_row + row_offset
    magnitude = wp.length(normals[row])
    enabled = sample_stiffness[row] > 0.0 and wp.isfinite(magnitude) and magnitude > 0.0
    absolute_normal = wp.vec3(wp.abs(normals[row][0]), wp.abs(normals[row][1]), wp.abs(normals[row][2]))
    for slot in range(24):
        combined[local_row, slot] = 0.0
        packed_indices[local_row, slot] = 0
    count = int(0)
    for slot in range(24):
        weight = float(0.0)
        if enabled:
            node = int(indices[row, slot])
            first = bool(True)
            for earlier in range(slot):
                if indices[row, earlier] == node:
                    first = False
            if first:
                for other in range(24):
                    if indices[row, other] == node:
                        weight += coefficients[row, other]
                if weight != 0.0:
                    combined[local_row, count] = weight
                    packed_indices[local_row, count] = node
                    count += 1
                    wp.atomic_add(node_row_sum, node, wp.abs(weight) * absolute_normal)
    row_counts[local_row] = count


@wp.kernel(enable_backward=False)
def _row_majorizer(
    packed_indices: wp.array2d[int],
    combined: wp.array2d[float],
    row_counts: wp.array[int],
    normals: wp.array[wp.vec3],
    inverse_mass: wp.array[float],
    node_row_sum: wp.array[wp.vec3],
    row_offset: int,
    free_displacement: wp.array[wp.vec3],
    gaps: wp.array[float],
    denominator: wp.array[float],
    base_constraint: wp.array[float],
):
    local_row = wp.tid()
    row = local_row + row_offset
    absolute_normal = wp.vec3(wp.abs(normals[row][0]), wp.abs(normals[row][1]), wp.abs(normals[row][2]))
    bound = float(0.0)
    constraint = wp.float64(wp.max(gaps[row], 0.0))
    for slot in range(row_counts[local_row]):
        signed_weight = combined[local_row, slot]
        weight = wp.abs(signed_weight)
        node = int(packed_indices[local_row, slot])
        bound += weight * inverse_mass[node] * wp.dot(absolute_normal, node_row_sum[node])
        constraint += wp.float64(signed_weight) * wp.dot(wp.vec3d(normals[row]), wp.vec3d(free_displacement[node]))
    denominator[local_row] = bound
    base_constraint[local_row] = float(constraint)


@wp.kernel(enable_backward=False)
def _prepare_displacement(
    previous: wp.array[wp.vec3],
    inverse_mass: wp.array[float],
    trial: wp.array[wp.vec3],
    free_displacement: wp.array[wp.vec3],
):
    node = wp.tid()
    if inverse_mass[node] <= 0.0:
        trial[node] = previous[node]
    free_displacement[node] = trial[node] - previous[node]


@wp.kernel(enable_backward=False)
def _dual_step(
    packed_indices: wp.array2d[int],
    combined: wp.array2d[float],
    row_counts: wp.array[int],
    normals: wp.array[wp.vec3],
    base_constraint: wp.array[float],
    denominator: wp.array[float],
    row_offset: int,
    multipliers: wp.array[float],
    extrapolated: wp.array[float],
    multiplier_increment: wp.array[float],
    restart_criterion: wp.array[wp.float64],
    correction: wp.array[wp.vec3],
):
    local_row = wp.tid()
    row = local_row + row_offset
    bound = float(denominator[local_row])
    if bound > 0.0 and wp.isfinite(bound):
        normal = wp.vec3(normals[row])
        constraint = wp.float64(base_constraint[local_row])
        for slot in range(row_counts[local_row]):
            weight = float(combined[local_row, slot])
            node = int(packed_indices[local_row, slot])
            constraint += wp.float64(weight) * wp.dot(wp.vec3d(normal), wp.vec3d(correction[node]))
        old_multiplier = multipliers[local_row]
        new_multiplier = wp.max(0.0, extrapolated[local_row] - float(constraint) / bound)
        multipliers[local_row] = new_multiplier
        difference = new_multiplier - old_multiplier
        multiplier_increment[local_row] = difference
        if difference != 0.0 and extrapolated[local_row] != new_multiplier:
            wp.atomic_add(
                restart_criterion,
                0,
                wp.float64(bound) * wp.float64(extrapolated[local_row] - new_multiplier) * wp.float64(difference),
            )


@wp.kernel(enable_backward=False)
def _prepare_extrapolation(
    restart_criterion: wp.array[wp.float64],
    last_iteration: bool,
    acceleration: wp.array[float],
    correction: wp.array[wp.vec3],
):
    node = wp.tid()
    if node < correction.shape[0]:
        correction[node] = wp.vec3(0.0)
    if node == 0:
        previous = acceleration[0]
        current = 0.5 * (1.0 + wp.sqrt(1.0 + 4.0 * previous * previous))
        momentum = (previous - 1.0) / current
        if restart_criterion[0] > wp.float64(0.0):
            current = 1.0
            momentum = 0.0
        if last_iteration:
            momentum = 0.0
        acceleration[0] = current
        acceleration[1] = momentum
        restart_criterion[0] = wp.float64(0.0)


@wp.kernel(enable_backward=False)
def _scatter_multipliers(
    packed_indices: wp.array2d[int],
    combined: wp.array2d[float],
    row_counts: wp.array[int],
    normals: wp.array[wp.vec3],
    inverse_mass: wp.array[float],
    row_offset: int,
    multipliers: wp.array[float],
    multiplier_increment: wp.array[float],
    acceleration: wp.array[float],
    extrapolated: wp.array[float],
    correction: wp.array[wp.vec3],
):
    local_row = wp.tid()
    row = local_row + row_offset
    multiplier = multipliers[local_row] + acceleration[1] * multiplier_increment[local_row]
    extrapolated[local_row] = multiplier
    if multiplier != 0.0:
        for slot in range(row_counts[local_row]):
            weight = combined[local_row, slot]
            node = int(packed_indices[local_row, slot])
            wp.atomic_add(correction, node, (inverse_mass[node] * weight * multiplier) * normals[row])


@wp.kernel(enable_backward=False)
def _apply_correction(correction: wp.array[wp.vec3], trial: wp.array[wp.vec3]):
    node = wp.tid()
    trial[node] += correction[node]


@wp.kernel(enable_backward=False)
def _update_velocity(
    previous: wp.array[wp.vec3],
    trial: wp.array[wp.vec3],
    dt: float,
    velocity: wp.array[wp.vec3],
):
    node = wp.tid()
    velocity[node] = (trial[node] - previous[node]) / dt


@wp.kernel(enable_backward=False)
def _measure_violation(
    previous: wp.array[wp.vec3],
    trial: wp.array[wp.vec3],
    packed_indices: wp.array2d[int],
    combined: wp.array2d[float],
    row_counts: wp.array[int],
    normals: wp.array[wp.vec3],
    gaps: wp.array[float],
    denominator: wp.array[float],
    row_offset: int,
    maximum_violation: wp.array[float],
):
    local_row = wp.tid()
    row = local_row + row_offset
    if denominator[local_row] > 0.0:
        constraint = wp.float64(wp.max(gaps[row], 0.0))
        for slot in range(row_counts[local_row]):
            weight = float(combined[local_row, slot])
            node = int(packed_indices[local_row, slot])
            constraint += wp.float64(weight) * wp.dot(
                wp.vec3d(normals[row]), wp.vec3d(trial[node]) - wp.vec3d(previous[node])
            )
        wp.atomic_max(maximum_violation, 0, wp.max(float(-constraint), 0.0))


class CutContactProjection:
    """Persistent fixed-budget unilateral projection of self-contact samples.

    ``sample_stiffness`` marks geometrically available rows before the force
    predictor disables inactive penalties. ``row_offset`` excludes floor rows.
    Multipliers reset for every call, while all work buffers retain storage for
    capture. The default 128 accelerated iterations remain a finite budget.
    ``multipliers`` contains the accepted nonnegative dual solution; the final
    extrapolation coefficient is zero. ``maximum_violation`` reports the
    remaining linear row violation of the reconstructed float32 positions;
    a finite iteration budget does not imply convergence or collision safety.
    """

    def __init__(
        self,
        indices: wp.array,
        coefficients: wp.array,
        normals: wp.array,
        gaps: wp.array,
        sample_stiffness: wp.array,
        inverse_mass: wp.array,
        *,
        row_offset: int,
        iterations: int = 128,
    ):
        if int(row_offset) != row_offset or not 0 <= row_offset <= indices.shape[0]:
            raise ValueError("row_offset must select a valid suffix of the contact rows")
        if int(iterations) != iterations or iterations <= 0:
            raise ValueError("contact projection iterations must be a positive integer")
        if indices.ndim != 2 or indices.shape[1] != 24 or coefficients.shape != indices.shape:
            raise ValueError("contact projection rows require 24 interpolation slots")
        if indices.dtype != wp.int32 or coefficients.dtype != wp.float32:
            raise ValueError("contact projection indices and coefficients require int32 and float32")
        self.device = indices.device
        row_shape = (indices.shape[0],)
        for array, dtype in ((normals, wp.vec3), (gaps, wp.float32), (sample_stiffness, wp.float32)):
            if array.shape != row_shape or array.dtype != dtype:
                raise ValueError("contact normals, gaps and sample stiffness must match the row count")
        if inverse_mass.ndim != 1 or inverse_mass.dtype != wp.float32:
            raise ValueError("contact inverse masses require a one-dimensional float32 array")
        if any(array.device != self.device for array in (coefficients, normals, gaps, sample_stiffness, inverse_mass)):
            raise ValueError("contact projection arrays must share a device")
        self.indices, self.coefficients = indices, coefficients
        self.normals, self.gaps, self.sample_stiffness = normals, gaps, sample_stiffness
        self.inverse_mass = inverse_mass
        self.row_offset, self.iterations = int(row_offset), int(iterations)
        self.row_count = indices.shape[0] - self.row_offset
        self.combined = wp.zeros((self.row_count, 24), dtype=float, device=self.device)
        self.packed_indices = wp.zeros((self.row_count, 24), dtype=int, device=self.device)
        self.row_counts = wp.zeros(self.row_count, dtype=int, device=self.device)
        self.node_row_sum = wp.zeros(inverse_mass.shape[0], dtype=wp.vec3, device=self.device)
        self.denominator = wp.zeros(self.row_count, dtype=float, device=self.device)
        self.base_constraint = wp.zeros(self.row_count, dtype=float, device=self.device)
        self.multipliers = wp.zeros(self.row_count, dtype=float, device=self.device)
        self.extrapolated = wp.zeros(self.row_count, dtype=float, device=self.device)
        self.multiplier_increment = wp.zeros(self.row_count, dtype=float, device=self.device)
        self.restart_criterion = wp.zeros(1, dtype=wp.float64, device=self.device)
        self.acceleration = wp.zeros(2, dtype=float, device=self.device)
        self.correction = wp.zeros(inverse_mass.shape[0], dtype=wp.vec3, device=self.device)
        self.free_displacement = wp.zeros_like(self.correction)
        self.maximum_violation = wp.zeros(1, dtype=float, device=self.device)

    def project(self, previous_q: wp.array, trial_q: wp.array, trial_qd: wp.array, dt: float):
        """Correct self-contact closing motion, before volume and collision guards."""
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("contact projection timestep must be finite and positive")
        if previous_q.ptr == trial_q.ptr:
            raise ValueError("contact projection needs distinct previous and trial positions")
        for array in (previous_q, trial_q, trial_qd):
            if array.shape != self.inverse_mass.shape or array.dtype != wp.vec3 or array.device != self.device:
                raise ValueError("contact projection states must match the basis nodes and device")
        self.node_row_sum.zero_()
        self.multipliers.zero_()
        self.extrapolated.zero_()
        self.multiplier_increment.zero_()
        self.restart_criterion.zero_()
        self.acceleration.fill_(1.0)
        self.correction.zero_()
        self.maximum_violation.zero_()
        wp.launch(
            _prepare_displacement,
            self.inverse_mass.shape[0],
            inputs=[previous_q, self.inverse_mass, trial_q, self.free_displacement],
            device=self.device,
        )
        if self.row_count:
            wp.launch(
                _combine_rows,
                self.row_count,
                inputs=[
                    self.indices,
                    self.coefficients,
                    self.normals,
                    self.sample_stiffness,
                    self.row_offset,
                    self.combined,
                    self.packed_indices,
                    self.row_counts,
                    self.node_row_sum,
                ],
                device=self.device,
            )
            wp.launch(
                _row_majorizer,
                self.row_count,
                inputs=[
                    self.packed_indices,
                    self.combined,
                    self.row_counts,
                    self.normals,
                    self.inverse_mass,
                    self.node_row_sum,
                    self.row_offset,
                    self.free_displacement,
                    self.gaps,
                    self.denominator,
                    self.base_constraint,
                ],
                device=self.device,
            )
            for iteration in range(self.iterations):
                wp.launch(
                    _dual_step,
                    self.row_count,
                    inputs=[
                        self.packed_indices,
                        self.combined,
                        self.row_counts,
                        self.normals,
                        self.base_constraint,
                        self.denominator,
                        self.row_offset,
                        self.multipliers,
                        self.extrapolated,
                        self.multiplier_increment,
                        self.restart_criterion,
                        self.correction,
                    ],
                    device=self.device,
                )
                wp.launch(
                    _prepare_extrapolation,
                    max(1, self.inverse_mass.shape[0]),
                    inputs=[
                        self.restart_criterion,
                        iteration + 1 == self.iterations,
                        self.acceleration,
                        self.correction,
                    ],
                    device=self.device,
                )
                wp.launch(
                    _scatter_multipliers,
                    self.row_count,
                    inputs=[
                        self.packed_indices,
                        self.combined,
                        self.row_counts,
                        self.normals,
                        self.inverse_mass,
                        self.row_offset,
                        self.multipliers,
                        self.multiplier_increment,
                        self.acceleration,
                        self.extrapolated,
                        self.correction,
                    ],
                    device=self.device,
                )
            wp.launch(
                _apply_correction,
                self.inverse_mass.shape[0],
                inputs=[self.correction, trial_q],
                device=self.device,
            )
            wp.launch(
                _measure_violation,
                self.row_count,
                inputs=[
                    previous_q,
                    trial_q,
                    self.packed_indices,
                    self.combined,
                    self.row_counts,
                    self.normals,
                    self.gaps,
                    self.denominator,
                    self.row_offset,
                    self.maximum_violation,
                ],
                device=self.device,
            )
        wp.launch(
            _update_velocity,
            self.inverse_mass.shape[0],
            inputs=[previous_q, trial_q, dt, trial_qd],
            device=self.device,
        )
        return trial_q
