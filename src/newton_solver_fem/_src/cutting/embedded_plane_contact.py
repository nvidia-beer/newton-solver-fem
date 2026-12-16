# SPDX-License-Identifier: Apache-2.0
"""Conservative plane penalty on a frozen clipped-material boundary.

This helper defines its own conservative contact potential. It does not
reproduce CutSurfaceContact's predicted-gap force, implicit denominator,
damping, projection, or collision truncation. Self-collision is not included.
"""

import math

import numpy as np
import warp as wp


@wp.func
def _gap(q: wp.array[wp.vec3], nodes: wp.array2d[int], weights: wp.array[wp.vec4], sample: int, height: float):
    value = -wp.float64(height)
    for corner in range(4):
        value += wp.float64(weights[sample][corner]) * wp.float64(q[nodes[sample, corner]][2])
    return value


@wp.kernel
def _energy(
    q: wp.array[wp.vec3],
    nodes: wp.array2d[int],
    weights: wp.array[wp.vec4],
    stiffness: wp.array[wp.float64],
    height: float,
    energy: wp.array[wp.float64],
):
    sample = wp.tid()
    gap = wp.min(_gap(q, nodes, weights, sample, height), wp.float64(0.0))
    wp.atomic_add(energy, 0, wp.float64(0.5) * stiffness[sample] * gap * gap)


# Many samples push on one node. Added to the single-precision gradient one by one, their sum followed the order
# of the threads, and the order in which a cut lists its surface, in its last bits. Each push is therefore
# turned into whole units, the integers of a node are added, which is exact in any order, and the sum is rounded
# to single precision and added to the gradient once: the gradient has the same bits in every launch and for
# every order of the samples. One unit is a power of two [N]: the push of the stiffest sample at ``_GAP_RANGE``
# below the plane is at most 2^bits units; see EmbeddedPlaneContact.
_GAP_RANGE = 64.0


@wp.kernel(enable_backward=False)
def _scatter_pushes(
    q: wp.array[wp.vec3],
    nodes: wp.array2d[int],
    weights: wp.array[wp.vec4],
    stiffness: wp.array[wp.float64],
    height: float,
    sign: float,
    units_per_newton: wp.float64,
    largest_units: wp.float64,
    units: wp.array[wp.int64],
    gradient: wp.array[wp.vec3],
):
    sample = wp.tid()
    value = stiffness[sample] * wp.min(_gap(q, nodes, weights, sample, height), wp.float64(0.0))
    if wp.isfinite(value):
        if value < wp.float64(0.0):
            for corner in range(4):
                push = value * wp.float64(weights[sample][corner]) * units_per_newton
                wp.atomic_add(
                    units, nodes[sample, corner], wp.int64(wp.round(wp.clamp(push, -largest_units, largest_units)))
                )
    else:
        # A node at minus infinity reaches the result as it did: no order of additions changes an infinite
        # push. A NaN position has no gap and pushes nothing: the smaller of NaN and zero is zero.
        for corner in range(4):
            derivative = float(wp.float64(sign) * value * wp.float64(weights[sample][corner]))
            wp.atomic_add(gradient, nodes[sample, corner], wp.vec3(0.0, 0.0, derivative))


@wp.kernel(enable_backward=False)
def _add_node_pushes(
    touched: wp.array[int],
    newtons_per_unit: wp.float64,
    sign: float,
    units: wp.array[wp.int64],
    gradient: wp.array[wp.vec3],
):
    node = touched[wp.tid()]
    total = units[node]
    if total != wp.int64(0):
        # The one rounding of the sum [N] to single precision, and the one addition to the row of the node.
        derivative = float(wp.float64(sign) * (wp.float64(total) * newtons_per_unit))
        gradient[node] = gradient[node] + wp.vec3(0.0, 0.0, derivative)
        # The sums are empty again for the next evaluation.
        units[node] = wp.int64(0)


@wp.kernel(enable_backward=False)
def _diagonal(
    q: wp.array[wp.vec3],
    nodes: wp.array2d[int],
    weights: wp.array[wp.vec4],
    stiffness: wp.array[wp.float64],
    height: float,
    diagonal: wp.array[float],
):
    sample = wp.tid()
    if _gap(q, nodes, weights, sample, height) <= wp.float64(0.0):
        total = wp.float64(0.0)
        for corner in range(4):
            total += wp.abs(wp.float64(weights[sample][corner]))
        for corner in range(4):
            bound = stiffness[sample] * wp.abs(wp.float64(weights[sample][corner])) * total
            wp.atomic_add(diagonal, nodes[sample, corner], float(bound))


def _prefix(array, count):
    """Return the first ``count`` rows of a Warp array as a host array of its own.

    Only those rows are read back: the surface of a cutter is reserved for many times its active triangles.
    """
    if count == 0:
        # Warp refuses an empty slice; the empty prefix of the whole array has the type and the row shape.
        return array.numpy()[:0].copy()
    rows = array[:count].numpy()
    # On the CPU the rows are a view of the source, which the caller goes on editing.
    return rows.copy()


class EmbeddedPlaneContact:
    """Area-weighted, frictionless plane energy on actual clipped surface samples.

    Each active boundary triangle contributes its three embedded vertices with
    fixed material-area weight ``A_ref/3``. With barycentric row ``w_s`` and
    surface penalty ``k`` [N/m³], the energy is

    ``E(q) = .5 sum_s (k A_ref,s / 3) min(w_s @ q_z - height, 0)^2`` [J].

    The gradient scatters through ``w_s.T``. Its active Hessian couples all
    supporting mechanical nodes; ``add_diagonal`` supplies a conservative
    absolute-row-sum bound, not the exact coupled Hessian. The sample positions
    are reevaluated at every candidate while bindings and reference areas
    remain fixed throughout the solve. This vertex quadrature is not exact
    integration over the partially penetrating portion of a triangle.

    The gradient and the forces repeat bit for bit, in every launch and for
    every order of the surface samples: the pushes of the samples on a node
    are added as integers of a unit that is a power of two [N], and the sum
    of a node is rounded to single precision and added to its row once. The
    push of the stiffest sample at 64 m below the plane is at most ``2^b``
    units, with ``b`` equal to 60 minus the bit length of the largest number
    of samples on one node: 53 for up to 127 of them, which makes one unit
    about 2e-11 N at the stiffness of the cutting example. A push beyond
    twice that depth is bounded at it. The energy and the diagonal bound are
    sums of floating-point numbers in the order of the threads.

    Source arrays are copied. Construct a new helper after an accepted cut and
    bind it to the new objective; do not edit the snapshot during a solve.
    Pass ``model=...`` for CutModel snapshots so ``check_topology`` can reject
    stale contact after an in-place topology publication. That explicit host
    check belongs at objective construction or refresh.
    ``add_forces`` returns only the conservative force ``-dE/dq``;
    it is not the existing classic solver's compensated contact force API.
    """

    embedded = True

    def __init__(self, reference_q, surface, *, height=0.0, stiffness=1.0e8, model=None):
        if not math.isfinite(height) or not math.isfinite(stiffness) or stiffness < 0:
            raise ValueError("Plane height must be finite and stiffness finite and nonnegative")
        if reference_q.dtype != wp.vec3 or reference_q.ndim != 1:
            raise ValueError("Embedded plane contact requires a vec3 reference position array")
        if not reference_q.device.is_cpu:
            raise ValueError("Embedded plane contact requires CPU positions")
        if not np.isfinite(reference_q.numpy()).all():
            raise ValueError("Embedded plane reference positions must be finite")
        self.device, self.particle_count = reference_q.device, reference_q.size
        self.height, self.surface_stiffness = float(height), float(stiffness)
        arrays = (surface.vertex_nodes, surface.weights, surface.reference_area, surface.count)
        if any(array.device != self.device for array in arrays):
            raise ValueError("Embedded surface arrays must share the reference position device")
        if (
            surface.vertex_nodes.ndim != 2
            or surface.vertex_nodes.shape[1] != 4
            or surface.vertex_nodes.dtype != wp.int32
            or surface.weights.ndim != 1
            or surface.weights.dtype != wp.vec4
            or surface.reference_area.ndim != 1
            or surface.reference_area.dtype != wp.float32
            or surface.count.shape != (1,)
            or surface.count.dtype != wp.int32
        ):
            raise ValueError("Embedded surface needs int[N,4] nodes, vec4[N] weights, float areas and int[1] count")
        count = int(surface.count.numpy()[0])
        if count < 0 or count > min(
            surface.vertex_nodes.shape[0] // 3, surface.weights.size // 3, surface.reference_area.size
        ):
            raise ValueError("Embedded surface count exceeds its resident arrays")
        if getattr(surface, "error", None) is not None and np.any(surface.error.numpy() != 0):
            raise ValueError("Cannot snapshot an embedded surface with a construction error")
        nodes = _prefix(surface.vertex_nodes, 3 * count)
        weights = _prefix(surface.weights, 3 * count)
        areas = _prefix(surface.reference_area, count)
        if np.any(nodes < 0) or np.any(nodes >= self.particle_count):
            raise ValueError("Embedded surface nodes must reference model particles")
        # The four entries of a row are added in their order, column by column: a sum along an axis of four
        # entries takes several times as long.
        if (
            not np.isfinite(weights).all()
            or np.any(weights < -2e-6)
            or not np.allclose(
                ((weights[:, 0] + weights[:, 1]) + weights[:, 2]) + weights[:, 3], 1.0, rtol=0.0, atol=3e-6
            )
            or not np.isfinite(areas).all()
            or np.any(areas <= 0)
        ):
            raise ValueError("Embedded surface needs finite barycentric weights and positive reference areas")
        with np.errstate(over="ignore", invalid="ignore"):
            penalties = np.repeat(areas.astype(np.float64) * (self.surface_stiffness / 3), 3)
            absolute = np.abs(weights.astype(np.float64))
            row_sum = ((absolute[:, 0] + absolute[:, 1]) + absolute[:, 2]) + absolute[:, 3]
            bounds = penalties[:, None] * absolute * row_sum[:, None]
            # Each node adds its bounds in the order of the samples.
            flat_nodes = nodes.ravel()
            total_bound = np.bincount(flat_nodes, weights=bounds.ravel(), minlength=self.particle_count)
        if not np.isfinite(total_bound).all() or np.any(total_bound > np.finfo(np.float32).max):
            raise ValueError("Embedded floor curvature bounds must fit float32")
        self._model, self._model_revision = model, None
        if model is not None:
            if model.device != self.device or model.particle_count != self.particle_count:
                raise ValueError("Embedded contact model must match the particle pool and device")
            if hasattr(model, "cut_physical_mass"):
                if not hasattr(model, "cut_topology_revision"):
                    raise ValueError("Embedded cut contact requires a tracked CutModel topology revision")
                self._model_revision = int(model.cut_topology_revision)
                fragments = getattr(surface, "fragments", None)
                if fragments is None or fragments.dtype != wp.int32 or fragments.size < count:
                    raise ValueError("A cut surface must identify each sample's retained fragment")
                fragment_ids = _prefix(fragments, count)
                if np.any(fragment_ids < 0) or np.any(fragment_ids >= model.cut_fragment_count):
                    raise ValueError("Embedded surface fragments must belong to the active cut snapshot")
                expected_nodes = model.tet_indices.numpy()[fragment_ids]
                if np.any(nodes.reshape(count, 3, 4) != expected_nodes[:, None, :]):
                    raise ValueError("Embedded surface nodes differ from their cut fragment's mechanical basis")
                # A surface on active particles alone, the usual one, is settled by the flags of its nodes.
                inactive = (model.cut_physical_mass.numpy() <= 0)[nodes]
                if inactive.any() and np.any((weights != 0) & inactive):
                    raise ValueError("Embedded surface must not map nonzero weights to inactive cut particles")
        self.sample_count = 3 * count
        self.nodes = wp.array(nodes, dtype=int, device=self.device)
        self.weights = wp.array(weights, dtype=wp.vec4, device=self.device)
        self.reference_area = wp.array(areas, dtype=float, device=self.device)
        self.sample_stiffness = wp.array(penalties, dtype=wp.float64, device=self.device)
        # Integer sums of the pushes on every node, empty between two evaluations, and the nodes that a sample
        # with a weight and a stiffness pushes on. A push is at most 2^bits units, up to the rounding of the
        # weights, and is bounded at twice that; a node takes one push from each of its samples, fewer than
        # 2^bit_length of them: a sum stays below 2^62.
        self._units = wp.zeros(self.particle_count, dtype=wp.int64, device=self.device)
        touched = np.flatnonzero(total_bound > 0.0)
        self._touched = wp.array(touched, dtype=int, device=self.device)
        self._units_per_newton, self._largest_units = 0.0, 0.0
        largest = float(penalties.max()) if self.sample_count else 0.0
        if largest > 0.0 and len(touched):
            bits = 60 - int(np.bincount(flat_nodes).max()).bit_length()
            self._units_per_newton = 2.0 ** (bits - math.frexp(largest * _GAP_RANGE)[1])
            self._largest_units = 2.0 ** (bits + 1)

    def check_topology(self, model):
        """Reject stale bindings during explicit host-side objective setup."""
        if model.device != self.device or model.particle_count != self.particle_count:
            raise ValueError("Embedded contact model must match the particle pool and device")
        if hasattr(model, "cut_physical_mass") and self._model_revision is None:
            raise ValueError("Construct embedded cut contact with model= to bind its topology revision")
        if self._model is not None and model is not self._model:
            raise ValueError("Embedded contact belongs to a different model snapshot; rebuild after cuts")
        if self._model_revision is not None and self._model_revision != model.cut_topology_revision:
            raise ValueError("Embedded contact topology is stale; rebuild after cuts")

    def _check_positions(self, q):
        if q.shape != (self.particle_count,) or q.dtype != wp.vec3 or q.device != self.device:
            raise ValueError("Embedded floor positions must be vec3[N] on its device")

    def _check_energy(self, energy):
        if energy.shape != (1,) or energy.dtype != wp.float64 or energy.device != self.device:
            raise ValueError("Embedded floor energy must be float64[1] on its device")

    def add_energy(self, q, energy):
        """Add real penalty energy [J], supporting Warp Tape derivatives."""
        self._check_positions(q)
        self._check_energy(energy)
        if self.sample_count:
            wp.launch(
                _energy,
                self.sample_count,
                [q, self.nodes, self.weights, self.sample_stiffness, self.height, energy],
                device=self.device,
            )

    def add_energy_gradient(self, q, energy, gradient):
        """Add the same real energy [J] and its analytic position gradient [N]."""
        self._check_positions(gradient)
        self.add_energy(q, energy)
        self._scatter(q, gradient, 1.0)

    def add_gradient(self, q, gradient):
        """Add the analytic position gradient [N] of the penalty energy, without summing the energy.

        The gradient is that of ``add_energy_gradient``, from the same kernel. A caller that reads no
        energy saves the launch that adds every sample onto one float64.
        """
        self._check_positions(q)
        self._check_positions(gradient)
        self._scatter(q, gradient, 1.0)

    def add_forces(self, q, forces):
        """Add physical conservative forces [N], with no predictor compensation."""
        self._check_positions(q)
        self._check_positions(forces)
        self._scatter(q, forces, -1.0)

    def _scatter(self, q, result, sign):
        if self.sample_count and self._units_per_newton > 0.0:
            inputs = [q, self.nodes, self.weights, self.sample_stiffness, self.height, sign]
            scale = [wp.float64(self._units_per_newton), wp.float64(self._largest_units)]
            wp.launch(_scatter_pushes, self.sample_count, [*inputs, *scale, self._units, result], device=self.device)
            inputs = [self._touched, wp.float64(1.0 / self._units_per_newton), sign, self._units, result]
            wp.launch(_add_node_pushes, self._touched.shape[0], inputs, device=self.device)

    def add_diagonal(self, diagonal, q):
        """Add a conservative bound of active coupled normal curvature [N/m]."""
        self._check_positions(q)
        if diagonal.shape != (self.particle_count,) or diagonal.dtype != wp.float32 or diagonal.device != self.device:
            raise ValueError("Embedded floor diagonal must be float[N] on its device")
        if self.sample_count:
            wp.launch(
                _diagonal,
                self.sample_count,
                [q, self.nodes, self.weights, self.sample_stiffness, self.height, diagonal],
                device=self.device,
            )
