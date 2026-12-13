# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
#
# The elastic density is the smooth branch of this package's SolverFEM
# tetrahedron kernel, which comes from Newton's stable Neo-Hookean tetrahedra
# (Apache-2.0). The incremental potential with its damped inertial predictor
# and the element gradient V P Dm^-T from cofactor columns follow NeDO
# (nedo/energy, Apache-2.0).
"""Incremental potential of one implicit Euler step of a tetrahedral solid, with its nodal gradient."""

import math

import numpy as np
import warp as wp
from newton import Model, ParticleFlags

# One atomic target serialises the double-precision adds of all elements,
# which took longer than the elastic energy itself on the GB10 (0.035 ms of
# 0.065 ms at 38,730 elements). Spreading them over this many partial sums
# removes the wait; more targets gained nothing.
_ENERGY_PARTIAL_SUMS = 64

# A free node of a cut model is soft when its fragments keep less than this
# share of the rest stiffness of their whole tetrahedra. The network gives
# every node an update of one size, which is a few percent of the way of such
# a node to the minimiser of its own problem; docs/method.md has the measured
# shares and the runs that chose a tenth over a hundredth.
_SOFT_NODE_SHARE = 0.1

# The det F that ``raise_volumes`` asks of a cut fragment: the default minimum
# of ``CutVolumeGuard``, the only value that was run.
_VOLUME_FLOOR = 0.05


@wp.kernel(enable_backward=False)
def _begin_step(
    q: wp.array[wp.vec3],
    qd: wp.array[wp.vec3],
    fixed: wp.array[wp.int32],
    particle_world: wp.array[wp.int32],
    gravity: wp.array[wp.vec3],
    damped_dt: float,
    dt_squared: float,
    start: wp.array[wp.vec3],
    inertial_displacement: wp.array[wp.vec3],
):
    i = wp.tid()
    start[i] = q[i]
    if fixed[i] != 0:
        inertial_displacement[i] = wp.vec3(0.0)
    else:
        # A particle of no world carries the index -1, which reads the last entry: the global gravity.
        inertial_displacement[i] = damped_dt * qd[i] + dt_squared * gravity[particle_world[i]]


@wp.kernel(enable_backward=False)
def _finish_step(
    x: wp.array[wp.vec3],
    start: wp.array[wp.vec3],
    fixed: wp.array[wp.int32],
    inverse_dt: float,
    qd: wp.array[wp.vec3],
):
    i = wp.tid()
    if fixed[i] != 0:
        qd[i] = wp.vec3(0.0)
    else:
        qd[i] = inverse_dt * (x[i] - start[i])


@wp.kernel(enable_backward=False)
def _corner_gradients(
    x: wp.array[wp.vec3],
    tet_indices: wp.array2d[wp.int32],
    tet_poses: wp.array[wp.mat33],
    tet_constants: wp.array[wp.vec4],
    corner_gradient: wp.array[wp.vec3],
):
    e = wp.tid()
    x0 = x[tet_indices[e, 0]]
    d1 = x[tet_indices[e, 1]] - x0
    d2 = x[tet_indices[e, 2]] - x0
    d3 = x[tet_indices[e, 3]] - x0
    inverse_rest = tet_poses[e]
    constants = tet_constants[e]
    F = wp.matrix_from_cols(d1, d2, d3) * inverse_rest
    # cof(F) Dm^-T = cof(Ds) / (6 V) and det F = det(Ds) / (6 V): the volume
    # term needs the current edges only, without a product with the rest shape.
    c1 = wp.cross(d2, d3)
    c2 = wp.cross(d3, d1)
    c3 = wp.cross(d1, d2)
    J = constants[3] * wp.dot(d1, c1)
    shear = constants[0] * (1.0 - 1.0 / (wp.ddot(F, F) + 1.0))
    pressure = constants[1] * constants[3] * (J - constants[2])
    H = shear * F * wp.transpose(inverse_rest)
    g1 = wp.vec3(H[0, 0], H[1, 0], H[2, 0]) + pressure * c1
    g2 = wp.vec3(H[0, 1], H[1, 1], H[2, 1]) + pressure * c2
    g3 = wp.vec3(H[0, 2], H[1, 2], H[2, 2]) + pressure * c3
    # Corner c of element e is stored at c T + e. Neighbouring threads then
    # write neighbouring memory; with the four corners of an element side by
    # side this kernel took three times as long on the GB10.
    count = tet_indices.shape[0]
    corner_gradient[e] = -(g1 + g2 + g3)
    corner_gradient[count + e] = g1
    corner_gradient[2 * count + e] = g2
    corner_gradient[3 * count + e] = g3


@wp.kernel(enable_backward=False)
def _nodal_gradient(
    x: wp.array[wp.vec3],
    start: wp.array[wp.vec3],
    inertial_displacement: wp.array[wp.vec3],
    fixed: wp.array[wp.int32],
    inertia_stiffness: wp.array[float],
    floor_stiffness: wp.array[float],
    floor_axis: int,
    floor_height: float,
    corner_offsets: wp.array[wp.int32],
    corner_ids: wp.array[wp.int32],
    corner_gradient: wp.array[wp.vec3],
    out: wp.array[wp.vec3],
):
    i = wp.tid()
    if fixed[i] != 0:
        out[i] = wp.vec3(0.0)
        return
    # Each row is summed by one thread in the stored corner order, so the
    # result does not depend on how the device schedules the elements.
    gradient = inertia_stiffness[i] * ((x[i] - start[i]) - inertial_displacement[i])
    gradient[floor_axis] += floor_stiffness[i] * wp.min(x[i][floor_axis] - floor_height, 0.0)
    for slot in range(corner_offsets[i], corner_offsets[i + 1]):
        gradient += corner_gradient[corner_ids[slot]]
    out[i] = gradient


@wp.kernel(enable_backward=False)
def _elastic_energy(
    x: wp.array[wp.vec3],
    tet_indices: wp.array2d[wp.int32],
    tet_poses: wp.array[wp.mat33],
    tet_constants: wp.array[wp.vec4d],
    partial: wp.array[wp.float64],
):
    e = wp.tid()
    x0 = wp.vec3d(x[tet_indices[e, 0]])
    d1 = wp.vec3d(x[tet_indices[e, 1]]) - x0
    d2 = wp.vec3d(x[tet_indices[e, 2]]) - x0
    d3 = wp.vec3d(x[tet_indices[e, 3]]) - x0
    constants = tet_constants[e]
    F = wp.matrix_from_cols(d1, d2, d3) * wp.mat33d(tet_poses[e])
    invariant = wp.ddot(F, F)
    J = constants[3] * wp.dot(d1, wp.cross(d2, d3))
    half = wp.float64(0.5)
    one = wp.float64(1.0)
    # Both brackets vanish at F = I, which places the constant psi_0 without
    # subtracting two large numbers: (J - alpha)^2 - (1 - alpha)^2 = (J - 1) (J + 1 - 2 alpha).
    shear = (invariant - wp.float64(3.0)) - wp.log(wp.float64(0.25) * (invariant + one))
    volume = (J - one) * (J + one - wp.float64(2.0) * constants[2])
    wp.atomic_add(partial, e % partial.shape[0], half * (constants[0] * shear + constants[1] * volume))


@wp.kernel(enable_backward=False)
def _nodal_energy(
    x: wp.array[wp.vec3],
    start: wp.array[wp.vec3],
    inertial_displacement: wp.array[wp.vec3],
    inertia_stiffness: wp.array[float],
    floor_stiffness: wp.array[float],
    floor_axis: int,
    floor_height: float,
    partial: wp.array[wp.float64],
):
    i = wp.tid()
    offset = (wp.vec3d(x[i]) - wp.vec3d(start[i])) - wp.vec3d(inertial_displacement[i])
    gap = wp.min(wp.float64(x[i][floor_axis]) - wp.float64(floor_height), wp.float64(0.0))
    inertia = wp.float64(inertia_stiffness[i]) * wp.dot(offset, offset)
    floor = wp.float64(floor_stiffness[i]) * gap * gap
    wp.atomic_add(partial, i % partial.shape[0], wp.float64(0.5) * (inertia + floor))


@wp.kernel(enable_backward=False)
def _collect_energy(partial: wp.array[wp.float64], out: wp.array[wp.float64]):
    k = wp.tid()
    wp.atomic_add(out, 0, partial[k])
    partial[k] = wp.float64(0.0)


@wp.kernel(enable_backward=False)
def _soft_node_steps(
    x: wp.array[wp.vec3],
    start: wp.array[wp.vec3],
    inertial_displacement: wp.array[wp.vec3],
    inertia_stiffness: wp.array[float],
    floor_stiffness: wp.array[float],
    floor_axis: int,
    floor_height: float,
    tet_indices: wp.array2d[wp.int32],
    tet_poses: wp.array[wp.mat33],
    tet_constants: wp.array[wp.vec4],
    corner_offsets: wp.array[wp.int32],
    corner_ids: wp.array[wp.int32],
    nodes: wp.array[wp.int32],
    relaxation: wp.array[float],
    update: wp.array[wp.vec3],
):
    k = wp.tid()
    i = nodes[k]
    # Gradient [N] and second derivative [N/m] of the potential in the node alone: inertia, floor, its corners.
    gradient = inertia_stiffness[i] * ((x[i] - start[i]) - inertial_displacement[i])
    hessian = inertia_stiffness[i] * wp.identity(3, float)
    if x[i][floor_axis] < floor_height:
        normal = wp.vec3(0.0)
        normal[floor_axis] = 1.0
        gradient += (floor_stiffness[i] * (x[i][floor_axis] - floor_height)) * normal
        hessian += floor_stiffness[i] * wp.outer(normal, normal)
    count = tet_indices.shape[0]
    for slot in range(corner_offsets[i], corner_offsets[i + 1]):
        corner = corner_ids[slot] // count
        e = corner_ids[slot] - corner * count
        x0 = x[tet_indices[e, 0]]
        d1 = x[tet_indices[e, 1]] - x0
        d2 = x[tet_indices[e, 2]] - x0
        d3 = x[tet_indices[e, 3]] - x0
        inverse_rest = tet_poses[e]
        constants = tet_constants[e]
        F = wp.matrix_from_cols(d1, d2, d3) * inverse_rest
        # b [1/m]: the gradient of the shape function of the corner, a row of Dm^-1 or minus their sum.
        # n [m^2]: cof(F) b / det(Dm^-1), a column of cof(Ds) or minus their sum.
        row1 = wp.vec3(inverse_rest[0, 0], inverse_rest[0, 1], inverse_rest[0, 2])
        row2 = wp.vec3(inverse_rest[1, 0], inverse_rest[1, 1], inverse_rest[1, 2])
        row3 = wp.vec3(inverse_rest[2, 0], inverse_rest[2, 1], inverse_rest[2, 2])
        c1 = wp.cross(d2, d3)
        c2 = wp.cross(d3, d1)
        c3 = wp.cross(d1, d2)
        b = -(row1 + row2 + row3)
        n = -(c1 + c2 + c3)
        if corner == 1:
            b = row1
            n = c1
        elif corner == 2:
            b = row2
            n = c2
        elif corner == 3:
            b = row3
            n = c3
        invariant = wp.ddot(F, F)
        J = constants[3] * wp.dot(d1, c1)
        shear = constants[0] * (1.0 - 1.0 / (invariant + 1.0))
        stretch = F * b
        volume = constants[3] * n
        gradient += shear * stretch + (constants[1] * (J - constants[2])) * volume
        hessian += (shear * wp.dot(b, b)) * wp.identity(3, float)
        hessian += (2.0 * constants[0] / ((invariant + 1.0) * (invariant + 1.0))) * wp.outer(stretch, stretch)
        hessian += constants[1] * wp.outer(volume, volume)
    # The inverse divides by the determinant, the cube of the stiffness of the node: scaled to unit mean
    # diagonal first, it stays in the range of single precision however little stiffness the node keeps.
    scale = 3.0 / wp.trace(hessian)
    update[i] = -relaxation[k] * (wp.inverse(scale * hessian) * (scale * gradient))


@wp.func
def _longest_edge(a: wp.vec3, b: wp.vec3, c: wp.vec3):
    """Longest of the six edges [m] of a tetrahedron with the edge vectors ``a``, ``b``, ``c`` from one corner."""
    squared = wp.max(wp.max(wp.dot(a, a), wp.dot(b, b)), wp.dot(c, c))
    squared = wp.max(squared, wp.max(wp.dot(a - b, a - b), wp.max(wp.dot(a - c, a - c), wp.dot(b - c, b - c))))
    return wp.sqrt(squared)


@wp.kernel(enable_backward=False)
def _volume_requests(
    x: wp.array[wp.vec3],
    fragments: wp.array[wp.int32],
    tet_indices: wp.array2d[wp.int32],
    tet_poses: wp.array[wp.mat33],
    inverse_mass: wp.array[float],
    floor: float,
    request: wp.array[wp.vec3],
    asks: wp.array[wp.int32],
):
    k = wp.tid()
    e = fragments[k]
    i0, i1, i2, i3 = tet_indices[e, 0], tet_indices[e, 1], tet_indices[e, 2], tet_indices[e, 3]
    a = x[i1] - x[i0]
    b = x[i2] - x[i0]
    c = x[i3] - x[i0]
    inverse_volume = wp.determinant(tet_poses[e])
    J = wp.dot(a, wp.cross(b, c)) * inverse_volume
    # dJ/dX of the four corners [1/m]; they sum to zero.
    g1 = wp.cross(b, c) * inverse_volume
    g2 = wp.cross(c, a) * inverse_volume
    g3 = wp.cross(a, b) * inverse_volume
    g0 = -(g1 + g2 + g3)
    w0, w1, w2, w3 = inverse_mass[i0], inverse_mass[i1], inverse_mass[i2], inverse_mass[i3]
    denominator = w0 * wp.dot(g0, g0) + w1 * wp.dot(g1, g1) + w2 * wp.dot(g2, g2) + w3 * wp.dot(g3, g3)
    multiplier = float(0.0)
    asking = int(0)
    if J < floor and denominator > 0.0:
        # Near a collapse dJ/dX is small and the step to the floor long: no corner moves further than a quarter
        # of the longest edge, now or at rest, as in CutVolumeGuard. One factor for the four corners keeps
        # sum_i m_i dX_i = 0.
        rest = wp.inverse(tet_poses[e])
        ra = wp.vec3(rest[0, 0], rest[1, 0], rest[2, 0])
        rb = wp.vec3(rest[0, 1], rest[1, 1], rest[2, 1])
        rc = wp.vec3(rest[0, 2], rest[1, 2], rest[2, 2])
        radius = 0.25 * wp.min(_longest_edge(a, b, c), _longest_edge(ra, rb, rc))
        furthest = wp.max(
            wp.max(w0 * wp.length(g0), w1 * wp.length(g1)), wp.max(w2 * wp.length(g2), w3 * wp.length(g3))
        )
        multiplier = wp.min((floor - J) / denominator, radius / furthest)
        asking = 1
    # Corner c of fragment k is stored at c K + k, as the corner gradients are.
    count = fragments.shape[0]
    request[k] = (w0 * multiplier) * g0
    request[count + k] = (w1 * multiplier) * g1
    request[2 * count + k] = (w2 * multiplier) * g2
    request[3 * count + k] = (w3 * multiplier) * g3
    asks[k] = asking


@wp.kernel(enable_backward=False)
def _sum_volume_requests(
    request: wp.array[wp.vec3],
    asks: wp.array[wp.int32],
    corner_offsets: wp.array[wp.int32],
    corner_ids: wp.array[wp.int32],
    correction: wp.array[wp.vec3],
    most_asks: wp.array[wp.int32],
):
    k = wp.tid()
    count = asks.shape[0]
    # One thread sums the requests at a node in the stored corner order, so the sum repeats bit for bit.
    total = wp.vec3(0.0)
    asking = int(0)
    for slot in range(corner_offsets[k], corner_offsets[k + 1]):
        total += request[corner_ids[slot]]
        asking += asks[corner_ids[slot] % count]
    correction[k] = total
    wp.atomic_max(most_asks, 0, asking)


@wp.kernel(enable_backward=False)
def _apply_volume_corrections(
    correction: wp.array[wp.vec3],
    most_asks: wp.array[wp.int32],
    nodes: wp.array[wp.int32],
    x: wp.array[wp.vec3],
):
    k = wp.tid()
    if most_asks[0] > 0:
        # One factor for all nodes keeps the requests of a fragment in their ratio where fragments share nodes.
        x[nodes[k]] = x[nodes[k]] + correction[k] / float(most_asks[0])


def _host(values, dtype):
    """Return a host copy of a NumPy-compatible or Warp array."""
    return np.asarray(values.numpy() if isinstance(values, wp.array) else values, dtype=dtype)


def _stable_order(keys: np.ndarray, key_count: int) -> np.ndarray:
    """Return the indices that sort ``keys`` and keep equal keys in their order, shape (len(keys),), int64.

    ``keys`` are integers in ``[0, key_count)``. The result is that of ``np.argsort(keys, kind="stable")``,
    which merges runs and takes more than twice as long as the one sort here: each key is written above its
    position in one integer of 64 bits, ``key << bits | position``; these numbers are distinct, and sorted
    they hold the positions in the order asked for.
    """
    count = len(keys)
    bits = max(int(count - 1).bit_length(), 1)
    if (max(int(key_count), 1) - 1) >> (63 - bits):
        # A key and a position do not fit one integer of 64 bits together.
        return np.argsort(keys, kind="stable")
    order = keys.astype(np.int64)
    order <<= bits
    order |= np.arange(count, dtype=np.int64)
    order.sort()
    order &= (1 << bits) - 1
    return order


def _distinct_nodes(nodes: np.ndarray, node_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the distinct values of ``nodes`` in ascending order and the index of each entry among them.

    ``nodes`` are integers in ``[0, node_count)``. The pair is that of ``np.unique(nodes, return_inverse=True)``,
    found by a flag per node in place of a sort.
    """
    present = np.zeros(node_count, dtype=np.bool_)
    present[nodes] = True
    index = np.cumsum(present)
    index -= 1
    return np.flatnonzero(present).astype(nodes.dtype), index[nodes]


def area_lumped_stiffness(rest_positions, surface_triangles, stiffness: float) -> np.ndarray:
    """Return the nodal floor stiffness [N/m] of a surface penalty [N/m^3], shape (N,), float64.

    Each boundary triangle gives one third of its rest area to each of its
    vertices; interior nodes receive zero. The arithmetic is that of
    ``PlaneContact``: from the same single-precision positions, such as
    ``model.particle_q``, both give identical nodal values. The positions are
    used in the precision they are given in, as ``newton.ModelBuilder`` uses
    them for the rest shapes of the elements. Double-precision vertices that
    single precision does not hold exactly therefore give values that differ
    from those of ``PlaneContact`` by the rounding of the positions: of order
    ``eps |x| / L`` of the value for coordinates of size ``|x|`` and edges of
    length ``L``, which is 1e-6 on the Baymax mesh.

    Args:
        rest_positions: Rest positions [m], NumPy or Warp array of shape (N, 3).
        surface_triangles: Boundary triangles, integer node indices, shape (F, 3).
        stiffness: Surface penalty [N/m^3], finite and nonnegative.
    """
    if not math.isfinite(stiffness) or stiffness < 0.0:
        raise ValueError("The surface stiffness must be finite and nonnegative.")
    positions = _host(rest_positions, np.float64)
    triangles = _host(surface_triangles, None)
    if positions.ndim != 2 or positions.shape[1] != 3 or not np.isfinite(positions).all():
        raise ValueError("The rest positions must be finite with shape (N, 3).")
    if (
        triangles.ndim != 2
        or triangles.shape[1] != 3
        or not np.issubdtype(triangles.dtype, np.integer)
        or (triangles.size and (triangles.min() < 0 or triangles.max() >= len(positions)))
    ):
        raise ValueError("The surface triangles must be integer node indices of shape (F, 3) inside the mesh.")
    corners = positions[triangles]
    areas = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2.0
    if np.any(areas <= 0.0) or len(np.unique(np.sort(triangles, axis=1), axis=0)) != len(triangles):
        raise ValueError("The surface triangles must be distinct and nondegenerate.")
    lumped = np.zeros(len(positions), dtype=np.float64)
    np.add.at(lumped, triangles.reshape(-1), np.repeat(areas / 3.0, 3))
    return lumped * float(stiffness)


class IncrementalPotential:
    """Incremental potential ``G(X)`` [J] of one implicit Euler step and its nodal gradient [N].

    ``G(X) = sum_i m_i/(2 h^2) |X_i - x_i - d_i|^2 + sum_e V_e psi(F_e(X))
    + 1/2 sum_i k_i min(n.X_i - height, 0)^2``

    ``x`` are the positions at the start of the step and
    ``d_i = h exp(-c h) v_i + h^2 g_i`` is the inertial displacement for the
    velocities ``v`` at the start of the step, the mass damping ``c`` and the
    gravity ``g_i`` of the world of particle ``i``. As in Newton's solvers
    that is the entry ``model.particle_world[i]`` of ``model.gravity``, and
    the last entry for a particle of no world. ``model.gravity`` is read on
    the device at every ``begin_step``. A minimiser of ``G`` is the end
    position of the step.

    The elastic density is the stable Neo-Hookean one of ``SolverFEM`` on its
    smooth branch, without its stretch clamp and its volume floor:
    ``psi(F) = mu/2 (I_C - 3) - mu/2 log(I_C + 1) + lambda/2 (J - alpha)^2 + psi_0``
    with ``I_C = |F|_F^2``, ``J = det F``, ``alpha = 1 + 3 mu / (4 lambda)`` and
    ``psi_0`` such that ``psi(I) = 0``. Its first Piola stress is
    ``P = mu (1 - 1/(I_C + 1)) F + lambda (J - alpha) cof F``. Neither divides
    by ``J``, so both stay finite for inverted and collapsed elements. The
    damping column of ``model.tet_materials`` is not used: this potential has
    no viscous term.

    The floor is the plane ``n.X = height`` with ``n`` the unit vector of
    ``model.up_axis``; it is the conservative penalty of ``PlaneContact``.

    Masses, particle flags, rest shapes and materials are read once at
    construction. Tetrahedra whose ``mu`` and ``lambda`` are both zero carry no
    material and are left out. A particle with zero inverse mass is fixed:
    its gradient row is zero, its inertial displacement is zero and
    ``finish_step`` gives it zero velocity. Its energy terms are kept; they
    are constant while the caller leaves it at its start position.

    A particle without the ``ACTIVE`` flag is not part of the potential. The
    potential holds one row per active particle, in the order of the model:
    ``active_particles`` lists their model indices, and every array that the
    methods take or keep has the shape (R,) of the rows. With every particle
    active the rows are the particles of the model, R = N, and no index is
    kept. A tetrahedron with material on an inactive particle is refused.

    Call ``begin_step`` once per step, before ``gradient``, ``energy`` and
    ``finish_step``. These four methods only launch kernels on buffers
    allocated here and may be recorded in a CUDA graph. The model holds a
    single world.

    On a model with ``cut_volume_fractions``, as ``CutModel`` builds, two
    further methods serve an optimizer whose updates have one size for all
    nodes. ``soft_node_steps`` gives the nodes that a cut left with less than
    a tenth of their rest stiffness a Newton step of ``G`` in each node alone,
    and ``raise_volumes`` moves a proposal towards ``det F >= 0.05`` in its
    cut fragments. Both only launch kernels on buffers allocated here, may be
    recorded in a CUDA graph, repeat bit for bit, and launch nothing on a
    model without such nodes or fragments.

    Args:
        model: Model with tetrahedra from ``newton.ModelBuilder``, N particles.
        dt: Step size ``h`` [s].
        mass_damping: Mass-proportional damping rate ``c`` [1/s].
        floor_stiffness: Nodal floor stiffness ``k`` [N/m], NumPy or Warp
            array of shape (N,) with one value per particle of the model, or
            ``None`` for no floor. See :func:`area_lumped_stiffness`. The
            values of inactive particles are not used.
        floor_height: Position of the floor along the up axis [m].

    Attributes:
        device: Warp device of the model and of every buffer.
        particle_count: Number of rows ``R``, the active particles.
        active_particles: Model index of the particle of each row, ascending,
            shape (R,), int32, or ``None`` when every particle of the model is
            active and row ``i`` is particle ``i``; to be read only.
        dt: Step size ``h`` [s].
        fixed: 1 where the particle of the row is fixed, else 0, shape (R,),
            int32; set at construction and to be read only.
        start: Positions ``x`` at the start of the step [m], shape (R,).
        inertial_displacement: ``d`` [m], shape (R,), zero on fixed rows.
        soft_nodes: Rows of the soft nodes, ascending, shape (K,), int32, or
            ``None`` without one; to be read only. A free node is soft when
            its fragments keep less than a tenth of the rest stiffness
            ``sum_e V_e (mu_e + lambda_e) |b_e|^2`` of their whole tetrahedra,
            ``b_e`` [1/m] being the gradient of its shape function in ``e``,
            and every one of them has ``mu > 0``.
    """

    def __init__(
        self,
        model: Model,
        dt: float,
        *,
        mass_damping: float = 0.0,
        floor_stiffness=None,
        floor_height: float = 0.0,
    ):
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("The step size must be finite and positive.")
        if not math.isfinite(mass_damping) or mass_damping < 0.0:
            raise ValueError("The mass damping must be finite and nonnegative.")
        if not math.isfinite(floor_height):
            raise ValueError("The floor height must be finite.")
        if model.particle_count == 0:
            raise ValueError("The incremental potential needs a model with particles.")
        if model.world_count > 1:
            raise ValueError("The incremental potential supports a single world.")
        self.device = model.device
        self.dt = float(dt)

        active = (model.particle_flags.numpy() & int(ParticleFlags.ACTIVE)) != 0
        if not active.any():
            raise ValueError("The incremental potential needs an active particle.")
        # The rows of the potential: every particle of the model, or its active ones.
        rows = slice(None) if active.all() else np.flatnonzero(active).astype(np.int32)
        compact = not isinstance(rows, slice)
        self.particle_count = len(rows) if compact else int(model.particle_count)
        count = self.particle_count

        mass = model.particle_mass.numpy().astype(np.float64)[rows]
        fixed = model.particle_inv_mass.numpy()[rows] == 0.0
        if not np.all(np.isfinite(mass[~fixed]) & (mass[~fixed] > 0.0)):
            raise ValueError("Every free particle needs a finite positive mass.")

        if floor_stiffness is None:
            floor = np.zeros(count, dtype=np.float64)
        else:
            floor = _host(floor_stiffness, np.float64)
            # Only the rows of the potential are read: the value of a particle that is not active is not used.
            floor = floor[rows] if floor.shape == (model.particle_count,) else None
            if floor is None or not np.isfinite(floor).all() or np.any(floor < 0.0):
                raise ValueError("The floor stiffness must be finite and nonnegative with one value per particle.")

        if model.tet_count:
            materials = model.tet_materials.numpy().astype(np.float64)
            mu, lam = materials[:, 0], materials[:, 1]
            used = (mu != 0.0) | (lam != 0.0)
            mu, lam = mu[used], lam[used]
            if not np.all(np.isfinite(mu) & np.isfinite(lam) & (mu >= 0.0) & (lam > 0.0)):
                raise ValueError("Every tetrahedron with material needs finite mu >= 0 and lambda > 0.")
            indices = model.tet_indices.numpy().reshape(-1, 4)[used]
            if compact:
                row_of_particle = np.full(model.particle_count, -1, dtype=np.int32)
                row_of_particle[rows] = np.arange(count, dtype=np.int32)
                indices = row_of_particle[indices]
                if indices.size and indices.min() < 0:
                    raise ValueError("A tetrahedron with material references a particle without the ACTIVE flag.")
            poses = model.tet_poses.numpy()[used]
            inverse_volume = 6.0 * np.linalg.det(poses.astype(np.float64))
            if not np.all(np.isfinite(inverse_volume) & (inverse_volume > 0.0)):
                raise ValueError("Every tetrahedron with material needs a finite rest shape of positive volume.")
        else:
            mu = lam = inverse_volume = np.zeros(0, dtype=np.float64)
            indices = np.zeros((0, 4), dtype=np.int32)
            poses = np.zeros((0, 3, 3), dtype=np.float32)
        # (V mu [J], V lambda [J], alpha, 1/(6 V) [1/m^3]). The gradient reads
        # them rounded to single precision. The energy needs them in double
        # precision: it is first order in J - 1 at rest, where a rounded rest
        # volume would leave an offset.
        volume = 1.0 / inverse_volume
        constants = np.stack((volume * mu, volume * lam, 1.0 + 0.75 * mu / lam, inverse_volume / 6.0), axis=1)
        # Corner c of element e has the id c T + e. A stable sort by node lists
        # the corners of each node in ascending id, a fixed summation order.
        corners = indices.T.reshape(-1)
        offsets = np.zeros(count + 1, dtype=np.int32)
        offsets[1:] = np.cumsum(np.bincount(corners, minlength=count))
        # What the solver that owns this potential needs of the model once more, as the host arrays read
        # here: the model index of each row (None where the rows are the particles), the fixed rows, the
        # masses [kg] of the rows and the rows of the corners of the tetrahedra with material. Not kept in
        # step with the device arrays; to be read only.
        self._host_particles = rows if compact else None
        self._host_fixed = fixed
        self._host_mass = mass
        self._host_tets = indices

        def array(values, dtype):
            return wp.array(values, dtype=dtype, device=self.device)

        self.active_particles = array(rows, wp.int32) if compact else None
        self.fixed = array(fixed.astype(np.int32), wp.int32)
        self.start = wp.zeros(count, dtype=wp.vec3, device=self.device)
        self.inertial_displacement = wp.zeros(count, dtype=wp.vec3, device=self.device)
        self._particle_world = array(model.particle_world.numpy()[rows], wp.int32) if compact else model.particle_world
        self._gravity = model.gravity
        self._damped_dt = self.dt * math.exp(-float(mass_damping) * self.dt)
        self._inertia_stiffness = array(mass / self.dt**2, wp.float32)
        self._floor_stiffness = array(floor, wp.float32)
        self._floor_axis = int(model.up_axis)
        self._floor_height = float(floor_height)
        self._tet_count = len(indices)
        self._tet_indices = array(indices, wp.int32)
        self._tet_poses = array(poses, wp.mat33)
        self._tet_constants = array(constants, wp.vec4)
        self._tet_constants_double = array(constants, wp.vec4d)
        self._corner_offsets = array(offsets, wp.int32)
        self._corner_ids = array(_stable_order(corners, count), wp.int32)
        self._corner_gradient = wp.zeros(4 * self._tet_count, dtype=wp.vec3, device=self.device)
        self._energy_partial = wp.zeros(_ENERGY_PARTIAL_SUMS, dtype=wp.float64, device=self.device)

        self.soft_nodes = None
        self._cut_fragments = None
        fractions = getattr(model, "cut_volume_fractions", None)
        cut = np.zeros(0, dtype=np.int32)
        if fractions is not None and len(indices):
            # The materials of a fragment are those of its tetrahedron times its volume fraction.
            fraction = fractions.numpy().astype(np.float64)[used]
            cut = np.flatnonzero(fraction < 1.0).astype(np.int32)
        if len(cut):
            # Corner c of cut fragment k has the id c K + k; the nodes of the cut fragments sum them in that order.
            cut_corners = indices[cut].T.reshape(-1)
            cut_nodes, node_of_corner = _distinct_nodes(cut_corners, count)
            cut_offsets = np.zeros(len(cut_nodes) + 1, dtype=np.int32)
            cut_offsets[1:] = np.cumsum(np.bincount(node_of_corner, minlength=len(cut_nodes)))
            self._cut_fragments = array(cut, wp.int32)
            self._cut_nodes = array(cut_nodes, wp.int32)
            self._cut_corner_offsets = array(cut_offsets, wp.int32)
            self._cut_corner_ids = array(_stable_order(node_of_corner, len(cut_nodes)), wp.int32)
            inverse_mass = np.zeros(count)
            inverse_mass[~fixed] = 1.0 / mass[~fixed]
            self._inverse_mass = array(inverse_mass, wp.float32)
            self._volume_request = wp.zeros(4 * len(cut), dtype=wp.vec3, device=self.device)
            self._volume_asks = wp.zeros(len(cut), dtype=wp.int32, device=self.device)
            self._volume_correction = wp.zeros(len(cut_nodes), dtype=wp.vec3, device=self.device)
            self._volume_most_asks = wp.zeros(1, dtype=wp.int32, device=self.device)
            # Rest stiffness of a corner up to a common factor: V (mu + lambda) |b|^2 with b [1/m] the gradient
            # of its shape function, a row of the inverse rest edge matrix or minus their sum. The three terms
            # of a sum are added in their order, column by column: a sum along an axis of three entries takes
            # several times as long.
            b = poses.astype(np.float64)
            stiffness = volume * (mu + lam)
            kept = np.empty((len(indices), 4), dtype=np.float64)
            first = -((b[:, 0] + b[:, 1]) + b[:, 2])
            first *= first
            kept[:, 0] = stiffness * ((first[:, 0] + first[:, 1]) + first[:, 2])
            b *= b
            kept[:, 1:] = stiffness[:, None] * ((b[:, :, 0] + b[:, :, 1]) + b[:, :, 2])
            flat = indices.reshape(-1)
            node_kept = np.bincount(flat, weights=kept.reshape(-1), minlength=count)
            kept /= fraction[:, None]
            node_whole = np.bincount(flat, weights=kept.reshape(-1), minlength=count)
            # Without shear stiffness in a fragment only the inertia would bound the step along its faces.
            shearless = np.zeros(count, dtype=np.bool_)
            shearless[indices[mu == 0.0]] = True
            soft = (node_kept < _SOFT_NODE_SHARE * node_whole) & ~fixed & ~shearless
            if soft.any():
                # The soft nodes step at once from one iterate. With k of them in a fragment each takes 1 / k
                # of its step, so that the weights of the soft corners of any fragment sum to at most 1: a
                # node takes the largest k of its fragments, written here in ascending k.
                together = np.zeros(count)
                soft_corners = soft[indices].sum(axis=1)
                for number in range(1, 5):
                    together[indices[soft_corners == number]] = number
                self.soft_nodes = array(np.flatnonzero(soft), wp.int32)
                self._soft_relaxation = array(1.0 / together[soft], wp.float32)

    def begin_step(self, q: wp.array[wp.vec3], qd: wp.array[wp.vec3]) -> None:
        """Store the start positions ``q`` [m] and the inertial displacement of the velocities ``qd`` [m/s].

        Both have the shape (R,) of the rows.
        """
        wp.launch(
            _begin_step,
            self.particle_count,
            [q, qd, self.fixed, self._particle_world, self._gravity, self._damped_dt, self.dt * self.dt],
            [self.start, self.inertial_displacement],
            device=self.device,
        )

    def gradient(self, x: wp.array[wp.vec3], out: wp.array[wp.vec3]) -> None:
        """Write ``out_i = dG/dX_i`` [N] at the positions ``x`` [m], shape (R,); fixed rows are exactly zero.

        The result is bitwise repeatable: elements write their four corner
        gradients to their own slots and each node sums its slots in a fixed order.
        """
        wp.launch(
            _corner_gradients,
            self._tet_count,
            [x, self._tet_indices, self._tet_poses, self._tet_constants],
            [self._corner_gradient],
            device=self.device,
        )
        wp.launch(
            _nodal_gradient,
            self.particle_count,
            [
                x,
                self.start,
                self.inertial_displacement,
                self.fixed,
                self._inertia_stiffness,
                self._floor_stiffness,
                self._floor_axis,
                self._floor_height,
                self._corner_offsets,
                self._corner_ids,
                self._corner_gradient,
            ],
            [out],
            device=self.device,
        )

    def energy(self, x: wp.array[wp.vec3], out: wp.array[wp.float64]) -> None:
        """Add ``G(x)`` [J] at the positions ``x`` [m], shape (R,), to ``out[0]`` (float64, shape (1,)).

        The caller zeroes ``out``.

        The sum is formed in double precision from the stored single-precision
        positions, so differences between nearby states are resolved. On a
        CUDA device its terms are added in the order the threads arrive, so
        repeated calls agree to the rounding of that sum only, 4e-16 of the
        value at 38,730 elements, and not bit for bit as ``gradient`` does. A
        step that branches on a comparison of energies is therefore not
        bitwise repeatable.
        """
        wp.launch(
            _elastic_energy,
            self._tet_count,
            [x, self._tet_indices, self._tet_poses, self._tet_constants_double],
            [self._energy_partial],
            device=self.device,
        )
        wp.launch(
            _nodal_energy,
            self.particle_count,
            [
                x,
                self.start,
                self.inertial_displacement,
                self._inertia_stiffness,
                self._floor_stiffness,
                self._floor_axis,
                self._floor_height,
            ],
            [self._energy_partial],
            device=self.device,
        )
        # The partial sums are zero on entry and are cleared as they are collected.
        wp.launch(_collect_energy, _ENERGY_PARTIAL_SUMS, [self._energy_partial], [out], device=self.device)

    def soft_node_steps(self, x: wp.array[wp.vec3], update: wp.array[wp.vec3]) -> None:
        """Write to the rows of the soft nodes in ``update`` [m] a Newton step of ``G`` in each node alone.

        ``x`` [m] is the iterate; both arrays have the shape (R,). Row ``i`` of a soft node becomes
        ``-w_i H_i^-1 dG/dX_i`` with the second derivative of ``G`` in the node alone,

        ``H_i = (m_i/h^2) I + k_i n n^T [n.X_i < height] + sum_e V_e [mu_e (1 - 1/(I_C + 1)) |b|^2 I
        + 2 mu_e/(I_C + 1)^2 (F b)(F b)^T + lambda_e (cof F b)(cof F b)^T]``

        over the fragments ``e`` of the node, ``b`` [1/m] being the gradient of the shape function of the node in
        ``e``. It is exact, because ``det F`` is affine in one node, and positive definite, so ``G`` is strictly
        convex in one node. ``w_i`` is one over the largest number of soft nodes in one of its fragments: the
        soft nodes step at once from the same iterate, and a soft node whose fragments hold no other takes the
        whole step. The weight is a heuristic; nothing is proved for soft nodes that share a fragment. The
        other rows are not written. The step sees ``G`` only: a force that the caller adds to the gradient of a
        soft node, such as a penalty or a hold, does not move it. To be called between ``begin_step`` and
        ``finish_step``. Without soft nodes nothing is launched.
        """
        if self.soft_nodes is None:
            return
        wp.launch(
            _soft_node_steps,
            self.soft_nodes.shape[0],
            [
                x,
                self.start,
                self.inertial_displacement,
                self._inertia_stiffness,
                self._floor_stiffness,
                self._floor_axis,
                self._floor_height,
                self._tet_indices,
                self._tet_poses,
                self._tet_constants,
                self._corner_offsets,
                self._corner_ids,
                self.soft_nodes,
                self._soft_relaxation,
            ],
            [update],
            device=self.device,
        )

    def raise_volumes(self, x: wp.array[wp.vec3]) -> None:
        """Move the corners of the cut fragments whose ``det F`` at ``x`` [m] is below 0.05 towards 0.05, in place.

        A cut fragment is a tetrahedron with material whose entry of ``model.cut_volume_fractions`` is below 1.
        A fragment with ``J = det F`` below 0.05 asks for
        ``dX_i = (0.05 - J) (1/m_i) dJ/dX_i / sum_j (1/m_j) |dJ/dX_j|^2`` at its four corners, which keeps
        ``sum_i m_i dX_i = 0`` and reaches 0.05 to first order, shortened by one factor so that no corner moves
        further than a quarter of the longest edge of the fragment, now or at rest. The requests are added per
        node and divided by the largest number of requests at one node, so one call covers a part of the way: a
        third of it where the six fragments at one node ask alike. This is one sweep of the projection of
        ``CutVolumeGuard``, which sweeps up to 16 times over every tetrahedron of the model and corrects the
        velocities as well; here the whole tetrahedra are left alone, the velocities follow from
        ``finish_step``, and each node adds its requests in a fixed order, so the result repeats bit for bit.
        ``x`` has the shape (R,); fixed rows do not move. A numerical safeguard and no part of ``G``. Without
        cut fragments nothing is launched.
        """
        if self._cut_fragments is None:
            return
        inputs = [x, self._cut_fragments, self._tet_indices, self._tet_poses, self._inverse_mass, _VOLUME_FLOOR]
        outputs = [self._volume_request, self._volume_asks]
        wp.launch(_volume_requests, self._cut_fragments.shape[0], inputs, outputs, device=self.device)
        self._volume_most_asks.zero_()
        nodes = self._cut_nodes.shape[0]
        inputs = [self._volume_request, self._volume_asks, self._cut_corner_offsets, self._cut_corner_ids]
        outputs = [self._volume_correction, self._volume_most_asks]
        wp.launch(_sum_volume_requests, nodes, inputs, outputs, device=self.device)
        inputs = [self._volume_correction, self._volume_most_asks, self._cut_nodes]
        wp.launch(_apply_volume_corrections, nodes, inputs, [x], device=self.device)

    def finish_step(self, x: wp.array[wp.vec3], qd: wp.array[wp.vec3]) -> None:
        """Write the end velocities ``qd_i = (x_i - start_i) / h`` [m/s], shape (R,); fixed rows are zero."""
        wp.launch(
            _finish_step,
            self.particle_count,
            [x, self.start, self.fixed, 1.0 / self.dt],
            [qd],
            device=self.device,
        )
