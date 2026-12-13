# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from NeDO (https://github.com/zhojyu/nedo), Apache-2.0.
"""Implicit Euler time stepper for tetrahedral solids that descends the incremental potential with a learned optimizer.

Divide and Truncate keeps tracked surface pairs apart and tetrahedra positive in exact arithmetic. The limits of
that guarantee in single precision, with full detector rows and for filtered pairs are listed at
:class:`SolverNeuralSoftOptimizer`.
"""

import dataclasses
import math
import types
import warnings
from collections.abc import Callable, Sequence

import numpy as np
import warp as wp
from newton import Contacts, Control, Model, State
from newton.solvers import SolverBase

from .detection import SurfaceContactDetector
from .embedded_contact import EmbeddedDivideAndTruncate, EmbeddedSelfContactPenalty, ProxyEmbedding
from .embedded_surface import EmbeddedContactSurface
from .energy import IncrementalPotential
from .network import ReferenceNetwork
from .self_contact import SelfContactPenalty
from .surface import ContactSurface
from .truncation import DivideAndTruncate
from .weights import INITIAL_LOG_SCALE, NetworkWeights

_TET_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))

# The contact radius is compared with (1 - gamma) r_q, a product that binary rounding can leave a few ulps below
# the decimal value the caller meant: (1 - 0.8) * 0.005 is 0.0009999999999999998.
_RADIUS_ROUNDING = 1.0e-9

# Step sizes are compared after the caller derived them from a frame time, where two derivations of one value
# can differ by an ulp; the kernels hold the step in single precision.
_DT_TOLERANCE = 1.0e-6

# Vertices per thread of the momentum sum. One thread then adds the partial sums in index order, so that the
# sum has the same bits in every run.
_SUM_BLOCK = 128

# Share of the gravity acceleration below which the gravity drop of the predictor fades in proportion to it.
# A drop that follows the measured acceleration down to zero repeats in every later step what the iterations
# once moved a vertex along gravity; see step 2 of SolverNeuralSoftOptimizer.
_DROP_KNEE = 0.5


@wp.kernel(enable_backward=False)
def _predict(
    q: wp.array[wp.vec3],
    qd: wp.array[wp.vec3],
    fixed: wp.array[wp.int32],
    particle_world: wp.array[wp.int32],
    gravity: wp.array[wp.vec3],
    damped_dt: float,
    dt: float,
    previous_qd: wp.array[wp.vec3],
    predicted: wp.array[wp.vec3],
):
    i = wp.tid()
    velocity = qd[i]
    if fixed[i] != 0:
        predicted[i] = q[i]
    else:
        drop = wp.vec3(0.0)
        # The gravity of the world of the particle, as the inertia of the potential reads it: a particle of no
        # world carries the index -1, which reads the last entry, the global gravity.
        pull = gravity[particle_world[i]]
        strength = wp.length(pull)
        if strength > 0.0:
            down = pull / strength
            # h clamp(a . down, 0, |g|) [m/s] with the acceleration a = (v - v_previous) / h of the previous step.
            gain = wp.clamp(wp.dot(velocity - previous_qd[i], down), 0.0, dt * strength)
            # Velocity [m/s] along gravity that the previous step added to its damped inertia exp(-c h) v_previous:
            # h |g| after a free fall, nothing where the velocity only decayed.
            decay = damped_dt / dt
            realised = wp.max(wp.dot(velocity - decay * previous_qd[i], down), 0.0)
            gain = gain * wp.min(1.0, realised / (_DROP_KNEE * dt * strength))
            drop = dt * gain * down
        predicted[i] = q[i] + (damped_dt * velocity + drop)
    previous_qd[i] = velocity


@wp.kernel(enable_backward=False)
def _propose(x: wp.array[wp.vec3], update: wp.array[wp.vec3], proposal: wp.array[wp.vec3]):
    i = wp.tid()
    proposal[i] = x[i] + update[i]


@wp.kernel(enable_backward=False)
def _accept_update(
    update: wp.array[wp.vec3],
    gradient: wp.array[wp.vec3],
    new_log_scale: wp.array[wp.float32],
    max_log_scale: float,
    x: wp.array[wp.vec3],
    last_update: wp.array[wp.vec3],
    last_gradient: wp.array[wp.vec3],
    log_scale: wp.array[wp.float32],
):
    i = wp.tid()
    moved = x[i] + update[i]
    # The displacement that the rounded position took, as in the truncated case.
    last_update[i] = moved - x[i]
    last_gradient[i] = gradient[i]
    x[i] = moved
    if i < 3:
        # The floor MIN_LOG_SCALE lives in the network, which wrote new_log_scale; only the cap is applied here.
        log_scale[i] = wp.min(new_log_scale[i], max_log_scale)


@wp.kernel(enable_backward=False)
def _accept_projection(
    projected: wp.array[wp.vec3],
    gradient: wp.array[wp.vec3],
    new_log_scale: wp.array[wp.float32],
    max_log_scale: float,
    x: wp.array[wp.vec3],
    last_update: wp.array[wp.vec3],
    last_gradient: wp.array[wp.vec3],
    log_scale: wp.array[wp.float32],
):
    i = wp.tid()
    last_update[i] = projected[i] - x[i]
    last_gradient[i] = gradient[i]
    x[i] = projected[i]
    if i < 3:
        log_scale[i] = wp.min(new_log_scale[i], max_log_scale)


@wp.kernel(enable_backward=False)
def _sum_inertial_offsets(
    x: wp.array[wp.vec3],
    start: wp.array[wp.vec3],
    inertial_displacement: wp.array[wp.vec3],
    mass: wp.array[wp.float32],
    partial: wp.array[wp.vec3d],
):
    block = wp.tid()
    total = wp.vec3d()
    for i in range(block * _SUM_BLOCK, wp.min((block + 1) * _SUM_BLOCK, x.shape[0])):
        # m (X - x~) with the inertial target x~ = x + inertial displacement.
        offset = (x[i] - start[i]) - inertial_displacement[i]
        total += wp.float64(mass[i]) * wp.vec3d(wp.float64(offset[0]), wp.float64(offset[1]), wp.float64(offset[2]))
    partial[block] = total


@wp.kernel(enable_backward=False)
def _balancing_translation(
    partial: wp.array[wp.vec3d], inverse_mass: wp.float64, directions: wp.vec3, translation: wp.array[wp.vec3]
):
    total = wp.vec3d()
    for block in range(partial.shape[0]):
        total += partial[block]
    mean = inverse_mass * total
    translation[0] = -wp.cw_mul(directions, wp.vec3(wp.float32(mean[0]), wp.float32(mean[1]), wp.float32(mean[2])))


@wp.kernel(enable_backward=False)
def _translate(translation: wp.array[wp.vec3], gate: wp.array[wp.int32], x: wp.array[wp.vec3]):
    i = wp.tid()
    if gate[0] != 0:
        x[i] = x[i] + translation[0]


@wp.kernel(enable_backward=False)
def _sum_piece_offsets(
    x: wp.array[wp.vec3],
    start: wp.array[wp.vec3],
    inertial_displacement: wp.array[wp.vec3],
    mass: wp.array[wp.float32],
    order: wp.array[wp.int32],
    block_start: wp.array[wp.int32],
    partial: wp.array[wp.vec3d],
):
    block = wp.tid()
    total = wp.vec3d()
    # The vertices of one piece in index order, as _sum_inertial_offsets takes those of the solid.
    for slot in range(block_start[block], block_start[block + 1]):
        i = order[slot]
        offset = (x[i] - start[i]) - inertial_displacement[i]
        total += wp.float64(mass[i]) * wp.vec3d(wp.float64(offset[0]), wp.float64(offset[1]), wp.float64(offset[2]))
    partial[block] = total


@wp.kernel(enable_backward=False)
def _piece_translations(
    partial: wp.array[wp.vec3d],
    piece_blocks: wp.array[wp.int32],
    inverse_mass: wp.array[wp.float64],
    directions: wp.vec3,
    translation: wp.array[wp.vec3],
):
    piece = wp.tid()
    total = wp.vec3d()
    for block in range(piece_blocks[piece], piece_blocks[piece + 1]):
        total += partial[block]
    mean = inverse_mass[piece] * total
    translation[piece] = -wp.cw_mul(directions, wp.vec3(wp.float32(mean[0]), wp.float32(mean[1]), wp.float32(mean[2])))


@wp.kernel(enable_backward=False)
def _translate_pieces(
    translation: wp.array[wp.vec3], piece: wp.array[wp.int32], gate: wp.array[wp.int32], x: wp.array[wp.vec3]
):
    i = wp.tid()
    if gate[0] != 0:
        x[i] = x[i] + translation[piece[i]]


@wp.kernel(enable_backward=False)
def _gather_pair(
    a: wp.array[wp.vec3],
    b: wp.array[wp.vec3],
    particles: wp.array[wp.int32],
    row_a: wp.array[wp.vec3],
    row_b: wp.array[wp.vec3],
):
    row = wp.tid()
    row_a[row] = a[particles[row]]
    row_b[row] = b[particles[row]]


@wp.kernel(enable_backward=False)
def _scatter_pair(
    row_a: wp.array[wp.vec3],
    row_b: wp.array[wp.vec3],
    particles: wp.array[wp.int32],
    a: wp.array[wp.vec3],
    b: wp.array[wp.vec3],
):
    row = wp.tid()
    a[particles[row]] = row_a[row]
    b[particles[row]] = row_b[row]


@wp.kernel(enable_backward=False)
def _gather(a: wp.array[wp.vec3], particles: wp.array[wp.int32], row_a: wp.array[wp.vec3]):
    row = wp.tid()
    row_a[row] = a[particles[row]]


@wp.kernel(enable_backward=False)
def _take_history(
    source: wp.array[wp.int32],
    source_gradient: wp.array[wp.vec3],
    source_update: wp.array[wp.vec3],
    source_qd: wp.array[wp.vec3],
    last_gradient: wp.array[wp.vec3],
    last_update: wp.array[wp.vec3],
    previous_qd: wp.array[wp.vec3],
):
    row = wp.tid()
    if source[row] >= 0:
        last_gradient[row] = source_gradient[source[row]]
        last_update[row] = source_update[source[row]]
        previous_qd[row] = source_qd[source[row]]


@dataclasses.dataclass(frozen=True)
class SelfContact:
    """Settings of surface self-contact: which pairs are tracked, how they repel and how far an update may go.

    Attributes:
        query_radius: Distance ``r_q`` [m] below which a pair is tracked at a detection.
        contact_radius: Radius ``r_c`` [m] of the penalty. It may not exceed ``(1 - gamma) r_q``, the distance
            that an untracked pair is certain to keep, so that every pair inside ``r_c`` is tracked.
        stiffness: Stiffness ``k`` [N/m] of the pair energy ``k (r_c - d)^3 / (3 r_c)`` [J].
        rest_exclusion_radius: Rest distance [m] below which a pair is never treated as contact; 0 disables it.
        filter_rings: Topological distance, in vertex rings, below which a pair is never treated as contact.
        vt_capacity: Largest number of triangles tracked per surface vertex.
        ee_capacity: Largest number of edges tracked per surface edge. A full row drops further pairs, see
            :meth:`SolverNeuralSoftOptimizer.contact_overflow`; the defaults leave room for a squashed body at
            the default query radius, whose fullest rows held 66 triangles and 112 edges.
        gamma: Fraction of the room in front of a division plane, and of half the query radius, that the
            truncation lets an update use; in (0, 1).
        pair_capacity: Length of the detector's list of all tracked pairs; ``None`` takes the sum of the row
            capacities, at most 1,048,576. More pairs than that are still guarded, from the rows and more
            slowly, see :meth:`SolverNeuralSoftOptimizer.pair_list_overflow`.
        bvh_constructor: Constructor of the detector's two hierarchies: "sah", "median" or "lbvh". The
            tracked pairs do not depend on it. "sah" gives the shortest detections. "lbvh" builds faster on
            CUDA, the detector of the Baymax surface in about 2.3 ms against 10.9 ms with "sah", and suits a
            solver that is built anew after few detections, as one is at every cut.
    """

    query_radius: float = 0.010
    contact_radius: float = 0.0015
    stiffness: float = 1000.0
    rest_exclusion_radius: float = 0.0025
    filter_rings: int = 2
    vt_capacity: int = 96
    ee_capacity: int = 160
    gamma: float = 0.85
    pair_capacity: int | None = None
    bvh_constructor: str = "sah"


_NETWORKS = ("auto", "tensor_core", "float32")


def _network_class(device, weights: NetworkWeights, network: str = "auto"):
    """Return the inference class for ``weights`` on ``device`` that the solver's ``network`` argument asks for.

    ``"auto"`` returns the tensor-core kernels where they apply and their native code builds and loads. Where
    they apply and it does not, the reason is given as a ``RuntimeWarning`` and the float32 kernels are returned.
    ``"tensor_core"`` raises instead: ``ValueError`` where the kernels do not apply, with the reason, and
    ``RuntimeError`` where they do not build. The ``tensor_cores`` package writes the stages of the declaration
    as native CUDA code; ``"float32"``, and ``"auto"`` on the CPU, do not import the module that asks for it.
    """
    if network not in _NETWORKS:
        raise ValueError(f"The network must be one of {', '.join(map(repr, _NETWORKS))}, got {network!r}.")
    if network == "float32" or (network == "auto" and not device.is_cuda):
        return ReferenceNetwork
    from . import tensor_core_network

    if network == "tensor_core":
        tensor_core_network.check_support(device, weights)
        tensor_core_network.load_kernels(device, weights)
        return tensor_core_network.TensorCoreNetwork
    if not tensor_core_network.supports(device, weights):
        return ReferenceNetwork
    try:
        tensor_core_network.load_kernels(device, weights)
    except RuntimeError as error:
        warnings.warn(
            f"{error} The solver evaluates the network with its float32 kernels instead, which take longer; "
            'network="float32" asks for them without this warning.',
            RuntimeWarning,
            stacklevel=3,
        )
        return ReferenceNetwork
    return tensor_core_network.TensorCoreNetwork


def _no_surface_pairs(vertex_count: int, device):
    """Return a surface and a detector without primitives, for a truncation that guards tetrahedra only.

    ``DivideAndTruncate`` reads its surface pairs from these two objects. Without boundary primitives its pair
    kernels have nothing to launch, and with no vertex flagged as surface none is bound to a travel radius, so
    ``refresh`` is never raised and the query radius is not used.
    """

    def empty(dtype, *shape):
        return wp.zeros(shape or 0, dtype=dtype, device=device)

    surface = types.SimpleNamespace(
        vertex_count=vertex_count,
        faces=empty(wp.vec3i),
        edges=empty(wp.vec2i),
        vertices=empty(wp.int32),
        is_surface=empty(wp.int32, vertex_count),
    )
    detector = types.SimpleNamespace(
        query_radius=1.0,
        vt_pairs=empty(wp.int32, 0, 1),
        vt_count=empty(wp.int32),
        ee_pairs=empty(wp.int32, 0, 1),
        ee_count=empty(wp.int32),
        detect=lambda x: None,
    )
    return surface, detector


def _pieces(tets: np.ndarray, vertex_count: int) -> np.ndarray:
    """Return the piece of every vertex, shape (vertex_count,): the vertices that the tetrahedra connect.

    ``tets`` holds vertex indices, shape (T, 4). A vertex of no tetrahedron is a piece of its own. The pieces
    are numbered from 0 in the order of their lowest vertex.
    """
    # Every vertex points to a vertex of its piece that is not above it: in the end to the lowest of the piece,
    # whatever the order in which the edges are taken.
    lowest = np.arange(vertex_count)
    first, others = np.repeat(tets[:, 0], 3).astype(np.intp), tets[:, 1:].reshape(-1).astype(np.intp)
    # At the start every vertex points to itself.
    a, b = first, others
    while True:
        apart = a != b
        if not apart.any():
            break
        # An edge whose ends point to one vertex stays so, and is left out from here on.
        first, others, a, b = first[apart], others[apart], a[apart], b[apart]
        # Both ends of such an edge point to a vertex that points to itself. The higher of the two now points to
        # the lower; where several edges write one entry, whichever wins lowers it.
        lowest[np.maximum(a, b)] = np.minimum(a, b)
        while True:
            beyond = lowest[lowest]
            if np.array_equal(beyond, lowest):
                break
            lowest = beyond
        a, b = lowest[first], lowest[others]
    # The lowest vertices of the pieces point to themselves; counted in their order they number the pieces.
    number = np.cumsum(lowest == np.arange(vertex_count))
    number -= 1
    return number[lowest]


def _piece_balance(piece: np.ndarray, mass: np.ndarray, directions: wp.vec3, device) -> types.SimpleNamespace:
    """Return the buffers of the momentum balance of several pieces.

    ``piece`` is the piece of every vertex as :func:`_pieces` numbers them and ``mass`` the single-precision
    masses [kg] of the vertices, both of shape (V,). The offsets are summed piece by piece, in index order
    within a piece, in blocks that end after ``_SUM_BLOCK`` vertices or with their piece.
    """
    sizes = np.bincount(piece)
    # Position of every vertex within its piece; a block starts at each multiple of the block size.
    within = np.arange(len(piece)) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    block_start = np.append(np.flatnonzero(within % _SUM_BLOCK == 0), len(piece))
    # The masses are those of the construction, as the inertia of the potential is.
    piece_mass = np.bincount(piece, weights=mass.astype(np.float64))

    def indices(values):
        return wp.array(values, dtype=wp.int32, device=device)

    return types.SimpleNamespace(
        mass=wp.array(mass, dtype=wp.float32, device=device),
        partial=wp.zeros(len(block_start) - 1, dtype=wp.vec3d, device=device),
        translation=wp.zeros(len(sizes), dtype=wp.vec3, device=device),
        inverse_mass=wp.array(1.0 / piece_mass, dtype=wp.float64, device=device),
        directions=directions,
        piece=indices(piece),
        order=indices(np.argsort(piece, kind="stable")),
        block_start=indices(block_start),
        piece_blocks=indices(np.append(0, np.cumsum(-(-sizes // _SUM_BLOCK)))),
    )


class SolverNeuralSoftOptimizer(SolverBase):
    """Implicit Euler steps of a tetrahedral solid by a fixed number of learned descent iterations.

    One step minimises ``G(X) + E_c(X) + sum of the gradient terms`` approximately, where ``G`` is the
    :class:`IncrementalPotential` of the step and ``E_c`` the :class:`SelfContactPenalty`. A graph network reads
    the gradient at the iterate, the gradient at the previous iterate and the previous applied update, and
    proposes the next update together with a step scale per axis. Divide and Truncate shortens every update so
    that tracked surface pairs stay apart and no tetrahedron inverts, within the limits listed below. A step
    does, in this order:

    1. ``potential.begin_step`` with the incoming positions ``x`` and velocities ``v``.
    2. Predictor: ``X0_i = x_i + h exp(-c h) v_i + h^2 clamp(a_i . g_hat, 0, |g|) min(1, s_i / 0.5) g_hat`` with
       the acceleration ``a_i = (v_i - v_previous_i) / h`` of the previous step, the unit gravity direction
       ``g_hat`` and ``s_i = max((v_i - exp(-c h) v_previous_i) . g_hat, 0) / (h |g|)``, the share of the
       gravity acceleration that the previous step added to the damped inertia of the vertex. A vertex that
       fell freely has ``v = exp(-c h) v_previous + h g`` and ``s = 1``: it takes the full gravity drop
       ``h^2 |g|`` if ``c = 0`` or ``v_previous`` is against gravity. Otherwise its drop is smaller by
       ``h (1 - exp(-c h)) v_previous . g_hat``, the damped part of the previous velocity, and it takes none
       once ``v_previous`` reaches the speed at which damping balances gravity. A supported vertex and one
       whose velocity only decayed have ``s = 0`` and take no drop. Below a share of 0.5 the drop fades in
       proportion to ``s``. The next ``a`` contains the drop itself and what the iterations moved the vertex,
       so a drop that followed ``a`` down to zero would repeat both in every later step. With the factor, where
       nothing is truncated and ``v_previous`` is not against gravity, ``s_next <= max(2 s^2 + u, 0)`` for
       ``s <= 0.5``, with ``u`` what the step adds to its predictor along gravity, over ``h^2 |g|``;
       docs/method.md has the derivation and what was measured. ``v_previous`` are the velocities at the start
       of the previous step, or ``v`` right after ``reset``, where ``a = 0``. Fixed vertices stay at ``x``.
       ``g`` is the gravity of the vertex as the potential reads it, the entry of ``model.gravity`` of the
       world of its particle.
    3. With truncation the predictor is projected from ``x``. If that uses up the travel radius of a surface
       vertex, the pairs are detected where the projection stopped and the rest of the way is projected once
       more, followed by one more detection if needed.
    4. ``iterations`` times: the gradient [N] at ``X``, the network, the truncation of ``X + update``, and the
       acceptance: the applied displacement and the gradient become the history, and the logarithm of the step
       scale is kept in ``[MIN_LOG_SCALE, cap]``. The network applies the floor. The cap is
       ``ln(travel_radius)`` with self-contact and ``ln(L)`` without, where ``L`` [m] is the diagonal of the
       bounding box of ``model.particle_q`` at construction. The cap binds the carried scale; the network
       adds its increment, below 1, before the cap applies, so no component of an update exceeds ``e`` times
       the travel radius, or ``e L``, and the scale cannot grow until the positions overflow. A detection
       follows when the truncation asks for one.

       On a model with cut fragments, tetrahedra with material whose ``model.cut_volume_fractions`` is below
       1, the last of these iterations does two things more. A free node whose fragments keep less than a
       tenth of the rest stiffness of their whole tetrahedra is soft. The network gives every node an update
       of one size, a few percent or less of the way of a soft node to the minimiser of its own problem, so
       such a node stays behind while the nodes around it move, its fragments flatten or stretch, and the
       truncation then stops the other nodes of the flat ones. The soft nodes therefore take
       ``potential.soft_node_steps``, a Newton step of the potential in each node alone, in place of their
       rows of the update. And with truncation the proposal ``X + update`` passes ``potential.raise_volumes``
       before it is truncated: one sweep of the projection of ``CutVolumeGuard`` moves the corners of a cut
       fragment whose ``det F`` would fall below 0.05 back towards that value, because a fragment with a
       small share of its tetrahedron cannot resist the nodes that it shares with larger ones. The sweep is
       a safeguard and no bound: the truncation remains what keeps ``det F`` positive. The Newton step sees
       the potential only: a soft node feels neither the self-contact penalty nor a gradient term, follows
       the nodes around it that do, and keeps the force of those terms in :meth:`residual`. A model without
       cut fragments launches neither and steps bit for bit as without them.
    5. With ``balance_momentum``, in a step in which ``balance_gate`` is nonzero, one translation of every piece
       along the balanced axes: ``X_i -= P sum_j m_j (X_j - x~_j) / sum_j m_j``, the sums over the particles
       ``j`` of the piece of ``i``, with the inertial target ``x~_j = x_j + h exp(-c h) v_j + h^2 g``, the
       masses of the model at construction and ``P`` the projection onto the balanced axes. These are
       ``balance_axes``: by default the two axes of the floor with ``floor_stiffness`` and all three without.
       Without self-contact a piece is a set of active particles that the tetrahedra of the solve connect: a
       body, or a part that a cut separated from it. With self-contact all active particles are one piece.
       Elasticity does not change under a translation of a piece, self-contact not under one of all
       particles, and the floor not under one along it, so without gradient terms this is the exact minimiser
       of the potential over these translations, and the momentum [kg m/s] of every piece along the balanced
       axes obeys the equations of motion after the step, ``p_out = exp(-c h) p_in + h m g``, whatever the
       iterations left undone. Two limits: the positions are single precision, so the velocity of the centre
       of mass of a piece is off by up to ``ulp(|x|) / (2 h)`` per step and axis, ``x`` [m] being the
       coordinates of the piece along the balanced axes, and that error accumulates: keep the solid near the
       origin. And with self-contact, bodies that are not connected push each other through their pairs and
       share the one translation: their total momentum is balanced, not that of each body. A translation
       moves no vertex relative to another of its piece, up to one rounding of each coordinate: it changes
       no guarded tetrahedron and, with self-contact, no pair, and takes nothing from the travel of the
       truncation.

       Beside gradient terms the translations are the same, so after them the momentum of every piece along
       the balanced axes is ``exp(-c h) p_in + h m g`` whatever the terms did: the balance cancels the net
       force of the terms on the piece along those axes together with the impulse that the iterations left.
       That is the equations of motion only for terms that do not change under a translation of a piece along
       the balanced axes, such as a floor penalty whose normal is not balanced. While a term pushes along a
       balanced axis, as a hold does while it is held, the caller sets ``balance_gate`` to 0. No piece is
       translated in such a step: the term acts on the momentum, and so does the impulse that the iterations
       left, for which nothing is guaranteed.
    6. ``potential.finish_step``: ``v_out = (X - x) / h`` and ``q_out = X``.

    The history (last gradient, last update, step scale), the tracked pairs and their travel are carried from
    step to step. A step therefore expects the state that the previous step returned; after any other change of
    the state, and before the first step from a state other than the one the solver was built at, call
    :meth:`reset`. The solver is built at ``state``, or without it at ``model.particle_q`` and
    ``model.particle_qd``. A solver built for the model that a cut left takes the history of the solver before
    the cut with :meth:`adopt_history`.

    A particle without ``ParticleFlags.ACTIVE`` is not part of the solve. ``step`` passes its position and its
    velocity from ``state_in`` to ``state_out`` unchanged, and it has no row in the potential, the network and
    its pooled statistics, the truncation, the momentum balance, the cap of the step scale or the residual: the
    solver works on one row per active particle, gathers the rows from ``state_in`` at the start of a step and
    scatters them to ``state_out`` at its end. A model with an inactive particle is taken as a pool such as
    ``CutModel`` builds: its tetrahedra without material are unused slots and are left out of the graph of the
    network, of the inversion guard and of the contact surface, and a tetrahedron with material on an inactive
    particle is refused. With every particle active nothing is gathered or scattered. An active particle with
    zero inverse mass is fixed.

    That tracked surface pairs do not cross and no tetrahedron inverts is a guarantee of exact arithmetic, with
    these limits:

    - In single precision it holds while the tracked pairs stay well above the rounding of their coordinates.
      Weights that press pairs together down to a few ulps can cross or invert them by rounding alone.
    - It holds only while :meth:`contact_overflow` returns ``(0, 0)``: a pair dropped from a full row is
      neither kept apart nor repelled.
    - Pairs inside the rest-neighbourhood filter, ``filter_rings`` and ``rest_exclusion_radius``, are excluded
      by design.

    A loop that depends on a valid solid therefore reads :meth:`contact_overflow` and checks the volumes itself.

    ``step`` launches kernels on buffers allocated here, and recorded in a ``wp.ScopedCapture`` it reads nothing
    back, so on CUDA several steps can be recorded in one graph and replayed; the number of launches is fixed,
    and a detection is a conditional node of the graph. Outside a capture ``wp.capture_if`` decides each
    detection on the host: a step with self-contact then reads one flag after the predictor and one per
    iteration. The network runs as tensor-core kernels in float16 on CUDA devices for which Warp compiles sm_80
    or newer, for the declarations those kernels take, and as float32 Warp kernels for other declarations, older
    CUDA devices and the CPU; ``network`` overrides that choice and names the kernels in use. The solver has to
    live as long as a graph that recorded its steps.

    The model holds a single world. Masses, particle flags, rest shapes and materials are read at construction;
    ``model.particle_q`` is taken as the rest shape of the contact surface, whatever shape the rest matrices of
    the tetrahedra describe, and the bounding box of its active particles gives ``L``; ``model.gravity`` is read
    on the device in every step. With every particle active, every tetrahedron of the model is a graph element
    of the network and is guarded against inversion, whether it carries material or not.

    Args:
        model: Model with tetrahedra from ``newton.ModelBuilder``.
        weights: Parameters of the optimizer network with its declaration, the bundled family or a variant.
        dt: Step size ``h`` [s].
        iterations: Network iterations per step.
        mass_damping: Mass-proportional damping rate ``c`` [1/s].
        floor_stiffness: Nodal floor stiffness [N/m], shape (N,), or ``None`` for no floor; see
            :func:`area_lumped_stiffness`.
        floor_height: Position of the floor along the up axis of the model [m].
        self_contact: Settings of surface self-contact, or ``None`` for a solid whose surface may pass through
            itself. Without ``contact_surface`` the contact surface is the boundary of the tetrahedra. A model
            that holds cut fragments, tetrahedra with material whose ``model.cut_volume_fractions`` of
            ``CutModel`` is not 1, is then refused with self-contact: a fragment keeps the corners of its whole
            tetrahedron.
        contact_surface: The :class:`EmbeddedContactSurface` of a cut body, or ``None``. With it self-contact
            acts on the proxies of that surface, points bound to the particles of the model: the pairs, their
            division planes and the penalty are those of the proxies, and the updates of the particles are
            shortened so that no proxy passes its plane (:class:`EmbeddedDivideAndTruncate`). The guarantee
            of the pairs is then one for the proxy surface; the published surface lies outside it by the depth
            of the proxies and may overlap itself by twice that depth where the fragments at the cut have their
            rest shape, and by more where they are stretched. The surface must have been built for
            the contact radius, the filter rings and the rest exclusion radius of ``self_contact``, on the
            device of the model, and every proxy must be bound to active particles. It describes the model
            as it is at construction: after a cut, a new surface and a new solver are built. A cut leaves
            pairs of proxies micrometres apart, and the truncation holds the particles of such a pair back
            while their piece moves (:class:`EmbeddedDivideAndTruncate`): give ``self_contact`` and the
            surface a rest exclusion radius above those distances and below the proxy depth of the surface.
            The pairs closer than that radius at rest are then not kept apart.
        prevent_inversion: Truncate updates so that no tetrahedron inverts. With ``self_contact=None`` this is
            the only truncation; with both off updates are applied whole.
        gradient_terms: Callables ``term(x, gradient)`` that add the gradient [N] of a further energy at the
            positions ``x`` [m] to ``gradient``; both are ``wp.vec3`` arrays of shape (N,), indexed like the
            particles of the model. They are called in every iteration inside the step, so a term that is
            recorded in a graph may only launch kernels on buffers of its own. With inactive particles the
            iterate and its gradient are scattered to such arrays once per evaluation and the gradient is
            gathered once after the last term; the inactive rows of ``x`` hold the positions of the
            ``state_in`` of the step, and those of ``gradient`` hold no defined value: they are never cleared
            and never read.
        balance_momentum: Translate every piece at the end of every step in which ``balance_gate`` is nonzero
            so that its momentum along the balanced axes obeys the equations of motion, to the rounding of
            the positions; see step 5 for the pieces and the limits. Without it an unconverged step leaves a
            net impulse along the floor, and a solid on a frictionless floor drifts. It needs a potential that
            does not change under those translations: it is refused with a fixed particle, and beside gradient
            terms the caller answers for it through ``balance_axes`` and ``balance_gate``.
        balance_axes: Three bools, one per axis of the model: the axes along which the momentum is balanced.
            ``None`` takes the two axes of the floor with ``floor_stiffness`` and, without gradient terms, all
            three without it. Beside gradient terms and without ``floor_stiffness`` the axes must be given:
            False on every axis along which a term holds the solid, as on the axis of the normal of a floor
            term. The balance cancels the push of a term along a balanced axis, so a solid whose floor normal
            is balanced falls through that floor; the solver cannot check the axes against the terms. It
            needs ``balance_momentum`` and at least one axis, and it is refused where it names the up axis
            beside ``floor_stiffness``.
        network: The kernels that evaluate the network. ``"auto"`` takes the tensor-core kernels where they
            apply, on a CUDA device for which Warp compiles sm_80 or newer with a declaration within their
            limits (``tensor_core_network.py`` names them), and the float32 kernels elsewhere; where the
            tensor-core kernels apply and their native code does not build or load, it gives the reason as a
            ``RuntimeWarning`` and takes the float32 kernels. ``"tensor_core"`` raises instead: ``ValueError``
            with the reason where those kernels do not apply and ``RuntimeError`` where they do not build.
            ``"float32"`` takes the float32 kernels, which also evaluate the weights beyond the float16 range
            that the tensor-core kernels refuse.
        state: The state that the first step starts from, or ``None`` for ``model.particle_q`` and
            ``model.particle_qd``. Its ``particle_q`` [m] are the positions at which the surface pairs are
            detected and its ``particle_qd`` [m/s] the velocities of the previous step, as after a
            :meth:`reset` at this state, which then need not follow the construction: with self-contact it
            would detect the pairs a second time. The detection of the construction is the first that
            :meth:`contact_overflow` and :meth:`pair_list_overflow` count: a solver built at ``state`` counts
            the one detection at that state, and a solver built without it and then :meth:`reset` also counts
            the detection at ``model.particle_q``, whose pairs the reset replaced. ``state`` is not changed
            and not kept.

    Attributes:
        potential: Incremental potential of the step.
        truncation: Divide and Truncate, or ``None`` when updates are applied whole.
        contact: Self-contact penalty, or ``None`` without self-contact.
        contact_surface: The :class:`EmbeddedContactSurface` that self-contact acts on, or ``None``; the
            ``previous`` surface of the one built after the next cut.
        iterations: Network iterations per step. A recorded graph keeps the number it was recorded with.
        network: The kernels that evaluate the network, ``"tensor_core"`` or ``"float32"``: with
            ``network="auto"`` the choice the solver made.
        balance_gate: One int32 on the device, shape (1,). The balancing translation is applied in the steps in
            which it is nonzero. It is 1 after construction and after :meth:`reset`; the caller writes it
            between steps or between launches of a recorded graph, which reads it at every replay. Without
            ``balance_momentum`` it has no effect.
    """

    def __init__(
        self,
        model: Model,
        weights: NetworkWeights,
        *,
        dt: float,
        iterations: int = 10,
        mass_damping: float = 0.0,
        floor_stiffness=None,
        floor_height: float = 0.0,
        self_contact: SelfContact | None = SelfContact(),  # noqa: B008, a frozen dataclass
        contact_surface: EmbeddedContactSurface | None = None,
        prevent_inversion: bool = True,
        gradient_terms: Sequence[Callable[[wp.array, wp.array], None]] = (),
        balance_momentum: bool = False,
        balance_axes: Sequence[bool] | None = None,
        network: str = "auto",
        state: State | None = None,
    ):
        super().__init__(model)
        if not isinstance(weights, NetworkWeights):
            raise ValueError("The network weights must be a NetworkWeights object.")
        if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
            raise ValueError("The number of iterations per step must be a positive integer.")
        if self_contact is not None and not isinstance(self_contact, SelfContact):
            raise ValueError("The self-contact settings must be a SelfContact object or None.")
        terms = tuple(gradient_terms)
        if not all(callable(term) for term in terms):
            raise ValueError("Every gradient term must be a callable taking the positions and the gradient.")
        if model.tet_count == 0:
            raise ValueError("The neural soft optimizer needs a model with tetrahedra.")
        if not isinstance(balance_momentum, bool):
            raise ValueError("The momentum balance is switched by a bool.")
        if balance_axes is not None:
            if not balance_momentum:
                raise ValueError("The balanced axes belong to the momentum balance: balance_momentum must be True.")
            try:
                balance_axes = tuple(balance_axes)
            except TypeError:
                balance_axes = ()
            if len(balance_axes) != 3 or not all(isinstance(axis, bool | np.bool_) for axis in balance_axes):
                raise ValueError("The balanced axes are three bools, one per axis of the model.")
            if not any(balance_axes):
                raise ValueError("The momentum balance needs at least one balanced axis.")
            if floor_stiffness is not None and balance_axes[int(model.up_axis)]:
                raise ValueError(
                    "The momentum cannot be balanced along the up axis beside floor_stiffness: "
                    "the floor of the solver changes under a translation along it."
                )
        elif balance_momentum and terms and floor_stiffness is None:
            raise ValueError(
                "Beside gradient terms and without floor_stiffness the momentum balance needs balance_axes: three "
                "bools, False on every axis along which a term holds the solid, as the normal of a floor term."
            )
        if self_contact is not None:
            # An untracked pair keeps the distance (1 - gamma) r_q; a larger contact radius would let pairs
            # enter the penalty unseen and meet its force only at the next detection.
            reach = (1.0 - self_contact.gamma) * self_contact.query_radius
            if not self_contact.contact_radius <= reach * (1.0 + _RADIUS_ROUNDING):
                raise ValueError(
                    f"The contact radius {self_contact.contact_radius} m must not exceed (1 - gamma) times the "
                    f"query radius, {reach} m, the distance that untracked pairs keep."
                )
            fractions = getattr(model, "cut_volume_fractions", None)
            if contact_surface is not None:
                if not isinstance(contact_surface, EmbeddedContactSurface):
                    raise ValueError("The contact surface must be an EmbeddedContactSurface or None.")
                if contact_surface.device != model.device:
                    raise ValueError("The contact surface must live on the device of the model.")
                if (
                    contact_surface.contact_radius != self_contact.contact_radius
                    or contact_surface.filter_rings != self_contact.filter_rings
                    or contact_surface.rest_exclusion_radius != self_contact.rest_exclusion_radius
                ):
                    raise ValueError(
                        "The contact surface was built for another contact radius, number of filter rings or rest "
                        "exclusion radius than the self-contact settings name."
                    )
            elif fractions is not None:
                # A fragment of ``CutModel`` keeps the corners of its whole tetrahedron and ends at a cut face
                # inside it, so the boundary of the tetrahedra is not the surface of a cut solid.
                materials = model.tet_materials.numpy()
                with_material = (materials[:, 0] != 0.0) | (materials[:, 1] != 0.0)
                if np.any(with_material & (fractions.numpy() != 1.0)):
                    raise ValueError(
                        "Self-contact takes the boundary of the tetrahedra as the surface of the solid, and the "
                        "model holds cut fragments, which end inside their tetrahedra. Pass the "
                        "EmbeddedContactSurface of the cut body as contact_surface, or self_contact=None."
                    )
        elif contact_surface is not None:
            raise ValueError("A contact surface belongs to self-contact: self_contact must not be None beside it.")
        network_class = _network_class(model.device, weights, network)
        self.network = "float32" if network_class is ReferenceNetwork else "tensor_core"

        device = model.device
        self.potential = IncrementalPotential(
            model, dt, mass_damping=mass_damping, floor_stiffness=floor_stiffness, floor_height=floor_height
        )
        self.iterations = iterations
        count = self.potential.particle_count
        rest_positions = model.particle_q.numpy()
        # The potential has read the rows, their masses and the tetrahedra from the model: its host arrays
        # are taken here in place of reading back what it uploaded.
        mass = self.potential._host_mass.astype(np.float32)
        fixed = self.potential._host_fixed
        # Model index of the particle of each row, or None where the rows are the particles of the model.
        self._particles = self.potential.active_particles
        if self._particles is not None:
            # A model with inactive particles is a pool: its tetrahedra without material are unused slots. The
            # potential has checked that those with material lie on active particles and holds their rows.
            tets = self.potential._host_tets
            if len(tets) == 0:
                raise ValueError("The neural soft optimizer needs a tetrahedron with material.")
            rest_positions = rest_positions[self.potential._host_particles]
        else:
            tets = model.tet_indices.numpy().reshape(-1, 4)
        if balance_momentum and fixed.any():
            raise ValueError("The momentum balance cannot be used with fixed particles: they hold the solid in place.")

        self.truncation = None
        self.contact = None
        self.contact_surface = contact_surface
        # Without a travel radius the scale is capped at the size of the solid, before positions can overflow.
        rest = rest_positions.astype(np.float64)
        self._max_log_scale = math.log(float(np.linalg.norm(rest.max(axis=0) - rest.min(axis=0))))
        if self_contact is not None:
            surface = contact_surface
            if surface is None:
                surface = ContactSurface(
                    tets,
                    rest_positions,
                    filter_rings=self_contact.filter_rings,
                    rest_exclusion_radius=self_contact.rest_exclusion_radius,
                    device=device,
                )
            detector = SurfaceContactDetector(
                surface,
                self_contact.query_radius,
                vt_capacity=self_contact.vt_capacity,
                ee_capacity=self_contact.ee_capacity,
                pair_capacity=self_contact.pair_capacity,
                bvh_constructor=self_contact.bvh_constructor,
            )
            guard = dict(gamma=self_contact.gamma, prevent_inversion=prevent_inversion, fixed=fixed)
            penalty = dict(radius=self_contact.contact_radius, stiffness=self_contact.stiffness)
            if contact_surface is None:
                self.truncation = DivideAndTruncate(surface, detector, tets, **guard)
                self.contact = SelfContactPenalty(detector, **penalty)
            else:
                # The surface is a set of proxies bound to particles of the model; the rows carry them.
                embedding = ProxyEmbedding(surface, count, self._particles)
                self.truncation = EmbeddedDivideAndTruncate(embedding, detector, tets, **guard)
                self.contact = EmbeddedSelfContactPenalty(embedding, detector, **penalty)
            # A scale beyond the travel radius would be cut by the truncation and fed back as a short update.
            self._max_log_scale = math.log(self.truncation.travel_radius)
        elif prevent_inversion:
            surface, detector = _no_surface_pairs(count, device)
            self.truncation = DivideAndTruncate(surface, detector, tets, fixed=fixed)

        def vectors():
            return wp.zeros(count, dtype=wp.vec3, device=device)

        self._x = vectors()
        self._gradient = vectors()
        self._update = vectors()
        self._last_gradient = vectors()
        self._last_update = vectors()
        self._previous_qd = vectors()
        # Positions handed to the truncation: the predictor, then each iterate plus its update.
        self._proposal = vectors() if self.truncation is not None else None
        self._log_scale = wp.zeros(3, dtype=wp.float32, device=device)
        self._new_log_scale = wp.zeros(3, dtype=wp.float32, device=device)
        self._damped_dt = self.potential.dt * math.exp(-float(mass_damping) * self.potential.dt)
        self._gradient_terms = terms
        self._free = ~fixed
        self._q = self._qd = self._model_x = self._model_gradient = None
        if self._particles is not None:
            # The rows of state_in and, for the gradient terms, the iterate and its gradient indexed like the model.
            self._q, self._qd = vectors(), vectors()
            if terms:
                self._model_x = wp.zeros(model.particle_count, dtype=wp.vec3, device=device)
                self._model_gradient = wp.zeros(model.particle_count, dtype=wp.vec3, device=device)
        self.balance_gate = wp.ones(1, dtype=wp.int32, device=device)
        self._balance = None
        if balance_momentum:
            if balance_axes is None:
                # The floor pushes along the up axis only; without a floor every direction is free.
                directions = np.ones(3)
                if floor_stiffness is not None:
                    directions[int(model.up_axis)] = 0.0
            else:
                directions = np.asarray(balance_axes, dtype=np.float64)
            # Without self-contact nothing acts between vertices that no tetrahedron connects, so every piece is
            # balanced by itself. With self-contact the pieces push each other through their pairs, and a
            # translation of one piece would move those pairs: there the one translation stays common.
            piece = _pieces(tets, count) if self_contact is None else None
            if piece is None or piece.max() == 0:
                # The masses are those of the construction, as the inertia of the potential and the total are.
                self._balance = types.SimpleNamespace(
                    mass=wp.array(mass, dtype=wp.float32, device=device),
                    partial=wp.zeros(-(-count // _SUM_BLOCK), dtype=wp.vec3d, device=device),
                    translation=wp.zeros(1, dtype=wp.vec3, device=device),
                    inverse_mass=1.0 / float(mass.astype(np.float64).sum()),
                    directions=wp.vec3(*directions),
                    piece=None,
                )
            else:
                self._balance = _piece_balance(piece, mass, wp.vec3(*directions), device)

        edges = np.concatenate([tets[:, pair] for pair in _TET_EDGES])
        self._network = network_class(weights, edges, fixed, device=device)
        self._network.bind(
            gradient=self._gradient,
            last_gradient=self._last_gradient,
            last_update=self._last_update,
            log_scale=self._log_scale,
            update=self._update,
            new_log_scale=self._new_log_scale,
        )
        if state is None:
            self._restart(model.particle_q, model.particle_qd)
        else:
            self._restart(state.particle_q, state.particle_qd)

    def step(
        self,
        state_in: State,
        state_out: State,
        control: Control | None,
        contacts: Contacts | None,
        dt: float,
        *,
        observables: SolverBase.Observables | None = None,
    ) -> None:
        """Advance ``state_in`` by one step of size ``dt`` [s] and write positions and velocities to ``state_out``.

        ``state_out`` may be ``state_in``. Inactive particles keep the positions and velocities of ``state_in``.
        ``control`` and ``contacts`` are ignored: the solver has no actuation and no contact other than its
        floor, its self-contact and the gradient terms. ``dt`` must be the step size given at construction,
        which the inertia of the potential was built for. The solver supports no observable: ``observables``
        is checked as the base class asks and nothing is written to it.
        """
        self.validate_observables(observables, contacts)
        potential, truncation = self.potential, self.truncation
        if not math.isclose(dt, potential.dt, rel_tol=_DT_TOLERANCE, abs_tol=0.0):
            raise ValueError(f"The solver was built for the step size {potential.dt} s and cannot take {dt} s.")
        device = self.device
        count = potential.particle_count
        x = self._x
        particles = self._particles
        q, qd = state_in.particle_q, state_in.particle_qd
        if particles is not None:
            if self._model_x is not None:
                # The inactive rows of the positions that the gradient terms see.
                wp.copy(self._model_x, q)
            wp.launch(_gather_pair, count, [q, qd, particles], [self._q, self._qd], device=device)
            q, qd = self._q, self._qd

        potential.begin_step(q, qd)
        inputs = [q, qd, potential.fixed, potential._particle_world, self.model.gravity]
        predicted = x if truncation is None else self._proposal
        wp.launch(
            _predict, count, [*inputs, self._damped_dt, potential.dt], [self._previous_qd, predicted], device=device
        )
        if truncation is not None:
            truncation.project(potential.start, self._proposal, x)
            if self.contact is not None:
                wp.capture_if(truncation.refresh, self._continue_predictor)

        for iteration in range(self.iterations):
            self._evaluate_gradient()
            self._network.evaluate()
            # Once per step, in its last iteration, a cut model takes the two steps of the potential for what a
            # cut leaves: the Newton steps of the soft nodes replace their rows of the update, and the proposal
            # is moved towards the volume floor of the cut fragments before the truncation sees it.
            last = iteration == self.iterations - 1
            if last:
                potential.soft_node_steps(x, self._update)
            history = [x, self._last_update, self._last_gradient, self._log_scale]
            if truncation is None:
                inputs = [self._update, self._gradient, self._new_log_scale, self._max_log_scale]
                wp.launch(_accept_update, count, inputs, history, device=device)
            else:
                wp.launch(_propose, count, [x, self._update], [self._proposal], device=device)
                if last:
                    potential.raise_volumes(self._proposal)
                truncation.project(x, self._proposal, self._proposal)
                inputs = [self._proposal, self._gradient, self._new_log_scale, self._max_log_scale]
                wp.launch(_accept_projection, count, inputs, history, device=device)
                if self.contact is not None:
                    wp.capture_if(truncation.refresh, self._detect)

        if self._balance is not None:
            balance = self._balance
            blocks, translation = balance.partial.shape[0], balance.translation
            inputs = [x, potential.start, potential.inertial_displacement, balance.mass]
            if balance.piece is None:
                wp.launch(_sum_inertial_offsets, blocks, inputs, [balance.partial], device=device)
                inputs = [balance.partial, balance.inverse_mass, balance.directions]
                wp.launch(_balancing_translation, 1, inputs, [translation], device=device)
                wp.launch(_translate, count, [translation, self.balance_gate], [x], device=device)
            else:
                inputs += [balance.order, balance.block_start]
                wp.launch(_sum_piece_offsets, blocks, inputs, [balance.partial], device=device)
                inputs = [balance.partial, balance.piece_blocks, balance.inverse_mass, balance.directions]
                wp.launch(_piece_translations, translation.shape[0], inputs, [translation], device=device)
                wp.launch(_translate_pieces, count, [translation, balance.piece, self.balance_gate], [x], device=device)

        if particles is None:
            potential.finish_step(x, state_out.particle_qd)
            wp.copy(state_out.particle_q, x)
        else:
            potential.finish_step(x, qd)
            # The inactive rows pass through; where the states share their arrays they are already there.
            if state_out.particle_q.ptr != state_in.particle_q.ptr:
                wp.copy(state_out.particle_q, state_in.particle_q)
            if state_out.particle_qd.ptr != state_in.particle_qd.ptr:
                wp.copy(state_out.particle_qd, state_in.particle_qd)
            outputs = [state_out.particle_q, state_out.particle_qd]
            wp.launch(_scatter_pair, count, [x, qd, particles], outputs, device=device)

    def reset(self, state: State, world_mask: wp.array[wp.bool] | None = None, flags: int | None = None) -> None:
        """Start anew from ``state`` after it was set from outside: at the start, or after a teleport.

        Clears the history of the network, takes ``state.particle_qd`` [m/s] as the velocities of the previous
        step, detects the surface pairs at ``state.particle_q`` [m] and sets ``balance_gate`` to 1. ``state``
        is not changed.

        The step scale starts anew at 1e-4 m, or at its cap where that is lower. The first step from a state at
        rest therefore moves vertices by up to about 1e-4 m, the starting scale, because the input of the
        network does not carry the size of the gradient: a body in equilibrium is set in motion by a reset,
        as it is by the first step of a new solver, and the damping of the model has to take that out again.

        The solver holds one world and restarts all it keeps: a ``world_mask`` other than ``None`` raises
        ``ValueError``, and ``flags``, a ``newton.StateFlags`` mask, is accepted and makes no difference.
        """
        if world_mask is not None:
            raise ValueError(
                "The neural soft optimizer holds a single world and resets it whole: world_mask must be None."
            )
        self._restart(state.particle_q, state.particle_qd)

    def residual(self) -> float:
        """Return the root mean square over the free vertices of ``|dG/dX_i|`` [N] at the end of the last step.

        The free vertices are the active particles that are not fixed.

        The gradient includes the self-contact penalty with the pairs of the last detection and the gradient
        terms as they are now. It is evaluated and read back here, so this is for the host between steps or
        graph launches, not for a recorded graph, and it is meaningful once a step has run.
        """
        self._evaluate_gradient()
        gradient = self._gradient.numpy()[self._free].astype(np.float64)
        return math.sqrt(float(np.sum(gradient * gradient)) / max(len(gradient), 1))

    def contact_overflow(self) -> tuple[int, int]:
        """Return the vertex-triangle and edge-edge pairs dropped from full detector rows since the last call.

        Dropped pairs are neither truncated nor penalised, so the surface is guarded only while this returns
        ``(0, 0)``; a nonzero count asks for larger row capacities. Every detection adds to the counters: the
        one that the constructor makes at its ``state``, or without it at ``model.particle_q``, that of a
        :meth:`reset` and those of the steps. The first call therefore also returns what the detection of the
        construction dropped, whether its pairs are still in use or a :meth:`reset` has replaced them. The
        counters are read back and cleared here, so this is for the host, not for a recorded graph.
        """
        if self.contact is None:
            return 0, 0
        detector = self.contact.detector
        # Converted before the counters are cleared: on the CPU the NumPy array is a view of them.
        vertex_triangle, edge_edge = (int(count) for count in detector.overflow.numpy())
        detector.clear_overflow()
        return vertex_triangle, edge_edge

    def pair_list_overflow(self) -> int:
        """Return the number of detections since construction that tracked more pairs than the pair list holds.

        Nothing is dropped then: the truncation and the penalty read the detector's rows, which takes longer.
        A nonzero count asks for a larger ``SelfContact.pair_capacity``. The detection that the constructor
        makes, at its ``state`` or without it at ``model.particle_q``, is the first that is counted. The
        counter is never cleared, not by :meth:`reset` either. It is read back here, so this is for the host,
        not for a recorded graph.
        """
        if self.contact is None:
            return 0
        return int(self.contact.detector.list_overflow.numpy()[0])

    def adopt_history(self, previous: "SolverNeuralSoftOptimizer", clone_sources=None) -> None:
        """Take the history of ``previous``, the solver that stepped the same particles until a cut.

        Call it on a solver that was built at, or :meth:`reset` at, the state that the last step of ``previous``
        returned, with the clones of the cut copied from their sources in that state. The step scale is taken,
        lowered to the cap of this solver where that of ``previous`` lies above it. An active particle takes its
        last gradient [N], its last update [m] and its previous velocity [m/s] from the row it had in
        ``previous``, a clone from the row of its source; a particle with neither keeps what the construction
        or ``reset`` gave it. The tracked pairs, their travel and ``balance_gate`` are not taken. The step
        scale is read back and the rows are uploaded here, so this is for the host, not for a recorded graph.

        Args:
            previous: Solver of a model with the same particles on the same device, built for the same step
                size: its gradients hold the inertia of that step and its velocities are differenced over it.
            clone_sources: Pairs ``(target, source)`` of particle indices of the model, integer NumPy or Warp
                array of shape (C, 2), such as the first ``candidate.clone_count`` rows of
                ``candidate.clone_sources`` of ``LinearTetCut``; ``None`` or an empty sequence for a cut
                without clones. A target is named once and is a particle that this solver solves; a source is
                one that ``previous`` solved and is not a target. ``previous`` may have solved a target: the
                cutter gives a node copy whose material an edit removed to other material of the same edit, and
                such a copy takes the history of its source like any other clone, not the one it had.
        """
        if not isinstance(previous, SolverNeuralSoftOptimizer):
            raise ValueError("The history is taken from another SolverNeuralSoftOptimizer.")
        particle_count = self.model.particle_count
        if previous.model.particle_count != particle_count or previous.device != self.device:
            raise ValueError("The history is taken from a solver of the same particles on the same device.")
        if not math.isclose(previous.potential.dt, self.potential.dt, rel_tol=_DT_TOLERANCE, abs_tol=0.0):
            raise ValueError(
                f"The history is taken from a solver of the same step size: this one was built for "
                f"{self.potential.dt} s, the previous one for {previous.potential.dt} s."
            )
        # Row in previous of every particle of the model, -1 where it has none.
        source = np.full(particle_count, -1, dtype=np.int32)
        solved = np.arange(particle_count) if previous._particles is None else previous.potential._host_particles
        source[solved] = np.arange(len(solved), dtype=np.int32)
        rows = slice(None) if self._particles is None else self.potential._host_particles
        if clone_sources is not None:
            pairs = np.asarray(clone_sources.numpy() if isinstance(clone_sources, wp.array) else clone_sources)
            if pairs.size == 0:
                # No clone, whatever shape and type an empty sequence was given.
                pairs = np.zeros((0, 2), dtype=np.int32)
            if (
                pairs.ndim != 2
                or pairs.shape[1] != 2
                or not np.issubdtype(pairs.dtype, np.integer)
                or (pairs.size and (pairs.min() < 0 or pairs.max() >= particle_count))
            ):
                raise ValueError("The clone sources are integer pairs (target, source) of particle indices.")
            targets, sources = pairs[:, 0], pairs[:, 1]
            if np.any(source[sources] < 0):
                raise ValueError(
                    "The source of a clone is a particle that the previous solver solved, and the previous solver "
                    "did not solve a source that was named."
                )
            solves = np.zeros(particle_count, dtype=bool)
            solves[rows] = True
            if not solves[targets].all():
                raise ValueError("A clone is a particle that this solver solves: an active particle of its model.")
            if len(np.unique(targets)) != len(targets):
                raise ValueError("A clone has one source: every target is named once.")
            is_target = np.zeros(particle_count, dtype=bool)
            is_target[targets] = True
            if is_target[sources].any():
                raise ValueError(
                    "The source of a clone is no clone of the same cut: a source is not named as a target."
                )
            # A target that the previous solver solved is a node copy whose material the cut removed and which
            # it gave to other material: it takes the row of its source like a copy that was not in use.
            source[targets] = source[sources]
        # The cap is this solver's own: it lies below that of the previous one where only this one has
        # self-contact.
        self._log_scale.assign(np.minimum(previous._log_scale.numpy(), np.float32(self._max_log_scale)))
        source = source[rows]
        wp.launch(
            _take_history,
            len(source),
            [
                wp.array(source, dtype=wp.int32, device=self.device),
                previous._last_gradient,
                previous._last_update,
                previous._previous_qd,
            ],
            [self._last_gradient, self._last_update, self._previous_qd],
            device=self.device,
        )

    def _restart(self, q: wp.array[wp.vec3], qd: wp.array[wp.vec3]) -> None:
        self._last_gradient.zero_()
        self._last_update.zero_()
        # The carried scale never lies above its cap, at its start either: a travel radius or a solid smaller
        # than the starting scale of 1e-4 m starts at the cap.
        self._log_scale.fill_(min(INITIAL_LOG_SCALE, self._max_log_scale))
        self.balance_gate.fill_(1)
        if self._particles is None:
            wp.copy(self._previous_qd, qd)
        else:
            rows = [self._q, self._previous_qd]
            wp.launch(_gather_pair, self._q.shape[0], [q, qd, self._particles], rows, device=self.device)
            q = self._q
        if self.truncation is not None:
            self.truncation.detect(q)

    def _evaluate_gradient(self) -> None:
        """Write the gradient [N] of the potential, the self-contact penalty and the gradient terms at the iterate."""
        x, gradient = self._x, self._gradient
        self.potential.gradient(x, gradient)
        if self.contact is not None:
            self.contact.add_gradient(x, gradient)
        if self._particles is None:
            for term in self._gradient_terms:
                term(x, gradient)
        elif self._gradient_terms:
            # The terms index like the model: there they add to the gradient so far, each row in its place.
            count, inputs = x.shape[0], [x, gradient, self._particles]
            wp.launch(_scatter_pair, count, inputs, [self._model_x, self._model_gradient], device=self.device)
            for term in self._gradient_terms:
                term(self._model_x, self._model_gradient)
            wp.launch(_gather, count, [self._model_gradient, self._particles], [gradient], device=self.device)

    def _detect(self) -> None:
        self.truncation.detect(self._x)

    def _continue_predictor(self) -> None:
        """Detect where the projection of the predictor stopped and project the rest of the way."""
        truncation, x = self.truncation, self._x
        truncation.detect(x)
        truncation.project(x, self._proposal, self._proposal)
        wp.copy(x, self._proposal)
        wp.capture_if(truncation.refresh, self._detect)
